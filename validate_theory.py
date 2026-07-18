"""
Validate the optimization-time SSM theory of CURE.

This is a self-contained diagnostic script. It deliberately does NOT import
anything from validate_dynamics.py. It only uses project-wide infrastructure
(dataset, models, metrics, utils), which are shared facilities rather than
prior validation logic.

Each diagnostic maps to a specific theorem / proposition in
docs/optimization_time_ssm_theory_draft.md:

  - Depth extrapolation         -> Proposition 1 (parameter-free K+L)
  - Relative step residual      -> Proposition 5 / Theorem 1 (a-posteriori FPR)
  - max A_bar vs q_h            -> Proposition 3 (frozen-input contraction)
  - Directional block gain M    -> Theorem 2 (small-gain certificate)
  - Hidden-state reset ablation -> Proposition 3 (persistent memory) [KEY]
  - Degradation-state freeze    -> Proposition 2 (state-conditioned schedule)
  - Feedback-state reset        -> Proposition 2 (cross-stage adaptation)
  - Field / step-vs-error corr  -> Proposition 4 (pseudo-gradient alignment)

The ablations are driven step-by-step through transition_state, so that the
hidden / degradation / feedback state can be reset between steps WITHOUT
modifying the model code.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from dataset import split_dataset
from engine.trainer import pad_to_multiple
from metrics import psnr, ssim
from models import build_model
from utils.config import load_config
from utils.seed import seed_everything


# State block ordering used by the small-gain matrix M.
STATE_KEYS = ("x", "h", "d", "sam_feedback")


# --------------------------------------------------------------------------- #
# Small helpers (self-contained; not imported from validate_dynamics.py).
# --------------------------------------------------------------------------- #
def rms(value: Tensor) -> Tensor:
    return value.square().mean().sqrt()


def relative_rms(numerator: Tensor, denominator: Tensor, eps: float = 1e-12) -> float:
    ratio = rms(numerator) / rms(denominator).clamp_min(eps)
    return float(ratio.detach().cpu())


def random_rms_perturbation(reference: Tensor, magnitude: float) -> Tensor:
    direction = torch.randn_like(reference)
    return direction * (magnitude / rms(direction).clamp_min(1e-12))


def average_totals(totals: dict[str, float], count: int) -> dict[str, float]:
    return {key: value / max(count, 1) for key, value in totals.items()}


def finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def parse_int_list(value: str) -> list[int]:
    values = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not values or values[0] < 0:
        raise argparse.ArgumentTypeError("Expected a comma-separated list of non-negative integers.")
    return values


def parse_float_list(value: str) -> list[float]:
    values = sorted({float(item.strip()) for item in value.split(",") if item.strip()})
    if any(item <= 0.0 for item in values):
        raise argparse.ArgumentTypeError("Magnitudes must be positive.")
    return values


def spectral_radius(matrix: Tensor) -> float:
    eigenvalues = torch.linalg.eigvals(matrix.detach().to(device="cpu", dtype=torch.float64))
    return float(eigenvalues.abs().max())


# --------------------------------------------------------------------------- #
# Manual step-by-step driver.
#
# We do not call model.forward() for the controlled runs. Instead we call
# initialize_state once and transition_state K times, which lets us rewrite the
# persistent-state component (h, d, s) between steps for the ablations.
# --------------------------------------------------------------------------- #
def run_trajectory(
    model: torch.nn.Module,
    y: Tensor,
    num_steps: int,
    *,
    reset: str = "none",
    return_diagnostics: bool = True,
    record_dc_field: bool = True,
) -> dict[str, Any]:
    """Run one optimization-time trajectory under a given ablation.

    reset controls what is reset to its z_0 value after every step:
      - "none"        : persistent memory intact (the reference CURE run)
      - "hidden"      : h_k reset to h_0      -> tests Proposition 3 memory
      - "degradation" : d_k reset to d_0      -> tests Proposition 2 schedule
      - "feedback"    : s_k reset to 0        -> tests cross-stage adaptation
    """
    state = model.initialize_state(y)
    z0 = {"h": state["h"], "d": state["d"], "sam_feedback": state["sam_feedback"]}

    trajectory = [state["x"]]
    hidden_trajectory = [state["h"]]
    degradation_trajectory = [state["d"]]
    feedback_trajectory = [state["sam_feedback"]]
    dc_fields: list[Tensor] = []
    ssm_diagnostics: list[dict[str, Tensor]] = []

    for k in range(num_steps):
        step_index = 0 if getattr(model, "shared_stage", False) else k
        state, g, diagnostics = model.transition_state(
            state,
            y,
            stage_index=step_index,
            return_diagnostics=return_diagnostics,
        )
        if record_dc_field:
            dc_fields.append(g)
        trajectory.append(state["x"])
        hidden_trajectory.append(state["h"])
        degradation_trajectory.append(state["d"])
        feedback_trajectory.append(state["sam_feedback"])
        if return_diagnostics:
            ssm_diagnostics.append(diagnostics)

        # Inject the ablation AFTER the step, before the next iteration.
        if reset == "hidden":
            state["h"] = z0["h"].clone()
        elif reset == "degradation":
            state["d"] = z0["d"].clone()
        elif reset == "feedback":
            state["sam_feedback"] = z0["sam_feedback"].clone()

    return {
        "trajectory": trajectory,
        "hidden_trajectory": hidden_trajectory,
        "degradation_trajectory": degradation_trajectory,
        "feedback_trajectory": feedback_trajectory,
        "dc_fields": dc_fields,
        "ssm_diagnostics": ssm_diagnostics,
        "pred": state["x"],
    }


# --------------------------------------------------------------------------- #
# Directional block-gain matrix M (Theorem 2).
# --------------------------------------------------------------------------- #
@torch.no_grad()
def estimate_gain_matrix(
    model: torch.nn.Module,
    y: Tensor,
    base_state: dict[str, Tensor],
    stage_index: int,
    magnitude: float,
    probes: int,
) -> Tensor:
    """Empirical lower estimate of the 4x4 block gain matrix M.

    M[i][j] is the max observed directional gain from state block j to block i.
    This is a diagnostic, NOT a certified Lipschitz upper bound.
    """
    base_next, _, _ = model.transition_state(base_state, y, stage_index=stage_index)
    gain = y.new_zeros((len(STATE_KEYS), len(STATE_KEYS)))

    for input_index, input_key in enumerate(STATE_KEYS):
        for _ in range(probes):
            perturbation = random_rms_perturbation(base_state[input_key], magnitude)
            perturbed = {key: value.clone() for key, value in base_state.items()}
            perturbed[input_key] = perturbed[input_key] + perturbation
            perturbed_next, _, _ = model.transition_state(perturbed, y, stage_index=stage_index)
            denominator = rms(perturbation).clamp_min(1e-12)
            for output_index, output_key in enumerate(STATE_KEYS):
                directional = rms(perturbed_next[output_key] - base_next[output_key]) / denominator
                gain[output_index, input_index] = torch.maximum(
                    gain[output_index, input_index], directional
                )
    return gain


# --------------------------------------------------------------------------- #
# The eight diagnostics.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_sample(
    model: torch.nn.Module,
    y: Tensor,
    target: Tensor,
    height: int,
    width: int,
    steps: list[int],
    eval_steps: list[int],
    perturbations: list[float],
    gain_settings: list[tuple[int, Tensor]],
    gain_epsilon: float,
    gain_probes: int,
) -> dict[str, Any]:
    max_steps = max(steps)
    clean = run_trajectory(model, y, num_steps=max_steps, reset="none")
    trajectory = clean["trajectory"]

    sample: dict[str, Any] = {}

    # (1) Depth extrapolation + (2) relative step residual.
    traj_metrics: dict[str, dict[str, float]] = {}
    for step in steps:
        pred = trajectory[step][..., :height, :width]
        rel = 0.0
        if step > 0:
            cur = trajectory[step][..., :height, :width]
            prev = trajectory[step - 1][..., :height, :width]
            rel = relative_rms(cur - prev, prev)
        traj_metrics[str(step)] = {
            "psnr": psnr(pred, target),
            "ssim": ssim(pred, target),
            "relative_step_rms": rel,
        }
    sample["trajectory"] = traj_metrics

    # (3) Observed A_bar vs q_h (Proposition 3).
    a_bar_min = float("inf")
    a_bar_max = float("-inf")
    b_bar_max = float("-inf")
    delta_min = float("inf")
    delta_max = float("-inf")
    ssm_means: dict[str, float] = {}
    for diagnostics in clean["ssm_diagnostics"]:
        for key in (
            "a_bar_min", "a_bar_max", "a_bar_mean",
            "b_bar_max", "b_bar_mean",
            "delta_min", "delta_max", "delta_mean",
        ):
            value = float(diagnostics[key].cpu())
            ssm_means[key] = ssm_means.get(key, 0.0) + value
            if key == "a_bar_min":
                a_bar_min = min(a_bar_min, value)
            elif key == "a_bar_max":
                a_bar_max = max(a_bar_max, value)
            elif key == "b_bar_max":
                b_bar_max = max(b_bar_max, value)
            elif key == "delta_min":
                delta_min = min(delta_min, value)
            elif key == "delta_max":
                delta_max = max(delta_max, value)
    n_diag = max(len(clean["ssm_diagnostics"]), 1)
    sample["hidden_ssm"] = {
        "observed_mean": {k: v / n_diag for k, v in ssm_means.items()},
        "a_bar_min": a_bar_min,
        "a_bar_max": a_bar_max,
        "b_bar_max": b_bar_max,
        "delta_min": delta_min,
        "delta_max": delta_max,
    }

    # (4) Directional block-gain M at requested trajectory steps (Theorem 2).
    gain_matrix = None
    for step_index, base_state in gain_settings:
        # The shared-stage model uses one map; unshared uses the stage index.
        stage_index = 0 if getattr(model, "shared_stage", False) else min(step_index, model.stages - 1)
        sample_gain = estimate_gain_matrix(
            model, y, base_state=base_state, stage_index=stage_index,
            magnitude=gain_epsilon, probes=gain_probes,
        )
        gain_matrix = sample_gain if gain_matrix is None else torch.maximum(gain_matrix, sample_gain)
    sample["gain_matrix"] = gain_matrix

    # (5/6/7) Ablations: reset h / freeze d / reset s, vs the clean baseline.
    baseline_pred = trajectory[eval_steps[-1]][..., :height, :width]
    ablation: dict[str, dict[str, float]] = {}
    for reset in ("hidden", "degradation", "feedback"):
        ablated = run_trajectory(model, y, num_steps=max_steps, reset=reset, return_diagnostics=False)
        pred = ablated["pred"][..., :height, :width]
        ablation[reset] = {
            "psnr": psnr(pred, target),
            "ssim": ssim(pred, target),
            "psnr_delta_vs_clean": psnr(pred, target) - psnr(baseline_pred, target),
            "ssim_delta_vs_clean": ssim(pred, target) - ssim(baseline_pred, target),
        }
    sample["ablation"] = ablation

    # (8) Field / step-vs-error correlation (Proposition 4).
    # For each transition, correlate the data-consistency field g_k and the
    # image increment dx_k with the realized error reduction toward the target.
    g_field = clean["dc_fields"]
    sample["field_correlation"] = field_error_correlation(
        trajectory, g_field, target, height, width
    )

    # Input-perturbation empirical gain (anytime robustness, supports Prop 1/5).
    perturb_results: dict[str, dict[str, float]] = {}
    for epsilon in perturbations:
        noise = random_rms_perturbation(y, epsilon)
        perturbed_y = (y + noise).clamp(0.0, 1.0)
        perturbed = run_trajectory(
            model, perturbed_y, num_steps=max_steps, reset="none",
            return_diagnostics=False, record_dc_field=False,
        )
        out_delta = perturbed["pred"][..., :height, :width] - baseline_pred
        in_delta = (perturbed_y - y)[..., :height, :width]
        perturb_results[str(epsilon)] = {
            "input_rms": float(rms(in_delta).cpu()),
            "output_rms": float(rms(out_delta).cpu()),
            "empirical_gain": relative_rms(out_delta, in_delta),
        }
    sample["input_perturbation"] = perturb_results

    return sample


def field_error_correlation(
    trajectory: list[Tensor],
    dc_fields: list[Tensor],
    target: Tensor,
    height: int,
    width: int,
) -> dict[str, float]:
    """Proposition 4 diagnostics.

    Tests whether the implicit field g_k (and the image increment dx_k) carry a
    component in the true error-reduction direction e_k = x_k - target.

    We report the mean cosine similarity <g_k, e_k> / (||g_k|| ||e_k||) and the
    analogous quantity for dx_k = x_{k+1} - x_k. A positive mean cosine for dx_k
    means the update walks toward the target on average -> descent-like.
    """
    cos_g: list[float] = []
    cos_dx: list[float] = []
    alignment_ratio: list[float] = []  # <dx, e> / ||e||^2 (signed step / error)

    for k, g in enumerate(dc_fields):
        if k + 1 >= len(trajectory):
            break
        x_k = trajectory[k][..., :height, :width]
        x_next = trajectory[k + 1][..., :height, :width]
        e_k = x_k - target
        dx_k = x_next - x_k
        g_flat = g[..., :height, :width].flatten()
        e_flat = e_k.flatten()
        dx_flat = dx_k.flatten()

        def _cos(a: Tensor, b: Tensor) -> float:
            denom = a.norm() * b.norm()
            if float(denom) < 1e-12:
                return 0.0
            return float((a @ b) / denom)

        cos_g.append(_cos(g_flat, e_flat))
        cos_dx.append(_cos(dx_flat, e_flat))
        e_sq = float(e_flat @ e_flat)
        if e_sq > 1e-12:
            alignment_ratio.append(float((dx_flat @ e_flat) / e_sq))

    def _mean(values: list[float]) -> float:
        return sum(values) / max(len(values), 1)

    return {
        "mean_cos_gk_vs_error": _mean(cos_g),
        "mean_cos_dxk_vs_error": _mean(cos_dx),
        "mean_signed_step_over_error": _mean(alignment_ratio),
        "n_steps": len(cos_g),
    }


# --------------------------------------------------------------------------- #
# Aggregation over the dataset.
# --------------------------------------------------------------------------- #
def aggregate(results: list[dict[str, Any]], model: torch.nn.Module) -> dict[str, Any]:
    n = max(len(results), 1)

    trajectory = {}
    for key in results[0]["trajectory"]:
        trajectory[key] = average_totals(
            {metric: sum(r["trajectory"][key][metric] for r in results) for metric in results[0]["trajectory"][key]},
            n,
        )

    hidden = {
        "observed_mean": average_totals(results[0]["hidden_ssm"]["observed_mean"], n),
    }
    for field in ("a_bar_min", "a_bar_max", "b_bar_max", "delta_min", "delta_max"):
        values = [r["hidden_ssm"][field] for r in results if math.isfinite(r["hidden_ssm"][field])]
        if field in ("a_bar_min", "delta_min"):
            hidden["observed_" + field] = min(values) if values else None
        else:
            hidden["observed_" + field] = max(values) if values else None

    q_h = float(model.hidden_contraction_bound)
    input_gain_bound = finite_or_none(float(model.hidden_input_gain_bound))
    a_bar_max = hidden.get("observed_a_bar_max")
    b_bar_max = hidden.get("observed_b_bar_max")
    hidden["theoretical_frozen_input_contraction_bound"] = q_h
    hidden["theoretical_zoh_input_gain_bound"] = input_gain_bound
    hidden["contraction_bound_satisfied"] = (
        None if a_bar_max is None else a_bar_max <= q_h + 1e-6
    )
    hidden["input_gain_bound_satisfied"] = (
        None if b_bar_max is None or input_gain_bound is None
        else b_bar_max <= input_gain_bound + 1e-6
    )

    ablation: dict[str, dict[str, float]] = {}
    for reset in results[0]["ablation"]:
        ablation[reset] = average_totals(
            {m: sum(r["ablation"][reset][m] for r in results) for m in results[0]["ablation"][reset]},
            n,
        )

    field_corr = average_totals(results[0]["field_correlation"], n)
    # n_steps is a count, not an averageable quantity; overwrite with the first.
    field_corr["n_steps"] = results[0]["field_correlation"]["n_steps"]

    perturbation = {
        key: average_totals(
            {m: sum(r["input_perturbation"][key][m] for r in results) for m in results[0]["input_perturbation"][key]},
            n,
        )
        for key in results[0]["input_perturbation"]
    }

    gain_payload: dict[str, Any] = {
        "state_order": list(STATE_KEYS),
        "epsilon": None,
        "probes_per_input": None,
        "samples": 0,
        "interpretation": (
            "M[i][j] = max observed directional gain from block j to block i. "
            "Diagnostic lower bound on gains, NOT a certified Lipschitz upper bound."
        ),
    }
    gains = [r["gain_matrix"] for r in results if r["gain_matrix"] is not None]
    if gains:
        gain_matrix = gains[0]
        for extra in gains[1:]:
            gain_matrix = torch.maximum(gain_matrix, extra)
        gain_payload.update(
            matrix=gain_matrix.detach().cpu().tolist(),
            spectral_radius=spectral_radius(gain_matrix),
            samples=len(gains),
        )

    return {
        "samples": n,
        "trajectory": trajectory,
        "hidden_ssm": hidden,
        "ablation": ablation,
        "field_correlation": field_corr,
        "input_perturbation": perturbation,
        "directional_small_gain": gain_payload,
    }


# --------------------------------------------------------------------------- #
# Summary printer.
# --------------------------------------------------------------------------- #
def print_summary(results: dict[str, Any]) -> None:
    print("=" * 72)
    print("THEORY VALIDATION SUMMARY")
    print("=" * 72)

    print("\n[Prop 1] Depth extrapolation K vs K_train")
    print("step\tPSNR\tSSIM\trelative_step_rms")
    for step in sorted(int(k) for k in results["trajectory"]):
        m = results["trajectory"][str(step)]
        print(f"{step}\t{m['psnr']:.4f}\t{m['ssim']:.4f}\t{m['relative_step_rms']:.6f}")

    hidden = results["hidden_ssm"]
    print("\n[Prop 3] Frozen-input hidden SSM contraction")
    print(f"  q_h (theory bound)         = {hidden['theoretical_frozen_input_contraction_bound']:.6f}")
    print(f"  observed max A_bar         = {hidden['observed_a_bar_max']}")
    print(f"  contraction_bound_satisfied= {hidden['contraction_bound_satisfied']}")
    ig = hidden["theoretical_zoh_input_gain_bound"]
    print(f"  input-gain bound (theory)  = {ig if ig is not None else 'inf'}")
    print(f"  observed max b_bar         = {hidden['observed_b_bar_max']}")
    print(f"  input_gain_bound_satisfied = {hidden['input_gain_bound_satisfied']}")

    print("\n[Prop 2 / Prop 3] State-component ablations (delta vs clean run)")
    print("reset        \tPSNR\tSSIM\tdPSNR\tdSSIM")
    for reset in ("hidden", "degradation", "feedback"):
        m = results["ablation"][reset]
        print(
            f"{reset:12s}\t{m['psnr']:.4f}\t{m['ssim']:.4f}\t"
            f"{m['psnr_delta_vs_clean']:+.4f}\t{m['ssim_delta_vs_clean']:+.4f}"
        )

    print("\n[Prop 4] Field / step-vs-error alignment")
    fc = results["field_correlation"]
    print(f"  mean cos(g_k, x_k - x*)    = {fc['mean_cos_gk_vs_error']:+.4f}")
    print(f"  mean cos(dx_k, x_k - x*)   = {fc['mean_cos_dxk_vs_error']:+.4f}")
    print(f"  mean <dx,e>/||e||^2        = {fc['mean_signed_step_over_error']:+.6f}")

    print("\n[Prop 5 / Thm 1] Anytime robustness (input perturbation)")
    print("epsilon\tinput_rms\toutput_rms\tempirical_gain")
    for eps, m in results["input_perturbation"].items():
        print(f"{eps}\t{m['input_rms']:.6f}\t{m['output_rms']:.6f}\t{m['empirical_gain']:.4f}")

    print("\n[Thm 2] Directional small-gain certificate (diagnostic)")
    gain = results["directional_small_gain"]
    if "spectral_radius" in gain:
        print(f"  empirical rho(M)           = {gain['spectral_radius']:.6f}")
        print(f"  state order                = {gain['state_order']}")
        print(f"  (diagnostic, not certified upper bound)")
    else:
        print("  not computed (no gain samples)")

    print("\n" + "=" * 72)


# --------------------------------------------------------------------------- #
# Main.
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the optimization-time SSM theory of CURE."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument(
        "--steps",
        type=parse_int_list,
        default=parse_int_list("0,1,2,4,6,8,12"),
        help="Trajectory depths to evaluate (depth extrapolation, Prop 1).",
    )
    parser.add_argument(
        "--perturbations",
        type=parse_float_list,
        default=parse_float_list("0.001,0.003,0.01"),
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--gain-samples", type=int, default=8)
    parser.add_argument("--gain-probes", type=int, default=4)
    parser.add_argument("--gain-epsilon", type=float, default=0.001)
    parser.add_argument("--gain-steps", type=parse_int_list, default=None,
                        help="Trajectory steps at which to estimate M. Default: {0, last}.")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive when provided.")
    if args.gain_samples < 0:
        parser.error("--gain-samples must be non-negative.")
    if args.gain_probes <= 0:
        parser.error("--gain-probes must be positive.")
    if args.gain_epsilon <= 0.0:
        parser.error("--gain-epsilon must be positive.")

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = load_config(args.config) if args.config else checkpoint["config"]
    seed_everything(int(config.get("seed", 42)))
    device_cfg = config.get("device", "auto")
    device = torch.device("cuda" if device_cfg == "auto" and torch.cuda.is_available() else device_cfg)
    if device_cfg == "auto" and device.type != "cuda":
        device = torch.device("cpu")

    data_cfg = config["data"]
    _, val_dataset, test_dataset = split_dataset(
        data_cfg["root"],
        ratios=tuple(data_cfg.get("split", [0.75, 0.15, 0.10])),
        seed=int(config.get("seed", 42)),
        lq_dir=data_cfg.get("lq_dir", "lq"),
        hq_dir=data_cfg.get("hq_dir", "hq"),
        crop_size=int(data_cfg.get("crop_size", 256)),
    )
    dataset = val_dataset if args.split == "val" else test_dataset
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 0)),
    )

    model = build_model(config["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    max_steps = max(args.steps)
    pad_multiple = int(config.get("train", {}).get("pad_multiple", 8))
    gain_step_list = args.gain_steps if args.gain_steps is not None else sorted({0, max_steps - 1})

    per_sample: list[dict[str, Any]] = []
    sample_count = 0
    with torch.no_grad():
        for batch in loader:
            if args.max_samples is not None and sample_count >= args.max_samples:
                break
            y = batch["lq"].to(device)
            target = batch["hq"].to(device)
            y_padded, original_size = pad_to_multiple(y, pad_multiple)
            height, width = original_size

            # Base states for the gain matrix, harvested from a clean trajectory.
            clean_for_gain = run_trajectory(
                model, y_padded, num_steps=max_steps, reset="none",
                return_diagnostics=False,
            )
            gain_settings: list[tuple[int, dict[str, Tensor]]] = []
            for gs in gain_step_list:
                if 0 <= gs < len(clean_for_gain["trajectory"]):
                    gain_settings.append((gs, {
                        "x": clean_for_gain["trajectory"][gs],
                        "h": clean_for_gain["hidden_trajectory"][gs],
                        "d": clean_for_gain["degradation_trajectory"][gs],
                        "sam_feedback": clean_for_gain["feedback_trajectory"][gs],
                    }))

            sample = evaluate_sample(
                model=model,
                y=y_padded,
                target=target,
                height=height,
                width=width,
                steps=args.steps,
                eval_steps=[max_steps],
                perturbations=args.perturbations,
                gain_settings=gain_settings if sample_count < args.gain_samples else [],
                gain_epsilon=args.gain_epsilon,
                gain_probes=args.gain_probes,
            )
            per_sample.append(sample)
            sample_count += 1

    results = aggregate(per_sample, model)
    results.update(
        {
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
            "split": args.split,
            "seed": int(config.get("seed", 42)),
            "shared_stage": bool(config["model"].get("args", {}).get("shared_stage", False)),
            "training_stages": int(config["model"].get("args", {}).get("stages", 0)),
            "gain_epsilon": args.gain_epsilon,
            "gain_probes": args.gain_probes,
            "parameters": {
                "total": sum(p.numel() for p in model.parameters()),
                "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            },
        }
    )

    output_path = Path(args.output) if args.output else checkpoint_path.parent / f"theory_{args.split}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)

    print_summary(results)
    print(f"Saved diagnostics to {output_path}")


if __name__ == "__main__":
    main()
