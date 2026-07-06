from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from dataset import split_dataset
from engine.trainer import pad_to_multiple
from metrics import psnr, ssim
from models import build_model
from utils.config import load_config
from utils.seed import seed_everything


STATE_KEYS = ("x", "h", "d", "sam_feedback")


def parse_int_list(value: str) -> list[int]:
    values = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not values or values[0] < 0:
        raise argparse.ArgumentTypeError("Expected a comma-separated list of non-negative integers.")
    return values


def parse_float_list(value: str) -> list[float]:
    values = sorted({float(item.strip()) for item in value.split(",") if item.strip()})
    if any(item <= 0.0 for item in values):
        raise argparse.ArgumentTypeError("Perturbation magnitudes must be positive.")
    return values


def rms(value: Tensor) -> Tensor:
    return value.square().mean().sqrt()


def relative_rms(numerator: Tensor, denominator: Tensor, eps: float = 1e-12) -> float:
    ratio = rms(numerator) / rms(denominator).clamp_min(eps)
    return float(ratio.detach().cpu())


def random_rms_perturbation(reference: Tensor, magnitude: float) -> Tensor:
    direction = torch.randn_like(reference)
    return direction * (magnitude / rms(direction).clamp_min(1e-12))


@torch.no_grad()
def estimate_directional_gain_matrix(
    model: torch.nn.Module,
    y: Tensor,
    base_state: dict[str, Tensor],
    stage_index: int,
    magnitude: float,
    probes: int,
) -> Tensor:
    """
    Estimate a local block gain matrix with random directional finite differences.

    This is a diagnostic lower estimate of local block operator gains, not a
    certified Lipschitz bound. Repeated probes and the elementwise maximum make
    it useful for comparing checkpoints under one fixed protocol.
    """
    base_next, _, _ = model.transition_state(base_state, y, stage_index=stage_index)
    gain = y.new_zeros((len(STATE_KEYS), len(STATE_KEYS)))

    for input_index, input_key in enumerate(STATE_KEYS):
        for _ in range(probes):
            perturbation = random_rms_perturbation(base_state[input_key], magnitude)
            perturbed_state = {key: value.clone() for key, value in base_state.items()}
            perturbed_state[input_key] = perturbed_state[input_key] + perturbation
            perturbed_next, _, _ = model.transition_state(
                perturbed_state,
                y,
                stage_index=stage_index,
            )
            denominator = rms(perturbation).clamp_min(1e-12)

            for output_index, output_key in enumerate(STATE_KEYS):
                directional_gain = rms(perturbed_next[output_key] - base_next[output_key]) / denominator
                gain[output_index, input_index] = torch.maximum(
                    gain[output_index, input_index],
                    directional_gain,
                )
    return gain


def spectral_radius(matrix: Tensor) -> float:
    eigenvalues = torch.linalg.eigvals(matrix.detach().to(device="cpu", dtype=torch.float64))
    return float(eigenvalues.abs().max())


def average_totals(totals: dict[str, float], count: int) -> dict[str, float]:
    return {key: value / max(count, 1) for key, value in totals.items()}


def finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


@torch.no_grad()
def run_validation(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    steps: list[int],
    perturbations: list[float],
    pad_multiple: int,
    max_samples: int | None,
    gain_samples: int,
    gain_probes: int,
    gain_epsilon: float,
) -> dict[str, Any]:
    max_steps = max(steps)
    trajectory_totals = {step: defaultdict(float) for step in steps}
    perturbation_totals = {epsilon: defaultdict(float) for epsilon in perturbations}
    observed_ssm = defaultdict(float)
    observed_ssm_count = 0
    observed_ssm_extrema = {
        "a_bar_min": float("inf"),
        "a_bar_max": float("-inf"),
        "b_bar_max": float("-inf"),
        "delta_min": float("inf"),
        "delta_max": float("-inf"),
    }
    gain_matrix: Tensor | None = None
    evaluated_gain_steps: set[int] = set()
    sample_count = 0

    model.eval()
    for batch in loader:
        if max_samples is not None and sample_count >= max_samples:
            break

        y = batch["lq"].to(device)
        target = batch["hq"].to(device)
        y_padded, original_size = pad_to_multiple(y, pad_multiple)
        height, width = original_size

        output = model(y_padded, num_steps=max_steps, return_diagnostics=True)
        trajectory = output["trajectory"]

        for step in steps:
            prediction = trajectory[step][..., :height, :width]
            trajectory_totals[step]["psnr"] += psnr(prediction, target)
            trajectory_totals[step]["ssim"] += ssim(prediction, target)
            if step > 0:
                current = trajectory[step][..., :height, :width]
                previous = trajectory[step - 1][..., :height, :width]
                trajectory_totals[step]["relative_step_rms"] += relative_rms(current - previous, previous)

        for diagnostics in output.get("ssm_diagnostics", []):
            for key in (
                "a_bar_min",
                "a_bar_max",
                "a_bar_mean",
                "b_bar_max",
                "b_bar_mean",
                "delta_min",
                "delta_max",
                "delta_mean",
            ):
                value = float(diagnostics[key].cpu())
                observed_ssm[key] += value
                if key in {"a_bar_min", "delta_min"}:
                    observed_ssm_extrema[key] = min(observed_ssm_extrema[key], value)
                elif key in observed_ssm_extrema:
                    observed_ssm_extrema[key] = max(observed_ssm_extrema[key], value)
            observed_ssm_count += 1

        clean_prediction = trajectory[max_steps][..., :height, :width]
        for epsilon in perturbations:
            noise = random_rms_perturbation(y_padded, epsilon)
            perturbed_y = (y_padded + noise).clamp(0.0, 1.0)
            perturbed_output = model(perturbed_y, num_steps=max_steps)
            perturbed_prediction = perturbed_output["pred"][..., :height, :width]
            actual_input_delta = (perturbed_y - y_padded)[..., :height, :width]
            output_delta = perturbed_prediction - clean_prediction
            perturbation_totals[epsilon]["input_rms"] += float(rms(actual_input_delta).cpu())
            perturbation_totals[epsilon]["output_rms"] += float(rms(output_delta).cpu())
            perturbation_totals[epsilon]["empirical_input_output_gain"] += relative_rms(
                output_delta,
                actual_input_delta,
            )

        if sample_count < gain_samples:
            if max_steps > 0:
                nominal_last = min(int(getattr(model, "stages", max_steps)), max_steps) - 1
                gain_steps = sorted({0, nominal_last, max_steps - 1})
                for gain_step in gain_steps:
                    base_state = {
                        "x": output["trajectory"][gain_step],
                        "h": output["hidden_trajectory"][gain_step],
                        "d": output["degradation_trajectory"][gain_step],
                        "sam_feedback": output["feedback_trajectory"][gain_step],
                    }
                    sample_gain = estimate_directional_gain_matrix(
                        model,
                        y_padded,
                        base_state=base_state,
                        stage_index=gain_step,
                        magnitude=gain_epsilon,
                        probes=gain_probes,
                    )
                    gain_matrix = (
                        sample_gain if gain_matrix is None else torch.maximum(gain_matrix, sample_gain)
                    )
                    evaluated_gain_steps.add(gain_step)

        sample_count += 1

    trajectory_results = {}
    for step, totals in trajectory_totals.items():
        metrics = average_totals(totals, sample_count)
        if step == 0:
            metrics["relative_step_rms"] = 0.0
        trajectory_results[str(step)] = metrics

    perturbation_results = {
        str(epsilon): average_totals(totals, sample_count)
        for epsilon, totals in perturbation_totals.items()
    }

    gain_payload: dict[str, Any] = {
        "state_order": list(STATE_KEYS),
        "epsilon": gain_epsilon,
        "probes_per_input": gain_probes,
        "samples": min(sample_count, gain_samples),
        "trajectory_steps": sorted(evaluated_gain_steps),
        "interpretation": (
            "Element [i][j] is the maximum observed directional gain from state block j "
            "to state block i. It is an empirical diagnostic, not a certified upper bound."
        ),
    }
    if gain_matrix is not None:
        gain_payload["matrix"] = gain_matrix.detach().cpu().tolist()
        gain_payload["spectral_radius"] = spectral_radius(gain_matrix)

    hidden_contraction_bound = float(model.hidden_contraction_bound)
    hidden_input_gain_bound = finite_or_none(float(model.hidden_input_gain_bound))
    extrema_payload = {
        key: finite_or_none(value)
        for key, value in observed_ssm_extrema.items()
    }
    a_bar_max = extrema_payload["a_bar_max"]
    b_bar_max = extrema_payload["b_bar_max"]

    return {
        "samples": sample_count,
        "steps": steps,
        "trajectory": trajectory_results,
        "input_perturbation": perturbation_results,
        "hidden_ssm": {
            "theoretical_frozen_input_contraction_bound": hidden_contraction_bound,
            "theoretical_zoh_input_gain_bound": hidden_input_gain_bound,
            "observed_mean_stage_statistics": average_totals(observed_ssm, observed_ssm_count),
            "observed_global_extrema": extrema_payload,
            "contraction_bound_satisfied": (
                None if a_bar_max is None else a_bar_max <= hidden_contraction_bound + 1e-6
            ),
            "input_gain_bound_satisfied": (
                None
                if b_bar_max is None or hidden_input_gain_bound is None
                else b_bar_max <= hidden_input_gain_bound + 1e-6
            ),
        },
        "directional_small_gain": gain_payload,
    }


def print_summary(results: dict[str, Any]) -> None:
    if "parameters" in results:
        print(
            f"Parameters: total={results['parameters']['total']:,} "
            f"trainable={results['parameters']['trainable']:,}"
        )
    print("K extrapolation")
    print("step\tPSNR\tSSIM\trelative_step_rms")
    for step in results["steps"]:
        metrics = results["trajectory"][str(step)]
        print(
            f"{step}\t{metrics['psnr']:.4f}\t{metrics['ssim']:.4f}\t"
            f"{metrics['relative_step_rms']:.6f}"
        )

    print("Input perturbation")
    print("epsilon\tinput_rms\toutput_rms\tempirical_gain")
    for epsilon, metrics in results["input_perturbation"].items():
        print(
            f"{epsilon}\t{metrics['input_rms']:.6f}\t{metrics['output_rms']:.6f}\t"
            f"{metrics['empirical_input_output_gain']:.4f}"
        )

    hidden = results["hidden_ssm"]
    print(
        "Hidden SSM frozen-input contraction bound: "
        f"{hidden['theoretical_frozen_input_contraction_bound']:.6f}"
    )
    input_gain_bound = hidden["theoretical_zoh_input_gain_bound"]
    if input_gain_bound is None:
        print("Hidden SSM ZOH input-gain bound: not finite from configured floors")
    else:
        print(f"Hidden SSM ZOH input-gain bound: {input_gain_bound:.6f}")
    print(
        "Observed hidden bounds satisfied: "
        f"decay={hidden['contraction_bound_satisfied']} "
        f"input_gain={hidden['input_gain_bound_satisfied']}"
    )
    gain = results["directional_small_gain"]
    if "spectral_radius" in gain:
        print(f"Empirical directional small-gain spectral radius: {gain['spectral_radius']:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate optimization-time SSM depth extrapolation and stability diagnostics."
    )
    parser.add_argument("--checkpoint", required=True, help="Checkpoint produced by train.py.")
    parser.add_argument("--config", default=None, help="Optional config override.")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--steps", type=parse_int_list, default=parse_int_list("0,1,2,4,6,8,12"))
    parser.add_argument(
        "--perturbations",
        type=parse_float_list,
        default=parse_float_list("0.001,0.003,0.01"),
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--gain-samples", type=int, default=8)
    parser.add_argument("--gain-probes", type=int, default=4)
    parser.add_argument("--gain-epsilon", type=float, default=0.001)
    parser.add_argument("--output", default=None, help="Output JSON path.")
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
    results = run_validation(
        model=model,
        loader=loader,
        device=device,
        steps=args.steps,
        perturbations=args.perturbations,
        pad_multiple=int(config.get("train", {}).get("pad_multiple", 8)),
        max_samples=args.max_samples,
        gain_samples=args.gain_samples,
        gain_probes=args.gain_probes,
        gain_epsilon=args.gain_epsilon,
    )
    results.update(
        {
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
            "split": args.split,
            "seed": int(config.get("seed", 42)),
            "shared_stage": bool(config["model"].get("args", {}).get("shared_stage", False)),
            "training_stages": int(config["model"].get("args", {}).get("stages", 0)),
            "parameters": {
                "total": sum(parameter.numel() for parameter in model.parameters()),
                "trainable": sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ),
            },
        }
    )

    output_path = Path(args.output) if args.output else checkpoint_path.parent / f"dynamics_{args.split}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)

    print_summary(results)
    print(f"Saved diagnostics to {output_path}")


if __name__ == "__main__":
    main()
