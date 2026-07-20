"""
Validate the optimization-time SSM theory of CURE.

This script is a theorem-oriented diagnostic entry point. It complements
validate_dynamics.py by adding intervention and alignment analyses that are
hard to express through model.forward alone.

Diagnostics mapped to docs/optimization_time_ssm_theory_draft.md:

  - Depth extrapolation              -> Proposition 1
  - State reset/freeze interventions -> Proposition 2 / Proposition 3
  - Hidden perturbation decay        -> Proposition 3
  - Field and update alignment       -> Proposition 4
  - Relative residual                -> Proposition 5 / Theorem 1
  - Directional state gain matrix    -> Theorem 2 diagnostic
  - Directional increment gain       -> Additive-update diagnostic

None of the empirical gain matrices are certified Lipschitz upper bounds.
They are local random-direction diagnostics for comparing checkpoints under a
fixed protocol.
"""
from __future__ import annotations

import argparse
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
INCREMENT_KEYS = ("delta_x", "delta_h", "delta_d", "delta_sam_feedback")
RESET_MODES = ("hidden", "degradation", "feedback", "all")


def rms(value: Tensor) -> Tensor:
    return value.square().mean().sqrt()


def relative_rms(numerator: Tensor, denominator: Tensor, eps: float = 1e-12) -> float:
    ratio = rms(numerator) / rms(denominator).clamp_min(eps)
    return float(ratio.detach().cpu())


def random_rms_perturbation(reference: Tensor, magnitude: float) -> Tensor:
    direction = torch.randn_like(reference)
    return direction * (magnitude / rms(direction).clamp_min(1e-12))


def finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def mean(values: list[float]) -> float:
    return sum(values) / max(len(values), 1)


def cosine_flat(a: Tensor, b: Tensor) -> float:
    a_flat = a.flatten()
    b_flat = b.flatten()
    denominator = a_flat.norm() * b_flat.norm()
    if float(denominator) < 1e-12:
        return 0.0
    return float((a_flat @ b_flat) / denominator)


def spectral_radius(matrix: Tensor) -> float:
    eigenvalues = torch.linalg.eigvals(matrix.detach().to(device="cpu", dtype=torch.float64))
    return float(eigenvalues.abs().max())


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


def clone_state(state: dict[str, Tensor]) -> dict[str, Tensor]:
    return {key: value.clone() for key, value in state.items()}


def stage_index_for(model: torch.nn.Module, step_index: int) -> int:
    if getattr(model, "shared_stage", False):
        return 0
    return min(step_index, int(getattr(model, "stages")) - 1)


def state_increment(next_state: dict[str, Tensor], state: dict[str, Tensor]) -> dict[str, Tensor]:
    return {
        "delta_x": next_state["x"] - state["x"],
        "delta_h": next_state["h"] - state["h"],
        "delta_d": next_state["d"] - state["d"],
        "delta_sam_feedback": next_state["sam_feedback"] - state["sam_feedback"],
    }


@torch.no_grad()
def run_trajectory(
    model: torch.nn.Module,
    y: Tensor,
    num_steps: int,
    *,
    reset: str = "none",
    return_diagnostics: bool = True,
    record_dc_field: bool = True,
) -> dict[str, Any]:
    """Run a trajectory while optionally resetting persistent state blocks.

    Reset modes are applied after each transition and before the next step:
      - hidden: reset h_k to h_0
      - degradation: freeze d_k at d_0
      - feedback: reset s_k to zero
      - all: reset h_k, d_k, and s_k while keeping x_k
    """
    if reset not in {"none", *RESET_MODES}:
        raise ValueError(f"Unknown reset mode: {reset}")

    state = model.initialize_state(y)
    initial = clone_state(state)
    trajectory = [state["x"]]
    hidden_trajectory = [state["h"]]
    degradation_trajectory = [state["d"]]
    feedback_trajectory = [state["sam_feedback"]]
    dc_fields: list[Tensor] = []
    ssm_diagnostics: list[dict[str, Tensor]] = []

    for step in range(num_steps):
        state, field, diagnostics = model.transition_state(
            state,
            y,
            stage_index=stage_index_for(model, step),
            return_diagnostics=return_diagnostics,
        )
        if record_dc_field:
            dc_fields.append(field)
        trajectory.append(state["x"])
        hidden_trajectory.append(state["h"])
        degradation_trajectory.append(state["d"])
        feedback_trajectory.append(state["sam_feedback"])
        if return_diagnostics:
            ssm_diagnostics.append(diagnostics)

        if reset in {"hidden", "all"}:
            state["h"] = initial["h"].clone()
        if reset in {"degradation", "all"}:
            state["d"] = initial["d"].clone()
        if reset in {"feedback", "all"}:
            state["sam_feedback"] = initial["sam_feedback"].clone()

    return {
        "trajectory": trajectory,
        "hidden_trajectory": hidden_trajectory,
        "degradation_trajectory": degradation_trajectory,
        "feedback_trajectory": feedback_trajectory,
        "dc_fields": dc_fields,
        "ssm_diagnostics": ssm_diagnostics,
        "pred": state["x"],
    }


@torch.no_grad()
def rollout_from_state(
    model: torch.nn.Module,
    y: Tensor,
    state: dict[str, Tensor],
    start_step: int,
    end_step: int,
) -> dict[str, Tensor]:
    current = clone_state(state)
    for step in range(start_step, end_step):
        current, _, _ = model.transition_state(
            current,
            y,
            stage_index=stage_index_for(model, step),
            return_diagnostics=False,
        )
    return current


@torch.no_grad()
def estimate_gain_matrices(
    model: torch.nn.Module,
    y: Tensor,
    base_state: dict[str, Tensor],
    step_index: int,
    magnitude: float,
    probes: int,
) -> tuple[Tensor, Tensor]:
    """Estimate state-output and increment-output directional gain matrices."""
    base_next, _, _ = model.transition_state(
        base_state,
        y,
        stage_index=stage_index_for(model, step_index),
        return_diagnostics=False,
    )
    base_increment = state_increment(base_next, base_state)
    state_gain = y.new_zeros((len(STATE_KEYS), len(STATE_KEYS)))
    increment_gain = y.new_zeros((len(INCREMENT_KEYS), len(STATE_KEYS)))

    for input_index, input_key in enumerate(STATE_KEYS):
        for _ in range(probes):
            perturbation = random_rms_perturbation(base_state[input_key], magnitude)
            perturbed = clone_state(base_state)
            perturbed[input_key] = perturbed[input_key] + perturbation
            perturbed_next, _, _ = model.transition_state(
                perturbed,
                y,
                stage_index=stage_index_for(model, step_index),
                return_diagnostics=False,
            )
            perturbed_increment = state_increment(perturbed_next, perturbed)
            denominator = rms(perturbation).clamp_min(1e-12)

            for output_index, output_key in enumerate(STATE_KEYS):
                gain = rms(perturbed_next[output_key] - base_next[output_key]) / denominator
                state_gain[output_index, input_index] = torch.maximum(
                    state_gain[output_index, input_index],
                    gain,
                )

            for output_index, output_key in enumerate(INCREMENT_KEYS):
                gain = rms(
                    perturbed_increment[output_key] - base_increment[output_key]
                ) / denominator
                increment_gain[output_index, input_index] = torch.maximum(
                    increment_gain[output_index, input_index],
                    gain,
                )

    return state_gain, increment_gain


def trajectory_metrics(
    trajectory: list[Tensor],
    target: Tensor,
    height: int,
    width: int,
    steps: list[int],
) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for step in steps:
        prediction = trajectory[step][..., :height, :width]
        relative_step = 0.0
        if step > 0:
            current = trajectory[step][..., :height, :width]
            previous = trajectory[step - 1][..., :height, :width]
            relative_step = relative_rms(current - previous, previous)
        metrics[str(step)] = {
            "psnr": psnr(prediction, target),
            "ssim": ssim(prediction, target),
            "relative_step_rms": relative_step,
        }
    return metrics


def hidden_ssm_statistics(diagnostics: list[dict[str, Tensor]]) -> dict[str, Any]:
    sums: dict[str, float] = {}
    extrema = {
        "a_bar_min": float("inf"),
        "a_bar_max": float("-inf"),
        "b_bar_max": float("-inf"),
        "delta_min": float("inf"),
        "delta_max": float("-inf"),
    }
    keys = (
        "a_bar_min",
        "a_bar_max",
        "a_bar_mean",
        "b_bar_max",
        "b_bar_mean",
        "delta_min",
        "delta_max",
        "delta_mean",
    )
    for step_diagnostics in diagnostics:
        for key in keys:
            value = float(step_diagnostics[key].detach().cpu())
            sums[key] = sums.get(key, 0.0) + value
            if key == "a_bar_min":
                extrema[key] = min(extrema[key], value)
            elif key == "a_bar_max":
                extrema[key] = max(extrema[key], value)
            elif key == "b_bar_max":
                extrema[key] = max(extrema[key], value)
            elif key == "delta_min":
                extrema[key] = min(extrema[key], value)
            elif key == "delta_max":
                extrema[key] = max(extrema[key], value)

    count = max(len(diagnostics), 1)
    return {
        "observed_mean": {key: value / count for key, value in sums.items()},
        **extrema,
    }


def field_alignment(
    trajectory: list[Tensor],
    dc_fields: list[Tensor],
    target: Tensor,
    height: int,
    width: int,
) -> dict[str, Any]:
    """Measure pseudo-gradient and effective-update alignment.

    Let grad_k = x_k - x*, target_direction_k = x* - x_k = -grad_k.
    If g_k behaves like a gradient, cos(g_k, grad_k) should be positive.
    If dx_k behaves like a descent step, cos(dx_k, target_direction_k) should be
    positive.
    """
    per_step: dict[str, dict[str, float]] = {}
    totals: dict[str, list[float]] = {
        "energy_drop": [],
        "field_gradient_cos": [],
        "field_descent_cos": [],
        "update_target_cos": [],
        "signed_progress": [],
        "psnr_gain": [],
    }

    for step, field in enumerate(dc_fields):
        if step + 1 >= len(trajectory):
            break
        x_current = trajectory[step][..., :height, :width]
        x_next = trajectory[step + 1][..., :height, :width]
        field_crop = field[..., :height, :width]
        grad = x_current - target
        target_direction = target - x_current
        update = x_next - x_current
        energy_current = 0.5 * float(grad.square().mean().detach().cpu())
        energy_next = 0.5 * float((x_next - target).square().mean().detach().cpu())
        energy_drop = energy_current - energy_next
        field_gradient_cos = cosine_flat(field_crop, grad)
        field_descent_cos = cosine_flat(-field_crop, target_direction)
        update_target_cos = cosine_flat(update, target_direction)
        denominator = float(target_direction.flatten() @ target_direction.flatten())
        signed_progress = 0.0
        if denominator > 1e-12:
            signed_progress = float((update.flatten() @ target_direction.flatten()) / denominator)
        psnr_gain = psnr(x_next, target) - psnr(x_current, target)

        row = {
            "energy_drop": energy_drop,
            "field_gradient_cos": field_gradient_cos,
            "field_descent_cos": field_descent_cos,
            "update_target_cos": update_target_cos,
            "signed_progress": signed_progress,
            "psnr_gain": psnr_gain,
        }
        per_step[str(step)] = row
        for key, value in row.items():
            totals[key].append(value)

    return {
        "mean": {key: mean(values) for key, values in totals.items()},
        "per_step": per_step,
        "n_steps": len(per_step),
    }


def update_diversity(
    trajectory: list[Tensor],
    height: int,
    width: int,
) -> dict[str, Any]:
    updates = [
        (current[..., :height, :width] - previous[..., :height, :width]).flatten()
        for previous, current in zip(trajectory[:-1], trajectory[1:])
    ]
    if not updates:
        return {"adjacent_update_cos": {}, "mean_adjacent_update_cos": 0.0}

    adjacent: dict[str, float] = {}
    values: list[float] = []
    for index in range(len(updates) - 1):
        value = cosine_flat(updates[index], updates[index + 1])
        adjacent[f"{index}-{index + 1}"] = value
        values.append(value)
    return {
        "adjacent_update_cos": adjacent,
        "mean_adjacent_update_cos": mean(values),
    }


@torch.no_grad()
def hidden_perturbation_decay(
    model: torch.nn.Module,
    y: Tensor,
    clean: dict[str, Any],
    insert_steps: list[int],
    readout_steps: list[int],
    magnitude: float,
) -> dict[str, Any]:
    max_available = len(clean["trajectory"]) - 1
    result: dict[str, dict[str, dict[str, float]]] = {}
    for insert_step in insert_steps:
        if insert_step >= max_available:
            continue
        base_state = {
            "x": clean["trajectory"][insert_step],
            "h": clean["hidden_trajectory"][insert_step],
            "d": clean["degradation_trajectory"][insert_step],
            "sam_feedback": clean["feedback_trajectory"][insert_step],
        }
        perturbation = random_rms_perturbation(base_state["h"], magnitude)
        perturbed_state = clone_state(base_state)
        perturbed_state["h"] = perturbed_state["h"] + perturbation
        denominator = float(rms(perturbation).detach().cpu())
        insert_payload: dict[str, dict[str, float]] = {}

        for readout_step in readout_steps:
            if readout_step <= insert_step or readout_step > max_available:
                continue
            clean_state = {
                "x": clean["trajectory"][readout_step],
                "h": clean["hidden_trajectory"][readout_step],
                "d": clean["degradation_trajectory"][readout_step],
                "sam_feedback": clean["feedback_trajectory"][readout_step],
            }
            perturbed_readout = rollout_from_state(
                model,
                y,
                perturbed_state,
                start_step=insert_step,
                end_step=readout_step,
            )
            insert_payload[str(readout_step)] = {
                "x_gain": float(
                    rms(perturbed_readout["x"] - clean_state["x"]).detach().cpu()
                    / max(denominator, 1e-12)
                ),
                "h_gain": float(
                    rms(perturbed_readout["h"] - clean_state["h"]).detach().cpu()
                    / max(denominator, 1e-12)
                ),
                "d_gain": float(
                    rms(perturbed_readout["d"] - clean_state["d"]).detach().cpu()
                    / max(denominator, 1e-12)
                ),
                "feedback_gain": float(
                    rms(perturbed_readout["sam_feedback"] - clean_state["sam_feedback"]).detach().cpu()
                    / max(denominator, 1e-12)
                ),
            }

        result[str(insert_step)] = insert_payload

    return {
        "epsilon": magnitude,
        "insert_steps": [int(step) for step in insert_steps],
        "readout_steps": [int(step) for step in readout_steps],
        "gain": result,
        "interpretation": (
            "Rows inject an RMS-normalized perturbation into h_t. Columns report "
            "its downstream gain at later readout depths. This is a trajectory "
            "memory diagnostic, not a full-system contraction proof."
        ),
    }


@torch.no_grad()
def evaluate_sample(
    model: torch.nn.Module,
    y: Tensor,
    target: Tensor,
    height: int,
    width: int,
    steps: list[int],
    perturbations: list[float],
    gain_settings: list[tuple[int, dict[str, Tensor]]],
    gain_epsilon: float,
    gain_probes: int,
    history_insert_steps: list[int],
    history_readout_steps: list[int],
    history_epsilon: float,
    run_history: bool,
) -> dict[str, Any]:
    max_steps = max(steps)
    clean = run_trajectory(model, y, num_steps=max_steps, reset="none")
    sample: dict[str, Any] = {
        "trajectory": trajectory_metrics(clean["trajectory"], target, height, width, steps),
        "hidden_ssm": hidden_ssm_statistics(clean["ssm_diagnostics"]),
        "field_alignment": field_alignment(
            clean["trajectory"],
            clean["dc_fields"],
            target,
            height,
            width,
        ),
        "update_diversity": update_diversity(clean["trajectory"], height, width),
    }

    ablation: dict[str, dict[str, dict[str, float]]] = {}
    for reset in RESET_MODES:
        ablated = run_trajectory(
            model,
            y,
            num_steps=max_steps,
            reset=reset,
            return_diagnostics=False,
            record_dc_field=False,
        )
        reset_payload: dict[str, dict[str, float]] = {}
        for step in steps:
            clean_prediction = clean["trajectory"][step][..., :height, :width]
            ablated_prediction = ablated["trajectory"][step][..., :height, :width]
            reset_payload[str(step)] = {
                "psnr": psnr(ablated_prediction, target),
                "ssim": ssim(ablated_prediction, target),
                "psnr_delta_vs_clean": psnr(ablated_prediction, target)
                - psnr(clean_prediction, target),
                "ssim_delta_vs_clean": ssim(ablated_prediction, target)
                - ssim(clean_prediction, target),
            }
        ablation[reset] = reset_payload
    sample["ablation"] = ablation

    state_gain = None
    increment_gain = None
    for step_index, base_state in gain_settings:
        sample_state_gain, sample_increment_gain = estimate_gain_matrices(
            model,
            y,
            base_state=base_state,
            step_index=step_index,
            magnitude=gain_epsilon,
            probes=gain_probes,
        )
        state_gain = (
            sample_state_gain
            if state_gain is None
            else torch.maximum(state_gain, sample_state_gain)
        )
        increment_gain = (
            sample_increment_gain
            if increment_gain is None
            else torch.maximum(increment_gain, sample_increment_gain)
        )
    sample["state_gain_matrix"] = state_gain
    sample["increment_gain_matrix"] = increment_gain

    final_clean = clean["trajectory"][max_steps][..., :height, :width]
    perturbation_results: dict[str, dict[str, float]] = {}
    for epsilon in perturbations:
        noise = random_rms_perturbation(y, epsilon)
        perturbed_y = (y + noise).clamp(0.0, 1.0)
        perturbed = run_trajectory(
            model,
            perturbed_y,
            num_steps=max_steps,
            reset="none",
            return_diagnostics=False,
            record_dc_field=False,
        )
        output_delta = perturbed["pred"][..., :height, :width] - final_clean
        input_delta = (perturbed_y - y)[..., :height, :width]
        perturbation_results[str(epsilon)] = {
            "input_rms": float(rms(input_delta).detach().cpu()),
            "output_rms": float(rms(output_delta).detach().cpu()),
            "empirical_gain": relative_rms(output_delta, input_delta),
        }
    sample["input_perturbation"] = perturbation_results

    if run_history:
        sample["hidden_perturbation_decay"] = hidden_perturbation_decay(
            model,
            y,
            clean,
            insert_steps=history_insert_steps,
            readout_steps=history_readout_steps,
            magnitude=history_epsilon,
        )
    else:
        sample["hidden_perturbation_decay"] = None

    return sample


def aggregate_numeric_dicts(dicts: list[dict[str, float]]) -> dict[str, float]:
    if not dicts:
        return {}
    keys = dicts[0].keys()
    return {key: mean([item[key] for item in dicts]) for key in keys}


def aggregate_nested_step_dict(
    results: list[dict[str, Any]],
    top_key: str,
) -> dict[str, dict[str, float]]:
    steps = results[0][top_key].keys()
    return {
        step: aggregate_numeric_dicts([result[top_key][step] for result in results])
        for step in steps
    }


def aggregate_ablation(results: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    payload: dict[str, dict[str, dict[str, float]]] = {}
    for reset in RESET_MODES:
        steps = results[0]["ablation"][reset].keys()
        payload[reset] = {
            step: aggregate_numeric_dicts(
                [result["ablation"][reset][step] for result in results]
            )
            for step in steps
        }
    return payload


def aggregate_hidden_ssm(
    results: list[dict[str, Any]],
    model: torch.nn.Module,
) -> dict[str, Any]:
    observed_mean = aggregate_numeric_dicts(
        [result["hidden_ssm"]["observed_mean"] for result in results]
    )
    hidden: dict[str, Any] = {"observed_mean": observed_mean}
    for field in ("a_bar_min", "a_bar_max", "b_bar_max", "delta_min", "delta_max"):
        values = [
            result["hidden_ssm"][field]
            for result in results
            if math.isfinite(result["hidden_ssm"][field])
        ]
        if field in {"a_bar_min", "delta_min"}:
            hidden["observed_" + field] = min(values) if values else None
        else:
            hidden["observed_" + field] = max(values) if values else None

    q_h = float(model.hidden_contraction_bound)
    input_gain_bound = finite_or_none(float(model.hidden_input_gain_bound))
    observed_a_bar_max = hidden.get("observed_a_bar_max")
    observed_b_bar_max = hidden.get("observed_b_bar_max")
    hidden["theoretical_frozen_input_contraction_bound"] = q_h
    hidden["theoretical_zoh_input_gain_bound"] = input_gain_bound
    hidden["contraction_bound_satisfied"] = (
        None if observed_a_bar_max is None else observed_a_bar_max <= q_h + 1e-6
    )
    hidden["input_gain_bound_satisfied"] = (
        None
        if observed_b_bar_max is None or input_gain_bound is None
        else observed_b_bar_max <= input_gain_bound + 1e-6
    )
    return hidden


def aggregate_field_alignment(results: list[dict[str, Any]]) -> dict[str, Any]:
    mean_payload = aggregate_numeric_dicts(
        [result["field_alignment"]["mean"] for result in results]
    )
    per_step: dict[str, dict[str, float]] = {}
    for step in results[0]["field_alignment"]["per_step"]:
        per_step[step] = aggregate_numeric_dicts(
            [result["field_alignment"]["per_step"][step] for result in results]
        )
    return {
        "mean": mean_payload,
        "per_step": per_step,
        "n_steps": results[0]["field_alignment"]["n_steps"],
        "sign_convention": (
            "field_gradient_cos = cos(g_k, x_k - x*); positive means g_k points "
            "like a supervised gradient. update_target_cos = cos(dx_k, x* - x_k); "
            "positive means the realized update moves toward the target."
        ),
    }


def aggregate_update_diversity(results: list[dict[str, Any]]) -> dict[str, Any]:
    adjacent_keys = results[0]["update_diversity"]["adjacent_update_cos"].keys()
    adjacent = {
        key: mean([
            result["update_diversity"]["adjacent_update_cos"][key]
            for result in results
        ])
        for key in adjacent_keys
    }
    return {
        "adjacent_update_cos": adjacent,
        "mean_adjacent_update_cos": mean([
            result["update_diversity"]["mean_adjacent_update_cos"]
            for result in results
        ]),
    }


def aggregate_gain_matrix(
    results: list[dict[str, Any]],
    key: str,
    row_labels: tuple[str, ...],
    epsilon: float,
    probes: int,
) -> dict[str, Any]:
    matrices = [result[key] for result in results if result[key] is not None]
    payload: dict[str, Any] = {
        "row_order": list(row_labels),
        "column_order": list(STATE_KEYS),
        "epsilon": epsilon,
        "probes_per_input": probes,
        "samples": len(matrices),
        "interpretation": (
            "Element [i][j] is the maximum observed random-direction gain from "
            "state block j to output block i. It is diagnostic, not certified."
        ),
    }
    if not matrices:
        return payload

    matrix = matrices[0]
    for extra in matrices[1:]:
        matrix = torch.maximum(matrix, extra)
    payload["matrix"] = matrix.detach().cpu().tolist()
    payload["row_max"] = matrix.max(dim=1).values.detach().cpu().tolist()
    payload["column_max"] = matrix.max(dim=0).values.detach().cpu().tolist()
    if matrix.shape[0] == matrix.shape[1]:
        payload["spectral_radius"] = spectral_radius(matrix)
    return payload


def aggregate_hidden_perturbation(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    histories = [
        result["hidden_perturbation_decay"]
        for result in results
        if result.get("hidden_perturbation_decay") is not None
    ]
    if not histories:
        return None

    first = histories[0]
    aggregated: dict[str, dict[str, dict[str, float]]] = {}
    for insert_step, readouts in first["gain"].items():
        aggregated[insert_step] = {}
        for readout_step in readouts:
            metrics = readouts[readout_step].keys()
            aggregated[insert_step][readout_step] = {
                metric: mean([
                    history["gain"][insert_step][readout_step][metric]
                    for history in histories
                    if insert_step in history["gain"]
                    and readout_step in history["gain"][insert_step]
                ])
                for metric in metrics
            }
    return {
        "epsilon": first["epsilon"],
        "insert_steps": first["insert_steps"],
        "readout_steps": first["readout_steps"],
        "samples": len(histories),
        "gain": aggregated,
        "interpretation": first["interpretation"],
    }


def aggregate(results: list[dict[str, Any]], model: torch.nn.Module, args: argparse.Namespace) -> dict[str, Any]:
    if not results:
        raise ValueError("No samples were evaluated.")
    return {
        "samples": len(results),
        "trajectory": aggregate_nested_step_dict(results, "trajectory"),
        "hidden_ssm": aggregate_hidden_ssm(results, model),
        "ablation": aggregate_ablation(results),
        "field_alignment": aggregate_field_alignment(results),
        "update_diversity": aggregate_update_diversity(results),
        "input_perturbation": {
            epsilon: aggregate_numeric_dicts([
                result["input_perturbation"][epsilon]
                for result in results
            ])
            for epsilon in results[0]["input_perturbation"]
        },
        "directional_state_gain": aggregate_gain_matrix(
            results,
            "state_gain_matrix",
            STATE_KEYS,
            args.gain_epsilon,
            args.gain_probes,
        ),
        "directional_increment_gain": aggregate_gain_matrix(
            results,
            "increment_gain_matrix",
            INCREMENT_KEYS,
            args.gain_epsilon,
            args.gain_probes,
        ),
        "hidden_perturbation_decay": aggregate_hidden_perturbation(results),
    }


def print_summary(results: dict[str, Any]) -> None:
    print("=" * 72)
    print("THEORY VALIDATION SUMMARY")
    print("=" * 72)

    print("\n[Prop 1 / Prop 5] Depth extrapolation and residual")
    print("step\tPSNR\tSSIM\trelative_step_rms")
    for step in sorted(int(key) for key in results["trajectory"]):
        row = results["trajectory"][str(step)]
        print(f"{step}\t{row['psnr']:.4f}\t{row['ssim']:.4f}\t{row['relative_step_rms']:.6f}")

    hidden = results["hidden_ssm"]
    print("\n[Prop 3] Hidden SSM frozen-input bounds")
    print(f"q_h theory bound              = {hidden['theoretical_frozen_input_contraction_bound']:.6f}")
    print(f"observed max A_bar            = {hidden['observed_a_bar_max']}")
    print(f"decay bound satisfied         = {hidden['contraction_bound_satisfied']}")
    print(f"input-gain bound              = {hidden['theoretical_zoh_input_gain_bound']}")
    print(f"observed max b_bar            = {hidden['observed_b_bar_max']}")
    print(f"input-gain bound satisfied    = {hidden['input_gain_bound_satisfied']}")

    final_step = str(max(int(key) for key in results["trajectory"]))
    print(f"\n[Prop 2 / Prop 3] State interventions at K={final_step}")
    print("mode        \tPSNR\tSSIM\tdPSNR\tdSSIM")
    for reset in RESET_MODES:
        row = results["ablation"][reset][final_step]
        print(
            f"{reset:12s}\t{row['psnr']:.4f}\t{row['ssim']:.4f}\t"
            f"{row['psnr_delta_vs_clean']:+.4f}\t{row['ssim_delta_vs_clean']:+.4f}"
        )

    field = results["field_alignment"]["mean"]
    print("\n[Prop 4] Pseudo-gradient / update alignment")
    print(f"mean energy drop              = {field['energy_drop']:+.8f}")
    print(f"mean cos(g, x-x*)             = {field['field_gradient_cos']:+.4f}")
    print(f"mean cos(-g, x*-x)            = {field['field_descent_cos']:+.4f}")
    print(f"mean cos(dx, x*-x)            = {field['update_target_cos']:+.4f}")
    print(f"mean signed progress          = {field['signed_progress']:+.6f}")
    print(f"mean PSNR gain per step       = {field['psnr_gain']:+.4f}")

    diversity = results["update_diversity"]
    print("\n[Prop 2] Update diversity")
    print(f"mean adjacent update cosine   = {diversity['mean_adjacent_update_cos']:+.4f}")

    print("\n[Prop 5 / Thm 1] Input perturbation")
    print("epsilon\tinput_rms\toutput_rms\tempirical_gain")
    for epsilon, row in results["input_perturbation"].items():
        print(f"{epsilon}\t{row['input_rms']:.6f}\t{row['output_rms']:.6f}\t{row['empirical_gain']:.4f}")

    state_gain = results["directional_state_gain"]
    print("\n[Thm 2] Directional state gain")
    if "spectral_radius" in state_gain:
        print(f"rho(M_state) diagnostic       = {state_gain['spectral_radius']:.6f}")
    else:
        print("not computed")

    increment_gain = results["directional_increment_gain"]
    print("\n[Additive update diagnostic] Directional increment gain")
    if "matrix" in increment_gain:
        print(f"row max                       = {increment_gain['row_max']}")
    else:
        print("not computed")

    history = results.get("hidden_perturbation_decay")
    print("\n[Prop 3] Hidden perturbation decay")
    if history is None:
        print("not computed")
    else:
        print(f"samples                       = {history['samples']}")
        for insert_step, readouts in history["gain"].items():
            values = ", ".join(
                f"{readout}:x_gain={payload['x_gain']:.4f}"
                for readout, payload in readouts.items()
            )
            print(f"insert h@{insert_step} -> {values}")

    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate optimization-time SSM theory with intervention diagnostics."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument(
        "--steps",
        type=parse_int_list,
        default=parse_int_list("0,1,2,4,6,8,12,16"),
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
    parser.add_argument(
        "--gain-steps",
        type=parse_int_list,
        default=None,
        help="Trajectory steps for state/increment gain. Default: {0, K_train-1, max_step-1}.",
    )
    parser.add_argument("--history-samples", type=int, default=8)
    parser.add_argument("--history-epsilon", type=float, default=0.001)
    parser.add_argument(
        "--history-insert-steps",
        type=parse_int_list,
        default=parse_int_list("0,1,2,4,6"),
    )
    parser.add_argument(
        "--history-readout-steps",
        type=parse_int_list,
        default=parse_int_list("8,12,16"),
    )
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
    if args.history_samples < 0:
        parser.error("--history-samples must be non-negative.")
    if args.history_epsilon <= 0.0:
        parser.error("--history-epsilon must be positive.")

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
    training_stages = int(config["model"].get("args", {}).get("stages", 0))
    if args.gain_steps is None:
        gain_steps = sorted({0, max(min(training_stages, max_steps) - 1, 0), max_steps - 1})
    else:
        gain_steps = args.gain_steps

    pad_multiple = int(config.get("train", {}).get("pad_multiple", 8))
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

            gain_settings: list[tuple[int, dict[str, Tensor]]] = []
            if sample_count < args.gain_samples:
                clean_for_gain = run_trajectory(
                    model,
                    y_padded,
                    num_steps=max_steps,
                    reset="none",
                    return_diagnostics=False,
                    record_dc_field=False,
                )
                for gain_step in gain_steps:
                    if 0 <= gain_step < len(clean_for_gain["trajectory"]):
                        gain_settings.append(
                            (
                                gain_step,
                                {
                                    "x": clean_for_gain["trajectory"][gain_step],
                                    "h": clean_for_gain["hidden_trajectory"][gain_step],
                                    "d": clean_for_gain["degradation_trajectory"][gain_step],
                                    "sam_feedback": clean_for_gain["feedback_trajectory"][gain_step],
                                },
                            )
                        )

            sample = evaluate_sample(
                model=model,
                y=y_padded,
                target=target,
                height=height,
                width=width,
                steps=args.steps,
                perturbations=args.perturbations,
                gain_settings=gain_settings,
                gain_epsilon=args.gain_epsilon,
                gain_probes=args.gain_probes,
                history_insert_steps=args.history_insert_steps,
                history_readout_steps=args.history_readout_steps,
                history_epsilon=args.history_epsilon,
                run_history=sample_count < args.history_samples,
            )
            per_sample.append(sample)
            sample_count += 1

    results = aggregate(per_sample, model, args)
    results.update(
        {
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
            "split": args.split,
            "seed": int(config.get("seed", 42)),
            "shared_stage": bool(config["model"].get("args", {}).get("shared_stage", False)),
            "training_stages": training_stages,
            "steps": args.steps,
            "gain_steps": gain_steps,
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

    output_path = (
        Path(args.output)
        if args.output
        else checkpoint_path.parent / f"theory_{args.split}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)

    print_summary(results)
    print(f"Saved diagnostics to {output_path}")


if __name__ == "__main__":
    main()
