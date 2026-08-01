"""Go/no-go experiment for a Lyapunov-shielded optimization-time SSM.

The experiment uses the smallest nontrivial SPD quadratic proposed in the
theory plan,

    u(x) = Q x,  Q = diag(mu, L),

and the DC-normalized one-pole ZOH realization

    h_next = a h + (1 - a) u(x)
    x_next = x - eta h_next.

For a fixed pole ``a`` the complete state ``s = (h, x)`` therefore evolves
linearly.  We first find the best fixed pole, construct a strict quadratic
Lyapunov certificate for it, and then project state-dependent pole proposals
onto the exact scalar shield

    V(M(a) s) <= rho_b**2 V(s).

The script deliberately distinguishes three questions:

1. Is the fixed baseline genuinely certified in the complete state?
2. Does the shield preserve that certified one-step rate?
3. Does a nonconstant safe selector actually outperform the best fixed pole?

The third item is empirical here.  It is tested both on optimization-style
initial states (zero memory) and through an estimated worst-case one-step
P-norm factor over the full state sphere.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigvalsh, solve_discrete_lyapunov
from scipy.optimize import differential_evolution, minimize_scalar


Array = NDArray[np.float64]


@dataclass(frozen=True)
class ExperimentConfig:
    mu: float = 1.0
    capital_l: float = 25.0
    eta: float = 0.2
    a_min: float = 0.02
    a_max: float = 0.95
    # With the canonical spectral factor 2/3 this gives the legible rational
    # certificate rho_b=7/10.
    certificate_margin: float = 1.0 / 30.0
    horizon: int = 60
    angle_samples: int = 721
    sphere_samples: int = 100_000
    seed: int = 7
    tolerance: float = 1e-8


def modal_matrix(a: float, eigenvalue: float, eta: float) -> Array:
    """Return the complete [h_i, e_i] transition for one Hessian mode."""

    return np.array(
        [
            [a, (1.0 - a) * eigenvalue],
            [-eta * a, 1.0 - eta * (1.0 - a) * eigenvalue],
        ],
        dtype=np.float64,
    )


def closed_loop_matrix(a: float, config: ExperimentConfig) -> Array:
    """Return M(a) in the interleaved state [h_mu,e_mu,h_L,e_L]."""

    low = modal_matrix(a, config.mu, config.eta)
    high = modal_matrix(a, config.capital_l, config.eta)
    matrix = np.zeros((4, 4), dtype=np.float64)
    matrix[:2, :2] = low
    matrix[2:, 2:] = high
    return matrix


def affine_matrix_parts(config: ExperimentConfig) -> tuple[Array, Array]:
    """Return M0,M1 such that M(a)=M0+a*M1 exactly."""

    matrix_0 = closed_loop_matrix(0.0, config)
    matrix_1 = closed_loop_matrix(1.0, config) - matrix_0
    return matrix_0, matrix_1


def spectral_radius(matrix: Array) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def fixed_factor(a: float, config: ExperimentConfig) -> float:
    return spectral_radius(closed_loop_matrix(a, config))


def find_best_fixed(config: ExperimentConfig) -> tuple[float, float]:
    """Find the fixed pole with globally minimal asymptotic spectral radius."""

    grid = np.linspace(config.a_min, config.a_max, 20_001)
    factors = np.array([fixed_factor(float(a), config) for a in grid])
    best_index = int(np.argmin(factors))
    left_index = max(0, best_index - 2)
    right_index = min(len(grid) - 1, best_index + 2)
    result = minimize_scalar(
        lambda value: fixed_factor(float(value), config),
        bounds=(float(grid[left_index]), float(grid[right_index])),
        method="bounded",
        options={"xatol": 1e-14},
    )
    candidates = [
        (float(grid[best_index]), float(factors[best_index])),
        (float(result.x), float(result.fun)),
        (config.a_min, fixed_factor(config.a_min, config)),
        (config.a_max, fixed_factor(config.a_max, config)),
    ]
    # In the canonical eta=1/sqrt(mu*L) setting, include the analytic
    # normalized-heavy-ball optimum.  Besides being exact, this avoids the
    # small eigensolver noise caused by the defective endpoint roots.
    expected_eta = 1.0 / math.sqrt(config.mu * config.capital_l)
    heavy_ball_a = (
        (math.sqrt(config.capital_l) - math.sqrt(config.mu))
        / (math.sqrt(config.capital_l) + math.sqrt(config.mu))
    ) ** 2
    if (
        math.isclose(config.eta, expected_eta, rel_tol=1e-12, abs_tol=1e-14)
        and config.a_min <= heavy_ball_a <= config.a_max
    ):
        candidates.append((heavy_ball_a, math.sqrt(heavy_ball_a)))
    return min(candidates, key=lambda item: item[1])


def construct_baseline_certificate(
    baseline_matrix: Array,
    spectral_factor: float,
    margin: float,
) -> tuple[float, Array, dict[str, float]]:
    """Construct P by a scaled discrete Lyapunov equation.

    For rho_b > spectral_radius(M_b), A=M_b/rho_b is Schur stable.  Solving

        A.T P A - P = -I

    gives M_b.T P M_b - rho_b**2 P = -rho_b**2 I.  We normalize P only to
    improve report readability; the inequality is unchanged up to scale.
    """

    rho_b = spectral_factor + margin
    if not spectral_factor < rho_b < 1.0:
        raise ValueError(
            "certificate_margin must give spectral_factor < rho_b < 1"
        )
    scaled = baseline_matrix / rho_b
    p_matrix = solve_discrete_lyapunov(scaled.T, np.eye(scaled.shape[0]))
    p_matrix = 0.5 * (p_matrix + p_matrix.T)
    p_matrix /= float(np.trace(p_matrix) / p_matrix.shape[0])

    p_eigenvalues = np.linalg.eigvalsh(p_matrix)
    residual = (
        baseline_matrix.T @ p_matrix @ baseline_matrix
        - rho_b**2 * p_matrix
    )
    residual = 0.5 * (residual + residual.T)
    induced_squared = eigvalsh(
        baseline_matrix.T @ p_matrix @ baseline_matrix,
        p_matrix,
    )
    diagnostics = {
        "p_min_eigenvalue": float(np.min(p_eigenvalues)),
        "p_max_eigenvalue": float(np.max(p_eigenvalues)),
        "p_condition_number": float(np.max(p_eigenvalues) / np.min(p_eigenvalues)),
        "lmi_max_eigenvalue": float(np.max(np.linalg.eigvalsh(residual))),
        "baseline_induced_p_factor": math.sqrt(float(np.max(induced_squared))),
    }
    return rho_b, p_matrix, diagnostics


def quadratic_coefficients(
    state: Array,
    p_matrix: Array,
    matrix_0: Array,
    matrix_1: Array,
    rhs: float = 0.0,
) -> tuple[float, float, float]:
    """Return A,B,C for V((M0+a*M1)s)-rhs = A*a^2+B*a+C."""

    y_0 = matrix_0 @ state
    y_1 = matrix_1 @ state
    coefficient_2 = float(y_1 @ p_matrix @ y_1)
    coefficient_1 = float(2.0 * y_0 @ p_matrix @ y_1)
    coefficient_0 = float(y_0 @ p_matrix @ y_0 - rhs)
    return coefficient_2, coefficient_1, coefficient_0


def feasible_interval(
    coefficients: tuple[float, float, float],
    lower: float,
    upper: float,
    tolerance: float = 1e-12,
) -> tuple[float, float] | None:
    """Intersect {a: A*a^2+B*a+C<=0} with [lower,upper]."""

    coefficient_2, coefficient_1, coefficient_0 = coefficients
    # The coefficients scale quadratically with the state.  An absolute unit
    # floor would incorrectly declare the entire selector interval feasible
    # late in a convergent rollout.  Use a relative scale and reserve the
    # all-zero shortcut for genuine floating-point underflow.
    scale = max(abs(coefficient_2), abs(coefficient_1), abs(coefficient_0))
    if scale <= np.finfo(np.float64).tiny:
        return lower, upper
    coefficient_2 /= scale
    coefficient_1 /= scale
    coefficient_0 /= scale
    eps = tolerance
    if abs(coefficient_2) <= eps:
        if abs(coefficient_1) <= eps:
            return (lower, upper) if coefficient_0 <= eps else None
        root = -coefficient_0 / coefficient_1
        if coefficient_1 > 0.0:
            candidate = (lower, min(upper, root))
        else:
            candidate = (max(lower, root), upper)
        return candidate if candidate[0] <= candidate[1] else None

    discriminant = coefficient_1**2 - 4.0 * coefficient_2 * coefficient_0
    if discriminant < -eps:
        # A is nonnegative by construction.  No roots means the quadratic is
        # positive everywhere unless roundoff made its minimum almost zero.
        minimizer = -coefficient_1 / (2.0 * coefficient_2)
        value = (
            coefficient_2 * minimizer**2
            + coefficient_1 * minimizer
            + coefficient_0
        )
        if value <= eps:
            clipped = float(np.clip(minimizer, lower, upper))
            return clipped, clipped
        return None
    root_radius = math.sqrt(max(discriminant, 0.0))
    stable_q = -0.5 * (
        coefficient_1 + math.copysign(root_radius, coefficient_1)
    )
    if abs(stable_q) <= np.finfo(float).tiny:
        root_1 = root_2 = -coefficient_1 / (2.0 * coefficient_2)
    else:
        root_1 = stable_q / coefficient_2
        root_2 = coefficient_0 / stable_q
        root_1, root_2 = min(root_1, root_2), max(root_1, root_2)
    candidate = (max(lower, root_1), min(upper, root_2))
    return candidate if candidate[0] <= candidate[1] else None


def project_to_shield(
    proposal: float,
    state: Array,
    p_matrix: Array,
    rho_b: float,
    baseline_a: float,
    config: ExperimentConfig,
    matrix_0: Array,
    matrix_1: Array,
    *,
    dominate_baseline_step: bool = False,
) -> tuple[float, tuple[float, float], bool]:
    """Project a scalar proposal onto the exact convex Lyapunov shield."""

    state_energy = float(state @ p_matrix @ state)
    rhs_energy = rho_b**2 * state_energy
    if dominate_baseline_step:
        baseline_next = (matrix_0 + baseline_a * matrix_1) @ state
        rhs_energy = min(
            rhs_energy, float(baseline_next @ p_matrix @ baseline_next)
        )
    coefficients = quadratic_coefficients(
        state,
        p_matrix,
        matrix_0,
        matrix_1,
        rhs=rhs_energy,
    )
    interval = feasible_interval(coefficients, config.a_min, config.a_max)
    used_fallback = False
    if interval is None:
        # The baseline is analytically feasible.  Reaching this branch means
        # floating-point loss at a nearly zero state; retain safety by using it.
        interval = (baseline_a, baseline_a)
        used_fallback = True
    selected = float(np.clip(proposal, interval[0], interval[1]))
    selected_next = (matrix_0 + selected * matrix_1) @ state
    selected_energy = float(selected_next @ p_matrix @ selected_next)
    relative_tolerance = 5e-11 * max(
        abs(rhs_energy), abs(selected_energy), np.finfo(float).tiny
    )
    if selected_energy > rhs_energy + relative_tolerance:
        baseline_next = (matrix_0 + baseline_a * matrix_1) @ state
        baseline_energy = float(baseline_next @ p_matrix @ baseline_next)
        if baseline_energy > rhs_energy + 10.0 * relative_tolerance:
            raise RuntimeError("Numerical shield lost its analytically feasible baseline")
        selected = baseline_a
        interval = (baseline_a, baseline_a)
        used_fallback = True
    return selected, interval, used_fallback


def p_greedy_proposal(
    state: Array,
    p_matrix: Array,
    matrix_0: Array,
    matrix_1: Array,
    config: ExperimentConfig,
) -> float:
    """Minimize the next complete-state P energy before shielding."""

    coefficient_2, coefficient_1, _ = quadratic_coefficients(
        state, p_matrix, matrix_0, matrix_1
    )
    if coefficient_2 <= np.finfo(np.float64).tiny:
        return config.a_min
    return float(
        np.clip(
            -coefficient_1 / (2.0 * coefficient_2),
            config.a_min,
            config.a_max,
        )
    )


def residual_greedy_proposal(
    state: Array,
    matrix_0: Array,
    matrix_1: Array,
    config: ExperimentConfig,
) -> float:
    """Minimize ||Q e_next||_2 before applying the Lyapunov shield."""

    residual_map = np.array(
        [
            [0.0, config.mu, 0.0, 0.0],
            [0.0, 0.0, 0.0, config.capital_l],
        ]
    )
    y_0 = residual_map @ matrix_0 @ state
    y_1 = residual_map @ matrix_1 @ state
    denominator = float(y_1 @ y_1)
    if denominator <= np.finfo(np.float64).tiny:
        return config.a_min
    proposal = -float(y_0 @ y_1) / denominator
    return float(np.clip(proposal, config.a_min, config.a_max))


def state_from_error(error: Array) -> Array:
    """Create [h_mu,e_mu,h_L,e_L] with the standard zero-memory start."""

    return np.array([0.0, error[0], 0.0, error[1]], dtype=np.float64)


def error_from_state(state: Array) -> Array:
    return state[[1, 3]]


def residual_from_state(state: Array, config: ExperimentConfig) -> Array:
    error = error_from_state(state)
    return np.array([config.mu * error[0], config.capital_l * error[1]])


def run_trajectory(
    initial_state: Array,
    config: ExperimentConfig,
    policy_name: str,
    baseline_a: float,
    rho_b: float,
    p_matrix: Array,
    matrix_0: Array,
    matrix_1: Array,
) -> dict[str, Array | int]:
    """Roll out a fixed or shielded selector policy."""

    state = initial_state.copy()
    states = [state.copy()]
    poles: list[float] = []
    proposals: list[float] = []
    shield_lower: list[float] = []
    shield_upper: list[float] = []
    contractions: list[float] = []
    baseline_step_ratios: list[float] = []
    fallback_count = 0

    for _ in range(config.horizon):
        if policy_name == "fixed":
            proposal = baseline_a
            selected = baseline_a
            interval = (baseline_a, baseline_a)
            used_fallback = False
        elif policy_name == "p_greedy":
            proposal = p_greedy_proposal(
                state, p_matrix, matrix_0, matrix_1, config
            )
            selected, interval, used_fallback = project_to_shield(
                proposal,
                state,
                p_matrix,
                rho_b,
                baseline_a,
                config,
                matrix_0,
                matrix_1,
            )
        elif policy_name == "residual_greedy":
            proposal = residual_greedy_proposal(
                state, matrix_0, matrix_1, config
            )
            selected, interval, used_fallback = project_to_shield(
                proposal,
                state,
                p_matrix,
                rho_b,
                baseline_a,
                config,
                matrix_0,
                matrix_1,
            )
        elif policy_name == "residual_dominance":
            proposal = residual_greedy_proposal(
                state, matrix_0, matrix_1, config
            )
            selected, interval, used_fallback = project_to_shield(
                proposal,
                state,
                p_matrix,
                rho_b,
                baseline_a,
                config,
                matrix_0,
                matrix_1,
                dominate_baseline_step=True,
            )
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        next_state = (matrix_0 + selected * matrix_1) @ state
        energy = float(state @ p_matrix @ state)
        next_energy = float(next_state @ p_matrix @ next_state)
        baseline_next = (matrix_0 + baseline_a * matrix_1) @ state
        baseline_next_energy = float(baseline_next @ p_matrix @ baseline_next)
        contraction = (
            math.sqrt(max(next_energy, 0.0) / energy)
            if energy > np.finfo(np.float64).tiny
            else 0.0
        )
        proposals.append(proposal)
        poles.append(selected)
        shield_lower.append(interval[0])
        shield_upper.append(interval[1])
        contractions.append(contraction)
        baseline_step_ratios.append(
            next_energy / baseline_next_energy
            if baseline_next_energy > np.finfo(np.float64).tiny
            else 1.0
        )
        fallback_count += int(used_fallback)
        state = next_state
        states.append(state.copy())

    return {
        "states": np.stack(states),
        "poles": np.asarray(poles),
        "proposals": np.asarray(proposals),
        "shield_lower": np.asarray(shield_lower),
        "shield_upper": np.asarray(shield_upper),
        "contractions": np.asarray(contractions),
        "baseline_step_ratios": np.asarray(baseline_step_ratios),
        "fallback_count": fallback_count,
    }


def first_tolerance_iteration(values: Array, relative_tolerance: float) -> int | None:
    threshold = relative_tolerance * max(float(values[0]), np.finfo(float).tiny)
    matches = np.flatnonzero(values <= threshold)
    return int(matches[0]) if len(matches) else None


def fixed_zero_memory_error_curves(
    a: float,
    config: ExperimentConfig,
    angles: Array,
) -> Array:
    """Return [direction,step] error norms for a fixed pole and h0=0."""

    modal_coefficients = []
    for eigenvalue in (config.mu, config.capital_l):
        state = np.array([0.0, 1.0])
        matrix = modal_matrix(a, eigenvalue, config.eta)
        coefficients = []
        for _ in range(config.horizon + 1):
            coefficients.append(float(state[1]))
            state = matrix @ state
        modal_coefficients.append(np.asarray(coefficients))
    cosines = np.cos(angles)[:, None]
    sines = np.sin(angles)[:, None]
    return np.sqrt(
        (cosines * modal_coefficients[0][None, :]) ** 2
        + (sines * modal_coefficients[1][None, :]) ** 2
    )


def summarize_fixed_candidate(
    a: float,
    config: ExperimentConfig,
    angles: Array,
) -> dict[str, float]:
    curves = fixed_zero_memory_error_curves(a, config, angles)
    terminal = curves[:, -1]
    iterations = np.array(
        [
            config.horizon + 1
            if (value := first_tolerance_iteration(curve, config.tolerance)) is None
            else value
            for curve in curves
        ]
    )
    return {
        "a": a,
        "terminal_geometric_mean": float(
            np.exp(np.mean(np.log(np.maximum(terminal, np.finfo(float).tiny))))
        ),
        "terminal_mean": float(np.mean(terminal)),
        "terminal_max": float(np.max(terminal)),
        "mean_iterations_to_tolerance": float(np.mean(iterations)),
        "median_iterations_to_tolerance": float(np.median(iterations)),
        "tolerance_success_fraction": float(np.mean(iterations <= config.horizon)),
    }


def find_matched_fixed_benchmarks(config: ExperimentConfig) -> dict[str, object]:
    """Tune fixed poles for the same terminal and hitting-time protocols.

    The asymptotic optimum a=4/9 is defective at the endpoint modes.  Comparing
    only against it at a chosen finite horizon can create a false adaptive win,
    so we also tune fixed selectors for the actual evaluation metrics.
    """

    angles = np.linspace(0.0, 2.0 * np.pi, config.angle_samples, endpoint=False)

    def terminal_worst(a: float) -> float:
        coefficients = []
        for eigenvalue in (config.mu, config.capital_l):
            matrix = modal_matrix(a, eigenvalue, config.eta)
            coefficients.append(
                abs(float(np.linalg.matrix_power(matrix, config.horizon)[1, 1]))
            )
        return max(coefficients)

    def terminal_geometric_mean(a: float) -> float:
        curves = fixed_zero_memory_error_curves(a, config, angles)
        terminal = curves[:, -1]
        return float(
            np.exp(np.mean(np.log(np.maximum(terminal, np.finfo(float).tiny))))
        )

    terminal_grid = np.linspace(config.a_min, config.a_max, 20_001)
    terminal_values = np.array([terminal_worst(float(a)) for a in terminal_grid])
    terminal_index = int(np.argmin(terminal_values))
    left = float(terminal_grid[max(0, terminal_index - 2)])
    right = float(terminal_grid[min(len(terminal_grid) - 1, terminal_index + 2)])
    terminal_refined = minimize_scalar(
        terminal_worst,
        bounds=(left, right),
        method="bounded",
        options={"xatol": 1e-15},
    )
    terminal_a = min(
        (float(terminal_grid[terminal_index]), float(terminal_values[terminal_index])),
        (float(terminal_refined.x), float(terminal_refined.fun)),
        key=lambda item: item[1],
    )[0]

    geometric_values = np.array(
        [terminal_geometric_mean(float(a)) for a in terminal_grid]
    )
    geometric_index = int(np.argmin(geometric_values))
    geometric_left = float(terminal_grid[max(0, geometric_index - 2)])
    geometric_right = float(
        terminal_grid[min(len(terminal_grid) - 1, geometric_index + 2)]
    )
    geometric_refined = minimize_scalar(
        terminal_geometric_mean,
        bounds=(geometric_left, geometric_right),
        method="bounded",
        options={"xatol": 1e-15},
    )
    terminal_geometric_a = min(
        (
            float(terminal_grid[geometric_index]),
            float(geometric_values[geometric_index]),
        ),
        (float(geometric_refined.x), float(geometric_refined.fun)),
        key=lambda item: item[1],
    )[0]

    def mean_hitting_time(a: float) -> float:
        curves = fixed_zero_memory_error_curves(a, config, angles)
        below = curves <= config.tolerance * curves[:, [0]]
        has_hit = np.any(below, axis=1)
        first = np.argmax(below, axis=1)
        return float(np.mean(np.where(has_hit, first, config.horizon + 1)))

    coarse_grid = np.linspace(config.a_min, config.a_max, 2_001)
    coarse_values = np.array([mean_hitting_time(float(a)) for a in coarse_grid])
    coarse_index = int(np.argmin(coarse_values))
    coarse_step = float(coarse_grid[1] - coarse_grid[0])
    fine_left = max(config.a_min, float(coarse_grid[coarse_index]) - 2 * coarse_step)
    fine_right = min(config.a_max, float(coarse_grid[coarse_index]) + 2 * coarse_step)
    fine_grid = np.linspace(fine_left, fine_right, 4_001)
    fine_values = np.array([mean_hitting_time(float(a)) for a in fine_grid])
    tolerance_a = float(fine_grid[int(np.argmin(fine_values))])

    return {
        "warning": (
            "These are protocol-matched fixed comparators.  The terminal-tuned "
            "selector can exploit cancellation at the chosen horizon and is "
            "not an asymptotic-rate comparator."
        ),
        "terminal_worst_case_tuned": summarize_fixed_candidate(
            terminal_a, config, angles
        ),
        "terminal_geometric_mean_tuned": summarize_fixed_candidate(
            terminal_geometric_a, config, angles
        ),
        "mean_tolerance_time_tuned": summarize_fixed_candidate(
            tolerance_a, config, angles
        ),
    }


def summarize_angle_suite(
    config: ExperimentConfig,
    policies: tuple[str, ...],
    baseline_a: float,
    rho_b: float,
    p_matrix: Array,
    matrix_0: Array,
    matrix_1: Array,
) -> tuple[dict[str, object], dict[str, dict[str, Array | int]]]:
    """Evaluate zero-memory starts over all directions in the error plane."""

    angles = np.linspace(0.0, 2.0 * np.pi, config.angle_samples, endpoint=False)
    horizon_indices = sorted(
        {
            min(config.horizon, index)
            for index in (5, 10, 20, 40, config.horizon)
        }
    )
    trajectories_by_policy: dict[str, list[dict[str, Array | int]]] = {
        policy: [] for policy in policies
    }
    representative: dict[str, dict[str, Array | int]] = {}

    for angle_index, angle in enumerate(angles):
        initial_error = np.array([math.cos(angle), math.sin(angle)])
        initial_state = state_from_error(initial_error)
        for policy in policies:
            trajectory = run_trajectory(
                initial_state,
                config,
                policy,
                baseline_a,
                rho_b,
                p_matrix,
                matrix_0,
                matrix_1,
            )
            trajectories_by_policy[policy].append(trajectory)
            if angle_index == config.angle_samples // 8:
                representative[policy] = trajectory

    payload: dict[str, object] = {
        "angle_count": int(len(angles)),
        "horizons": horizon_indices,
        "fixed_comparator_scope": (
            "fixed means the asymptotic-spectral-radius optimum a_b, not a "
            "selector retuned for the finite evaluation horizon"
        ),
        "policies": {},
        "pairwise_vs_fixed": {},
    }
    fixed_terminal_errors: Array | None = None
    fixed_terminal_residuals: Array | None = None
    fixed_iterations: Array | None = None

    for policy in policies:
        trajectories = trajectories_by_policy[policy]
        error_curves = np.stack(
            [
                np.linalg.norm(
                    np.asarray(trajectory["states"])[:, [1, 3]], axis=1
                )
                for trajectory in trajectories
            ]
        )
        residual_curves = np.stack(
            [
                np.linalg.norm(
                    np.asarray(trajectory["states"])
                    @ np.diag([0.0, config.mu, 0.0, config.capital_l]),
                    axis=1,
                )
                for trajectory in trajectories
            ]
        )
        p_energy_curves = np.stack(
            [
                np.einsum(
                    "bi,ij,bj->b",
                    np.asarray(trajectory["states"]),
                    p_matrix,
                    np.asarray(trajectory["states"]),
                )
                for trajectory in trajectories
            ]
        )
        active_pole_chunks: list[Array] = []
        per_trajectory_temporal_std: list[float] = []
        per_trajectory_temporal_range: list[float] = []
        effective_action_chunks: list[Array] = []
        for trajectory, error_curve in zip(trajectories, error_curves, strict=True):
            active = error_curve[:-1] > config.tolerance * error_curve[0]
            poles = np.asarray(trajectory["poles"])
            if np.any(active):
                active_poles = poles[active]
                active_pole_chunks.append(active_poles)
                per_trajectory_temporal_std.append(float(np.std(active_poles)))
                per_trajectory_temporal_range.append(
                    float(np.max(active_poles) - np.min(active_poles))
                )
                active_states = np.asarray(trajectory["states"])[:-1][active]
                selector_effect = np.abs(active_poles - baseline_a) * np.linalg.norm(
                    active_states @ matrix_1.T, axis=1
                )
                state_scale = np.linalg.norm(active_states, axis=1)
                effective_action_chunks.append(
                    selector_effect / np.maximum(state_scale, np.finfo(float).tiny)
                )
        pole_values = (
            np.concatenate(active_pole_chunks)
            if active_pole_chunks
            else np.array([baseline_a])
        )
        effective_actions = (
            np.concatenate(effective_action_chunks)
            if effective_action_chunks
            else np.array([0.0])
        )
        contractions = np.concatenate(
            [np.asarray(trajectory["contractions"]) for trajectory in trajectories]
        )
        baseline_step_ratios = np.concatenate(
            [
                np.asarray(trajectory["baseline_step_ratios"])
                for trajectory in trajectories
            ]
        )
        iteration_values = np.array(
            [
                config.horizon + 1
                if (value := first_tolerance_iteration(curve, config.tolerance)) is None
                else value
                for curve in error_curves
            ],
            dtype=np.int64,
        )
        policy_payload = {
            "error_norm": {
                str(index): {
                    "mean": float(np.mean(error_curves[:, index])),
                    "median": float(np.median(error_curves[:, index])),
                    "max": float(np.max(error_curves[:, index])),
                    "geometric_mean": float(
                        np.exp(
                            np.mean(
                                np.log(
                                    np.maximum(
                                        error_curves[:, index], np.finfo(float).tiny
                                    )
                                )
                            )
                        )
                    ),
                }
                for index in horizon_indices
            },
            "residual_norm": {
                str(index): {
                    "mean": float(np.mean(residual_curves[:, index])),
                    "median": float(np.median(residual_curves[:, index])),
                    "max": float(np.max(residual_curves[:, index])),
                }
                for index in horizon_indices
            },
            "p_energy": {
                str(index): {
                    "mean": float(np.mean(p_energy_curves[:, index])),
                    "max": float(np.max(p_energy_curves[:, index])),
                }
                for index in horizon_indices
            },
            "iterations_to_relative_error_tolerance": {
                "tolerance": config.tolerance,
                "mean_with_censoring": float(np.mean(iteration_values)),
                "median_with_censoring": float(np.median(iteration_values)),
                "success_fraction": float(np.mean(iteration_values <= config.horizon)),
            },
            "selector": {
                "min": float(np.min(pole_values)),
                "max": float(np.max(pole_values)),
                "mean": float(np.mean(pole_values)),
                "std": float(np.std(pole_values)),
                "fraction_away_from_baseline": float(
                    np.mean(np.abs(pole_values - baseline_a) > 1e-6)
                ),
                "fraction_at_selector_boundary": float(
                    np.mean(
                        (np.abs(pole_values - config.a_min) < 1e-8)
                        | (np.abs(pole_values - config.a_max) < 1e-8)
                    )
                ),
                "mean_within_trajectory_temporal_std": float(
                    np.mean(per_trajectory_temporal_std)
                    if per_trajectory_temporal_std
                    else 0.0
                ),
                "median_within_trajectory_temporal_range": float(
                    np.median(per_trajectory_temporal_range)
                    if per_trajectory_temporal_range
                    else 0.0
                ),
                "fraction_of_trajectories_temporally_nonconstant": float(
                    np.mean(np.asarray(per_trajectory_temporal_std) > 1e-3)
                    if per_trajectory_temporal_std
                    else 0.0
                ),
                "median_normalized_effective_action": float(
                    np.median(effective_actions)
                ),
                "fraction_with_effective_action_above_1e-6": float(
                    np.mean(effective_actions > 1e-6)
                ),
            },
            "shield": {
                "max_observed_p_contraction": float(np.max(contractions)),
                "max_rate_violation": float(np.max(contractions - rho_b)),
                "max_actual_baseline_step_energy_ratio": float(
                    np.max(baseline_step_ratios)
                ),
                "fraction_strictly_better_than_actual_baseline_step": float(
                    np.mean(baseline_step_ratios < 1.0 - 1e-10)
                ),
                "fallback_count": int(
                    sum(int(trajectory["fallback_count"]) for trajectory in trajectories)
                ),
            },
        }
        payload["policies"][policy] = policy_payload

        terminal_errors = error_curves[:, -1]
        terminal_residuals = residual_curves[:, -1]
        if policy == "fixed":
            fixed_terminal_errors = terminal_errors
            fixed_terminal_residuals = terminal_residuals
            fixed_iterations = iteration_values
        else:
            assert fixed_terminal_errors is not None
            assert fixed_terminal_residuals is not None
            assert fixed_iterations is not None
            tiny = np.finfo(float).tiny
            payload["pairwise_vs_fixed"][policy] = {
                "terminal_error_ratio": {
                    "geometric_mean": float(
                        np.exp(
                            np.mean(
                                np.log(
                                    np.maximum(terminal_errors, tiny)
                                    / np.maximum(fixed_terminal_errors, tiny)
                                )
                            )
                        )
                    ),
                    "median": float(
                        np.median(
                            terminal_errors / np.maximum(fixed_terminal_errors, tiny)
                        )
                    ),
                    "max": float(
                        np.max(
                            terminal_errors / np.maximum(fixed_terminal_errors, tiny)
                        )
                    ),
                    "win_fraction": float(
                        np.mean(terminal_errors < fixed_terminal_errors)
                    ),
                },
                "terminal_residual_ratio": {
                    "geometric_mean": float(
                        np.exp(
                            np.mean(
                                np.log(
                                    np.maximum(terminal_residuals, tiny)
                                    / np.maximum(fixed_terminal_residuals, tiny)
                                )
                            )
                        )
                    ),
                    "median": float(
                        np.median(
                            terminal_residuals
                            / np.maximum(fixed_terminal_residuals, tiny)
                        )
                    ),
                    "max": float(
                        np.max(
                            terminal_residuals
                            / np.maximum(fixed_terminal_residuals, tiny)
                        )
                    ),
                    "win_fraction": float(
                        np.mean(terminal_residuals < fixed_terminal_residuals)
                    ),
                },
                "iteration_saving": {
                    "mean": float(np.mean(fixed_iterations - iteration_values)),
                    "median": float(np.median(fixed_iterations - iteration_values)),
                    "strictly_faster_fraction": float(
                        np.mean(iteration_values < fixed_iterations)
                    ),
                },
            }

    return payload, representative


def greedy_ratio_for_state(
    state: Array,
    p_matrix: Array,
    matrix_0: Array,
    matrix_1: Array,
    config: ExperimentConfig,
) -> tuple[float, float]:
    denominator = float(state @ p_matrix @ state)
    if denominator <= np.finfo(float).tiny:
        return 0.0, config.a_min
    proposal = p_greedy_proposal(state, p_matrix, matrix_0, matrix_1, config)
    next_state = (matrix_0 + proposal * matrix_1) @ state
    ratio = math.sqrt(float(next_state @ p_matrix @ next_state) / denominator)
    return ratio, proposal


def estimate_full_state_greedy_factor(
    config: ExperimentConfig,
    p_matrix: Array,
    matrix_0: Array,
    matrix_1: Array,
) -> dict[str, float | list[float]]:
    """Estimate sup_s min_a ||M(a)s||_P/||s||_P on the 4-D sphere."""

    rng = np.random.default_rng(config.seed)
    batch_size = 20_000
    remaining = config.sphere_samples
    best_ratio = -math.inf
    best_state = np.zeros(4)
    best_a = config.a_min
    while remaining > 0:
        count = min(batch_size, remaining)
        states = rng.normal(size=(count, 4))
        states /= np.linalg.norm(states, axis=1, keepdims=True)
        for state in states:
            ratio, selected = greedy_ratio_for_state(
                state, p_matrix, matrix_0, matrix_1, config
            )
            if ratio > best_ratio:
                best_ratio = ratio
                best_state = state.copy()
                best_a = selected
        remaining -= count

    def sphere_state(angles: Array) -> Array:
        theta_1, theta_2, theta_3 = angles
        return np.array(
            [
                math.cos(theta_1),
                math.sin(theta_1) * math.cos(theta_2),
                math.sin(theta_1) * math.sin(theta_2) * math.cos(theta_3),
                math.sin(theta_1) * math.sin(theta_2) * math.sin(theta_3),
            ]
        )

    def objective(angles: Array) -> float:
        ratio, _ = greedy_ratio_for_state(
            sphere_state(angles), p_matrix, matrix_0, matrix_1, config
        )
        return -ratio

    result = differential_evolution(
        objective,
        bounds=((0.0, math.pi), (0.0, math.pi), (0.0, 2.0 * math.pi)),
        seed=config.seed,
        tol=1e-10,
        polish=True,
        workers=1,
        updating="immediate",
    )
    optimized_state = sphere_state(result.x)
    optimized_ratio, optimized_a = greedy_ratio_for_state(
        optimized_state, p_matrix, matrix_0, matrix_1, config
    )
    if optimized_ratio > best_ratio:
        best_ratio = optimized_ratio
        best_state = optimized_state
        best_a = optimized_a

    return {
        "estimated_factor": float(best_ratio),
        "maximizing_state_euclidean_unit": best_state.tolist(),
        "selected_a_at_maximizer": float(best_a),
        "random_sphere_samples": config.sphere_samples,
        "differential_evolution_success": bool(result.success),
    }


def run_negative_controls(
    config: ExperimentConfig,
    p_matrix: Array,
    matrix_0: Array,
    matrix_1: Array,
) -> dict[str, object]:
    """Show why the broad proposal box is not an arbitrary-switching claim."""

    initial = state_from_error(np.ones(2) / math.sqrt(2.0))

    def rollout(selector: Callable[[Array, int], float]) -> dict[str, float]:
        state = initial.copy()
        initial_error = float(np.linalg.norm(error_from_state(state)))
        maximum_error = initial_error
        maximum_p_contraction = 0.0
        for step in range(config.horizon):
            selected = selector(state, step)
            next_state = (matrix_0 + selected * matrix_1) @ state
            state_energy = float(state @ p_matrix @ state)
            next_energy = float(next_state @ p_matrix @ next_state)
            if state_energy > np.finfo(float).tiny:
                maximum_p_contraction = max(
                    maximum_p_contraction,
                    math.sqrt(max(next_energy, 0.0) / state_energy),
                )
            maximum_error = max(
                maximum_error, float(np.linalg.norm(error_from_state(next_state)))
            )
            state = next_state
        return {
            "terminal_error_norm": float(np.linalg.norm(error_from_state(state))),
            "maximum_error_norm": maximum_error,
            "maximum_p_contraction": maximum_p_contraction,
        }

    minimum_matrix = matrix_0 + config.a_min * matrix_1
    maximum_matrix = matrix_0 + config.a_max * matrix_1
    return {
        "purpose": (
            "These are negative controls, not candidate policies.  They show "
            "that the wide proposal box requires the statewise shield."
        ),
        "endpoint_spectral_factors": {
            "a_min": spectral_radius(minimum_matrix),
            "a_max": spectral_radius(maximum_matrix),
        },
        "alternating_endpoint_per_step_spectral_factor": math.sqrt(
            spectral_radius(maximum_matrix @ minimum_matrix)
        ),
        "rollouts_from_equal_modal_error": {
            "always_a_min": rollout(lambda _state, _step: config.a_min),
            "always_a_max": rollout(lambda _state, _step: config.a_max),
            "alternating_endpoints": rollout(
                lambda _state, step: config.a_min if step % 2 == 0 else config.a_max
            ),
            "unshielded_residual_greedy": rollout(
                lambda state, _step: residual_greedy_proposal(
                    state, matrix_0, matrix_1, config
                )
            ),
        },
    }


def run_modal_gauge_sensitivity(
    config: ExperimentConfig,
    baseline_a: float,
    rho_b: float,
    p_matrix: Array,
    matrix_0: Array,
    matrix_1: Array,
) -> dict[str, object]:
    """Audit the arbitrary relative scaling of the two modal P blocks."""

    audit_config = replace(config, angle_samples=min(config.angle_samples, 181))
    rows = []
    for slow_mode_scale in (1e-8, 1e-4, 1.0, 1e4, 1e8):
        scaled_p = p_matrix.copy()
        scaled_p[:2, :2] *= slow_mode_scale
        scaled_p /= float(np.trace(scaled_p) / scaled_p.shape[0])
        suite, _ = summarize_angle_suite(
            audit_config,
            ("fixed", "p_greedy", "residual_greedy", "residual_dominance"),
            baseline_a,
            rho_b,
            scaled_p,
            matrix_0,
            matrix_1,
        )
        row: dict[str, object] = {"slow_mode_p_scale": slow_mode_scale}
        for policy in ("p_greedy", "residual_greedy", "residual_dominance"):
            row[policy] = {
                "terminal_geometric_ratio_vs_asymptotic_fixed": suite[
                    "pairwise_vs_fixed"
                ][policy]["terminal_error_ratio"]["geometric_mean"],
                "terminal_win_fraction_vs_asymptotic_fixed": suite[
                    "pairwise_vs_fixed"
                ][policy]["terminal_error_ratio"]["win_fraction"],
                "selector_std": suite["policies"][policy]["selector"]["std"],
                "max_rate_violation": suite["policies"][policy]["shield"][
                    "max_rate_violation"
                ],
            }
        rows.append(row)
    return {
        "warning": (
            "Every positive relative block scaling preserves the fixed-baseline "
            "LMI, but it changes a shared selector and its shield.  Shared-pole "
            "performance is therefore metric-design dependent."
        ),
        "angle_samples": audit_config.angle_samples,
        "rows": rows,
    }


def verify_transient_factorization(
    config: ExperimentConfig,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Numerically verify q_next=a*q-(u_next-u), p=u+a*q."""

    maximum_q_error = 0.0
    maximum_p_error = 0.0
    for _ in range(1000):
        state = rng.normal(size=4)
        a = float(rng.uniform(config.a_min, config.a_max))
        matrix = closed_loop_matrix(a, config)
        next_state = matrix @ state
        h = state[[0, 2]]
        error = state[[1, 3]]
        next_h = next_state[[0, 2]]
        next_error = next_state[[1, 3]]
        q_matrix = np.diag([config.mu, config.capital_l])
        innovation = q_matrix @ error
        next_innovation = q_matrix @ next_error
        transient = h - innovation
        next_transient = next_h - next_innovation
        direction = next_h
        q_rhs = a * transient - (next_innovation - innovation)
        p_rhs = innovation + a * transient
        maximum_q_error = max(
            maximum_q_error, float(np.linalg.norm(next_transient - q_rhs))
        )
        maximum_p_error = max(
            maximum_p_error, float(np.linalg.norm(direction - p_rhs))
        )
    return {
        "max_q_recurrence_absolute_error": maximum_q_error,
        "max_direction_factorization_absolute_error": maximum_p_error,
    }


def exact_rational_certificate_witness(
    config: ExperimentConfig,
    baseline_a: float,
    rho_b: float,
) -> dict[str, object]:
    """Build an exact rational fixed-baseline witness when SymPy is present.

    The numerical P used by the shield is already verified by eigenvalues.
    This second construction removes floating-point ambiguity for the paper's
    canonical Q=diag(1,25) example.  It solves the same scaled Lyapunov
    equation over the rationals, mode by mode.
    """

    try:
        import sympy as sp
    except ImportError:
        return {"available": False, "reason": "sympy is not installed"}

    rational_a = sp.Rational(str(baseline_a)).limit_denominator(1_000_000)
    rational_eta = sp.Rational(str(config.eta)).limit_denominator(1_000_000)
    rational_rho = sp.Rational(str(rho_b)).limit_denominator(1_000_000)
    rational_eigenvalues = [
        sp.Rational(str(config.mu)).limit_denominator(1_000_000),
        sp.Rational(str(config.capital_l)).limit_denominator(1_000_000),
    ]
    blocks = []
    positivity = []
    residuals = []
    p_11, p_12, p_22 = sp.symbols("p_11 p_12 p_22")
    symbolic_p = sp.Matrix([[p_11, p_12], [p_12, p_22]])
    for eigenvalue in rational_eigenvalues:
        matrix = sp.Matrix(
            [
                [rational_a, (1 - rational_a) * eigenvalue],
                [
                    -rational_eta * rational_a,
                    1 - rational_eta * (1 - rational_a) * eigenvalue,
                ],
            ]
        )
        equation = sp.expand(
            matrix.T * symbolic_p * matrix
            - rational_rho**2 * symbolic_p
            + rational_rho**2 * sp.eye(2)
        )
        solution = sp.solve(
            [equation[0, 0], equation[0, 1], equation[1, 1]],
            [p_11, p_12, p_22],
            dict=True,
            rational=True,
        )
        if len(solution) != 1:
            return {
                "available": False,
                "reason": "exact Lyapunov equation did not have a unique solution",
            }
        block = sp.simplify(symbolic_p.subs(solution[0]))
        residual = sp.simplify(
            matrix.T * block * matrix - rational_rho**2 * block
        )
        blocks.append(block)
        residuals.append(residual)
        positivity.append(
            {
                "leading_principal_minor_1": str(sp.factor(block[0, 0])),
                "leading_principal_minor_2": str(sp.factor(block.det())),
                "both_strictly_positive": bool(block[0, 0] > 0 and block.det() > 0),
            }
        )

    full_p = sp.diag(*blocks)
    full_residual = sp.diag(*residuals)
    expected_residual = -rational_rho**2 * sp.eye(4)
    # A small but genuinely non-degenerate arbitrary-switching interval.  The
    # two endpoint checks are sufficient for every pole in the interval because
    # M(a) is affine and M -> M.T P M is matrix convex.
    interval_lower = sp.Rational(441, 1000)
    interval_upper = sp.Rational(56, 125)
    interval_rate = sp.Rational(99, 100)
    interval_vertices = []
    for selector in (interval_lower, interval_upper):
        modal_witnesses = []
        for eigenvalue, block in zip(rational_eigenvalues, blocks, strict=True):
            matrix = sp.Matrix(
                [
                    [selector, (1 - selector) * eigenvalue],
                    [
                        -rational_eta * selector,
                        1 - rational_eta * (1 - selector) * eigenvalue,
                    ],
                ]
            )
            positive_gap = sp.simplify(
                interval_rate**2 * block - matrix.T * block * matrix
            )
            minor_1 = sp.factor(positive_gap[0, 0])
            minor_2 = sp.factor(positive_gap.det())
            modal_witnesses.append(
                {
                    "eigenvalue": str(eigenvalue),
                    "gap_leading_principal_minor_1": str(minor_1),
                    "gap_leading_principal_minor_2": str(minor_2),
                    "gap_strictly_positive_definite": bool(
                        minor_1 > 0 and minor_2 > 0
                    ),
                }
            )
        interval_vertices.append(
            {"a": str(selector), "modal_witnesses": modal_witnesses}
        )
    all_interval_vertices_strict = all(
        witness["gap_strictly_positive_definite"]
        for vertex in interval_vertices
        for witness in vertex["modal_witnesses"]
    )
    canonical_interval_parameters = (
        rational_a == sp.Rational(4, 9)
        and rational_eta == sp.Rational(1, 5)
        and rational_rho == sp.Rational(7, 10)
        and rational_eigenvalues == [sp.Integer(1), sp.Integer(25)]
    )
    if canonical_interval_parameters:
        continuous_interval_payload: dict[str, object] = {
            "available": True,
            "a_interval": [str(interval_lower), str(interval_upper)],
            "rho_common": str(interval_rate),
            "vertex_count": 2,
            "vertices": interval_vertices,
            "all_vertex_gaps_strictly_positive_definite": (
                all_interval_vertices_strict
            ),
            "continuous_interval_follows_by_matrix_convexity": (
                all_interval_vertices_strict
            ),
        }
    else:
        continuous_interval_payload = {
            "available": False,
            "reason": (
                "The hard-coded rational interval witness is canonical-only: "
                "Q=diag(1,25), eta=1/5, a_b=4/9, rho_b=7/10."
            ),
        }
    return {
        "available": True,
        "scope": "the fixed Q=diag(mu,L) instance, not the full nonlinear operator class",
        "a_b": str(rational_a),
        "eta": str(rational_eta),
        "rho_b": str(rational_rho),
        "P_rational": [[str(value) for value in row] for row in full_p.tolist()],
        "positive_definite_witness_by_mode": positivity,
        "exact_lmi_residual": [
            [str(value) for value in row] for row in full_residual.tolist()
        ],
        "residual_equals_minus_rho_squared_identity": bool(
            full_residual == expected_residual
        ),
        "continuous_selector_interval_certificate": continuous_interval_payload,
    }


def save_plot(
    output_path: Path,
    representative: dict[str, dict[str, Array | int]],
    config: ExperimentConfig,
    baseline_a: float,
    rho_b: float,
) -> None:
    import matplotlib.pyplot as plt

    colors = {
        "fixed": "#2f4b7c",
        "p_greedy": "#00a087",
        "residual_greedy": "#e76f51",
        "residual_dominance": "#8f5da2",
    }
    labels = {
        "fixed": "best fixed",
        "p_greedy": "P-greedy + shield",
        "residual_greedy": "residual-greedy + shield",
        "residual_dominance": "residual-greedy + dominance shield",
    }
    figure, axes = plt.subplots(1, 3, figsize=(14.0, 4.0))
    steps = np.arange(config.horizon + 1)
    selector_steps = np.arange(config.horizon)
    for policy, trajectory in representative.items():
        states = np.asarray(trajectory["states"])
        error_norms = np.linalg.norm(states[:, [1, 3]], axis=1)
        residuals = states[:, [1, 3]] @ np.diag([config.mu, config.capital_l])
        residual_norms = np.linalg.norm(residuals, axis=1)
        axes[0].semilogy(
            steps,
            np.maximum(error_norms, 1e-18),
            label=labels[policy],
            color=colors[policy],
        )
        axes[1].semilogy(
            steps,
            np.maximum(residual_norms, 1e-18),
            label=labels[policy],
            color=colors[policy],
        )
        axes[2].plot(
            selector_steps,
            np.asarray(trajectory["poles"]),
            label=labels[policy],
            color=colors[policy],
        )
    axes[2].axhline(
        baseline_a,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label=f"a_b={baseline_a:.4f}",
    )
    axes[0].set_title("error norm")
    axes[1].set_title("innovation norm")
    axes[2].set_title(f"safe pole selection (rho_b={rho_b:.4f})")
    for axis in axes:
        axis.set_xlabel("optimization step")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("norm")
    axes[2].set_ylabel("selected pole a")
    axes[2].set_ylim(config.a_min - 0.02, config.a_max + 0.02)
    handles, legend_labels = axes[2].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def decision_from_results(results: dict[str, object]) -> dict[str, object]:
    angle_suite = results["angle_suite"]
    assert isinstance(angle_suite, dict)
    policy_payload = angle_suite["policies"]
    pairwise = angle_suite["pairwise_vs_fixed"]
    assert isinstance(policy_payload, dict)
    assert isinstance(pairwise, dict)

    certificate = results["certificate"]
    full_state = results["full_state_p_greedy_factor"]
    matched_fixed = results["matched_fixed_benchmarks"]
    assert isinstance(certificate, dict)
    assert isinstance(full_state, dict)
    assert isinstance(matched_fixed, dict)
    rho_b = float(certificate["rho_b"])
    lmi_ok = (
        float(certificate["p_min_eigenvalue"]) > 0.0
        and float(certificate["baseline_induced_p_factor"]) <= rho_b + 1e-10
    )
    baseline_feasible = lmi_ok and rho_b < 1.0

    adaptive_checks: dict[str, object] = {}
    for policy in ("p_greedy", "residual_greedy", "residual_dominance"):
        policy_result = policy_payload[policy]
        comparison = pairwise[policy]
        selector_result = policy_result["selector"]
        shield_result = policy_result["shield"]
        terminal_ratio = comparison["terminal_error_ratio"]
        noncollapsed = (
            float(
                selector_result[
                    "fraction_of_trajectories_temporally_nonconstant"
                ]
            )
            > 0.5
            and float(
                selector_result["fraction_with_effective_action_above_1e-6"]
            )
            > 0.05
        )
        safe = float(shield_result["max_rate_violation"]) <= 1e-9
        typical_advantage = (
            float(terminal_ratio["geometric_mean"]) < 0.95
            and float(terminal_ratio["win_fraction"]) > 0.5
        )
        adaptive_checks[policy] = {
            "shield_safe": safe,
            "actual_baseline_step_dominance": (
                float(shield_result["max_actual_baseline_step_energy_ratio"])
                <= 1.0 + 1e-9
            ),
            "selector_noncollapsed": noncollapsed,
            "typical_terminal_advantage": typical_advantage,
            "passes_empirical_go_gate": safe and noncollapsed and typical_advantage,
        }

    terminal_worst_comparator = matched_fixed["terminal_worst_case_tuned"]
    terminal_geometric_comparator = matched_fixed[
        "terminal_geometric_mean_tuned"
    ]
    tolerance_comparator = matched_fixed["mean_tolerance_time_tuned"]
    matched_checks: dict[str, object] = {}
    for policy in ("p_greedy", "residual_greedy", "residual_dominance"):
        policy_result = policy_payload[policy]
        terminal = policy_result["error_norm"][str(results["config"]["horizon"])]
        hitting = policy_result["iterations_to_relative_error_tolerance"]
        matched_checks[policy] = {
            "terminal_geometric_mean_ratio": float(terminal["geometric_mean"])
            / float(terminal_geometric_comparator["terminal_geometric_mean"]),
            "terminal_max_ratio": float(terminal["max"])
            / float(terminal_worst_comparator["terminal_max"]),
            "mean_iteration_saving": float(
                tolerance_comparator["mean_iterations_to_tolerance"]
            )
            - float(hitting["mean_with_censoring"]),
        }

    uniform_margin = (
        float(certificate["baseline_induced_p_factor"])
        - float(full_state["estimated_factor"])
    )
    uniform_margin_detected = uniform_margin > 1e-4
    any_empirical_go = any(
        bool(value["passes_empirical_go_gate"])
        for value in adaptive_checks.values()
    )
    matched_signal = any(
        float(value["terminal_geometric_mean_ratio"]) < 1.0
        and float(value["mean_iteration_saving"]) > 0.0
        for value in matched_checks.values()
    )
    if baseline_feasible and matched_signal:
        verdict = "WEAK_GO_VS_PROTOCOL_MATCHED_FIXED"
    elif baseline_feasible and any_empirical_go:
        verdict = "CONDITIONAL_GO_ONLY_VS_ASYMPTOTIC_FIXED"
    elif baseline_feasible:
        verdict = "NO_GO_FOR_ADAPTIVE_ADVANTAGE_IN_THIS_CONFIGURATION"
    else:
        verdict = "NO_GO_CERTIFICATE_FAILED"
    return {
        "verdict": verdict,
        "baseline_certificate_passes": baseline_feasible,
        "adaptive_policy_checks": adaptive_checks,
        "comparisons_to_protocol_matched_fixed": matched_checks,
        "estimated_uniform_one_step_advantage_margin": uniform_margin,
        "estimated_uniform_margin_detected": uniform_margin_detected,
        "interpretation": (
            "The shared-pole experiment primarily establishes shield safety. "
            "Comparisons against a=4/9 are comparisons to the asymptotic-rate "
            "optimum, not automatically to a protocol-matched finite-horizon "
            "fixed selector."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/optimization_time_ssm_go_no_go"),
    )
    parser.add_argument("--horizon", type=int, default=ExperimentConfig.horizon)
    parser.add_argument(
        "--angle-samples", type=int, default=ExperimentConfig.angle_samples
    )
    parser.add_argument(
        "--sphere-samples", type=int, default=ExperimentConfig.sphere_samples
    )
    parser.add_argument(
        "--certificate-margin",
        type=float,
        default=ExperimentConfig.certificate_margin,
    )
    parser.add_argument("--seed", type=int, default=ExperimentConfig.seed)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        horizon=args.horizon,
        angle_samples=args.angle_samples,
        sphere_samples=args.sphere_samples,
        certificate_margin=args.certificate_margin,
        seed=args.seed,
    )
    if config.horizon < 1 or config.angle_samples < 8 or config.sphere_samples < 1:
        raise ValueError("horizon>=1, angle_samples>=8, sphere_samples>=1 required")
    if not 0.0 <= config.a_min < config.a_max < 1.0:
        raise ValueError("Require 0 <= a_min < a_max < 1")

    matrix_0, matrix_1 = affine_matrix_parts(config)
    baseline_a, baseline_spectral_factor = find_best_fixed(config)
    baseline_matrix = closed_loop_matrix(baseline_a, config)
    rho_b, p_matrix, certificate_diagnostics = construct_baseline_certificate(
        baseline_matrix,
        baseline_spectral_factor,
        config.certificate_margin,
    )
    expected_heavy_ball_a = (
        (math.sqrt(config.capital_l) - math.sqrt(config.mu))
        / (math.sqrt(config.capital_l) + math.sqrt(config.mu))
    ) ** 2
    expected_heavy_ball_factor = math.sqrt(expected_heavy_ball_a)

    angle_suite, representative = summarize_angle_suite(
        config,
        ("fixed", "p_greedy", "residual_greedy", "residual_dominance"),
        baseline_a,
        rho_b,
        p_matrix,
        matrix_0,
        matrix_1,
    )
    matched_fixed_benchmarks = find_matched_fixed_benchmarks(config)
    full_state_factor = estimate_full_state_greedy_factor(
        config, p_matrix, matrix_0, matrix_1
    )
    negative_controls = run_negative_controls(
        config, p_matrix, matrix_0, matrix_1
    )
    gauge_sensitivity = run_modal_gauge_sensitivity(
        config, baseline_a, rho_b, p_matrix, matrix_0, matrix_1
    )
    rng = np.random.default_rng(config.seed)
    transient_check = verify_transient_factorization(config, rng)
    exact_witness = exact_rational_certificate_witness(
        config, baseline_a, rho_b
    )

    results: dict[str, object] = {
        "config": asdict(config),
        "state_order": ["h_mu", "e_mu", "h_L", "e_L"],
        "model": {
            "Q_diagonal": [config.mu, config.capital_l],
            "eta": config.eta,
            "equations": [
                "h_next = a*h + (1-a)*Q*e",
                "e_next = e - eta*h_next",
            ],
        },
        "asymptotic_best_fixed": {
            "a_b": baseline_a,
            "spectral_factor": baseline_spectral_factor,
            "heavy_ball_expected_a": expected_heavy_ball_a,
            "heavy_ball_expected_factor": expected_heavy_ball_factor,
            "absolute_a_error": abs(baseline_a - expected_heavy_ball_a),
            "absolute_factor_error": abs(
                baseline_spectral_factor - expected_heavy_ball_factor
            ),
        },
        "certificate": {
            "rho_b": rho_b,
            **certificate_diagnostics,
            "P": p_matrix.tolist(),
        },
        "exact_rational_fixed_instance_certificate": exact_witness,
        "transient_factorization_check": transient_check,
        "angle_suite": angle_suite,
        "matched_fixed_benchmarks": matched_fixed_benchmarks,
        "full_state_p_greedy_factor": full_state_factor,
        "negative_controls": negative_controls,
        "modal_p_gauge_sensitivity": gauge_sensitivity,
    }
    results["decision"] = decision_from_results(results)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "results.json"
    plot_path = args.output_dir / "representative_trajectory.png"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    save_plot(plot_path, representative, config, baseline_a, rho_b)

    decision = results["decision"]
    assert isinstance(decision, dict)
    print(f"asymptotic best fixed a = {baseline_a:.10f}")
    print(f"fixed spectral factor   = {baseline_spectral_factor:.10f}")
    print(f"certified rho_b          = {rho_b:.10f}")
    print(
        "baseline induced P factor = "
        f"{certificate_diagnostics['baseline_induced_p_factor']:.10f}"
    )
    print(
        "P-greedy estimated factor = "
        f"{float(full_state_factor['estimated_factor']):.10f}"
    )
    for policy in ("p_greedy", "residual_greedy", "residual_dominance"):
        comparison = angle_suite["pairwise_vs_fixed"][policy]
        ratio = comparison["terminal_error_ratio"]
        selector = angle_suite["policies"][policy]["selector"]
        print(
            f"{policy:16s} terminal geometric ratio="
            f"{float(ratio['geometric_mean']):.6g}, "
            f"wins={float(ratio['win_fraction']):.3f}, "
            f"selector std={float(selector['std']):.6g}"
        )
    print(f"decision                 = {decision['verdict']}")
    print(f"results                  = {json_path.resolve()}")
    print(f"plot                     = {plot_path.resolve()}")


if __name__ == "__main__":
    main()
