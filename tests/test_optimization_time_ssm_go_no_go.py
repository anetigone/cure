from __future__ import annotations

import math

import numpy as np

from theory.experiments.optimization_time_ssm_go_no_go import (
    ExperimentConfig,
    affine_matrix_parts,
    closed_loop_matrix,
    construct_baseline_certificate,
    exact_rational_certificate_witness,
    find_best_fixed,
    project_to_shield,
    residual_greedy_proposal,
    run_trajectory,
    state_from_error,
)


def canonical_setup(horizon: int = 20):
    config = ExperimentConfig(horizon=horizon, angle_samples=32, sphere_samples=32)
    matrix_0, matrix_1 = affine_matrix_parts(config)
    baseline_a, spectral_factor = find_best_fixed(config)
    rho_b, p_matrix, diagnostics = construct_baseline_certificate(
        closed_loop_matrix(baseline_a, config),
        spectral_factor,
        config.certificate_margin,
    )
    return (
        config,
        matrix_0,
        matrix_1,
        baseline_a,
        spectral_factor,
        rho_b,
        p_matrix,
        diagnostics,
    )


def test_affine_closed_loop_and_analytic_best_fixed() -> None:
    config, matrix_0, matrix_1, baseline_a, factor, *_ = canonical_setup()
    for a in (config.a_min, 0.17, 4.0 / 9.0, 0.81, config.a_max):
        np.testing.assert_allclose(
            closed_loop_matrix(a, config), matrix_0 + a * matrix_1, atol=1e-14
        )
    assert math.isclose(baseline_a, 4.0 / 9.0, abs_tol=1e-14)
    assert math.isclose(factor, 2.0 / 3.0, abs_tol=1e-14)


def test_fixed_baseline_has_strict_complete_state_certificate() -> None:
    *_, rho_b, p_matrix, diagnostics = canonical_setup()
    assert rho_b == 0.7
    assert np.min(np.linalg.eigvalsh(p_matrix)) > 0.0
    assert diagnostics["lmi_max_eigenvalue"] < 0.0
    assert diagnostics["baseline_induced_p_factor"] < rho_b


def test_scalar_shields_are_feasible_and_enforce_their_claims() -> None:
    (
        config,
        matrix_0,
        matrix_1,
        baseline_a,
        _,
        rho_b,
        p_matrix,
        _,
    ) = canonical_setup()
    rng = np.random.default_rng(11)
    for _ in range(1000):
        state = rng.normal(size=4)
        proposal = residual_greedy_proposal(
            state, matrix_0, matrix_1, config
        )
        selected, interval, fallback = project_to_shield(
            proposal,
            state,
            p_matrix,
            rho_b,
            baseline_a,
            config,
            matrix_0,
            matrix_1,
        )
        assert not fallback
        assert interval[0] - 1e-12 <= baseline_a <= interval[1] + 1e-12
        next_state = (matrix_0 + selected * matrix_1) @ state
        assert next_state @ p_matrix @ next_state <= (
            rho_b**2 * (state @ p_matrix @ state) * (1.0 + 1e-11)
        )

        selected_strong, _, fallback_strong = project_to_shield(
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
        assert not fallback_strong
        next_strong = (matrix_0 + selected_strong * matrix_1) @ state
        next_baseline = (matrix_0 + baseline_a * matrix_1) @ state
        assert next_strong @ p_matrix @ next_strong <= (
            (next_baseline @ p_matrix @ next_baseline) * (1.0 + 1e-11)
        )

    reference_state = np.array([0.7, -0.2, 0.03, 0.4])
    reference_proposal = 0.9
    reference_selected, _, _ = project_to_shield(
        reference_proposal,
        reference_state,
        p_matrix,
        rho_b,
        baseline_a,
        config,
        matrix_0,
        matrix_1,
    )
    for scale in (1e-140, 1e-70, 1e70, 1e140):
        selected, _, _ = project_to_shield(
            reference_proposal,
            scale * reference_state,
            p_matrix,
            rho_b,
            baseline_a,
            config,
            matrix_0,
            matrix_1,
        )
        assert math.isclose(selected, reference_selected, rel_tol=1e-9, abs_tol=1e-11)


def test_safe_selector_is_nonconstant_and_beats_fixed_on_probe() -> None:
    (
        config,
        matrix_0,
        matrix_1,
        baseline_a,
        _,
        rho_b,
        p_matrix,
        _,
    ) = canonical_setup(horizon=20)
    initial = state_from_error(np.array([1.0, 1.0]) / math.sqrt(2.0))
    fixed = run_trajectory(
        initial,
        config,
        "fixed",
        baseline_a,
        rho_b,
        p_matrix,
        matrix_0,
        matrix_1,
    )
    adaptive = run_trajectory(
        initial,
        config,
        "residual_dominance",
        baseline_a,
        rho_b,
        p_matrix,
        matrix_0,
        matrix_1,
    )
    adaptive_poles = np.asarray(adaptive["poles"])
    fixed_terminal = np.linalg.norm(np.asarray(fixed["states"])[-1, [1, 3]])
    adaptive_terminal = np.linalg.norm(
        np.asarray(adaptive["states"])[-1, [1, 3]]
    )
    assert np.std(adaptive_poles) > 1e-3
    assert np.max(np.asarray(adaptive["contractions"])) <= rho_b + 1e-11
    assert np.max(np.asarray(adaptive["baseline_step_ratios"])) <= 1.0 + 1e-11
    assert adaptive_terminal < 0.2 * fixed_terminal


def test_exact_rational_witness_has_no_floating_point_gap() -> None:
    config, _, _, baseline_a, _, rho_b, _, _ = canonical_setup()
    witness = exact_rational_certificate_witness(config, baseline_a, rho_b)
    assert witness["available"]
    assert witness["a_b"] == "4/9"
    assert witness["rho_b"] == "7/10"
    assert witness["residual_equals_minus_rho_squared_identity"]
    assert all(
        item["both_strictly_positive"]
        for item in witness["positive_definite_witness_by_mode"]
    )
    interval = witness["continuous_selector_interval_certificate"]
    assert interval["a_interval"] == ["441/1000", "56/125"]
    assert interval["rho_common"] == "99/100"
    assert interval["all_vertex_gaps_strictly_positive_definite"]
    assert interval["continuous_interval_follows_by_matrix_convexity"]
