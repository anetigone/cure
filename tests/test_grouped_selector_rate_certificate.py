from __future__ import annotations

from fractions import Fraction

import numpy as np

from theory.experiments.grouped_selector_rate_certificate import (
    branch_matrices_fraction,
    empirical_modal_factor,
    enumerate_projective_cells,
    exact_sector_rate_certificate,
    fraction_matrix_vector,
    make_policy,
    modal_p_positive_definite,
    selected_branch,
    selected_branch_fraction,
)


def test_exact_trace_normalized_modal_metrics() -> None:
    slow = make_policy(Fraction(1, 5))
    fast = make_policy(Fraction(5, 1))
    assert slow.p_rational == (
        (Fraction(1598729, 2132758), Fraction(-457400, 1066379)),
        (Fraction(-457400, 1066379), Fraction(534029, 2132758)),
    )
    assert fast.p_rational == (
        (Fraction(9278729, 70758358), Fraction(11936200, 35379179)),
        (Fraction(11936200, 35379179), Fraction(61479629, 70758358)),
    )
    assert slow.a_lower == Fraction(391, 900)
    assert slow.a_upper == Fraction(409, 900)
    assert modal_p_positive_definite(slow)[0]
    assert modal_p_positive_definite(fast)[0]


def test_branch_selection_is_homogeneous_at_tiny_scale() -> None:
    policy = make_policy(Fraction(5, 1))
    states = (
        np.array([0.2, 1.0]),
        np.array([-2.0, 0.7]),
        np.array([4.9, 1.0]),
    )
    for state in states:
        expected = selected_branch(state, policy)
        assert selected_branch(state * 1e-40, policy) == expected
        assert selected_branch(state * -1e-40, policy) == expected


def test_exact_grouped_t64_rate_beats_best_fixed_factor() -> None:
    target = Fraction(33, 50)
    factors = []
    for time_scale in (Fraction(1, 5), Fraction(5, 1)):
        policy = make_policy(time_scale)
        result = empirical_modal_factor(policy, horizon=64, target_factor=target)
        factors.append(float(result["factor"]))
        certificate = result["exact_target_certificate"]
        assert certificate["all_cells_pass"]
        assert certificate["exact_cells_passed"] == certificate["cell_count"]
    assert max(factors) < float(target) < 2.0 / 3.0


def test_exact_certificate_rejects_an_overly_fast_target() -> None:
    policy = make_policy(Fraction(1, 5))
    cells = enumerate_projective_cells(policy, horizon=64)
    too_fast = exact_sector_rate_certificate(
        policy, cells, horizon=64, target_factor=Fraction(13, 20)
    )
    assert not too_fast["all_cells_pass"]
    assert too_fast["failure_indices"]


def test_every_exact_cell_product_matches_direct_policy_replay() -> None:
    for time_scale in (Fraction(1, 5), Fraction(5, 1)):
        policy = make_policy(time_scale)
        matrices = branch_matrices_fraction(policy)
        cells = enumerate_projective_cells(policy, horizon=64)
        for cell in cells:
            sample = (
                cell.lower_ray[0] + cell.upper_ray[0],
                cell.lower_ray[1] + cell.upper_ray[1],
            )
            state = sample
            for _ in range(64):
                branch = selected_branch_fraction(state, policy)
                state = fraction_matrix_vector(matrices[branch], state)
            assert state == fraction_matrix_vector(cell.product, sample)
