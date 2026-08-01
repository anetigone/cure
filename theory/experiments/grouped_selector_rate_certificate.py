"""Full-state T-step rate audit for a two-group P-greedy selector.

This is the hard go/no-go companion to optimization_time_ssm_go_no_go.py.
The shared-pole experiment establishes shield feasibility and finite-horizon
value, but it does not by itself beat the true best-fixed spectral factor 2/3.

Here the two Hessian modes receive separate (grouped) poles.  In normalized
modal coordinates z=(v,e), v=eta*h, the P-greedy closed loop is a homogeneous
piecewise-linear map with only three branch matrices.  We enumerate its exact
projective branch partition for T steps, then bound every realized product on
its associated conic sector.  A rational copositivity check turns the final
sector bounds into an auditable certificate at a requested target rate.
"""

from __future__ import annotations

import argparse
from functools import cmp_to_key
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_discrete_lyapunov


Array = NDArray[np.float64]
Ray = tuple[Fraction, Fraction]
FractionMatrix = tuple[
    tuple[Fraction, Fraction],
    tuple[Fraction, Fraction],
]


@dataclass(frozen=True)
class ModalPolicy:
    t: Fraction
    a_baseline: Fraction
    rho_baseline: Fraction
    a_lower: Fraction
    a_upper: Fraction
    p_rational: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]
    y_target: Fraction


@dataclass
class ProjectiveCell:
    lower_ray: Ray
    upper_ray: Ray
    product: FractionMatrix
    history_code: str

    @property
    def lower(self) -> float:
        return ray_angle(self.lower_ray, upper_endpoint=False)

    @property
    def upper(self) -> float:
        return ray_angle(self.upper_ray, upper_endpoint=True)

    @property
    def product_numpy(self) -> Array:
        return fraction_matrix_to_numpy(self.product)


def fraction_matrix_to_numpy(
    matrix: FractionMatrix,
) -> Array:
    return np.array(
        [[float(matrix[0][0]), float(matrix[0][1])],
         [float(matrix[1][0]), float(matrix[1][1])]],
        dtype=np.float64,
    )


def modal_matrix_fraction(a: Fraction, t: Fraction) -> FractionMatrix:
    return (
        (a, t * (1 - a)),
        (-a, 1 - t * (1 - a)),
    )


def modal_matrix_numpy(a: float, t: float) -> Array:
    return np.array(
        [[a, t * (1.0 - a)], [-a, 1.0 - t * (1.0 - a)]],
        dtype=np.float64,
    )


def rational_modal_p(
    t: Fraction,
    a_baseline: Fraction = Fraction(4, 9),
    rho_baseline: Fraction = Fraction(7, 10),
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    """Solve the 2x2 scaled Lyapunov equation exactly, then set trace(P)=1."""

    import sympy as sp

    a = sp.Rational(a_baseline.numerator, a_baseline.denominator)
    rho = sp.Rational(rho_baseline.numerator, rho_baseline.denominator)
    time_scale = sp.Rational(t.numerator, t.denominator)
    matrix = sp.Matrix(
        [[a, time_scale * (1 - a)], [-a, 1 - time_scale * (1 - a)]]
    )
    p_11, p_12, p_22 = sp.symbols("p_11 p_12 p_22")
    p_matrix = sp.Matrix([[p_11, p_12], [p_12, p_22]])
    equation = sp.expand(
        p_matrix - (matrix / rho).T * p_matrix * (matrix / rho) - sp.eye(2)
    )
    solution = sp.solve(
        [equation[0, 0], equation[0, 1], equation[1, 1]],
        [p_11, p_12, p_22],
        dict=True,
        rational=True,
    )
    if len(solution) != 1:
        raise RuntimeError("Exact modal Lyapunov equation was not unique")
    solved = sp.simplify(p_matrix.subs(solution[0]))
    solved = sp.simplify(solved / sp.trace(solved))

    def to_fraction(value: sp.Rational) -> Fraction:
        return Fraction(int(value.p), int(value.q))

    return (
        (to_fraction(solved[0, 0]), to_fraction(solved[0, 1])),
        (to_fraction(solved[1, 0]), to_fraction(solved[1, 1])),
    )


def make_policy(
    t: Fraction,
    half_width: Fraction = Fraction(1, 100),
) -> ModalPolicy:
    a_baseline = Fraction(4, 9)
    rho_baseline = Fraction(7, 10)
    p_matrix = rational_modal_p(t, a_baseline, rho_baseline)
    p_00, p_01 = p_matrix[0]
    _, p_11 = p_matrix[1]
    curvature = p_00 - 2 * p_01 + p_11
    linear_half = p_01 - p_11
    y_target = -linear_half / curvature
    return ModalPolicy(
        t=t,
        a_baseline=a_baseline,
        rho_baseline=rho_baseline,
        a_lower=a_baseline - half_width,
        a_upper=a_baseline + half_width,
        p_rational=p_matrix,
        y_target=y_target,
    )


def modal_p_positive_definite(policy: ModalPolicy) -> tuple[bool, Fraction]:
    p_00, p_01 = policy.p_rational[0]
    _, p_11 = policy.p_rational[1]
    determinant = p_00 * p_11 - p_01 * p_01
    return p_00 > 0 and determinant > 0, determinant


def branch_matrices(policy: ModalPolicy) -> dict[str, Array]:
    target = float(policy.y_target)
    return {
        "L": modal_matrix_numpy(float(policy.a_lower), float(policy.t)),
        "I": np.array([[0.0, target], [0.0, 1.0 - target]]),
        "U": modal_matrix_numpy(float(policy.a_upper), float(policy.t)),
    }


def branch_matrices_fraction(policy: ModalPolicy) -> dict[str, FractionMatrix]:
    return {
        "L": modal_matrix_fraction(policy.a_lower, policy.t),
        "I": (
            (Fraction(0), policy.y_target),
            (Fraction(0), 1 - policy.y_target),
        ),
        "U": modal_matrix_fraction(policy.a_upper, policy.t),
    }


def boundary_rows(policy: ModalPolicy) -> tuple[Ray, Ray, Ray]:
    target_offset = policy.y_target - policy.t
    difference = (Fraction(1), -policy.t)
    lower = (
        policy.a_lower,
        -policy.a_lower * policy.t - target_offset,
    )
    upper = (
        policy.a_upper,
        -policy.a_upper * policy.t - target_offset,
    )
    return difference, lower, upper


def selected_branch(state: Array, policy: ModalPolicy, tolerance: float = 1e-14) -> str:
    v_value, error = state
    difference = v_value - float(policy.t) * error
    state_scale = float(np.linalg.norm(state))
    if state_scale <= np.finfo(float).tiny:
        return "L"
    if abs(difference) <= tolerance * state_scale:
        return "L"
    unconstrained = float(policy.y_target - policy.t) * error / difference
    if unconstrained <= float(policy.a_lower):
        return "L"
    if unconstrained >= float(policy.a_upper):
        return "U"
    return "I"


def fraction_matrix_vector(matrix: FractionMatrix, vector: Ray) -> Ray:
    return (
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1],
    )


def fraction_row_matrix(row: Ray, matrix: FractionMatrix) -> Ray:
    return (
        row[0] * matrix[0][0] + row[1] * matrix[1][0],
        row[0] * matrix[0][1] + row[1] * matrix[1][1],
    )


def selected_branch_fraction(state: Ray, policy: ModalPolicy) -> str:
    v_value, error = state
    difference = v_value - policy.t * error
    if difference == 0:
        return "L"
    target_offset = policy.y_target - policy.t
    lower_derivative = difference * (
        policy.a_lower * difference - target_offset * error
    )
    if lower_derivative >= 0:
        return "L"
    upper_derivative = difference * (
        policy.a_upper * difference - target_offset * error
    )
    if upper_derivative <= 0:
        return "U"
    return "I"


def projective_root(row: Ray) -> Ray | None:
    if row == (0, 0):
        return None
    ray = (row[1], -row[0])
    if ray[1] < 0 or (ray[1] == 0 and ray[0] < 0):
        ray = (-ray[0], -ray[1])
    return ray


def ray_angle(ray: Ray, *, upper_endpoint: bool) -> float:
    if upper_endpoint and ray == (Fraction(-1), Fraction(0)):
        return math.pi
    angle = math.atan2(float(ray[1]), float(ray[0]))
    return angle if angle >= 0.0 else angle + math.pi


def ray_determinant(left: Ray, right: Ray) -> Fraction:
    return left[0] * right[1] - left[1] * right[0]


def compare_rays(left: Ray, right: Ray) -> int:
    def endpoint_rank(ray: Ray) -> int:
        if ray[1] == 0:
            return 0 if ray[0] > 0 else 2
        return 1

    left_rank = endpoint_rank(left)
    right_rank = endpoint_rank(right)
    if left_rank != right_rank:
        return -1 if left_rank < right_rank else 1
    determinant = ray_determinant(left, right)
    if determinant > 0:
        return -1
    if determinant < 0:
        return 1
    return 0


def ray_strictly_inside(ray: Ray, cell: ProjectiveCell) -> bool:
    if cell.lower_ray == (Fraction(1), Fraction(0)) and cell.upper_ray == (
        Fraction(-1),
        Fraction(0),
    ):
        return ray[1] > 0
    return (
        ray_determinant(cell.lower_ray, ray) > 0
        and ray_determinant(ray, cell.upper_ray) > 0
    )


def split_cell(
    cell: ProjectiveCell,
    policy: ModalPolicy,
    matrices: dict[str, FractionMatrix],
) -> list[ProjectiveCell]:
    split_rays = [cell.lower_ray, cell.upper_ray]
    for boundary in boundary_rows(policy):
        root = projective_root(fraction_row_matrix(boundary, cell.product))
        if root is not None and ray_strictly_inside(root, cell):
            split_rays.append(root)
    split_rays = sorted(split_rays, key=cmp_to_key(compare_rays))
    unique_rays = [split_rays[0]]
    for ray in split_rays[1:]:
        if ray_determinant(unique_rays[-1], ray) != 0:
            unique_rays.append(ray)

    children = []
    for lower_ray, upper_ray in zip(
        unique_rays[:-1], unique_rays[1:], strict=True
    ):
        sample_ray = (
            lower_ray[0] + upper_ray[0],
            lower_ray[1] + upper_ray[1],
        )
        if sample_ray == (0, 0):
            midpoint = 0.5 * (
                ray_angle(lower_ray, upper_endpoint=False)
                + ray_angle(upper_ray, upper_endpoint=True)
            )
            sample_ray = (
                Fraction(str(math.cos(midpoint))),
                Fraction(str(math.sin(midpoint))),
            )
        current = fraction_matrix_vector(cell.product, sample_ray)
        branch = selected_branch_fraction(current, policy)
        children.append(
            ProjectiveCell(
                lower_ray=lower_ray,
                upper_ray=upper_ray,
                product=fraction_matmul(matrices[branch], cell.product),
                history_code=(cell.history_code + branch)[-12:],
            )
        )
    return children


def enumerate_projective_cells(policy: ModalPolicy, horizon: int) -> list[ProjectiveCell]:
    matrices = branch_matrices_fraction(policy)
    identity: FractionMatrix = (
        (Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1)),
    )
    cells = [
        ProjectiveCell(
            (Fraction(1), Fraction(0)),
            (Fraction(-1), Fraction(0)),
            identity,
            "",
        )
    ]
    for _ in range(horizon):
        next_cells = []
        for cell in cells:
            next_cells.extend(split_cell(cell, policy, matrices))
        cells = next_cells
    return cells


def ray_from_angle(angle: float) -> Array:
    return np.array([math.cos(angle), math.sin(angle)])


def restricted_ratio_max(
    cell: ProjectiveCell,
    p_matrix: Array,
    p_rational: FractionMatrix,
) -> float:
    """Numerically maximize the quadratic ratio over one angular cell."""

    product = cell.product_numpy
    numerator = product.T @ p_matrix @ product
    exact_numerator = fraction_matmul(
        fraction_transpose(cell.product),
        fraction_matmul(p_rational, cell.product),
    )
    maximum = 0.0
    for ray in (cell.lower_ray, cell.upper_ray):
        exact_ratio = fraction_bilinear(ray, exact_numerator, ray) / fraction_bilinear(
            ray, p_rational, ray
        )
        maximum = max(maximum, float(exact_ratio))

    candidates = []
    generalized_matrix = np.linalg.solve(p_matrix, numerator)
    _, eigenvectors = np.linalg.eig(generalized_matrix)
    for index in range(eigenvectors.shape[1]):
        vector = np.real(eigenvectors[:, index])
        angle = math.atan2(float(vector[1]), float(vector[0])) % math.pi
        if (
            cell.upper - cell.lower > 1e-11
            and cell.lower + 1e-13 < angle < cell.upper - 1e-13
        ):
            candidates.append(vector / np.linalg.norm(vector))
    for state in candidates:
        ratio = float(state @ numerator @ state) / float(state @ p_matrix @ state)
        maximum = max(maximum, ratio)
    return maximum


def fraction_matrix_scalar(
    scalar: Fraction,
    matrix: FractionMatrix,
) -> FractionMatrix:
    return (
        (scalar * matrix[0][0], scalar * matrix[0][1]),
        (scalar * matrix[1][0], scalar * matrix[1][1]),
    )


def fraction_matrix_subtract(
    left: FractionMatrix,
    right: FractionMatrix,
) -> FractionMatrix:
    return (
        (left[0][0] - right[0][0], left[0][1] - right[0][1]),
        (left[1][0] - right[1][0], left[1][1] - right[1][1]),
    )


def fraction_transpose(matrix: FractionMatrix) -> FractionMatrix:
    return (
        (matrix[0][0], matrix[1][0]),
        (matrix[0][1], matrix[1][1]),
    )


def fraction_bilinear(left: Ray, matrix: FractionMatrix, right: Ray) -> Fraction:
    mapped = fraction_matrix_vector(matrix, right)
    return left[0] * mapped[0] + left[1] * mapped[1]


def exact_sector_rate_certificate(
    policy: ModalPolicy,
    cells: list[ProjectiveCell],
    horizon: int,
    target_factor: Fraction,
) -> dict[str, object]:
    """Check the T-step target on every exact rational conic sector.

    For a cell with endpoint rays r1,r2, every state direction in the cell is
    r1*alpha+r2*beta with alpha,beta>=0.  We form

        Q = gamma^(2T) P - A.T P A

    and check exact strict copositivity of R.T Q R, R=[r1 r2].  For a symmetric
    2x2 matrix B this is equivalent to B11>0, B22>0 and either B12>=0 or
    B11*B22-B12^2>0.
    """

    target_energy_factor = target_factor ** (2 * horizon)
    p_matrix = policy.p_rational
    passed = 0
    failure_indices = []
    tightest_normalized_gap = math.inf
    tightest_index = -1
    for index, cell in enumerate(cells):
        numerator = fraction_matmul(
            fraction_transpose(cell.product),
            fraction_matmul(p_matrix, cell.product),
        )
        gap = fraction_matrix_subtract(
            fraction_matrix_scalar(target_energy_factor, p_matrix), numerator
        )
        b_11 = fraction_bilinear(cell.lower_ray, gap, cell.lower_ray)
        b_22 = fraction_bilinear(cell.upper_ray, gap, cell.upper_ray)
        b_12 = fraction_bilinear(cell.lower_ray, gap, cell.upper_ray)
        determinant_margin = b_11 * b_22 - b_12 * b_12
        copositive = (
            b_11 > 0
            and b_22 > 0
            and (b_12 >= 0 or determinant_margin > 0)
        )
        if copositive:
            passed += 1
        else:
            failure_indices.append(index)

        # A scale-free diagnostic only; the pass/fail calculation above uses
        # exact Fraction signs.
        denominator = math.sqrt(abs(float(b_11 * b_22)))
        normalized_gap = (
            float(b_12) / denominator if denominator > 0.0 else -math.inf
        )
        if normalized_gap < tightest_normalized_gap:
            tightest_normalized_gap = normalized_gap
            tightest_index = index

    return {
        "target_factor": str(target_factor),
        "target_energy_exponent": 2 * horizon,
        "cell_count": len(cells),
        "exact_cells_passed": passed,
        "failure_indices": failure_indices[:20],
        "all_cells_pass": passed == len(cells),
        "tightest_normalized_cross_term": tightest_normalized_gap,
        "tightest_cell_index": tightest_index,
        "arithmetic": "Python Fraction exact rational sign checks",
    }


def empirical_modal_factor(
    policy: ModalPolicy,
    horizon: int,
    target_factor: Fraction,
) -> dict[str, object]:
    cells = enumerate_projective_cells(policy, horizon)
    p_matrix = fraction_matrix_to_numpy(policy.p_rational)
    maximum_ratio = -math.inf
    maximizing_cell = None
    for cell in cells:
        ratio = restricted_ratio_max(cell, p_matrix, policy.p_rational)
        if ratio > maximum_ratio:
            maximum_ratio = ratio
            maximizing_cell = cell
    assert maximizing_cell is not None
    if policy.t == Fraction(1, 5):
        lower_bracket = Fraction(408, 625)
        upper_bracket = Fraction(6529, 10000)
    elif policy.t == Fraction(5, 1):
        lower_bracket = Fraction(317, 500)
        upper_bracket = Fraction(127, 200)
    else:
        lower_bracket = Fraction(0)
        upper_bracket = target_factor
    lower_check = exact_sector_rate_certificate(
        policy, cells, horizon, lower_bracket
    )
    upper_check = exact_sector_rate_certificate(
        policy, cells, horizon, upper_bracket
    )
    return {
        "factor": maximum_ratio ** (1.0 / (2.0 * horizon)),
        "maximum_t_step_energy_ratio": maximum_ratio,
        "projective_cell_count": len(cells),
        "maximizing_cell": [maximizing_cell.lower, maximizing_cell.upper],
        "maximizing_history_suffix": maximizing_cell.history_code,
        "cells": cells,
        "exact_target_certificate": exact_sector_rate_certificate(
            policy, cells, horizon, target_factor
        ),
        "exact_factor_bracket": {
            "strict_lower_bound": str(lower_bracket),
            "certified_upper_bound": str(upper_bracket),
            "lower_target_fails": not lower_check["all_cells_pass"],
            "upper_target_passes": upper_check["all_cells_pass"],
        },
    }


def fraction_matmul(
    left: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]],
    right: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]],
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    return (
        (
            left[0][0] * right[0][0] + left[0][1] * right[1][0],
            left[0][0] * right[0][1] + left[0][1] * right[1][1],
        ),
        (
            left[1][0] * right[0][0] + left[1][1] * right[1][0],
            left[1][0] * right[0][1] + left[1][1] * right[1][1],
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--target-factor", type=float, default=0.66)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/grouped_selector_rate_certificate/results.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.horizon < 1 or not 0.0 < args.target_factor < 1.0:
        raise ValueError("Require horizon>=1 and 0<target-factor<1")
    policies = [make_policy(Fraction(1, 5)), make_policy(Fraction(5, 1))]
    modal_results = []
    for policy in policies:
        target_fraction = Fraction(str(args.target_factor)).limit_denominator(1_000_000)
        result = empirical_modal_factor(policy, args.horizon, target_fraction)
        p_is_spd, p_determinant = modal_p_positive_definite(policy)
        modal_results.append(
            {
                "t": str(policy.t),
                "P": [[str(value) for value in row] for row in policy.p_rational],
                "P_trace": "1",
                "P_determinant": str(p_determinant),
                "P_exactly_positive_definite": p_is_spd,
                "y_target": str(policy.y_target),
                "a_interval": [str(policy.a_lower), str(policy.a_upper)],
                "factor": result["factor"],
                "maximum_t_step_energy_ratio": result[
                    "maximum_t_step_energy_ratio"
                ],
                "projective_cell_count": result["projective_cell_count"],
                "maximizing_cell": result["maximizing_cell"],
                "maximizing_history_suffix": result["maximizing_history_suffix"],
                "exact_target_certificate": result["exact_target_certificate"],
                "exact_factor_bracket": result["exact_factor_bracket"],
            }
        )
    grouped_factor = max(float(result["factor"]) for result in modal_results)
    exact_pass = all(
        bool(result["P_exactly_positive_definite"])
        and bool(result["exact_target_certificate"]["all_cells_pass"])
        for result in modal_results
    )
    payload = {
        "horizon": args.horizon,
        "target_factor": args.target_factor,
        "best_constant_grouped_selector_spectral_factor": 2.0 / 3.0,
        "modal_results": modal_results,
        "grouped_empirical_full_state_factor": grouped_factor,
        "passes_numeric_target": grouped_factor <= args.target_factor,
        "passes_exact_rational_sector_target": exact_pass,
        "status": (
            "HARD_GO_EXACT_T_STEP_RATE_CERTIFIED"
            if exact_pass
            else "NO_GO_EXACT_T_STEP_TARGET_FAILED"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
