from __future__ import annotations

from math import comb
from typing import Dict

import cvxpy as cp
import numpy as np
import sympy as sp

from .moments import (
    localizing_matrix,
    moment_matrix,
    multi_indices,
    polygon_area,
)
from .systems import (
    NONLINEAR_INITIAL_STATE,
    dense_grid_optimum,
    distributional_cost_monte_carlo,
    linearized_mpc_baseline,
)


def sample_true_scalar_trajectories(n_samples: int = 500, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x_t_all = rng.uniform(-1.0, 1.0, 4 * n_samples)
    u_t_all = rng.uniform(-1.0, 1.0, 4 * n_samples)
    x_next_all = x_t_all**2 + u_t_all
    mask = (-1.0 <= x_next_all) & (x_next_all <= 1.0)
    x_t = x_t_all[mask][:n_samples]
    u_t = u_t_all[mask][:n_samples]
    x_next = x_next_all[mask][:n_samples]
    return np.column_stack([x_t * u_t, x_next])


def true_scalar_cross_boundary(n_angles: int = 72, n_grid: int = 200) -> np.ndarray:
    a_values = np.linspace(-1.0, 1.0, n_grid)
    b_values = np.linspace(-1.0, 1.0, n_grid)
    a_grid, b_grid = np.meshgrid(a_values, b_values, indexing="ij")
    feasible = (-1.0 <= a_grid**2 + b_grid) & (a_grid**2 + b_grid <= 1.0)
    cross_x = (a_grid * b_grid)[feasible]
    cross_y = (a_grid**2 + b_grid)[feasible]
    points = np.column_stack([cross_x, cross_y])

    boundary = []
    for theta in np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False):
        values = np.cos(theta) * points[:, 0] + np.sin(theta) * points[:, 1]
        boundary.append(points[int(np.argmax(values))])
    return np.array(boundary, dtype=float)


def _scalar_dynamics_constraints(moment_var: cp.Variable, index: Dict[tuple[int, ...], int], r: int):
    constraints = []
    for k in range(1, r + 1):
        lhs = (0, 0, k)
        rhs = 0
        for j in range(k + 1):
            key = (2 * (k - j), j, 0)
            rhs += comb(k, j) * moment_var[index[key]]
        constraints.append(moment_var[index[lhs]] == rhs)
    return constraints


def _scalar_sos_constraints(moment_var: cp.Variable, index: Dict[tuple[int, ...], int], r: int):
    constraints = [moment_var[index[(0, 0, 0)]] == 1.0]
    constraints.extend(_scalar_dynamics_constraints(moment_var, index, r))
    basis = multi_indices(3, r)
    constraints.append(moment_matrix(moment_var, index, basis) >> 0)

    support_polynomials = [
        {(0, 0, 0): 1.0, (2, 0, 0): -1.0},
        {(0, 0, 0): 1.0, (0, 2, 0): -1.0},
        {(0, 0, 0): 1.0, (0, 0, 2): -1.0},
    ]
    local_basis = multi_indices(3, r - 1)
    for polynomial in support_polynomials:
        constraints.append(localizing_matrix(moment_var, index, local_basis, polynomial) >> 0)
    return constraints


def trace_scalar_boundary(order: int, n_angles: int = 72) -> np.ndarray:
    moments = multi_indices(3, 2 * order)
    index = {multi_index: position for position, multi_index in enumerate(moments)}
    points = []
    for theta in np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False):
        moment_var = cp.Variable(len(moments))
        objective = (
            np.cos(theta) * moment_var[index[(1, 1, 0)]]
            + np.sin(theta) * moment_var[index[(0, 0, 1)]]
        )
        problem = cp.Problem(
            cp.Maximize(objective),
            _scalar_sos_constraints(moment_var, index, order),
        )
        problem.solve(solver=cp.SCS, verbose=False, eps=1e-4, max_iters=5000)
        if problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            points.append(
                [
                    float(moment_var[index[(1, 1, 0)]].value),
                    float(moment_var[index[(0, 0, 1)]].value),
                ]
            )
    return np.array(points, dtype=float)


def run_scalar_polynomial_study() -> dict:
    samples = sample_true_scalar_trajectories()
    true_boundary = true_scalar_cross_boundary()
    boundary_curves = {}
    areas = {}
    dimensions = {}
    for order in [1, 2, 3]:
        boundary = trace_scalar_boundary(order)
        boundary_curves[order] = boundary
        areas[order] = polygon_area(boundary)
        dimensions[order] = {
            "num_moments": len(multi_indices(3, 2 * order)),
            "moment_matrix_size": len(multi_indices(3, order)),
            "localizing_size": len(multi_indices(3, order - 1)),
        }
    return {
        "sample_points": samples,
        "true_boundary": true_boundary,
        "boundary_curves": boundary_curves,
        "areas": areas,
        "dimensions": dimensions,
    }


def nonlinear_cost_polynomial(initial_state: np.ndarray = NONLINEAR_INITIAL_STATE) -> sp.Poly:
    x10, x20 = map(float, initial_state)
    u0, u1 = sp.symbols("u0 u1", real=True)
    x11 = x10 + 0.4 * x20 + 0.2 * u0
    x21 = 0.8 * x20 + u0 - 0.3 * x10**2
    x12 = x11 + 0.4 * x21 + 0.2 * u1
    x22 = 0.8 * x21 + u1 - 0.3 * x11**2
    stage0 = x10**2 + 0.5 * x20**2 + 0.05 * u0**2
    stage1 = x11**2 + 0.5 * x21**2 + 0.05 * u1**2
    terminal = 4.0 * x12**2 + 2.0 * x22**2
    return sp.Poly(sp.expand(stage0 + stage1 + terminal), u0, u1)


def solve_order2_moment_relaxation(poly: sp.Poly) -> dict:
    moments = multi_indices(2, 4)
    index = {multi_index: position for position, multi_index in enumerate(moments)}
    moment_var = cp.Variable(len(moments))
    constraints = [moment_var[index[(0, 0)]] == 1.0]

    basis = multi_indices(2, 2)
    constraints.append(moment_matrix(moment_var, index, basis) >> 0)

    support_polynomials = [
        {(0, 0): 1.0, (2, 0): -1.0},
        {(0, 0): 1.0, (0, 2): -1.0},
    ]
    local_basis = multi_indices(2, 1)
    for polynomial in support_polynomials:
        constraints.append(localizing_matrix(moment_var, index, local_basis, polynomial) >> 0)

    objective = 0
    for monomial, coefficient in poly.terms():
        objective += float(coefficient) * moment_var[index[monomial]]

    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver=cp.SCS, verbose=False, eps=1e-6, max_iters=20000)

    moment_mat = np.array(moment_matrix(moment_var, index, basis).value, dtype=float)
    return {
        "status": problem.status,
        "lower_bound": float(problem.value),
        "u_relax": [
            float(moment_var[index[(1, 0)]].value),
            float(moment_var[index[(0, 1)]].value),
        ],
        "moment_matrix_rank": int(np.linalg.matrix_rank(moment_mat, tol=1e-5)),
        "num_moments": len(moments),
        "moment_matrix_size": len(basis),
        "localizing_size": len(local_basis),
    }


def run_nonlinear_control_study() -> dict:
    poly = nonlinear_cost_polynomial()
    relaxation = solve_order2_moment_relaxation(poly)
    deterministic = dense_grid_optimum()
    baseline = linearized_mpc_baseline()
    distributional = distributional_cost_monte_carlo(sample_count=400, seed=0)
    return {
        "relaxation": relaxation,
        "deterministic": deterministic,
        "baseline": baseline,
        "distributional": distributional,
        "jensen_gap": distributional["estimated_cost"] - deterministic["cost"],
    }
