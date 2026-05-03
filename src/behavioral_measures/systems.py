from __future__ import annotations

from typing import Dict, Tuple

import cvxpy as cp
import numpy as np


NONLINEAR_INITIAL_STATE = np.array([0.9, 0.4], dtype=float)


def nonlinear_step(state: np.ndarray, control: float) -> np.ndarray:
    x1, x2 = state
    return np.array(
        [
            x1 + 0.4 * x2 + 0.2 * control,
            0.8 * x2 + control - 0.3 * x1**2,
        ],
        dtype=float,
    )


def nonlinear_closed_loop_cost(
    initial_state: np.ndarray, control_sequence: np.ndarray
) -> Tuple[float, np.ndarray]:
    """Return the closed-loop cost and full state trajectory."""
    q = np.diag([1.0, 0.5])
    qf = np.diag([4.0, 2.0])
    state = np.array(initial_state, dtype=float)
    trajectory = [state.copy()]
    cost = float(state @ q @ state)
    for step, control in enumerate(control_sequence):
        cost += 0.05 * float(control**2)
        state = nonlinear_step(state, float(control))
        trajectory.append(state.copy())
        if step < len(control_sequence) - 1:
            cost += float(state @ q @ state)
    cost += float(trajectory[-1] @ qf @ trajectory[-1])
    return cost, np.array(trajectory)


def dense_grid_optimum(
    initial_state: np.ndarray = NONLINEAR_INITIAL_STATE,
    n_grid: int = 801,
) -> Dict[str, object]:
    """Dense brute-force search for the two-step deterministic optimum."""
    grid = np.linspace(-1.0, 1.0, n_grid)
    u0_grid, u1_grid = np.meshgrid(grid, grid, indexing="ij")
    x10, x20 = initial_state
    x11 = x10 + 0.4 * x20 + 0.2 * u0_grid
    x21 = 0.8 * x20 + u0_grid - 0.3 * x10**2
    x12 = x11 + 0.4 * x21 + 0.2 * u1_grid
    x22 = 0.8 * x21 + u1_grid - 0.3 * x11**2
    objective = (
        x10**2
        + 0.5 * x20**2
        + 0.05 * u0_grid**2
        + x11**2
        + 0.5 * x21**2
        + 0.05 * u1_grid**2
        + 4.0 * x12**2
        + 2.0 * x22**2
    )
    best = np.unravel_index(np.argmin(objective), objective.shape)
    control_sequence = np.array([grid[best[0]], grid[best[1]]], dtype=float)
    cost, trajectory = nonlinear_closed_loop_cost(initial_state, control_sequence)
    return {
        "u_star": control_sequence,
        "cost": cost,
        "trajectory": trajectory,
    }


def linearized_mpc_baseline(
    initial_state: np.ndarray = NONLINEAR_INITIAL_STATE,
) -> Dict[str, object]:
    """Linearized two-step MPC baseline evaluated on the nonlinear dynamics."""
    a = np.array([[1.0, 0.4], [0.0, 0.8]], dtype=float)
    b = np.array([[0.2], [1.0]], dtype=float)
    q = np.diag([1.0, 0.5])
    qf = np.diag([4.0, 2.0])
    r = np.array([[0.05]], dtype=float)

    xs = [cp.Variable(2) for _ in range(3)]
    us = [cp.Variable(1) for _ in range(2)]
    constraints = [xs[0] == initial_state]
    objective = 0
    for t in range(2):
        constraints += [xs[t + 1] == a @ xs[t] + b @ us[t], us[t] <= 1.0, us[t] >= -1.0]
        objective += cp.quad_form(xs[t], q) + cp.quad_form(us[t], r)
    objective += cp.quad_form(xs[2], qf)
    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver=cp.OSQP, verbose=False)

    control_sequence = np.array([us[0].value.item(), us[1].value.item()], dtype=float)
    cost, trajectory = nonlinear_closed_loop_cost(initial_state, control_sequence)
    return {
        "u_lin": control_sequence,
        "cost": cost,
        "trajectory": trajectory,
    }


def pointwise_optimal_cost(
    initial_state: np.ndarray,
    u0_grid: np.ndarray | None = None,
) -> Dict[str, object]:
    """
    Approximate the optimal value V_0(x_0) over a dense grid in u_0.

    For each fixed u_0, the terminal-stage problem is quadratic in u_1, so the
    minimizing u_1 is obtained in closed form and clipped to [-1, 1].
    """
    if u0_grid is None:
        u0_grid = np.linspace(-1.0, 1.0, 4001)

    x10, x20 = map(float, initial_state)
    x11 = x10 + 0.4 * x20 + 0.2 * u0_grid
    x21 = 0.8 * x20 + u0_grid - 0.3 * x10**2
    alpha = x11 + 0.4 * x21
    beta = 0.8 * x21 - 0.3 * x11**2

    u1_star = np.clip(-(1.6 * alpha + 4.0 * beta) / 4.42, -1.0, 1.0)
    x12 = alpha + 0.2 * u1_star
    x22 = beta + u1_star
    objective = (
        x10**2
        + 0.5 * x20**2
        + 0.05 * u0_grid**2
        + x11**2
        + 0.5 * x21**2
        + 0.05 * u1_star**2
        + 4.0 * x12**2
        + 2.0 * x22**2
    )

    best = int(np.argmin(objective))
    return {
        "value": float(objective[best]),
        "u_star": np.array([u0_grid[best], u1_star[best]], dtype=float),
    }


def distributional_cost_monte_carlo(
    sample_count: int = 400,
    seed: int = 0,
) -> Dict[str, object]:
    """
    Estimate E[V_0(X_0)] for X_0 uniformly distributed on the manuscript box.
    """
    rng = np.random.default_rng(seed)
    initial_states = rng.uniform([0.7, 0.2], [1.1, 0.6], size=(sample_count, 2))
    values = []
    controls = []
    u0_grid = np.linspace(-1.0, 1.0, 4001)
    for initial_state in initial_states:
        optimum = pointwise_optimal_cost(initial_state, u0_grid=u0_grid)
        values.append(optimum["value"])
        controls.append(optimum["u_star"])

    values_array = np.array(values, dtype=float)
    controls_array = np.array(controls, dtype=float)
    return {
        "estimated_cost": float(values_array.mean()),
        "sample_std": float(values_array.std(ddof=1)),
        "sample_count": sample_count,
        "seed": seed,
        "mean_control": controls_array.mean(axis=0).tolist(),
    }


def simulate_lti_trajectory(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    initial_state: np.ndarray,
    inputs: np.ndarray,
) -> np.ndarray:
    state = np.array(initial_state, dtype=float)
    outputs = []
    for control in inputs:
        outputs.append(float((c @ state).item()))
        state = a @ state + b.flatten() * float(control)
    return np.array(outputs, dtype=float)
