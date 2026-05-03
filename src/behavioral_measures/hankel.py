from __future__ import annotations

from typing import Dict

import numpy as np

from .systems import simulate_lti_trajectory


def hankel_matrix(signal: np.ndarray, window_length: int) -> np.ndarray:
    signal_dimension, horizon = signal.shape
    columns = horizon - window_length + 1
    hankel = np.zeros((signal_dimension * window_length, columns), dtype=float)
    for step in range(window_length):
        hankel[
            step * signal_dimension : (step + 1) * signal_dimension, :
        ] = signal[:, step : step + columns]
    return hankel


def flatten_external_signal(inputs: np.ndarray, outputs: np.ndarray) -> np.ndarray:
    trajectory = np.empty(2 * len(inputs), dtype=float)
    for step, (control, output) in enumerate(zip(inputs, outputs)):
        trajectory[2 * step] = float(control)
        trajectory[2 * step + 1] = float(output)
    return trajectory


def run_lti_validation_study(
    seed: int = 7,
    window_length: int = 6,
    data_length: int = 80,
    validation_count: int = 200,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    a = np.array([[1.0, 0.2], [-0.1, 0.9]], dtype=float)
    b = np.array([[1.0], [0.5]], dtype=float)
    c = np.array([[1.0, 0.0]], dtype=float)

    data_input = rng.uniform(-1.0, 1.0, data_length)
    state = np.zeros(2, dtype=float)
    data_output = []
    for control in data_input:
        data_output.append(float((c @ state).item()))
        state = a @ state + b.flatten() * float(control)
    data_output = np.array(data_output, dtype=float)
    external_signal = np.vstack([data_input, data_output])
    hankel = hankel_matrix(external_signal, window_length)

    singular_values = np.linalg.svd(hankel, compute_uv=False)
    rank = int(np.linalg.matrix_rank(hankel, tol=1e-10))

    trajectories = []
    coefficients = []
    residuals = []
    for _ in range(validation_count):
        initial_state = rng.uniform(-0.8, 0.8, 2)
        inputs = rng.uniform(-1.0, 1.0, window_length)
        outputs = simulate_lti_trajectory(a, b, c, initial_state, inputs)
        trajectory = flatten_external_signal(inputs, outputs)
        coefficient = np.linalg.lstsq(hankel, trajectory, rcond=None)[0]
        trajectories.append(trajectory)
        coefficients.append(coefficient)
        residuals.append(float(np.linalg.norm(hankel @ coefficient - trajectory)))

    trajectories = np.array(trajectories, dtype=float)
    coefficients = np.array(coefficients, dtype=float)

    mean_trajectory = trajectories[:25].mean(axis=0)
    mean_coefficient = np.linalg.lstsq(hankel, mean_trajectory, rcond=None)[0]
    degree_one_residual = float(np.linalg.norm(hankel @ mean_coefficient - mean_trajectory))

    covariance_w = np.cov(trajectories, rowvar=False, bias=True)
    covariance_g = np.cov(coefficients, rowvar=False, bias=True)
    covariance_residual = float(
        np.linalg.norm(covariance_w - hankel @ covariance_g @ hankel.T, ord="fro")
        / np.linalg.norm(covariance_w, ord="fro")
    )

    return {
        "rows": int(hankel.shape[0]),
        "cols": int(hankel.shape[1]),
        "rank": rank,
        "singular_values": singular_values.tolist(),
        "trajectory_residuals": residuals,
        "median_residual": float(np.median(residuals)),
        "max_residual": float(np.max(residuals)),
        "degree_one_residual": degree_one_residual,
        "covariance_residual": covariance_residual,
    }
