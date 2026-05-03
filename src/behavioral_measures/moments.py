from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import cvxpy as cp
import numpy as np


MultiIndex = Tuple[int, ...]


def multi_indices(n_variables: int, max_degree: int) -> List[MultiIndex]:
    """Return all multi-indices with total degree at most ``max_degree``."""
    out: List[MultiIndex] = []

    def build(prefix: MultiIndex, remaining_vars: int, remaining_degree: int) -> None:
        if remaining_vars == 1:
            for degree in range(remaining_degree + 1):
                out.append(prefix + (degree,))
            return
        for degree in range(remaining_degree + 1):
            build(prefix + (degree,), remaining_vars - 1, remaining_degree - degree)

    build((), n_variables, max_degree)
    return out


def add_multi_indices(lhs: Sequence[int], rhs: Sequence[int]) -> MultiIndex:
    return tuple(a + b for a, b in zip(lhs, rhs))


def moment_matrix(
    moment_var: cp.Expression,
    index: Dict[MultiIndex, int],
    basis: Iterable[MultiIndex],
) -> cp.Expression:
    """Build the truncated moment matrix associated with ``basis``."""
    basis = list(basis)
    rows = []
    for alpha in basis:
        row = []
        for beta in basis:
            key = add_multi_indices(alpha, beta)
            row.append(moment_var[index[key]])
        rows.append(row)
    return cp.bmat(rows)


def localizing_matrix(
    moment_var: cp.Expression,
    index: Dict[MultiIndex, int],
    basis: Iterable[MultiIndex],
    polynomial_terms: Dict[MultiIndex, float],
) -> cp.Expression:
    """Build a localizing matrix for a polynomial support constraint."""
    basis = list(basis)
    rows = []
    for alpha in basis:
        row = []
        for beta in basis:
            entry = 0
            for gamma, coeff in polynomial_terms.items():
                key = tuple(a + b + c for a, b, c in zip(alpha, beta, gamma))
                entry += coeff * moment_var[index[key]]
            row.append(entry)
        rows.append(row)
    return cp.bmat(rows)


def sort_boundary(points: np.ndarray) -> np.ndarray:
    """Sort boundary points by polar angle around their centroid."""
    if len(points) < 3:
        return points
    centroid = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
    order = np.argsort(angles)
    sorted_points = points[order]
    return np.vstack([sorted_points, sorted_points[0]])


def polygon_area(points: np.ndarray) -> float:
    """Area of a planar polygon defined by boundary points."""
    if len(points) < 3:
        return 0.0
    boundary = sort_boundary(points)
    x = boundary[:-1, 0]
    y = boundary[:-1, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
