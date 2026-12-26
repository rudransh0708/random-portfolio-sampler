"""Turn portfolio rules into a polytope {x : A x <= b} with sum(w) = 1 removed."""

from collections.abc import Sequence
from dataclasses import dataclass

import cvxpy as cp
import numpy as np

# A group is (asset indices, largest total weight they may have together).
Group = tuple[Sequence[int], float]

FLAT_TOL = 1e-7  # an inside ball smaller than this counts as "no room"


@dataclass(frozen=True)
class Polytope:
    """Valid portfolios are w = w0 + N x for every x with A x <= b."""

    A: np.ndarray
    b: np.ndarray
    N: np.ndarray
    w0: np.ndarray
    centre: np.ndarray  # Chebyshev centre, in x coordinates
    radius: float  # radius of the largest ball that fits inside

    def to_weights(self, x: np.ndarray) -> np.ndarray:
        """Map one x (or one x per row) to portfolio weights."""
        return self.w0 + x @ self.N.T


def weight_rules(n: int, cap: float, groups: Sequence[Group]) -> tuple[np.ndarray, np.ndarray]:
    """Write -w_i <= 0, w_i <= cap and the group limits as G w <= h."""
    rows = [-np.eye(n), np.eye(n)]
    limits = [np.zeros(n), np.full(n, cap)]
    for members, limit in groups:
        row = np.zeros((1, n))
        row[0, list(members)] = 1.0
        rows.append(row)
        limits.append(np.array([limit]))
    return np.vstack(rows), np.concatenate(limits)


def sum_zero_basis(n: int) -> np.ndarray:
    """Orthonormal basis (n x (n-1)) of the directions whose entries sum to zero.

    Column k compares the first k assets with asset k+1: (1, ..., 1, -k, 0, ..., 0),
    scaled to length one.
    """
    N = np.zeros((n, n - 1))
    for k in range(1, n):
        N[:k, k - 1] = 1.0
        N[k, k - 1] = -k
        N[:, k - 1] /= np.sqrt(k * (k + 1))
    return N


def drop_constant_rows(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove rules that no longer depend on x, such as a limit on all assets together."""
    constant = np.linalg.norm(A, axis=1) < 1e-12
    if np.any(b[constant] < -1e-12):
        raise ValueError("Impossible rules: a group holding every asset has a limit below 1.")
    return A[~constant], b[~constant]


def chebyshev_centre(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Centre and radius of the largest ball inside {x : A x <= b}.

    The radius may come out negative: that means no point obeys every rule.
    """
    x = cp.Variable(A.shape[1])
    r = cp.Variable()
    problem = cp.Problem(cp.Maximize(r), [A @ x + r * np.linalg.norm(A, axis=1) <= b])
    problem.solve(solver=cp.CLARABEL)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"Chebyshev centre solve failed: {problem.status}")
    return x.value, float(r.value)


def build_polytope(n: int, cap: float = 1.0, groups: Sequence[Group] = ()) -> Polytope:
    """Build the reduced polytope for sum(w) = 1, 0 <= w_i <= cap and the group limits."""
    if n < 2:
        raise ValueError("Need at least 2 assets.")
    if any(i < 0 or i >= n for members, _ in groups for i in members):
        raise ValueError(f"Group indices must be between 0 and {n - 1}.")
    G, h = weight_rules(n, cap, groups)
    N, w0 = sum_zero_basis(n), np.full(n, 1.0 / n)
    A, b = drop_constant_rows(G @ N, h - G @ w0)
    centre, radius = chebyshev_centre(A, b)
    if radius < -FLAT_TOL:
        raise ValueError(f"Impossible rules: no portfolio of {n} assets obeys all of them.")
    if radius < FLAT_TOL:
        raise ValueError("Rules too tight: they leave no room to move, so sampling is impossible.")
    return Polytope(A, b, N, w0, centre, radius)
