"""Checks on building the polytope and its starting point."""

import numpy as np
import pytest

from src.polytope import build_polytope, sum_zero_basis


@pytest.mark.parametrize("n", [2, 3, 10, 50])
def test_basis_is_orthonormal_and_sums_to_zero(n: int) -> None:
    N = sum_zero_basis(n)
    assert np.allclose(N.T @ N, np.eye(n - 1), atol=1e-12)
    assert np.allclose(N.sum(axis=0), 0.0, atol=1e-12)


def test_reduced_rules_agree_with_the_original_rules() -> None:
    poly = build_polytope(4, cap=0.5, groups=[((0, 1), 0.6)])
    rng = np.random.default_rng(1)
    w = rng.dirichlet(np.ones(4), size=2000)
    x = (w - poly.w0) @ poly.N
    original = (w.max(axis=1) <= 0.5) & (w[:, 0] + w[:, 1] <= 0.6)
    reduced = np.all(x @ poly.A.T <= poly.b, axis=1)
    assert 0 < original.sum() < 2000
    assert np.array_equal(original, reduced)
    assert np.allclose(poly.to_weights(x), w, atol=1e-12)


def test_chebyshev_ball_of_the_triangle() -> None:
    # The 3-asset triangle has side sqrt(2), so its inside circle has radius 1/sqrt(6).
    poly = build_polytope(3)
    assert np.allclose(poly.to_weights(poly.centre), 1 / 3, atol=1e-6)
    assert poly.radius == pytest.approx(1 / np.sqrt(6), abs=1e-6)


def test_group_of_all_assets_with_limit_one_changes_nothing() -> None:
    poly = build_polytope(3, groups=[((0, 1, 2), 1.0)])
    assert poly.A.shape == (6, 2)


@pytest.mark.parametrize(
    ("n", "cap", "groups", "message"),
    [
        (4, 0.2, [], "Impossible"),
        (4, 1.0, [((0, 1), 0.4), ((2, 3), 0.4)], "Impossible"),
        (3, 1.0, [((0, 1, 2), 0.9)], "Impossible"),
        (4, 0.25, [], "too tight"),
        (3, 1.0, [((0, 5), 0.5)], "indices"),
    ],
)
def test_bad_rules_give_a_clear_error(n: int, cap: float, groups: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_polytope(n, cap, groups)
