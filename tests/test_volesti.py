"""Checks on our use of volesti. Skipped unless built with -DWITH_VOLESTI=ON."""

import numpy as np
import pytest

pytest.importorskip("src.volesti_core")

from experiments.compare_volesti import exact_thin_sample  # noqa: E402
from experiments.mixing import thin_polytope  # noqa: E402
from src.volesti_samplers import round_polytope  # noqa: E402
from tests.test_samplers import MAX_Z, mean_and_error, rejection_sample  # noqa: E402


@pytest.mark.parametrize("width", [0.1, 0.01, 0.001])
def test_rounding_is_undone_correctly(width: float) -> None:
    poly = thin_polytope(width)
    rounded = round_polytope(poly)
    rng = np.random.default_rng(1)
    # Points around the rounded centre, some inside and some outside.
    y = rounded.centre + rounded.radius * rng.standard_normal((5000, 9))
    w = rounded.to_weights(y)
    x = (w - poly.w0) @ poly.N
    inside_rounded = np.all(y @ rounded.A.T <= rounded.b, axis=1)
    inside_original = np.all(x @ poly.A.T <= poly.b, axis=1)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-12)
    assert 0 < inside_original.sum() < 5000
    assert np.array_equal(inside_rounded, inside_original)


def test_rounding_makes_the_thin_polytope_rounder() -> None:
    poly = thin_polytope(0.001)
    stretch = np.linalg.svd(round_polytope(poly).N, compute_uv=False)
    assert stretch[0] / stretch[-1] > 100


def test_exact_thin_sample_matches_plain_rejection() -> None:
    # Wide enough for plain Dirichlet rejection to work.
    width, limit = 0.5, 0.3
    ours = exact_thin_sample(width, 200_000, seed=2)
    truth = rejection_sample(10, 1.0, [((i, i + 1), limit) for i in range(0, 10, 2)], 1_000_000, 3)
    ours, truth = (np.hstack([w, w[:, ::2] + w[:, 1::2]]) for w in (ours, truth))
    centre = truth.mean(axis=0)
    for a, b in [(ours, truth), ((ours - centre) ** 2, (truth - centre) ** 2)]:
        (mean_a, error_a), (mean_b, error_b) = mean_and_error(a), mean_and_error(b)
        assert np.all(np.abs(mean_a - mean_b) / np.hypot(error_a, error_b) < MAX_Z)
