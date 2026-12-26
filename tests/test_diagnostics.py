"""Checks of r-hat and ESS on chains where the right answer is known."""

import numpy as np
import pytest

from src.diagnostics import ess, r_hat


def ar1_chains(rho: float, length: int, seed: int) -> np.ndarray:
    """Four chains where each value is rho times the last one plus noise."""
    noise = np.random.default_rng(seed).standard_normal((4, length))
    chains = noise.copy()
    for t in range(1, length):
        chains[:, t] = rho * chains[:, t - 1] + np.sqrt(1 - rho**2) * noise[:, t]
    return chains


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
def test_ess_matches_the_ar1_formula(rho: float) -> None:
    expected = 4 * 20_000 * (1 - rho) / (1 + rho)
    assert ess(ar1_chains(rho, 20_000, seed=1)) == pytest.approx(expected, rel=0.1)


def test_r_hat_is_one_for_good_chains_and_large_for_bad_ones() -> None:
    chains = ar1_chains(0.0, 2000, seed=2)
    assert r_hat(chains) < 1.01
    assert r_hat(chains + np.array([[0.0], [0.0], [0.0], [3.0]])) > 1.5
    assert r_hat(chains + np.linspace(0, 3, 2000)) > 1.2
