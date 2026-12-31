"""Checks of the samplers against answers we know from elsewhere.

Limits fixed before the first run: rules within 1e-9, averages within 4 standard
errors, Kolmogorov-Smirnov p-value above 0.001. For the 11-fund test also r-hat
below 1.01 and ESS above 1,000.
"""

from collections.abc import Callable, Sequence

import numpy as np
import pytest
from scipy.stats import ks_2samp

from experiments.mixing import far_start
from src.cpp_samplers import cpp_coordinate_hit_and_run, cpp_hit_and_run
from src.diagnostics import ess, r_hat
from src.polytope import Group, build_polytope
from src.samplers import chord_limits, coordinate_hit_and_run, hit_and_run

RULE_TOL = 1e-9
MAX_Z = 4.0
MIN_P = 0.001
MAX_R_HAT = 1.01
MIN_ESS = 1000
SAMPLERS = [hit_and_run, coordinate_hit_and_run, cpp_hit_and_run, cpp_coordinate_hit_and_run]
CASES = [
    (3, 0.5, []),
    (4, 0.4, []),
    (5, 0.4, [((0, 1), 0.5)]),
]

# 11 sector funds: XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY, at most 25% each.
FUND_GROUPS = [
    ((0, 3, 7, 10), 0.5),  # cyclical: XLB XLF XLRE XLY
    ((1, 2, 4, 5), 0.5),  # sensitive: XLC XLE XLI XLK
    ((6, 8, 9), 0.5),  # defensive: XLP XLU XLV
]


def rejection_sample(
    n: int, cap: float, groups: Sequence[Group], count: int, seed: int
) -> np.ndarray:
    """Draw from the Dirichlet and throw away rule breakers. Uses no code from src."""
    w = np.random.default_rng(seed).dirichlet(np.ones(n), size=count)
    ok = w.max(axis=1) <= cap
    for members, limit in groups:
        ok &= w[:, list(members)].sum(axis=1) <= limit
    return w[ok]


def mean_and_error(values: np.ndarray, batches: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Mean of each column and its standard error, from the spread of batch means."""
    means = np.array([part.mean(axis=0) for part in np.array_split(values, batches)])
    return values.mean(axis=0), means.std(axis=0, ddof=1) / np.sqrt(batches)


def assert_same_mean(values: np.ndarray, expected: float) -> None:
    mean, error = mean_and_error(values)
    assert np.all(np.abs(mean - expected) / error < MAX_Z)


def test_chord_limits_in_a_box() -> None:
    # Box -1 <= x, y <= 1, standing at (0.5, 0).
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    slack = np.ones(4) - A @ np.array([0.5, 0.0])
    assert chord_limits(slack, A @ np.array([1.0, 0.0])) == pytest.approx((-1.5, 0.5))
    assert chord_limits(slack, A @ np.array([0.0, 1.0])) == pytest.approx((-1.0, 1.0))
    assert chord_limits(slack, A @ np.array([-0.6, 0.8])) == pytest.approx((-0.5 / 0.6, 1.25))


def test_chord_ends_touch_the_boundary() -> None:
    poly = build_polytope(5, cap=0.4, groups=[((0, 1), 0.5)])
    rng = np.random.default_rng(2)
    for _ in range(200):
        d = rng.standard_normal(4)
        limits = chord_limits(poly.b - poly.A @ poly.centre, poly.A @ d)
        assert limits[0] < 0 < limits[1]
        for t in limits:
            assert np.min(poly.b - poly.A @ (poly.centre + t * d)) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("sampler", SAMPLERS)
def test_every_sample_obeys_every_rule(sampler: Callable) -> None:
    groups = [(range(0, 7), 0.5), (range(7, 14), 0.4)]
    w = sampler(build_polytope(20, cap=0.15, groups=groups), 5000, thin=5, seed=3)
    assert np.abs(w.sum(axis=1) - 1).max() < RULE_TOL
    assert w.min() > -RULE_TOL
    assert w.max() < 0.15 + RULE_TOL
    for members, limit in groups:
        assert w[:, list(members)].sum(axis=1).max() < limit + RULE_TOL


@pytest.mark.parametrize("sampler", SAMPLERS)
@pytest.mark.parametrize("n", [3, 5, 10])
def test_matches_dirichlet_mean_and_variance(sampler: Callable, n: int) -> None:
    w = sampler(build_polytope(n), 10_000, thin=2 * n, seed=4)
    assert_same_mean(w, 1 / n)
    assert_same_mean((w - 1 / n) ** 2, (n - 1) / (n**2 * (n + 1)))


@pytest.mark.parametrize("sampler", SAMPLERS)
@pytest.mark.parametrize(("n", "cap", "groups"), CASES)
def test_matches_rejection_sampling(
    sampler: Callable, n: int, cap: float, groups: list
) -> None:
    ours = sampler(build_polytope(n, cap, groups), 10_000, thin=30, seed=5)
    truth = rejection_sample(n, cap, groups, 200_000, seed=6)
    assert len(truth) > 10_000
    for power in (1, 2):
        mean, error = mean_and_error(ours**power)
        true_mean, true_error = mean_and_error(truth**power)
        assert np.all(np.abs(mean - true_mean) / np.hypot(error, true_error) < MAX_Z)
    for i in range(n):
        assert ks_2samp(ours[:, i], truth[:, i]).pvalue > MIN_P


def add_group_totals(w: np.ndarray) -> np.ndarray:
    """Append one column per fund group holding that group's total weight."""
    totals = [w[..., list(members)].sum(axis=-1) for members, _ in FUND_GROUPS]
    return np.concatenate([w, np.stack(totals, axis=-1)], axis=-1)


# C++ is fast, so it gets 20 times more samples and a stricter comparison.
@pytest.mark.parametrize(
    ("sampler", "samples", "draws"),
    [
        (hit_and_run, 5000, 400_000),
        (coordinate_hit_and_run, 5000, 400_000),
        (cpp_hit_and_run, 100_000, 4_000_000),
        (cpp_coordinate_hit_and_run, 100_000, 4_000_000),
    ],
)
def test_eleven_funds_match_rejection_sampling(
    sampler: Callable, samples: int, draws: int
) -> None:
    poly = build_polytope(11, 0.25, FUND_GROUPS)
    runs = [
        sampler(poly, samples, burn_in=5000, thin=20, seed=10 + i, start=far_start(poly, i))
        for i in range(4)
    ]
    chains = add_group_totals(np.stack(runs))  # chain, sample, column
    ours = chains.reshape(-1, chains.shape[-1])
    truth = add_group_totals(rejection_sample(11, 0.25, FUND_GROUPS, draws, seed=20))

    mean, error = mean_and_error(ours)
    true_mean, true_error = mean_and_error(truth)
    z_mean = np.abs(mean - true_mean) / np.hypot(error, true_error)
    var, error = mean_and_error((ours - true_mean) ** 2)
    true_var, true_error = mean_and_error((truth - true_mean) ** 2)
    z_var = np.abs(var - true_var) / np.hypot(error, true_error)
    worst_r_hat = max(r_hat(column) for column in chains.transpose(2, 0, 1))
    worst_ess = min(ess(column) for column in chains.transpose(2, 0, 1))
    print(
        f"{sampler.__name__}: {len(truth)} rejection samples, worst z mean {z_mean.max():.2f}, "
        f"worst z variance {z_var.max():.2f}, r-hat {worst_r_hat:.4f}, ESS {worst_ess:.0f}"
    )

    assert ours[:, :11].min() > -RULE_TOL
    assert ours[:, :11].max() < 0.25 + RULE_TOL
    assert ours[:, 11:].max() < 0.5 + RULE_TOL
    assert z_mean.max() < MAX_Z
    assert z_var.max() < MAX_Z
    assert worst_r_hat < MAX_R_HAT
    assert worst_ess > MIN_ESS


@pytest.mark.parametrize("sampler", SAMPLERS)
def test_seed_makes_runs_repeatable(sampler: Callable) -> None:
    poly = build_polytope(4)
    assert np.array_equal(sampler(poly, 50, seed=7), sampler(poly, 50, seed=7))
    assert not np.array_equal(sampler(poly, 50, seed=7), sampler(poly, 50, seed=8))


def test_start_outside_is_refused() -> None:
    poly = build_polytope(3)
    with pytest.raises(ValueError, match="starting point"):
        hit_and_run(poly, 10, start=np.array([5.0, 5.0]))
