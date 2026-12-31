"""Checks that the C++ code agrees with the Python code.

The samplers also run through every test in test_samplers.py. Limit fixed before
the first run: averages within 4 standard errors.
"""

from collections.abc import Callable

import numpy as np
import pytest

from src import cpp_core
from src.cpp_samplers import cpp_coordinate_hit_and_run, cpp_hit_and_run
from src.polytope import build_polytope
from src.samplers import chord_limits, coordinate_hit_and_run, hit_and_run
from tests.test_samplers import FUND_GROUPS, MAX_Z, assert_same_mean, mean_and_error


def test_chord_limits_equal_the_python_version() -> None:
    poly = build_polytope(11, 0.25, FUND_GROUPS)
    rng = np.random.default_rng(1)
    for x in cpp_core.run_chain(poly.A, poly.b, poly.centre, cpp_core.Walk.hit_and_run, 500, 0, 5, 2):
        slack, rate = poly.b - poly.A @ x, poly.A @ rng.standard_normal(10)
        assert cpp_core.chord_limits(slack, rate) == chord_limits(slack, rate)


@pytest.mark.parametrize(
    ("cpp", "python"),
    [(cpp_hit_and_run, hit_and_run), (cpp_coordinate_hit_and_run, coordinate_hit_and_run)],
)
def test_same_means_and_variances_as_python(cpp: Callable, python: Callable) -> None:
    poly = build_polytope(11, 0.25, FUND_GROUPS)
    a = cpp(poly, 20_000, thin=20, seed=3)
    b = python(poly, 20_000, thin=20, seed=4)
    for values_a, values_b in [(a, b), ((a - 1 / 11) ** 2, (b - 1 / 11) ** 2)]:
        mean_a, error_a = mean_and_error(values_a)
        mean_b, error_b = mean_and_error(values_b)
        assert np.all(np.abs(mean_a - mean_b) / np.hypot(error_a, error_b) < MAX_Z)


def test_coordinate_matches_dirichlet_with_50_assets() -> None:
    w = cpp_coordinate_hit_and_run(build_polytope(50), 20_000, burn_in=20_000, thin=100, seed=5)
    assert_same_mean(w, 1 / 50)
    assert_same_mean((w - 1 / 50) ** 2, 49 / (50**2 * 51))


@pytest.mark.parametrize("bad", [{"thin": 0}, {"n_samples": -1}, {"start": np.zeros(3)}])
def test_bad_inputs_are_refused(bad: dict) -> None:
    with pytest.raises(ValueError):
        cpp_hit_and_run(build_polytope(5), **{"n_samples": 10, **bad})
