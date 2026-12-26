"""Measure mixing with r-hat and ESS per second. Run: python3 -m experiments.mixing"""

import time
from collections.abc import Callable

import cvxpy as cp
import numpy as np

from src.diagnostics import ess, r_hat
from src.polytope import Polytope, build_polytope
from src.samplers import coordinate_hit_and_run, hit_and_run

CHAINS, SAMPLES, THIN, BURN_IN = 4, 10_000, 5, 5_000
SAMPLERS = {"hit-and-run": hit_and_run, "coordinate": coordinate_hit_and_run}


def thin_polytope(width: float) -> Polytope:
    """Ten assets in five pairs. Each pair's total can only vary by `width`.

    Four directions (moving money between pairs) are narrow; five (moving money
    inside a pair) stay long.
    """
    limit = 0.2 + width / 5  # the other four pairs at their limit leave 0.2 - 4 * width / 5
    return build_polytope(10, groups=[((i, i + 1), limit) for i in range(0, 10, 2)])


def far_start(poly: Polytope, seed: int) -> np.ndarray:
    """Go to the furthest point in a random direction, then 10% back to the centre."""
    c = np.random.default_rng(seed).standard_normal(poly.centre.size)
    x = cp.Variable(poly.centre.size)
    cp.Problem(cp.Maximize(c @ x), [poly.A @ x <= poly.b]).solve(solver=cp.CLARABEL)
    return poly.centre + 0.9 * (x.value - poly.centre)


def measure(poly: Polytope, sampler: Callable) -> tuple[float, float, float]:
    """Return (worst r-hat, worst ESS, seconds) over all weights. Time includes burn-in."""
    starts = [far_start(poly, seed) for seed in range(CHAINS)]
    begin = time.perf_counter()
    runs = [
        sampler(poly, SAMPLES, BURN_IN, THIN, seed=100 + i, start=x)
        for i, x in enumerate(starts)
    ]
    seconds = time.perf_counter() - begin
    by_weight = np.stack(runs).transpose(2, 0, 1)
    return max(map(r_hat, by_weight)), min(map(ess, by_weight)), seconds


def main() -> None:
    problems = {f"{n} assets": build_polytope(n) for n in (5, 10, 20, 50)}
    problems |= {f"thin, width {w}": thin_polytope(w) for w in (0.1, 0.01, 0.001)}
    steps = CHAINS * (BURN_IN + SAMPLES * THIN)
    print(f"{CHAINS} chains, {steps:,} steps in total per row; worst weight shown")
    print(f"{'polytope':<18}{'sampler':<13}{'r-hat':>7}{'ESS':>8}{'sec':>6}{'ESS/sec':>9}")
    for name, poly in problems.items():
        for label, sampler in SAMPLERS.items():
            worst_r, worst_ess, sec = measure(poly, sampler)
            print(
                f"{name:<18}{label:<13}{worst_r:>7.3f}{worst_ess:>8.0f}"
                f"{sec:>6.1f}{worst_ess / sec:>9.0f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
