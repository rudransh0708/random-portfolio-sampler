"""Time the Python and C++ samplers on the same problems. Run: python3 -m experiments.speed"""

import time
from collections.abc import Callable

import numpy as np

from experiments.mixing import far_start
from src.cpp_samplers import cpp_coordinate_hit_and_run, cpp_hit_and_run
from src.polytope import Polytope, build_polytope
from src.samplers import coordinate_hit_and_run, hit_and_run

REPEATS, SAMPLES, THIN = 7, 5_000, 5
PAIRS = {
    "hit-and-run": (hit_and_run, cpp_hit_and_run),
    "coordinate": (coordinate_hit_and_run, cpp_coordinate_hit_and_run),
}


def microseconds_per_step(sampler: Callable, poly: Polytope, start: np.ndarray, seed: int) -> float:
    begin = time.perf_counter()
    sampler(poly, SAMPLES, burn_in=0, thin=THIN, seed=seed, start=start)
    return (time.perf_counter() - begin) / (SAMPLES * THIN) * 1e6


def compare(poly: Polytope, pair: tuple[Callable, Callable]) -> np.ndarray:
    """Time both versions in turn from the same start. Returns repeats x (Python, C++)."""
    start = far_start(poly, 0)
    for sampler in pair:
        microseconds_per_step(sampler, poly, start, seed=0)  # warm-up, not counted
    return np.array(
        [[microseconds_per_step(s, poly, start, seed) for s in pair] for seed in range(REPEATS)]
    )


def main() -> None:
    print(f"{REPEATS} repeats of {SAMPLES * THIN:,} steps; microseconds per step, median (min-max)")
    print(f"{'assets':<8}{'sampler':<13}{'Python':>20}{'C++':>20}{'speed-up':>10}")
    for n in (5, 10, 20, 50):
        for name, pair in PAIRS.items():
            times = compare(build_polytope(n), pair)
            mid, low, high = np.median(times, axis=0), times.min(axis=0), times.max(axis=0)
            cells = [f"{m:.2f} ({a:.2f}-{b:.2f})" for m, a, b in zip(mid, low, high, strict=True)]
            print(f"{n:<8}{name:<13}{cells[0]:>20}{cells[1]:>20}{mid[0] / mid[1]:>9.0f}x", flush=True)


if __name__ == "__main__":
    main()
