"""Compare our C++ samplers with volesti's walks.

Run: python3 -m experiments.compare_volesti

Quality (correctness, r-hat, ESS) comes from long runs, several at a time. Speed
comes from separate short runs, one at a time. ESS per second combines the two.
Limits fixed before the first run: r-hat below 1.01, then averages within 4
standard errors, and points at most 1e-9 outside.
"""

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from experiments.mixing import far_start, thin_polytope
from src.cpp_samplers import cpp_coordinate_hit_and_run, cpp_hit_and_run
from src.diagnostics import ess, r_hat
from src.polytope import Polytope, build_polytope
from src.volesti_samplers import (
    round_polytope,
    volesti_billiard,
    volesti_coordinate,
    volesti_hit_and_run,
)
from tests.test_samplers import FUND_GROUPS, rejection_sample

CHAINS, STEPS, BURN_IN = 4, 500_000, 100_000
REPEATS, TIMED_STEPS = 5, 50_000
MAX_R_HAT, MAX_Z, TOL = 1.01, 4.0, 1e-9
OURS = {"ours hit-and-run": cpp_hit_and_run, "ours coordinate": cpp_coordinate_hit_and_run}
VOLESTI = {
    "volesti hit-and-run": volesti_hit_and_run,
    "volesti coordinate": volesti_coordinate,
    "volesti billiard": volesti_billiard,
}
SAMPLERS = OURS | VOLESTI
WIDTHS = {"thin 0.1": 0.1, "thin 0.01": 0.01, "thin 0.001": 0.001}
PAIRS = [((i, i + 1), None) for i in range(0, 10, 2)]


@dataclass(frozen=True)
class Quality:
    worst_r_hat: float
    worst_ess: float
    gap: float  # largest gap from the true means and variances, in standard errors
    outside: int  # points more than TOL outside
    excess: float  # how far the furthest point is outside (negative: inside)


def build(problem: str) -> Polytope:
    if problem == "11 funds":
        return build_polytope(11, 0.25, FUND_GROUPS)
    return build_polytope(50) if problem == "50 assets" else thin_polytope(WIDTHS[problem])


def exact_thin_sample(width: float, count: int, seed: int) -> np.ndarray:
    """Independent uniform draws from thin_polytope, using no random walk.

    Let gap_k be how far pair k's total is below its limit. The five gaps are
    positive and add up to `width`, so width * Dirichlet(1, ..., 1) covers them
    evenly. A pair with total s has a segment of splits with length proportional
    to s, so keep a draw with probability proportional to the product of totals.
    """
    rng = np.random.default_rng(seed)
    limit = 0.2 + width / 5
    totals = limit - width * rng.dirichlet(np.ones(5), size=count)
    totals = totals[rng.random(count) < np.prod(totals / limit, axis=1)]
    first = totals * rng.random(totals.shape)
    return np.stack([first, totals - first], axis=2).reshape(-1, 10)


def true_sample(problem: str) -> np.ndarray:
    """Independent draws from the right answer."""
    if problem == "11 funds":
        return rejection_sample(11, 0.25, FUND_GROUPS, 2_000_000, seed=20)
    if problem == "50 assets":
        return np.random.default_rng(20).dirichlet(np.ones(50), size=500_000)
    return exact_thin_sample(WIDTHS[problem], 1_000_000, seed=20)


def columns(problem: str, w: np.ndarray) -> np.ndarray:
    """The numbers to check: every weight, plus every group or pair total."""
    groups = {"11 funds": FUND_GROUPS, "50 assets": []}.get(problem, PAIRS)
    totals = [w[..., list(members)].sum(axis=-1) for members, _ in groups]
    return np.concatenate([w, *[t[..., None] for t in totals]], axis=-1)


def same_start(poly: Polytope, target: Polytope, seed: int) -> np.ndarray:
    """The far starting portfolio of `poly`, in the coordinates of `target`."""
    w = poly.to_weights(far_start(poly, seed))
    return np.linalg.lstsq(target.N, w - target.w0, rcond=None)[0]


def quality(problem: str, name: str, rounded: bool) -> Quality:
    poly = build(problem)
    target = round_polytope(poly) if rounded else poly
    runs = [
        SAMPLERS[name](target, STEPS, BURN_IN, 1, 100 + i, same_start(poly, target, i))
        for i in range(CHAINS)
    ]
    excess = np.concatenate([(((w - poly.w0) @ poly.N) @ poly.A.T - poly.b).max(axis=1) for w in runs])
    chains = columns(problem, np.stack(runs)).transpose(2, 0, 1)
    truth = columns(problem, true_sample(problem))
    r_hats, sizes, gaps = [], [], []
    for values, exact in zip(chains, truth.T, strict=True):
        centre = exact.mean()
        r_hats.append(r_hat(values))
        sizes.append(ess(values))
        for a, b in [(values, exact), ((values - centre) ** 2, (exact - centre) ** 2)]:
            error = np.hypot(a.std() / np.sqrt(ess(a)), b.std() / np.sqrt(b.size))
            gaps.append(abs(a.mean() - b.mean()) / error)
    return Quality(max(r_hats), min(sizes), max(gaps), int((excess > TOL).sum()), excess.max())


def speeds(problem: str, cases: list[tuple[str, bool]]) -> np.ndarray:
    """Microseconds per step, repeats x cases, taking the cases in turn."""
    poly = build(problem)
    targets = [round_polytope(poly) if rounded else poly for _, rounded in cases]
    starts = [same_start(poly, target, 0) for target in targets]
    times = np.empty((REPEATS, len(cases)))
    for repeat in range(REPEATS):
        for j, (name, _) in enumerate(cases):
            begin = time.perf_counter()
            SAMPLERS[name](targets[j], TIMED_STEPS, 0, 1, repeat, starts[j])
            times[repeat, j] = (time.perf_counter() - begin) / TIMED_STEPS * 1e6
    return times


def verdict(q: Quality) -> str:
    if q.outside:
        return "LEAVES"
    if q.worst_r_hat >= MAX_R_HAT:
        return "not mixed"
    return "correct" if q.gap < MAX_Z else "WRONG"


def cases_for(problem: str) -> list[tuple[str, bool]]:
    """(sampler name, use volesti's rounding?) for one problem."""
    cases = [(name, False) for name in SAMPLERS]
    if problem in WIDTHS:
        cases += [(name, True) for name in VOLESTI]
    return cases


def main() -> None:
    plan = {problem: cases_for(problem) for problem in ("11 funds", "50 assets", *WIDTHS)}
    timings = {problem: speeds(problem, cases) for problem, cases in plan.items()}
    print(f"{CHAINS} chains of {STEPS:,} steps after {BURN_IN:,} burn-in; {REPEATS} timings each")
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {
            (problem, name, rounded): pool.submit(quality, problem, name, rounded)
            for problem, cases in plan.items()
            for name, rounded in cases
        }
        for problem, cases in plan.items():
            print(f"\n{problem:<30}{'verdict':<11}{'gap':>6}{'r-hat':>8}{'ESS':>9}"
                  f"{'us/step (min-max)':>22}{'ESS/sec':>10}{'outside':>9}{'worst':>10}")
            for j, (name, rounded) in enumerate(cases):
                q, us = jobs[problem, name, rounded].result(), timings[problem][:, j]
                rate = q.worst_ess / (CHAINS * STEPS) / (np.median(us) * 1e-6)
                spread = f"{np.median(us):.2f} ({us.min():.2f}-{us.max():.2f})"
                label = f"{name}, rounded" if rounded else name
                print(f"{label:<30}{verdict(q):<11}{q.gap:>6.1f}{q.worst_r_hat:>8.3f}"
                      f"{q.worst_ess:>9.0f}{spread:>22}{rate:>10.0f}{q.outside:>9}"
                      f"{q.excess:>10.0e}", flush=True)


if __name__ == "__main__":
    main()
