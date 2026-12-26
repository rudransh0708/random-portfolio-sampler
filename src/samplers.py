"""Hit-and-run and coordinate hit-and-run on {x : A x <= b}."""

from collections.abc import Callable

import numpy as np

from src.polytope import Polytope

# Given the random generator and the dimension, return a direction to move in.
DirectionPicker = Callable[[np.random.Generator, int], np.ndarray]


def chord_limits(slack: np.ndarray, rate: np.ndarray) -> tuple[float, float]:
    """Find how far we can move along a line before leaving the polytope.

    At step t, wall i has slack_i - t * rate_i of room left, where
    slack = b - A x (room now) and rate = A d (how fast we approach the wall).
    Returns (t_min, t_max) with t_min <= 0 <= t_max.
    """
    ahead = rate > 0
    behind = rate < 0
    t_max = np.min(slack[ahead] / rate[ahead])
    t_min = np.max(slack[behind] / rate[behind])
    return float(t_min), float(t_max)


def random_direction(rng: np.random.Generator, dim: int) -> np.ndarray:
    """A direction chosen evenly from all directions."""
    d = rng.standard_normal(dim)
    return d / np.linalg.norm(d)


def coordinate_direction(rng: np.random.Generator, dim: int) -> np.ndarray:
    """One of the coordinate axes of x, chosen at random."""
    d = np.zeros(dim)
    d[rng.integers(dim)] = 1.0
    return d


def step(poly: Polytope, x: np.ndarray, d: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Jump to a uniform point on the chord through x in direction d."""
    slack = np.maximum(poly.b - poly.A @ x, 0.0)  # rounding can give -1e-17
    t_min, t_max = chord_limits(slack, poly.A @ d)
    return x + rng.uniform(t_min, t_max) * d


def run_chain(
    poly: Polytope,
    pick: DirectionPicker,
    n_samples: int,
    burn_in: int,
    thin: int,
    seed: int,
    start: np.ndarray | None,
) -> np.ndarray:
    """Take burn_in steps, then keep every thin-th point. Returns one portfolio per row."""
    rng = np.random.default_rng(seed)
    x = poly.centre if start is None else start
    if np.any(poly.A @ x > poly.b):
        raise ValueError("The starting point breaks the rules.")
    dim = x.size
    for _ in range(burn_in):
        x = step(poly, x, pick(rng, dim), rng)
    kept = np.empty((n_samples, dim))
    for i in range(n_samples):
        for _ in range(thin):
            x = step(poly, x, pick(rng, dim), rng)
        kept[i] = x
    return poly.to_weights(kept)


def hit_and_run(
    poly: Polytope,
    n_samples: int,
    burn_in: int = 1000,
    thin: int = 10,
    seed: int = 0,
    start: np.ndarray | None = None,
) -> np.ndarray:
    """Sample valid portfolios, moving in a fully random direction each step."""
    return run_chain(poly, random_direction, n_samples, burn_in, thin, seed, start)


def coordinate_hit_and_run(
    poly: Polytope,
    n_samples: int,
    burn_in: int = 1000,
    thin: int = 10,
    seed: int = 0,
    start: np.ndarray | None = None,
) -> np.ndarray:
    """Sample valid portfolios, moving along one coordinate axis of x each step."""
    return run_chain(poly, coordinate_direction, n_samples, burn_in, thin, seed, start)
