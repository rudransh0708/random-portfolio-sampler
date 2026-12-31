"""The C++ samplers, called exactly like the Python ones in src/samplers.py."""

import numpy as np

from src import cpp_core
from src.polytope import Polytope


def run_chain(
    poly: Polytope,
    walk: cpp_core.Walk,
    n_samples: int,
    burn_in: int,
    thin: int,
    seed: int,
    start: np.ndarray | None,
) -> np.ndarray:
    """Run the C++ chain and turn its points into portfolios, one per row."""
    x = poly.centre if start is None else start
    kept = cpp_core.run_chain(poly.A, poly.b, x, walk, n_samples, burn_in, thin, seed)
    return poly.to_weights(kept)


def cpp_hit_and_run(
    poly: Polytope,
    n_samples: int,
    burn_in: int = 1000,
    thin: int = 10,
    seed: int = 0,
    start: np.ndarray | None = None,
) -> np.ndarray:
    """Hit-and-run in C++."""
    return run_chain(poly, cpp_core.Walk.hit_and_run, n_samples, burn_in, thin, seed, start)


def cpp_coordinate_hit_and_run(
    poly: Polytope,
    n_samples: int,
    burn_in: int = 1000,
    thin: int = 10,
    seed: int = 0,
    start: np.ndarray | None = None,
) -> np.ndarray:
    """Coordinate hit-and-run in C++."""
    return run_chain(poly, cpp_core.Walk.coordinate, n_samples, burn_in, thin, seed, start)
