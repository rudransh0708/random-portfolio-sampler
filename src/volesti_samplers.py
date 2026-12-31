"""volesti's walks, called like our own samplers, and its rounding."""

from collections.abc import Callable

import numpy as np

from src import volesti_core
from src.polytope import Polytope, chebyshev_centre


def round_polytope(poly: Polytope) -> Polytope:
    """Stretch a thin polytope into a rounder one with volesti.

    volesti gives x = T y + shift. Putting that into w = w0 + N x gives
    w = (w0 + N shift) + (N T) y, so to_weights on the result undoes the rounding.
    """
    A, b, T, shift = volesti_core.round_polytope(poly.A, poly.b)
    centre, radius = chebyshev_centre(A, b)
    return Polytope(A, b, poly.N @ T, poly.w0 + poly.N @ shift, centre, radius)


def make_sampler(name: str, core: Callable) -> Callable:
    """Give one volesti walk the same arguments as our samplers."""

    def sampler(
        poly: Polytope,
        n_samples: int,
        burn_in: int = 1000,
        thin: int = 10,
        seed: int = 0,
        start: np.ndarray | None = None,
    ) -> np.ndarray:
        x = poly.centre if start is None else start
        return poly.to_weights(core(poly.A, poly.b, x, n_samples, burn_in, thin, seed))

    sampler.__name__ = name
    return sampler


volesti_hit_and_run = make_sampler("volesti_hit_and_run", volesti_core.hit_and_run)
volesti_coordinate = make_sampler("volesti_coordinate", volesti_core.coordinate)
volesti_billiard = make_sampler("volesti_billiard", volesti_core.billiard)
