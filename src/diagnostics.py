"""Mixing checks for several chains of one number: split r-hat and ESS."""

import numpy as np


def split_chains(chains: np.ndarray) -> np.ndarray:
    """Cut each chain (one per row) in half, so a drifting chain disagrees with itself."""
    half = chains.shape[1] // 2
    return np.vstack([chains[:, :half], chains[:, -half:]])


def variance_parts(chains: np.ndarray) -> tuple[float, float]:
    """Return (average variance within chains, pooled variance estimate)."""
    length = chains.shape[1]
    within = chains.var(axis=1, ddof=1).mean()
    between = chains.mean(axis=1).var(ddof=1)
    return float(within), float((length - 1) / length * within + between)


def r_hat(chains: np.ndarray) -> float:
    """Split r-hat: close to 1 when all half-chains look alike."""
    within, pooled = variance_parts(split_chains(chains))
    return float(np.sqrt(pooled / within))


def autocovariance(chain: np.ndarray) -> np.ndarray:
    """Autocovariance at every lag, computed with the FFT."""
    centred = chain - chain.mean()
    f = np.fft.rfft(centred, 2 * chain.size)
    return np.fft.irfft(f * np.conj(f))[: chain.size] / chain.size


def ess(chains: np.ndarray) -> float:
    """Effective sample size over all chains (Geyer's rule, as used by Stan)."""
    halves = split_chains(chains)
    count, length = halves.shape
    within, pooled = variance_parts(halves)
    acov = np.mean([autocovariance(c) for c in halves], axis=0) * length / (length - 1)
    rho = 1.0 - (within - acov) / pooled
    rho[0] = 1.0
    pairs = rho[: length // 2 * 2].reshape(-1, 2).sum(axis=1)
    negative = np.flatnonzero(pairs <= 0)
    pairs = pairs[: negative[0]] if negative.size else pairs
    tau = 2.0 * np.minimum.accumulate(pairs).sum() - 1.0
    return float(count * length / max(tau, 1.0 / np.log10(count * length)))
