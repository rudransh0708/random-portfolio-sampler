"""Choose portfolios from past returns with CVXPY, and check each solution."""

from collections.abc import Sequence
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd

from src.polytope import Group, weight_rules

DAYS = 252  # trading days used to turn daily numbers into yearly ones
TRAINING_YEARS = 3
CAP = 0.25
GROUPS = {
    "Cyclical": ["XLB", "XLF", "XLRE", "XLY"],
    "Sensitive": ["XLC", "XLE", "XLI", "XLK"],
    "Defensive": ["XLP", "XLU", "XLV"],
}
GROUP_LIMIT = 0.5
RISK_AVERSION = 5.0
CHECK_TOL = 1e-6  # every check in Solution.errors must be below this
BINDING_TOL = 1e-5  # a rule with less room than this counts as binding


@dataclass(frozen=True)
class Solution:
    """Minimises w' P w + q' w under G w <= h and sum(w) = 1."""

    status: str
    weights: np.ndarray
    duals: np.ndarray  # one per row of G: how much the goal improves per unit of extra room
    errors: dict[str, float]


def group_rules(funds: Sequence[str]) -> list[Group]:
    """The group limits, with fund names turned into column numbers."""
    return [([funds.index(f) for f in names], GROUP_LIMIT) for names in GROUPS.values()]


def rule_names(funds: Sequence[str]) -> list[str]:
    """Names for the rows of weight_rules, in the same order."""
    floors, caps = [f"{f} >= 0%" for f in funds], [f"{f} <= {CAP:.0%}" for f in funds]
    return floors + caps + [f"{g} <= {GROUP_LIMIT:.0%}" for g in GROUPS]


def training_returns(returns: pd.DataFrame, test_year: int) -> pd.DataFrame:
    """The three calendar years before the test year, and nothing else."""
    years = returns.index.year
    return returns[(years >= test_year - TRAINING_YEARS) & (years < test_year)]


def yearly_mean_and_cov(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Plain average and covariance of daily returns, times 252."""
    return returns.mean().to_numpy() * DAYS, returns.cov().to_numpy() * DAYS


def optimality_errors(
    P: np.ndarray, q: np.ndarray, G: np.ndarray, h: np.ndarray,
    w: np.ndarray, duals: np.ndarray, sum_dual: float,
) -> dict[str, float]:
    """How far a solution is from obeying the rules and the optimality (KKT) conditions."""
    room = h - G @ w
    pull = 2 * P @ w + q + G.T @ duals + sum_dual  # must be zero: all forces balance
    return {
        "rule violation": max(float(np.max(-room)), abs(float(w.sum()) - 1), 0.0),
        "unbalanced force": float(np.max(np.abs(pull))),
        "negative dual": max(float(np.max(-duals)), 0.0),
        "dual on a loose rule": float(np.max(np.abs(duals * room))),
    }


def solve(P: np.ndarray, q: np.ndarray, groups: Sequence[Group]) -> Solution:
    """Solve the problem with CVXPY and measure the errors of the answer."""
    G, h = weight_rules(len(q), CAP, groups)
    w = cp.Variable(len(q))
    limits, total = G @ w <= h, cp.sum(w) == 1
    problem = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(P)) + q @ w), [limits, total])
    problem.solve(solver=cp.CLARABEL)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"Portfolio solve failed: {problem.status}")
    errors = optimality_errors(P, q, G, h, w.value, limits.dual_value, float(total.dual_value))
    return Solution(problem.status, w.value, limits.dual_value, errors)


def choose_portfolios(returns: pd.DataFrame, test_year: int) -> dict[str, Solution]:
    """Minimum variance and mean-variance portfolios for one test year."""
    mean, cov = yearly_mean_and_cov(training_returns(returns, test_year))
    groups = group_rules(list(returns.columns))
    return {
        "Minimum variance": solve(cov, np.zeros(len(mean)), groups),
        "Mean-variance": solve(RISK_AVERSION / 2 * cov, -mean, groups),
    }


def performance(returns: pd.DataFrame, weights: np.ndarray, bill_rate: float) -> dict[str, np.ndarray]:
    """Return, volatility and Sharpe ratio over one year, for one portfolio per row.

    Weights go back to their targets every day, at no cost.
    """
    daily = returns.to_numpy() @ np.atleast_2d(weights).T
    total = np.prod(1 + daily, axis=0) - 1
    volatility = daily.std(axis=0, ddof=1) * np.sqrt(DAYS)
    return {"Return": total, "Volatility": volatility, "Sharpe": (total - bill_rate) / volatility}


def percent_beaten(values: np.ndarray, value: float, low_is_good: bool) -> float:
    """Share of random portfolios that are worse, in percent. Higher is always better."""
    return 100 * float(np.mean(values > value if low_is_good else values < value))
