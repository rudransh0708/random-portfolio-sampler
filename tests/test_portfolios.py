"""Checks of the portfolio study on made-up returns. Nothing here reads data/ or goes online."""

import numpy as np
import pandas as pd
import pytest

from src.market_data import FUNDS
from src.portfolios import (
    CAP,
    CHECK_TOL,
    GROUPS,
    RISK_AVERSION,
    choose_portfolios,
    group_rules,
    percent_beaten,
    performance,
    solve,
    training_returns,
    yearly_mean_and_cov,
)
from tests.test_samplers import rejection_sample


@pytest.fixture(name="returns")
def made_up_returns() -> pd.DataFrame:
    """Seven years of random daily returns with a shared market move."""
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2019-01-01", "2025-12-31")
    market = rng.normal(0.0004, 0.01, (len(days), 1))
    own = rng.normal(0.0, 0.006, (len(days), len(FUNDS)))
    return pd.DataFrame(market * np.linspace(0.5, 1.5, len(FUNDS)) + own, days, FUNDS)


def test_groups_hold_every_fund_once() -> None:
    assert sorted(f for names in GROUPS.values() for f in names) == sorted(FUNDS)


@pytest.mark.parametrize("year", [2022, 2023, 2024, 2025])
def test_training_uses_exactly_the_three_years_before(returns: pd.DataFrame, year: int) -> None:
    used = training_returns(returns, year).index
    assert sorted(set(used.year)) == [year - 3, year - 2, year - 1]
    assert len(used) == np.isin(returns.index.year, [year - 3, year - 2, year - 1]).sum()


@pytest.mark.parametrize("year", [2022, 2023, 2024, 2025])
def test_no_test_year_data_reaches_the_choice(returns: pd.DataFrame, year: int) -> None:
    before = choose_portfolios(returns, year)
    changed = returns.copy()
    changed.loc[changed.index.year >= year] = np.nan  # any use of this would spoil the answer
    after = choose_portfolios(changed, year)
    for name in before:
        np.testing.assert_array_equal(before[name].weights, after[name].weights)
    # A change one year earlier must be noticed, or this test proves nothing. Swapping
    # the funds around (first with last, and so on) makes the calm ones look wild.
    changed = returns.copy()
    last_year = changed.index.year == year - 1
    changed.loc[last_year] = 3 * changed.loc[last_year].to_numpy()[:, ::-1]
    spoiled = choose_portfolios(changed, year)
    for name in before:
        assert np.abs(before[name].weights - spoiled[name].weights).max() > 0.01


def test_solutions_pass_their_checks_and_beat_random_portfolios(returns: pd.DataFrame) -> None:
    mean, cov = yearly_mean_and_cov(training_returns(returns, 2022))
    found = choose_portfolios(returns, 2022)
    w = rejection_sample(len(FUNDS), CAP, group_rules(FUNDS), 200_000, seed=1)
    variance = np.einsum("ij,jk,ik->i", w, cov, w)
    goals = {
        "Minimum variance": (variance, lambda v: v @ cov @ v),
        "Mean-variance": (
            RISK_AVERSION / 2 * variance - w @ mean,
            lambda v: RISK_AVERSION / 2 * v @ cov @ v - mean @ v,
        ),
    }
    for name, (random_goals, goal) in goals.items():
        assert max(found[name].errors.values()) < CHECK_TOL
        assert goal(found[name].weights) < random_goals.min()


def test_dual_predicts_the_gain_from_a_looser_rule(
    returns: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A 22% cap and no groups, because overlapping rules have no single right dual: two
    # funds at 25% also fill a 50% group, and four of them fill the whole portfolio.
    mean, cov = yearly_mean_and_cov(training_returns(returns, 2022))
    P, cap, step = RISK_AVERSION / 2 * cov, 0.22, 1e-3
    monkeypatch.setattr("src.portfolios.CAP", cap)
    base = solve(P, -mean, [])
    caps = base.duals[len(FUNDS) : 2 * len(FUNDS)]
    assert caps.sum() > 1e-3  # some cap is binding, so there is something to predict
    monkeypatch.setattr("src.portfolios.CAP", cap + step)
    looser = solve(P, -mean, [])
    goal = [w @ P @ w - mean @ w for w in (base.weights, looser.weights)]
    assert (goal[0] - goal[1]) / step == pytest.approx(caps.sum(), rel=0.02)


def test_performance_by_hand() -> None:
    # Half in each fund: daily portfolio returns are +5% and -5%.
    returns = pd.DataFrame({"A": [0.10, 0.0], "B": [0.0, -0.10]})
    result = performance(returns, np.array([0.5, 0.5]), bill_rate=0.02)
    volatility = np.sqrt(0.005) * np.sqrt(252)
    assert result["Return"][0] == pytest.approx(1.05 * 0.95 - 1)
    assert result["Volatility"][0] == pytest.approx(volatility)
    assert result["Sharpe"][0] == pytest.approx((1.05 * 0.95 - 1 - 0.02) / volatility)


def test_percent_beaten_is_high_for_good_results() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0])
    assert percent_beaten(values, 3.5, low_is_good=False) == 75
    assert percent_beaten(values, 3.5, low_is_good=True) == 25
