"""Load and check the fund prices and Treasury bill rates. Downloads only missing files.

Run: python3 -m src.market_data
"""

from pathlib import Path

import numpy as np
import pandas as pd

FUNDS = ["XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"]
FIRST_DAY, DAY_AFTER_LAST = "2018-12-31", "2026-01-01"
YEARS = range(2019, 2026)
PRICES, RATES = Path("data/prices.csv"), Path("data/tbill.csv")
BIG_MOVE = 0.10  # report daily moves larger than this
ODD_MOVE = 0.08  # and list moves this far from the middle fund, to be looked at by hand


def download_missing() -> None:
    """Save adjusted closes and the 3-month bill rate (in percent), unless already saved."""
    if PRICES.exists() and RATES.exists():
        return
    import yfinance as yf  # only needed here, so nothing else can go online

    options = {"start": FIRST_DAY, "end": DAY_AFTER_LAST, "auto_adjust": True, "progress": False}
    PRICES.parent.mkdir(exist_ok=True)
    if not PRICES.exists():
        yf.download(FUNDS, **options)["Close"][FUNDS].to_csv(PRICES)
    if not RATES.exists():
        yf.download("^IRX", **options)["Close"].to_csv(RATES)


def load_returns() -> pd.DataFrame:
    """Daily returns, one column per fund."""
    prices = pd.read_csv(PRICES, index_col=0, parse_dates=True)
    return prices.pct_change(fill_method=None).iloc[1:]


def load_bill_rates() -> pd.Series:
    """Average 3-month bill rate of each year. Yahoo quotes 5.2% as 5.2, so divide by 100."""
    percent = pd.read_csv(RATES, index_col=0, parse_dates=True)["^IRX"].dropna()
    return percent.groupby(percent.index.year).mean() / 100


def find_problems(prices: pd.DataFrame) -> list[str]:
    """Describe everything wrong with the price table. An empty list means it looks fine."""
    problems = []
    if prices.index.duplicated().any():
        problems.append("duplicate days")
    if not prices.index.is_monotonic_increasing:
        problems.append("days out of order")
    if prices.isna().any().any() or (prices <= 0).any().any():
        problems.append("missing or non-positive prices")
    # Exchanges close for weekends and single holidays, so longer gaps are suspicious.
    gaps = prices.index.to_series().diff().dt.days
    problems += [f"gap of {g:.0f} days before {day.date()}" for day, g in gaps[gaps > 4].items()]
    return problems


def odd_moves(moves: pd.DataFrame) -> list[tuple[pd.Timestamp, str]]:
    """Days on which one fund moved very differently from the middle fund."""
    odd = moves.sub(moves.median(axis=1), axis=0).abs() > ODD_MOVE
    return list(odd.stack()[lambda s: s].index)


def show_around(moves: pd.DataFrame, day: pd.Timestamp, fund: str) -> None:
    """Print a fund next to the other funds from two days before to two days after."""
    at = moves.index.get_loc(day)
    print(f"{fund} on {day.date()} (fund, then lowest, middle and highest of the others):")
    for when, row in moves.iloc[at - 2 : at + 3].iterrows():
        others = row.drop(fund)
        print(f"  {when.date()} {row[fund]:>+7.1%}   {others.min():>+7.1%} "
              f"{others.median():>+7.1%} {others.max():>+7.1%}")


def main() -> None:
    download_missing()
    prices = pd.read_csv(PRICES, index_col=0, parse_dates=True)
    bills = pd.read_csv(RATES, index_col=0, parse_dates=True)["^IRX"]
    print(f"Prices: {prices.index[0].date()} to {prices.index[-1].date()}, {prices.shape[1]} funds")
    days = prices.index[1:]
    print("Trading days:", {year: int((days.year == year).sum()) for year in YEARS})
    moves = prices.pct_change(fill_method=None)
    big = moves.abs().gt(BIG_MOVE).any(axis=1)
    print(f"Days with a move above {BIG_MOVE:.0%}:", [str(day.date()) for day in moves.index[big]])
    print(f"Bill rate: {bills.isna().sum()} blanks, {len(prices.index.difference(bills.dropna().index))}"
          f" fund days without a rate, range {np.nanmin(bills)} to {np.nanmax(bills)} percent")
    print("Average bill rate:", {y: f"{r:.2%}" for y, r in load_bill_rates().items() if y in YEARS})
    print("Problems:", find_problems(prices) or "none")
    for day, fund in odd_moves(moves):
        show_around(moves, day, fund)


if __name__ == "__main__":
    main()
