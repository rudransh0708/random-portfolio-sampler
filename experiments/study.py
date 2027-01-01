"""Do optimized portfolios beat random ones? Run: python3 -m experiments.study

Limits fixed before the first run: solution errors below 1e-6 (src/portfolios.py),
random portfolios within 1e-9 of every rule, r-hat below 1.01 and ESS above 5,000.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

from experiments.mixing import far_start
from src.cpp_samplers import cpp_coordinate_hit_and_run
from src.diagnostics import ess, r_hat
from src.market_data import download_missing, load_bill_rates, load_returns
from src.polytope import build_polytope, weight_rules
from src.portfolios import (
    BINDING_TOL,
    CAP,
    CHECK_TOL,
    GROUPS,
    Solution,
    choose_portfolios,
    group_rules,
    percent_beaten,
    performance,
    rule_names,
)

TEST_YEARS = (2022, 2023, 2024, 2025)
CHAINS, PER_CHAIN, BURN_IN, THIN = 4, 2_500, 10_000, 100
RULE_TOL, MAX_R_HAT, MIN_ESS = 1e-9, 1.01, 5_000
LOW_IS_GOOD = {"Return": False, "Volatility": True, "Sharpe": False}
LOOKS = {  # colour and marker of each chosen portfolio
    "Minimum variance": ("#257de0", "o"),
    "Mean-variance": ("#f47230", "s"),
    "Equal weight": ("#00b894", "^"),
}


def random_portfolios(funds: list[str]) -> np.ndarray:
    """Draw 10,000 valid portfolios from four far-apart starts and check them."""
    groups = group_rules(funds)
    poly = build_polytope(len(funds), CAP, groups)
    chains = np.stack([
        cpp_coordinate_hit_and_run(
            poly, PER_CHAIN, BURN_IN, THIN, seed=i, start=far_start(poly, i)
        )
        for i in range(CHAINS)
    ])
    G, h = weight_rules(len(funds), CAP, groups)
    w = chains.reshape(-1, len(funds))
    broken = max(float(np.max(w @ G.T - h)), float(np.abs(w.sum(axis=1) - 1).max()))
    numbers = (chains @ G[len(funds) :].T).transpose(2, 0, 1)  # every weight and group total
    worst_r_hat, worst_ess = max(map(r_hat, numbers)), min(map(ess, numbers))
    print(f"{len(w):,} random portfolios: worst rule violation {max(broken, 0):.1e}, "
          f"worst r-hat {worst_r_hat:.4f}, worst ESS {worst_ess:,.0f}")
    if broken > RULE_TOL or worst_r_hat > MAX_R_HAT or worst_ess < MIN_ESS:
        raise RuntimeError("The random portfolios failed a check.")
    return w


def report_solution(year: int, name: str, found: Solution, funds: list[str]) -> None:
    """Print one solution with its checks and binding rules, and stop if a check fails."""
    G, h = weight_rules(len(funds), CAP, group_rules(funds))
    held = [f"{f} {w:.1%}" for f, w in zip(funds, found.weights, strict=True) if w > 0.0005]
    print(f"\n{year} {name}: {found.status}; {', '.join(held)}")
    print("  errors:", ", ".join(f"{k} {v:.1e}" for k, v in found.errors.items()))
    room = h - G @ found.weights
    for rule, r, dual in zip(rule_names(funds), room, found.duals, strict=True):
        if r < BINDING_TOL:
            print(f"  binding: {rule:<18} dual {dual:.4f}")
    if max(found.errors.values()) > CHECK_TOL:
        raise RuntimeError("A CVXPY solution failed a check.")


def run_year(
    returns: pd.DataFrame, year: int, bill_rate: float, chosen: dict[str, np.ndarray], w: np.ndarray
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Score the chosen and the random portfolios in the test year."""
    test = returns[returns.index.year == year]
    crowd = performance(test, w, bill_rate)
    crowd_zero, rows = performance(test, w, 0.0)["Sharpe"], []
    for name, weights in chosen.items():
        own = {k: float(v[0]) for k, v in performance(test, weights, bill_rate).items()}
        beats = {f"Beats: {k}": percent_beaten(crowd[k], own[k], LOW_IS_GOOD[k]) for k in own}
        zero = float(performance(test, weights, 0.0)["Sharpe"][0])
        check = percent_beaten(crowd_zero, zero, low_is_good=False)
        rows.append({"Year": year, "Portfolio": name, **own, **beats, "Beats: Sharpe at 0%": check})
    return pd.DataFrame(rows), crowd


def draw_clouds(table: pd.DataFrame, crowds: dict[int, dict[str, np.ndarray]]) -> None:
    """Figure 1: volatility against return for each test year."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (year, crowd) in zip(axes.flat, crowds.items(), strict=True):
        ax.scatter(crowd["Volatility"], crowd["Return"], s=4, color="0.72", linewidths=0,
                   label="10,000 random portfolios", rasterized=True)
        for row in table[table["Year"] == year].to_dict("records"):
            colour, marker = LOOKS[row["Portfolio"]]
            ax.scatter(row["Volatility"], row["Return"], s=95, color=colour, marker=marker,
                       edgecolor="white", linewidth=1.5, zorder=3, label=row["Portfolio"])
        ax.set_title(str(year), fontsize=11)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(8, steps=[1, 2, 5, 10]))
            axis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="0.93")
        ax.set_axisbelow(True)
    fig.supxlabel("Volatility in the test year (further left is better)", fontsize=10)
    fig.supylabel("Return in the test year (higher is better)", fontsize=10)
    fig.suptitle("Chosen and random portfolios in each unseen test year")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig("figures/clouds.png", dpi=160)


def draw_percentiles(table: pd.DataFrame) -> None:
    """Figure 2: share of random portfolios beaten, by measure and year."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    titles = {"Return": "Return", "Volatility": "Low volatility", "Sharpe": "Sharpe ratio"}
    for ax, (measure, title) in zip(axes, titles.items(), strict=True):
        ax.axhline(50, color="0.45", linewidth=1, linestyle="--", label="Middle random portfolio")
        for shift, (name, (colour, marker)) in zip((-0.2, 0, 0.2), LOOKS.items(), strict=True):
            values = table.loc[table["Portfolio"] == name, f"Beats: {measure}"]
            ax.scatter(np.arange(len(values)) + shift, values, s=75, color=colour, marker=marker,
                       edgecolor="white", linewidth=1, zorder=3, label=name, clip_on=False)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(len(TEST_YEARS)), TEST_YEARS)
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.93")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Random portfolios beaten (%)")
    fig.suptitle("How many random portfolios each choice beat (higher is always better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=4,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig("figures/percentiles.png", dpi=160)


def main() -> None:
    download_missing()
    returns, bills = load_returns(), load_bill_rates()
    funds = list(returns.columns)
    print("Groups:", GROUPS)
    w = random_portfolios(funds)
    tables, crowds = [], {}
    for year in TEST_YEARS:
        found = choose_portfolios(returns, year)
        for name, solution in found.items():
            report_solution(year, name, solution, funds)
        chosen = {name: s.weights for name, s in found.items()}
        chosen["Equal weight"] = np.full(len(funds), 1 / len(funds))
        table, crowds[year] = run_year(returns, year, bills[year], chosen, w)
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    percent = {k: "{:.1%}".format for k in ("Return", "Volatility")}
    beats = {k: "{:.1f}".format for k in table.columns if k.startswith("Beats")}
    print("\nEach 'Beats' column: % of random portfolios beaten, so higher is always better")
    print(table.to_string(index=False, formatters={**percent, "Sharpe": "{:.2f}".format, **beats}))
    print("\nAverage over the four years:")
    print(table.groupby("Portfolio", sort=False)[list(beats)].mean().round(1).to_string())
    draw_clouds(table, crowds)
    draw_percentiles(table)


if __name__ == "__main__":
    main()
