# Random Portfolio Sampler

**Do optimized portfolios beat random portfolios that follow the same rules?**
In these four test years, mostly no: minimum variance was calmer than 99% of random
portfolios in three of the four years, but neither optimizer beat the middle random
portfolio on Sharpe ratio in more than one year.

![Share of random portfolios beaten, by measure and year](figures/percentiles.png)

## Question

An optimizer picks the best portfolio for the past. To see if that helps in the
future, we compare its choice with 10,000 random portfolios that obey the same
rules. If it can't beat most of them in a year it has not seen, the optimizing did
not help that year.

## Choices fixed before calculating any results

- **Funds:** the 11 US sector ETFs XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLRE, XLU,
  XLV and XLY.
- **Rules:** weights add up to 1, each fund is between 0% and 25%, and each group
  is at most 50%. The groups are Morningstar's three super sectors:
  - Cyclical: XLB, XLF, XLRE, XLY
  - Sensitive: XLC, XLE, XLI, XLK
  - Defensive: XLP, XLU, XLV
- **Test years:** 2022, 2023, 2024 and 2025. Each portfolio is chosen using only
  the three calendar years before its test year.
- **Inputs:** plain averages and covariances of daily returns, times 252.
- **Portfolios:** minimum variance; mean-variance, which maximises average return
  minus (5 / 2) times variance; and equal weight.
- **Random portfolios:** 10,000 from the C++ coordinate hit-and-run sampler with a
  fixed seed. The same 10,000 are used every year.
- **Rebalancing:** back to the chosen weights every day, with no costs.
- **Sharpe ratio:** (yearly return - average 3-month US Treasury bill rate in the
  test year) / yearly volatility. The version with a 0% rate is only a check.

## Method

1. **Shape.** All valid portfolios form a convex polytope. We remove the rule
   "weights add up to 1" by writing w = w0 + N x, where the columns of N are
   orthonormal. This keeps distances and volumes the same, so uniform points x give
   uniform portfolios w.
2. **Sampling.** Coordinate hit-and-run stands at a valid point, picks one axis,
   finds where that line leaves the polytope, and jumps to a uniform point on it.
3. **Optimizing.** CVXPY finds the two optimized portfolios. For each we check the
   solver status, the rules, and the optimality conditions.
4. **Scoring.** Each chosen portfolio is ranked against the random ones in the test
   year. The yearly return is compounded from daily returns.

**Dual values** say how much a binding rule (one the portfolio is pressed against)
costs. For 2022, the 25% cap on XLK has a dual value of 0.0937 in the mean-variance
problem, so a 26% cap would improve the goal by about 0.0009. A rule with room to
spare has a dual value of 0. In four of the eight solutions two capped funds also
fill their group's 50% limit. Those rules overlap, so their separate dual values are
not unique.

## Checks

**Sampler.** On the exact shape used here (11 funds, 25% cap, three 50% groups), the
C++ coordinate sampler was compared with 1,321,096 portfolios from separate rejection
sampling. The largest gap in any mean or variance was 1.9 standard errors (limit: 4).
The 10,000 portfolios used in the study break no rule by more than 1e-9, with a worst
r-hat of 1.0003 and a worst effective sample size of 8,690.

**CVXPY.** All eight solutions are optimal, and every error is below 2e-9 (limit: 1e-6).

**No peeking.** A test replaces all data from the test year onwards with blanks and
confirms that the chosen portfolios do not change at all.

**Data.** 1,760 daily returns from 2019 to 2025 (250 to 253 a year), with no missing
or repeated days. XLE moved very differently from the other funds on 9 March 2020
(-20.1%), 18 March 2020 (-14.4%) and 9 November 2020 (+14.3%). We kept these moves:
the middle fund moved the same way each time, and XLE did not jump back the next day.
They were not checked against a second source.

## Comparison with volesti

[volesti](https://github.com/GeomScale/volesti) is a C++ library for sampling from
polytopes. We ran its walks at commit 4694317 on the same shapes: 4 chains of 500,000
steps on an Apple M5. ESS is the effective sample size. "Thin" shapes have 10 assets
and some directions only about 0.001 wide.

| Shape | Walk | Result | ESS per second |
|---|---|---|---|
| 11 funds | our coordinate | correct | 163,652 |
| 11 funds | volesti coordinate | correct | 178,450 |
| 50 assets | our coordinate | correct | 2,386 |
| 50 assets | volesti coordinate | correct | 7,441 |
| 50 assets | hit-and-run, ours and volesti's | not mixed | |
| Thin 0.001 | all walks without rounding | not mixed | |
| Thin 0.001 | volesti coordinate with rounding | correct | 200,446 |

No walk put a point more than 1e-9 outside. volesti is faster at 50 assets, and its
rounding solves the thin shapes where our samplers fail. Its billiard walks place
slightly too few points near the walls. We reported this as
[volesti issue #577](https://github.com/GeomScale/volesti/issues/577). It is reported,
not confirmed. Details are in [FRICTION.md](FRICTION.md).

## Results

The "beats" columns give the percentage of random portfolios that did worse. **Higher
is always better**, and 50 is the middle. For volatility, "beats" means calmer.

| Year | Portfolio | Return | Volatility | Sharpe | Beats: return | Beats: volatility | Beats: Sharpe |
|---|---|---|---|---|---|---|---|
| 2022 | Minimum variance | -19.7% | 21.7% | -1.00 | 2.5 | 45.1 | 0.4 |
| 2022 | Mean-variance | -24.6% | 25.6% | -1.04 | 0.0 | 0.0 | 0.1 |
| 2022 | Equal weight | -10.5% | 21.5% | -0.58 | 50.6 | 51.0 | 50.9 |
| 2023 | Minimum variance | 16.3% | 11.5% | 0.97 | 48.3 | 99.4 | 59.4 |
| 2023 | Mean-variance | 11.7% | 11.3% | 0.59 | 12.9 | 100.0 | 17.4 |
| 2023 | Equal weight | 17.0% | 12.7% | 0.95 | 55.2 | 61.6 | 56.4 |
| 2024 | Minimum variance | 11.6% | 9.2% | 0.72 | 3.3 | 99.9 | 6.8 |
| 2024 | Mean-variance | 13.2% | 10.4% | 0.79 | 11.3 | 59.0 | 11.0 |
| 2024 | Equal weight | 16.6% | 10.4% | 1.12 | 52.3 | 63.0 | 55.6 |
| 2025 | Minimum variance | 12.3% | 13.9% | 0.59 | 24.4 | 99.2 | 48.5 |
| 2025 | Mean-variance | 15.8% | 17.2% | 0.68 | 93.0 | 5.9 | 82.1 |
| 2025 | Equal weight | 13.5% | 15.6% | 0.61 | 52.3 | 51.5 | 54.6 |

![Random and chosen portfolios in each test year](figures/clouds.png)

- **Volatility: yes, for minimum variance.** It beat over 99% of random portfolios in
  2023, 2024 and 2025. It failed in 2022, beating only 45.1%.
- **Return: no.** Minimum variance was below the middle every year. Mean-variance was
  in the bottom 13% in three years and did well only in 2025.
- **Sharpe ratio: no.** Each optimizer beat the middle in one year out of four.
  Averaged over the years, minimum variance beat 28.8% and mean-variance 27.7%.
- **Equal weight stayed near the middle**, beating 50.6% to 63.0%. That is expected,
  because it sits deep inside the shape. It is not evidence of skill.
- **With a 0% rate** the conclusion is mostly the same. Minimum variance in 2025 moves
  from 48.5 to 62.7, so it would beat the middle in two years instead of one.

## Limitations

- **Four years can't prove skill, or the lack of it.** The training periods also
  overlap, so the years are not fully separate tests.
- **Some rankings are luck.** There are 36 of them (3 portfolios, 4 years, 3
  measures), so a few would look very good or very bad by chance.
- **Costs and taxes are ignored**, although daily rebalancing means a lot of trading.
- **Uniform random portfolios are not real investors.** They are only a neutral
  comparison.
- **One set of choices.** Other groups, caps, training lengths or risk settings could
  give different results. We did not try any.
- **The bill rate is used as Yahoo quotes it**, which is slightly below what a bill
  really pays.
- Rankings have a sampling error of about 0.5 points.
- Only built and run on one Mac.

## How to run it

You need Python 3.14, a C++20 compiler and an internet connection.

```
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
cmake -S . -B build
cmake --build build
python3 -m pytest
python3 -m src.market_data
python3 -m experiments.study
```

`src.market_data` downloads the prices into `data/` only if they are not there yet,
then checks them. Yahoo sometimes adjusts old prices, so a new download can change the
last digits. The tests never download anything.

The volesti comparison is optional. It downloads volesti and Boost, and takes about
four minutes to run:

```
cmake -S . -B build -DWITH_VOLESTI=ON
cmake --build build
python3 -m experiments.compare_volesti
```

## Project structure

| Path | What it does |
|---|---|
| `src/polytope.py` | Turns the rules into a polytope and finds a starting point |
| `src/samplers.py` | Hit-and-run and coordinate hit-and-run in Python |
| `cpp/`, `src/cpp_samplers.py` | The same samplers in C++ |
| `src/volesti_samplers.py` | volesti's walks and rounding |
| `src/diagnostics.py` | r-hat and effective sample size |
| `src/market_data.py` | Loads and checks the prices and bill rates |
| `src/portfolios.py` | Chooses, checks and scores portfolios |
| `experiments/study.py` | Runs the study and draws its two figures |
| `experiments/` (the rest) | Mixing, speed, triangle figure and volesti comparison |
| `tests/` | All tests |
| `FRICTION.md` | Problems found in other tools |

## What I learned

- **Good mixing does not mean correct samples.** volesti's billiard walk mixed well and no point fell outside the polytope, but on the 11-fund shape its mean squares were about 0.23% too small and it put about 9% too few points near the walls. Diagnostics and rule checks did not show this. Comparing with known answers did. Before reporting it, I had to rule out a mistake in this project's own code.
- **Random portfolios are a fair baseline.** The S&P 500 does not follow the 25% and 50% limits used here. Uniform samples from the same polytope use the same funds and the same rules, so the comparison shows what the optimizing itself added.
- **An optimal answer can still be a poor forecast.** XLC and XLY were two of the four calmest funds from 2019 to 2021, so minimum variance put 44% in them. In 2022 they were two of the four wildest, and each lost more than 35%. The solver was right about the past, but the past was a poor guide.
- **Low risk is only half of the Sharpe ratio.** In 2024, minimum variance was calmer than 99.9% of the random portfolios, but it returned 11.6% while equal weight returned 16.6%. Its Sharpe ratio was 0.72, against 1.12.
- **Fix the rules before seeing the results.** Otherwise I could have kept changing the groups or caps until something looked good, perhaps without noticing.
