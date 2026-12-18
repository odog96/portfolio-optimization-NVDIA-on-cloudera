# How the optimizer works without forecasts

This is the blueprint's default path. The optimizer uses no forecasting
model: it estimates everything it needs from historical prices. This page
explains, in order, what the optimizer solves, where its inputs come from,
how the risk scenarios are generated and how risk aversion is set.

To see each step run, open `notebooks/portfolio_optimization.ipynb`.
Sections 2 to 4 of the notebook follow the same order as this page. The
rebalancing web application also uses this path unless you tick
**Use forecasts**.

Forecasts are optional. If you choose to add them, they change two of the
inputs described here and nothing else; see
[Optional forecasting models, and how to use your own](using_your_own_forecasts.md).

## 1. What the optimizer solves

The optimizer chooses stock weights `w` to

```
minimize   λ · CVaR95(w)  −  Σ_i w_i · μ_i
```

- `μ_i` is stock i's expected daily return (section 2).
- `CVaR95(w)` is the Conditional Value-at-Risk at 95%: the average loss over
  the worst 5% of the 10,000 simulated daily scenarios (section 3), as a
  fraction of portfolio value.
- `λ` is the risk aversion: how much expected return one unit of CVaR must
  pay for (section 4).

The weights must also meet limits that you set: a minimum and maximum weight
per stock, how much cash may be held, and optionally a turnover limit or a
maximum number of stocks. CVaR over a set of scenarios can be written as a
linear program, which NVIDIA cuOpt solves on the GPU. The notebook's
section 2 gives the full formulation.

If a CVaR cap is set instead, the optimizer maximizes expected return
subject to CVaR being at most the cap, and `λ` plays no role.

## 2. Expected returns and covariance come from historical prices

For the chosen stocks and date range, the code computes each stock's daily
log return and then:

- the expected return `μ_i` of each stock: the average of its daily log
  returns over the date range;
- the covariance matrix of the daily log returns.

Both are computed in `calculate_returns` in `src/utils.py` and stored in
`returns_dict` as `mean` and `covariance`. This assumes that the coming days
behave like the days in the date range.

The Mean-CVaR objective does not use the covariance directly: its risk term
comes from the scenarios. The covariance is used to generate the scenarios
(section 3) and by the mean-variance optimizer in the notebook's section 10.

## 3. Scenarios come from a KDE fitted on whitened returns

The 10,000 scenarios are simulated days of returns for all stocks together.
They are drawn from a kernel density estimate (KDE): a smooth distribution
fitted to the historical daily returns, which keeps each stock's fat tails
and skew instead of assuming a normal distribution. NVIDIA cuML fits it and
samples from it on the GPU.

### The problem with the package's KDE on daily returns

The package's KDE (`fit_type="kde"`) smooths by adding random noise of a
fixed size, `bandwidth`, to each stock independently. The package default,
used in all its notebooks and the original demo app, is 0.01, that is 1%
daily noise, comparable to the stocks' own daily volatility (1–5%). The
result does not match history:

| Scenario generator | Volatility vs history (median stock) | Avg correlation (history 0.187) | Stock 95% CVaR vs history |
|---|---|---|---|
| package KDE, bandwidth 0.01 (package default) | 1.17× | 0.137 | 1.12× |
| package KDE, bandwidth 0.005 | 1.05× | 0.171 | 1.04× |
| package KDE, bandwidth 0.0025 | 1.01× | 0.183 | 1.02× |
| package KDE, bandwidth 0.001 | 1.00× | 0.187 | 1.01× |
| whitened KDE, bandwidth 0.3 | 1.04× | 0.187 | 1.04× |

(30 stocks, 753 trading days to 2026-09-25, 10,000 scenarios.)

Too much volatility overstates each stock's risk; too little correlation
understates how much stocks fall together, so portfolio CVaR is understated.
Any user of the package on daily returns with the default gets this.

Shrinking the bandwidth fixes both, but a very small bandwidth just
resamples the historical days (10,000 draws from 753 days, so each day about
13 times) and no longer generates new scenarios. And the right fixed value
depends on the stocks' volatility and the return period (daily, weekly).

### Decision

Fit the KDE on **whitened** returns (`KDESettings(whiten=True)`, implemented
in `cvar_utils.generate_samples_whitened_kde`): transform the history to
uncorrelated, unit-volatility values, run the KDE there, and transform the
samples back. The transform uses the eigen-decomposition of the covariance,
so it also works when there are fewer trading days than stocks (for example
the S&P 500 over the 2007–2009 crisis). The smoothing noise then follows the
stocks' real correlation instead of being independent, so:

- correlation is preserved at any bandwidth;
- every stock's volatility is inflated by the same small factor
  (√(1 + bandwidth²) = 1.04× at 0.3);
- the bandwidth is in standard deviations, so one value works for calm and
  volatile stocks and for any return period.

### How to configure it

It is a setting on the package's KDE configuration, so it works wherever
scenarios are generated:

```python
KDESettings(bandwidth=0.3, kernel="gaussian", device="GPU", whiten=True)   # whitened
KDESettings(bandwidth=0.01, kernel="gaussian", device="GPU")               # package original
```

The library default stays `whiten=False` (unchanged from NVIDIA's release).
Where it is switched on in this repo:

| Where | How to choose |
|---|---|
| Notebook `portfolio_optimization` | the `KDESettings(...)` line in each scenario-settings cell (commented with the original setting) |
| Rebalancing web app (`demo/`) | the race form, Risk and scenarios: "Generator" and "Bandwidth" |
| `scripts/run_forecast_optimization.py` | `--scenario-generator {whitened-kde,kde} --kde-bandwidth X` |

| Option | Default bandwidth | Bandwidth units |
|---|---|---|
| `whitened-kde` (default) | 0.3 | standard deviations |
| `kde` (package KDE) | 0.0025 (not the package's 0.01) | daily return |

The script prints a fidelity line for every run, scenario volatility and
average correlation versus history, so a poor setting is visible.

## 4. Risk aversion (λ) is rescaled to a usable size

Daily expected returns (about 0.05%) are 30–60 times smaller than daily CVaR
(about 1.5–3%). Used directly, λ = 1 would mean "1% more CVaR must earn 1%
more return per day", which no stock does. The optimizer would ignore
returns and just minimize CVaR.

The package therefore rescales λ by default (`scale_risk_aversion=True` in
`ApiSettings`, `src/settings.py`; the code is `_scale_risk_aversion` in
`src/cvar_optimizer.py`):

```
λ_used = λ_set × max over the stocks of ( μ_i / CVaR_i )
```

where `λ_set` is the `risk_aversion` you set and `CVaR_i` is the CVaR of a
portfolio holding stock i alone. This puts λ on a usable scale: λ = 1 means
risk costs the return per unit of CVaR of the best single stock; above 1 is
more cautious, below 1 more aggressive. The notebook sets `risk_aversion=1`.

Set `scale_risk_aversion=False` to use λ exactly as given; λ = 1 then
heavily favours low CVaR.

When forecasts replace the historical inputs, the forecast run keeps this
scale fixed from historical data; the reason is in
[Forecasting design decisions](forecasting_design_decisions.md), section 1.
