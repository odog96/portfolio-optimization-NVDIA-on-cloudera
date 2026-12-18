# Forecasting Pipeline: Design Decisions

If you choose to integrate your own forecasts, this page explains how that is
done and why. Forecasts are optional: by default the optimizer uses no
forecasting model and estimates everything from historical prices, as
explained in [How the optimizer works without forecasts](how_the_optimizer_works.md).
The bundled forecasting models (LightGBM expected returns, GARCH volatility)
are placeholders, there to show where your own models plug in (section 4).

This page covers only what forecasts change. Sections 1 to 4 apply to
`scripts/run_forecast_optimization.py`; section 5 covers the forecast mode
of the rebalancing web app.

## 1. Risk aversion (λ) is scaled from historical data, not from the forecasts

Without forecasts, the optimizer minimizes `λ_used · CVaR95(w) − Σ_i w_i · μ_i`,
and the package rescales the risk aversion you set to a usable size:

```
λ_used = λ_set × max over the stocks of ( μ_i / CVaR_i )
```

where `CVaR_i` is the CVaR of a position in stock i alone. Why it does this,
and what λ then means, is in
[How the optimizer works without forecasts](how_the_optimizer_works.md),
sections 1 and 4. This section covers what goes wrong with that rescaling
when `μ` and the scenarios are forecasts.

### The problem when the inputs are forecasts

The package computes that ratio from whatever `μ` and scenarios it is given.
When those are forecasts, `λ_used` moves with the forecasts and cancels
their overall level:

- **Returns:** if every forecast return is halved, `λ_used` halves too, the
  whole objective halves, and the optimal weights are unchanged. A
  uniformly gloomier outlook does not make the portfolio more defensive.
- **Volatility:** if GARCH forecasts higher volatility for every stock, each
  `CVaR_i` rises, `λ_used` falls by about the same factor, and the extra risk
  is largely cancelled — the opposite of what the volatility forecast is for.

Measured on 30 stocks, 10,000 scenarios, prices to 2026-09-25, halving every
forecast return:

| λ scaling | Change in weights (sum of absolute differences) | Portfolio CVaR |
|---|---|---|
| from forecasts (package default) | 1.2% (solver noise) | 1.422% → 1.423% |
| from historical data | 10.9% | 1.396% → 1.388% (more defensive) |

### Decision

Compute the ratio once from **historical** returns and scenarios, then hold
it fixed for the forecast run. λ keeps its usable scale, and a change in the
level of the forecasts changes the portfolio.

### How to configure it

`scripts/run_forecast_optimization.py --lambda-scaling {historical,forecast,off}`

| Option | λ used in the objective |
|---|---|
| `historical` (default) | `--risk-aversion` × max_i(historical μ_i / CVaR_i) |
| `forecast` | `--risk-aversion` × max_i(forecast μ_i / CVaR_i) — the package's built-in behaviour |
| `off` | `--risk-aversion` as given (λ = 1 then heavily favours low CVaR) |

The script prints the λ actually used. λ plays no role when `--cvar-limit` is
set: that form maximizes expected return subject to CVaR ≤ the cap.

## 2. Scenarios are rescaled to the forecast mean and GARCH volatility

### What was happening before

The 10,000 scenarios come from a kernel density estimate (KDE) fitted on
historical daily log returns. The return forecast replaced `μ` in the
expected-return term, but the scenarios — and therefore the CVaR term — were
still purely historical, and the GARCH forecast was computed but unused.

### What happens now

After the KDE scenarios are generated and before the solve, each stock's
scenarios are shifted and stretched
(`portfolio_optimization.forecasting.scenario_adjustment.rescale_scenarios`):

```
r_new[i, s] = μ̂_i + σ̂_i × (r[i, s] − m_i) / s_i
```

- `μ̂_i`: LightGBM forecast daily return for stock i.
- `σ̂_i`: GARCH forecast daily volatility for stock i
  (`CovarianceForecaster.predict_volatility`).
- `m_i`, `s_i`: mean and standard deviation of stock i's own 10,000 scenarios,
  so the result has exactly the forecast mean and volatility.

What is kept from history: each stock's distribution shape (fat tails, skew)
and the correlation between stocks in each scenario. What comes from the
forecasts: each stock's centre and spread. Both terms of the objective now
use the same forecasts.

### How to configure it

`scripts/run_forecast_optimization.py --scenario-adjustment {forecast,none}`

| Option | Scenarios used for CVaR |
|---|---|
| `forecast` (default) | rescaled to forecast mean and GARCH volatility |
| `none` | historical KDE scenarios; only the expected-return term uses the forecast |

### Measured effect (prices to 2026-09-25, λ scaling `historical`, measured with the old KDE bandwidth of 0.01; see section 3)

| Scenarios | Portfolio CVaR | Positions ≥ 0.5% |
|---|---|---|
| historical KDE (`none`) | 1.40% | 19 |
| rescaled (`forecast`) | 1.09% | 15 |
| rescaled, GARCH volatility × 1.5 for every stock (test) | 1.65% | 16 |

Most of the drop from 1.40% to 1.09% CVaR is the rescaling removing the
old KDE's 17% volatility inflation (section 3), not GARCH: GARCH currently
forecasts volatility about equal to the 3-year average. With the whitened
KDE now used (section 3), which keeps the correlation between stocks, the
forecast portfolio's CVaR is 1.22% (versus 1.09% with the old bandwidth):
the old setting was understating risk.

The × 1.5 test moved only 5% of the weights. That is expected: the script
keeps the portfolio fully invested (`c_max=0`), and raising every stock's
volatility by the same factor barely changes which stocks are relatively
riskier.

## 3. Scenarios come from a KDE fitted on whitened returns

Forecasts do not change how the scenarios are generated: they are drawn the
same way with or without forecasts, from a kernel density estimate (KDE)
fitted on whitened historical returns, which keeps the historical
correlation between stocks. The explanation, the measurements and how to
configure it are in
[How the optimizer works without forecasts](how_the_optimizer_works.md),
section 3. What forecasts change happens afterwards, in the rescaling of
section 2, which also removes the KDE's small, uniform volatility inflation
(1.04× at the default bandwidth of 0.3).

## 4. Known limitations

### Everything runs on a daily scale

The return forecast horizon is 1 trading day (`FORECAST_HORIZON`, default 1),
the GARCH covariance is daily, and the CVaR scenarios are built from daily
returns. Changing the horizon requires rescaling the covariance and the
scenarios to the same horizon; otherwise the return term and the risk term of
the objective are on different scales.

### The return forecast has little measured skill

Measured out of sample on `dow30.csv` (trained to 2022-01-10, evaluated from
2022-01-11 to 2024-12-31), the LightGBM return forecast is indistinguishable
from predicting the training-set mean for every stock: about 0.02% lower error
at a 1-day horizon, and 52% directional accuracy (50% is a coin flip). Its
predictions vary only about 3% as much as realized returns. The pipeline is a
working template for plugging a return forecast into the optimizer; a
production deployment should supply a stronger return model.

## 5. Forecast mode in the rebalancing app

The rebalancing web app (`demo/`) replays a past
period and re-optimizes along the way. By default it uses historical
averages, NVIDIA's original behaviour. A toggle switches on forecast mode,
which feeds the bundled LightGBM and GARCH models into every optimization.
The bundled models are placeholders (section 4): the point is the pattern, a
customer's own model plugged into the GPU optimizer, not the forecasts.

### No look-ahead

The app is a backtest, so a forecast used on a past date may only see data
up to that date. The deployed model endpoint is trained on data through
today and is therefore not used here; it fits only a portfolio for today
(`scripts/run_forecast_optimization.py`). The app trains its own copies of
the models.

### Decision: train at the start, retrain every 3 months

- The models are first trained on data strictly before the backtest's start
  date, then retrained every 3 months of the backtest, each time on data up
  to that retraining date only.
- The retraining dates follow a fixed calendar, not the rebalance dates. The
  GPU and CPU sides rebalance on different dates (each draws its own random
  scenarios), but a calendar is the same for both, so all training runs once,
  before the GPU-versus-CPU comparison starts, and both sides share the
  models. Training time is shown as its own step and does not count against
  either side's solve time.
- At each rebalance, the latest model trained on or before that date makes
  the forecast: LightGBM computes features from prices up to that date, and
  GARCH keeps its fitted parameters and updates its volatility forecast with
  the returns up to that date (no refit).
- Retraining at every rebalance was rejected: measured on 2 CPUs it costs
  10 to 25 seconds per rebalance for 30 stocks, which would bury the GPU's
  solve time of about 2 seconds for the whole run.

The forecast is applied as in the script: the expected-return vector is
replaced by the LightGBM forecast, scenarios are rescaled to the forecast
mean and GARCH volatility (section 2), and risk aversion is scaled from
historical data (section 1).

### Cost grows faster than the number of stocks

One LightGBM input feature is the average correlation of each stock with
every other stock, so its cost grows roughly with the square of the number
of stocks. Measured for one training plus forecast (2 CPUs):

| Stocks | Time | Peak memory |
| --- | --- | --- |
| 30 | 9 s | 0.3 GB |
| 100 | 19 s | 0.4 GB |
| 200 | 45 s | 0.9 GB |

At 380 stocks (`sp500`) it is several times slower and needs several GB of
memory; it exceeded a 4 GB session. The app shows this warning when forecast
mode is used with a large dataset. Forecast mode is intended for `dow30`.

