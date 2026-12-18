# Optional forecasting models, and how to use your own

The blueprint works without any forecasting model. By default the optimizer
estimates each stock's expected return and the shape of its risk from
historical prices, as explained in
[How the optimizer works without forecasts](how_the_optimizer_works.md).
As an option, you can feed it forecasts instead. This page
says what the bundled forecasting models do, where they plug in, and how to
replace them with your own.

## What is included

| Model | What it forecasts | Code |
| --- | --- | --- |
| LightGBM | Expected daily return per stock | `src/forecasting/lightgbm_model.py` (`ReturnsForecaster`) |
| GARCH (`arch` package) | Daily volatility per stock | `src/forecasting/garch_model.py` (`CovarianceForecaster`) |

**These models are placeholders.** They were built to show the full path on
Cloudera AI (train, track in MLflow, register, serve from a model endpoint,
feed the optimizer), not to forecast well. They were not tuned for accuracy.
In an out-of-sample test the returns model was no better than predicting the
historical average (52% directional accuracy). Use your own models for real
decisions.

## Where the forecasts change the optimization

The optimizer picks stock weights that minimize
`λ × CVaR − expected return`, where CVaR is the average loss on the worst 5%
of 10,000 simulated market days.

1. The scenario generator (a kernel density estimate fitted on historical
   returns) produces the 10,000 scenarios exactly as it does without
   forecasts.
2. Each stock's scenarios are then shifted so their average equals the
   return forecast, and stretched so their spread equals the volatility
   forecast (`rescale_scenarios` in `src/forecasting/scenario_adjustment.py`).
   Each stock's shape (fat tails, skew) and the correlation between stocks
   stay historical.
3. The return forecast also sets the expected-return term directly.

So both halves of the objective, return and risk, use the forecasts. The
reasoning and measurements are in
[forecasting_design_decisions.md](forecasting_design_decisions.md).

## How to turn them on

| Where | How |
| --- | --- |
| Rebalancing web application | Tick **Use forecasts** on the race form (off by default). The app trains the bundled models itself, before the backtest starts and every 3 months after, each time on earlier data only. |
| Train and Register Forecast Models job | Created by the AMP, not run. Trains both models, logs them to MLflow and registers them in the AI Registry. |
| Deploy Forecast Model job | Created by the AMP, not run. Serves the returns model from a Cloudera AI model endpoint. Run the training job first. |
| `scripts/run_forecast_optimization.py` | One optimization with the forecasts, in a GPU session. Add `--local` to use the locally trained model instead of the endpoint, and `--historical-baseline` to compare with the historical-only portfolio. |

The application does not need either job.

## How to use your own models

The optimizer needs only two numbers per stock, in the same order as the
stocks in the scenarios and on the same daily scale:

- an expected return (log or linear, matching the scenarios), and
- a volatility (standard deviation of daily returns, as a decimal).

Any model that produces these can replace the bundled ones. Three ways to
plug one in, from least to most work:

1. **One optimization.** Generate the scenarios as usual, then call
   `rescale_scenarios(returns_dict, your_returns, your_volatility)` before
   building the optimizer. `scripts/run_forecast_optimization.py` shows the
   whole sequence.
2. **Backtests and the rebalancing loop.** The `rebalance_portfolio` class
   in `src/rebalance.py` takes an `estimate_provider` callable. It is called
   with `returns_dict`, `cvar_params`, `prices` (up to the rebalance date
   only) and `date`, and returns `(returns_dict, cvar_params, api_settings)`.
   `ForecastEstimateProvider` in `src/forecasting/estimate_provider.py` is
   the bundled one; write your own the same way, and forecast only from the
   prices it is given, so the backtest does not see the future.
3. **A served model.** Register your model in the AI Registry and deploy it
   to a model endpoint, then point the client in
   `src/forecasting/caii_client.py` at it. The Train and Register and Deploy
   Forecast Model jobs (`scripts/train_and_register.py`,
   `scripts/deploy_model.py`) are a template for both steps.

`notebooks/forecasting_training.ipynb` walks through training the bundled
models, which is the easiest place to start swapping in your own.
