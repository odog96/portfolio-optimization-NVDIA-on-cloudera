# Notebooks

If you haven't set up the Jupyter kernel yet, see the [Getting Started](../docs/NVIDIA_README.md#installation-on-pytorch-container) section in NVIDIA's original README (`docs/NVIDIA_README.md`).

## [`portfolio_optimization.ipynb`](portfolio_optimization.ipynb)

The walkthrough. Start here. It covers:

- Data preparation and scenario generation (cuML KDE on the GPU)
- Mean-CVaR (Conditional Value-at-Risk) optimization, solved with cuOpt on the GPU and with a CPU solver
- Real-world constraints (concentration limits, leverage, turnover, cardinality)
- Backtesting, and GPU versus CPU timings over different market periods
- The efficient frontier (the best return for each level of risk)
- Rebalancing strategies over time
- Mean-variance (Markowitz) optimization on the GPU, compared with Mean-CVaR

## [`forecasting_training.ipynb`](forecasting_training.ipynb)

Optional. Trains the two forecasting models that can replace the historical estimates: LightGBM for expected returns and GARCH for volatility. It logs them to MLflow so the returns model can be deployed on Cloudera AI Inference. See [Using your own forecasts](../docs/using_your_own_forecasts.md).
