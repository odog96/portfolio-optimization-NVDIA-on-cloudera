# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Work that runs in a child process: one side of the GPU-vs-CPU race, and
forecast-model training.

Each function sends JSON-serializable dicts through a multiprocessing queue;
the server relays them to the browser unchanged. Nothing here imports the
web server, and the solver stack is imported only inside the child process,
so CUDA is never initialized in the server process.
"""

from __future__ import annotations

import copy
import time
import traceback


def _iso(value) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _prepare_cumulative_period(cumulative_dates, period_values, period_dates):
    """Drop the duplicated period-boundary point before appending plot data."""
    import pandas as pd

    period_values = list(period_values)
    period_dates = list(period_dates)
    if cumulative_dates and period_dates:
        if pd.Timestamp(cumulative_dates[-1]) == pd.Timestamp(period_dates[0]):
            period_values = period_values[1:]
            period_dates = period_dates[1:]
    return period_values, period_dates


def _backtester_cumulative_dates(backtester):
    dates = getattr(backtester, "cumulative_dates", None)
    return list(dates if dates is not None else backtester._dates)


def _first(value):
    """Scalar from a backtest result cell that may be a one-row Series."""
    return value.values[0] if hasattr(value, "values") else value


def _resolve_solver(solver_key: str):
    import cvxpy as cp

    return {
        "CUOPT": cp.CUOPT,
        "HIGHS": cp.HIGHS,
        "CLARABEL": cp.CLARABEL,
    }[solver_key]


def run_rebalancing_side(
    dataset_path: str,
    trading_range: tuple,
    returns_compute_settings_dict: dict,
    scenario_generation_settings_dict: dict,
    cvar_params_dict: dict,
    solver_key: str,
    look_back_window: int,
    look_forward_window: int,
    re_optimize_criteria: dict,
    transaction_cost_factor: float,
    solver_name: str,
    forecast_provider_path: str | None,
    mp_queue,
):
    """Replay the backtest period by period, re-optimizing when the trigger fires.

    Messages (key ``status``): initializing, ready, reusing_baseline,
    kde_timing, period_data (one per period), then completed or error.
    """
    try:
        import pandas as pd

        from portfolio_optimization import (
            backtest,
            cvar_optimizer,
            cvar_utils,
            rebalance,
            utils,
        )
        from portfolio_optimization.cvar_parameters import CvarParameters
        from portfolio_optimization.settings import (
            ReturnsComputeSettings,
            ScenarioGenerationSettings,
        )

        returns_settings = ReturnsComputeSettings(**returns_compute_settings_dict)
        scenario_settings = ScenarioGenerationSettings(
            **scenario_generation_settings_dict
        )
        cvar_params = CvarParameters(**cvar_params_dict)
        solver_settings = {"solver": _resolve_solver(solver_key), "verbose": False}
        if solver_key == "CUOPT":
            # Pin PDLP, as the rest of the repo does. cuOpt's default
            # (concurrent) method segfaulted intermittently on this problem
            # (1 in 5 runs on an A10G, 2026-10-13); PDLP ran 5/5 clean.
            solver_settings["solver_method"] = "PDLP"

        # Forecast mode: models trained once by the server, shared by both sides.
        provider = None
        if forecast_provider_path:
            from portfolio_optimization.forecasting.estimate_provider import (
                ForecastEstimateProvider,
            )

            provider = ForecastEstimateProvider.load(forecast_provider_path)

        mp_queue.put(
            {
                "status": "initializing",
                "message": f"{solver_name}: computing the initial portfolio",
            }
        )

        start_date, end_date = trading_range
        initial_cvar_params = copy.deepcopy(cvar_params)
        initial_cvar_params.T_tar = None

        r = rebalance.rebalance_portfolio(
            dataset_directory=dataset_path,
            returns_compute_settings=returns_settings,
            scenario_generation_settings=scenario_settings,
            trading_start=start_date,
            trading_end=end_date,
            look_forward_window=look_forward_window,
            look_back_window=look_back_window,
            cvar_params=initial_cvar_params,
            solver_settings=solver_settings,
            re_optimize_criteria=re_optimize_criteria,
            print_opt_result=False,
            estimate_provider=provider,
        )
        r.cvar_params = cvar_params

        bh_dates = [_iso(d) for d in r.buy_and_hold_cumulative_portfolio_value.index]
        bh_values = r.buy_and_hold_cumulative_portfolio_value.values.tolist()

        total_periods = 0
        idx_tmp = 0
        while idx_tmp < len(r.dates_range) - look_forward_window:
            total_periods += 1
            idx_tmp += look_forward_window

        mp_queue.put(
            {
                "status": "ready",
                "message": f"{solver_name}: ready",
                "bh_dates": bh_dates,
                "bh_values": bh_values,
                "total_periods": total_periods,
            }
        )

        metric_column = r.re_optimize_type
        results_rows = []
        periods = []
        portfolio_snapshots = {}
        cumulative_values: list[float] = []
        cumulative_dates: list[str] = []
        rebal_dates: list[str] = []
        current_portfolio = r.initial_portfolio
        prev_portfolio = None
        portfolio_value = 1.0
        backtest_idx = 0
        backtest_date = r.trading_start
        backtest_final_date = pd.Timestamp(r.dates_range[-look_forward_window])
        period_counter = 0
        total_solve_time = 0.0
        total_kde_time = 0.0
        total_forecast_time = 0.0
        start_time_overall = time.time()

        def backtest_segment(bt_start, bt_end, name):
            regime = {"name": name, "range": (bt_start, bt_end)}
            test_returns = utils.calculate_returns(
                dataset_path, regime, returns_settings
            )
            bt = backtest.portfolio_backtester(
                current_portfolio, test_returns, benchmark_portfolios=None
            )
            result = bt.backtest_single_portfolio(current_portfolio)
            cum = (_first(result["cumulative returns"]) * portfolio_value).tolist()
            dates = [_iso(d) for d in _backtester_cumulative_dates(bt)]
            values, dates = _prepare_cumulative_period(cumulative_dates, cum, dates)
            cumulative_values.extend(values)
            cumulative_dates.extend(dates)
            return result

        if current_portfolio is None:
            raise ValueError(f"{solver_name}: initial portfolio not found")

        while pd.Timestamp(backtest_date) < backtest_final_date:
            period_counter += 1
            reopt_triggered = False
            reopt_metric = None
            solve_time = 0.0

            if period_counter == 1:
                mp_queue.put(
                    {
                        "status": "reusing_baseline",
                        "message": f"{solver_name}: holding the initial portfolio",
                    }
                )

            bt_result = backtest_segment(
                backtest_date.strftime("%Y-%m-%d"),
                r.dates_range[backtest_idx + look_forward_window].strftime("%Y-%m-%d"),
                "backtest",
            )

            pct_change = float(r._calculate_pct_change(bt_result))
            tx_cost = (
                0.0
                if prev_portfolio is None
                else r._calculate_transaction_cost(
                    current_portfolio, prev_portfolio, transaction_cost_factor
                )
            )
            portfolio_value = portfolio_value * (1 + pct_change - tx_cost)
            prev_portfolio = current_portfolio
            mdd_val = float(_first(bt_result["max drawdown"]))

            if r.re_optimize_type == "pct_change":
                try:
                    history = pd.DataFrame(results_rows)
                    if not history.empty:
                        history = history.set_index("date")
                        history[metric_column] = (
                            history[metric_column].fillna(0.0).astype(float)
                        )
                        history["re_optimized"] = (
                            history["re_optimized"].fillna(False).astype(bool)
                        )
                    else:
                        history = pd.DataFrame(columns=[metric_column, "re_optimized"])
                    reopt_metric, reopt_triggered = r._check_pct_change(
                        pct_change, bt_result, history
                    )
                except Exception:
                    reopt_triggered = pct_change < r.re_optimize_threshold
                    reopt_metric = pct_change
            elif r.re_optimize_type == "drift_from_optimal":
                reopt_metric, reopt_triggered = r._check_drift_from_optimal(
                    current_portfolio, backtest_idx
                )
            elif r.re_optimize_type == "max_drawdown":
                reopt_triggered = r._check_max_drawdown(mdd_val)
                reopt_metric = mdd_val

            if reopt_triggered:
                # Decide on the day the period ends, as src/rebalance.py
                # does: the loss is only known then, and the new weights
                # are held from that day.
                decision_date = r.dates_range[backtest_idx + look_forward_window]
                opt_start = decision_date - pd.Timedelta(days=look_back_window)
                opt_regime = {
                    "name": "re-optimize",
                    "range": (
                        opt_start.strftime("%Y-%m-%d"),
                        decision_date.strftime("%Y-%m-%d"),
                    ),
                }
                opt_returns = utils.calculate_returns(
                    dataset_path, opt_regime, returns_settings
                )

                kde_t0 = time.time()
                opt_returns = cvar_utils.generate_cvar_data(
                    opt_returns, scenario_settings
                )
                kde_elapsed = time.time() - kde_t0
                total_kde_time += kde_elapsed
                mp_queue.put(
                    {
                        "status": "kde_timing",
                        "kde_time": kde_elapsed,
                        "total_kde_time": total_kde_time,
                        "message": f"{solver_name}: scenarios generated in {kde_elapsed:.3f}s",
                    }
                )

                opt_params, opt_api_settings = r.cvar_params, None
                if provider is not None:
                    opt_returns, opt_params, opt_api_settings = provider(
                        returns_dict=opt_returns,
                        cvar_params=r.cvar_params,
                        prices=r.price_data.loc[:decision_date],
                        date=decision_date,
                    )
                    total_forecast_time += provider.last_forecast_time

                existing_ptf = (
                    current_portfolio if r.cvar_params.T_tar is not None else None
                )
                opt_problem = cvar_optimizer.CVaR(
                    returns_dict=opt_returns,
                    cvar_params=opt_params,
                    api_settings=opt_api_settings,
                    existing_portfolio=existing_ptf,
                )
                solver_result, current_portfolio = (
                    opt_problem.solve_optimization_problem(
                        r.solver_settings, print_results=False
                    )
                )
                solve_time = solver_result["solve time"]
                total_solve_time += solve_time
                rebal_dates.append(_iso(decision_date))

            metric = float(reopt_metric) if reopt_metric is not None else None
            results_rows.append(
                {
                    "date": backtest_date,
                    metric_column: metric,
                    "re_optimized": bool(reopt_triggered),
                }
            )
            periods.append(
                {
                    "date": _iso(backtest_date),
                    "metric": metric,
                    "re_optimized": bool(reopt_triggered),
                    "portfolio_value": float(portfolio_value),
                    "max_drawdown": mdd_val,
                    "solve_time": float(solve_time),
                }
            )

            weights = {}
            if current_portfolio is not None:
                weights = {
                    t: float(w)
                    for t, w in zip(
                        current_portfolio.tickers, current_portfolio.weights
                    )
                }
                weights["cash"] = float(current_portfolio.cash)
                portfolio_snapshots[_iso(backtest_date)] = weights

            mp_queue.put(
                {
                    "status": "period_data",
                    "period": period_counter,
                    "total_periods": total_periods,
                    "cumulative_values": cumulative_values.copy(),
                    "cumulative_dates": cumulative_dates.copy(),
                    "rebal_dates": rebal_dates.copy(),
                    "portfolio_value": float(portfolio_value),
                    "portfolio_weights": weights,
                    "solve_time": float(solve_time),
                    "total_solve_time": total_solve_time,
                    "total_kde_time": total_kde_time,
                    "total_elapsed_time": time.time() - start_time_overall,
                    "reoptimized": bool(reopt_triggered),
                    "message": (
                        f"{solver_name}: period {period_counter}/{total_periods}, "
                        f"{'re-optimized' if reopt_triggered else 'held'}"
                    ),
                }
            )

            backtest_idx += look_forward_window
            backtest_date = r.dates_range[backtest_idx]

        # Final, shorter segment after the last full period.
        if len(r.dates_range) - backtest_idx > 1:
            try:
                backtest_segment(
                    backtest_date.strftime("%Y-%m-%d"),
                    r.dates_range[-1].strftime("%Y-%m-%d"),
                    "backtest_final",
                )
            except Exception:
                pass

        final_total_time = time.time() - start_time_overall
        mp_queue.put(
            {
                "status": "completed",
                "cumulative_values": cumulative_values,
                "cumulative_dates": cumulative_dates,
                "rebal_dates": rebal_dates,
                "bh_dates": bh_dates,
                "bh_values": bh_values,
                "metric_name": metric_column,
                "periods": periods,
                "portfolio_snapshots": portfolio_snapshots,
                "total_solve_time": total_solve_time,
                "total_kde_time": total_kde_time,
                "total_forecast_time": total_forecast_time,
                "total_elapsed_time": final_total_time,
                "rebal_count": len(rebal_dates),
                "message": (
                    f"{solver_name}: completed {period_counter} periods "
                    f"in {final_total_time:.2f}s"
                ),
            }
        )

    except Exception as e:
        mp_queue.put(
            {
                "status": "error",
                "message": f"{solver_name}: {e}",
                "error": traceback.format_exc(),
            }
        )


def train_forecast_provider(
    dataset_path: str,
    return_type: str,
    trading_range: tuple,
    out_path: str,
    mp_queue,
):
    """Train the forecast models the backtest will use and save them to out_path.

    Trained before the backtest start and every 3 months after, each time on
    data before that date only (see docs/forecasting_design_decisions.md §5).
    """
    try:
        import pandas as pd

        from portfolio_optimization.forecasting.config import ForecastingConfig
        from portfolio_optimization.forecasting.estimate_provider import (
            ForecastEstimateProvider,
        )

        prices = pd.read_csv(dataset_path, index_col=0, parse_dates=True)
        provider = ForecastEstimateProvider(
            ForecastingConfig(return_type=return_type), retrain_months=3
        ).fit_schedule(prices, *trading_range)
        provider.save(out_path)
        mp_queue.put(
            {
                "status": "completed",
                "models": len(provider.models),
                "seconds": float(provider.training_time),
            }
        )
    except Exception as e:
        mp_queue.put(
            {
                "status": "error",
                "message": f"Forecast training failed: {e}",
                "error": traceback.format_exc(),
            }
        )
