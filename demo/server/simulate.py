# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simulated races for working on the page without a GPU (DEMO_SIMULATE=1).

Sends the same messages as worker.py with made-up values and no solver, so
the page can be developed and tested on a laptop. The page shows a
"Simulated data" banner whenever the server runs in this mode. Never used
by the Application.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd


def run_simulated_side(
    dataset_path,
    trading_range,
    _returns_settings,
    _scenario_settings,
    cvar_params,
    solver_key,
    _look_back,
    look_forward,
    criteria,
    _tx_cost,
    solver_name,
    _provider_path,
    mp_queue,
):
    rng = np.random.default_rng(7 if solver_key == "CUOPT" else 11)
    per_solve = 0.05 if solver_key == "CUOPT" else 0.6
    prices = pd.read_csv(dataset_path, index_col=0, parse_dates=True)
    prices = prices.loc[trading_range[0] : trading_range[1]].dropna(axis=1)
    tickers = list(prices.columns)
    dates = prices.index
    mp_queue.put(
        {
            "status": "initializing",
            "message": f"{solver_name}: computing the initial portfolio",
        }
    )
    time.sleep(per_solve * 2)

    bh = prices.mean(axis=1) / prices.mean(axis=1).iloc[0]
    total_periods = max(1, (len(dates) - 1) // look_forward)
    mp_queue.put(
        {
            "status": "ready",
            "message": f"{solver_name}: ready",
            "bh_dates": [d.isoformat() for d in dates],
            "bh_values": bh.round(5).tolist(),
            "total_periods": total_periods,
        }
    )

    def weights():
        raw = rng.dirichlet(np.ones(len(tickers)) * 0.3) * 1.2
        raw[rng.random(len(tickers)) < 0.15] *= -0.4
        w = {t: float(v) for t, v in zip(tickers, raw)}
        w["cash"] = float(max(cvar_params["c_min"], 1 - sum(w.values())))
        return w

    current = weights()
    cum_dates, cum_values, rebal_dates, periods, snapshots = [], [], [], [], {}
    value, solve_total, kde_total = 1.0, 0.0, 0.0
    t0 = time.time()
    for p in range(total_periods):
        seg = dates[p * look_forward : (p + 1) * look_forward + 1]
        steps = rng.normal(0.0004, 0.009, len(seg))
        start = 0 if not cum_dates else 1
        path = value * np.exp(np.cumsum(steps))
        for d, v in list(zip(seg, path))[start:]:
            cum_dates.append(d.isoformat())
            cum_values.append(round(float(v), 5))
        change = path[-1] / value - 1
        value = float(path[-1])
        reopt = criteria["type"] != "no_re_optimize" and (
            change < criteria["threshold"] or p % 3 == 2
        )
        solve = 0.0
        if reopt:
            kde = per_solve * 0.4
            time.sleep(kde)
            kde_total += kde
            mp_queue.put(
                {
                    "status": "kde_timing",
                    "kde_time": kde,
                    "total_kde_time": kde_total,
                    "message": f"{solver_name}: scenarios generated in {kde:.3f}s",
                }
            )
            solve = per_solve * rng.uniform(0.8, 1.2)
            time.sleep(solve)
            solve_total += solve
            current = weights()
            rebal_dates.append(seg[-1].isoformat())
        periods.append(
            {
                "date": seg[0].isoformat(),
                "metric": round(float(change), 6),
                "re_optimized": bool(reopt),
                "portfolio_value": value,
                "max_drawdown": float(max(0.0, -steps.min())),
                "solve_time": solve,
            }
        )
        snapshots[seg[0].isoformat()] = current
        mp_queue.put(
            {
                "status": "period_data",
                "period": p + 1,
                "total_periods": total_periods,
                "cumulative_values": list(cum_values),
                "cumulative_dates": list(cum_dates),
                "rebal_dates": list(rebal_dates),
                "portfolio_value": value,
                "portfolio_weights": current,
                "solve_time": solve,
                "total_solve_time": solve_total,
                "total_kde_time": kde_total,
                "total_elapsed_time": time.time() - t0,
                "reoptimized": bool(reopt),
                "message": f"{solver_name}: period {p + 1}/{total_periods}, {'re-optimized' if reopt else 'held'}",
            }
        )
        time.sleep(0.05)

    mp_queue.put(
        {
            "status": "completed",
            "cumulative_values": cum_values,
            "cumulative_dates": cum_dates,
            "rebal_dates": rebal_dates,
            "bh_dates": [d.isoformat() for d in dates],
            "bh_values": bh.round(5).tolist(),
            "metric_name": criteria["type"],
            "periods": periods,
            "portfolio_snapshots": snapshots,
            "total_solve_time": solve_total,
            "total_kde_time": kde_total,
            "total_forecast_time": 0.0,
            "total_elapsed_time": time.time() - t0,
            "rebal_count": len(rebal_dates),
            "message": f"{solver_name}: completed {total_periods} periods",
        }
    )


def train_simulated_provider(
    _dataset_path, _return_type, _trading_range, _out_path, mp_queue
):
    time.sleep(1.0)
    mp_queue.put({"status": "completed", "models": 6, "seconds": 1.0})
