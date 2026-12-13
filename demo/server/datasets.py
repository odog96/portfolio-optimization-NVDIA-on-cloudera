# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Price datasets on disk: listing, date bounds and the Dataset tab preview.

Uses pandas only, so the server process never loads the solver stack.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


def list_datasets(data_dir: Path) -> list[dict]:
    out = []
    for path in sorted(data_dir.glob("*.csv")):
        try:
            info = _dataset_info(str(path), path.stat().st_mtime)
        except Exception:
            continue
        out.append({"name": path.stem, **info})
    return out


@lru_cache(maxsize=16)
def _dataset_info(path: str, _mtime: float) -> dict:
    index = pd.read_csv(path, index_col=0, parse_dates=True, usecols=[0]).index
    num_assets = len(pd.read_csv(path, nrows=0).columns) - 1
    return {
        "num_assets": max(0, num_assets),
        "start": index.min().strftime("%Y-%m-%d"),
        "end": index.max().strftime("%Y-%m-%d"),
    }


@lru_cache(maxsize=4)
def _load_prices(path: str, _mtime: float) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True)


def load_prices(path: Path) -> pd.DataFrame:
    return _load_prices(str(path), path.stat().st_mtime)


def preview(path: Path, start: str, end: str, return_type: str) -> dict:
    """Normalized prices and daily returns over [start, end], per asset.

    Mirrors portfolio_optimization.utils.calculate_returns for LOG and
    LINEAR returns: assets with a gap in the range are dropped.
    """
    prices = load_prices(path)
    window = prices.loc[start:end]
    if window.empty:
        window = prices
    window = window.dropna(axis=1)
    if window.empty or len(window) < 2:
        raise ValueError("Not enough prices in this date range")

    normalized = window.div(window.iloc[0])
    if return_type == "LOG":
        returns = np.log(window).diff()
    else:
        returns = window.pct_change()
    returns = returns.iloc[1:].fillna(0.0)

    def columns(df: pd.DataFrame, digits: int) -> list[list[float]]:
        return [
            np.round(df[c].to_numpy(dtype=float), digits).tolist() for c in df.columns
        ]

    return {
        "tickers": [str(c) for c in window.columns],
        "start": window.index[0].strftime("%Y-%m-%d"),
        "end": window.index[-1].strftime("%Y-%m-%d"),
        "prices": {
            "dates": window.index.strftime("%Y-%m-%d").tolist(),
            "series": columns(normalized, 4),
        },
        "returns": {
            "dates": returns.index.strftime("%Y-%m-%d").tolist(),
            "series": columns(returns, 5),
        },
    }
