# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the rebalancing demo's web server (demo/server).

Races run in simulation mode (DEMO_SIMULATE=1), so no GPU or solver is
needed; the GPU path itself is exercised by scripts/validate_gpu.py.
"""

import importlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

DEMO_DIR = Path(__file__).resolve().parent.parent / "demo"


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("stock_data")
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2021-01-01", "2023-12-29")
    prices = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (len(dates), 6)), axis=0))
    pd.DataFrame(prices, index=dates, columns=list("ABCDEF")).rename_axis(
        "Date"
    ).to_csv(path / "tiny.csv")
    return path


@pytest.fixture(scope="module")
def server(data_dir):
    from fastapi.testclient import TestClient

    saved = {k: os.environ.get(k) for k in ("DEMO_SIMULATE", "PORTFOLIO_DATA_DIR")}
    os.environ["DEMO_SIMULATE"] = "1"
    os.environ["PORTFOLIO_DATA_DIR"] = str(data_dir)
    sys.path.insert(0, str(DEMO_DIR))
    try:
        app_module = importlib.reload(importlib.import_module("server.app"))
        yield app_module, TestClient(app_module.app)
    finally:
        sys.path.remove(str(DEMO_DIR))
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run_request(**overrides):
    req = {
        "dataset": "tiny",
        "start_date": "2022-07-01",
        "end_date": "2023-06-30",
        "look_forward_window": 21,
    }
    req.update(overrides)
    return req


def _follow(client, run_id, timeout=120):
    events, after, deadline = [], 0, time.time() + timeout
    while time.time() < deadline:
        page = client.get(f"/api/runs/{run_id}/events", params={"after": after}).json()
        events += page["events"]
        after += len(page["events"])
        if page["done"]:
            return events
    raise AssertionError("run did not finish")


def test_config_lists_datasets_and_form_limits(server):
    _, client = server
    cfg = client.get("/api/config").json()
    assert cfg["simulated"] is True
    assert cfg["datasets"] == [
        {"name": "tiny", "num_assets": 6, "start": "2021-01-01", "end": "2023-12-29"}
    ]
    assert cfg["fields"]["w_min"] == {"default": -0.3, "min": -0.5, "max": 1.0}
    assert cfg["fields"]["dataset"]["default"] is None  # required field
    assert {s["key"] for s in cfg["cpu_solvers"]} == {"HIGHS", "CLARABEL"}


def test_preview_matches_log_returns(server, data_dir):
    _, client = server
    res = client.get(
        "/api/datasets/tiny/preview",
        params={"start": "2022-01-03", "end": "2022-03-31", "return_type": "LOG"},
    )
    assert res.status_code == 200
    body = res.json()
    prices = pd.read_csv(data_dir / "tiny.csv", index_col=0, parse_dates=True).loc[
        "2022-01-03":"2022-03-31"
    ]
    assert body["tickers"] == list("ABCDEF")
    assert body["prices"]["series"][0][0] == 1.0
    assert len(body["returns"]["dates"]) == len(prices) - 1
    expected = np.log(prices["A"]).diff().iloc[1:].to_numpy()
    np.testing.assert_allclose(body["returns"]["series"][0], expected, atol=1e-5)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"w_min": 0.5, "w_max": 0.1}, "Allocation range"),
        ({"c_min": 0.4, "c_max": 0.1}, "Cash range"),
        ({"start_date": "2023-06-30", "end_date": "2022-07-01"}, "start date"),
        ({"look_back_window": 5}, "greater than or equal"),
        ({"strategy": "sometimes"}, "Input should be"),
    ],
)
def test_invalid_requests_are_rejected(server, overrides, message):
    _, client = server
    res = client.post("/api/runs", json=_run_request(**overrides))
    assert res.status_code == 422
    assert message in str(res.json()["detail"])


def test_unknown_dataset_and_path_traversal_are_404(server):
    _, client = server
    assert (
        client.post("/api/runs", json=_run_request(dataset="nope")).status_code == 404
    )
    res = client.get(
        "/api/datasets/..%2F..%2Fpyproject/preview", params={"start": "a", "end": "b"}
    )
    assert res.status_code == 404


def test_simulated_race_runs_to_completion(server):
    _, client = server
    run = client.post("/api/runs", json=_run_request(use_forecasts=True)).json()
    events = _follow(client, run["id"])

    assert [e["seq"] for e in events] == list(range(len(events)))
    statuses = [(e["source"], e["status"]) for e in events]
    assert statuses[0] == ("run", "started")
    assert ("run", "forecast_trained") in statuses
    assert statuses[-1] == ("run", "finished")
    for side in ("gpu", "cpu"):
        completed = [
            e for e in events if e["source"] == side and e["status"] == "completed"
        ]
        assert len(completed) == 1
        result = completed[0]
        assert len(result["periods"]) == len(
            [e for e in events if e["source"] == side and e["status"] == "period_data"]
        )
        assert len(result["cumulative_dates"]) == len(result["cumulative_values"])
        # One dot per re-optimized period, on the day the period ends.
        reopt_starts = [p["date"] for p in result["periods"] if p["re_optimized"]]
        assert reopt_starts
        assert len(result["rebal_dates"]) == len(reopt_starts)
        for start, dot in zip(reopt_starts, result["rebal_dates"]):
            assert dot > start
    assert client.get("/api/runs/latest").json()["id"] == run["id"]


def test_cancel_stops_a_race(server):
    _, client = server
    run = client.post("/api/runs", json=_run_request()).json()
    time.sleep(1.0)
    assert client.post(f"/api/runs/{run['id']}/cancel").json() == {"ok": True}
    events = _follow(client, run["id"], timeout=30)
    assert events[-1]["status"] == "cancelled"
    assert not any(e["status"] == "completed" for e in events)


def test_new_race_cancels_the_previous_one(server):
    _, client = server
    first = client.post("/api/runs", json=_run_request()).json()
    second = client.post("/api/runs", json=_run_request()).json()
    assert _follow(client, first["id"], timeout=30)[-1]["status"] == "cancelled"
    assert _follow(client, second["id"])[-1]["status"] == "finished"


def crash_without_reporting(*_args):
    """A worker that dies the way a native crash does: no final message."""
    os._exit(3)


def test_worker_crash_is_reported(server):
    app_module, _ = server
    manager = app_module.runs.__class__()
    spec = importlib.import_module("server.runs").SideSpec
    run = manager.start({}, {"gpu": spec(crash_without_reporting, ())})
    deadline = time.time() + 60
    while not run.done and time.time() < deadline:
        time.sleep(0.2)
    errors = [e for e in run.events if e["source"] == "gpu" and e["status"] == "error"]
    assert errors and "exit code 3" in errors[0]["message"]
    assert run.events[-1]["status"] == "finished"
