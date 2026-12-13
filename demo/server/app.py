# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Web server for the GPU-vs-CPU rebalancing demo.

Serves the built page (demo/static, from demo/web) and a JSON API:

    GET  /api/config                     datasets, form defaults and limits, devices
    GET  /api/datasets/{name}/preview    normalized prices and returns for a range
    POST /api/runs                       start a race (cancels the previous one)
    GET  /api/runs/latest                the most recent run, to reattach after a reload
    GET  /api/runs/{id}/events?after=N   events from N on; waits up to 20 s for new ones
    POST /api/runs/{id}/cancel           stop a race
    POST /api/activity                   user activity, for the idle shutdown

Events are read by long polling rather than a stream, so they arrive the same
way through any proxy in front of the Application.

Run locally:  uvicorn server.app:app --app-dir demo --port 8090
Environment:  PORTFOLIO_DATA_DIR  price CSVs (default data/stock_data)
              APP_HEARTBEAT_FILE  touched on every API call (set by the launcher)
              DEMO_SIMULATE=1     simulated races with no solver, for UI work only
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from . import datasets
from .runs import RunManager, SideSpec

DEMO_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = DEMO_DIR.parent
DATA_DIR = Path(
    os.environ.get("PORTFOLIO_DATA_DIR", PROJECT_ROOT / "data" / "stock_data")
)
STATIC_DIR = DEMO_DIR / "static"
DIAGRAMS_DIR = DEMO_DIR / "diagrams"
SIMULATE = os.environ.get("DEMO_SIMULATE", "").lower() in ("1", "true", "yes")
HEARTBEAT = os.environ.get("APP_HEARTBEAT_FILE")

# Forecast-mode cost grows faster than the number of stocks (one feature
# compares every pair); the page warns above this size.
FORECAST_ASSET_WARNING = 50

CPU_SOLVERS = {"HIGHS": "HiGHS", "CLARABEL": "Clarabel"}

DEFAULT_THRESHOLDS = {
    "pct_change": -0.005,
    "drift_from_optimal": 0.002,
    "max_drawdown": 0.2,
    "no_re_optimize": 0.0,
}


class RunRequest(BaseModel):
    """One race. Defaults and limits here are what the page's form uses."""

    dataset: str
    start_date: str = "2022-07-01"
    end_date: str = "2023-12-31"
    use_forecasts: bool = False

    w_min: float = Field(-0.3, ge=-0.5, le=1.0)
    w_max: float = Field(0.8, ge=-0.5, le=1.0)
    c_min: float = Field(0.1, ge=0.0, le=1.0)
    c_max: float = Field(0.4, ge=0.0, le=1.0)
    L_tar: float = Field(1.6, ge=1.0, le=3.0)
    cardinality: Optional[int] = Field(None, ge=1, le=500)

    risk_aversion: float = Field(1.2, ge=0.1, le=5.0)
    confidence: float = Field(0.95, ge=0.90, le=0.99)
    num_scen: int = Field(10000, ge=5000, le=20000)
    whiten_kde: bool = True
    kde_bandwidth: float = Field(0.3, gt=0, le=2.0)

    strategy: Literal[
        "pct_change", "drift_from_optimal", "max_drawdown", "no_re_optimize"
    ] = "pct_change"
    threshold: Optional[float] = None
    drift_norm: Literal[1, 2] = 2

    return_type: Literal["LOG", "LINEAR"] = "LOG"
    look_back_window: int = Field(252, ge=20, le=1250)
    look_forward_window: int = Field(21, ge=5, le=125)
    transaction_cost: float = Field(0.0, ge=0.0, le=0.05)
    turnover_limit: Optional[float] = Field(None, ge=0.01, le=2.0)
    cvar_limit: Optional[float] = Field(None, ge=0.001, le=1.0)

    cpu_solver: Literal["HIGHS", "CLARABEL"] = "HIGHS"

    @model_validator(mode="after")
    def _check(self):
        if self.w_min > self.w_max:
            raise ValueError("Allocation range: the minimum is above the maximum")
        if self.c_min > self.c_max:
            raise ValueError("Cash range: the minimum is above the maximum")
        if self.start_date >= self.end_date:
            raise ValueError("The start date must be before the end date")
        if self.threshold is None:
            self.threshold = DEFAULT_THRESHOLDS[self.strategy]
        return self


app = FastAPI(title="Portfolio rebalancing demo", docs_url="/api/docs", redoc_url=None)
runs = RunManager()


@app.middleware("http")
async def heartbeat(request: Request, call_next):
    # The launcher stops the Application after a period with no API calls.
    if HEARTBEAT and request.url.path.startswith("/api/"):
        try:
            Path(HEARTBEAT).touch()
        except OSError:
            pass
    return await call_next(request)


@app.exception_handler(ValueError)
async def value_error(_request: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


# --------------------------------------------------------------------- config


@lru_cache(maxsize=1)
def _devices() -> dict:
    gpu = cpu = None
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if out.returncode == 0 and out.stdout.strip():
                gpu = out.stdout.strip().splitlines()[0].strip()
        except Exception:
            pass
    if shutil.which("lscpu"):
        try:
            out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5)
            for line in out.stdout.splitlines():
                if line.startswith("Model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass
    return {"gpu": gpu, "cpu": cpu, "cpu_count": os.cpu_count()}


def _field_limits() -> dict:
    """Default, minimum and maximum of every RunRequest field."""
    out = {}
    for name, info in RunRequest.model_fields.items():
        entry = {"default": None if info.is_required() else info.get_default()}
        for meta in info.metadata:
            for attr, key in (("ge", "min"), ("gt", "min"), ("le", "max")):
                if getattr(meta, attr, None) is not None:
                    entry[key] = getattr(meta, attr)
        out[name] = entry
    return out


@app.get("/api/config")
def config():
    return {
        "datasets": datasets.list_datasets(DATA_DIR),
        "fields": _field_limits(),
        "default_thresholds": DEFAULT_THRESHOLDS,
        "cpu_solvers": [{"key": k, "label": v} for k, v in CPU_SOLVERS.items()],
        "devices": _devices(),
        "forecast_asset_warning": FORECAST_ASSET_WARNING,
        "simulated": SIMULATE,
    }


def _dataset_path(name: str) -> Path:
    path = (DATA_DIR / f"{name}.csv").resolve()
    if path.parent != DATA_DIR.resolve() or not path.is_file():
        raise HTTPException(404, f"Dataset not found: {name}")
    return path


@app.get("/api/datasets/{name}/preview")
def dataset_preview(name: str, start: str, end: str, return_type: str = "LOG"):
    if return_type not in ("LOG", "LINEAR"):
        raise HTTPException(422, "return_type must be LOG or LINEAR")
    return datasets.preview(_dataset_path(name), start, end, return_type)


# ----------------------------------------------------------------------- runs


def _side_specs(req: RunRequest, dataset_path: str) -> dict[str, SideSpec]:
    criteria = {"type": req.strategy, "threshold": float(req.threshold)}
    if req.strategy == "drift_from_optimal":
        criteria["norm"] = int(req.drift_norm)
    returns_settings = {"return_type": req.return_type, "freq": 1}
    cvar_params = {
        "w_min": req.w_min,
        "w_max": req.w_max,
        "c_min": req.c_min,
        "c_max": req.c_max,
        "L_tar": req.L_tar,
        "T_tar": req.turnover_limit,
        "cvar_limit": req.cvar_limit,
        "risk_aversion": req.risk_aversion,
        "confidence": req.confidence,
        "cardinality": req.cardinality,
    }

    def scenarios(device: str) -> dict:
        return {
            "num_scen": req.num_scen,
            "fit_type": "kde",
            "kde_settings": {
                "bandwidth": req.kde_bandwidth,
                "kernel": "gaussian",
                "device": device,
                "whiten": req.whiten_kde,
            },
            "verbose": False,
        }

    if SIMULATE:
        from .simulate import run_simulated_side as target
    else:
        from .worker import run_rebalancing_side as target

    common = (
        req.look_back_window,
        req.look_forward_window,
        criteria,
        req.transaction_cost,
    )
    trading_range = (req.start_date, req.end_date)
    # Each side's target is called as target(*args, provider_path, queue).
    return {
        "gpu": SideSpec(
            target,
            (
                dataset_path,
                trading_range,
                returns_settings,
                scenarios("GPU"),
                cvar_params,
                "CUOPT",
                *common,
                "GPU (cuOpt)",
            ),
        ),
        "cpu": SideSpec(
            target,
            (
                dataset_path,
                trading_range,
                returns_settings,
                scenarios("CPU"),
                cvar_params,
                req.cpu_solver,
                *common,
                f"CPU ({CPU_SOLVERS[req.cpu_solver]})",
            ),
        ),
    }


def _run_summary(run) -> dict:
    return {"id": run.id, "request": run.request, "done": run.done}


@app.post("/api/runs")
def start_run(req: RunRequest):
    path = str(_dataset_path(req.dataset))
    sides = _side_specs(req, path)
    forecast = None
    if req.use_forecasts:
        if SIMULATE:
            from .simulate import train_simulated_provider as train
        else:
            from .worker import train_forecast_provider as train
        # Called as train(*args, provider_path, queue).
        forecast = SideSpec(
            train, (path, req.return_type, (req.start_date, req.end_date))
        )
    run = runs.start(req.model_dump(), sides, forecast)
    return _run_summary(run)


@app.get("/api/runs/latest")
def latest_run():
    run = runs.latest()
    return None if run is None else _run_summary(run)


def _get_run(run_id: str):
    run = runs.get(run_id)
    if run is None:
        raise HTTPException(404, "Run not found (the server may have restarted)")
    return run


@app.get("/api/runs/{run_id}/events")
async def run_events(run_id: str, after: int = 0):
    run = _get_run(run_id)
    events, done = await asyncio.to_thread(run.wait_events, max(0, after), 20.0)
    # The slice and the flag are read under one lock: done means no more events.
    # `now` lets the page time the run on the server's clock.
    return {"events": events, "done": done, "now": time.time()}


@app.post("/api/runs/{run_id}/cancel")
def cancel_run(run_id: str):
    _get_run(run_id).cancel()
    return {"ok": True}


@app.post("/api/activity")
def activity():
    return {"ok": True}


# --------------------------------------------------------------------- static

if DIAGRAMS_DIR.is_dir():
    app.mount("/diagrams", StaticFiles(directory=DIAGRAMS_DIR), name="diagrams")

if (STATIC_DIR / "index.html").is_file():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
else:

    @app.get("/", response_class=HTMLResponse)
    def not_built():
        return (
            "<h1>The page is not built</h1><p>Run <code>npm install</code> and "
            "<code>npm run build</code> in <code>demo/web</code>.</p>"
        )
