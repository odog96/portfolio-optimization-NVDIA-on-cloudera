# Rebalancing demo: GPU vs CPU, live

A web app that replays a rebalancing strategy over a past period twice, side by side:
once with NVIDIA cuOpt on the GPU and once with a CPU solver (HiGHS or Clarabel).
Each period it backtests the current portfolio, checks the trigger, and re-optimizes
the Mean-CVaR portfolio when the trigger fires.

- Triggers: loss threshold, drift from the target weights, peak-to-trough decline, or buy and hold.
- Live view per side: progress, solver and scenario-generation time, the portfolio value
  against buy and hold, and a map of the current holdings.
- Results: solver speedup, a table of every period, and the holdings on any date.
- Forecast mode: the bundled LightGBM and GARCH models replace the historical estimates,
  retrained every 3 months on earlier data only
  ([design notes](../docs/forecasting_design_decisions.md#5-forecast-mode-in-the-rebalancing-app)).
- Names are masked for presentations; add `?mask=false` to the URL to show dataset and
  ticker names.

## Layout

| Path | What it is |
| --- | --- |
| `server/app.py` | FastAPI server: JSON API and the built page |
| `server/runs.py` | Starts each side of a race in its own process and relays its progress as events |
| `server/worker.py` | The rebalancing loop and forecast training, run in those processes |
| `server/datasets.py` | Dataset list and the Dataset tab preview (pandas only) |
| `server/simulate.py` | Made-up races for working on the page without a GPU (`DEMO_SIMULATE=1`) |
| `web/` | The page: TypeScript, HTML and CSS, bundled by Vite, charts by Apache ECharts |
| `static/` | The built page. Committed, so the Cloudera AI runtime needs no Node.js |
| `diagrams/` | Images on the Overview, Architecture and Benchmarks tabs |

The browser reads a race's progress with long polling
(`GET /api/runs/{id}/events?after=N`, which waits up to 20 s for new events), so it
works the same behind any proxy. Reloading the page reattaches to the latest race.
Starting a race stops the previous one: the Application has one GPU.

## Run on Cloudera AI

The AMP starts it as the **Portfolio Rebalancing Demo** Application through
`scripts/launch_app.py`, which installs `requirements.txt` and runs uvicorn on
`CDSW_APP_PORT`. The Application stops itself after 60 minutes without use;
set `IDLE_SHUTDOWN_MINUTES` to change this (`0` turns it off).

To create or restart the Application from a session: `python scripts/deploy_app.py`.

## Run locally

From the repository root, with the package and a GPU extra installed:

```bash
uv sync --extra cuda13            # or: uv sync --extra cuda12
uv pip install -r demo/requirements.txt
uv run python -c 'from portfolio_optimization.utils import download_data; download_data("data/stock_data", datasets=["dow30"])'
uv run uvicorn server.app:app --app-dir demo --host 0.0.0.0 --port 8090
```

Open `http://localhost:8090`. On a remote GPU host, forward port 8090.

## Change the page

The page source is in `web/`. With Node.js 20 or later:

```bash
cd demo/web
npm install
npm run dev      # http://localhost:5173, reloads on save; API proxied to port 8090
npm run build    # type-checks, then writes demo/static
```

Commit `demo/static` with the source change: it is what the Application serves.

To work on the page without a GPU, start the server with made-up races. The page shows
a "Simulated data" banner in this mode:

```bash
DEMO_SIMULATE=1 uvicorn server.app:app --app-dir demo --port 8090
```

The form's defaults and limits come from `RunRequest` in `server/app.py`; change them there.

## Troubleshooting

**"No price data found"**: run the AMP's Download Stock Data step, or the
`download_data` command above, then reload the page.

**A side shows "Failed"**: hover over its message for the Python traceback; the
Application log has it too. "The worker process exited unexpectedly" means the
process died without reporting, usually from running out of memory or a crash in a
GPU library.

**"The page is not built"**: build `demo/web` as above.
