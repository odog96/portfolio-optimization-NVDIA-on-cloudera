"""Cloudera AI Application launcher: starts the rebalancing demo web server.

The page is prebuilt in demo/static (from demo/web) and committed, so this
needs Python only. The server is FastAPI (demo/server/app.py) under uvicorn.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

# Cloudera AI runs scripts cell by cell in a kernel where __file__ is undefined;
# there the working directory is the project root.
try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:
    PROJECT_ROOT = Path.cwd()

DEMO_DIR = PROJECT_ROOT / "demo"
if not (DEMO_DIR / "server" / "app.py").is_file():
    # Fail with the path rather than leaving the Application stuck in Starting.
    raise SystemExit(f"Demo server not found at {DEMO_DIR / 'server'}")
if not (DEMO_DIR / "static" / "index.html").is_file():
    raise SystemExit(
        f"The page is not built: {DEMO_DIR / 'static'} is missing. "
        "Run `npm install && npm run build` in demo/web and commit demo/static."
    )

# Install the server dependencies, plus pydantic so pip fills in its
# dependencies for this runtime. All Python 3.12 runtimes share ~/.local, and
# pydantic installed from another runtime can be missing typing_inspection,
# which that runtime had built in.
subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-r",
        str(DEMO_DIR / "requirements.txt"),
        "pydantic>=2.12.5",
    ]
)

os.chdir(PROJECT_ROOT)

# CDSW_APP_PORT is set by Cloudera AI for Applications, which must listen on
# 127.0.0.1.
port = os.environ.get("CDSW_APP_PORT", "8090")

# Idle shutdown: the server touches the heartbeat file on every API call, and
# the page reports user input at most once a minute. After
# IDLE_SHUTDOWN_MINUTES without one (default 60, 0 disables), the server is
# stopped and this script exits, which ends the Application and frees its GPU.
idle_minutes = float(os.environ.get("IDLE_SHUTDOWN_MINUTES", "60"))
heartbeat = (
    PROJECT_ROOT
    / "outputs"
    / f".app_heartbeat_{os.environ.get('CDSW_ENGINE_ID', port)}"
)
heartbeat.parent.mkdir(exist_ok=True)
heartbeat.touch()

proc = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "uvicorn",
        "server.app:app",
        "--app-dir",
        str(DEMO_DIR),
        "--host",
        "127.0.0.1",
        "--port",
        port,
        "--no-access-log",
        # Long-poll requests wait up to 20 s for events.
        "--timeout-keep-alive",
        "30",
    ],
    # If a request crashes in native code, print every thread's Python stack
    # to the Application log.
    env={**os.environ, "PYTHONFAULTHANDLER": "1", "APP_HEARTBEAT_FILE": str(heartbeat)},
)

while proc.poll() is None:
    time.sleep(60)
    idle = (time.time() - heartbeat.stat().st_mtime) / 60
    if idle_minutes > 0 and idle >= idle_minutes:
        print(
            f"No activity for {idle:.0f} minutes; stopping the Application to free its GPU.",
            flush=True,
        )
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        heartbeat.unlink(missing_ok=True)
        # Ask Cloudera AI to stop this Application. The Application record does
        # not name its container, so act only if exactly one running
        # Application uses this launcher.
        try:
            import cmlapi

            client = cmlapi.default_client()
            project_id = os.environ["CDSW_PROJECT_ID"]
            running = [
                a
                for a in client.list_applications(project_id).applications
                if a.status == "APPLICATION_RUNNING"
                and a.script == "scripts/launch_app.py"
            ]
            if len(running) == 1:
                client.stop_application(project_id, running[0].id)
        except Exception as exc:
            print(f"Could not stop the Application through the API: {exc}", flush=True)
        # The launcher may run inside a kernel where sys.exit does not end the
        # process; exit hard so the Application ends either way.
        os._exit(0)

heartbeat.unlink(missing_ok=True)
if proc.returncode:
    raise subprocess.CalledProcessError(proc.returncode, proc.args)
