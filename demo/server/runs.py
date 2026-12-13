# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runs of the GPU-vs-CPU rebalancing race.

A run trains the forecast models if asked, then starts the GPU side and the
CPU side, each in its own process. cuOpt solves called from a worker thread
of a long-lived server process segfaulted intermittently (reproduced on an
A10G, 2026-10-12); in a child process the solve runs on that process's main
thread. One relay thread per child turns its messages into numbered events
that the browser reads with GET /api/runs/{id}/events?after=N.

Only one run is active at a time: the Application has one GPU, and a second
race would slow both. Starting a run cancels the previous one.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

# Spawn, not fork: a forked child inherits the parent's CUDA state.
_CTX = mp.get_context("spawn")

SIDES = ("gpu", "cpu")


@dataclass
class SideSpec:
    """Everything one side of the race needs, as plain data for the child."""

    target: Callable
    args: tuple


@dataclass
class Run:
    id: str
    request: dict
    events: list[dict] = field(default_factory=list)
    done: bool = False
    cancelled: bool = False
    created: float = field(default_factory=time.time)
    _cond: threading.Condition = field(default_factory=threading.Condition)
    _procs: list = field(default_factory=list)

    def emit(self, source: str, payload: dict) -> None:
        with self._cond:
            event = {
                "seq": len(self.events),
                "source": source,
                "t": time.time(),
                **payload,
            }
            self.events.append(event)
            self._cond.notify_all()

    def finish(self) -> None:
        with self._cond:
            self.done = True
            self._cond.notify_all()

    def wait_events(self, after: int, timeout: float) -> tuple[list[dict], bool]:
        """Events numbered >= after; waits up to timeout for one to arrive."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while len(self.events) <= after and not self.done:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            return self.events[after:], self.done

    def cancel(self) -> None:
        if self.done:
            return
        self.cancelled = True
        for proc in list(self._procs):
            if proc.is_alive():
                proc.terminate()


class RunManager:
    def __init__(self, keep: int = 3):
        self._runs: dict[str, Run] = {}
        self._order: list[str] = []
        self._keep = keep
        self._lock = threading.Lock()

    def get(self, run_id: str) -> Run | None:
        return self._runs.get(run_id)

    def latest(self) -> Run | None:
        with self._lock:
            return self._runs[self._order[-1]] if self._order else None

    def start(
        self,
        request: dict,
        sides: dict[str, SideSpec],
        forecast: SideSpec | None = None,
    ) -> Run:
        """Start a run. ``forecast``, if given, trains the forecast models
        first; its target receives the provider path as its last-but-one
        argument and each side receives it as its last argument."""
        with self._lock:
            previous = self._runs[self._order[-1]] if self._order else None
            run = Run(id=uuid.uuid4().hex[:12], request=request)
            self._runs[run.id] = run
            self._order.append(run.id)
            while len(self._order) > self._keep:
                self._runs.pop(self._order.pop(0), None)
        if previous is not None:
            previous.cancel()
        threading.Thread(
            target=self._execute,
            args=(run, sides, forecast),
            daemon=True,
            name=f"run-{run.id}",
        ).start()
        return run

    # ------------------------------------------------------------------ worker

    def _execute(self, run: Run, sides: dict[str, SideSpec], forecast: SideSpec | None):
        provider_path = None
        try:
            run.emit("run", {"status": "started"})
            if forecast is not None:
                provider_path = os.path.join(
                    tempfile.gettempdir(), f"forecast_provider_{run.id}.pkl"
                )
                run.emit("run", {"status": "forecast_training"})
                result = self._run_child(
                    run, forecast.target, (*forecast.args, provider_path), None
                )
                if run.cancelled:
                    return
                if result is None or result.get("status") != "completed":
                    run.emit(
                        "run",
                        {
                            "status": "error",
                            "message": (result or {}).get(
                                "message", "Forecast training stopped unexpectedly"
                            ),
                            "error": (result or {}).get("error"),
                        },
                    )
                    return
                run.emit(
                    "run",
                    {
                        "status": "forecast_trained",
                        "models": result.get("models"),
                        "seconds": result.get("seconds"),
                    },
                )

            threads = []
            for name, spec in sides.items():
                args = (*spec.args, provider_path)
                t = threading.Thread(
                    target=self._run_child,
                    args=(run, spec.target, args, name),
                    daemon=True,
                    name=f"run-{run.id}-{name}",
                )
                threads.append(t)
            # Start both sides together for a fair race.
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            if run.cancelled:
                run.emit("run", {"status": "cancelled"})
            else:
                run.emit("run", {"status": "finished"})
            run.finish()
            if provider_path and os.path.exists(provider_path):
                try:
                    os.remove(provider_path)
                except OSError:
                    pass

    def _run_child(self, run: Run, target: Callable, args: tuple, source: str | None):
        """Run target(*args, queue) in a child process.

        With a source, relay every message as an event of that source and
        return None. Without one, return the child's last message.
        """
        q = _CTX.Queue()
        proc = _CTX.Process(target=target, args=(*args, q), daemon=True)
        run._procs.append(proc)
        if run.cancelled:
            return None
        proc.start()
        last: dict[str, Any] | None = None
        try:
            while True:
                try:
                    msg = q.get(timeout=1.0)
                except queue.Empty:
                    if run.cancelled:
                        return None
                    if not proc.is_alive():
                        # Exited without a final message: a native crash
                        # (e.g. a GPU library segfault) or an OOM kill.
                        try:
                            msg = q.get(timeout=1.0)
                        except queue.Empty:
                            msg = {
                                "status": "error",
                                "message": (
                                    "The worker process exited unexpectedly "
                                    f"(exit code {proc.exitcode})"
                                ),
                            }
                    else:
                        continue
                last = msg
                if source is not None:
                    run.emit(source, msg)
                if msg.get("status") in ("completed", "error"):
                    return last
        finally:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
            q.close()
