"""Runtime operational helpers: faulthandler, cgroup-aware CPU count, and StepWatchdog."""

from __future__ import annotations

import faulthandler
import io
import logging
import os
import sys
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger("drivevla.train.runtime_ops")


def enable_fault_diagnostics() -> bool:
    """Enable Python faulthandler safely across Linux/Windows and redirected streams."""
    try:
        if not faulthandler.is_enabled():
            faulthandler.enable(all_threads=True)
        return True
    except (AttributeError, OSError, io.UnsupportedOperation, ValueError):
        return False


def available_cpu_count() -> int:
    """Return the true container/cgroup-pinned CPU quota when available, else os.cpu_count()."""
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = os.sched_getaffinity(0)
            if affinity:
                return len(affinity)
        except OSError:
            pass
    return max(int(os.cpu_count() or 1), 1)


class StepWatchdog:
    """Lightweight daemon thread dumping all thread tracebacks if a rank stalls past timeout_s.

    Zero hot-loop overhead and completely disabled when `timeout_s <= 0`.
    """

    def __init__(
        self,
        timeout_s: float = 0.0,
        *,
        rank: int = 0,
        poll_interval_s: Optional[float] = None,
        on_timeout: Optional[Callable[[int, str, float], None]] = None,
    ):
        self.timeout_s = float(timeout_s)
        self.rank = int(rank)
        self.poll_interval_s = (
            float(poll_interval_s)
            if poll_interval_s is not None
            else max(0.05, min(5.0, self.timeout_s / 4.0 if self.timeout_s > 0 else 1.0))
        )
        self._on_timeout = on_timeout
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_beat = time.monotonic()
        self._step = 0
        self._phase = "init"
        self.triggered_count = 0

    def start(self) -> "StepWatchdog":
        if self.timeout_s <= 0.0:
            return self
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._last_beat = time.monotonic()
        self._thread = threading.Thread(
            target=self._run,
            name=f"step-watchdog-rank{self.rank}",
            daemon=True,
        )
        self._thread.start()
        return self

    def heartbeat(self, step: Optional[int] = None, phase: str = "train") -> None:
        if step is not None:
            self._step = int(step)
        self._phase = str(phase)
        self._last_beat = time.monotonic()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(1.0, self.poll_interval_s * 2.0))
        self._thread = None

    def _run(self) -> None:
        last_report = 0.0
        while not self._stop_event.wait(self.poll_interval_s):
            now = time.monotonic()
            elapsed = now - self._last_beat
            if elapsed >= self.timeout_s and (now - last_report) >= self.timeout_s:
                last_report = now
                self.triggered_count += 1
                if self._on_timeout is not None:
                    try:
                        self._on_timeout(self._step, self._phase, elapsed)
                    except Exception:
                        logger.exception("StepWatchdog callback failed on rank %d", self.rank)
                else:
                    logger.critical(
                        "StepWatchdog: rank %d stalled for %.1fs at step=%d phase=%s; dumping all thread tracebacks",
                        self.rank, elapsed, self._step, self._phase,
                    )
                    try:
                        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                    except Exception:
                        pass

    def __enter__(self) -> "StepWatchdog":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
