"""Event-driven latest-frame scheduling, with optional simulation timestamps."""

import math
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any


class LatestFrameScheduler:
    """One latest frame shared by serial workers with independent start-rate caps.

    A busy worker leaves its next frame in the latest slot; new input replaces
    that slot. Completion and input arrival both allow work to resume, without
    polling or replaying a frame twice. Studio rate limits follow frame timestamps.
    """

    def __init__(
        self,
        tasks: Mapping[str, tuple[float, Callable[[Any], None]]],
        on_error: Callable[[str, Exception], None],
    ) -> None:
        for fps, _ in tasks.values():
            if not math.isfinite(fps) or fps < 0:
                raise ValueError("FPS must be finite and nonnegative (0 is unlimited)")
        self._condition = threading.Condition()
        self._latest = None
        self._sim_time_ns = None
        self._epoch = 0
        self._sequence = 0
        self._closed = False
        self._on_error = on_error
        self._threads = [
            threading.Thread(
                target=self._run, args=(name, fps, callback),
                name=f"vision-{name}", daemon=True,
            )
            for name, (fps, callback) in tasks.items()
        ]
        for thread in self._threads:
            thread.start()

    def submit(self, frame: Any, *, sim_time_ns: int | None = None) -> None:
        with self._condition:
            if self._closed:
                return
            self._sim_time_ns = sim_time_ns
            self._latest = frame
            self._sequence += 1
            self._condition.notify_all()

    def discard_pending(self) -> None:
        """Drop cached input from an old source-clock epoch, without stopping workers."""
        with self._condition:
            self._latest = None
            self._epoch += 1
            self._condition.notify_all()

    def _run(self, name: str, fps: float, callback: Callable[[Any], None]) -> None:
        epoch = -1
        next_sim_ns = 0
        consumed = 0
        next_start = 0.0
        period = 1.0 / fps if fps else 0.0
        while True:
            with self._condition:
                while True:
                    if self._closed:
                        return
                    if self._latest is None or consumed == self._sequence:
                        self._condition.wait()
                        continue
                    if self._sim_time_ns is not None:
                        # A new exposure or a clock reset wakes this worker, never a wall timer.
                        consumed = self._sequence
                        if epoch != self._epoch:
                            epoch = self._epoch
                            next_sim_ns = 0
                        if self._sim_time_ns <= 0 or self._sim_time_ns < next_sim_ns:
                            continue
                        next_sim_ns = self._sim_time_ns + round(period * 1e9)
                        frame = self._latest
                        break
                    delay = next_start - time.monotonic()
                    if delay > 0:
                        self._condition.wait(timeout=delay)
                        continue
                    frame = self._latest
                    consumed = self._sequence
                    next_start = time.monotonic() + period
                    break
            try:
                callback(frame)
            except Exception as exc:
                self._on_error(name, exc)

    def close(self, timeout: float | None = None) -> None:
        """Stop accepting input, discard pending work, and finish running tasks."""
        with self._condition:
            self._closed = True
            self._latest = None
            self._condition.notify_all()
        for thread in self._threads:
            thread.join(timeout)
            if thread.is_alive():
                raise RuntimeError(f"{thread.name} did not stop; resources are still in use")
