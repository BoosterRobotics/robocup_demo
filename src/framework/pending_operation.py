from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import CancelledError, InvalidStateError
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar, runtime_checkable

if TYPE_CHECKING:
    from boosteros.types import TaskHandle

T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)


class Task(Protocol[T_co]):
    """Read result() only after done() to avoid blocking the control tick."""

    def done(self) -> bool: ...

    def result(self) -> T_co: ...


@runtime_checkable
class CancellableTask(Task[T_co], Protocol[T_co]):
    """Cancellation is optional for asynchronous handles."""

    def cancel(self) -> bool: ...


class TaskHandleAdapter:
    """Expose SDK TaskHandle completion as a result or exception."""

    def __init__(self, handle: TaskHandle[None], *, name: str) -> None:
        self.handle = handle
        self._name = name

    def done(self) -> bool:
        return self.handle.done()

    def result(self) -> None:
        if not self.done():
            raise InvalidStateError("task is still running")
        if self.handle.status != "SUCCEEDED":
            raise self.handle.error or RuntimeError(
                f"{self._name} ended with {self.handle.status}"
            )


class PendingOperation(Generic[T]):
    """Track at most one operation and consume its result once on the control thread. A completed handle
    stays pending until consumed. Retry time starts at submission failure or observed completion. The
    caller checks the live goal.
    """

    def __init__(self, name: str, *, retry_interval: float = 0.0, logger, clock: Callable[[], float] | None = None) -> None:
        self._name = name
        self._clock = clock
        self._retry_interval = retry_interval
        self._logger = logger
        self._task: Task[T] | None = None
        self._last_attempt_at = -float("inf")

    def _now(self):
        if self._clock is None:
            return time.monotonic()
        now = self._clock()
        if now < self._last_attempt_at:
            self._last_attempt_at = -float("inf")
        return now

    @property
    def task(self) -> Task[T] | None:
        return self._task

    @property
    def pending(self) -> bool:
        return self._task is not None

    def step(
        self,
        *,
        start: Callable[[], Task[T]],
        satisfied: Callable[[], bool],
        can_start: Callable[[], bool] = lambda: True,
        on_success: Callable[[T], None] | None = None,
        retry_now: bool = False,
    ) -> bool:
        """Return True only if the goal is satisfied. retry_now lets a new goal skip the retry delay without
        replacing unfinished work. Never consume a new submission immediately or retry a completed request
        on the same tick unless the goal changes.
        """
        completed = False
        if self._task is not None:
            if not self._task.done():
                return False
            task, self._task = self._task, None
            self._last_attempt_at = self._now()
            completed = True
            try:
                result = task.result()
            except CancelledError:
                self._logger.warning(
                    "%s task failed: %s cancelled", self._name, self._name
                )
            except Exception as exc:
                self._logger.warning("%s task failed: %s", self._name, exc)
            else:
                if on_success is not None:
                    on_success(result)
        if satisfied():
            return True
        if not can_start():
            return False
        if not retry_now and (
            completed or self._now() - self._last_attempt_at < self._retry_interval
        ):
            return False
        self._last_attempt_at = self._now()
        try:
            self._task = start()
        except Exception as exc:
            self._logger.warning("%s submission failed: %s", self._name, exc)
        return False

    def cancel(self) -> None:
        """Release the operation and reset retry timing for a cancellable handle."""
        task = self._task
        if task is not None and not isinstance(task, CancellableTask):
            raise TypeError(f"{self._name} task does not support cancellation")
        self._task = None
        self._last_attempt_at = -float("inf")
        if task is not None:
            task.cancel()
