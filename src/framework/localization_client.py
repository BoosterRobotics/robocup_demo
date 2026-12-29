from __future__ import annotations

from concurrent.futures import Future
from threading import RLock
from typing import TYPE_CHECKING

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Pose2D

from .logging import get_logger

if TYPE_CHECKING:
    from rclpy.action import ActionClient
    from rclpy.action.client import ClientGoalHandle
    from rclpy.node import Node
    from rclpy.task import Future as RosFuture
    from soccer_interfaces.action import EnterField


class LocalizationTask:
    """One localization task. ROS callbacks complete the future and cancellation propagates to the server."""

    def __init__(self, goal_future: RosFuture, *, logger=None) -> None:
        self._future: Future[Pose2D] = Future()
        self._goal_handle: ClientGoalHandle | None = None
        self._lock = RLock()
        self._logger = get_logger(__name__, logger) if logger is not None else None
        goal_future.add_done_callback(self._accepted)

    def done(self) -> bool:
        return self._future.done()

    def cancelled(self) -> bool:
        return self._future.cancelled()

    def result(self, timeout: float | None = None) -> Pose2D:
        return self._future.result(timeout)

    def exception(self, timeout: float | None = None) -> BaseException | None:
        return self._future.exception(timeout)

    def cancel(self) -> bool:
        """Stop waiting locally. If acceptance is pending, cancel the goal as soon as it is accepted."""
        with self._lock:
            if self.cancelled():
                return True
            if not self._future.cancel():
                return False
            self._cancel_goal()
            return True

    def _accepted(self, future: RosFuture) -> None:
        with self._lock:
            try:
                handle = future.result()
                if not handle.accepted:
                    if not self.done():
                        self._future.set_exception(
                            RuntimeError("EnterField goal rejected")
                        )
                    return
                self._goal_handle = handle
                if self.cancelled():
                    self._cancel_goal()
                    return
                handle.get_result_async().add_done_callback(self._completed)
            except Exception as exc:
                self._cancel_goal()
                if not self.done():
                    self._future.set_exception(exc)

    def _completed(self, future: RosFuture) -> None:
        with self._lock:
            if self.done():
                return
            try:
                response = future.result()
                self._goal_handle = None
                if response.status == GoalStatus.STATUS_CANCELED:
                    self._future.cancel()
                    return
                if response.status != GoalStatus.STATUS_SUCCEEDED:
                    raise RuntimeError(
                        f"EnterField ended with status {response.status} {response.result}"
                    )
                result: EnterField.Result = response.result
                if not result.success:
                    raise RuntimeError(f"EnterField failed: {result.message}")
                self._future.set_result(
                    Pose2D(
                        x=float(result.x),
                        y=float(result.y),
                        theta=float(result.theta),
                    )
                )
            except Exception as exc:
                self._cancel_goal()
                self._future.set_exception(exc)

    def _cancel_goal(self) -> None:
        if self._goal_handle is None:
            return
        handle, self._goal_handle = self._goal_handle, None
        try:
            handle.cancel_goal_async()
        except Exception as exc:
            if self._logger is not None:
                self._logger.warning(f"EnterField cancellation failed: {exc}")


class LocalizationClient:
    """Submit requests only. Callers handle progress, retries and result validity."""

    def __init__(
        self, *, action_client: ActionClient, action_type: type[EnterField], logger=None
    ) -> None:
        self.client = action_client
        self._goal_type = action_type
        self.logger = logger

    @classmethod
    def from_node(cls, node: Node, *, logger=None) -> LocalizationClient:
        """Handle replies on the existing runtime node and executor without creating threads."""
        from rclpy.action import ActionClient
        from soccer_interfaces.action import EnterField

        return cls(
            action_client=ActionClient(
                node, EnterField, "soccer/localization/enter_field"
            ),
            action_type=EnterField,
            logger=logger,
        )

    def request(self) -> LocalizationTask:
        """Submit one nonblocking request. Raise on submission failure so the caller can retry."""
        if not self.client.server_is_ready():
            raise RuntimeError("EnterField server is unavailable")
        return LocalizationTask(
            self.client.send_goal_async(self._goal_type.Goal()),
            logger=self.logger,
        )
