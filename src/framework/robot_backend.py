from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING

from .logging import get_logger

if TYPE_CHECKING:
    from boosteros.robots.booster import FallDownState
    from boosteros.types import TaskHandle


__all__ = ["RobotBackend"]


class RobotBackend:
    """Wrap BoosterOS device calls. Player owns control transfers and match state."""

    def __init__(
        self,
        robot_name: str | None = None,
        logger=None,
    ) -> None:
        """Load the SDK on demand and create robot and visual kick resources. Release partial allocations on
        failure.
        """
        self._logger = get_logger(__name__, logger)
        self._robot_closed = True
        self._soccer_kick_mgr_closed = True
        self._mode_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="robot_mode"
        )

        self._logger.info(
            "Initializing RobotBackend: robot_name=%s",
            robot_name or "<default>",
        )
        try:
            from boosteros.robots.booster import BoosterRobot, SoccerKickManager

            self._robot = BoosterRobot(
                virtual_robot_name=robot_name or "",
                enable_tf_listener=False,
            )
            self._robot_closed = False
            self._soccer_kick_mgr = SoccerKickManager(self._robot)
            self._soccer_kick_mgr_closed = False
            self._logger.info("RobotBackend initialized with boosteros")
        except Exception:
            self._logger.exception(
                "RobotBackend initialization failed: robot_name=%s",
                robot_name or "<default>",
            )
            try:
                self._close()
            except Exception:
                self._logger.exception("Cleanup after RobotBackend initialization failed")
            raise

    def set_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        """Send forward, lateral and angular velocity in the robot frame."""
        try:
            self._robot.set_velocity(vx=vx, vy=vy, vyaw=vyaw)
        except Exception:
            self._logger.exception("set_velocity failed")

    def stop(self) -> None:
        """Send zero velocity without resetting navigation or kick state."""
        self.set_velocity(vx=0.0, vy=0.0, vyaw=0.0)

    def rotate_head(self, pitch: float, yaw: float) -> None:
        """Set head pitch and yaw targets."""
        try:
            self._robot.set_head_angle(pitch=pitch, yaw=yaw)
        except Exception:
            self._logger.exception("rotate_head failed")

    def enable_visual_based_kick(self) -> None:
        """Enable BoosterOS visual kick mode."""
        try:
            self._soccer_kick_mgr.start()
            self._logger.info("visual based kick enabled")
        except Exception:
            self._logger.exception("enable_visual_based_kick failed")

    def disable_visual_based_kick(self) -> None:
        """Disable BoosterOS visual kick mode."""
        try:
            self._soccer_kick_mgr.stop()
            self._logger.info("visual based kick disabled")
        except Exception:
            self._logger.exception("disable_visual_based_kick failed")

    def update_visual_kick_command(self, direction: float, power: float) -> None:
        """Update kick direction (robot-relative yaw) and power."""
        try:
            self._soccer_kick_mgr.update_command(direction=direction, power=power)
        except Exception:
            self._logger.exception("update_visual_kick_command failed")

    def update_visual_kick_ball(self, x: float, y: float) -> None:
        """Set the robot-relative ball position used for visual kicks."""
        try:
            self._soccer_kick_mgr.update_ball(x=x, y=y)
        except Exception:
            self._logger.exception("update_visual_kick_ball failed")

    def get_mode(self) -> str | None:
        """Read the actual SDK motion mode. Log failures and return unknown."""
        try:
            return self._robot.get_mode()
        except Exception:
            self._logger.exception("get_mode failed")
            return None

    def request_mode(self, mode: str) -> Future[None]:
        """Switch gait and mode on a worker and return a future immediately. Player serializes requests and
        handles retries.
        """
        return self._mode_executor.submit(self._set_mode, mode)

    def _set_mode(self, mode: str) -> None:
        try:
            self._robot.set_gait("soccer")
            self._robot.set_mode(mode)
        except Exception:
            self._logger.exception("request_mode(%s) failed", mode)
            raise

    def get_up(self) -> TaskHandle[None]:
        """Return the nonblocking SDK recovery task. The caller handles submission failures."""
        try:
            return self._robot.get_up()
        except Exception:
            self._logger.exception("get_up failed")
            raise

    def get_fall_down_state(self) -> FallDownState | None:
        """Read fall status from BoosterOS. Log errors and return unknown on failure."""
        try:
            return self._robot.get_fall_down_state()
        except Exception:
            self._logger.exception("get_fall_down_state failed")
            return None

    def _close(self) -> None:
        """Stop visual kicks before releasing the robot. Attempt all steps and raise the last failure. Mark
        each resource closed only on success so subsequent calls retry only unfinished work.
        """
        # Let mode switches finish before releasing the SDK. Only shutdown may block.
        self._mode_executor.shutdown(wait=True, cancel_futures=True)
        last_error = None
        if not self._soccer_kick_mgr_closed:
            try:
                self._soccer_kick_mgr.stop()
            except Exception as exc:
                self._logger.exception("close visual based kick failed")
                last_error = exc
            else:
                self._soccer_kick_mgr_closed = True
        if not self._robot_closed:
            try:
                self._robot._close()
            except Exception as exc:
                self._logger.exception("close robot failed")
                last_error = exc
            else:
                self._robot_closed = True
        if last_error is not None:
            raise last_error
