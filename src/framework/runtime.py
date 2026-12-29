"""Own ROS and hardware resources, schedule decisions and coordinate shutdown in one process."""

from __future__ import annotations

import os
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import CancelledError, Future
from dataclasses import replace
from typing import Any

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.context import Context as RosContext
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.task import Future as RosFuture
from rclpy.timer import Timer
from std_msgs.msg import String

from ..player import Player
from .communication import TeammateCommService
from .config import PlayerInfo, RuntimeConfig
from .game_controller_return import GameControllerReturn
from .context import Context
from .context.ros.parsers import parse_agent_game_control
from .context.ros.source import RosContextSource
from .localization_client import LocalizationClient
from .logging import get_logger
from .rerun_live import connect_rerun
from .visualization import VisualizationPublisher


class SoccerRuntime:
    """Manage the node, executor and player resources. Invoke the application once per frame."""

    def __init__(
        self,
        *,
        player_info: PlayerInfo,
        config: RuntimeConfig,
        play: Callable[[Context, Any, Player], None],
        create_store: Callable[[], Any],
        logger,
        whistle=None,
    ) -> None:
        self.player_info = player_info
        self.config = config
        self.logger = logger
        self._log = get_logger(__name__, logger)
        self._play = play
        self._create_store = create_store
        self._whistle = whistle

        # Rebuild observation sources, strategy memory and execution resources on each activation.
        self.store: Any = None
        self.player: Player | None = None
        self.node: Node | None = None
        self._ros_context: RosContext | None = None
        self._executor: MultiThreadedExecutor | None = None
        self._spin_stop = RosFuture()
        self._ros_error: Exception | None = None
        self._game_control_publisher = None
        self._game_controller_return = None
        self._link_stats = None
        self._visualization: VisualizationPublisher | None = None
        self._rerun = None
        self._context_source: RosContextSource | None = None
        self._teammate_comm: TeammateCommService | None = None
        self._decision_timer: Timer | None = None
        self._decision_stop = threading.Event()
        self._decision_stop.set()
        self._last_timer_time: int | None = None
        self.deadline_misses = 0
        self.visual_frames_skipped = 0
        self._last_scene = -float("inf")
        self._scene_ms = 0.
        # Never hold the state lock while joining a worker. Keep component operations short.
        self._lifecycle_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._worker_thread: threading.Thread | None = None
        self._startup_future: Future[None] | None = None
        self._startup_cancel = threading.Event()
        self._closing = False
        self._running = False
        # Serialize ticks with identity and match changes. Release before waiting for the executor.
        self._control_lock = threading.RLock()
        self._pending_command: str | None = None

    def start(self) -> Future[None]:
        """Start in the background. Repeated calls share a future until close. The future resolves after
        setup or failure cleanup; platform callbacks never block on it.
        """
        with self._state_lock:
            if self._closing:
                raise RuntimeError("Soccer runtime is closing")
            if self._startup_future is not None:
                return self._startup_future
            self._startup_cancel.clear()
            self._spin_stop = RosFuture()
            self._ros_error = None
            self._running = False
            self._decision_stop.set()
            self._last_timer_time = None
            self.deadline_misses = self.visual_frames_skipped = 0
            self._last_scene = -float("inf")
            self._scene_ms = 0.
            future: Future[None] = Future()
            future.set_running_or_notify_cancel()
            self._startup_future = future
            self._worker_thread = threading.Thread(
                target=self._run,
                args=(future,),
                name="soccer_runtime",
                daemon=True,
            )
            try:
                self._worker_thread.start()
            except Exception:
                self._worker_thread = self._startup_future = None
                raise
            return future

    def _check_startup_cancelled(self) -> None:
        if self._startup_cancel.is_set():
            raise CancelledError("Soccer runtime startup cancelled")

    def _run(self, future: Future[None]) -> None:
        try:
            self._initialize()
        except Exception as exc:
            if not isinstance(exc, CancelledError):
                self._log.error(
                    f"Soccer runtime startup failed: {exc}\n{traceback.format_exc()}"
                )
            try:
                self._close_resources()
            except Exception as cleanup_error:
                self._log.error(
                    f"Soccer runtime startup cleanup failed: {cleanup_error}\n{traceback.format_exc()}"
                )
            future.set_exception(exc)
        else:
            self._log.info("Soccer runtime started")
            future.set_result(None)
            if not self._startup_cancel.is_set():
                self._spin()

    def _create_ros_resources(self, player_info: PlayerInfo) -> None:
        """The runtime creates and releases the node, executor and publishers."""
        self._ros_context = RosContext()
        rclpy.init(context=self._ros_context)
        self.node = Node(
            "soccer_agent",
            context=self._ros_context,
            namespace=player_info.robot_name,
            use_global_arguments=False,
            parameter_overrides=[
                Parameter("use_sim_time", value=self.config.is_virtual_robot)
            ],
        )
        self._executor = MultiThreadedExecutor(num_threads=2, context=self._ros_context)
        self._executor.add_node(self.node)
        self._game_control_publisher = self.node.create_publisher(
            String, "/booster_agent/soccer_game_control", 1
        )
        self._rerun = connect_rerun(player_info, self._log, simulation=self.config.is_virtual_robot)
        self._visualization = VisualizationPublisher(
            self.node, rerun_live=self._rerun, background=True, simulation=self.config.is_virtual_robot
        )
        if not self.config.is_virtual_robot:
            if os.getenv("SOCCER_K1_COMM_RUN"):
                try:
                    from game_controller.link_stats import start_stats
                    self._link_stats = start_stats("brain", self._log)
                except ImportError as exc:
                    self._log.warning(f"Communication statistics unavailable: {exc}")
            self._game_controller_return = GameControllerReturn(
                identity=lambda: self.player_info, logger=self.node.get_logger(),
                fallen=self._game_controller_fallen, link_stats=self._link_stats,
            )
            self.node.create_subscription(
                String, "/soccer/game_controller", self._game_controller_return.receive, 10,
            )

    def _game_controller_fallen(self) -> bool:
        player = self.player
        state = player.fall_down_state if player is not None else None
        return state is None or not state.is_normal

    def _spin(self) -> None:
        """Run the ROS event loop on the initialization thread."""
        try:
            self._executor.spin_until_future_complete(self._spin_stop)
        except ExternalShutdownException as exc:
            if not self._startup_cancel.is_set():
                self._on_ros_error(exc)
        except Exception as exc:  # noqa: BLE001
            self._on_ros_error(exc)

    def _initialize(self) -> None:
        """Create resources on the worker. Allow ticks and component access only after all resources are
        ready.
        """
        self._check_startup_cancelled()
        with self._state_lock:
            player_info = self.player_info
        self._create_ros_resources(player_info)
        self._check_startup_cancelled()
        self.store = self._create_store()
        monitoring = {"link_stats": self._link_stats} if self._link_stats else {}
        policy = getattr(self.store, "policy", None) if self.config.is_virtual_robot else None
        self._context_source = RosContextSource(
            node=self.node,
            player_info=player_info,
            config=self.config,
            roll_deceleration=policy.prediction_deceleration if policy is not None else None,
            **monitoring,
        )
        if self._whistle is not None:
            # Between the official packet selection and MatchObserver, so
            # strategy and motion receive the same immutable effective state.
            self._context_source.context.register_observer(self._whistle, priority=12)
        self._check_startup_cancelled()
        self.player = Player(
            robot_name=player_info.robot_name or None,
            localization=LocalizationClient.from_node(
                self.node,
                logger=self.logger,
            ),
            on_localized=self._context_source.context.confirm_localization,
            sim_clock=self._context_source.now if self.config.is_virtual_robot else None,
            logger=self.logger,
            **({"motion_backend": "bhuman", "motion_node": self.node,
                 "motion_simulation": self.config.is_virtual_robot}
               if self.config.motion_backend == "bhuman" else {}),
        )
        self._check_startup_cancelled()
        self._teammate_comm = TeammateCommService(
            player_id=player_info.player_id,
            team_id=player_info.team_id,
            enabled=self.config.enable_teammate_comm,
            sim_clock_ns=self._context_source.now_ns if self.config.is_virtual_robot else None,
            logger=self.logger,
            **monitoring,
        )
        self._teammate_comm.start()
        self._check_startup_cancelled()
        with self._control_lock, self._state_lock:
            self._check_startup_cancelled()
            if self.player_info != player_info:
                self._teammate_comm.reinit(
                    player_id=self.player_info.player_id,
                    team_id=self.player_info.team_id,
                )
                self._context_source.context.set_player_team(
                    self.player_info.player_id,
                    self.player_info.team_id,
                )
            if self._pending_command is not None:
                self._apply_game_control(self._pending_command)
            self._decision_stop.clear()
            self._decision_timer = self.node.create_timer(
                max(0.001, self.config.decision_tick_period_ms / 1000.0),
                self._on_timer,
                callback_group=MutuallyExclusiveCallbackGroup(),
            )
            self._running = True

    def set_player_info(
        self,
        *,
        player_id: int | None = None,
        team_id: int | None = None,
    ) -> None:
        """Change match identity atomically. Device name and ROS namespace are fixed at startup."""
        with self._control_lock, self._state_lock:
            changes = {}
            if player_id is not None:
                changes["player_id"] = player_id
            if team_id is not None:
                changes["team_id"] = team_id
            player_info = replace(self.player_info, **changes)
            if self._running:
                self._teammate_comm.reinit(
                    player_id=player_info.player_id,
                    team_id=player_info.team_id,
                )
                self._context_source.context.set_player_team(
                    player_info.player_id,
                    player_info.team_id,
                )
            self.player_info = player_info

    def set_game_control(self, command: str) -> None:
        """Apply a manual game command or retain it until the next start."""
        with self._control_lock, self._state_lock:
            self._pending_command = command
            if self._running:
                self._apply_game_control(command)

    def _apply_game_control(self, command: str) -> None:
        message = String(data=command)
        self._context_source.context.update(
            "referee.agent_game", parse_agent_game_control(message)
        )
        self._game_control_publisher.publish(message)

    def _on_timer(self) -> None:
        """Run one tick from the ROS timer. A mutually exclusive callback group prevents reentry."""
        with self._control_lock:
            if self._decision_stop.is_set():
                return
            now = self.node.get_clock().now().nanoseconds
            # Humble may repeat a timestamp after a clock jump. Do not advance while paused.
            if now == self._last_timer_time or (self.config.is_virtual_robot and now <= 0):
                return
            self._last_timer_time = now
            if self._game_controller_return is not None:
                self._game_controller_return.tick()
            self._tick_once()

    def _on_ros_error(self, error: Exception) -> None:
        """Cancel the timer on executor failure, wait for the current frame and stop motion."""
        self._ros_error = error
        self._decision_stop.set()
        if self._decision_timer is not None:
            self._decision_timer.cancel()
        self._log.error(f"Soccer ROS executor failed: {error}")
        with self._control_lock:
            if self.player is not None:
                self.player.stop()

    def _tick_once(self) -> None:
        """Build a snapshot, invoke strategy with its private memory and publish visualization."""
        start = time.monotonic()
        try:
            context = self._context_source.snapshot(
                inputs={"teammates": self._teammate_comm.get_teammates()}
            )
            if self.config.motion_backend == "bhuman":
                if self.player.update_motion_context(context):
                    # A restarted runner or factory-mode excursion requires a
                    # fresh visual calibration before resuming Demo actions.
                    self._context_source.context.update("localization.confirmed_generation", None)
                    self.player.stop()
                    return
            play_start = time.perf_counter_ns()
            self._play(context, self.store, self.player)
            play_ms = (time.perf_counter_ns() - play_start) * 1e-6
            elapsed_ms = (time.monotonic() - start) * 1000.
            if elapsed_ms >= self.config.decision_tick_period_ms:
                self.deadline_misses += 1
            timings = context.get("reference.timing")
            if isinstance(timings, dict):
                timings.update(play_ms=play_ms, snapshot_motion_ms=max(0., elapsed_ms-play_ms),
                               scene_estimate_ms=self._scene_ms, decision_overruns=self.deadline_misses,
                               visual_frames_skipped=self.visual_frames_skipped)
            if self._rerun is not None:
                try:
                    self._rerun.record(context, self.store, self.player, elapsed_ms)
                except Exception as exc:
                    self._rerun.disable(exc)
            # Preserve event telemetry, radio, and motion on every tick. Only
            # shed optional scene construction, retaining a 5 Hz opportunity.
            now = time.monotonic()
            if (not self.config.is_virtual_robot
                    and (now - start) * 1000. + self._scene_ms >= self.config.decision_tick_period_ms
                    and now - self._last_scene < .2):
                self.visual_frames_skipped += 1
            else:
                self._last_scene = now
                scene_start = time.perf_counter_ns()
                self._publish_visualization(context)
                # Bound the estimate so a single delayed callback cannot
                # starve scene updates once the camera has recovered.
                cost = min(self.config.decision_tick_period_ms * 2.,
                           (time.perf_counter_ns() - scene_start) * 1e-6)
                self._scene_ms += .25 * (cost - self._scene_ms)
        except Exception as exc:  # noqa: BLE001
            self._log.error(f"decision tick failed: {exc}\n{traceback.format_exc()}")
            self.player.stop()

    def broadcast(self, ctx: Context, *, role: int, is_fallen: bool, tactics_packet: bytes = b"") -> bool:
        """Broadcast only the supplied local state. Do not infer roles from the execution layer."""
        if tactics_packet:
            return self._teammate_comm.publish_context(ctx, role=role, is_fallen=is_fallen, tactics_packet=tactics_packet)
        return self._teammate_comm.publish_context(ctx, role=role, is_fallen=is_fallen)

    def _publish_visualization(self, context: Context) -> None:
        """Publish visualization independently of decisions and radio broadcasts."""
        try:
            if not self._visualization.needs_frame():
                return
            self._visualization.publish_context(
                context,
                self.player.navigator.snapshot(),
                team_roles=self.store.team_roles,
                search_points=self.player.get_ball_search_waypoints(),
            )
        except Exception as exc:  # noqa: BLE001
            self._log.warning(f"visualization publish failed: {exc}")

    def close(self) -> None:
        """Cancel startup or signal the event loop to exit, then join the worker and release resources
        synchronously.
        """
        with self._lifecycle_lock:
            with self._state_lock:
                self._closing = True
                self._running = False
                self._startup_cancel.set()
                self._decision_stop.set()
                worker_thread = self._worker_thread
                startup_future = self._startup_future
            try:
                self._spin_stop.set_result(None)
                if worker_thread is not None:
                    if worker_thread is threading.current_thread():
                        raise RuntimeError("Cannot close runtime from its ROS thread")
                    # SDK calls during setup must return naturally. A running event loop should exit promptly.
                    worker_thread.join(timeout=2.0 if startup_future.done() else None)
                    if worker_thread.is_alive():
                        raise RuntimeError(
                            "Soccer runtime worker did not stop; resources are still in use"
                        )
                self._close_resources()
                with self._state_lock:
                    self._worker_thread = self._startup_future = None
            finally:
                with self._state_lock:
                    self._closing = False

    def _close_resources(self) -> None:
        """Startup rollback and normal cleanup are mutually exclusive."""
        with self._state_lock:
            self._running = False
            self._decision_stop.set()
        if self._decision_timer is not None:
            self._decision_timer.cancel()
        if not self._control_lock.acquire(timeout=2.0):
            raise RuntimeError(
                "Decision frame did not stop; resources are still in use"
            )
        try:
            if self.player is not None:
                try:
                    self.player.stop()
                except Exception as exc:  # noqa: BLE001
                    self._log.warning(f"Player stop failed: {exc}")
                # Cancel localization while the ROS node and executor are still alive.
                try:
                    self.player._close()
                except Exception as exc:  # noqa: BLE001
                    self._log.warning(f"Player cleanup failed: {exc}")
                self.player = None
        finally:
            self._control_lock.release()
        # Release the frame lock so queued callbacks can observe the stop flag and exit.
        if self._executor is not None:
            if not self._executor.shutdown(timeout_sec=2.0):
                raise RuntimeError(
                    "ROS callbacks did not stop; resources are still in use"
                )
            self._executor = None
        if self._context_source is not None:
            self._context_source.close()
        if self._visualization is not None:
            self._visualization.close()
        if self._rerun is not None:
            try:
                self._rerun.close()
            except Exception as exc:
                self._log.warning(f"Could not close the Rerun connection: {exc}")
            self._rerun = None
        if self.node is not None:
            self.node.destroy_node()
            self.node = None
        if self._game_controller_return is not None:
            self._game_controller_return.close()
            self._game_controller_return = None
        if self._ros_context is not None:
            if self._ros_context.ok():
                self._ros_context.shutdown()
            self._ros_context = None
        if self._teammate_comm is not None:
            try:
                self._teammate_comm.stop()
            except Exception as exc:  # noqa: BLE001
                self._log.warning(f"Teammate cleanup failed: {exc}")
        if self._link_stats is not None:
            self._link_stats.close()
            self._link_stats = None
        self._context_source = self._teammate_comm = None
        self._game_control_publisher = self._visualization = None
        self.player = self._decision_timer = None
        self.store = None
