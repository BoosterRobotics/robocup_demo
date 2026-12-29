from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

from geometry_msgs.msg import Pose2D

from .framework.behaviors.ball_search import BallSearchController
from .framework.behaviors.head_control import HeadController
from .framework.behaviors.movement_targets import (
    attack_approach_target,
    ball_escape_target,
)
from .framework.context import Context
from .framework.localization_client import LocalizationClient
from .framework.logging import get_logger
from .framework.navigation import (
    Bounds,
    NavigationResult,
    NavigationStatus,
    Navigator,
    Obstacle,
    Pose,
    Velocity,
)
from .framework.pending_operation import PendingOperation, TaskHandleAdapter
from .framework.robot_backend import RobotBackend
from .param import (
    GET_UP_RETRY_INTERVAL_SEC,
    KICK_ENTER_M,
    KICK_EXIT_M,
    MODE_RETRY_INTERVAL_SEC,
    NAV_FIELD_MARGIN_M,
    POSITION_BALL_CLEARANCE_M,
    POSITION_ESCAPE_ARRIVE_DIST_M,
)
from .utils.kick_power import PlannedKick
from .utils.geometry import normalize_rad, target_direction_in_robot_frame

if TYPE_CHECKING:
    from boosteros.robots.booster import FallDownState


class Player:
    def __init__(
        self,
        robot_name: str | None = None,
        *,
        localization: LocalizationClient,
        on_localized: Callable[[Pose2D, int], None],
        logger=None,
        motion_backend: str = "booster",
        motion_node=None,
        motion_simulation: bool = False,
        sim_clock: Callable[[], float] | None = None,
    ) -> None:
        self.motion_simulation = motion_simulation
        self.navigator = Navigator()
        self.logger = get_logger(__name__, logger)
        self.action = "stop"
        self._kicking = False
        self._motion_backend = motion_backend
        self._motion_key = None
        self._motion_runtime_id = None
        self._motion_localization_key = None
        from .framework.behaviors.reference_actions import ReferenceLocomotion
        self._reference_locomotion = ReferenceLocomotion()

        self._localization = localization
        self._on_localized = on_localized
        self._localization_operation = PendingOperation[Pose2D](
            "localization",
            logger=self.logger, clock=sim_clock,
        )
        self._localization_generation: int | None = None
        self._get_up_operation = PendingOperation[None](
            "get_up",
            retry_interval=GET_UP_RETRY_INTERVAL_SEC, clock=sim_clock,
            logger=self.logger,
        )
        self._mode_operation = PendingOperation[None](
            "mode request",
            retry_interval=MODE_RETRY_INTERVAL_SEC, clock=sim_clock,
            logger=self.logger,
        )
        self._requested_mode: str | None = None

        self._robot_closed = True
        try:
            if motion_backend == "bhuman":
                from .framework.bhuman_backend import BHumanBackend
                self._robot = BHumanBackend(node=motion_node, robot_name=robot_name, logger=logger, simulation=motion_simulation)
            elif motion_backend == "booster":
                self._robot = RobotBackend(robot_name=robot_name, logger=logger)
            else:
                raise ValueError(f"Unsupported motion backend: {motion_backend!r}")
            self._robot_closed = False
            self._search_ball = BallSearchController(self)
            self._head = HeadController(self._robot.rotate_head, motion_simulation,
                                        motion_backend == "bhuman" and not motion_simulation)
        except Exception:
            try:
                self._close()
            except Exception:
                self.logger.exception("Resource cleanup after Player initialization failed")
            raise

    def _close(self) -> None:
        """Release localization requests and device resources owned by Player on Agent shutdown."""
        try:
            self._cancel_localization()
        finally:
            if not self._robot_closed:
                self._robot._close()
                self._robot_closed = True

    @property
    def fall_down_state(self) -> FallDownState | None:
        """Read the latest cached fall status, or None if unavailable."""
        return self._robot.get_fall_down_state()

    @property
    def is_fallen(self) -> bool:
        """Check whether the robot is falling, down or recovering."""
        state = self.fall_down_state
        return (
            state is not None
            and not state.is_normal
            and (state.is_falling or state.is_getting_up or state.has_fallen)
        )

    @property
    def mode(self) -> str | None:
        """Read the actual motion mode or return unknown."""
        return self._robot.get_mode()

    def update_motion_context(self, ctx: Context) -> bool:
        """Forward local observations to B-Human without changing strategy."""
        if self._motion_backend == "bhuman":
            key = self._robot.control_key
            runtime_changed = bool(key[0] and self._motion_runtime_id and key[0] != self._motion_runtime_id)
            localization_key = self._robot.localization_key
            localization_changed = bool(localization_key is not None and self._motion_localization_key is not None
                                        and localization_key != self._motion_localization_key)
            if localization_key is not None:
                self._motion_localization_key = localization_key
            if key[0]:
                self._motion_runtime_id = key[0]
            if key != self._motion_key:
                self.reset_action()
                self._motion_key = key
                self._reference_locomotion.planner.reset()
                self._reference_locomotion.contact_until = -float("inf")
            if not (runtime_changed or localization_changed):
                self._robot.update_context(ctx)
            return runtime_changed or localization_changed
        return False

    def set_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        """Set body-frame velocity only (m/s, m/s, rad/s)."""
        self._robot.set_velocity(vx=vx, vy=vy, vyaw=vyaw)

    def stop(self) -> None:
        """Exit kicks and navigation and send zero velocity if allowed. Preserve localization and search
        progress.
        """
        if self._motion_backend == "bhuman":
            self._robot.cancel_mode_request()
            self._robot.set_recovery_allowed(False)
        try:
            self._cancel_motion()
        finally:
            self._send_stop_if_ready()

    def _cancel_motion(self) -> None:
        self.navigator.cancel()
        self._release_kick()

    def _send_stop_if_ready(self) -> None:
        # Even on shutdown, send zero velocity only while upright in Walk mode.
        state = self.fall_down_state
        if state is None or not state.is_normal:
            return
        # Do not advance preparation during a stop. Completed handles must not prevent braking.
        for task in (self._get_up_operation.task, self._mode_operation.task):
            if task is not None and not task.done():
                return
        if self.mode == "walk":
            self._robot.stop()

    @property
    def motion_backend(self):
        return self._motion_backend

    @property
    def visual_kick_acknowledged(self):
        return self._motion_backend == "bhuman" and self._robot.visual_acknowledged

    @property
    def visual_kick_executing(self):
        return self._motion_backend == "bhuman" and self._robot.visual_kick_executing

    @property
    def visual_kick_exit_pending(self):
        return self._motion_backend == "bhuman" and self._robot.visual_exit_pending

    @property
    def kick_speed_supported(self):
        return self._motion_backend == "bhuman" and self._robot.kick_speed_supported

    @property
    def visual_kick_active(self) -> bool:
        return self._kicking

    @property
    def kick_feedback(self):
        return self._robot.kick_feedback() if self._motion_backend == "bhuman" else None

    @property
    def kick_execution(self):
        if self._motion_backend == "bhuman":
            return self._robot.kick_execution()
        return (0, 0, 0)

    def _release_kick(self) -> None:
        """Exit the continuous kick session without resetting other skills."""
        if self._kicking:
            self._robot.disable_visual_based_kick()
            self._kicking = False

    def _kick(self, direction: float, power: float, x: float, y: float, plan: PlannedKick | None = None,
              *, goal=(0., 0.)) -> None:
        """Cancel navigation on takeover. Later frames update only kick direction, power and ball position."""
        if not self._kicking:
            if self._motion_backend == "bhuman":
                self.navigator.cancel()
            else:
                self.stop()
            self._robot.enable_visual_based_kick()
            self._kicking = True
        if plan is not None and self._motion_backend == "bhuman":
            self._robot.update_planned_kick(direction, plan)
        else:
            self._robot.update_visual_kick_command(direction=direction, power=power)
        if self._motion_backend == "bhuman":
            self._robot.update_visual_kick_ball(x=x, y=y, goal=goal)
        else:
            self._robot.update_visual_kick_ball(x=x, y=y)

    def request_mode(self, mode: str) -> bool:
        """Return True once the request finishes and the actual mode matches the target."""

        def start():
            self._requested_mode = mode
            return self._robot.request_mode(mode)

        return self._mode_operation.step(
            start=start,
            satisfied=lambda: self.mode == mode,
            retry_now=mode != self._requested_mode,
        )

    def get_up(self) -> bool:
        """Return True once recovery finishes and body state is normal."""
        return self._step_get_up(self.fall_down_state)

    def _step_get_up(self, state: FallDownState | None) -> bool:
        return self._get_up_operation.step(
            start=lambda: TaskHandleAdapter(self._robot.get_up(), name="get_up"),
            satisfied=lambda: state is not None and state.is_normal,
            can_start=lambda: (
                state is not None
                and state.has_fallen
                and not state.is_falling
                and not state.is_getting_up
                and state.recoverable
            ),
        )

    def ensure_ready(
        self, *, allow_get_up: bool = True, allow_mode_switch: bool = True
    ) -> bool:
        """Check for upright Walk mode and completed preparation. Request recovery only with referee
        permission.
        """
        if self._motion_backend == "bhuman":
            self._robot.set_recovery_allowed(allow_get_up)
        state = self.fall_down_state
        if state is None or not state.is_normal:
            self._clear_action()
            if allow_get_up:
                self.action = "recover"
                self.get_up()
            return False
        # While upright, wait for and consume existing recovery tasks without resubmitting.
        if self._get_up_operation.pending and not self._step_get_up(state):
            self._clear_action()
            self.action = "recover"
            return False
        if self._mode_operation.pending and self._requested_mode is not None:
            self.request_mode(self._requested_mode)
            if self._mode_operation.pending:
                self._wait_for_walk()
                return False
        if self.mode != "walk":
            self._wait_for_walk()
            if allow_mode_switch:
                self.request_mode("walk")
            return False
        return True

    def _wait_for_walk(self) -> None:
        # Preserve pending localization through mode changes. Clear old moves without sending velocity outside Walk.
        self._cancel_motion()
        self._search_ball.reset()
        if self.action != "localization":
            self.action = "switching_mode"

    def _navigate(
        self,
        ctx: Context,
        obstacles: list[Obstacle] | None = None,
        *,
        bounds: Bounds | None = None,
    ) -> NavigationResult:
        """Compute navigation for this frame. The caller sends device commands."""
        if ctx.self_pose is None:
            return NavigationResult(NavigationStatus.FAILED, Velocity())
        pose = Pose(x=ctx.self_pose.x, y=ctx.self_pose.y, theta=ctx.self_pose.theta)
        return self.navigator.tick(
            pose, ctx.obstacles if obstacles is None else obstacles, bounds=bounds
        )

    def walk_to(
        self,
        ctx: Context,
        target: Pose2D | Pose | None,
        *,
        avoid_ball: bool = True,
        avoid_robots: bool = True,
        ball_obstacle: Obstacle | None = None,
        field_margin: float = NAV_FIELD_MARGIN_M,
        direct_velocity: Velocity | None = None,
        intercept_seconds: float = 0.,
    ) -> bool:
        """Track the latest pose, stop on arrival and resume after drift. Use the team ball for avoidance
        unless ball_obstacle overrides its center and radius. Return True inside the arrival tolerance
        including hysteresis. Stop and clear on missing input.
        """
        if target is None or ctx.self_pose is None:
            self.reset_action()
            return False
        self._select_action("walk")
        return (
            self._walk_to(
                ctx,
                target,
                avoid_ball=avoid_ball,
                avoid_robots=avoid_robots,
                ball_obstacle=ball_obstacle,
                field_margin=field_margin, direct_velocity=direct_velocity, intercept_seconds=intercept_seconds,
            ).status
            == NavigationStatus.ARRIVED
        )

    def _walk_to(
        self,
        ctx: Context,
        target: Pose2D | Pose,
        *,
        avoid_ball: bool = True,
        avoid_robots: bool = True,
        ball_obstacle: Obstacle | None = None,
        field_margin: float = NAV_FIELD_MARGIN_M,
        direct_velocity: Velocity | None = None,
        intercept_seconds: float = 0.,
    ) -> NavigationResult:
        """Execute shared motion without resetting the owning skill's progress."""
        self._release_kick()
        if ctx.self_pose is None:
            self.stop()
            return NavigationResult(NavigationStatus.FAILED)
        obstacles = list(ctx.obstacles) if avoid_robots else []
        escaping = False
        if avoid_ball and ball_obstacle is None:
            ball = ctx.team_ball
            if ball is not None and ball.is_known:
                ball_obstacle = Obstacle(
                    ball.field_x, ball.field_y, POSITION_BALL_CLEARANCE_M
                )
        if avoid_ball and ball_obstacle is not None:
            distance = math.hypot(
                ctx.self_pose.x - ball_obstacle.x, ctx.self_pose.y - ball_obstacle.y
            )
            if distance <= ball_obstacle.clearance:
                target = ball_escape_target(ctx, target, ball_obstacle, obstacles)
                if target is None:
                    self.stop()
                    return NavigationResult(NavigationStatus.FAILED)
                escaping = True
            else:
                obstacles.append(ball_obstacle)
        self.navigator.update_target(
            Pose(x=target.x, y=target.y, theta=target.theta),
            arrive_distance=POSITION_ESCAPE_ARRIVE_DIST_M if escaping else None,
        )
        result = self._navigate(
            ctx,
            obstacles,
            bounds=ctx.field.bounds(margin=field_margin)
            if ctx.field is not None
            else None,
        )
        if result.velocity is not None:
            velocity = result.velocity
            if (direct_velocity is not None and not escaping and result.status == NavigationStatus.RUNNING
                    and self.navigator.waypoint is not None
                    and (self.navigator.waypoint.x, self.navigator.waypoint.y) == (target.x, target.y)):
                velocity = direct_velocity
                result = NavigationResult(result.status, velocity)
                if self._motion_backend == "bhuman" and intercept_seconds > 0.:
                    self._robot.set_velocity(velocity.vx, velocity.vy, velocity.vt,
                                             intercept_seconds=intercept_seconds,
                                             intercept_yaw=normalize_rad(target.theta-ctx.self_pose.theta))
                    return result
            if self._motion_backend == "bhuman" and ctx.get("reference.tracks"):
                from .framework.perception.brain.strategy.utils.visual_avoidance import nearbyArms
                mask = nearbyArms(self._reference_locomotion.obstacles(ctx), velocity.vt)
                if mask:
                    self._robot.set_velocity(velocity.vx,velocity.vy,velocity.vt,arm_clearance_mask=mask)
                    return result
            self.set_velocity(vx=velocity.vx, vy=velocity.vy, vyaw=velocity.vt)
        if escaping and result.status == NavigationStatus.ARRIVED:
            # Temporary avoidance waypoints do not replace the final goal.
            return NavigationResult(NavigationStatus.RUNNING, result.velocity)
        return result

    def scan_field(self, ctx: Context) -> None:
        """Scan for field landmarks during a localization hold; never request body motion."""
        self._head.scan_field(ctx)

    def look_at_ball(self, ctx: Context) -> None:
        """Track a visible ball or scan when it is missing."""
        ball = ctx.ball
        if self._motion_backend == "bhuman" and ctx.self_pose is not None:
            look = ctx.get("reference.contact_look")
            if look and (not ball or not ball.is_currently_detected):
                self._head.look_at_field_point(ctx, *look)
                return
            if self.motion_simulation and ctx.get("reference.studio_detections", False):
                self._head.track_studio(ctx)
                return
        if (self._motion_backend == "bhuman" and self.motion_simulation and ball is not None and
                ball.reference_usable is not None and ball.is_known and ball.age <= 2.):
            self._head.look_at_field_point(ctx, ball.field_x+.2*ball.vel_x, ball.field_y+.2*ball.vel_y)
        else:
            self._head.track_ball(ctx, self._search_ball)

    def track_pass_ball(self, ctx: Context, x: float, y: float) -> None:
        self._head.track_pass_ball(ctx, x, y)

    def look_at_field_point(self, ctx: Context, x: float, y: float) -> None:
        """Look along the pass while allowing lateral movement to receive it."""
        self._head.look_at_field_point(ctx, x, y)

    def search_ball(self, ctx: Context, *, teammates=()) -> None:
        """Reacquire a recent ball, then coordinate scanning and patrol of likely positions."""
        self._select_action("search")
        self._search_ball.teammates = teammates
        self._search_ball.tick(ctx)

    def get_ball_search_waypoints(self) -> list[Pose2D]:
        """Return a copy of search waypoints for visualization without advancing the search."""
        return list(self._search_ball.waypoints)

    def ensure_localized(self, ctx: Context) -> bool:
        """Return True for valid localization in the current frame. Otherwise request, retry or wait for a
        fresh snapshot.
        """
        if ctx.match.localization_valid and ctx.self_pose is not None:
            return True
        self._select_action("localization")
        generation = ctx.match.localization_generation
        if self._localization_generation != generation:
            self._cancel_localization()
            self._localization_generation = generation
        # Submit successful localization as input. Only the next snapshot can validate it.
        self._localization_operation.step(
            start=self._localization.request,
            satisfied=lambda: False,
            on_success=lambda pose: self._on_localized(pose, generation),
        )
        self._head.scan_field(ctx)
        return False

    def _cancel_localization(self) -> None:
        self._localization_generation = None
        self._localization_operation.cancel()

    def attack(
        self, ctx: Context, kick_target: tuple[float, float], *, power: float, plan: PlannedKick | None = None
    ) -> None:
        """Approach at range and delegate close motion to visual kick control. Stop on missing ball, pose or
        target. Strategy owns touch permission, search and aim.
        """
        if (
            ctx.ball is None
            or not ctx.ball.is_known
            or ctx.field is None
            or ctx.self_pose is None
            or not all(
                math.isfinite(value)
                for value in (
                    *kick_target,
                    power,
                    ctx.ball.field_x,
                    ctx.ball.field_y,
                    ctx.ball.rel_x,
                    ctx.ball.rel_y,
                )
            )
        ):
            self.stop()
            return
        self._select_action("attack")
        ball = ctx.ball
        distance_limit = KICK_EXIT_M if self._kicking else KICK_ENTER_M
        if (math.hypot(ball.rel_x, ball.rel_y) <= distance_limit
                or (plan is not None and self._motion_backend == "bhuman" and ball.is_currently_detected)):
            direction = target_direction_in_robot_frame(ctx.self_pose, *kick_target)
            if plan is not None:
                direction = normalize_rad(math.atan2(kick_target[1] - ball.field_y,
                                                     kick_target[0] - ball.field_x) - ctx.self_pose.theta)
            dx, dy = kick_target[0] - ctx.self_pose.x, kick_target[1] - ctx.self_pose.y
            c, s = math.cos(ctx.self_pose.theta), math.sin(ctx.self_pose.theta)
            self._kick(
                direction,
                power,
                ball.rel_x,
                ball.rel_y,
                plan, goal=(c*dx + s*dy, -s*dx + c*dy),
            )
            return
        target = attack_approach_target(ctx, kick_target)
        if target is None:
            self.stop()
            return
        self._walk_to(ctx, target, avoid_ball=False, avoid_robots=False)

    def execute_reference(self, ctx, decision):
        from .five_player_strategy import Action
        if (decision.action == Action.SEARCH and not decision.limited and not self.motion_simulation
                and ctx.game and not ctx.game.is_set_play_active()
                and not ctx.game.has_kicking_team() and not ctx.game.is_penalty_shootout()
                and not ctx.ball.is_known):
            # Reuse the phased search (last observation, sweep, field patrol).
            # Keep its navigator and timers alive between decision ticks.
            self.search_ball(ctx, teammates=decision.teammates)
            return
        if self._search_ball.active:
            self._search_ball.reset()
            self.navigator.cancel()
        if decision.action == Action.KICK:
            ball = ctx.ball
            if ball is None or not ball.reference_usable:
                if not self.motion_simulation:
                    self.stop()
                return
            if self.action != "attack":
                self._clear_action()
                self.action = "attack"
            from .framework.behaviors.reference_actions import kick_geometry
            direction, goal = kick_geometry(ctx, decision)
            self._kick(direction, decision.speed, ball.rel_x,ball.rel_y,
                PlannedKick(decision.speed,decision.strong,decision.just_hit,decision.avoidance_side,
                            decision.token, decision.intercept_seconds, decision.approach, decision.arm_mask,
                            decision.duel_path),
                goal=goal)
        elif decision.action in (Action.SEARCH,Action.WALK):
            # Cancel the old pursuit before publishing the next body command.
            self._release_kick()
            self.navigator.cancel()
            self.action = "search" if decision.action == Action.SEARCH else "walk"
            self._reference_locomotion.request(ctx,decision).send(self._robot)
        else:
            self.reset_action()

    def reset_action(self) -> None:
        """Clear previous actions. Send a stop only when motion is ready."""
        if self._motion_backend == "bhuman":
            self._robot.set_recovery_allowed(False)
        try:
            self._clear_action()
        finally:
            self._send_stop_if_ready()

    def _clear_action(self) -> None:
        """Cancel localization, navigation, search and kicks without issuing velocity commands."""
        self._cancel_localization()
        try:
            self._cancel_motion()
        finally:
            self._search_ball.reset()
            self.action = "stop"

    def _select_action(self, action: str) -> None:
        if action != self.action:
            self.reset_action()
            self.action = action
