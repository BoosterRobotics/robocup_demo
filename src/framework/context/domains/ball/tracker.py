"""Derive short-term predictions from the last measurement without feeding them back."""

from __future__ import annotations

import math
import time
from dataclasses import replace

from geometry_msgs.msg import Pose2D
from vision_msgs.msg import Detection2D, ObjectHypothesisWithPose

from .....utils.geometry import inverse_transform_point_2d, transform_point_2d
from ....logging import get_logger
from ..field import FieldDimensions
from ..referee.placement import expected_ball_positions
from ..referee.state import GameControlState
from .detection import DetectionClass
from .prediction import predict_ball_end, propagate_ball
from .state import BallState


class BallContextObserver:
    """Select the local ball detection for this decision frame and populate ctx.ball."""

    def __init__(self, tracker: BallTracker) -> None:
        self.tracker = tracker

    def register_context(self, context) -> None:
        context.register("ball", BallState())

    def update(self, ctx) -> None:
        detection = None
        try:
            detection = next((
                item for item in (ctx.detections.detections if ctx.detections else ())
                if item.results and item.results[0].hypothesis.class_id == DetectionClass.BALL.value
            ), None)
        except (AttributeError, IndexError):
            pass
        if ctx.match.ball_replaced:
            self.tracker.reset()
        elif ctx.match.ball_stopped:
            self.tracker.stop_prediction()
        ctx.ball = self.tracker.update(
            robot_pose=ctx.self_pose, detection2d=detection,
            field_dimensions=ctx.field, game_state=ctx.game, team_id=ctx.team_id, now=ctx.now,
        )


class BallTracker:
    """Keep the last filtered sighting, velocity and quality on the decision thread. Predict on a copy so
    missed frames cannot bias the next velocity estimate or make confidence decay depend on tick rate.
    """

    def __init__(
        self,
        memory_duration: float = 2.0,
        filter_alpha: float = 0.4,
        min_confidence: float = 0.5,
        stability_threshold: float = 0.05,
        confidence_near_distance: float = 0.6,
        confidence_far_distance: float = 3.0,
        velocity_alpha: float = 0.35,
        velocity_max_dt: float = 0.5,
        stationary_speed_threshold: float = 0.08,
        ball_deceleration: float = 1.1,
        max_prediction_time: float = 4.0,
        game_state_consistency_distance: float = 0.45,
        logger=None,
    ) -> None:
        self.memory_duration = memory_duration
        self.filter_alpha = filter_alpha
        self.min_confidence = min_confidence
        self.stability_threshold = stability_threshold
        self.confidence_near_distance = confidence_near_distance
        self.confidence_far_distance = confidence_far_distance
        self.velocity_alpha = velocity_alpha
        self.velocity_max_dt = velocity_max_dt
        self.stationary_speed_threshold = stationary_speed_threshold
        self.ball_deceleration = ball_deceleration
        self.max_prediction_time = max_prediction_time
        self.game_state_consistency_distance = game_state_consistency_distance
        self._logger = get_logger(__name__, logger)
        self._observation: BallState | None = None

    def update(
        self,
        robot_pose: Pose2D | None = None,
        detection2d: Detection2D | None = None,
        field_dimensions: FieldDimensions | None = None,
        game_state: GameControlState | None = None,
        team_id: int | None = None,
        now: float | None = None,
    ) -> BallState:
        """Estimate on the frame clock. Standalone callers default to monotonic time."""
        now = time.monotonic() if now is None else now
        if self._observation is not None and now - self._observation.last_seen_time > self.memory_duration:
            self.reset()
        try:
            hypothesis = detection2d.results[0] if detection2d and detection2d.results else None
            if hypothesis is not None and hypothesis.hypothesis.class_id != DetectionClass.BALL.value:
                self._logger.debug(
                    "Ignoring non-ball detection with class_id=%s", hypothesis.hypothesis.class_id,
                )
            elif hypothesis is not None and hypothesis.hypothesis.score >= self.min_confidence:
                self._observation = self._observe(
                    hypothesis, detection2d, now, robot_pose, field_dimensions, game_state, team_id,
                )
                return self._observation
        except Exception:
            self._logger.exception("BallTracker update failed")
        return self._remember(now, robot_pose, field_dimensions, game_state, team_id)

    def reset(self) -> None:
        self._observation = None

    def stop_prediction(self) -> None:
        """The ball is stationary in SET. Keep its measured position and discard prior velocity."""
        if self._observation is not None:
            self._observation = replace(
                self._observation, vel_x=0.0, vel_y=0.0,
                end_field_x=self._observation.field_x, end_field_y=self._observation.field_y,
            )

    def set_logger(self, logger) -> None:
        self._logger = get_logger(__name__, logger)

    def _observe(self, hypothesis: ObjectHypothesisWithPose, detection: Detection2D,
                 now: float, pose: Pose2D | None, field: FieldDimensions | None,
                 game: GameControlState | None, team_id: int | None) -> BallState:
        previous = self._observation
        position = hypothesis.pose.pose.position
        rel_x, rel_y = position.x, position.y
        if previous is not None:
            rel_x, rel_y = self._smooth(rel_x, rel_y, previous.rel_x, previous.rel_y)
        field_x, field_y = (
            transform_point_2d(rel_x, rel_y, pose.x, pose.y, pose.theta)
            if pose is not None else (rel_x, rel_y)
        )
        if previous is not None:
            field_x, field_y = self._smooth(field_x, field_y, previous.field_x, previous.field_y)

        consistent = self._is_consistent(field_x, field_y, field, game, team_id)
        confidence, variance = self._quality(hypothesis.hypothesis.score, rel_x, rel_y, consistent)
        vel_x, vel_y = self._velocity(field_x, field_y, now)
        end_x, end_y = self._end_position(field_x, field_y, vel_x, vel_y, field)
        return BallState(
            is_known=True, is_currently_detected=True, is_position_consistent=consistent,
            rel_x=rel_x, rel_y=rel_y, field_x=field_x, field_y=field_y,
            vel_x=vel_x, vel_y=vel_y, end_field_x=end_x, end_field_y=end_y,
            confidence=confidence, position_variance=variance,
            last_seen_time=now, age=0.0, detection2d=detection,
        )

    def _remember(self, now: float, pose: Pose2D | None, field: FieldDimensions | None,
                  game: GameControlState | None, team_id: int | None) -> BallState:
        observed = self._observation
        if observed is None:
            return BallState()
        age = max(0.0, now - observed.last_seen_time)
        x, y, vx, vy = observed.field_x, observed.field_y, observed.vel_x, observed.vel_y
        if age > 0.0 and math.hypot(vx, vy) >= self.stationary_speed_threshold:
            x, y, vx, vy = propagate_ball(
                x, y, vx, vy, age, deceleration=self.ball_deceleration,
                stationary_speed_threshold=self.stationary_speed_threshold,
                max_prediction_time=self.max_prediction_time, field_dimensions=field,
            )
        rel_x, rel_y = (
            inverse_transform_point_2d(x, y, pose.x, pose.y, pose.theta)
            if pose is not None else (observed.rel_x, observed.rel_y)
        )
        end_x, end_y = self._end_position(x, y, vx, vy, field)
        return replace(
            observed, age=age, is_currently_detected=False,
            is_position_consistent=self._is_consistent(x, y, field, game, team_id),
            rel_x=rel_x, rel_y=rel_y, field_x=x, field_y=y, vel_x=vx, vel_y=vy,
            end_field_x=end_x, end_field_y=end_y,
            confidence=max(0.0, observed.confidence * (1 - age / self.memory_duration)),
            position_variance=observed.position_variance + 0.04 * age,
        )

    def _smooth(self, x: float, y: float, old_x: float, old_y: float) -> tuple[float, float]:
        alpha = self.filter_alpha
        return alpha * x + (1 - alpha) * old_x, alpha * y + (1 - alpha) * old_y

    def _velocity(self, x: float, y: float, now: float) -> tuple[float, float]:
        previous = self._observation
        if previous is None:
            return 0.0, 0.0
        dt = now - previous.last_seen_time
        if dt <= 1e-3 or dt > self.velocity_max_dt:
            return previous.vel_x, previous.vel_y
        dx, dy = x - previous.field_x, y - previous.field_y
        if math.hypot(dx, dy) < self.stability_threshold:
            dx = dy = 0.0
        alpha = self.velocity_alpha
        vx = alpha * (dx / dt) + (1 - alpha) * previous.vel_x
        vy = alpha * (dy / dt) + (1 - alpha) * previous.vel_y
        return (0.0, 0.0) if math.hypot(vx, vy) < self.stationary_speed_threshold else (vx, vy)

    def _quality(self, score: float, rel_x: float, rel_y: float,
                 consistent: bool) -> tuple[float, float]:
        distance = math.hypot(rel_x, rel_y)
        if distance <= self.confidence_near_distance:
            factor = 1.0
        elif distance >= self.confidence_far_distance:
            factor = 0.35
        else:
            span = self.confidence_far_distance - self.confidence_near_distance
            factor = 1.0 - 0.65 * (distance - self.confidence_near_distance) / span
        if abs(rel_x) < self.stability_threshold and abs(rel_y) < self.stability_threshold:
            factor = min(1.0, factor * 1.05)
        confidence = max(0.0, min(1.0, score * factor)) * (1.0 if consistent else 0.2)
        variance = (0.025 + 0.018 * distance * distance) / max(0.08, confidence)
        return confidence, min(4.0, max(0.01, variance))

    def _end_position(self, x: float, y: float, vx: float, vy: float,
                      field: FieldDimensions | None) -> tuple[float, float]:
        return predict_ball_end(
            x, y, vx, vy, deceleration=self.ball_deceleration,
            stationary_speed_threshold=self.stationary_speed_threshold,
            max_prediction_time=self.max_prediction_time, field_dimensions=field,
        )

    def _is_consistent(self, x: float, y: float, field: FieldDimensions | None,
                       game: GameControlState | None, team_id: int | None) -> bool:
        if field is None or game is None:
            return True
        candidates = expected_ball_positions(field, game, team_id)
        return not candidates or any(
            math.hypot(x - cx, y - cy) <= self.game_state_consistency_distance
            for cx, cy in candidates
        )
