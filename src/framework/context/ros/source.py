"""Bind Context to the runtime ROS node and build snapshots."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
import time
from std_msgs.msg import String

from rclpy.node import Node

from ...config import RUNTIME_CONFIG, PlayerInfo, RuntimeConfig
from .. import Context
from ..assembly import register_default_contexts
from .topics import ContextTopics, register_topics


def _safe_for_field_update(frame):
    # Studio can report state=walk while the pass/shoot policy is executing.
    # A visual request alone is not a kick: keep correcting during approach.
    status = frame.get("reference.status") or {}
    odometry = frame.get("reference.odometry")
    return bool(odometry and status.get("runtime_id") == odometry[-1]["runtime_id"]
                and -.1 <= frame.now - status.get("stamp_ns", 0) * 1e-9 <= .5
                and status.get("state") in ("stand", "walk", "approach")
                and status.get("policy") not in ("pass", "shoot")
                and not status.get("recovery_needed") and not status.get("recovery_running")
                and not status.get("sensor_hold"))


class RosContextSource:
    """Connect subscriptions and observers. The host owns the node, executor and schedule."""

    def __init__(
        self,
        *,
        node: Node,
        player_info: PlayerInfo,
        config: RuntimeConfig = RUNTIME_CONFIG,
        link_stats=None,
        roll_deceleration: float | None = None,
    ):
        self.config = config
        self.context = Context(player_info.player_id, player_info.team_id)
        self._clock = node.get_clock()
        self._localization_context_pub = (node.create_publisher(String,
            "soccer/reference/localization_context", 1) if config.motion_backend == "bhuman" else None)
        self.context_registry = register_default_contexts(
            self.context,
            logger=node.get_logger(),
            options=dict(asdict(config), roll_deceleration=roll_deceleration),
        )
        path = os.getenv("SOCCER_K1_OBSERVATIONS")
        self._observations = None
        if path and not config.is_virtual_robot and config.motion_backend == "bhuman":
            from .observation_ring import ObservationReader
            self._observations = ObservationReader(path)
            node.get_logger().info("K1 observations: shared memory")
        register_topics(self.context_registry, shared_observations=self._observations is not None,
                        link_stats=link_stats, sim_clock_ns=self.now_ns if config.is_virtual_robot else None)
        # Keep handles alive until the host node releases its subscriptions.
        self._topics = ContextTopics(node, self.context_registry)

    def close(self):
        if self._observations is not None:
            self._observations.close()

    def snapshot(self, now=None, *, inputs=None):
        """Copy received inputs and run observers from the decision callback."""
        reader = getattr(self, "_observations", None)
        if reader is not None:
            start = time.perf_counter()
            inputs = dict(inputs or {})
            inputs["reference.frames"] = reader.snapshot()
            read_ms = (time.perf_counter() - start) * 1000
        snapshot_start = time.perf_counter()
        frame = self.context.snapshot(self.now() if now is None else now, inputs=inputs)
        timing = frame.get("reference.timing")
        if timing is not None:
            timing["snapshot_ms"] = (time.perf_counter() - snapshot_start) * 1000
            if reader is not None:
                timing["read_ms"] = read_ms
        if getattr(self, "_localization_context_pub", None) is not None:
            game = frame.game
            enabled = bool(game is not None and frame.match.localization_valid and
                not game.is_penalty_shootout() and
                not frame.match.penalized and frame.get('reference.active', True) and
                game.state.value in ("READY", "SET", "PLAYING"))
            report = dict(stamp=frame.now, enabled=enabled, motion_safe=_safe_for_field_update(frame))
            if self.config.is_virtual_robot:
                frames = frame.get('reference.frames', ())
                odometry = frame.get('reference.odometry', ())
                report.update(localized=frame.match.localization_valid,
                              reference_active=frame.get('reference.active'),
                              detection_stamp=frames[-1]['stamp'] if frames else None,
                              odometry_stamp_ns=odometry[-1]['stamp_ns'] if odometry else None,
                              capture_stamp=frame.get('reference.capture_stamp'),
                              ball_seen_stamp=frame.ball.reference_seen_stamp,
                              ball_usable=frame.ball.reference_usable)
                if frame.get("reference.studio_detections", False):
                    report["studio_pose_stamp_ns"] = frame.get("reference.studio_pose_stamp_ns")
            self._localization_context_pub.publish(String(data=json.dumps(report)))
        return frame

    def now(self):
        """Use the host ROS clock so pauses and time resets work with use_sim_time."""
        return self.now_ns() / 1e9

    def now_ns(self):
        return self._clock.now().nanoseconds
