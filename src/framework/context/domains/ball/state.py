"""Local and team estimates have different roles. ctx.ball includes short tracking memory and robot-relative
measurements for motion and gaze. ctx.team_ball fuses field observations for coordination when local
tracking fails. Only local sightings are eligible for broadcast.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vision_msgs.msg import Detection2D


@dataclass
class BallState:
    """One frame of local BallTracker output: relative and field coordinates, velocity, stopping point and
    quality.
    """

    # Short memory keeps Player.attack from restarting kicks on brief misses.
    # Gaze follows boxes only while is_currently_detected; otherwise it reacquires by direction.
    is_known:       bool  = False

    # Robot-relative position in meters for kick thresholds and SDK input.
    # During brief misses, transform the predicted field position using the current pose.
    rel_x:          float = 0.0
    rel_y:          float = 0.0

    # Field coordinates in meters for approach and avoidance,
    # obstacle filtering, team broadcasts and fusion.
    field_x:        float = 0.0
    field_y:        float = 0.0

    # Field velocity in m/s for local prediction.
    vel_x:          float = 0.0
    vel_y:          float = 0.0
    # Predicted field stopping point in meters for search and visualization.
    # Search prefers a valid team estimate before falling back to local prediction.
    end_field_x:    float = 0.0
    end_field_y:    float = 0.0

    # Approximate position variance for fusion. Lower values indicate greater precision.
    position_variance: float = 1.0

    # Confidence and timing
    confidence:     float = 0.0    # Combined confidence in [0, 1] from detection score and range reliability
    last_seen_time: float = 0.0    # Sighting timestamp on the same clock as the frame
    age:            float = math.inf  # Seconds since sighting, frozen at snapshot time
    is_currently_detected: bool = False   # Detected in this frame rather than remembered
    is_position_consistent: bool = True    # Consistent with the current placement rules

    # Use the last detection box for gaze only while is_currently_detected.
    # Navigation and visual kicks use the coordinate fields above.
    detection2d: Detection2D | None = None
    reference_usable: bool | None = None
    reference_estimate_stamp: float = 0.
    reference_seen_stamp: float = 0.
    reference_odometry: dict | None = None
    # Limit motion extrapolation only. Strategy and interception use the original velocity.
    reference_approach_scale: float = 1.


@dataclass
class TeamBallState:
    """Team estimate in field coordinates. Use for roles and search, never for visual kicks or rebroadcast:
    forwarding fused observations would create a feedback loop.
    """

    # Without a reliable estimate keep the last attacker or choose the lowest eligible number.
    # The attacker starts a body search once local memory also expires.
    is_known: bool = False
    # Field position in meters for roles, support, orientation and avoidance.
    # Positive x points toward the opposing goal. No robot-relative kick coordinates are available.
    field_x: float = 0.0
    field_y: float = 0.0
    # Field velocity in m/s for short predictions.
    vel_x: float = 0.0
    vel_y: float = 0.0
    # Stopping point in field meters for search under the friction model.
    # Attack approaches ctx.ball.field_x / field_y rather than this endpoint.
    end_field_x: float = 0.0
    end_field_y: float = 0.0
    # Fused confidence in [0, 1], distinct from the detection score.
    confidence: float = 0.0
    # Fusion weights confidence by inverse variance.
    position_variance: float = 1.0
    # Age of the newest clue in the winning cluster. Use receipt time for peer reports.
    age: float = math.inf
    # Primary source for diagnostics, such as self, self_memory or p2.
    source: str = "none"
    # Total observations considered in this fusion pass.
    sample_count: int = 0
    # Winning cluster size. A value below sample_count indicates disagreement.
    cluster_size: int = 0
    # True when some observations lie far from the winning cluster.
    disagreement: bool = False
