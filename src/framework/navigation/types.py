"""Navigation types independent of ROS, robot SDK and game state."""

from dataclasses import dataclass, field
from enum import Enum


Point = tuple[float, float]
Bounds = tuple[float, float, float, float]  # min_x, max_x, min_y, max_y


@dataclass
class Obstacle:
    """Circular exclusion zone. Clearance includes the physical radius and safety margin."""

    x: float
    y: float
    clearance: float
    observed_at: float | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Pose:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0


@dataclass(frozen=True)
class Velocity:
    """Forward, lateral and yaw velocity in the robot frame."""

    vx: float = 0.0
    vy: float = 0.0
    vt: float = 0.0


class NavigationStatus(Enum):
    IDLE = "idle"
    RUNNING = "running"
    ARRIVED = "arrived"
    FAILED = "failed"


@dataclass(frozen=True)
class NavigationResult:
    """A velocity of None means no navigation command, distinct from a stop command."""

    status: NavigationStatus
    velocity: Velocity | None = None


@dataclass(frozen=True)
class NavigationSnapshot:
    target: Pose | None
    path: tuple[Pose, ...]
    waypoint: Pose | None
    status: NavigationStatus
    mode: str
