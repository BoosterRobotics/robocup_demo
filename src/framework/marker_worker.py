"""Bounded RViz handoff. The decision loop never waits for a ROS publish."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from geometry_msgs.msg import Pose2D
    from .communication import TeammateState
    from .context import Context
    from .context.domains.ball.state import BallState, TeamBallState
    from .context.domains.field import FieldDimensions
    from .navigation import NavigationSnapshot, Obstacle


@dataclass(frozen=True)
class MarkerScene:
    """Own the fields read by RViz. Never retain the Context, Player or Session."""

    player_id: int
    self_pose: Pose2D | None
    field: FieldDimensions | None
    ball: BallState
    team_ball: TeamBallState | None
    teammates: dict[int, TeammateState]
    obstacles: tuple[Obstacle, ...]
    navigation: NavigationSnapshot
    frame_id: str
    team_roles: dict
    search_points: tuple[Pose2D, ...]
    marks: tuple[tuple[float, float, str], ...]

    @classmethod
    def capture(cls, ctx: Context, navigation, frame_id, team_roles, search_points, marks):
        # NavigationSnapshot contains only frozen poses. Other sources may
        # update records in place on the next tick; only scalar fields are read.
        return cls(
            ctx.player_id, copy(ctx.self_pose), copy(ctx.field), copy(ctx.ball), copy(ctx.team_ball),
            {pid: copy(mate) for pid, mate in ctx.teammates.items()},
            tuple(map(copy, ctx.obstacles)), navigation, frame_id,
            dict(team_roles or {}), tuple(map(copy, search_points)), tuple(marks),
        )


def marker_worker(render, logger):
    # Studio installs vision separately. Defer the optional dependency
    # until a viewer connects; source runs use the local scheduler.
    try:
        from .perception.vision.vision.scheduling import LatestFrameScheduler
    except ModuleNotFoundError:
        from vision.scheduling import LatestFrameScheduler

    # Rate limiting already happens before taking a navigation snapshot.
    return LatestFrameScheduler(
        {"rviz": (0., render)},
        lambda name, exc: logger.warning(f"{name} marker publish failed: {exc}"),
    )
