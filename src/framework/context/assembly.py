"""Assemble non-topic state and observers independently of ROS inputs."""

from __future__ import annotations

from .domains.ball.fusion import TeamBallObserver
from .domains.ball.memory import BallMemoryObserver
from .domains.ball.tracker import BallContextObserver, BallTracker
from .domains.match import MatchObserver
from .domains.obstacles.tracker import ObstacleContextObserver
from .domains.referee.observer import RefereeObserver
from .registration import ContextRegistry, Provider


def register_default_contexts(context, *, options=None, logger=None) -> ContextRegistry:
    """Register derived state in dependency order. ROS bindings register their inputs separately."""
    registry = ContextRegistry(context, options=options, logger=logger)
    if registry.options.get("robot_type") == "sim":
        # In the Studio 5v5 lineup the fifth jersey starts at the goal-side end.
        registry.state("studio.five_player_keeper", 5)
        registry.state("studio.simulation", True)
    registry.state("teammates", {})
    native = (
        registry.options.get("motion_backend") == "bhuman" and registry.options.get("robot_type") == "real"
    )
    providers = [
        Provider(RefereeObserver(native=native), 10, "game"),
        Provider(MatchObserver(), 15, "match", ("game",)),
    ]
    reference = registry.options.get("motion_backend") == "bhuman"
    if reference:
        from .domains.reference import ReferenceContextObserver

        vision = ReferenceContextObserver(
            simulation=registry.options.get("robot_type") == "sim",
            roll_deceleration=registry.options.get("roll_deceleration"),
        )
    else:
        vision = BallContextObserver(BallTracker(logger=logger))
    providers.append(Provider(vision, 20, "observed_ball", ("match",)))
    if native:
        from .domains.health import HealthObserver

        providers.append(Provider(HealthObserver(), 30, "gated_ball", ("observed_ball",)))
    ball = "gated_ball" if native else "observed_ball"
    providers.extend(
        (
            Provider(TeamBallObserver(), 40, "team_ball", (ball, "teammates")),
            Provider(BallMemoryObserver(), 45, "ball_memory", (ball, "team_ball")),
        )
    )
    if not reference:
        providers.append(Provider(ObstacleContextObserver(), 60, "obstacles", ("match",)))
    registry.install(providers, inputs=("teammates",))
    return registry
