"""Compute rule-based ball positions for detection checks and search. Store the actual last SET sighting
separately in set_phase_ball_pose.
"""

from __future__ import annotations

from ..field import FieldDimensions
from .state import GameControlState, GameState, SetPlay


def expected_ball_positions(
    field: FieldDimensions,
    game: GameControlState,
    team_id: int | None,
) -> list[tuple[float, float]]:
    """Return the center for READY/SET kickoffs, both possible placements for corners or goal kicks, or an
    empty list when unconstrained.
    """
    if not (game.is_game_state(GameState.READY) or game.is_game_state(GameState.SET)):
        return []

    half_length = field.length / 2.0
    half_width = field.width / 2.0
    goal_area_x = max(0.0, field.goalAreaLength)
    goal_area_y = max(0.0, field.goalAreaWidth / 2.0)

    if game.is_penalty_shootout() or game.set_play == SetPlay.PENALTY_KICK:
        if not game.has_kicking_team() or team_id is None:
            return []
        mark = half_length - field.penaltyDist
        return [(mark if game.kicking_team == team_id else -mark, 0.)]
    if game.set_play == SetPlay.NONE:
        return [(0.0, 0.0)]
    if game.set_play == SetPlay.CORNER_KICK:
        x = half_length if game.kicking_team == team_id else -half_length
        return [(x, half_width), (x, -half_width)]
    if game.set_play == SetPlay.GOAL_KICK:
        x = (-half_length + goal_area_x if game.kicking_team == team_id
             else half_length - goal_area_x)
        y = max(0.2, goal_area_y)
        return [(x, y), (x, -y)]
    return []
