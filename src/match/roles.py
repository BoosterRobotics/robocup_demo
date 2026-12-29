"""Team availability, keeper selection and basic attacker arbitration."""

from __future__ import annotations

import math
import time
from enum import IntEnum
from typing import TYPE_CHECKING

from ..formation import FivePlayerFormation
from ..framework.communication import TeammateState
from ..framework.context import Context
from ..framework.context.domains.referee.state import GameState
from ..param import (
    ATTACKER_KEEP_DIST_MARGIN_M,
    TEAMMATE_STALE_SEC,
)

if TYPE_CHECKING:
    from ..player import Player


class Role(IntEnum):
    ATTACKER = 0
    SUPPORT = 1
    GUARD = 3
    INACTIVE = 6


def compute_team_roles(
    ctx: Context,
    player: Player,
    previous_attacker_id: int | None,
    formation: FivePlayerFormation | None = None,
) -> dict[int, Role]:
    """Assign roles from the current observations and previous attacker. Return an empty mapping when
    unavailable.
    """
    game = ctx.game
    if (
        ctx.field is None
        or game is None
        or game.state != GameState.PLAYING
        or game.is_stopped()
        or game.is_timeout()
    ):
        return {}

    # Consider only upright, unpenalized players with a known position and current reports.
    positions, peers = collect_players(ctx, player)
    if not positions:
        return {}
    goalkeeper_id = select_keeper(ctx)

    roster = []
    if formation is not None and game.players_per_team == 5:
        now = ctx.now if ctx.get("studio.simulation") else time.time()
        unavailable = {
            pid
            for pid, mate in ctx.teammates.items()
            if pid != ctx.player_id
            and pid == mate.player_id
            and mate.team_id == ctx.team_id
            and now - mate.received_at <= TEAMMATE_STALE_SEC
            and not mate.available
        }
        if player.is_fallen:
            unavailable.add(ctx.player_id)
        roster = [
            pid
            for pid in range(1, 6)
            if pid != goalkeeper_id and pid not in unavailable and game.is_active_player(ctx.team_id, pid)
        ]
        ball = ball_position_for_team(ctx)
        if ctx.team_ball is not None and ctx.team_ball.is_known:
            ball = ctx.team_ball.field_x, ctx.team_ball.field_y
        formation.update(ctx.field, roster, positions, ball, ctx.now)

    # Prefer field players near the ball. Keep a switching margin for the incumbent.
    candidates = _get_attacker_candidates(ctx, positions, goalkeeper_id)
    if not candidates:
        return dict.fromkeys(positions, Role.GUARD)
    ball = ball_position_for_team(ctx)
    if roster and ball is None:
        attacker_id = previous_attacker_id if previous_attacker_id in roster else min(roster)
    else:
        attacker_id = _select_closest_attacker(candidates, ball, previous_attacker_id)

    # Resolve competing attacker claims when observations differ.
    attacker_id = _resolve_attacker_conflict(ctx, attacker_id, candidates, peers, goalkeeper_id)

    # Assign remaining players to goalkeeping or support.
    return assign_roles(positions, goalkeeper_id, attacker_id)


def assign_roles(
    positions: dict[int, tuple[float, float]], goalkeeper_id: int | None, attacker_id: int
) -> dict[int, Role]:
    """A keeper taking possession is the attacker for this frame."""
    team_roles = dict.fromkeys(positions, Role.SUPPORT)
    if goalkeeper_id is not None and goalkeeper_id in positions:
        team_roles[goalkeeper_id] = Role.GUARD
    if attacker_id in positions:
        team_roles[attacker_id] = Role.ATTACKER
    return team_roles


def _get_attacker_candidates(
    ctx: Context, positions: dict[int, tuple[float, float]], goalkeeper_id: int | None
) -> dict[int, tuple[float, float]]:
    """Field players may always contest the ball. The keeper joins near our penalty area."""
    ball_position = ball_position_for_team(ctx)
    ball_in_keeper_takeover_area = ball_position is not None and (
        ball_position[0] < -ctx.field.length / 2.0 + ctx.field.penaltyAreaLength + 0.25
        and abs(ball_position[1]) < ctx.field.penaltyAreaWidth / 2.0 + 0.25
    )
    candidates = {
        pid: position
        for pid, position in positions.items()
        if pid != goalkeeper_id or ball_in_keeper_takeover_area
    }
    # In 5v5 losing all field player reports must not draw the keeper out of our box.
    return candidates if ctx.game.players_per_team == 5 else candidates or positions


def _select_closest_attacker(
    candidates: dict[int, tuple[float, float]],
    ball_position: tuple[float, float] | None,
    previous_attacker_id: int | None,
) -> int:
    """Switch only for a clear distance advantage, breaking ties by jersey. For an unknown ball retain an
    eligible attacker or assign search to the lowest number.
    """
    distances = {
        pid: math.dist(position, ball_position) if ball_position is not None else 0.0
        for pid, position in candidates.items()
    }
    attacker_id = min(candidates, key=lambda pid: (distances[pid], pid))
    if (
        previous_attacker_id in candidates
        and distances[previous_attacker_id] <= distances[attacker_id] + ATTACKER_KEEP_DIST_MARGIN_M
    ):
        return previous_attacker_id
    return attacker_id


def _resolve_attacker_conflict(
    ctx: Context,
    attacker_id: int,
    candidates: dict[int, tuple[float, float]],
    peers: dict[int, TeammateState],
    goalkeeper_id: int | None,
) -> int:
    """Yield to an eligible keeper or a lower-numbered teammate claiming the attack."""
    if attacker_id != ctx.player_id or attacker_id == goalkeeper_id:
        return attacker_id
    claims = [
        pid
        for pid, mate in peers.items()
        if pid in candidates and mate.role == Role.ATTACKER and (pid == goalkeeper_id or pid < ctx.player_id)
    ]
    # Only include the keeper when a takeover is allowed.
    if claims:
        return min(claims, key=lambda pid: (pid != goalkeeper_id, pid))
    return attacker_id


def collect_players(
    ctx: Context, player: Player
) -> tuple[dict[int, tuple[float, float]], dict[int, TeammateState]]:
    """Collect eligible positions and reports. Require fresh communication and matching identity for peers."""
    now = ctx.now if ctx.get("studio.simulation") else time.time()
    peers = {
        pid: mate
        for pid, mate in ctx.teammates.items()
        if pid != ctx.player_id
        and pid == mate.player_id
        and mate.team_id == ctx.team_id
        and now - mate.received_at <= TEAMMATE_STALE_SEC
        and mate.available
        and (ctx.game.players_per_team <= 0 or 1 <= pid <= ctx.game.players_per_team)
        and ctx.game.is_active_player(ctx.team_id, pid)
    }
    positions = {pid: (m.pose_x, m.pose_y) for pid, m in peers.items()}
    if (
        ctx.self_pose is not None
        and not player.is_fallen
        and (ctx.game.players_per_team <= 0 or 1 <= ctx.player_id <= ctx.game.players_per_team)
        and ctx.game.is_active_player(ctx.team_id, ctx.player_id)
    ):
        positions[ctx.player_id] = (ctx.self_pose.x, ctx.self_pose.y)
    return positions, peers


def select_keeper(ctx: Context) -> int | None:
    if ctx.game.is_penalty_shootout():
        team = ctx.game.get_team_state(ctx.team_id)
        return team.goalkeeper if team else None
    if ctx.game.players_per_team == 3:
        return 3
    team = ctx.game.get_team_state(ctx.team_id)
    if ctx.game.players_per_team == 5:
        active = [pid for pid in range(1, 6) if ctx.game.is_active_player(ctx.team_id, pid)]
        keeper = ctx.get("studio.five_player_keeper")
        if keeper in active:
            return keeper
        if team and team.goalkeeper in active:
            return team.goalkeeper
        return next(iter(active), None)
    return team.goalkeeper if team is not None and team.goalkeeper > 0 else None


def ball_position_for_team(ctx: Context) -> tuple[float, float] | None:
    """Return the local field ball (x, y), falling back to the team estimate."""
    if ctx.ball is not None and ctx.ball.is_known:
        return ctx.ball.field_x, ctx.ball.field_y
    if ctx.team_ball is not None and ctx.team_ball.is_known:
        return ctx.team_ball.field_x, ctx.team_ball.field_y
    return None
