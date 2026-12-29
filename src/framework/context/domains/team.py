"""Combine the official roster and radio reports for READY positions and role allocation."""

from __future__ import annotations

import time

from ...communication import TeammateState
from .referee.state import GameControlState


def resolve_active_player_ids_for_team(
    player_id: int,
    team_id: int,
    game_state: GameControlState | None,
    teammates: dict[int, TeammateState] | None,
    teammate_stale_sec: float = 2.0,
    now: float | None = None,
) -> list[int]:
    """Exclude penalties first. Use online players once communication starts; until then use the roster."""
    now = time.time() if now is None else now
    peers = {
        pid for pid, mate in (teammates or {}).items()
        if pid != player_id and pid == mate.player_id and mate.team_id == team_id
        and now - mate.received_at <= teammate_stale_sec
    }
    team = game_state.get_team_state(team_id) if game_state else None
    if team is not None and game_state.players_per_team > 0:
        limit = min(game_state.players_per_team, len(team.players))
        candidates = {pid for pid in range(1, limit + 1)
                      if game_state.is_active_player(team_id, pid)}
        online = peers & candidates
        if online:
            return sorted(candidates & (online | {player_id}))
        return sorted(candidates)

    candidates = peers | {player_id}
    if game_state is not None:
        candidates = {pid for pid in candidates if game_state.is_active_player(team_id, pid)}
    return sorted(candidates)
