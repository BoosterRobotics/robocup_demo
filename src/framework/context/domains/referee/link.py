"""Local GameController stream continuity. Use receipt time, not ROS callback time."""

from dataclasses import replace

from .state import GameState

STALE_NS = 4_000_000_000  # external_game_timeout in the K1 runner
RESYNC_NS = 1_500_000_000


def controller_status(game, now_ns):
    age = now_ns - game.arrival_ns
    if not 0 <= age < STALE_NS or (game.is_penalty_shootout() and age > 3_000_000_000):
        return "offline"
    if not game.controller_synced:
        return "resync"
    return "late" if age >= 2_000_000_000 else "online"


class ControllerStream:
    """Accept 8-bit wrap. A delayed release cannot undo a newer STOP."""

    def __init__(self):
        self.last = None
        self.resync = None

    def _uncertain(self, game, team, player):
        # Bursts can carry the same kernel timestamp. A restrictive packet
        # may revoke permission, but never renew freshness or release a STOP.
        if (game.is_stopped() or game.is_timeout() or game.state == GameState.FINISHED
                or game.is_under_penalty(team, player) or game.is_substitute(team, player)):
            self.last = replace(self.last, stopped=True)
            return self.last
        return None

    def accept(self, game, team, player):
        old = self.last
        if old is not None:
            elapsed = game.arrival_ns - old.arrival_ns
            advance = (game.packet_number - old.packet_number) & 255
            if elapsed <= 0:
                if self.resync is None and old.controller_source == game.controller_source:
                    return self._uncertain(game, team, player)
                return None
            if elapsed >= STALE_NS or self.resync is not None:
                candidate = self.resync
                if candidate is not None and game.arrival_ns <= candidate.arrival_ns:
                    return None
                if (candidate is None or game.arrival_ns - candidate.arrival_ns > RESYNC_NS
                        or candidate.controller_source != game.controller_source
                        or not 0 < ((game.packet_number - candidate.packet_number) & 255) < 128):
                    self.resync = game
                    return replace(game, controller_synced=False, stopped=True)
                self.resync = None
            elif old.controller_source and old.controller_source != game.controller_source:
                return None
            elif not 0 < advance < 128:
                return self._uncertain(game, team, player)
            else:
                # Two broadcasts can reach ROS between strategy ticks.
                # Preserve their actual receipt times, not just the last
                # packet number. A resynchronized stream starts empty.
                history = old.clock_samples[-3:] + ((old.packet_number, old.arrival_ns),)
                game = replace(game, clock_samples=tuple(
                    (n, t) for n, t in history if 0 < game.arrival_ns - t <= 2_000_000_000
                ))
        self.last = game
        return game
