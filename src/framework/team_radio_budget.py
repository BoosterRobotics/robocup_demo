"""Schedule 5v5 team packets against the referee budget using the reference policy."""

import time

from .context.domains.referee.state import GamePhase, GameState, supports_game_controller_version
from .perception.brain.reference_perception.physics import ROLL_DECELERATION
from .perception.brain.strategy.radio_budget import (
    Radio,
    due,
    sent,
)
from .perception.brain.strategy.utils import team_play, team_radio


class RadioBudget:
    def __init__(self):
        self.state = Radio()
        self.clock = team_radio.RefereeClock()

    def due(self, ctx, packet, now, received, last_team):
        game = ctx.game
        team = game.get_team_state(ctx.team_id)
        reported = team.message_budget if supports_game_controller_version(game.version) and team else -1
        outgoing = team_radio.Snapshot()
        if (
            not team_radio.decode(packet, len(packet), outgoing)
            or outgoing.team != ctx.team_id
            or outgoing.player != ctx.player_id
        ):
            return False
        simulation = outgoing.clockKind == 1
        receiver = ctx.teammates.get(outgoing.intent.offerTo)
        if game.arrival_ns:
            for number, stamp in game.clock_samples:
                self.clock.observe(number, stamp)
            self.clock.observe(game.packet_number, game.arrival_ns)
        reply = receiver.tactics_packet if receiver else b""
        acknowledged = False
        if reply:
            decoded = team_radio.Snapshot()
            if (
                team_radio.decode(reply, len(reply), decoded)
                and decoded.team == outgoing.team
                and decoded.player == outgoing.intent.offerTo
                and decoded.alive
                and not decoded.waitingForKickoff
                and decoded.status.poseValid
                and team_play.upright(decoded.intent)
            ):
                if simulation:
                    arrived = receiver.received_monotonic_ns or round(receiver.received_at * 1e9)
                    sim_arrival = arrived / 1e9
                    lag = now - sim_arrival
                else:
                    arrived = receiver.received_monotonic_ns or round(
                        (now - max(0.0, time.time() - receiver.received_at)) * 1e9
                    )
                    sim_arrival = -1.0
                    lag = now - arrived * 1e-9
                timing = team_radio.reportTime(decoded, self.clock, arrived, sim_arrival)
                acknowledged = bool(
                    timing.trusted
                    and timing.age >= 0.0
                    and lag >= 0.0
                    and timing.age + lag < 1.3
                    and now - lag - timing.age >= self.state.retry.sent
                    and team_play.acknowledged(decoded.intent) == outgoing.intent.token
                    and (not team_play.inFlight(outgoing.intent) or team_play.possession(decoded.intent))
                )
        eligible = due(
            self.state,
            packet,
            len(packet),
            now,
            last_team,
            received,
            reported,
            game.state == GameState.PLAYING,
            game.first_half,
            game.secs_remaining,
            ctx.player_id,
            game.arrival_ns / 1e9 if simulation else game.arrival_ns * 1e-9,
            game.packet_number,
            list(GameState).index(game.state),
            list(GamePhase).index(game.game_phase),
            game.is_stopped(),
            not game.is_active_player(ctx.team_id, ctx.player_id),
            all(not team.score for team in game.teams),
            acknowledged,
            decoded=outgoing,
            deceleration=ctx.get("reference.roll_deceleration", ROLL_DECELERATION),
        )
        # Recheck the live restrictions even if a delayed GC packet was
        # rejected by RefereeBudget.accept. Never reuse old permission.
        return (
            eligible
            and reported >= 0
            and game.controller_synced
            and game.is_active_player(ctx.team_id, ctx.player_id)
            and not game.is_penalty_shootout()
            and not game.is_timeout()
            and game.state in (GameState.READY, GameState.SET, GameState.PLAYING)
            and not game.is_stopped()
        )

    def sent(self, now):
        sent(self.state, now)
