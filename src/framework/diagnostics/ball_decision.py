"""K1 decision and perception health logging."""

from ..perception.brain.strategy.utils.play_ball.team_colors import COLOR_NAMES
from ..vision_timing import vision_timings


def _jersey_names(colors):
    return "/".join(COLOR_NAMES[i] if 0 <= i < len(COLOR_NAMES) else "?" for i in colors)


class BallDecisionLog:
    """Log once per second and at referee transitions, including short Ball Free events."""

    def __init__(self, log):
        self.log = log
        self.next_report = 0.0
        self.previous_gc = None
        self.previous_control = None
        self.previous_release = ""
        self.previous_jerseys = None
        self.previous_lineup = None
        self.unheard_keeper_since = None
        self.warned_keeper = None
        self.ticks = self.odom_expired = self.usable = self.requested = 0
        self.outside = self.limited = 0

    def _lineup(self, ctx, session):
        """Report GC changes and missing radio evidence without electing a keeper."""
        game = ctx.game
        team = game.get_team_state(ctx.team_id)
        if not team or game.players_per_team != 5 or game.is_penalty_shootout():
            self.unheard_keeper_since = None
            return
        registered = tuple(n for n in range(1, 6) if game.is_active_player(ctx.team_id, n))
        configured = session.policy.fielded_players
        fielded = tuple(n for n in registered if not configured or n in configured)
        score = tuple((t.team_number, t.score) for t in game.teams)
        key = game.first_half, team.goalkeeper, registered, fielded, score
        if key != self.previous_lineup:
            self.previous_lineup = key
            self.log.info(
                "[lineup] stamp=%.3f packet=%d team=%d gc_keeper=%d gc_active=%s fielded=%s score_by_team=%s",
                ctx.now,
                game.packet_number,
                ctx.team_id,
                team.goalkeeper,
                registered,
                fielded,
                score,
            )
        keeper = team.goalkeeper
        if (
            keeper not in fielded
            or keeper == ctx.player_id
            or game.state.name not in ("READY", "SET", "PLAYING")
            or session.data.tmStatus[keeper - 1].last_packet is not None
        ):
            self.unheard_keeper_since = None
            return
        if self.unheard_keeper_since is None:
            self.unheard_keeper_since = ctx.now
        if (
            ctx.now - self.unheard_keeper_since >= 8.0
            and self.warned_keeper != keeper
            and any(session.data.tmStatus[n - 1].last_packet for n in fielded if n != ctx.player_id)
        ):
            self.warned_keeper = keeper
            self.log.warning(
                "[lineup] No radio from registered keeper #%d. Check GameController "
                "goalkeeper, substitutes and team link. No automatic reassignment.",
                keeper,
            )

    def record(self, ctx, store, player):
        strategy = store.five_player
        release = strategy.session.opponentRelease.reason if strategy else ""
        if release != self.previous_release:
            self.log.info(
                "[opponent_restart] stamp=%.3f release=%s gc=%s packet=%s",
                ctx.now,
                release or "cleared",
                ctx.game.set_play.name if ctx.game else "-",
                ctx.game.packet_number if ctx.game else "-",
            )
            self.previous_release = release
        status = ctx.get("reference.status") or {}
        control = (status.get("owner"), status.get("robot_mode"), status.get("ready"), status.get("fault"))
        if control != self.previous_control:
            lost = self.previous_control and self.previous_control[0] == "strategy" and control[0] == "manual"
            report = self.log.warning if lost else self.log.info
            report(
                "[motion_control] stamp=%.3f owner=%s mode=%s ready=%s fault=%s stop=%s "
                "heartbeat_seq=%s heartbeat_ms=%s send_ms=%s transport_ms=%s queue_ms=%s%s",
                ctx.now,
                *control,
                status.get("stop_reason"),
                status.get("heartbeat_seq"),
                status.get("heartbeat_age_ms"),
                status.get("heartbeat_send_interval_ms"),
                status.get("heartbeat_transport_ms"),
                status.get("heartbeat_queue_ms"),
                " Returned to manual control. Verify safety before authorizing control again."
                if lost
                else "",
            )
            self.previous_control = control
        ball = ctx.ball
        tracking = ctx.get("reference.ball_tracking")
        self.ticks += 1
        self.odom_expired += tracking == "odometry_age"
        self.usable += bool(ball.reference_usable)
        self.requested += player.visual_kick_active
        self.outside += tracking == "estimate_outside_field"
        self.limited += bool(ball.reference_usable and ball.reference_approach_scale < 1.0)
        game = ctx.game
        gc = (game.state, game.set_play, game.kicking_team, game.is_stopped()) if game else None
        if ctx.now < self.next_report and gc == self.previous_gc:
            return
        self.previous_gc = gc
        self.next_report = ctx.now + 1.0
        if strategy and game:
            self._lineup(ctx, strategy.session)
        jerseys = getattr(ctx.get("reference.visual_tracker"), "teams", None)
        if jerseys and all(jerseys) and jerseys != self.previous_jerseys:
            self.previous_jerseys = jerseys
            own, other = jerseys
            self.log.info(
                "[jerseys] field/keeper: own=%s opponent=%s", _jersey_names(own), _jersey_names(other)
            )
            if set(own).intersection(other):
                self.log.warning(
                    "[jerseys] Shared colors are treated as unknown. Check both teams' "
                    "field and goalkeeper colors in GameController."
                )
        health = ctx.get("perception.health")
        if health is not None:
            estimate = ctx.get("localization.estimate")
            last = estimate.last_match if estimate else None
            self.log.info(
                "[input_health] perception=%s hold=%s pose=%s gc=%s ambiguous=%s match_age_s=%.3f",
                health.reason,
                health.hold,
                ctx.get("localization.quality"),
                ctx.get("referee.link"),
                estimate.ambiguous if estimate else None,
                ctx.now - last if last is not None else -1.0,
            )
        session = strategy.session if strategy and game else None
        restart = session.restart_ if session and session.data.restartPlan else None
        frames = ctx.get("reference.frames", ())
        odom = ctx.get("reference.odometry", ())
        objects = frames[-1]["objects"] if frames else ()
        scores = [o["confidence"] for o in objects if o["label"] == "Ball"]
        if frames:
            self.log.info(
                "[vision_timing] capture=%.6f %s",
                frames[-1]["stamp"],
                " ".join(f"{k}={v:.3f}" for k, v in vision_timings(ctx).items()),
            )
        self.log.info(
            "[ball_decision] stamp=%.3f player=%d gc=%s stopped=%s restart=%s kicking_team=%s "
            "penalized=%s localized=%s frame_ms=%.1f balls=%d best_conf=%.1f odom_ms=%.1f "
            "tracking=%s known=%s detected=%s usable=%s xy=(%.3f,%.3f) age_ms=%.1f "
            "role=%s attacker=%s action=%s kick_requested=%s ack=%s executing=%s "
            "ticks=%d odom_expired_ticks=%d usable_ticks=%d kick_ticks=%d "
            "packet=%s secondary=%s skill=%s searcher=%s taker=%s placed=%s "
            "field_ball=(%.2f,%.2f) speed=%.2f velocity=(%.2f,%.2f) "
            "approach_scale=%.3f outside_estimate_ticks=%d limited_approach_ticks=%d",
            ctx.now,
            ctx.player_id,
            game.state.name if game else "offline",
            game.is_stopped() if game else None,
            game.set_play.name if game else None,
            game.kicking_team if game else None,
            ctx.match.penalized,
            ctx.match.localization_valid,
            (ctx.now - frames[-1]["stamp"]) * 1000 if frames else -1,
            len(scores),
            max(scores, default=0.0),
            (ctx.now - odom[-1]["stamp_ns"] / 1e9) * 1000 if odom else -1,
            tracking,
            ball.is_known,
            ball.is_currently_detected,
            ball.reference_usable,
            ball.rel_x,
            ball.rel_y,
            ball.age * 1000 if ball.is_known else -1,
            store.role.name,
            store.attacker_id,
            player.action,
            player.visual_kick_active,
            player.visual_kick_acknowledged,
            player.visual_kick_executing,
            self.ticks,
            self.odom_expired,
            self.usable,
            self.requested,
            game.packet_number if game else None,
            game.secondary_time if game else None,
            strategy.last_skill if strategy else "-",
            session.data.searchPlayer if session else None,
            restart.owner if restart else None,
            restart.anchorKnown if restart else None,
            ball.field_x,
            ball.field_y,
            (ball.vel_x**2 + ball.vel_y**2) ** 0.5,
            ball.vel_x,
            ball.vel_y,
            ball.reference_approach_scale,
            self.outside,
            self.limited,
        )
        self.ticks = self.odom_expired = self.usable = self.requested = 0
        self.outside = self.limited = 0
