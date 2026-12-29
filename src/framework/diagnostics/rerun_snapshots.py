"""Build serializable snapshots without running the Rerun transport or worker."""

import math

from ..vision_timing import vision_timings


def _states(ctx, store, player, status):
    game = ctx.game
    states = {
        "referee": dict(
            state=game.state.name if game else "offline",
            official=getattr(ctx.get("referee.game_controller"), "state", game.state).name if game else "-",
            link=ctx.get("referee.link"),
            pose_quality=ctx.get("localization.quality"),
            health=getattr(ctx.get("perception.health"), "reason", None),
            whistle=ctx.get("referee.whistle") or "-",
            restart=game.set_play.name if game else "-",
            team=game.kicking_team if game else None,
            jerseys=getattr(ctx.get("reference.visual_tracker"), "teams", None),
            # IDs keep score changes and corrections unambiguous across halves.
            teams=[(t.team_number, t.score, t.goalkeeper) for t in getattr(game, "teams", ())],
            stopped=game.is_stopped() if game else None,
            penalized=ctx.match.penalized,
            localized=ctx.match.localization_valid,
            generation=ctx.match.localization_generation,
        ),
        "decision": dict(
            role=store.role.name,
            attacker=store.attacker_id,
            action=player.action,
            skill=store.five_player.last_skill if store.five_player else "-",
            kick_requested=player.visual_kick_active,
        ),
        "motion": {
            k: status.get(k)
            for k in (
                "owner",
                "state",
                "ready",
                "policy",
                "visual_active",
                "kick_decision",
                "kick_detour",
                "requested_arm_mask",
                "active_arm_mask",
                "arm_contact",
                "keeper_arm_mask",
                "avoidance_braking",
                "recovery_phase",
                "recovery_attempts",
                "sensor_hold",
                "sensor_gap_count",
                "pass_token",
                "control_loop_gap_count",
                "fault",
                "error",
                "recovery_error",
                "stop_reason",
            )
        },
    }
    estimate = ctx.get("localization.estimate")
    if estimate:
        states["referee"]["pose_ambiguous"] = estimate.ambiguous
        states["referee"]["pose_match_expired"] = (
            estimate.last_match is not None and estimate.stamp - estimate.last_match > 5.0
        )
    if "stamp_ns" in status:
        states["motion"]["stale"] = not -0.1 <= ctx.now - status["stamp_ns"] / 1e9 <= 0.5
    session = getattr(store.five_player, "session", None)
    if session is not None:
        # Same-skill changes do not trigger a debug snapshot. Send a small
        # independent state so rapid turns, power changes and side flips are
        # visible without serializing the world on every control tick.
        d = getattr(store.five_player, "last_decision", None)
        states["aim"] = {}
        if (
            player.visual_kick_active
            and d
            and d.kickHeading is not None
            and store.five_player.last_frame.now == ctx.now
        ):
            states["aim"] = dict(
                field_deg=5 * round(math.degrees(d.kickHeading) / 5),
                request_mps=round(d.speed, 1),
                strong=bool(d.strong),
                side=d.avoidanceSide,
                token=d.token,
            )
            if session.config.studioTactics:
                states["aim"]["just_hit"] = bool(d.justHit)
        states["decision"]["duel"] = getattr(session, "duelActive_", False)
        states["decision"]["contact"] = session.finalKickStep_.active()
        if game and game.is_penalty_shootout():
            team = game.get_team_state(game.kicking_team)
            states["shootout"] = dict(
                team=game.kicking_team,
                round=team.penalty_shot if team else None,
                taker=session.data.penaltyTaker,
                keeper=session.data.activeGoaliePlayerId,
                phase=session.shootout.phase,
                aim_y=session.shootout.aim,
            )
        intent, coordination = session.outgoing.intent, session.outgoing.status
        states["pass"] = dict(
            offer_to=intent.offerTo,
            token=intent.token,
            ready=intent.readyToken,
            available=session.outgoing.alive,
            delivery_reject=getattr(session, "delivery_reject", ""),
            kick_gate=getattr(session, "kickObservationGate", ""),
            ball_out=getattr(getattr(session, "world", None), "outside_since", None) is not None,
            target_x=intent.targetX / 8.0 if intent.offerTo else None,
            target_y=intent.targetY / 8.0 if intent.offerTo else None,
            sender=session.incomingPass_.sender,
            incoming=session.incomingPass_.token,
            confirmed=session.incomingPass_.confirmedFlight,
            intercept=session.data.receiveInterceptTime > 0.0,
            armed=coordination.passArmed,
            final_step=coordination.passFinalStep,
            taker=coordination.taker,
            outlet=coordination.outlet,
            release=session.restartRelease.reason or "-",
            opponent_release=session.opponentRelease.reason or "-",
            yielding=session.restartTouch_.waiting,
            flight=session.data.receiveFlight,
            captured=session.data.receiveClaim,
        )
        if transfer := getattr(session, "transfer", None):
            states["pass"].update(
                phase=transfer.phase.value,
                phase_reason=transfer.reason,
                ended=session.pass_end_reason,
                owner_reason=session.owner_reason,
                ball_conflict=session.ball_conflict,
                ownership_phase=session.ownership_phase,
                origin_epoch=session.origin_epoch,
                clocks=" ".join(
                    f"{i}:{mate.clock_status}"
                    for i, mate in enumerate(session.data.tmStatus, 1)
                    if mate.modernRadio
                ),
            )
        plan = getattr(session, "restart_", None)
        if plan and plan.kind:
            states["pass"].update(
                placement=plan.anchorKnown,
                restart_gate="departed" if plan.departed else plan.restartGate,
                committed=bool(plan.readySince),
                departed=plan.departed,
                launched=plan.passLaunched,
            )
    return states


def _metrics(ctx, status, peak_ms, dropped):
    b = ctx.ball
    values = {
        "timing/tick_peak_ms": peak_ms,
        "timing/dropped_packets": dropped,
        "ball/known": int(b.is_known),
        "ball/detected": int(b.is_currently_detected),
        "ball/usable": int(bool(b.reference_usable)),
        "ball/misses": ctx.get("reference.ball_misses", 0),
    }
    if ctx.game:
        team_state = ctx.game.get_team_state(ctx.team_id)
        if team_state:
            values["radio/gc_budget"] = team_state.message_budget
            values["radio/seconds_remaining"] = ctx.game.secs_remaining
    if b.is_known:
        values.update(
            {
                "ball/distance_m": math.hypot(b.rel_x, b.rel_y),
                "ball/speed_mps": math.hypot(b.vel_x, b.vel_y),
                "ball/confidence": b.confidence,
                "ball/variance_m2": b.position_variance,
                "ball/approach_scale": b.reference_approach_scale,
                "timing/ball_age_ms": b.age * 1000,
            }
        )
    team = ctx.get("team_ball")
    if team is not None:
        values["team_ball/observations"] = team.sample_count
        values["team_ball/consensus"] = team.cluster_size
        values["team_ball/disagreement"] = int(team.disagreement)
        if team.is_known:
            values["team_ball/age_ms"] = team.age * 1000.0
            values["team_ball/variance_m2"] = team.position_variance
    values.update(("timing/" + k, v) for k, v in vision_timings(ctx).items())
    odom = ctx.get("reference.odometry")
    if odom:
        values["timing/odom_ms"] = (ctx.now - odom[-1]["stamp_ns"] / 1e9) * 1000
        if odom[-1].get("head_angles"):
            values["head/yaw"], values["head/pitch"] = odom[-1]["head_angles"]
    if "stamp_ns" in status:
        values["timing/status_ms"] = ctx.now * 1000 - status["stamp_ns"] / 1e6
    for key in (
        "heartbeat_age_ms",
        "heartbeat_send_interval_ms",
        "heartbeat_transport_ms",
        "heartbeat_queue_ms",
        "sensor_age_ms",
        "loop_interval_ms",
        "inference_ms",
    ):
        if key in status:
            values["timing/" + key] = status[key]
    for key in ("max_motor_temperature", "hottest_joint", "control_loop_gap_count"):
        if key in status:
            values["hardware/" + key] = status[key]
    for key in ("arm_progress", "arm_error_rad"):
        for side, value in zip(("left", "right"), status.get(key, ())):
            values[f"motion/{key}_{side}"] = value
    for key in ("command_velocity", "internal_velocity"):
        for axis, v in zip(("forward", "left", "yaw"), status.get(key, ())):
            values[f"motion/{key}_{axis}"] = v
    return {k: v for k, v in values.items() if isinstance(v, (int, float)) and math.isfinite(v)}


def _debug(ctx, status, strategy=None):
    b = ctx.ball
    pose = ctx.self_pose
    plan = {}
    d = getattr(strategy, "last_decision", None)
    if d is not None and strategy.last_frame.now == ctx.now:
        plan["delivery_reject"] = getattr(strategy.session, "delivery_reject", "")
        if election := getattr(strategy.session, "last_election", None):
            raw, selected, contest, bids = election
            plan.update(
                owner_bid=raw,
                owner_selected=selected,
                contest=contest,
                bids_s=[(b.first, round(b.second, 3)) for b in bids],
                expected_misses=strategy.session.ballVisibility_.missed,
                opening_rebound=strategy.session.incomingPass_.openingPlayAt >= 0.0,
            )
        plan["detour"] = d.avoidanceSide
        plan["duel_path"] = d.duelPath
        plan["retained_exit"] = strategy.session.duel_execution.held
        plan["finishing_shot"] = strategy.session.duel_execution.finishing_shot
        plan["contact_control"] = strategy.session.duel_execution.controlling
        plan["contact_state"] = strategy.session.finalKickStep_.phase
        plan["contact_exit"] = strategy.session.duel_execution.exit_reason
        plan["touch_eta_s"] = strategy.session.duel_execution.touch_eta
        plan["rival_eta_s"] = strategy.session.duel_execution.rival_eta
        memory = getattr(strategy.session, "kickApproach", None)
        if d.avoidanceSide and memory and memory.stamp == ctx.now and memory.reason:
            plan.update(
                blocker_id=memory.blocker,
                blocked_path=memory.reason,
                blocker_radii_m=memory.radii,
                close_setup=memory.close,
            )
        if transfer := getattr(strategy.session, "transfer", None):
            plan.update(
                pass_phase=transfer.phase.value,
                pass_reason=transfer.reason,
                owner_changes=strategy.session.owner_changes,
                owner_reason=strategy.session.owner_reason,
                ownership_phase=strategy.session.ownership_phase,
                aborted_kicks=strategy.session.aborted_kicks,
            )
        if getattr(d, "approach", None):
            plan["approach_constraint"] = vars(d.approach)
        restart = strategy.session.restart_
        if restart.anchorKnown:
            plan["anchor"] = [restart.anchor.x, restart.anchor.y]
            plan.update(
                restart_gate="departed" if restart.departed else restart.restartGate,
                restart_owner=restart.owner,
                restart_target=[restart.target.x, restart.target.y],
                restart_near_s=max(0.0, restart.nearSeen - restart.nearSince),
                restart_staged_s=max(0.0, ctx.now - restart.stagedAt) if restart.stagedAt else 0.0,
            )
        plan["fallen"] = [
            (round(o.x, 2), round(o.y, 2), round(o.age, 2))
            for o in ctx.get("reference.tracks", ())
            if o.fallen
        ]
        if d.kickHeading is not None and pose:
            plan.update(
                aim_xy=[d.target.x, d.target.y],
                aim_field_rad=d.kickHeading,
                aim_body_rad=math.remainder(d.kickHeading - pose.theta, math.tau),
                ball_body_rad=math.atan2(b.rel_y, b.rel_x) if b.is_known else None,
                request_mps=d.speed,
                request_token=d.token,
            )
        elif d.skill == "receive" and pose:
            incoming = strategy.session.incomingPass_
            dx, dy = incoming.target.x - incoming.origin.x, incoming.target.y - incoming.origin.y
            length = math.hypot(dx, dy)
            if length > 0.1:
                plan["receiver_cross_m"] = (
                    dx * (pose.y - incoming.target.y) - dy * (pose.x - incoming.target.x)
                ) / length
                if b.is_known:
                    plan["ball_cross_m"] = (
                        dx * (b.field_y - incoming.target.y) - dy * (b.field_x - incoming.target.x)
                    ) / length
    frames = ctx.get("reference.frames")
    capture = ctx.get("reference.capture_stamp")
    processed = next((f for f in reversed(frames or ()) if f["stamp"] == capture), None)
    best = (
        max(
            (o for o in processed["objects"] if o["label"] == "Ball"),
            key=lambda o: o["confidence"],
            default=None,
        )
        if processed
        else None
    )
    estimate = ctx.get("localization.estimate")
    return dict(
        health=getattr(ctx.get("perception.health"), "reason", None),
        referee_link=ctx.get("referee.link"),
        pose_quality=ctx.get("localization.quality"),
        pose_age=ctx.now - estimate.stamp if estimate else None,
        pose_covariance=estimate.covariance if estimate else None,
        pose_ambiguous=getattr(estimate, "ambiguous", None),
        pose_match_age=(
            ctx.now - estimate.last_match if estimate and estimate.last_match is not None else None
        ),
        seen_age=b.age if b.is_known else None,
        variance=b.position_variance if b.is_known else None,
        tracking=ctx.get("reference.ball_tracking"),
        capture=capture,
        raw_frame_available=processed is not None,
        contact_look=ctx.get("reference.contact_look"),
        body_tracks=[
            (
                t.track_id,
                t.stamp,
                t.last_box,
                t.source,
                t.team_score,
                t.color,
                t.last_fallen if t.last_fallen >= 0 else None,
            )
            for t in getattr(ctx.get("reference.visual_tracker"), "tracks", ())
            if not t.post and ctx.now - t.stamp <= 0.65
        ],
        body_colors=[
            o.get("color", "")
            for o in (processed["objects"] if processed else ())
            if o.get("label") in ("Robot", "FallenRobot", "Opponent")
        ][:22],
        body_boxes=[
            (o.get("label"), o.get("bbox"), o.get("position"), o.get("confidence"), o.get("radius"))
            for o in (processed["objects"] if processed else ())
            if o.get("label") in ("Robot", "FallenRobot", "Opponent")
        ][:22],
        pose=[pose.x, pose.y, pose.theta] if pose else None,
        best_raw_xy=best["position"] if best else None,
        best_conf=best["confidence"] if best else None,
        relative=[b.rel_x, b.rel_y] if b.is_known else None,
        field=[b.field_x, b.field_y] if b.is_known else None,
        velocity=[b.vel_x, b.vel_y] if b.is_known else None,
        approach=status.get("approach_ball") if status.get("approach_valid") else None,
        target=status.get("approach_target") if status.get("approach_valid") else None,
        kick_mps=status.get("kick_target_mps"),
        kick_decision=status.get("kick_decision"),
        executed_request_ns=status.get("executed_request_ns"),
        executed_plan_ns=status.get("executed_plan_ns"),
        kick_step=status.get("kick_step"),
        executed_speed_mps=status.get("executed_speed_mps"),
        executed_direction_rad=status.get("executed_direction_rad"),
        executed_strong=status.get("executed_strong"),
        executed_start_ns=status.get("executed_start_ns"),
        motion_stamp_ns=status.get("stamp_ns"),
        packet=ctx.game.packet_number if ctx.game else None,
        **plan,
    )


def _world(row):
    """Compact tactical state; never serialize the whole history on a tick."""

    def ball(b):
        if b is None:
            return None
        return dict(
            xy=[b.x, b.y], velocity=[b.vx, b.vy], age_s=round(row.stamp - b.seen, 3), sources=b.sources
        )

    def player(p):
        return [
            p.number,
            p.visual_id,
            round(p.x, 3),
            round(p.y, 3),
            round(p.vx, 2),
            round(p.vy, 2),
            round(row.stamp - p.stamp, 3),
            p.trusted,
        ]

    return dict(
        local=ball(row.local_ball),
        team=ball(row.team_ball),
        teammates=[player(p) for p in row.teammates],
        opponents=[player(p) for p in row.opponents],
        unknown=len(row.unknown),
        closing=row.closing,
    )


def _jerseys(ctx):
    from ..perception.brain.strategy.utils.play_ball import team_colors

    tracker = ctx.get("reference.visual_tracker")
    if not tracker or not tracker.teams:
        return []
    own, other = tracker.teams
    rows = []
    for track in ctx.get("reference.tracks", ()) or ():
        if track.post or not 0.0 <= track.age <= 0.65:
            continue
        side = team_colors.shirt(track.color, own, other)
        colors = own if side == team_colors.Shirt_own else other
        keeper = team_colors.keeper_shirt(track.color, colors) if side else None
        rows.append([track.x, track.y, track.track_id, side, keeper, track.color])
    return rows


def _scene(ctx, navigation, roles, search, marks):
    def pose(p):
        return [p.x, p.y, p.theta] if p is not None else None

    f, b, team = ctx.field, ctx.ball, ctx.team_ball
    return dict(
        field=[
            f.length,
            f.width,
            f.circleRadius,
            f.penaltyDist,
            f.goalAreaLength,
            f.goalAreaWidth,
            f.penaltyAreaLength,
            f.penaltyAreaWidth,
        ]
        if f
        else None,
        robot=pose(ctx.self_pose),
        player=ctx.player_id,
        jerseys=_jerseys(ctx),
        ball=[b.field_x, b.field_y, b.end_field_x, b.end_field_y, b.vel_x, b.vel_y, b.is_currently_detected]
        if b.is_known
        else None,
        team_ball=[team.field_x, team.field_y] if team and team.is_known else None,
        roles={pid: role.name for pid, role in roles.items()},
        mates=[
            [pid, m.pose_x, m.pose_y, m.available, m.ball_field_x, m.ball_field_y, m.ball_valid]
            for pid, m in ctx.teammates.items()
        ],
        target=pose(navigation.target),
        waypoint=pose(navigation.waypoint),
        path=[[p.x, p.y] for p in navigation.path[:100]],
        search=[[p.x, p.y] for p in search[:100]],
        obstacles=[[o.x, o.y, o.clearance] for o in ctx.obstacles[:100]],
        marks=marks[:100],
    )
