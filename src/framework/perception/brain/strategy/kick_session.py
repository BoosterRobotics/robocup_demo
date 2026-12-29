"""BHuman RLVisionKick startup and continuous PlayBall exit gates."""

import math

from ._runtime import copy_value
from .actions import keeper_covers_loose_ball, kickHeading
from .match_frame import Action_hold, Action_kick, Action_search, Action_walk
from .utils.play_ball import studio_duel
from .utils.play_ball.contact_step import STUDIO_OCCLUDED_SHOT_LIMIT, ContactStep_acknowledgementTime


def _studio_reacquiring_shot(session, frame, previous, decision):
    # Studio reports motion every 100 ms. Let the backend resend its start
    # with a fresh ball during one missed ACK, without first issuing a cancel.
    memory = session.kickApproach
    return (
        memory is not None and 0. <= frame.now - memory.lastExecution <= ContactStep_acknowledgementTime
        and previous.skill in ("shoot", "duel_shot") and previous.skill == decision.skill
        and not (previous.token or decision.token or frame.visualCancelPending or frame.poseJump
                 or frame.ballMisses or session.data.interceptRollingBall)
        and frame.known and frame.ballUsable and frame.detected and 0. <= frame.age <= .15
        and math.hypot(frame.rx, frame.ry) <= 1.2 and math.hypot(frame.vx, frame.vy) < .55
        and frame.self_id != frame.keeper
    )


def _exit_reason(session, frame, owner, normal):
    """Only external handoffs and an explicit block may stop continuous play."""
    d = session.data
    if not normal or frame.stopped or frame.ballOut or d.isOpponentKickingOff:
        return "referee"
    if not d.tmImAlive or not frame.motionReady or not frame.kickSpeedSupported:
        return "not_ready"
    if d.passDeparted or d.receiveActive or d.yieldingPassLane or d.openingPassHolding:
        return "pass_handoff"
    if owner != frame.self_id:
        return "role_changed"
    if (frame.self_id == frame.keeper and d.keeperGoalThreat) or keeper_covers_loose_ball(session, frame):
        return "keeper"
    if d.shotTargetValid and not d.passReady and not d.isKickingOff and d.plannedKickAction == "duel_block":
        return "duel_block"
    return ""


def apply(session, frame, decision, owner):
    if not frame.usesBHuman or frame.ballUsable is None:
        return decision
    d = session.data
    normal = (
        frame.state == 3
        and not frame.penalty
        and not frame.restart
        and not d.restartPlan
    )
    reason = _exit_reason(session, frame, owner, normal)
    control = session.duel_execution
    step = session.finalKickStep_
    if reason and step.command is not None:
        control.release(step, reason)
    forbidden = bool(reason)
    previous = getattr(session, "referenceKick_", None)
    active = previous is not None and bool(frame.kicking)
    continuous = active and getattr(session, "referenceKickContinuous_", False)
    session.kickObservationGate = ""
    if frame.odomKey is not None and (active or decision.action == Action_kick):
        # Transport freshness is a hard upper bound, not permission to
        # start approaching a prediction. Keep a short occlusion allowance
        # at the feet, but always cancel before the runner's loss watchdog.
        distance = math.hypot(frame.rx, frame.ry)
        near = distance <= .75 and math.hypot(frame.vx, frame.vy) < 1.5
        # A hidden ball is no evidence for re-aiming an executing shot
        # into a different sector. Match the maximum shot retention time.
        shot = active and previous.skill in ("shoot", "duel_shot")
        limit = (.85 if near and not shot else .50) if active else .23
        # PlayBall rechecked the original shot ray against this frame's blockers.
        if (shot and continuous and not forbidden and session.config.studioTactics
                and session.studioShotRetained and decision.action == Action_kick
                and decision.skill == previous.skill and not decision.token):
            limit = STUDIO_OCCLUDED_SHOT_LIMIT
        if not frame.known or not frame.ballUsable or not 0. <= frame.age <= limit:
            session.kickObservationGate = "lost" if active else "stale_start"
            session.referenceKick_ = None
            session.referenceKickContinuous_ = False
            if decision.action == Action_kick:
                # Do not substitute a blind chase or a turn during a restart.
                if normal and not forbidden and not d.isKickingOff:
                    decision.action, decision.skill = Action_search, "search"
                else:
                    decision.action, decision.skill = Action_hold, "hold"
                decision.token = 0
                decision.speed = decision.length = 0.
            return decision
    # Do not restart the timeout or overtake the previous cancel while its
    # idempotent request is being retried by the command publisher.
    if frame.visualCancelPending and (not active or (session.policy.first_touch_priority and normal)):
        decision.action, decision.skill = Action_hold, "hold"
        session.referenceKick_ = None
        return decision
    if continuous and forbidden and decision.action == Action_kick:
        decision.action, decision.skill = Action_hold, "hold"
    # A released step is not a missing planner tick. Never replay its
    # stale request over an explicit release, even if motion still ACKs it.
    if continuous and not forbidden and not control.exit_reason:
        if frame.ballUsable:
            session.referenceMissingSince_ = -1.0
        elif getattr(session, "referenceMissingSince_", -1.0) < 0.0:
            session.referenceMissingSince_ = frame.now
        if frame.ballUsable or frame.now - session.referenceMissingSince_ <= 0.65:
            if decision.action != Action_kick:
                held = copy_value(previous)
                held.owner, held.taker, held.receive = (
                    decision.owner,
                    decision.taker,
                    decision.receive,
                )
                decision = held
        else:
            decision.action, decision.skill = Action_search, "search"
    if decision.action == Action_kick:
        if (
            frame.stopped
            or frame.state != 3
            or not d.tmImAlive
            or d.passDeparted
            or (normal and forbidden)
        ):
            decision.action, decision.skill = Action_hold, "hold"
        elif (
            not frame.motionReady
            or not frame.kickSpeedSupported
            or (not frame.ballUsable and not active)
        ):
            decision.action = Action_walk if frame.known else Action_search
            decision.skill = "chase" if frame.known else "search"
        if decision.action == Action_kick and not active:
            session.referenceKickStart_ = frame.now
            session.referenceKickContinuous_ = normal
            session.referenceMissingSince_ = -1.0
            session.referenceKickAcknowledged_ = False
            session.referenceKickAlignment_ = float("inf")
            session.referenceKickProgress_ = frame.now
            session.referenceKickBall_ = (frame.bx, frame.by)
            session.referenceKickDirection_ = kickHeading(session, frame, decision)
            session.referenceKickRange_ = (frame.rx**2 + frame.ry**2) ** 0.5
            session.referenceKickRound_ = frame.now
            session.referenceKickExtra_ = 0
            session.referenceBadPose_ = session.referenceFarBall_ = 0
        if decision.action != Action_kick:
            session.referenceKick_ = None
            return decision
        if active and frame.visualAcknowledged:
            session.referenceKickAcknowledged_ = True
        if (
            active
            and frame.visualAcknowledged is False
            and (session.referenceKickAcknowledged_ or frame.now - session.referenceKickStart_ > 1.5)
            and not (session.config.studioTactics and continuous and not forbidden
                     and _studio_reacquiring_shot(session, frame, previous, decision))
        ):
            decision.action, decision.skill = Action_hold, "hold"
        if (
            active
            and not session.referenceKickContinuous_
            and not d.restartKick
            and not frame.ballUsable
            and frame.visualAcknowledged is not False
        ):
            decision.action, decision.skill = Action_hold, "hold"
        # The reference waits for the start ACK before evaluating progress.
        if (
            active
            and not session.referenceKickContinuous_
            and not d.restartKick
            and frame.visualAcknowledged is not False
        ):
            distance = math.hypot(frame.rx, frame.ry)
            angle = math.atan2(frame.ry, frame.rx)
            limit = (
                1.2 if frame.penalty else 3.5 if frame.self_id == frame.keeper else 6.0
            )
            session.referenceFarBall_ = (
                session.referenceFarBall_ + 1 if distance > limit else 0
            )
            bad_pose = distance > 0.10 and (frame.rx < -0.10 or abs(angle) > 1.75)
            session.referenceBadPose_ = session.referenceBadPose_ + 1 if bad_pose else 0
            heading = kickHeading(session, frame, decision)
            previous_ball = session.referenceKickBall_
            forward = (frame.bx - previous_ball[0]) * math.cos(
                session.referenceKickDirection_
            ) + (frame.by - previous_ball[1]) * math.sin(
                session.referenceKickDirection_
            )
            if session.referenceKickRange_ - distance >= 0.12 or forward >= 0.15:
                session.referenceKickRange_, session.referenceKickBall_ = distance, (
                    frame.bx,
                    frame.by,
                )
                session.referenceKickDirection_ = heading
                session.referenceKickProgress_ = frame.now
            alignment = max(
                abs(math.remainder(heading - frame.pose.theta - angle, 2.0 * math.pi)),
                abs(angle),
            )
            if distance <= 1.65 and alignment + 0.20 < getattr(
                session, "referenceKickAlignment_", math.inf
            ):
                session.referenceKickAlignment_ = alignment
                session.referenceKickProgress_ = frame.now
            elapsed = frame.now - session.referenceKickStart_
            exit_now = (
                elapsed >= 14.0
                or frame.now - session.referenceKickProgress_ >= 3.5
                or (distance >= 1.65 and session.referenceBadPose_ >= 3)
                or (
                    elapsed > (1.0 if frame.penalty else 1.5)
                    and session.referenceFarBall_ >= 4
                )
            )
            maximum = 5.0 if frame.penalty else 7.0
            if frame.now - session.referenceKickRound_ > maximum:
                if session.referenceKickExtra_ < 1 and frame.ballUsable:
                    session.referenceKickRound_, session.referenceKickExtra_ = (
                        frame.now,
                        1,
                    )
                else:
                    exit_now = True
            if exit_now:
                decision.action, decision.skill = Action_hold, "hold"
    if decision.action == Action_kick:
        # A continuous request may have replayed the last kick. Recheck
        # this frame before caching it, checking the pass lane or walking.
        if session.config.studioTactics:
            decision.justHit = not decision.token and studio_duel.just_hit(session, frame, decision.skill)
            if d.shotTargetValid and d.plannedKickAction == decision.skill:
                d.plannedKickJustHit = decision.justHit
        # Identify the actual observation behind an executing outlet. A
        # predicted update must never renew it or arm a different outlet.
        if frame.detected and not frame.poseJump and 0. <= frame.age <= .23:
            session.referenceKickSight_ = (frame.now - frame.age, frame.bx, frame.by)
        elif not active or frame.poseJump or decision.skill != previous.skill:
            session.referenceKickSight_ = None
        session.referenceKick_ = copy_value(decision)
    else:
        session.referenceKick_ = None
    return decision
