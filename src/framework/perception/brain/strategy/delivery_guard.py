"""Recheck a negotiated pass against the current scene until launch."""

import math

from . import strategy
from .actions import kickHeading
from .match_frame import Action_kick
from .opening import kickoff_margin
from .restarts import staging
from .utils import set_play, team_play, visual_avoidance
from .utils.play_ball import passing, types


def crosses_path(ball, target, speed, decay, center, vx, vy, radius):
    """Sweep a rolling ball against a moving disk over the reliable horizon."""
    dx, dy = target.x - ball.x, target.y - ball.y
    length = math.hypot(dx, dy)
    if length < .01 or speed <= 0.:
        return False
    dx, dy = dx / length, dy / length
    # Piecewise chords over 150 ms; max deviation at 0.95 m/s² is < 3 mm.
    x, y = center.x - ball.x, center.y - ball.y
    for i in range(1, 7):
        t = min(.15 * i, speed / decay)
        distance = min(length, t * (speed - .5 * decay * t))
        nx, ny = center.x + vx*t - ball.x - dx*distance, center.y + vy*t - ball.y - dy*distance
        sx, sy = nx - x, ny - y
        k = min(1., max(0., -(x*sx + y*sy) / max(1e-9, sx*sx + sy*sy)))
        if (x + k*sx)**2 + (y + k*sy)**2 < (radius + .003)**2:
            return True
        if distance >= length or t >= speed / decay:
            break
        x, y = nx, ny
    return False


def _check(session, frame, decision, tracks, receiver, opening, restart, *, direct=False):
    mate = session.world.receiver(receiver) if receiver else None
    if receiver and not mate:
        return "receiver_expired"
    ball = team_play.Point(frame.bx, frame.by)
    yaw = kickHeading(session, frame, decision)
    # The policy keeps the agreed heading even after a small ball correction.
    length = team_play.distance(ball, decision.target)
    target = team_play.Point(ball.x + length * math.cos(yaw), ball.y + length * math.sin(yaw))
    if direct:
        if (not frame.known or not frame.ballUsable or not 0. <= frame.age < .22
                or not (frame.detected or frame.visualExecuting)
                or math.hypot(frame.vx, frame.vy) > .35 or math.hypot(ball.x, ball.y) > .55):
            return "opening_ball_moved"
        if kickoff_margin(session, ball, target) < .25:
            return "opening_lane_blocked"
    if opening and mate and team_play.distance(mate, target) > .75:
        return "receiver_moved"
    decay = session.openingRolloutDeceleration_ if opening else session.passRolloutDeceleration_
    speed = decision.speed * (1. if opening else .88 if decision.justHit else .94)
    rivals, bodies = [], []
    associations = session.visualAssociations_
    for track in tracks:
        if not 0. <= track.age <= (visual_avoidance.avoidance_age(True) if track.fallen else .55):
            continue
        pid = associations.get(track.track_id, 0) if track.track_id else track.teammate
        if receiver and pid == receiver and not track.fallen:
            continue
        p = team_play.Point(track.x, track.y)
        if track.fallen:
            # Never exempt a body on the passing lane, even if a previous
            # upright sighting associated the track with the intended receiver.
            dx, dy = target.x - ball.x, target.y - ball.y
            def blocked(x, y, radius):
                along = max(0., min(1., ((x-ball.x)*dx + (y-ball.y)*dy) / max(1e-6, dx*dx + dy*dy)))
                return math.hypot(x-ball.x-along*dx, y-ball.y-along*dy) < radius + .12
            span = getattr(track, "span", None)
            if blocked(p.x, p.y, track.radius) or (span and any(
                    blocked(p.x+sign*span[0], p.y+sign*span[1], .24) for sign in (-1,1))):
                return "fallen_in_lane"
        vx, vy = visual_avoidance.track_velocity(track)
        if vx or vy:
            p.x += vx * track.age
            p.y += vy * track.age
            if crosses_path(ball, target, speed, decay, p, vx, vy, track.radius + .12):
                return "crossing"
        radius = max(track.radius, .42) if track.fallen else track.radius
        bodies.append(types.Obstacle(p, 2 * radius, track.age, pid))
    for other in session.world.current.teammates:
        if other.number == receiver or not other.trusted or frame.now - other.stamp > .55:
            continue
        if (other.vx or other.vy) and crosses_path(
                ball, target, speed, decay, other, other.vx, other.vy, .30):
            return "teammate_crossing"
        bodies.append(types.Obstacle(team_play.Point(other.x, other.y), .34, teammate=other.number))
    if restart and not receiver:
        if not staging.open_lane(ball, yaw, length, bodies):
            return "outlet_blocked"
        # A sideline defender can come into view only on the final turn.
        # Permit one tactical re-selection per taker, never suppressing the
        # physical collision checks above, even on subsequent attempts.
        if (session.config.k1Tactics and not session.restart_.outlet_reconsidered
                and session.restart_.secondsRemaining > 7
                and staging.cutoff(ball, yaw, length, decision.speed, decay,
                                   session.world.groups.nearby_rivals,
                                   goal_kick=frame.restart == set_play.Kind_goalKick)):
            session.restart_.outlet_reconsidered = True
            return "outlet_intercept"
        return ""
    # Ordinary PlayBall already scores the fixed ray, including the final step.
    if not opening and not restart:
        return ""
    for rival in session.world.groups.nearby_rivals:
        rivals.append(rival)
    field = types.Field.from_pitch(frame.pitch)
    check = passing.passDelivery(
        ball, target, mate or target, field, rivals, decay, fixed=True,
        goalKick=restart and frame.restart == set_play.Kind_goalKick,
        obstacles=bodies, receiverId=receiver, fixedSpeed=decision.speed,
        restart=True, opening=opening,
    )
    return "" if check.valid() else passing.passRejectName(check.reject)


def withdraw_if_blocked(session, frame, decision, tracks):
    d = session.data
    session.delivery_reject = ""
    if decision.action != Action_kick or d.passDeparted or session.world.current is None:
        return False
    opening, restart = d.openingPassReady, d.restartPlan
    direct = (d.isKickingOff and not restart and session.openingPass_.direct
              and session.openingKickoff_.playing())
    if not direct and not opening and not restart and session.openPass_.launchCandidateAt >= 0.:
        return False
    if direct:
        reason = _check(session, frame, decision, tracks, 0, False, False, direct=True)
    elif restart and session.restart_.shortOutlet:
        reason = _check(session, frame, decision, tracks, 0, False, True)
    elif decision.token and d.teamIntent.offerTo:
        reason = _check(session, frame, decision, tracks, d.teamIntent.offerTo, opening, restart)
    else:
        return False
    if not reason:
        return False
    session.delivery_reject = reason
    d.teamIntent.offerTo = d.teamIntent.token = 0
    d.teamCoordination.passArmed = d.teamCoordination.passFinalStep = False
    d.teamCoordination.passOriginValid = False
    d.passReady = d.restartKick = d.openingPassReady = False
    if direct:
        session.kickoffAimValid_ = False
        session.openingPass_.blockedAt = frame.now
        d.openingPassHolding = True
    elif opening:
        plan = session.openingPass_
        # Opening tokens encode the score. Require a new offer and a fresh
        # reply instead of changing the agreed token underneath the receiver.
        done = frame.now - plan.at >= 5.
        session.openingPass_ = strategy.OpeningPass(
            receiver=0 if done else plan.receiver, completed=done,
            direct=done and session.config.k1Tactics,
            nominal=plan.nominal, at=plan.at, blockedAt=frame.now)
        session.kickoffAimValid_ = False
        d.openingPassHolding = True
    elif restart:
        staging.withdraw(session, frame)
        plan = session.restart_
        plan.passArmed = plan.shortOutlet = d.teamCoordination.restartCommitted = False
        plan.receiver = plan.token = plan.requestedAfter = 0
        plan.readySince = plan.planAt = plan.offerSince = 0.
    else:
        session.openPass_ = strategy.OpenPassTelemetry()
    return True
