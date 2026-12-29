"""K1 restart waiting, checked exits and recovery after withdrawing a pass."""

import math

from ..robocup_common import ball_speed
from ..utils import pass_plan, set_play, team_play
from ..utils.play_ball import duel, geometry, passing, types


def sideline(frame):
    return (
        frame.own
        and frame.session.config.usesBHuman
        and (frame.corner or frame.kind == set_play.Kind_throwIn)
    )


def near_wait(frame):
    """Bound the wait at the ball, not time spent walking in from midfield."""
    session = frame.session
    plan = session.restart_
    if not sideline(frame) or plan.readySince:
        return False
    stamp = frame.seen_at
    if (
        plan.nearOrigin is None
        or not plan.nearSince
        or frame.now < plan.nearSince
        or frame.now - plan.nearSeen > 0.65
        or (
            frame.local
            and (
                session.data.ball.range_ > 1.12
                or math.dist((frame.ball.x, frame.ball.y), plan.nearOrigin) > 0.45
            )
        )
    ):
        plan.nearSince, plan.nearSeen, plan.nearOrigin = 0.0, -1.0, None
    if frame.local and session.data.ballEstSpeed > 0.30:
        plan.nearSince, plan.nearSeen, plan.nearOrigin = 0.0, -1.0, None
        return False
    if (
        not frame.placed_local
        or not 0.0 <= frame.now - stamp <= 0.23
        or session.data.ball.range_ > (0.98 if plan.nearSince else 0.85)
        or not session.config.motionReady
        or not session.config.kickSpeedSupported
        or not session.bhumanBallUsable()
        or team_play.distance(frame.ball, plan.anchor) > 0.45
    ):
        return False
    if not plan.nearSince:
        plan.nearSince = frame.now
        plan.nearOrigin = (frame.ball.x, frame.ball.y)
    plan.nearSeen = max(plan.nearSeen, stamp)
    # Do not let a new receiver reset this deadline. Require a current,
    # stationary, correctly placed ball even when the deadline has elapsed.
    # The ordinary 2.7 s minimum still applies to a ready, rated pass.
    return plan.nearSeen - plan.nearSince >= 4.0


def withdraw(session, frame):
    """A cancellation is not proof that the robot missed the ball."""
    plan = session.restart_
    if (
        not session.config.usesBHuman
        or not plan.own
        or plan.owner != frame.self_id
        or (plan.kind not in (set_play.Kind_throwIn, set_play.Kind_corner)
            and not (session.config.k1Tactics and plan.kind == set_play.Kind_goalKick))
    ):
        return
    plan.withdrawnAt = frame.now
    plan.withdrawalBall = (frame.bx, frame.by)
    plan.withdrawalOdom = frame.odomBall
    plan.withdrawalKey = frame.odomKey
    plan.withdrawalSeen = plan.stableSince = plan.displacedAt = -1.0
    plan.withdrawalExecuted = bool(
        plan.passArmed
        or frame.visualExecuting
        or (
            frame.startNs > 0
            and frame.requestNs >= plan.requestedAfter > 0
            and (not plan.token or frame.adoptedToken == plan.token)
        )
    )
    plan.restartGate = "withdrawn"


def recovery(frame):
    """Return True to keep waiting. Do not approach a potentially launched ball."""
    s = frame.session
    plan = s.restart_
    if plan.withdrawnAt < 0.0:
        return False
    s.data.restartMove = s.data.restartKick = False
    plan.restartGate = "verify_stationary"
    frame.face(plan.anchor)
    if (
        not frame.local
        or not 0.0 <= frame.now - frame.seen_at <= 0.23
        or frame.seen_at <= max(plan.withdrawnAt, plan.withdrawalSeen)
    ):
        return True
    if plan.withdrawalOdom is not None:
        if s.odomKey_ != plan.withdrawalKey or s.odomBall_ is None:
            return True
        shift = math.dist(plan.withdrawalOdom, s.odomBall_)
    else:
        shift = math.dist(plan.withdrawalBall, (frame.ball.x, frame.ball.y))
    # A changed field pose alone is not evidence of motion in odometry.
    # Stop on the first suspect sample. Only latch departure on two
    # independent exposures, or re-arm after a continuous stationary view.
    stamp = frame.seen_at
    gap = stamp - plan.withdrawalSeen
    plan.withdrawalSeen = stamp
    if shift > (0.13 if plan.withdrawalExecuted else 0.27):
        plan.stableSince = -1.0
        plan.restartGate = "possible_touch"
        if plan.displacedAt < 0.0 or gap > 0.25:
            plan.displacedAt = stamp
        elif stamp > plan.displacedAt:
            plan.departed, plan.departedAt = True, frame.now
            s.data.passDeparted = True
        return True
    plan.displacedAt = -1.0
    if (
        not frame.placed_local
        or team_play.distance(plan.anchor, frame.ball) > 0.39
        or s.data.ballEstSpeed > 0.18
        or not s.bhumanBallUsable()
        or not s.config.motionReady
        or not s.config.kickSpeedSupported
    ):
        plan.stableSince = -1.0
        return True
    if plan.stableSince < 0.0 or gap > 0.25:
        plan.stableSince = stamp
    return stamp - plan.stableSince < 0.30


def cutoff(ball, heading, travel, speed, decay, rivals, *, goal_kick=False):
    """A defender one step off the ray can still arrive well before the ball."""
    c, s = math.cos(heading), math.sin(heading)
    for rival in rivals:
        dx, dy = rival.x - ball.x, rival.y - ball.y
        along = dx*c + dy*s
        limit = travel + .15 if goal_kick else min(3., travel + .15)
        if not .5 < along <= limit or abs(dx*s - dy*c) > (1.2 if goal_kick else .75):
            continue
        distance = min(travel, along)
        point = geometry.polar(ball, distance, heading)
        # Require a large advantage even against a much quicker roll.
        arrival = pass_plan.flightTime(distance, speed * 1.5, decay)
        if passing.rival_arrival(rival, point, .18) + (.15 if goal_kick else .35) < arrival:
            return True
    return False


def goal_outlet(frame, scene):
    """Clear beyond our box, away from the press, even without a radio receiver."""
    ball, field = frame.ball, scene.pass_field
    decay = frame.session.passRolloutDeceleration_
    bodies = list(frame.session.world.groups.visible)
    bodies.extend(scene.static_bodies)
    bodies.extend(types.Obstacle(m.position) for m in scene.mates)
    if scene.wall is not None:
        bodies.append(types.Obstacle(scene.wall, 1.20))
    support = [m.position for m in scene.mates if m.available and not m.keeper]
    best = None
    best_cutoff = True
    # A safe wide outlet can be shorter than the longest nominal clearance.
    # Reserve room for 10 degrees of error and a 26% faster rolling ball.
    for degrees in range(-55, 56, 5):
        heading = math.radians(degrees)
        room = min(duel.toBoundary(ball, heading + math.radians(d), field, .40)
                   for d in (-10, 0, 10))
        travel = min(room * .60, (.94 * ball_speed.maxSpeed) ** 2 / (2. * decay))
        if travel < 2. or not open_lane(ball, heading, travel, bodies):
            continue
        target = geometry.polar(ball, travel, heading)
        front = -field.x + field.penaltyLength
        if target.x < front or (ball.y * target.y < 0. and
                ball.x + (target.x - ball.x) * ball.y / (ball.y - target.y) < front):
            continue
        length = travel * decay / ball_speed.nativeBallDeceleration
        speed = ball_speed.nativeSpeedForLength(length)
        # A defender need not stand exactly on the ray. Compare the race
        # all the way to the stopping point, not just in the first metre.
        margin, space = 1., 2.
        for rival in scene.racing_rivals:
            space = min(space, geometry.edgeDistance(ball, target, rival))
            for fraction in (.20, .40, .60, .80, 1.):
                sample = geometry.polar(ball, fraction * travel, heading)
                # The nominal endpoint is at rest. Avoid an infinite time
                # from rounding a squared arrival speed just below zero.
                arrival = speed / decay * (1. - math.sqrt(1. - fraction))
                margin = min(margin, passing.rival_arrival(rival, sample, .18) - arrival)
        intercepted = cutoff(ball, heading, travel, speed, decay, scene.racing_rivals, goal_kick=True)
        proximity = min((team_play.distance(p, target) for p in support), default=4.)
        score = (space + .55 * max(-2., margin) + .15 * min(5., target.x - ball.x)
                 - .15 * min(4., proximity) + .35 * passing.passRating(ball, target, field, scene.racing_rivals))
        if best is None or intercepted < best_cutoff or (intercepted == best_cutoff and score > best.rating):
            best = types.Kick(target, length, score, action="clear")
            best_cutoff = intercepted
    return best


def outlet(frame, scene):
    """Rank infield exits after a failed negotiation. Never assume a receiver."""
    ball = frame.ball
    field = scene.pass_field
    bodies = list(frame.session.world.groups.visible)
    bodies.extend(scene.static_bodies)
    bodies.extend(types.Obstacle(m.position) for m in scene.mates)
    decay = frame.session.passRolloutDeceleration_
    support = [m.position for m in scene.mates if m.available and not m.keeper]
    # Aim into the field. A deep throw must advance, not cross our goal.
    inward = -math.copysign(1.0, ball.y)
    best = None
    best_cutoff = True
    for degrees in range(25, 166, 10):
        if ball.x < 0.0 and degrees > 90:
            break
        heading = inward * math.radians(degrees)
        # Leave room for lateral error and a long touch. At a corner,
        # a ray parallel to the goal line is not a safe outlet.
        room = min(duel.toBoundary(ball, heading + math.radians(delta), field, .20)
                   for delta in (-10, 0, 10))
        travel = min(3.4, room * .72)
        if travel < 1.2 or not open_lane(ball, heading, travel, bodies):
            continue
        target = geometry.polar(ball, travel, heading)
        if not geometry.inside(target, field):
            continue
        # A deep kick-in from the corner must not become a lateral pass
        # into our own box just because the first forward lane is marked.
        if (ball.x < -frame.pitch.penX and target.x < -frame.pitch.penX
                and abs(target.y) < frame.pitch.penY):
            continue
        # A target at rest is easy to intercept. Retain some speed on a
        # long infield release, but keep the expected rollout on the field.
        length = min(travel + .65**2 / (2. * decay), room * .83) * decay / ball_speed.nativeBallDeceleration
        launch = ball_speed.nativeSpeedForLength(length)
        # Plan for a few degrees of execution error. Revoke only when the
        # committed centre ray fails, not for jitter at the edge of this fan.
        intercepted = any(cutoff(ball, heading + math.radians(d), travel, launch, decay,
                                 frame.session.world.groups.nearby_rivals)
                          for d in (0, -5, 5))
        rating = passing.passRating(ball, target, field, scene.racing_rivals)
        us = min((team_play.distance(p, target) for p in support), default=3.)
        them = min((team_play.distance(p, target) for p in scene.racing_rivals), default=4.)
        # A clear static ray is insufficient if a defender can step onto
        # the ball before it reaches the receiving side of the lane.
        margin = 1.
        for fraction in (.35, .65, .85, 1.):
            sample = geometry.polar(ball, fraction * travel, heading)
            arrival = pass_plan.flightTime(fraction * travel, launch, decay)
            for rival in scene.racing_rivals:
                margin = min(margin, passing.rival_arrival(rival, sample, .18) - arrival)
        score = (rating + .5 * max(-1., margin) + .4 * max(-2., min(2., them - us))
                 + .18 * (target.x - ball.x) + .12 * min(travel, 3.))
        if ball.x < field.x - 1.5:
            score -= .30 * max(0., (degrees - 105.) / 30.)
        # Prefer an uncontested ray. With all exits contested keep the
        # best physically open one; do not keep cancelling and re-arming.
        if best is None or intercepted < best_cutoff or (intercepted == best_cutoff and score > best.rating):
            best = types.Kick(target, length, score)
            best_cutoff = intercepted
    if (best is None and frame.session.config.studioTactics and frame.own
            and frame.kind == set_play.Kind_throwIn and ball.x < 0.):
        return _studio_short_throw(frame, field, bodies)
    return best


def _studio_short_throw(frame, field, bodies):
    """Release along the strip outside our box when every long ray is closed."""
    ball = frame.ball
    # The Studio walking kick can roll much farther than the pass fit
    # predicts at low speed. Guard a full 1.55 m fan, even for a soft tap.
    travel = 1.55
    length = ball_speed.lengthForArrival(0., .75, ball_speed.nativeBallDeceleration)
    for degrees in range(45, 14, -5):
        heading = math.copysign(math.radians(degrees), -ball.y)
        for offset in (-10, -5, 0, 5, 10):
            ray = heading + math.radians(offset)
            if (duel.toBoundary(ball, ray, field, .20) < travel
                    or not open_lane(ball, ray, travel, bodies)
                    or (ball.x < -frame.pitch.penX
                        and abs(ball.y) - travel * abs(math.sin(ray)) < frame.pitch.penY + .12)):
                break
        else:
            return types.Kick(geometry.polar(ball, travel, heading), length, 0.)
    return None


def open_lane(ball, heading, travel, bodies):
    return duel.distanceBeforeBlocker(ball, heading, travel + 0.15, bodies) >= travel + 0.15
