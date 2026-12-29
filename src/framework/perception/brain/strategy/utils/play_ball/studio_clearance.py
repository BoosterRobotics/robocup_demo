"""One-tick Studio search for a reachable defensive touch under pressure."""

from __future__ import annotations

import math
from dataclasses import replace

from ...robocup_common import ball_speed
from .. import team_play, visual_avoidance
from . import duel, geometry, types


NORMAL_CLEAR_LENGTH = 2.35 ** 2 / (2. * ball_speed.nativeBallDeceleration)


def strong_lane(play, heading):
    """Check the central ray and both edges again, even during the last step."""
    if (abs(heading) > math.radians(35.) or play.rival_distance < .55
            or not duel.safeDefensiveRay(play.base, heading, play.pitch, allowInfield=True)):
        return False
    bodies = [*play.visible_blockers, *(types.Obstacle(m.position) for m in play.mates)]
    roll = ball_speed.shot_range(play.session.decelerationMps2)
    for offset in (-5, 0, 5):
        ray = heading + math.radians(offset)
        end = geometry.polar(play.base, min(roll, (play.pitch.x - play.base.x) / math.cos(ray)), ray)
        if (abs(end.y) > play.pitch.y - .35 or duel.duelLane(play.base, ray, play.pitch, bodies) < 4.
                or duel.duelLane(play.base, ray, play.pitch, play.kick_obstacles) < 4.
                or duel.clearanceExitRisk(play.base, ray, ball_speed.maximum,
                                          play.session.passRolloutDeceleration_, bodies) >= .5):
            return False
    return True


def forward_clear(play, kick):
    """Choose power on approach. Avoid switching power at the toes."""
    if kick.action != "defensive_clear":
        return kick
    data, session = play.data, play.session
    frame = session.studioApproach[0]
    if kick.strong:
        kick = replace(kick, length=min(kick.length, NORMAL_CLEAR_LENGTH), strong=False)
    if (not play.uncommitted or not session.studioPlay.active or not play.fresh
            or play.seen_age > .15 or play.base.x >= 0. or frame.ballMisses
            or data.interceptRollingBall or data.receiveActive or data.passReady
            or data.ball.posToRobot.x <= .05 or data.ballEstSpeed > .60
            or data.ball.range_ > 1.5 or not session.bhumanBallUsable()
            or frame.visualCancelPending or ball_speed.nativeSpeedForLength(kick.length) < 2.1):
        return kick
    original = geometry.bearing(play.base, kick.target)
    previous = getattr(session, "referenceKick_", None)
    sight = getattr(session, "referenceKickSight_", None)
    continuing = (previous and previous.skill == "defensive_clear" and data.shotTargetValid
                  and frame.kicking and frame.visualAcknowledged and sight
                  and 0. <= play.now - sight[0] <= .25
                  and math.hypot(play.base.x - sight[1], play.base.y - sight[2]) < .15)
    if continuing and previous.strong:
        heading = data.publishedKickDirection
        # Torso swing can rotate the fallback target just before contact.
        swinging = frame.visualExecuting and data.ball.range_ < .80
        tolerance = 35. if swinging else 15.
        if (abs(team_play.angle(heading - original)) <= max(math.radians(tolerance), abs(original)) + 1e-6
                and abs(team_play.angle(heading - play.yaw)) < math.radians(90. if swinging else 75.)
                and strong_lane(play, heading)):
            return replace(kick, target=geometry.polar(play.base, 4., heading),
                           length=ball_speed.maximum, strong=True)
    # A ball off the centre line leaves little room to wind up straight.
    # Keep the short strike unless there is room for a side swing.
    tight = data.ball.range_ < .32 or (data.ball.range_ < .50 and abs(frame.ry) > .20 * frame.rx)
    if ((tight and abs(original) < math.radians(20.)) or abs(original) > math.radians(82.)
            or continuing and frame.visualExecuting and data.ball.range_ <= .8):
        return kick
    # For a lateral exit, search back towards midfield without crossing
    # to the opposite shoulder. Verify the approach for larger rotations.
    shifts = (0,) if play.rival_distance < 1.2 else (0, 5, -5, 10, -10, 15, -15)
    if abs(original) >= math.radians(20.) and not continuing:
        limit = min(70, round(math.degrees(abs(original))))
        shifts = range(0, -limit - 1, -5) if original > 0. else range(0, limit + 1, 5)
    for shift in shifts:
        heading = original + math.radians(shift)
        turn = abs(team_play.angle(heading - play.yaw))
        if (turn <= math.radians(70.) + 1e-6 and (not tight or turn >= math.radians(45.))
                and strong_lane(play, heading)
                and (abs(shift) <= 15 or StudioApproach(play, *session.studioApproach).reachable(play, heading))):
            return replace(kick, target=geometry.polar(play.base, 4., heading),
                           length=ball_speed.maximum, strong=True)
    return kick


def for_play(play):
    """Only the elected player with an uncommitted, visible ball may initiate a clearance."""
    data, session = play.data, play.session
    if (not play.defensive or not play.fresh or play.base.x >= 0. or play.clearing_mouth
            or not session.studioApproach or play.just_received or play.execution.token
            or session.openPass_.receiver or data.passReady or data.interceptRollingBall
            or data.restartKind or data.isKickingOff or data.isOpponentKickingOff
            or data.ball.range_ >= .75 or data.ball.posToRobot.x <= 0.
            or play.rival_distance > 1.2 or not play.contact_ball(True)):
        return None
    frame, obstacles = session.studioApproach
    if (frame.state != 3 or frame.kickingTeam != 255 or frame.stopped or frame.penalty
            or not frame.detected or not frame.ballUsable or not frame.known
            or frame.restart or frame.shootout or frame.ballOut or frame.visualCancelPending
            or frame.poseJump or not frame.localized or not geometry.inside(play.base, play.pitch)):
        return None
    return PressureClear(play, frame, obstacles)


class StudioApproach:
    """Probe the walking guards without changing the side chosen for motion."""

    def __init__(self, play, frame, obstacles):
        self.ball = team_play.Point(frame.rx, frame.ry)
        self.decay = play.session.passRolloutDeceleration_
        self.rough = (not play.keeper and play.session.duelActive_ and frame.detected
                      and 0. <= frame.age <= .15 and not frame.ballMisses)
        self.local = visual_avoidance.kick_bodies(
            frame, obstacles, play.session.world.current,
            self.rough or (not play.keeper and play.data.ball.range_ < .5),
            observations=play.session.world.observations,
        )
        self.memory = play.session.kickApproach
        if self.memory and (self.memory.token or not 0. <= frame.now - self.memory.stamp <= .30):
            self.memory = None

    def reachable(self, p, heading, *, allow_contact=True):
        step = p.session.finalKickStep_
        distance = p.data.ball.range_
        # Probe on a copy. A rejected ray must never change the actual detour side.
        contact = allow_contact and not p.keeper and (step.active() or not step.used)
        side = visual_avoidance.walkingKickApproachSide(
            self.local, self.ball, team_play.angle(heading - p.yaw), p.keeper,
            step.adopted and step.until > p.now,
            memory=replace(self.memory) if self.memory else None, simulation=True,
            finishingContact=contact and step.canPrepare(distance), studioDuel=self.rough,
            earlyContact=contact and p.uncommitted and not step.canPrepare(distance),
        )
        return not side and not visual_avoidance.constrain_approach(self.local, self.ball, 0)[0]


class PressureClear(StudioApproach):
    """Check the raw ball lane and the same approach that will be sent to motion."""

    def lane(self, p, heading):
        if not duel.safeDefensiveRay(p.base, heading, p.pitch):
            return 0.
        # In the box never switch across the mouth just to save a turn.
        dy = math.sin(heading)
        if (p.base.x < -p.pitch.x + p.pitch.goalAreaLength and p.base.y * dy < 0.
                and (abs(dy) > .28 or abs(p.base.y) * math.cos(heading)
                     < abs(dy) * (-p.pitch.x + p.pitch.goalAreaLength - p.base.x))):
            return 0.
        return min(duel.duelLane(p.base, heading, p.pitch, bodies)
                   for bodies in (p.visible_blockers, p.kick_obstacles))

    def escape(self, p, heading, distance):
        """Reward projected exits from the box before the first obstruction."""
        depth = p.base.x + p.pitch.x
        if depth > p.pitch.penaltyLength or abs(p.base.y) > p.pitch.penaltyHalfWidth:
            return 0.
        end = geometry.polar(p.base, distance, heading)
        gain = end.x - p.base.x
        outside = end.x > -p.pitch.x + p.pitch.penaltyLength or abs(end.y) > p.pitch.penaltyHalfWidth
        # A short central ball leaves an easy second shot. A lateral release
        # over the touchline is preferable if there is no clean forward lane.
        central = not outside and abs(end.y) < p.pitch.goalWidth * .5
        # Break symmetric ties away from the centre instead of always turning left.
        outward = p.base.y * math.sin(heading) > 0.
        return .24 * min(2., gain) + .35 * outside - .35 * central + .02 * outward

    def stalled(self, p, heading):
        step = p.session.finalKickStep_
        if not step.studioClearStart or not .18 <= p.now - step.began < step.maximumTime:
            return False
        distance, turn = step.studioClearStart
        remaining = abs(team_play.angle(heading - p.yaw))
        return (distance - p.data.ball.range_ < .04 and turn - remaining < math.radians(8.)
                and remaining > math.radians(20.))

    def playable(self, p, heading, length):
        travel = length * ball_speed.nativeBallDeceleration / self.decay
        required = travel + .12 if travel <= 1.20 else 1.05
        return (self.lane(p, heading) + 1e-6 >= required
                and duel.clearanceExitRisk(p.base, heading, length, self.decay, p.visible_blockers) < .75
                and self.reachable(p, heading) and not self.stalled(p, heading))

    def choose(self, p):
        sight = getattr(p.session, "referenceKickSight_", None)
        previous = math.nan
        if (p.data.shotTargetValid and p.old_action == "defensive_clear" and sight
                and 0. <= p.now - sight[0] <= .32
                and math.hypot(p.base.x - sight[1], p.base.y - sight[2]) < .20):
            previous = p.data.publishedKickDirection
            # Contact may have started outside the urgent range. Recheck the
            # issued speed and both small tangents before changing shoulders.
            # Recheck the full-power extension separately on this frame.
            length = min(p.data.plannedKickLength, NORMAL_CLEAR_LENGTH)
            # After a full step without closing on the ball, a lateral
            # clearance can keep the kicking foot pinned against a rival.
            # Try one more upfield angle, under the same reach and lane tests.
            memory = p.session.studioDuel
            shifts = (0, 5, -5, 10, -10)
            if (memory and memory.aim and memory.aim.kick.action == "defensive_clear"
                    and memory.stalled and not memory.aim.kick.strong and p.uncommitted
                    and abs(previous) >= math.radians(55.) and p.data.ballEstSpeed < .25
                    and p.data.ball.range_ < .50 and p.rival_distance < .90
                    and abs(team_play.angle(previous - p.yaw)) < math.radians(35.)):
                shifts = (-math.copysign(25., previous), *shifts)
            for shift in shifts:
                heading = previous + math.radians(shift)
                if abs(team_play.angle(heading - p.yaw)) < math.radians(65.) and self.playable(p, heading, length):
                    distance = min(self.lane(p, heading) - .12, length * ball_speed.nativeBallDeceleration / self.decay)
                    return types.Kick(geometry.polar(p.base, distance, heading), length, 0.,
                                      False, "defensive_clear", True)
        candidates = []
        for degrees in range(-80, 81, 5):
            heading = math.radians(degrees)
            turn = abs(team_play.angle(heading - p.yaw))
            if turn >= math.radians(65.):
                continue
            lane = self.lane(p, heading)
            if lane < .72:
                continue
            # The network consumes equivalent native length. A short release
            # must actually stop before the body, not just aim in front of it.
            short = lane < 1.32
            travel = lane - .12 if short else 2.35 ** 2 / (2. * self.decay)
            border = duel.toBoundary(p.base, heading, p.pitch)
            # Keep the measured Studio roll in bounds on the wing. At our
            # own goal a safe exit over the touchline is preferable to waiting.
            if abs(p.base.y) > p.pitch.penaltyHalfWidth:
                travel = min(travel, border - .35)
            length = travel * self.decay / ball_speed.nativeBallDeceleration
            risk = duel.clearanceExitRisk(p.base, heading, length, self.decay, p.visible_blockers)
            if risk >= .75:
                continue
            delta = abs(team_play.angle(heading - previous)) if math.isfinite(previous) else math.inf
            # A secure touch on the current side beats a longer, slower turn.
            stays_in = border > travel + .10
            # Avoid a narrow tangent that will close with a few centimetres of jitter.
            stable = all(
                duel.duelLane(p.base, heading + math.radians(offset), p.pitch, p.visible_blockers)
                >= min(1.05, travel + .12) for offset in (-6., 6.)
            )
            distance = min(lane - .12, travel)
            escape = self.escape(p, heading, distance)
            rank = (stable, turn <= math.radians(45.) + 1e-6, stays_in or escape > 0.,
                    not short, delta <= math.radians(10.), .14 * min(lane, 2.) - turn - risk + escape)
            candidates.append((rank, heading, length, distance))
        # At foot-to-foot range keep the existing checked tackle available
        # when the only clear shoulder needs a large rotation.
        if (candidates and not math.isfinite(previous) and p.uncommitted and p.session.duelActive_
                and p.rival_distance < .50 and not any(rank[0] and rank[1] for rank, *_ in candidates)
                and any(team_play.distance(o, p.base) < .50
                        and abs(team_play.angle(geometry.bearing(p.base, o) - p.yaw)) < math.radians(25.)
                        for o in p.duel_centers)):
            tackle = duel.forwardSteal(p.base, p.robot, p.yaw, p.pitch, p.kick_obstacles,
                                       p.session.playBall_.duelPose, True)
            if tackle is not None:
                angle = geometry.bearing(p.base, tackle.target)
                if abs(team_play.angle(angle - p.yaw)) <= math.radians(25.) and self.reachable(p, angle):
                    return tackle
        for _, heading, length, distance in sorted(candidates, reverse=True):
            if self.reachable(p, heading):
                return types.Kick(geometry.polar(p.base, distance, heading), length, 0.,
                                  False, "defensive_clear", True)
        return None
