"""Studio open play. The ball owner nominates one runner without offering a pass."""

import math
from dataclasses import dataclass

from .utils import formation, team_play

Point = team_play.Point
CLEARANCES = ("defensive_clear", "goal_mouth_clear", "clear", "duel_clear", "duel_steal")


def last_back(plan, available):
    """Reserve the deepest assigned slot, falling back to midfield when a defender owns the ball."""
    choices = [(plan.slots[i].home.x, player.id_) for player, i in zip(plan.players, plan.assignment.indices)
               if player.id_ in available and plan.slots[i].role != formation.Role_forward]
    return min(choices)[1] if choices and plan.field_players >= 3 else 0


def candidates(plan):
    """Use the owner's assignment, never a nominal home for an unheard shirt."""
    if (plan.owner != plan.self_id or plan.field_players < 3 or plan.passing
            or plan.session.restartTouch_.waiting or plan.keep_corner_mark):
        return ()
    runners = []
    available = []
    for player, index in zip(plan.players, plan.assignment.indices):
        number = player.id_
        role = plan.slots[index].role
        if number == plan.owner:
            continue
        peer = plan.data.tmStatus[number - 1]
        if (peer.isAlive and peer.trustedSourceTime and plan.usable(number - 1)
                and not peer.waitingForKickoff and plan.session.teamReportAge(peer) < 1.):
            available.append(player)
            if role != formation.Role_defender:
                runners.append((number, player.pose, role))
    # Leave the two goal screens in place on a counterattack.
    if plan.session.studioPlay.screening(plan.now, plan.ball, plan.session.config.fieldDimensions):
        order = sorted(available, key=lambda p: (round(team_play.distance(p.pose, plan.ball), 1), p.id_))
        screens = {player.id_ for player in order[:2]}
        runners = [r for r in runners if r[0] not in screens]
    elif plan.ball.x > -plan.half_field.x * .5:
        back = last_back(plan, {p.id_ for p in available})
        runners = [r for r in runners if r[0] != back]
    return tuple(runners)


@dataclass
class Run:
    owner: int
    runner: int
    origin: Point
    target: Point
    clearance: bool
    stamp: float


def nominate(session, frame, decision, out):
    """Select the near shoulder under pressure, or stage outside a clearance ray."""
    memory = session.studioPlay
    previous, memory.called = memory.called, None
    if (not frame.simulation or not memory.active or not memory.runners or not out.active or not out.alive
            or not out.ballSeen or not out.ballKnown or not 0. <= frame.age <= .23
            or out.ballRange > 1.65 or frame.ballMisses or frame.visualCancelPending
            or out.intent.offerTo or out.intent.token or out.status.passOriginValid
            or decision.token or session.data.receiveActive or session.data.passReady
            or decision.skill in ("pass", "duel_pass", "duel_outlet", "receive")
            or session.data.interceptRollingBall or math.hypot(frame.vx, frame.vy) > .75):
        return
    ball = out.ball
    goal, edge = frame.pitch.length * .5, frame.pitch.width * .5 - .35
    clear = ball.x < 0. and decision.skill in CLEARANCES and decision.kickHeading is not None
    if clear:
        angle = decision.kickHeading
        if math.cos(angle) < .12:
            return
        # Stage beside the expected path, outside the strong kick's lane.
        # Once the ball moves the receiver uses measured velocity instead.
        travel = decision.speed ** 2 / (2. * session.decelerationMps2)
        if travel < 1.25:
            return
        # Leave one step beyond a short ball to collect it facing the passer.
        depth, width = min(4.6, travel + .35), .95
    else:
        # Offer one diagonal outlet to a settled ball carrier in our half.
        building = (ball.x < -.85 and ball.x > -goal + frame.pitch.penaltyAreaLength
                    and memory.controlled_at >= frame.now - .25 and frame.now >= memory.screen_until
                    and frame.now >= memory.opening_until)
        if (out.keeper or (ball.x < -.85 and not building) or ball.x > .50 * goal
                or decision.skill not in ("shoot", "duel_shot", "advance", "duel_dribble",
                                           "duel_steal", "duel_clear", "duel_block", "chase")):
            return
        angle = math.atan2(-ball.y, goal - ball.x)
        pressed = (decision.skill.startswith("duel_") or decision.avoidanceSide
                   or any(r.trusted and 0. <= frame.now - r.stamp < .35
                          and team_play.distance(ball, r) < 1.5 for r in session.world.current.opponents))
        depth, width = (.75, 1.12) if pressed else (2.1 if building else 1.55, 1.45)
    c, s = math.cos(angle), math.sin(angle)
    retained = (previous and previous.clearance == clear and 0. <= frame.now - previous.stamp < .35
                and team_play.distance(previous.origin, ball) < .50)
    options = []
    for side in (-1, 1):
        target = Point(min(goal - 1., ball.x + depth * c - side * width * s),
                       ball.y + depth * s + side * width * c)
        if (abs(target.y) > edge or target.x < ball.x - .10
                or team_play.distance(target, ball) < 1.):
            continue
        nearest = min((team_play.distance(target, r) for r in session.world.current.opponents
                       if r.trusted and 0. <= frame.now - r.stamp <= .35), default=math.inf)
        if nearest < .60:
            continue
        for number, pose, role in memory.runners:
            cost = team_play.distance(pose, target) + 1.5 * max(0., 1.25 - nearest)
            # Avoid crossing the striker's path and retain the same shoulder through small turns.
            if (pose.y - ball.y) * c * side - (pose.x - ball.x) * s * side < -.25:
                cost += .85
            if not clear and role == formation.Role_forward:
                cost -= .65
            if retained and previous.runner == number:
                cost -= .65
                if team_play.distance(previous.target, target) < 1.:
                    cost -= .40
            options.append((cost, number, target))
    if not options:
        return
    _, runner, target = min(options, key=lambda item: item[:2])
    memory.called = Run(frame.self_id, runner, ball, target, clear, frame.now)
    # RDT4/5: coordinate() never produces -128. Only the outgoing copy uses
    # the otherwise unused coordinates. No pass offer, ACK or valid origin.
    out.intent.targetX = team_play.studioRunMarker
    out.intent.targetY = -runner if clear else runner
    out.status.passOrigin = target


def follow(plan, focus):
    """Correct the called run using local flight. The normal election owns the next touch."""
    session = plan.session
    memory = session.studioPlay
    previous, memory.following = memory.following, None
    peer = plan.data.tmStatus[plan.owner - 1]
    age = session.teamReportAge(peer)
    intent = peer.intent
    if (not peer.trustedSourceTime or not peer.isAlive or not plan.usable(plan.owner - 1)
            or not 0. <= age <= .75 or intent.offerTo or intent.token or peer.coordination.passOriginValid
            or peer.waitingForKickoff or peer.coordination.restart or plan.field_players < 3):
        return None
    if intent.targetX == team_play.studioRunMarker:
        if (abs(intent.targetY) != plan.self_id or not peer.isLead or not peer.ballDetected
                or not peer.ballLocationKnown or peer.ballAge > .23):
            return None
        previous = Run(plan.owner, plan.self_id, peer.ballPosToField,
                       peer.coordination.passOrigin, intent.targetY < 0, plan.now - age)
    elif (not previous or previous.owner != plan.owner or not previous.clearance
          or not 0. <= plan.now - previous.stamp < 1.5):
        return None
    target = previous.target
    pitch = session.config.fieldDimensions
    if (abs(target.x) > pitch.length * .5 - .25 or abs(target.y) > pitch.width * .5 - .25
            or not 1. <= team_play.distance(previous.origin, target) <= 5.):
        return None
    velocity = (Point(plan.data.ballEstVelX, plan.data.ballEstVelY)
                if session.match.ball_location_known and session.strategyBallAge() < .24
                else plan.data.tmBallVelocity)
    speed = math.hypot(velocity.x, velocity.y)
    moved = team_play.distance(previous.origin, focus)
    if previous.clearance and speed > .60 and moved > .15:
        dx, dy = target.x - focus.x, target.y - focus.y
        along = (dx * velocity.x + dy * velocity.y) / speed
        if along < .25 or velocity.x < .05 or abs(dx * velocity.y - dy * velocity.x) > 1.65 * speed:
            return None
        travel = min(along, speed ** 2 / (2. * session.decelerationMps2))
        target = Point(focus.x + travel * velocity.x / speed, focus.y + travel * velocity.y / speed)
        if abs(target.x) > pitch.length * .5 - .30 or abs(target.y) > pitch.width * .5 - .30:
            return None
    elif moved > .50 or not peer.isLead or intent.targetX != team_play.studioRunMarker:
        return None
    memory.following = previous
    return target
