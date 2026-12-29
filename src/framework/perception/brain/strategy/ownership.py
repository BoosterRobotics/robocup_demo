"""Close-ball arbitration shared by all field players. No clocks or radio I/O here."""

from enum import Enum
from math import hypot, isfinite

from .utils import team_play
from .utils.play_ball.team_colors import Shirt_opponent, shirt


class Phase(str, Enum):
    UNAVAILABLE = "unavailable"
    CANDIDATE = "candidate"
    APPROACHING = "approaching"
    CONTROLLING = "controlling"
    COMMITTED = "committed"
    EXECUTING = "executing"
    RELEASING = "releasing"
    RECEIVING = "receiving"


def phase(agent, distance, selected):
    if not agent.upright or agent.disagrees:
        return Phase.UNAVAILABLE
    if agent.lastKicker or agent.releasing:
        return Phase.RELEASING
    if not agent.ball.known or agent.ball.disappeared:
        return Phase.UNAVAILABLE
    if distance < 0.70 and agent.reportLag <= 0.52:
        if agent.finalPassStep and agent.ball.age < 0.27:
            return Phase.COMMITTED
        if agent.kicking:
            return Phase.EXECUTING
        if distance < 0.48 and agent.ball.age < 0.40 and (agent.reportedActive or selected):
            return Phase.CONTROLLING
    return Phase.APPROACHING if selected or agent.reportedActive else Phase.CANDIDATE


def converging(a, b):
    """Only project a measured velocity for the next fraction of a stride."""
    x, y = a.position.x - b.position.x, a.position.y - b.position.y
    vx, vy = a.vx - b.vx, a.vy - b.vy
    dot = x * vx + y * vy
    if dot >= 0 or vx * vx + vy * vy < 1e-6 or max(a.reportLag, b.reportLag) > 0.40:
        return False
    t = min(0.40, -dot / (vx * vx + vy * vy))
    return hypot(x + t * vx, y + t * vy) < 0.80


def keeper_opponent_range(obstacles, bx, by, own, opponents):
    """Use the same challenge for the keeper's arrival bid and guard action."""
    nearest = float("inf")
    for obstacle in obstacles:
        if (
            0.0 <= obstacle.age <= 0.4
            and obstacle.label != "FallenRobot"
            and isfinite(obstacle.confidence)
            and obstacle.confidence >= 50.0
            and isfinite(obstacle.x)
            and isfinite(obstacle.y)
            and shirt(obstacle.color, own, opponents) == Shirt_opponent
        ):
            nearest = min(nearest, hypot(obstacle.x - bx, obstacle.y - by))
    return nearest


def keeper_handoff(choice, agents, me, previous, keeper, covering, *, stalled=False, allow_first_touch=False):
    """Let one defender clear a contested slow ball while the keeper guards."""
    if ((keeper.kicking and not stalled) or choice.rollingWeight or not 0. <= me.ball.age <= .23
            or (keeper is not me and keeper.reportedActive)):
        # A field player's own view of an opponent cannot cancel a keeper's
        # active approach. Wait for a fresh report without an active claim.
        return 0
    ball = me.ball.position
    keeper_gap = team_play.distance(keeper.position, ball)
    if not stalled and (keeper_gap < .65 or keeper.position.x > ball.x - .15):
        return 0

    def ready(a):
        return (a.upright and not a.disagrees and not a.lastKicker
                and not a.releasing and not a.finalPassStep
                and a.ball.known and not a.ball.disappeared
                and 0. <= a.reportLag <= .75 and 0. <= a.ball.age <= .80
                and (a is me or 0. <= a.ageAtReport <= .23)
                and hypot(a.ball.velocity.x, a.ball.velocity.y) < .55
                and team_play.distance(a.ball.position, ball) <= .30)

    if not ready(keeper) or (me is not keeper and not ready(me)):
        return 0
    close = [(team_play.distance(a.position, ball), a) for a in agents
             if not a.keeper and a.upright and a.reportLag <= .75]
    if not close:
        return 0
    gap, defender = min(close, key=lambda item: item[0])
    if not ready(defender) or any(a is not defender and d < gap + .40 for d, a in close):
        return 0
    if stalled:
        # Wait for the keeper to relinquish its active claim before stepping in.
        # VisualKick stays active while circling the ball. Only the keeper
        # may withdraw it after the stall, with no contact step in progress.
        if gap > 1.10 or keeper_gap > 1.35 or keeper.finalPassStep:
            return 0
        if team_play.distance(keeper.position, defender.position) < .50:
            return 0
    elif gap > .65 or gap + .18 > keeper_gap:
        return 0
    # Studio can leave an uncontested slow ball to the sole defender
    # already there. Both radios must agree before the defender kicks.
    if (allow_first_touch and gap <= .42 and keeper_gap >= .80
            and defender.reportLag <= .35 and defender.ball.age <= .45
            and team_play.distance(defender.position, defender.ball.position) <= .45
            and hypot(me.ball.velocity.x, me.ball.velocity.y) < .45):
        covering = True
    # A body can briefly leave view during the clearance. Keep a previously
    # accepted execution only while both still report the same near ball.
    if not covering and not (previous == defender.id_ and defender.kicking):
        return 0
    for bid in choice.bids:
        if bid.first == defender.id_:
            choice.player, choice.selectedTime = defender.id_, bid.second
            return defender.id_
    return 0


def contact_owner(choice, agents, me, previous, usable):
    """Prefer a player already at a slow ball over a distant approach bid.

    Compare all candidates with the same local ball, even if our previous
    radio packet did not announce the change yet. Never override two close
    competing claims, a keeper, an interception or a released pass.
    """
    if (not me or not usable or not choice.player or choice.rollingWeight
            or me.keeper or not me.upright or me.lastKicker or me.releasing
            or not me.ball.known or me.disagrees or not 0. <= me.ball.age <= .32
            or hypot(me.ball.velocity.x, me.ball.velocity.y) >= .80):
        return 0
    ball = me.ball.position
    mine = team_play.distance(me.position, ball)
    # A swing foot can hide the ball for seven 60 Hz exposures. An existing
    # local execution may finish its step, never start a kick from that loss.
    shielding = (previous == me.id_ and me.kicking and mine < .52)
    if (me.ball.disappeared or me.ball.age > .23) and not shielding:
        return 0
    bids = {bid.first: bid.second for bid in choice.bids}
    close = []
    for a in agents:
        if a.id_ not in bids or not a.upright or a.disagrees or a.lastKicker or a.releasing:
            continue
        if a.keeper and choice.player == a.id_:
            return 0
        distance = team_play.distance(a.position, ball)
        if distance > 1.10:
            continue
        if a.keeper or a.finalPassStep:
            return 0
        if a is not me and (
            not a.ball.known or a.ball.disappeared or not 0. <= a.reportLag <= .70 or a.ball.age > .80
            or team_play.distance(a.ball.position, ball) > .55
            or hypot(a.ball.velocity.x, a.ball.velocity.y) >= 1.25
        ):
            continue
        close.append((distance, a))
    if not close:
        return 0
    distance, winner = min(close, key=lambda pair: pair[0])
    if distance > .70:
        return 0
    if any(a is not winner and d <= distance + .40 for d, a in close):
        # A 0.6 s radio interval straddles the 0.52 s execution-confidence
        # boundary. Don't take the ball back for the gap between two active
        # reports. This is a yield, never permission to keep our own kick.
        if me.kicking or me.finalPassStep:
            return 0
        winner = next((a for d, a in close
                       if a is not me and a.id_ == previous and a.kicking and a.reportedActive
                       and d <= min(.75, distance + .40) and a.ageAtReport <= .23), None)
        if winner is None:
            return 0
    elif winner is me:
        if not (me.kicking or previous == me.id_ or distance < .48):
            return 0
    elif not (winner.reportedActive or winner.kicking) or winner.ageAtReport > .23:
        return 0
    if winner.id_ != choice.player:
        choice.player, choice.selectedTime = winner.id_, bids[winner.id_]
    return winner.id_


def resolve_claims(choice, agents, me, deceleration, max_age=1.25, *, previous=0):
    """Break ties for one ball only; do not displace a keeper, restart or interception."""
    if not choice.player or choice.rollingWeight or me.lastKicker or me.releasing or not me.upright:
        return
    mine = team_play.distance(me.position, me.ball.position)
    contenders = []
    retain = False
    for a in agents:
        if (
            a.keeper
            or a.lastKicker
            or a.releasing
            or not a.upright
            or a.disagrees
            or not a.ball.known
            or a.ball.disappeared
            or not 0.0 <= a.reportLag <= max_age
            or not 0.0 <= a.ball.age <= 1.5
            or a.ageAtReport > 0.30
            or not (a.reportedActive or a.kicking or (a is me and choice.player == me.id_))
        ):
            continue
        seen = team_play.advanceBall(a.ball.position, a.ball.velocity, a.reportLag, deceleration)
        if team_play.distance(seen, me.ball.position) > 0.70:
            continue
        distance = team_play.distance(a.position, me.ball.position)
        if (
            max(mine, distance) > 1.35
            and team_play.distance(me.position, a.position) > 1.15
            and not converging(me, a)
        ):
            continue
        state = phase(a, distance, choice.player == a.id_)
        # After yielding a shared approach, one exposure can move a 40 cm
        # advantage a few cm either way. Require a clear lead to restart
        # against the same, still active teammate. Never extend our own kick.
        if (a.id_ == previous < me.id_ and a.reportedActive and not me.reportedActive
                and not me.kicking and not me.finalPassStep and .70 <= mine <= 1.35
                and mine + .40 < distance <= mine + .50 and a.reportLag <= .65
                and 0. <= a.ageAtReport <= .23 and a.ball.age <= .80
                and hypot(me.ball.velocity.x, me.ball.velocity.y) < .80
                and hypot(a.ball.velocity.x, a.ball.velocity.y) < .80
                and team_play.distance(seen, me.ball.position) <= .50):
            retain = True
        priority = (
            3
            if state == Phase.COMMITTED
            else 2
            if state == Phase.EXECUTING
            else int(state == Phase.CONTROLLING)
        )
        contenders.append((a.id_, distance, priority))
    if len(contenders) < 2 or not any(pid == choice.player for pid, _, _ in contenders):
        return
    nearest = min(d for _, d, _ in contenders)
    _, winner = min((-priority, pid) for pid, d, priority in contenders if d <= nearest + 0.40)
    if retain and len(contenders) == 2 and winner == me.id_:
        winner = previous
    for bid in choice.bids:
        if bid.first == winner:
            choice.player, choice.selectedTime = winner, bid.second
            return
