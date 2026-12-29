"""Python implementation of utils/team_world. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from .._runtime import (
    Record,
    clamp,
    dataclass,
    field,
    math,
)
from . import team_play as _utils_team_play


MAX_BALL_AGE = 2.3
MAX_ROLL_PREDICTION = 1.25


@dataclass
class Status(Record):
    poseValid: bool = False
    mirror: bool = False
    assignedMirror: bool = False
    assignedTactic: int = 0
    restart: int = 0
    taker: int = 0
    outlet: int = 0
    restartCommitted: bool = False
    passOrigin: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    passOriginValid: bool = False
    passArmed: bool = False
    ballDisappeared: bool = False
    passFinalStep: bool = False


@dataclass
class BallReport(Record):
    player: int = 0
    position: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    velocity: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    age: float = 0.0
    lag: float = 0.0
    range_: float = 0.0
    confidence: float = 0.0
    field_variance: float = 0.0


@dataclass
class Ball(Record):
    position: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    velocity: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    age: float = 8.0
    sources: int = 0
    samples: int = 0
    variance: float = 0.
    confidence: float = 0.
    ambiguous: bool = False


def finite(p):
    return math.isfinite(p.x) and math.isfinite(p.y)


def within_ball_horizon(age, speed):
    # Expire by the original observation and the transmitted speed, not
    # residual predicted speed. A cached roll must not reappear at rest.
    return 0. <= age <= (MAX_ROLL_PREDICTION if speed > .05 else MAX_BALL_AGE)


def fuseBall(reports, halfField, deceleration):
    """Propagate once per sender; cluster at the common decision timestamp."""
    candidates = []
    # Only the newest report per jersey can vote. Never give repeated
    # packets the weight of independent cameras.
    latest = {}
    for r in reports:
        if not 1 <= r.player <= 5 or not math.isfinite(r.lag):
            continue
        if r.player not in latest or r.lag < latest[r.player].lag:
            latest[r.player] = r
    for player in sorted(latest):
        r = latest[player]
        speed = math.hypot(r.velocity.x, r.velocity.y)
        if not (finite(r.position) and finite(r.velocity)
                and all(map(math.isfinite, (r.age, r.lag, r.range_, r.confidence)))
                and 0. <= r.lag <= r.age and within_ball_horizon(r.age, speed) and r.range_ >= 0.
                and abs(r.position.x) <= halfField.x + .65 and abs(r.position.y) <= halfField.y + .65):
            continue
        # The wire position is already propagated to send time, not exposure.
        dt = r.lag
        left = max(0., 1. - dt * deceleration / speed) if speed > .05 else 0.
        pos = (r.position if speed <= .05 or dt <= 0.
               else _utils_team_play.advanceBall(r.position, r.velocity, dt, deceleration))
        if abs(pos.x) > halfField.x + .65 or abs(pos.y) > halfField.y + .65:
            continue
        trust = .25 + .75 * clamp(r.confidence / 100., 0., 1.)
        weight = trust / ((1. + 2. * r.age) * (1. + .23 * r.range_))
        if r.field_variance:
            if not math.isfinite(r.field_variance) or not 0. <= r.field_variance <= 1.:
                continue
            # Sender's pose, heading and local measurement variance. RDT4
            # has no such estimate and retains the previous weighting.
            weight /= 1. + r.field_variance / .16
        candidates.append((r, pos, left, weight))

    result = Ball()
    if not candidates:
        return result
    result.samples = len(candidates)
    best, cluster, second = _consensus(candidates)
    # A second, disjoint hypothesis of comparable weight must not send
    # the team charging toward an arbitrary midpoint or jersey number.
    if second >= .85 * best:
        result.ambiguous = True
        return result
    for report, pos, left, weight in cluster:
        result.position.x += weight * pos.x
        result.position.y += weight * pos.y
        result.velocity.x += weight * (report.velocity.x * left)
        result.velocity.y += weight * (report.velocity.y * left)
        result.age = min(result.age, report.age)
    result.sources = len(cluster)
    result.position.x /= best
    result.position.y /= best
    result.velocity.x /= best
    result.velocity.y /= best
    result.variance = sum(w * ((p.x-result.position.x)**2 + (p.y-result.position.y)**2
                               + r.field_variance + (.045 + .025*r.range_ + .12*r.age)**2)
                          for r, p, _, w in cluster) / best
    # Normalised weights cancel age for a lone sender. Apply B-Human's
    # age taper to confidence as well, using our shorter retention limit.
    result.confidence = min(1., sum(w * clamp(r.confidence / 100., 0., 1.)
                                    * (1. - math.tanh(2. * r.age / MAX_BALL_AGE))
                                    for r, _, _, w in cluster) / best
                            / (1. + result.variance)) * (1. - .5 * second / best)
    return result


def _consensus(candidates):
    """Maximum weight mutually consistent group, at most five jerseys."""
    # Usual case: one compact cluster. If A agrees with B and B with C
    # but A and C disagree, do not merge all three through bridge B.
    conflicts = []
    for i, (a, p, _, _) in enumerate(candidates):
        for j in range(i):
            b, q, _, _ = candidates[j]
            if _utils_team_play.distance(p, q) > .64 + .045 * max(a.range_, b.range_):
                conflicts.append((1 << i) | (1 << j))
    if not conflicts:
        return sum(c[3] for c in candidates), candidates, 0.
    groups = []
    for mask in range(1, 1 << len(candidates)):
        if any(mask & pair == pair for pair in conflicts):
            continue
        score = sum(c[3] for i, c in enumerate(candidates) if mask & (1 << i))
        groups.append((score, mask))
    best, chosen = max(groups, key=lambda pair: pair[0])
    second = max((score for score, mask in groups if not mask & chosen), default=0.)
    return best, [c for i, c in enumerate(candidates) if chosen & (1 << i)], second


class Vote(Record):

    def __init__(self, size):
        self.count = [0] * size
        self.first = [2147483647] * size

    def add(self, player, choice):
        if choice < 0 or int(choice) >= len(self.count):
            return
        self.count[choice] += 1
        self.first[choice] = min(self.first[choice], player)

    def winner(self, fallback):
        best = fallback
        i = 0
        while i < len(self.count):
            if self.count[i] > self.count[best] or (
                self.count[i] == self.count[best] and self.first[i] < self.first[best]
            ):
                best = int(i)
            i += 1
        return best


Vote_add = Vote.add
Vote_winner = Vote.winner


@dataclass
class Tactic(Record):
    proposal: int = 1
    pending: int = 0
    since: float = 0.0

    def update(self, players, ballKnown, x, halfLength, now, *, studio=False):
        # B-Human s5v5 transitions between t211 and t121 at +/-1 m.
        # There is no transition from t121 to t112 in normal play.
        threshold = 1.0 if studio else halfLength * 0.15
        next_ = self.proposal
        delay = 1.5
        if players < 3:
            next_ = 1
            delay = 0.0
        elif self.proposal == 3 and (players < 4 or studio):
            next_ = 2
            delay = 0.0
        elif ballKnown:
            if self.proposal == 1 and x > threshold:
                next_ = 2
            if self.proposal == 2 and x < -threshold:
                next_ = 1
            if not studio and self.proposal == 2 and players >= 4 and (x > halfLength * 0.52):
                next_ = 3
                delay = 2.0
            if self.proposal == 3 and x < halfLength * 0.24:
                next_ = 1 if x < -halfLength * 0.15 else 2
        if next_ == self.proposal:
            self.pending = 0
            return self.proposal
        if self.pending != next_ or now < self.since:
            self.pending = next_
            self.since = now
        if now - self.since >= delay:
            self.proposal = next_
            self.pending = 0
        return self.proposal


Tactic_update = Tactic.update
