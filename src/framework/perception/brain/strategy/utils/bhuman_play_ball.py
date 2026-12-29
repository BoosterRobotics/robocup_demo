"""Python implementation of utils/bhuman_play_ball. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from .._runtime import Record, copy_value, dataclass, field
from .play_ball import duel as _utils_play_ball_duel
from .play_ball import geometry as _utils_play_ball_geometry
from .play_ball import passing as _utils_play_ball_passing
from .play_ball import shot as _utils_play_ball_shot
from .play_ball import types as _utils_play_ball_types
from . import team_play as _utils_team_play


@dataclass
class Candidate(Record):
    id_: int = 0
    range_: float = 0.0
    value: float = 0.0
    penalty: float = 0.0
    pass_: _utils_play_ball_passing.Pass = field(
        default_factory=lambda: _utils_play_ball_passing.Pass()
    )
    state: object = None


@dataclass
class Choice(Record):
    receiver: int = 0
    shot: float = 0.0
    alternative: float = 0.0
    value: float = 0.0
    directShotPriority: bool = False
    pass_: _utils_play_ball_passing.Pass = field(
        default_factory=lambda: _utils_play_ball_passing.Pass()
    )
    action: object = field(default_factory=lambda: Choice_Action_shoot)
    candidates: list = field(default_factory=lambda: [])


Choice_Action_shoot = 0
Choice_Action_passTo = 1
Choice_Action_clear = 2
Choice_Action_dribbleTo = 3


@dataclass
class ApproachOpening(Record):
    since: float = -1.
    seen: float = -1.
    heading: float = 0.

    def ready(self, now, seen, heading, *, delay, tolerance):
        """Confirm a new sector on another exposure while still walking."""
        if heading is None:
            self.since = -1.
            return False
        if (self.since < 0. or now < self.since
                or abs(_utils_team_play.angle(heading - self.heading)) > tolerance * _utils_play_ball_types.degree):
            self.since, self.seen, self.heading = now, seen, heading
        return now - self.since >= delay and seen > self.seen


@dataclass
class PlayBall(Record):
    lastReceiver: int = 0
    clearBias: float = 0.0
    lastPressure: float = -1.
    lastChallenge: float = -1.
    outgoingAt: float = -1.
    # KickAtGoalEvaluation runs even if the role ultimately requests a
    # clearance, pass or duel. Its incumbent is the last valid evaluation.
    lastGoal: _utils_play_ball_types.Kick | None = None
    lastGoalAt: float = -1.
    shotOpening: ApproachOpening = field(default_factory=ApproachOpening)
    clearOpening: ApproachOpening = field(default_factory=ApproachOpening)
    duelPass: _utils_play_ball_duel.DuelPassRequest = field(
        default_factory=lambda: _utils_play_ball_duel.DuelPassRequest()
    )
    duelPose: _utils_play_ball_duel.DuelPose = field(
        default_factory=lambda: _utils_play_ball_duel.DuelPose()
    )

    def choose(
        self,
        ball,
        passBase,
        ballRange,
        f,
        mates,
        opponents,
        goalValid,
        dribble,
        keeper,
        clearTarget,
        allowDirect=True,
        executable=(),
        *,
        narrow_window=False,
        opening_wing=False,
        build_up=False,
    ):
        ball = copy_value(ball)
        passBase = copy_value(passBase)
        f = copy_value(f)
        dribble = copy_value(dribble)
        c = Choice()
        shootThreshold = 0.5
        riskyShootThreshold = 0.3
        minRating = 0.01

        def shoot():
            self.lastReceiver = -1
            c.action = Choice_Action_shoot
            c.directShotPriority = True
            return c

        penalty = 0.8 - 0.7 * _utils_play_ball_geometry.scale(ballRange, 0.2, 0.3)
        c.shot = (
            _utils_play_ball_shot.goalRating(ball, f, opponents, False)
            if goalValid
            else 0.0
        )
        c.alternative = c.shot if allowDirect else minRating
        if narrow_window:
            # The physical shot sector includes the ball and the keeper's reach.
            # Compare an executable square pass before committing to a sliver.
            c.alternative = min(.20, c.alternative)
        priority = False
        if allowDirect and not narrow_window:
            if c.alternative <= shootThreshold and not keeper:
                afterDribble = 0.5 * (
                    c.shot
                    + _utils_play_ball_shot.goalRating(dribble, f, opponents, False)
                ) - (penalty if self.lastReceiver > 0 else 0.0)
                c.alternative = max(c.alternative, afterDribble)
            priority = c.alternative > shootThreshold
            if priority and not build_up:
                return shoot()
        if self.lastReceiver > 0 and not priority:
            c.alternative -= penalty
        c.value = c.alternative
        # The release config uses maxSearchDepth=1: evaluate only the
        # receiver's shot (with distance), and prune by the current score.
        for m in mates:
            if m.id_ <= 0 or m.keeper or (not m.available):
                continue
            h = 0.3 if m.id_ == self.lastReceiver else 0.0
            range_ = _utils_team_play.distance(passBase, m.position)
            switchPenalty = (
                penalty if self.lastReceiver > 0 and m.id_ != self.lastReceiver else 0.0
            )
            # PlayBall::findPassTarget applies the nominal teammate range,
            # not the physically reachable length of the eventual kick.
            inside = opening_wing and abs(m.position.y) < abs(ball.y) - .5
            forward = build_up and bool(executable) and m.position.x >= ball.x + 1.
            if priority and not forward:
                continue
            minimum = 1.5 if inside or narrow_window or forward else 3.
            if range_ < minimum - h or range_ > 20.0 + h:
                c.candidates.append(
                    Candidate(
                        m.id_,
                        range_,
                        0.0,
                        switchPenalty,
                        _utils_play_ball_passing.Pass(),
                        "range",
                    )
                )
                continue
            if executable:
                delivery = executable(m)
                p = copy_value(delivery.target)
                rating = (
                    _utils_play_ball_passing.passRating(ball, p, f, opponents)
                    * delivery.race
                    if delivery.valid()
                    else 0.0
                )
                # A viable execution point is required by our transport.
                # Like PlayBall, evaluate the following shot at the mate's
                # position; a shifted pass target is not another shooter.
                value = (
                    rating
                    * _utils_play_ball_shot.goalRating(m.position, f, opponents, True)
                    * _utils_play_ball_shot.opponentRating(m.position, f)
                    - switchPenalty
                    if delivery.valid()
                    else 0.0
                )
                if opening_wing and abs(p.y) > abs(ball.y):
                    value *= .5
                # Discount only the competing long shot, never the lane or
                # receiver checks. A failed delivery retains the normal fallback.
                advance = (forward and range_ >= 1.5 and p.x >= ball.x + 1.
                           and delivery.race >= .75)
                threshold = min(.20, c.alternative) if advance else c.alternative
                incumbent = threshold if advance and not c.receiver else c.value
                pass_ = _utils_play_ball_passing.Pass(
                    copy_value(p), rating, bool(delivery.valid())
                )
                c.candidates.append(
                    Candidate(
                        m.id_,
                        range_,
                        value,
                        switchPenalty,
                        copy_value(pass_),
                        _utils_play_ball_passing.passRejectName(delivery.reject),
                    )
                )
                if (
                    delivery.valid()
                    and (advance or not priority and (not forward or range_ >= 3. - h))
                    and rating >= incumbent
                    and value > incumbent
                    and (value > threshold * (1.25 if narrow_window or advance else 2.0))
                ):
                    c.value = value
                    c.receiver = m.id_
                    c.pass_ = copy_value(pass_)
                continue
            pass_ = _utils_play_ball_passing.evaluate(
                passBase, m.position, m.id_, f, mates, opponents
            )
            rating = pass_.rating if pass_.free else 0.0
            value = (
                0.0
                if rating < c.value
                else rating
                * _utils_play_ball_shot.goalRating(m.position, f, opponents, True)
                * _utils_play_ball_shot.opponentRating(m.position, f)
                - switchPenalty
            )
            c.candidates.append(
                Candidate(
                    m.id_,
                    range_,
                    value,
                    switchPenalty,
                    copy_value(pass_),
                    "open" if pass_.free else "blocked",
                )
            )
            if rating >= c.value and value > c.value and (value > c.alternative * 2.0):
                c.value = value
                c.receiver = m.id_
                c.pass_ = copy_value(pass_)
        if c.receiver:
            self.lastReceiver = c.receiver
            c.action = Choice_Action_passTo
            return c
        if priority:
            return shoot()
        # The release never sets lastPassTargetTimestamp when selecting a
        # pass. Its 1 s config therefore does not retain a rejected pass
        # during a match. Keep the per-frame decision penalty instead.
        self.lastReceiver = -1
        if allowDirect and c.alternative >= riskyShootThreshold:
            return c
        clearance = clearTarget()
        clearRating = clearance.rating if clearance.rating >= 0.0 else 0.0
        if allowDirect:
            self.lastReceiver = -1 if c.value > minRating else 0
            currentShot = c.shot if goalValid else _utils_play_ball_shot.goalRating(ball, f, opponents, False)
            if currentShot >= clearRating + self.clearBias:
                return c
        if c.alternative > clearRating + self.clearBias or clearance.rating < 0.0:
            if keeper and clearance.rating >= 0.0:
                c.action = Choice_Action_clear
                return c
            self.clearBias = -0.05
            c.action = Choice_Action_shoot if allowDirect else Choice_Action_dribbleTo
            return c
        self.clearBias = 0.05
        c.action = Choice_Action_clear
        return c


PlayBall_choose = PlayBall.choose
