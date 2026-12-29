"""Python implementation of utils/opening_pass. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations
from .._runtime import (
    Record,
    clamp,
    copy_value,
    dataclass,
    deref,
    divide,
    field,
    iter_begin,
    iter_end,
    lower_bound,
    replace,
    sort_range,
)
from ..robocup_common import ball_speed as _robocup_common_ball_speed
from . import team_play as _utils_team_play


def reservedToken(token):
    return bool(token >= 116 and token < 127)


def tokenForScore(conceded):
    return 116 + (conceded + 4) % 11


@dataclass
class Opening(Record):
    phase_: object = field(default_factory=lambda: Opening_Phase_idle)
    firstPending_: bool = True
    goalPending_: bool = False
    lastOpponentScore_: int = -1
    token_: int = 0

    def referee(
        self,
        state,
        regulation,
        noSetPlay,
        firstHalf,
        own,
        ownScore,
        opponentScore,
        stopped,
    ):
        scoreless = bool(ownScore == 0 and opponentScore == 0)
        if state == Opening_State_initial and regulation and firstHalf and scoreless:
            replace(self, Opening())
            self.lastOpponentScore_ = 0
            return False
        conceded = bool(
            regulation
            and self.lastOpponentScore_ >= 0
            and (opponentScore > self.lastOpponentScore_)
        )
        if regulation:
            self.lastOpponentScore_ = max(self.lastOpponentScore_, opponentScore)
        if conceded:
            self.goalPending_ = True
        if not firstHalf or not scoreless:
            self.firstPending_ = False
        if state == Opening_State_initial or state == Opening_State_finished:
            self.goalPending_ = False
            self.firstPending_ = self.goalPending_
        if not regulation or not noSetPlay:
            self.phase_ = Opening_Phase_idle
            return False
        if state == Opening_State_ready or state == Opening_State_set:
            if self.phase_ == Opening_Phase_setup and own and (not conceded):
                return False
            self.phase_ = Opening_Phase_idle
            if not own:
                self.goalPending_ = False
                return False
            if not self.firstPending_ and (not self.goalPending_):
                return False
            self.goalPending_ = False
            self.firstPending_ = self.goalPending_
            self.token_ = tokenForScore(opponentScore)
            self.phase_ = Opening_Phase_setup
            return True
        if state == Opening_State_play:
            self.firstPending_ = False
            if (
                not stopped
                and (not conceded)
                and (
                    self.phase_ == Opening_Phase_play
                    or (self.phase_ == Opening_Phase_setup and own)
                )
            ):
                self.phase_ = Opening_Phase_play
                # kicking team can become unassigned at Ball Free
                return False
            # Preserve a prepared pass while the referee temporarily holds PLAY.
            if (
                self.phase_ == Opening_Phase_setup
                and stopped
                and own
                and (not conceded)
            ):
                return False
        self.phase_ = Opening_Phase_idle
        return False

    def preparing(self, own):
        return bool(own and self.phase_ == Opening_Phase_setup)

    def playing(self):
        return bool(self.phase_ == Opening_Phase_play)

    def token(self):
        return self.token_


Opening_State_initial = 0
Opening_State_ready = 1
Opening_State_set = 2
Opening_State_play = 3
Opening_State_finished = 4
Opening_referee = Opening.referee
Opening_preparing = Opening.preparing
Opening_playing = Opening.playing
Opening_token = Opening.token
Opening_Phase_idle = 0
Opening_Phase_setup = 1
Opening_Phase_play = 2
TargetSource_measured = 0
TargetSource_assignedSlot = 1


@dataclass
class Target(Record):
    point: _utils_team_play.Point = field(
        default_factory=lambda: _utils_team_play.Point()
    )
    source: int = 0


def assignSlots(roster):
    ordered = copy_value(roster)
    sort_range(iter_begin(ordered), iter_end(ordered))
    slots = []
    None
    for player in roster:
        slots.append(
            int(
                lower_bound(iter_begin(ordered), iter_end(ordered), player)
                - iter_begin(ordered)
            )
        )
    return copy_value(slots)


def passTarget(ball, slot, teammate, elapsed):
    ball = copy_value(ball)
    slot = copy_value(slot)
    reportedOnSide = bool(
        teammate
        and teammate.y * slot.y > 0.0
        and (_utils_team_play.distance(deref(teammate), slot) < 1.0)
    )
    # Wait for fresh localization first. If no trusted pose comes in, the
    # receiver still owns the assigned wide slot and can move to it. Give a
    # teammate positively observed out of position more time to get there.
    if not reportedOnSide and elapsed < (2.2 if teammate else 0.8):
        return None
    receivingPose = copy_value(deref(teammate) if reportedOnSide else slot)
    distance = _utils_team_play.distance(ball, receivingPose)
    if distance < 0.65:
        return None
    feet = _utils_team_play.Point(
        receivingPose.x + divide(0.16 * (ball.x - receivingPose.x), distance),
        receivingPose.y + divide(0.16 * (ball.y - receivingPose.y), distance),
    )
    return Target(
        _utils_team_play.Point(
            divide(_utils_team_play.coordinate(feet.x), 8.0),
            divide(_utils_team_play.coordinate(feet.y), 8.0),
        ),
        TargetSource_measured if reportedOnSide else TargetSource_assignedSlot,
    )


def keepReceiverInSlot(slot, freshBall, elapsed):
    slot = copy_value(slot)
    if elapsed >= 4.5:
        return False
    if not freshBall:
        return True
    lateral = freshBall.y * (1.0 if slot.y >= 0.0 else -1.0)
    # After a missed offer, stay on the agreed side while a centre or lateral
    # ball can still arrive. A fresh ball in the other channel ends the hold.
    return bool(lateral >= -0.55 and abs(freshBall.x - slot.x) <= 1.6)


def rollLength(
    from_, target, clearance, decay=_robocup_common_ball_speed.nativeBallDeceleration, *, cushion=False,
    studioScale=None,
):
    from_ = copy_value(from_)
    target = copy_value(target)
    # Give the receiver a slow ball to stop. On a contested lane allow a
    # little extra arrival speed; do not use the long-pass 10 m minimum.
    arrival = 0.65 + 0.2 * clamp(divide(0.9 - clearance, 0.55), 0.0, 1.0)
    if cushion:
        # A clear centre pass should roll only ~0.34 m past the feet.
        reduction = .20 if studioScale is None else max(0., .65 - .45 * studioScale)
        arrival -= reduction * clamp((clearance - .55) / .35, 0., 1.)
    # The short just-hit action loses speed at contact and while the ball
    # gets rolling. Budget that loss for the opener only; report the final
    # model request in the existing m/s contract.
    distance = _utils_team_play.distance(from_, target)
    return divide(
        2.0 * decay * distance + arrival * arrival,
        2.0 * _robocup_common_ball_speed.nativeBallDeceleration,
    )
