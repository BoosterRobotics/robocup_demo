"""Keep a disputed distant body projection out of local play."""

from dataclasses import dataclass, replace
import math

from .utils import team_play


@dataclass
class LocalConfirmation:
    position: tuple[float, float]
    odometry: bool
    first: float
    last: float
    count: int = 1

    @property
    def confirmed(self):
        return self.count >= 3 and self.last - self.first >= .12


def _confirmed_locally(session, frame, seen):
    """A teammate cannot veto a new sequence of consistent local sightings."""
    candidate = session.local_confirmation
    if candidate and abs(seen - candidate.last) <= 1e-6:
        return candidate.confirmed
    if not frame.detected or frame.confidence < 70.:
        session.local_confirmation = None
        return False
    odometry = frame.odomBall is not None
    position = frame.odomBall if odometry else (frame.bx, frame.by)
    if (candidate is None or odometry != candidate.odometry
            or not .015 <= seen - candidate.last <= .15
            or math.dist(candidate.position, position) > .20):
        session.local_confirmation = LocalConfirmation(position, odometry, seen, seen)
        return False
    candidate.last = seen
    candidate.count += 1
    return candidate.confirmed


def _credible_conflict(session, frame, peers, distance):
    """Only direct camera reports can veto a weak local acquisition.

    The fused team ball can include our own last broadcast. Never count
    that as independent support, or let a missing clock cast a vote.
    """
    conflict = False
    for index in peers:
        mate = session.data.tmStatus[index]
        if not (mate.modernRadio and mate.ballDetected and session.world.accepts_report_ball(mate)
                and session.peer_quality(index).receiver and mate.ballConfidence >= 85.
                and mate.field_variance <= .16 and 0. <= mate.ballAge <= .18
                and session.teamReportAge(mate) + mate.ballAge <= .50):
            continue
        p = mate.ballPosToField
        if not (abs(p.x) <= frame.pitch.length / 2 and abs(p.y) <= frame.pitch.width / 2
                and abs(team_play.distance(p, mate.robotPoseToField) - mate.ballRange) <= .25):
            continue
        separation = math.hypot(p.x - frame.bx, p.y - frame.by)
        if separation < 1.:
            return False  # Another camera corroborates this local observation.
        if math.hypot(mate.ballVelocity.x, mate.ballVelocity.y) > .55:
            continue
        # A ball at another player's feet is better constrained than a far
        # return. For a mid-range witness require much stronger separation.
        if ((mate.ballRange <= 1.25 and separation > 3.)
                or (mate.ballRange <= min(3.5, distance - .25) and separation > 5.
                    and frame.confidence < 80. and mate.ballConfidence >= 88.)):
            conflict = True
    return conflict


def filter_local_ball(session, frame, obstacles, peers):
    """Do not change the native track or turn team evidence into a kick."""
    # A direct Studio sighting is ground truth inside this player's field of view.
    # Only a retained estimate can be disputed, never a fresh exposure.
    if session.config.studioTactics and frame.detected:
        return frame
    if (not session.config.observationTactics or not frame.known or frame.state != 3
            or frame.stopped or frame.restart or frame.shootout or frame.penalty
            or not frame.localized or not frame.upright or frame.poseJump or frame.limited
            or session.data.isKickingOff or session.data.isOpponentKickingOff):
        return frame
    seen = frame.now - frame.age
    # Reusing the same camera exposure is not a reacquisition, even if
    # the corroborating packet or the body track has expired in between.
    if abs(seen - session.rejected_ball_stamp) > 1e-6:
        distance = math.hypot(frame.rx, frame.ry)
        if (not peers or not frame.ballUsable or not 0. <= frame.age <= .23
                or not 0. < frame.confidence < 85. or distance < 2.5
                or math.hypot(frame.vx, frame.vy) > .30):
            return frame
        if not any(not o.post and not o.fallen and 0. <= o.age <= .20
                   and o.confidence >= 70. and not o.expected_misses
                   and math.hypot(o.x-frame.bx, o.y-frame.by) < .36 for o in obstacles):
            return frame
        # Preserve a locally established trajectory, especially a real ball
        # just trapped by a player. Only suppress a sudden new acquisition.
        for row in reversed(session.world.history):
            if seen - row.stamp > .60:
                break
            local = row.local_ball
            if (local and .08 <= seen - local.seen <= .60
                    and abs(local.seen - session.rejected_ball_stamp) > 1e-6
                    and math.hypot(local.x - frame.bx, local.y - frame.by) < .65):
                return frame
        if not _credible_conflict(session, frame, peers, distance):
            return frame
        if _confirmed_locally(session, frame, seen):
            return frame
        session.rejected_ball_stamp = seen
    # Preserve a reported out for this tick. An unknown sighting cannot
    # establish, extend or clear the two-exposure re-entry latch.
    return replace(frame, known=False, detected=False, ballUsable=False, age=8.,
                   vx=0., vy=0., confidence=0., flightSample=None, odomBall=None)
