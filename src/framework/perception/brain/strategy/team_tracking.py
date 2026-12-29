"""Reference brain_communication.cpp report filtering and teammate tracking.

Times are source/receipt times, never the time a cached report is reread.
See LICENSE and LICENSE.bhuman in this package.
"""

import math

from ._runtime import copy_value
from .strategy import Point, Pose2D, Stamp
from .utils import team_play, team_radio


def accept_report(session, peer, frame, radio, *, packet_key=None):
    mate = session.data.tmStatus[peer.id_ - 1]
    if radio.status.poseValid and (
        abs(radio.pose.x) > frame.pitch.length * 0.5 + 2.0
        or abs(radio.pose.y) > frame.pitch.width * 0.5 + 2.0
    ):
        return False
    if radio.intent.offerTo > 5:
        return False
    if math.hypot(radio.ballVelocity.x, radio.ballVelocity.y) > 8.0:
        radio.ballKnown = radio.ballSeen = False
        radio.ballVelocity = team_play.Point()
    epoch = (frame.team, frame.firstHalf, frame.refereeEpoch, frame.odomKey,
             frame.state, frame.restart, frame.kickingTeam, frame.stopped)
    pending = mate.pending_reference
    retry = pending is not None and packet_key is not None and pending[0] == packet_key
    arrived = peer.receivedNs or frame.monotonicNs - round(peer.lag * 1e9)
    lag = peer.lag
    if retry:
        _, original, stamp, original_epoch = pending
        lag = (frame.monotonicNs - original) * 1e-9
        if (epoch != original_epoch or not 0. <= lag <= session.policy.clock_retry
                or not 0. <= frame.now - stamp <= session.policy.clock_retry
                or (peer.receivedNs and original != peer.receivedNs)
                or (radio.session, radio.sequence) != (mate.radioSequence.session, mate.radioSequence.last)):
            mate.pending_reference = None
            mate.clock_status = "expired"
            return False
        arrived = original
    timing = team_radio.reportTime(
        radio,
        session.referee,
        arrived,
        frame.now - peer.lag if frame.simulation else -1.0,
    )
    if timing.age < 0.0:
        if retry:
            mate.pending_reference = None
            mate.clock_status = "invalid_age"
        return False
    new_session = radio.session != mate.radioSequence.session
    # Sequence and budget advance even when a missing referee reference makes
    # us retain a previous, still-fresh trusted observation.
    if not retry and not mate.radioSequence.accept(radio.session, radio.sequence, radio.sent_ns):
        return False
    if (radio.version == 5 and radio.sent_ns and radio.clockKind in (0, 2)
            and not frame.simulation and radio.alive and radio.status.poseValid
            and team_play.upright(radio.intent)):
        clock_epoch = (epoch, radio.session, radio.origin_epoch)
        if timing.trusted:
            mate.clock.observe(clock_epoch, radio, session.referee, arrived)
        elif (not retry and not frame.stopped and frame.refereeNs > 0
              and 0 <= frame.monotonicNs - frame.refereeNs <= 750_000_000):
            timing = mate.clock.estimate(clock_epoch, radio.sent_ns, arrived, timing)
    else:
        mate.clock.clear()
    if retry and not timing.trusted:
        return False
    mate.pending_reference = None
    mate.sent_ns = radio.sent_ns
    mate.clock_status = "recovered" if retry else timing.clock
    # Store the actual local receipt, not just an 8-bit packet number.
    # An estimated RDT5 offset does not prove a shared GC observation.
    mate.shared_reference = (
        (radio.refereePacket, session.referee.received[radio.refereePacket])
        if timing.clock == "referee" and timing.trusted and radio.alive else None
    )
    # Never retry a withdrawal, a fallen sender or an inferred GC timestamp.
    if (packet_key and not timing.trusted and radio.clockKind == 2 and not frame.simulation
            and arrived > 0 and lag <= session.policy.clock_retry and radio.alive and radio.status.poseValid
            and team_play.upright(radio.intent)):
        mate.pending_reference = (packet_key, arrived, frame.now - lag, epoch)
        mate.clock_status = "pending"
    origin_changed = (not new_session and radio.version == 5 and mate.origin_epoch is not None
                      and mate.origin_epoch != radio.origin_epoch)
    if (not origin_changed and radio.alive and radio.status.poseValid and team_play.upright(radio.intent)
            and team_radio.holdTrustedReport(
                timing, mate.trustedSourceTime, not new_session, session.teamReportAge(mate))):
        # A newer sequence can revoke authority immediately, even if its
        # timestamp cannot yet grant a new one. Do not refresh the old pose.
        mate.waitingForKickoff |= radio.waitingForKickoff
        if radio.intent.readyToken != mate.intent.readyToken:
            mate.intent.readyToken = 0
        if ((radio.intent.offerTo, radio.intent.token, radio.intent.targetX, radio.intent.targetY)
                != (mate.intent.offerTo, mate.intent.token, mate.intent.targetX, mate.intent.targetY)):
            mate.intent.offerTo = mate.intent.token = 0
            mate.intent.tactic &= ~team_play.flightBit
            mate.coordination.passArmed = mate.coordination.passFinalStep = False
            mate.coordination.passOriginValid = False
        # Keeping the token is not permission to keep the previous phase.
        # A sender can abort its final step without withdrawing the offer.
        if not team_play.inFlight(radio.intent):
            mate.intent.tactic &= ~team_play.flightBit
        mate.coordination.passArmed &= radio.status.passArmed
        mate.coordination.passFinalStep &= radio.status.passFinalStep
        mate.coordination.passOriginValid &= radio.status.passOriginValid
        if (not radio.status.restartCommitted
                or (radio.status.restart, radio.status.taker, radio.status.outlet)
                != (mate.coordination.restart, mate.coordination.taker, mate.coordination.outlet)):
            mate.coordination.restartCommitted = False
        if radio.status.ballDisappeared:
            mate.coordination.ballDisappeared = True
            mate.ballLocationKnown = mate.ballDetected = False
        if not radio.active:
            mate.isLead = False
        if not radio.kicking:
            mate.isInVisualKick = False
        return False
    dt = (arrived - mate.receivedNs) * 1e-9 if mate.receivedNs else 100.0
    sim_source = (
        radio.sourceMs * 0.001 if timing.trusted and radio.clockKind == 1 else -1.0
    )
    if sim_source >= 0.0 and mate.simSourceTime >= 0.0:
        dt = sim_source - mate.simSourceTime
    elif timing.trusted and mate.trustedSourceTime:
        dt += mate.ageOnArrival - timing.age
    # RDT4 lacks B-Human's timestampLastJump. A discontinuity much
    # larger than a reachable step invalidates this sender's field ball.
    if new_session:
        mate.pose_jump_until = -math.inf
    elif origin_changed:
        mate.pose_jump_until = frame.now + 1.
        dt = 100.
    elif (timing.trusted and mate.trustedSourceTime and mate.coordination.poseValid
          and radio.status.poseValid and 0. < dt <= 1.
          and math.hypot(radio.pose.x - mate.robotPoseToField.x,
                         radio.pose.y - mate.robotPoseToField.y) > .85 + dt * 1.5):
        mate.pose_jump_until = frame.now + 1.
    old_velocity = mate.walkingVelocity
    predicted = team_play.Point(
        mate.trackedPosition.x + old_velocity.x * max(0.0, min(0.5, dt)),
        mate.trackedPosition.y + old_velocity.y * max(0.0, min(0.5, dt)),
    )
    measured = radio.pose
    tracked, velocity = team_play.Point(measured.x, measured.y), team_play.Point()
    if (
        not new_session
        and timing.trusted
        and mate.trustedSourceTime
        and mate.coordination.poseValid
        and radio.status.poseValid
        and mate.isAlive
        and radio.alive
        and 0.0 < dt < 2.0
        and team_play.distance(measured, predicted) < 0.60
    ):
        tracked = team_play.Point(
            0.75 * measured.x + 0.25 * predicted.x,
            0.75 * measured.y + 0.25 * predicted.y,
        )
        velocity = old_velocity
        if dt > 0.12:
            dx, dy = (
                measured.x - mate.robotPoseToField.x,
                measured.y - mate.robotPoseToField.y,
            )
            velocity = (
                team_play.Point(
                    0.55 * dx / dt + 0.45 * old_velocity.x,
                    0.55 * dy / dt + 0.45 * old_velocity.y,
                )
                if math.hypot(dx, dy) < 1.25 * dt
                else team_play.Point()
            )
    if not timing.trusted:
        radio.intent.offerTo = radio.intent.token = radio.intent.readyToken = 0
        radio.intent.tactic &= ~team_play.flightBit
        radio.status.passArmed = radio.status.passFinalStep = False
        radio.status.passOriginValid = radio.status.restartCommitted = False
        radio.status.restart = radio.status.taker = radio.status.outlet = 0
        radio.ballKnown = radio.ballSeen = radio.active = radio.kicking = False
    mate.origin_epoch = radio.origin_epoch if radio.version == 5 else None
    mate.field_variance = radio.field_variance
    mate.walk_target = radio.walk_target if timing.trusted else None
    mate.walk_speed = radio.walk_speed
    mate.trackedPosition, mate.walkingVelocity = tracked, velocity
    mate.robotPoseToField = Pose2D(measured.x, measured.y, radio.yaw)
    # readPeer decodes an owned, single-use snapshot from immutable bytes.
    # Direct callers may reuse their Snapshot, so isolate those fields.
    if packet_key is not None:
        mate.intent, mate.coordination = radio.intent, radio.status
    else:
        mate.intent, mate.coordination = copy_value(radio.intent), copy_value(radio.status)
    mate.isAlive, mate.isLead = bool(radio.alive), bool(radio.active)
    mate.waitingForKickoff = radio.waitingForKickoff or (
        mate.waitingForKickoff and not timing.trusted and not new_session)
    mate.isInVisualKick, mate.modernRadio = bool(radio.kicking), True
    mate.ballLocationKnown, mate.ballDetected = bool(radio.ballKnown), bool(
        radio.ballSeen
    )
    mate.ballAge = max(0.0, min(8.0, radio.ballAge))
    mate.ballRange, mate.ballConfidence = radio.ballRange, radio.confidence
    mate.ballPosToField = Point(radio.ball.x, radio.ball.y)
    mate.ballVelocity = team_play.Point(radio.ballVelocity.x, radio.ballVelocity.y)
    mate.timeLastCom = Stamp((stamp if retry else frame.now - lag) - timing.age)
    mate.receivedNs, mate.ageOnArrival = arrived, timing.age
    mate.simSourceTime, mate.trustedSourceTime = sim_source, bool(timing.trusted)
    return True
