"""Join cached reports to a frame and prepare the outgoing RDT packet."""

import math

from . import strategy, studio_support
from ._runtime import copy_value, lround
from .match_frame import Action_walk, Frame, Peer
from .team_tracking import accept_report
from .utils import team_play, team_radio, team_world


def _legacy_status(peer: Peer, frame: Frame):
    mate = strategy.TMStatus()
    mate.timeLastCom = strategy.Stamp(frame.now - peer.lag)
    mate.isAlive = bool(peer.available)
    if not peer.available:
        mate.modernRadio = True
        mate.intent.capability = team_play.protocol
        mate.intent.tactic = team_play.status(0, -1, False)
    mate.coordination.poseValid = mate.isAlive
    mate.robotPoseToField = strategy.Pose2D(peer.x, peer.y, 0.)
    mate.trackedPosition = team_play.Point(peer.x, peer.y)
    mate.isLead = peer.role == 0
    mate.ballDetected = mate.ballLocationKnown = bool(peer.seesBall)
    mate.ballPosToField = strategy.Point(peer.bx, peer.by)
    mate.ballRange = math.hypot(peer.x - peer.bx, peer.y - peer.by)
    mate.ballAge = 0. if peer.seesBall else 8.
    return mate


def readPeer(session, peer: Peer, peers: list[int], frame: Frame):
    player = peer.id_
    if (not 1 <= player <= 5 or player == frame.self_id
            or not frame.roster & (1 << player) or not 0. <= peer.lag < 5.):
        return
    index = player - 1
    session._validity.pop(index, None)
    mate = session.data.tmStatus[index]
    if peer.packet and peer.packet[0]:
        # The UDP service can supply the same immutable datagram for many
        # ticks. Reuse only accepted bytes, never a mutable decoded report.
        packet = bytes(peer.packet)
        cache_key = frame.team, packet
        if cache_key != mate.last_packet or mate.pending_reference:
            size = team_radio.previousPacketSize if packet[3:4] == b"\x03" else len(packet)
            report = team_radio.Snapshot()
            if (not team_radio.decode(packet, size, report)
                    or report.team != frame.team or report.player != player):
                return
            if accept_report(session, peer, frame, report, packet_key=cache_key):
                mate.last_packet = cache_key
    else:
        mate = _legacy_status(peer, frame)
        session.data.tmStatus[index] = mate
    # Expiry is checked even for a cache hit. Do not refresh timeLastCom.
    if mate.isAlive and mate.coordination.poseValid and 0. <= session.msecsSince(mate.timeLastCom) < 5000.:
        peers.append(index)


def _pass_reference(session, frame, intent):
    """Use a clock the other end demonstrably has, without extending its lifetime."""
    if frame.simulation or frame.stopped or frame.limited:
        return None
    incoming = session.incomingPass_
    if intent.offerTo and intent.token:
        number = intent.offerTo
    elif incoming.token and team_play.acknowledged(intent) == incoming.token:
        number = incoming.sender
    else:
        return None
    if not 1 <= number <= len(session.data.tmStatus):
        return None
    peer = session.data.tmStatus[number - 1]
    if (not peer.shared_reference or not peer.trustedSourceTime or not peer.isAlive
            or not 0. <= session.teamReportAge(peer) <= session.policy.receiver_age):
        return None
    packet, stamp = peer.shared_reference
    if session.referee.received[packet] != stamp:
        return None
    age = session.referee.elapsed(packet, frame.monotonicNs)
    if 0. <= age <= 2000.:
        return packet, age
    return None


def _claim_reference(session, frame):
    """Find a recent GC anchor seen by several receivers of a striker update."""
    if (frame.simulation or frame.stopped or frame.limited or frame.state != 3
            or not (session.data.tmImLead or session.data.sentTeamLead)):
        return None
    votes = {}
    for player, mate in enumerate(session.data.tmStatus, 1):
        if (not mate.shared_reference or not mate.isAlive or not mate.trustedSourceTime
                or player == frame.self_id
                or not frame.roster & (1 << player)
                or not 0. <= session.teamReportAge(mate) <= 1.):
            continue
        packet, stamp = mate.shared_reference
        if (session.referee.received[packet] != stamp
                or not 0 <= frame.monotonicNs - stamp <= 1_250_000_000):
            continue
        votes[packet] = votes.get(packet, 0) + 1
    if not votes:
        return None
    # Don't rotate away from a reference confirmed by every intended
    # receiver, e.g. the only other robot still on the field. Otherwise
    # alternate anchors for peers that may have missed the previous one.
    recipients = (frame.roster & ~(1 << frame.self_id)).bit_count()
    if votes.get(session.lastClockPacket, 0) < recipients:
        votes.pop(session.lastClockPacket, None)
        if not votes:
            return None
    packet = max(votes, key=lambda n: (votes[n], session.referee.received[n]))
    return packet, session.referee.elapsed(packet, frame.monotonicNs)


def _whistle_reference(session, frame):
    # Never timestamp a retry against a packet newer than the detection.
    # Start with an anchor confirmed by the most peers, breaking ties by
    # recency. Always rotate on a retry if there is a second valid anchor.
    shared = [mate.shared_reference for player, mate in enumerate(session.data.tmStatus, 1)
              if player != frame.self_id and frame.roster & (1 << player)
              and mate.isAlive and mate.trustedSourceTime and 0. <= session.teamReportAge(mate) <= 1.]

    def rank(ref):
        return ref[0] == session.lastWhistlePacket, -shared.count(ref), -ref[1]

    for packet, stamp in sorted(frame.whistleAnchors, key=rank):
        if session.referee.received[packet] == stamp:
            elapsed = session.referee.elapsed(packet, frame.monotonicNs)
            if elapsed >= 0.:
                return packet, elapsed
    return None


def outgoing_packet(session, frame: Frame, decision=None) -> list[int]:
    intent, prior = session.data.teamIntent, session.data.sentTeamIntent
    repeat = ((intent.offerTo and intent.offerTo == prior.offerTo and intent.token == prior.token)
              or (intent.readyToken and intent.readyToken == prior.readyToken)
              or (session.data.teamCoordination.restart and
                  session.data.teamCoordination.restart == session.data.sentTeamCoordination.restart))
    # Carry a different, actually observed GC anchor when a nearby striker
    # repeats a claim or yields. Otherwise losing one GC packet can invalidate
    # both reports at a receiver even if both UDP datagrams were delivered.
    repeat = repeat or (frame.state == 3 and (session.data.tmImLead or session.data.sentTeamLead))
    whistle_reference = _whistle_reference(session, frame) if frame.whistleAnchors else None
    reference = whistle_reference or _pass_reference(session, frame, intent) or _claim_reference(session, frame)
    packet, elapsed = reference or session.referee.reference(
        frame.packetNumber, frame.monotonicNs, session.lastClockPacket if repeat and not frame.simulation else None)
    session.outgoing.clockKind = 1 if frame.simulation else 2 if elapsed >= 0.0 else 0
    session.outgoing.refereePacket = packet
    session.outgoing.sourceMs = (
        lround(frame.now * 1000.0) & 4294967295
        if frame.simulation
        else lround(elapsed) if elapsed >= 0.0 else 0
    )
    session.outgoing.session = session.session
    session.outgoing.sequence = session.sequence
    session.outgoing.team = frame.team
    session.outgoing.player = frame.self_id
    session.outgoing.alive = bool(session.data.tmImAlive)
    # A visual controller may still report execution during cancellation.
    # Withhold both claims immediately, but preserve official set-play roles.
    out_of_play = (frame.ballOut and frame.state == 3 and frame.kickingTeam == 255
                   and not frame.restart and not frame.penalty and not frame.shootout)
    session.outgoing.active = session.data.tmImLead and not out_of_play
    session.outgoing.keeper = bool(frame.self_id == frame.keeper)
    session.outgoing.kicking = session.data.tmImInVisualKick and not out_of_play
    session.outgoing.pose = team_play.Point(frame.pose.x, frame.pose.y)
    session.outgoing.yaw = team_play.angle(frame.pose.theta)
    session.outgoing.ball = team_play.Point(frame.bx, frame.by)
    session.outgoing.ballVelocity = team_play.Point(frame.vx, frame.vy)
    session.outgoing.ballKnown = bool(frame.known and not frame.ballOut)
    session.outgoing.ballSeen = bool(frame.detected and not frame.ballOut)
    session.outgoing.ballAge = frame.age
    session.outgoing.ballRange = math.hypot(frame.rx, frame.ry)
    session.outgoing.confidence = frame.confidence
    session.outgoing.timeToBall = session.data.tmMyCost
    session.outgoing.intent = copy_value(session.data.teamIntent)
    session.outgoing.status = copy_value(session.data.teamCoordination)
    session.outgoing.status.poseValid = bool(session.data.tmImAlive)
    session.outgoing.status.ballDisappeared = bool(
        session.ballVisibility_.disappeared()
    )
    if not frame.motionReady or not frame.perceptionReady or frame.stopped or frame.limited:
        session.outgoing.kicking = False
        session.outgoing.alive = session.outgoing.active = False
        session.outgoing.ballKnown = session.outgoing.ballSeen = False
        session.outgoing.intent = team_play.Intent(capability=team_play.protocol)
        session.outgoing.status = team_world.Status()
    out = session.outgoing
    if session.config.studioTactics and decision is not None:
        studio_support.nominate(session, frame, decision, out)
    kickoff = (out.alive and not frame.shootout
               and not frame.penalty and not frame.restart and 0 < frame.kickingTeam < 255)
    out.whistle = kickoff and not frame.simulation and frame.state == 3 and frame.whistle and frame.upright
    out.strongWhistle = out.whistle and whistle_reference is not None
    # Another player may already have visual proof that the opponent
    # kicked. Until we have it too, we cannot win their pursuit auction.
    out.waitingForKickoff = kickoff and not out.whistle and (
        frame.state == 2 or (frame.state == 3 and frame.kickingTeam != frame.team and frame.secondary > 0))
    out.version = session.policy.radio_version
    out.walk_target, out.walk_speed = None, 0.
    out.sent_ns = out.origin_epoch = 0
    out.field_variance = 0.
    if out.version == 5:
        out.sent_ns = frame.monotonicNs
        out.origin_epoch = session.origin_epoch
        if out.alive and decision and decision.action == Action_walk and decision.paced:
            out.walk_target = (decision.target.x, decision.target.y)
            out.walk_speed = math.hypot(decision.velocity.vx, decision.velocity.vy)
        out.field_variance = max(0., frame.ballVariance + frame.poseVariance
                                 + out.ballRange ** 2 * frame.yawVariance)
    return team_radio.encode(out)
