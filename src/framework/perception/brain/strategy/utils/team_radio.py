"""Python implementation of utils/team_radio. See LICENSE and LICENSE.bhuman."""

from __future__ import annotations

from collections import deque
from struct import Struct, unpack_from

from .._runtime import (
    Iterator,
    Record,
    clamp,
    dataclass,
    divide,
    field,
    lround,
    math,
    replace,
    signed,
)
from . import team_play, team_world


@dataclass
class Snapshot(Record):
    session: int = 0
    sequence: int = 0
    sourceMs: int = 0
    clockKind: int = 0
    refereePacket: int = 0
    team: int = 0
    player: int = 0
    alive: bool = False
    active: bool = False
    keeper: bool = False
    kicking: bool = False
    ballKnown: bool = False
    ballSeen: bool = False
    pose: team_play.Point = field(
        default_factory=lambda: team_play.Point()
    )
    ball: team_play.Point = field(
        default_factory=lambda: team_play.Point()
    )
    ballVelocity: team_play.Point = field(
        default_factory=lambda: team_play.Point()
    )
    yaw: float = 0.0
    ballAge: float = 8.0
    ballRange: float = 0.0
    confidence: float = 0.0
    timeToBall: float = 99.0
    intent: team_play.Intent = field(
        default_factory=lambda: team_play.Intent()
    )
    status: team_world.Status = field(
        default_factory=lambda: team_world.Status()
    )
    version: int = 4
    sent_ns: int = 0
    walk_target: tuple[float, float] | None = None
    walk_speed: float = 0.
    field_variance: float = 0.
    origin_epoch: int = 0
    whistle: bool = False  # Local confirmation only; never relay a received vote.
    strongWhistle: bool = False
    waitingForKickoff: bool = False


# RDT4 appends a six-byte clock reference to the RDT3 layout.
# Little endian with no native padding; the nine signed metrics are
# pose (cm, cm, mrad), ball (cm), velocity (cm/s), age (ms) and range (cm).
_BODY = "4sII3B9hBh11B2h"
_V3 = Struct("<" + _BODY)
_V4 = Struct("<" + _BODY + "IBB")
# Optional RDT5: sender monotonic time, target (cm), speed (cm/s),
# field ball standard deviation (mm), localization generation.
_EXTENSION = Struct("<QhhHHH")
extendedPacketSize = _V4.size + _EXTENSION.size
packetSize = _V4.size
previousPacketSize = _V3.size
intentMaxAge = 2.5
header = list(b"RDT\x04")


def _metric(value, scale=100.):
    return lround(clamp(value * scale, -32000., 32000.)) if math.isfinite(value) else 0


def encode(s):
    intent, status = s.intent, s.status
    # Bits 7:6 are mutually exclusive kickoff states. Old RDT4/5 readers
    # still see exactly one local whistle vote in both 01 and 11.
    kickoff = (3 if s.strongWhistle else 1) if s.whistle else (2 if s.waitingForKickoff else 0)
    flags = (s.alive | s.active << 1 | s.keeper << 2 | s.kicking << 3 |
             s.ballKnown << 4 | s.ballSeen << 5 | kickoff << 6)
    coordination = (status.poseValid | status.mirror << 1 | status.restartCommitted << 2 |
                    status.passOriginValid << 3 | status.assignedMirror << 4 |
                    status.passArmed << 5 | status.ballDisappeared << 6 | status.passFinalStep << 7)
    confidence = lround(clamp(s.confidence, 0., 100.)) if math.isfinite(s.confidence) else 0
    base = _V4.pack(
        b"RDT\x04", s.session & 0xffffffff, s.sequence & 0xffffffff,
        s.team & 255, s.player & 255, flags & 255,
        _metric(s.pose.x), _metric(s.pose.y), _metric(s.yaw, 1000.),
        _metric(s.ball.x), _metric(s.ball.y), _metric(s.ballVelocity.x), _metric(s.ballVelocity.y),
        _metric(s.ballAge, 1000.), _metric(s.ballRange), confidence, _metric(s.timeToBall),
        intent.tactic & 255, intent.offerTo & 255, intent.token & 255,
        intent.targetX & 255, intent.targetY & 255, intent.readyToken & 255,
        coordination & 255, status.assignedTactic & 255, status.restart & 255,
        status.taker & 255, status.outlet & 255, _metric(status.passOrigin.x), _metric(status.passOrigin.y),
        s.sourceMs & 0xffffffff, s.clockKind & 255, s.refereePacket & 255,
    )
    if s.version == 4:
        return list(base)
    if s.version != 5:
        raise ValueError("unsupported RDT version")
    x, y = s.walk_target or (s.pose.x, s.pose.y)
    return list(b"RDT\x05" + base[4:] + _EXTENSION.pack(
        max(0, s.sent_ns), _metric(x), _metric(y),
        max(0, _metric(min(s.walk_speed, 2.5))) if s.walk_target else 0,
        _metric(math.sqrt(max(0., s.field_variance)), 1000.), s.origin_epoch & 65535))


def decode(packet, size, s):
    if size not in (packetSize, previousPacketSize, extendedPacketSize):
        return False
    offset = 0
    if isinstance(packet, Iterator):
        offset, packet = packet.index, packet.data
    if offset < 0 or len(packet) - offset < size:
        return False
    if not isinstance(packet, (bytes, bytearray)):
        try:
            packet = bytes(packet)
        except (ValueError, TypeError, OverflowError):
            return False
    modern = size != previousPacketSize
    layout = _V4 if modern else _V3
    values = layout.unpack_from(packet, offset)
    if size == extendedPacketSize:
        if values[0] != b"RDT\x05":
            return False
        s.version = 5
        s.sent_ns, tx, ty, speed, sigma, s.origin_epoch = _EXTENSION.unpack_from(packet, offset + packetSize)
        if speed > 250 or sigma > 32000:
            return False
        s.walk_target = (tx / 100., ty / 100.) if speed else None
        s.walk_speed = speed / 100.
        s.field_variance = (sigma / 1000.) ** 2
    elif values[0] != (b"RDT\x04" if modern else b"RDT\x03"):
        return False
    else:
        s.version = 4 if modern else 3
        s.walk_target = None
        s.walk_speed = s.field_variance = 0.
        s.origin_epoch = s.sent_ns = 0
    intent, state = s.intent, s.status
    (_, s.session, s.sequence, s.team, s.player, flags,
     x, y, yaw, bx, by, vx, vy, age, distance, s.confidence, cost,
     intent.tactic, intent.offerTo, intent.token, tx, ty, intent.readyToken,
     status, state.assignedTactic, state.restart, state.taker, state.outlet,
     ox, oy, s.sourceMs, s.clockKind, s.refereePacket) = values if modern else values + (0, 0, 0)
    s.alive = bool(flags & 1)
    s.active = bool(flags & 2)
    s.keeper = bool(flags & 4)
    s.kicking = bool(flags & 8)
    s.ballKnown = bool(flags & 16)
    s.ballSeen = bool(flags & 32)
    s.whistle = bool(flags & 64) and modern
    s.strongWhistle = modern and flags >> 6 == 3
    s.waitingForKickoff = modern and flags >> 6 == 2
    s.pose = team_play.Point(x / 100., y / 100.)
    s.yaw = yaw / 1000.
    s.ball = team_play.Point(bx / 100., by / 100.)
    s.ballVelocity = team_play.Point(vx / 100., vy / 100.)
    s.ballAge, s.ballRange = age / 1000., distance / 100.
    s.timeToBall = cost / 100.
    intent.capability = team_play.protocol
    intent.targetX, intent.targetY = signed(tx, 8), signed(ty, 8)
    s.status.poseValid = bool(status & 1)
    s.status.mirror = bool(status & 2)
    s.status.restartCommitted = bool(status & 4)
    s.status.passOriginValid = bool(status & 8)
    s.status.assignedMirror = bool(status & 16)
    s.status.passArmed = bool(status & 32)
    s.status.ballDisappeared = bool(status & 64)
    s.status.passFinalStep = bool(modern and status & 128)
    state.passOrigin = team_play.Point(ox / 100., oy / 100.)
    return bool(
        s.session
        and s.sequence
        and s.player
        and (s.player <= 5)
        and (s.intent.offerTo <= 5)
        and (
            not s.intent.offerTo
            or (
                s.intent.offerTo != s.player
                and s.intent.token > 0
                and (s.intent.token < 127)
            )
        )
        and (s.status.assignedTactic <= 3)
        and (s.status.taker <= 5)
        and (s.status.outlet <= 2)
        and (s.ballAge >= 0.0)
        and (s.ballAge <= 8.0)
        and (s.ballRange >= 0.0)
        and (s.confidence <= 100.0)
        and (abs(s.yaw) <= 3.142)
        and (not s.ballSeen or s.ballKnown)
        and (s.timeToBall >= 0.0)
        and (s.clockKind <= 2)
        and (s.clockKind != 2 or s.sourceMs <= 5000)
    )


def sourceAge(stamp, localMs):
    age = (localMs - stamp) * 0.001
    return -1.0 if age < -0.15 or age > 5.0 else max(0.0, age)


RefereeClock_maxReferenceAgeMs = 5000.0


@dataclass
class RefereeClock(Record):
    received: list = field(default_factory=lambda: [0 for _ in range(256)])
    latest: int = 0

    def observe(self, packet, stamp):
        if stamp <= 0 or not 0 <= packet < 256:
            return
        # A cached frame or late callback cannot move the reference clock
        # backwards. Sequence numbers wrap much slower than this horizon.
        last, seen = self.received[self.latest], self.received[packet]
        lifetime = int(RefereeClock_maxReferenceAgeMs * 1_000_000)
        if seen and stamp - seen <= lifetime:
            return
        if last and stamp == last:
            return
        delta = (packet - self.latest) & 255
        if not last or stamp - last > lifetime or (stamp > last and 0 < delta < 128):
            self.latest = packet
        elif stamp >= last or last - stamp > lifetime or delta <= 128:
            return
        # Accept a genuinely earlier observation, never a late arrival
        # masquerading as a shared reference for an older sequence.
        self.received[packet] = stamp

    def elapsed(self, packet, now):
        if not 0 <= packet < 256:
            return -1.
        stamp = self.received[packet]
        age = divide(now - stamp, 1000000.0)
        return (
            age
            if stamp > 0 and age >= 0.0 and (age <= RefereeClock_maxReferenceAgeMs)
            else -1.0
        )

    def reference(self, packet, now, previous=None):
        """Vary the clock reference on a repeated intent, not its send time."""
        age = self.elapsed(packet, now)
        if (packet == previous or age < 0.) and age <= 1500.:
            # A peer may have missed the latest GC packet. Only use a
            # genuinely observed, recent predecessor; no inferred timestamps.
            for offset in range(1, 5):
                candidate = (packet - offset) & 255
                earlier = self.elapsed(candidate, now)
                if 0. <= earlier <= 2000. and earlier > age:
                    return candidate, earlier
        return packet, age


RefereeClock.maxReferenceAgeMs = RefereeClock_maxReferenceAgeMs
RefereeClock_observe = RefereeClock.observe
RefereeClock_elapsed = RefereeClock.elapsed


@dataclass
class ReportTime(Record):
    age: float = 0.0
    trusted: bool = False
    clock: str = "arrival"


@dataclass
class PeerClock:
    """Remote monotonic -> local monotonic. Never train on arrival or extrapolation."""
    epoch: tuple | None = None
    reference: int = 0
    offset: int = 0
    spread: int = 0
    samples: int = 0

    def clear(self):
        self.epoch = None
        self.samples = 0

    def observe(self, epoch, report, referee, arrived):
        reference = referee.received[report.refereePacket]
        if not reference or not 0 <= arrived - reference <= 1_500_000_000:
            return
        offset = reference + report.sourceMs * 1_000_000 - report.sent_ns
        if epoch != self.epoch or reference - self.reference > 2_000_000_000:
            self.samples = 0
        if self.samples and reference <= self.reference:
            # A retry can use the previous GC reference. It does not
            # constitute a second sample, but can reveal a discontinuity.
            if abs(offset-self.offset) > 25_000_000:
                self.clear()
            return
        delta = abs(offset - self.offset)
        if not self.samples or delta > 25_000_000:
            self.samples, self.offset, self.spread = 1, offset, 0
        else:
            self.samples = min(self.samples + 1, 8)
            self.offset = (self.offset + offset) // 2
            self.spread = max(self.spread // 2, delta)
        self.epoch, self.reference = epoch, reference

    def estimate(self, epoch, sent_ns, arrived, fallback):
        age = arrived - self.reference
        if epoch != self.epoch or not 0 <= age <= 1_200_000_000:
            self.clear()
            return fallback
        if self.samples < 2:
            return fallback
        error = 5_000_000 + self.spread + age // 1000
        transit = arrived - sent_ns - self.offset
        if not -error <= transit <= 300_000_000:
            self.clear()
            return fallback
        # Use the oldest plausible send time for freshness / ACK checks.
        return ReportTime((transit + error) * 1e-9, True, "offset")


def reportTime(s, referee, arrived, simSeconds=-1.0):
    if s.clockKind == 1 and simSeconds >= 0.0:
        age = sourceAge(s.sourceMs, simSeconds * 1000.0)
        return ReportTime(age, age >= 0., "sim")
    if s.clockKind == 2:
        elapsed = referee.elapsed(s.refereePacket, arrived)
        if elapsed >= 0.0:
            age = sourceAge(s.sourceMs, elapsed)
            return ReportTime(age, age >= 0., "referee")
    return ReportTime()


# retained for basic pose/availability only
def holdTrustedReport(timing, previousTrusted, sameSession, previousAge):
    return bool(
        not timing.trusted
        and previousTrusted
        and sameSession
        and (previousAge >= 0.0)
        and (previousAge < 0.8)
    )


@dataclass
class PassRetry(Record):
    to: int = 0
    token: int = 0
    stage: int = 0
    sent: float = -1.0
    repeated: bool = False
    second_sent: bool = False

    @staticmethod
    def phase(i, s):
        return 3 if team_play.inFlight(i) else 2 if s.passArmed else 1

    def due(self, i, s, now, acknowledged):
        if (
            acknowledged
            or self.second_sent
            or (not self.to)
            or (i.offerTo != self.to)
            or (i.token != self.token)
            or (self.phase(i, s) != self.stage)
            or (now < self.sent)
        ):
            return False
        age = now - self.sent
        if self.repeated:
            # A receiver can still be in SET for the entire first retry.
            # Give an unanswered invitation one more GC reference, not a
            # continuous stream of priority packets during an outage.
            return self.stage == 1 and 1.05 <= age <= 1.85
        return bool(
            age >= (0.22 if self.stage == 3 else 0.3)
            and age <= (0.72 if self.stage == 3 else 0.83)
        )

    def sentReport(self, i, s, now, retry):
        next_ = self.phase(i, s)
        if not i.offerTo or not i.token:
            replace(self, PassRetry())
            return
        if (
            self.to != i.offerTo
            or self.token != i.token
            or self.stage != next_
            or (now < self.sent)
        ):
            replace(self, PassRetry(i.offerTo, i.token, next_, now, False))
        elif retry:
            self.second_sent = self.repeated
            self.repeated = True


PassRetry_phase = PassRetry.phase
PassRetry_due = PassRetry.due
PassRetry_sentReport = PassRetry.sentReport


@dataclass
class Sequence(Record):
    session: int = 0
    last: int = 0
    retired: deque = field(default_factory=lambda: deque(maxlen=32))
    sent_ns: int = 0

    def accept_packet(self, packet):
        """Check a decoded, validated datagram before replacing the UDP snapshot."""
        run, number = unpack_from("<II", packet, 4)
        sent_ns = unpack_from("<Q", packet, packetSize)[0] if len(packet) == extendedPacketSize else 0
        return self.accept(run, number, sent_ns)

    def accept(self, run, number, sent_ns=0):
        if not run or not number:
            return 0
        if run != self.session:
            if run in self.retired:
                return 0
            if self.session:
                self.retired.append(self.session)
            self.session = run
            self.last = number
            self.sent_ns = sent_ns
            return 1
        # Sender wraps UINT32_MAX to 1, skipping the reserved zero.
        delta = (number - self.last) & 0xffffffff
        if not 0 < delta < 0x80000000 or (self.sent_ns and sent_ns <= self.sent_ns):
            return 0
        gap = min(delta - int(number < self.last), 12)
        self.last = number
        self.sent_ns = sent_ns
        return gap


Sequence_accept = Sequence.accept


def passEvent(intent, status, sent, sentStatus):
    # A changed or withdrawn pass is a behavior event. Both still go
    # through the team's urgent spacing and budget limits.
    return bool(
        sent.offerTo
        and (not intent.offerTo)
        or (
            intent.offerTo
            and intent.token
            and (
                intent.offerTo != sent.offerTo
                or intent.token != sent.token
                or (status.passArmed and (not sentStatus.passArmed))
                or (status.passFinalStep and (not sentStatus.passFinalStep))
                or (
                    team_play.inFlight(intent)
                    and (not team_play.inFlight(sent))
                )
            )
        )
    )
