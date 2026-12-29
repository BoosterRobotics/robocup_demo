#pragma once

#include "utils/team_world.h"

namespace team_radio {
constexpr uint16_t noReference = 0xffff;
constexpr int referenceBiasMs = 200; // GameControllerRBS::timestampOffset
// One fixed-size datagram, independent of compiler padding and host endian.
// Coordinates/ranges use centimetres, velocities cm/s, angles mrad and ages ms.
struct Snapshot {
    uint32_t session = 0, sequence = 0;
    uint32_t sourceMs = 0;
    uint8_t clockKind = 0, refereePacket = 0; // 1 sim, 2 legacy GC-relative, 3 monotonic + RBS
    uint16_t referenceOffsetMs = noReference;
    uint8_t team = 0, player = 0;
    bool alive = false, active = false, keeper = false, kicking = false;
    bool ballKnown = false, ballSeen = false;
    team_play::Point pose, ball, ballVelocity;
    double yaw = 0., ballAge = 8., ballRange = 0., confidence = 0., timeToBall = 99.;
    team_play::Intent intent;
    team_world::Status status;
};

constexpr size_t packetSize = 59;
constexpr size_t v4PacketSize = 57;
constexpr size_t previousPacketSize = 51;
constexpr double intentMaxAge = 2.5;
using Packet = std::array<uint8_t, packetSize>;
constexpr std::array<uint8_t, 4> header{'R', 'D', 'T', 5};

inline Packet encode(const Snapshot& s) {
    Packet bytes{};
    std::copy(header.begin(), header.end(), bytes.begin());
    size_t i = header.size();
    const auto write = [&](uint32_t v, unsigned n = 1) {
        for (unsigned b = 0; b < n; ++b) bytes[i++] = static_cast<uint8_t>(v >> (8 * b));
    };
    const auto quantize = [&](double v, double scale) {
        const auto q = std::isfinite(v) ? std::lround(std::clamp(v * scale, -32000., 32000.)) : 0L;
        write(static_cast<uint16_t>(q), 2);
    };
    write(s.session, 4); write(s.sequence, 4); write(s.team); write(s.player);
    write(s.alive | (s.active << 1) | (s.keeper << 2) | (s.kicking << 3) |
        (s.ballKnown << 4) | (s.ballSeen << 5) | (s.status.restartTakerReleased << 6) |
        (s.status.poorLocalization << 7));
    quantize(s.pose.x, 100.); quantize(s.pose.y, 100.); quantize(s.yaw, 1000.);
    quantize(s.ball.x, 100.); quantize(s.ball.y, 100.);
    quantize(s.ballVelocity.x, 100.); quantize(s.ballVelocity.y, 100.);
    quantize(s.ballAge, 1000.); quantize(s.ballRange, 100.);
    write(static_cast<uint8_t>(std::lround(std::clamp(
        std::isfinite(s.confidence) ? s.confidence : 0., 0., 100.))));
    quantize(s.timeToBall, 100.);
    // RDT4 and later: only the passer needs the three offer bytes. With no offer, the
    // unused high bit of the token marks a walk target and speed (2 cm/s).
    // Older readers ignore these bytes when offerTo == 0. ACK is independent.
    const auto& walk = s.status.walk;
    const bool walking = !s.intent.offerTo && !team_play::inFlight(s.intent) &&
        walk.speed >= 0. && std::isfinite(walk.speed) && team_world::finite(walk.target);
    write(s.intent.tactic); write(s.intent.offerTo);
    write(walking ? 128u + std::lround(std::min(2.54, walk.speed) * 50.) : s.intent.token);
    write(static_cast<uint8_t>(walking ? team_play::coordinate(walk.target.x) : s.intent.targetX));
    write(static_cast<uint8_t>(walking ? team_play::coordinate(walk.target.y) : s.intent.targetY));
    write(s.intent.readyToken);
    write(s.status.poseValid | (s.status.mirror << 1) | (s.status.restartCommitted << 2) |
        (s.status.passOriginValid << 3) | (s.status.assignedMirror << 4) | (s.status.passArmed << 5) |
        (s.status.ballDisappeared << 6) | (s.status.passFinalStep << 7));
    write(s.status.assignedTactic); write(s.status.restart); write(s.status.taker);
    write(s.status.outlet | (s.status.freeKickFlight << 7));
    quantize(s.status.passOrigin.x, 100.); quantize(s.status.passOrigin.y, 100.);
    write(s.sourceMs, 4); write(s.clockKind); write(s.refereePacket);
    write(s.referenceOffsetMs, 2);
    return bytes;
}

inline bool decode(const uint8_t* bytes, size_t size, Snapshot& s) {
    if (size != packetSize && size != v4PacketSize && size != previousPacketSize) return false;
    if (!std::equal(header.begin(),header.begin()+3,bytes) ||
        bytes[3] != (size == packetSize ? header[3] : size == v4PacketSize ? 4 : 3)) return false;
    size_t i = header.size();
    const auto read = [&](unsigned n = 1) {
        uint32_t v = 0;
        for (unsigned b = 0; b < n; ++b) v |= uint32_t(bytes[i++]) << (8 * b);
        return v;
    };
    const auto signedValue = [](int v, int limit) { return v >= limit / 2 ? v - limit : v; };
    const auto metric = [&](double scale) { return signedValue(read(2), 65536) / scale; };
    s.session = read(4); s.sequence = read(4); s.team = read(); s.player = read();
    const auto flags = read();
    s.alive = flags & 1; s.active = flags & 2; s.keeper = flags & 4; s.kicking = flags & 8;
    s.ballKnown = flags & 16; s.ballSeen = flags & 32;
    s.status.restartTakerReleased = size>=v4PacketSize && (flags & 64);
    s.status.poorLocalization = size>=v4PacketSize && (flags & 128);
    s.pose = {metric(100.), metric(100.)}; s.yaw = metric(1000.);
    s.ball = {metric(100.), metric(100.)}; s.ballVelocity = {metric(100.), metric(100.)};
    s.ballAge = metric(1000.); s.ballRange = metric(100.);
    s.confidence = read(); s.timeToBall = metric(100.);
    s.intent.capability = team_play::protocol;
    s.intent.tactic = read(); s.intent.offerTo = read(); s.intent.token = read();
    s.intent.targetX = static_cast<int8_t>(signedValue(read(), 256));
    s.intent.targetY = static_cast<int8_t>(signedValue(read(), 256));
    s.intent.readyToken = read();
    s.status.walk = {};
    if (size >= v4PacketSize && !s.intent.offerTo && (s.intent.token & 128)) {
        s.status.walk = {team_play::target(s.intent), (s.intent.token & 127) / 50.};
        s.intent.token = 0;
        s.intent.targetX = s.intent.targetY = 0;
    }
    const auto status = read();
    s.status.poseValid = status & 1; s.status.mirror = status & 2;
    s.status.restartCommitted = status & 4; s.status.passOriginValid = status & 8;
    s.status.assignedMirror = status & 16; s.status.passArmed = status & 32;
    s.status.ballDisappeared = status & 64;
    s.status.passFinalStep = size>=v4PacketSize && (status & 128);
    s.status.assignedTactic = read(); s.status.restart = read();
    s.status.taker = read();
    const auto outlet=read();
    s.status.freeKickFlight = size==packetSize && (outlet & 128);
    s.status.outlet = s.status.freeKickFlight ? outlet & 127 : outlet;
    s.status.passOrigin = {metric(100.), metric(100.)};
    s.sourceMs=0; s.clockKind=0; s.refereePacket=0;
    if (size>=v4PacketSize) {s.sourceMs=read(4); s.clockKind=read(); s.refereePacket=read();}
    s.referenceOffsetMs = size == packetSize ? read(2) : noReference;
    return s.session && s.sequence && s.player && s.player <= 5 && s.intent.offerTo <= 5 &&
        (!s.intent.offerTo || (s.intent.offerTo != s.player && s.intent.token > 0 && s.intent.token < 127)) &&
        s.status.assignedTactic <= 3 && s.status.taker <= 5 && s.status.outlet <= 2 &&
        (!s.status.freeKickFlight || (!s.status.restart && s.intent.offerTo && team_play::inFlight(s.intent) &&
                                    s.status.passOriginValid)) &&
        s.ballAge >= 0. && s.ballAge <= 8. && s.ballRange >= 0. && s.confidence <= 100. &&
        std::abs(s.yaw) <= 3.142 && (!s.ballSeen || s.ballKnown) && s.timeToBall >= 0. &&
        s.clockKind <= (size == packetSize ? 3 : 2) && (s.clockKind!=2 || s.sourceMs<=5000) &&
        (s.referenceOffsetMs == noReference ||
            (s.clockKind == 3 && s.referenceOffsetMs <= 5000 + referenceBiasMs));
}

// Tight future tolerance accounts for distinct receiver/referee delivery
// times. A valid shared reference distinguishes a stale packet from delay.
inline double sourceAge(uint32_t stamp, double localMs) {
    const double age=(localMs-stamp)*.001;
    return age<-.15 || age>5. ? -1. : std::max(0.,age);
}

// Reference broadcast synchronization: compare elapsed times since the
// same referee UDP packet. Local receipt epochs are monotonic; wall clock
// correction on either robot cannot make an old packet look new.
struct RefereeClock {
    static constexpr double maxReferenceAgeMs=5000.;
    std::array<int64_t,256> received{};
    uint8_t latest=0;
    void observe(uint8_t packet,int64_t stamp) {
        if (stamp<=0) return;
        const auto last=received[latest];
        const auto delta=static_cast<uint8_t>(packet-latest);
        auto& entry=received[packet];
        if (!entry || stamp-entry>static_cast<int64_t>(maxReferenceAgeMs*1e6) || stamp<entry) entry=stamp;
        if (!last || stamp<last || stamp-last>static_cast<int64_t>(maxReferenceAgeMs*1e6) ||
            (delta>0 && delta<128)) latest=packet;
    }
    double elapsed(uint8_t packet,int64_t now) const {
        const auto stamp=received[packet];
        const auto age=(now-stamp)/1e6;
        return stamp>0 && age>=0. && age<=maxReferenceAgeMs?age:-1.;
    }
    void stamp(Snapshot& s, int64_t now) const {
        s.clockKind = 3;
        s.sourceMs = static_cast<uint32_t>(now / 1000000);
        const bool recent = elapsed(latest, now) >= 0.;
        s.refereePacket = recent ? latest : 0;
        s.referenceOffsetMs = recent ?
            static_cast<uint16_t>(now / 1000000 - received[latest] / 1000000 + referenceBiasMs) : noReference;
    }
};
struct ReportTime { double age=0.; bool trusted=false; const char* clock="arrival"; };

// B-Human GameControllerRBS / SynchronizationMeasurementsBuffer. Keep one
// offset per sender, never per GC number. Both robot timestamps wrap every
// 2^32 ms; subtraction is modulo 2^32 and only short intervals are signed.
struct RemoteClock {
    uint32_t session = 0, remoteMinusLocal = 0;
    int64_t measuredAt = 0;

    ReportTime synchronize(const Snapshot& s, const RefereeClock& referee, int64_t arrived) {
        constexpr int64_t ms = 1000000, maxDelay = 2000;
        const auto now = static_cast<uint32_t>(arrived / ms);
        if (session != s.session || arrived < measuredAt) *this = {s.session};
        if (s.referenceOffsetMs != noReference && referee.elapsed(s.refereePacket, arrived) >= 0.) {
            const auto reference = referee.received[s.refereePacket];
            const int64_t age = arrived / ms - reference / ms + referenceBiasMs - s.referenceOffsetMs;
            // K1 timestamps GC in the ROS callback. Allow the existing small
            // scheduling skew on a *shared* reference, never on arrival alone.
            if (age < -150 || age > maxDelay) {
                measuredAt = 0;
                return {-1., false, "referee"};
            }
            remoteMinusLocal = s.sourceMs + referenceBiasMs - s.referenceOffsetMs -
                               static_cast<uint32_t>(reference / ms);
            measuredAt = reference;
            return {std::max<int64_t>(0, age) * .001, true, "referee"};
        }
        if (measuredAt) {
            const uint32_t delta = now + remoteMinusLocal - s.sourceMs;
            const int64_t age = delta <= 0x7fffffffu ? delta : int64_t(delta) - (int64_t{1} << 32);
            // 5 ms GC receive jitter + drift of both clocks at 1 ms / 5 s.
            const int64_t error = 5 + 2 * ((arrived - measuredAt) / ms / 5000 + 1);
            if (age >= -error && age <= maxDelay + error)
                return {std::max<int64_t>(0, age) * .001, true, "referee_cached"};
            measuredAt = 0;
        }
        return {0., false, "unsynchronized"};
    }
};

inline ReportTime reportTime(const Snapshot& s,const RefereeClock& referee,int64_t arrived,
                             double simSeconds=-1., RemoteClock* remote=nullptr) {
    if (s.clockKind == 3 && remote) return remote->synchronize(s, referee, arrived);
    if (s.clockKind==1 && simSeconds>=0.)
        return {sourceAge(s.sourceMs,simSeconds*1000.),true,"sim"};
    if (s.clockKind==2) {
        const auto elapsed=referee.elapsed(s.refereePacket,arrived);
        if (elapsed>=0.) return {sourceAge(s.sourceMs,elapsed),true,"referee"};
    }
    return {}; // retained for basic pose/availability only
}
inline bool holdTrustedReport(ReportTime timing,bool previousTrusted,bool sameSession,double previousAge) {
    return !timing.trusted && previousTrusted && sameSession && previousAge>=0. && previousAge<.80;
}

// Other K1 skills (notably the opening pass) retain their bounded
// handshake. A replacement or a cancellation cancels the retry.
struct PassRetry {
    uint8_t to=0, token=0;
    unsigned stage=0;
    double sent=-1.;
    bool repeated=false;
    static unsigned phase(const team_play::Intent& i,const team_world::Status& s) {
        return team_play::inFlight(i)?3:s.passArmed?2:1;
    }
    bool due(const team_play::Intent& i,const team_world::Status& s,double now,bool acknowledged) const {
        if (acknowledged || repeated || !to || i.offerTo!=to || i.token!=token ||
            phase(i,s)!=stage || now<sent) return false;
        const double age=now-sent;
        return age>=(stage==3?.22:.30) && age<=(stage==3?.72:.83);
    }
    void sentReport(const team_play::Intent& i,const team_world::Status& s,double now,bool retry) {
        const unsigned next=phase(i,s);
        if (!i.offerTo || !i.token) { *this={}; return; }
        if (to!=i.offerTo || token!=i.token || stage!=next || now<sent)
            *this={i.offerTo,i.token,next,now,false};
        else if (retry) repeated=true;
    }
};

struct Sequence {
    uint32_t session = 0, last = 0;
    std::array<uint32_t, 4> retired{};
    size_t index = 0;
    // Return the number of newly consumed budget slots. Bound gaps when a
    // robot joins late or several reports were lost.
    unsigned accept(uint32_t run, uint32_t number) {
        if (run != session) {
            if (std::find(retired.begin(), retired.end(), run) != retired.end()) return 0;
            retired[index++ % retired.size()] = session;
            session = run; last = number;
            return 1;
        }
        if (number <= last) return 0;
        const unsigned gap = std::min(number - last, 12u);
        last = number;
        return gap;
    }
};

inline bool passEvent(const team_play::Intent& intent, const team_world::Status& status,
                      const team_play::Intent& sent, const team_world::Status& sentStatus) {
    // One receiver can retain the same tracking token as the target moves.
    return (sent.offerTo && !intent.offerTo) || (intent.offerTo && intent.token &&
        (intent.offerTo!=sent.offerTo || intent.token!=sent.token ||
         intent.targetX!=sent.targetX || intent.targetY!=sent.targetY ||
         (status.passArmed && !sentStatus.passArmed) ||
         (status.passFinalStep && !sentStatus.passFinalStep) ||
         (team_play::inFlight(intent) && !team_play::inFlight(sent))));
}

}
