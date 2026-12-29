#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

namespace team_play {
struct Point { double x = 0., y = 0.; };
inline double distance(Point a, Point b) { return std::hypot(a.x-b.x, a.y-b.y); }
inline double dot(Point a, Point b) { return a.x*b.x+a.y*b.y; }
inline double angle(double a) { return std::remainder(a, 6.283185307179586); }
inline Point advanceBall(Point ball, Point velocity, double seconds, double deceleration) {
    const double speed = std::hypot(velocity.x,velocity.y);
    if (speed < .05 || seconds <= 0.) return ball;
    const double a = std::max(.05, deceleration);
    const double t = std::min(seconds,speed/a);
    const double k = t-.5*a*t*t/speed;
    return {ball.x+k*velocity.x,ball.y+k*velocity.y};
}
// B-Human KickSelection::calcTTRP, in seconds. Use the same nominal
// K1 speed for every player, independently of their current motion command.
inline double reachTime(Point from, double yaw, Point target, double heading) {
    const double dx = target.x-from.x, dy = target.y-from.y;
    const double d = std::hypot(dx,dy);
    const double travel = angle(std::atan2(dy,dx)-yaw);
    const double turn = angle(heading-yaw);
    const double blend = std::clamp((d-.1)/.9,0.,1.);
    const double translation = d > .4 ? d/.85 :
        d*(std::abs(std::cos(travel))/.85+std::abs(std::sin(travel))/.55);
    return translation + ((1.-blend)*std::abs(turn)+blend*(std::abs(travel)+
        std::abs(angle(turn-travel))))/1.5;
}
inline double timeToBall(Point robot, double yaw, Point ball, Point goal, bool opponentRestart = false) {
    const double heading = std::atan2(goal.y-ball.y,goal.x-ball.x);
    const double back = opponentRestart ? 1.1 : .17;
    return reachTime(robot,yaw,{ball.x-back*std::cos(heading),ball.y-back*std::sin(heading)},heading);
}

// Find where the receiver can meet the rolling ball in time. Prefer a
// sideways step near the agreed target over running down the pass line.
inline Point intercept(Point receiver, double yaw, Point target, Point ball, Point velocity,
                       double deceleration, Point halfField) {
    const double speed = std::hypot(velocity.x, velocity.y);
    if (speed < .25 || !std::isfinite(speed) || !std::isfinite(deceleration)) return target;
    const Point dir{velocity.x/speed, velocity.y/speed};
    if (dot(dir,{receiver.x-ball.x,receiver.y-ball.y})<-.55) return target;
    Point best=target;
    double bestCost=1e9;
    for (int i=1;i<=30;++i) {
        const double t=.10*i;
        const auto hit=advanceBall(ball,velocity,t,deceleration);
        if (std::abs(hit.x)>halfField.x || std::abs(hit.y)>halfField.y) break;
        // Stand behind the predicted impact point and face the incoming
        // ball. Translation is in walking axes, with the sideways limit.
        const Point feet{hit.x+.22*dir.x,hit.y+.22*dir.y};
        const Point delta{feet.x-receiver.x,feet.y-receiver.y};
        const double face=std::atan2(-dir.y,-dir.x);
        const double walk=std::hypot(dot(delta,{std::cos(yaw),std::sin(yaw)})/.60,
                                     dot(delta,{-std::sin(yaw),std::cos(yaw)})/.56);
        const double arrival=std::max(walk,std::abs(angle(face-yaw))/1.15)+.16;
        const double depth=std::abs(dot(delta,dir));
        const double cost=4.*std::max(0.,arrival-t)+.13*t+1.05*depth+.12*distance(feet,target);
        if (cost<bestCost) {bestCost=cost;best=feet;}
    }
    return best;
}
inline bool controlledPass(double range,double speed,double towards) {
    return range<.65 && (speed<.48 || (range<.39 && speed<1.1 && towards<=0.));
}
struct PassControl {
    Point start;
    double since = 0., last = 0.;

    bool observe(Point ball, double time, bool controllable) {
        if (!controllable) { since=last=0.; return false; }
        // After a deflection the velocity filter can report zero briefly.
        // Require the ball to remain close over multiple camera frames.
        if (since==0. || time-last>.20 ||
            distance(ball,start)>.035+.42*(time-since)) {
            start=ball;
            since=time;
        }
        last=time;
        return time-since>=.14;
    }
};
struct Player { int id; Point pose; int previous = -1; double yaw = 0.; };

// These fields fit in the seven bytes formerly used for tail padding. The
// existing 128-byte packets and 120-byte legacy prefix stay wire-compatible.
struct Intent {
    uint8_t capability = 0; // protocol marker for cooperative players
    uint8_t tactic = 0;
    uint8_t offerTo = 0, token = 0;
    int8_t targetX = 0, targetY = 0; // 0.125 m units
    uint8_t readyToken = 0;
};
constexpr uint8_t protocol = 0xa8, legacyProtocol = 0xa7;
inline bool supported(const Intent& intent) { return intent.capability == protocol; }
constexpr uint8_t tacticMask = 7, slotMask = 7, uprightBit = 64, flightBit = 128;
inline int tactic(const Intent& i) { return supported(i) ? i.tactic & tacticMask : i.tactic; }
inline int slot(const Intent& i) { return supported(i) ? ((i.tactic >> 3) & slotMask)-1 : -1; }
inline bool upright(const Intent& i) { return !supported(i) || (i.tactic & uprightBit); }
inline bool inFlight(const Intent& i) { return supported(i) && (i.tactic & flightBit); }
// Negotiation tokens occupy seven bits (5 players × 23 tokens). The top
// bit of the reply reports possession without changing the UDP packet size.
constexpr uint8_t observingBallToken = 0x7f;
inline uint8_t acknowledged(const Intent& i) {
    return i.readyToken==observingBallToken ? 0 : i.readyToken & 0x7f;
}
inline bool possession(const Intent& i) { return supported(i) && (i.readyToken & 0x80) && acknowledged(i); }
inline bool observingBall(const Intent& i) { return supported(i) && i.readyToken==observingBallToken; }
inline bool restartYield(const Intent& i) { return supported(i) && i.readyToken==0x80; }
inline uint8_t status(int tactic, int slot, bool upright) {
    return static_cast<uint8_t>((tactic & tacticMask) | (((slot+1) & slotMask) << 3) | (upright ? uprightBit : 0));
}
inline Point target(const Intent& i) { return {i.targetX/8., i.targetY/8.}; }
inline int8_t coordinate(double value) {
    return static_cast<int8_t>(std::lround(std::clamp(value, -15.875, 15.875)*8.));
}

// B-Human's lexicographic bottleneck assignment: minimize the longest trip,
// then the next longest, with a bonus for keeping a communicated position.
inline std::vector<int> assign(const std::vector<Player>& players, const std::vector<Point>& slots,
                               Point face = {}) {
    if (players.empty() || players.size() != slots.size() || players.size() > 4) return {};
    std::vector<int> order, best;
    for (size_t i=0; i<players.size(); ++i) order.push_back(static_cast<int>(i));
    std::vector<double> bestCost;
    do {
        std::vector<double> cost;
        for (size_t i=0; i<players.size(); ++i) {
            const auto& p = players[i];
            const auto target = slots[order[i]];
            cost.push_back(reachTime(p.pose,p.yaw,target,std::atan2(face.y-target.y,face.x-target.x)) +
                (p.previous >= 0 && p.previous != order[i] ? .9 : 0.));
        }
        std::sort(cost.begin(),cost.end(),std::greater<double>{});
        if (best.empty() || cost < bestCost) { best = order; bestCost = cost; }
    } while (std::next_permutation(order.begin(), order.end()));
    return best;
}
inline Point constrainToSlot(Point point, int own, const std::vector<Point>& slots) {
    const Point home = slots[own];
    double fraction = 1.;
    const Point delta{point.x-home.x,point.y-home.y};
    for (size_t i=0;i<slots.size();++i) {
        if (static_cast<int>(i) == own) continue;
        const Point other{slots[i].x-home.x,slots[i].y-home.y};
        const double along = dot(delta,other);
        if (along > 0.) fraction = std::min(fraction,.43*dot(other,other)/along);
    }
    return {home.x+fraction*delta.x,home.y+fraction*delta.y};
}
inline double laneClearance(Point a, Point b, const std::vector<Point>& obstacles) {
    double clearance = 10.;
    const double dx = b.x-a.x, dy = b.y-a.y;
    const double distance2 = dx*dx + dy*dy;
    if (distance2 < .01) return 0.;
    for (const Point obs : obstacles) {
        const double t = std::clamp(((obs.x-a.x)*dx+(obs.y-a.y)*dy)/distance2, 0., 1.);
        clearance = std::min(clearance, distance({a.x+t*dx,a.y+t*dy}, obs));
    }
    return clearance;
}
struct Chance { Point target; double rating = 0.; };
inline Chance goalChance(Point from, double goalX, double goalWidth, const std::vector<Point>& obstacles) {
    Chance best{{goalX,0.},0.};
    if (from.x >= goalX-.08) return best;
    for (double fraction : {0.,-.18,.18,-.32,.32,-.40,.40}) {
        const Point target{goalX,goalWidth*fraction};
        const double dist = distance(from,target);
        const double width = std::clamp((goalX-from.x)/dist,.05,1.);
        const double clear = laneClearance(from,target,obstacles);
        const double opening = .09+.91*std::clamp((clear-.14)/.54,0.,1.);
        const double rating = opening*width/(1.+.09*dist*dist)*(1.-.35*std::abs(fraction));
        if (rating > best.rating) best = {target,rating};
    }
    return best;
}
}
