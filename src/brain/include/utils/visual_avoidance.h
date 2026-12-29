#pragma once
#include "utils/team_play.h"

namespace visual_avoidance {
using team_play::Point;
struct Obstacle { Point center; double bodyRadius; double padding; bool fallen; bool fixed = false; };

inline double depthClearance(const std::vector<Point>& occupied, Point dir, double collisionThreshold) {
    // Preserve the 100 m reference line and evaluation order at the strict
    // collision boundary. The line and its norm are common to the whole ray.
    const Point line{dir.x*100.,dir.y*100.};
    const double length=std::sqrt(team_play::dot(line,line));
    double nearest=1e9;
    for (const auto& p:occupied) {
        const double lateral=std::abs((line.x*p.y-line.y*p.x)/length);
        if (lateral<collisionThreshold) {
            const double along=team_play::dot(p,dir);
            if (along>0. && along<nearest) nearest=along;
        }
    }
    return nearest;
}

inline double clearance(const std::vector<Obstacle>& obstacles, Point dir) {
    double distance = 20.;
    for (const auto& o : obstacles) {
        const double along = team_play::dot(dir,o.center);
        const double lateral = dir.x*o.center.y-dir.y*o.center.x;
        const double r = o.bodyRadius+o.padding;
        // Let the robot move away from a nearby obstacle.
        if (along <= 0. || std::abs(lateral) >= r) continue;
        distance = std::min(distance,std::max(0.,along-std::sqrt(r*r-lateral*lateral)));
    }
    return distance;
}
inline double clearance(const std::vector<Obstacle>& obstacles, double heading) {
    return clearance(obstacles,Point{std::cos(heading),std::sin(heading)});
}
inline unsigned nearbyArms(const std::vector<Obstacle>& obstacles) {
    unsigned mask = 0;
    for (const auto& o : obstacles) {
        const auto& p = o.center;
        // Equivalent to checking center/left/right near each arm. Use the
        // projected physical obstacle, without the walker's extra padding.
        if (std::hypot(p.x,p.y)-o.bodyRadius > .40 || p.x < -.38-o.bodyRadius) continue;
        for (unsigned i=0;i<2;++i) {
            const double side = i == 0 ? p.y : -p.y;
            if (side > .08 && (std::atan2(side,std::abs(p.x)) > .3927 ||
                (side+o.bodyRadius > .25 && std::abs(p.x) < .30))) mask |= 1u<<i;
        }
    }
    return mask;
}
struct Route { double heading; double scale; int side; };
inline Route steer(const std::vector<Obstacle>& obstacles, double heading, double speed, int lastSide) {
    const double normalLook = std::clamp(.45+.55*speed,.45,1.05);
    // A fast position request needs to start avoiding bodies before the
    // usual low-speed corridor. Keep the original lookahead for slow walking.
    const double look = std::clamp(.22+.15*speed+.5*speed*speed,normalLook,2.5);
    const double direct = clearance(obstacles,heading);
    if (direct > look+.18) return {heading,1.,0};
    Route best{heading,std::clamp((direct-.08)/look,0.,1.),0};
    double bestScore = best.scale;
    for (double shift : {.28,.52,.79,1.10,1.40})
        for (int side : {-1,1}) {
            const double h = heading+side*shift;
            const double d = clearance(obstacles,h);
            const double scale = std::clamp((d-.12)/look,0.,1.);
            const double score = scale - .30*shift + (side == lastSide ? .11 : 0.);
            if (scale > .08 && score > bestScore) { best = {h,scale*.82,side}; bestScore = score; }
        }
    return best;
}
// A compact path hint: -1/right, +1/left, 2/blocked on both sides.
// Behind-ball objects cannot veto a clear approach to the ball.
inline int ballApproachSide(const std::vector<Obstacle>& obstacles, Point ball, bool roughClose = false) {
    const double range = std::hypot(ball.x,ball.y);
    if (range < .08) return 0;
    const Point direction{ball.x/range,ball.y/range};
    const double look=roughClose ? .92+1.15*std::clamp((range-1.60)/1.60,0.,1.) : .92;
    const double corridor=look+.43;
    std::vector<Obstacle> nearby;
    for (const auto& o : obstacles) {
        const double along = team_play::dot(direction,o.center);
        // An upright opponent at or beyond the ball is a duel. Only send
        // a walking detour for an obstacle between us and the ball.
        // A fallen robot can physically cover the ball itself.
        if (along <= 0. || along >= std::min(corridor,range+(o.fallen?.10:-.10))) continue;
        if (roughClose && !o.fallen && !o.fixed && range<1.) {
            // Like LibWalk's rough close walk, only a body actually in the
            // short path causes a detour. Keep full margins on posts and
            // fallen robots; padding alone must not turn an adjacent duel
            // into a walking orbit while the ball is already at our feet.
            const double padding=o.padding*std::clamp((range-.55)/.45,0.,1.);
            const double cross=std::abs(direction.x*o.center.y-direction.y*o.center.x);
            if (cross>=o.bodyRadius+padding) continue;
            auto rough=o;
            rough.padding=padding;
            nearby.push_back(rough);
        } else nearby.push_back(o);
    }
    const double bearing = std::atan2(ball.y,ball.x);
    if (clearance(nearby,bearing) >= std::min(look,range)) return 0;
    const double left = clearance(obstacles,bearing+1.10);
    const double right = clearance(obstacles,bearing-1.10);
    if (std::max(left,right) < .28) return 2;
    return left > right ? 1 : -1;
}

// B-Human GoToBallAndKick asks LibWalk for a rough path to the kick pose,
// 40 cm behind the ball along the desired kick direction for K1. Asking for a
// path to the ball itself can send the policy walking around a nearby defender
// after the approach is already clear. Keep direct checks for fixed/fallen
// obstacles and a body actually in front of the feet.
inline int walkingKickApproachSide(const std::vector<Obstacle>& obstacles, Point ball,
                                  double kickDirection, bool goalie, bool finishingStep = false) {
    const double ballRange=std::hypot(ball.x,ball.y);
    const Point target{ball.x-.40*std::cos(kickDirection),ball.y-.40*std::sin(kickDirection)};
    const double range=std::hypot(target.x,target.y);
    const double closeRange=goalie?.50:.90;
    if (ballRange<.08) return ballApproachSide(obstacles,ball,true);
    // A final step is requested or already underway. A new virtual
    // setup pose behind the ball must not send it walking around a standing
    // opponent beside the ball. Check the actual contact path, and still
    // account for fallen robots and fixed obstacles along the full pose.
    const bool compact=finishingStep && ballRange<.50;
    if (!compact && range>=closeRange)
        return ballApproachSide(obstacles,ball,true);
    const Point ballDir{ball.x/ballRange,ball.y/ballRange};
    const Point dir=range>.08 ? Point{target.x/range,target.y/range} : ballDir;
    const double ballBearing=std::atan2(ballDir.y,ballDir.x);
    bool blocked=false;
    for (const auto& o : obstacles) {
        const auto intersects=[&](Point direction, double length, double radius) {
            const double along=team_play::dot(direction,o.center);
            return along>0. && along<=length &&
                std::abs(direction.x*o.center.y-direction.y*o.center.x)<radius;
        };
        const auto touchesSegment=[&](Point direction, double length, double radius) {
            const double along=team_play::dot(direction,o.center);
            if (along<=0. || length<=0.) return false;
            const double nearest=std::min(along,length);
            return std::hypot(o.center.x-nearest*direction.x,o.center.y-nearest*direction.y)<radius;
        };
        if (o.fixed || o.fallen) {
            const double radius=o.bodyRadius+o.padding;
            blocked=touchesSegment(ballDir,ballRange+(o.fallen?.10:0.),radius) ||
                (range>.08 && touchesSegment(dir,range,radius));
        } else {
            // Goalkeepers skip rough robot avoidance close to the native
            // pose, except for a body physically obstructing current steps.
            const double immediate=compact ? ballRange-.07 : std::min(.27,ballRange-.07);
            blocked=touchesSegment(ballDir,immediate,o.bodyRadius) ||
                (range>.08 && !goalie && !compact && intersects(dir,range,o.bodyRadius+
                    std::min(o.padding,.08)*std::clamp(range/.90,0.,1.)));
        }
        if (blocked) break;
    }
    if (!blocked) return 0;
    // The wire contract sends a side, not a waypoint. MotionCore takes the
    // tangent relative to the ball, so test clearance in those directions.
    const double left=clearance(obstacles,ballBearing+1.10);
    const double right=clearance(obstacles,ballBearing-1.10);
    if (std::max(left,right)<.28) return 2;
    return left>right ? 1 : -1;
}
}
