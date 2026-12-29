#pragma once

// Clearance choices near our goal and on restarts.
#include "utils/active_player.h"
#include "utils/kick_distance.h"
#include "utils/play_ball/shot.h"
#include <limits>

namespace bhuman_play_ball {
inline Point nearOwnPost(Point ball, Field f) {
    return {std::min(-f.x,ball.x-f.postRadius),std::copysign(f.goalWidth*.5,ball.y)};
}
inline bool ownGoalMouth(Point ball, Field f, bool wasActive=false) {
    return distance(ball,nearOwnPost(ball,f))<(wasActive?.60:.50);
}
inline Kick ownGoalClear(Point ball, Point robot, double yaw, Field f, const std::vector<Point>& obstacles) {
    // HandleBallAtOwnGoalPost uses rlKickDynamic with the default
    // (maximum) length and justHitTheBall, choosing a pose by reach time.
    std::vector<Interval> blocked;
    for (auto p:obstacles)
        if (p.x>-f.x+.30 && distance(ball,p)<3.)
            addSector(blocked,ball,p,.74,0.);
    const double out=ball.y>=0.?1.:-1.;
    const Point post=nearOwnPost(ball,f);
    const auto tangent=bearing(ball,post)-out*std::asin(std::min(1.,(f.postRadius+.195)/std::max(.001,distance(ball,post))));
    const auto postBearing=team_play::angle(bearing(post,ball));
    const auto postMargin=std::asin(std::min(1.,(f.postRadius+.05)/std::max(.001,distance(ball,post))))+21.*degree;
    for (double wrap:{-360.*degree,0.,360.*degree}) {
        blocked.emplace_back(postBearing+wrap-postMargin,postBearing+wrap+postMargin);
        const auto bound=team_play::angle(tangent);
        if (bound*out>0.) {
            if (out>0.) blocked.emplace_back(bound+wrap,180.*degree+wrap);
            else blocked.emplace_back(-180.*degree+wrap,bound+wrap);
        }
    }
    const auto byTime=[&](double heading) {
        const auto pose=polar(ball,-.40,heading);
        return active_player::reachPose(robot,yaw,pose,heading)+
            (out*heading<0.?.30:0.);
    };
    double best=std::numeric_limits<double>::infinity();
    double heading=0.;
    for (auto [a,b]:freeSectors(std::move(blocked),-89.*degree,89.*degree)) {
        if (b-a<4.*degree) continue;
        const double lo=a+2.*degree, hi=b-2.*degree;
        for (double candidate:{lo,hi,(lo+hi)*.5,std::clamp(team_play::angle(yaw),lo,hi)}) {
            const double score=byTime(candidate);
            if (score<best) {best=score; heading=candidate;}
        }
    }
    if (!std::isfinite(best)) return {};
    return {polar(ball,4.,heading),kick_distance::maximum,0.,false,"goal_mouth_clear",true};
}

inline Kick clear(Point ball, Field f, const std::vector<Mate>& mates,
                  const std::vector<Point>& opponents, double oldHeading) {
    std::vector<Interval> blocked;
    for (auto p:opponents) if (p.x>-f.x+.30) addSector(blocked,ball,p,.94,0.);
    for (auto m:mates) if (m.position.x>-f.x+.30) addSector(blocked,ball,m.position,.89,0.);
    Kick best;
    const double fieldFactor=1.-scale(ball.x,-f.x+f.penaltyLength,0.);
    // ClearTargetProvider subdivides open sectors into five degree pieces,
    // rates the reachable kick endpoints and favors a teammate at the end.
    for (auto [a,b]:freeSectors(std::move(blocked),-90.*degree,90.*degree)) {
        if (b-a<4.*degree) continue;
        const int pieces=std::max(1,static_cast<int>(std::ceil((b-a)/(5.*degree))));
        for (int i=0;i<pieces;++i) {
            const double heading=a+(i+.5)*(b-a)/pieces;
            for (int range=2;range<=20;++range) {
                const auto target=polar(ball,range,heading);
                if (target.x>f.x-.50 || std::abs(target.y)>f.y || target.x<ball.x) continue;
                double our=1e6,theirs=1e6;
                for (auto m:mates) our=std::min(our,distance(target,m.position));
                for (auto o:opponents) theirs=std::min(theirs,distance(target,o));
                const double hysteresis=std::isfinite(oldHeading) ?
                    .15*(1.-scale(std::abs(team_play::angle(heading-oldHeading)),5.*degree,15.*degree)) : 0.;
                const double rating=fieldFactor*goalRating(target,f,opponents,true,true)+hysteresis+
                    (our<theirs?.10:0.);
                if (rating>best.rating) best={target,double(range),rating,false,"clear"};
            }
        }
    }
    return best;
}

// B-Human 2026 ClearTargetProvider::calcBestKick (LICENSE.bhuman), for our
// free kicks. Use the same sector order on both wings: equally good openings
// are common where the expected-goals score saturates in front of goal.
inline Kick freeKickClear(Point ball,Field f,const std::vector<Mate>& mates,
                          const std::vector<Point>& opponents,double rolloutDecay,bool allowDirect,
                          double oldHeading=std::numeric_limits<double>::quiet_NaN(),double ballRange=1.) {
    if (!active_player::finite(ball) || !(rolloutDecay>0.)) return {};
    const double side=ball.y<0.?-1.:1.;
    const auto mirror=[&](Point p) {return Point{p.x,side*p.y};};
    const Point origin=mirror(ball);
    std::vector<Interval> blocked;
    // Erase the entire goal mouth, including a ball/post clearance margin.
    // For an indirect restart the same restriction applies at the far end.
    const auto eraseGoal=[&](double goalX,double sign) {
        const auto tangent=[&](double wing) {
            const Point post{goalX,wing*f.goalWidth*.5};
            const double margin=f.postRadius+.095+.50;
            return bearing(origin,post)+sign*wing*std::asin(std::min(1.,margin/std::max(.001,distance(origin,post))));
        };
        const double from=tangent(-sign);
        double to=tangent(sign);
        if (to<from) to+=360.*degree;
        for (double wrap:{-360.*degree,0.,360.*degree})
            blocked.emplace_back(from+wrap,to+wrap);
    };
    eraseGoal(std::min(-f.x,origin.x-f.postRadius),-1.);
    if (!allowDirect) eraseGoal(f.x,1.);
    for (auto p:opponents)
        if (active_player::finite(p) && p.x>-f.x+.30) addSector(blocked,origin,mirror(p),.94,0.);
    // A robot ruled out as the addressed receiver still occupies its lane.
    for (const auto& m:mates)
        if (active_player::finite(m.position) && m.position.x>-f.x+.30)
            addSector(blocked,origin,mirror(m.position),.89,0.);

    // isNotNearLine relaxes the margin at the starting edge, never allowing
    // a target further out. The y margin is measured from the carpet border.
    const double yLimit=f.y+f.carpetBorder-1.;
    const auto legal=[&](Point p) {
        return inside(p,f) && p.x>std::min(-f.x+.50,ball.x) && p.x<std::max(f.x-.50,ball.x) &&
               p.y>std::min(-yLimit,ball.y) && p.y<std::max(yLimit,ball.y);
    };
    const auto teammateCloser=[&](Point p) {
        double us=std::numeric_limits<double>::infinity(), them=us;
        for (const auto& m:mates) if (m.available) us=std::min(us,distance(p,m.position));
        for (auto o:opponents) them=std::min(them,distance(p,o));
        return us<them;
    };
    Kick best;
    double bestScore=0.;
    const auto rate=[&](double a,double b) {
        if (b-a<=4.*degree) return;
        const double heading=side*(a+b)*.5;
        double directionBonus=0., selectionBonus=0.;
        if (std::isfinite(oldHeading)) {
            const double delta=std::abs(team_play::angle(heading-oldHeading));
            directionBonus=.15*scale(ballRange,.40,1.)*(1.-scale(delta,5.*degree,15.*degree));
            selectionBonus=.01+(delta<=(b-a)*.5?.01:0.); // same kick type and sector
        }
        // rlKickDynamic (20 m down to >1 m). Convert the rated stopping
        // distance to K1 model length without silently saturating its speed.
        for (double range=kick_distance::maximum;range>1.;range-=1.) {
            const double length=range*rolloutDecay/kick_distance::nativeBallDeceleration;
            if (length<kick_distance::minimum || length>kick_distance::maximum ||
                2.*range*rolloutDecay>kick_distance::maxSpeed*kick_distance::maxSpeed) continue;
            const auto target=polar(ball,range,heading);
            if (!legal(target)) continue;
            // Our free kicks always have fieldFactor=1. Only the selection
            // uses the teammate advantage, not the rating seen by PlayBall.
            const double rating=goalRating(target,f,opponents,true,true)+directionBonus;
            const double score=rating+selectionBonus+(teammateCloser(target)?.10:0.);
            if (score>bestScore) {
                bestScore=score;
                best={target,length,rating,false,"clear"};
            }
        }
    };
    for (auto [a,b]:freeSectors(std::move(blocked),-180.*degree,180.*degree)) {
        if (b-a<30.*degree) rate(a,b);
        if (b-a<=10.*degree) continue;
        for (;a+5.*degree<b;a+=5.*degree) rate(a,a+5.*degree);
        rate(a,b);
    }
    return best;
}

// An unaddressed clearance cannot rely on a receiver to stop the ball at
// a waypoint. Rate reachable endpoints, then send the strength rated here
// (as in ClearTargetProvider), not a separate maximum-length kick.
inline Kick deepRestartClear(Point ball,Field f,const std::vector<Mate>& mates,
                             const std::vector<Point>& rivals,double rolloutDecay) {
    const double decay=std::max(.05,rolloutDecay);
    const double maxRange=kick_distance::maxSpeed*kick_distance::maxSpeed/(2.*decay);
    const auto modelLength=[&](double range) {
        return std::clamp(range*decay/kick_distance::nativeBallDeceleration,
                          kick_distance::minimum,kick_distance::maximum);
    };
    const double forwardRange=std::min(maxRange,f.x-.40-ball.x);
    Kick best{polar(ball,forwardRange,0.),modelLength(forwardRange),-1.,false,"clear"};
    const bool pressed=std::any_of(rivals.begin(),rivals.end(),
        [&](Point rival){return distance(ball,rival)<.85;});
    for (double deg=-70.;deg<=70.;deg+=5.) {
        const double heading=deg*degree;
        // An unreceived ball can overrun its nominal stopping point. Leave
        // room toward touch; under immediate pressure use the full lane.
        const double side=std::sin(heading);
        const double room=std::abs(side)<1e-6 ? std::numeric_limits<double>::infinity() :
            std::max(0.,(std::copysign(f.y-.40,side)-ball.y)/side);
        const double range=std::min({maxRange,forwardRange/std::cos(heading),room*(pressed?1.:.60)});
        if (range<std::min(3.,maxRange)) continue;
        const Point end=polar(ball,range,heading);
        double lane=2., us=4., them=4.;
        for (auto p:rivals) {
            lane=std::min(lane,edgeDistance(ball,end,p));
            them=std::min(them,distance(end,p));
        }
        for (const auto& m:mates) if (m.available) {
            lane=std::min(lane,edgeDistance(ball,end,m.position)+.18);
            us=std::min(us,distance(end,m.position));
        }
        const bool exposed=end.x < -f.x+f.penaltyLength && std::abs(end.y)<f.penaltyHalfWidth &&
                           them<=us+.40;
        const double score=.48*lane+.24*std::clamp(them-us,-2.,2.)+
            .30*scale(std::abs(end.y),f.goalWidth*.5,f.y-.65)+.30*scale(end.x-ball.x,0.,4.6)-
            (exposed?.7:0.);
        if (score>best.rating) best={end,modelLength(range),score,false,"clear"};
    }
    return best;
}
}  // namespace bhuman_play_ball
