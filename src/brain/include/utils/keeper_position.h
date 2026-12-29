#pragma once

#include "utils/active_player.h"
#include "utils/pass_plan.h"

namespace keeper_position {
// B-Human Goalkeeper::calcGlobalPoseOnBobLineAndCut (LICENSE.bhuman).
// The bisector faces the ball and meets a line through the near post at
// 120 degrees. Maintain the team's goal-area baseline in front of the goal.
using team_play::Point;
struct Pose { Point point; double yaw; };

struct Shot { Point line; double seconds=0.; bool valid=false; };
inline double timeAtX(Point ball,Point velocity,double x,double friction) {
    if (velocity.x>=-.10 || x>ball.x) return std::numeric_limits<double>::infinity();
    const double speed=std::hypot(velocity.x,velocity.y);
    const double travel=(x-ball.x)*speed/velocity.x;
    const double remaining=speed*speed-2.*std::max(.05,friction)*travel;
    if (remaining<=0.) return std::numeric_limits<double>::infinity();
    return 2.*travel/(speed+std::sqrt(remaining));
}
inline Shot ownGoalShot(Point ball,Point velocity,double goalX,double halfGoal,double decay) {
    if (!active_player::finite(ball) || !active_player::finite(velocity)) return {};
    const double time=timeAtX(ball,velocity,goalX,decay);
    if (!std::isfinite(time) || time>3.) return {};
    const double y=ball.y+(goalX-ball.x)*velocity.y/velocity.x;
    return {{goalX,y},time,std::abs(y)<halfGoal+.06};
}

struct Block { Pose pose; double seconds=0.; bool reachable=false; };
inline Block goalBlock(Shot shot,Point ball,Point velocity,Point robot,double yaw,
                       double halfGoal,double areaLength,double decay,
                       pass_plan::WalkLimits limits=pass_plan::kK1WalkLimits) {
    const double goalX=shot.line.x;
    const double heading=std::atan2(-velocity.y,-velocity.x);
    const double goalSideX=goalX+.31;
    const double baseline=std::max(goalSideX,goalX+areaLength-.15);
    const double sameDepth=std::clamp(robot.x,goalSideX,baseline);
    // Hold the guard baseline while a shot estimate settles. Faster shots
    // are covered at our current depth; if the ball has passed that depth
    // the fallback goes back toward the line.
    const bool fast=velocity.x<-3.2 && shot.seconds<1.35;
    const double fallbackX=fast && sameDepth<ball.x-.09 ? sameDepth : goalSideX;
    const double fallbackY=shot.valid ? shot.line.y+(fallbackX-goalX)*velocity.y/velocity.x : shot.line.y;
    Block best{{{fallbackX,std::clamp(fallbackY,-halfGoal-.12,halfGoal+.12)},heading}};
    if (!shot.valid) return best;
    // An unreachable primary block is still urgent. Pass the time to the
    // last safe goal-line stance rather than falling back to guard speed.
    // When the ball has passed that stance, use the remaining goal ETA.
    const double lastSafeTime=timeAtX(ball,velocity,best.pose.point.x,decay);
    best.seconds=std::min(shot.seconds,std::isfinite(lastSafeTime) && lastSafeTime>.05?
        lastSafeTime:shot.seconds);
    const double latestDepth=(fast ? sameDepth : baseline)+.19*std::cos(heading);
    for (double x=std::min(ball.x-.06,latestDepth);x>goalX+.28;x-=.10) {
        const double time=timeAtX(ball,velocity,x,decay);
        if (!std::isfinite(time) || time<.05 || time>2.0) continue;
        const Point hit{x,ball.y+(x-ball.x)*velocity.y/velocity.x};
        // Keep the footprint in front of the line. The final choice of
        // swing leg and toe offset belongs to InterceptBall in MotionCore.
        const Point stance{std::max(goalX+.21,hit.x-.19*std::cos(heading)),
                           hit.y-.19*std::sin(heading)};
        const Point diff{stance.x-robot.x,stance.y-robot.y};
        const double lateral=std::abs(-std::sin(yaw)*diff.x+std::cos(yaw)*diff.y);
        const double longitudinal=std::cos(yaw)*diff.x+std::sin(yaw)*diff.y;
        const double xRate=std::max(.01,std::min(limits.forward,longitudinal<0.?.58:1.10));
        const double reach=std::hypot(std::max(0.,std::abs(longitudinal)-.10)/xRate,
            std::max(0.,lateral-.12)/pass_plan::interceptLateralReach(limits));
        if (reach+.07<=time && std::abs(stance.y)<=halfGoal+.55)
            return {{stance,heading},time,true};
    }
    return best;
}

// The active-player bid only compares teammates. Before leaving goal cover,
// also compare a recently seen rival with the keeper at the loose ball.
inline bool coverInsteadOfChase(Point ball,Point keeper,double opponentRange,double goalX,
                                double goalAreaLength,bool committed) {
    if (!active_player::finite(ball) || !active_player::finite(keeper) || !(opponentRange<=1.30))
        return false;
    const double range=team_play::distance(keeper,ball);
    if (ball.x<goalX+.55 && range<.65) return false;  // immediate goal-mouth touch
    const bool goalSide=keeper.x<ball.x-.06;
    if (goalSide && range<(committed?.40:.35) && opponentRange>=range-.05)
        return false;  // a reachable clearance, not a race to the ball
    const double ourTravel=std::max(0.,range-.20);
    const double theirTravel=std::max(0.,opponentRange-.20);
    return ourTravel+(committed?.08:.18)>=theirTravel ||
        (!goalSide && keeper.x>goalX+goalAreaLength-.15);
}

// Preserve the coupled gait limit. For late blocks use the command budget
// for the lateral step first, then spend any headroom on depth correction.
inline pass_plan::FocusWalk blockWalk(double x,double y,double turn,double seconds,
                                     pass_plan::WalkLimits limits) {
    auto walk=pass_plan::interceptWalk(x,y,turn,seconds,limits);
    if (seconds>=.95 || std::abs(y)<=.18 || std::abs(turn)>=1.05 || limits.lateral<=0.)
        return walk;
    const double urgency=std::clamp((.95-seconds)/.55,0.,1.) *
        std::clamp((std::abs(y)-.18)/.28,0.,1.) *
        std::clamp((1.05-std::abs(turn))/.60,0.,1.);
    const double gain=std::clamp(1./std::max(.30,seconds-.10),1.45,3.30);
    const bool near=seconds<.38 && std::abs(x)<.30;
    const double xLimit=std::max(0.,std::min(limits.forward,
        x<0. ? (near?.18:.58) : (near?.26:1.10)));
    const double vy=std::clamp(gain*1.20*y,-limits.lateral,limits.lateral);
    const double ratio=vy/limits.lateral;
    const double vxLimit=xLimit*std::sqrt(std::max(0.,1.-ratio*ratio));
    const double vx=std::abs(x)<.045 ? 0. : std::clamp(gain*x,-vxLimit,vxLimit);
    return {walk.vx+urgency*(vx-walk.vx),walk.vy+urgency*(vy-walk.vy),
            walk.yaw*(1.-.75*urgency)};
}

inline bool needsRecovery(Point ball,Point keeper,Point guard,double goalX,double penaltyLength) {
    return active_player::finite(ball) && ball.x<goalX+penaltyLength+.9 &&
        (keeper.x>guard.x+.30 || std::abs(keeper.y-guard.y)>.65);
}

inline pass_plan::FocusWalk recoverWalk(double x,double y,double turn,pass_plan::WalkLimits limits) {
    const double distance=std::hypot(x,y);
    const auto settled=pass_plan::focusWalk(x,y,turn,pass_plan::WalkIntent::keeperGuard,limits);
    if (distance<=.35) return settled;
    const double turnRate=std::min(limits.yaw,1.2);
    const double yaw=std::clamp(1.5*turn,-turnRate,turnRate);
    // An open goal needs translation even when the keeper is still turning
    // after a clearance. Brake into the regular guard as the gap closes.
    const double brake=std::clamp(1.4*(distance-.15),.30,1.);
    const double maxX=std::min(limits.forward,x<0.?.80:1.0)*brake;
    const double maxY=std::min(limits.lateral,1.15)*brake;
    const double vx=std::clamp(2.2*x,-maxX,maxX);
    const double vy=std::clamp(2.2*y,-maxY,maxY);
    const double scale=1./std::max(1.,std::hypot(maxX>0.?vx/maxX:0.,maxY>0.?vy/maxY:0.));
    const double blend=std::clamp((distance-.35)/.40,0.,1.);
    return {settled.vx+blend*(vx*scale-settled.vx),settled.vy+blend*(vy*scale-settled.vy),
            settled.yaw+blend*(yaw-settled.yaw)};
}

inline Pose guard(team_play::Point ball, double goalX, double halfGoal,
                  double goalAreaLength, double halfFieldWidth) {
    const double minX=goalX+.35, maxX=std::max(minX,goalX+goalAreaLength-.15);
    ball.x=std::max(ball.x,minX);
    ball.y=std::clamp(ball.y,-halfFieldWidth,halfFieldWidth);
    const double left=std::atan2(halfGoal-ball.y,goalX-ball.x);
    const double right=std::atan2(-halfGoal-ball.y,goalX-ball.x);
    const double yaw=team_play::angle(left+.5*team_play::angle(right-left)+M_PI);
    const double sign=yaw>0. ? 1. : -1.;
    const double postYaw=yaw+sign*2.*M_PI/3.;
    const double postY=sign*halfGoal;
    const double sinOpen=std::sin(postYaw-yaw);
    const double travel=((goalX-ball.x)*std::sin(postYaw)-(postY-ball.y)*std::cos(postYaw))/sinOpen;
    const double rawX=ball.x+travel*std::cos(yaw);
    const double cutX=std::min(rawX,maxX);
    const double cutY=ball.y+(cutX-ball.x)*std::tan(yaw);
    return {{std::max(cutX,minX),cutY},yaw};
}
}
