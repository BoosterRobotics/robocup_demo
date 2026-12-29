#pragma once

// Ball contests: activation, lane and endpoint scoring, and option retention.
#include "utils/play_ball/pass.h"
#include "utils/play_ball/shot.h"
#include <limits>
#include <string_view>
#include <tuple>

namespace bhuman_play_ball {
inline bool duel(Point ball, Point pose, double yaw, const std::vector<Point>& obstacles,
                 double seenAge, bool active) {
    const double ballAngle=team_play::angle(bearing(pose,ball)-yaw);
    const double range=distance(pose,ball);
    if (active && std::cos(ballAngle)*range>2.5) return false;
    if (!active && (seenAge>.3 || std::abs(ballAngle)>=80.*degree ||
        std::cos(ballAngle)*range>=2. || std::abs(std::sin(ballAngle)*range)>=.5)) return false;
    double closest=std::numeric_limits<double>::infinity(), angle=0., closeAngle=180.*degree;
    for (auto p:obstacles) {
        const double d=distance(ball,p);
        const double direction=std::abs(team_play::angle(bearing(pose,p)-yaw));
        if (active && d<2.4*(1.-direction/(360.*degree))) return true;
        if (d<closest) {
            closest=d;
            angle=direction;
            if (d<2.) closeAngle=std::min(closeAngle,direction);
        }
    }
    return !active && closeAngle<=100.*degree && closest<2.*(1.-angle/(300.*degree));
}

inline double toBoundary(Point p, double heading, Field f, double inset=0.) {
    const double x=std::cos(heading), y=std::sin(heading);
    const double tx=std::abs(x)<1e-6?1e6:(std::copysign(f.x-inset,x)-p.x)/x;
    const double ty=std::abs(y)<1e-6?1e6:(std::copysign(f.y-inset,y)-p.y)/y;
    return std::max(0.,std::min(tx,ty));
}

inline double distanceBeforeBlocker(Point ball,double heading,double available,
                                    const std::vector<Obstacle>& obstacles,int receiver=0) {
    const Point ray{std::cos(heading),std::sin(heading)};
    for (const auto& o:obstacles) {
        if (receiver && o.teammate==receiver) continue;
        const Point delta{o.position.x-ball.x,o.position.y-ball.y};
        if (team_play::dot(delta,delta)<1e-12) return 0.;
        const double along=team_play::dot(delta,ray);
        const double cross=std::abs(delta.x*ray.y-delta.y*ray.x);
        const double radius=o.width*.5+.095;
        if (along<=0. || cross>=radius) continue;
        available=std::min(available,std::max(0.,along-std::sqrt(radius*radius-cross*cross)));
    }
    return available;
}

inline double duelLane(Point ball,double heading,Field f,const std::vector<Obstacle>& obstacles,
                       int receiver=0) {
    return distanceBeforeBlocker(ball,heading,toBoundary(ball,heading,f),obstacles,receiver);
}

inline bool clearGoalRay(Point ball,double heading,Field f,const std::vector<Obstacle>& obstacles) {
    if (ball.x>=f.x) return false;
    const auto [right,left]=goalAngles(ball,f);
    heading=team_play::angle(heading);
    if (!(heading>right && heading<left && std::cos(heading)>.001)) return false;
    const double travel=(f.x+.5*f.lineWidth+.095-ball.x)/std::cos(heading);
    return distanceBeforeBlocker(ball,heading,travel,obstacles)>=travel;
}

inline std::vector<Obstacle> duelObstacles(Point ball,double yaw,double seenAge,
                                          const std::vector<Obstacle>& obstacles) {
    if (seenAge>=1.5) return obstacles;
    // Zweikampf::shiftObstacleBackward normalizes overlaps near the ball.
    // Keep the obstacle on its observed side so small pose errors do not
    // alternate between a completely open and a completely blocked ray.
    auto corrected=obstacles;
    for (auto& obstacle:corrected) {
        const double range=distance(ball,obstacle.position);
        const double local=team_play::angle(bearing(ball,obstacle.position)-yaw);
        const double x=range*std::cos(local), y=range*std::sin(local);
        if (range>1e-6 && range<=.30 && x>-.30 && x<.10)
            obstacle.position=polar(ball,std::max(.095,std::abs(y)),yaw+std::atan2(y,.095));
    }
    return corrected;
}

// Near an overlap the correction may move a body across the ball.
// Keep both silhouettes so a new kick cannot pierce the measured one.
inline std::vector<Obstacle> duelFootprints(Point ball,double yaw,double seenAge,
                                             const std::vector<Obstacle>& observed) {
    auto bodies=duelObstacles(ball,yaw,seenAge,observed);
    for (size_t i=0;i<observed.size();++i)
        if (distance(observed[i].position,bodies[i].position)>1e-6)
            bodies.push_back(observed[i]);
    return bodies;
}

inline double duelMinLength(Point ball,Field f) {
    const double penaltyX=f.x-f.penaltyLength;
    const double blend=scale(ball.x,f.circleRadius,std::max(f.circleRadius+.1,penaltyX));
    return (1.-blend)*std::clamp(f.x-f.goalAreaLength-.5*penaltyX,.5,5.)+blend*.5;
}

inline bool duelEndpoint(Point ball,Point end,Field f) {
    const auto inPenalty=[f](Point p) {
        return p.x<-f.x+f.penaltyLength && std::abs(p.y)<f.penaltyHalfWidth;
    };
    return !(!inPenalty(ball) && inPenalty(end)) &&
        !(end.x<-f.x+f.penaltyMark && end.x<ball.x);
}

// Scalar part of FieldRatingProvider used by Zweikampf::RatingMap. A
// negative teammate potential also classifies the endpoint as a pass.
struct DuelEndpointRating { double value; int teammate; };
inline DuelEndpointRating duelFieldRating(Point ball,Point end,Point robot,Field f,
        const std::vector<Obstacle>& obstacles,const std::vector<Mate>& mates,int requested) {
    const auto linear=[](double d,double radius,double factor) {
        return std::max(0.,(radius-d)*factor);
    };
    const double goalHalf=f.goalWidth*.5, forward=std::max(0.,f.x-end.x);
    const auto edge=[&](double d,double radius) { return linear(std::max(0.,d),radius,1./3.); };
    const bool inGoal=std::abs(end.y)<goalHalf;
    const bool nearPost=inGoal && std::abs(end.y)>goalHalf-f.postRadius && end.x>f.x-2.*f.postRadius;
    double border=edge(f.y-end.y,end.y<ball.y?std::clamp(f.y-ball.y,.001,3.):3.)+
        edge(f.y+end.y,end.y>ball.y?std::clamp(f.y+ball.y,.001,3.):3.)+
        edge(end.x+f.x,end.x>ball.x?std::clamp(ball.x+f.x,.001,3.):3.);
    if (std::abs(end.y)>goalHalf-1.5*f.postRadius)
        border+=edge(f.x-end.x,end.x<ball.x?std::clamp(f.x-ball.x,.001,3.):3.);
    const double attractRange=std::hypot(2.*f.x,f.y);
    double value=std::min(1.,border);
    if (inGoal && !nearPost)
        value-=end.x>f.x?3.:linear(forward,attractRange,1.5/attractRange);
    else if (inGoal || forward>3.)
        value-=linear(distance(end,{f.x,std::copysign(goalHalf-f.postRadius,end.y)}),attractRange,1.5/attractRange);
    if (end.x>f.x-f.penaltyLength && std::abs(end.y)>=goalHalf-f.postRadius)
        value+=linear(forward,f.penaltyLength,1./f.penaltyLength);
    if (end.x>=f.x && inGoal) return {value,0};

    double mateDistance=distance(end,robot), nearestObstacle=std::numeric_limits<double>::infinity();
    for (const auto& mate:mates)
        if (mate.id>0) mateDistance=std::min(mateDistance,distance(end,mate.position));
    const double repelRange=.125+1.375*(1.-scale(distance(end,{f.x,0.}),0.,2.));
    const auto repel=[&](Point p,bool post) {
        const double d=distance(p,end);
        if (!post) nearestObstacle=std::min(nearestObstacle,d);
        if (d>mateDistance) return 0.;
        const double turn=scale(std::abs(bearing(end,p)),60.*degree,150.*degree);
        const double radius=.35*(d+(post?std::min(1.,mateDistance):mateDistance))*(1.-.5*turn);
        double rating=linear(std::max(0.,d-radius+repelRange),repelRange,1./repelRange);
        const double side=p.y+(p.y>ball.y?.20:-.20);
        if ((end.y-side)*(ball.y-side)<0. && p.x<end.x)
            rating=std::max(rating,.30*scale(std::abs(ball.y-p.y),0.,.20)*
                scale(std::abs(end.y-side),0.,.10)*scale(p.x+.30-ball.x,0.,.30));
        return rating;
    };
    for (const auto& obstacle:obstacles)
        if (std::abs(obstacle.position.x)<=f.x) value+=repel(obstacle.position,false);
    value+=repel({f.x,goalHalf},true)+repel({f.x,-goalHalf},true);

    const Point clippedBall{std::max(ball.x,-.5*f.x-.50),ball.y};
    const double ownHalf=scale(end.x,-.5*f.x-.50,-.5*f.x+.50);
    double mateValue=0., strongest=0.;
    int target=0;
    for (const auto& mate:mates) {
        if (mate.id<=0) continue;
        const bool wanted=mate.id==requested;
        const double direction=bearing(mate.position,{f.x,0.});
        const auto lead=polar(mate.position,.30,direction);
        if (!wanted && (mate.position.x<-.5*f.x-.50 || end.x<clippedBall.x ||
            std::abs(team_play::angle(bearing(mate.position,end)-direction))>90.*degree)) continue;
        const double diff=std::abs(team_play::angle(bearing(lead,end)-bearing(ball,lead)))/degree;
        const double ratio=diff>45.?.5+.5*scale(diff,45.,135.):diff/90.;
        const double normalRange=3.-2.*ratio;
        const double range=wanted?normalRange*ratio+3.*(1.-ratio):normalRange;
        double rating=-linear(distance(lead,end),range,(wanted?2.:.6)/3.)*ownHalf;
        if (rating>=0.) continue;
        double half=-.50*scale(-rating,0.,.05);
        if (end.x<=0.) {
            const double x=scale(-end.x,0.,.75);
            half*=scale(mate.position.x-clippedBall.x,0.,.75)*x+(1.-x);
        }
        rating+=scale(distance(mate.position,clippedBall)-.50,0.,2.)*half;
        rating*=scale(distance(clippedBall,end)-distance(mate.position,end),.50,2.);
        if (!wanted) rating*=std::min(1.,nearestObstacle);
        if (end.x>clippedBall.x-.30) rating*=scale(end.x-clippedBall.x,0.,.30);
        mateValue+=rating;
        if (rating<strongest) {strongest=rating; target=mate.id;}
    }
    const double angle=std::abs(team_play::angle(bearing(ball,end)-bearing(ball,{f.x,0.})))/degree;
    const double range=distance(ball,end);
    const double near=.50*scale(std::abs(range-std::clamp(range,2.5,3.5)),0.,.50)-.25;
    const double ballValue=near+( .25-near)*scale(angle,100.,110.);
    value+=mateValue+(mateValue<0.?std::min(0.,ballValue):ballValue);
    return {value,target};
}

struct DuelPassRequest {
    int ignored=0;
    double ignoredAt=-1.;

    bool accept(int receiver,double now,double heading,double yaw,double pressure) {
        // Zweikampf ignores the same difficult back pass for two seconds.
        // A request addressed to another player is considered immediately.
        if (!receiver) return false;
        if (now<ignoredAt || now-ignoredAt>=2.) ignored=0;
        if (receiver==ignored) return false;
        if (std::abs(team_play::angle(heading))>45.*degree && pressure<.60 &&
            std::abs(team_play::angle(heading-yaw))>20.*degree) {
            ignored=receiver;
            ignoredAt=now;
            return false;
        }
        return true;
    }
};

inline double duelContinuity(double heading,double previous) {
    if (!std::isfinite(previous)) return 0.;
    return .1+.1*(1.-scale(std::abs(team_play::angle(heading-previous)),0.,15.*degree));
}

inline int duelPriority(const Kick& kick) {
    const std::string_view action=kick.action;
    if (action=="duel_shot" || action=="duel_dribble_shot") return 0;
    if (action=="duel_pass" || action=="duel_outlet") return 1;
    if (action=="duel_clear" || action=="duel_steal" || action=="defensive_clear") return 2;
    return 3;
}

// Soft time cost within each class of viable duel kick. K1 can kick in
// any direction, but a large turn still spends valuable time near a rival.
// Keep the goal/outlet priority and all clearance tests independent of it.
inline double duelTurnCost(double rotation, double ballRange, double pressure, bool outlet) {
    const double urgency=(1.-scale(ballRange,.35,1.15))*(1.-scale(pressure,.45,1.65));
    const double turnTime=rotation/(120.*degree);
    return (outlet?.08:.20)*urgency*std::max(0.,turnTime-.25);
}

// A geometric miss can still be a pass straight to a defender's next step.
// Compare the first metre of an unaddressed clearance with the same short
// reaction and lateral reach used to judge the departure of a named pass.
inline double clearanceExitRisk(Point ball,double heading,double length,double decay,
                                const std::vector<Obstacle>& obstacles) {
    const Point ray{std::cos(heading),std::sin(heading)};
    const double speed=kick_distance::nativeSpeedForLength(length);
    double risk=0.;
    for (const auto& o:obstacles) {
        const Point delta{o.position.x-ball.x,o.position.y-ball.y};
        const double along=dot(delta,ray);
        if (o.teammate || o.age>.45 || along<=0. || dot(delta,delta)>1.35*1.35) continue;
        const double travel=std::min({along,length,1.02});
        const double arrival=pass_plan::flightTime(travel,speed,decay);
        const double gap=distance(o.position,polar(ball,travel,heading))-(o.width*.5+.095);
        const double rival=.07+std::max(0.,gap)/1.10;
        risk=std::max(risk,scale(arrival-rival,-.05,.25));
    }
    return risk;
}

// Use only distinct camera observations of the same local track. Estimate
// velocity in odometry so turning the head/body does not imply a charge.
struct DuelMotion {
    Point origin{}, velocity{};
    double start=-1., last=-1.;
    unsigned samples=0;
    bool valid=false;

    void observe(Point p,double stamp) {
        if (start<0. || stamp<=last || stamp-last>.12 || stamp-start>.22) {
            origin=p;
            start=last=stamp;
            samples=1;
            valid=false;
            return;
        }
        last=stamp;
        const double dt=stamp-start;
        if (++samples<3 || dt<.065) return;
        velocity={(p.x-origin.x)/dt,(p.y-origin.y)/dt};
        valid=std::hypot(velocity.x,velocity.y)<=3.5;
        origin=p;
        start=stamp;
        samples=1;
    }
};

struct DuelApproach {
    Obstacle body;
    Point velocity;
    double closing(Point ball) const {
        const double r=distance(ball,body.position);
        if (!(r>.30 && r<=1. && body.age>=0. && body.age<=.15)) return 0.;
        return team_play::dot({ball.x-body.position.x,ball.y-body.position.y},velocity)/r;
    }
    // A forecast can veto a tactical change, never authorize a blocked kick.
    bool threatens(Point ball,double heading,double travel) const {
        const double speed=closing(ball);
        if (!(speed>=.8)) return false;
        const double dt=std::min(.20,(distance(ball,body.position)-.30)/speed);
        auto predicted=body;
        predicted.position.x+=dt*velocity.x;
        predicted.position.y+=dt*velocity.y;
        return distanceBeforeBlocker(ball,heading,travel,{predicted})<travel;
    }
};

// Extra direction hysteresis is opt-in. A close challenger leaves no
// time for confirmation, so defer to the existing duel policy unchanged.
struct DuelDirection {
    static constexpr double urgentDistance=.30;
    double issued=-1., pending=-1., last=-1., candidate=0.;

    bool retain(double clock,double range,double rival,double heading,double next,bool safe,
                bool oldRisk=false,bool newRisk=false) {
        const bool continuous=last>=0. && clock>=last && clock-last<=.10;
        last=clock;
        if (!safe || (oldRisk && !newRisk) || !continuous || issued<0. || clock<issued ||
            !(range>=0. && range<=.75 && std::isfinite(rival) && rival>urgentDistance) ||
            !std::isfinite(heading) || !std::isfinite(next)) {
            pending=issued=-1.;
            return false;
        }
        const double change=std::abs(team_play::angle(next-heading));
        // Never wait idle for an opening. Keep playing the safe ray.
        const bool rushHold=!oldRisk && newRisk && clock-issued<.40;
        if (change<45.*degree) {
            pending=-1.;
            return change>15.*degree && (rushHold || clock-issued<.25);
        }
        if (pending<0. || std::abs(team_play::angle(next-candidate))>15.*degree) {
            pending=clock;
            candidate=next;
        }
        return rushHold || clock-issued<.25 || clock-pending<.10;
    }
};

struct DuelPose {
    Kick kick;
    int receiver=0;
    Point ball;
    double updatedAt=-1.;
    double emptySince=-1.;
    double blockedAt=-1., blockedPercept=-1., reopenedAt=-1.;
    Point blockedVelocity{};
    int pendingReceiver=0;
    double proposedAt=-1.;
    DuelDirection direction;

    // Before issuing a new token, confirm a marginal outlet while the
    // previous clearance is still usable. Never wait in place.
    bool confirmOutlet(int candidate,double now,bool canContinue) {
        if (!candidate || !canContinue || now<updatedAt || now-updatedAt>=.20) {
            pendingReceiver=0;
            return true;
        }
        if (candidate!=pendingReceiver || now<proposedAt) {
            pendingReceiver=candidate;
            proposedAt=now;
        }
        return now-proposedAt>=.08;
    }

    // The same predicted ball can open and close a sliver at a post as
    // the robot turns. After a real downgrade, finish the current safe
    // clearance until this narrow new opening lasts three motion frames.
    Kick checkReopening(Kick next,Point current,Point velocity,double range,double now,double percept,
                        double motionStart,bool oldShotOpen,Field f,const std::vector<Obstacle>& obstacles,
                        const std::vector<Obstacle>& rawObstacles) {
        const auto old=std::string_view(kick.action), action=std::string_view(next.action);
        const bool near=current.x>0. && range>=0. && range<.60 && percept>=0. &&
            motionStart>0. && motionStart<=now+.002 && std::hypot(velocity.x,velocity.y)<1.25;
        if (near && old=="duel_shot" && action=="duel_clear" && !oldShotOpen) {
            blockedAt=now;
            blockedPercept=percept;
            blockedVelocity=velocity;
            reopenedAt=-1.;
            return next;
        }
        if (!near || blockedAt<0. || now<blockedAt || now-blockedAt>.26 || percept!=blockedPercept ||
            motionStart>blockedAt+.002 || distance(velocity,blockedVelocity)>.35 || distance(ball,current)>.18 ||
            old!="duel_clear" || (action!="duel_clear" && action!="duel_shot")) {
            blockedAt=reopenedAt=-1.;
            return next;
        }
        if (action=="duel_clear") {
            reopenedAt=-1.;
            return next;
        }
        const auto heading=bearing(ball,kick.target);
        const double travel=distance(ball,kick.target);
        const auto endpoint=polar(current,travel,heading);
        if (next.rating>0. && next.rating<3.*degree &&
            std::abs(team_play::angle(bearing(current,next.target)-heading))<12.*degree &&
            travel>0. && toBoundary(current,heading,f)-1.>=travel && duelEndpoint(current,endpoint,f) &&
            distanceBeforeBlocker(current,heading,travel,obstacles)>=travel &&
            distanceBeforeBlocker(current,heading,travel,rawObstacles)>=travel) {
            if (reopenedAt<0.) reopenedAt=now;
            if (now-reopenedAt<.060) {
                auto retained=kick;
                retained.target=endpoint;
                return retained;
            }
        }
        blockedAt=reopenedAt=-1.;
        return next;
    }

    // Native Zweikampf keeps a higher priority kick for 100 ms and a
    // previously evaluated dynamic kick through a 200 ms empty search.
    // Store the prior ray in field coordinates, independent of robot yaw.
    Kick update(Kick next,int nextReceiver,Point currentBall,double now,bool receiverUsable,
                bool shotLaneClear=false, bool clearanceSafe=true, bool nearBall=false,
                bool retainDirection=false, double directionClock=-1.) {
        const int nextPriority=duelPriority(next), priority=duelPriority(kick);
        const double hold=nextPriority==3?.20:.10;
        if (next.rating>=0. && nextPriority<3) emptySince=-1.;
        else if (emptySince<0. || now<emptySince) emptySince=now;
        // Enter a physical block immediately. Before restarting visual kick
        // after that block, give a marginal exit one camera interval to
        // survive. Keep tracking the ball with the guard pose in the meantime.
        const bool marginal=(nextPriority==2 && std::string_view(next.action)!="defensive_clear") ||
            (nextPriority==0 && (currentBall.x<0. || next.rating<4.*degree));
        if (nearBall && marginal && std::string_view(kick.action)=="duel_block" &&
            now>=updatedAt && now-updatedAt<.060 && distance(ball,currentBall)<.18) {
            auto guard=kick;
            guard.target={currentBall.x+kick.target.x-ball.x,currentBall.y+kick.target.y-ball.y};
            return guard;
        }
        const bool waiting=!confirmOutlet(nextReceiver,now,priority==2 && clearanceSafe);
        // Hold the issued field ray and speed through one support transfer.
        // updatedAt and ball stay anchored while retaining the kick.
        const bool settle=nearBall && priority==2 && clearanceSafe && now>=updatedAt &&
            now-updatedAt<.18 && distance(ball,currentBall)<.18 &&
            (nextPriority==2 || marginal);
        if (retainDirection || waiting || settle || (priority<nextPriority && (!receiver || receiverUsable) &&
            (priority!=2 || clearanceSafe) &&
            (std::string_view(kick.action)!="duel_shot" || shotLaneClear) &&
            now>=updatedAt && now-updatedAt<hold)) {
            auto retained=kick;
            if (priority!=0)
                retained.target=polar(currentBall,distance(ball,kick.target),bearing(ball,kick.target));
            return retained;
        }
        direction.issued=directionClock;
        direction.pending=-1.;
        kick=next;
        receiver=nextReceiver;
        ball=currentBall;
        updatedAt=now;
        return kick;
    }
    bool forcedDribble(double now) const {
        return emptySince>=0. && now-emptySince>=2. && now-emptySince<5.;
    }
};

inline Kick duelBlock(Point ball,Field f) {
    const auto direction=bearing({-f.x,0.},ball);
    return {polar(ball,-.30,direction),0.,-1.,false,"duel_block"};
}

inline bool protectOwnEnd(Point ball,Field f,bool keeper,bool contested) {
    // Near our penalty area, weigh the next touch before the far goal.
    // Don't apply this override to an unpressured field player building up.
    return (keeper || contested) &&
        ball.x < -f.x+std::max(f.penaltyLength+.65,.53*f.x);
}

inline bool safeDefensiveRay(Point ball,double heading,Field f) {
    // Move the ball upfield or away from the goal along the nearer side.
    const double x=std::cos(heading), y=std::sin(heading);
    return x>.12 && (std::abs(ball.y)<.28 || ball.y*y>0. || (x>.82 && std::abs(y)<.28)) &&
        toBoundary(ball,heading,f,.12)>.90;
}

struct ClearanceConditions {
    double rolloutDecay=kick_distance::nativeBallDeceleration;
    double opponentDistance=std::numeric_limits<double>::infinity();
};

inline bool clearanceOpen(const DuelPose& pose,Point ball,double yaw,Field f,
                          const std::vector<Obstacle>& obstacles,bool defensive) {
    if (duelPriority(pose.kick)!=2 || distance(ball,pose.ball)>=.18) return false;
    const auto heading=bearing(pose.ball,pose.kick.target);
    const auto travel=distance(pose.ball,pose.kick.target);
    const bool steal=std::string_view(pose.kick.action)=="duel_steal";
    if (defensive && (steal || !safeDefensiveRay(ball,heading,f))) return false;
    if (std::abs(heading)>(steal?95.:90.)*degree+1e-6 ||
        std::abs(team_play::angle(heading-yaw))>110.*degree) return false;
    return travel>0. && toBoundary(ball,heading,f,.15)>=travel &&
        duelEndpoint(ball,polar(ball,travel,heading),f) &&
        distanceBeforeBlocker(ball,heading,travel,obstacles)>=travel;
}

// A steal is a short dynamic walking kick to the free side of the
// challenger. Search both sides even when the ball overlaps a body.
inline Kick duelSteal(Point ball,Point robot,double yaw,Field f,const std::vector<Obstacle>& obstacles,
                      double previousHeading,ClearanceConditions conditions) {
    Kick best;
    if (distance(robot,ball)>.75 || conditions.opponentDistance>.50 || !inside(ball,f) ||
        std::abs(team_play::angle(bearing(robot,ball)-yaw))>80.*degree) return best;
    if (std::none_of(obstacles.begin(),obstacles.end(),[&](const Obstacle& o) {
        return !o.teammate && o.age>=0. && o.age<=.30 && distance(ball,o.position)<=.50 &&
               std::abs(team_play::angle(bearing(robot,o.position)-yaw))<=90.*degree;
    })) return best;
    double bestScore=-std::numeric_limits<double>::infinity();
    const double decay=std::max(.05,conditions.rolloutDecay);
    const auto consider=[&](double heading) {
        const auto turn=std::abs(team_play::angle(heading-yaw));
        if (std::abs(heading)>95.*degree+1e-6 || turn>110.*degree) return;
        const double lane=duelLane(ball,heading,f,obstacles);
        const double room=std::min(lane-.15,toBoundary(ball,heading,f,.15)-.40);
        // Convert a short rollout on this carpet to the native K1 input.
        // The shortest legal command must still fit inside the lane.
        const double travel=std::min(2.4,room);
        const double length=travel*decay/kick_distance::nativeBallDeceleration;
        if (travel<.85 || length<kick_distance::minimum) return;
        const auto target=polar(ball,travel,heading);
        if (!duelEndpoint(ball,target,f)) return;
        // Leave angular room around the tangent. A mathematically exact
        // side kick flips by 180 degrees as the measured rival crosses y=0.
        double margin=10.*degree;
        for (const auto& o:obstacles) {
            const double d=distance(ball,o.position);
            if (d>.75) continue;
            const double half=std::asin(std::min(1.,(.5*o.width+.095)/std::max(1e-6,d)));
            margin=std::min(margin,std::abs(team_play::angle(heading-bearing(ball,o.position)))-half);
        }
        const double continuity=std::isfinite(previousHeading) ?
            .35*(1.-scale(std::abs(team_play::angle(heading-previousHeading)),0.,20.*degree)):0.;
        const double score=.55*std::cos(heading)-.35*turn+.18*travel+.35*scale(margin,0.,10.*degree)+
            continuity-clearanceExitRisk(ball,heading,length,decay,obstacles);
        if (score>bestScore) {
            bestScore=score;
            best={target,length,0.,false,"duel_steal",true};
        }
    };
    if (std::isfinite(previousHeading)) consider(previousHeading);
    for (int degrees=-95;degrees<=95;degrees+=5) consider(degrees*degree);
    return best;
}

inline Kick defensiveClear(Point ball,double yaw,Field f,const std::vector<Obstacle>& obstacles,
                          double previousHeading,bool underPressure,ClearanceConditions conditions={}) {
    Kick best=duelBlock(ball,f);
    auto bestRank=std::make_tuple(false,false,-std::numeric_limits<double>::infinity());
    // A receiver facing its passer may need a quick turn even in free space.
    // Only a rival closing on the ball justifies trading touch for a firm clearance.
    const double urgency=1.-scale(conditions.opponentDistance,.85,1.65);
    const double decay=std::max(.05,conditions.rolloutDecay);
    for (double degrees=-84.;degrees<=84.;degrees+=3.) {
        const double heading=degrees*degree;
        if (!safeDefensiveRay(ball,heading,f)) continue;
        const double turn=std::abs(team_play::angle(heading-yaw));
        // A ball trapped next to a rival can't wait for a turn in place.
        // This gates the choice of clearance, not VisualKick entry.
        const bool needsTurn=underPressure && turn>105.*degree;
        if (needsTurn && conditions.opponentDistance<1.65) continue;
        const double lane=duelLane(ball,heading,f,obstacles);
        if (lane<1.05) continue;
        // A point just inside touch does not stop an unreceived clearance.
        // Price each ray using the configured carpet, not the native model's
        // kick-length encoding. Leave half its touchline rollout for strike
        // variation; close to the edge keep a usable emergency clearance.
        constexpr double nominal=2.35, emergency=1.20;
        const double lateral=std::sin(heading);
        const double sideRoom=std::abs(lateral)<1e-6 ? std::numeric_limits<double>::infinity() :
            std::max(0.,(std::copysign(f.y,lateral)-ball.y)/lateral-.35);
        const double controlled=std::clamp(std::sqrt(decay*sideRoom),emergency,nominal);
        const double speed=controlled+urgency*(nominal-controlled);
        const double travel=std::min({3.2,lane-.20,speed*speed/(2.*decay)});
        const auto target=polar(ball,travel,heading);
        const double score=.36*std::min(lane,4.)+.24*std::abs(std::sin(heading))+
            .08*std::cos(heading)-(underPressure && !needsTurn?.90:.35)*turn+
            (std::isfinite(previousHeading)?
                 .22*(1.-scale(std::abs(team_play::angle(heading-previousHeading)),0.,24.*degree)):0.);
        // Keep the original last-resort weak rating when every safer ray
        // is obstructed. A marginal candidate cannot outrank a viable one.
        // Facing the passer is not evidence of a challenger. If every quick
        // ray is blocked and there is time, turn onto a safe ray instead of
        // waiting for the robot's yaw to cross the quick-clearance threshold.
        const auto rank=std::make_tuple(!needsTurn,score>=0.,score-1.8*(nominal-speed));
        if (score> -1. && rank>bestRank) {
            best={target,kick_distance::lengthForArrival(0.,speed,kick_distance::nativeBallDeceleration),
                score,false,"defensive_clear",true};
            bestRank=rank;
        }
    }
    return best;
}

inline Kick duelShot(Point ball,Field f,const std::vector<Obstacle>& obstacles,
                     Point dribble,const DuelPose* previous=nullptr) {
    if (!inside(ball,f)) return {};
    const auto* oldGoal=previous && std::string_view(previous->kick.action)=="duel_shot"?&previous->kick.target:nullptr;
    const auto goal=shot(ball,f,obstacles,true,oldGoal,false,true);
    if (goal.rating<0.) return {};
    const double direction=bearing(ball,goal.target);
    const double range=distance(ball,goal.target);
    const double previousHeading=oldGoal?bearing(previous->ball,*oldGoal):0.;
    const double margin=oldGoal?.5*(1.-scale(std::abs(team_play::angle(direction-previousHeading)),0.,20.*degree)):0.;
    // shot() checks the post angles and projects its target far enough
    // past the goal line for the whole ball to cross. Unlike a clearance,
    // this ray can travel through the goal mouth. A fixed allowance on the
    // ordinary boundary clips oblique shots and can hide a real blocker.
    if (distanceBeforeBlocker(ball,direction,range,obstacles)<range) return {};
    if (range<=kick_distance::maximum+margin) return goal;
    const double dribbleAngle=bearing(ball,dribble);
    if (range<kick_distance::maximum+margin+1. && std::abs(dribbleAngle)<45.*degree)
        return {polar(ball,1.,dribbleAngle),.75,0.,false,"duel_dribble_shot",true};
    return {};
}

// The released K1 uses a common table of dynamic kick ranges. Select
// the best landing point per angle before comparing the action classes.
inline Kick duelKick(Point ball,Point robot,double yaw,Field f,const std::vector<Obstacle>& obstacles,
                     Point dribble,const Mate* receiver,const DuelPose* previous=nullptr,
                     const std::vector<Mate>& lineup={},
                     const std::vector<std::pair<int,PassDelivery>>* safeOutlets=nullptr,
                     bool protect=false,ClearanceConditions conditions={}) {
    const int requested=receiver?receiver->id:0;
    const std::vector<Mate> standalone=receiver && lineup.empty()?std::vector<Mate>{*receiver}:std::vector<Mate>{};
    const std::vector<Mate> empty;
    const auto& mates=safeOutlets?empty:lineup.empty()?standalone:lineup;
    const double previousHeading=previous && duelPriority(previous->kick)<3 ?
        bearing(previous->ball,previous->kick.target):std::numeric_limits<double>::quiet_NaN();
    if (!protect) {
        const auto goal=duelShot(ball,f,obstacles,dribble,previous);
        if (goal.rating>=4.*degree &&
            (ball.x>=0. || std::abs(team_play::angle(bearing(ball,goal.target)-yaw))<=90.*degree))
            return goal;
        const auto steal=duelSteal(ball,robot,yaw,f,obstacles,previousHeading,conditions);
        if (steal.rating>=0.) return steal;
        if (goal.rating>=0.) return goal;
    }

    const double minLength=duelMinLength(ball,f);
    double closest=std::numeric_limits<double>::infinity();
    for (const auto& obstacle:obstacles)
        closest=std::min(closest,distance(ball,obstacle.position));
    const double maxRotation=(170.+10.*scale(closest,.1,.8))*degree;
    const double ballRange=distance(robot,ball);
    Kick best;
    if (safeOutlets) {
        // Native Zweikampf ranks shot, outlet, then clearance. The outlet
        // uses the delivered point rather than the rating map's raw range.
        const auto& passMates=lineup.empty()?standalone:lineup;
        double outletScore=std::numeric_limits<double>::infinity();
        for (const auto& [id,plan]:*safeOutlets) {
            if (!plan.valid() || !duelEndpoint(ball,plan.target,f)) continue;
            const double angle=bearing(ball,plan.target);
            if (protect && (!safeDefensiveRay(ball,angle,f) ||
                std::abs(team_play::angle(angle-yaw))>95.*degree)) continue;
            const double lane=duelLane(ball,angle,f,obstacles,id);
            if (lane+.15<plan.range) continue;
            const double rotation=std::abs(team_play::angle(angle-yaw));
            if (rotation>maxRotation && id!=requested) continue;
            // Zweikampf labels a viable kick as a pass only when the
            // field rating attributes this endpoint to a teammate.
            // A deliverable ray alone must not outrank a clearance.
            const auto potential=duelFieldRating(ball,plan.target,robot,f,obstacles,passMates,requested);
            // The release's range table is a kick input, not a measured
            // rollout. Use the corresponding length for its minimum.
            if (potential.teammate!=id || plan.length<minLength) continue;
            const double score=potential.value+.20*scale(plan.range,lane-1.50,lane)+
                .25*(1.-plan.race)+duelTurnCost(rotation,ballRange,closest,true)-duelContinuity(angle,previousHeading);
            if (score<outletScore) {
                best={plan.target,plan.length,0.,false,id==requested?"duel_pass":"duel_outlet",true,id};
                outletScore=score;
            }
        }
        if (best.rating>=0.) return best;
    }
    if (protect) {
        best=defensiveClear(ball,yaw,f,obstacles,previousHeading,true,conditions);
        return best.rating>=0.?best:duelBlock(ball,f);
    }

    std::vector<double> directions{yaw,0.,yaw+90.*degree,yaw-90.*degree};
    const double center=std::isfinite(previousHeading)?previousHeading:
        receiver?bearing(ball,receiver->position):bearing(ball,{f.x,0.});
    directions.push_back(center);
    for (double i=10.*degree/3.;i<10.*degree;i+=10.*degree/3.)
        directions.insert(directions.end(),{center+i,center-i});
    for (int i=0;i<5;++i)
        directions.insert(directions.end(),{center+(10.+34.*i)*degree,center-(10.+34.*i)*degree});
    if (receiver) {
        const double passAngle=bearing(ball,receiver->position);
        directions.push_back(passAngle);
        for (double i=10.*degree/3.;i<10.*degree;i+=10.*degree/3.)
            directions.insert(directions.end(),{passAngle+i,passAngle-i});
    } else {
        const Point clippedBall{std::max(ball.x,-.5*f.x-.50),ball.y};
        for (const auto& mate:mates) if (mate.id>0 && mate.position.x>=-.5*f.x-.50 &&
            mate.position.x>=clippedBall.x-1.30 && distance(mate.position,clippedBall)>.50) {
            const Point endpoint{std::max(clippedBall.x+.30,mate.position.x+.30),mate.position.y};
            if (distance(endpoint,clippedBall)-distance(endpoint,mate.position)>=.50)
                directions.push_back(bearing(ball,endpoint));
        }
    }
    std::vector<Interval> blocked;
    for (const auto& obstacle:obstacles)
        addSector(blocked,ball,obstacle.position,obstacle.width+.19,0.,true);
    for (auto [a,b]:freeSectors(std::move(blocked),-180.*degree,180.*degree)) {
        const auto margin=std::min(3.*degree,.25*(b-a));
        directions.insert(directions.end(),{a+.01*degree,b-.01*degree,a+margin,b-margin});
    }

    double bestScore=std::numeric_limits<double>::infinity();
    for (auto heading:directions) {
        heading=team_play::angle(heading);
        const double rotation=std::abs(team_play::angle(heading-yaw));
        const bool passAngle=receiver && std::abs(team_play::angle(heading-bearing(ball,receiver->position)))<=20.*degree;
        const bool tooMuchRotation=rotation>maxRotation;
        if (tooMuchRotation && !passAngle) continue;
        const double lane=duelLane(ball,heading,f,obstacles);
        const double edge=std::max(0.,toBoundary(ball,heading,f)-1.);
        const double rangeLimit=std::min(lane,edge);
        double localScore=std::numeric_limits<double>::infinity(), length=0.;
        Point endpoint{};
        int mate=0;
        for (int i=0;i<=38;++i) {
            const double range=.5+19.5*i/38.;
            if (range>rangeLimit) break;
            if (range<minLength) continue;
            const auto end=polar(ball,range,heading);
            if (!duelEndpoint(ball,end,f)) continue;
            const auto rating=duelFieldRating(ball,end,robot,f,obstacles,mates,requested);
            if (rating.value<localScore) {
                localScore=rating.value;
                endpoint=end;
                mate=rating.teammate;
                length=range;
            }
        }
        if (length<=0. || (tooMuchRotation && !mate)) continue;
        const char* action=mate?(mate==requested?"duel_pass":"duel_outlet"):"duel_clear";
        if (endpoint.x<0. && endpoint.x<ball.x) {
            if (!mate) {
                // A backward tap must not inherit the rating of a distant
                // endpoint. Never turn back towards our goal in a press.
                if (ballRange<.85 && closest<1.35 &&
                    (std::cos(heading)<-.25 || rotation>110.*degree)) continue;
                length=.50;
                endpoint=polar(ball,length,heading);
                if (!duelEndpoint(ball,endpoint,f)) continue;
                localScore=duelFieldRating(ball,endpoint,robot,f,obstacles,{},0).value;
            }
            localScore+=.20;
        }
        localScore+=.20*scale(length,lane-1.50,lane);
        localScore+=duelTurnCost(rotation,ballRange,closest,mate!=0);
        if (tooMuchRotation) localScore+=.3*(rotation-maxRotation)/maxRotation*(mate?.3:1.);
        if (!mate && closest<1.35)
            localScore+=clearanceExitRisk(ball,heading,length,conditions.rolloutDecay,obstacles);
        Kick next{endpoint,length,0.,false,action,true,mate};
        if (previous && duelPriority(previous->kick)==duelPriority(next))
            localScore-=duelContinuity(heading,previousHeading);
        if (duelPriority(next)<duelPriority(best) ||
            (duelPriority(next)==duelPriority(best) && localScore<bestScore)) {
            best=next;
            bestScore=localScore;
        }
    }
    return best.rating>=0.?best:duelBlock(ball,f);
}
}  // namespace bhuman_play_ball
