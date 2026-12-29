#pragma once

#include <array>
#include <limits>
#include <optional>
#include "utils/team_play.h"
#include "utils/kick_distance.h"

namespace pass_plan {
using team_play::Point;
using team_play::distance;
using team_play::dot;

struct GoalSector { Point target; double opening = 0.; };
inline GoalSector goalSector(Point ball, double goalX, double goalWidth, const std::vector<Point>& blockers) {
    GoalSector best{{goalX,0.},0.};
    if (goalX-ball.x<.08 || goalWidth<.5) return best;
    const double inset=.19;
    const double low=std::atan2(-goalWidth*.5+inset-ball.y,goalX-ball.x);
    const double high=std::atan2(goalWidth*.5-inset-ball.y,goalX-ball.x);
    std::vector<std::pair<double,double>> sectors;
    for (auto p:blockers) {
        const auto range=distance(ball,p);
        if (p.x<ball.x+.06 || p.x>goalX+.12 || range<.10) continue;
        const auto center=std::atan2(p.y-ball.y,p.x-ball.x);
        const auto margin=std::asin(std::min(1.,.31/range));
        if (center+margin>low && center-margin<high)
            sectors.emplace_back(std::max(low,center-margin),std::min(high,center+margin));
    }
    std::sort(sectors.begin(),sectors.end());
    double start=low;
    const auto consider=[&](double end) {
        if (end-start<=best.opening) return;
        best.opening=end-start;
        best.target={goalX,ball.y+(goalX-ball.x)*std::tan((start+end)*.5)};
    };
    for (const auto& interval:sectors) {
        consider(interval.first);
        start=std::max(start,interval.second);
    }
    consider(high);
    return best;
}

inline double shotClearance(Point ball, Point target, const std::vector<Point>& obstacles) {
    const double aim=std::atan2(target.y-ball.y,target.x-ball.x);
    double clearance=3.14;
    for (auto p:obstacles) {
        const auto range=distance(p,ball);
        if (range<.08 || p.x<ball.x+.06 || p.x>target.x+.12) continue;
        const auto angle=std::abs(team_play::angle(std::atan2(p.y-ball.y,p.x-ball.x)-aim));
        clearance=std::min(clearance,std::max(0.,angle-std::asin(std::min(1.,.30/range))));
    }
    return clearance;
}

inline Point kickoffTarget(Point field, const std::vector<Point>& opponents) {
    // DirectKickOff: choose an open sector near the forward direction.
    const double length=std::hypot(field.x*.50,field.y*.50);
    Point best{length,0.};
    double score=-1e9;
    for (double a : {0.,.24,-.24,.43,-.43,.68,-.68}) {
        const Point end{length*std::cos(a),length*std::sin(a)};
        const double value=std::min(1.7,team_play::laneClearance({},end,opponents))-.26*std::abs(a);
        if (value>score) { score=value; best=end; }
    }
    return best;
}
inline double passKickLength(double length,Point angleOrigin,Point target,Point receiver) {
    const auto error=std::abs(team_play::angle(std::atan2(receiver.y-angleOrigin.y,receiver.x-angleOrigin.x)-
                                              std::atan2(target.y-angleOrigin.y,target.x-angleOrigin.x)));
    const auto blend=std::clamp(error/(15.*3.141592653589793/180.),0.,1.);
    return (1.-blend)*std::max(10.,3.*length)+blend*length;
}
inline double kickLength(Point ball,Point target,Point receiver) {
    return passKickLength(distance(ball,target),ball,target,receiver);
}
inline double nativePassKickLength(Point fieldBall,Point relativeBall,Point target,Point receiver) {
    // Keep the release's two origins: updateKickParameters uses field
    // distance, while scaleKickStrength subtracts positionRelative from
    // both field endpoints. Changing this changes the shots sent by the
    // same PassToTeammate situation on different parts of the pitch.
    return passKickLength(distance(fieldBall,target),relativeBall,target,receiver);
}
inline Point receivePosition(Point ball,Point target,Point halfField,bool nativeMinimum=true) {
    // ReceivePass walks to the communicated point, at least four metres down the ray.
    const auto length=distance(ball,target);
    if (nativeMinimum && length>1e-6 && length<4.)
        target={ball.x+(target.x-ball.x)*4./length,ball.y+(target.y-ball.y)*4./length};
    return {std::clamp(target.x,-halfField.x+.18,halfField.x-.18),
            std::clamp(target.y,-halfField.y+.18,halfField.y-.18)};
}

// One preparation per advertised pass. The four-metre ray starts at the
// placement, never at a ball that has already travelled down that ray.
struct ReceivePreparation {
    Point origin{};
    bool moving=false;

    void observe(Point ball,Point velocity,bool fresh) {
        if (fresh && std::hypot(velocity.x,velocity.y)>.27 && distance(ball,origin)>.15)
            moving=true;
    }
    Point position(Point robot,Point target,Point half,bool freeKick,bool inFlight) const {
        // If the trajectory is temporarily unavailable, hold and look at
        // the ball. Neither the old waypoint nor its extension is a block.
        return moving || inFlight ? robot : receivePosition(origin,target,half,freeKick);
    }
};

inline double faceBall(Point robot,Point ball,double fallback) {
    return distance(robot,ball)>.10?std::atan2(ball.y-robot.y,ball.x-robot.x):fallback;
}
struct FocusWalk { double vx,vy,yaw; };
enum class WalkIntent { position, receive, approach, restart, guard, keeperGuard };
struct WalkLimits { double forward,lateral,yaw; };
constexpr WalkLimits kK1WalkLimits{2.,1.5,1.8};

// WalkToPose uses distance-dependent limits and intersects the direction of
// travel with a coupled speed envelope. Keep the target of interest in view
// during long moves and give the final pose (or incoming ball) priority on arrival.
inline FocusWalk focusWalk(double x,double y,double turn,WalkIntent intent,WalkLimits limits,
                          double ballRange=std::numeric_limits<double>::infinity(),
                          bool stagingWaypoint=false) {
    const bool restart=intent==WalkIntent::restart;
    const bool receiving=intent==WalkIntent::receive || intent==WalkIntent::approach;
    const auto band=[](double value,double begin,double end) {
        const double t=std::clamp((value-begin)/(end-begin),0.,1.);
        return t*t*(3.-2.*t);
    };
    const auto mix=[](double near,double far,double blend) { return near+(far-near)*blend; };
    const double distance=std::hypot(x,y);
    const double space=band(ballRange,.75,2.30);
    const double far=band(distance,.55,2.20)*space;
    double forward=.80, backward=.48, side=.55, rotation=1.35;
    if (intent==WalkIntent::position) {
        forward=mix(forward,limits.forward,far);
        side=mix(side,limits.lateral,far);
        backward=mix(backward,std::min(1.,limits.forward),far);
        rotation=mix(rotation,limits.yaw,far);
        // WalkToPoseEngine: travel diagonally toward a distant position
        // within the target-of-interest cone; close to arrival face the ball.
        const double bearing=std::atan2(y,x);
        const double fromFacing=team_play::angle(bearing-turn);
        // An already aligned robot can strafe immediately. Only turn away
        // from the ball when it avoids a long, slow backward route.
        const double travelTurn=std::copysign(.70*band(std::abs(fromFacing),1.25,2.55),fromFacing);
        turn=team_play::angle(turn+far*travelTurn);
    } else if (receiving) {
        const double room=band(distance,.40,1.35)*space;
        forward=mix(.72,1.,room);
        backward=mix(.43,.60,room);
        // Use the same 1 m/s ceiling in any direction, so a receiver
        // can prepare sideways at distance without running through a ball.
        side=mix(.53,1.,room);
        rotation=limits.yaw;
    } else if (restart) {
        forward=.65; backward=.43; side=.43; rotation=.88;
    } else if (intent==WalkIntent::keeperGuard) {
        // Ordinary goal coverage stays quiet near the standing point.
        // A longer trip across the goal need not use the duel-block cap.
        forward=1.; backward=.55; side=mix(.50,.90,band(distance,.25,1.20)); rotation=limits.yaw;
    } else {
        forward=1.; backward=.50; side=.50; rotation=limits.yaw;
    }
    forward=std::min(forward,limits.forward);
    backward=std::min(backward,limits.forward);
    side=std::min(side,limits.lateral);
    const double magnitude=std::abs(turn);
    double faceScale=std::clamp((1.75-magnitude)/1.30,receiving?.10:.32,1.);
    // Short-ball braking and restart waypoints need finer control than
    // the ordinary 10 cm tolerance for a positioning target.
    const bool precise=(restart && stagingWaypoint) || intent==WalkIntent::approach;
    const bool settled=precise ? distance<.025 : std::abs(x)<.10 && std::abs(y)<.10;
    const double yawLimit=std::min(rotation,limits.yaw);
    const double yaw=(settled && magnitude<.14)?0.:std::clamp(2.*turn,-yawLimit,yawLimit);
    if (settled) return {0.,0.,yaw};
    if (intent==WalkIntent::position) {
        // Blend out the extra near-pose rotation penalty only on long,
        // visible routes with a modest heading correction. MotionCore
        // still limits translation using the requested turn rate.
        faceScale=mix(faceScale,1.,far*(1.-band(magnitude,.65,1.15)));
        // Stop within the remaining travel at the K1 walk ramp's nominal
        // deceleration instead of asking for a full step through the target.
        const double brake=std::sqrt(2.*std::max(0.,distance-.06));
        forward=std::min(forward,brake);
        backward=std::min(backward,brake);
        side=std::min(side,brake);
    }
    const double along=x>=0.?forward:backward;
    const double vx=along>0.?1.45*x:0., vy=side>0.?1.45*y:0.;
    const double combined=std::max(1.,std::hypot(along>0.?vx/along:0.,side>0.?vy/side:0.));
    const double scale=std::min(faceScale/combined,receiving?1./std::hypot(vx,vy):1.);
    return {vx*scale,vy*scale,yaw};
}
inline double flightTime(double metres,double speed,double deceleration) {
    const double arrivalSquared=speed*speed-2.*deceleration*metres;
    if (arrivalSquared<0. || speed<=0.) return std::numeric_limits<double>::infinity();
    return 2.*metres/(speed+std::sqrt(arrivalSquared));
}
// The field interception fallback was timed against the perception model.
// For an announced pass, keep its stance only if the ball still reaches it
// on this surface and the original walking step has enough time to finish.
inline double receiveFallbackTime(double eta,double speed,double modelDecay,double passDecay) {
    if (!(eta>0. && speed>0. && modelDecay>0. && passDecay>0.) || eta>speed/modelDecay) return 0.;
    if (modelDecay==passDecay) return eta;
    const double travel=(speed-.5*modelDecay*eta)*eta;
    const double t=flightTime(travel,speed,passDecay);
    return std::isfinite(t) && t+.02>=eta ? t : 0.;
}
// A pass can be deflected yet remain safely playable by its intended
// receiver. Grow the corridor with distance so it matches the sender's
// departure cone; a fixed lateral band rejects otherwise catchable passes.
inline bool onReceiveCourse(Point origin,Point target,Point ball) {
    const Point ray{target.x-origin.x,target.y-origin.y};
    const double length=std::hypot(ray.x,ray.y);
    if (length<.4) return false;
    const Point delta{ball.x-origin.x,ball.y-origin.y};
    const auto along=dot(ray,delta)/length;
    const auto lateral=std::abs(ray.x*delta.y-ray.y*delta.x)/length;
    return along>.28 && lateral<.55+.42*along;
}

// Leave a pass to its designated receiver only while motion and position
// both agree with the advertised route. Lateral outlets obey the same rule.
inline bool rollingOnRoute(Point origin, Point target, Point ball, Point velocity) {
    const Point route{target.x-origin.x,target.y-origin.y};
    const Point progress{ball.x-origin.x,ball.y-origin.y};
    const double length=std::hypot(route.x,route.y), speed=std::hypot(velocity.x,velocity.y);
    return length>.5 && speed>.27 && dot(route,velocity)>.55*length*speed &&
        dot(route,progress)<(length+1.2)*length && onReceiveCourse(origin,target,ball);
}

// InterceptBallInformationProvider remembers the last addressed ray briefly
// even if kick execution clears passTarget before the next team packet.
struct ReservedLane {
    Point origin{},target{};
    int receiver=0;
    double sentAt=-1.;
    bool yielding=false;
    int sender=0;
    uint32_t session=0;
    uint8_t token=0;
    double flightAt=-1.;

    void announce(int from,uint32_t radioSession,const team_play::Intent& offer,Point start,double sent) {
        if (sent<sentAt) return;
        // Retransmission may refresh the ray, but not the election window.
        if (sender!=from || session!=radioSession || receiver!=offer.offerTo || token!=offer.token ||
            !team_play::inFlight(offer)) flightAt=-1.;
        if (flightAt<0. && team_play::inFlight(offer)) flightAt=sent;
        sender=from;
        session=radioSession;
        receiver=offer.offerTo;
        token=offer.token;
        origin=start;
        target=team_play::target(offer);
        sentAt=sent;
    }

    bool current(double now) const {
        return receiver && now>=sentAt && now-sentAt<2.;
    }

    // Keep the address for a near-ball bid check, never for a longer walk veto.
    int recentReceiver(double now) const {
        return flightAt>=0. && now>=flightAt && now-flightAt<4. ? receiver : 0;
    }

    bool matches(double now,Point ball,Point velocity) const {
        if (!current(now)) return false;
        const Point ray{target.x-origin.x,target.y-origin.y};
        const Point progress{ball.x-origin.x,ball.y-origin.y};
        const double length=distance(origin,target);
        const double speed=std::hypot(velocity.x,velocity.y);
        constexpr double cos20=.9396926207859084;
        return length>.5 && speed>.27 && distance(origin,ball)>.15 &&
            dot(ray,progress)<(length+1.2)*length &&
            dot(ray,progress)>cos20*length*distance(origin,ball) &&
            dot(ray,velocity)>cos20*length*speed;
    }
};

inline bool inCollectionZone(Point origin, Point target, Point ball, Point receiver) {
    const Point route{target.x-origin.x,target.y-origin.y};
    const double length=std::hypot(route.x,route.y);
    const Point progress{ball.x-origin.x,ball.y-origin.y};
    return length>.5 && distance(receiver,ball)<2.8 && dot(route,progress) > length*std::min(1.,.38*length) &&
        dot(route,progress)<(length+.95)*length && onReceiveCourse(origin,target,ball);
}
inline bool collectableStop(Point origin, Point target, Point ball, Point velocity, Point receiver) {
    return std::hypot(velocity.x,velocity.y)<.54 && inCollectionZone(origin,target,ball,receiver);
}

constexpr double receiveToeOffset=.20;
constexpr double receiveStandOff=.30;

// Use the last incoming direction even when the speed estimate drops out.
// Turning towards a stopped ball alone must not count as stepping onto its line.
struct ReceiveLine {
    double lateral, heading;
    bool inFront;

    bool aligned() const { return inFront && std::abs(lateral)<=.16; }
    double toFeet(Point robot,double yaw,Point ball) const {
        return (ball.x-robot.x)*std::cos(heading)+(ball.y-robot.y)*std::sin(heading)
            -receiveToeOffset*std::cos(heading-yaw);
    }
    Point stance(Point robot,double advance=0.) const {
        // lateral is measured along the normal of the incoming line, not
        // along the robot's current left axis. Convert to body axes only at actuation.
        const double c=std::cos(heading), s=std::sin(heading);
        return {robot.x+c*advance-s*lateral,robot.y+s*advance+c*lateral};
    }
};
inline ReceiveLine receiveLine(Point robot, double yaw, Point ball, Point incoming) {
    const double heading=std::atan2(-incoming.y,-incoming.x);
    const Point offset{ball.x-robot.x,ball.y-robot.y};
    const double lateral=dot(offset,{-std::sin(heading),std::cos(heading)});
    const bool ahead=dot(offset,{std::cos(yaw),std::sin(yaw)})>0. && dot(offset,incoming)<0.;
    return {lateral,heading,ahead};
}

struct ReceiveRollout {
    double remaining=0., arrivalSpeed=0., gap=0.;
};

// Project the toe onto the incoming line. A positive gap means the ball
// stops short of the feet even if the receiver holds its current stance.
inline ReceiveRollout receiveRollout(double toFeet,double speed,double decay) {
    if (!(toFeet>=0. && speed>=0. && decay>0.)) return {};
    const double remaining=speed*speed/(2.*decay);
    return {remaining,std::sqrt(std::max(0.,speed*speed-2.*decay*toFeet)),toFeet-remaining};
}

inline double shortPassLimit(double gap) {
    if (gap>.80) return .50;
    if (gap>.50) return .30;
    if (gap>receiveStandOff) return .15;
    return 0.;
}

// Bound the next request so even one more step and the camera delay leave
// room to brake at the K1 walk ramp's 1 m/s². Check both the predicted stop
// and a ball which continues at its current speed throughout braking.
inline double approachLimit(ReceiveRollout roll,double toFeet,double speed,double age) {
    const double delay=.20+age;
    const double room=roll.gap-receiveStandOff;
    const double closingRoom=toFeet-receiveStandOff-speed*delay;
    if (!(room>0. && closingRoom>0.)) return 0.;
    const double brake=std::sqrt(delay*delay+2.*room)-delay;
    const double closing=std::sqrt((delay+speed)*(delay+speed)+2.*closingRoom)-(delay+speed);
    return std::min({shortPassLimit(roll.gap),brake,closing});
}

struct ReceiveApproach {
    Point anchor{};
    double first=-1., last=-1., measuredSpeed=0., limit=0.;
    int frames=0;
    ReceiveRollout prediction;

    // Positions and velocities here share a fixed frame (odometry on the
    // robot). Independent captures must corroborate a short, approaching roll.
    double observe(bool eligible,Point ball,Point velocity,double stamp,double now,
                   double toFeet,double speed,double decay) {
        const double age=now-stamp;
        const double seenSpeed=std::hypot(velocity.x,velocity.y);
        if (!(stamp>=0. && age>=0. && age<=.15)) {
            *this={};
            return 0.;
        }
        if (!eligible || !(seenSpeed>.10 && speed>.10)) {
            *this={};
            prediction=receiveRollout(toFeet,std::max(speed,seenSpeed),decay);
            return 0.;
        }
        if (stamp<last || stamp-last>.20 || first<0.) {
            *this={};
            anchor=ball;
            first=stamp;
        }
        if (stamp>last) ++frames;
        last=stamp;
        const double dt=stamp-first;
        if (dt>=.08 && frames>=3) {
            const Point delta{ball.x-anchor.x,ball.y-anchor.y};
            const double moved=std::hypot(delta.x,delta.y);
            if (moved<.008 || dot(delta,velocity)<.75*moved*seenSpeed) {
                *this={};
                return 0.;
            }
            measuredSpeed=moved/dt;
            anchor=ball;
            first=stamp;
            frames=1;
        }
        // The faster estimate gives the longer roll. A single low filter
        // reading must never turn a reachable ball into a forward step.
        const double fastest=std::max({speed,seenSpeed,measuredSpeed});
        prediction=receiveRollout(toFeet,fastest,decay);
        const double safe=approachLimit(prediction,toFeet,fastest,age);
        // Brake immediately. After braking, require another observation
        // window and 4 cm of clearance before starting a new approach.
        constexpr double hysteresis=.04;
        if (safe<.04 || (limit==0. && prediction.gap<receiveStandOff+hysteresis)) {
            limit=0.;
            measuredSpeed=0.;
            anchor=ball;
            first=stamp;
            frames=1;
        } else if (measuredSpeed>0.) {
            const double upshift=shortPassLimit(prediction.gap-hysteresis);
            limit=limit==0. ? safe : std::min(safe,std::max(limit,upshift));
        }
        return limit;
    }
};

// A single zero from the velocity filter is common on a fast pass. Check
// independent captures in a fixed frame, including motion during the window.
struct ReceiveStop {
    Point anchor{};
    double first=-1., last=-1.;
    int frames=0;
    bool collecting=false;

    bool observe(Point position,double speed,double stamp,double now) {
        if (!(speed<.15 && stamp>=0. && now>=stamp && now-stamp<=.15)) {
            *this={};
            return false;
        }
        if (stamp<last || stamp-last>.20 || first<0. || distance(position,anchor)>.04) {
            anchor=position;
            first=stamp;
            frames=1;
            collecting=false;
        } else if (stamp>last) ++frames;
        last=stamp;
        return frames>=3 && stamp-first>=.20;
    }

    // Lateral sway after stepping onto the line must not restart alignment.
    // A moving ball or a broken track resets the stop evidence above.
    bool allowPickup(bool stopped,bool aligned,Point position) {
        // Measure renewed motion from the confirmed stop. The last few
        // centimetres of deceleration belong to the preceding roll.
        if (stopped && aligned && !collecting) anchor=position;
        collecting=stopped && (collecting || aligned);
        return collecting;
    }
};

// Motion equivalent of InterceptBallProvider for a K1 velocity interface.
// Prefer a reachable point on the measured line to the communicated
// destination. Put a toe in the line, rather than the centre of the hips.
struct ReceiveContact {
    Point stance;
    double yaw=0., seconds=0.;
    bool valid=false;
};

// Keep the kickoff receiver at its assigned depth until it can meet the
// roll. Time the lateral correction at the toes, not at a distant contact.
// A ball stopping well short still needs the speed-limited approach.
inline ReceiveContact openingCover(Point robot,double yaw,Point ball,Point velocity,double decay) {
    const double speed=std::hypot(velocity.x,velocity.y);
    const auto line=receiveLine(robot,yaw,ball,velocity);
    if (!line.inFront || speed<.32 || decay<=0.) return {};
    const double eta=flightTime(std::max(0.,line.toFeet(robot,yaw,ball)),speed,decay);
    if (!std::isfinite(eta)) return {};
    // Project the correction onto the robot's left axis while it turns.
    // A diagonal incoming line must not reintroduce a forward component.
    const double lateral=line.lateral*std::cos(line.heading-yaw);
    const Point stance{robot.x-lateral*std::sin(yaw),robot.y+lateral*std::cos(yaw)};
    return {stance,line.heading,std::max(.08,eta),true};
}

// Do not send two nearby players to the same block. Only contend with a
// reachable teammate in the same contact area. Break near ties consistently
// even when the local active-role votes differ.
inline bool yieldContact(const ReceiveContact& ours,int self,const ReceiveContact& other,int id) {
    if (!ours.valid || !other.valid || distance(ours.stance,other.stance)>.85) return false;
    if (std::abs(ours.seconds-other.seconds)>.12) return other.seconds<ours.seconds;
    return id<self;
}
inline double interceptLateralReach(WalkLimits limits) {
    // A velocity request is not guaranteed real displacement. Leave some
    // room for gait, support-foot switches and control/vision delay.
    return std::max(.01,.73*limits.lateral);
}
inline ReceiveContact receiveContact(Point robot,double yaw,Point ball,Point velocity,
                                      double deceleration,Point half,bool imminent=false,
                                      WalkLimits limits=kK1WalkLimits) {
    const double speed=std::hypot(velocity.x,velocity.y);
    if (speed<.32 || deceleration<=0.) return {};
    const Point ray{velocity.x/speed,velocity.y/speed};
    const Point side{-ray.y,ray.x};
    const Point rel{robot.x-ball.x,robot.y-ball.y};
    if (dot(rel,ray)<=0.) return {};
    const double lateral=team_play::dot(rel,side);
    const double toeSide=std::abs(lateral)>.04?std::copysign(.065,lateral):.065;
    const double limit=std::min(3.0,speed/deceleration);
    const double facing=std::atan2(-ray.y,-ray.x);
    const double turn=std::abs(team_play::angle(facing-yaw));
    const Point forward{std::cos(yaw),std::sin(yaw)}, left{-forward.y,forward.x};
    for (double t=.10;t<=limit+.001;t+=.08) {
        const double s=(speed-.5*deceleration*t)*t;
        const Point hit{ball.x+s*ray.x,ball.y+s*ray.y};
        const Point stance{hit.x+receiveToeOffset*ray.x+toeSide*side.x,hit.y+receiveToeOffset*ray.y+toeSide*side.y};
        if (std::abs(stance.x)>half.x || std::abs(stance.y)>half.y) break;
        const Point step{stance.x-robot.x,stance.y-robot.y};
        const double x=team_play::dot(step,forward), y=team_play::dot(step,left);
        const double forward=std::max(.01,std::min(x<0.?.50:.90,limits.forward));
        const double translation=std::hypot(x/forward,y/interceptLateralReach(limits));
        if (translation<=std::max(0.,t-.13)+.17 &&
            (imminent || turn/std::max(.01,limits.yaw)<=t+.35 || distance(robot,stance)<.28))
            return {stance,facing,t,true};
    }
    return {};
}
inline FocusWalk interceptWalk(double x,double y,double turn,double seconds,WalkLimits limits=kK1WalkLimits) {
    // WalkToPoint's target of interest stays on the arriving ball. For a
    // time-critical block translate and orient simultaneously.
    const double gain=std::clamp(1./std::max(.30,seconds-.10),1.45,3.30);
    // Near contact prefer a planted step to running forwards through
    // the ball. Keep the lateral command available for the final block.
    const bool near=seconds<.38 && std::abs(x)<.30;
    const double forward=std::max(0.,std::min(limits.forward,near?.26:1.10));
    const double backward=std::max(0.,std::min(limits.forward,near?.18:.58));
    const double side=std::max(0.,limits.lateral);
    const double yawLimit=std::max(0.,limits.yaw);
    const double yaw=std::abs(turn)<.08?0.:std::clamp(1.8*turn,-yawLimit,yawLimit);
    const double vx=std::abs(x)<.045?0.:std::clamp(gain*x,-backward,forward);
    const double vy=std::abs(y)<.045?0.:std::clamp(gain*1.20*y,-side,side);
    const double along=vx<0.?backward:forward;
    const double turnDemand=yawLimit>0.?std::abs(yaw)/yawLimit:0.;
    const double scale=(1.-.22*turnDemand)/std::max(1.,std::hypot(along>0.?vx/along:0.,side>0.?vy/side:0.));
    return {vx*scale,vy*scale,yaw};
}
inline bool useInterceptStep(double x,double y,double seconds) {
    // Walk to a distant interception stance at normal gait first. The
    // phase override solves the next foot placement; use it for the final
    // step or to keep an already nearby ball from slipping between feet.
    return seconds>0. && (seconds<=.75 || std::hypot(x,y)<=.55);
}
inline bool useReceiveInterceptStep(double x,double y,double turn,double seconds,double range,
                                    std::optional<double> forwardLimit) {
    // Motion replaces both axes with a foot-placement step and cannot
    // enforce a lateral-only command or a short-ball speed limit.
    return !forwardLimit && seconds>0. && seconds<=.50 &&
        range>=0. && range<.95 && std::abs(x)<receiveToeOffset &&
        std::hypot(x,y)<.40 && std::abs(turn)<.30;
}
inline bool receiveKeepsMotion(bool established,bool rolling,bool collect,bool grace) {
    return established && (rolling || collect || grace);
}
enum class ReceiveFlight { pending, inferred, reported };
inline bool replacesReceive(ReceiveFlight held, bool same, bool newer, bool validOffer,
                            bool inFlight, bool armed, double sentAt, double impulse) {
    if (same || !newer) return false;
    // A trusted departure supersedes a different requested receiver. A
    // published flight survives the sender's normal return to PlayBall.
    if (held==ReceiveFlight::pending || (validOffer && inFlight)) return true;
    if (held==ReceiveFlight::reported) return false;
    // The inference is provisional. A newer armed route or a withdrawal
    // sent before the observed impulse disproves the old receiver identity.
    return (validOffer && armed) || (impulse>=0. && sentAt<impulse);
}
// B-Human runs PlayBall ahead of ReceivePass, with a separate motion override
// for an actual intercept. An advertised pass, team-only ball or retrieval can
// guide a support player but cannot take the ball skill from the active player.
inline bool receiveOverridesPlayBall(bool established, bool locallyArriving,
                                     bool reachableBlock, bool completingBlock) {
    return established && ((locallyArriving && reachableBlock) || completingBlock);
}
inline bool receiveTakesMotion(bool established, bool locallyArriving, bool reachableBlock,
                               bool completingBlock, bool collecting, bool executingNearKick,
                               double eta) {
    const bool imminent=eta>0. && eta<=.20;
    return receiveOverridesPlayBall(established,locallyArriving,
        reachableBlock && (!executingNearKick || imminent),completingBlock) ||
        (collecting && !executingNearKick);
}
inline bool continueReceiveBlock(double observationAge, double sincePlan, double eta,
                                 double range, bool rollingAndApproaching, bool opponentAtBall) {
    // Do not start a new intercept on stale vision. If a single frame is
    // missing, finish the recent near intercept pose rather than issuing a
    // kick command between two observations of the same arriving pass.
    return observationAge>.15 && observationAge<.24 && sincePlan>=0. && sincePlan<.16 &&
        eta>=-.07 && eta<.48 && range<1.75 && rollingAndApproaching && !opponentAtBall;
}
inline bool finishCloseReceiveStep(double sincePlan,double eta,double range,double speed,bool contested,
                                  double radialSpeed=0.) {
    // Passing the torso's projected center can happen before the swing foot
    // reaches the ball. Keep one recent, close step; do not lock play to a
    // missed or contested ball once it leaves the immediate contact area.
    return !contested && sincePlan>=0. && sincePlan<.22 && eta>=-.06 && eta<=.38 &&
        range<.57 && speed>.32 && speed<2.60 && radialSpeed<=.20;
}

// Motion state, independent of the life of a pass token. Only a locally
// reachable crossing can start it. A missed image may finish one close
// step, but must not refresh its timestamp or create a new interception.
struct LocalBlock {
    ReceiveContact last{};
    double plannedAt=-1.;

    ReceiveContact update(ReceiveContact candidate,double now,double age,double range,
                          double speed,double radial,bool executingKick) {
        if (candidate.valid && age>=0. && age<=.15 && speed>=.32 && radial<0. &&
            (!executingKick || candidate.seconds<=.20)) {
            last=candidate;
            plannedAt=now;
            return last;
        }
        const double elapsed=now-plannedAt, remaining=last.seconds-elapsed;
        if (last.valid && age>=0. && age<.24 && speed>.32 && radial<=0. &&
            (!executingKick || remaining<=.20) &&
            (continueReceiveBlock(age,elapsed,remaining,range,true,false) ||
             finishCloseReceiveStep(elapsed,remaining,range,speed,false,radial))) {
            auto result=last;
            result.seconds=std::max(.08,remaining);
            return result;
        }
        *this={};
        return {};
    }
};
// Receiving can stop owning the walking command before possession is
// acknowledged. Require an observed change that normal carpet friction
// cannot explain; proximity or a predicted crossing alone is not a touch.
inline bool observedTrap(Point before,Point after,double dt,double decay) {
    const double incoming=std::hypot(before.x,before.y), outgoing=std::hypot(after.x,after.y);
    return dt>0. && dt<=.22 && incoming>=.75 && outgoing<1.45 &&
        incoming-outgoing>decay*dt+.30 && distance(before,after)>.55;
}
inline bool playableAfterTrap(double elapsed,Point relative,Point velocity) {
    if (!(elapsed>=0. && elapsed<=.85 && relative.x>=-.04 &&
          std::abs(relative.y)<.30 && std::hypot(relative.x,relative.y)<.52 &&
          std::hypot(velocity.x,velocity.y)<=.80)) return false;
    // A still incoming pass needs its receiving step. Conversely a glancing
    // rebound that is already leaving the feet needs retrieving, not a kick.
    if (dot(relative,velocity)<-.02) return false;
    const Point ahead{relative.x+.20*velocity.x,relative.y+.20*velocity.y};
    return ahead.x>=-.04 && std::abs(ahead.y)<.30 && std::hypot(ahead.x,ahead.y)<.62;
}
// A toe block can redirect the ball off the advertised course. Only the
// robot that has already met this pass gets a short chance to retrieve it.
inline bool inRetrievalWindow(double secondsSinceNear,double range,bool owner) {
    return secondsSinceNear>=0. && secondsSinceNear<(owner?2.6:.7) &&
        range<(owner?2.05:1.05);
}
inline bool retrieveAfterContact(double secondsSinceNear,double range,double speed,bool owner) {
    return speed<1.75 && inRetrievalWindow(secondsSinceNear,range,owner);
}

// Once the opening receiver is lined up, waiting for a soft pass to reach
// the toes can cost seconds. Require two consistent moving camera samples:
// a single velocity dropout on a fast cross must not start a forward run.
inline bool meetOpeningRoll(Point relative,Point velocity,Point previous,double dt,
                            double captureSpeed,double radialSpeed,const ReceiveLine& line,double turn) {
    constexpr double maxSpeed=.80;
    const double speed=std::hypot(velocity.x,velocity.y), before=std::hypot(previous.x,previous.y);
    return dt>0. && dt<=.18 && captureSpeed>.10 && captureSpeed<=maxSpeed &&
        speed<=maxSpeed && before>.10 && before<=maxSpeed &&
        radialSpeed<-.10 && -radialSpeed>.80*speed && dot(velocity,previous)>.80*speed*before &&
        relative.x>.48 && std::hypot(relative.x,relative.y)<=1.50 &&
        line.aligned() && std::abs(turn)<.30;
}

// Only the addressed owner may retire the receive walk early. This does
// not imply possession. A new pass identity resets the latch with its plan.
struct ReceiveRelease {
    double first=-1., range=0., last=-1.;
    bool separating=false, released=false;

    bool observe(double stamp,double distance,double outward,bool eligible,
                 bool nearRecently,bool confirmedRecovery,bool readyToCollect) {
        if (released) return true;
        if (stamp<0.) {
            *this={};
            return false;
        }
        // Observe even while finishing a block or waiting for the vote.
        // A second tick on the same capture can release but cannot confirm.
        if (stamp!=last) {
            if (!nearRecently || outward<.20 || distance<.45) {
                first=-1.;
                separating=false;
            } else if (first<0. || stamp<last || stamp-first>.18 || distance<range) {
                first=stamp;
                range=distance;
                separating=false;
            } else if (distance>range+.02) {
                separating=true;
                first=stamp;
                range=distance;
            }
            last=stamp;
        }
        released=eligible && (confirmedRecovery || readyToCollect || (nearRecently && separating));
        return released;
    }
};

struct ReceiveRebound {
    Point incoming{}, deflection{}, outgoing{};
    double incomingAt=-1., turnedAt=-1., confirmedAt=-1.;

    // A near miss also changes from approaching to receding. Require a
    // change of direction at a foot and a second capture moving out along
    // that new direction, both in the same fixed frame.
    void observe(Point ball,Point velocity,double stamp,bool atFoot,bool arriving,bool leaving) {
        if (confirmedAt>=0. || stamp<=incomingAt || stamp<=turnedAt) return;
        const double speed=std::hypot(velocity.x,velocity.y);
        const bool deflected=leaving && dot(incoming,velocity)<.65*std::hypot(incoming.x,incoming.y)*speed &&
            distance(incoming,velocity)>.55;
        if (turnedAt>=0.) {
            const Point delta{ball.x-deflection.x,ball.y-deflection.y};
            const double moved=std::hypot(delta.x,delta.y);
            if (stamp-turnedAt>.20 || dot(velocity,outgoing)<0.) {
                *this={};
            } else {
                // The first capture can fall mid-impact. Confirm against
                // the direction measured as the ball leaves the foot.
                if (deflected && moved>=.025 && dot(delta,velocity)>.70*moved*speed)
                    confirmedAt=stamp;
                return;
            }
        }
        if (atFoot && incomingAt>=0. && stamp-incomingAt<=.22 && deflected && speed>.20) {
            turnedAt=stamp;
            deflection=ball;
            outgoing=velocity;
        } else if (atFoot && arriving && speed>=.55) {
            incoming=velocity;
            incomingAt=stamp;
        }
    }

    bool checking(double now) const {
        return turnedAt>=0. && confirmedAt<0. && now-turnedAt<=.20;
    }

    bool recovering(double now,double range,bool owner) const {
        return confirmedAt>=0. && inRetrievalWindow(now-confirmedAt,range,owner);
    }
};
// Timestamped observations before the motion model adopts the request
// prevent a preceding clearance or incoming ball from becoming this pass.
// Acceleration must be bracketed by observations from the active model
// segment. A walk contact before adoption can still be visible afterwards.
inline bool bracketsKick(double before,double after,double adopted) {
    return adopted>0. && before>=adopted && after>before && after-before<.22;
}
// The model can start approaching at more than a metre. The commitment
// starts only near contact, and lasts at most one support-foot step.
constexpr double finalStepRange=.55;
constexpr double finalStepWindow=.34;

inline Point translatedPassTarget(Point origin,Point target,Point ball) {
    return {ball.x+(target.x-origin.x),ball.y+(target.y-origin.y)};
}

struct KickAdoption {
    struct Sample { double stamp; Point velocity; };
    std::vector<Sample> before;
    double at=-1.;
    void remember(double stamp, Point velocity) {
        if (stamp<0. || (!before.empty() && stamp<=before.back().stamp)) return;
        if (at>=0. && stamp>=at) return;
        before.push_back({stamp,velocity});
        while (before.size()>28 || stamp-before.front().stamp>.45) before.erase(before.begin());
    }
    bool newLaunch(double observed, Point origin, Point target, Point velocity, Point initial) const {
        if (at<0. || observed<=at) return false;
        Point old=initial;
        const Point ray{target.x-origin.x,target.y-origin.y};
        for (auto s=before.rbegin();s!=before.rend();++s) {
            if (s->stamp>=at) continue;
            if (at-s->stamp<=.24) old=s->velocity;
            break;
        }
        const double length=distance(origin,target);
        if (length<.25) return false;
        return dot({velocity.x-old.x,velocity.y-old.y},ray)>.34*length &&
            dot(velocity,ray)>.35*length;
    }
};
enum class Departure { still, onRoute, offRoute };
inline Departure classify(Point origin,Point target,Point now,Point velocity) {
    const Point route{target.x-origin.x,target.y-origin.y}, delta{now.x-origin.x,now.y-origin.y};
    const double length=std::hypot(route.x,route.y), moved=distance(now,origin);
    if (length<.5 || moved<.22) return Departure::still;
    const Point unit{route.x/length,route.y/length};
    const double forward=dot(delta,unit);
    const double across=std::abs(delta.x*unit.y-delta.y*unit.x);
    if (forward>.22 && across<.23+.58*forward &&
        (dot(velocity,unit)>.16 || forward>.45)) return Departure::onRoute;
    if (moved>.52 || (moved>.31 && std::hypot(velocity.x,velocity.y)>.55 && forward<.12))
        return Departure::offRoute;
    return Departure::still;
}
struct LaunchEvidence {
    Departure pending = Departure::still;
    double since = 0., last = 0.;
    Departure observe(Departure result, double stamp) {
        if (stamp <= last) return Departure::still;
        if (result != pending || stamp-last>.23) {
            pending=result;
            since=stamp;
        }
        last=stamp;
        return result!=Departure::still && last-since>=.045 ? result : Departure::still;
    }
};

inline bool launchImpulse(Point origin,Point target,Point before,Point after,double alignment=.72) {
    const Point ray{target.x-origin.x,target.y-origin.y};
    const double len=distance(target,origin), speed=std::hypot(after.x,after.y);
    if (len<.5 || speed<.35) return false;
    return dot({after.x-before.x,after.y-before.y},ray)>.34*len &&
        dot(after,ray)>alignment*speed*len;
}

inline Departure observeLaunch(LaunchEvidence& evidence, Point origin, Point target,
                                Point ball, Point velocity, double stamp) {
    auto measured=classify(origin,target,ball,velocity);
    const auto length=distance(origin,target);
    const Point ray{target.x-origin.x,target.y-origin.y};
    // A localization jump can satisfy the displacement test. Require
    // movement in the advertised direction as well, including when
    // confirming the last command after the strategy has been changed.
    if (measured==Departure::onRoute && dot(velocity,ray)<.24*length)
        measured=Departure::still;
    return evidence.observe(measured,stamp);
}

// A toe nudge can roll in the right direction while still under the taker's control.
// Keep the radio origin fixed; only the next strike is aligned from the settled ball.
constexpr double openingNudgeRadius = .50;
constexpr double openingSettledSpeed = .15;
struct OpeningDeparture {
    Point strikeFrom{};
    LaunchEvidence evidence;
    Point firstBall{};

    Departure observe(Point target, Point ball, Point velocity,
                      double stamp, double range) {
        if (stamp<=evidence.last) return Departure::still;
        if (distance(ball,strikeFrom)<=openingNudgeRadius) {
            if (range<=.60 && std::hypot(velocity.x,velocity.y)<openingSettledSpeed &&
                distance(ball,strikeFrom)>.12)
                strikeFrom=ball;
            return evidence.observe(Departure::still,stamp);
        }
        const auto result=observeLaunch(evidence,strikeFrom,target,ball,velocity,stamp);
        if (evidence.since==stamp) firstBall=ball;
        if (result==Departure::onRoute) {
            const Point delta{ball.x-firstBall.x,ball.y-firstBall.y};
            const Point route{target.x-strikeFrom.x,target.y-strikeFrom.y};
            if (dot(delta,route)<.025*distance(strikeFrom,target)) return Departure::still;
        }
        return result;
    }
};

// Local fallback when the sender's flight packet was lost. The first
// frame is a baseline, never proof: an armed report may arrive after a
// rebound is already on the announced line.
struct ReceiveLaunch {
    double last=-1., impulse=-1.;
    Point position, velocity;
    LaunchEvidence motion;
    bool observe(Point origin,Point target,Point point,Point speed,double stamp,double armedAt) {
        if (stamp<armedAt || stamp<=last) return false;
        if (last<0. || stamp-last>.23) {
            impulse=-1.;
            motion={};
        // Without a departure report, a kick on a nearby ray may actually
        // be a new pass to another receiver. Require closer agreement here.
        } else if (distance(position,origin)<.65 && launchImpulse(origin,target,velocity,speed,.90)) {
            impulse=stamp;
            motion={};
        }
        last=stamp;
        position=point;
        velocity=speed;
        if (impulse<0. || stamp-impulse>.42) return false;
        return observeLaunch(motion,origin,target,point,speed,stamp)==Departure::onRoute;
    }
};

// B-Human separates the pass address (ReceivePass) from deciding whether a
// moving ball crosses our path (InterceptBallInformationProvider). At our own
// lateral kickoff the receiver can miss the kick at centre, especially if the
// first trusted offer arrives late. Two distinct *local measurements* of an
// approaching ball can still authorize a block of this one addressed pass.
struct OpeningArrival {
    Point previous;
    std::optional<Point> settledBall;
    double first=-1., last=-1.;
    const char* reason="await_local_samples";

    bool observe(Point origin,Point target,Point robot,Point ball,Point velocity,
                 double stamp,double now,double decay,ReceiveContact reachable={}) {
        const auto reject=[&](const char* why) {
            reason=why; first=-1.; return false;
        };
        if (!std::isfinite(stamp) || !std::isfinite(now) || stamp<0. ||
            now<stamp || now-stamp>.15) return reject("stale_local_ball");
        if (stamp<=last) return false; // a 100 Hz tick is not another camera frame
        last=stamp;
        const Point route{target.x-origin.x,target.y-origin.y}, progress{ball.x-origin.x,ball.y-origin.y};
        const double length=std::hypot(route.x,route.y), speed=std::hypot(velocity.x,velocity.y);
        // Compare a nudge against our own view of the stationary ball, even
        // when the two robots disagree about the centre spot in field coordinates.
        if (speed<openingSettledSpeed && (distance(ball,origin)<=.90 ||
            (settledBall && distance(ball,*settledBall)<=openingNudgeRadius))) settledBall=ball;
        if (settledBall && distance(ball,*settledBall)<=openingNudgeRadius)
            return reject("near_strike_point");
        // Bridge an isolated filter dropout without accepting it as a second
        // sample. The next moving frame still has to satisfy the 250 ms limit.
        if (speed<.40) { reason="await_local_motion"; return false; }
        if (!(length>.65 && speed<=6. && decay>0. && std::isfinite(decay)) ||
            !(distance(robot,target)<=1.15)) return reject("no_opening_lane");
        const Point unit{velocity.x/speed,velocity.y/speed}, toUs{robot.x-ball.x,robot.y-ball.y};
        const double along=dot(progress,route)/length;
        const double across=std::abs(route.x*progress.y-route.y*progress.x)/length;
        if (!(along>openingNudgeRadius && along<length+.25 && across<.30+.20*along && dot(route,unit)>.84*length))
            return reject("off_opening_lane");
        const double distanceToUs=dot(toUs,unit);
        const double toFeet=std::max(0.,distanceToUs-receiveToeOffset);
        if (!(distanceToUs>.08 && distanceToUs<=2.55)) return reject("not_arriving");
        const auto roll=receiveRollout(toFeet,speed,decay);
        double eta;
        if (roll.gap<=0.) eta=2.*toFeet/(speed+roll.arrivalSpeed);
        else {
            // A diagonal ball may stop just short of the standing receiver.
            // Use the walking solver to qualify this roll for lateral cover.
            // Forward motion has its own short-pass and braking checks.
            const Point stop{ball.x+roll.remaining*unit.x,ball.y+roll.remaining*unit.y};
            if (!(distance(robot,stop)<=.80 && reachable.valid && reachable.seconds>0.))
                return reject("stops_short");
            eta=reachable.seconds;
        }
        const double miss=std::abs(toUs.x*unit.y-toUs.y*unit.x);
        // Start covering a wide pass before a particular footstep is
        // reachable. Waiting for a guaranteed block costs the whole crossing.
        if (eta>1.75 || miss>.95) return reject("outside_block");
        const double dt=stamp-first;
        if (first<0. || dt>.25) {
            previous=ball; first=stamp; reason="await_local_samples"; return false;
        }
        if (dt<.045) return false;
        const Point delta{ball.x-previous.x,ball.y-previous.y};
        const double moved=std::hypot(delta.x,delta.y), forward=dot(delta,unit);
        if (forward>=.045 && forward>.80*moved && forward>=.30*speed*dt &&
            moved<=.09+1.7*speed*dt) {
            reason="local_arrival"; return true;
        }
        // Do not repeatedly compare a new track or a localization jump to an
        // old sample. For a slow roll keep accumulating a resolvable baseline.
        if (forward<0. || moved>=.045 || dt>=.20) { previous=ball; first=stamp; }
        reason="inconsistent_local_motion"; return false;
    }
};

// When the only packet was the initial offer, the taker can wait 3.8 s for
// READY, then take several more seconds to strike. Remember an existing offer
// while fresh local perceptions keep the ball at centre or inbound on its
// lane. Silence alone, or a new sighting after losing the ball, cannot renew it.
struct OpeningLaneWatch {
    double seen=-1.;
    bool recent(double now) const { return seen>=0. && now>=seen && now-seen<=.65; }
    void observe(double stamp,double now,double sinceReport,bool inLane) {
        track(stamp,now,sinceReport>=0. && sinceReport<=3.8,inLane);
    }
    // With no radio offer, the lineup is our only assignment. A late kick
    // can outlast the slot hold, but a new sighting must not revive it.
    bool followSlot(double stamp,double now,double elapsed,bool holding,
                    Point slot,Point robot,Point ball,Point velocity) {
        return elapsed>=0. && elapsed<=10. &&
            track(stamp,now,holding,inLane({},slot,robot,ball,velocity)) &&
            rollingOnRoute({},slot,ball,velocity);
    }
    static bool inLane(Point origin,Point target,Point robot,Point ball,Point velocity) {
        if (!(distance(robot,target)<=1.15)) return false;
        // The sender's and receiver's independently localized centre spots
        // can differ, even though the receiver is watching the stationary ball.
        if (distance(origin,ball)<=.90 && std::hypot(velocity.x,velocity.y)<.55) return true;
        return rollingOnRoute(origin,target,ball,velocity) &&
            dot(velocity,{robot.x-ball.x,robot.y-ball.y})>0.;
    }
private:
    bool track(double stamp,double now,bool mayStart,bool inLane) {
        if (!inLane || !(stamp>=0. && now>=stamp && now-stamp<=.24) ||
            (!mayStart && !recent(now))) return false;
        seen=std::max(seen,stamp);
        return true;
    }
};

inline bool openingArrivalWindow(double sinceOpening,double sinceReport,bool hasTrustedOffer,bool laneStillSeen) {
    return sinceOpening>=0. && sinceOpening<=10. && sinceReport>=0. &&
        (hasTrustedOffer || laneStillSeen || (sinceOpening<=6. && sinceReport<=3.8));
}

}
