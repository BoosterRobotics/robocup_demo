#include "utils/pass_plan.h"
#include "utils/active_player.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>

namespace {
using pass_plan::Point;
struct Sample {
    double t, delay;       // image capture since P3 Unix 1796730936, seconds to Rerun write
    Point robot;           // metres, field frame (interpolated at capture)
    double yaw;            // radians, field frame
    Point ballInBody;      // metres, camera detection projected to ground: front/left
};

// T29/P3, 2026-12-08 19:55 own opening, token 125. All coordinates and
// delays below come from /image/detection_boxes and /field/robot in its
// 19:53:33 RRD. The debug stream is subsampled: reconstruct velocity by
// differencing successive field points, rather than making up extra
// frames or claiming these are the original per-tick filter outputs.
constexpr std::array<Sample,16> samples{{
    {1.192992,.104093,{-.323,3.049},-1.606,{2.86,.28}},
    {1.426321,.095419,{-.320,3.064},-1.601,{2.84,.36}},
    {1.626311,.098033,{-.323,3.069},-1.576,{2.69,.20}},
    {1.842968,.109748,{-.335,3.065},-1.590,{2.85,.40}},
    {2.092957,.087946,{-.347,3.060},-1.596,{2.79,.25}},
    {2.292951,.095906,{-.352,3.065},-1.574,{2.79,.35}},
    {2.492944,.110639,{-.351,3.056},-1.579,{2.88,.35}},
    {2.742934,.102729,{-.276,3.061},-1.645,{2.85,.38}},
    {2.959592,.098579,{-.216,3.083},-1.647,{2.82,.22}},
    {3.176254,.098184,{-.225,3.080},-1.621,{2.62,.31}},
    {3.409576,.083903,{-.263,3.049},-1.600,{2.29,.11}},
    {3.642900,.064130,{-.308,3.016},-1.576,{1.61,.14}},
    {3.842893,.107151,{-.327,3.020},-1.562,{1.37,.17}},
    {4.076217,.111824,{-.345,3.010},-1.526,{.86,.15}},
    {4.342874,.077727,{-.390,2.995},-1.398,{.42,.16}},
    {4.559532,.094032,{-.387,2.971},-1.162,{.03,.22}},
}};
constexpr Point target{-.38,2.88};
constexpr double offeredAt=3.615628;  // P3's first trusted offer in brain450.log (line 606909)

Point fieldBall(const Sample& s) {
    const double c=std::cos(s.yaw), sn=std::sin(s.yaw);
    return {s.robot.x+c*s.ballInBody.x-sn*s.ballInBody.y,
            s.robot.y+sn*s.ballInBody.x+c*s.ballInBody.y};
}
void check(bool ok,const char* explanation) {
    if (!ok) { std::cerr<<explanation<<'\n'; std::exit(1); }
}

void checkUnannouncedCrossing() {
    // Exercise unrestricted open play with the 19:12:17.446 sample and its
    // mirror. No opening assignment, offer or flight bit is supplied.
    using namespace pass_plan;
    for (double side : {-1.,1.}) {
        active_player::Agent me;
        me.position={-.95,side*2.99};
        me.yaw=-side*77.349*M_PI/180.;
        me.ball={{-.35,side*.89},{-.95,side*2.01},.051,true,false};
        const active_player::Field pitch{7.,4.5,2.,2.,1.5,4.9};
        const auto crossing=active_player::fieldIntercept(me,.10,pitch);
        check(crossing.motionCrossing.valid,"the non-active receiver missed a real incoming crossing");
        const auto b=me.ball.position, v=me.ball.velocity;
        const auto candidate=receiveContact(me.position,me.yaw,b,v,.10,{6.85,4.35});
        const double range=distance(b,me.position);
        const double radial=dot(v,{b.x-me.position.x,b.y-me.position.y})/range;
        LocalBlock block;
        const auto hit=block.update(candidate,10.,me.ball.age,range,std::hypot(v.x,v.y),radial,false);
        check(hit.valid && hit.seconds>.6 && hit.seconds<.8,"local crossing did not retain reachable contact time");
        const auto ballAtHit=team_play::advanceBall(b,v,hit.seconds,.10);
        const Point toe{hit.stance.x+receiveToeOffset*std::cos(hit.yaw),
                        hit.stance.y+receiveToeOffset*std::sin(hit.yaw)};
        check(std::abs(distance(ballAtHit,toe)-.065)<1e-6 &&
              std::abs(team_play::angle(hit.yaw-std::atan2(-v.y,-v.x)))<1e-6,
              "contact lost the toe offset or the incoming heading");
        const double dx=hit.stance.x-me.position.x,dy=hit.stance.y-me.position.y;
        const double c=std::cos(me.yaw),s=std::sin(me.yaw);
        const auto walk=interceptWalk(c*dx+s*dy,-s*dx+c*dy,team_play::angle(hit.yaw-me.yaw),hit.seconds);
        check(walk.vx>.3 && side*walk.vy<-.1 && side*walk.yaw>.1,
              "mirroring the incoming line must reverse lateral motion and turn, not erase forward travel");
        const auto line=receiveLine(me.position,me.yaw,b,v);
        const auto point=line.stance(me.position,.35);
        const auto aligned=receiveLine(point,me.yaw,b,v);
        check(std::abs(aligned.lateral)<1e-6 && std::abs(dot({point.x-me.position.x,point.y-me.position.y},
            {std::cos(line.heading),std::sin(line.heading)})-.35)<1e-6,
            "cover and short approach must reconstruct in the incoming frame, not body yaw");
        check(!block.update({},10.10,.19,range,2.,radial,false).valid,
              "do not continue a distant block blindly");
        me.ball.age=.18;
        check(!active_player::fieldIntercept(me,.1,pitch).motionCrossing.valid &&
              !block.update(candidate,11.,.18,range,2.,radial,false).valid,
              "stale vision started a new independent interception");
        check(!receiveContact(me.position,me.yaw,b,{-v.x,-v.y},.10,{6.85,4.35}).valid,
              "an outgoing ball was mistaken for another intercept");
    }
    const ReceiveContact close{{.15,.10},.15,.27,true};
    LocalBlock block;
    check(!block.update(close,10.,.05,.6,1.,-1.,true).valid &&
          block.update(close,10.,.05,.6,1.,-1.,false).valid,
          "an existing kick can only be interrupted for an imminent block");
    const auto coast=block.update({},10.11,.16,.58,1.,-1.,false);
    check(coast.valid && std::abs(coast.seconds-.16)<1e-6 && distance(coast.stance,close.stance)<1e-6 &&
          !block.update({},10.24,.29,.5,1.,-1.,false).valid,
          "one missed image may complete the same close step, never renew it");
    check(yieldContact(close,4,close,3) && !yieldContact(close,3,close,4) &&
          !yieldContact(close,4,{{1.10,.10},.10,.10,true},3) &&
          yieldContact(close,3,{{.12,.11},.10,.10,true},4),
          "only one of two nearby reachable teammates may own a coincident block");
}

void checkOpeningCover() {
    using namespace pass_plan;
    // Six Dec 24 kickoff rolls, tokens 120..125. First moving /pass/receive
    // sample in body coordinates; rotate field velocity by the nearest logged
    // yaw. These are input snapshots, not a simulated closed-loop trajectory.
    struct Roll { Point ball, velocity; };
    constexpr std::array<Roll,6> rolls{{
        {{2.230,-.191},{-2.685, .171}}, {{2.510, .069},{-1.118,-.102}},
        {{2.422, .340},{-1.379,-.118}}, {{2.245, .214},{-1.907,-.182}},
        {{2.252,-.076},{-1.774, .123}}, {{2.453, .284},{-1.719,-.242}},
    }};
    for (const auto& [b,v] : rolls) {
        const auto early=receiveContact({},0.,b,v,.10,{6.85,4.35});
        const auto cover=openingCover({},0.,b,v,.10);
        check(early.valid && early.stance.x>.30 && cover.valid && cover.seconds>early.seconds,
              "kickoff should wait at depth instead of taking the earliest reachable contact");
        LocalBlock block;
        const auto local=block.update(cover,1.,.06,distance(b,{}),std::hypot(v.x,v.y),
                                      dot(b,v)/distance(b,{}),false);
        check(local.valid,"waiting at depth lost the independent pre-flight interception");
        for (const auto& hit : {local,cover}) {
            const auto walk=interceptWalk(hit.stance.x,hit.stance.y,hit.yaw,hit.seconds);
            check(walk.vx==0. && (std::abs(hit.yaw)<.08 || walk.yaw*hit.yaw>0.),
                  "kickoff coverage ran forward or lost the turn toward the incoming line");
            const double miss=b.y-b.x*v.y/v.x;
            if (std::abs(miss)>.06)
                check(walk.vy*miss>0.,"kickoff lateral correction was missing or reversed");
        }
    }
    for (double side : {-1.,1.}) {
        const Point robot{-.5,side*3.}, ball{-.25,side*1.}, v{0.,side*2.};
        const auto hit=openingCover(robot,-side*M_PI/2,ball,v,.10);
        check(hit.valid && distance(hit.stance,{-.25,robot.y})<1e-6 &&
              std::abs(hit.seconds-flightTime(1.8,2.,.10))<1e-6,
              "mirrored opening lost its lateral stance or time to toes");
        check(!openingCover(robot,-side*M_PI/2,ball,{0.,side*.4},.10).valid &&
              !openingCover(robot,-side*M_PI/2,ball,{0.,-side*2.},.10).valid,
              "short or receding ball bypassed the opening wait");
    }
}

void checkSoftOpeningHandoff() {
    using namespace pass_plan;
    // Blue 3, Dec 27, token 120: /pass/receive at 459.294 and 459.405.
    // Rotate both field velocities into the second frame's body axes.
    const auto body=[](Point v,double yawDegrees) {
        const double yaw=yawDegrees*M_PI/180.;
        return Point{v.x*std::cos(yaw)+v.y*std::sin(yaw),-v.x*std::sin(yaw)+v.y*std::cos(yaw)};
    };
    const Point b{1.221,-.040}, v=body({-.200,.663},-75.3), previous=body({-.245,.674},-75.3);
    const double dt=(459.405174-.0484)-(459.294489-.0545);
    const auto meets=[](Point ball,Point velocity,Point last,double elapsed) {
        const auto line=receiveLine({},0.,ball,velocity);
        return meetOpeningRoll(ball,velocity,last,elapsed,std::hypot(velocity.x,velocity.y),
                               dot(velocity,ball)/distance(ball,{}),line,line.heading);
    };
    const auto cover=openingCover({},0.,b,v,.10);
    check(cover.valid && cover.seconds>1. && cover.stance.x==0. && meets(b,v,previous,dt),
          "P3 #120: a slow aligned kickoff should not wait at the original depth");
    active_player::Agent me;
    me.ball={b,v,.0484,true,false};
    const auto crossing=active_player::fieldIntercept(me,.10,{7.,4.5,2.,2.,1.5,4.9});
    const auto hit=receiveContact({},0.,b,v,.10,{6.85,4.35});
    check(crossing.motionCrossing.valid && hit.valid && hit.seconds<cover.seconds &&
          hit.stance.x>.50 && interceptWalk(hit.stance.x,hit.stance.y,hit.yaw,hit.seconds).vx>0.,
          "P3 #120: releasing cover must expose a reachable forward interception");
    check(!meets(b,v,previous,0.) && !meets(b,v,previous,.21) && !meets(b,v,{},dt) &&
          !meets(b,v,{-1.3,0.},dt) && !meets(b,v,{.6,0.},dt),
          "a repeated, missing or inconsistent observation cannot release a kickoff");
    check(!meets({1.7,0.},v,previous,dt) && !meets({1.,.30},v,previous,dt) &&
          !meets({.42,0.},v,previous,dt) && !meets(b,{.6,0.},{.6,0.},dt),
          "keep covering distant, off-line, close or receding balls");
    // Token 121 was still moving at 1.33 m/s inside one metre.
    check(!meets({.982,-.075},body({-.310,1.295},-74.6),body({-.252,1.319},-74.6),.10),
          "P3 #121: don't run into a fast delivery");
    // The same soft pass can slow below the 0.32 m/s contact threshold
    // without leaving enough room for a limited short-ball approach.
    const Point slow{-.22,0.};
    check(!openingCover({},0.,{.65,0.},slow,.10).valid &&
          shortPassLimit(receiveRollout(.45,.22,.10).gap)==0. &&
          meets({.65,0.},slow,{-.24,0.},.10),
          "a slow roll in the braking gap must not require a full stop");
    const auto heldLine=receiveLine({},0.,{.65,0.},slow);
    check(!meetOpeningRoll({.65,0.},{-.12,.22},{-.13,.24},.10,.25,-.12,heldLine,0.) &&
          !meetOpeningRoll({.65,0.},slow,slow,.10,0.,-.22,heldLine,0.),
          "a remembered line cannot override sideways motion or a stopped capture");
}

void checkLateUnannouncedOpening() {
    using namespace pass_plan;
    // Token 120 first crossed the receiver's path about 4.9 s after PLAY.
    // Drop every offer and flight report, including the first assignment.
    const Point slot{-.5,3.}, robot{-.52,3.03}, ball{-.14,.81}, v{-.4,2.5};
    OpeningLaneWatch lane;
    check(!lane.followSlot(4.33,4.40,4.40,true,slot,robot,{},{}),
          "a stationary centre ball is not an incoming pass");
    check(lane.followSlot(4.84,4.91,4.91,false,slot,robot,ball,v),
          "a late kick after the slot hold lost lateral-only cover");
    check(!lane.followSlot(4.90,4.97,4.97,false,slot,robot,{1.8,.2},{2.,0.}) &&
          !lane.followSlot(4.96,5.03,5.03,false,slot,robot,ball,{.4,-2.5}),
          "an off-route or outgoing ball inherited opening cover");
    check(!lane.followSlot(5.50,5.57,5.57,false,slot,robot,ball,v),
          "a new crossing after a visual gap revived the old assignment");
    OpeningLaneWatch expired;
    expired.followSlot(9.75,9.82,9.82,true,slot,robot,{},{});
    check(!expired.followSlot(9.95,10.02,10.02,false,slot,robot,ball,v),
          "the lineup restricted an ordinary crossing beyond the kickoff window");
}

void checkReceiveInterceptStep() {
    using pass_plan::useReceiveInterceptStep;
    for (double side : {-1.,1.}) {
        check(!useReceiveInterceptStep(0.,side*.20,0.,.30,.50,0.),
              "an unrestricted foot step could override lateral-only opening cover");
        check(useReceiveInterceptStep(0.,side*.39,side*.29,.50,.94,std::nullopt),
              "aligned block inside the final step window was rejected");
        check(!useReceiveInterceptStep(0.,side*.40,0.,.50,.94,std::nullopt) &&
              !useReceiveInterceptStep(0.,side*.39,0.,.50,.95,std::nullopt) &&
              !useReceiveInterceptStep(0.,side*.39,0.,.51,.94,std::nullopt) &&
              !useReceiveInterceptStep(0.,side*.20,side*.30,.30,.50,std::nullopt),
              "wide, distant, early or misaligned block replaced normal walking");
        check(useReceiveInterceptStep(side*.10,side*.20,side*.12,.30,.50,std::nullopt) &&
              !useReceiveInterceptStep(side*.25,0.,0.,.30,.50,std::nullopt) &&
              !useReceiveInterceptStep(side*.16,side*.38,0.,.30,.50,std::nullopt),
              "the final step must be close to the full two-axis stance");
    }
    check(!useReceiveInterceptStep(0.,.20,0.,0.,.50,0.) &&
          !useReceiveInterceptStep(.10,.20,0.,.30,.50,.15),
          "a missing ETA or a controlled short-ball approach must prevent the foot-step override");
}

void checkOpeningRetry() {
    using pass_plan::Departure;
    const Point origin{0.,.28}, receiver{0.,3.};
    pass_plan::OpeningDeparture taker;
    taker.strikeFrom=origin;
    pass_plan::OpeningArrival teammate;
    // Synthetic toe nudge, including a different field-localization offset
    // on the receiver. The nudge crosses the old .55 m centre cutoff.
    for (int frame=0;frame<=14;++frame) {
        const double t=1.+.05*frame;
        const double y=origin.y+std::min(.35,.07*frame);
        const Point ball{0.,y}, velocity{0.,frame>0 && frame<=5 ? 1.4 : 0.};
        check(taker.observe(receiver,ball,velocity,t,.45)==Departure::still,
              "a 35 cm nudge ended the kick before the retry");
        check(!teammate.observe(origin,receiver,receiver,{0.,y+.42},velocity,t,t,.30),
              "receiver chased the nudge while the ball was at the taker's feet");
    }
    const auto retryFrom=taker.strikeFrom;
    check(std::abs(retryFrom.y-origin.y-.35)<1e-6,"retry did not align from the settled ball");
    bool released=false, incoming=false;
    for (int frame=1;frame<=10;++frame) {
        const double t=1.70+.05*frame;
        const Point ball{0.,retryFrom.y+.10*frame}, velocity{0.,2.};
        const auto decision=taker.observe(receiver,ball,velocity,t,.45+.10*frame);
        incoming|=teammate.observe(origin,receiver,receiver,{0.,ball.y+.42},velocity,t,t,.30);
        if (frame<=5) {
            check(decision==Departure::still,"retry released inside the new nudge radius");
            check(!incoming,"local fallback chased before the ball cleared the new strike point");
        }
        if (frame==7) check(decision==Departure::onRoute,"sustained retry was not released promptly");
        released|=decision==Departure::onRoute;
    }
    check(released && incoming,"retry did not produce departure and an independently visible arrival");
}

void checkOpeningSamples() {
    using pass_plan::Departure;
    const Point target{0.,3.};
    pass_plan::OpeningDeparture taker;
    check(taker.observe(target,{0.,.55},{0.,1.},1.,.8)==Departure::still,
          "one sample released the ball");
    check(taker.observe(target,{0.,.70},{0.,1.},1.,.8)==Departure::still,
          "a repeated frame confirmed flight");
    check(taker.observe(target,{0.,.55},{0.,1.},1.06,.8)==Departure::still,
          "a fixed ball position with a stale velocity confirmed flight");
    check(taker.observe(target,{0.,.70},{0.,1.},1.40,.8)==Departure::still,
          "evidence survived a camera gap");
    check(taker.observe(target,{0.,.78},{0.,1.},1.46,.8)==Departure::onRoute,
          "fresh forward motion failed to release a normal pass");
    pass_plan::OpeningDeparture wide;
    wide.observe(target,{.56,0.},{1.,0.},1.,.8);
    check(wide.observe(target,{.64,0.},{1.,0.},1.06,.8)==Departure::offRoute,
          "clearly off-course ball kept the opening kick alive");
}

void checkWideOpening() {
    // Dec 14, token 118. Reconstructed field samples, with a mirrored
    // version to exercise the opposite side of the receiver.
    for (double side : {1.,-1.}) {
        const Point origin{0.,.14}, slot{-.50*side,2.875};
        const Point robot{-.467*side,3.065}, ball{-.159*side,1.894}, velocity{.409*side,4.233};
        pass_plan::OpeningArrival arrival;
        check(!arrival.observe(origin,slot,{-.471*side,3.056},{-.182*side,1.618},
                               {.392*side,4.134},1.005,1.069,.30),
              "one frame started the block");
        check(arrival.observe(origin,slot,robot,ball,velocity,1.055,1.128,.30),
              "wide rolling pass waited for a radio flight report");
        const auto line=pass_plan::receiveLine(robot,-M_PI/2,ball,velocity);
        check(line.inFront && side*line.lateral>.40 && !line.aligned(),
              "wide arrival did not direct the receiver toward its crossing");
    }
    pass_plan::OpeningArrival outside,away;
    for (int i=0;i<3;++i) {
        const double t=1.+.05*i;
        check(!outside.observe({},{0.,3.},{-1.,3.},{0.,1.5+.12*i},{0.,2.4},t,t,.30),
              "ball passing a metre away started a block");
        check(!away.observe({},{0.,3.},{0.,3.},{0.,1.5-.12*i},{0.,-2.4},t,t,.30),
              "receding ball started a block");
    }
}

void checkShortReception() {
    pass_plan::ReceiveStop stop;
    // Token 124 repeatedly lost its velocity estimate during the rollout.
    for (int i=0;i<10;++i) {
        const double t=1.+.05*i;
        check(!stop.observe({.30,1.+.10*i},i%2 ? 0. : 2.,t,t),
              "filter dropout allowed pursuit of a rolling ball");
    }
    const Point ball{.30,2.}, incoming{0.,2.};
    check(!stop.observe(ball,0.,2.,2.) && !stop.observe(ball,0.,2.,2.12) &&
          !stop.observe(ball,0.,2.11,2.11) && !stop.observe(ball,0.,2.22,2.41),
          "duplicate or stale frames confirmed a stop");
    for (int i=0;i<8;++i) {
        const double t=3.+.05*i;
        check(!stop.observe({.30,1.60+.05*i},0.,t,t),
              "a moving track with zero reported speed confirmed a stop");
    }
    check(!stop.observe(ball,.10,4.,4.) && !stop.observe(ball,.06,4.11,4.11) &&
          stop.observe(ball,.02,4.21,4.21),"a stable short pass was never collectable");
    check(!pass_plan::receiveLine({0.,3.},-M_PI/2,ball,incoming).aligned() &&
          !pass_plan::receiveLine({0.,3.},std::atan2(-1.,.30),ball,incoming).aligned(),
          "turning toward the ball replaced lateral alignment");
    check(pass_plan::receiveLine({.15,3.},-M_PI/2,ball,incoming).aligned(),
          "receiver on the short ball's path could not advance");
    check(!pass_plan::receiveLine({.30,1.90},M_PI/2,ball,incoming).aligned(),
          "receiver chased a ball that had passed it");
    check(!stop.allowPickup(true,false,ball) && stop.allowPickup(true,true,ball) &&
          stop.allowPickup(true,false,ball),
          "pickup must start on the line and survive lateral sway while walking");
    check(!stop.observe(ball,.8,4.26,4.26) && !stop.observe(ball,0.,4.31,4.31),
          "new motion kept the previous pickup permission");
    check(!stop.allowPickup(true,false,ball),"the previous stop bypassed alignment on a new roll");
    stop={};
    stop.observe({.30,1.97},.14,5.,5.);
    stop.observe({.30,1.99},.09,5.10,5.10);
    check(stop.allowPickup(stop.observe(ball,.05,5.21,5.21),true,ball) &&
          stop.observe({.30,2.02},0.,5.30,5.30) && !stop.observe({.30,2.06},0.,5.40,5.40),
          "pickup counted the final deceleration as renewed motion or ignored a new roll");
}

void checkApproach() {
    using namespace pass_plan;
    const auto fast=receiveRollout(1.5,2.,1.);
    check(fast.remaining==2. && fast.arrivalSpeed==1. && fast.gap==-.5,
          "rollout to the receiver's toes is inconsistent");
    check(receiveRollout(.65,0.,.5).gap==.65 && receiveRollout(0.,.8,.5).arrivalSpeed==.8,
          "rollout lost the distance to a stopped ball or the speed at the toes");
    check(shortPassLimit(.81)==.50 && shortPassLimit(.80)==.30 &&
          shortPassLimit(.50)==.15 && shortPassLimit(.30)==0.,
          "wrong forward speed at a short-pass boundary");
    ReceiveApproach approach;
    const auto sample=[&](double t,double x,double speed,bool aligned=true) {
        return approach.observe(aligned,{x,0.},{-speed,0.},t,t+.05,x-.20,speed,.50);
    };
    check(sample(1.,2.,.5)==0. && sample(1.,2.,.5)==0. && sample(1.10,1.95,.5)==0.,
          "duplicate capture enabled an approach");
    check(sample(1.15,1.925,.5)==.50 && sample(1.20,1.90,.5,false)==0.,
          "short pass did not start or losing alignment failed to brake");
    for (int i=0;i<6;++i)
        check(sample(2.+i*.05,2.4-i*.10,.4)==0.,
              "underestimated velocity overrode the faster measured roll");
    check(sample(3.,1.6,.5)==0. && sample(3.05,1.575,.5)==0. && sample(3.10,1.55,.5)>0. &&
          sample(3.15,1.525,2.)==0. && sample(3.20,1.5,.5)==0.,
          "a reachable ball or a single slow frame restarted the approach");
    check(approach.observe(true,{1.,0.},{-.5,0.},3.25,3.50,.80,.5,.50)==0.,
          "stale vision allowed another forward step");

    // Estimate jitter around a speed boundary must not repeatedly accelerate
    // the robot. Leave one extra 4 cm margin before returning to full speed.
    const auto nearBoundary=[&](double t,double gap) {
        return approach.observe(true,{2.-.5*t,0.},{-.5,0.},t,t,gap+.25,.5,.50);
    };
    check(nearBoundary(3.6,.9)==0. && nearBoundary(3.65,.9)==0. && nearBoundary(3.7,.9)==.50 &&
          nearBoundary(3.75,.79)==.30 && nearBoundary(3.8,.81)==.30 && nearBoundary(3.85,.85)==.50,
          "a noisy stop prediction caused oscillation between speed bands");

    // 50 ms captures, 200 ms command delay and K1's 1 m/s² acceleration ramp.
    // Stop at the waiting pose while the ball still has distance to roll.
    approach={};
    constexpr double dt=.05, decay=.30, speed=1.20, gap=1.;
    std::array<double,4> delayed{};
    double travel=0., velocity=0.;
    bool advanced=false, braked=false;
    for (int i=0;i<=80;++i) {
        const double t=i*dt, v=std::max(0.,speed-decay*t);
        const double ball=gap+v*v/(2.*decay), toFeet=ball-travel;
        const double limit=approach.observe(true,{ball,0.},{-v,0.},4.+t,4.+t,toFeet,v,decay);
        const auto walk=focusWalk(std::max(0.,approach.prediction.gap-receiveStandOff),0.,0.,
                                  WalkIntent::approach,{limit,1.,1.8},toFeet+receiveToeOffset);
        check(walk.vx>=0. && walk.vx<=shortPassLimit(gap-travel)+1e-6,
              "approach exceeded its distance band");
        auto& request=delayed[i%delayed.size()];
        velocity+=std::clamp(request-velocity,-dt,dt);
        request=walk.vx;
        travel+=velocity*dt;
        advanced|=velocity>.25 && v>.5;
        braked|=advanced && velocity<.01 && v>.10;
        check(toFeet>=receiveStandOff,"forward step entered the ball's stopping area");
    }
    check(advanced && braked && travel>.5,"short pass failed to close distance and brake before arrival");
}

void checkRebound() {
    pass_plan::ReceiveRebound bounce;
    bounce.observe({.38,0.},{-2.,0.},1.,true,true,false);
    bounce.observe({.20,0.},{1.9,1.},1.10,true,false,true);
    bounce.observe({.27,.04},{1.9,1.},1.10,true,false,true);
    check(bounce.checking(1.12) && !bounce.recovering(1.12,.30,true),
          "one noisy change of direction started a chase");
    bounce.observe({.29,.05},{1.8,1.},1.15,true,false,true);
    check(bounce.recovering(1.15,.34,false) && !bounce.checking(1.15) &&
          !bounce.recovering(1.90,.7,false) && bounce.recovering(1.90,1.50,true) &&
          !bounce.recovering(1.90,2.10,true) && !bounce.recovering(3.8,.50,true),
          "confirmed rebound failed to trigger immediate bounded recovery");
    bounce={};
    bounce.observe({.32,.18},{-2.,0.},2.,true,true,false);
    bounce.observe({-.03,.18},{-1.8,0.},2.18,true,false,true);
    bounce.observe({-.12,.18},{-1.7,0.},2.23,false,false,true);
    check(!bounce.checking(2.23) && !bounce.recovering(2.23,.22,true),
          "a pass rolling straight by the feet was treated as a rebound");
    bounce.observe({.30,0.},{-1.,0.},3.,true,true,false);
    bounce.observe({.18,0.},{.8,0.},3.12,true,false,true);
    bounce.observe({.46,0.},{.7,0.},3.50,true,false,true);
    check(!bounce.recovering(3.50,.46,true),"late reappearance confirmed a stale deflection");
    // A glancing impact initially sends the ball to the side before it
    // rolls out towards the front of the robot.
    bounce.observe({-.67,2.90},{-.05,1.68},4.,true,true,false);
    bounce.observe({-.578,2.826},{1.177,.312},4.017,true,false,true);
    bounce.observe({-.529,2.796},{1.524,-.131},4.034,true,false,true);
    check(bounce.recovering(4.10,.18,true),"a changing direction during foot contact hid a rebound");
    bounce={};
    bounce.observe({.20,0.},{-2.,0.},5.,true,true,false);
    bounce.observe({.05,0.},{.4,1.},5.10,true,false,true);
    bounce.observe({-.02,.08},{-1.2,.7},5.15,true,false,true);
    check(!bounce.recovering(5.16,.10,true),"a single deflected velocity confirmed a straight pass");
}

void checkReceiverHandoff() {
    // T29, 2026-12-25. Independent captures (write time minus seen age).
    // A normal, reachable incoming block still owns the feet.
    pass_plan::ReceiveRelease release;
    check(!release.observe(.8,.6,-1.,false,true,false,false),"hold a live crossing");
    check(!release.observe(1.0006,.541,1.2,true,true,false,false) &&
          !release.observe(1.0006,.716,1.2,true,true,false,false) &&
          release.observe(1.1004,.718,1.2,true,true,false,false),
          "P2 #69: two distinct receding frames should release a missed block");
    check(release.observe(1.2,.84,0.,false,false,false,false),"same token cannot retake a released walk");
    release={};
    check(!release.observe(.9,.55,.7,false,true,false,false) &&
          !release.observe(1.,.62,.7,false,true,false,false) &&
          release.observe(1.,.62,.7,true,true,false,false),
          "the owner can use completed departure evidence when the block finishes");
    release={};
    check(!release.observe(.9,.55,.7,true,true,false,false) &&
          !release.observe(-1.,.62,.7,true,true,true,true) &&
          !release.observe(1.,.72,.7,true,true,false,false) &&
          !release.observe(1.08,.76,-.5,true,true,false,false),
          "stale vision or a new incoming ball cannot release the receive walk");
    release={};
    check(!release.observe(1.61,.55,.3,true,true,false,false) &&
          !release.observe(2.0345,.835,1.7,true,true,false,false) &&
          release.observe(2.1347,1.024,1.6,true,true,false,false),
          "P4 #113: a long sighting gap must restart departure evidence");
    release={};
    check(!release.observe(3.,.55,1.,false,true,true,true) &&
          !release.observe(3.1,.65,1.,true,false,false,false) &&
          !release.observe(3.2,.75,1.,true,false,false,false) &&
          release.observe(3.3,.55,.0,true,false,false,true),
          "respect the referee/owner gate and require a confirmed short stop away from contact");
    release={};
    check(release.observe(4.,.63,.9,true,true,true,false),"let PlayBall pursue a confirmed rebound");
    pass_plan::ReservedLane lane;
    team_play::Intent report;
    report.capability=team_play::protocol;
    report.tactic=team_play::uprightBit;
    report.offerTo=4; report.token=56;
    report.targetX=16; report.targetY=5;
    lane.announce(3,1,report,{2.,-4.5},9.8);
    check(!lane.recentReceiver(9.8),"a plan alone never changes an election");
    report.tactic|=team_play::flightBit;
    lane.announce(3,1,report,{2.,-4.5},10.);
    check(lane.recentReceiver(10.)==4 && lane.matches(10.,{2.,-.3},{0.,1.}),
          "the first flight packet informs this frame's election");
    check(!lane.matches(12.2,{2.,-.3},{0.,1.}) && lane.recentReceiver(12.2)==4 &&
          !lane.recentReceiver(9.9) && !lane.recentReceiver(14.),
          "remember the receiver for bidding without reserving a stopped lane");
    lane.announce(3,1,report,{2.,-4.5},12.3);
    check(!lane.recentReceiver(14.),"a repeated flight report cannot extend election priority");
    report.offerTo=2; report.token=57;
    lane.announce(3,1,report,{2.,-4.5},12.);
    check(lane.recentReceiver(12.4)==4,"ignore a late older address");
    report.tactic=team_play::uprightBit;
    lane.announce(3,1,report,{2.,-4.5},12.5);
    check(!lane.recentReceiver(12.5),"a new offer cancels the old election hint");
}

void checkDeflectionVote() {
    using namespace active_player;
    const Field field{7.,4.5,3.,3.,2.,2.};
    // #56. Rounded P5 field drawings, measured packet age and P5's own
    // reference at the bid change. Reproduce only the two eligible bids.
    Agent challenger,receiver;
    challenger.id=5; challenger.position={-2.08,-1.15}; challenger.yaw=.27;
    challenger.ball={{1.12,-.01},{-.82,.03},.067,true,false};
    challenger.interceptReference=Point{-2.24,.11};
    receiver.id=4; receiver.position={1.99,.24}; receiver.yaw=-1.67;
    receiver.ball={{1.71,-.03},{},.805,true,false};
    receiver.ageAtReport=.068; receiver.reportLag=.737;
    receiver.wasActive=receiver.reportedActive=true;
    const auto vote=[&](bool hint,bool ordinary=true) {
        receiver.receivingPass=hint;
        return elect({challenger,receiver},challenger.id,{},field,.1,false,ordinary);
    };
    check(vote(false).player==5 && vote(true).player==4 && vote(true).receiverBid==4,
          "P5 #56: re-evaluate a far stop against the nearer active receiver");
    check(!vote(true,false).receiverBid,"no receiver preference during a restart");
    receiver.upright=false;
    check(!vote(true).receiverBid,"allow another player to take over after a fall");
    receiver.upright=true;
    challenger.ball.velocity={-1.35,0.};
    check(!vote(true).receiverBid,"do not replace a live rolling contest");
    challenger.ball.velocity={-.82,.03};
    receiver.reportLag=1.2;
    check(vote(true).player==5,"no privilege on stale radio");
    receiver.reportLag=.737; receiver.disagrees=true;
    check(vote(true).player==5,"do not import a contradictory ball");
    receiver.disagrees=false; receiver.lastKicker=true;
    check(vote(true).player==5,"do not reinstate a restricted taker");
    receiver.lastKicker=false; receiver.reportedActive=false;
    check(vote(true).player==5,"an address cannot create a role");
    receiver.reportedActive=true;
    receiver.position={1.52,1.54}; receiver.id=3; receiver.yaw=-2.73;
    receiver.ball={{-.02,1.07},{},1.083,true,false};
    receiver.ageAtReport=.059; receiver.reportLag=1.024;
    challenger.position={-1.17,2.18}; challenger.yaw=-.84;
    challenger.ball={{.76,1.67},{},.07,true,false};
    challenger.interceptReference=challenger.ball.position;
    check(vote(false).player==5 && vote(true).player==3,
          "#74: a marginal approach bid should not cancel the near receiver");
    challenger.id=4; challenger.position={-2.895,1.22}; challenger.yaw=-.22;
    challenger.ball={{2.41,2.29},{-.4,1.046},.053,true,false};
    challenger.interceptReference=Point{.13,5.50};
    receiver.id=2; receiver.position={2.94,.64}; receiver.yaw=1.96;
    receiver.ball={{2.78,2.06},{},.355,true,false};
    receiver.ageAtReport=.078; receiver.reportLag=.277;
    receiver.wasActive=receiver.reportedActive=true;
    check(vote(false).player==4 && vote(true).player==2,
          "#69: use the nearby receiver's advantage over a distant bid at the carpet edge");
}
}

int main() {
    checkReceiverHandoff();
    checkDeflectionVote();
    checkUnannouncedCrossing();
    checkOpeningCover();
    checkSoftOpeningHandoff();
    checkLateUnannouncedOpening();
    checkReceiveInterceptStep();
    checkOpeningRetry();
    checkOpeningSamples();
    checkWideOpening();
    checkShortReception();
    checkApproach();
    checkRebound();
    pass_plan::OpeningArrival arrival,preKick,lateFrames;
    bool covered=false;
    for (size_t i=1;i<samples.size();++i) {
        const auto& s=samples[i];
        const auto ball=fieldBall(s), prev=fieldBall(samples[i-1]);
        const double dt=s.t-samples[i-1].t;
        const Point v{(ball.x-prev.x)/dt,(ball.y-prev.y)/dt};
        const double now=s.t+s.delay;
        if (s.t<3.) // actual pre-kick detections, including localization/measurement noise
            check(!preKick.observe({},target,s.robot,ball,v,s.t,now,.30),
                  "stationary ball near centre was mistaken for a pass");
        if (now<offeredAt) continue;
        check(!lateFrames.observe({},target,s.robot,ball,v,s.t,now+.5,.30),
              "stale detections authorized a new block");
        if (covered || !arrival.observe({},target,s.robot,ball,v,s.t,now,.30)) continue;
        check(s.ballInBody.x>=.8,"block started only after the ball was already at the feet");
        const auto contact=pass_plan::openingCover(s.robot,s.yaw,ball,v,.30);
        check(contact.valid,"arrival accepted but no lateral cover on the real ball line");
        const double dx=contact.stance.x-s.robot.x, dy=contact.stance.y-s.robot.y;
        const double c=std::cos(s.yaw), sn=std::sin(s.yaw);
        const auto walk=pass_plan::interceptWalk(dx*c+dy*sn,-dx*sn+dy*c,
            team_play::angle(contact.yaw-s.yaw),contact.seconds,{2.,1.,1.8});
        check(walk.vx==0. && walk.vy>0.,"opening should slide left without advancing");
        std::cout<<"token=125 capture_s="<<s.t<<" front_m="<<s.ballInBody.x
                 <<" eta_s="<<contact.seconds<<" lateral_request_mps="<<walk.vy<<'\n';
        covered=true;
    }
    check(covered,"missed the approaching pass when the armed report arrived after the kick");
}
