#include "utils/set_play_model.h"
#include "utils/set_play_decision.h"
#include "utils/restart_release.h"
#include "utils/team_radio.h"
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace {
using namespace bhuman_play_ball;
constexpr Field field{7., 4.5, 2.6, 1., 3., 1.5, 2.1};

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

void testLostGoalKick() {
    using namespace set_play;
    constexpr Pitch pitch{7.,4.5,4.,3.,6.,2.,4.9,1.3,1.5};
    const auto placed=[&](Point p,double stamp) {
        return placedBall(Kind::goalKick,p,pitch,true,stamp,10.);
    };
    // Dec 28, P2/P3: two restarts settled on the old side of the field.
    for (auto p : {Point{-3.73,-2.54},Point{-3.44,-2.42},Point{-3.20,-3.60}})
        require(!placed(p,10.1),"a slow detection in the penalty area is not sufficient");
    const Point right{-6.09,-1.93}, left{-6.24,2.21};
    require(!placed(left,9.99) && placed(right,10.1) && placed(left,10.2) &&
            placed({-4.92,-2.26},10.2),"both goal-area corners need a post-STOP observation");
    PlacementConfirmation confirmation;
    require(!confirmation.observe(right,10.1) && !confirmation.observe(right,10.1) &&
            !confirmation.observe(left,10.2) && confirmation.observe({-6.22,2.23},10.28),
            "only distinct, consistent observations can fix a side");

    PlacementWatch watch;
    require(!watch.expired(10.3,right,10.2,false,false,false) &&
            !watch.expired(12.9,right,10.2,false,false,false) &&
             watch.expired(13.3,right,10.2,false,false,false),
            "reusing an old packet cannot keep the support players looking at an empty spot");
    require(!watch.expired(14.,right,13.9,true,false,true) &&
            !watch.expired(18.,right,-1.,true,true,false) &&
            !watch.expired(18.7,right,-1.,true,false,false) &&
            !watch.expired(19.5,right,19.4,true,false,true),
            "allow a full receiver scan, then reacquire the ball at the stance");
    require(!watch.expired(20.,right,19.9,true,false,false) &&
             watch.expired(21.6,right,21.5,true,false,false) &&
            !watch.allowReport(Kind::goalKick,right,21.7) && watch.allowReport(Kind::goalKick,left,21.7) &&
             watch.allowReport(Kind::goalKick,right,25.),
            "an empty stance breaks the wait despite fresh remote reports; the other side stays eligible");
    for (int player : {2,3,4}) {
        const auto a=fixedPlacementSearch(Kind::goalKick,pitch,player,.2);
        const auto b=fixedPlacementSearch(Kind::goalKick,pitch,player,2.8);
        require(a.look.x==-6. && std::abs(a.look.y)==2. && b.look.y==-a.look.y &&
                distance(a.home,b.home)==0. && a.home.x>-pitch.penX,
                "each striker checks both goal-area corners from a stable target outside the box");
    }
    require(distance(fixedPlacementSearch(Kind::goalKick,pitch,2,.1).home,
                     fixedPlacementSearch(Kind::goalKick,pitch,4,.1).home)>1.,
            "P2 and P4 should not converge at one search position");
}

void testDistanceAndLane() {
    // Two logged placements. A teammate can now offer a short diagonal
    // directly from the assigned cell, without a dedicated running point.
    for (auto ball : {Point{-6.03, 2.013}, Point{-6.04, -1.96}}) {
        const Point target{-2.25,std::copysign(2.50,ball.y)};
        const auto old = ball.y > 0. ? Point{1.85, -.02} : Point{1.23, 1.31};
        const auto marker = ball.y > 0. ? Point{1.521, -.086} : Point{2.807, -.432};
        const auto check = [&](Point mate, const set_play::RestartObstacles& scene) {
            return passDelivery(ball, target, mate, field, scene.opponents, .30, false, true, true,
                                scene.bodies, 2);
        };
        set_play::RestartObstacles scene;
        scene.observeRobot(marker, .19, false, Shirt::unknown, {}, {}, nullptr, true);
        scene.observeRobot(target, .19, false, Shirt::own, {2});
        require(scene.opponents.empty() && scene.bodies.size() == 2 && scene.risks.size() == 1 &&
                    check(target, scene).valid(),
                "a cropped distant point must not win a synthetic race");
        require(check(old, scene).reject == PassReject::receiverLate, "wait for the actual inward run");
        const Point defender{target.x, target.y + .52};
        scene.observeRobot(defender, .19, false, Shirt::opponent, {}, {}, nullptr, true);
        auto blocked = check(target, scene);
        require(blocked.reject == PassReject::targetLost && blocked.rivalTime > 0. &&
                    std::string_view(blocked.blockerKind) == "rival" &&
                    distance(blocked.blocker, defender) < .001,
                "a real marker still wins the race");
        scene = {};
        scene.observeRobot(polar(ball, 3., bearing(ball, target)), .19, false, Shirt::unknown, {}, {},
                           nullptr, true);
        const auto body = check(target, scene);
        require(body.reject == PassReject::laneBlocked && body.rivalTime < 0. &&
                    std::string_view(body.blockerKind) == "unassigned_body",
                "weak depth cannot erase a physical body or turn it into a timed rival");
        scene.bodies.front().teammate = 3;
        require(std::string_view(check(target, scene).blockerKind) == "teammate",
                "the receiver is the only teammate allowed to occupy its own lane");
        std::cout << "outlet " << target.x << ',' << target.y << " range=" << distance(ball, target) << '\n';
    }
    const Point ball{-6., 0.};
    for (double range : {3.5,4.25,5.}) {
        const Mate mate{2, {ball.x+range,0.},false};
        const auto plan=searchDelivery(ball,mate,field,{mate},{},{},.30,false,true,&mate.position,0.,true);
        require(plan.valid() && plan.range==range &&
            passDelivery(ball,plan.target,mate.position,field,{},.30,false,true,true,{},mate.id,
                         kick_distance::nativeSpeedForLength(plan.length)).valid(),
            "a safe short offer must survive radio rounding, reselection and pre-kick recheck");
    }
    const Mate longMate{3, {1., 2.}, false};
    const auto alternate = searchDelivery(ball, longMate, field, {longMate}, {{-3., -2.}}, {}, .30, false,
                                          true, nullptr, 0., true);
    require(alternate.valid() && alternate.range > 6., "retain a safe longer alternative");
}

void testTakerDeparture() {
    using Track = restart_release::TakerDeparture;
    using State = Track::State;
    // The simulator only returns the simulated start; real tokenless
    // dribbles still need a matching, current motion request.
    require(Track::motionStart(false, 0, 100, 0, 101, 1000000000, -1) == 1. &&
                Track::motionStart(true, 46, 100, 46, 100, 0, 1000000) == 1. &&
                Track::motionStart(false, 46, 100, 46, 99, 1000000000, -1) < 0. &&
                Track::motionStart(false, 46, 100, 12, 101, 1000000000, -1) < 0. &&
                Track::motionStart(true, 0, 100, 0, 101, 1000000000, -1) < 0.,
            "match the request, token and motion clock for this kick");

    Track track;
    auto frame = [&](double t, Point p, Point speed, double start = 1., double range = .50) {
        track.observe(t + .05, start, t, p, p, speed, range);
        return track.state;
    };
    // P2 corner: the old placement was already 22 cm behind the ball
    // when motion started. The following alignment never became a pass.
    frame(.8, {6.93, -4.65}, {}, -1.);
    frame(.98, {6.94, -4.43}, {}, -1.);
    frame(1.48, {6.96, -4.38}, {0., .08});
    require(frame(1.70, {6.95, -4.28}, {0., .25}) == State::waiting &&
                distance(track.fieldOrigin, {6.94, -4.43}) < .001,
            "alignment against the old placement cannot stop the kick");
    track.observe(1.81, 1., 1.76, {6.95, -4.28}, {7.65, -4.28}, {}, .4);
    require(track.state == State::waiting, "a change of field transform is not ball motion");

    track = {};
    frame(.95, {}, {}, -1.);
    require(frame(1.05, {.45, 0.}, {2., 0.}) == State::suspected,
            "one jump is not a confirmed touch");
    track.observe(1.18, 1., 1.05, {.60, 0.}, {.60, 0.}, {2., 0.}, .5);
    require(track.state == State::suspected && frame(1.14, {}, {}) == State::waiting,
            "duplicate frames cannot confirm, and the returning ball cancels suspicion");
    frame(1.20, {.22, 0.}, {2., 0.});
    require(frame(1.50, {.60, 0.}, {2., 0.}) != State::confirmed &&
                frame(1.56, {.60, 0.}, {2., 0.}) != State::confirmed,
            "a gap or velocity prediction without further travel cannot confirm");
    require(frame(1.62, {.51, 0.}, {2., 0.}) == State::waiting,
            "movement opposite to velocity discards the candidate");
    frame(1.68, {.13, 0.}, {.50, 0.});
    require(frame(1.74, {.74, 0.}, {.50, 0.}) == State::waiting,
            "a second depth jump is not travel at the measured speed");
    track = {};
    frame(.98, {}, {}, -1.);
    frame(1.04, {}, {}, 1., .25);
    frame(1.14, {.42, 0.}, {4., 0.}, -1., .78);
    require(frame(1.20, {.66, 0.}, {4., 0.}, -1., 1.02) == State::confirmed,
            "a fast kick can leave the motion range before the first moving camera frame");

    for (double sign : {-1., 1.}) {
        track = {};
        frame(.98, {}, {}, -1.);
        frame(1.04, {0., sign * .13}, {0., sign * 2.5});
        require(frame(1.07, {0., sign * .21}, {0., sign * 2.5}) == State::suspected &&
                    frame(1.10, {0., sign * .28}, {0., sign * 2.5}, -1.) == State::confirmed &&
                    frame(1.20, {}, {}, -1.) == State::confirmed,
                "on-route and deflected strikes both stay protected after the policy exits");
    }
    track = {};
    for (int i = 0; i < 9; ++i)
        require(frame(1. + .05 * i, {.10 * i, 0.}, {2., 0.}, -1.) == State::waiting,
                "unadopted kick must not claim movement");
    for (int i = 0; i < 9; ++i)
        require(frame(1.5 + .05 * i, {.80 + .06 * i, 0.}, {1.2, 0.}, 1.5, 2.) != State::confirmed,
                "a distant approach cannot claim the ball");
    track = {};
    frame(.98, {}, {}, -1.);
    for (int i = 1; i <= 9; ++i)
        frame(1. + .05 * i, {.025 * i, 0.}, {.50, 0.});
    require(track.state == State::confirmed, "protect a real low-speed advance as well as a fast pass");
}

void testRestartDecisions() {
    using K=set_play::Kind;
    const auto select=[](K kind,Point ball,Point receiver,std::vector<Point> blockers,int seconds=42,
                         int last=0,bool available=true,bool allowShot=false) {
        const std::vector<Mate> mates{{2,receiver,false,available}};
        set_play::RestartObstacles scene;
        scene.opponents=blockers;
        blockers.push_back(receiver);
        return set_play::decide(kind,ball,.5,field,mates,scene,blockers,last,nullptr,false,seconds,
            [] { return Kick{{4.,0.},5.,.65,false,"clear"}; },allowShot);
    };
    for (double side : {-1.,1.}) {
        const Point ball{-6.,side*2.},mate{-2.25,side*3.25};
        require(select(K::goalKick,ball,mate,{}).choice.receiver==2 &&
                select(K::goalKick,ball,mate,{},30,0,false).choice.action==Choice::clear,
                "default empty goal: find an outlet or clear, never shoot");
        const auto open=select(K::goalKick,ball,mate,{},42,0,true,true);
        require(open.immediate() && open.choice.action==Choice::shoot && open.choice.directShotPriority &&
                open.choice.shot>.20 && open.choice.shot<.50 && open.shot.target.x>=field.x,
                "a valid long goal kick clears the lower shot threshold on either wing");
        const auto blocker=polar(ball,8.,bearing(ball,{field.x,0.}));
        const auto pass=select(K::goalKick,ball,mate,{blocker});
        require(!pass.immediate() && pass.choice.receiver==2 && distance(ball,pass.choice.pass.target)<5. &&
                pass.passLength(ball,{.4,0.},mate).has_value(),
                "a closed goal ray can select and execute a sub-five-metre pass");
        const auto close=polar(ball,1.9,bearing(ball,{field.x,0.}));
        const auto outlet=select(K::goalKick,ball,mate,{close});
        require(outlet.choice.receiver==2 && outlet.passLength(ball,{.4,0.},mate).has_value(),
                "a defender on the goal ray does not veto the open flank on arrival time");
        const auto closed=polar(ball,.6,bearing(ball,mate));
        require(select(K::goalKick,ball,mate,{closed}).choice.action==Choice::waitForPass,
                "a defender closing both passing sectors forces a wait");
        // PassTargetEvaluator moves the landing point toward the goal side
        // of the receiver. A defender on the original ray need not veto it.
        const auto marker=polar(ball,2.,bearing(ball,mate));
        const auto shifted=select(K::goalKick,ball,mate,{marker});
        const auto target=shifted.choice.pass.target;
        require(shifted.choice.receiver==2 && target.y*side<mate.y*side &&
                edgeDistance(ball,target,marker)>.34 && shifted.passLength(ball,{.4,0.},mate) &&
                !set_play::finishWait(2,shifted.choice.pass.rating,2.71,8.,34) &&
                set_play::finishWait(2,shifted.choice.pass.rating,2.71,25.,17),
                "a tight but playable goal kick opens as the waiting threshold falls");
        for (auto k : {K::indirect,K::throwIn}) {
            const Point touch{2.,4.5*side}, inside{4.,1.*side};
            const auto one=select(k,touch,inside,{});
            require(one.choice.receiver==2 && !one.immediate() && one.shot.rating<0.,
                    "no direct shot on an indirect restart even when the goal is open");
            const auto direct=one.passLength(touch,{.4,0.},inside);
            require(direct && std::abs(*direct-3.*distance(touch,inside))<1e-6 &&
                    set_play::finishWait(2,one.choice.pass.rating,2.71,8.,34),
                    "an open throw-in uses native strength and needs no ready reply");
            const auto rival=polar(touch,2.,bearing(touch,inside));
            const auto bypass=select(k,touch,inside,{rival});
            const auto aim=bypass.choice.pass.target;
            const auto length=bypass.passLength(touch,{.4,0.},inside);
            require(bypass.choice.receiver==2 && aim.x>inside.x && edgeDistance(touch,aim,rival)>.34 &&
                    std::round(aim.x*8.)==aim.x*8. && std::round(aim.y*8.)==aim.y*8. &&
                    length && *length<*direct && *length>distance(touch,aim),
                    "shift a marked throw-in to a free angle and taper strength on the advertised ray");
            require(select(k,touch,inside,{},42,0,false).choice.action==Choice::waitForPass &&
                    select(k,touch,inside,{},30,0,false).choice.action==Choice::clear,
                    "an unavailable receiver may recover; later use an available clearance");
        }
        const auto corner=select(K::corner,{7.,4.5*side},{4.,0.},{});
        require(corner.choice.receiver==2 && !corner.immediate(), "corner on the goal line finds central support");
        require(select(K::direct,ball,mate,{}).choice.directShotPriority,
                "direct free kicks share the lower shooting threshold");
    }
    const Point near{2.8,0.};
    require(!select(K::indirect,{},near,{}).choice.receiver &&
             select(K::indirect,{},near,{},42,2).choice.receiver==2,
            "native 3 m selection gate has 30 cm hysteresis only for the current receiver");
}

void testTwoPlayerSupport() {
    using K=set_play::Kind;
    const set_play::Pitch pitch{7.,4.5,4.,3.,6.,2.,4.9,1.3,1.5};
    for (double side : {-1.,1.}) for (double decay : {.30,.95}) {
        const Point ball{-6.,side*2.}, start{0.,-side*3.8};
        const auto slots=set_play::layout(K::goalKick,true,ball,pitch).slots;
        const auto assignment=formation::assign({{2,start,-1,0.}},slots,side<0.);
        formation::SupportState state;
        Point receiver=start;
        for (int i=0;i<40;++i)
            receiver=formation::support(state,assignment,assignment.indices.at(0),start,0.,ball,true,
                field,{ball},{},.033*i,2,start,true,pitch.boxY,nullptr,decay).position;
        const std::vector<Mate> mates{{2,receiver,false}};
        const auto search=[&](const Mate& m) {
            return searchDelivery(ball,m,field,mates,{},{},decay,false,true,nullptr,0.,true);
        };
        const auto plan=set_play::decide(K::goalKick,ball,.5,field,mates,{}, {receiver},0,nullptr,
            false,42,[] {return Kick{};});
        std::cout<<"2v0 decay="<<decay<<" range="<<distance(ball,receiver)<<" y="<<receiver.y<<'\n';
        require(distance(ball,receiver)<5.6 && std::abs(receiver.y)>=pitch.boxY &&
                search(mates.front()).valid() && plan.choice.receiver==2,
                "the sole field player must offer a playable outlet outside the clearance lane");
        if (decay>.9)
            require(!search(Mate{2,start,false}).valid(),"the original far home was beyond the sim rollout");
    }
}

void testOriginalOffers() {
    // 14:23:35.055 and 14:24:16.252. Keep both original detections. In the
    // first scene test both a cropped body and the same track after confirmation.
    const Point ball{-6.03, 2.013}, radio{1.85, -.02}, target{1.75, -.25}, visual{1.521, -.086};
    const auto check = [&](const pass_identity::Decision& id) {
        set_play::RestartObstacles scene;
        scene.observeRobot(visual, .19, false, Shirt::unknown, id, {}, nullptr, true);
        scene.observeRobot({-.624, 4.614}, .34, true, Shirt::unknown, {}, {}, nullptr, true);
        return passDelivery(ball, target, radio, field, scene.opponents, .30, false, true, true, scene.bodies,
                            2);
    };
    require(check({}).reject == PassReject::laneBlocked && check({2}).valid(),
            "the first offer must not kick through an unresolved body");
    const Point secondBall{-6.04, -1.96}, secondRadio{1.23, 1.31}, secondVisual{2.807, -.432};
    set_play::RestartObstacles scene;
    scene.observeRobot(secondVisual, .19, false, Shirt::unknown, {}, {}, nullptr, true);
    scene.observeRobot({.148, .897}, .19, false, Shirt::own, {});
    const auto second = [&](const std::vector<Point>& opponents) {
        return passDelivery(secondBall, secondRadio, secondRadio, field, opponents, .30, false, true, true,
                            scene.bodies, 2);
    };
    require(passDelivery(secondBall, secondRadio, secondRadio, field, {secondVisual}, .30, false, true, true)
                        .reject == PassReject::targetLost &&
                second(scene.opponents).reject == PassReject::laneBlocked,
            "weakening the second race must not erase an unassigned own shirt");
}

void testRadioAndPrediction() {
    team_radio::Snapshot s, received;
    s.player = 2;
    s.session = 7;
    s.sequence = 11;
    s.intent.capability = team_play::protocol;
    s.intent.readyToken = 66;
    s.status.walk = {{-1.13, 2.}, .81};
    auto bytes = team_radio::encode(s);
    auto decode = [&] { return team_radio::decode(bytes.data(), bytes.size(), received); };
    require(bytes.size() == 59 && decode() && received.status.walk.target.x == -1.125 &&
                received.status.walk.target.y == 2. && received.status.walk.speed == .82 &&
                !received.intent.token && !received.intent.offerTo && !received.intent.targetX &&
                team_play::acknowledged(received.intent) == 66, "carry walking intent alongside an ACK");
    s.intent.offerTo = 3;
    s.intent.token = 24;
    s.intent.targetX = -33;
    bytes = team_radio::encode(s);
    require(decode() && received.intent.token == 24 && received.intent.targetX == -33 &&
                received.status.walk.speed < 0., "an offer owns all three target bytes");
    s.intent = {};
    s.status.walk = {};
    bytes = team_radio::encode(s);
    bytes[3] = 4;
    require(team_radio::decode(bytes.data(), team_radio::v4PacketSize, received) &&
                received.status.walk.speed < 0., "no walking hint in legacy RDT4");
    bytes[3] = 3;
    require(team_radio::decode(bytes.data(), team_radio::previousPacketSize, received) &&
                received.status.walk.speed < 0., "legacy RDT3");

    const team_world::Walk walk{{1., 0.}, 1.};
    set_play::PlayerModel model;
    model.update(1, {}, walk, .1, .09);
    const auto initial = model.variance();
    model.update(1, {}, walk, 1.2, .09);
    require(std::abs(model.position.x - .6) < 1e-9 && model.xx > model.yy && model.yy > initial,
            "half speed past the old 0.5 s cutoff; larger uncertainty along the run");
    const auto prior = model.variance();
    require(model.observe({.8, 0.}, .04, 10.) && model.position.x > .6 && model.position.x < .8 &&
                model.variance() < prior, "fuse a unique own-shirt observation");
    const auto corrected = model.position;
    require(!model.observe({.8, 0.}, .04, 10.) && !model.observe({4., 0.}, .04, 11.),
            "do not fuse an image twice or pull the model to an outlier");
    model.update(1, {}, walk, 1.4, .09);
    require(std::abs(model.position.x - corrected.x - .1) < 1e-9,
            "keep the visual correction when the head turns away");
    model.update(1, {}, walk, 2.1, .09);
    require(std::abs(model.position.x - 1.) < 1e-9, "a forward visual correction cannot cause overshoot");
    require(set_play::predict({}, walk, 3.).x == 1. &&
                set_play::predict({}, {{-1., 0.}, 0.}, 3.).x == 0., "stop extrapolation at destination");
    model.update(2, {.7, 0.}, {}, .02, .09);
    require(model.generation == 0 && model.lastVision == 10., "smooth a consistent packet");
    model.update(3, {model.position.x + .71, 0.}, {}, .02, .09);
    require(model.generation == 1 && model.lastVision < 0. && model.xx == .09,
            "a localization jump revokes old visual evidence");
    model.update((1ULL << 32) + 1, model.position, {}, .02, .09);
    require(model.generation == 2, "a new sender session cannot inherit the old track");
    model.update((1ULL << 32) + 1, model.position, {}, 3.6, .09);
    require(!model.valid(), "old prediction is not a permanent player");
    for (double side : {-1., 1.}) {
        set_play::PlayerModel diagonal;
        for (double t : {0., .5, 1.}) diagonal.update(1, {}, {{1., side}, 1.}, t, .09);
        require(diagonal.xy * side > 0. && diagonal.xx * diagonal.yy > diagonal.xy * diagonal.xy,
                "mirror the covariance with the run");
    }
}

void testIdentity() {
    using namespace pass_identity;
    const Point self{-6.69, 2.001}, radio{1.85, -.02}, visual{1.521, -.086};
    const auto noisy = polar(self, 6.7, bearing(self, radio));
    require(farTrackCost(self, visual, noisy) < 1. && farTrackCost(self, visual, {1., 2.}) >= 1.,
            "preserve angular continuity across radial noise");
    Memory memory;
    Report report{{2, radio, .12, .10, true}, {}, true, true, radio};
    Observation o{visual, visual, 1., .05, .09, Shirt::own, 0, false, teammate_pose::VisualClass::fieldPlayer,
                  memory, true, self, true};
    const auto sample = [&](Shirt shirt, double time) {
        o.stamp = time;
        o.shirt = shirt;
        return associate({o}, {report}, 0.).front();
    };
    const auto confirm = [&](double start) {
        require(!sample(Shirt::own, start).teammate && !sample(Shirt::own, start).teammate &&
                    !sample(Shirt::own, start+.1).teammate && !sample(Shirt::unknown, start+.2).teammate &&
                    !sample(Shirt::own, start+.3).teammate && sample(Shirt::own, start+.4).teammate == 2,
                "require four distinct own frames; unknown is neutral");
    };
    confirm(1.);
    o.age = 1.4;
    report.mate.communicationAge = 1.8;
    require(sample(Shirt::own, 1.4).teammate == 2 && memory.evidence == 4,
            "retain the track across a scan without counting stale images");
    o.age = .05;
    require(sample(Shirt::unknown, 3.).teammate == 2 && !sample(Shirt::unknown, 3.8).teammate,
            "unknown must not renew the last own-shirt timestamp");
    report.mate.communicationAge = .1;
    confirm(4.);
    ++report.generation;
    require(!sample(Shirt::unknown, 4.5).teammate, "reset association on a radio relocation");
    confirm(5.);
    require(!sample(Shirt::opponent, 5.5).teammate && !memory.confirmed, "an opponent vetoes history");
    confirm(6.);
    o.fallen = true;
    require(!sample(Shirt::own, 6.5).teammate, "a fallen receiver cannot be cleared");
    o.fallen = false;
    confirm(7.);
    report.mate.communicationAge = 2.31;
    require(!sample(Shirt::unknown, 7.5).teammate, "do not keep an expired radio identity");
    report.mate.communicationAge = .1;
    for (int i = 0; i < 4; ++i) sample(Shirt::unknown, 8. + .1 * i);
    require(!memory.confirmed && sample(Shirt::unknown, 8.4).suspected == 2,
            "unknown shirt cannot bypass a lane check");
    auto other = report;
    other.mate.id = 3;
    require(!associate({o}, {report, other}, 0.).front().suspected, "reject ambiguous radio candidates");
    confirm(9.);
    Memory second;
    Observation clone{o.position, o.odom, o.stamp, .05, .09, Shirt::own, 0, false, o.role,
                      second, true, self, true};
    const auto conflict = associate({o, clone}, {report}, 0.);
    require(!conflict[0].teammate && !conflict[1].teammate, "two bodies cannot claim one receiver");
}

void testScan() {
    set_play::Scan scan;
    require(!scan.update(1., false, true, true) && !scan.update(2., true, false, true) &&
                !scan.update(3., true, true, false), "wait for staging, placement and enough time");
    require(scan.update(4., true, true, true) == 0. && scan.update(4.5, true, false, true) > .87 &&
                scan.update(5., true, false, true) == 0. && scan.update(5.5, true, false, true).value() < -.87,
            "cover both wings even though the ball leaves the image");
    require(!scan.update(6., true, false, true) && scan.waitingForBall(false, 6.3) &&
                scan.waitingForBall(true, 6.1) && !scan.waitingForBall(true, 6.2) &&
                !scan.update(7., true, true, true), "wait for a new ball after the head settles; sweep only once");
    scan = {};
    scan.update(4., true, true, true);
    require(!scan.update(4.2, true, true, false) && scan.waitingForBall(true, 4.2),
            "a deadline interrupts the sweep but does not bypass reacquisition");
    scan = {};
    scan.update(1.,true,true,true);
    require(scan.update(3.5,true,false,true,true).value()>.87 &&
            !scan.update(3.75,true,false,true,false) && scan.waitingForBall(false,3.8) &&
            !scan.waitingForBall(true,3.90), "keep scanning while waiting for the pass, then reacquire");
    scan = {};
    scan.update(1.,true,true,true);
    require(!scan.update(5.,true,false,true,true), "the second wait cannot restart the four-second clock");
}

void testSweepDelivery() {
    using namespace pass_identity;
    for (auto ball : {Point{-6.03, 2.013}, Point{-6.04, -1.96}}) {
        const Point target{.75,std::copysign(2.5,ball.y)};
        const Point self{ball.x - .6, ball.y};
        const Point reported{target.x - .45, target.y};
        set_play::PlayerModel model;
        Memory memory;
        Decision id;
        for (int i = 0; i <= 5; ++i) {
            const double age = i == 5 ? 1.45 : .3 + .08 * i;
            model.update(1, reported, {target, 1.}, age, .09);
            Report r{{2, model.position, model.variance(), age, true}, {}, true, true, target};
            Observation o{target, target, 10. + age, .02, .16, i == 5 ? Shirt::unknown : Shirt::own, 0,
                          false, teammate_pose::VisualClass::fieldPlayer, memory, true, self, true};
            id = associate({o}, {r}, 0.).front();
            if (id.teammate && o.shirt == Shirt::own) model.observe(target, .16, o.stamp);
        }
        set_play::RestartObstacles scene;
        scene.rememberScanned(target, 640., 6, .19, false, Shirt::unknown, id, false);
        auto delivery = [&] {
            return passDelivery(ball, target, model.position, field, scene.opponents, .30, false, true, true,
                                scene.bodies, 2);
        };
        require(id.teammate == 2 && scene.bodies.size() == 1 && delivery().valid(),
                "lost packets and color during the sweep do not create a rival at the outlet");
        const auto defender = polar(ball, 3., bearing(ball, target));
        scene.rememberScanned(defender, 3300., 4, .19, false, Shirt::opponent, {}, false);
        require(!delivery().valid(), "a real defender seen on the first sweep still blocks a late kick");
        scene = {};
        scene.rememberScanned(defender, 5001., 4, .19, false, Shirt::opponent, {}, false);
        require(delivery().valid(), "a stale defender cannot permanently close the lane");
        scene.rememberScanned(defender, 1300., 4, .19, false, Shirt::unknown, {}, true);
        require(delivery().reject == PassReject::laneBlocked && scene.opponents.empty(),
                "a weak observation is still a body after looking away");
    }
}
} // namespace

int main() {
    testLostGoalKick();
    testTakerDeparture();
    testRestartDecisions();
    testTwoPlayerSupport();
    testDistanceAndLane();
    testOriginalOffers();
    testRadioAndPrediction();
    testIdentity();
    testScan();
    testSweepDelivery();
}
