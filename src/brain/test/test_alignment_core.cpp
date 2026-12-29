#include "utils/field_pose_ukf.h"
#include "utils/team_play.h"
#include "utils/active_player.h"
#include "utils/play_ball/contact_step.h"
#include "utils/formation.h"
#include "utils/visual_avoidance.h"
#include "utils/set_play.h"
#include "utils/opening_pass.h"
#include "utils/pass_plan.h"
#include "utils/bhuman_play_ball.h"
#include <cstdlib>
#include <iostream>
#include <set>

using namespace field_localization;
void check(bool ok, const char* message) {
    if (!ok) { std::cerr << message << '\n'; std::exit(1); }
}
void testDiameterRecovery() {
    FieldPoseTracker centre;
    const std::vector<Landmark> crosses{{{0.,-1.5},2},{{0.,1.5},2}};
    const std::vector<Landmark> conflict{{{5.46,-.34},2},{{.90,-.71},2}};
    centre.seed({-.9,-.79,0.},Pose::Zero());
    check(centre.observe({},conflict,{},crosses,7.,4.5,{1.,1.5,true,false}) == 0 &&
          centre.conflictingCrosses() && centre.poorQuality(1.),
          "reject both incompatible X marks even when one fits the seed");
    const std::vector<Landmark> diameter{{{2.,-1.5},2},{{2.,1.5},2}};
    centre.seed({-4.5,0.,1.57},Pose::Zero());
    for (int i=0;i<12;++i)
        centre.observe({},diameter,{},crosses,7.,4.5,{1.+.05*i,1.5,true,false});
    check(centre.poseAt(Pose::Zero()).x() < -4., "an ambiguous field mirror cannot relocate in play");
    for (double stamp : {2.,2.,1.98,2.4,2.9,3.5,3.5})
        centre.observe({},diameter,{},crosses,7.,4.5,{stamp,1.5,true,true});
    check(centre.poseAt(Pose::Zero()).x() < -4., "duplicate and sparse frames do not confirm recovery");
    bool recovered = false;
    for (int i=0;i<10;++i) {
        const double step = i*.03;
        const Pose odom(step,0.,0.);
        centre.predict(odom);
        auto view = diameter;
        for (auto& m : view) m.point.x() -= step;
        if (i%2) std::swap(view[0],view[1]);
        centre.observe({},view,{},crosses,7.,4.5,{4.+.05*i,1.5,false,true});
        recovered |= centre.recovered();
    }
    check(recovered && (centre.poseAt({.27,0.,0.})-Pose(-1.73,0.,0.)).norm()<.1,
          "six consistent moving views of the diameter recover a displaced seed on the legal half");
    check(!centre.poorQuality(4.5) && centre.poorQuality(8.), "quality expires without new registrations");
    centre.seed({-4.5,0.,0.},Pose::Zero());
    auto sceneMap = crosses;
    auto observations = diameter;
    for (int kind : {0,1,3}) {
        sceneMap.push_back({{-3.,kind-.5},kind});
        observations.push_back({{1.5,kind-.5},kind});
    }
    for (int i=0;i<20;++i)
        centre.observe({},observations,{},sceneMap,7.,4.5,{6.+.05*i,1.5,true,false});
    check(centre.poseAt(Pose::Zero()).x() < -4.,
          "a repeated diameter cannot erase a better supported field hypothesis");
    PoseUkf stable, walking;
    stable.seed(Pose::Zero(),Pose::Zero());
    walking.seed(Pose::Zero(),Pose::Zero());
    const std::vector<Landmark> farMark{{{4.,0.},3}};
    check(stable.landmark({{4.3,0.},3},farMark,true) && walking.landmark({{4.3,0.},3},farMark,false) &&
          std::abs(walking.poseAt(Pose::Zero()).x()) < std::abs(stable.poseAt(Pose::Zero()).x()),
          "a distant moving-camera observation applies a smaller correction");
}

void testEntryConfirmation() {
    EntryPoseConfirmation entry;
    const Pose odom = Pose::Zero();
    const Pose right(-4.10,-4.65,1.59);
    entry.start(10.);
    check(!entry.observe(9.98,right,odom) && !entry.observe(10.02,right,odom) &&
          !entry.observe(10.02,right,odom), "LT+A needs two fresh images from this request");
    const Pose step(.12,0.,.08);
    check(entry.observe(10.34,compose(right,step),step), "consistent entry poses account for odometry");
    entry.start(11.);
    check(!entry.observe(11.05,{-5.851,-5.5,1.397},odom) &&
          !entry.observe(13.89,{-6.260,-5.497,1.360},odom) &&
          !entry.observe(14.20,right,odom) && entry.observe(14.51,right,odom),
          "the two occluded 170 entry solutions do not confirm each other or the next good pose");
    entry.start(20.);
    check(!entry.observe(20.1,right,odom) && !entry.observe(22.,right,odom),
          "a view before a long gap cannot confirm a new entry pose");
}

void testOpeningScan() {
    using opening_pass::ReceiverScan;
    using team_play::Point;
    constexpr Point slot{-.50,3.}, radio{-.64,3.02}, ball{.02,-.01};
    constexpr double bearing=.45;
    ReceiverScan scan;
    check(ReceiverScan::aim(slot,radio).x==radio.x &&
          ReceiverScan::aim(slot,Point{-.5,-3.}).y==slot.y &&
          ReceiverScan::aim(slot,std::nullopt).x==slot.x,
          "use the receiver bearing only for a trusted report near the assigned slot");
    check(!scan.update(1.,false,true,ball,bearing) && !scan.update(1.2,true,false,ball,bearing) &&
          scan.update(2.,true,true,ball,bearing)==bearing,
          "the sweep starts at the receiver only after local placement and localization");
    const auto left=scan.update(2.15,false,true,{},0.);
    const auto right=scan.update(2.45,false,true,{},0.);
    check(left && right && std::abs(*left-bearing-ReceiverScan::pan)<1e-8 &&
          std::abs(*right-bearing+ReceiverScan::pan)<1e-8 && scan.ball.x==ball.x &&
          !scan.update(2.61,false,true,{},0.) && scan.head.waitingForBall(true,2.69) &&
          !scan.head.waitingForBall(true,2.80) && !scan.update(2.9,true,true,ball,bearing),
          "one 600 ms sweep survives losing the ball and never repeats after a timeout");

    scan={};
    scan.update(3.,true,true,ball,bearing);
    scan.observe(3.1,7,true,slot,{{-.7,2.9},.1,true,false,.25});
    scan.observe(3.2,7,true,slot,{{-.7,-2.9},.1,true,true,.8});
    check(!scan.saved.valid && scan.update(3.21,false,true,{},0.),
          "a weak or wrong-side track cannot finish the sweep");
    teammate_pose::Filter filter;
    filter.updateCommunication(1,radio,.09);
    teammate_pose::VisualObservation shirt{1,{-1.02,2.65},.04,3.23,.04,
        teammate_pose::VisualClass::fieldPlayer,3,4,true,false};
    check(filter.updateVision(shirt,true) && filter.estimate().reliableVision,
          "a repeatedly seen receiver should be fused");
    const auto fix=scan.observe(3.27,7,true,slot,filter.estimate());
    check(!scan.update(3.27,false,true,{},0.) && scan.head.finished &&
          scan.head.waitingForBall(true,3.29) && scan.head.waitingForBall(false,3.50),
          "a fix ends the sweep early but an old or shared ball cannot release the offer");
    filter.updateCommunication(2,{-.72,2.94},.09);
    check(filter.updateVision(shirt,true),"the same track can be reprojected after a radio packet");
    const auto repeated=scan.observe(3.32,7,true,slot,filter.estimate());
    check(filter.estimate().position.x!=fix.position.x && repeated.position.x==fix.position.x && scan.savedAt==3.27,
          "reprojecting the same image cannot move or renew the saved fix");
    filter.updateCommunication(3,radio,.09);
    const auto retained=scan.observe(3.65,7,true,slot,filter.estimate());
    check(!scan.head.waitingForBall(true,3.59) && scan.saved.valid && !filter.estimate().reliableVision,
          "the opening fix survives the radio-only tick after looking down");
    const auto corrected=opening_pass::passTarget(ball,slot,radio,.65,retained);
    const auto uncorrected=opening_pass::passTarget(ball,slot,radio,.65,filter.estimate());
    check(corrected && uncorrected && corrected->source==opening_pass::TargetSource::vision &&
          corrected->point.x<uncorrected->point.x && corrected->point.y<uncorrected->point.y,
          "the retained fusion changes the committed target on the new ball frame");
    const auto silent=opening_pass::passTarget(ball,slot,std::nullopt,.68,scan.observe(3.68,7,true,slot,{}));
    check(silent && silent->source==opening_pass::TargetSource::vision && silent->point.x==corrected->point.x,
          "a radio pose expiring during reacquisition must not erase the visual fix");
    auto reset=scan;
    reset.observe(3.71,8,true,slot,{});
    check(!reset.saved.valid,"a new radio session must invalidate the saved fix");
    reset=scan;
    reset.observe(3.71,7,false,slot,{});
    check(!reset.saved.valid,"lost localization or a fallen receiver invalidates the fix");
    scan.observe(4.80,7,true,slot,filter.estimate());
    check(!scan.saved.valid && !scan.update(4.80,true,true,ball,bearing),
          "a late reacquisition falls back to the usual target without another sweep");
}

void testCloseKickHandoff() {
    using namespace active_player;
    // Blue 4, 97.2 s after kickoff. A brief occlusion added the missing-ball
    // penalty to an executing kicker's bid, with the ball still 44 cm away.
    Agent owner, teammate;
    owner.id=4;
    owner.position={-1.25,.09};
    owner.ball={{-.81,.09},{},.198,true,true};
    owner.kicking=true;
    teammate.id=2;
    teammate.position={-2.70,.11};
    teammate.ball={{-.59,.11},{},.10,true,false};
    HandoffConfirmation handoff;
    const auto select=[&](const Agent& current,double now,double bid=3.34,double next=1.94) {
        Selection choice;
        choice.contest=Selection::close;
        choice.reference=teammate.ball.position;
        choice.player=teammate.id;
        choice.selectedTime=next;
        choice.bids={{current.id,bid},{teammate.id,next}};
        handoff.retain(choice,current.id,{current,teammate},true,now);
        return choice.player;
    };
    check(select(owner,1.)==4, "brief occlusion at the feet preserves a slow kick in progress");
    auto stale=owner;
    stale.ball.age=.28;
    check(select(stale,1.082)==2, "an expired observation ends the occlusion grace before its deadline");
    auto moving=owner;
    moving.ball.velocity={.5,.5};
    check(select(moving,2.)==2, "a moving ball can leave the screened kicker immediately");
    auto fallen=owner;
    fallen.upright=false;
    check(select(fallen,3.)==2, "falling during a screened kick releases ownership");
    auto approaching=owner;
    approaching.kicking=false;
    check(select(approaching,4.)==2, "a missing ball without an executing kick gets no grace");
    auto displaced=owner;
    displaced.position.y+=.50;
    displaced.ball.position.y+=.50;
    check(select(displaced,4.5)==2, "a conflicting team ball cancels the occlusion grace");
    teammate.position={-.75,.11};
    check(select(owner,5.,3.34,.25)==2, "a teammate already at the ball takes over immediately");

    // Blue 2's fresh 61 cm bid was beaten by only 20 ms.
    owner.position={-.61,0.};
    owner.ball={{},{},.10,true,false};
    owner.kicking=false;
    teammate.ball=owner.ball;
    check(select(owner,6.,1.01,.99)==4 && select(owner,6.31,1.01,.99)==4 &&
          select(owner,6.33,1.01,.99)==2,
          "a marginal fresh close-ball challenge must persist for 320 ms");
    check(select(owner,7.,1.01,.81)==4 && select(owner,7.13,1.01,.81)==2,
          "a larger advantage keeps the usual short confirmation");
}

void testPendingKickApproach() {
    using visual_avoidance::Obstacle;
    bhuman_play_ball::ContactStep step;
    const team_play::Point ball{.44,0.};
    constexpr double direction=-1.57;
    const Obstacle beside{{.36,.30},.16,.18,false};
    const auto detour=[&](Obstacle obstacle,double now) {
        return visual_avoidance::walkingKickApproachSide({obstacle},ball,direction,false,step.finishing(now))!=0;
    };
    check(detour(beside,1.) && step.start(1.,100,ball,direction) && !detour(beside,1.05),
          "a pending request can reach motion past a standing player beside the ball");
    check(detour({{.36,.04},.14,.18,false},1.05) &&
          detour({beside.center,.16,.18,true},1.05) &&
          detour({beside.center,.09,.15,false,true},1.05),
          "before motion acknowledges, the contact path still avoids bodies, fallen players and posts");
    check(detour(beside,1.+step.acknowledgementTime),
          "an unacknowledged step stops relaxing avoidance at its deadline");
    step={};
    check(step.start(2.,200,ball,direction) && step.acknowledge(2.08,200) &&
          !detour(beside,2.20) && detour(beside,2.50),
          "motion adoption extends the contact path only for the remaining step");
}

int main() {
    testEntryConfirmation();
    testOpeningScan();
    testCloseKickHandoff();
    testPendingKickApproach();
    using Role=formation::Role;
    const std::vector<formation::Slot> reduced{{{-3.,-.4},Role::defender,1},{{3.,0.},Role::forward,2},
        {{0.,1.},Role::midfielder,3},{{-1.,-1.},Role::midfielder,3}};
    const std::vector<team_play::Player> three{{2,{-3.,.4}},{3,{3.,0.}},{5,{-1.,1.}}};
    const auto assigned=formation::assign(three,reduced);
    check(assigned.mirrored && assigned.indices==std::vector<int>{0,1,3},
          "formation considers both equal-priority slots and their mirror with three players");
    const std::vector<formation::Slot> symmetric{{{0.,-1.},Role::defender,1},{{0.,1.},Role::forward,1}};
    const auto contested=formation::assign({{2,{},1},{3,{},1}},symmetric);
    check(!contested.mirrored && contested.indices==std::vector<int>{1,0} &&
          contested.costs==std::vector<double>{1.,0.},
          "only the first radio claimant keeps the slot bonus and ties prefer the original mirror");
    const auto forced=formation::assign({{2,{}},{3,{}}},symmetric,true);
    check(forced.mirrored && forced.slots.front().home.y==1. &&
          forced.indices==std::vector<int>{0,1} && forced.costs==std::vector<double>{1.,1.},
          "a forced mirror without prior claims keeps the first equal-cost permutation");
    const std::vector<team_play::Point> occupied{{-.1,0.},{0.,0.},{.2,.25},{.4,-.2},{1.,0.},{.1,1.}};
    check(visual_avoidance::depthClearance(occupied,{1.,0.},.25)==.4 &&
          visual_avoidance::depthClearance(occupied,{0.,1.},.25)==.25 &&
          visual_avoidance::depthClearance({}, {1.,0.},.25)==1e9,
          "depth scans use the closest positive projection strictly inside the collision corridor");
    const std::vector<visual_avoidance::Obstacle> visual{{{.5,.1},.1,.05,false},{{.2,-.4},.1,.1,true}};
    for (int i=-180;i<=180;++i) {
        const double angle=i*bhuman_play_ball::degree;
        const team_play::Point ray{std::cos(angle),std::sin(angle)};
        check(visual_avoidance::clearance(visual,ray)==visual_avoidance::clearance(visual,angle),
              "shared ray direction preserves vision clearance");
    }
    check(visual_avoidance::ballApproachSide({{{.65,0.},.32,.20,true}},{1.,0.})!=0,
          "a fallen robot on the ball approach prevents direct kicking");
    check(visual_avoidance::ballApproachSide({{{1.03,0.},.20,.18,false}},{1.,0.})==0,
          "a robot behind the ball does not block the approach");
    const std::vector<visual_avoidance::Obstacle> adjacent{{{.23,.26},.16,.18,false}};
    check(visual_avoidance::ballApproachSide(adjacent,{.48,0.})!=0 &&
          visual_avoidance::ballApproachSide(adjacent,{.48,0.},true)==0 &&
          visual_avoidance::ballApproachSide({{{.25,.08},.16,.18,false}},{.48,0.},true)!=0 &&
          visual_avoidance::ballApproachSide({{{.24,.24},.11,.18,false,true}},{.48,0.},true)!=0,
          "near-ball rough mode ignores side padding but preserves a body or post in the way");
    const std::vector<visual_avoidance::Obstacle> beyondKickPose{{{.39,.10},.14,.18,false}};
    check(visual_avoidance::ballApproachSide(beyondKickPose,{.57,0.},true)!=0 &&
          visual_avoidance::walkingKickApproachSide(beyondKickPose,{.57,0.},0.,false)==0 &&
          visual_avoidance::walkingKickApproachSide(beyondKickPose,{.57,0.},3.14159,false)!=0,
          "a close walking kick checks the actual directional approach, not the path to the ball");
    check(visual_avoidance::walkingKickApproachSide({{{.18,.04},.14,.18,false}},{.55,0.},0.,true)!=0 &&
          visual_avoidance::walkingKickApproachSide({{{.36,.08},.14,.18,false}},{.57,0.},0.,true)!=0 &&
          visual_avoidance::walkingKickApproachSide({{{.44,.02},.22,.18,true}},{.55,0.},0.,false)!=0 &&
          visual_avoidance::walkingKickApproachSide({{{.42,.18},.09,.15,false,true}},{.55,0.},0.,false)!=0,
          "near kicking still avoids a body at the feet, fallen players and fixed obstacles");
    const std::vector<visual_avoidance::Obstacle> besideSwing{{{.36,.28},.16,.18,false}};
    check(visual_avoidance::walkingKickApproachSide(besideSwing,{.37,0.},-1.57,false)!=0 &&
          visual_avoidance::walkingKickApproachSide(besideSwing,{.37,0.},-1.57,false,true)==0 &&
          visual_avoidance::walkingKickApproachSide({{{.19,.05},.16,.18,false}},{.37,0.},-1.57,false,true)!=0 &&
          visual_avoidance::walkingKickApproachSide({{{.36,.28},.16,.18,true}},{.37,0.},-1.57,false,true)!=0,
          "an adopted contact step can finish past a standing player to the side, but not through a body or fallen player");
    check(pass_plan::onReceiveCourse({-4.8,-1.2},{.25,-1.25},{-.1,.65}) &&
          !pass_plan::onReceiveCourse({-4.8,-1.2},{.25,-1.25},{-.1,3.}),
          "receiver can collect a deflected pass without accepting an unrelated ball");
    check(pass_plan::rollingOnRoute({-4.5,-1.1},{.25,-1.25},{-3.,-.6},{2.,.4}) &&
          !pass_plan::rollingOnRoute({-4.5,-1.1},{.25,-1.25},{-3.,-.6},{-2.,.4}),
          "only a rolling pass toward the announced receiver reserves its lane");
    const set_play::Pitch lanePitch{7.,4.5,4.,3.,6.,1.5,4.9,1.3,1.5};
    const auto clearLane=set_play::yieldPassLane({2.,.3},{2.,-2.},{0.,0.},{5.,0.},lanePitch);
    check(clearLane.y>.65 && std::abs(clearLane.x-2.)<.01,
          "restart support beside the ball route steps out on its own side instead of crossing");
    PoseUkf filter;
    filter.seed({.22,-.2,.18}, {0.,0.,0.});
    const std::vector<Segment> map = {{{-4.,-2.},{4.,-2.}},{{2.,-2.},{2.,3.}}};
    const std::vector<Landmark> landmarks = {{{2.,-2.},0},{{-4.,-2.},0}};
    int lines = 0, marks = 0;
    for (int i=0; i<12; ++i) {
        lines += filter.line({{.5,-2.},{1.6,-2.}}, map);
        marks += filter.landmark({{2.,-2.},0}, landmarks);
        lines += filter.line({{2.,-1.},{2.,1.}}, map);
    }
    check(lines>10 && marks>5, "recognized stable features must update");
    check(filter.poseAt(Pose::Zero()).norm()<.07, "line+landmark should converge");
    const auto p = filter.poseAt({.24,0.,.15});
    check(std::abs(p.x()-.24)<.06 && std::abs(p.z()-.15)<.06, "prediction without a camera frame");
    check(!filter.landmark({{4.,2.},0}, landmarks), "incorrect landmark must be rejected");
    PoseUkf heading; heading.seed({0.,0.,3.12},{0.,0.,0.});
    check(heading.predict({0.,0.,.18}) && heading.poseAt({0.,0.,.18}).z() < -2.9,
          "sigma-point heading must wrap across pi");
    FieldPoseTracker tracker;
    tracker.seed({.96,.01,.02}, Pose::Zero());
    for (int i=0; i<20; ++i)
        tracker.observe({{{.5,-2.},{1.6,-2.}},{{2.,-1.},{2.,1.}}}, {{{2.,-2.},0}},
                        map, landmarks, 7., 4.5, {1.+.05*i,1.5,true,false});
    check(tracker.poseAt(Pose::Zero()).norm()<.12,
          "independent hypotheses recover from an offset entry point");
    const auto remembered = tracker.poseAt(Pose::Zero());
    tracker.observe({}, {{{-.85,.0},0}}, map, landmarks, 7.,4.5, {2.,1.5,true,false});
    check((tracker.poseAt(Pose::Zero())-remembered).norm()<.1,
          "an incompatible landmark must not switch the tracked hypothesis");

    testDiameterRecovery();

    const std::vector<team_play::Player> players{{1,{-3.1,0.}},{2,{1.9,1.}},{3,{1.8,-1.}},{4,{.1,0.}}};
    const std::vector<team_play::Point> slots{{-3.,0.},{0.,0.},{2.,-1.},{2.,1.}};
    const auto assignment = team_play::assign(players,slots);
    check(assignment == std::vector<int>({0,3,2,1}), "nearby players keep distinct team slots");
    check(team_play::timeToBall({-1.2,0.},0.,{0.,0.},{7.,0.}) <
          team_play::timeToBall({.7,0.},0.,{0.,0.},{7.,0.}),
          "approach time prefers an aligned player behind the ball over a closer one ahead");
    using active_player::Agent;
    using Roles=active_player::RoleHistory<5>;
    Roles roles;
    roles.accept(2,10,Roles::playBall);
    roles.commit(3,2);
    roles.accept(2,10,Roles::playBall);
    check(roles.role(2)==Roles::observe && roles.role(3)==Roles::playBall,
          "local role assignment is not overwritten by repeatedly reading the same teammate packet");
    roles.accept(2,11,Roles::playBall);
    check(roles.role(2)==Roles::playBall, "new teammate claims are imported once");
    using Ball=active_player::Ball;
    const active_player::Field adult{7.,4.5,3.,3.,2.,2.1};
    const Ball reference{{0.,0.},{},.05,true,false};
    {
        active_player::HandoffConfirmation handoff;
        Agent owner, teammate;
        owner.id=2; owner.position={-1.15,0.}; owner.ball=reference;
        teammate.id=4; teammate.position={0.,.5}; teammate.ball=reference;
        Agent third=teammate;
        third.id=3;
        std::vector<Agent> candidates={owner,teammate,third};
        active_player::Selection proposed;
        proposed.contest=active_player::Selection::close;
        proposed.player=teammate.id;
        proposed.selectedTime=2.36;
        proposed.bids={{owner.id,2.49},{teammate.id,proposed.selectedTime}};
        const auto apply=[&](active_player::Selection selection,double now,bool ordinary=true) {
            handoff.retain(selection,owner.id,candidates,ordinary,now);
            return selection.player;
        };
        check(apply(proposed,1.)==owner.id && apply(proposed,1.05)==owner.id,
              "a 50 ms, 130 ms arrival advantage does not cancel the close owner's kick command");
        auto same=proposed;
        same.player=owner.id;
        check(apply(same,1.06)==owner.id && apply(proposed,1.1)==owner.id &&
              apply(proposed,1.18)==owner.id && apply(proposed,1.23)==teammate.id,
              "confirmation starts over after a transient challenge and commits a sustained advantage");
        auto other=proposed;
        other.player=third.id;
        other.bids={{owner.id,2.49},{third.id,2.36},{teammate.id,2.42}};
        check(apply(proposed,1.24)==owner.id && apply(other,1.31)==owner.id &&
              apply(other,1.37)==other.player,
              "alternating faster teammates cannot extend the incumbent's confirmation window");
        auto clear=proposed;
        clear.selectedTime=1.7;
        clear.bids.back().second=clear.selectedTime;
        check(apply(clear,1.39)==teammate.id, "a clear arrival advantage is handed off immediately");
        auto rolling=proposed;
        rolling.rollingWeight=.9;
        rolling.selectedTime=.55;
        rolling.bids={{owner.id,.68},{teammate.id,.55}};
        check(apply(rolling,1.4)==teammate.id && apply(proposed,1.45,false)==teammate.id,
              "an imminent rolling interception or a restart skips confirmation");
        candidates.front().upright=false;
        check(apply(proposed,1.5)==teammate.id, "a fallen owner is replaced immediately");
        candidates.front().upright=true;
        candidates.front().ball.disappeared=true;
        check(apply(proposed,1.6)==teammate.id, "ball loss clears the pending owner");
    }
    Agent current;
    current.id=2; current.position={-2.3,0.}; current.ball=reference; current.wasActive=true;
    Agent challenger=current;
    challenger.id=3; challenger.position={-2.08,0.}; challenger.wasActive=false;
    auto select=[&](Agent a,Agent b) {return active_player::elect({a,b},2,reference,adult,.30,false);};
    check(select(current,challenger).player==2,
          "a marginally faster challenger does not dislodge the previous active role");
    challenger.position={-.45,0.};
    check(select(current,challenger).player==3,
          "a clear arrival-time advantage changes the active role");
    challenger.position={-1.65,0.};
    check(select(current,challenger).player==3,"the baseline margin expires past half a second");
    current.finalPassStep=true;
    check(select(current,challenger).player==2 &&
        active_player::elect({current,challenger},3,reference,adult,.30,false).player==2,
        "both robots retain a close incumbent bid during the reported final step");
    challenger.position={-.45,0.};
    check(select(current,challenger).player==3,"a substantially faster challenger can still take over");
    current.finalPassStep=false;
    current.upright=false;
    challenger.position={-1.50,0.};
    check(select(current,challenger).player==3, "a newly fallen incumbent pays the get-up time");
    current.upright=true; current.lastKicker=true;
    challenger.position={-1.9,0.};
    check(select(current,challenger).player==3, "the previous set-play kicker yields to a teammate");
    current.lastKicker=false; current.wasActive=false; current.position={-.6,0.};
    challenger.position={-.22,0.};
    check(select(current,challenger).player==3, "election uses arrival time without a separate receipt priority");
    current.ball.known=false;
    challenger.position={-5.5,0.};
    const auto observing=select(current,challenger);
    check(observing.player==3 && observing.observer==2,
          "closer player without a local ball observes; the teammate with vision retains play-ball");
    challenger.ball.age=4.1;
    check(select(current,challenger).player==0 && select(current,challenger).observer==2,
          "expired ball memory cannot elect a kicker");
    check(!active_player::disagrees({0.,0.},{.90,0.},1.,2.,false) &&
           active_player::disagrees({0.,0.},{.90,0.},1.,2.,true) &&
          !active_player::disagrees({0.,0.},{.72,0.},1.,2.,true),
          "ball disagreement uses different enter and exit distances");
    check(active_player::keeperArea({-4.12,0.},adult,true) &&
          !active_player::keeperArea({-4.12,0.},adult,false),
          "the keeper's incumbent zone has the B-Human hysteresis");
    current.position={0.,0.}; current.ball={{1.1,.1},{-1.1,0.},.05,true,false};
    const auto hit=active_player::localIntercept(current,.30,adult);
    check(std::abs(hit.x)<.05 && std::abs(hit.y-.1)<.05,
          "a reachable crossing is used instead of the distant stop point");
    current.ball={{.18,.9},{-1.,0.},.05,true,false};
    const auto beside=active_player::fieldIntercept(current,.30,adult);
    check(!beside.motionCrossing.valid && std::abs(beside.reference.x)<.01 &&
          std::abs(beside.reference.y-.9)<.01,
          "a fresh lateral crossing is the election reference even without an eligible walking block");
    current.wasActive=true;
    challenger.position={-1.5,-.5}; challenger.ball=current.ball;
    check(select(current,challenger).player==current.id,
          "a nearby rolling ball does not hand over the active role just because the walking block is ineligible");
    current.position={6.05,4.}; current.ball={{6.85,4.},{3.,0.},.05,true,false};
    const auto sidelines=active_player::fieldIntercept(current,.30,adult);
    check(std::abs(sidelines.reference.x-8.)<.01,
          "the blended election reference is clipped to the carpet after predicting ball travel");
    current.position={6.,0.}; current.yaw=3.141592653589793;
    current.ball={{4.7,0.},{2.,0.},.05,true,false};
    check(!active_player::crossing(current,.30,adult).valid,
          "a rolling shot entering the opponent goal is not intercepted");
    {
        // After blue 2's corner in the 6:6 match, the projected meeting point
        // (8.48,3.35) was already beyond the 7 m goal line and even the carpet.
        Agent taker;
        taker.position={7.10,4.57}; taker.yaw=-2.40;
        taker.ball={{7.05,1.52},{1.35,1.74},.066,true,false};
        const auto outside=active_player::fieldIntercept(taker,.30,adult);
        check(!outside.motionCrossing.valid && !active_player::crossing(taker,.30,adult,true).valid &&
              std::abs(outside.reference.x)<=adult.halfLength+adult.carpetBorder,
              "a ball that will leave play before it reaches either foot cannot trigger an intercept");
        // Same boundary at the other end: a ball that still overlaps the
        // line can be saved; the restart taker may also be outside the field.
        taker.position={-7.04,.5}; taker.yaw=0.;
        taker.ball={{-6.50,.5},{-1.,0.},.05,true,false};
        check(active_player::crossing(taker,.30,adult).valid,
              "keep a reachable goal-line interception while part of the ball is in play");
    }
    {
        Agent left, right;
        left.id=2; left.position={-.64,.16}; left.ball={{0.,.01},{.45,0.},.07,true,false};
        left.interceptReference=team_play::Point{1.25,.13};
        right.id=4; right.position={-.65,-.16}; right.ball={{0.,-.01},{.45,0.},.07,true,false};
        right.interceptReference=team_play::Point{-1.1,-.04};
        auto both=[&](int self,bool ordinary=true) {
            return active_player::elect({left,right},self,reference,adult,.30,false,ordinary);
        };
        const auto low=both(left.id), high=both(right.id);
        check(low.contest==active_player::Selection::close && high.contest==active_player::Selection::close &&
              low.player==left.id && high.player==left.id &&
              std::abs(low.reference.x)<.01 && std::abs(high.reference.x)<.01,
              "close same-ball views do not use two distinct personal intercept targets or split a close bid");
        check(both(left.id,false).contest==active_player::Selection::approach,
              "the close-ball tie rule does not override restart election");

        right.wasActive=right.reportedActive=right.kicking=true;
        right.position={-.83,-.16};
        right.reportLag=.46;
        right.ball.age=.53;
        right.ageAtReport=.07;
        check(both(left.id).player==right.id,
              "a recently reported executing player keeps the ball for its kick step against a marginal bid");
        right.reportLag=.57;
        right.ball.age=.64;
        const auto beforeAge=both(left.id);
        right.reportLag=.59;
        right.ball.age=.66;
        const auto afterAge=both(left.id);
        check(beforeAge.player==right.id && afterAge.player==right.id &&
              afterAge.selectedTime>beforeAge.selectedTime && afterAge.selectedTime-beforeAge.selectedTime<.08,
              "a teammate report crossing 650 ms smoothly loses weight without interrupting its kick");
        right.reportLag=1.4;
        right.ball.age=1.47;
        check(both(left.id).player==left.id,
              "an old executing claim cannot keep the ball from a current close player");
        right.reportLag=0.;
        right.ball.age=.07;
        right.upright=false;
        check(both(left.id).player==left.id, "a fallen kicker relinquishes a close ball immediately");
        right.upright=true;
        right.lastKicker=true;
        check(both(left.id).player==left.id, "the previous restart taker may not reclaim via its kick status");
        right.lastKicker=false;
        const auto atSpeed=[&](double speed) {
            Ball ball=reference;
            ball.velocity={speed,0.};
            left.ball=right.ball=ball;
            right.ageAtReport=ball.age;
            return active_player::elect({left,right},left.id,ball,adult,.30,false);
        };
        const auto slowTouch=atSpeed(1.14), moderateTouch=atSpeed(1.16);
        const auto beforeRoll=atSpeed(1.24), afterRoll=atSpeed(1.26);
        check(slowTouch.player==right.id && moderateTouch.player==right.id &&
              beforeRoll.player==right.id && afterRoll.player==right.id &&
              beforeRoll.rollingWeight==0. && afterRoll.rollingWeight>0. &&
              std::abs(afterRoll.selectedTime-beforeRoll.selectedTime)<.12,
              "speed jitter near contact cannot abruptly replace the shared close kick bid");
        Agent atFeet, upfield;
        atFeet.id=2; atFeet.position={.13,-.10}; atFeet.yaw=2.33;
        atFeet.wasActive=atFeet.reportedActive=true; // request sent, policy status has not arrived yet
        upfield.id=4; upfield.position={2.12,-2.35}; upfield.yaw=-.10;
        Ball glimpse={{0.,0.},{1.51,-1.63},.07,true,false};
        const auto electGlimpse=[&](int self) {
            atFeet.ball=upfield.ball=glimpse;
            return active_player::elect({atFeet,upfield},self,glimpse,adult,.30,false);
        };
        const auto bump=electGlimpse(atFeet.id), peerBump=electGlimpse(upfield.id);
        check(bump.player==atFeet.id && peerBump.player==atFeet.id && bump.rollingWeight==0.,
              "the 7:4 near-foot velocity impulse cannot hand a new kick request to a distant teammate");
        glimpse.position={1.50,-1.60};
        const auto released=electGlimpse(atFeet.id);
        check(released.player==upfield.id && released.rollingWeight>0.,
              "as soon as the ball has left the feet, the better positioned receiver wins without a fixed hold");
        {
            Agent near, receiver;
            near.id=4; near.position={-3.,0.}; near.wasActive=true;
            receiver.id=3; receiver.position={-.5,0.}; receiver.yaw=M_PI;
            const auto crossingBid=[&](double range,int self) {
                near.ball=receiver.ball=Ball{{near.position.x+range,0.},{2.45,0.},.06,true,false};
                return active_player::elect({near,receiver},self,near.ball,adult,.95,false);
            };
            // A reachable downstream crossing existed on both samples of
            // the seed-2 near-foot turn; no new contact separated them.
            for (const int self:{near.id,receiver.id}) {
                const auto inside=crossingBid(.49,self), outside=crossingBid(.51,self);
                check(inside.player==near.id && outside.player==near.id &&
                      std::abs(inside.selectedTime-outside.selectedTime)<.25,
                      "centimetres of near-ball jitter must not switch to a remote intercept and back");
                const auto away=crossingBid(.95,self);
                check(away.player==receiver.id && away.contest==active_player::Selection::rolling,
                      "a departing fast ball still hands off to its reachable receiver in the same frame");
            }
        }
        {
            const active_player::Field pitch{7.,4.5,3.,3.,2.,2.1};
            // Seed 1, t=413.321: a fast outward ball still inside the
            // keeper's bid area and player 4 facing its path outside it.
            Ball b{{-5.48,-1.23},{3.96,.98},.067,true,false};
            Agent k, r;
            k.id=1; k.keeper=k.wasActive=k.reportedActive=true;
            k.position={-6.19,-1.36}; k.yaw=-.33;
            r.id=4; r.position={-.86,-.66}; r.yaw=-2.95;
            k.ball=r.ball=b;
            const auto ballot=[&](Agent keeper, Agent fieldPlayer, int self, bool ordinary=true) {
                return active_player::elect({keeper,fieldPlayer},self,keeper.ball,pitch,.95,false,ordinary);
            };
            const auto keeperCanBid=[&](const active_player::Selection& v) {
                return std::any_of(v.bids.begin(),v.bids.end(),[&](auto bid){return bid.first==k.id;});
            };
            for (int self:{k.id,r.id}) {
                const auto next=ballot(k,r,self);
                check(!keeperCanBid(next) && next.player==r.id,
                      "both robots hand the ball off only to a reachable field receiver outside the keeper zone");
            }
            auto stale=r; stale.reportLag=.65;
            auto otherBall=r; otherBall.ball.velocity={-1.,0.};
            auto away=r; away.position={-2.78,2.60}; away.yaw=-1.77;
            auto touch=k; touch.position={-5.82,-1.30};
            check(keeperCanBid(ballot(k,stale,k.id)) && keeperCanBid(ballot(k,otherBall,k.id)) &&
                  keeperCanBid(ballot(k,away,k.id)) && keeperCanBid(ballot(touch,r,k.id)) &&
                  keeperCanBid(ballot(k,r,k.id,false)) &&
                  active_player::elect({k},k.id,b,pitch,.95,false).player==k.id,
                  "lost, disagreeing or distant receivers, a close clearance, restarts and a lone keeper retain cover ownership");
            for (auto v:{team_play::Point{.5,0.},team_play::Point{-3.,-1.}}) {
                k.ball.velocity=r.ball.velocity=v;
                check(keeperCanBid(ballot(k,r,k.id)),"slow or incoming balls remain the keeper's to contest");
            }
        }
        glimpse.position={0.,0.};
        atFeet.ball=glimpse;
        upfield.ball=glimpse;
        atFeet.ball.disappeared=true;
        check(active_player::elect({atFeet,upfield},upfield.id,glimpse,adult,.30,false).player==upfield.id,
              "a player that lost the ball cannot suppress a teammate's real intercept");
        right.wasActive=right.reportedActive=right.kicking=false;
        left.ball.velocity=right.ball.velocity={3.,0.};
        left.ball.position.y=1.80;
        right.ball.position.y=1.82;
        left.position={1.2,1.90}; left.yaw=3.141592653589793;
        right.position={2.5,1.90}; right.yaw=left.yaw;
        check(both(left.id).contest==active_player::Selection::rolling &&
              both(left.id).player==left.id && both(right.id).player==left.id,
              "both sides elect the first reachable intercept of a fast released ball");
        const auto onField=active_player::rollingReference({{6.5,3.},{2.,1.},.05,true,false},.30,adult);
        {
            // 3:2 half, t=141.423. Red's shot crosses blue 4's feet before
            // a new walking step could start. Blue 5 is another 2.8 m away.
            Agent block, downstream;
            block.id=4; block.position={-.20,-.36}; block.yaw=-.40;
            downstream.id=5; downstream.position={-3.02,.06}; downstream.yaw=.12;
            block.wasActive=block.reportedActive=true;
            Ball shot{{.16,-.53},{-7.55,1.14},.064,true,false};
            block.ball=downstream.ball=shot;
            Ball shared=shot;
            shared.position={.40,-.55}; // about 32 ms of travel behind the local observation
            for (const int self:{block.id,downstream.id}) {
                const auto choice=active_player::elect({block,downstream},self,shared,adult,.30,false);
                check(choice.player==block.id,"a fast shot already crossing the feet belongs to the blocker");
            }
            auto missed=block; missed.position.y+=.50;
            auto stale=block; stale.reportLag=.55; stale.ball.age+=.55;
            auto departed=shared; departed.velocity={7.55,-1.14};
            check(!active_player::interceptionTime(missed,shared,.30,adult) &&
                  !active_player::interceptionTime(stale,shared,.30,adult) &&
                  !active_player::interceptionTime(block,departed,.30,adult),
                  "a near miss, old position or departing ball cannot claim an immediate block");
        }
        check(std::abs(onField.x-7.)<.01 && std::abs(onField.y-3.25)<.01,
              "the rolling election target stops at the first boundary, on the flight path");
        Agent near;
        near.ball={{.55,0.},{-1.2,0.},.05,true,false};
        const auto initial=active_player::fieldIntercept(near,.30,adult);
        near.ball.position.x=.82;
        const auto tracking=active_player::fieldIntercept(near,.30,adult);
        near.ball.position.x=.55;
        check(initial.crossing.valid && !initial.motionCrossing.valid && tracking.motionCrossing.valid &&
              active_player::fieldIntercept(near,.30,adult,tracking).motionCrossing.valid,
              "B-Human does not newly intercept inside 700 mm, but can finish an already started step");
    }
    using State=opening_pass::Opening::State;
    opening_pass::Opening ownOpening, opponentOpening;
    const auto referee=[](auto& opening, State state, bool own, int us=0, int them=0,
                          bool first=true, bool normal=true, bool center=true) {
        return opening.referee(state,normal,center,first,own,us,them,false);
    };
    check(referee(ownOpening,State::ready,true) && ownOpening.preparing(true) &&
          !referee(opponentOpening,State::ready,false), "first kickoff prepares only for the kicking team");
    referee(ownOpening,State::play,true);
    referee(opponentOpening,State::play,false);
    referee(ownOpening,State::play,false); // Ball Free.
    const auto firstToken=ownOpening.token();
    check(ownOpening.playing() && !opponentOpening.playing() && firstToken==120,
          "the match opener keeps the existing pass at Ball Free");
    check(!referee(ownOpening,State::ready,true) && !referee(opponentOpening,State::ready,true),
          "a repeated scoreless kickoff does not reset the opener");
    referee(ownOpening,State::play,false,0,1); // Score and READY need not arrive together.
    check(referee(ownOpening,State::ready,true,0,1) && !referee(ownOpening,State::set,true,0,1) &&
          ownOpening.preparing(true) && ownOpening.token()!=firstToken &&
          opening_pass::reservedToken(ownOpening.token()),
          "conceding a goal starts a fresh pass plan once, with a different token");
    referee(ownOpening,State::play,true,0,1);
    referee(ownOpening,State::play,false,0,1);
    check(ownOpening.playing() && !referee(ownOpening,State::ready,true,0,1),
          "Ball Free preserves reception, and a same-score retake cannot rearm the pass");
    referee(ownOpening,State::play,false,0,0); // Delayed lower-score packet.
    check(!referee(ownOpening,State::ready,true,0,1) &&
          !referee(ownOpening,State::ready,false,1,1), "a replayed score or our own goal doesn't rearm the pass");
    referee(ownOpening,State::play,false,1,1);
    check(!referee(ownOpening,State::ready,true,1,1,false) &&
          referee(ownOpening,State::ready,true,1,2,false),
          "only the goal restart in the second half reuses the pass");
    opening_pass::Opening midMatch;
    check(!referee(midMatch,State::ready,true,0,2) &&
          !referee(midMatch,State::ready,true,0,3,true,false) &&
          !referee(midMatch,State::ready,true,0,3,true,true,false) &&
          referee(midMatch,State::ready,true,0,3),
          "an existing score, a shootout, or a set play cannot trigger a center kickoff pass");
    check(referee(midMatch,State::ready,true,0,4) && midMatch.token()==124 &&
          !referee(midMatch,State::set,true,0,4),
          "a fourth conceded goal starts a new kickoff after the preceding setup");
    referee(midMatch,State::play,true,0,4);
    check(midMatch.playing() && referee(midMatch,State::ready,true,0,5) &&
          midMatch.token()==125, "the following conceded goal gets its own kickoff token");
    check(opening_pass::assignSlots({2,3,4,5})==std::vector<int>{0,1,2,3} &&
          opening_pass::assignSlots({5,3,2})==std::vector<int>{2,1,0},
          "the referee roster fixes the kicker and lateral receiver regardless of local ordering");
    const team_play::Point centre{.02,-.01}, wideSlot{-.50,3.};
    check(!opening_pass::mayRelease(false,3.79,3.0) && !opening_pass::mayRelease(false,5.,2.49) &&
          !opening_pass::mayRelease(false,8.,-1.) && opening_pass::mayRelease(false,3.80,2.50) &&
          opening_pass::mayRelease(true,.35,.10),
          "a trusted ready reply releases promptly; fallback needs both the kickoff and actual broadcast windows");
    const auto measured=opening_pass::passTarget(centre,wideSlot,team_play::Point{-.43,2.73},.1);
    const auto missing=opening_pass::passTarget(centre,wideSlot,std::nullopt,1.1);
    const auto wrongSide=opening_pass::passTarget(centre,wideSlot,team_play::Point{1.8,-2.6},2.3);
    check(measured && measured->source==opening_pass::TargetSource::measured && measured->point.y>2.5 &&
          missing && missing->source==opening_pass::TargetSource::assignedSlot && missing->point.y>2.7 &&
          wrongSide && wrongSide->source==opening_pass::TargetSource::assignedSlot &&
          wrongSide->point.y==missing->point.y &&
          !opening_pass::passTarget(centre,wideSlot,std::nullopt,.4) &&
          !opening_pass::passTarget(centre,wideSlot,team_play::Point{1.8,-2.6},1.8),
          "stale or wrong-side receiver poses cannot turn the planned lateral kickoff into a diagonal kick");
    const teammate_pose::Estimate vision118{{-.74,2.75},.003,true,true,.9};
    const teammate_pose::Estimate vision119{{-.96,2.29},.006,true,true,.9};
    const auto target118=opening_pass::passTarget(centre,wideSlot,std::nullopt,.24,vision118);
    const auto target119=opening_pass::passTarget(centre,wideSlot,std::nullopt,.2,vision119);
    check(target118 && target118->source==opening_pass::TargetSource::vision &&
          target118->point.x==-.75 && target118->point.y==2.625 &&
          target119 && target119->source==opening_pass::TargetSource::vision &&
          target119->point.x==-.875 && target119->point.y==2.125,
          "a poor radio pose still permits a fresh visual fix at the receiver's feet in openings 118 and 119");
    const teammate_pose::Estimate weak{{-.96,2.29},.20,true,false,.3};
    const teammate_pose::Estimate outside{{-2.3,3.},.06,true,true,.9};
    const auto fallback=opening_pass::passTarget(centre,wideSlot,std::nullopt,.81,weak);
    check(!opening_pass::passTarget(centre,wideSlot,std::nullopt,.2,weak) &&
          !opening_pass::passTarget(centre,wideSlot,std::nullopt,.2,outside) &&
          fallback && fallback->source==opening_pass::TargetSource::assignedSlot,
          "weak vision cannot supply a missing radio pose and an off-slot track cannot redirect a kickoff");
    check(opening_pass::keepReceiverInSlot(wideSlot,std::nullopt,2.5) &&
          opening_pass::keepReceiverInSlot(wideSlot,team_play::Point{-.22,1.2},3.2) &&
          !opening_pass::keepReceiverInSlot(wideSlot,team_play::Point{1.4,-1.2},3.2) &&
          !opening_pass::keepReceiverInSlot(wideSlot,std::nullopt,4.5),
          "the wide receiver waits for a missing announcement, releases for an off-route ball or deadline");
    check(opening_pass::rollLength({},{-.5,1.6},.30)>opening_pass::rollLength({},{-.5,1.6},2.) &&
          opening_pass::rollLength({},{-.5,2.},2.)>opening_pass::rollLength({},{-.5,1.6},2.),
          "the opening pass budgets higher roll speed for longer and more contested routes");
    for (double decay : {.25, .30, .75}) {
        const double length = opening_pass::rollLength({}, {0., 2.9}, 2., decay);
        const double speed = kick_distance::nativeSpeedForLength(length);
        const double time = pass_plan::flightTime(2.9, speed, decay);
        check(std::abs(speed - std::sqrt(.35 * .35 + 2. * decay * 2.9)) < 1e-9 &&
                  std::abs(speed - decay * time - .35) < 1e-9,
              "opening request and receiver prediction use the same rolling deceleration");
    }
    const auto inside = team_play::constrainToSlot({3.,0.},0,{{-1.,0.},{1.,0.}});
    check(inside.x < 0., "position role must stay on its side of the adjacent region");
    check(team_play::laneClearance({0,0},{4,0},{{2.,.1}})<.2, "blocked pass lane must be classified");
    using bhuman_play_ball::degree;
    bhuman_play_ball::DuelPassRequest duelPass;
    check(duelPass.accept(2,1.,177.*degree,-176.*degree,.50) &&
          !duelPass.accept(2,1.1,177.*degree,0.,.50),
          "duel allows an aligned back pass across pi, but rejects a large turn in close contact");
    const auto shot = team_play::goalChance({4.,0.},7.,2.6,{{6.3,0.}});
    check(std::abs(shot.target.y)>.3,"free goal sector is preferred to shooting through the keeper");
    check(pass_plan::kickLength({0.,0.},{3.,0.},{3.,0.}) == 10. &&
          pass_plan::kickLength({0.,0.},{3.,0.},{3.,2.}) < 3.01,
          "direct interception uses B-Human rollout extension, shifted pass uses target distance");
    using K=set_play::Kind;
    check(set_play::decode(4,0,true)==K::throwIn && set_play::decode(0,8,false)==K::goalKick &&
          set_play::decode(2,8,true)==K::indirect && set_play::decode(0,7,false)==K::corner,
          "restart type is taken from the correct referee protocol");
    const set_play::Pitch pitch{7.,4.5,4.,3.,6.,2.,4.9,1.3,1.5};
    check(!set_play::cornerObservation({8.74,3.39},pitch,true) &&
            set_play::cornerObservation({6.98,4.50},pitch,true) &&
            set_play::cornerObservation({-6.98,-4.50},pitch,false),
          "a ball that crossed the goal line is not the newly placed corner ball");
    const auto cornerStance=set_play::waitingPose({6.98,4.49},-2.60,pitch);
    check(cornerStance.x>7. && cornerStance.y>4.49,
          "the corner taker may stand on the carpet behind a ball on the line");
    // The first post-change match saw the old ball before STOP and then
    // nudged the newly placed kick-in out while still walking to its stance.
    check(!set_play::placedBall(K::throwIn,{5.00,4.49},pitch,true,39.10,39.12) &&
          !set_play::placedBall(K::throwIn,{5.10,5.11},pitch,true,39.13,39.12) &&
           set_play::placedBall(K::throwIn,{5.00,4.49},pitch,true,39.15,39.12) &&
          !set_play::placedBall(K::indirect,{-.4,.9},pitch,false,39.10,39.12) &&
           set_play::placedBall(K::goalKick,{-6.02,-2.},pitch,true,39.15,39.12),
          "restart placement needs a current camera report in the region for that restart");
    for (double side:{-1.,1.}) {
        const auto accepts=[&](K kind,double x,double y,bool own=true) {
            return set_play::placedBall(kind,{x,side*y},pitch,own,40.,39.12);
        };
        check(accepts(K::throwIn,-2.46,4.76) && accepts(K::throwIn,5.10,4.82) &&
              accepts(K::throwIn,0.,3.) && accepts(K::throwIn,-7.24,5.1) &&
              !accepts(K::throwIn,0.,2.99) && !accepts(K::throwIn,7.25,4.5) &&
              !accepts(K::throwIn,0.,4.76,false),
              "the staged kick-in stays valid across the line without extending the ends of the sideline");
        check(accepts(K::goalKick,-4.92,2.26) && accepts(K::goalKick,-7.1,2.) &&
              !accepts(K::goalKick,-3.2,3.8) && !accepts(K::goalKick,-7.5,2.) &&
              !accepts(K::goalKick,-3.19,2.) && !accepts(K::goalKick,-6.,3.81) &&
              !accepts(K::goalKick,-7.51,2.) && !accepts(K::goalKick,6.,2.) &&
              !accepts(K::goalKick,7.4,2.,false),
              "goal kicks tolerate pose error near either goal-area corner, not the whole penalty area");
        check(accepts(K::corner,5.5,3.) && accepts(K::corner,7.6,5.1) &&
              !accepts(K::corner,5.49,4.5) && !accepts(K::corner,6.9,2.99) &&
              !accepts(K::corner,7.61,4.5) && !accepts(K::corner,7.,5.11) &&
              !accepts(K::corner,-7.,4.5) && !accepts(K::corner,-7.,5.,false),
              "corner placement allows offsets on both axes only at the attacking end");
    }
    check(!set_play::placedBall(K::throwIn,{-2.46,4.76},pitch,true,38.,39.12) &&
          !set_play::placedBall(K::corner,{6.98,4.8},pitch,true,40.,0.) &&
          !set_play::placedBall(K::goalKick,{-6.,NAN},pitch,true,40.,39.12) &&
          !set_play::placedBall(K::direct,{0.,4.76},pitch,true,40.,39.12) &&
          !set_play::placedBall(K::indirect,{7.26,0.},pitch,true,40.,39.12),
          "wider regions still require finite post-release observations and leave free kicks unchanged");
    const auto checkStaging=[&](team_play::Point ball,team_play::Point robot) {
        const double heading=bhuman_play_ball::bearing(ball,{pitch.x,0.});
        const double c=std::cos(heading), s=std::sin(heading);
        const auto target=set_play::waitingPose(ball,heading,pitch);
        int side=0;
        for (int step=0;step<500 && !set_play::waitingPoseReached(robot,target,ball,0.,false);++step) {
            const auto waypoint=set_play::approachWaitingPose(robot,target,ball,pitch,side);
            check(std::abs(waypoint.x)<=pitch.x+.70 && std::abs(waypoint.y)<=pitch.y+.70 &&
                  set_play::stagingSegmentClearance(robot,waypoint,ball)>=set_play::stagingClearance-1e-6,
                  "the whole path to the waiting pose avoids the placed ball, including at a clipped edge");
            const double dx=waypoint.x-robot.x, dy=waypoint.y-robot.y;
            const auto walk=pass_plan::focusWalk(c*dx+s*dy,-s*dx+c*dy,0.,pass_plan::WalkIntent::restart,
                {2.,1.5,1.8},team_play::distance(robot,ball),set_play::isStagingWaypoint(waypoint,target));
            check(std::hypot(walk.vx,walk.vy)>.01,"the walking controller must not stop at a detour waypoint");
            robot={robot.x+.075*(c*walk.vx-s*walk.vy),robot.y+.075*(s*walk.vx+c*walk.vy)};
        }
        check(set_play::waitingPoseReached(robot,target,ball,0.,false),
              "the route settles behind the ball before the wait starts");
    };
    checkStaging({5.00,4.49},{4.55,3.36});
    checkStaging({5.00,-4.49},{4.55,-3.36});
    checkStaging({7.20,4.72},{6.75,3.6});
    checkStaging({7.20,-4.72},{6.75,-3.6});
    checkStaging({-2.46,4.76},{-1.80,3.15});
    checkStaging({7.60,-5.10},{6.75,-3.6});
    checkStaging({-7.50,2.},{-5.70,1.60});
    checkStaging({6.18664,-3.6941},{3.87227,-1.10874});
    for(double side:{1.,-1.}) {
        const team_play::Point placed{.15,side*4.52},robot{.97,side*2.77};
        const auto heading=bhuman_play_ball::bearing(placed,{pitch.x,0.});
        const auto waiting=set_play::waitingPose(placed,heading,pitch);
        int detour=0;
        const auto waypoint=set_play::approachWaitingPose(robot,waiting,placed,pitch,detour);
        const auto approach=set_play::stagingHeading(robot,waypoint,waiting,placed,heading);
        const auto focus=bhuman_play_ball::bearing(robot,placed);
        check(std::abs(team_play::angle(heading-focus))>2. &&
              std::abs(team_play::angle(approach-focus))<=.70 &&
              set_play::stagingHeading(waiting,waiting,waiting,placed,heading)==heading,
              "the taker walks with the ball in view and only uses the final heading at the stance");
    }
    int escapeSide=0;
    const team_play::Point ballOnLine{5.,4.49},tooClose{5.25,4.49},waiting{5.60,4.49};
    const auto leave=set_play::approachWaitingPose(tooClose,waiting,ballOnLine,pitch,escapeSide);
    check(set_play::stagingSegmentClearance(tooClose,leave,ballOnLine)>=.25-1e-6 &&
          team_play::distance(leave,ballOnLine)>set_play::stagingClearance &&
          !set_play::waitingPoseReached({5.45,4.49},waiting,ballOnLine,0.,true) &&
          !set_play::waitingPoseReached({5.86,4.49},waiting,ballOnLine,0.,true),
          "an inside robot only moves away and loses readiness when it drifts from the stance");
    const auto along=pass_plan::focusWalk(2.,1.,0.,pass_plan::WalkIntent::restart,{2.,1.5,1.8});
    check(std::abs(along.vx-2.*along.vy)<1e-9 && along.vx<=.65 && along.vy<=.43,
          "a checked restart route's direction survives walking speed saturation");
    using D=pass_plan::Departure;
    check(pass_plan::classify({0.,0.},{3.,1.},{.08,.01},{.2,0.})==D::still &&
          pass_plan::classify({0.,0.},{3.,1.},{.45,.10},{1.,.3})==D::onRoute &&
          pass_plan::classify({0.,0.},{3.,1.},{-.3,.55},{-1.,2.})==D::offRoute,
          "pass release distinguishes settling, intended roll, and a deflection");
    const bhuman_play_ball::Field passField{7.,4.5,2.6,.6,3.,.75};
    const auto directPass=bhuman_play_ball::evaluate({0.,0.},{5.,.4},3,passField,{}, {});
    check(directPass.free && std::abs(directPass.target.y-.4)<1e-8,
          "the release configuration targets the receiver without velocity lead");
    const auto shortPass=bhuman_play_ball::passDelivery({0.,0.},{2.1,.1},{2.1,.1},passField,{},.95);
    const auto meetEarly=bhuman_play_ball::passDelivery({0.,0.},{5.4,0.},{5.4,0.},passField,{},.95);
    const auto tooFar=bhuman_play_ball::passDelivery({0.,0.},{9.,0.},{9.,0.},passField,{},.95);
    const auto blocked=bhuman_play_ball::passDelivery({0.,0.},{2.1,.1},{2.1,.1},passField,{{.8,.1}},.95);
    check(shortPass.valid() && shortPass.speed<3. && meetEarly.valid() && meetEarly.target.x<5.1 &&
          !tooFar.valid() && !blocked.valid(),"delivery shortens reachable passes and rejects unsafe or out-of-range targets");
    const auto goalOutlet=bhuman_play_ball::passDelivery({-5.8,0.},{-4.8,1.25},{-4.8,1.25},
        passField,{},.95,false,true);
    const auto backAcrossGoal=bhuman_play_ball::passDelivery({-5.8,1.5},{-6.6,0.},{-6.6,0.},
        passField,{},.95,false,true);
    check(goalOutlet.valid() && !backAcrossGoal.valid(),"goal kicks can use a short diagonal outlet but not a ball across our goal");
    const auto direct=pass_plan::kickLength({0.,0.},{5.,0.},{5.,0.});
    const auto angled=pass_plan::kickLength({0.,0.},{5.,0.},{5.,2.});
    const auto far=pass_plan::kickLength({0.,0.},{8.,0.},{8.,0.});
    check(direct==15. && angled==5. && std::abs(kick_distance::nativeSpeedForLength(direct)-3.)<1e-9 &&
          kick_distance::nativeSpeedForLength(far)==3.4,
          "B-Human direct pass rollout, fifteen-degree taper, and K1 speed cap");
    const auto shifted=pass_plan::nativePassKickLength({-4.,0.},{.4,0.},{0.,1.},{0.,0.});
    const auto unshifted=pass_plan::nativePassKickLength({-4.,0.},{.4,0.},{1.,0.},{1.,0.});
    check(std::abs(shifted-std::sqrt(17.))<1e-9 && unshifted==15. &&
          pass_plan::kickLength({-4.,0.},{0.,1.},{0.,0.})>shifted,
          "native pass length measures field distance but its taper uses the release's relative angle origin");
    check(kick_distance::nativeSpeedForLength(kick_distance::maximum)==3.4 &&
          kick_distance::nativeSpeedForLength(10.,true)==3.4 &&
          std::abs(kick_distance::nativeSpeedForLength(10.)-std::sqrt(6.))<1e-9,
          "normal goal shots saturate by range; the strong flag separately lets duel shots saturate");
    check(kick_distance::nativeDribbleLength(0.,7.,2.6,.6,false)==.75 &&
          kick_distance::nativeDribbleLength(0.,7.,2.6,.6,true)>4. &&
          kick_distance::nativeDribbleLength(7.,7.,2.6,.6,true)==.50,
          "native close dribble softens when approaching the goal");
    const auto receive=pass_plan::receivePosition({0.,0.},{3.,0.},{7.,4.5});
    check(receive.x==4. && receive.y==0., "B-Human receiver moves at least four metres along the pass ray");
    check(pass_plan::receivePosition({0.,0.},{2.,.2},{7.,4.5},false).x==2.,
        "a calibrated short delivery can be received at its actual target");
    const auto shotWithSpace=bhuman_play_ball::shot({3.,0.},passField,{},true);
    const auto nearOpponent=bhuman_play_ball::shot({3.,0.},passField,{{5.,.44}},true);
    check(shotWithSpace.strong && nearOpponent.rating>0.,
          "goal selection evaluates open sectors around nearby obstacles");
    for (double wing : {-1.,1.}) {
        // The ordinary field edge is ~36 cm short of the scoring target
        // on this diagonal, even though the ray passes between the posts.
        const team_play::Point ball{5.40,wing*4.49};
        const auto goal=bhuman_play_ball::duelShot(ball,passField,{},{});
        const double angle=bhuman_play_ball::bearing(ball,goal.target);
        const double toLine=bhuman_play_ball::duelLane(ball,angle,passField,{});
        const auto line=bhuman_play_ball::polar(ball,toLine,angle);
        check(goal.rating>0. && goal.strong && std::abs(line.x-passField.x)<1e-8 &&
              std::abs(line.y)<passField.goalWidth*.5-passField.postRadius-.095 &&
              team_play::distance(ball,goal.target)>toLine+.22,
              "a clear angled duel shot crosses the goal mouth; ordinary kicks still stop at the line");
        const auto blocker=bhuman_play_ball::polar(ball,.65,angle);
        check(bhuman_play_ball::duelShot(ball,passField,{{blocker,.5}},{}).rating<0. &&
              bhuman_play_ball::duelShot({ball.x,wing*(passField.y+.3)},passField,{},{}).rating<0.,
              "a defender or a ball outside the field still rules out the wing shot");
    }
    const auto ownGoalKick=set_play::layout(K::goalKick,true,{-6.,1.},pitch);
    const auto otherGoalKick=set_play::layout(K::goalKick,false,{6.,1.},pitch);
    check(ownGoalKick.slots[0].home.y==-3.8 && otherGoalKick.slots[0].home.x==0. &&
          std::abs(team_play::distance({6.,1.},set_play::wallTarget(K::goalKick,{6.,1.},pitch))-3.2)<1e-9,
          "the goal-kick wall is separate from the field positions");
    const auto corner=set_play::layout(K::corner,false,{-7.,4.5},pitch);
    const auto flipped=formation::assign({{2,{-6.,-3.}}},corner.slots,true);
    check(flipped.slots[1].home.y==-corner.slots[1].home.y &&
          flipped.indices[0]==0,"corner defence mirrors the whole position subset");
    const team_play::Point restartBall{4.20,4.50};
    const auto initialWall=set_play::wallTarget(K::throwIn,restartBall,pitch);
    const std::vector<set_play::WallCandidate> wallPlayers{
        {2,initialWall,.45,true},{3,{2.8,3.7},.45,true},{4,{2.8,3.7},.45,true},
        {5,{2.8,3.7},.45,false}};
    check(set_play::wallProposal(wallPlayers,2,restartBall,pitch)==2 &&
          set_play::agreedWall(wallPlayers,0,{2,2},5)==0 &&
          set_play::agreedWall(wallPlayers,2,{2,3,4,5},5)==2 &&
          set_play::agreedWall(wallPlayers,2,{3,3,3,2,4},5)==3,
          "a split restart report cannot send several defenders to the same wall point");
    set_play::FreeKickWall wall;
    const auto firstWall=wall.update(K::throwIn,restartBall,pitch);
    check(team_play::distance(firstWall,wall.update(K::throwIn,{4.29,4.43},pitch))<1e-9 &&
          team_play::distance(firstWall,wall.update(K::throwIn,{3.4,4.50},pitch))>.50,
          "B-Human wall keeps the same target through small changes in perception");
    const set_play::DefenseArea kickInArea(K::throwIn,{1.4,4.50},pitch);
    const auto kickInExit=kickInArea.route({1.4,3.3},{1.4,3.4});
    check(!kickInArea.legal({1.4,3.1}) && kickInArea.legal(kickInExit) &&
          kickInArea.segment({1.4,3.3},kickInExit),
          "a defender inside the adult kick-in circle exits without taking a step toward the ball");
    const set_play::DefenseArea goalKickArea(K::goalKick,{6.,2.},pitch);
    const team_play::Point beforeBox{5.,3.65}, afterBox{5.,-3.65};
    auto goingAround=goalKickArea.route(beforeBox,afterBox);
    check(!goalKickArea.segment(beforeBox,afterBox) &&
          goalKickArea.legal(goingAround) && goalKickArea.segment(beforeBox,goingAround) &&
          team_play::distance(beforeBox,goingAround)>.1,
          "a legal goal-kick destination cannot cut through the opponent penalty area");
    for (int step=0;step<12 && team_play::distance(goingAround,afterBox)>.01;++step)
        goingAround=goalKickArea.route(goingAround,afterBox);
    check(team_play::distance(goingAround,afterBox)<.01 &&
          !set_play::DefenseArea(K::direct,{5.1,1.2},pitch).legal({5.8,-1.2}) &&
           set_play::DefenseArea(K::direct,{2.1,1.2},pitch).legal({5.8,-1.2}),
          "defending paths can finish the detour; inside-area free kicks exclude the penalty area too");
    const auto kickIn=set_play::layout(K::throwIn,true,{-3.,4.5},pitch);
    const auto attacking=set_play::layout(K::throwIn,true,{3.,4.5},pitch);
    const auto ownCorner=set_play::layout(K::corner,true,{6.98,4.5},pitch);
    check(kickIn.slots[3].home.y==4.3 && attacking.slots[3].home.y==0. &&
          ownCorner.intended<0 && ownCorner.slots[1].home.x==pitch.penX &&
          ownCorner.slots[1].home.y==pitch.penY,
          "kick-ins change the forward's lane at halfway; the corner forward stays at the box");
    using Shape=set_play::Shape;
    check(set_play::keeperCanCompete(K::goalKick,Shape::goal,true) &&
          !set_play::keeperCanCompete(K::goalKick,Shape::backLine,true) &&
          !set_play::keeperCanCompete(K::direct,Shape::goal,true) &&
          set_play::keeperCanCompete(K::direct,Shape::goal,false),
          "keeper competes for goal kicks or as the only available taker");
    check(set_play::ownShape({-.1,4.5},pitch)==Shape::backLine &&
          set_play::ownShape({.5,4.5},pitch,Shape::backLine)==Shape::backLine &&
          set_play::ownShape({1.1,4.5},pitch,Shape::backLine)==Shape::frontLine &&
          set_play::ownShape({6.5,4.5},pitch)==Shape::corner &&
          set_play::ownShape({5.2,4.5},pitch,Shape::corner)==Shape::corner &&
          set_play::ownShape({-3.1,3.8},pitch,Shape::goal)==Shape::goal &&
          set_play::ownShape({0.,0.},pitch)==Shape::regular,
          "s5v5 uses wider invariants to avoid chattering at template boundaries");
    check(set_play::layout(K::indirect,true,{6.7,4.3},pitch).slots[1].home.x==pitch.penX &&
          !set_play::directAllowed(K::indirect),
          "the ball can select a corner shape without granting permission to shoot");
    const team_play::Point blockedStart{-1.4,1.5}, blockedBall{}, blockedTarget{-.60,0.}, blocker{-1.,.75};
    int detourSide=0;
    const auto stagingRoute=set_play::approachWaitingPose(blockedStart,blockedTarget,blockedBall,pitch,detourSide,
        {blocker});
    check(set_play::isStagingWaypoint(stagingRoute,blockedTarget) &&
          set_play::stagingSegmentClearance(blockedStart,stagingRoute,blockedBall)>=set_play::stagingClearance &&
          set_play::stagingSegmentClearance(blockedStart,stagingRoute,blocker)>.55,
          "the restart taker routes around a visible blocker without walking over the ball");
    check(kickIn.intended>=0 && kickIn.slots[kickIn.intended].role==formation::Role::midfielder &&
          kickIn.slots[kickIn.intended].priority==0 && set_play::directAllowed(K::corner) &&
          !set_play::directAllowed(K::throwIn) && !set_play::directAllowed(K::indirect),
          "B-Human kick-in has a first-priority midfielder and only legal restarts may shoot");
    const auto legal=set_play::legalSupport({6.95,4.48},{7.,4.5},pitch,1.2);
    check(team_play::distance(legal,{7.,4.5})>=1.2 && legal.y<4.5 && legal.x<7.,
          "legal repositioning stays in the pitch and outside the exclusion radius");
    const auto waypoint=set_play::keepClearOnRoute({-2.,0.},{2.,0.},{0.,0.},pitch,1.2);
    check(std::abs(waypoint.y)>.4 && waypoint.x<0.,"defender goes around the exclusion zone");
    team_play::Intent receipt{}; receipt.capability=team_play::protocol; receipt.readyToken=static_cast<uint8_t>(0x80|91);
    check(team_play::possession(receipt) && team_play::acknowledged(receipt)==91,
          "possession response preserves the offer token");
    receipt.readyToken=0x80;
    check(team_play::restartYield(receipt) && !team_play::possession(receipt),
          "a restart taker who is yielding does not look like a receiver with possession");
    receipt.readyToken=team_play::observingBallToken;
    check(team_play::observingBall(receipt) && !team_play::acknowledged(receipt) && !team_play::possession(receipt),
          "observing the ball is not an acknowledgement of a pass");
    const auto incoming = team_play::intercept({2.4,1.5},3.14,{2.4,1.5},{.55,1.},{1.2,.1},.30,{7.,4.5});
    check(incoming.x > 1.8 && incoming.y < 1.2, "receiver cuts across the approaching path beyond the old horizon");
    const auto away = team_play::intercept({2.4,1.5},3.14,{2.4,1.5},{1.,1.},{-1.2,0.},.30,{7.,4.5});
    check(away.x == 2.4 && away.y == 1.5, "receiver must not chase an unrelated ball");
    check(!team_play::controlledPass(.32,.98,.18) && !team_play::controlledPass(.30,1.6,-.2) &&
          team_play::controlledPass(.52,.24,0.), "only a controlled ball earns the handoff");
    team_play::PassControl capture;
    check(!capture.observe({1.,1.},1.0,true) && !capture.observe({1.12,1.},1.16,true),
          "a rolling deflection is not control even when the velocity estimator reports zero");
    check(!capture.observe({1.13,1.},1.22,true) && capture.observe({1.14,1.},1.32,true),
          "an observed settled ball hands the active role to the receiver");
    const std::vector<visual_avoidance::Obstacle> obstacles{{{.55,.05},.19,.18,false},{{.17,.39},.20,.20,true}};
    const auto route = visual_avoidance::steer(obstacles,0.,.5,0);
    check(route.side < 0 && route.scale > .1, "walk around the clear side rather than stopping");
    const std::vector<visual_avoidance::Obstacle> ahead{{{1.85,0.},.19,.18,false}};
    check(visual_avoidance::steer(ahead,0.,.5,0).scale==1. &&
          visual_avoidance::steer(ahead,0.,2.,0).scale<1. &&
          visual_avoidance::ballApproachSide(ahead,{3.5,0.},true)!=0,
          "fast position and ball pursuit react before entering the slow walking corridor");
    check(visual_avoidance::nearbyArms(obstacles) == 1, "only the arm next to the fallen robot retracts");
}
