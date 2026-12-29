#include "utils/formation.h"
#include "utils/pass_plan.h"
#include "utils/bhuman_play_ball.h"
#include "utils/play_ball/contact_step.h"
#include "utils/team_radio.h"
#include "utils/team_radio_budget.h"
#include "utils/keeper_position.h"
#include "utils/set_play.h"
#include "utils/set_play_model.h"
#include "utils/restart_touch.h"
#include "utils/teammate_pose_estimator.h"

#include <cstdlib>
#include <iostream>
#include <numeric>

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

void testRestartPlacementRecovery() {
    using namespace set_play;
    const Pitch pitch{7., 4.5, 4., 3., 6., 2., 4.9, 1.3, 1.5};
    // P2 and P3 at 22:49:44: two legal estimates on the same touchline.
    const Point old{-2.88,-3.02}, corrected{-4.53,-4.46};
    for (const auto kind : {Kind::throwIn, Kind::direct, Kind::indirect}) {
        require(placedBall(kind,old,pitch,true,10.1,10.) && placedBall(kind,corrected,pitch,true,10.2,10.),
                "a restart region alone cannot disambiguate a wrong ball");
        PlacementWatch watch;
        require(!watch.expired(11.,old,10.9,true,false,false) &&
                 watch.expired(12.6,old,12.5,true,false,false) &&
                !watch.allowReport(kind,{-2.91,-3.1},12.7) && watch.allowReport(kind,corrected,12.7) &&
                 watch.allowReport(kind,old,15.7),
                "reject the empty spot temporarily, not a whole touchline or half-field");
    }
    PlacementWatch corner;
    const auto a=fixedPlacementSearch(Kind::corner,pitch,2,.2);
    const auto b=fixedPlacementSearch(Kind::corner,pitch,2,2.8);
    require(a.look.x==pitch.x && a.look.y==-pitch.y && b.look.y==pitch.y && distance(a.home,b.home)==0.,
            "even a lone field player must check both attacking corners from a stable position");
    require(!corner.expired(10.,{7.,4.5},10.,true,false,false) &&
             corner.expired(11.6,{7.,4.5},11.6,true,false,false) &&
            !corner.allowReport(Kind::corner,{6.,4.4},12.) &&
             corner.allowReport(Kind::corner,{7.,-4.5},12.),
            "location error must not revive an empty corner or block the other corner");
}

void testTakerAgreement() {
    using namespace set_play;
    const Pitch pitch{7., 4.5, 4., 3., 6., 2., 4.9, 1.3, 1.5};
    for (const double side : {-1., 1.}) {
        const Point p2{-2.51, side * 4.59}, p3{.08, side * 4.30};
        require(sameTakerPlacement(Kind::throwIn, p2, p3, pitch) &&
                    sameTakerPlacement(Kind::throwIn, p3, p2, pitch) && team_play::distance(p2, p3) > 1.25,
                "a same-line localization disagreement can still identify one kick-in taker");
        require(sameTakerPlacement(Kind::corner, {5.6, side * 3.2}, {7., side * 4.6}, pitch) &&
                    sameTakerPlacement(Kind::goalKick, {-6., side * 2.}, {-4., side * 2.}, pitch),
                "the same corner or side of the goal area can match across poses");
        require(!sameTakerPlacement(Kind::throwIn, p2, {1., side * 4.5}, pitch) &&
                    !sameTakerPlacement(Kind::throwIn, p2, {0., side * 2.9}, pitch) &&
                    !sameTakerPlacement(Kind::goalKick, {-6., side}, {-6., -side}, pitch) &&
                    !sameTakerPlacement(Kind::indirect, p2, p3, pitch),
                "do not widen the vote for distant, out-of-region, opposite-side or free-kick origins");
    }
    for (const auto kind : {Kind::throwIn, Kind::goalKick, Kind::corner, Kind::direct, Kind::indirect}) {
        const auto context = restartContext(kind, true);
        require(firstTakerVote(context, 2, 0) && !firstTakerVote(context, 2, 3) &&
                    !firstTakerVote(context, 0, 0) && !firstTakerVote(restartContext(kind, false), 2, 0),
                "only the first nonzero vote on our placed restart gets priority");
    }
    require(!firstTakerVote(restartContext(Kind::penalty, true), 2, 0), "penalties have a separate taker");

    TakerAgreement agreement;
    agreement.ownerChanged(10.);
    require(agreement.holdProposal(10.27) && !agreement.holdProposal(10.41),
            "short-lived cost changes cannot flip the initial nomination");
    agreement.observePeer(3);
    agreement.observePeer(3);
    require(!agreement.timeout(11., -1., true, false) && !agreement.timeout(19., -1., true, false),
            "elapsed time alone cannot nominate a taker");
    require(!agreement.timeout(20., 19.9, false, false) && !agreement.timeout(21.19, -1., true, false) &&
                !agreement.timeout(21.21, -1., false, false) && agreement.timeout(21.22, -1., true, false),
            "a lost acknowledgement is tolerated only with a nomination, a sent claim and stable ownership");
    agreement.ownerChanged(22.);
    require(!agreement.timeout(23.5, -1., true, false), "changing takers cancels the old waiting period");
    require(!agreement.timeout(24., 23.9, true, false) && !agreement.timeout(25., -1., true, true) &&
                !agreement.timeout(27., -1., true, false),
            "a contradictory report cancels the nomination even after the report expires");
    require(!agreement.timeout(28., 27.9, true, false) && agreement.timeout(29.21, 29., true, false),
            "a fresh nomination can start a new stable period");
    agreement.observePeer(4);
    agreement.observePeer(3);
    require(!agreement.timeout(31., 30.9, true, false) && !agreement.timeout(33., 32.9, true, false),
            "losing contact with a third robot cannot enable the two-player exception");

    TakerAgreement left, right;
    left.observePeer(3);
    right.observePeer(2);
    left.votedForOther(10, 40.);
    right.votedForOther(12, 40.04);
    for (double now : {40.10, 41.5, 42.}) {
        require(!left.timeout(now, 40.04, true, false) && !right.timeout(now, 40., true, false),
                "crossed votes alone cannot authorize either robot");
    }
    right.votedForOther(12, 42.2);
    require(!right.timeout(42.2, 42.1, false, false), "a newer vote still needs time to settle");
    right.votedForOther(12, 42.3);
    require(right.timeout(43.41, -1., true, false) &&
                !left.timeout(43.41, -1., true, false),
            "reading the same broadcast again cannot invalidate a newer uncontested nomination");
    right.votedForOther(13, 43.5);
    require(!right.timeout(45., 42.1, true, false), "a new outgoing vote invalidates the earlier nomination");
}

void testRestartSecondTouch() {
    using team_play::Point;
    const set_play::Pitch pitch{7.,4.5,4.,3.,6.,2.,4.9,1.3,1.5};
    for (double sign:{-1.,1.}) {
        // P2 at 14:55:51: the voted formation point was itself in the duel.
        Point self{6.716,sign*1.584};
        const Point ball{6.288,sign*1.345}, formation{6.49,sign*2.38};
        for (int i=0;i<40;++i) {
            const auto target=restart_touch::takerSupport(self,formation,ball,pitch);
            const Point step{target.x-self.x,target.y-self.y};
            const double length=std::hypot(step.x,step.y), range=team_play::distance(self,ball);
            require(std::abs(target.x)<=pitch.x && std::abs(target.y)<=pitch.y &&
                    (range>=1.5 || (length>.1 && team_play::dot(step,{self.x-ball.x,self.y-ball.y})>=0.)),
                "a corner taker must walk out of the contest without crossing the ball or leaving the pitch");
            const double fraction=.08/std::max(.08,length);
            self={self.x+fraction*step.x,self.y+fraction*step.y};
            require(team_play::distance(self,ball)>=std::min(range,1.5),
                "a changing support route cannot pull the taker back into the duel");
        }
        require(team_play::distance(self,ball)>=1.5,"guarded taker failed to make space for the next player");
        const Point line{0.,sign*4.5}, placed{0.,sign*4.1};
        const auto lateral=restart_touch::takerSupport(line,{2.,0.},placed,pitch);
        require(lateral.y==line.y && std::abs(lateral.x)>1.5,
            "when an infield retreat would cross the ball, escape along the touchline first");
        // The staging pose can be outside both lines. The first safe
        // waypoint may be a short tangent rather than the final exit.
        const Point corner{6.948,sign*4.315};
        self={7.170,sign*4.758};
        for (int i=0;i<48;++i) {
            const auto p=restart_touch::takerSupport(self,{5.,sign*3.},corner,pitch);
            const double range=team_play::distance(self,corner), length=team_play::distance(self,p);
            if (range>=1.6) break;
            const Point relative{corner.x-self.x,corner.y-self.y};
            require(length>.15 && std::abs(p.x)<=pitch.x+.70 && std::abs(p.y)<=pitch.y+.70 &&
                    restart_touch::safeSupport({.35*(p.x-self.x)/length,.35*(p.y-self.y)/length},
                        relative,relative,restart_touch::contestClearance),
                "a restricted taker must have a non-closing step out of the corner pocket");
            self={self.x+.08*(p.x-self.x)/length,self.y+.08*(p.y-self.y)/length};
        }
        require(team_play::distance(self,corner)>=1.6,"taker remained trapped outside the corner");
    }
    const auto around=restart_touch::takerSupport({-2.,0.},{2.,0.},{},pitch);
    require(std::abs(around.y)>.5 && team_play::distance(around,{})>=1.5,
        "a distant support run still detours around the contest");
    require(restart_touch::safeSupport({.5,0.},{1.2,0.},{1.2,0.}) &&
            !restart_touch::safeSupport({.5,0.},{1.2,0.},{1.2,0.},restart_touch::contestClearance) &&
            restart_touch::safeSupport({-.3,0.},{1.2,0.},{1.2,0.},restart_touch::contestClearance),
        "after steering only the restricted taker needs the extra stand-off");
    require(restart_touch::safeSupport({.8,0.},{2.,0.},{1.8,.1}) &&
            restart_touch::safeSupport({.6,.1},{.8,0.},{1.4,.1}),
        "an upfield support run can start while the outgoing pass is still rolling");
    require(restart_touch::safeSupport({-.25,.1},{.35,0.},{.35,0.}) &&
            restart_touch::safeSupport({0.,.3},{.35,0.},{.9,0.}) &&
            !restart_touch::safeSupport({.1,0.},{.35,0.},{.9,0.}) &&
            !restart_touch::safeSupport({0.,.3},{.35,0.},{.12,0.}),
        "inside the clearance margin only a non-closing retreat or sidestep is safe");
    require(!restart_touch::safeSupport({.8,0.},{.8,0.},{.8,0.}) &&
            !restart_touch::safeSupport({-.2,0.},{2.,0.},{-2.,0.}) &&
            !restart_touch::safeSupport({.2,0.},{0.,0.},{.3,0.}) &&
            !restart_touch::safeSupport({0.,0.},{NAN,0.},{2.,0.}) &&
            !restart_touch::safeSupport({NAN,0.},{2.,0.},{2.,0.}) &&
            !restart_touch::safeSupport({.1,0.},{2.,0.},{INFINITY,0.}),
        "final steering must reject a closing step, a crossing ball and invalid observations");
    restart_touch::Guard guard;
    const Point taker{3.17,-4.49}, received{5.56,-3.53};
    guard.begin();
    for (int i=0;i<=60;++i) {
        const double dt=.05*i, speed=std::max(0.,2.-dt);
        const double t=std::min(2.,dt);
        require(!guard.observe({600.+dt,{3.5+2.*t-.5*t*t,-4.20},{speed,0.}},taker,.3),
                "smooth motion and a nearby robot never prove a second touch");
    }
    require(!guard.observe({610.,received,{}},taker,.1) && guard.waiting,
        "a still ball, missed frames and elapsed time cannot let the taker play");
    require(!guard.observe({610.05,{5.53,-3.52},{-2.,.5}},taker,.2) &&
            !guard.observe({610.05,{5.30,-3.50},{-2.,.5}},taker,.2) &&
            guard.observe({610.10,{5.42,-3.49},{-2.,.5}},taker,.2) && !guard.waiting,
        "a second player's impulse needs actual new samples and follow-through");
    for (const bool robotThere:{false,true}) {
        guard.begin();
        const auto observer=robotThere ? received : taker;
        const auto proximity=robotThere ? .15 : 1.6;
        guard.observe({1.,received,{}},observer,proximity);
        guard.observe({1.05,{5.53,-3.52},{-2.,.5}},observer,proximity);
        require(!guard.observe({1.10,{5.42,-3.49},{-2.,.5}},observer,proximity) && guard.waiting,
            "unexplained acceleration and movement at the taker's feet are not another player's touch");
        guard.forgetVision();
        require(guard.waiting,"perception resets discard the witness, not the playing restriction");
        guard={};
        require(!guard.waiting,"a new referee phase resets the taker's restriction");
    }
    active_player::Agent first,teammate;
    first.id=4; first.position=received; first.lastKicker=true;
    first.ball={received,{},.05,true,false};
    teammate.id=5; teammate.position={-3.,2.}; teammate.ball=first.ball;
    const active_player::Field f{7.,4.5,3.,3.,2.,2.};
    for (int self:{4,5})
        require(active_player::elect({first,teammate},self,first.ball,f,.3,false).player==5,
            "both local and reported restart takers yield even when closest to the ball");
    require(active_player::elect({first},4,first.ball,f,.3,false).player==0,
        "losing radio packets cannot turn a prohibited second touch into a legal bid");
}

void testTeammatePoseEstimator() {
    using namespace teammate_pose;
    const auto visual=[](int key,team_play::Point position,VisualClass classification) {
        return VisualObservation{key,position,.1,static_cast<double>(key+1),.1,
            classification,0,2,true,false};
    };
    Filter filter;
    require(filter.updateCommunication(7,{0.,0.},.25),
        "the first fresh radio pose initializes the estimate");
    require(!filter.updateCommunication(7,{.4,0.},.25) &&
            std::abs(filter.estimate().position.x-.4)<1e-9,
        "a repeated radio sample advances the estimate with its bounded prediction");
    auto observed=visual(0,{.2,0.},VisualClass::fieldPlayer);
    observed.variance=.25;
    require(filter.updateVision(observed) &&
            std::abs(filter.estimate().position.x-.3)<1e-9 &&
            std::abs(filter.estimate().variance-.125)<1e-9,
        "radio and visual positions are fused according to their variances");
    const auto beforeMismatch=filter.estimate().position;
    require(!filter.updateVision(visual(1,{1.7371,0.},VisualClass::fieldPlayer)) &&
            std::abs(filter.estimate().position.x-beforeMismatch.x)<1e-9,
        "visual observations at the radio mismatch threshold are rejected");
    require(filter.updateCommunication(8,{1.01,0.},.16) &&
            std::abs(filter.estimate().position.x-1.01)<1e-9,
        "a radio pose at least 0.702 m from the estimate resets it");
    observed.stamp=.5;
    observed.position={1.02,0.};
    require(filter.updateVision(observed),
        "a radio reset accepts observations after the simulated clock moves backward");
    filter.reset();
    require(!filter.estimate().valid && filter.updateCommunication(8,{-1.,2.},.16),
        "resetting a stale teammate filter allows a fresh radio sequence to initialize it");
    filter.reset();
    require(filter.updateCommunication((uint64_t{4} << 32) | 7,{0.,0.},.16) &&
            filter.updateCommunication((uint64_t{5} << 32) | 7,{.8,0.},.16) &&
            std::abs(filter.estimate().position.x-.8)<1e-9,
        "the same sequence number from a new radio session is a new pose measurement");

    const std::vector<Teammate> teammates{
        {2,{0.,0.},.1,.1,true,false,false,{}},
        {3,{4.,0.},.1,.1,true,false,false,{}},
        {1,{0.,3.},.1,.1,true,true,false,{}}};
    const auto matches=associate(teammates,{
        visual(10,{.1,0.},VisualClass::fieldPlayer),
        visual(11,{4.1,0.},VisualClass::fieldPlayer),
        visual(12,{0.,3.1},VisualClass::goalkeeper)});
    require(matches.size()==3,
        "visual team and goalkeeper classes associate with distinct radio teammates");
    const auto ambiguous=associate({
        {2,{0.,0.},.1,.1,true,false,false,{}},
        {3,{1.1,0.},.1,.1,true,false,false,{}}},
        {visual(13,{.5,0.},VisualClass::fieldPlayer)});
    require(ambiguous.empty(),
        "a visual candidate without a clear teammate association is rejected");
    const auto multipleCandidates=associate({teammates.front()},
        {visual(19,{.05,0.},VisualClass::fieldPlayer),
         visual(20,{.45,0.},VisualClass::fieldPlayer)});
    require(multipleCandidates.empty(),
        "multiple visual candidates near one teammate are rejected even when one is closer");
    const auto repeated=associate({teammates.front()},
        {visual(14,{0.,0.},VisualClass::fieldPlayer),
         visual(15,{.1,0.},VisualClass::fieldPlayer)});
    require(repeated.empty(),
        "multiple visual tracks competing for one radio teammate are rejected");
    require(associate({teammates.front()},
            {visual(16,{0.,0.},VisualClass::goalkeeper)}).empty() &&
            associate({teammates.front()},
            {VisualObservation{17,{0.,0.},.1,18.,.1,VisualClass::fieldPlayer,0,2,false,false}}).empty() &&
            associate({teammates.front()},
            {visual(18,{0.,0.},VisualClass::any)}).empty(),
        "role mismatches, unclassified shirts and observations without own-team evidence are rejected");

    const Teammate opener{3,{.8,3.2},1.44,.12,true,false,true,{-.5,3.}};
    auto stable=visual(21,{-.96,2.29},VisualClass::fieldPlayer);
    require(associate({opener},{stable}).empty(),
        "a short track alone cannot override a large radio disagreement");
    stable.sightings=3;
    const auto distant=associate({opener},{stable});
    require(distant.size()==1 && distant[0].teammateId==3 && distant[0].anchored &&
            distant[0].separation>visualRadioMismatch,
        "a stable, unique opening receiver near its slot survives a large radio disagreement");
    filter.reset();
    filter.updateCommunication(3,opener.communicationPosition,opener.communicationVariance);
    require(filter.updateVision(stable,distant[0].anchored) && filter.estimate().reliableVision &&
            filter.estimate().visionWeight>.9 && team_play::distance(filter.estimate().position,stable.position)<.1,
        "confirmed local vision dominates a poor, distant radio pose");
    const auto original=filter.estimate();
    for (int key=3; key<=5; ++key) {
        filter.updateCommunication(key,opener.communicationPosition,opener.communicationVariance);
        require(filter.updateVision(stable,distant[0].anchored) &&
                team_play::distance(original.position,filter.estimate().position)<1.e-9 &&
                std::abs(original.variance-filter.estimate().variance)<1.e-9,
            "reprojection and radio resets cannot dilute or duplicate a current visual track");
    }
    filter.updateCommunication(5,opener.communicationPosition,opener.communicationVariance);
    require(!filter.estimate().reliableVision && filter.estimate().visionWeight==0. &&
            team_play::distance(filter.estimate().position,opener.communicationPosition)<1.e-9,
        "losing the association immediately restores the radio-only estimate");
    auto ordinary=opener;
    ordinary.openingReceiver=false;
    require(associate({ordinary},{stable}).empty(),
        "a large discrepancy without either a designated slot or track continuity cannot assign an identity");
    stable.previousTeammate=3;
    require(associate({ordinary},{stable}).size()==1,
        "a previously identified continuous track stays usable for an ordinary or restart pass");
    auto second=visual(22,{-3.,2.},VisualClass::fieldPlayer);
    second.sightings=1;
    const auto betterMatch=associate({opener,{2,{-.86,2.25},.1,.1,true,false,false,{}}},{stable});
    require(associate({opener},{stable,second}).empty() &&
            betterMatch.size()==1 && betterMatch.front().teammateId==2,
        "a second same-side player or a better competing radio identity prevents an opening override");
    stable.age=.36;
    require(associate({opener},{stable}).empty() && !filter.updateVision(stable,true),
        "aging vision cannot override the radio mismatch threshold");
    stable.age=.1;
    stable.variance=.4;
    require(associate({opener},{stable}).empty(),
        "uncertain field projection cannot override a distant radio pose");
    stable.variance=.1;
    stable.position={-.5,-3.};
    require(associate({opener},{stable}).empty(),
        "the wrong side of the kickoff cannot be selected even with an earlier identity");
    stable.position={-.5,2.7};
    filter.reset();
    for (int key=1; key<=25; ++key) filter.updateCommunication(key,{-.2,3.},.09);
    require(filter.updateVision(stable) && filter.estimate().visionWeight>=2./3. &&
            filter.estimate().visionWeight<1.,
        "many packets from the same radio pose cannot overwhelm fresh, certain local vision");
}

void testContactStep() {
    using bhuman_play_ball::ContactStep;
    require(ContactStep::playable(.08,.67,1.,-.15,true) &&
        !ContactStep::playable(.08,.67,1.,.75,true),
        "an available slow rolling ball can be played quickly, a departing ball cannot");
    require(!ContactStep::playable(.31,.22,.05,0.,false),
        "do not retain a kick using an old image even at the feet");
    require(!ContactStep::canPrepare(.66) && ContactStep::canPrepare(.39),
        "keep pass search alive during the approach but stabilize contact at the feet immediately");
    require(ContactStep::keepShotBeforePass(.31,1.0,true,true) &&
        !ContactStep::keepShotBeforePass(.31,1.0,true,false) &&
        !ContactStep::keepShotBeforePass(.31,.25,true,true) &&
        !ContactStep::keepShotBeforePass(.65,1.0,true,true),
        "only defer a late major redirect while the already executing shot still has a clear lane");
    ContactStep kick;
    require(kick.start(10.,500,{2.,1.},.7) && kick.retained(10.07,{2.04,1.},true,true) &&
        !kick.acknowledge(10.08,499) && kick.acknowledge(10.13,501),
        "stabilize the request before the matching motion adoption, never adopt an older plan");
    require(kick.retained(10.35,{2.13,1.},true,true) && !kick.retained(10.45,{2.13,1.},true,true) &&
        !kick.retained(10.20,{2.31,1.},true,true) && !kick.retained(10.20,{2.01,1.},true,false),
        "one bounded contact step ends on displacement, blockage or time even with fresh vision");
    kick.close();
    require(!kick.start(10.50,600,{2.,1.},.7,true),"one adopted window per contact prevents repeated rearming");
    kick={};
    require(kick.start(11.,600,{2.,1.},.7) && !kick.retained(11.15,{2.,1.},true,true) &&
        !kick.acknowledge(11.15,601),"release a request that motion did not adopt on time");
    kick.close();
    require(!kick.start(11.16,610,{2.,1.},.7) && kick.start(11.23,630,{2.,1.},.7,true),
        "retry once after late model adoption, without pinning requests during interception or detour");
    kick.close();
    require(!kick.start(11.40,650,{2.,1.},.7,true),"a second late adoption cannot keep delaying a new decision");
    kick={};
    require(kick.finishAdoptedShot(12.,700,{2.,1.},.7) && kick.retained(12.12,{2.,1.},true,true) &&
        !kick.retained(12.25,{2.,1.},true,true),"late redirect deferral finishes at the next short contact window");
    kick.close();
    require(!kick.finishAdoptedShot(12.25,800,{2.,1.},.7),"no shot hold can be rearmed by repeated outlet proposals");
    // Blue 2 kept the ball through a shot -> unaddressed clearance -> shot
    // transition in the rendered half. Exercise the acknowledged retry;
    // the opposite (a genuine blocker or loss of the ball) must win at once.
    const team_play::Point first{2.55,3.82}, ball{2.62,3.89};
    kick={};
    require(kick.start(73.90,1000,first,-.71,false,true) &&
        !kick.acknowledge(74.05,1001),"expired transport window is not a kick acknowledgement");
    kick.close();
    require(kick.start(74.05,1002,first,-.71,true,true) && kick.acknowledge(74.08,1003),
        "adopt the late but matching near-foot shot before considering a fallback");
    kick.close();
    const auto hold=[&](double now,std::string_view next,double x,double range,double turn,
                        double speedDrop,int64_t request,bool clear) {
        return kick.keepShotBeforeFallback(now,next,x,range,turn,speedDrop,request,clear);
    };
    require(hold(74.65,"duel_clear",ball.x,.36,-.78,2.04,1004,true) &&
        !hold(74.65,"duel_clear",ball.x,.36,-.78,2.04,1004,false) &&
        !hold(74.65,"duel_block",ball.x,.36,-.78,2.04,1004,true) &&
        !hold(74.65,"duel_pass",ball.x,.36,-.78,2.04,1004,true) &&
        !hold(74.65,"advance",-1.,.36,-.78,2.04,1004,true) &&
        !hold(74.65,"advance",ball.x,.75,-.78,2.04,1004,true) &&
        !hold(74.65,"advance",ball.x,.36,-.2,.1,1004,true) &&
        !hold(74.65,"advance",ball.x,.36,-.78,2.04,1001,true) &&
        !hold(80.00,"advance",ball.x,.36,-.78,2.04,1004,true),
        "only an unblocked, recently adopted attacking shot defers a material anonymous downgrade");
    require(kick.finishAdoptedShot(74.65,1004,ball,-.717) &&
        kick.retained(74.85,{2.61,3.98},true,true) &&
        !kick.retained(74.70,ball,true,false) && !kick.retained(74.70,ball,false,true) &&
        !kick.retained(74.70,{3.,4.},true,true) && !kick.retained(74.90,ball,true,true),
        "a retry does not consume the last shot step; fresh obstruction, lost ball, motion or deadline end it");
    kick.close();
    require(!kick.finishAdoptedShot(74.91,1005,ball,-.717),
        "repeated fallback proposals cannot prolong the last shot step");
}

void testShotStability() {
    using namespace bhuman_play_ball;
    const Field pitch{7., 4.5, 2.6, 1., 3., 1.5};
    ShotStability config;
    require(config.valid(), "default shot stability parameters");
    require(!ShotStability{true, .51, 8., .24}.valid() &&
                !ShotStability{true, .35, 181., .24}.valid() &&
                !ShotStability{true, .35, 8., 0.}.valid(),
            "invalid contact distance, direction threshold and deadline are rejected");
    const Kick left{{7.12, .80}, 10., 1., true, "duel_shot", true};
    const Kick right{{7.12, -.76}, 10., 1., true, "duel_shot", true};
    const Point ball{3.34, .61};
    const double heading = .032;
    const double redirect = bearing(ball, right.target);

    // Blue 2: the planner changed sides within 46 ms after a missed motion ACK.
    ContactStep step;
    require(step.start(24.729, 100, {3.13, .72}, .025, false, true), "start near-ball shot");
    require(!step.acknowledge(24.903, 101), "late feedback cannot revive the normal step");
    step.close();
    step.rememberShot(102, {3.30, .68}, left, heading);
    require(!step.ballChanged(ball, .25) && step.ballChanged({3.42, .62}, .25),
            "published updates cannot move the original contact anchor");
    const auto change = [&](double time, int64_t request, double range, double proposed, bool clear) {
        return step.holdShotChange(config, time, request, ball, range, right, proposed, clear);
    };
    require(!change(25.087, 0, .25, redirect, true) && !change(25.087, 101, .25, redirect, true),
            "no active kick or feedback from before the shot cannot start a hold");
    require(!change(25.087, 102, .351, redirect, true) &&
                !change(25.087, 102, .35, heading + 8. * degree, true) &&
                !change(25.087, 102, .35, heading + 359. * degree, true),
            "do not freeze approach shots or small corrections");
    const std::vector<Obstacle> teammate{{polar(ball, 2., heading), .36, 0., 3}};
    require(!change(25.087, 102, .25, redirect, clearGoalRay(ball, heading, pitch, teammate)),
            "a teammate on the original line overrides a shot hold");
    config.enabled = false;
    require(!change(25.087, 102, .25, redirect, true), "disabled shot protection");
    config.enabled = true;
    require(change(25.087, 102, .35, redirect, clearGoalRay(ball, heading, pitch, {})),
            "a live late report permits one near-foot direction hold");
    Kick selected = right;
    step.applyShotHold(selected, config.lockShotMode);
    require(!change(25.15, 103, .25, redirect, true), "do not renew an active shot hold");
    require(selected.target.y == left.target.y && step.direction == heading &&
                step.retained(25.199, ball, true, true) && !step.retained(25.328, ball, true, true),
            "preserve both the target and the published field angle for 240 ms");
    require(!step.retained(25.2, ball, true, false) && !step.retained(25.2, ball, false, true) &&
                !step.retained(25.2, {3.61, .61}, true, true) && !step.executionValid(0, true) &&
                step.executionValid(103, true),
            "blockage, stale or departing ball, displacement and motion exit release the hold");
    step.close();
    require(!change(25.33, 104, .25, redirect, true) &&
                !step.finishAdoptedShot(25.33, 104, ball, heading) &&
                !step.start(25.33, 105, ball, heading, true, true),
            "another shot, pass or fallback cannot extend the same contact");

    // Blue 4: the ordinary step ended at 51.204. The shot stayed central but
    // the planner requested justHit 62 ms later. Exercise both transitions.
    const Point centreBall{1.03, 1.41};
    const Kick normal{{7.12, -.03}, 20., 1., true, "shoot", false};
    const Kick duel{{7.12, -.03}, 10., 1., true, "duel_shot", true};
    for (const bool reverse : {false, true}) {
        step = {};
        const Kick previous = reverse ? duel : normal;
        Kick next = reverse ? normal : duel;
        require(step.start(50.844, 200, {.93, 1.50}, -.242, false, true) &&
                    step.acknowledge(50.864, 201) && !step.retained(51.205, centreBall, true, true),
                "ordinary step expired before the mode change");
        step.close();
        step.rememberShot(202, {.93, 1.50}, previous, -.242);
        config.lockShotMode = false;
        require(!step.holdShotChange(config, 51.266, 202, centreBall, .25, next, -.232, true),
                "direction-only protection permits a pure mode change");
        config.lockShotMode = true;
        require(step.holdShotChange(config, 51.266, 202, centreBall, .25, next, -.232, true),
                "mode change triggers even with a sub-degree field angle correction");
        step.applyShotHold(next, config.lockShotMode);
        require(std::string_view(next.action) == previous.action && next.justHit == previous.justHit &&
                    next.length == previous.length && next.strong == previous.strong &&
                    step.direction == -.242 && next.target.y == previous.target.y,
                "preserve the full request across either mode transition");
    }

    step = {};
    step.rememberShot(280, ball, normal, heading);
    require(step.ballChanged({3.61, .61}, .25) && !step.ballChanged(ball, .25),
            "reject a jumped ball even before the first contact step");
    Kick lessPower = normal;
    lessPower.strong = false;
    const Point insidePost{3.34, .98}, nearPost{3.34, 1.09};
    step.rememberShot(281, insidePost, normal, heading);
    require(step.holdShotChange(config, 29., 281, insidePost, .25, lessPower, heading,
                                clearGoalRay(insidePost, heading, pitch, {})),
            "protect a change of network even when the action and heading agree");
    step.applyShotHold(lessPower, true);
    require(lessPower.strong, "restore the original strong flag");
    require(!step.retained(29.05, nearPost, true, clearGoalRay(nearPost, heading, pitch, {})),
            "a previously valid shot now missing the goal must be released");

    step = {};
    step.rememberShot(300, ball, left, heading);
    config.lockShotMode = false;
    config.redirectThresholdDeg = 25.;
    config.holdTime = .10;
    config.lockDistance = .30;
    require(!change(30., 300, .25, redirect, true) && !change(30., 300, .31, -.5, true),
            "respect the custom angle and distance thresholds");
    Kick soft = normal;
    soft.strong = false;
    require(step.holdShotChange(config, 30., 300, ball, .25, soft, -.5, true), "direction-only hold");
    step.applyShotHold(soft, config.lockShotMode);
    require(soft.target.y == left.target.y && !soft.strong && !soft.justHit && soft.length == 20. &&
                !step.retained(30.101, ball, true, true),
            "direction-only mode keeps new flags and respects the configured duration");
    Kick clearance{{4., 1.}, 2., .5, false, "clear"};
    step.applyShotHold(clearance, config.lockShotMode);
    require(!step.active() && clearance.target.x == 4., "do not rewrite a clearance as a shot");
    step = {};
    step.rememberShot(300, ball, left, heading);
    step.rememberShot(301, ball, clearance, 0.);
    require(!change(30., 302, .25, -.5, true), "an intervening non-shot clears the previous shot");
}

void testRadio() {
    team_radio::Snapshot original;
    original.session=142; original.sequence=37; original.team=29; original.player=2;
    original.alive=original.active=original.kicking=original.ballKnown=original.ballSeen=true;
    original.sourceMs=382; original.clockKind=2; original.refereePacket=253;
    original.pose={-6.7,1.42}; original.yaw=-3.14159;
    original.ball={-4.8,-1.2}; original.ballVelocity={2.33,-.93};
    original.ballAge=.074; original.ballRange=1.36; original.confidence=93.; original.timeToBall=.42;
    original.intent={team_play::protocol,team_play::status(3,1,true),4,52,2,-12,0};
    original.status.poseValid=true; original.status.mirror=true; original.status.assignedTactic=3;
    original.status.restart=13; original.status.taker=2; original.status.outlet=1;
    original.status.restartCommitted=true; original.status.passOriginValid=true; original.status.passArmed=true;
    original.status.ballDisappeared=original.status.passFinalStep=original.status.poorLocalization=true;
    original.status.passOrigin={-5.1,-1.5};

    auto packet=team_radio::encode(original);
    team_radio::Snapshot read;
    require(team_radio::decode(packet.data(),packet.size(),read),"current radio packet decodes");
    require(read.session==142 && read.sequence==37 && read.team==29 && read.player==2 &&
        read.kicking && read.ballSeen && read.ballAge==.074 && read.ballVelocity.y==-.93 &&
        read.pose.x==-6.7 && read.yaw==-3.142 && read.intent.offerTo==4 && read.intent.targetY==-12 &&
        read.status.restartCommitted && read.status.passArmed && read.status.ballDisappeared && read.status.passFinalStep &&
        read.status.poorLocalization && read.status.assignedTactic==3 && read.status.passOrigin.x==-5.1 &&
        read.sourceMs==382 && read.clockKind==2 && read.refereePacket==253,
        "radio round-trip keeps signed coordinates, observation age and coordination");
    require(!team_radio::decode(packet.data(),packet.size()-1,read),"truncated packet");
    require(!team_radio::decode(packet.data(),team_radio::v4PacketSize,read),
        "a truncated RDT5 is not a valid RDT4");
    packet[3]=4;
    require(team_radio::decode(packet.data(),team_radio::v4PacketSize,read) &&
        read.status.poorLocalization && read.status.passFinalStep && read.clockKind==2 &&
        read.refereePacket==253 && read.sourceMs==382 && read.referenceOffsetMs==team_radio::noReference,
        "legacy RDT4 keeps its GC-relative clock and does not inherit a cached offset");
    packet[3]=3;
    require(team_radio::decode(packet.data(),team_radio::previousPacketSize,read) &&
        read.clockKind==0 && !read.status.poorLocalization && !read.status.passFinalStep && read.intent.token==52,
        "RDT3 fallback clears new status fields and does not inherit a previous clock");

    auto withdrawn=original;
    withdrawn.status.restartCommitted=withdrawn.status.passArmed=false;
    withdrawn.status.restartTakerReleased=true;
    withdrawn.status.taker=withdrawn.intent.offerTo=withdrawn.intent.token=0;
    auto releasePacket=team_radio::encode(withdrawn);
    require(team_radio::decode(releasePacket.data(),releasePacket.size(),read) &&
        read.status.restartTakerReleased && !read.status.restartCommitted && read.status.taker==0 &&
        read.status.restart==original.status.restart,"taker withdrawal is carried with its restart context");
    releasePacket[3]=3;
    require(team_radio::decode(releasePacket.data(),team_radio::previousPacketSize,read) &&
        !read.status.restartTakerReleased,"RDT3 does not advertise a taker withdrawal");

    require(std::abs(team_radio::sourceAge(382,482.)-.1)<1e-9 &&
        team_radio::sourceAge(382,320.)==0. &&
        team_radio::sourceAge(382,100.)<0. &&
        team_radio::sourceAge(382,5700.)<0.,"drop old and implausibly future reports");
    original.intent.offerTo=2;
    packet=team_radio::encode(original);
    require(!team_radio::decode(packet.data(),packet.size(),read),"self pass is invalid");

    constexpr int64_t ms=1000000;
    team_radio::RefereeClock referee;
    referee.observe(253,1000*ms);
    referee.observe(253,1180*ms); // duplicate does not make the report younger
    referee.observe(255,1310*ms);
    referee.observe(254,1330*ms); // older reference is usable, but not the newest for outgoing packets
    original.refereePacket=253;
    original.sourceMs=150;
    const auto delayed=team_radio::reportTime(original,referee,1350*ms);
    require(referee.latest==255 && delayed.trusted && std::abs(delayed.age-.20)<1e-9,
        "measure 200 ms network age against the original shared referee epoch");
    referee.observe(0,1400*ms);
    require(referee.latest==0,"referee packet number wraps without confusing the newest reference");
    original.refereePacket=1;
    const auto missing=team_radio::reportTime(original,referee,1500*ms);
    require(!missing.trusted && team_radio::holdTrustedReport(missing,true,true,.40) &&
        !team_radio::holdTrustedReport(missing,true,true,.85) &&
        !team_radio::holdTrustedReport(missing,true,false,.10),
        "a lost referee broadcast never creates a fresh tactical report or extends a stale one");
    original.refereePacket=253;
    require(!team_radio::reportTime(original,referee,7000*ms).trusted,
        "an expired epoch cannot synchronize a late packet with the same referee number");

    team_radio::Sequence seq;
    require(seq.accept(30,123)==1 && seq.accept(30,123)==0 && seq.accept(30,120)==0 &&
        seq.accept(30,126)==3 && seq.accept(42,1)==1 && seq.accept(30,127)==0,
        "ignore duplicates, recognize gaps and reject packets from a previous process");
}

void testCornerClock() {
    using namespace team_radio;
    constexpr int64_t ms=1000000;
    // Replay the missed reference from the corner: 4 sees 55,56,57;
    // 3 sees only 55 and 57. Deliberately cross a sender timestamp wrap.
    constexpr int64_t base=(int64_t{1}<<32)-300;
    RefereeClock passer, receiver;
    RemoteClock clock;
    Snapshot out, in;
    out.session=42; out.player=4; out.team=29;
    out.intent={team_play::protocol,team_play::status(2,1,true),3,84,48,-3,0};
    out.status.restart=set_play::restartContext(set_play::Kind::corner,true);
    const auto deliver=[&](int sent, int received) {
        passer.stamp(out,(base+sent)*ms);
        ++out.sequence;
        auto packet=encode(out);
        require(packet[3]==5 && decode(packet.data(),packet.size(),in) &&
            in.intent.offerTo==3 && !in.intent.readyToken && in.intent.targetX==48 && in.intent.targetY==-3,
            "an unacknowledged corner announcement carries the receiver and field target");
        return reportTime(in,receiver,(5000+received)*ms,-1.,&clock);
    };
    passer.observe(55,base*ms);
    receiver.observe(55,5000*ms);
    const auto common=deliver(100,120);
    require(common.trusted && std::abs(common.age-.02)<1e-9 && in.referenceOffsetMs==300,
        "a common GC packet anchors clocks with unrelated monotonic epochs");
    passer.observe(56,(base+500)*ms);
    out.intent.token=86;
    const auto missed=deliver(602,625);
    require(missed.trusted && std::abs(missed.age-.023)<1e-9 && in.refereePacket==56 &&
        in.sourceMs==302 && in.intent.token==86, "missing GC 56 still accepts the current corner notice");
    RemoteClock unsynced;
    require(!reportTime(in,receiver,5625*ms,-1.,&unsynced).trusted,
        "a different shirt cannot borrow a cached clock");
    receiver.observe(57,6000*ms);
    passer.observe(57,(base+1000)*ms);
    require(deliver(1200,1224).trusted && clock.measuredAt==6000*ms,
        "the next common GC refreshes the measurement");
    const auto gap=deliver(9400,9420);
    require(gap.trusted && std::abs(gap.age-.02)<1e-9 && in.referenceOffsetMs==noReference,
        "a 9.4 second dropout uses validated sender time even after all references expired");
    require(!deliver(9500,11600).trusted && !deliver(11700,11720).trusted,
        "impossible transport delay invalidates the offset until the next common GC");
    passer.observe(80,(base+12500)*ms);
    receiver.observe(80,17500*ms);
    require(deliver(12600,12620).trusted,"a shared packet recovers sync after invalidation");
    out.session=43;
    require(!deliver(19000,19020).trusted,"a restarted sender cannot reuse its previous clock");
    passer.observe(95,(base+20000)*ms);
    receiver.observe(95,25000*ms);
    require(deliver(20100,20120).trusted && !deliver(26000,25950).trusted,
        "a jump ahead of the drift envelope also invalidates cached synchronization");
    in.clockKind=1; in.sourceMs=3500;
    const auto sim=reportTime(in,receiver,27000*ms,3.55,&clock);
    require(sim.trusted && std::abs(sim.age-.05)<1e-9,"shared simulator time is independent of hardware RBS");
}

team_radio::RefereeBudget reportAt(double now, uint8_t seq, int balance, int seconds,
                                   bool firstHalf = true) {
    team_radio::RefereeBudget report;
    report.receivedAt=now; report.packetNumber=seq; report.packets=balance;
    report.seconds=seconds; report.firstHalf=firstHalf; report.roster=5;
    report.state=team_radio::MatchState::playing;
    return report;
}

void testBudget() {
    using namespace team_radio;
    RefereeBudget referee;
    Budget budget;
    const auto due = [&](double now, bool urgent=false, bool singlePeriod=false) {
        return budget.due(now,25.,25.,true,urgent,5,5,singlePeriod);
    };
    require(!due(0.,true),"no budget authority means no sends");
    require(referee.accept(reportAt(0.,255,12000,600)),"adopt first report");
    require(!referee.accept(reportAt(.5,255,12000,600)) && !referee.accept(reportAt(.6,254,12000,600)),
        "duplicates and reordered reports do not prolong referee freshness");
    budget.update(referee,2);
    require(budget.remaining==11998 && due(2.9) && due(3.) && due(3.01) && due(9.3),
        "GC loss does not silence the receivers when there is ample modeled budget");
    auto next = reportAt(3.,0,6073,80);
    next.countedAtReceipt=4;
    require(referee.accept(next),"referee packet number wraps");
    budget.update(referee,9);
    require(budget.remaining==6068 && budget.ordinaryFloor(5,false)==6150 &&
        !due(3.1) && due(3.1,true) && due(3.1,false,true),
        "normal first-half traffic leaves room for second half; priority may use a small part of it");
    next = reportAt(3.5,1,6010,30);
    next.countedAtReceipt=9;
    budget.update(next,9);
    require(!due(3.6,true),"a priority storm cannot consume the second-half allowance");
    budget.update(reportAt(4.,2,6010,600,false),0);
    require(due(4.1,true),"second half restores access to budget without resetting the balance");
    budget.update(reportAt(4.5,3,6100,599,false),0);
    require(budget.remaining==6010,"an unexplained increase cannot refund budget");
    budget.update(reportAt(5.,4,6603,658,false),0);
    require(budget.remaining==6603,"the rule's 600-packet supplement tracks a 60-second clock addition");
    auto extra = reportAt(5.5,5,12598,300);
    extra.phase=MatchPhase::extraTime;
    extra.state=MatchState::initial;
    budget.update(extra,0);
    require(budget.remaining==12598 && !due(5.6,true),"extra time adds 6000 at most; INITIAL still sends nothing");
    auto shootout = reportAt(6.,6,12598,300);
    shootout.phase=MatchPhase::shootout;
    budget.update(shootout,0);
    require(!due(6.1,true),"no team messages in shootout");
    require(Budget::safetyReserve(5)==120,"keep 120 packets in reserve for five senders and a three-second outage");
    auto low = reportAt(6.5,7,Budget::safetyReserve(5),25,false);
    budget.update(low,0);
    require(!due(6.6) && !due(6.6,true) && !due(6.6,true,true),
        "stop all sending at the safety floor, regardless of urgency or training mode");
    RefereeBudget penalized = reportAt(7.,8,4000,25,false);
    penalized.penalized = true;
    Budget active;
    active.update(penalized,0);
    require(!active.due(7.1,2.,2.,true,true,5,5,false),"penalized robots do not send");
    active.update(reportAt(7.5,9,3990,25,false),0);
    require(!active.due(10.4,2.,2.,true,true,5,5,false) && active.due(10.6,2.,2.,true,true,5,5,false),
        "wait three seconds after a penalty before communicating");
    RefereeBudget corner;
    Budget model;
    require(corner.accept(reportAt(10.,213,9769,341)),"adopt the last common GC before the corner");
    model.update(corner,27);
    require(model.remaining==9742 && model.due(15.,.30,.01,true,false,5,5,false),
        "the receiver keeps reporting the walking target across the 213 to 223 GC gap");
    require(corner.accept(reportAt(15.024,223,9720,336)),"one advancing report recovers a short gap");
    corner.countedAtReceipt=45;
    model.update(corner,48);
    require(model.remaining==9717,"GC reconciliation includes only datagrams since receipt");
    require(corner.accept(reportAt(15.5,224,9720,335)),"next GC accepted even with unchanged budget");
    model.update(corner,50);
    require(model.remaining==9715,"a repeated reported balance cannot refund local spending");
    require(!model.due(370.,2.,2.,true,true,5,5,false),"a lost GC cannot authorize the next half");
    RefereeBudget reacquiring;
    require(reacquiring.accept(reportAt(10.,10,120,15,false)),"accept low balance before a dropout");
    Budget afterDropout;
    afterDropout.update(reacquiring,0);
    require(!reacquiring.accept(reportAt(90.,180,10000,500,false)) &&
        !reacquiring.accept(reportAt(90.2,180,10000,500,false)) &&
        reacquiring.accept(reportAt(90.5,181,9998,499,false)),
        "after more than half a sequence cycle, require a fresh pair instead of one report or duplicates");
    afterDropout.update(reacquiring,0);
    require(afterDropout.remaining==120,"resynchronizing never grants unexplained budget");
    RefereeBudget sim = reportAt(10.,50,9000,500,false);
    sim.simulationReceivedAt = 100.;
    require(sim.fresh(12.,102.9) && !sim.fresh(10.2,103.1) && !sim.fresh(16.,100.),
        "sim elapsed time, with a wall watchdog, determines referee freshness in the simulator");

    Budget ordinary;
    ordinary.update(reportAt(20.,10,9800,210,true),0);
    const auto ordinaryDue = [&](double elapsed, double gap, bool validPose, double now=20.1) {
        return ordinary.due(now,elapsed,gap,validPose,false,5,5,false);
    };
    require(!ordinaryDue(.24,.06,true) && ordinaryDue(.25,.01,true) && !ordinaryDue(.31,.06,false) &&
        ordinary.due(20.1,.20,.01,true,false,5,4,false),
        "B-Human normal sending needs a valid pose and 50 ms per active player");
    ordinary.update(reportAt(20.5,11,8200,210,true),0);
    require(!ordinaryDue(.31,.06,true,20.6) && ordinaryDue(.5,.5,true,20.6),
        "a team behind its budget cannot use the faster normal cadence");

    team_play::Intent sent, pass;
    team_world::Status plain, armed;
    pass.capability=team_play::protocol; pass.offerTo=3; pass.token=24; armed.passArmed=true;
    auto finalStep=armed; finalStep.passFinalStep=true;
    require(team_radio::passEvent(pass,finalStep,pass,armed) &&
        team_radio::passEvent(pass,plain,sent,plain) &&
        team_radio::passEvent(pass,armed,pass,plain) &&
        !team_radio::passEvent(pass,armed,pass,armed) &&
        team_radio::passEvent(sent,plain,pass,armed),
        "new, armed and withdrawn pass events are prioritized; repeats are not");
    auto updated=pass;
    updated.targetX=48; updated.targetY=-3;
    for (const auto kind : {set_play::Kind::corner, set_play::Kind::goalKick, set_play::Kind::throwIn,
                            set_play::Kind::direct, set_play::Kind::indirect}) {
        auto status=plain;
        status.restart=set_play::restartContext(kind,true);
        require(set_play::freeKickPass(status) && team_radio::passEvent(updated,status,pass,status),
            "a free kick can update its destination without negotiating a new token");
    }
    Snapshot flight, received;
    flight.session=7; flight.sequence=96; flight.player=4;
    flight.intent=updated;
    flight.intent.tactic|=team_play::flightBit;
    flight.status.freeKickFlight=flight.status.passOriginValid=true;
    flight.status.passOrigin={-6.,1.5};
    flight.status.outlet=2;
    auto packet=encode(flight);
    require(decode(packet.data(),packet.size(),received) && received.status.freeKickFlight &&
            set_play::freeKickPass(received.status) && received.status.outlet==2 &&
            !received.status.restart && !received.status.taker && received.intent.offerTo==3,
            "a post-BALL_FREE goal kick keeps the RDT5 outlet and flight bit without reviving the restart");
    flight.intent=pass;
    packet=encode(flight);
    require(!decode(packet.data(),packet.size(),received),"a new offer cannot claim a continuation");
    team_radio::PassRetry retry;
    retry.sentReport(pass,plain,10.,false); // first datagram was lost
    require(!retry.due(pass,plain,10.18,false) && retry.due(pass,plain,10.31,false) &&
        !retry.due(pass,plain,10.31,true) && !retry.due(pass,plain,11.,false),
        "one lost offer can be retried, but not acknowledged or expired offers");
    retry.sentReport(pass,plain,10.31,true);
    require(!retry.due(pass,plain,10.42,false),"a burst of losses cannot cause continuous retries");
    pass.tactic|=team_play::flightBit;
    retry.sentReport(pass,armed,10.6,false);
    require(retry.due(pass,armed,10.83,false) && !retry.due(sent,armed,10.83,false),
        "flight gets its own bounded retry, cancelled on withdrawal");
}

void testMatchBudgetReset() {
    using namespace team_radio;
    const auto initial = [](double t, uint8_t seq) {
        auto r = reportAt(t,seq,12000,600);
        r.state = MatchState::initial;
        r.scoreless = true;
        return r;
    };
    // Dec 25 at 11:20 the GC returned after a stopped first half. Replay the
    // first three packet numbers and rounded arrival offsets on each player.
    const int openingSeq[5][3] = {{0,1,2},{0,1,3},{0,1,3},{0,1,2},{0,1,2}};
    const double openingTime[5][3] = {{.63,1.23,1.64},{.64,1.15,2.17},{.64,1.15,2.17},
                                     {.63,1.23,1.64},{.66,1.11,1.68}};
    std::array<RefereeBudget,5> gc;
    std::array<Budget,5> local;
    for (unsigned i=0; i<gc.size(); ++i) {
        auto old = reportAt(0.,183,9819,382);
        old.stopped = true;
        gc[i].accept(old);
        local[i].update(gc[i],20+i);
        for (int j=0;j<3;++j) {
            auto r = initial(93.+openingTime[i][j],openingSeq[i][j]);
            r.countedAtReceipt = 20+i;
            require(gc[i].accept(r)==(j==2),"confirm three matching INITIAL packets despite packet loss");
            local[i].update(gc[i],20+i);
            require(local[i].remaining==(j==2 ? 12000 : 9799-int(i)) &&
                    !local[i].due(r.receivedAt,1.,1.,true,true,5,5,false),
                    "never send or refund early while validating the restart");
        }
        // At 11:25 the GC returned after END. Only players 1 and 5 restarted.
        auto end = reportAt(256.,68,11922,444);
        end.state = MatchState::finished;
        end.countedAtReceipt = 100+i;
        require(!gc[i].accept(end),"long dropout requires a second END report");
        end.receivedAt += .5;
        ++end.packetNumber;
        require(gc[i].accept(end),"accept the first-half END pair");
        local[i].update(gc[i],100+i);
        if (i==0 || i==4) { gc[i]={}; local[i]={}; }
        for (int j=0;j<5;++j) {
            auto r = initial(422.+.5*j,j);
            r.countedAtReceipt = 100+i;
            gc[i].accept(r);
        }
        // The sender did not poll during INITIAL. A generation must survive
        // the transition and charge observations made since the latest report.
        auto playing = reportAt(425.,6,11998,600);
        playing.countedAtReceipt = 102+i;
        require(gc[i].accept(playing),"receive the new opening");
        local[i].update(gc[i],103+i);
        require(gc[i].matchGeneration==((i==0 || i==4) ? 0u : 2u) &&
                local[i].remaining==11997 && local[i].confirmed==11998 &&
                local[i].cadence(5,5,false,0.,0.).teamGap==0.,
                "all five players converge despite mixed process lifetimes");
        ++playing.packetNumber;
        playing.receivedAt += .5;
        playing.countedAtReceipt += 3;
        gc[i].accept(playing);
        local[i].update(gc[i],105+i);
        require(local[i].remaining==11995,"repeated balance must not replay the reset");
    }

    RefereeBudget ref;
    Budget budget;
    ref.accept(reportAt(1.,90,9400,340));
    budget.update(ref,0);
    require(!ref.accept(initial(1.1,252)) && !ref.accept(initial(1.2,252)) &&
            !ref.accept(initial(1.3,253)) && !ref.accept(initial(3.,254)) &&
            !ref.accept(initial(3.3,255)) && ref.accept(initial(3.8,0)),
            "allow sequence wrap but reject duplicate or widely spaced reports");
    budget.update(ref,3);
    require(budget.remaining==11997 && ref.matchGeneration==1,"rebase once and deduct subsequent packets");
    for (int i=0;i<4;++i) {
        auto r = initial(4.+.5*i,6+i);
        r.countedAtReceipt = 3;
        ref.accept(r);
        budget.update(ref,3);
    }
    require(budget.remaining==11997 && ref.matchGeneration==1,"lingering in INITIAL never refunds twice");

    for (int scenario=0; scenario<4; ++scenario) {
        RefereeBudget receiver;
        Budget model;
        receiver.accept(reportAt(0.,30,9700,400));
        model.update(receiver,0);
        for (int i=0;i<4;++i) {
            auto r = initial(1.+.5*i,31+i);
            if (scenario==0) r.firstHalf=false;
            if (scenario==1) r.phase=MatchPhase::timeout;
            if (scenario==2) r.scoreless=false;
            if (scenario==3 && i>0) r = reportAt(r.receivedAt,r.packetNumber,9700,398);
            receiver.accept(r);
            model.update(receiver,0);
        }
        require(!receiver.matchGeneration && model.remaining==9700,
                "halftime, timeout, nonzero score and an isolated delayed INITIAL grant no credit");
    }
    auto finished=reportAt(2.,120,300,0,false);
    finished.state=MatchState::finished;
    RefereeBudget standard;
    require(standard.accept(finished) && standard.accept(initial(3.,0)) &&
            standard.matchStart==RefereeBudget::Start::finished,"preserve the full-time restart path");

    for (bool training : {false,true}) {
        RefereeBudget receiver;
        Budget model;
        receiver.accept(reportAt(0.,10,9730,444));
        model.update(receiver,0);
        for (int i=0;i<3;++i) {
            auto r=reportAt(90.+.5*i,20+i,11964-i,590-i);
            r.scoreless=true;
            receiver.accept(r,training);
            model.update(receiver,0);
        }
        require(model.remaining==(training ? 11962 : 9730),
                "only opted-in training recovers a missed INITIAL at the actual reported balance");
    }
}

void testBudgetMismatch() {
    using namespace team_radio;
    Budget model;
    BudgetMismatch monitor;
    using Level=BudgetMismatch::Level;
    const auto sample=[&](double t,int delta) {
        model.report=reportAt(t,0,12000,600);
        model.remaining=12000-delta;
        return monitor.observe(model,t);
    };
    require(sample(0.,101)==Level::none && sample(2.9,101)==Level::none &&
            sample(3.,101)==Level::warning && sample(4.,501)==Level::none &&
            sample(6.,501)==Level::none && sample(7.,501)==Level::error &&
            sample(8.,501)==Level::none,"report a sustained mismatch once per severity");
    require(sample(9.,100)==Level::none && sample(10.,2000)==Level::none &&
            monitor.observe(model,13.1)==Level::none && sample(14.,2000)==Level::none &&
            sample(16.,2000)==Level::none && sample(17.,2000)==Level::error,
            "stale GC data cannot substantiate a persistent mismatch");
}

void testRegulationRadioPacing() {
    using namespace team_radio;
    for (const bool packetLoss : {false, true}) {
        std::array<RefereeBudget,5> referee;
        std::array<Budget,5> budgets;
        std::array<unsigned,5> sent{};
        std::array<int,5> lastSend{}, lastTeamSend{};
        std::array<std::size_t,5> observed{};
        lastSend.fill(-5000);
        lastTeamSend.fill(-5000);
        int remaining = 12000;
        int firstHalfBalance = 0;
        // Each half has READY and SET before its opening whistle and one
        // later restart. Count the actual sends, even if a robot misses one.
        for (int tick = 0; tick < 1260000; tick += 5) {
            const bool firstHalf = tick < 630000;
            const int withinHalf = tick % 630000;
            if (tick == 630000) firstHalfBalance = remaining;
            if (tick % 500 == 0) {
                for (unsigned i = 0; i < referee.size(); ++i) {
                    if (packetLoss && ((tick / 500 + 3 * i) % 11 == 0 ||
                        (withinHalf >= 250000 && withinHalf < 257000))) continue;
                    auto report = reportAt(tick / 1000., static_cast<uint8_t>(tick / 500),
                                           remaining, std::min(600, (630999 - withinHalf) / 1000), firstHalf);
                    if (withinHalf < 26000 || (withinHalf >= 180000 && withinHalf < 206000))
                        report.state = MatchState::ready;
                    else if (withinHalf < 30000 || (withinHalf >= 206000 && withinHalf < 210000))
                        report.state = MatchState::set;
                    report.countedAtReceipt = observed[i];
                    referee[i].accept(report);
                }
            }
            for (unsigned i = 0; i < budgets.size(); ++i) {
                if (tick % 25 != static_cast<int>(i * 5)) continue;
                auto& budget = budgets[i];
                budget.update(referee[i], observed[i]);
                // Default whenTimeIsCountingDown mode also sends in quiet play.
                const bool urgent = packetLoss && (tick / 25 + i * 29) % 431 == 0;
                if (!budget.due(tick / 1000., (tick - lastSend[i]) / 1000.,
                                (tick - lastTeamSend[i]) / 1000., true, urgent, 5, 5, false)) continue;
                --remaining;
                lastSend[i] = tick;
                ++sent[i];
                for (unsigned j = 0; j < budgets.size(); ++j) {
                    if (packetLoss && j != i && (sent[i] + i * 3 + j) % 4 == 0) continue;
                    lastTeamSend[j] = tick;
                    ++observed[j];
                }
            }
        }
        require(std::abs(firstHalfBalance - 6150) < 100,
            "normal first-half spending follows the B-Human budget curve");
        require(std::abs(remaining - Budget::normalMessageReserve) < 100,
            "regulation preserves the normal 300-packet reserve with and without packet loss");
    }
}

void testHiddenSendersNearBudgetLimit() {
    using namespace team_radio;
    std::array<Budget,5> budgets;
    std::array<double,5> lastSend{};
    std::array<unsigned,5> sent{};
    lastSend.fill(-5.);
    const int reported = 500;
    // All five senders see the same old report (0.5 s transport delay).
    // They hear none of each other's datagrams, and priority is always due.
    // Renewing the local receipt time with a duplicate is forbidden.
    for (int tick=0; tick<1000; ++tick) {
        const double now=.5+tick*.03;
        for (unsigned i=0; i<budgets.size(); ++i) {
            auto& budget = budgets[i];
            budget.update(reportAt(.5,1,reported,25,false),sent[i]);
            if (!budget.due(now,now-lastSend[i],5.,true,true,5,5,false)) continue;
            ++sent[i];
            lastSend[i]=now;
        }
    }
    const unsigned total=std::accumulate(sent.begin(),sent.end(),0u);
    require(total > 0 && total < static_cast<unsigned>(reported),
        "five mutually hidden robots cannot drain a shared low report before stopping");
    require(std::all_of(lastSend.begin(),lastSend.end(),[](double time){ return time>3.5 && time<20.; }),
        "during GC loss keep sending past 3 s but stop before hidden teammates exhaust the shared budget");
}

void testSharedWorld() {
    std::vector<team_world::BallReport> reports{
        {4,{3.,-2.},{},.1,0.,.7,100.},
        {3,{.24,.02},{1.,0.},.12,.1,1.,85.},
        {2,{.02,0.},{1.,0.},.32,.30,2.,90.},
        {5,{.4,0.},{},3.,0.,1.,100.}};
    const auto estimate=team_world::fuseBall(reports,{7.,4.5},.30);
    team_world::BallReport poor{1,{.50,0.},{},0.,0.,1.,90.,true};
    team_world::BallReport reliable{2,{0.,0.},{},0.,0.,1.,90.,false};
    require(team_world::fuseBall({poor},{7.,4.5},.30).sources==0 &&
        std::abs(team_world::fuseBall({poor,reliable},{7.,4.5},.30).position.x-.10)<1e-6,
        "a poorly localized ball report needs corroboration and gets less weight");
    std::reverse(reports.begin(),reports.end());
    const auto reversed=team_world::fuseBall(reports,{7.,4.5},.30);
    require(estimate.sources==2 && estimate.position.x>.31 && estimate.position.x<.35 &&
        estimate.velocity.x>.90 && estimate.position.x==reversed.position.x,
        "age observations to a common time, reject disagreement and ignore arrival order");
    team_world::Vote<4> vote;
    vote.add(4,1); vote.add(2,2);
    require(vote.winner(1)==2,"voting breaks ties by shirt number");
    vote.add(5,1);
    require(vote.winner(2)==1,"majority overrides the earlier voter");
    team_world::Tactic tactic;
    require(tactic.update(4,true,5.,7.,10.)==1 && tactic.update(4,true,5.,7.,11.6)==2 &&
        tactic.update(4,true,5.,7.,12.)==2 && tactic.update(4,true,5.,7.,14.)==3 &&
        tactic.update(2,true,5.,7.,14.1)==1,"sustained territory enables each formation; short roster drops back");
}

void testElectionBallAgreement() {
    using namespace active_player;
    BallVisibility tracked;
    tracked.observe(false,false);
    for (int i=0;i<6;++i) tracked.observe(false,true);
    require(!tracked.disappeared(),"a few camera misses cannot levy the 3 s disappearance penalty");
    tracked.observe(false,true);
    require(tracked.disappeared(),"sustained expected misses mark a close ball as lost");
    tracked.observe(true,true);
    require(!tracked.disappeared(),"a new ball observation clears the penalty");
    BallAgreement agreement;
    const Ball me{{1.1,0.},{3.,0.},.05,true,false};
    const Ball peer{{0.,0.},{3.,0.},.45,true,false};
    agreement.accept(1,10.,me,peer,.4,{0.,1.},{0.,-1.},.3);
    require(!agreement.different && agreement.error<.1,
        "an in-flight report is compared with the current ball at the same time");
    const Ball moved{{2.5,0.},{3.,0.},.05,true,false};
    agreement.accept(1,10.5,moved,peer,.9,{0.,1.},{0.,-1.},.3);
    require(!agreement.different && agreement.error<.1,
        "running the election again does not reinterpret the same packet");
    agreement.accept(2,10.6,moved,peer,.05,{0.,1.},{0.,-1.},.3);
    require(agreement.different && agreement.error>2.,
        "a new packet showing two different fresh balls excludes that teammate");
    agreement.accept(3,11.,Ball{{2.5,0.},{},1.1,true,true},peer,.05,{0.,1.},{0.,-1.},.3);
    require(!agreement.different,"stale local vision does not establish a disagreement");

    HandoffConfirmation handoff;
    Agent incumbent;
    incumbent.id=3; incumbent.position={-3.9,0.};
    incumbent.ball={{-3.4,0.},{1.9,0.},.08,true,false};
    const std::vector<Agent> players{incumbent};
    Selection rolling;
    rolling.player=4; rolling.selectedTime=1.1; rolling.reference={-2.8,0.};
    rolling.rollingWeight=1.; rolling.contest=Selection::rolling;
    rolling.bids={{3,1.25},{4,1.1}};
    auto choice=rolling;
    require(handoff.retain(choice,3,players,true,4.) && choice.player==3,
        "a marginal rolling bid after a restart does not cancel the current approach immediately");
    choice=rolling;
    require(!handoff.retain(choice,3,players,true,4.13) && choice.player==4,
        "the short confirmation does not indefinitely hold the role");
    choice=rolling; choice.selectedTime=.55;
    require(!handoff.retain(choice,3,players,true,4.15),
        "take a genuinely faster interception immediately");
}

void testInterceptAndKeeper() {
    using namespace active_player;
    const Field field{7.,4.5,2.6,1.8,1.5,1.7,1.3};
    Agent robot;
    robot.upright=true;
    robot.ball={{1.5,.30},{-1.2,0.},.099,true,false};
    const auto first=fieldIntercept(robot,.3,field);
    require(first.valid && first.crossing.valid,"an incoming reachable ball arms one shared interception");
    robot.ball.age=.11;
    const auto continued=fieldIntercept(robot,.3,field,first);
    require(continued.crossing.valid && !fieldIntercept(robot,.3,field).crossing.valid &&
        distance(continued.reference,first.reference)<.01,"crossing the entry age does not jump the active reference");
    robot.ball.age=.16;
    require(!fieldIntercept(robot,.3,field,continued).crossing.valid,"stale interception is cleared");
    const auto left=keeper_position::guard({-4.,2.},-7.,1.3,.95,4.5);
    const auto right=keeper_position::guard({-4.,-2.},-7.,1.3,.95,4.5);
    require(left.point.x>=-6.65 && left.point.x<=-6.20 && left.yaw>0. &&
        std::abs(left.point.y+right.point.y)<1e-9 && std::abs(left.yaw+right.yaw)<1e-9,
        "keeper covers the near post with mirrored rotation and stays inside the goal area");
    const auto shot=keeper_position::ownGoalShot({-4.,.65},{-3.,-.2},-7.,1.3,.3);
    const auto stop=keeper_position::ownGoalShot({-4.,.65},{-.8,-.02},-7.,1.3,.3);
    const auto wide=keeper_position::ownGoalShot({-4.,2.}, {-3.,.4},-7.,1.3,.3);
    const auto block=keeper_position::goalBlock(shot,{-4.,.65},{-3.,-.2},{-6.4,.4},0.,1.3,.95,.3);
    const auto tooFar=keeper_position::goalBlock(shot,{-4.,.65},{-3.,-.2},{-6.4,-2.8},0.,1.3,.95,.3);
    require(shot.valid && !stop.valid && !wide.valid && block.reachable && !tooFar.reachable &&
        block.pose.point.x>-7. && block.seconds<shot.seconds && tooFar.seconds>0. &&
        tooFar.seconds<=shot.seconds && tooFar.pose.point.x>-7.,
        "keeper selects a reachable block or preserves an urgent safe stance before the goal line");
    const Point fastShotPos{-3.2,.80}, fastShotVel{-4.0,-.1}, keeper{-6.2,-.10};
    const auto fastShot=keeper_position::ownGoalShot(fastShotPos,fastShotVel,-7.,1.3,.30);
    const auto fastBlock=keeper_position::goalBlock(fastShot,fastShotPos,fastShotVel,
        keeper,0.,1.3,.95,.30,{2.,1.5,1.8});
    const auto slowBlock=keeper_position::goalBlock(fastShot,fastShotPos,fastShotVel,
        keeper,0.,1.3,.95,.30,{2.,.7,1.8});
    require(fastBlock.reachable && !slowBlock.reachable,
        "the keeper reach estimate respects the configured lateral envelope");

    // Reproduce the rendered 0:3 second shot: do not step further out on
    // a fast diagonal when the lateral crossing is already out of reach.
    const Point diagonalBall{-3.67,-1.30}, diagonalVelocity{-3.806,2.553}, onLine{-6.19,-.47};
    const auto diagonalShot=keeper_position::ownGoalShot(diagonalBall,diagonalVelocity,-7.,1.30,.30);
    const auto diagonalBlock=keeper_position::goalBlock(diagonalShot,diagonalBall,diagonalVelocity,
        onLine,-.38,1.30,1.,.30);
    require(diagonalShot.valid && diagonalBlock.pose.point.x<=onLine.x+.005 &&
        diagonalBlock.pose.point.x>=-6.70 && diagonalBlock.pose.point.y>0.,
        "cover the incoming diagonal at the standing depth rather than step forward then retreat");
    const auto late=keeper_position::blockWalk(-.60,-.84,.20,.40,{2.,1.50,1.80});
    require(late.vy<-1.35 && late.yaw<.20 && std::hypot(late.vx/.58,late.vy/1.50)<=1.000001,
        "late goal cover spends the coupled walk budget on lateral reach");
    require(keeper_position::coverInsteadOfChase({-4.45,-2.},{-5.02,-2.02},.20,-7.,1.,true) &&
        !keeper_position::coverInsteadOfChase({-4.45,-2.},{-5.02,-2.02},
            std::numeric_limits<double>::infinity(),-7.,1.,true) &&
        !keeper_position::coverInsteadOfChase({-6.83,.10},{-6.62,0.},.10,-7.,1.,true),
        "keep goal cover against a real second-ball threat without giving up a close goal-mouth clearance");
    const auto recovery=keeper_position::recoverWalk(-.83,.74,1.45,{2.,1.50,1.80});
    require(keeper_position::needsRecovery({-3.67,-1.30},{-5.63,-1.28},{-6.15,-.31},-7.,2.60) &&
        recovery.vx<-.35 && recovery.vy>.45 && recovery.yaw<=1.20,
        "restore coverage while turning instead of largely waiting for the keeper to face the ball");
}

void testArrivingPassHandoff() {
    using namespace pass_plan;
    // K450 / token 124: the first report addressed us but carried no armed
    // bit; the old .50 s expiry abandoned the receiver before the ball moved.
    // Only this taker, receiver and kickoff have the longer reservation.
    require(openingArrivalWindow(2.4,1.20,false,false) && openingArrivalWindow(4.1,2.74,false,false) &&
            !openingArrivalWindow(5.5,4.0,false,false) && !openingArrivalWindow(6.5,1.20,false,false) &&
            openingArrivalWindow(6.5,.20,true,false) && !openingArrivalWindow(11.,.20,true,true),
            "an unobserved ball or a fresh packet cannot keep the opening alive indefinitely");
    OpeningLaneWatch watch;
    OpeningArrival arrival;
    const Point origin{}, slot{-.38,2.88}, waiting{-.35,3.06};
    const bool centred=watch.inLane(origin,slot,waiting,{.57,.35},{}); // P3's displaced centre spot
    require(centred,"watch the placed centre ball despite a local pose offset");
    for (int i=5;i<=66;++i) { // only trusted offer at +0.40; no armed/flight; slow kick after fallback
        const double now=i*.10;
        watch.observe(now-.08,now,now-.40,centred);
        require(openingArrivalWindow(now,now-.40,false,watch.recent(now)),
                "losing radio while still observing the set ball must not abandon the opening");
    }
    require(!arrival.observe(origin,slot,waiting,{-.16,.80},{0.,2.},6.70,6.79,.30) &&
            arrival.observe(origin,slot,waiting,{-.16,1.12},{0.,2.},6.86,6.95,.30) &&
            openingArrivalWindow(6.95,6.55,false,watch.recent(6.95)),
            "intercept a late on-route opening after a 3.8s taker wait plus 2.86s execution");
    require(!watch.inLane(origin,slot,waiting,{2.,.2},{1.5,0.}) &&
            !watch.inLane(origin,slot,waiting,{-.15,1.3},{0.,-2.}) &&
            !watch.inLane(origin,slot,{2.,3.},{},{}) &&
            !openingArrivalWindow(10.01,9.61,false,true),
            "an off-route, outgoing or unrelated ball cannot extend the bounded reservation");
    watch.observe(7.42,7.5,7.1,true);
    require(!watch.recent(7.5) && !openingArrivalWindow(7.5,7.1,false,false),
            "one new sighting after visual and radio outages cannot revive an old token");
    // Missing-report match t=28.390: the actual pass is about 10 degrees off
    // the announcement. It rolls short of our stance but we can step to it.
    const Point shortRobot{-.53,2.95}, shortTarget{-.50,2.88}, v{-.61,1.608};
    OpeningArrival shortPass, unreachablePass, remoteStop;
    for (int i=0;i<2;++i) {
        const double dt=.08*i;
        Point seen{-.19+v.x*dt,.53+v.y*dt};
        const auto hit=receiveContact(shortRobot,-1.33,seen,v,.75,{6.88,4.38},false,{2.,1.,1.8});
        const auto t=28.39+dt;
        require(hit.valid && shortPass.observe({},shortTarget,shortRobot,seen,v,t,t+.06,.75,hit)==(i==1),
                "two local samples of a reachable diagonal short opener authorize a block");
        require(!unreachablePass.observe({},shortTarget,shortRobot,seen,v,t,t+.06,.75,{}),
                "a short pass without a reachable walking interception does not reserve us");
        require(!remoteStop.observe({},shortTarget,shortRobot,seen,{-.30,.82},t,t+.06,.75,hit),
                "a far-away stopping point is not an opening reception even if a stance was supplied");
    }
    require(replacesReceive(ReceiveFlight::pending,false,true,false,false,false,2.,-1.) &&
            replacesReceive(ReceiveFlight::pending,false,true,true,false,false,2.,-1.),
            "a newer explicit withdrawal or replacement cancels even a pending kickoff reservation");
    const Point ball{0.,0.}, velocity{2.3,0.}, bounds{6.88,4.38};
    const Point receiver{2.9,.64};
    const auto contact=receiveContact(receiver,M_PI,ball,velocity,.30,bounds);
    require(contact.valid && contact.seconds>0.8 && contact.seconds<1.6 &&
        std::abs(contact.stance.y-.065)<.01 && std::abs(team_play::angle(contact.yaw-M_PI))<.01,
        "a receiver steps into the line, offsets for a toe and faces the incoming ball");
    const auto receding=receiveContact({-2.,0.},0.,ball,velocity,.30,bounds);
    require(!receding.valid, "a receding ball cannot reserve a new interception");
    const auto outside=receiveContact({7.1,4.1},M_PI,{6.8,4.5},velocity,.30,bounds);
    require(!outside.valid, "never plan to meet a pass beyond the field");
    require(receiveFallbackTime(1.20,1.5,.30,.95)==0. &&
        receiveFallbackTime(.45,1.5,.30,.95)>.45 &&
        receiveFallbackTime(1.20,1.5,.30,.30)==1.20 &&
        receiveFallbackTime(.85,1.5,.95,.30)==0.,
        "time the fallback step on the sender's carpet; drop a stopped-short ball or an unreachable earlier arrival");
    require(!receiveKeepsMotion(false,true,false,false) &&
        receiveKeepsMotion(true,true,false,false) &&
        receiveKeepsMotion(true,false,true,false) &&
        !receiveKeepsMotion(true,false,false,false),
        "only an underway pass can keep the receiver following the offer");
    require(!receiveOverridesPlayBall(false,true,true,false) &&
        !receiveOverridesPlayBall(true,false,true,false) &&
        !receiveOverridesPlayBall(true,true,false,false) &&
        receiveOverridesPlayBall(true,true,true,false) &&
        receiveOverridesPlayBall(true,false,false,true),
        "PlayBall yields only to a locally reachable incoming pass or a block already being finished");
    require(!receiveTakesMotion(true,true,true,false,false,true,.26) &&
        !receiveTakesMotion(true,false,false,false,true,true,0.) &&
        receiveTakesMotion(true,true,true,false,false,true,.12) &&
        receiveTakesMotion(true,false,false,true,false,true,0.) &&
        receiveTakesMotion(true,true,true,false,false,false,.26),
        "a live near-ball kick yields only to an imminent local intercept or a block already in progress");
    require(replacesReceive(ReceiveFlight::inferred,false,true,true,true,true,10.20,10.16) &&
        !replacesReceive(ReceiveFlight::reported,false,true,false,false,false,10.20,10.16) &&
        !replacesReceive(ReceiveFlight::inferred,false,false,true,true,true,10.12,10.16) &&
        !replacesReceive(ReceiveFlight::inferred,false,true,false,false,false,10.20,10.16) &&
        replacesReceive(ReceiveFlight::inferred,false,true,false,false,false,10.09,10.16),
        "a new authoritative flight takes over the old inferred route, but silence and a normal post-kick withdrawal do not");
    require(continueReceiveBlock(.166,.03,.39,.62,true,false) &&
        !continueReceiveBlock(.25,.03,.39,.62,true,false) &&
        !continueReceiveBlock(.166,.17,.39,.62,true,false) &&
        !continueReceiveBlock(.166,.03,.39,.62,false,false) &&
        !continueReceiveBlock(.166,.03,.39,.62,true,true),
        "finish an existing near intercept across one missing camera frame, but never follow a stale, receding or contested ball");
    require(retrieveAfterContact(1.3,1.3,.65,true) &&
        !retrieveAfterContact(1.3,1.3,.65,false) &&
        !retrieveAfterContact(.1,.4,3.5,true),
        "follow a nearby slow deflection without keeping a lost or stolen pass");
    require(!bracketsKick(10.02,10.08,10.04) && bracketsKick(10.05,10.10,10.04) &&
        !bracketsKick(10.06,10.40,10.04),"reject impulses straddling an adoption or with a missing sample bracket");
    KickAdoption previousKick;
    previousKick.remember(10.02,{1.95,0.});
    previousKick.at=10.04;
    require(!previousKick.newLaunch(10.02,{0.,0.},{4.,0.},{1.95,0.},{0.,0.}) &&
        !previousKick.newLaunch(10.10,{0.,0.},{4.,0.},{1.85,0.},{0.,0.}),
        "a prior clearance cannot be relabelled by a later pass");
    KickAdoption passKick;
    passKick.remember(10.02,{.2,0.});
    passKick.at=10.04;
    require(passKick.newLaunch(10.10,{0.,0.},{4.,0.},{1.85,0.},{0.,0.}),
        "new acceleration after the matching model frame can release the pass");
    ReceiveLaunch reflection;
    require(!reflection.observe({},{4.,0.},{.28,0.},{1.8,0.},10.06,10.) &&
        !reflection.observe({},{4.,0.},{.42,0.},{1.77,0.},10.12,10.) &&
        !reflection.observe({},{4.,0.},{.56,0.},{1.72,0.},10.19,10.),
        "a rebound already in progress on the first armed sample is not a new launch");
    ReceiveLaunch lostFlightPacket;
    require(!lostFlightPacket.observe({},{4.,0.},{},{.0,0.},9.95,10.) &&
        !lostFlightPacket.observe({},{4.,0.},{},{.0,0.},10.02,10.) &&
        !lostFlightPacket.observe({},{4.,0.},{.12,0.},{2.,0.},10.08,10.) &&
        !lostFlightPacket.observe({},{4.,0.},{.25,0.},{1.98,0.},10.14,10.) &&
        lostFlightPacket.observe({},{4.,0.},{.38,0.},{1.95,0.},10.21,10.),
        "a new post-arm impulse plus aligned frames recovers a lost flight packet");
    ReceiveLaunch otherReceiver;
    require(!otherReceiver.observe({},{4.,0.},{},{0.,0.},10.02,10.) &&
        !otherReceiver.observe({},{4.,0.},{.12,-.07},{1.75,-1.},10.08,10.) &&
        !otherReceiver.observe({},{4.,0.},{.25,-.14},{1.73,-.99},10.14,10.) &&
        !otherReceiver.observe({},{4.,0.},{.38,-.21},{1.70,-.98},10.21,10.),
        "a kick 30 degrees off the latest advertised heading does not locally claim the old receiver");
    require(!launchImpulse({},{4.,0.},{.5,-1.},{.9,2.}),
        "lateral impact cannot confirm a pass just from a positive forward acceleration");
    const auto walk=interceptWalk(.1,.55,1.03,.45);
    require(walk.vy>.55 && walk.yaw>1.20,
        "time-critical reception translates and rotates at once");
    const auto sideways=interceptWalk(0.,.72,0.,.50);
    const auto lowered=interceptWalk(0.,-.72,0.,.50,{1.,.65,1.1});
    const auto overstep=interceptWalk(.20,0.,0.,.16);
    require(sideways.vy>1.45 && lowered.vy>=-.65 && lowered.vy<-.60 && overstep.vx<=.26 &&
        !useInterceptStep(0.,.80,1.1) && useInterceptStep(0.,.80,.30) &&
        useInterceptStep(0.,.40,1.1),
        "release lateral speed for a verified interception while avoiding a fast last forward step");
    require(finishCloseReceiveStep(.09,.15,.32,2.05,false) &&
        !finishCloseReceiveStep(.09,.15,.32,2.05,true) &&
        !finishCloseReceiveStep(.24,.15,.32,2.05,false) &&
        !finishCloseReceiveStep(.09,.15,.71,2.05,false) &&
        !finishCloseReceiveStep(.10,-.08,.32,.89,false) &&
        !finishCloseReceiveStep(.10,.12,.32,.89,false,.50),
        "do not start a shot in the middle of an uncontested catch step at the feet");
    // 6:6: a received restart (blue 2, 163.446 s) fell from 1.78 to
    // 0.69 m/s. The recipient already owned the ball; the tap need not
    // stay perfectly still to pass walking control back to PlayBall.
    require(observedTrap({-1.78,0.},{.69,0.},.10,.95) &&
        !observedTrap({-.88,0.},{-.74,0.},.15,.95) && // ordinary deceleration
        !observedTrap({-1.78,0.},{.69,0.},.35,.95) && // old observations
        !observedTrap({-1.78,0.},{1.60,0.},.10,.95),
        "a post-block handoff must have a fresh deceleration/deflection at the feet");
    require(playableAfterTrap(.30,{.25,.05},{.68,0.}) &&
        !playableAfterTrap(.30,{.25,.05},{-.68,0.}) && // still getting closer
        !playableAfterTrap(.30,{.25,.20},{0.,.68}) && // running past a foot
        !playableAfterTrap(.30,{.50,.03},{.78,0.}) && // outside reach soon
        !playableAfterTrap(.30,{-.10,0.},{-.1,0.}) &&
        !playableAfterTrap(.30,{.25,0.},{1.2,0.}) &&
        !playableAfterTrap(1.1,{.25,0.},{.1,0.}),
        "only an outgoing, accessible slow rebound after the trap may leave receive mode early");
    team_play::PassControl controlled;
    require(!controlled.observe({2.,.1},1.0,true) &&
        !controlled.observe({2.15,.1},1.08,true) &&
        !controlled.observe({2.15,.1},1.14,true) &&
        controlled.observe({2.16,.1},1.24,true),
        "a ball advancing through the contact area is not possession; a settled ball is");
}

void testPassIdentity() {
    using namespace bhuman_play_ball;
    using namespace pass_identity;
    require(ambiguousShirtChange(Shirt::own,shirt("red",{0,1},{1,4}),shirtColorId("red")) &&
            !ambiguousShirtChange(Shirt::own,Shirt::unknown,shirtColorId("")) &&
            !ambiguousShirtChange(Shirt::opponent,Shirt::unknown,1),
            "an ambiguous new hue revokes a receiver exemption while a missing hue preserves history");
    const Field field{7., 4.5, 2.6, 1., 3., 1.5, 2.1};
    // Dec 15, 2v0. The log has coordinates but no per-frame shirt or track ID.
    // Exercise both interpretations of the same sighting, not a fabricated label.
    struct Sample { Point ball, radio, target, visual; int receiver; };
    for (const auto& s : std::vector<Sample>{
             {{-6.11, -1.96}, {-1.59, -.62}, {-1.50, -.625}, {-1.79, .59}, 3},
             {{-6.16, -1.94}, {-1.59, -.62}, {-1.50, -.625}, {-1.59, .87}, 3},
             {{-5.97, 1.80}, {-2.53, .13}, {-2.50, .375}, {-3.47, -.92}, 2},
             {{-6.05, 1.96}, {-2.44, .36}, {-2.50, .375}, {-3.10, -.79}, 2}}) {
        const Mate mate{s.receiver, s.radio, false};
        const Report report{{mate.id, s.radio, .12, .10, true}, {}, true, true, s.target};
        Memory memory;
        Observation o{s.visual, s.visual, 1., .05, .09, Shirt::own, 0, false,
                      teammate_pose::VisualClass::any, memory};
        const auto check = [&](bool teammate) {
            set_play::RestartObstacles scene;
            const auto id = associate({o}, {report}, 0.).front();
            scene.observeRobot(o.position, .19, false, o.shirt, id);
            const auto delivery = passDelivery(s.ball, s.target, s.radio, field, scene.opponents, .30,
                                               false, true, true, scene.bodies, mate.id);
            const auto search = searchDelivery(s.ball, mate, field, {mate}, scene.opponents, scene.bodies,
                                               .30, false, true, &s.target, 0., true, scene.risks);
            require(delivery.reject == (teammate ? PassReject::none : PassReject::targetLost) &&
                        search.valid() == teammate, "the receiver and a real marker must have different races");
        };
        for (int frame = 0; frame < 3; ++frame) {
            o.stamp += .08;
            check(true);
        }
        require(memory.confirmed == mate.id, "unique own shirt within 1.6 m may confirm a pass identity");
        o.shirt = Shirt::unknown;
        o.stamp += .10;
        check(true);
        o.shirt = Shirt::opponent;
        o.stamp += .10;
        check(false);
        require(!memory.confirmed, "opponent color must revoke even a recently confirmed receiver");
        o.shirt = Shirt::unknown;
        check(false);
    }

    Memory a, b;
    Report r{{2, {0., 0.}, .16, .1, true}, {.6, 0.}, true, true, {0., 0.}};
    Observation o{{0., .4}, {}, 1., .02, .09, Shirt::unknown, 0, false, teammate_pose::VisualClass::any, a};
    const auto decide = [&] { return associate({o}, {r}, 0.).front(); };
    for (int tick = 0; tick < 6; ++tick)
        require(decide().rival(o.shirt), "strategy ticks cannot count as new camera frames");
    o.stamp += .1;
    require(decide().rival(o.shirt), "two unknown sightings cannot suppress an opponent");
    o.stamp += .1;
    const auto weak = decide();
    require(weak.suspected == 2 && !weak.teammate && !a.confirmed, "a weak match cannot claim a player ID");
    set_play::RestartObstacles scene;
    scene.observeRobot(o.position, .19, false, o.shirt, weak);
    require(scene.opponents.empty() && scene.bodies.size() == 1 && scene.bodies[0].teammate == 0 &&
                passConfidence({-2., .4}, {2., .4}, scene.risks) < 1. &&
                passDelivery({-2., .4}, {2., .4}, {2., .4}, field, {}, .30, false, false, true,
                             scene.bodies, 2).reject == PassReject::laneBlocked,
            "suspected teammate reduces confidence but its physical body still blocks the pass");
    const Point ball{-2., 0.};
    const Mate receiver{2, {2., 0.}, false};
    const auto ordinary = [&](const std::vector<PassRisk>& risks) {
        PlayBall play;
        return play.choose(ball, ball, .4, field, {receiver}, {o.position}, false, {}, false,
                           [] { return Kick{}; }, false, [&](const Mate& m) {
                               return passDelivery(ball, m.position, m.position, field, scene.opponents, .30,
                                                   false, false, true, scene.bodies, m.id);
                           }, &scene.opponents, risks);
    };
    const auto rated = ordinary(scene.risks), clear = ordinary({});
    require(rated.receiver == 2 && rated.pass.rating > 0. && rated.pass.rating < clear.pass.rating,
            "open play scores a nearby suspected teammate without treating it as an interceptor");
    const Point body{1.9, 0.};
    const auto delivery = [&](int id) {
        set_play::RestartObstacles restart;
        restart.observeRobot(body, .19, false, Shirt::own, {id});
        return passDelivery(ball, receiver.position, receiver.position, field, restart.opponents, .30,
                            false, false, true, restart.bodies, receiver.id);
    };
    require(delivery(2).valid() && delivery(3).reject == PassReject::laneBlocked,
            "only the confirmed receiver may ignore its own body on a throw-in or corner");
    r.mate.communicationAge = .51;
    require(decide().rival(o.shirt), "expired radio must revoke a weak match");
    r.mate.communicationAge = .10;
    o.position.y = 1.30;
    for (int i = 0; i < 3; ++i) {
        o.stamp += .1;
        require(decide().rival(o.shirt), "a static unknown near a planned receiver remains dangerous");
    }
    o.odom.x = .18;
    o.stamp += .10;
    require(decide().suspected == 2, "consistent motion can explain a larger localization discrepancy");
    auto other = r;
    other.mate.id = 3;
    require(associate({o}, {r, other}, 0.).front().rival(o.shirt), "two nearby radio IDs are ambiguous");
    Observation second{o.position, {}, o.stamp, .02, .09, Shirt::unknown, 0, false, o.role, b};
    const auto conflict = associate({o, second}, {r}, 0.);
    require(conflict[0].rival(o.shirt) && conflict[1].rival(second.shirt),
            "two tracks cannot both inherit one player's identity");
    o.shirt = Shirt::own;
    o.fused = 2;
    require(decide().teammate == 2, "the existing unique fused identity takes priority");
    o.fused = 0;
    o.shirt = Shirt::unknown;
    o.stamp += .24;
    require(decide().teammate == 2, "keep the ID briefly when color is lost");
    o.stamp += .25;
    require(!decide().teammate, "a held ID expires relative to the last confirmed frame");
    o.position.y = 1.61;
    o.shirt = Shirt::own;
    for (int i = 0; i < 3; ++i) {
        o.stamp += .1;
        require(!decide().teammate, "a distant own shirt cannot acquire a receiver ID by proximity");
    }
}

void testGoalKickDefense() {
    using namespace bhuman_play_ball;
    const Field field{7., 4.5, 2.6, 1., 3., 1.5, 2.1};
    const set_play::Pitch pitch{7., 4.5, 4., 3., 6., 2., 4.9, 1.3, 1.5};
    const auto search = [&](Point ball, Mate mate, const set_play::RestartObstacles& scene) {
        return searchDelivery(ball, mate, field, {mate}, scene.opponents, scene.bodies, .30, false, true,
                              nullptr, 0., true, scene.risks);
    };
    // Two 2v0 goal kicks on Dec 14. Only a real defender at the mirrored
    // position may rule out all of the midfielder's reachable targets.
    for (const auto& [ball, receiver] : std::vector<std::pair<Point, Point>>{{{-5.91, 2.09}, {-.45, -1.22}},
                                                                             {{-6.07, 1.86}, {-.84, -.66}}}) {
        const Mate mate{2, receiver, false};
        const Point observer{ball.x - .4, ball.y};
        const auto wall = set_play::opponentWall(set_play::Kind::goalKick,ball, pitch);
        set_play::RestartObstacles scene;
        scene.bodies.push_back({receiver, .34, 0., mate.id});
        scene.observeRobot(receiver, .19, false, Shirt::own, {2}, observer, &wall);
        scene.addOccludedWallRisk(wall);
        const auto offer = search(ball, mate, scene);
        require(scene.opponents.empty() && scene.risks.empty() && offer.valid(),
                "a predicted wall alone cannot block the 2v0 outlet");
        const auto recheck = [&] {
            return passDelivery(ball, offer.target, receiver, field, scene.opponents, .30, false, true, true,
                                scene.bodies, mate.id, kick_distance::nativeSpeedForLength(offer.length));
        };
        require(recheck().valid(), "the agreed goal kick must survive the pre-kick check");
        scene.observeRobot(wall, .19, false, Shirt::opponent, {2}, observer, &wall);
        require(!search(ball, mate, scene).valid() && recheck().reject == PassReject::targetLost,
                "a visible rival overrides teammate proximity during search and pre-kick recheck");
        scene.rememberOpponent(wall, 800., 4);
        require(scene.risks.empty(), "reacquiring a rival must retire its duplicate risk");
    }

    const Point ball{-6., 0.}, observer{-6.4, 0.}, receiver{-2., 0.};
    const Mate mate{2, receiver, false};
    const auto wall = set_play::opponentWall(set_play::Kind::goalKick,ball, pitch);
    set_play::RestartObstacles hidden;
    for (const auto p : {Point{-4., .35}, Point{-1., 0.}, Point{-6.8, 0.}})
        hidden.observeRobot(p, .19, false, Shirt::own, {2}, observer, &wall);
    hidden.observeRobot({-4., 0.}, .19, true, Shirt::own, {2}, observer, &wall);
    require(!hidden.wallOccluded, "a side, distant, rear or fallen robot cannot establish wall occlusion");
    hidden.observeRobot({-4., 0.}, .19, false, Shirt::own, {2}, observer, &wall);
    hidden.bodies.push_back({{-4., 0.}, .34, 0., 3});
    auto visible = hidden;
    visible.observeRobot(wall, .19, false, Shirt::opponent, {}, observer, &wall);
    visible.addOccludedWallRisk(wall);
    require(visible.risks.empty() && !search(ball, mate, visible).valid(),
            "a visible defender supersedes the occlusion estimate");
    hidden.addOccludedWallRisk(wall);
    require(hidden.wallOccluded && hidden.opponents.empty() && search(ball, mate, hidden).valid() &&
                passConfidence(ball, receiver, hidden.risks) == .88 &&
                passConfidence(ball, {-5., 3.}, hidden.risks) == 1.,
            "a hidden pressing position reduces only nearby pass scores and never vetoes the pass");
    hidden.rememberOpponent(wall, 800., 4);
    require(hidden.risks.size() == 2 &&
                passConfidence(ball, receiver, hidden.risks) == 1. - hidden.risks.back().penalty,
            "a remembered rival and occlusion on the same lane must not stack penalties");
    set_play::RestartObstacles unknown;
    unknown.observeRobot(receiver, .19, false, Shirt::unknown, {2}, observer, &wall);
    require(unknown.opponents.empty(), "an unclassified receiver must not race itself");
    unknown.observeRobot(wall, .19, false, Shirt::unknown, {}, observer, &wall);
    require(!search(ball, mate, unknown).valid(), "an unclassified robot away from teammates can intercept");
    set_play::RestartObstacles unmatched;
    unmatched.observeRobot({-4., 0.}, .19, false, Shirt::own, {}, observer, &wall);
    require(unmatched.opponents.empty() &&
                passDelivery(ball, receiver, receiver, field, {}, .30, false, true, true, unmatched.bodies)
                        .reject == PassReject::laneBlocked,
            "an unassigned teammate can physically block the lane without racing the receiver");

    const auto memory = [&](double ageMs, unsigned sightings) {
        set_play::RestartObstacles scene;
        scene.rememberOpponent(receiver, ageMs, sightings);
        return scene;
    };
    const auto recent = memory(600., 3), fading = memory(1600., 3);
    const auto alternate = search(ball, mate, recent);
    require(!search(ball, mate, memory(550., 3)).valid() && alternate.valid() &&
                distance(alternate.target, receiver) > .3 &&
                passConfidence(ball, receiver, recent.risks) < passConfidence(ball, receiver, fading.risks) &&
                passConfidence(ball, receiver, fading.risks) < 1.,
            "bridge brief losses, then prefer a safer target as the remembered risk fades");
    const auto expired = memory(2200., 3);
    require(memory(850., 2).risks.empty() && expired.risks.empty() && memory(-1., 3).opponents.empty() &&
                distance(search(ball, mate, expired).target, receiver) < .01,
            "expired and future sightings cannot influence a new pass");
}

void testOutlet() {
    const bhuman_play_ball::Field ownEnd{7.,4.5,2.6,.95,2.5,.75};
    require(!bhuman_play_ball::passDelivery({-6.,0.},{-2.,0.},{-2.,0.},ownEnd,{{-4.,.50}},.95).valid() &&
        bhuman_play_ball::passDelivery({-6.,0.},{-2.,0.},{-2.,0.},ownEnd,{{-3.8,3.8}},.95).race>.80,
        "a defender able to step into an open lane makes a home-third pass unsafe");
    using namespace bhuman_play_ball;
    const set_play::Pitch fullPitch{7.,4.5,4.5,1.5,6.,2.,4.9,1.245,.75};
    const Point goalBall{-6.01,-2.01}, riskyTarget{-3.,-.625};
    const auto wall=set_play::opponentWall(set_play::Kind::goalKick,goalBall,fullPitch);
    const auto mirror=set_play::opponentWall(set_play::Kind::goalKick,{goalBall.x,-goalBall.y},fullPitch);
    require(distance(wall,{-2.854,-1.413})<.05 && distance(mirror,{wall.x,-wall.y})<1e-6,
        "the occlusion check mirrors the opponent's wall position");
    require(passDelivery(goalBall,riskyTarget,riskyTarget,ownEnd,{},.95,false,true,true).valid() &&
        !passDelivery(goalBall,riskyTarget,riskyTarget,ownEnd,{wall},.95,false,true,true).valid() &&
        passDelivery(goalBall,{-4.25,-3.75},{-4.25,-3.75},ownEnd,{wall},.95,false,true,true).valid(),
        "an observed defender rules out the exposed 0:3 outlet but leaves a safe wide pass");
    const Point keeperBall{-5.5,-2.06};
    const auto goalSide=duelKick(keeperBall,{-5.45,-1.8},-2.2,ownEnd,{}, {},nullptr);
    const auto protection=duelKick(keeperBall,{-5.45,-1.8},-2.2,ownEnd,{}, {},nullptr,nullptr,{},nullptr,true);
    require(duelPriority(goalSide)==0 && duelPriority(protection)!=0 &&
        (std::string_view(protection.action)=="duel_block" ||
            safeDefensiveRay(keeperBall,bearing(keeperBall,protection.target),ownEnd)),
        "a remote scoring sector cannot supersede protective play near our own goal");
    require(protectOwnEnd({-3.44,.81},ownEnd,false,true) &&
        !protectOwnEnd({-3.44,.81},ownEnd,false,false) &&
        !protectOwnEnd({1.,.5},ownEnd,false,true),
        "protect a just-received or contested ball deep in defense, preserve attacking choices");
    // Blue #3 actually stopped this goal kick before a 2.35 m/s request
    // along +81 degrees went out. Meter the unreceived second touch, not
    // the successful restart pass. The motor input uses native length units.
    for (double side:{-1.,1.}) {
        const Point trapped{-4.81,side*1.53};
        const auto cleared=[&](double yaw,double decay,const std::vector<Obstacle>& blockers) {
            return defensiveClear(trapped,yaw*side,ownEnd,blockers,NAN,true,{decay});
        };
        const auto kick=cleared(2.75,.95,{});
        const double heading=bearing(trapped,kick.target), speed=kick_distance::nativeSpeedForLength(kick.length);
        require(!kick.strong && std::string_view(kick.action)=="defensive_clear" &&
            safeDefensiveRay(trapped,heading,ownEnd) && speed>=1.20 && speed<2. &&
            inside(polar(trapped,2.*speed*speed/(2.*.95),heading),ownEnd),
            "face-away receiver can clear without budgeting a full-power rollout through touch");
        const auto moreRoom=cleared(2.65,.95,{});
        require(std::abs(bearing(trapped,moreRoom.target))<std::abs(heading)-10.*degree,
            "when reachable in the pressure turn limit, prefer the longer upfield escape");
        const auto straight=cleared(0.,.30,{});
        require(std::abs(bearing(trapped,straight.target))<.1 &&
            std::abs(kick_distance::nativeSpeedForLength(straight.length)-2.35)<1e-6 &&
            kick_distance::nativeSpeedForLength(cleared(2.75,.30,{}).length)<speed,
            "open upfield retains decisive clearance speed; touchline uses the actual carpet setting");
        const std::vector<Obstacle> inWay{{{trapped.x+.13,trapped.y+side*.20},.60}};
        const auto blocked=defensiveClear(trapped,2.75*side,ownEnd,inWay,NAN,true,{.95,.24});
        const auto crowded=[&](double depth) {
            const std::vector<Obstacle> opponent{{{trapped.x+depth,trapped.y},.36}};
            return defensiveClear(trapped,2.75*side,ownEnd,opponent,NAN,true,{.95,depth});
        };
        const auto pressed=crowded(.65), closing=crowded(1.25);
        // After receiving from behind, every safe ray can initially exceed
        // 105 degrees. Only actual nearby pressure should forbid the turn.
        const auto facingPasser=[&](double opponentDistance) {
            return defensiveClear(trapped,-171.*degree*side,ownEnd,{},NAN,true,{.95,opponentDistance});
        };
        require(std::string_view(facingPasser(1.85).action)=="defensive_clear" &&
                std::string_view(facingPasser(.65).action)=="duel_block",
                "a back-facing receiver can start a legal turn unless the challenger is already close");
        require(std::string_view(pressed.action)=="defensive_clear" &&
            std::abs(kick_distance::nativeSpeedForLength(pressed.length)-2.35)<1e-6 &&
            kick_distance::nativeSpeedForLength(closing.length)>speed &&
            kick_distance::nativeSpeedForLength(closing.length)<2.35,
            "when an opponent can take the next touch, restore a firm legal clearance progressively");
        require(std::string_view(blocked.action)=="duel_block",
            "the rollout budget does not authorize kicking through a nearby defender");
    }
    const Point liveBall{0.,.18}, oldTarget{3.,0.};
    const auto fixedRay=pass_plan::translatedPassTarget({},oldTarget,liveBall);
    const std::vector<Obstacle> lateBlocker{{{.70,.507},.32}};
    require(passDelivery(liveBall,oldTarget,oldTarget,ownEnd,{},.95,false,false,true,lateBlocker).valid() &&
        passDelivery(liveBall,fixedRay,oldTarget,ownEnd,{},.95,false,false,true,lateBlocker).reject==PassReject::departureBlocked,
        "recheck the actual locked heading from the current ball, so a newly blocked lane cancels the final step");
    const auto shortExit=passDelivery({},{4.,0.},{4.,0.},ownEnd,{{.55,.42}},.95,true);
    require(shortExit.reject==PassReject::departureRace && shortExit.exitMargin<0.,
        "an opponent outside the geometric ray can still reach a slow first metre");
    const auto nearBody=passDelivery({},{4.,0.},{4.,0.},ownEnd,{{.25,.20}},.95,true);
    require(nearBody.reject==PassReject::departureBlocked,
        "a body in the first metre is distinguished from a later interception race");
    const auto lateDelivery=passDelivery({},{6.8,0.},{6.8,0.},ownEnd,{},.95);
    require(lateDelivery.reject==PassReject::receiverLate,
        "a clipped rollout still requires the teammate to reach its new endpoint");
    const auto carpet=passDelivery({},{4.,0.},{4.,0.},ownEnd,{},.30);
    const auto simulator=passDelivery({},{4.,0.},{4.,0.},ownEnd,{},.95);
    require(carpet.valid() && simulator.valid() && carpet.speed+.6<simulator.speed,
        "the same physical distance must not inherit the simulated carpet kick strength");
    const Mate teammate{3,{4.,0.},false};
    const auto shifted=searchDelivery({},teammate,ownEnd,{teammate},{{.55,.42}},{},.95,true);
    require(shifted.valid() && shifted.target.y<-.12 &&
        team_play::coordinate(shifted.target.y)/8.==shifted.target.y,
        "search the far side of the first-metre interceptor and rate the exact radio target");
    const Mate farMate{4,{5.7,0.},false};
    const auto beforeBody=searchDelivery({},farMate,ownEnd,{farMate},{},{{{5.35,0.},.36}},.95,false);
    require(beforeBody.valid() && beforeBody.target.x<5.15,
        "an obstacle beyond the clipped segment does not invalidate the executable pass");
    PlayBall choose;
    const auto selection=choose.choose({},{},.42,ownEnd,{farMate,teammate},{},false,{1.,0.},true,
        [] { return Kick{}; },false,[&](const Mate& m) {
            return m.id==farMate.id?lateDelivery:shifted;
        });
    require(selection.receiver==teammate.id,
        "a tactically tempting but unreachable teammate does not prune a viable alternative");
    const std::vector<std::pair<int,PassDelivery>> blockedOutlets{{teammate.id,shortExit}};
    const auto safeFallback=duelKick({},{-.3,0.},0.,ownEnd,{{{1.,0.},.36}},{1.,.6},
        &teammate,nullptr,{teammate},&blockedOutlets);
    require(duelPriority(safeFallback)!=1 && safeFallback.receiver==0,
        "Zweikampf does not turn a rejected outlet into an unannounced pass");
    // Match 7:5, near t=869.86: the blue carrier was sending a lateral/backward
    // outlet about one metre away while three teammates converged.
    const Point crowdedBall{-.46,-.15}, backOutlet{-1.375,-.50};
    const Point crowdedRobot{-.20,-.12};
    const Mate nearbyMate{5,backOutlet,false};
    const std::vector<Obstacle> crowdBlockers{{{.55,0.},.36}};
    const auto shortDelivery=passDelivery(crowdedBall,backOutlet,backOutlet,ownEnd,{},.95,true);
    require(shortDelivery.valid(),"the old short addressed outlet passed transport feasibility");
    const auto cannotClear=[] { return Kick{}; };
    const auto nominalDelivery=[&](const Mate& mate) {
        return passDelivery(crowdedBall,mate.position,mate.position,ownEnd,{},.30);
    };
    PlayBall regular;
    const auto nearby=regular.choose(crowdedBall,crowdedBall,.22,ownEnd,{nearbyMate},{},false,
        {1.,0.},false,cannotClear,false,nominalDelivery);
    require(nearby.receiver==0 && nearby.candidates.size()==1 &&
        std::string_view(nearby.candidates[0].state)=="range",
        "ordinary pass must use native nominal distance, even if the short delivery can roll");
    const Mate longMate{4,{5.,0.},false};
    const Point longBall{-3.,0.};
    const auto longer=regular.choose(longBall,longBall,.4,ownEnd,{longMate},{},false,
        {-2.,0.},false,cannotClear,false,[&](const Mate& mate) {
            return passDelivery(longBall,mate.position,mate.position,ownEnd,{},.30);
        });
    require(longer.receiver==4 && longer.candidates.front().range>7.,
        "a viable carpet pass beyond the old arbitrary seven-metre limit is still considered");
    const std::vector<std::pair<int,PassDelivery>> shortOutlets{{5,shortDelivery}};
    const auto contested=duelKick(crowdedBall,crowdedRobot,0.,ownEnd,crowdBlockers,{1.,.6},nullptr,
        nullptr,{nearbyMate},&shortOutlets);
    require(duelPriority(contested)==2 && contested.receiver==0,
        "an executable short back kick is not a native rated duel outlet");
    const Mate advancedMate{5,{2.5,3.2},false};
    const auto viableDelivery=passDelivery(crowdedBall,advancedMate.position,advancedMate.position,
        ownEnd,{},.30,true);
    const std::vector<std::pair<int,PassDelivery>> advancedOutlets{{5,viableDelivery}};
    const auto advanced=duelKick(crowdedBall,crowdedRobot,0.,ownEnd,crowdBlockers,{1.,.6},nullptr,
        nullptr,{advancedMate},&advancedOutlets);
    require(duelPriority(advanced)==1 && advanced.receiver==5,
        "a viable forward endpoint rated for a specific teammate retains priority over clearance");
    using Walk=pass_plan::WalkIntent;
    const pass_plan::WalkLimits limits{2.,1.5,1.8};
    const auto turned=pass_plan::focusWalk(0.,2.,2.6,Walk::receive,limits);
    const auto ready=pass_plan::focusWalk(0.,2.,0.,Walk::receive,limits);
    const auto receive=pass_plan::focusWalk(4.,2.,0.,Walk::receive,limits);
    const auto nearReceive=pass_plan::focusWalk(0.,2.,0.,Walk::receive,limits,.52);
    const auto keeperSide=pass_plan::focusWalk(0.,1.3,0.,Walk::keeperGuard,limits);
    require(turned.yaw>1.5 && turned.vy<.11 && ready.yaw==0. && ready.vy>.95 &&
        std::hypot(receive.vx,receive.vy)<=1.+1e-9 && nearReceive.vy<=.54 && keeperSide.vy>.80,
        "turn toward the ball first and then move sideways without turning toward the destination");
    const auto longWalk=pass_plan::focusWalk(3.,0.,0.,Walk::position,limits,3.);
    const auto across=pass_plan::focusWalk(0.,3.,0.,Walk::position,limits,3.);
    const auto shortWalk=pass_plan::focusWalk(.22,0.,0.,Walk::position,limits,3.);
    const auto nearBall=pass_plan::focusWalk(3.,0.,0.,Walk::position,limits,.6);
    const auto turning=pass_plan::focusWalk(3.,1.5,1.4,Walk::position,limits,3.);
    const auto limited=pass_plan::focusWalk(3.,1.5,0.,Walk::position,{.7,.4,.8},3.);
    require(longWalk.vx>1.95 && across.vy>1.45 && shortWalk.vx<.35 && nearBall.vx<=.80 &&
        std::abs(turning.vx-2.*turning.vy)<1e-9 && std::hypot(turning.vx,turning.vy)<1. &&
        limited.vx<=.7 && limited.vy<=.4,
        "clear distant roles reach configured axis limits and brake near the ball, near arrival or on turns");
    const bhuman_play_ball::Field field{7.,4.5,2.6,.6,3.,.75};
    using bhuman_play_ball::Shirt;
    using bhuman_play_ball::shirt;
    require(shirt("blue",{0,4},{1,3})==Shirt::own && shirt("magenta",{0,4},{1,3})==Shirt::opponent &&
        shirt("black",{0,3},{1,3})==Shirt::unknown && shirt("",{0,4},{1,3})==Shirt::unknown,
        "use unambiguous field and keeper colors when the camera knows them");
    bhuman_play_ball::PlayBall chooser;
    using Mate=bhuman_play_ball::Mate;
    const std::vector<Mate> mates{{2,{-2.,-.7},false},{3,{1.,1.},false},{4,{3.,2.},true}};
    const auto noClear=[] { return bhuman_play_ball::Kick{}; };
    const auto nominate=[&](bhuman_play_ball::PlayBall& play,std::vector<Mate> candidates,double opponentY) {
        return play.choose({-4.,0.},{-4.,0.},.65,field,candidates,{{2.,opponentY}},true,{-3.,0.},false,noClear);
    };
    const auto choice=nominate(chooser,mates,0.);
    require(choice.receiver==3,"PlayBall scores a legal pass and excludes short outlets and keepers");
    require(nominate(chooser,{{2,{-2.,0.},false}},0.).receiver==0,
        "a departed receiver is not remembered");
    chooser={};
    require(nominate(chooser,mates,0.).receiver==3 && nominate(chooser,mates,-.5).receiver==0,
        "a pass rejected by the next rating is not retained by a blue-only timer");
    using Choice=bhuman_play_ball::Choice;
    unsigned clearChecks=0;
    const auto clearTarget=[&] {
        ++clearChecks;
        return bhuman_play_ball::Kick{{1.,2.},5.,.7,false,"clear"};
    };
    const auto shoot=chooser.choose({5.,0.},{5.,0.},.5,field,{}, {},true,{5.5,0.},false,clearTarget);
    require(shoot.action==Choice::shoot && shoot.directShotPriority && clearChecks==0,
        "a clear direct shot above the native threshold wins before clearance");
    const auto clearAction=chooser.choose({-6.,0.},{-6.,0.},.5,field,{}, {},false,{-5.5,0.},true,clearTarget);
    require(clearAction.action==Choice::clear && clearChecks==1 && chooser.clearBias==.05,
        "the native terminal clear branch applies only after shot and pass selection");
    require(std::abs(kick_distance::speedForLength(pass_plan::kickLength({0.,0.},{5.,0.},{5.,0.}),.30)-3.)<1e-9 &&
        kick_distance::speedForLength(pass_plan::kickLength({0.,0.},{8.,0.},{8.,0.}),.30)==3.4,
        "5m direct pass requests 3m/s; long direct pass caps at 3.4m/s");
    require(pass_plan::rollingOnRoute({0.,-2.},{.1,2.},{.08,-.5},{.06,1.2}) &&
        !pass_plan::rollingOnRoute({0.,-2.},{.1,2.},{.08,-.5},{.06,-1.2}) &&
        !pass_plan::rollingOnRoute({0.,-2.},{.1,2.},{.08,3.6},{.06,1.2}),
        "only a ball still moving toward the receiver reserves a lateral pass");
    require(pass_plan::collectableStop({-4.8,-1.2},{.25,-1.25},{-1.3,.3},{.12,.08},{.0,-1.0}) &&
        !pass_plan::collectableStop({-4.8,-1.2},{.25,-1.25},{-4.6,-1.2},{.12,.08},{-3.9,-1.0}),
        "a receiver can keep collecting an underhit pass without mistaking a failed launch for a pass");
    pass_plan::LaunchEvidence evidence;
    using Departure=pass_plan::Departure;
    require(evidence.observe(Departure::offRoute,1.)==Departure::still &&
        evidence.observe(Departure::offRoute,1.)==Departure::still &&
        evidence.observe(Departure::onRoute,1.1)==Departure::still &&
        evidence.observe(Departure::onRoute,1.16)==Departure::onRoute,
        "fresh consecutive frames confirm a launch rather than one mismatched field-ball sample");
    pass_plan::LaunchEvidence late;
    require(pass_plan::observeLaunch(late,{},{5.,0.},{.52,.1},{},2.)==Departure::still &&
        pass_plan::observeLaunch(late,{},{5.,0.},{.57,.1},{1.4,.1},2.08)==Departure::still &&
        pass_plan::observeLaunch(late,{},{5.,0.},{.66,.1},{1.4,.1},2.14)==Departure::onRoute,
        "camera frames after a command switch confirm an actual launch, not a pose jump");
    const auto shortLine=pass_plan::receiveLine({5.,0.},M_PI,{2.2,.12},{.4,0.});
    require(shortLine.aligned() && !pass_plan::receiveLine({5.,0.},M_PI,{2.2,1.8},{.4,0.}).aligned() &&
        !pass_plan::receiveLine({5.,0.},M_PI,{5.1,.05},{.4,0.}).aligned(),
        "only a ball ahead on the actual pass line can be collected after it stops");
    const auto open=bhuman_play_ball::evaluate({0.,0.},{5.,0.},3,field,{},{});
    const auto closing=bhuman_play_ball::evaluate({0.,0.},{5.,0.},3,field,{},{{3.,0.}});
    const team_play::Point advertised{5.,.15};
    const auto live=bhuman_play_ball::evaluate({0.,0.},{5.1,.10},3,field,{}, {},false,&advertised);
    const auto noLongerFree=bhuman_play_ball::evaluate({0.,0.},{5.1,.10},3,field,{}, {{3.,0.}},false,&advertised);
    require(live.retained && std::abs(live.target.y-.15)<1e-9 && !noLongerFree.retained,
        "the announced open-play point survives small updates only while its lane is open");
    require(open.free && open.rating>.9 && closing.free && std::abs(closing.target.y)>.7 &&
        closing.rating<open.rating, "pass sectors shift around a blocker and rate the remaining clearance");
    const auto longShot=bhuman_play_ball::shot({1.,0.},field,{},true);
    const auto closedShot=bhuman_play_ball::shot({1.,0.},field,{{{1.9,0.},.36}},true);
    require(longShot.strong && longShot.rating>0. && closedShot.rating<0.,
        "an open goal sector allows a strong shot; a close defender closes that sector");
    const team_play::Point mouth{-6.70,-1.15};
    const auto clear=bhuman_play_ball::ownGoalClear(mouth,{-6.53,-.91},-2.56,field,{});
    require(bhuman_play_ball::ownGoalMouth(mouth,field) && !bhuman_play_ball::ownGoalMouth({-5.70,-.46},field) &&
        clear.target.x>mouth.x &&
        clear.justHit && !clear.strong && kick_distance::speedForLength(clear.length,.3)==3.4,
        "a keeper facing its own goal clears outside the near post rather than executing a normal pass");
    const auto central=bhuman_play_ball::shot({1.,.40},field,{},true);
    require(std::abs(central.target.y)<.02 && central.strong && !central.justHit,
        "when the goal centre is safely inside the opening the shooter aims at it");
    // Blue 4 switched shot -> short clearance -> shot on a slow ball at
    // (0.39,-1.11). Exercise a blocked centre with a genuinely playable
    // side, and then close the full mouth. Obstacles are synthetic.
    {
        using namespace bhuman_play_ball;
        const Point b{.39,-1.11};
        const double centre=bearing(b,{field.x,0.});
        for (const int side:{-1,1}) {
            const std::vector<Obstacle> lateral{{polar(b,.24,centre+side*86.*degree),.36}};
            require(!clearGoalRay(b,centre,field,lateral),"the centre ray crosses the near body");
            const auto aimed=duelShot(b,field,lateral,{1.,0.});
            const double heading=bearing(b,aimed.target);
            require(aimed.strong && std::string_view(aimed.action)=="duel_shot" &&
                side*(heading-centre)<0. && clearGoalRay(b,heading,field,lateral),
                "keep full shot power by using the open side of a contested goal");
            const std::vector<Obstacle> closed{{polar(b,.24,centre),.36}};
            require(duelShot(b,field,closed,{1.,0.}).rating<0. && !clearGoalRay(b,heading,field,closed),
                "a body covering the full mouth never produces a shot");
            DuelPose before;
            before.update(aimed,0,b,12.,true);
            Kick clearance{polar(b,2.,-1.),2.,.2,false,"duel_clear",true};
            require(before.update(clearance,0,b,12.02,false,clearGoalRay(b,heading,field,lateral)).strong &&
                !before.update(clearance,0,b,12.04,false,clearGoalRay(b,heading,field,closed)).strong,
                "shot persistence handles a scoring dip but yields on the first blocked ray");
        }
        require(!clearGoalRay(b,centre,field,{{b,.36}}) && !clearGoalRay(b,centre+.6,field,{}),
            "an unresolved overlap or a direction outside the posts cannot be held");
    }
    const auto pressure=bhuman_play_ball::duelKick({0.,0.},{-.6,0.},0.,field,
        {{{2.,0.},.36}},{1.,.6},nullptr);
    require(pressure.rating>=0. && pressure.justHit &&
        (pressure.strong || std::abs(pressure.target.y)>.3),
        "pressure searches another shooting or clearance ray instead of kicking into the blocker");
    const bhuman_play_ball::Mate duelMate{4,{4.,0.},false};
    const std::vector<bhuman_play_ball::Obstacle> duelBlockers{{{1.,0.},.36}};
    const auto blockedPass=bhuman_play_ball::evaluate({},{4.,0.},4,field,{},{{1.,0.}});
    const auto duelPass=bhuman_play_ball::duelKick({},{-.25,0.},0.,field,duelBlockers,
        {1.,.6},&duelMate);
    require(!blockedPass.free && std::string_view(duelPass.action)=="duel_pass" &&
        bhuman_play_ball::duelLane({},bhuman_play_ball::bearing({},duelPass.target),field,duelBlockers)>=duelPass.length &&
        std::abs(duelPass.target.y)>.6,
        "the duel searches its own playable ranges around a blocker of the regular pass");
    require(bhuman_play_ball::duelLane({},0.,field,{{{3.95,0.},.36,0.,0}},4)<4. &&
        bhuman_play_ball::duelLane({},0.,field,{{{3.95,0.},.36,0.,4}},4)==field.x,
        "skip an observed receiver by identity without dropping an opponent standing close to them");
    const auto overlapping=bhuman_play_ball::duelObstacles({},0.,.05,{{{-.03,.02},.36}});
    require(bhuman_play_ball::duelLane({},0.,field,overlapping)<.5 &&
        bhuman_play_ball::duelLane({},180.*bhuman_play_ball::degree,field,overlapping)>5.,
        "the near-ball correction blocks the contested forward ray, not the ray away from the opponent");
    bhuman_play_ball::DuelPose duelPose;
    require(std::string_view(duelPose.update(duelPass,4,{},1.,true).action)=="duel_pass" &&
        std::string_view(duelPose.update(pressure,0,{.03,0.},1.05,true).action)=="duel_pass" &&
        std::string_view(duelPose.update(pressure,0,{.03,0.},1.101,true).action)==pressure.action &&
        std::string_view(duelPose.update({{1.,.6},.75,0.,false,"duel_dribble",true},
            0,{.03,0.},1.291,false).action)==pressure.action,
        "keep a higher priority duel action across brief changes and an empty search");
    duelPose={};
    duelPose.update(duelPass,4,{},2.,true);
    require(std::string_view(duelPose.update(pressure,0,{},2.05,false).action)==pressure.action,
        "the continuity window cannot prolong a pass to an unavailable teammate");
    bhuman_play_ball::DuelPassRequest duelRequest;
    require(!duelRequest.accept(4,1.,3.1,.1,.35) &&
        !duelRequest.accept(4,1.2,3.1,3.05,.9) &&
        duelRequest.accept(4,3.01,3.1,3.05,.9) &&
        !duelRequest.accept(4,4.,3.1,.1,.35) &&
        duelRequest.accept(3,4.1,.1,.0,.35) &&
        !duelRequest.accept(4,4.2,3.1,3.05,.9),
        "a close back pass waits two seconds for reconsideration, but a different target remains eligible");
    const auto kickoff=pass_plan::kickoffTarget({7.,4.5},{{2.,0.},{2.,.8}});
    require(kickoff.y<-.7 && team_play::distance({},kickoff)>4.,
        "kickoff opens away from the central blocker rather than tapping ahead");

}
}

void testClearanceDeparture() {
    using namespace bhuman_play_ball;
    const Field f{7.,4.5,2.6,1.,3.,1.5};
    // At t=406.953 the tap went almost straight past a defender already
    // within one lateral step. The defender made the next touch 0.24 s later.
    for (double side : {-1.,1.}) {
        const Point ball{-1.64,-2.93*side}, robot{-2.12,-2.75*side};
        const Obstacle rival{{-1.032,-2.531*side},.36,.04,0};
        const Obstacle mate{{-.985,-.276*side},.36,.04,5};
        const std::vector<Obstacle> players{rival,mate};
        const auto kick=duelKick(ball,robot,.113*side,f,players,{},nullptr,nullptr,{},nullptr,false,{.95,.73});
        const auto heading=bearing(ball,kick.target);
        require(std::string_view(kick.action)=="duel_clear" && !kick.strong &&
            clearanceExitRisk(ball,heading,kick.length,.95,players)<.25 &&
            clearanceExitRisk(ball,6.5*degree*side,kick.length,.95,players)>.75,
            "keep the geometric clearance off the defender's reachable first step");
    }
    require(clearanceExitRisk({},0.,4.,.95,{{{-.2,.05},.36,.03,0},{{.6,.29},.36,.50,0},
        {{.6,.29},.36,.03,3},{{2.,.27},.36,.03,0}})==0.,
        "a rear, stale, friendly or distant obstacle cannot inflate the local clearance cost");
    const auto shot=duelKick({3.,0.},{2.8,0.},0.,f,{{{3.3,.7},.36,.02,0}},{},nullptr);
    require(shot.strong && std::string_view(shot.action)=="duel_shot",
        "a rival beside an open goal line never turns its shot into a clearance");
}

void testPressuredKick() {
    using namespace bhuman_play_ball;
    const Field f{7.,4.5,2.6,1.,3.,1.5};
    const Point robot{-.25,0.};
    const auto contest=[&](const std::vector<Obstacle>& bodies,const DuelPose* old=nullptr,bool defense=false) {
        return duelKick({},robot,0.,f,bodies,{1.,0.},nullptr,old,{},nullptr,defense,{.10,.20});
    };
    const std::vector<Obstacle> front{{{.20,0.},.36,.04}};
    const auto first=contest(front);
    const double heading=bearing({},first.target);
    const double speed=kick_distance::nativeSpeedForLength(first.length);
    require(std::string_view(first.action)=="duel_steal" && !first.strong && first.justHit &&
            std::abs(heading)<=95.*degree && std::abs(heading)>90.*degree &&
            std::abs(speed*speed/(2.*.10)-distance({},first.target))<1e-6 &&
            duelLane({},heading,f,front)>=distance({},first.target),
            "under frontal pressure choose a playable side and encode its travel using the carpet");
    DuelPose old;
    old.update(first,0,{},1.,false);
    for (double y : {-.01,.001,-.001,.01}) {
        const std::vector<Obstacle> shifted{{{.20,y},.36,.04}};
        const auto next=contest(shifted,&old);
        require(clearanceOpen(old,{},0.,f,shifted,false) &&
                std::abs(team_play::angle(bearing({},next.target)-heading))<5.*degree,
                "one centimetre of challenger jitter must not reverse a free side kick");
    }
    auto marked=front;
    marked.push_back({polar({},.8,heading),.36,.05,2});
    const auto escape=contest(marked,&old);
    require(!clearanceOpen(old,{},0.,f,marked,false) &&
            std::string_view(escape.action)=="duel_steal" && first.target.y*escape.target.y<0. &&
            old.update(escape,0,{},1.01,false,false,false,true).target.y==escape.target.y,
            "when a teammate enters the exit switch at once, even during the hold");
    require(duelPriority(contest({{{0.,0.},.36}}))==3 &&
            std::string_view(contest(front,nullptr,true).action)!="duel_steal" &&
            !clearanceOpen(old,{},0.,f,front,true),
            "a pinned ball or own-end emergency cannot force a side kick");
    const auto block=duelBlock({},f);
    require(duelPriority(old.update(block,0,{},1.10,false,false,false,true))==3 &&
            duelPriority(old.update(first,0,{},1.15,false,false,false,true))==3 &&
            duelPriority(old.update(first,0,{},1.17,false,false,false,true))==2,
            "a real block takes effect now and a recovered exit survives one short camera interval");
    for (const auto& body : std::vector<Obstacle>{{{.2,0.},.36,.4},{{.2,0.},.36,.1,3}})
        require(duelSteal({},robot,0.,f,{body},heading,{.10,.20}).rating<0.,
                "only a fresh challenger can trigger stealing");

    // Blue 2, 1798203457.6165. A centimetre of lateral error crosses the
    // 30 cm obstacle correction threshold. The old shot was over 9 m away.
    const Point pose{-2.65228,.82192};
    const double yaw=.853276;
    const auto fieldPoint=[&](double x,double y) {
        return polar(pose,std::hypot(x,y),yaw+std::atan2(y,x));
    };
    const std::vector<Obstacle> observed{{fieldPoint(.39,-.24),.36},{fieldPoint(3.,-4.04),.36}};
    const auto measured=[&](double y,double now) {
        const auto b=fieldPoint(.65,y);
        const auto bodies=duelFootprints(b,yaw,.06,observed);
        const auto next=duelKick(b,pose,yaw,f,bodies,{},nullptr,&old,{},nullptr,false,
                                 {.10,distance(b,observed.front().position)});
        const auto result=old.update(next,0,b,now,false,false,clearanceOpen(old,b,yaw,f,bodies,false),true);
        require(distanceBeforeBlocker(b,bearing(b,result.target),.30,observed)>=.30,
                "correcting a body may not open a kick through its original footprint");
        return result;
    };
    old={};
    require(std::string_view(measured(-.11,1.4).action)=="duel_steal" &&
            std::string_view(measured(-.09,1.45).action)=="duel_steal" &&
            measured(-.09,1.59).strong,
            "finish a clear side kick through a brief distant opening without latching it forever");

    // Blue 4 near midfield switched from a forward clearance to a 0.5 m
    // backward tap in 20 ms. Keep the issued field ray until it is unsafe.
    const Point ball{.21,.02}, moved{.29,-.01};
    const Kick clear{polar(ball,5.63,-.122),5.63,0.,false,"duel_clear",true};
    const Kick reverse{polar(moved,.5,-3.105),.5,0.,false,"duel_clear",true};
    old={};
    old.update(clear,0,ball,2.,false);
    const auto held=old.update(reverse,0,moved,2.02,false,false,true,true);
    require(held.length==clear.length && std::abs(bearing(moved,held.target)+.122)<1e-6 &&
            old.updatedAt==2. && !clearanceOpen(old,moved,0.,f,{{polar(moved,.9,-.122),.36}},false),
            "keep direction and speed without sliding the start time or missing a new blocker");
    const auto shot=duelShot(moved,f,{},{});
    require(old.update(shot,0,moved,2.04,false,false,true,true).strong,
            "a wide open goal still takes priority");

    // Blue 5 changed between pass and clear during approach. Do not
    // allocate a token for a one-frame offer, or delay a necessary outlet.
    const Kick pass{{3.,1.},3.,0.,false,"duel_outlet",true,3};
    old={};
    old.update(clear,0,ball,3.,false);
    require(!old.update(pass,3,ball,3.02,false).receiver &&
            !old.update(clear,0,ball,3.04,false).receiver &&
            !old.update(pass,3,ball,3.09,false).receiver &&
            old.update(pass,3,ball,3.18,false).receiver==3,
            "only a sustained new outlet displaces a safe clearance");
    old.update(clear,0,ball,4.,false);
    require(old.update(pass,3,ball,4.01,false,false,false).receiver==3,
            "an unsafe clearance must never delay a valid pass");

    for (double side : {-1.,1.}) {
        const Point b{5.34,2.23*side}, keeper{5.849,1.151*side};
        const auto aimed=duelShot(b,f,{{keeper,.36}},{});
        require(aimed.strong && edgeDistance(b,aimed.target,keeper)>.39 &&
                clearGoalRay(b,bearing(b,aimed.target),f,{{keeper,.36}}),
                "give the keeper less reach into the shot while respecting the near post");
    }
}

void testReopenedDuelShot() {
    using namespace bhuman_play_ball;
    const Field field{7.,4.5,2.6,1.,3.,1.5};
    const Point ball{2.64,-.34}, velocity{-.84,.38};
    // Blue 3 at 106.64..106.82: the projected ball gave two brief ~1-degree
    // openings by the left post without a new camera sample. Place a
    // synthetic blocker at the matching sector edge (tracks weren't logged).
    const auto screen=[&](Point b,double gap) {
        const double edge=goalAngles(b,field).second-2.*degree;
        return std::vector<Obstacle>{{polar(b,.85,edge-gap-std::asin(.275/.85)),.36}};
    };
    const auto shut=screen(ball,0.), slit=screen(ball,1.1*degree);
    const auto shot=duelShot(ball,field,slit,{});
    const auto open=duelShot(ball,field,{},{});
    require(std::abs(shot.rating-1.1*degree)<1e-7 && open.rating>3.*degree &&
        !clearGoalRay(ball,bearing(ball,shot.target),field,shut),"reproduce the narrow post-side opening");
    const double clearHeading=.349, path=3.0;
    const Kick clear{polar(ball,path,clearHeading),3.07,0.,false,"duel_clear",true};
    const auto arm=[&] {
        DuelPose p;
        p.update(shot,0,ball,106.60,false);
        const auto down=p.checkReopening(clear,ball,velocity,.51,106.64,106.46,106.38,false,field,shut,shut);
        p.update(down,0,ball,106.64,false,false);
        require(!p.kick.strong,"a newly blocked shot must downgrade immediately");
        return p;
    };
    auto p=arm();
    const auto evaluate=[&](DuelPose& pose,Kick request,double t,double seen=106.46,double start=106.38,
                            Point v={-.84,.38},Point b={2.64,-.34},bool crossed=false) {
        const auto obstacles=screen(b,1.1*degree);
        auto raw=obstacles;
        if (crossed) raw.push_back({polar(b,.8,clearHeading),.36});
        const auto choice=pose.checkReopening(request,b,v,.35,t,seen,start,false,field,obstacles,raw);
        return pose.update(choice,0,b,t,false,false);
    };
    const Point moved{2.61,-.30};
    require(!evaluate(p,shot,106.76).strong && !evaluate(p,clear,106.78).strong,
        "one narrow opening from the same camera observation does not pulse full power");
    const auto held=evaluate(p,shot,106.82,106.46,106.38,velocity,moved);
    require(!held.strong && held.length==clear.length && std::abs(distance(moved,held.target)-path)<1e-8 &&
        std::abs(bearing(moved,held.target)-clearHeading)<1e-8 &&
        evaluate(p,shot,106.881).strong,"keep actual clear ray and encoded power, and bound the wait to 60 ms");
    auto fresh=arm(),wide=arm(),changed=arm(),newMotion=arm(),unsafe=arm(),other=arm(),pass=arm(),first=DuelPose{};
    auto offAxis=shot;
    offAxis.target=polar(ball,4.,clearHeading-.5);
    auto outlet=clear; outlet.action="duel_pass"; outlet.receiver=4;
    require(evaluate(fresh,shot,106.76,106.72).strong && evaluate(wide,open,106.76).strong &&
        evaluate(changed,shot,106.76,106.46,106.38,{.9,-.3}).strong &&
        evaluate(newMotion,shot,106.76,106.46,106.75).strong &&
        evaluate(unsafe,shot,106.76,106.46,106.38,velocity,ball,true).strong &&
        evaluate(other,offAxis,106.76).strong && evaluate(pass,outlet,106.76).receiver==4 &&
        evaluate(first,shot,106.76).strong,
        "new percept, wide opening, deflection, handoff, unsafe clearance, new line and first shot remain immediate");
}

void testRatingRole() {
    using namespace formation;
    const Point pitch{7.,4.5};
    const Assignment layout{{{{-2.,0.},Role::defender,1},{{2.,0.},Role::forward,2}},
        {0,1},{},false};
    const Region cell=voronoi(layout,0,pitch);
    require(contains(cell,{-1.,4.}) && !contains(cell,{.1,0.}) &&
            distance(clipTo(cell,{2.,5.}),{0.,4.5})<1e-8,
            "Voronoi clipping preserves legal mirrored field cells and nearest corner");
    const auto keepCell=restrictPassYield(cell,{-1.,1.5},{1.,1.5},{-2.,0.},{2.,0.});
    require(keepCell.walk && contains(cell,keepCell.position) && keepCell.position.x==0.,
            "yielding to a teammate's pass does not move a defender to another role's cell");
    const Region narrow{{-2.,-.4},{0.,-.4},{0.,.4},{-2.,.4}};
    const auto wait=restrictPassYield(narrow,{-1.,.1},{-.8,1.},{-2.,0.},{2.,0.});
    require(!wait.walk && wait.position.x==-1. && wait.position.y==.1,
            "support stands rather than crossing a pass when the side step cannot fit");
    const auto value=[](Point p) {return 1.-.01*distance(p,{-2.,1.});};
    const Point seed{-3.,0.};
    const auto result=ascend(seed,{-2.,0.},cell,value);
    require(contains(cell,result) && value(result)>value(seed) &&
            distance(seed,result)>.30 && distance(seed,result)<.56,
            "finite differences ascend across the configured 10 shrinking steps");

    SupportState state;
    for(int i=0;i<20;++i) {
        const auto p=state.add({double(i),0.});
        require(std::abs(p.x-(i<19?i:9.5))<1e-8,
                "use the raw target until 20 samples then average the full ring");
    }
    require(std::abs(state.add({20.,0.}).x-10.5)<1e-8,
            "replace the oldest sample after filling the ring");
    state.reset();
    require(state.add({-.9,2.}).x==-.9,"resetting the role clears its old location history");

    require(!shouldWalk(Role::midfielder,false,true,{1.,0.},0.,1.,.4,2.) &&
            shouldWalk(Role::midfielder,true,true,{1.,0.},0.,1.,.4,2.) &&
           !shouldWalk(Role::midfielder,true,true,{1.,0.},0.,1.,.8,2.) &&
            shouldWalk(Role::midfielder,true,true,{1.,0.},0.,1.,.8,1.),
            "separate start/stop gains and teammate clearance prevent premature standing");
    require(shouldWalk(Role::defender,false,true,{1.,0.},0.,1.,.65,2.) &&
           !shouldWalk(Role::forward,false,true,{1.,0.},0.,1.,.65,2.) &&
            shouldWalk(Role::forward,false,true,{.05,.05},.65,1.,1.,2.) &&
            shouldWalk(Role::forward,true,true,{.05,.05},.40,1.,1.,2.) &&
           !shouldWalk(Role::forward,true,true,{.05,.05},.30,1.,1.,2.) &&
            shouldWalk(Role::forward,false,false,{.05,.05},.05,1.,1.,2.),
            "role overrides, turn hysteresis and returning from outside the region are independent");

    const bhuman_play_ball::Field field{7.,4.5,2.6,.6,3.,.75};
    SupportState defender;
    auto p=support(defender,layout,0,{1.,-1.},0.,{1.,1.},true,field,{}, {},1.,2,{1.,-1.});
    require(p.walk && contains(cell,p.position) && std::abs(p.yaw-1.57079632679)<1e-8,
            "a defender outside its cell returns while looking from current pose to the ball");
    for(int i=1;i<=21;++i)
        support(defender,layout,0,{-1.,0.},0.,{1.,1.},true,field,{}, {},1.+.02*i,2,{-1.,0.});
    require(defender.count==20,"persistent role fills the target history");
    auto swapped=layout;
    std::reverse(swapped.indices.begin(),swapped.indices.end());
    support(defender,swapped,0,{-1.,0.},0.,{1.,1.},true,field,{}, {},1.5,2,{-1.,0.});
    require(defender.count==20,"other players swapping occupied slots does not reset the role history");
    auto mirrored=layout;
    mirrored.slots[1].home.y=-2.;
    const auto newCell=voronoi(mirrored,0,pitch);
    p=support(defender,mirrored,0,{-1.,0.},0.,{1.,1.},true,field,{}, {},2.,2,{-1.,0.});
    require(defender.count==1 && contains(newCell,p.position),
            "switching the assigned region discards targets from the old Voronoi cell");
}

void testDeepRestartClear() {
    using namespace bhuman_play_ball;
    const Field pitch{7.,4.5,2.6,1.,3.,1.5};
    // 371 s goal kick: actual field positions in the taker's attacking frame.
    for (const double mirror:{1.,-1.}) {
        const Point ball{-6.,-1.98*mirror};
        const std::vector<Mate> mates{{2,{-1.23,3.16*mirror},false},
            {3,{2.49,.07*mirror},false},{4,{-3.22,2.11*mirror},false},{5,{-2.97,-.21*mirror},false}};
        const std::vector<Point> opponents{{6.16,.02*mirror},{-2.87,-1.50*mirror},
            {-3.52,-.27*mirror},{1.38,1.10*mirror},{3.02,-.63*mirror}};
        for (double decay:{.30,.95,1.30}) {
            const auto k=deepRestartClear(ball,pitch,mates,opponents,decay);
            const double speed=kick_distance::nativeSpeedForLength(k.length);
            const double range=speed*speed/(2.*decay);
            const auto overrun=polar(ball,range*1.26*1.26,bearing(ball,k.target));
            require(!k.strong && k.target.x>ball.x && std::abs(distance(ball,k.target)-range)<.001 &&
                    std::abs(overrun.y)<pitch.y-.25,
                    "a deep restart scores its commanded stopping point and allows an unattended ball to overrun toward touch");
        }
    }
    // The sideline allowance must not impose a global reduction upfield.
    const Point central{-6.,0.};
    const auto up=deepRestartClear(central,pitch,{{3,{-.1,0.},false}},{{-5.9,.6}},.95);
    require(kick_distance::nativeSpeedForLength(up.length)>3.39 &&
            up.target.x > -pitch.x+pitch.penaltyLength,
            "a deep carrier with a safe long outlet can clear the box firmly");
}

void testDuelDirection() {
    using namespace bhuman_play_ball;
    DuelDirection press;
    press.issued=1.;
    press.last=1.24;
    press.pending=1.12;
    press.candidate=1.;
    require(press.retain(1.30,.5,.55,0.,1.,true,false,true),
            "avoid switching into a closing lane after normal confirmation");
    auto escape=press;
    require(!escape.retain(1.32,.5,.50,0.,1.,true,true,false),
            "release a threatened path for a safer one");
    require(!press.retain(1.33,.5,.30,0.,1.,true,false,true),
            "emergency bypass wins over forecast");
    press=escape;
    press.issued=1.;
    require(!press.retain(1.41,.5,.50,0.,.5,true,false,true),
            "forecast alone cannot prolong a hold past 400 ms");
    DuelMotion motion;
    motion.observe({.94,.4},1.);
    motion.observe({.87,.35},1.05);
    require(!motion.valid,"two frames cannot establish a rush");
    motion.observe({.80,.30},1.10);
    require(motion.valid,"estimate motion from distinct sightings");
    DuelApproach rush{{{.80,.30},.36,.05},motion.velocity};
    require(rush.threatens({},0.,2.) && !rush.threatens({},-degree*60.,2.),
            "a closing rival cuts off a clear ray but leaves the other side open");
    require(!rush.threatens({},0.,.15),"ignore blockers beyond a short kick");
    rush.body.age=.16;
    require(!rush.threatens({},0.,2.),"discard stale predictions");
    rush.body.age=0.;
    rush.velocity={1.4,1.};
    require(!rush.threatens({},0.,2.),"a departing rival does not trigger a rush");
    rush.body.position={.30,0.};
    rush.velocity={-2.,0.};
    require(!rush.threatens({},0.,2.),"urgent bypass includes the boundary");
    motion.observe({},1.31);
    require(!motion.valid,"reset after lost track");
    motion.observe({1.,0.},1.35);
    motion.observe({2.,0.},1.39);
    require(!motion.valid,"reject jumps between bodies");
    DuelPose pose;
    const Kick old{{2.,0.},2.,0.,false,"duel_clear",true};
    const Kick next{{0.,2.},2.,0.,false,"duel_steal",true};
    const auto tick=[&](double t,double rival) {
        const bool hold=pose.direction.retain(t,.5,rival,0.,90.*degree,true);
        return pose.update(t==1.?old:next,0,{},t,true,false,true,true,hold,t);
    };
    tick(1.,.4);
    tick(1.08,.4);
    tick(1.16,.4);
    require(tick(1.23,.4).target.x==2., "keep executing the safe ray past the native settle window");
    auto before=pose;
    require(tick(1.24,.30).target.y==2. && pose.direction.pending<0.,
            "urgent pressure must immediately restore the original decision");
    pose=before;
    require(tick(1.26,.4).target.y==2., "accept a confirmed switch after the minimum hold");

    auto d=before.direction;
    require(d.retain(1.26,.75,.31,0.,-90.*degree,true) &&
            d.retain(1.32,.75,.31,0.,-85.*degree,true) &&
            !d.retain(1.37,.75,.31,0.,-89.*degree,true),
            "a different side needs its own continuous confirmation");
    d=before.direction;
    require(!d.retain(1.24,.5,.4,179.*degree,-179.*degree,true) && d.pending<0.,
            "allow small corrections across the angle wrap");
    d=before.direction;
    require(!d.retain(1.24,.5,.4,0.,1.,false) && !d.retain(1.25,.5,.4,0.,1.,true),
            "never revive an invalidated direction");
    for (double rival : {.29,.30,std::numeric_limits<double>::infinity()}) {
        d=before.direction;
        require(!d.retain(1.24,.5,rival,0.,1.,true), "skip extra hold for urgent or missing opponents");
    }
    d=before.direction;
    require(!d.retain(1.24,.76,.4,0.,1.,true), "release beyond close range");
    d=before.direction;
    require(!d.retain(1.20,.5,.4,0.,1.,true), "reset after clock rollback");
    d=before.direction;
    require(!d.retain(1.36,.5,.4,0.,1.,true), "do not count a gap as continuous confirmation");
}

int main() {
    testDuelDirection();
    testRestartPlacementRecovery();
    testTakerAgreement();
    testTeammatePoseEstimator();
    testClearanceDeparture();
    testPressuredKick();
    testDeepRestartClear();
    testContactStep();
    testShotStability();
    testRestartSecondTouch();
    testRadio();
    testCornerClock();
    testBudget();
    testMatchBudgetReset();
    testBudgetMismatch();
    testRegulationRadioPacing();
    testHiddenSendersNearBudgetLimit();
    testSharedWorld();
    testElectionBallAgreement();
    testInterceptAndKeeper();
    testArrivingPassHandoff();
    testPassIdentity();
    testGoalKickDefense();
    testOutlet();
    testReopenedDuelShot();
    testRatingRole();
}
