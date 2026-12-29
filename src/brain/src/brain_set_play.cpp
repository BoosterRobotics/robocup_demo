#include "brain.h"
#include "utils/keeper_position.h"
#include "utils/pass_plan.h"
#include "utils/set_play_decision.h"

namespace {
team_play::Point xy(const Point& p) {return {p.x,p.y};}
team_play::Point xy(const Pose2D& p) {return {p.x,p.y};}
constexpr double restartReportMaxAge = 2.4;
constexpr double takerUnavailableDelay = 1.5;

void guardTaker(const Brain& brain, restart_touch::Guard& guard) {
    // Use the referee's roster so radio dropouts cannot shrink the team.
    const auto& d=*brain.data;
    const auto count=std::min(brain.config->numOfPlayers,HL_MAX_NUM_PLAYERS);
    if (std::count(d.penalty,d.penalty+count,PENALTY_NONE)>=3)
        guard.begin();
}
}

// Create the frame once the restart time is known. Brain::Restart retains
// selections, votes and motion feedback across frames.
struct Brain::SetPlayFrame {
    using Departure = restart_release::TakerDeparture;

    Brain& brain;
    const std::vector<int>& peers;
    const double now, placementNow;
    const bool simClock, released;
    const int context;
    BrainData& d=*brain.data;
    Restart& r=brain.restart_;
    team_play::Intent& intent=d.teamIntent;
    team_world::Status& coordination=d.teamCoordination;
    const set_play::Kind kind=r.kind;
    const bool own=r.own;
    const int self=brain.config->playerId;
    const FieldDimensions& f=brain.config->fieldDimensions;
    const set_play::Pitch pitch{f.length*.5,f.width*.5,f.length*.5-f.penaltyAreaLength,
        f.penaltyAreaWidth*.5,f.length*.5-f.goalAreaLength,f.goalAreaWidth*.5,
        f.length*.5-f.penaltyDist,f.goalWidth*.5,f.circleRadius};
    const bool local=brain.tree->getEntry<bool>("ball_location_known") && d.ballDetected &&
        brain.msecsSince(d.ball.timePoint)>=0. && brain.msecsSince(d.ball.timePoint)<320.;
    const bool team=brain.tree->getEntry<bool>("tm_ball_pos_reliable");
    const team_play::Point ball=local?xy(d.ball.posToField):xy(d.tmBall.posToField);
    const team_play::Point selfPose=xy(d.robotPoseToField);
    const double seenAt=d.ball.timePoint.seconds();
    const double placementSeenAt=simClock?brain.simBallSeenTime_:seenAt;
    const bool inPlacement=released && local &&
        set_play::placedBall(kind,ball,pitch,own,placementSeenAt,r.placementEpoch);
    const bool corner=kind==set_play::Kind::corner;
    const bool goalKick=kind==set_play::Kind::goalKick;
    const bool placedLocal=inPlacement && d.ballEstSpeed<.52 &&
        (!own || !(goalKick || corner) || !r.anchorKnown || ball.y*r.anchor.y>0.);
    const bool placementHint=!own && !local && team && d.teamBallAge>=0. && d.teamBallAge<.95 &&
        set_play::placedBall(kind,ball,pitch,false,placementNow-d.teamBallAge,r.placementEpoch);
    const bool nearPlacement=placedLocal && d.ball.range<2.60;
    const bool selfReady=d.tmImAlive && d.recoveryState==RobotRecoveryState::IS_READY;
    const int keeper=d.activeGoaliePlayerId;
    const int rosterSize=std::clamp(brain.config->numOfPlayers,1,HL_MAX_NUM_PLAYERS);

    struct Formation {
        int outlet, intended;
        std::vector<team_play::Player> formationPlayers, fieldPlayers;
        formation::Assignment assignment;
        int slot;
        int assignedSlot(int id) const;
    };

    struct Gaze {
        team_play::Point focus, look;
        bool trackCornerPass;
        double faceHeading;
    };

    struct Scene {
        std::vector<bhuman_play_ball::Mate> mates;
        std::vector<team_play::Point> teammatePoses, restartReceivers;
        set_play::RestartObstacles restartObstacles;
    };

    struct Approach {
        team_play::Point origin;
        double ballRange, wait, elapsed;
        bool waitingPoseReached, atKickPose, releaseAllowed, stalled;
        Pose2D target;
        bool stagingWaypoint;
        double poseError, waitingHeading;
    };

    void run();
    double face(team_play::Point p);
    void findAnchor();
    void refineAnchor();
    void searchForOwnPlacement();
    void defendWhileSearching();

    std::vector<team_play::Player> players{};
    void collectPlayers();
    bool active(int id) const;
    bool currentRestartReport(const TMStatus& mate) const;
    bool matchesTakerPlacement(const TMStatus& mate) const;
    bool sameRestart(const TMStatus& mate) const;
    bool availableAtRestart(int id) const;
    void assignWall();
    Formation assignFormation();
    Formation assignSlots(set_play::Layout selectedLayout,int outlet);
    Gaze updateGaze(int slot);

    bool eligible(int id) const;
    void releaseTaker(int id, const char* reason);
    void setOwner(int id, bool confirmed, int outlet);
    void voteForTaker(const Formation& lineup, bool sentForPlacement, bool needsAck);
    void electTaker(const Formation& lineup);
    bool updateTaker(const Formation& lineup);
    void observeKick(double start);
    void updateExecution(bool selfCanTake);
    bhuman_play_ball::Field passField() const;
    void collectMates(Scene& scene, const Formation& lineup, bool selfCanTake);
    void collectObstacles(Scene& scene, bool selfCanTake);
    void support(const Formation& lineup, const Gaze& gaze);
    void routeSupport(const Gaze& gaze, bool ratedSupport);
    bool trackKickDeparture();
    Approach approach(const std::vector<team_play::Point>& shotBlockers);
    void updateKick(const Scene& scene);
    template<typename Clearance>
    void publishChoice(const Scene& scene, const set_play::Decision& plan, const Approach& stage,
                       const Clearance& clearTarget);
    void validateReceiver(const Scene& scene, const set_play::Decision& plan);
};

void Brain::updateSetPlay(const std::vector<int>& peers) {
    auto& d=*data;
    auto& r=restart_;
    auto& intent=d.teamIntent;
    auto& coordination=d.teamCoordination;
    coordination.restart=coordination.taker=coordination.outlet=0;
    coordination.restartCommitted=false;
    coordination.restartTakerReleased=false;
    coordination.freeKickFlight=false;
    const auto kind=d.restartKind;
    const auto now=get_clock()->now().seconds();
    const bool simClock=useSimBallModel_ && simTeamTime_>=0.;
    const double placementNow=simClock ? simTeamTime_ : now;
    const bool stopped=tree->getEntry<bool>("gc_play_stopped") ||
        tree->getEntry<std::string>("gc_game_sub_state")=="STOP";
    const bool playing=tree->getEntry<std::string>("gc_game_state")=="PLAY";
    const bool own=tree->getEntry<bool>("gc_is_sub_state_kickoff_side");
    const bool legacySet=tree->getEntry<int>("gc_protocol_version")<20 &&
        tree->getEntry<std::string>("gc_game_sub_state")=="SET";
    d.restartPlan=set_play::isFreeKick(kind) && playing;
    d.restartMove=d.restartKick=d.restartDirect=d.restartReceiving=d.restartStagingWaypoint=false;
    d.restartLookValid=false;
    d.restartDefense.reset();
    d.restartScanYaw.reset();
    d.restartTarget={};
    d.restartLook={};
    if (!d.restartPlan) {
        if (r.kind!=set_play::Kind::none) {
            if (kind==set_play::Kind::none && r.kind==set_play::Kind::corner && !r.own &&
                playing && !stopped && !legacySet && r.anchorKnown)
                cornerSecondBall_.release(placementNow);
            else cornerSecondBall_={};
            // v20 can release the ball after a soft touch that never crosses
            // the local displacement threshold. Treat an early BALL_FREE
            // as a touch for the taker's double-touch guard, not as a pass.
            const bool refereeTouch=tree->getEntry<int>("gc_protocol_version")>=20 &&
                kind==set_play::Kind::none && playing && !stopped &&
                r.readySince>0. && r.secondsRemaining>2;
            // A second player may already have touched it before BALL_FREE.
            if (r.own && r.owner==config->playerId && !r.departed && refereeTouch)
                guardTaker(*this,restartTouch_);
            // BALL_FREE can arrive while the pass is still rolling. Keep
            // broadcasting the same flight token for the receiving skill.
            if (r.own && r.passLaunched && r.token && r.owner==config->playerId) {
                restartPassOrigin_=r.departure.fieldOrigin;
                restartPassUntil_=std::max(restartPassUntil_,now+1.4);
            } else if (r.own && r.owner==config->playerId) {
                intent.offerTo=0;
            }
            RCLCPP_INFO(get_logger(),"team_setplay exit kind=%s departed=%d referee_touch=%d",
                set_play::name(r.kind),r.departed,refereeTouch);
            r={};
        }
        updateTeammatePoseEstimates(peers);
        return;
    }
    // STOP and resume can both arrive between strategy ticks. The referee
    // callback still advances the defensive phase in that case.
    const bool newDefense=!own && r.unpaused>0. && opponentRestart_.setPlay() &&
        (opponentRestart_.since>r.placementEpoch || placementNow<r.placementEpoch);
    if (r.kind!=kind || r.own!=own || (stopped && !r.restartingStop) || newDefense) {
        cornerSecondBall_={};
        r={};
        if (own)
            for (auto& track : visualTracks_) {
                track.passMemory = {};
                track.passIdentity = {};
            }
        restartPositionRole_.reset();
        r.kind=kind;
        r.own=own;
        restartTouch_={};
        intent.offerTo=0;
        openPass_={};
        playBall_={};
        restartPassUntil_=0.;
    }
    // Reset the old epoch before fusing the first image and packet of this one.
    updateTeammatePoseEstimates(peers);
    const int context=set_play::restartContext(kind,own);
    coordination.restart=context;
    r.restartingStop=stopped;
    r.secondsRemaining=tree->getEntry<int>("gc_secondary_time");
    if (!stopped && !legacySet && r.unpaused==0.) {
        r.unpaused=now;
        r.placementEpoch=placementNow;
    }
    if (!stopped && now-r.unpaused<.12) return;
    SetPlayFrame{*this,peers,now,placementNow,simClock,!stopped && !legacySet,context}.run();
}

void Brain::SetPlayFrame::run() {
    if (!own && (!released || !selfReady)) return;
    if (own && released)
        for (int i:peers) r.agreement.observePeer(i+1);
    if (released && (!r.anchorKnown || (own && !r.readySince && !r.departed &&
        !r.passArmed && !d.receiveFlight))) findAnchor();
    refineAnchor();
    if (!own) {
        auto& area=d.restartDefense.emplace(kind,r.anchor,pitch,r.anchorKnown);
        // Even an unconfirmed observation can restrict our path. It cannot
        // choose the wall player, determine the side or seed a radio report.
        if (!r.anchorKnown && (placementHint || inPlacement)) area.avoidObservation(ball);
    }
    if (!r.anchorKnown) {
        if (own) searchForOwnPlacement();
        else defendWhileSearching();
        return;
    }

    collectPlayers();
    if (!own) assignWall();
    const auto lineup=assignFormation();
    const auto gaze=updateGaze(lineup.slot);
    const bool selfCanTake=updateTaker(lineup);
    updateExecution(selfCanTake);
    const bool trackDeparture=own && r.departed && r.owner==self;
    if (!selfReady && !trackDeparture) return;

    if (!selfCanTake && !trackDeparture) {
        support(lineup,gaze);
        return;
    }

    // Keep receiver diagnostics while tracking the kick.
    Scene scene{};
    if (selfCanTake) collectMates(scene,lineup,true);
    brain.restartPositionRole_.reset();
    if (trackKickDeparture() || !released) return;
    collectObstacles(scene,true);
    updateKick(scene);
}

double Brain::SetPlayFrame::face(team_play::Point p) {
    d.restartLook={p.x,p.y,0.};
    d.restartLookValid=true;
    return pass_plan::faceBall(selfPose,p,d.robotPoseToField.theta);
}

void Brain::SetPlayFrame::findAnchor() {
    if (r.anchorKnown && r.owner && r.owner!=self) {
        // Do not restart the election while the taker is already kicking.
        const auto& taker=d.tmStatus[r.owner-1];
        if (sameRestart(taker) && taker.coordination.taker==r.owner &&
            (taker.isInVisualKick || taker.coordination.passArmed || team_play::inFlight(taker.intent))) return;
    }
    const bool confirmed=placedLocal && (r.anchorKnown || r.placement.observe(ball,placementSeenAt));
    int observer=confirmed?self:0;
    auto position=ball;
    double stamp=placementSeenAt;
    double closest=std::numeric_limits<double>::infinity();
    // On defence only accept a teammate's confirmed restart origin below.
    // A single raw radio detection must not bypass the local two-frame check.
    if (own && !placedLocal) {
        for (int i:peers) {
            const auto& mate=d.tmStatus[i];
            const double lag=brain.teamReportAge(mate);
            const double observationTime=placementNow-lag-mate.ballAge;
            const auto p=xy(mate.ballPosToField);
            if (!mate.ballLocationKnown || !mate.ballDetected || !team_play::supported(mate.intent) ||
                !mate.coordination.poseValid || !team_play::upright(mate.intent) ||
                (simClock && mate.simSourceTime<0.) || lag<0. || lag+mate.ballAge>.95 ||
                mate.ballAge<0. || mate.ballAge>.32 || !std::isfinite(mate.ballRange) || mate.ballRange>=closest ||
                std::hypot(mate.ballVelocity.x,mate.ballVelocity.y)>=.52 ||
                !set_play::placedBall(kind,p,pitch,own,observationTime,r.placementEpoch)) continue;
            // Acquire from a confirmed sender. For renewal, consider only
            // sightings of this spot, even if a closer robot sees another ball.
            if (!mate.trustedSourceTime || mate.coordination.ballDisappeared ||
                !r.placementWatch.allowReport(kind,p,placementNow) ||
                (r.anchorKnown ? team_play::distance(p,r.anchor)>=set_play::PlacementWatch::matchRadius :
                    !currentRestartReport(mate) || team_play::distance(mate.coordination.passOrigin,p)>=1.25)) continue;
            observer=i+1;
            position=p;
            stamp=observationTime;
            closest=mate.ballRange;
        }
    }
    if (r.anchorKnown) {
        // Only our pre-kick phase revisits an established placement.
        const bool scanning=(r.scan.start>=0. && !r.scan.finished) ||
            (r.scan.ballAfter>=0. && now<r.scan.ballAfter+.65);
        const double observedAt=observer && team_play::distance(position,r.anchor)<set_play::PlacementWatch::matchRadius
            ? stamp : -1.;
        if (r.placementWatch.expired(placementNow,r.anchor,observedAt,r.stagedAt>0.,scanning,nearPlacement)) {
            RCLCPP_INFO(brain.get_logger(),
                "team_setplay placement_lost kind=%s taker=%d anchor=(%.2f,%.2f) staged=%d",
                set_play::name(kind),r.owner,r.anchor.x,r.anchor.y,r.stagedAt>0.);
            setOwner(0,false,0);
            r.anchorKnown=false;
            r.placement={};
            r.shape=set_play::Shape::regular;
            brain.restartPositionRole_.reset();
        }
        return;
    }
    // A relayed origin can constrain our defence, but cannot authorize our kick.
    if (!observer && !own) {
        double freshest=std::numeric_limits<double>::infinity();
        for (int i:peers) {
            const auto& mate=d.tmStatus[i];
            const double lag=brain.teamReportAge(mate);
            const auto& state=mate.coordination;
            if (!mate.modernRadio || !mate.trustedSourceTime || !team_play::upright(mate.intent) ||
                state.restart!=context || !state.passOriginValid || lag<0. || lag>1.6 || lag>=freshest ||
                !set_play::placedBall(kind,state.passOrigin,pitch,own,placementNow-lag,r.placementEpoch)) continue;
            observer=i+1;
            position=state.passOrigin;
            stamp=placementNow-lag;
            freshest=lag;
        }
    }
    if (observer) {
        r.anchor=position;
        r.anchorKnown=true;
        r.anchorTime=stamp;
        if (own) r.placementWatch.lastSeen=stamp;
        RCLCPP_INFO(brain.get_logger(),"team_setplay placement kind=%s observer=%d own=%d ball=(%.2f,%.2f) after_release=%.2f",
            set_play::name(kind),observer,own,r.anchor.x,r.anchor.y,stamp-r.placementEpoch);
    }
}

void Brain::SetPlayFrame::refineAnchor() {
    // Prefer the taker's latest close observation. Update both the pass route and
    // the offer if a distant teammate reported a different position.
    if (own && r.anchorKnown && (r.owner==self || !r.owner) && !r.readySince &&
        nearPlacement && placementSeenAt>r.anchorTime) {
        const double correction=team_play::distance(ball,r.anchor);
        if (correction>.24) {
            RCLCPP_INFO(brain.get_logger(),"team_setplay reanchor kind=%s old=(%.2f,%.2f) ball=(%.2f,%.2f)",
                set_play::name(kind),r.anchor.x,r.anchor.y,ball.x,ball.y);
            r.anchor=ball;
            r.anchorTime=placementSeenAt;
            r.placementWatch.lastSeen=placementSeenAt;
            r.planAt=0.; r.stagedAt=0.; r.approachSide=0;
            r.approachProgressAt=0.;
            r.scan = {};
            r.clearHeading.reset();
            r.direct=r.strong=r.dribble=false;
            r.receiver=0; r.token=0; intent.offerTo=0;
        } else if (!r.token && !r.stagedAt) {
            r.anchor={.85*r.anchor.x+.15*ball.x,.85*r.anchor.y+.15*ball.y};
            r.anchorTime=placementSeenAt;
        }
    }
}

void Brain::SetPlayFrame::searchForOwnPlacement() {
    // Search where this type can legally be placed. No player may kick
    // until the actual placed ball is observed and the referee releases STOP.
    if (released && local)
        RCLCPP_INFO_THROTTLE(brain.get_logger(), *brain.get_clock(), 1200,
            "team_setplay placement_wait kind=%s ball=(%.2f,%.2f) speed=%.2f after_release=%.2f",
            set_play::name(kind), ball.x, ball.y, d.ballEstSpeed, placementSeenAt-r.placementEpoch);
    if (goalKick && released && self==keeper) {
        if (!r.goalSearchSide) r.goalSearchSide=selfPose.y<0.?-1:1;
        const double searchSide=static_cast<int>((now-r.unpaused)/4.5)%2 ? -r.goalSearchSide:r.goalSearchSide;
        const auto expected=set_play::ownGoalKickSpot(pitch,searchSide);
        const team_play::Point destination{expected.x+.86,expected.y};
        const auto target=set_play::approachWaitingPose(selfPose,destination,expected,pitch,r.approachSide);
        d.restartTarget={target.x,target.y,face(placedLocal?ball:expected)};
        d.restartMove=true;
        d.restartStagingWaypoint=set_play::isStagingWaypoint(target,destination);
        RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),1200,
            "team_setplay goal_kick_search side=%+.0f target=(%.2f,%.2f)",searchSide,target.x,target.y);
        return;
    }
    if (released && self!=keeper && (goalKick || corner)) {
        const auto search=set_play::fixedPlacementSearch(kind,pitch,self,placementNow-r.placementEpoch);
        d.restartTarget={search.home.x,search.home.y,face(placedLocal?ball:search.look)};
        d.restartMove=true;
        RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),1200,
            "team_setplay placement_search kind=%s player=%d target=(%.2f,%.2f) look=(%.2f,%.2f)",
            set_play::name(kind),self,search.home.x,search.home.y,d.restartLook.x,d.restartLook.y);
    }
}

void Brain::SetPlayFrame::defendWhileSearching() {
    collectPlayers();
    // No wall vote, outlet or pass origin until findAnchor confirms a real ball.
    const auto lineup=assignSlots(set_play::searchLayout(kind,pitch),0);
    if (lineup.slot<0 && self!=keeper) return;
    const auto search=set_play::searchPose(kind,pitch,lineup.assignment,lineup.slot,selfPose,
        placementNow-r.placementEpoch);
    const auto& area=*d.restartDefense;
    const auto target=area.route(selfPose,search.home);
    // Keep a first sighting in view long enough for the confirmation frame.
    if (placedLocal || placementHint) face(ball);
    else if (search.look) face(*search.look);
    d.restartTarget={target.x,target.y,search.heading};
    d.restartMove=true;
    d.restartStagingWaypoint=set_play::isStagingWaypoint(target,search.home);
    RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),800,
        "team_setplay defense_search kind=%s player=%d slot=%d target=(%.2f,%.2f) look_valid=%d look=(%.2f,%.2f)",
        set_play::name(kind),self,lineup.slot,target.x,target.y,d.restartLookValid,d.restartLook.x,d.restartLook.y);
}

void Brain::SetPlayFrame::collectPlayers() {
    players.reserve(peers.size()+1);
    if (selfReady) {
        const auto pose = d.sentTeamCoordination.poseValid && brain.msecsSince(d.sendTime)<4000. ?
            d.sentTeamPose : d.robotPoseToField;
        players.push_back({self,xy(pose),-1,pose.theta});
    }
    for (int i:peers) {
        const auto& t=d.tmStatus[i];
        if (team_play::upright(t.intent) && brain.teamReportAge(t)*1000.<3600.)
            players.push_back({i+1,xy(t.robotPoseToField),-1,t.robotPoseToField.theta});
    }
    std::sort(players.begin(),players.end(),[](const auto& a,const auto& b){return a.id<b.id;});
}

bool Brain::SetPlayFrame::active(int id) const {
    return std::any_of(players.begin(),players.end(),[&](const auto& p){return p.id==id;});
}

bool Brain::SetPlayFrame::currentRestartReport(const TMStatus& mate) const {
    const double age=brain.teamReportAge(mate);
    return mate.modernRadio && mate.trustedSourceTime && mate.coordination.restart==context &&
        age>=0. && age<restartReportMaxAge && placementNow-age>=r.placementEpoch-.15 &&
        mate.coordination.passOriginValid;
}

bool Brain::SetPlayFrame::matchesTakerPlacement(const TMStatus& mate) const {
    return set_play::sameTakerPlacement(kind,mate.coordination.passOrigin,r.anchor,pitch);
}

bool Brain::SetPlayFrame::sameRestart(const TMStatus& mate) const {
    return currentRestartReport(mate) && team_play::upright(mate.intent) &&
        team_play::distance(mate.coordination.passOrigin,r.anchor)<1.25;
}

bool Brain::SetPlayFrame::availableAtRestart(int id) const {
    if (d.penalty[id-1]!=PENALTY_NONE) return false;
    if (id==self) return active(self);
    const auto& mate=d.tmStatus[id-1];
    const double lag=brain.teamReportAge(mate);
    return !mate.modernRadio || lag<0. || lag>=3.6 || team_play::upright(mate.intent);
}

void Brain::SetPlayFrame::assignWall() {
    std::vector<set_play::WallCandidate> candidates;
    for (const auto& p:players) {
        if (p.id==keeper || !team_world::finite(p.pose) || !std::isfinite(p.yaw)) continue;
        // The placement has already been shared. Its temporarily leaving
        // a defender's camera while turning cannot change who owns the wall.
        candidates.push_back({p.id,p.pose,p.yaw,true});
    }
    const bool incumbentAvailable=r.wallPlayer>0 && r.wallPlayer!=keeper &&
        availableAtRestart(r.wallPlayer);
    const int proposal=incumbentAvailable?r.wallPlayer:
        set_play::wallProposal(candidates,0,r.anchor,pitch);
    std::vector<int> proposals;
    if (active(self)) proposals.push_back(proposal);
    for (const auto& p:players) {
        if (p.id==self) continue;
        const auto& mate=d.tmStatus[p.id-1];
        if (sameRestart(mate) && placementNow-brain.teamReportAge(mate)>=r.placementEpoch)
            proposals.push_back(mate.coordination.taker);
    }
    int electorate=0, defaultWall=0;
    for (int id=1;id<=brain.config->numOfPlayers;++id) {
        if (!availableAtRestart(id)) continue;
        ++electorate;
        if (!defaultWall && id!=keeper) defaultWall=id;
    }
    const int previous=r.wallPlayer;
    // Missing packets cannot shrink the vote to a different electorate
    // on each robot. With radio intentionally off, use the same shirt
    // order so several unconnected robots never self-elect.
    // Once agreed, keep assigning that same defender while this ball is
    // stopped. Losing a packet cannot withdraw a previously valid wall;
    // a penalty or a fresh report that the player fell can.
    r.wallPlayer=brain.config->enableCom ? (incumbentAvailable?r.wallPlayer:
        set_play::agreedWall(candidates,0,proposals,electorate)) :
        (defaultWall==self && active(self) ? self : 0);
    coordination.taker=proposal;
    if (r.wallPlayer!=previous) {
        r.wall={};
        RCLCPP_INFO(brain.get_logger(),
            "team_setplay wall kind=%s player=%d old=%d proposal=%d reports=%zu/%d at=(%.2f,%.2f)",
            set_play::name(kind),r.wallPlayer,previous,proposal,proposals.size(),electorate,r.anchor.x,r.anchor.y);
    }
}

int Brain::SetPlayFrame::Formation::assignedSlot(int id) const {
    if (assignment.indices.size()!=fieldPlayers.size()) return -1;
    for (size_t i=0;i<fieldPlayers.size();++i)
        if (fieldPlayers[i].id==id) return assignment.indices[i];
    return -1;
}

Brain::SetPlayFrame::Formation Brain::SetPlayFrame::assignFormation() {
    coordination.passOrigin = r.anchor;
    coordination.passOriginValid = true;
    const int preferredOutlet = r.anchor.y < 0. ? 1 : 2;
    coordination.outlet = preferredOutlet;
    team_world::Vote<3> outletVotes;
    if (d.sentTeamCoordination.restart == context && d.sentTeamCoordination.passOriginValid &&
        team_play::distance(d.sentTeamCoordination.passOrigin,r.anchor)<1.25)
        outletVotes.add(self, d.sentTeamCoordination.outlet);
    else outletVotes.add(self, preferredOutlet);
    for (int i : peers) if (sameRestart(d.tmStatus[i]) && d.tmStatus[i].coordination.outlet)
        outletVotes.add(i+1, d.tmStatus[i].coordination.outlet);
    const int outlet = outletVotes.winner(preferredOutlet);
    if (own) {
        // The radio already carries each robot's placed ball. Reconstruct
        // its template proposal without changing the on-wire format.
        team_world::Vote<5> shapes;
        const auto localShape = set_play::ownShape(r.anchor,pitch,r.shape);
        shapes.add(self,static_cast<int>(localShape));
        for (int i : peers) if (sameRestart(d.tmStatus[i])) {
            const auto proposed=set_play::ownShape(d.tmStatus[i].coordination.passOrigin,pitch);
            if (set_play::matches(proposed,r.anchor,pitch,true))
                shapes.add(i+1,static_cast<int>(proposed));
        }
        r.shape=static_cast<set_play::Shape>(shapes.winner(static_cast<int>(localShape)));
    }
    return assignSlots(set_play::layout(kind,own,r.anchor,pitch,r.shape),outlet);
}

Brain::SetPlayFrame::Formation Brain::SetPlayFrame::assignSlots(set_play::Layout selectedLayout,int outlet) {
    const bool mirror=outlet==1;
    // A teammate can still occupy its cell and receive a free kick during
    // radio silence. Only fresh players above can vote or become taker.
    Formation lineup{};
    lineup.outlet=outlet;
    lineup.intended=selectedLayout.intended;
    auto& formationPlayers=lineup.formationPlayers;
    formationPlayers=players;
    if (own) {
        for (int id=1;id<=std::min(brain.config->numOfPlayers,HL_MAX_NUM_PLAYERS);++id) {
            const auto& model=r.players[id];
            if (id!=self && !active(id) && model.valid())
                formationPlayers.push_back({id,model.position,-1,d.tmStatus[id-1].robotPoseToField.theta});
        }
        if (formationPlayers.size()!=players.size())
            std::sort(formationPlayers.begin(),formationPlayers.end(),[](const auto& a,const auto& b){return a.id<b.id;});
    }
    auto& fieldPlayers=lineup.fieldPlayers;
    fieldPlayers.reserve(formationPlayers.size());
    std::copy_if(formationPlayers.begin(),formationPlayers.end(),std::back_inserter(fieldPlayers),
        [&](const auto& p){return p.id!=keeper;});
    if (!own) {
        // Reserve a separate zone for each eligible player during brief packet loss.
        // A placeholder can defend its zone when messages resume, but cannot vote on the wall.
        const auto activeCount=fieldPlayers.size();
        size_t slot=0;
        for (int id=1;id<=brain.config->numOfPlayers && slot<selectedLayout.slots.size();++id) {
            if (id==keeper || !availableAtRestart(id)) continue;
            if (id!=self && !active(id)) {
                auto home=selectedLayout.slots[slot].home;
                if (mirror) home.y=-home.y;
                fieldPlayers.push_back({id,home,-1,0.});
            }
            ++slot;
        }
        if (activeCount!=fieldPlayers.size())
            std::sort(fieldPlayers.begin(),fieldPlayers.end(),[](const auto& a,const auto& b){return a.id<b.id;});
        if (corner) set_play::reserveCornerWall(fieldPlayers,r.wallPlayer);
    }
    for (auto& p:fieldPlayers) {
        const auto& prior=p.id==self?d.sentTeamCoordination:d.tmStatus[p.id-1].coordination;
        const auto& priorIntent=p.id==self?d.sentTeamIntent:d.tmStatus[p.id-1].intent;
        if (prior.restart==context && prior.assignedTactic==selectedLayout.tactic &&
            prior.assignedMirror==mirror && prior.passOriginValid==r.anchorKnown &&
            (!r.anchorKnown || team_play::distance(prior.passOrigin,r.anchor)<1.25))
            p.previous=team_play::slot(priorIntent);
    }
    if (selectedLayout.intended>=0)
        selectedLayout.slots[selectedLayout.intended].home={r.anchor.x,mirror?-r.anchor.y:r.anchor.y};
    lineup.assignment=formation::assign(fieldPlayers,selectedLayout.slots,mirror);
    lineup.slot=lineup.assignedSlot(self);
    coordination.assignedTactic=selectedLayout.tactic;
    coordination.assignedMirror=coordination.mirror=mirror;
    intent.tactic=team_play::status(selectedLayout.tactic,lineup.slot,
        d.recoveryState==RobotRecoveryState::IS_READY);
    return lineup;
}

Brain::SetPlayFrame::Gaze Brain::SetPlayFrame::updateGaze(int coverSlot) {
    // RatingRole faces the latest reliable ball position from the robot's current pose,
    // independent of its target pose. Fall back to the restart spot.
    const bool recent=brain.tree->getEntry<bool>("ball_location_known") && brain.msecsSince(d.ball.timePoint)<1000. &&
        team_play::distance(xy(d.ball.posToField),r.anchor)<set_play::PlacementWatch::matchRadius;
    const auto focus=recent?xy(d.ball.posToField):
        team && team_play::distance(ball,r.anchor)<set_play::PlacementWatch::matchRadius?ball:r.anchor;
    const bool trackCornerPass=corner && !own && released && local &&
        set_play::cornerBallLeaving(r.anchor,ball,{d.ballEstVelX,d.ballEstVelY},brain.strategyBallAge(),pitch);
    if (!corner || own || !released || self==keeper || self==r.wallPlayer || coverSlot!=brain.cornerSecondBall_.slot)
        brain.cornerSecondBall_={};
    const auto look=trackCornerPass?ball:focus;
    return {focus,look,trackCornerPass,face(look)};
}

bool Brain::SetPlayFrame::eligible(int id) const {
    return id>0 && id<=rosterSize && d.penalty[id-1]==PENALTY_NONE && !r.releasedTakers[id-1];
}

void Brain::SetPlayFrame::releaseTaker(int id, const char* reason) {
    if (r.releasedTakers[id-1]) return;
    r.releasedTakers[id-1]=true;
    RCLCPP_INFO(brain.get_logger(),"team_setplay taker_release kind=%s taker=%d reason=%s",
        set_play::name(kind),id,reason);
}

void Brain::SetPlayFrame::setOwner(int id, bool confirmed, int outlet) {
    if (id!=r.owner) {
        r.owner=id;
        r.ownerConfirmed=r.takerAuthorized=false;
        r.agreement.ownerChanged(placementNow);
        r.ownerUnavailableSince=-1.;
        r.readySince=0.; r.planAt=0.; r.stagedAt=0.;
        r.approachProgressAt=0.; r.approachSide=0;
        r.receiver=r.token=intent.offerTo=intent.token=0;
        r.scan = {};
        r.clearHeading.reset();
        r.departure={};
        r.launch={};
        r.requestedAfter=0;
        r.passArmed=false;
        r.direct=r.strong=r.dribble=false;
        if (id)
            RCLCPP_INFO(brain.get_logger(),"team_setplay plan kind=%s own=1 taker=%d anchor=(%.2f,%.2f) outlet=%d",
                set_play::name(kind),id,r.anchor.x,r.anchor.y,outlet);
    }
    if (confirmed && !r.ownerConfirmed) {
        r.ownerConfirmed=true;
        RCLCPP_INFO(brain.get_logger(),"team_setplay taker_confirm kind=%s taker=%d",
            set_play::name(kind),id);
    }
}

void Brain::SetPlayFrame::voteForTaker(const Formation& lineup, bool sentForPlacement, bool needsAck) {
    int proposed=0;
    const bool fieldTakerAvailable=std::any_of(players.begin(),players.end(),
        [&](const auto& p){return p.id!=keeper && eligible(p.id);});
    const bool keeperMayTake=set_play::keeperCanCompete(kind,r.shape,fieldTakerAvailable);
    double best=1e9;
    for (const auto& p:players) {
        if (!eligible(p.id) || (p.id==keeper && !keeperMayTake)) continue;
        const auto& mate=d.tmStatus[p.id-1];
        const double age=p.id==self ? 0. : brain.teamReportAge(mate);
        const bool hasObservation=p.id==self?local:
            mate.ballLocationKnown && mate.ballDetected && mate.ballAge>=0. && mate.ballAge<.5 &&
            age>=0. && age+mate.ballAge<restartReportMaxAge;
        const auto reportedBall=p.id==self?ball:xy(mate.ballPosToField);
        const bool sees=hasObservation && team_play::distance(reportedBall,r.anchor)<1.25;
        const bool intended=lineup.intended>=0 && lineup.assignedSlot(p.id)==lineup.intended;
        // Players without a current sighting can narrow the search once the team agrees
        // on the throw-in location.
        const double unseenBallPenalty=intended?1.5:3.;
        const double cost=team_play::timeToBall(p.pose,p.yaw,r.anchor,{pitch.x+.2,0.})+
            (sees?0.:hasObservation?4.5:unseenBallPenalty)-(p.id==r.owner?.5:0.);
        if (cost<best-.02) {best=cost;proposed=p.id;}
    }
    team_world::Vote<HL_MAX_NUM_PLAYERS+1> takers;
    const auto validTaker=[&](int id) { return eligible(id) && active(id) &&
        (id!=keeper || keeperMayTake); };
    if (validTaker(r.owner) && r.agreement.holdProposal(placementNow))
        proposed=r.owner;
    const int sent=d.sentTeamCoordination.taker;
    takers.add(self,sentForPlacement && validTaker(sent)?sent:proposed);
    bool teammateVotedForSelf=false;
    for (int i=0;i<rosterSize;++i) {
        const int voter=i+1;
        if (voter==self || d.penalty[i]!=PENALTY_NONE) continue;
        const auto& mate=d.tmStatus[i];
        const int vote=mate.coordination.taker;
        if (!currentRestartReport(mate) || !matchesTakerPlacement(mate) || !validTaker(vote)) continue;
        // Teammates without a valid playing pose can still confirm the election.
        // Only active players affect the ranking.
        teammateVotedForSelf|=vote==self;
        if (active(voter)) takers.add(voter,vote);
    }
    const int selected=takers.winner(proposed);
    setOwner(selected,selected==self && (!needsAck || teammateVotedForSelf),lineup.outlet);
}

void Brain::SetPlayFrame::electTaker(const Formation& lineup) {
    // Only the referee or the taker can revoke a confirmed assignment.
    if (r.ownerConfirmed) {
        if (d.penalty[r.owner-1]!=PENALTY_NONE) releaseTaker(r.owner,"penalty");
        if (r.owner==self) {
            if (selfReady) r.ownerUnavailableSince=-1.;
            else if (r.ownerUnavailableSince<0.) r.ownerUnavailableSince=placementNow;
            else if (placementNow-r.ownerUnavailableSince>=takerUnavailableDelay)
                releaseTaker(self,"unavailable");
        }
    }
    for (int i=0;i<rosterSize;++i) {
        const auto& mate=d.tmStatus[i];
        if (i+1!=self && mate.coordination.restartTakerReleased && currentRestartReport(mate) &&
            matchesTakerPlacement(mate))
            releaseTaker(i+1,"teammate_release");
    }
    if (r.ownerConfirmed && !eligible(r.owner)) setOwner(0,false,lineup.outlet);

    // Keep the confirmed taker through missing reports. If two takers
    // claim the role during election, prefer the same one on every robot.
    int claimed=r.ownerConfirmed?r.owner:0;
    int relayed=0;
    bool hasTeammate=false, acknowledged=false, conflict=false;
    double nominationTime=-1.;
    for (int i=0;i<rosterSize;++i) {
        const int id=i+1;
        if (id==self || d.penalty[i]!=PENALTY_NONE) continue;
        hasTeammate|=!r.releasedTakers[i];
        const auto& mate=d.tmStatus[i];
        if (!currentRestartReport(mate)) continue;
        const int reported=mate.coordination.taker;
        const bool matches=matchesTakerPlacement(mate);
        r.agreement.observePeer(id);
        const double sentAt=placementNow-brain.teamReportAge(mate);
        if (matches && reported==self && eligible(id) && team_play::upright(mate.intent) &&
            sentAt>=r.placementEpoch)
            nominationTime=sentAt;
        else if (eligible(id)) conflict=true;
        if (!matches || !mate.coordination.restartCommitted) continue;
        if (reported==self) acknowledged=true;
        else if (reported==id) {
            if (eligible(id) && mate.coordination.poseValid && team_play::upright(mate.intent) &&
                (!claimed || id<claimed)) claimed=id;
        } else if (eligible(reported) && (!relayed || reported<relayed)) {
            relayed=reported;
        }
    }
    const bool needsAck=brain.config->enableCom && hasTeammate;
    const auto& sentState=d.sentTeamCoordination;
    const bool sentThisRestart=sentState.restart==context && d.sendTime.seconds()>=r.unpaused &&
        sentState.passOriginValid;
    const bool sentForPlacement=sentThisRestart &&
        set_play::sameTakerPlacement(kind,sentState.passOrigin,r.anchor,pitch);
    if (sentThisRestart && sentState.taker && sentState.taker!=self)
        r.agreement.votedForOther(d.sendId,placementNow);
    // A teammate can pass on a confirmation that we missed directly.
    if (!claimed) claimed=relayed;
    if (claimed) {
        if (r.ownerConfirmed && r.owner==self && claimed!=self) releaseTaker(self,"competing_claim");
        setOwner(claimed,true,lineup.outlet);
    } else {
        voteForTaker(lineup,sentForPlacement,needsAck);
    }
    const bool sentClaim=sentForPlacement && sentState.restartCommitted && sentState.taker==self;
    if (r.ownerConfirmed && r.owner==self && !r.takerAuthorized) {
        const bool timedOut=r.agreement.timeout(placementNow,nominationTime,sentClaim,
            conflict || !selfReady || !released);
        if (!needsAck || acknowledged || timedOut) {
            r.takerAuthorized=true;
            RCLCPP_INFO(brain.get_logger(),"team_setplay taker_approach_allowed kind=%s taker=%d reason=%s",
                set_play::name(kind),self,!needsAck?"solo":acknowledged?"ack":"stable_vote_timeout");
        }
    }
    if (needsAck && (!r.ownerConfirmed || (r.owner==self && !r.takerAuthorized)))
        RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),1200,
            "team_setplay taker_wait kind=%s taker=%d phase=%s claimed=%d single_peer=%d stable=%.2f",
            set_play::name(kind),r.owner,r.ownerConfirmed?"ack":"vote",
            sentClaim,r.agreement.peer>0,
            r.agreement.since<0.?0.:placementNow-r.agreement.since);
}

bool Brain::SetPlayFrame::updateTaker(const Formation& lineup) {
    if (own && !r.departed) {
        electTaker(lineup);
    } else if (!own && r.readySince==0.) {
        RCLCPP_INFO(brain.get_logger(),"team_setplay plan kind=%s own=0 taker=0 anchor=(%.2f,%.2f)",
            set_play::name(kind),r.anchor.x,r.anchor.y);
        r.readySince=now;
    }
    if (own) coordination.taker=r.owner;
    coordination.restartCommitted=own && r.ownerConfirmed;
    coordination.restartTakerReleased=own && r.releasedTakers[self-1];
    return own && r.ownerConfirmed && r.owner==self && r.takerAuthorized && selfReady;
}

void Brain::SetPlayFrame::observeKick(double start) {
    if (!local || d.lose_ball || brain.ballVisibility_.disappeared()) return;
    const auto seen = brain.flightObservation();
    const auto& stable = brain.useSimBallModel_ ? seen : brain.flightPercept_;
    const auto previous = r.departure.state;
    r.departure.observe(placementNow, start, stable.stamp, stable.position, seen.position,
                        stable.velocity, d.ball.range);
    if (r.departure.state != previous && r.departure.state != Departure::State::confirmed)
        RCLCPP_INFO(brain.get_logger(), "team_setplay %s kind=%s taker=%d token=%u moved=%.2f speed=%.2f",
            r.departure.state == Departure::State::suspected ? "departure_pending" : "departure_reset",
            set_play::name(kind), self, unsigned(r.token),
            team_play::distance(stable.position, r.departure.origin),
            std::hypot(stable.velocity.x, stable.velocity.y));
}

void Brain::SetPlayFrame::updateExecution(bool selfCanTake) {
    if (selfCanTake && released && r.readySince>0. && !r.departed) {
        const auto execution=brain.client->executingPass();
        const double start = brain.client->usesBHuman() ?
            Departure::motionStart(simClock, r.token, r.requestedAfter, execution.token,
                                   execution.request_ns, execution.start_ns, execution.start_sim_us) :
            (d.tmImInVisualKick ? r.readySince : -1.);
        observeKick(start);
        if (start >= 0. && r.token && !r.passArmed) {
            r.passArmed=true;
            RCLCPP_INFO(brain.get_logger(),"team_setplay armed kind=%s taker=%d receiver=%d token=%u",
                set_play::name(kind),self,r.receiver,unsigned(r.token));
        }
    }
    if (own && r.owner==self && r.departure.last>=0.)
        coordination.passOrigin=r.departure.fieldOrigin;
    coordination.passArmed=selfCanTake && r.passArmed && !r.departed;
}

bhuman_play_ball::Field Brain::SetPlayFrame::passField() const {
    bhuman_play_ball::Field field{pitch.x,pitch.y,f.goalWidth,f.goalAreaLength,
        f.penaltyAreaLength,f.circleRadius,f.penaltyDist};
    field.penaltyHalfWidth=pitch.penY;
    return field;
}

void Brain::SetPlayFrame::collectMates(Scene& scene, const Formation& lineup, bool selfCanTake) {
    for (const auto& p:lineup.formationPlayers) {
        if (p.id==self) continue;
        const auto& mate=d.tmStatus[p.id-1];
        const double age=brain.teamReportAge(mate);
        const auto& model = r.players[p.id];
        const bool tracked = own && model.valid();
        if (!mate.coordination.poseValid || age<0. || (age>3.6 && !tracked)) continue;
        const auto position = tracked ? model.position :
            age <= 2.3 ? brain.teammatePosePosition(p.id,mate.trackedPosition) : mate.trackedPosition;
        scene.teammatePoses.push_back(position);
        if (selfCanTake && tracked && p.id == r.receiver)
            RCLCPP_INFO_THROTTLE(brain.get_logger(), *brain.get_clock(), 500,
                "team_setplay model kind=%s player=%d radio_age=%.3f radio=(%.2f,%.2f) estimate=(%.2f,%.2f) "
                "variance=%.3f vision_age=%.3f generation=%u",
                set_play::name(kind), p.id, age, mate.robotPoseToField.x, mate.robotPoseToField.y, position.x, position.y,
                model.variance(), model.lastVision < 0. ? -1. : now - model.lastVision, model.generation);
        if (!selfCanTake) continue;
        const bool available=model.freeKickAvailable(now,mate.coordination.poorLocalization);
        scene.mates.push_back({p.id,position,p.id==keeper,brain.config->enableCom && available &&
            mate.trustedSourceTime && team_play::supported(mate.intent)});
    }
}

void Brain::SetPlayFrame::collectObstacles(Scene& scene, bool selfCanTake) {
    auto& restartObstacles=scene.restartObstacles;
    auto& restartReceivers=scene.restartReceivers;
    const auto predictedWall=selfCanTake ? set_play::opponentWall(kind,r.anchor,pitch) : team_play::Point{};
    for (const auto& o:d.getRobots()) {
        const double age=brain.msecsSince(o.timePoint);
        if (age < 0. || age > set_play::RestartObstacles::freshMs)
            continue;
        const auto p=xy(o.posToField);
        auto shirt = bhuman_play_ball::shirt(o.color, d.teamShirtColors, d.opponentShirtColors);
        const bool opponent = shirt == bhuman_play_ball::Shirt::opponent;
        // Use the exact detection-to-track link. A missing track must not erase
        // an observed obstacle, even when it falls outside the tracker range.
        const auto track = std::find_if(brain.visualTracks_.begin(), brain.visualTracks_.end(), [&](const auto& t) {
            return o.visualTrackId && t.trackId == o.visualTrackId && t.time == o.timePoint;
        });
        const auto identity = track != brain.visualTracks_.end() ? track->passIdentity : pass_identity::Decision{};
        if (selfCanTake && track != brain.visualTracks_.end() && track->shirt == bhuman_play_ball::Shirt::opponent)
            shirt = bhuman_play_ball::Shirt::opponent;
        const bool fallen = o.label == "FallenRobot";
        const bool uncertainDepth = selfCanTake && o.range > pass_identity::nearRange &&
            (o.boundingBox.ymin <= 1 || std::abs(p.x) > pitch.x || std::abs(p.y) > pitch.y ||
             (track != brain.visualTracks_.end() && track->sightings < 3));
        restartObstacles.observeRobot(p, o.obstacleHalfWidth, fallen, shirt, identity, selfPose,
                                      selfCanTake ? &predictedWall : nullptr, uncertainDepth);
        if (!own && (kind==set_play::Kind::throwIn || corner) && opponent && !fallen &&
            std::isfinite(o.confidence) && o.confidence>=50.)
            restartReceivers.push_back(p);
    }
    if (!own || selfCanTake) {
        // Keep identified opponents in the sector wheel through head turns.
        // Never promote an ambiguous shirt to a second, opposing track.
        for (const auto& o : brain.fieldOpponents()) {
            if (o.age > team_world::OpponentModel::interceptionAge || (own && !o.identified)) continue;
            if (!restartObstacles.opponentNear(o.position)) restartObstacles.opponents.push_back(o.position);
            if (!own && (corner || kind == set_play::Kind::throwIn) && o.identified && !o.fallen &&
                std::none_of(restartReceivers.begin(), restartReceivers.end(), [&](const auto& p) {
                    return team_play::distance(p, o.position) < .48;
                }))
                restartReceivers.push_back(o.position);
        }
    }
    if (selfCanTake) {
        const auto& odom = d.robotPoseToOdom;
        const auto& pose = d.robotPoseToField;
        for (const auto& track : brain.visualTracks_) {
            if (track.post) continue;
            const bool scanned = r.scan.start >= 0. && track.time.seconds() >= r.scan.start;
            if (!scanned && track.shirt != bhuman_play_ball::Shirt::opponent) continue;
            const double age = brain.msecsSince(track.time);
            if (age <= set_play::RestartObstacles::freshMs && track.time == brain.lastDetectionFrameTime_)
                continue;
            const auto rel =
                field_localization::relative({odom.x, odom.y, odom.theta}, {track.odom.x, track.odom.y, 0.});
            const auto field = field_localization::compose({pose.x, pose.y, pose.theta}, rel);
            const team_play::Point p{field.x(), field.y()};
            if (scanned) {
                const bool weak = track.passOnly && (track.clipped || std::abs(p.x) > pitch.x ||
                                                      std::abs(p.y) > pitch.y);
                restartObstacles.rememberScanned(p, age, track.sightings, track.radius, track.fallen > .52,
                                                 track.passShirt, track.passIdentity, weak);
            } else restartObstacles.rememberOpponent(p, age, track.sightings);
        }
        restartObstacles.addOccludedWallRisk(predictedWall);
    }
}

void Brain::SetPlayFrame::support(const Formation& lineup, const Gaze& gaze) {
    const int slot=lineup.slot;
    const auto& assignment=lineup.assignment;
    const auto& focus=gaze.focus;
    const auto& look=gaze.look;
    const auto faceHeading=gaze.faceHeading;
    const bool trackCornerPass=gaze.trackCornerPass;
    bool ratedSupport=false;
    const auto& defense=d.restartDefense;
    if (self==keeper) {
        const auto goal=keeper_position::guard(look,-pitch.x,pitch.post,f.goalAreaLength,pitch.y);
        const auto guard=set_play::legalSupport(own && goalKick?team_play::Point{-pitch.boxX-.15,0.}:
            goal.point,r.anchor,pitch,own?1.05:defense->radius);
        d.restartTarget={guard.x,guard.y,own && goalKick?faceHeading:goal.yaw};
        d.restartMove=released;
    } else if (!own && self==r.wallPlayer) {
        const auto p=r.wall.update(kind,focus,pitch);
        d.restartTarget={p.x,p.y,pass_plan::faceBall(p,focus,faceHeading)};
        d.restartMove=released;
    } else if (slot>=0 && corner && !own) {
        Scene scene{};
        collectObstacles(scene,false);
        const auto& restartReceivers=scene.restartReceivers;
        const auto mark=set_play::cornerCover(assignment,slot,r.anchor,pitch,restartReceivers);
        if (trackCornerPass) brain.cornerSecondBall_.observe(slot,mark,placementNow);
        d.restartTarget={mark.x,mark.y,faceHeading};
        // A high attack rating or a change in the marking target must
        // not stop the defender metres away. SetPlayPosition brakes
        // near the target; don't walk on noisy centimetre-scale changes.
        d.restartMove=released && (team_play::distance(selfPose,mark)>.18 ||
            std::abs(team_play::angle(faceHeading-d.robotPoseToField.theta))>.23 || !defense->legal(selfPose));
        RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),350,
            "team_setplay corner_cover slot=%d wall=%d opponents=%zu home=(%.2f,%.2f) target=(%.2f,%.2f) rolling=%d",
            slot,r.wallPlayer,restartReceivers.size(),assignment.slots[slot].home.x,assignment.slots[slot].home.y,
            mark.x,mark.y,trackCornerPass);
    } else if (slot>=0) {
        Scene scene{};
        collectMates(scene,lineup,false);
        collectObstacles(scene,false);
        const auto& restartReceivers=scene.restartReceivers;
        // The selected template is the base of the positional role,
        // not a fixed destination. Search its cell for a pass outlet
        // on attack and for cover/marking on defence.
        const auto reference=d.sentTeamCoordination.poseValid && brain.msecsSince(d.sendTime)<4000. ?
            xy(d.sentTeamPose):selfPose;
        // Both dedicated opponent kick-in layouts give their first slot
        // to the central midfielder. Keep the wall and the other roles.
        const bool screenThrow=!own && kind==set_play::Kind::throwIn && slot==0 &&
            assignment.slots[slot].role==formation::Role::midfielder;
        const auto position=formation::support(brain.restartPositionRole_,assignment,slot,selfPose,
            d.robotPoseToField.theta,focus,true,passField(),scene.teammatePoses,scene.restartObstacles.opponents,placementNow,
            unsigned(self),reference,own,own && goalKick ? pitch.boxY : 0.,
            screenThrow?&restartReceivers:nullptr,brain.passRolloutDeceleration_);
        if (screenThrow)
            RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),1200,
                "team_setplay throw_in_cover player=%d visible_opponents=%zu home=(%.2f,%.2f) target=(%.2f,%.2f) walk=%d",
                self,restartReceivers.size(),assignment.slots[slot].home.x,assignment.slots[slot].home.y,
                position.position.x,position.position.y,position.walk);
        const auto p=own?set_play::legalSupport(position.position,r.anchor,pitch,1.05):position.position;
        d.restartTarget={p.x,p.y,position.yaw};
        d.restartMove=released &&
            (position.walk || (own?team_play::distance(selfPose,r.anchor)<1.05:!defense->legal(selfPose)));
        ratedSupport=true;
    }
    routeSupport(gaze,ratedSupport);
}

void Brain::SetPlayFrame::routeSupport(const Gaze& gaze, bool ratedSupport) {
    const auto& incoming=brain.incomingPass_;
    if (own && !r.releasedTakers[self-1] && !brain.restartTouch_.waiting &&
        incoming.sender && !r.releasedTakers[incoming.sender-1] && d.receiveRequested &&
        (incoming.sender==r.owner || (r.owner==0 && d.tmStatus[incoming.sender-1].coordination.taker==incoming.sender)) &&
        released) {
        const auto p=xy(d.receiveTarget);
        const auto safe=incoming.flyingAt>0.?p:set_play::legalSupport(p,r.anchor,pitch,1.05);
        d.restartTarget={safe.x,safe.y,d.receiveTarget.theta};
        d.restartLook=d.receiveLook;
        d.restartMove=true;
        d.restartReceiving=true;
    }
    if (!ratedSupport || d.restartReceiving) brain.restartPositionRole_.reset();
    if ((d.restartMove || (ratedSupport && released)) &&
        (!own || incoming.flyingAt==0.)) {
        auto destination=xy(d.restartTarget);
        if (own && !d.restartReceiving && r.owner>0) {
            const auto& taker=d.tmStatus[r.owner-1];
            if (sameRestart(taker) && taker.intent.offerTo>0 && taker.intent.offerTo!=self &&
                taker.intent.token && team_play::supported(taker.intent)) {
                const auto yield=set_play::yieldPassLane(selfPose,destination,r.anchor,
                    team_play::target(taker.intent),pitch);
                const bool changed=team_play::distance(yield,destination)>.10;
                if (changed)
                    RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),800,
                        "team_setplay yield_lane taker=%d receiver=%d token=%u to=(%.2f,%.2f)",
                        r.owner,taker.intent.offerTo,unsigned(taker.intent.token),yield.x,yield.y);
                d.restartMove=d.restartMove || changed;
                destination=yield;
            }
        }
        const auto waypoint=own?set_play::keepClearOnRoute(selfPose,destination,r.anchor,pitch,1.05):
            d.restartDefense->route(selfPose,destination);
        d.restartTarget.x=waypoint.x;
        d.restartTarget.y=waypoint.y;
        if (!own && self==r.wallPlayer)
            d.restartTarget.theta=pass_plan::faceBall(
                set_play::isStagingWaypoint(waypoint,destination)?selfPose:waypoint,gaze.look,gaze.faceHeading);
    }
    if (d.restartMove)
        RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),800,
            "team_setplay pose kind=%s own=%d target=(%.2f,%.2f) look=(%.2f,%.2f) yaw_deg=%.1f face_deg=%.1f",
            set_play::name(kind),own,d.restartTarget.x,d.restartTarget.y,d.restartLook.x,d.restartLook.y,
            d.robotPoseToField.theta*180./M_PI,d.restartTarget.theta*180./M_PI);
}

bool Brain::SetPlayFrame::trackKickDeparture() {
    if (!r.departed && r.departure.state==Departure::State::confirmed) {
        r.departed=true;
        r.departedAt=now;
        coordination.passArmed=false;
        guardTaker(brain,brain.restartTouch_);
        RCLCPP_INFO(brain.get_logger(),"team_setplay departed kind=%s taker=%d receiver=%d token=%u origin=(%.2f,%.2f) evidence_s=%.3f",
            set_play::name(kind),self,r.receiver,unsigned(r.token),r.departure.fieldOrigin.x,
            r.departure.fieldOrigin.y,r.departure.last-r.departure.since);
    }
    if (!r.departed) return false;
    d.passDeparted=true;
    d.restartMove=released && selfReady && self!=keeper;
    if (own && goalKick && self==keeper && released) {
        // Free the keeper to cover goal on local departure; the next
        // referee packet may still describe the goal kick. Stay clear of
        // the moving ball and leave its second touch to another player.
        const auto look=local || team ? ball : r.passArmed ? r.target : r.anchor;
        const auto cover=keeper_position::guard(look,-pitch.x,pitch.post,f.goalAreaLength,pitch.y);
        const auto target=set_play::keepClearOnRoute(selfPose,cover.point,look,pitch,.42);
        d.restartTarget={target.x,target.y,cover.yaw};
        d.restartStagingWaypoint=set_play::isStagingWaypoint(target,cover.point);
        d.restartMove=true;
        face(look);
        RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),800,
            "team_keeper restart_recover target=(%.2f,%.2f) ball=(%.2f,%.2f)",
            target.x,target.y,look.x,look.y);
    }
    // A confirmed off-route touch still prohibits a second kick. Only
    // an independently confirmed pass may announce flight to a receiver.
    if (r.passArmed && !r.passLaunched && intent.offerTo) {
        const auto seen=brain.flightObservation();
        const auto result=local && seen.stamp<=placementNow && placementNow-seen.stamp<.24 ?
            pass_plan::observeLaunch(r.launch,r.departure.fieldOrigin,r.target,seen.position,
                                     seen.velocity,seen.stamp):pass_plan::Departure::still;
        if (result==pass_plan::Departure::onRoute) {
            r.passLaunched=true;
            RCLCPP_INFO(brain.get_logger(),"team_setplay released kind=%s taker=%d receiver=%d token=%u",
                set_play::name(kind),self,r.receiver,unsigned(r.token));
        } else if (now-r.departedAt>.55 || result==pass_plan::Departure::offRoute) {
            intent.offerTo=0;
            RCLCPP_INFO(brain.get_logger(),"team_setplay no_flight kind=%s taker=%d receiver=%d token=%u reason=%s",
                set_play::name(kind),self,r.receiver,unsigned(r.token),
                result==pass_plan::Departure::offRoute?"off_route":"unconfirmed");
        }
    } else if (!r.passArmed) intent.offerTo=0;
    if (r.passLaunched) intent.tactic|=team_play::flightBit;
    return true;
}

Brain::SetPlayFrame::Approach Brain::SetPlayFrame::approach(const std::vector<team_play::Point>& shotBlockers) {
    const auto stagingBall=nearPlacement?ball:r.anchor;
    // The ball-to-goal waiting pose is independent of the current receiver.
    const double waitingHeading=bhuman_play_ball::bearing(stagingBall,{pitch.x,0.});
    const auto waiting=set_play::waitingPose(stagingBall,waitingHeading,pitch);
    const auto taker=selfPose;
    const auto staging=set_play::approachWaitingPose(taker,waiting,stagingBall,pitch,r.approachSide,shotBlockers);
    const double ballRange=team_play::distance(taker,stagingBall);
    const double poseError=team_play::distance(taker,waiting);
    if (!r.approachProgressAt || poseError<r.approachProgressRange-.20) {
        r.approachProgressAt=now;
        r.approachProgressRange=poseError;
    }
    const double error=std::abs(team_play::angle(waitingHeading-d.robotPoseToField.theta));
    const bool waitingPoseReached=set_play::waitingPoseReached(taker,waiting,stagingBall,error,r.stagedAt>0.,kind);
    if (!r.readySince) {
        d.restartLook={stagingBall.x,stagingBall.y,0.};
        if (waitingPoseReached && r.stagedAt==0.) {
            r.stagedAt=now;
            RCLCPP_INFO(brain.get_logger(),"team_setplay staged kind=%s ball_range=%.2f pose_error=%.2f",
                set_play::name(kind),ballRange,poseError);
        } else if (!waitingPoseReached) r.stagedAt=0.;
    }
    const double elapsed=std::max(0.,now-r.unpaused);
    // B-Human reserves seven seconds to adjust and kick. If real robot
    // avoidance prevents reaching the stand pose, transfer to the kick's
    // own approach before spending the entire restart on the same waypoint.
    constexpr double adjustmentSeconds=7., halfTimeWaitingFactor=.10;
    const bool releaseAllowed=(r.secondsRemaining>0 && r.secondsRemaining<=adjustmentSeconds) ||
        (d.teamSecondsRemaining>0 && d.teamSecondsRemaining*halfTimeWaitingFactor<=adjustmentSeconds);
    const bool stalled=now-r.approachProgressAt>3.2 && !waitingPoseReached &&
        ballRange<2.15 && nearPlacement;
    const double wait=r.stagedAt>0.?now-r.stagedAt:0.;
    const bool atKickPose=waitingPoseReached || (poseError<.30 && error<20.*bhuman_play_ball::degree);
    const double approachHeading=set_play::stagingHeading(taker,staging,waiting,stagingBall,waitingHeading);
    return {stagingBall,ballRange,wait,elapsed,waitingPoseReached,atKickPose,releaseAllowed,stalled,
            {staging.x,staging.y,approachHeading},set_play::isStagingWaypoint(staging,waiting),poseError,waitingHeading};
}

template<typename Clearance>
void Brain::SetPlayFrame::publishChoice(const Scene& scene, const set_play::Decision& plan, const Approach& stage,
                                       const Clearance& clearTarget) {
    const int previous=r.receiver;
    const auto& choice=plan.choice;
    r.direct=choice.action==bhuman_play_ball::Choice::shoot;
    r.strong=r.direct && plan.shot.strong;
    r.receiver=choice.receiver;
    r.passRating=choice.pass.rating;
    if (r.receiver) {
        r.target=choice.pass.target;
        // An offer notifies the receiver. Preserve readiness and delivery state when
        // the target moves but the receiver stays the same.
        if (previous!=r.receiver || !r.token)
            r.token=static_cast<uint8_t>(1+(self-1)*23+(brain.teamPassSequence_++%23));
        intent.offerTo=r.receiver; intent.token=r.token;
        intent.targetX=team_play::coordinate(r.target.x); intent.targetY=team_play::coordinate(r.target.y);
    } else {
        r.token=intent.token=intent.offerTo=0;
        r.target=r.direct ? plan.shot.target : clearTarget().target;
    }
    const auto nearestOutlet=[&] {
        double nearest=std::numeric_limits<double>::infinity();
        for (const auto& m:scene.mates)
            if (!m.keeper && m.available)
                nearest=std::min(nearest,team_play::distance(stage.origin,m.position));
        return std::isfinite(nearest) ? nearest : -1.;
    };
    RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),500,
        "team_setplay select kind=%s old=%d receiver=%d token=%u rating=%.3f shot=%.3f direct=%d "
        "score=%.3f wait=%.2f target=(%.2f,%.2f) mates=%zu nearest_outlet=%.2f rivals=%zu risks=%zu wall_occluded=%d combined=%.3f",
        set_play::name(kind),previous,r.receiver,unsigned(r.token),r.passRating,choice.shot,r.direct,
        choice.value,stage.wait,r.target.x,r.target.y,scene.mates.size(),nearestOutlet(),
        scene.restartObstacles.opponents.size(),scene.restartObstacles.risks.size(),
        scene.restartObstacles.wallOccluded,choice.pass.combinedRating);
}

void Brain::SetPlayFrame::validateReceiver(const Scene& scene, const set_play::Decision& plan) {
    const auto mate=std::find_if(scene.mates.begin(),scene.mates.end(),[&](const auto& m) {
        return m.id==r.receiver && m.available;
    });
    const char* reject=nullptr;
    if (mate==scene.mates.end()) reject="receiver_unavailable";
    else if (const auto length=plan.passLength(ball,xy(d.ball.posToRobot),mate->position))
        r.passLength=*length;
    else reject="low_rating";
    if (reject) {
        RCLCPP_INFO(brain.get_logger(),"team_setplay fallback kind=%s receiver=%d token=%u reason=%s combined=%.3f",
            set_play::name(kind),r.receiver,unsigned(r.token),reject,plan.choice.pass.combinedRating);
        r.receiver=0;
        r.token=intent.token=intent.offerTo=0;
    }
}

void Brain::SetPlayFrame::updateKick(const Scene& scene) {
    const auto field=passField();
    const auto& mates=scene.mates;
    const auto& restartObstacles=scene.restartObstacles;
    const auto& obstacles=restartObstacles.opponents;
    const auto& outletBlockers=restartObstacles.bodies;
    std::vector<team_play::Point> shotBlockers;
    shotBlockers.reserve(obstacles.size()+outletBlockers.size()+scene.teammatePoses.size());
    shotBlockers.insert(shotBlockers.end(),obstacles.begin(),obstacles.end());
    for (const auto& body : outletBlockers)
        shotBlockers.push_back(body.position);
    shotBlockers.insert(shotBlockers.end(),scene.teammatePoses.begin(),scene.teammatePoses.end());
    const auto stage=approach(shotBlockers);
    const auto origin=stage.origin;
    const double ballRange=stage.ballRange;
    const double wait=stage.wait;
    const bool allowGoalKickShot=brain.get_parameter("strategy.team_play.allow_goal_kick_shot").as_bool();
    const auto finishWait=[&] {
        return set_play::finishWait(r.receiver,r.passRating,wait,stage.elapsed,r.secondsRemaining);
    };
    // Use ClearBall when ClearTargetProvider finds a target, otherwise DribbleToGoal.
    // Do not invent a pass target when nobody can receive.
    std::vector<team_play::Point> clearBlockers;
    std::optional<bhuman_play_ball::Kick> clearance;
    const auto clearTarget = [&]() {
        if (!clearance) {
            clearBlockers = obstacles;
            for (const auto& body : outletBlockers)
                if (!body.teammate) clearBlockers.push_back(body.position);
            constexpr double noHeading=std::numeric_limits<double>::quiet_NaN();
            clearance=bhuman_play_ball::freeKickClear(origin,field,mates,clearBlockers,
                brain.passRolloutDeceleration_,set_play::directAllowed(kind,allowGoalKickShot),
                r.clearHeading.value_or(noHeading),ballRange);
            if (clearance->rating>=0.)
                r.clearHeading=bhuman_play_ball::bearing(origin,clearance->target);
            else r.clearHeading.reset();
        }
        return *clearance;
    };
    bool immediate = false;
    bool reacquire = false;
    set_play::Decision plan;
    // PassToTeammate aborts if the receiver disappears before execution.
    // Packet gaps retain the model; a penalty or explicit fall removes it.
    // Once motion has accepted this kick, preserve its token and direction
    // until the departure tracker has finished checking for a real touch.
    const bool lostReceiver=r.readySince && r.receiver && !r.passArmed &&
        !r.players[r.receiver].valid();
    if (lostReceiver) {
        RCLCPP_INFO(brain.get_logger(),"team_setplay fallback kind=%s receiver=%d token=%u reason=receiver_lost",
            set_play::name(kind),r.receiver,unsigned(r.token));
        r.receiver=r.token=intent.offerTo=intent.token=0;
        r.readySince=0.;
        r.requestedAfter=0;
        r.departure={};
    }
    if (!r.readySince) {
        r.planAt=now;
        const int previous=r.receiver;
        plan=set_play::decide(kind,origin,ballRange,field,mates,restartObstacles,
            shotBlockers,previous,r.direct ? &r.target : nullptr,r.strong,r.secondsRemaining,
            clearTarget,allowGoalKickShot);
        immediate=plan.immediate();
        publishChoice(scene,plan,stage,clearTarget);
        // A ready KickAtGoal can skip the initial wait. Once waiting, finish
        // the sweep even if this frame briefly opens a shooting lane.
        const bool canScan=(!immediate || r.scan.start>=0.) && !stage.releaseAllowed &&
            wait<set_play::Scan::maxWait && brain.tree->getEntry<bool>("odom_calibrated") && !brain.poorFieldLocalization();
        d.restartScanYaw=r.scan.update(now,stage.waitingPoseReached,placedLocal,canScan,!immediate && !finishWait());
        reacquire=r.scan.waitingForBall(local,seenAt);
        if (d.restartScanYaw)
            RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),400,
                "team_setplay scan kind=%s yaw=%.2f wait=%.2f mates=%zu rivals=%zu bodies=%zu",
                set_play::name(kind),*d.restartScanYaw,wait,mates.size(),obstacles.size(),outletBlockers.size());
        if (reacquire && now>r.scan.ballAfter+.65) d.restartLookValid=false;
    }
    const bool pending=d.restartScanYaw.has_value();
    // GoToBallWaitAndKick's first two seconds count towards PassToTeammate.
    const bool stoppedWaiting=wait>=set_play::Scan::maxWait || stage.releaseAllowed ||
        (stage.stalled && (immediate || r.receiver || now-r.approachProgressAt>6.));
    const double displacement=team_play::distance(ball,r.anchor);
    const bool canStart=placedLocal && displacement<.58 && brain.bhumanBallUsable();
    d.restartKick=(r.readySince>0. && brain.bhumanBallUsable()) ||
        (!pending && !reacquire && canStart && ((immediate && stage.atKickPose) || finishWait() || stoppedWaiting));
    if (!r.readySince && wait>=set_play::Scan::maxWait && !d.restartKick)
        RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),1200,
            "team_setplay kick_wait kind=%s wait=%.2f local=%d placed=%d speed=%.2f displacement=%.2f "
            "can_start=%d reacquire=%d",
            set_play::name(kind),wait,local,placedLocal,d.ballEstSpeed,displacement,canStart,reacquire);
    d.restartDirect=r.direct;
    d.restartTarget=stage.target;
    d.restartMove=!r.readySince && !d.restartKick && !r.stagedAt &&
        !pending && !reacquire;
    d.restartStagingWaypoint=stage.stagingWaypoint;
    if (d.restartMove)
        RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),1100,
            "team_setplay approach kind=%s ball_range=%.2f pose_error=%.2f route_clearance=%.2f detour=%d local=%d yaw_deg=%.1f approach_deg=%.1f wait_deg=%.1f",
            set_play::name(kind),ballRange,stage.poseError,
            set_play::stagingSegmentClearance(selfPose,xy(stage.target),origin),r.approachSide,nearPlacement,
            d.robotPoseToField.theta*180./M_PI,stage.target.theta*180./M_PI,stage.waitingHeading*180./M_PI);
    if (d.restartKick && r.readySince==0.) {
        // Freeze the selected ray and native kick strength on entering kick.
        // A timeout ends the wait, never the final minimum-quality check.
        if (r.receiver) validateReceiver(scene,plan);
        r.readySince=now;
        r.requestedAfter=std::max<int64_t>(1,brain.get_clock()->now().nanoseconds());
        observeKick(-1.);
        if (r.departure.last>=0.) coordination.passOrigin=r.departure.fieldOrigin;
        if (!r.receiver && !r.direct) {
            const auto kick=clearTarget();
            r.dribble=kick.rating<0.;
            r.target=kick.rating>=0. ? kick.target :
                bhuman_play_ball::dribbleTarget(ball,field,clearBlockers);
            r.passLength=kick.rating>=0. ? kick.length : team_play::distance(ball,r.target);
        } else if (r.direct) r.passLength=kick_distance::maximum;
        r.kickHeading=bhuman_play_ball::bearing(ball,r.target);
        RCLCPP_INFO(brain.get_logger(),"team_setplay execute kind=%s taker=%d receiver=%d token=%u target=(%.2f,%.2f) length=%.2f heading_deg=%.1f direct=%d named_pass=%d wait=%.2f",
            set_play::name(kind),self,r.receiver,unsigned(r.token),r.target.x,r.target.y,r.passLength,
            r.kickHeading*180./M_PI,d.restartDirect,r.receiver!=0,wait);
    }
}
