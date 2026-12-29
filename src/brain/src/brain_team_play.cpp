#include "brain_team_play_detail.h"
#include "utils/pass_plan.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>

using brain_team_play_detail::point;

double Brain::worldTime() const {
    if (useSimBallModel_ && simTeamTime_ >= 0.) return simTeamTime_;
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void Brain::updateSharedBall(const std::vector<int>& peers) {
    auto& d = *data;
    const double now = worldTime();
    const auto state = tree->getEntry<std::string>("gc_game_state");
    const bool active = (state == "PLAY" || state == "SET") && d.tmImAlive &&
        d.recoveryState == RobotRecoveryState::IS_READY && !tree->getEntry<bool>("gc_play_stopped") &&
        d.realGameSubState != "PENALTYSHOOT";
    const int placement = d.restartKind == set_play::Kind::goalKick || d.restartKind == set_play::Kind::corner ?
        set_play::restartContext(d.restartKind, tree->getEntry<bool>("gc_is_sub_state_kickoff_side")) : 0;
    std::vector<team_world::BallSource> reports;
    reports.reserve(peers.size() + 1);
    if (d.sentBallKnown && d.sentBallTime >= 0. && team_play::upright(d.sentTeamIntent) &&
        !d.sentTeamCoordination.ballDisappeared && !ballVisibility_.disappeared()) {
        reports.push_back({d.sentBall, d.sentBallTime, static_cast<uint32_t>(d.sendId), point(d.sentTeamPose)});
    }
    for (int i : peers) {
        const auto& mate = d.tmStatus[i];
        if (!mate.ballLocationKnown || mate.coordination.ballDisappeared || !team_play::upright(mate.intent) ||
            (mate.modernRadio && !mate.trustedSourceTime)) continue;
        const auto packet = mate.modernRadio ? (uint64_t{mate.radioSequence.session} << 32) | mate.poseSequence :
            static_cast<uint32_t>(mate.communicationSequence);
        const auto sentAt = useSimBallModel_ && simTeamTime_ >= 0. ?
            (mate.simSourceTime >= 0. ? mate.simSourceTime : now - teamReportAge(mate)) :
            std::chrono::duration<double>(mate.receivedAt.time_since_epoch()).count() - mate.ageOnArrival;
        reports.push_back({{i + 1, point(mate.ballPosToField), mate.ballVelocity, mate.ballAge, 0.,
            mate.ballRange, mate.ballConfidence, mate.coordination.poorLocalization},
            sentAt, packet, point(mate.robotPoseToField)});
    }
    const auto& f = config->fieldDimensions;
    const auto fused = teamBallModel_.update(now, active, placement, reports,
        {f.length * .5, f.width * .5}, std::max(.05, -ballTrackingParameters_.friction));
    const bool known = fused.sources > 0;
    d.teamBallAge = fused.age;
    d.tmBallVelocity = fused.velocity;
    tree->setEntry<bool>("tm_ball_pos_reliable", known);
    if (active)
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
            "team_world sources=%d ball=(%.2f,%.2f) velocity=(%.2f,%.2f) age=%.3f local_age=%.3f disappeared=%d",
            fused.sources, fused.position.x, fused.position.y, fused.velocity.x, fused.velocity.y,
            fused.age, strategyBallAge(), ballVisibility_.disappeared());
    if (!known) return;
    d.tmBall.posToField = {fused.position.x, fused.position.y, 0.};
    updateRelativePos(d.tmBall);
    if (!tree->getEntry<bool>("ball_location_known")) {
        d.ball.posToField = d.tmBall.posToField;
        updateRelativePos(d.ball);
        d.robotBallAngleToField = std::atan2(fused.position.y - d.robotPoseToField.y,
            fused.position.x - d.robotPoseToField.x);
    }
}

bool Brain::updateOpeningPass(int owner, const std::vector<int>& peers, bool playing, bool upright) {
    auto& d=*data;
    auto& p=openingPass_;
    if (!openingKickoff_.playing() || !playing || !p.receiver || p.completed || !config->enableCom ||
        !client->usesBHuman() || !client->kickSpeedSupported() || d.kickoffTaker<=0) return false;
    const auto token=openingKickoff_.token();
    const auto self=config->playerId;
    const bool simulated=useSimBallModel_ && simTeamTime_>=0.;
    const double now=simulated?simTeamTime_:get_clock()->now().seconds();
    if (p.at<0.) {
        p.at=now;
        if (d.kickoffTaker==self)
            RCLCPP_INFO(get_logger(),"team_opening_pass plan taker=%d receiver=%d token=%u slot=(%.2f,%.2f)",
                self,p.receiver,unsigned(token),p.nominal.x,p.nominal.y);
    }
    const double elapsed=now-p.at;
    // The six-second reception timeout must not shorten the referee's own
    // kickoff window, or redirect its first kick while the ball is at centre.
    // A longer READY wait can put the kick near the six-second setup timeout.
    // Keep the addressed flight visible for the ball's trip, without creating
    // another kick or keeping other players in their starting positions.
    const bool reportingFlight=self==d.kickoffTaker && p.flightAt>=0. && now-p.flightAt<3.;
    if ((elapsed>6. && !d.isKickingOff && !reportingFlight) || d.penalty[p.receiver-1]!=PENALTY_NONE ||
        tree->getEntry<bool>("ball_out")) {
        p.scan={};
        return false;
    }
    const auto ball=point(d.ball.posToField);
    const double ballAge=strategyBallAge();
    const bool fresh=tree->getEntry<bool>("ball_location_known") && ballAge>=0. && ballAge<.22;
    const auto reportFlight=std::any_of(peers.begin(),peers.end(),[&](int i) {
        const auto& mate=d.tmStatus[i];
        return mate.intent.token==token && mate.intent.offerTo==p.receiver &&
            team_play::inFlight(mate.intent) && teamReportAge(mate)<1.25;
    });
    const auto& receiver=d.tmStatus[p.receiver-1];
    const bool taken=(self==p.receiver && d.receiveClaim && incomingPass_.opening) ||
        (teamReportAge(receiver)<1.25 && team_play::possession(receiver.intent) &&
         team_play::acknowledged(receiver.intent)==token);
    if (taken || (self==p.receiver && incomingPass_.opening &&
                  (incomingPass_.finished || incomingPass_.release.released))) {
        if (self==d.kickoffTaker) p.completed=true;
        else p.at=now-7.;
        return false;
    }
    // Teammates continue to give a lateral (or slightly backward) pass room
    // after the referee frees the ball; the usual forward-pass lane gate
    // is intentionally left alone.
    if (self!=d.kickoffTaker) {
        const bool receiverHold=self==p.receiver &&
            opening_pass::keepReceiverInSlot(p.nominal,fresh?std::optional<team_play::Point>{ball}:std::nullopt,elapsed);
        if (self==p.receiver && incomingPass_.opening && d.receiveRequested) {
            d.receiveActive=true;
            tree->setEntry<bool>("team_receive_active",true);
        } else if (receiverHold || elapsed<1.6 || d.isKickingOff || (reportFlight && elapsed<4.)) {
            d.openingPassHolding=true;
        } else return false;
        d.shotTargetValid=false;
        d.teamIntent.offerTo=0;
        return true;
    }
    if (!upright || ((owner!=self || !d.isKickingOff) && !p.requestedAfter)) return false;
    const double receiverAge=teamReportAge(receiver);
    const bool available=receiver.isAlive && receiver.coordination.poseValid && team_play::upright(receiver.intent) &&
        receiverAge>=0.;
    const bool reported=available && receiver.trustedSourceTime && receiverAge<2.5;
    if (!p.requestedAfter) {
        d.shotTargetValid=false;
        d.teamIntent.offerTo=0;
        const auto live=available && receiverAge<=2.3 ?
            teammatePoseFilters_[p.receiver].estimate() : teammate_pose::Estimate{};
        const auto trustedRadio=reported && receiverAge<=2.3 && !receiver.coordination.poorLocalization ?
            std::optional<team_play::Point>{receiver.trackedPosition} : std::nullopt;
        const double seenAt=simulated?simBallSeenTime_:d.ball.timePoint.seconds();
        const bool local=fresh && d.ballDetected && seenAt>=0. && seenAt<=now;
        const bool placed=local && team_play::distance(ball,{})<=.45 && d.ballEstSpeed<=.35;
        const bool localized=tree->getEntry<bool>("odom_calibrated") && !poorFieldLocalization();
        auto& scan=p.scan;
        const auto estimate=scan.observe(now,receiver.radioSequence.session,
            localized && team_play::upright(receiver.intent),p.nominal,live);
        const auto aim=scan.aim(p.nominal,trustedRadio);
        const auto relative=d.field2robot({aim.x,aim.y,0.});
        const bool starting=scan.head.start<0.;
        const auto yaw=scan.update(now,placed,localized,ball,std::atan2(relative.y,relative.x));
        const bool reacquire=scan.head.waitingForBall(local,seenAt);
        if (yaw && starting)
            RCLCPP_INFO(get_logger(),"team_opening_pass scan taker=%d receiver=%d token=%u yaw=%.3f",
                self,p.receiver,unsigned(token),*yaw);
        if (yaw || reacquire || !placed) {
            // After the initial look back, let the normal camera search recover
            // a lost ball. The offer still requires a post-sweep local frame.
            if (yaw || (reacquire && now<=scan.head.ballAfter+.65)) {
                const auto back=d.field2robot({scan.ball.x,scan.ball.y,0.});
                const double pitch=yaw ? set_play::Scan::pitch :
                    std::atan2(config->robotHeight-.095,std::hypot(back.x,back.y));
                tree->setEntry<double>("opening_scan_pitch",pitch);
                tree->setEntry<double>("opening_scan_yaw",yaw ? *yaw : std::atan2(back.y,back.x));
                tree->setEntry<bool>("team_opening_scan",true);
            }
            d.openingPassHolding=true;
            traceOpeningPass(yaw?"scanning":reacquire?"reacquire":"placement",elapsed,-1.,false);
            return true;
        }
        const auto target=opening_pass::passTarget(ball,p.nominal,trustedRadio,elapsed,estimate);
        if (!target) {
            d.openingPassHolding=d.isKickingOff;
            return d.openingPassHolding;
        }
        p.origin=p.departure.strikeFrom=ball;
        p.target=target->point;
        std::vector<team_play::Point> blockers;
        for (const auto& obstacle:visualObstacleView()) {
            const auto position=d.robot2field({obstacle.center.x,obstacle.center.y,0.});
            const auto obstaclePoint=point(position);
            if (team_play::distance(obstaclePoint,p.target)>.48 &&
                team_play::distance(obstaclePoint,ball)>.48)
                blockers.push_back(obstaclePoint);
        }
        p.length=opening_pass::rollLength(p.origin,p.target,
            team_play::laneClearance(p.origin,p.target,blockers),openingRolloutDeceleration_);
        p.requestedAfter=get_clock()->now().nanoseconds();
        const bool visual=target->source==opening_pass::TargetSource::vision;
        RCLCPP_INFO(get_logger(),"team_opening_pass commit taker=%d receiver=%d token=%u target=(%.2f,%.2f) "
            "distance=%.2f target_mps=%.3f source=%s vision_weight=%.2f radio_poor=%d "
            "radio_age=%.3f radio_trusted_time=%d radio=(%.2f,%.2f) estimate_valid=%d estimate=(%.2f,%.2f) "
            "scan_cached=%d hold_s=%.3f",
            self,p.receiver,unsigned(token),p.target.x,p.target.y,team_play::distance(p.origin,p.target),
            kick_distance::nativeSpeedForLength(p.length),
            visual?"vision":target->source==opening_pass::TargetSource::measured?"pose":"assigned_slot",
            visual?estimate.visionWeight:0.,receiver.coordination.poorLocalization,
            receiverAge,receiver.trustedSourceTime,receiver.trackedPosition.x,receiver.trackedPosition.y,
            estimate.valid,estimate.position.x,estimate.position.y,
            scan.saved.valid,scan.saved.valid ? now-scan.savedAt : -1.);
    }
    const auto executed=client->executingPass();
    if (!p.armed && executed.token==token && executed.request_ns>=p.requestedAfter) {
        p.armed=true;
        RCLCPP_INFO(get_logger(),"team_opening_pass armed taker=%d receiver=%d token=%u",self,p.receiver,unsigned(token));
    }
    if (fresh && p.armed && p.flightAt<0.) {
        const auto seen=flightObservation();
        const auto previousStrike=p.departure.strikeFrom;
        const auto departed=seen.stamp<=now && now-seen.stamp<.22 ?
            p.departure.observe(p.target,seen.position,seen.velocity,seen.stamp,d.ball.range) :
            pass_plan::Departure::still;
        if (previousStrike.x!=p.departure.strikeFrom.x || previousStrike.y!=p.departure.strikeFrom.y)
            RCLCPP_INFO(get_logger(),"team_opening_pass realign taker=%d receiver=%d token=%u ball=(%.2f,%.2f) range=%.2f",
                        self,p.receiver,unsigned(token),seen.position.x,seen.position.y,d.ball.range);
        if (departed==pass_plan::Departure::onRoute) {
            p.flightAt=now;
            RCLCPP_INFO(get_logger(),"team_opening_pass released taker=%d receiver=%d token=%u speed=%.2f",
                self,p.receiver,unsigned(token),d.ballEstSpeed);
        } else if (departed==pass_plan::Departure::offRoute) {
            d.isKickingOff=false;
            d.passDeparted=true;
            p.completed=true;
            return false;
        }
    }
    auto& intent=d.teamIntent;
    intent.offerTo=p.receiver;
    intent.token=token;
    intent.targetX=team_play::coordinate(p.target.x);
    intent.targetY=team_play::coordinate(p.target.y);
    d.teamCoordination.passOriginValid=true;
    d.teamCoordination.passOrigin=p.origin;
    d.teamCoordination.passArmed=p.armed;
    d.shotTargetValid=false;
    const bool ready=reported && team_play::acknowledged(receiver.intent)==token;
    // After launch the offer only tells the receiver which ball to track.
    // Neither READY nor possession is required to leave the kickoff position.
    if (p.flightAt>=0.) {
        d.isKickingOff=false;
        d.passDeparted=true;
        intent.tactic|=team_play::flightBit;
        traceOpeningPass("departed",elapsed,p.offeredAt<0. ? -1. : now-p.offeredAt,ready);
        return true;
    }
    // Start the unacknowledged wait on publication, not when the target was
    // selected. A budget hold or a failed sendto must not consume the wait.
    if (p.offeredAt<0. && d.sendTime.nanoseconds()>=p.requestedAfter &&
        d.sentTeamIntent.offerTo==p.receiver && d.sentTeamIntent.token==token)
        p.offeredAt=now;
    const double offerAge=p.offeredAt<0. ? -1. : now-p.offeredAt;
    // A lost READY refresh cannot recall a kick motion has already accepted
    // for this request. Ownership, kickoff legality and departure still win.
    d.openingPassReady=owner==self && d.isKickingOff &&
        (p.armed || opening_pass::mayRelease(ready,elapsed,offerAge));
    d.openingPassHolding=!d.openingPassReady;
    const char* gate=!d.isKickingOff || owner!=self ? "not_taker" :
        p.armed ? "executing" : offerAge<0. ? "awaiting_send" : ready ? "receiver_ready" :
        d.openingPassReady ? "timed_fallback" : "waiting";
    traceOpeningPass(gate,elapsed,offerAge,ready);
    return true;
}

void Brain::updateTeamTactics(int owner, const std::vector<int>& peers)
{
    auto& d = *data;
    const bool previouslyYielded = d.yieldingPassLane;
    if (!beginTeamTactics(owner)) return;

    const int self = config->playerId;
    d.teamIntent.capability = team_play::protocol;
    const bool upright = d.recoveryState == RobotRecoveryState::IS_READY;
    const TacticsFrame frame{self, owner, peers, previouslyYielded, upright,
                             get_clock()->now().seconds(), client->executingPass()};
    const int oldSlot = team_play::slot(d.teamIntent);
    const bool restart = updateCoordinatedRestart(frame, oldSlot);
    bool opening = false;
    if (!restart) {
        const auto state = tree->getEntry<std::string>("gc_game_state");
        const bool playing = state == "PLAY" && !tree->getEntry<bool>("gc_play_stopped");
        const bool penalty = tree->getEntry<bool>("penalty_kick_active");
        if (!playing || penalty) restartTouch_ = {};
        updateKickoffLineup(state, penalty, self);
        if (penalty) assignPenaltyTaker(self);
        if (!playing || penalty || !d.tmImAlive || !upright) {
            clearOpenPlayPlans();
            d.shotTargetValid = false;
            d.teamIntent.offerTo = 0;
            restartPassUntil_ = 0.;
            return;
        }
        opening = updateOpeningPass(owner, peers, playing, upright);
    }

    // Resolve the actual taker and kickoff hold first. An incoming ball
    // can then own the walk even when those branches would return early.
    const bool intercept=updateLocalInterception(peers);
    if (restart) {
        if (!d.passDeparted || !d.restartMove || self==d.activeGoaliePlayerId) return;
    } else if (opening && !d.passDeparted) {
        clearOpenPlayPlans();
        return;
    }

    const bool localKnown = tree->getEntry<bool>("ball_location_known");
    const bool sharedKnown = tree->getEntry<bool>("tm_ball_pos_reliable");
    const auto position = point(localKnown ? d.ball.posToField : d.tmBall.posToField);
    const auto sharedBall = sharedKnown ? point(d.tmBall.posToField) : position;
    const bool open = !restart && tree->getEntry<std::string>("gc_game_sub_state_type") == "NONE" &&
                      !d.isKickingOff && !d.isOpponentKickingOff && !d.isFreekickKickingOff;
    const bool tracked = (localKnown || sharedKnown) && team_world::finite(position);
    const int searchPlayer = tracked ? 0 : selectSearchPlayer(frame);
    const bool preferTeam = team_world::useTeamBall(localKnown,
        strategyBallAge(), ballVisibility_.disappeared(), sharedKnown, d.teamBallAge);
    const auto base = tracked ? position : team_play::Point{};
    const TacticsBall ball{base, sharedBall, preferTeam ? sharedBall : base, sharedKnown, tracked};
    if (!open && !d.passDeparted) {
        if (!intercept) updateKickoffOutlet(frame, ball.position, oldSlot);
        return;
    }

    // Confirm departure before assigning support, even if the active-player
    // vote still names the passer. A flight announcement only blocks new kicks.
    const double clock = useSimBallModel_ && simTeamTime_ >= 0. ? simTeamTime_ : frame.now;
    const double ageMs = strategyBallAge() * 1000.;
    const PassObservation pass{clock, d.ballDetected && !d.lose_ball && ageMs >= 0. && ageMs < 240.,
                               {d.ballEstVelX, d.ballEstVelY}, flightObservation()};
    const bool announcing = restart || opening || continueRestartPass(ball.tracked, frame.now) ||
                            updatePassFlight(frame, ball, pass);
    updateRestartTouchAndReception(frame, open);
    auto formation = proposeTeamFormation(frame, ball);
    // Support assignments can change who yields. Run the full delivery check after positioning.
    const bool prepareKick = !announcing && owner == self && ball.tracked;
    const auto robots = collectTacticalRobots(peers, prepareKick);
    updateSupportPositions(frame, ball, searchPlayer, formation, robots);
    if (announcing || holdOpenPlayKick(frame, ball, pass.executionClock)) return;

    // Evaluate a new pass, shot or clearance only when this robot owns the ball and can kick.
    selectOpenPlayKick(frame, ball, pass, robots, formation.published);
}

bool Brain::beginTeamTactics(int owner)
{
    auto& d = *data;
    d.supportTargetValid = d.receiveActive = d.passReady = false;
    d.supportWalk=false;
    d.yieldingPassLane=false;
    d.passDeparted = false;
    d.openingPassHolding=d.openingPassReady=false;
    d.penaltyTaker = 0;
    d.teamOutletSide = 0;
    tree->setEntry<bool>("penalty_taker_allowed", true);
    const bool enabled = get_parameter("strategy.team_play.enable").as_bool();
    if (!enabled || !d.tmImLead || owner!=config->playerId ||
        tree->getEntry<std::string>("gc_game_state")!="PLAY" ||
        tree->getEntry<std::string>("gc_game_sub_state_type")!="NONE" ||
        tree->getEntry<bool>("gc_play_stopped") || tree->getEntry<bool>("ball_out") ||
        !client->motionReady() || !bhumanBallUsable() || d.receiveRequested ||
        d.isKickingOff || d.isOpponentKickingOff || d.isFreekickKickingOff ||
        d.recoveryState!=RobotRecoveryState::IS_READY)
        resetContactStep(!d.tmImLead || owner != config->playerId ? "ownership" : "play_interrupted");
    tree->setEntry<bool>("team_play_enabled", enabled);
    tree->setEntry<bool>("team_receive_active",false);
    tree->setEntry<bool>("team_opening_scan",false);
    tree->setEntry<bool>("team_restart_receive",false);
    tree->setEntry<bool>("team_restart_look_known",false);
    if (!enabled) {
        restartTouch_={};
        cornerSecondBall_={};
        canceledPass_={};
        positionRole_.reset();
        restartPositionRole_.reset();
        openPass_={};
        playBall_={};
        duelActive_=false;
        d.restartPlan=false;
        tree->setEntry<bool>("team_restart_active",false);
        tree->setEntry<bool>("team_restart_kick",false);
    }
    return enabled;
}

bool Brain::updateCoordinatedRestart(const TacticsFrame& frame, int oldSlot)
{
    auto& d = *data;
    auto& intent = d.teamIntent;
    auto& coordination = d.teamCoordination;
    coordination.passOriginValid = coordination.passArmed = coordination.passFinalStep = false;
    d.kickoffBallTargetValid = false;
    if (!d.isKickingOff) kickoffAimValid_ = false;
    intent.tactic = team_play::status(teamTactic_.proposal,oldSlot,frame.upright);
    updateSetPlay(frame.peers);
    if (tree->getEntry<bool>("opponent_intercept_only")) {
        // Keep planning so a lost or completed crossing returns to defence immediately.
        d.restartMove=d.restartKick=d.restartReceiving=false;
        RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),500,
            "opponent_restart intercept_only kind=%s eta=%.2f",set_play::name(d.restartKind),d.rollingInterceptTime);
    }
    tree->setEntry<bool>("team_restart_active", d.restartPlan);
    tree->setEntry<bool>("team_restart_kick", d.restartKick);
    tree->setEntry<bool>("team_restart_look_known",d.restartLookValid);
    tree->setEntry<bool>("team_restart_receive",d.restartReceiving);
    if (d.restartPlan) {
        canceledPass_={};
        if (!d.passDeparted) positionRole_.reset();
        resetContactStep("restart");
        openPass_={};
        playBall_={};
        duelActive_=false;
        d.shotTargetValid = false;
        return true;
    }
    restartPositionRole_.reset();
    return false;
}

void Brain::updateKickoffLineup(const std::string& state, bool penalty, int self)
{
    auto& d = *data;
    const bool kickoffSetup = (state == "READY" || state == "SET") && !penalty &&
                              tree->getEntry<std::string>("gc_game_sub_state_type") == "NONE" &&
                              tree->getEntry<int>("gc_set_play") == 0;
    if (kickoffSetup && d.tmImAlive && (state == "READY" || !d.kickoffTargetValid)) {
        const auto& f = config->fieldDimensions;
        const bool own = tree->getEntry<bool>("gc_is_kickoff_side");
        const double area = -f.length*.5+f.penaltyAreaLength;
        std::vector<team_play::Point> slots = own ?
            std::vector<team_play::Point>{{-.50,0.},{-.50,f.penaltyAreaWidth*.5},
                {-2.*f.circleRadius,-f.circleRadius},{area,.35}} :
            std::vector<team_play::Point>{{-f.circleRadius-.40,0.},{-f.length*.25,f.width*.25},
                {-f.length*.25,-f.width*.25},{area,.35}};
        std::vector<team_play::Player> lineup;
        std::vector<int> ids;
        for (int id=1;id<=config->numOfPlayers;++id) {
            if (id == d.activeGoaliePlayerId || d.penalty[id-1] != PENALTY_NONE) continue;
            ids.push_back(id);
            if (id == self) {
                const auto pose = d.sentTeamCoordination.poseValid && msecsSince(d.sendTime) < 4000. ?
                    d.sentTeamPose : d.robotPoseToField;
                lineup.push_back({id, point(pose), -1, pose.theta});
            }
            else {
                const auto& t = d.tmStatus[id-1];
                if (t.isAlive && teamReportAge(t)*1000.<2500.)
                    lineup.push_back({id,point(t.robotPoseToField),-1,t.robotPoseToField.theta});
            }
        }
        const bool opening=openingKickoff_.preparing(own) && ids.size()>=2 &&
            config->enableCom && client->usesBHuman();
        if (ids.size() <= slots.size()) {
            slots.resize(ids.size());
            const auto assigned = opening ? opening_pass::assignSlots(ids) :
                lineup.size() == ids.size() ? team_play::assign(lineup,slots) : std::vector<int>{};
            d.kickoffTaker = 0;
            d.openingPassTakerPose=false;
            openingPass_.receiver=0;
            d.kickoffTargetValid = false;
            for (size_t i=0;i<ids.size();++i) {
                const int slot = assigned.empty() ? static_cast<int>(i) : assigned[i];
                if (slot==0) d.kickoffTaker=ids[i];
                if (opening && slot==1) {
                    openingPass_.receiver=ids[i];
                    openingPass_.nominal=slots[slot];
                }
                if (ids[i] == self) {
                    const auto p = opening && slot==0 ? team_play::Point{-.27,-.52} : slots[slot];
                    d.kickoffTarget = {p.x,p.y,std::atan2(-p.y,-p.x)};
                    d.kickoffTargetValid = true;
                    d.openingPassTakerPose=opening && slot==0;
                }
            }
            if (self == d.activeGoaliePlayerId) {
                d.kickoffTarget = {-f.length*.5+f.goalAreaLength-.15,0.,0.};
                d.kickoffTargetValid = true;
            }
        }
    } else if (!d.isKickingOff && !d.isOpponentKickingOff &&
               !(openingKickoff_.playing() && openingPass_.receiver)) {
        d.kickoffTaker = 0;
        d.kickoffTargetValid = false;
        d.openingPassTakerPose=false;
    }
}

void Brain::assignPenaltyTaker(int self)
{
    auto& d = *data;
    // A shared shirt number, independent of temporary local ball estimates.
    for (int i = 0; i < std::min(config->numOfPlayers, HL_MAX_NUM_PLAYERS); ++i)
        if (d.penalty[i] == PENALTY_NONE && i+1 != d.activeGoaliePlayerId) {
            d.penaltyTaker = i+1;
            break;
        }
    tree->setEntry<bool>("penalty_taker_allowed", d.penaltyTaker == self);
}

void Brain::clearOpenPlayPlans()
{
    cornerSecondBall_={};
    canceledPass_={};
    positionRole_.reset();
    resetContactStep("open_play_ended");
    openPass_={};
    playBall_={};
    duelActive_=false;
}

void Brain::updateRestartTouchAndReception(const TacticsFrame& frame, bool open)
{
    auto& d = *data;
    if (restartTouch_.waiting) {
        const auto seen=flightObservation();
        const double age=strategyBallAge();
        if (d.ballDetected && age>=0. && age<.25 && !ballVisibility_.disappeared()) {
            double other=std::numeric_limits<double>::infinity();
            const auto near=[&](team_play::Point p) {
                return std::min(team_play::distance(p,seen.position),
                    restartTouch_.previous.stamp>=0. ? team_play::distance(p,restartTouch_.previous.ball) :
                    std::numeric_limits<double>::infinity());
            };
            for (const auto& robot:d.getRobots()) {
                const double lag=msecsSince(robot.timePoint);
                if (lag>=0. && lag<250. && robot.confidence>=50.) other=std::min(other,near(point(robot.posToField)));
            }
            for (int i:frame.peers) {
                const auto& mate=d.tmStatus[i];
                const double lag=teamReportAge(mate);
                if (mate.trustedSourceTime && mate.coordination.poseValid && lag>=0. && lag<.30)
                    other=std::min(other,near(point(mate.robotPoseToField)));
            }
            if (restartTouch_.observe({seen.stamp,seen.position,seen.velocity},point(d.robotPoseToField),other))
                RCLCPP_INFO(get_logger(),"team_setplay retake_enabled reason=observed_other_touch player=%d",frame.self);
        } else restartTouch_.forgetVision();
        if (restartTouch_.waiting) {
            d.passDeparted=true;
            d.interceptRollingBall=false; // the election ran before updateSetPlay armed the guard
            d.keeperGoalThreat=false;
            d.teamIntent.readyToken=0x80; // existing restart-yield flag, even for receiver-less kicks
        }
    }
    if (open && !d.passDeparted && d.receiveRequested) {
        d.receiveActive = true;
        tree->setEntry<bool>("team_receive_active",true);
    }
}

int Brain::selectSearchPlayer(const TacticsFrame& frame)
{
    const auto& d = *data;
    const int self = frame.self;
    int searchPlayer = 0;
    const auto eligible = [&](int id) {
        return id > 0 && id <= config->numOfPlayers && id != d.activeGoaliePlayerId &&
            d.penalty[id - 1] == PENALTY_NONE &&
            (id == self || !d.tmStatus[id-1].modernRadio ||
                teamReportAge(d.tmStatus[id-1])*1000.>5000. ||
                team_play::upright(d.tmStatus[id-1].intent));
    };
    for (int i : frame.peers)
        if (eligible(i+1) && d.tmStatus[i].isLead &&
            (!searchPlayer || i+1<searchPlayer)) searchPlayer=i+1;
    if (eligible(self) && d.sentTeamLead && msecsSince(d.sendTime)<5000. &&
        (!searchPlayer || self<searchPlayer)) searchPlayer=self;
    if (!searchPlayer && config->enableCom)
        for (int id = 1; id <= config->numOfPlayers; ++id)
            if (eligible(id)) { searchPlayer=id; break; }
    if (!searchPlayer && eligible(self)) searchPlayer=self;
    return searchPlayer;
}

void Brain::updateKickoffOutlet(const TacticsFrame& frame, team_play::Point ball, int oldSlot)
{
    auto& d = *data;
    auto& intent = d.teamIntent;
    const auto& f = config->fieldDimensions;
    cornerSecondBall_={};
    canceledPass_={};
    positionRole_.reset();
    if (d.isKickingOff && frame.owner == frame.self) {
        if (!kickoffAimValid_) {
            std::vector<team_play::Point> blockers;
            for (const auto& robot : d.getRobots()) {
                const auto p=point(robot.posToField);
                if (msecsSince(robot.timePoint)<450. && p.x>.4) blockers.push_back(p);
            }
            kickoffAim_=pass_plan::kickoffTarget({f.length*.5,f.width*.5},blockers);
            kickoffAimValid_=true;
        }
        d.kickoffBallTarget={kickoffAim_.x,kickoffAim_.y,0.};
        d.kickoffBallTargetValid=true;
    }
    d.shotTargetValid = false;
    intent.offerTo = 0;
    resetContactStep("kickoff");
    openPass_={};
    playBall_={};
    duelActive_=false;
    restartPassUntil_=0.;
    // Referee assigns the restart owner/type. Vote only on its outlet
    // side, then hold non-takers apart while the active player takes it.
    const bool ourRestart = tree->getEntry<bool>("gc_is_sub_state_kickoff_side") &&
        (d.isFreekickKickingOff || tree->getEntry<std::string>("gc_game_sub_state_type") == "FREE_KICK");
    if (ourRestart) {
        const int proposal = ball.y >= 0. ? 4 : 5;
        intent.tactic = team_play::status(proposal,oldSlot,frame.upright);
        int right = proposal == 4, left = proposal == 5;
        for (int i : frame.peers) {
            const auto& t = d.tmStatus[i];
            if (!team_play::supported(t.intent) || teamReportAge(t)*1000.>3000.) continue;
            right += team_play::tactic(t.intent) == 4; left += team_play::tactic(t.intent) == 5;
        }
        d.teamOutletSide = right >= left ? -1 : 1;
    }
}

bool Brain::hasUsableFormationReport(int index)
{
    const auto& mate = data->tmStatus[index];
    const double age = teamReportAge(mate)*1000.;
    return mate.coordination.poseValid && age >= 0. && age < 5000. &&
        team_play::upright(mate.intent);
}

Brain::TeamFormation Brain::proposeTeamFormation(const TacticsFrame& frame, const TacticsBall& ball)
{
    auto& d = *data;
    const auto& f = config->fieldDimensions;
    const int self = frame.self;
    const auto& selfSent = d.sentTeamCoordination;
    const bool published = d.sendTime.nanoseconds() > 0 && msecsSince(d.sendTime) < 5000. &&
        selfSent.poseValid && team_play::supported(d.sentTeamIntent);
    const auto mySharedPose = published ? d.sentTeamPose : d.robotPoseToField;
    const auto rostered = [&](int id) {
        const auto& mate = d.tmStatus[id - 1];
        return id != d.activeGoaliePlayerId && d.penalty[id - 1] == PENALTY_NONE &&
            (id == self || !mate.modernRadio || teamReportAge(mate)*1000. > 5000. ||
                team_play::upright(mate.intent));
    };
    std::vector<int> roster;
    for (int id=1; id<=config->numOfPlayers; ++id) if (rostered(id)) roster.push_back(id);
    const auto fieldPlayers = roster.size();
    const int proposal = teamTactic_.update(fieldPlayers, ball.tracked, ball.shared.x, f.length * .5, frame.now);
    team_world::Vote<4> tactics;
    const auto addTactic = [&](int who, int value) {
        if (value >= 1 && value <= (fieldPlayers >= 4 ? 3 : fieldPlayers >= 3 ? 2 : 1))
            tactics.add(who, value);
    };
    addTactic(self,published ? team_play::tactic(d.sentTeamIntent) : proposal);
    for (int i : frame.peers) if (hasUsableFormationReport(i)) addTactic(i + 1, team_play::tactic(d.tmStatus[i].intent));
    const int tactic = tactics.winner(1);

    std::vector<team_play::Player> players;
    const auto addPlayer = [&](int id, const Pose2D& pose, const team_play::Intent& report,
                               const team_world::Status& status) {
        if (id != d.activeGoaliePlayerId)
            players.push_back({id, point(pose), status.assignedTactic == tactic ?
                team_play::slot(report) : -1, pose.theta});
    };
    const double ownArea = -f.length*.5+f.penaltyAreaLength;
    const double forward = f.length*.25;
    using formation::Role;
    std::vector<formation::Slot> slots;
    if (tactic==1) slots={{{ownArea+f.circleRadius,-f.goalWidth*.5},Role::defender,1},
        {{forward,0.},Role::forward,2},{{ownArea,f.goalWidth*.5},Role::defender,3},
        {{-f.circleRadius,0.},Role::midfielder,4}};
    if (tactic==2) slots={{{ownArea+f.circleRadius,.35},Role::defender,1},
        {{forward,0.},Role::forward,2},{{0.,1.},Role::midfielder,3},{{-f.circleRadius,-1.},Role::midfielder,3}};
    if (tactic==3) slots={{{ownArea+f.circleRadius,-f.goalWidth*.5},Role::defender,1},
        {{forward,f.width*.24},Role::forward,2},{{0.,0.},Role::midfielder,3},
        {{forward,-f.width*.24},Role::forward,4}};
    // An unheard shirt number still owns a nominal home. Without this,
    // every disconnected player independently selects the first defender.
    for (size_t i=0; i<roster.size() && i<slots.size(); ++i) {
        const int id=roster[i];
        if (id==self && published) addPlayer(id,mySharedPose,d.sentTeamIntent,selfSent);
        else if (id!=self && hasUsableFormationReport(id-1) && d.tmStatus[id-1].isAlive) {
            const auto& mate=d.tmStatus[id-1];
            addPlayer(id,mate.robotPoseToField,mate.intent,mate.coordination);
        } else {
            const auto home=slots[i].home;
            players.push_back({id,home,static_cast<int>(i),0.});
        }
    }
    return {published, proposal, tactic, std::move(players), std::move(slots)};
}

void Brain::updateSupportPositions(const TacticsFrame& frame, const TacticsBall& ball, int searchPlayer,
                                   TeamFormation& formation, const TacticalRobots& robots)
{
    auto& d = *data;
    auto& intent = d.teamIntent;
    auto& coordination = d.teamCoordination;
    const auto& selfSent = d.sentTeamCoordination;
    const auto& f = config->fieldDimensions;
    const auto self = frame.self;
    const auto owner = frame.owner;
    auto& players = formation.players;
    const double ownArea = -f.length*.5+f.penaltyAreaLength;
    const team_play::Point halfField{f.length*.5,f.width*.5};
    const auto natural = formation::assign(players, formation.slots);
    // Vote on reflection of the same tactic using published proposals. A
    // previous slot only earns a retention bonus in its original mirror.
    team_world::Vote<2> mirrors;
    if (formation.published && selfSent.assignedTactic == formation.tactic) mirrors.add(self, selfSent.mirror);
    for (int i : frame.peers) {
        const auto& status = d.tmStatus[i].coordination;
        if (hasUsableFormationReport(i) && d.tmStatus[i].modernRadio && status.assignedTactic == formation.tactic)
            mirrors.add(i + 1, status.mirror);
    }
    const bool mirror = mirrors.winner(natural.mirrored) != 0;
    bool reuseNatural = mirror == natural.mirrored;
    for (auto& p : players) {
        const auto& prior = p.id == self ? selfSent : d.tmStatus[p.id - 1].coordination;
        if (prior.assignedMirror != mirror && p.previous != -1) {
            p.previous = -1;
            reuseNatural = false;
        }
    }
    formation::Assignment voted;
    if (!reuseNatural) voted = formation::assign(players, formation.slots, mirror);
    const auto& assignment = reuseNatural ? natural : voted;
    // Keep the set-play slot and mirror on the wire until BALL_FREE.
    if (!d.restartPlan) {
        // Propose a new reflection only when its longest trip is clearly shorter.
        coordination.mirror = mirror;
        if (!natural.costs.empty() && !assignment.costs.empty() &&
            natural.mirrored != mirror &&
            natural.costs.front() + .9 < assignment.costs.front())
            coordination.mirror = natural.mirrored;
        coordination.assignedTactic = formation.tactic;
        coordination.assignedMirror = mirror;
    }
    std::vector<team_play::Point> teammatePoses;
    for (const auto& mate : robots.mates) {
        if (mate.id == 0 || teamReportAge(d.tmStatus[mate.id - 1])*1000. < 3500.)
            teammatePoses.push_back(mate.position);
    }
    // The local motion decision already considered current and recently
    // withdrawn offers. Preserve it when adding team-only lane information.
    const TMStatus* passing=nullptr;
    int passingPlayer=0;
    const bool localTrajectory=tree->getEntry<bool>("ball_location_known") && strategyBallAge()<.24;
    const auto trajectoryBall=localTrajectory?point(d.ball.posToField):ball.shared;
    const double coverTime=useSimBallModel_ && simTeamTime_>=0. ? simTeamTime_ : frame.now;
    if (d.receiveActive || self==d.activeGoaliePlayerId || tree->getEntry<bool>("ball_out")) cornerSecondBall_={};
    const bool keepCornerMark=cornerSecondBall_.pending(coverTime,localTrajectory ||
        (ball.sharedKnown && d.teamBallAge>=0. && d.teamBallAge<.40),trajectoryBall,ownArea,halfField.y);
    const auto trajectoryVelocity=localTrajectory?team_play::Point{d.ballEstVelX,d.ballEstVelY}:d.tmBallVelocity;
    const bool motionDecided=d.receiveActive || d.yieldingPassLane;
    for (int i:frame.peers) {
        if (motionDecided) break;
        const auto& k=d.tmStatus[i];
        const int destination=k.intent.offerTo;
        const auto age=teamReportAge(k);
        const bool inFlight=team_play::inFlight(k.intent);
        if (destination<=0 || destination==self || destination>HL_MAX_NUM_PLAYERS ||
            d.penalty[destination-1]!=PENALTY_NONE || !k.coordination.passOriginValid ||
            !k.intent.token || !k.trustedSourceTime || age<0. || age>=team_radio::intentMaxAge ||
            (!k.coordination.passArmed && !inFlight)) continue;
        const auto target=team_play::target(k.intent);
        const auto& receive=d.tmStatus[destination-1];
        if (!receive.isAlive || !team_play::upright(receive.intent)) continue;
        const bool live=trajectoryVelocity.x>.10 && (localTrajectory ||
            (ball.sharedKnown && d.teamBallAge<.45 && inFlight)) &&
            pass_plan::rollingOnRoute(k.coordination.passOrigin,target,trajectoryBall,trajectoryVelocity);
        // Set-play releases clear 'armed' when the ball leaves. Keep yielding
        // to the confirmed flight, but don't reserve a lane for a dead token.
        if (!live && (inFlight || i+1!=owner)) continue;
        if (!passing || (live && !d.yieldingPassLane) ||
            (live==d.yieldingPassLane && teamReportAge(k)<teamReportAge(*passing))) {
            passing=&k;
            passingPlayer=i+1;
            d.yieldingPassLane=live;
        }
    }
    if (passing && d.yieldingPassLane && !frame.previouslyYielded)
        RCLCPP_INFO(get_logger(),"team_pass yield sender=%d token=%u receiver=%u owner=%d",
            passingPlayer,unsigned(passing->intent.token),unsigned(passing->intent.offerTo),owner);

    int assignedSlot=-1;
    for (size_t i=0;i<assignment.indices.size();++i) {
        if (players[i].id!=self) continue;
        const int slot=assignment.indices[i];
        assignedSlot=slot;
        if (!d.passDeparted && ((self==owner && !d.yieldingPassLane) || self==searchPlayer || d.receiveActive)) break;
        const auto focus=ball.focus;
        const auto from=point(d.robotPoseToField);
        const bool restrictedTaker=restartTouch_.waiting && self!=d.activeGoaliePlayerId;
        if (!restrictedTaker && keepCornerMark && !passing && owner!=self && !d.observeTeamBall && !d.interceptRollingBall) {
            const auto p=cornerSecondBall_.mark;
            const double yaw=pass_plan::faceBall(from,trajectoryBall,d.robotPoseToField.theta);
            d.supportTarget={p.x,p.y,yaw};
            d.supportLook={trajectoryBall.x,trajectoryBall.y,0.};
            d.supportWalk=team_play::distance(from,p)>.18 ||
                std::abs(team_play::angle(yaw-d.robotPoseToField.theta))>.23;
            d.supportTargetValid=true;
            positionRole_.reset();
            RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),700,
                "team_setplay corner_second_ball slot=%d owner=%d target=(%.2f,%.2f) ball=(%.2f,%.2f)",
                cornerSecondBall_.slot,owner,p.x,p.y,trajectoryBall.x,trajectoryBall.y);
            break;
        }
        const bhuman_play_ball::Field supportField{halfField.x,halfField.y,f.goalWidth,
            f.goalAreaLength,f.penaltyAreaLength,f.circleRadius,f.penaltyDist};
        // Use the same published reference as teammates for slot stability.
        const auto reference=formation.published ? point(d.sentTeamPose) : from;
        const auto position=formation::support(positionRole_,assignment,slot,from,d.robotPoseToField.theta,
            focus,ball.tracked,supportField,teammatePoses,robots.opponents,coverTime,unsigned(self),reference);
        auto p=position.position;
        d.supportWalk=position.walk;
        const set_play::Pitch pitch{halfField.x,halfField.y,halfField.x-f.penaltyAreaLength,
            f.penaltyAreaWidth*.5,halfField.x-f.goalAreaLength,f.goalAreaWidth*.5,
            f.penaltyDist,f.goalWidth*.5,f.circleRadius};
        if (d.passDeparted && !restrictedTaker && ball.tracked) {
            p=set_play::keepClearOnRoute(from,p,focus,pitch,restart_touch::clearance+.10);
            d.supportWalk=d.supportWalk || team_play::distance(from,p)>.30;
        }
        if (passing || reservedLane_.yielding) {
            const auto origin=passing?passing->coordination.passOrigin:reservedLane_.origin;
            const auto target=passing?team_play::target(passing->intent):reservedLane_.target;
            const auto adjusted=set_play::yieldPassLane(from,p,origin,target,pitch);
            if (team_play::distance(adjusted,p)>.025) {
                const auto route=formation::restrictPassYield(positionRole_.region,from,adjusted,origin,target);
                p=route.position;
                d.supportWalk=route.walk;
            }
        }
        // Apply the restriction last: neither the rated slot nor a pass-lane
        // adjustment may send the taker back into the contest.
        double yaw=position.yaw;
        if (restrictedTaker && ball.tracked) {
            p=restart_touch::takerSupport(from,p,focus,pitch);
            yaw=pass_plan::faceBall(from,focus,d.robotPoseToField.theta);
            d.supportWalk=team_play::distance(from,p)>.15 ||
                std::abs(team_play::angle(yaw-d.robotPoseToField.theta))>.23;
        }
        // As in B-Human's Defender/Goalkeeper split, the goalkeeper or
        // active player handles interception; the other defenders maintain
        // their own rated areas instead of sharing a rebound target.
        d.supportTarget = {p.x,p.y,yaw};
        d.supportLook={focus.x,focus.y,0.};
        d.supportTargetValid = true;
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2500,
            "team_formation tactic=%d slot=%d mirror=%d owner=%d target=(%.2f,%.2f) walk=%d self_rating=%.4f target_rating=%.4f peers=%zu",
            formation.tactic,slot,assignment.mirrored,owner,p.x,p.y,d.supportWalk,position.selfRating,position.targetRating,
            frame.peers.size());
    }
    if (!d.restartPlan)
        intent.tactic=team_play::status(formation.proposal,assignedSlot,frame.upright) | (intent.tactic & team_play::flightBit);
    if (!d.supportTargetValid) positionRole_.reset();
}
