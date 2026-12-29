// Adapted from B-Human 2026 Behavior::determineActiveAgent; see LICENSE.bhuman.
#include "brain.h"
#include "utils/active_player.h"
#include "utils/keeper_position.h"
#include <sstream>

namespace {
team_play::Point xy(const Point& p) { return {p.x,p.y}; }
team_play::Point xy(const Pose2D& p) { return {p.x,p.y}; }
}

void Brain::updateFieldIntercept(bool teamStrategy) {
    auto& d=*data;
    const double frame=useSimBallModel_ ? simTeamTime_ : ballEstimate_.time;
    const bool lateralOnly=opponentRestart_.interceptOnly();
    const bool restart=d.restartKind!=set_play::Kind::none;
    const bool ownRestart=restart && set_play::isFreeKick(d.restartKind) &&
        tree->getEntry<bool>("gc_is_sub_state_kickoff_side");
    if ((!lateralOnly && (!teamStrategy || (restart && !ownRestart))) ||
        !bhumanBallUsable() ||
        tree->getEntry<std::string>("gc_game_state")!="PLAY" ||
        tree->getEntry<bool>("gc_play_stopped") || tree->getEntry<bool>("ball_out") ||
        tree->getEntry<bool>("penalty_kick_active") || !d.tmImAlive ||
        d.recoveryState!=RobotRecoveryState::IS_READY) {
        fieldIntercept_={};
        fieldContact_={};
        localBlock_={};
        d.interceptRollingBall=d.keeperGoalThreat=false;
        interceptFrame_=-1.;
        return;
    }
    // Do not reuse a normal approach in the restricted phase (or vice versa)
    // when BALL_FREE and the last visual observation share a timestamp.
    if (!lateralOnly && frame == interceptFrame_ && ballEstimate_.valid) return;
    interceptFrame_=lateralOnly?-1.:frame;
    fieldContact_={};
    d.interceptRollingBall=d.keeperGoalThreat=false;
    const auto& f=config->fieldDimensions;
    const active_player::Field pitch{f.length*.5,f.width*.5,f.penaltyAreaLength,
        f.penaltyAreaWidth*.5,f.goalAreaWidth*.5,f.penaltyDist,f.goalWidth*.5};
    active_player::Agent me;
    me.position=xy(d.robotPoseToField); me.yaw=d.robotPoseToField.theta;
    me.upright=d.recoveryState==RobotRecoveryState::IS_READY;
    me.keeper=config->playerId==d.activeGoaliePlayerId;
    const pass_plan::WalkLimits walkLimits{config->vxLimit,config->vyLimit,config->vthetaLimit};
    me.ball={xy(d.ball.posToField),{d.ballEstVelX,d.ballEstVelY},strategyBallAge(),true,false};
    fieldIntercept_=active_player::fieldIntercept(me,std::max(.05,-ballTrackingParameters_.friction),
                                                  pitch,fieldIntercept_);
    if (me.keeper && me.upright && me.ball.age>=0. && me.ball.age<.23) {
        const auto decay=std::max(.05,-ballTrackingParameters_.friction);
        const auto shot=keeper_position::ownGoalShot(me.ball.position,me.ball.velocity,
            -pitch.halfLength,pitch.goalHalfWidth,decay);
        if (shot.valid) {
            const auto block=keeper_position::goalBlock(shot,me.ball.position,me.ball.velocity,
                me.position,me.yaw,pitch.goalHalfWidth,f.goalAreaLength,decay,walkLimits);
            d.keeperGoalThreat=true;
            d.keeperGoalBlock={block.pose.point.x,block.pose.point.y,block.pose.yaw};
            d.interceptRollingBall=block.reachable;
            d.rollingInterceptTarget=d.keeperGoalBlock;
            d.rollingInterceptTime=block.seconds;
            RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),250,
                "team_keeper goal_threat line_y=%.2f time=%.2f reachable=%d block=(%.2f,%.2f) block_time=%.2f",
                shot.line.y,shot.seconds,block.reachable,block.pose.point.x,block.pose.point.y,block.seconds);
            return;
        }
    }
    const auto& crossing=fieldIntercept_.motionCrossing;
    if (crossing.valid) {
        if (lateralOnly) {
            d.interceptRollingBall=true;
            d.rollingInterceptTime=crossing.seconds;
            d.rollingInterceptTarget={crossing.atAxis.x,crossing.atAxis.y,me.yaw};
            return;
        }
        fieldContact_=pass_plan::receiveContact(me.position,me.yaw,me.ball.position,me.ball.velocity,
            std::max(.05,-ballTrackingParameters_.friction),{pitch.halfLength-.15,pitch.halfWidth-.15},
            crossing.seconds<=.35,walkLimits);
        const auto& contact=fieldContact_;
        // On an own restart only the independent receiver may use this
        // contact. Never give the taker an ordinary PlayBall interception.
        if (ownRestart) return;
        d.interceptRollingBall=true;
        d.rollingInterceptTime=contact.valid?contact.seconds:crossing.seconds;
        d.rollingInterceptTarget=contact.valid ? Pose2D{contact.stance.x,contact.stance.y,contact.yaw} :
            Pose2D{crossing.intercept.x-.20*std::cos(me.yaw),crossing.intercept.y-.20*std::sin(me.yaw),me.yaw};
    }
}

int Brain::electActivePlayer(const std::vector<int>& peers) {
    auto& d=*data;
    const int self=config->playerId;
    const bool wasObserver=d.observeTeamBall;
    using Role=active_player::RoleHistory<HL_MAX_NUM_PLAYERS>;
    d.observeTeamBall=false;
    if (tree->getEntry<std::string>("gc_game_state")!="PLAY" ||
        tree->getEntry<bool>("gc_play_stopped")) {
        updateLegacyCostRanks(peers);
        activeRoles_.commit(0,0);
        activeRoles_.handoff={};
        return 0;
    }
    const double now=get_clock()->now().seconds();
    const auto& fd=config->fieldDimensions;
    const active_player::Field field{fd.length*.5,fd.width*.5,fd.penaltyAreaLength,
        fd.penaltyAreaWidth*.5,fd.goalAreaWidth*.5,fd.penaltyDist,fd.goalWidth*.5};
    const bool opponentRestart=d.restartKind!=set_play::Kind::none &&
        !tree->getEntry<bool>("gc_is_sub_state_kickoff_side");
    const bool ordinaryPlay=d.restartKind==set_play::Kind::none && !d.isKickingOff &&
        !d.isOpponentKickingOff && !d.isFreekickKickingOff;
    const double deceleration=std::max(.05,-ballTrackingParameters_.friction);
    const double age=strategyBallAge();
    // The motion backend requires usable vision before it can actuate.
    // Election uses the longer behavior ball memory, just as B-Human does.
    const active_player::Ball local{xy(d.ball.posToField),{d.ballEstVelX,d.ballEstVelY},
        age,tree->getEntry<bool>("ball_location_known") && age>=0. &&
            age<=active_player::lostThreshold && active_player::finite(xy(d.ball.posToField)),
        ballVisibility_.disappeared()};
    const active_player::Ball fused{xy(d.tmBall.posToField),d.tmBallVelocity,d.teamBallAge,
        tree->getEntry<bool>("tm_ball_pos_reliable"),false};
    const double passClock=useSimBallModel_ && simTeamTime_>=0. ? simTeamTime_ : now;
    const int receiver=reservedLane_.recentReceiver(passClock);
    const bool checkReceiver=receiver && receiver!=self && ordinaryPlay && !restartTouch_.waiting &&
        !tree->getEntry<bool>("ball_out") && !tree->getEntry<bool>("penalty_kick_active") &&
        !tree->getEntry<bool>("wait_for_opponent_kickoff") &&
        !keeper_position::ownGoalShot(local.position,local.velocity,-field.halfLength,
                                      field.goalHalfWidth,deceleration).valid;
    const auto setUpright=[&](auto& agent, double stamp) {
        auto& last=lastUprightAt_[agent.id-1];
        if (agent.upright || last==0.) last=stamp;
        agent.downFor=std::max(0.,now-last);
    };
    std::vector<active_player::Agent> agents;
    agents.reserve(peers.size()+1);
    if (d.tmImAlive) {
        active_player::Agent me;
        me.id=self; me.position=xy(d.robotPoseToField); me.yaw=d.robotPoseToField.theta;
        me.ball=local; me.disappearedFor=age;
        if (fieldIntercept_.valid && d.restartKind==set_play::Kind::none)
            me.interceptReference=fieldIntercept_.reference;
        me.keeper=tree->getEntry<std::string>("player_role")=="goal_keeper";
        me.upright=d.recoveryState==RobotRecoveryState::IS_READY;
        me.wasActive=activeRoles_.role(self)==Role::playBall;
        me.wasObserver=activeRoles_.role(self)==Role::observe;
        me.reportedActive=d.sentTeamLead && msecsSince(d.sendTime)<750.;
        me.kicking=ordinaryPlay && client->visualKickExecuting();
        const auto& sent=d.sentTeamIntent;
        const auto adopted=client->executingPass();
        const double executionClock=useSimBallModel_ && simTeamTime_>=0.?simTeamTime_:now;
        me.finalPassStep=d.sentTeamCoordination.passFinalStep && msecsSince(d.sendTime)<520. &&
            d.restartKind==set_play::Kind::none && openPass_.executionUntil>executionClock &&
            openPass_.token==sent.token && openPass_.receiver==sent.offerTo &&
            adopted.token==sent.token && !team_play::inFlight(sent) &&
            age>=0. && age<.22 && d.ball.range<.74 && d.ballEstSpeed<.65;
        me.lastKicker=restartTouch_.waiting;
        setUpright(me,now);
        agents.push_back(me);
    }
    for (int i:peers) {
        const auto& mate=d.tmStatus[i];
        const double lag=teamReportAge(mate);
        if (lag<0. || lag>=5. || !mate.coordination.poseValid ||
            (mate.modernRadio && !mate.trustedSourceTime)) continue;
        active_player::Agent a;
        a.id=i+1; a.position=xy(mate.robotPoseToField); a.yaw=mate.robotPoseToField.theta;
        // Reach time uses the reported pose, not the projected teammate
        // position used by positioning and passing.
        a.ball={xy(mate.ballPosToField),mate.ballVelocity,mate.ballAge+lag,mate.ballLocationKnown,
            mate.modernRadio?mate.coordination.ballDisappeared:!mate.ballDetected && mate.ballAge>.25};
        // Native B-Human checks vision relative to the sender's frame.
        // The separate elapsed age is still used for hard expiration and
        // close-ball protection, so stale data cannot grant a fresh claim.
        a.ageAtReport=mate.ballAge;
        a.reportLag=lag;
        a.disappearedFor=a.ball.age;
        a.keeper=d.activeGoaliePlayerId>0?a.id==d.activeGoaliePlayerId:mate.role=="goal_keeper";
        a.upright=team_play::upright(mate.intent);
        activeRoles_.accept(a.id,mate.timeLastCom.nanoseconds(),mate.isLead?Role::playBall:
            team_play::observingBall(mate.intent)?Role::observe:Role::position);
        a.wasActive=activeRoles_.role(a.id)==Role::playBall;
        a.wasObserver=activeRoles_.role(a.id)==Role::observe;
        a.reportedActive=mate.isLead;
        a.receivingPass=checkReceiver && a.id==receiver && mate.trustedSourceTime &&
            !mate.coordination.poorLocalization;
        a.kicking=ordinaryPlay && mate.isInVisualKick;
        a.finalPassStep=d.restartKind==set_play::Kind::none && lag<=.52 &&
            mate.coordination.passFinalStep && mate.coordination.passArmed &&
            mate.intent.offerTo && !team_play::inFlight(mate.intent) &&
            a.ball.age<.27 && team_play::distance(a.position,a.ball.position)<.74 &&
            std::hypot(a.ball.velocity.x,a.ball.velocity.y)<.65;
        a.lastKicker=team_play::restartYield(mate.intent);
        auto& agreement=activeBallAgreement_[i];
        agreement.accept(mate.timeLastCom.nanoseconds(),now,local,a.ball,lag,xy(d.robotPoseToField),
                         a.position,deceleration);
        a.disagrees=agreement.different;
        a.disagreementFor=a.disagrees?std::max(0.,now-agreement.since):0.;
        setUpright(a,now-lag);
        agents.push_back(a);
    }

    auto choice=active_player::elect(agents,self,fused,field,deceleration,opponentRestart,ordinaryPlay);
    const auto proposed=choice.player;
    const double strategyNow=useSimBallModel_ && simTeamTime_>=0. ? simTeamTime_ :
        std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (activeRoles_.handoff.retain(choice,previousBallOwner_,agents,ordinaryPlay,strategyNow)) {
        RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),500,
            "team_active_pending current=%d proposed=%d current_ttrb=%.2f rolling=%.2f",
            choice.player,proposed,choice.selectedTime,choice.rollingWeight);
    }
    if (d.isKickingOff && d.kickoffTaker>0 && d.penalty[d.kickoffTaker-1]==PENALTY_NONE)
        choice.player=d.kickoffTaker;
    activeRoles_.commit(choice.player,choice.observer);
    d.observeTeamBall=choice.observer==self && d.restartKind==set_play::Kind::none && !d.isKickingOff;
    d.tmMyCost=choice.myTime;
    d.tmMyCostRank=choice.myRank;
    d.tmMyStrikerCostRank=choice.myFieldRank;
    if (choice.player!=previousBallOwner_ || wasObserver!=d.observeTeamBall || choice.receiverBid!=previousReceiverBid_) {
        previousReceiverBid_=choice.receiverBid;
        std::ostringstream bids;
        for (const auto& a:agents) {
            const auto bid=std::find_if(choice.bids.begin(),choice.bids.end(),[&](auto b) {return b.first==a.id;});
            const bool own=a.id==self;
            bids << " " << a.id << ":";
            if (bid!=choice.bids.end()) bids << bid->second;
            else bids << "excluded";
            bids << "/packet=" << (own?0.:teamReportAge(d.tmStatus[a.id-1]))
                 << "/seen=" << (own?a.ball.age:a.ageAtReport) << "/known=" << a.ball.known
                 << "/upright=" << a.upright << "/disagree=" << a.disagrees << "/missing=" << a.ball.disappeared
                 << "/lead=" << a.reportedActive << "/kick=" << a.kicking;
            if (!own) bids << "/ball_error=" << activeBallAgreement_[a.id-1].error;
        }
        RCLCPP_INFO(get_logger(),
            "team_active player=%d old=%d previous=%d observer=%d ttrb=%.2f self_ttrb=%.2f local_seen_age=%.2f ball=(%.2f,%.2f) reference=(%.2f,%.2f) rolling=%.2f contest=%s sim_time=%.3f local_range=%.2f local_speed=%.2f flight_receiver=%d receiver_bid=%d bids=%s",
            choice.player,previousBallOwner_,choice.previous,choice.observer,choice.selectedTime,choice.myTime,age,
            local.position.x,local.position.y,choice.reference.x,choice.reference.y,choice.rollingWeight,
            choice.contest==active_player::Selection::close ? "close" :
            choice.contest==active_player::Selection::rolling ? "rolling" : "approach",
            useSimBallModel_?simTeamTime_:-1.,team_play::distance(xy(d.robotPoseToField),local.position),
            std::hypot(local.velocity.x,local.velocity.y),receiver,choice.receiverBid,bids.str().c_str());
    }
    return choice.player;
}
