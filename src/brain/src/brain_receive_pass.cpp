// Adapted from B-Human ReceivePass and InterceptBallInformationProvider;
// see LICENSE.bhuman. A pass plan targets a player; an actual arriving
// ball temporarily owns the walking command, regardless of active role.
#include "brain.h"
#include "utils/keeper_position.h"
#include "utils/pass_plan.h"
#include <tuple>

namespace {
team_play::Point xy(const Point& p) { return {p.x,p.y}; }
team_play::Point xy(const Pose2D& p) { return {p.x,p.y}; }
}

bool Brain::updateLocalInterception(const std::vector<int>& peers) {
    auto& d=*data;
    const int self=config->playerId;
    const double now=useSimBallModel_ && simTeamTime_>=0. ? simTeamTime_ : get_clock()->now().seconds();
    const auto robot=xy(d.robotPoseToField), ball=xy(d.ball.posToField);
    const team_play::Point velocity{d.ballEstVelX,d.ballEstVelY};
    const double age=strategyBallAge();
    const bool restart=d.restartPlan;
    if (reservedLane_.yielding) {
        d.yieldingPassLane=true;
        d.interceptRollingBall=false;
        localBlock_={};
        return false;
    }
    const bool opening=!restart && (d.openingPassHolding || d.isKickingOff);
    // BALL_FREE can clear isKickingOff before the receiver sees the flight
    // report. Without an offer, follow a continuously observed opening
    // lane through a late kick, never the old lineup assignment alone.
    const bool assigned=!restart && openingPass_.receiver==self;
    const bool unannounced=assigned && !incomingPass_.sender && openingKickoff_.playing() &&
        openingPass_.at>=0. && tree->getEntry<bool>("ball_location_known") &&
        !ballVisibility_.disappeared() && openingPass_.slotLane.followSlot(now-age,now,
            now-openingPass_.at,opening,openingPass_.nominal,robot,ball,velocity);
    const bool openingReceiver=(!restart && d.receiveRequested && incomingPass_.opening) ||
        (assigned && opening && !incomingPass_.sender) || unannounced;
    const bool taker=restart ? restart_.owner==self || restart_.releasedTakers[self-1] :
        opening && d.kickoffTaker==self;
    const bool openingHold=opening && ((openingPass_.receiver && openingPass_.receiver!=self) ||
        team_play::distance(ball,{})<=pass_plan::openingNudgeRadius);
    const bool restricted=restart && (!restart_.own || d.restartKick || !restart_.anchorKnown ||
        now-age<restart_.placementEpoch || team_play::distance(ball,restart_.anchor)<=.28 ||
        tree->getEntry<std::string>("gc_game_sub_state")=="STOP" ||
        (tree->getEntry<int>("gc_protocol_version")<20 &&
         tree->getEntry<std::string>("gc_game_sub_state")=="SET"));
    if (taker || openingHold || restricted || d.passDeparted || restartTouch_.waiting || d.receiveClaim ||
        opponentRestart_.waiting() || opponentRestart_.interceptOnly() || d.isOpponentKickingOff ||
        tree->getEntry<bool>("wait_for_opponent_kickoff") || tree->getEntry<bool>("team_opening_scan") ||
        !tree->getEntry<bool>("odom_calibrated") || !d.tmImAlive || d.penalty[self-1]!=PENALTY_NONE ||
        d.recoveryState!=RobotRecoveryState::IS_READY || tree->getEntry<bool>("gc_play_stopped") ||
        tree->getEntry<std::string>("gc_game_state")!="PLAY" ||
        tree->getEntry<bool>("ball_out") || tree->getEntry<bool>("penalty_kick_active") ||
        (!restart && tree->getEntry<std::string>("gc_game_sub_state_type")!="NONE") ||
        self==d.activeGoaliePlayerId || d.keeperGoalThreat) {
        localBlock_={};
        return false;
    }

    if (!bhumanBallUsable() || !tree->getEntry<bool>("ball_location_known") ||
        ballVisibility_.disappeared() || age<0. || age>=.24) {
        localBlock_={};
        return false;
    }
    const double range=team_play::distance(robot,ball);
    const double radial=team_play::dot(velocity,{ball.x-robot.x,ball.y-robot.y})/std::max(.05,range);
    // Keep the receiver's more conservative reach and short-ball brake.
    // The field provider may also produce a bid or a best-effort crossing;
    // neither of those alone is a reachable motion target.
    const bool addressed=d.receiveRequested && d.receiveInterceptTime>0. && !d.receiveForwardLimit;
    // Until the opening receiver releases its walk, preserve lateral cover
    // and short-ball braking. After release use the normal reachable contact.
    if ((openingReceiver && d.receiveFlight) ||
        (d.receiveRequested && d.receiveForwardLimit && *d.receiveForwardLimit>0.)) {
        localBlock_={};
        return false;
    }
    auto candidate=fieldContact_;
    if (openingReceiver && candidate.valid)
        candidate=pass_plan::openingCover(robot,d.robotPoseToField.theta,ball,velocity,openingRolloutDeceleration_);
    if (addressed && incomingPass_.lastInterceptAt==now)
        candidate={xy(d.receiveTarget),d.receiveTarget.theta,d.receiveInterceptTime,true};
    const auto hit=localBlock_.update(candidate,now,age,range,std::hypot(velocity.x,velocity.y),
                                      radial,range<.70 && client->visualKickExecuting());
    if (!addressed && !hit.valid) return false;
    if (!addressed) {
        if ((reservedLane_.receiver!=self || !reservedLane_.current(now)) && !openingReceiver) {
            const auto& f=config->fieldDimensions;
            for (int i:peers) {
                const auto& mate=d.tmStatus[i];
                const double lag=teamReportAge(mate);
                if (!mate.trustedSourceTime || lag<0. || lag>.40 || !mate.coordination.poseValid ||
                    mate.coordination.poorLocalization || !team_play::upright(mate.intent) ||
                    i+1==d.activeGoaliePlayerId || (restart && (i+1==restart_.owner || restart_.releasedTakers[i])) ||
                    team_play::distance(xy(mate.robotPoseToField),hit.stance)>1.6) continue;
                // A teammate looking away cannot take the same local
                // crossing, even if walking backwards would reach our pose.
                const auto& pose=mate.robotPoseToField;
                const team_play::Point forward{std::cos(pose.theta),std::sin(pose.theta)};
                if (team_play::dot(forward,{ball.x-pose.x,ball.y-pose.y})<=0. ||
                    team_play::dot(forward,velocity)>=0.) continue;
                const auto other=pass_plan::receiveContact(xy(pose),pose.theta,
                    ball,velocity,-ballTrackingParameters_.friction,{f.length*.5-.15,f.width*.5-.15},false,
                    {config->vxLimit,config->vyLimit,config->vthetaLimit});
                if (pass_plan::yieldContact(hit,self,other,i+1)) {
                    d.interceptRollingBall=false;
                    d.yieldingPassLane=true;
                    localBlock_={};
                    return false;
                }
            }
        }
        d.receiveTarget={hit.stance.x,hit.stance.y,hit.yaw};
        d.receiveInterceptTime=hit.seconds;
        if (openingReceiver) d.receiveForwardLimit=0.;
        else d.receiveForwardLimit.reset();
        d.receiveLook={ball.x,ball.y,0.};
        d.receiveRequested=true;
        if (incomingPass_.sender && !incomingPass_.finished) {
            if (incomingPass_.freeKick.active()) incomingPass_.preparation.moving=true;
            if (d.teamIntent.readyToken==incomingPass_.token) d.teamIntent.readyToken=0;
        }
        RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),250,
            "team_pass local_intercept sender=%d token=%u flight=%d restart=%d lead=%d stance=(%.2f,%.2f,%.2f) eta=%.2f age_ms=%.0f",
            incomingPass_.sender,unsigned(incomingPass_.token),d.receiveFlight,restart,d.tmImLead,
            hit.stance.x,hit.stance.y,hit.yaw,hit.seconds,age*1000.);
        tracePassReception("local_intercept","local_crossing");
    }
    if (restart) {
        d.restartMove=d.restartReceiving=d.restartLookValid=true;
        d.restartTarget=d.receiveTarget;
        d.restartLook=d.receiveLook;
        tree->setEntry<bool>("team_restart_receive",true);
    } else if (d.openingPassHolding || d.isKickingOff || d.isFreekickKickingOff) {
        d.openingPassHolding=false;
        d.receiveActive=true;
        tree->setEntry<bool>("team_receive_active",true);
    }
    // In ordinary PLAY, updateRestartTouchAndReception will recheck our
    // own departure and double-touch guard before activating the request.
    return true;
}

// The first flight packet must inform this frame's vote, before the
// election commits a new incumbent. Walking still depends on that vote.
void Brain::updatePassLane(const std::vector<int>& peers) {
    const auto& d=*data;
    const double now=useSimBallModel_ && simTeamTime_>=0. ? simTeamTime_ : get_clock()->now().seconds();
    const bool restart=d.restartKind!=set_play::Kind::none;
    // Use the sender's clock, not the time at which a repeated packet is
    // read. A newly addressed offer replaces the previous lane even before
    // an armed/flight report. This also protects lateral crosses and cutbacks.
    if ((!reservedLane_.current(now) && !reservedLane_.recentReceiver(now)) ||
        (restart && reservedLane_.sentAt<restart_.placementEpoch-.15) ||
        (reservedLane_.receiver && d.penalty[reservedLane_.receiver-1]!=PENALTY_NONE))
        reservedLane_={};
    for (int i:peers) {
        const auto& mate=d.tmStatus[i];
        const int to=mate.intent.offerTo;
        const double lag=teamReportAge(mate);
        if (!mate.trustedSourceTime || lag<0. || lag>=2. ||
            !team_play::supported(mate.intent) || !team_play::upright(mate.intent) ||
            !mate.intent.token || to<=0 || to>HL_MAX_NUM_PLAYERS || d.penalty[to-1]!=PENALTY_NONE ||
            !mate.coordination.passOriginValid ||
            (restart && (mate.coordination.restart!=set_play::restartContext(d.restartKind,true) ||
                         mate.coordination.taker!=i+1 || (restart_.owner && restart_.owner!=i+1) ||
                         now-lag<restart_.placementEpoch-.15))) continue;
        reservedLane_.announce(i+1,mate.radioSequence.session,mate.intent,mate.coordination.passOrigin,now-lag);
    }
}

void Brain::updatePassReception(const std::vector<int>& peers, int owner) {
    auto& d=*data;
    auto& r=incomingPass_;
    const int self=config->playerId;
    // Use the same clock as the observation and motion model. A headless
    // replay can run slower or faster than the ROS wall clock.
    const bool simClock=useSimBallModel_ && simTeamTime_>=0.;
    const double now=simClock?simTeamTime_:get_clock()->now().seconds();
    const auto observation=flightObservation();
    const double sample=observation.stamp;
    if (now<r.lastAnnouncement || now<r.flyingAt ||
        (r.opening && (!openingKickoff_.playing() || r.token!=openingKickoff_.token()))) {
        if (r.sender) tracePassReception("ended","context_changed");
        r={};
    }
    d.receiveFlight=d.receiveClaim=d.receiveRequested=false;
    d.receiveForwardLimit.reset();
    d.receiveInterceptTime=0.;
    d.teamIntent.readyToken=d.observeTeamBall?team_play::observingBallToken:0;
    const bool restart=d.restartKind!=set_play::Kind::none;
    const bool own=tree->getEntry<bool>("gc_is_sub_state_kickoff_side");
    const bool ownFreeKick=own && set_play::isFreeKick(d.restartKind);
    const int context=set_play::restartContext(d.restartKind,own);
    if (restartTouch_.waiting || !get_parameter("strategy.team_play.enable").as_bool() || !d.tmImAlive ||
        (restart && (!own || (r.sender && !r.setPlay))) || tree->getEntry<bool>("ball_out") ||
        tree->getEntry<bool>("wait_for_opponent_kickoff") ||
        tree->getEntry<bool>("gc_play_stopped") || tree->getEntry<std::string>("gc_game_sub_state")=="STOP" ||
        (restart && tree->getEntry<int>("gc_protocol_version")<20 &&
            tree->getEntry<std::string>("gc_game_sub_state")=="SET") ||
        tree->getEntry<bool>("penalty_kick_active") ||
        tree->getEntry<std::string>("gc_game_state")!="PLAY" ||
        d.recoveryState!=RobotRecoveryState::IS_READY) {
        if (r.sender) tracePassReception("ended","referee_or_robot_unavailable");
        r={};
        reservedLane_={};
        return;
    }

    const auto& f=config->fieldDimensions;
    const team_play::Point robot=xy(d.robotPoseToField), current=xy(d.ball.posToField);
    const team_play::Point velocity{d.ballEstVelX,d.ballEstVelY};
    const double yaw=d.robotPoseToField.theta;
    const double age=strategyBallAge();
    const bool local=tree->getEntry<bool>("ball_location_known") && age>=0. && age<1. &&
        !ballVisibility_.disappeared();
    const bool fresh=local && sample>=0. && age<.24;
    const bool motionFresh=fresh && age<=.15 && bhumanBallUsable();
    const bool team=tree->getEntry<bool>("tm_ball_pos_reliable") && d.teamBallAge<.65;
    const team_play::Point half{f.length*.5,f.width*.5};
    const bool haveBall=local || team;
    const auto speed=local ? velocity : team ? d.tmBallVelocity : team_play::Point{};
    const auto freeKickRequest=[&](int id,const TMStatus& mate,double lag) {
        return ownFreeKick && restart_.kind==d.restartKind && restart_.own &&
            restart_.anchorKnown && (!restart_.owner || restart_.owner==id) &&
            !restart_.releasedTakers[id-1] && d.penalty[id-1]==PENALTY_NONE &&
            set_play::FreeKickReception::request(mate.coordination,id,context,restart_.anchor,
                                                 lag,now,restart_.placementEpoch);
    };

    if (r.sender) {
        const auto& old=d.tmStatus[r.sender-1];
        const auto lag=teamReportAge(old);
        const auto& intent=old.intent;
        const bool trusted=old.trustedSourceTime && lag>=0. && lag<=team_radio::intentMaxAge;
        const double sentAt=now-lag;
        const bool sameSession=old.radioSequence.session==r.session;
        const bool same=sameSession && intent.offerTo==self && intent.token==r.token;
        const bool freeKick=r.freeKick.active();
        const bool newer=trusted && (!sameSession || (freeKick?old.poseSequence:old.radioSequence.last)>r.sequence);
        const bool validOffer=old.isAlive && intent.offerTo && intent.token &&
            team_play::supported(intent) && team_play::upright(intent);
        const auto flight=r.confirmedFlight ? pass_plan::ReceiveFlight::reported :
            r.flyingAt ? pass_plan::ReceiveFlight::inferred : pass_plan::ReceiveFlight::pending;
        // B-Human retains the last passTarget even when the sender has
        // fallen out of the live election roster. This only renews a walk
        // request: it cannot create a flight, a new taker or a possession.
        const bool pendingFreeKick=freeKick && !r.flyingAt && !r.finished;
        if (pendingFreeKick && same && old.trustedSourceTime && old.poseSequence==r.sequence &&
            freeKickRequest(r.sender,old,lag))
            r.freeKick.lastRequest=now;
        const bool withdrawn=pendingFreeKick && sameSession && newer && !intent.offerTo &&
            team_play::upright(intent) && r.freeKick.continuing(now);
        const bool invalidFreeKick=pendingFreeKick && (!sameSession || d.penalty[r.sender-1]!=PENALTY_NONE ||
            (same && lag>=set_play::FreeKickReception::ignoreAfter) ||
            (newer && (!old.isAlive || !team_play::upright(intent))) ||
            (ownFreeKick && (restart_.releasedTakers[r.sender-1] || r.lastAnnouncement<restart_.placementEpoch-.15 ||
                (restart_.owner && restart_.owner!=r.sender) || old.coordination.restartTakerReleased)));
        // A previous restart may have used the same sender, token and kind.
        // Continue through BALL_FREE, never into a different placement.
        const bool newRestart=restart && r.setPlay && (freeKick!=ownFreeKick ||
            (freeKick && (restart_.kind!=d.restartKind || !restart_.own ||
                          r.freeKick.placementEpoch!=restart_.placementEpoch)));
        if (invalidFreeKick || newRestart ||
            (r.opening && (d.penalty[r.sender-1]!=PENALTY_NONE || !sameSession ||
                (newer && !same && validOffer))) ||
            (!withdrawn && pass_plan::replacesReceive(flight,same,newer,
                validOffer,team_play::inFlight(intent),old.coordination.passArmed,sentAt,r.launch.impulse))) {
            if (r.flyingAt && !r.finished)
                RCLCPP_INFO(get_logger(),"team_pass receive_end sender=%d token=%u reason=superseded flight=1 next_receiver=%d next_token=%u",
                    r.sender,unsigned(r.token),int(intent.offerTo),unsigned(intent.token));
            tracePassReception("ended","sender_or_offer_changed");
            r={};
        }
    }
    const TMStatus* from=nullptr;
    int sender=0;
    double reportAge=0.;
    for (int i:peers) {
        const auto& mate=d.tmStatus[i];
        const auto& offer=mate.intent;
        const auto lag=teamReportAge(mate);
        if (!mate.trustedSourceTime || offer.offerTo!=self || !offer.token || !team_play::supported(offer) ||
            !team_play::upright(offer) || lag<0.) continue;
        if (ownFreeKick && !freeKickRequest(i+1,mate,lag)) continue;
        if ((!ownFreeKick || team_play::inFlight(offer)) && lag>team_radio::intentMaxAge) continue;
        if (opening_pass::reservedToken(offer.token) && (!openingKickoff_.playing() || restart ||
            offer.token!=openingKickoff_.token() || !mate.coordination.passOriginValid ||
            team_play::distance(mate.coordination.passOrigin,{})>.55)) continue;
        if (restart && (mate.coordination.restart!=context ||
                        mate.coordination.taker!=i+1)) continue;
        if (!restart && mate.coordination.restart && !team_play::inFlight(offer)) continue;
        const bool same=i+1==r.sender && offer.token==r.token && mate.radioSequence.session==r.session;
        if (!same && r.flyingAt && !r.finished && now-r.lastOnRoute<.60) continue;
        if (!from || std::make_tuple(!same,!team_play::inFlight(offer),lag,i+1) <
                     std::make_tuple(sender!=r.sender || from->intent.token!=r.token ||
                                     from->radioSequence.session!=r.session,
                                     !team_play::inFlight(from->intent),reportAge,sender)) {
            from=&mate; sender=i+1; reportAge=lag;
        }
    }
    if (from) {
        const bool different = r.session!=from->radioSequence.session || r.sender!=sender ||
                               r.token!=from->intent.token;
        if (different) {
            r={};
            r.sender=sender; r.token=from->intent.token; r.session=from->radioSequence.session;
            r.setPlay=restart || from->coordination.restart!=0 || from->coordination.freeKickFlight;
            r.opening=opening_pass::reservedToken(r.token);
            const auto target=team_play::target(from->intent);
            RCLCPP_INFO(get_logger(),"team_pass offered sender=%d token=%u target=(%.2f,%.2f) restart=%d",
                        sender,unsigned(r.token),target.x,target.y,r.setPlay);
        }
        const double sentAt=now-reportAge;
        if (set_play::freeKickPass(from->coordination)) {
            if (different && ownFreeKick) r.freeKick.placementEpoch=restart_.placementEpoch;
            r.freeKick.lastRequest=now;
        }
        r.sequence=r.freeKick.active()?from->poseSequence:from->radioSequence.last;
        r.lastAnnouncement=std::max(r.lastAnnouncement,sentAt);
        if (!r.flyingAt) {
            const auto target=team_play::target(from->intent);
            const auto origin=from->coordination.passOriginValid?from->coordination.passOrigin:xy(from->ballPosToField);
            if (different) r.preparation.origin=ownFreeKick && restart_.anchorKnown ? restart_.anchor : origin;
            if (team_play::distance(origin,r.origin)>.28 || team_play::distance(target,r.target)>.40) {
                r.arrival={};
                r.openingLane={};
                if (r.armed) { r.launch={}; r.armedAt=sentAt; }
            }
            r.target=target;
            r.origin=origin;
            if (!r.armed && from->coordination.passArmed) r.armedAt=sentAt;
            r.armed|=from->coordination.passArmed;
        }
        if (team_play::inFlight(from->intent)) {
            r.confirmedFlight=true;
            if (!r.flyingAt) r.flyingAt=now;
        }
    }
    reservedLane_.yielding=fresh && reservedLane_.receiver!=self &&
        reservedLane_.matches(now,current,velocity) &&
        !keeper_position::ownGoalShot(current,velocity,-.5*f.length,.5*f.goalWidth,
                                      -ballTrackingParameters_.friction).valid;
    if (reservedLane_.yielding || !r.sender) return;
    if (r.finished) {
        if (r.capturedAt>0. && now-r.capturedAt<(r.setPlay?2.8:.9) && local && d.ball.range<1.25)
            d.teamIntent.readyToken=static_cast<uint8_t>(0x80|r.token);
        if (!from && now-r.lastAnnouncement>.50 && now-r.capturedAt>2.8) r={};
        return;
    }

    // Real passes and tracking share one surface calibration. Only simulated
    // deliveries use separate opening and ordinary pass profiles.
    const double decay=r.opening ? openingRolloutDeceleration_ : passRolloutDeceleration_;
    const auto look=local ? current : team ? xy(d.tmBall.posToField) : r.origin;
    const bool onCourse=haveBall && pass_plan::onReceiveCourse(r.origin,r.target,look);
    const bool rolling=haveBall && pass_plan::rollingOnRoute(r.origin,r.target,look,speed);
    // Remember the receiver's motion and the identity of a pass independently.
    // An announced pass can't claim any rolling ball that happens to travel
    // along the old route before the sender has touched it.
    const auto opponentNear=[&](team_play::Point point) {
        for (const auto& o:d.getRobots()) {
            const double obstacleAge=msecsSince(o.timePoint);
            if (obstacleAge>=0. && obstacleAge<400. &&
                bhuman_play_ball::shirt(o.color,d.teamShirtColors,d.opponentShirtColors)==
                    bhuman_play_ball::Shirt::opponent &&
                team_play::distance(xy(o.posToField),point)<.67)
                return true;
        }
        return false;
    };
    const bool addressedOpening=r.opening && !restart && openingPass_.at>=0. &&
        openingPass_.receiver==self && d.kickoffTaker==r.sender;
    const bool contestedOpening=addressedOpening && !r.flyingAt &&
        (opponentNear(r.origin) || (fresh && opponentNear(observation.position)));
    const bool localLane=addressedOpening && fresh && now>=sample && now-sample<=.24 &&
        pass_plan::OpeningLaneWatch::inLane(r.origin,r.target,robot,observation.position,observation.velocity);
    if (addressedOpening && !r.flyingAt) {
        if (contestedOpening) r.openingLane={};
        else r.openingLane.observe(sample,now,now-r.lastAnnouncement,localLane);
    }
    const bool assignedOpening=addressedOpening && pass_plan::openingArrivalWindow(
        now-openingPass_.at,now-r.lastAnnouncement,from!=nullptr,r.openingLane.recent(now));
    // At kickoff an impulse near centre may just be the taker repositioning the ball.
    // An addressed, locally observed roll can start lateral cover before the flight report.
    if (!r.opening && !r.flyingAt && r.armed && fresh && !opponentNear(r.origin) &&
        r.launch.observe(r.origin,r.target,observation.position,observation.velocity,sample,r.armedAt)) {
        r.flyingAt=now;
        r.arrival.reason="local_launch";
        RCLCPP_INFO(get_logger(),"team_pass local_launch sender=%d token=%u",r.sender,unsigned(r.token));
    }
    if (!r.flyingAt && assignedOpening) {
        if (contestedOpening) {
            r.arrival={};
            r.arrival.reason="contested_lane";
        } else if (!motionFresh) {
            // No command on stale vision; retain the previous camera sample
            // until the next capture so a slow camera is not reset at tick rate.
            r.arrival.reason="stale_local_ball";
        } else {
            const auto reachable=pass_plan::receiveContact(robot,yaw,observation.position,observation.velocity,
                decay,{half.x-.12,half.y-.12},false,{config->vxLimit,std::min(1.,config->vyLimit),config->vthetaLimit});
            if (r.arrival.observe(r.origin,r.target,robot,observation.position,
                                   observation.velocity,sample,now,decay,reachable)) {
                r.flyingAt=now; // locally inferred; no radio confirmation or possession ACK
                RCLCPP_INFO(get_logger(),"team_pass local_arrival sender=%d token=%u range=%.2f",
                            r.sender,unsigned(r.token),d.ball.range);
            }
        }
    }
    const bool underway=r.flyingAt>0.;
    if (r.freeKick.active()) r.preparation.observe(look,speed,motionFresh || (!local && team && d.teamBallAge<.24));
    // A moving free kick is no longer a positioning request. This latch only
    // affects walking; it cannot acknowledge a pass or infer possession.
    const bool tracking=underway || r.preparation.moving;
    const double ballRange=team_play::distance(robot,look);
    const double ballSpeed=std::hypot(speed.x,speed.y);
    const auto& capture=useSimBallModel_ ? observation : flightPercept_;
    const double captureSpeed=std::hypot(capture.velocity.x,capture.velocity.y);
    const bool contested=underway && fresh && opponentNear(current);
    const double radialSpeed=team_play::dot(speed,{look.x-robot.x,look.y-robot.y})/
        std::max(.05,ballRange);
    const bool passedRobot=radialSpeed>0.;
    const bool localArriving=tracking && motionFresh && !passedRobot &&
        (rolling || (r.freeKick.active() && ballSpeed>.32 && radialSpeed<-.10));
    const bool atFoot=ballRange<.48 && d.ball.posToRobot.x>-.08 && std::abs(d.ball.posToRobot.y)<.27;
    if (contested) r.rebound={};
    else if (underway && motionFresh && now>=sample && now-sample<=.15)
        r.rebound.observe(capture.position,capture.velocity,sample,atFoot,localArriving,radialSpeed>.08);
    const bool checking=r.rebound.checking(now);
    const bool recovering=r.rebound.recovering(now,ballRange,owner==self);
    const bool chase=recovering && motionFresh;
    if (r.flyingAt && fresh && (onCourse || now-r.lastOnRoute<.38) &&
        ballRange<.44 && d.ball.posToRobot.x>-.16 && ballSpeed<2.6)
        r.nearContactAt=now;
    const bool afterContact=r.nearContactAt>0. && haveBall && (!rolling || passedRobot) &&
        pass_plan::retrieveAfterContact(now-r.nearContactAt,ballRange,ballSpeed,owner==self);
    // Keep the receiver on duty while a short pass slows down. Eligibility
    // to wait for it and permission to walk up to it are separate decisions.
    const bool clearOfTaker=team_play::distance(look,r.origin)>pass_plan::openingNudgeRadius;
    const bool shortOpening=r.opening && onCourse && ballRange<2.2 && ballSpeed<.62 && clearOfTaker;
    const bool waitingForStop=underway && haveBall &&
        (afterContact || shortOpening || pass_plan::collectableStop(r.origin,r.target,look,speed,robot));
    if (localArriving && (ballSpeed>=.40 || r.lastInterceptAt==0.))
        r.incomingDirection=speed;
    if (underway && team_play::dot(r.incomingDirection,r.incomingDirection)==0.)
        r.incomingDirection={r.target.x-r.origin.x,r.target.y-r.origin.y};
    const auto line=pass_plan::receiveLine(robot,yaw,look,r.incomingDirection);
    const double turn=team_play::angle(line.heading-yaw);
    const double toFeet=line.toFeet(robot,yaw,look);
    const bool approaching=!contested && !afterContact && !checking && !recovering &&
        line.aligned() && std::abs(turn)<.30 && radialSpeed<-.10 && clearOfTaker &&
        (waitingForStop || (localArriving && pass_plan::inCollectionZone(r.origin,r.target,look,robot)));
    if (underway && motionFresh)
        r.approach.observe(approaching,capture.position,capture.velocity,sample,now,toFeet,ballSpeed,decay);
    else r.approach={};
    const double forwardLimit=r.approach.limit;
    const bool stopsShort=r.approach.prediction.gap>pass_plan::receiveStandOff;
    if (!motionFresh || !waitingForStop) r.stop={};
    const bool stopped=motionFresh && waitingForStop &&
        r.stop.observe(capture.position,std::max(ballSpeed,captureSpeed),sample,now);
    const bool pickUp=r.stop.allowPickup(stopped && clearOfTaker && !contested && !checking &&
        std::max(ballSpeed,captureSpeed)<=.10,line.aligned(),capture.position);
    const bool dropped=haveBall && !onCourse && team_play::distance(look,r.origin)>.75;
    if (underway && (rolling || waitingForStop)) r.lastOnRoute=now;
    const bool recent=r.lastOnRoute>0. && now-r.lastOnRoute<.48 && !dropped;
    const bool retain=pass_plan::receiveKeepsMotion(underway,rolling,waitingForStop || checking || recovering,recent) &&
        (now-r.flyingAt<6. || ((afterContact || checking || recovering) && now-r.flyingAt<8.));
    const auto finish=[&](const char* reason) {
        RCLCPP_INFO(get_logger(),"team_pass receive_end sender=%d token=%u reason=%s flight=%d",
                    r.sender,unsigned(r.token),reason,r.flyingAt>0.);
        r.finished=true;
        tracePassReception("ended",reason);
    };
    // Compare independent captures before refreshing trajectoryAt below.
    const bool freshCapture=motionFresh && now>=sample && now-sample<=.15;
    const bool openingRoll=addressedOpening && underway && freshCapture && !afterContact &&
        !recovering && !stopsShort && r.trajectoryAt>0. &&
        pass_plan::inCollectionZone(r.origin,r.target,look,robot) &&
        pass_plan::meetOpeningRoll(xy(d.ball.posToRobot),velocity,r.previousVelocity,
                                   sample-r.trajectoryAt,captureSpeed,radialSpeed,line,turn);
    // Without the simulator contact feed, infer an intervening kick
    // from a velocity discontinuity next to an observed opponent.
    // A deflection at our own feet stays eligible for retrieval.
    if (r.flyingAt && fresh) {
        if (sample>r.trajectoryAt) {
            const double dt=sample-r.trajectoryAt;
            const double delta=team_play::distance(velocity,r.previousVelocity);
            if (r.trajectoryAt>0. && motionFresh && r.lastInterceptAt>0. &&
                now-r.lastInterceptAt<.45 && ballRange<.50 && d.ball.posToRobot.x>-.12 &&
                !contested && pass_plan::observedTrap(r.previousVelocity,velocity,dt,decay))
                r.trapSeenAt=sample;
            if (r.trajectoryAt>0. && dt<.33 && delta>.72 && ballSpeed>.65 && ballRange>.56 &&
                contested) {
                finish("opponent_touch");
                return;
            }
            r.trajectoryAt=sample;
            r.previousVelocity=velocity;
        }
    }
    // While holding on vision alone, a ball that has clearly left centre in
    // the wrong direction supersedes our old plan even before the grace ends.
    const bool elsewhere=assignedOpening && !from && !underway && fresh && team_play::distance(observation.position,r.origin)>.75 &&
        std::hypot(observation.velocity.x,observation.velocity.y)>.55 &&
        !pass_plan::rollingOnRoute(r.origin,r.target,observation.position,observation.velocity);
    const bool waitingForOpening=!underway && assignedOpening && !contestedOpening && !elsewhere &&
        (!dropped || localLane);
    const bool expired=r.freeKick.active() && !underway ? !r.freeKick.continuing(now) : now-r.lastAnnouncement>.50;
    if ((r.flyingAt && !retain && (dropped || now-r.flyingAt>1.1)) ||
        (!from && expired && !retain && !waitingForOpening)) {
        finish(r.flyingAt?(dropped?"off_course":"flight_ended"):"announcement_expired");
        return;
    }

    if (r.flyingAt && fresh && (onCourse || recent || afterContact || recovering)) {
        const bool controlled=d.ball.posToRobot.x>-.06 && std::abs(d.ball.posToRobot.y)<.25 &&
            d.ball.range<.48 && d.ballEstSpeed<.55 && !checking && !(recovering && radialSpeed>.08);
        if (r.control.observe(current,sample,controlled)) {
            r.finished=true; r.capturedAt=now;
            d.receiveClaim=true;
            d.teamIntent.readyToken=static_cast<uint8_t>(0x80|r.token);
            RCLCPP_INFO(get_logger(),"team_pass acquired sender=%d token=%u range=%.2f speed=%.2f restart=%d",
                        r.sender,unsigned(r.token),d.ball.range,d.ballEstSpeed,r.setPlay);
            tracePassReception("acquired","controlled_local_ball");
            return;
        }
    }
    if (r.release.released) return; // Still check capture/expiry above, never re-lock on the same token.
    auto target=r.preparation.position(robot,r.target,half,r.freeKick.active(),underway);
    if (r.opening && !tracking) {
        // READY establishes depth. Do not chase a rounded or revised
        // destination while waiting for evidence of departure.
        d.receiveForwardLimit=0.;
        const double dist=team_play::distance(r.origin,r.target);
        if (dist>.1) {
            target.x+=.16*(r.target.x-r.origin.x)/dist;
            target.y+=.16*(r.target.y-r.origin.y)/dist;
        }
    }
    double heading=pass_plan::faceBall(robot,look,yaw);
    const char* phase="prepare";
    // Full speed is available for getting into position, but use a
    // conservative toe reach when choosing the actual contact point.
    const auto contact=!localArriving ? pass_plan::ReceiveContact{} :
        r.opening ? pass_plan::openingCover(robot,yaw,look,speed,decay) :
        pass_plan::receiveContact(robot,yaw,look,speed,decay,{half.x-.12,half.y-.12},false,
            {config->vxLimit,std::min(1.,config->vyLimit),config->vthetaLimit});
    const double fieldTime=!r.opening && localArriving && !contact.valid && fieldContact_.valid ?
        pass_plan::receiveFallbackTime(fieldContact_.seconds,ballSpeed,
            std::max(.05,-ballTrackingParameters_.friction),decay) : 0.;
    const bool fieldIntercept=fieldTime>0.;
    const double sinceLastBlock=now-r.lastInterceptAt;
    const double remainingBlock=r.lastInterceptEta-sinceLastBlock;
    const bool finishStep=tracking && fresh && r.lastInterceptAt>0. &&
        pass_plan::finishCloseReceiveStep(sinceLastBlock,remainingBlock,ballRange,ballSpeed,
            contested,radialSpeed);
    const bool completeBlock=(motionFresh && ballSpeed>.32 && !passedRobot && !afterContact && remainingBlock>=-.06 &&
        r.lastInterceptAt>0. && now-r.lastInterceptAt<.24 && ballRange<.68 && d.ball.posToRobot.x>-.08) || finishStep;
    const bool coastingBlock=tracking && fresh && r.lastInterceptAt>0. &&
        pass_plan::continueReceiveBlock(age,now-r.lastInterceptAt,remainingBlock,ballRange,
            rolling && !passedRobot && !afterContact,!motionFresh && contested);
    const bool playRebound=pickUp && owner==self && !restart && !r.opening &&
        afterContact && r.trapSeenAt>=0. && remainingBlock<=0. &&
        pass_plan::playableAfterTrap(now-r.trapSeenAt,xy(d.ball.posToRobot),
            {std::cos(yaw)*speed.x+std::sin(yaw)*speed.y,-std::sin(yaw)*speed.x+std::cos(yaw)*speed.y});
    const bool cover=retain && fresh && (localArriving || waitingForStop || checking || recovering ||
        (r.lastInterceptAt>0. && sinceLastBlock<.24)) && !contested;
    const bool thisKick=owner==self && !restart && !r.opening && fresh && ballRange<.70 &&
        client->visualKickExecuting();
    const double interceptTime=fieldIntercept ? fieldTime : contact.seconds;
    // An arriving pass can override PlayBall. If the current kick is
    // already in the model, a delayed hint can only take over for an actual
    // imminent block or a block already in progress, not to collect/replan.
    const bool motionOverride=pass_plan::receiveTakesMotion(tracking,localArriving,fieldIntercept || contact.valid,
        (completeBlock && (!thisKick || remainingBlock<=.20)) ||
            (coastingBlock && (!thisKick || remainingBlock<=.20)),cover && !playRebound,thisKick,interceptTime);

    // A distant openingCover ETA is a time to our *stationary* feet, not
    // a committed step. Retire that hold and let updateLocalInterception
    // meet the ball this tick, or PlayBall approach if it will stop short.
    const bool meetOpening=openingRoll && (!contact.valid || contact.seconds>.75) &&
        !coastingBlock && (!completeBlock || remainingBlock>.38);
    const bool block=completeBlock || coastingBlock ||
        (localArriving && !stopsShort && (contact.valid || fieldIntercept));
    const bool canRelease=underway && owner==self && !restart && !d.isKickingOff &&
        !d.isOpponentKickingOff && !d.isFreekickKickingOff && !d.keeperGoalThreat &&
        clearOfTaker && !checking && (!block || meetOpening) &&
        tree->getEntry<std::string>("gc_game_sub_state_type")=="NONE";
    if (r.release.observe(freshCapture?sample:-1.,ballRange,radialSpeed,canRelease,
                          r.nearContactAt>0. && now-r.nearContactAt<.9,chase,pickUp || meetOpening)) {
        r.heldWhileActive=false;
        const char* reason=meetOpening?"opening_roll":chase?"confirmed_rebound":
            pickUp?"confirmed_short":"moving_away";
        RCLCPP_INFO(get_logger(),"team_pass play_ball_resumed sender=%d token=%u reason=%s age=%.3f",
                    r.sender,unsigned(r.token),reason,age);
        tracePassReception("play_ball",reason);
        return;
    }

    // Preserve pass tracking and capture telemetry while the regular ball
    // skill resumes. Only local motion interception outranks PlayBall.
    if (owner==self && !restart && !motionOverride && !r.opening) {
        if (r.heldWhileActive) {
            r.heldWhileActive=false;
            RCLCPP_INFO(get_logger(),"team_pass play_ball_resumed sender=%d token=%u reason=%s age=%.3f",
                r.sender,unsigned(r.token),playRebound?"playable_rebound":afterContact?"after_block":
                !motionFresh?"no_fresh_local_ball":!localArriving?"not_arriving":"no_reachable_block",age);
        }
        return;
    }
    if (tracking) {
        // Only a confirmed short roll may advance during opening cover.
        // Other passes can still walk to the earliest reachable contact.
        if (!pickUp && !chase) d.receiveForwardLimit=forwardLimit;
        phase="track";
        if (chase || pickUp) {
            const double offset=std::min(.24,ballRange);
            target={look.x-offset*std::cos(heading),look.y-offset*std::sin(heading)};
            phase=chase?"rebound":afterContact?"retrieve":"collect";
        } else if (checking || recovering) {
            phase=checking?"confirm_rebound":"track";
        } else if (localArriving && !stopsShort && (contact.valid || fieldIntercept)) {
            const auto& hit=contact.valid ? contact : fieldContact_;
            target=hit.stance;
            heading=hit.yaw;
            d.receiveInterceptTime=interceptTime;
            if (!r.opening) d.receiveForwardLimit.reset();
            r.lastInterceptAt=now;
            r.lastInterceptEta=interceptTime;
            r.lastInterceptPose={target.x,target.y,heading};
            phase="intercept";
        } else if (forwardLimit>0.) {
            const double advance=r.approach.prediction.gap-pass_plan::receiveStandOff;
            heading=line.heading;
            target=line.stance(robot,advance);
            phase="approach";
        } else if (localArriving || (waitingForStop && motionFresh && line.inFront &&
                   (stopped || r.lastInterceptAt==0. || sinceLastBlock>=.24))) {
            heading=line.heading;
            target=line.stance(robot);
            phase=localArriving && !stopsShort ? "cover" : "align";
        } else if (completeBlock || coastingBlock ||
                   (retain && fresh && r.lastInterceptAt>0. && sinceLastBlock<.24 && !passedRobot)) {
            target=xy(r.lastInterceptPose);
            heading=r.lastInterceptPose.theta;
            d.receiveInterceptTime=std::max(.08,remainingBlock);
            if (!r.opening) d.receiveForwardLimit.reset();
            phase="block";
        }
        if (owner==self && !r.heldWhileActive) {
            r.heldWhileActive=true;
            RCLCPP_INFO(get_logger(),"team_pass handoff sender=%d token=%u phase=%s range=%.2f speed=%.2f",
                r.sender,unsigned(r.token),phase,team_play::distance(robot,look),std::hypot(speed.x,speed.y));
        }
    }
    const double error=team_play::angle(heading-yaw);
    d.receiveTarget={std::clamp(target.x,-half.x+.12,half.x-.12),
                     std::clamp(target.y,-half.y+.12,half.y-.12),heading};
    d.receiveLook={look.x,look.y,0.};
    d.receiveFlight=underway;
    d.receiveRequested=true;
    if (set_play::acknowledgePreparation(r.freeKick.active(),r.opening,tracking,
                                         team_play::distance(robot,target),error))
        d.teamIntent.readyToken=r.token;
    const char* reason=r.confirmedFlight ? "radio_flight" :
        !from && waitingForOpening && localLane && now-r.lastAnnouncement>3.8 &&
            std::hypot(observation.velocity.x,observation.velocity.y)<.40 ? "watching_opening_on_vision" :
        (underway || assignedOpening) ? r.arrival.reason : "await_flight";
    tracePassReception(phase,reason);
    RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),350,
        "team_pass receive sender=%d token=%u target=(%.2f,%.2f) look=(%.2f,%.2f) source=%s flight=%d intercept=%d owner=%d yaw_deg=%.1f face_deg=%.1f error_deg=%.1f phase=%s eta=%.2f reason=%s",
        r.sender,unsigned(r.token),target.x,target.y,look.x,look.y,local?"local":team?"team":"origin",
        d.receiveFlight,d.receiveInterceptTime>0.,owner,yaw*180./M_PI,heading*180./M_PI,error*180./M_PI,phase,d.receiveInterceptTime,reason);
}
