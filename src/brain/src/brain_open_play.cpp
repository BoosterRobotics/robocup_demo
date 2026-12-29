#include "brain_team_play_detail.h"
#include "utils/pass_plan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <string_view>
#include <utility>

using brain_team_play_detail::point;

bool Brain::continueRestartPass(bool trackingBall, double now)
{
    auto& d = *data;
    auto& intent = d.teamIntent;
    auto& coordination = d.teamCoordination;
    if (!trackingBall) d.shotTargetValid=false;
    if (intent.offerTo && now<restartPassUntil_) {
        intent.tactic|=team_play::flightBit;
        coordination.passOrigin=restartPassOrigin_;
        coordination.freeKickFlight=true;
        coordination.passOriginValid=true;
        d.passDeparted=true;
        resetContactStep("restart_pass");
        return true;
    }
    restartPassUntil_=0.;
    intent.offerTo=0;
    intent.token=0;
    return false;
}

void Brain::endOpenPass(const TacticsFrame& frame, double executionClock, const char* reason,
                        const bhuman_play_ball::PassDelivery* rejected, bool observeContact)
{
    if (!openPass_.receiver) return;
    RCLCPP_INFO(get_logger(),"team_pass ended receiver=%d token=%u reason=%s released=%d owner=%d armed=%d age=%.2f reject=%s range=%.2f mate_eta=%.2f ball_eta=%.2f exit_margin=%.2f",
        openPass_.receiver,unsigned(openPass_.token),reason,openPass_.releasedAt>0.,frame.owner,
        openPass_.armed,frame.now-openPass_.started,rejected?bhuman_play_ball::passRejectName(rejected->reject):"na",
        rejected?rejected->range:0.,rejected?rejected->mateTime:0.,
        rejected && std::isfinite(rejected->ballTime)?rejected->ballTime:0.,
        rejected?rejected->exitMargin:9.);
    if (observeContact && !openPass_.releasedAt && openPass_.armed &&
        frame.execution.token==openPass_.token && openPass_.lastSampleRange<pass_plan::finalStepRange &&
        openPass_.lastSampleAt>=openPass_.adoption.at && executionClock-openPass_.lastSampleAt<.24) {
        canceledPass_=openPass_;
        canceledPassUntil_=executionClock+.20;
    }
    openPass_={};
    data->teamCoordination.passFinalStep=false;
}

void Brain::relayOpenPass(const TacticsFrame& frame, double executionClock)
{
    auto& intent = data->teamIntent;
    auto& coordination = data->teamCoordination;
    intent.offerTo=openPass_.receiver;
    intent.token=openPass_.token;
    intent.targetX=team_play::coordinate(openPass_.target.x);
    intent.targetY=team_play::coordinate(openPass_.target.y);
    coordination.passArmed=openPass_.armed;
    coordination.passFinalStep=openPass_.executionUntil>executionClock && !openPass_.releasedAt &&
        frame.owner==frame.self && frame.execution.token==openPass_.token;
    coordination.passOrigin=openPass_.origin;
    coordination.passOriginValid=true;
}

void Brain::requestOpenPass(const TacticsFrame& frame, double executionClock)
{
    auto& d = *data;
    relayOpenPass(frame, executionClock);
    d.passReady=true;
    d.passTarget={openPass_.target.x,openPass_.target.y,0.};
    d.plannedPassLength=openPass_.length;
    d.plannedPassJustHit=openPass_.quick;
    d.shotTargetValid=false;
}

bool Brain::updatePassFlight(const TacticsFrame& frame, const TacticsBall& ball, const PassObservation& passFrame)
{
    auto& d = *data;
    auto& intent = d.teamIntent;
    const auto& execution = frame.execution;
    const auto now = frame.now;
    const auto owner = frame.owner;
    const auto& base = ball.position;
    const double executionClock = passFrame.executionClock;
    const auto& observation = passFrame.sample;
    // Observe only the pass that the model confirmed it was executing. A
    // preceding shot/clear or a superseded proposal cannot arm this one.
    const double observationStamp=observation.stamp;
    if (openPass_.receiver && !openPass_.releasedAt && openPass_.launchCandidateAt<0. &&
        execution.token==openPass_.token && execution.request_ns>=openPass_.requestedAfter) {
        const double adopted=useSimBallModel_ ? execution.start_sim_us*1e-6 : execution.start_ns*1e-9;
        if (adopted>openPass_.adoption.at && adopted>0.) {
            const bool first=!openPass_.armed;
            openPass_.adoption.at=adopted;
            openPass_.armed=true;
            if (first)
            RCLCPP_INFO(get_logger(),"team_pass armed receiver=%d token=%u range=%.2f target=(%.2f,%.2f) model_start=%.6f request_ns=%lld",
                openPass_.receiver,unsigned(openPass_.token),d.ball.range,openPass_.target.x,openPass_.target.y,
                adopted,static_cast<long long>(execution.request_ns));
        }
    }
    if (openPass_.launchCandidateAt>=0. && now-openPass_.launchCandidateAt>.35 && !openPass_.releasedAt) {
        openPass_.launchCandidateAt=-1.;
        openPass_.evidence={};
    }
    const auto observeDeparture=[&](OpenPassTelemetry& pass,bool afterReplan) {
        if (!pass.receiver || !passFrame.fresh || observationStamp<=pass.lastSampleAt) return pass_plan::Departure::still;
        pass.adoption.remember(observationStamp,observation.velocity);
        auto departure=pass_plan::Departure::still;
        if (pass.armed && !pass.releasedAt && observationStamp>pass.adoption.at) {
            // Only the first impulse must have occurred around the cancel
            // boundary; later frames can confirm a flight already detected.
            const bool mayBeFromKick=afterReplan ? observationStamp<=canceledPassUntil_-.14 : execution.token==pass.token;
            if (pass.launchCandidateAt<0. && mayBeFromKick &&
                pass_plan::bracketsKick(pass.lastSampleAt,observationStamp,pass.adoption.at) &&
                pass.lastSampleRange<.55 &&
                pass_plan::launchImpulse(pass.origin,pass.target,pass.lastSampleVelocity,observation.velocity) &&
                pass.adoption.newLaunch(observationStamp,pass.origin,pass.target,
                    observation.velocity,pass.initialVelocity)) {
                pass.launchCandidateAt=now;
            }
            if (pass.launchCandidateAt>=0.) {
                departure=pass_plan::observeLaunch(pass.evidence,pass.origin,pass.target,
                    observation.position,observation.velocity,observationStamp);
                if (departure==pass_plan::Departure::onRoute) {
                    pass.releasedAt=now;
                    d.passDeparted=true; // also yield if possession is reported in this same frame
                    RCLCPP_INFO(get_logger(),"team_pass released receiver=%d token=%u speed=%.2f ball=(%.2f,%.2f) owner=%d after_replan=%d",
                        pass.receiver,unsigned(pass.token),d.ballEstSpeed,base.x,base.y,owner,afterReplan);
                }
            }
        }
        pass.lastSampleAt=observationStamp;
        pass.lastSampleVelocity=observation.velocity;
        pass.lastSampleRange=d.ball.range;
        return departure;
    };
    if (observeDeparture(openPass_,false)==pass_plan::Departure::offRoute)
        endOpenPass(frame, executionClock, "off_route",nullptr,false);
    if (canceledPass_.receiver) {
        if (openPass_.releasedAt || executionClock>=canceledPassUntil_ || d.receiveRequested ||
            d.keeperGoalThreat || tree->getEntry<bool>("ball_out") ||
            d.penalty[canceledPass_.receiver-1]!=PENALTY_NONE) {
            canceledPass_={};
        } else {
            const auto departed=observeDeparture(canceledPass_,true);
            if (departed==pass_plan::Departure::onRoute) {
                endOpenPass(frame, executionClock, "previous_pass_released",nullptr,false);
                openPass_=std::move(canceledPass_);
            }
            if (departed!=pass_plan::Departure::still) canceledPass_={};
        }
    }
    if (openPass_.releasedAt>0.) {
        // Carry the executed pass through the ordinary role handoff, so the
        // receiver sees the executed ray before the next action takes over.
        const auto& report=d.tmStatus[openPass_.receiver-1];
        const bool taken=teamReportAge(report)<1.25 && team_play::possession(report.intent) &&
            team_play::acknowledged(report.intent)==openPass_.token;
        const bool onRoute=pass_plan::rollingOnRoute(openPass_.origin,openPass_.target,base,passFrame.velocity);
        const double since=now-openPass_.releasedAt;
        if (!taken && (since<.65 || (since<1.25 && onRoute)) && !tree->getEntry<bool>("ball_out")) {
            relayOpenPass(frame, executionClock);
            intent.tactic|=team_play::flightBit;
            d.passDeparted=true;
            d.shotTargetValid=false;
            resetContactStep("pass_departed");
            return true;
        }
        endOpenPass(frame, executionClock, "flight_announced");
    }
    return false;
}

bool Brain::holdOpenPlayKick(const TacticsFrame& frame, const TacticsBall& ball, double executionClock)
{
    auto& d = *data;
    const auto owner = frame.owner;
    const auto now = frame.now;
    if (owner!=frame.self || d.receiveActive || d.yieldingPassLane || !ball.tracked || d.passDeparted ||
        d.keeperGoalThreat || !client->kickSpeedSupported() || !client->motionReady()) {
        resetContactStep(!ball.tracked ? "ball" : d.keeperGoalThreat ? "defense" : "handoff");
        // Active-role voting can change before the next camera frame
        // confirms an acceleration already observed along the pass ray.
        // Retain the same announcement only; the old player stops kicking.
        const bool pendingLaunch=openPass_.launchCandidateAt>=0.;
        if (openPass_.armed && !d.receiveActive && !d.passDeparted && !d.keeperGoalThreat &&
            client->motionReady() && (owner==openPass_.receiver || pendingLaunch)) {
            if (openPass_.interruptedAt<0.) openPass_.interruptedAt=now;
            if (now-openPass_.interruptedAt<.32) {
                relayOpenPass(frame, executionClock);
                d.shotTargetValid=false;
                return true;
            }
        }
        endOpenPass(frame, executionClock, owner!=frame.self?"role_changed":d.receiveActive?"receiving":
                 d.yieldingPassLane?"yield_pass_lane":"not_playable");
        playBall_={};
        duelActive_=false;
        d.shotTargetValid=false;
        return true;
    }
    return false;
}

void Brain::selectOpenPlayKick(const TacticsFrame& frame, const TacticsBall& ball,
                               const PassObservation& passFrame, const TacticalRobots& robots, bool published)
{
    auto& d = *data;
    const auto self = frame.self;
    const auto now = frame.now;
    const auto& execution = frame.execution;
    const auto& base = ball.position;
    const auto& f = config->fieldDimensions;
    const double executionClock = passFrame.executionClock;
    openPass_.interruptedAt=-1.;
    using namespace bhuman_play_ball;
    const Field pitch{f.length*.5,f.width*.5,f.goalWidth,f.goalAreaLength,
        f.penaltyAreaLength,f.circleRadius,f.penaltyDist,.05,.55,.05,f.penaltyAreaWidth*.5};
    const bool keeper=self==d.activeGoaliePlayerId;
    const auto oldAction=std::string_view(d.plannedKickAction);
    const bool announced=published && openPass_.receiver && d.sentTeamIntent.offerTo==openPass_.receiver &&
        d.sentTeamIntent.token==openPass_.token && !team_play::inFlight(d.sentTeamIntent);
    const auto robot=point(d.robotPoseToField);
    const auto yaw=d.robotPoseToField.theta;
    const auto seenAge=strategyBallAge();
    const double radialSpeed=d.ball.range>.01 ?
        team_play::dot({base.x-robot.x,base.y-robot.y},passFrame.velocity)/d.ball.range : 0.;
    const auto contactBall=[&](bool entering) {
        return bhumanBallUsable() && ContactStep::playable(seenAge,d.ball.range,d.ballEstSpeed,radialSpeed,entering);
    };
    // Teammates still block kicks, but their presence alone is not a duel.
    duelActive_=duel(base,robot,yaw,robots.visibleCenters,seenAge,duelActive_);
    const auto& reception=incomingPass_;
    const bool justReceived=reception.flyingAt>0. &&
        ((reception.capturedAt>0. && executionClock-reception.capturedAt<.85) ||
         (reception.nearContactAt>0. && executionClock-reception.nearContactAt<.65));
    // A receiver normally faces the passer, so an opponent behind the
    // receiver may be outside Zweikampf's front sector but still at the ball.
    double rivalDistance=std::numeric_limits<double>::infinity();
    for (const auto p:robots.visibleCenters) rivalDistance=std::min(rivalDistance,distance(p,base));
    const bool rivalAtBall=rivalDistance<.85;
    const ClearanceConditions clearanceConditions{passRolloutDeceleration_,rivalDistance};
    const bool defensive=protectOwnEnd(base,pitch,keeper,duelActive_ || justReceived || rivalAtBall);
    // An attacking incumbent must not carry its priority into a defensive
    // touch (e.g. a rebound coming back toward our goal).
    if (defensive && duelPriority(playBall_.duelPose.kick)==0) playBall_.duelPose={};
    const bool clearingMouth=ownGoalMouth(base,pitch,d.shotTargetValid && oldAction=="goal_mouth_clear");
    const auto contactAction=[](std::string_view action) {
        return action=="shoot" || action=="clear" || action=="duel_shot" ||
            action=="duel_clear" || action=="duel_steal" || action=="defensive_clear";
    };
    auto& step=finalKickStep_;
    const auto& stability = config->shotStability;
    const bool previousShot = d.shotTargetValid && ContactStep::isShot(oldAction);
    const int64_t shotRequest = execution.token ? 0 : execution.request_ns;
    if (step.ballChanged(base, d.ball.range)) resetContactStep("ball_moved");
    std::optional<std::vector<Obstacle>> correctedObstacles;
    const auto duelBlockers=[&]() -> const std::vector<Obstacle>& {
        if (!correctedObstacles)
            correctedObstacles=duelFootprints(base,yaw,seenAge,robots.visibleBlockers);
        return *correctedObstacles;
    };
    const auto& physical=duelActive_ ? duelBlockers() : robots.visibleBlockers;
    const auto contactLane=[&](double direction) {
        return duelLane(base,direction,pitch,physical)>=.30;
    };
    const auto clearShotRay=[&](double heading) {
        return clearGoalRay(base,heading,pitch,physical);
    };
    if (step.active()) {
        const bool safeHeld=!defensive || ((oldAction=="defensive_clear" ||
            oldAction=="clear" || oldAction=="duel_clear") && safeDefensiveRay(base,step.direction,pitch));
        const bool executionStillValid = step.executionValid(shotRequest, stability.enabled);
        const bool onBall = contactBall(false) && (!stability.enabled || !previousShot || !d.lose_ball) &&
            (!step.stabilizingShot || d.ball.range <= stability.lockDistance);
        const bool laneOpen = (step.requestedShot || step.lateRedirect) ?
            clearShotRay(step.direction) : oldAction=="duel_steal" ?
            clearanceOpen(playBall_.duelPose,base,yaw,pitch,physical,defensive) : contactLane(step.direction);
        if (!clearingMouth && safeHeld && d.shotTargetValid && contactAction(oldAction) && !openPass_.receiver &&
            executionStillValid && step.retained(executionClock, base, onBall, laneOpen)) {
            if (!execution.token && step.acknowledge(executionClock,execution.request_ns))
                RCLCPP_INFO(get_logger(),"team_kick final_step action=%s range=%.2f",d.plannedKickAction,d.ball.range);
            // In direction-only mode the planner still chooses the current kick flags.
            if (!step.stabilizingShot || stability.lockShotMode) return;
        } else {
            if (step.stabilizingShot)
                RCLCPP_INFO(get_logger(), "team_kick shot_release reason=%s range=%.2f",
                            !executionStillValid ? "motion" : !onBall ? "ball" : !laneOpen ? "lane" :
                            executionClock >= step.until ? "timeout" : defensive || clearingMouth ? "defense" :
                            "tactics", d.ball.range);
            step.close();
        }
    }
    const double decay=passRolloutDeceleration_;
    const auto eligible=[&](const Mate& m) {
        if (m.id<=0 || !m.available || m.keeper || !d.tmStatus[m.id-1].trustedSourceTime) return false;
        const double age=teamReportAge(d.tmStatus[m.id-1]);
        return age>=0. && age<=team_radio::intentMaxAge;
    };
    const auto unsafePass=[&](team_play::Point target, bool fixedRay) {
        if (!defensive) return false;
        const double heading=bearing(base,target);
        return !safeDefensiveRay(base,heading,pitch) ||
            (!fixedRay && std::abs(team_play::angle(heading-yaw))>95.*degree);
    };
    const auto currentDelivery=[&](const Mate& m,bool fixedRay=false) {
        if (!eligible(m)) {
            PassDelivery result;
            result.reject=PassReject::receiver;
            return result;
        }
        const auto target=fixedRay?pass_plan::translatedPassTarget(openPass_.origin,openPass_.target,base):openPass_.target;
        if (unsafePass(target,fixedRay)) {
            PassDelivery result;
            result.reject=PassReject::ownGoal;
            return result;
        }
        return passDelivery(base,target,m.position,pitch,robots.opponents,decay,openPass_.quick,
            false,true,robots.visibleBlockers,m.id,kick_distance::nativeSpeedForLength(openPass_.length));
    };
    const auto passReceiver=std::find_if(robots.mates.begin(),robots.mates.end(),[&](const Mate& m) {
        return openPass_.receiver>0 && m.id==openPass_.receiver && m.available;
    });
    const auto saferClear=[&](const std::vector<Obstacle>& obstacles) {
        const auto previous=oldAction=="defensive_clear" && d.shotTargetValid ?
            d.publishedKickDirection : std::numeric_limits<double>::quiet_NaN();
        return defensiveClear(base,yaw,pitch,obstacles,previous,justReceived || duelActive_ || rivalAtBall,clearanceConditions);
    };
    if (!clearingMouth) {
        // Once the ball accelerates, keep the acknowledged direction and
        // power while waiting for a second measured point to confirm it.
        if (openPass_.launchCandidateAt>=0. && passReceiver!=robots.mates.end()) {
            requestOpenPass(frame, executionClock);
            return;
        }
        // Don't spend the final step in the approach. Once near contact,
        // evaluate exactly the ray MotionCore will kick from today's ball
        // position instead of bending it back toward yesterday's endpoint.
        const bool nearContact=openPass_.armed && passReceiver!=robots.mates.end() &&
            execution.token==openPass_.token && d.ball.range<pass_plan::finalStepRange && contactBall(true);
        if (nearContact && !openPass_.usedFinalStepWindow) {
            openPass_.executionUntil=executionClock+pass_plan::finalStepWindow;
            openPass_.usedFinalStepWindow=true;
            RCLCPP_INFO(get_logger(),"team_pass final_step receiver=%d token=%u range=%.2f",
                openPass_.receiver,unsigned(openPass_.token),d.ball.range);
        }
        if (openPass_.executionUntil>executionClock) {
            const bool onBall=contactBall(false) && distance(base,openPass_.origin)<.25;
            const auto checked=passReceiver!=robots.mates.end() && onBall?currentDelivery(*passReceiver,true):PassDelivery{};
            if ((!execution.token || execution.token==openPass_.token) && onBall && checked.valid()) {
                playBall_.lastReceiver=openPass_.receiver;
                requestOpenPass(frame, executionClock);
                return;
            }
            endOpenPass(frame, executionClock, execution.token && execution.token!=openPass_.token?"final_step_motion_interrupted":!onBall?"final_step_ball_moved":
                passReceiver==robots.mates.end()?"final_step_receiver_lost":"final_step_delivery_rejected",
                passReceiver!=robots.mates.end() && onBall?&checked:nullptr);
        }
    }
    // Evaluate a new action only when neither pass confirmation nor the final step takes precedence.
    const auto dribble=dribbleTarget(base,pitch,robots.shotBlockers);
    const auto oldTarget=point(d.shotTarget);
    const bool wasShot=d.shotTargetValid && oldAction=="shoot";
    const auto goal=defensive ? bhuman_play_ball::Kick{} :
        shot(base,pitch,robots.tacticalBlockers,!wasShot || d.plannedKickStrong,wasShot?&oldTarget:nullptr);
    const bool goalValid=goal.rating>=0.;
    std::array<std::optional<PassDelivery>,HL_MAX_NUM_PLAYERS+1> options;
    const auto outlet=[&](const Mate& m) -> PassDelivery {
        if (!eligible(m)) {
            PassDelivery result;
            result.reject=PassReject::receiver;
            return result;
        }
        if (options[m.id]) return *options[m.id];
        const bool continuing=openPass_.receiver==m.id && (announced || openPass_.armed);
        const team_play::Point* old=continuing?&openPass_.target:nullptr;
        const double oldSpeed=continuing && openPass_.quick==duelActive_?
            kick_distance::nativeSpeedForLength(openPass_.length):0.;
        return options[m.id].emplace(passSearch_.search(base,m,pitch,robots.mates,robots.opponents,robots.visibleBlockers,decay,
            duelActive_,false,old,oldSpeed,false,robots.passRisks));
    };
    bhuman_play_ball::Kick clearance;
    const auto choice=playBall_.choose(base,ball.focus,d.ball.range,pitch,robots.mates,robots.opponents,goalValid,dribble,keeper,[&] {
        if (defensive) return clearance=saferClear(robots.visibleBlockers);
        const auto oldClear=oldAction=="clear" && d.shotTargetValid ?
            bearing(base,oldTarget):std::numeric_limits<double>::quiet_NaN();
        clearance=clear(base,pitch,robots.mates,robots.opponents,oldClear);
        return clearance;
    },!defensive,duelActive_ ? std::function<PassDelivery(const Mate&)>{}:outlet, nullptr, robots.passRisks);
    // Shirt 0 is a visible teammate with no radio identity. It is an
    // obstacle, never a pass target; PlayBall also returns 0 for no pass.
    auto receiver=std::find_if(robots.mates.begin(),robots.mates.end(),[&](const Mate& m) {
        return choice.receiver>0 && m.id==choice.receiver;
    });
    const auto canKeepShot = [&] {
        return previousShot && !defensive && !clearingMouth && !openPass_.receiver && shotRequest > 0 &&
               (!stability.enabled || !d.lose_ball) && !step.usedLateRedirect && contactBall(true);
    };
    const auto applyKick=[&](bhuman_play_ball::Kick kick,bool prepareContact=true) {
        const double heading=bearing(base,kick.target);
        const bool shot = ContactStep::isShot(kick.action);
        if (shot && stability.enabled && canKeepShot() &&
            step.holdShotChange(stability, executionClock, shotRequest, base, d.ball.range,
                                kick, heading, clearShotRay(step.publishedHeading))) {
            RCLCPP_INFO(get_logger(),
                        "team_kick shot_hold action=%s proposed=%s direction_field=%.3f proposed_field=%.3f "
                        "range=%.2f duration=%.3f lock_mode=%d",
                        step.publishedShot.action, kick.action, step.direction, heading, d.ball.range,
                        stability.holdTime, stability.lockShotMode);
        }
        if (step.stabilizingShot && !shot)
            RCLCPP_INFO(get_logger(), "team_kick shot_release reason=%s range=%.2f", kick.action, d.ball.range);
        step.applyShotHold(kick, stability.lockShotMode);
        if (!shot && step.adopted && canKeepShot() &&
            step.keepShotBeforeFallback(executionClock,kick.action,base.x,d.ball.range,heading-d.publishedKickDirection,
                kick_distance::nativeSpeedForLength(d.plannedKickLength,d.plannedKickStrong) -
                    kick_distance::nativeSpeedForLength(kick.length,kick.strong),
                execution.request_ns,clearShotRay(d.publishedKickDirection)) &&
            step.finishAdoptedShot(executionClock,execution.request_ns,base,d.publishedKickDirection)) {
            RCLCPP_INFO(get_logger(),"team_kick finish_shot_before_fallback next=%s range=%.2f",kick.action,d.ball.range);
            return;
        }
        const bool changing=kick.strong!=d.plannedKickStrong;
        const double turn=std::abs(team_play::angle(bearing(base,kick.target)-bearing(base,point(d.shotTarget))));
        if (!d.shotTargetValid || changing || oldAction!=kick.action || turn>8.*degree) {
            RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),450,
                "team_play_ball action=%s xg=%.3f alternative=%.3f length=%.2f target=(%.2f,%.2f) strong=%d",
                kick.action,choice.shot,choice.alternative,kick.length,kick.target.x,kick.target.y,kick.strong);
        }
        const auto direction=std::string_view(kick.action)=="duel_block"?bearing({-pitch.x,0.},base):0.;
        d.shotTarget={kick.target.x,kick.target.y,direction};
        d.shotTargetValid=true;
        d.plannedKickLength=kick.length;
        d.plannedKickStrong=kick.strong;
        d.plannedKickJustHit=kick.justHit;
        d.plannedKickAction=kick.action;
        // Commit the field angle and request before it travels to motion.
        // Otherwise a stream of tactical changes can keep invalidating the
        // acknowledgement before a single contact step has started.
        const bool motionHasStarted=!execution.token && step.requestedAfter>0 &&
            execution.request_ns>=step.requestedAfter;
        if (prepareContact && !step.active() && !clearingMouth && contactAction(kick.action) && (!step.used || motionHasStarted) &&
            contactBall(true) && ContactStep::canPrepare(d.ball.range) && (shot?clearShotRay(heading):contactLane(heading)) &&
            step.start(executionClock,get_clock()->now().nanoseconds(),base,heading,motionHasStarted,
                shot))
            RCLCPP_INFO(get_logger(),"team_kick contact_request action=%s range=%.2f speed=%.2f radial=%.2f",
                kick.action,d.ball.range,d.ballEstSpeed,radialSpeed);
    };
    if (clearingMouth) {
        endOpenPass(frame, executionClock, "own_goal_clearance");
        playBall_={};
        duelActive_=false;
        auto clearMouth=ownGoalClear(base,robot,yaw,pitch,robots.visibleCenters);
        if (clearMouth.rating<0.)
            clearMouth=duelKick(base,robot,yaw,pitch,duelBlockers(),
                dribble,nullptr,nullptr,{},nullptr,true,clearanceConditions);
        applyKick(clearMouth);
        return;
    }
    bhuman_play_ball::Kick pressure;
    if (duelActive_) {
        // Zweikampf evaluates the skill request issued by PlayBall. If
        // it rejects a close back pass, don't create another addressed
        // plan from the second-best strategic candidate.
        if (receiver==robots.mates.end() || !playBall_.duelPass.accept(receiver->id,now,
                bearing(base,receiver->position),yaw,rivalDistance)) {
            receiver=robots.mates.end();
        }
        auto& incumbent=playBall_.duelPose;
        if (!defensive && incumbent.forcedDribble(now)) {
            endOpenPass(frame, executionClock, "duel_inactive");
            applyKick({dribble,.75,0.,false,"duel_dribble",true});
            return;
        }
        if (incumbent.emptySince>=0. && now-incumbent.emptySince>=5.)
            incumbent={};
        std::vector<std::pair<int,PassDelivery>> safeOutlets;
        std::vector<Mate> duelMates;
        const auto ignored=playBall_.duelPass.ignored;
        for (const auto& m:robots.mates) {
            if (!eligible(m) || m.id==ignored) continue;
            duelMates.push_back(m);
            // Longer theoretical ranges can matter on physical carpet, but
            // don't search an outlet whose teammate can't reach even the
            // furthest possible endpoint of our currently bounded kick.
            if (distance(base,m.position)>passDeliveryMaxTravel(decay,true)+1.65) continue;
            const auto p=outlet(m);
            if (p.valid()) safeOutlets.emplace_back(m.id,p);
        }
        const auto& obstacles=duelBlockers();
        auto evaluated=duelKick(base,robot,yaw,pitch,obstacles,dribble,
            receiver!=robots.mates.end()?&*receiver:nullptr,&incumbent,duelMates,&safeOutlets,defensive,clearanceConditions);
        const int evaluatedReceiver=duelPriority(evaluated)==1?evaluated.receiver:0;
        // Like Zweikampf, keep a higher-priority incumbent briefly on a
        // downgrade. Recheck the physical outlet with the already requested
        // power rather than treating the network's kick length as rollout.
        const bool awaitingAck=!openPass_.armed && now>=openPass_.started &&
            now-openPass_.started<ContactStep::acknowledgementTime && !execution.token;
        const bool stillAddressable=passReceiver!=robots.mates.end() &&
            openPass_.receiver==incumbent.receiver &&
            (awaitingAck || (openPass_.armed && execution.token==openPass_.token)) &&
            currentDelivery(*passReceiver,openPass_.armed).valid();
        const bool shotLaneClear=std::string_view(incumbent.kick.action)=="duel_shot" &&
            clearShotRay(bearing(base,incumbent.kick.target));
        const double motionStart=(!defensive && !justReceived && !openPass_.receiver && !execution.token &&
            execution.request_ns>0) ? (useSimBallModel_ ? execution.start_sim_us*1e-6 : execution.start_ns*1e-9) : -1.;
        const bool candidateShot=std::string_view(evaluated.action)=="duel_shot";
        evaluated=incumbent.checkReopening(evaluated,base,passFrame.velocity,d.ball.range,executionClock,
            passFrame.sample.stamp,motionStart,shotLaneClear,pitch,obstacles,robots.visibleBlockers);
        const bool clearanceSafe=d.shotTargetValid && oldAction==incumbent.kick.action &&
            seenAge>=0. && seenAge<.22 && d.ballEstSpeed<1.15 &&
            clearanceOpen(incumbent,base,yaw,pitch,obstacles,defensive);
        const bool nearBall=d.ball.range<.85 && contactBall(false);
        bool retainDirection=false;
        if (stabilizeDuelDirection_) {
            // Never prolong an addressed pass, a physical block or a stale ray.
            const bool safe=nearBall && !openPass_.receiver && !defensive &&
                d.shotTargetValid && oldAction==incumbent.kick.action &&
                seenAge>=0. && seenAge<.22 && distance(incumbent.ball,base)<.18 &&
                (clearanceSafe || shotLaneClear) && evaluated.rating>=0. &&
                duelPriority(evaluated)<3 && std::string_view(evaluated.action)!="defensive_clear";
            const double heading=bearing(shotLaneClear?base:incumbent.ball,incumbent.kick.target);
            const double proposed=bearing(base,evaluated.target);
            bool oldRisk=false, newRisk=false;
            double closing=0.;
            if (safe && d.ball.range<=.75 && rivalDistance>DuelDirection::urgentDistance &&
                (duelPriority(evaluated)==0 || duelPriority(evaluated)==2)) {
                const double travel=shotLaneClear?distance(base,incumbent.kick.target):
                    distance(incumbent.ball,incumbent.kick.target);
                for (const auto& rival:robots.approaches) {
                    closing=std::max(closing,rival.closing(base));
                    oldRisk |= rival.threatens(base,heading,travel);
                    newRisk |= rival.threatens(base,proposed,distance(base,evaluated.target));
                }
            }
            retainDirection=incumbent.direction.retain(executionClock,d.ball.range,rivalDistance,
                heading,proposed,safe,oldRisk,newRisk);
            if (closing>=.8 && std::abs(team_play::angle(proposed-heading))>15.*degree) {
                RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),100,
                    "team_duel rush rival=%.3f closing=%.2f old=%.3f proposed=%.3f old_risk=%d new_risk=%d retain=%d",
                    rivalDistance,closing,heading,proposed,oldRisk,newRisk,retainDirection);
            }
        }
        pressure=incumbent.update(evaluated,evaluatedReceiver,base,now,stillAddressable,shotLaneClear,
                                  clearanceSafe,nearBall,retainDirection,executionClock);
        if (stillAddressable && duelPriority(pressure)==1 && incumbent.receiver==openPass_.receiver &&
            duelPriority(evaluated)>duelPriority(pressure)) {
            requestOpenPass(frame, executionClock);
            return;
        }
        if (duelPriority(pressure)!=1) {
            if (openPass_.receiver)
                RCLCPP_INFO(get_logger(),
                    "team_duel override receiver=%d token=%u next=%s candidate=%d armed=%d",
                    openPass_.receiver,unsigned(openPass_.token),pressure.action,choice.receiver,openPass_.armed);
            const auto checked=passReceiver!=robots.mates.end()?currentDelivery(*passReceiver):PassDelivery{};
            endOpenPass(frame, executionClock, passReceiver!=robots.mates.end() && !checked.valid()?"pass_delivery_unavailable":"duel_override",
                passReceiver!=robots.mates.end() && !checked.valid()?&checked:nullptr);
            // A provisional hold must not start a longer contact window.
            const bool provisional=duelPriority(pressure)==2 && (candidateShot || evaluatedReceiver);
            applyKick(pressure,!provisional);
            return;
        }
        receiver=std::find_if(robots.mates.begin(),robots.mates.end(),[&](const Mate& m) {
            return m.id==incumbent.receiver && m.available;
        });
    } else {
        playBall_.duelPass={};
        playBall_.duelPose={};
    }
    const auto delivery=receiver==robots.mates.end()?PassDelivery{}:outlet(*receiver);
    if (!delivery.valid() || unsafePass(delivery.target,false))
        receiver=robots.mates.end();
    const auto diagnose=[&](int id) {
        const auto* pick=id>0 && options[id] && !options[id]->valid()?&*options[id]:nullptr;
        if (!pick) for (const auto& option:options) {
            if (option && !option->valid()) {pick=&*option; break;}
        }
        if (pick) RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),800,
            "team_pass delivery_rejected preferred=%d duel=%d reason=%s range=%.2f mate_eta=%.2f ball_eta=%.2f exit_margin=%.2f",
            id,duelActive_,passRejectName(pick->reject),pick->range,pick->mateTime,
            std::isfinite(pick->ballTime)?pick->ballTime:0.,pick->exitMargin);
    };
    const int finalReceiver=receiver==robots.mates.end()?0:receiver->id;
    if (openPass_.receiver && openPass_.receiver!=finalReceiver) {
        std::ostringstream candidates;
        for (const auto& candidate:choice.candidates)
            candidates << " " << candidate.id << ":" << candidate.state << "/rating=" << candidate.pass.rating
                << "/score=" << candidate.value << "/penalty=" << candidate.penalty << "/range=" << candidate.range
                << "/retained=" << candidate.pass.retained;
        RCLCPP_INFO(get_logger(),
            "team_pass_decision old=%d new=%d token=%u published=%d armed=%d ball=(%.2f,%.2f) speed=%.2f shot=%.3f alternative=%.3f opponents=%zu bodies=%zu risks=%zu candidates=%s",
            openPass_.receiver,finalReceiver,unsigned(openPass_.token),announced,openPass_.armed,
            base.x,base.y,d.ballEstSpeed,choice.shot,choice.alternative,robots.opponents.size(),
            robots.visibleBlockers.size(),robots.passRisks.size(),candidates.str().c_str());
    }
    if (receiver==robots.mates.end()) {
        diagnose(openPass_.receiver);
        const auto checked=passReceiver!=robots.mates.end()?currentDelivery(*passReceiver):PassDelivery{};
        endOpenPass(frame, executionClock, passReceiver!=robots.mates.end() && !checked.valid()?"pass_delivery_unavailable":"play_ball_choice",
            passReceiver!=robots.mates.end() && !checked.valid()?&checked:nullptr);
        if (defensive) {
            if (std::string_view(clearance.action)=="advance")
                clearance=saferClear(robots.visibleBlockers);
            applyKick(clearance);
        }
        else if (choice.action==Choice::clear)
            applyKick(clearance);
        else if (choice.action==Choice::shoot && goalValid)
            applyKick(goal);
        else
            applyKick({dribble,.75,0.,false,"advance"});
        return;
    }

    if (step.stabilizingShot) {
        RCLCPP_INFO(get_logger(), "team_kick shot_release reason=pass range=%.2f", d.ball.range);
        step.close();
    }
    const double previousHeading=d.publishedKickDirection;
    // Recheck the previous ray against every current visual blocker through
    // the goal, not just the first few centimetres off the foot. A truly
    // blocked shot can be replaced immediately by a usable outlet.
    if (canKeepShot() &&
        ContactStep::keepShotBeforePass(d.ball.range,bearing(base,delivery.target)-previousHeading,true,clearShotRay(previousHeading)) &&
        step.finishAdoptedShot(executionClock,execution.request_ns,base,previousHeading)) {
        RCLCPP_INFO(get_logger(),"team_kick finish_shot_before_pass receiver=%d range=%.2f",receiver->id,d.ball.range);
        return;
    }
    commitOpenPass(frame, passFrame, base, receiver->id, delivery, choice);
}

void Brain::commitOpenPass(const TacticsFrame& frame, const PassObservation& pass, team_play::Point base,
                           int receiver, const bhuman_play_ball::PassDelivery& delivery,
                           const bhuman_play_ball::Choice& choice)
{
    using namespace bhuman_play_ball;
    const auto aim=delivery.target;
    const auto length=delivery.length;
    const bool routeChanged=openPass_.armed &&
        (std::abs(team_play::angle(bearing(openPass_.origin,openPass_.target)-bearing(base,aim)))>17.*degree ||
         std::abs(openPass_.length-length)>4. || openPass_.quick!=duelActive_);
    if (openPass_.receiver!=receiver || routeChanged) {
        endOpenPass(frame, pass.executionClock, openPass_.receiver!=receiver?"receiver_changed":"route_changed");
        openPass_.receiver=receiver;
        openPass_.token=static_cast<uint8_t>(1+(frame.self-1)*23+(teamPassSequence_++%23));
        openPass_.started=frame.now;
        openPass_.requestedAfter=get_clock()->now().nanoseconds();
        openPass_.initialVelocity=pass.velocity;
        if (pass.fresh) {
            openPass_.adoption.remember(pass.sample.stamp,pass.sample.velocity);
            openPass_.lastSampleAt=pass.sample.stamp;
            openPass_.lastSampleVelocity=pass.sample.velocity;
            openPass_.lastSampleRange=data->ball.range;
        }
        openPass_.origin=base;
        openPass_.target=aim;
        RCLCPP_INFO(get_logger(),"team_pass commit receiver=%d token=%u target=(%.2f,%.2f) rating=%.3f alternative=%.3f shot=%.3f length=%.2f target_mps=%.2f race=%.2f range=%.2f mate_eta=%.2f ball_eta=%.2f exit_margin=%.2f",
            receiver,unsigned(openPass_.token),aim.x,aim.y,choice.value,choice.alternative,choice.shot,
            length,delivery.speed,delivery.race,delivery.range,delivery.mateTime,delivery.ballTime,delivery.exitMargin);
    }
    // Track small corrections under the same announced receiver. A material
    // change after model adoption uses a new token and must arm again.
    openPass_.length=length;
    openPass_.quick=duelActive_;
    openPass_.origin=base;
    openPass_.target=aim;
    requestOpenPass(frame, pass.executionClock);
}

void Brain::resetContactStep(const char* reason) {
    if (finalKickStep_.stabilizingShot)
        RCLCPP_INFO(get_logger(), "team_kick shot_release reason=%s range=%.2f", reason, data->ball.range);
    finalKickStep_ = {};
}
