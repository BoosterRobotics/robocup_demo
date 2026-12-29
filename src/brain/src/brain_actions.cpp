// Motion state from the backend and commands sent through the adapters.

#include "brain.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include "utils/kick_geometry.h"
#include "utils/math.h"
#include "utils/misc.h"
#include "utils/print.h"
#include <robocup_common/time.hpp>

using namespace std;

void Brain::syncMotionState()
{
    if (client->usesBHuman()) {
        const int controlState = client->motionControlState();
        const auto recovery = client->motionRecovery();
        const bool externalLocalizing = controlState == 2 && recovery.fresh && recovery.external_localizing;
        bool externalRequest = false;
        if (client->consumeLocalizationRequest(&externalRequest)) {
            entryPoseConfirmation_.start(get_clock()->now().seconds());
            tree->setEntry<bool>("odom_calibrated", false);
            if (externalRequest) {
                bhumanLocalizationAfterNs_ = get_clock()->now().nanoseconds();
                // This is an explicit relocalization; do not wait for the routine cooldown.
                data->lastSuccessfulLocalizeTime = get_clock()->now() - rclcpp::Duration::from_seconds(1.);
            }
            resetBallTracking("localization_requested");
        }
        const bool inMatch =
            tree->getEntry<string>("gc_game_state") != "END" &&
            tree->getEntry<string>("gc_game_sub_state_type") != "TIMEOUT";
        const bool stopped = tree->getEntry<bool>("gc_play_stopped");
        const bool gameAllowsMotion = inMatch && !stopped;
        client->setReentryContext(data->timeLastGamecontrolMsg.nanoseconds(),
            tree->getEntry<bool>("gc_is_under_penalty"), gameAllowsMotion, tree->getEntry<bool>("odom_calibrated"), inMatch && stopped);
        tree->setEntry<int>("control_state", controlState);
        tree->setEntry<bool>("go_manual", false);
        tree->setEntry<bool>("external_walk_localizing", externalLocalizing);
        const auto previousState = data->recoveryState;
        client->setRecoveryAllowed(controlState == 3 && gameAllowsMotion &&
            !tree->getEntry<bool>("gc_is_under_penalty") &&
            get_parameter("recovery.retry_max_count").get_value<int>() > 0);
        if (recovery.fresh && recovery.needed) {
            data->recoveryState = (recovery.phase == "bhuman_getup" || recovery.phase == "settling")
                ? RobotRecoveryState::IS_GETTING_UP : RobotRecoveryState::HAS_FALLEN;
            data->shouldExitRLVisionKick = true;
        } else if (client->motionFault() == "fall_detected") {
            data->recoveryState = RobotRecoveryState::HAS_FALLEN;
            data->shouldExitRLVisionKick = true;
        } else if ((recovery.ready || externalLocalizing) && hasBHumanRecoveryOdometry(recovery)) {
            data->recoveryState = RobotRecoveryState::IS_READY;
            if (recovery.completed_stamp_ns > bhumanLocalizationAfterNs_)
                bhumanLocalizationAfterNs_ = recovery.completed_stamp_ns;
            if (isTrueFallRecoveryState(previousState)) data->shouldExitRLVisionKick = false;
        }
        data->isRecoveryAvailable = recovery.fresh && recovery.enabled && recovery.phase == "fallen";
        data->recoveryPerformed = recovery.fresh && recovery.running;
        data->recoveryPerformedRetryCount = recovery.needed ? recovery.attempts : 0;
        const bool recovering = isTrueFallRecoveryState(data->recoveryState);
        if (recovering && !isTrueFallRecoveryState(previousState)) resetBallTracking("fall_recovery");
        if (!recovering && fallLocalizationHoldActive_)
            projectOdometryToField(); // apply upright odometry using the original field frame
        updateFallLocalizationHoldState(recovering);
    }
}

void Brain::pubKickMsg() {
    // Guard the output independently of the selected tree and any old kick target.
    if (!pubKickBall || data->passDeparted || data->receiveActive || data->restartReceiving ||
        opponentRestart_.waiting() || isDefensing()) return;
    if (client->usesBHuman()) {
        if (!client->kickSpeedSupported() || !bhumanBallUsable()) return;
        brain::msg::Kick kick;
        kick.header.stamp = get_clock()->now();
        kick.x = ballEstimate_.position.x();
        kick.y = ballEstimate_.position.y();
        const auto field = data->robot2field({kick.x, kick.y, 0.});
        const auto& f=config->fieldDimensions;
        const double goalX = f.length*.5;
        const bool goalie = tree->getEntry<string>("player_role") == "goal_keeper";
        const bool restart = data->restartPlan && restart_.own &&
            restart_.owner==config->playerId && restart_.takerAuthorized && restart_.readySince>0. &&
            data->tmImAlive && data->recoveryState==RobotRecoveryState::IS_READY;
        if (data->restartPlan && !restart) return;
        const bool penalty = tree->getEntry<bool>("penalty_kick_active") &&
            !tree->getEntry<bool>("penalty_kick_defending");
        const bool kickoff = data->isKickingOff && !restart && !penalty;
        const bool sidePass = kickoff && openingKickoff_.playing() && openingPass_.receiver>0 &&
            data->penalty[openingPass_.receiver-1]==PENALTY_NONE;
        if (sidePass && !data->openingPassReady) return;
        if (kickoff && data->openingPassHolding) return;
        if (!restart && !penalty && !kickoff && !data->passReady &&
            data->shotTargetValid && std::string_view(data->plannedKickAction)=="duel_block") {
            dribbleClose_=false;
            return;
        }
        // During a team-play handoff the previous skill is stopping.
        // Do not replace its final input with a default centre shot.
        if (tree->getEntry<bool>("team_play_enabled") && !restart && !penalty && !kickoff &&
            !data->isOpponentKickingOff && !data->isFreekickKickingOff &&
            (!data->tmImLead || data->receiveActive || data->yieldingPassLane ||
             (!data->passReady && !data->shotTargetValid))) {
            dribbleClose_=false;
            return;
        }
        Pose2D target{goalX,0.,0.};
        bool strong=false, justHit=false;
        const char* action="shoot";
        double length=-1.;
        if (restart) {
            target={restart_.target.x,restart_.target.y,0.};
            action=restart_.direct?"restart_shot":restart_.receiver?"restart_pass":
                restart_.dribble?"advance":"restart_clear";
            strong=restart_.strong;
            length=restart_.passLength;
        } else if (penalty) {
            const double halfGoal=f.goalWidth*.5;
            target.y=std::clamp(data->ball.posToField.y+(goalX-data->ball.posToField.x)*
                std::tan(data->kickDir),-.8*halfGoal,.8*halfGoal);
            strong=true;
            action="penalty";
        } else if (kickoff) {
            if (data->openingPassReady) {
                target={openingPass_.target.x,openingPass_.target.y,0.};
                length=openingPass_.length;
                justHit=true;
                action="opening_pass";
            } else {
                if (data->kickoffBallTargetValid) target={data->kickoffBallTarget.x,data->kickoffBallTarget.y,0.};
                else target={field.x+2.4,field.y*.72,0.};
                action="kickoff";
            }
        } else if (data->restartKind==set_play::Kind::goalKick &&
                   !get_parameter("strategy.team_play.allow_goal_kick_shot").as_bool()) {
            target={field.x+3.,std::copysign(.36*f.width,field.y),0.};
            action="clear";
        } else if (data->passReady) {
            target={data->passTarget.x,data->passTarget.y,0.};
            length=data->plannedPassLength;
            justHit=data->plannedPassJustHit;
            action=justHit?"duel_pass":"pass";
        } else if (data->shotTargetValid) {
            target={data->shotTarget.x,data->shotTarget.y,0.};
            length=data->plannedKickLength;
            strong=data->plannedKickStrong;
            action=data->plannedKickAction;
            justHit=data->plannedKickJustHit;
        } else if (goalie || data->isFreekickKickingOff) {
            const double aim=goalie?kick_geometry::directionToOpponentGoal(field.x,field.y,goalX):data->kickDir;
            target={field.x+4.*std::cos(aim),field.y+4.*std::sin(aim),0.};
            action="clear";
        }
        // KickAtGoal never requests a range derived from the distance to
        // the goal. Both normal and strong shots use the native maximum;
        // only the strong-network feature differs.
        if (std::string_view(action)=="shoot") length=kick_distance::maximum;
        const bool dribbling=std::string_view(action)=="advance" || std::string_view(action)=="duel_dribble";
        if (dribbling) {
            const double range=std::hypot(kick.x,kick.y);
            dribbleClose_=range<(dribbleClose_?2.:1.5);
            length=kick_distance::nativeDribbleLength(field.x,goalX,f.penaltyAreaLength,f.goalAreaLength,dribbleClose_);
            if (!dribbleClose_)
                target={field.x+1.,field.y,0.}; // DribbleToGoal::away requests global zero heading
        } else dribbleClose_=false;
        const auto passToken = kickoff && data->openingPassReady ? openingKickoff_.token() :
            restart && restart_.receiver ? restart_.token :
            (action == std::string_view{"pass"} || action == std::string_view{"duel_pass"}) && data->passReady ?
                openPass_.token : 0;
        const double dir=restart ? restart_.kickHeading : sidePass ?
            std::atan2(target.y-openingPass_.departure.strikeFrom.y,target.x-openingPass_.departure.strikeFrom.x) :
            data->passReady && openPass_.armed ?
            std::atan2(target.y-openPass_.origin.y,target.x-openPass_.origin.x) :
            !restart && !penalty && !kickoff && !data->passReady && data->shotTargetValid &&
                finalKickStep_.active() ? finalKickStep_.direction :
            std::atan2(target.y-field.y,target.x-field.x);
        data->publishedKickDirection=dir;
        kick.dir=toPInPI(dir-data->robotPoseToField.theta);
        if (length<0.) length=std::hypot(target.x-field.x,target.y-field.y);
        kick.power=kick_distance::nativeSpeedForLength(length,strong);
        const auto goal = data->field2robot(target);
        kick.goal_x = goal.x; kick.goal_y = goal.y;
        kick.robot_theta_to_field = data->robotPoseToField.theta;
        const int64_t stamp = rclcpp::Time(kick.header.stamp).nanoseconds();
        // The ball network cannot follow a detour. Send its path side
        // alongside this estimate so motion can choose walking instead.
        const bool openWalkKick = !restart && !penalty && !kickoff && !data->isOpponentKickingOff &&
            tree->getEntry<bool>("team_play_enabled") && data->tmImLead;
        const bool avoidKickObstacles=(data->tmImInVisualKick || openWalkKick) &&
            get_parameter("obstacle_avoidance.vision_enable").as_bool();
        const double executionClock=useSimBallModel_ && simTeamTime_>=0. ? simTeamTime_ : stamp*1e-9;
        const bool finishingStep=data->passReady ?
            openPass_.armed && openPass_.executionUntil>executionClock :
            finalKickStep_.finishing(executionClock);
        const int avoidanceSide = !avoidKickObstacles ? 0 : openWalkKick ?
            visual_avoidance::walkingKickApproachSide(visualObstacleView(),{kick.x,kick.y},kick.dir,goalie,finishingStep) :
            visual_avoidance::ballApproachSide(visualObstacleView(),{kick.x,kick.y});
        if (data->tmImInVisualKick) {
            const double now=kick.header.stamp.sec+kick.header.stamp.nanosec*1e-9;
            if (oldKickAction_!=action || oldKickFlags_!=(int(strong)|2*int(justHit)) ||
                std::abs(toPInPI(dir-oldKickHeading_))>.04 || std::abs(kick.power-oldKickSpeed_)>.12 ||
                now-kickLogAt_>=.5) {
                RCLCPP_INFO(get_logger(),
                    "team_kick action=%s length=%.2f target_mps=%.2f target=(%.2f,%.2f) strong=%d just_hit=%d direction_field=%.3f direction_robot=%.3f ball=(%.2f,%.2f) "
                    "range=%.2f seen_ms=%.0f avoidance=%d finishing=%d token=%d request_ns=%lld",
                    action,length,kick.power,target.x,target.y,strong,justHit,dir,kick.dir,field.x,field.y,
                    std::hypot(kick.x,kick.y),(stamp*1e-9-ballEstimate_.lastSeen)*1000.,avoidanceSide,
                    finishingStep,int(passToken),static_cast<long long>(stamp));
                oldKickAction_=action;
                oldKickFlags_=int(strong)|2*int(justHit);
                oldKickHeading_=dir; oldKickSpeed_=kick.power; kickLogAt_=now;
            }
        }
        const double interceptSeconds = openWalkKick && data->interceptRollingBall && strategyBallAge()<=.22 &&
            ballEstimate_.velocity.norm()>=.30 ? data->rollingInterceptTime : 0.;
        client->publishBallObservation(stamp, (stamp*1e-9-ballEstimate_.lastSeen)*1000.,
            ballEstimate_.velocity.x(), ballEstimate_.velocity.y(),
            robocup_common::time::secondsToNanoseconds(ballEstimate_.time),
            robocup_common::time::secondsToNanoseconds(ballEstimate_.lastSeen +
                ballTrackingParameters_.maxObservationAge),
            ballReferenceOdom_.x, ballReferenceOdom_.y, ballReferenceOdom_.theta, odomRuntimeId_, strong, justHit,
            avoidanceSide, passToken, kick.x, kick.y, kick.dir, kick.power, kick.goal_x, kick.goal_y, interceptSeconds,
            restart || penalty || kickoff || data->isOpponentKickingOff ||
            tree->getEntry<string>("gc_game_sub_state_type")=="FREE_KICK");
        if (config->shotStability.enabled) {
            const bool planned = openWalkKick && data->shotTargetValid && !data->passReady;
            finalKickStep_.rememberShot(stamp, {field.x, field.y},
                                        {{target.x, target.y}, length, 0., strong, planned ? action : "none",
                                         justHit}, dir);
        }
        // The motion request above is self-contained. Retain this topic for
        // logging and compatibility with a previous runner.
        pubKickBall->publish(kick);
        kickMsgPublishedCount_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const bool goalieVisualKick =
        tree->getEntry<string>("player_role") == "goal_keeper" &&
        (data->goalieVisualKickSubState == "block_kick" ||
         data->goalieVisualKickSubState == "intercept_kick");
    const bool goalieInterceptTarget =
        goalieVisualKick &&
        data->goalieVisualKickSubState == "intercept_kick" &&
        data->goalieVisualKickTargetValid &&
        std::isfinite(data->goalieVisualKickTargetField.x) &&
        std::isfinite(data->goalieVisualKickTargetField.y);

    const double realBallAgeMs = data->ball.timePoint.nanoseconds() > 0
        ? msecsSince(data->ball.timePoint)
        : std::numeric_limits<double>::infinity();
    double realBallMaxAgeMs = 650.0;
    double predictedRejectRange = 0.45;
    bool allowPredicted = true;
    bool allowMemory = true;
    get_parameter("strategy.auto_visual_kick.kick_msg_real_ball_max_age_ms", realBallMaxAgeMs);
    get_parameter("strategy.auto_visual_kick.no_detection_kick_msg_reject_range", predictedRejectRange);
    get_parameter("strategy.auto_visual_kick.allow_predicted_kick_msg", allowPredicted);
    get_parameter("strategy.auto_visual_kick.allow_memory_kick_msg", allowMemory);
    realBallMaxAgeMs = std::clamp(realBallMaxAgeMs, 50.0, 1000.0);
    predictedRejectRange = std::clamp(predictedRejectRange, 0.3, 3.0);

    const bool realBallFresh = data->ballDetected && ballEstimate_.valid &&
        realBallAgeMs >= 0.0 && realBallAgeMs <= realBallMaxAgeMs;
    const double predictedRange = std::hypot(
        data->ball.reliablePredictPosToRobot.x,
        data->ball.reliablePredictPosToRobot.y);
    const bool predictedBallUsable = allowPredicted && data->reliableBallPredict &&
        std::isfinite(predictedRange) &&
        (!data->tmImInVisualKick || predictedRange > predictedRejectRange);
    const bool memoryBallUsable = allowMemory && ballEstimate_.valid &&
        tree->getEntry<bool>("ball_location_known") &&
        realBallAgeMs >= 0.0 && realBallAgeMs <= 1000.0 &&
        std::isfinite(data->ball.posToRobot.x) &&
        std::isfinite(data->ball.posToRobot.y) &&
        (!data->tmImInVisualKick || data->ball.range > predictedRejectRange);

    Point ballField;
    Pose2D ballRobot;
    // Legacy factory backend supports a virtual interception waypoint.
    if (goalieInterceptTarget) {
        ballField = data->goalieVisualKickTargetField;
        ballRobot = data->field2robot({ballField.x, ballField.y, 0.0});
    } else if (realBallFresh) {
        ballField = data->ball.posToField;
        ballRobot = {data->ball.posToRobot.x, data->ball.posToRobot.y, 0.0};
    } else if (predictedBallUsable) {
        ballField = data->ball.reliablePredictPosToField;
        ballRobot = {data->ball.reliablePredictPosToRobot.x,
                     data->ball.reliablePredictPosToRobot.y, 0.0};
    } else if (memoryBallUsable) {
        ballField = data->ball.posToField;
        ballRobot = {data->ball.posToRobot.x, data->ball.posToRobot.y, 0.0};
    } else {
        return;
    }

    brain::msg::Kick kickMsg;
    kickMsg.header.stamp = get_clock()->now();
    kickMsg.x = ballRobot.x;
    kickMsg.y = ballRobot.y;

    double goal_x = config->fieldDimensions.length / 2;
    double goal_y = 0.0;
    const double clearanceDir = kick_geometry::directionToOpponentGoal(
        ballField.x, ballField.y, goal_x);
    kickMsg.dir = toPInPI((goalieVisualKick ? clearanceDir : data->kickDir)
                         - data->robotPoseToField.theta);
    Pose2D goalPose;
    goalPose.x = goal_x;
    goalPose.y = goal_y;
    double ball_x = ballField.x;
    double ball_y = ballField.y;
    double dist = std::sqrt((goal_x - ball_x) * (goal_x - ball_x) + (goal_y - ball_y) * (goal_y - ball_y));
    dist = std::abs(dist);
    double power = 0.0;

    if (goalieVisualKick) {
        power = get_parameter("RLVisionKick.goalie_clearance_power").as_double();
    } else if (dist > 6.0) {
        power = 3.0;
    } else {
        power = 6.0;
    }
    kickMsg.power = power;

    auto goalPose_r = data->field2robot(goalPose);
    kickMsg.goal_x = goalPose_r.x;
    kickMsg.goal_y = goalPose_r.y;

    kickMsg.robot_theta_to_field = data->robotPoseToField.theta;

    pubKickBall->publish(kickMsg);
    kickMsgPublishedCount_.fetch_add(1, std::memory_order_relaxed);

}

bool Brain::isTrueFallRecoveryState(RobotRecoveryState state) const
{
    return state == RobotRecoveryState::IS_FALLING ||
           state == RobotRecoveryState::HAS_FALLEN ||
           state == RobotRecoveryState::IS_GETTING_UP;
}

bool Brain::isFallLocalizationHoldActive() const
{
    return fallLocalizationHoldActive_;
}

bool Brain::hasBHumanRecoveryOdometry(const RobotClient::RecoveryStatus &recovery)
{
    if (recovery.completed_stamp_ns <= 0) return true; // initial takeover or an older runner
    const auto &stamp = data->timeLastOdom;
    if (odomRuntimeId_ != recovery.runtime_id || stamp.nanoseconds() < recovery.completed_stamp_ns) return false;
    const double age = (get_clock()->now() - stamp).seconds();
    return age >= 0. && age <= .5;
}

bool Brain::canResumeBHumanStrategy(const RobotClient::RecoveryStatus &recovery)
{
    return recovery.ready && !fallLocalizationHoldActive_ && hasBHumanRecoveryOdometry(recovery);
}

void Brain::joystickCallback(const booster_interface::msg::RemoteControllerState &joy)
{
    std::lock_guard<std::recursive_mutex> stateLock(brainStateMutex_);

    auto log_ = [=](string msg) {
        log->setTimeNow();
        log->log("debug/joystick", rerun::TextLog(msg));
    };
    // prtDebug("joy!!", RED_CODE);
    string soundPack = config->soundPack;

    // BHuman receives controller events directly, even when brain is stopped.
    // Its status is the authority for manual/localization/strategy ownership.
    if (client->usesBHuman()) return;

    // Handle gamepad input without blocking other buttons.
    if (
        fabs(joy.lx) > 0.1
        || fabs(joy.ly) > 0.1
        || fabs(joy.rx) > 0.1
        || fabs(joy.ry) > 0.1
    ) {
        tree->setEntry<bool>("go_manual", true);
        // prtWarn("GO Manual");
    } else {
        tree->setEntry<bool>("go_manual", false);
        // prtWarn("Axe manual take over end");
    }

    // Check LT combinations first, followed by RT combinations, then individual buttons.
    if (joy.lt && !joy.rt) { // LT combinations
        // Adjust parameters during testing.
        if (joy.hat_u || joy.hat_d)
        {
            config->vxFactor += 0.01 * (joy.hat_u ? 1.0 : -1.0);
            speak(format("vx factor: %.2f", config->vxFactor));
            prtDebug(
                format("vxFactor = %.2f  yawOffset = %.2f", config->vxFactor, config->yawOffset),
                RED_CODE
            );
        }

        if (joy.hat_l || joy.hat_r)
        {
            config->yawOffset += 0.01 * (joy.hat_r ? 1.0 : -1.0);
            speak(format("yaw offset: %.2f", config->yawOffset));
            prtDebug(
                format("vxFactor = %.2f  yawOffset = %.2f", config->vxFactor, config->yawOffset),
                RED_CODE
            );
        }

        // Switch control state.
        if (joy.x)
        {
            tree->setEntry<int>("control_state", 1);
            client->setVelocity(0., 0., 0.);
            client->moveHead(0., 0.);
            prtDebug("State => 1: CANCEL");
            // playSound("sad");
        }
        if (joy.a)
        {
            entryPoseConfirmation_.start(get_clock()->now().seconds());
            tree->setEntry<int>("control_state", 2);
            tree->setEntry<bool>("odom_calibrated", false);
            prtDebug("State => 2: RECALIBRATE");
            // playSound("search");
        }
        if (joy.b)
        {
            tree->setEntry<int>("control_state", 3);
            prtDebug("State => 3: ACTION");
            // playSound("exited");
        }
        else if (joy.y)
        {
            string curRole = tree->getEntry<string>("player_role");
            curRole == "striker" ? tree->setEntry<string>("player_role", "goal_keeper") : tree->setEntry<string>("player_role", "striker");
            prtDebug("SWITCH ROLE");
            log_("SWITCH ROLE");
            // playSound("talk");
        }
    }

    if (joy.rt) { // RT combinations
        // Nothing for now
    }

    // Individual buttons
    if (!joy.lt && !joy.rt) {
        if (joy.lb) {
            tree->setEntry<bool>("assist_chase", true);
            prtDebug("Assit Chase");
            playSound(soundPack + "-chase", 5000);
        } else {
            tree->setEntry<bool>("assist_chase", false);
            // prtWarn("Exit Assit Chase");
        }
        if (joy.rb) {
            tree->setEntry<bool>("assist_kick", true);
            prtDebug("Assit Kick");
            playSound(soundPack + "-kick", 5000);
        } else {
            tree->setEntry<bool>("assist_kick", false);
            // prtWarn("Exit Assit Kick");
        }

        if (joy.hat_u) {
            playSound(soundPack + "-celebrate", 2000, true);
        } else if (joy.hat_d) {
            playSound(soundPack + "-regret", 2000, true);
        } else if (joy.hat_r) {
            playSound(soundPack + "-ready", 2000, true);
        } else if (joy.hat_l) {
            playSound(soundPack + "-taunt", 2000, true);
        }
    }
}

void Brain::recoveryStateCallback(const booster_interface::msg::RawBytesMsg &msg)
{
    std::lock_guard<std::recursive_mutex> stateLock(brainStateMutex_);
    if (client->usesBHuman()) return; // its status is the recovery source in kCustom

    // uint8_t state; // IS_READY = 0, IS_FALLING = 1, HAS_FALLEN = 2, IS_GETTING_UP = 3,
    // uint8_t is_recovery_available; // 1 for available, 0 for not available
    // Decode the nested status message as a RobotRecoveryState.
    try
    {
        const std::vector<unsigned char>& buffer = msg.msg;
        if (buffer.size() < sizeof(RobotRecoveryStateData)) {
            RCLCPP_WARN(
                get_logger(),
                "Invalid recovery state message size: %zu < %zu",
                buffer.size(), sizeof(RobotRecoveryStateData));
            return;
        }
        RobotRecoveryStateData recoveryState;
        memcpy(&recoveryState, buffer.data(), sizeof(RobotRecoveryStateData));

        vector<RobotRecoveryState> recoveryStateMap = {
            RobotRecoveryState::IS_READY,
            RobotRecoveryState::IS_FALLING,
            RobotRecoveryState::HAS_FALLEN,
            RobotRecoveryState::IS_GETTING_UP
        };
        if (recoveryState.state >= recoveryStateMap.size()) {
            RCLCPP_WARN(get_logger(), "Invalid recovery state value: %u", static_cast<unsigned int>(recoveryState.state));
            return;
        }
        const auto previousState = this->data->recoveryState;
        this->data->recoveryState = recoveryStateMap[static_cast<int>(recoveryState.state)];
        this->data->isRecoveryAvailable = static_cast<bool>(recoveryState.is_recovery_available);
        this->data->currentRobotModeIndex = static_cast<int>(recoveryState.current_planner_index);

        const bool wasRecovering = isTrueFallRecoveryState(previousState);
        const bool isRecovering = isTrueFallRecoveryState(this->data->recoveryState);
        if (wasRecovering && !isRecovering && fallLocalizationHoldActive_)
            reanchorFrozenPoseToCurrentOdom(fallLocalizationHoldPose_);
        updateFallLocalizationHoldState(isRecovering);
        if (isRecovering && !wasRecovering) {
            RCLCPP_WARN(get_logger(), "Recovery state entered: %u", static_cast<unsigned int>(recoveryState.state));
        }

        // cout << "recoveryState: " << static_cast<int>(recoveryState.state) << endl;
        // cout << "recovery is available: " << static_cast<int>(recoveryState.is_recovery_available) << endl;
        // cout << "current planner idx: " << static_cast<int>(recoveryState.current_planner_index) << endl;
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << '\n';
    }
}

/**
 * Publish vision calibration parameters.
 */
void Brain::pubCalParamMsg(double pitch, double yaw, double z)
{
    if (pubCalParam) {
        vision_interface::msg::CalParam msg;
        msg.pitch_compensation = pitch;
        msg.yaw_compensation = yaw;
        msg.z_compensation = z;

        pubCalParam->publish(msg);
    }
}
