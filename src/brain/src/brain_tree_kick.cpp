// Kick execution, visual-kick sessions, and ball availability gates.

#include "brain.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include "brain_tree_detail.h"
#include "utils/math.h"
#include "utils/misc.h"
#include "utils/print.h"

using namespace std;
using namespace BT;

namespace
{
constexpr double kVisionKickBadPoseBackX = -0.10;
constexpr double kVisionKickBadPoseYawLimit = 1.75;
constexpr int kVisionKickBadPoseMaxTicks = 3;
double visualKickRealBallHoldMs(Brain *brain)
{
    double value = 1000.0;
    brain->get_parameter("strategy.auto_visual_kick.real_ball_hold_ms", value);
    return std::clamp(value, 150.0, 3000.0);
}

double visualKickCurrentBallMaxAgeMs(Brain *brain)
{
    double value = 650.0;
    brain->get_parameter("strategy.auto_visual_kick.current_real_ball_max_age_ms", value);
    return std::clamp(value, 50.0, 1000.0);
}

double visualKickNearMemoryRejectRange(Brain *brain)
{
    double value = 0.45;
    brain->get_parameter("strategy.auto_visual_kick.near_ball_memory_reject_range", value);
    return std::clamp(value, 0.3, 3.0);
}

double visualKickStartupDecelerateMs(Brain *brain)
{
    double value = 80.0;
    brain->get_parameter("strategy.auto_visual_kick.startup_decelerate_ms", value);
    return std::clamp(value, 20.0, 500.0);
}

bool visualKickCurrentBallUsable(Brain *brain, double *ageMs = nullptr)
{
    const double age = brain->data->ball.timePoint.nanoseconds() > 0
        ? brain->msecsSince(brain->data->ball.timePoint)
        : std::numeric_limits<double>::infinity();
    if (ageMs) *ageMs = age;
    if (brain->client->usesBHuman()) return brain->bhumanBallUsable();
    return age >= 0.0 && age <= visualKickCurrentBallMaxAgeMs(brain) &&
        std::isfinite(brain->data->ball.posToRobot.x) &&
        std::isfinite(brain->data->ball.posToRobot.y) &&
        std::isfinite(brain->data->ball.range) && brain->data->ball.range > 0.05;
}

bool visualKickGoalieTargetUsable(Brain *brain, bool goalieKick)
{
    return goalieKick && brain->data->goalieVisualKickSubState == "intercept_kick" &&
        brain->data->goalieVisualKickTargetValid &&
        std::isfinite(brain->data->goalieVisualKickTargetField.x) &&
        std::isfinite(brain->data->goalieVisualKickTargetField.y);
}
} // namespace

namespace brain_tree_detail
{
// ActiveRole::PlayBall keeps the walking kick request throughout the
// approach. Only the motion layer switches the inference policy.
bool coordinatedWalkingKick(Brain* brain)
{
    return brain->tree->getEntry<bool>("team_play_enabled") && brain->client->usesBHuman() &&
        brain->get_parameter("strategy.enable_auto_visual_kick").as_bool() &&
        brain->tree->getEntry<string>("gc_game_state") == "PLAY" &&
        brain->tree->getEntry<string>("gc_game_sub_state_type") == "NONE" &&
        !brain->tree->getEntry<bool>("penalty_kick_active") && !brain->data->restartPlan;
}
bool walkingKickDuelBlock(Brain* brain)
{
    const auto& d=*brain->data;
    return d.shotTargetValid && !d.passReady && !d.isKickingOff &&
        std::string_view(d.plannedKickAction)=="duel_block";
}
bool walkingKickCanStart(Brain* brain)
{
    return brain->data->tmImLead && !brain->data->passDeparted && !brain->data->yieldingPassLane &&
        !brain->data->receiveActive && !brain->data->openingPassHolding &&
        !walkingKickDuelBlock(brain) &&
        (brain->data->passReady || brain->data->shotTargetValid || brain->data->isKickingOff) &&
        brain->data->recoveryState == RobotRecoveryState::IS_READY &&
        brain->client->motionReady() && brain->client->kickSpeedSupported() && brain->bhumanBallUsable();
}

bool visualKickNearUsableBall(Brain *brain, double maxRange)
{
    return visualKickCurrentBallUsable(brain) &&
        brain->data->ball.range <= maxRange;
}

bool visualKickBallUsable(Brain *brain, bool goalieKick)
{
    if (brain->client->usesBHuman()) return brain->bhumanBallUsable();
    if (brain->data->lose_ball) return false;
    if (visualKickCurrentBallUsable(brain)) return true;
    if (visualKickGoalieTargetUsable(brain, goalieKick)) return true;

    const double age = brain->data->ball.timePoint.nanoseconds() > 0
        ? brain->msecsSince(brain->data->ball.timePoint)
        : std::numeric_limits<double>::infinity();
    if (age < 0.0 || age > visualKickRealBallHoldMs(brain)) return false;

    const double predictedRange = std::hypot(
        brain->data->ball.reliablePredictPosToRobot.x,
        brain->data->ball.reliablePredictPosToRobot.y);
    const bool nearWithoutDetection = !brain->data->ballDetected &&
        ((std::isfinite(brain->data->ball.range) &&
          brain->data->ball.range <= visualKickNearMemoryRejectRange(brain)) ||
         (brain->data->reliableBallPredict && std::isfinite(predictedRange) &&
          predictedRange <= visualKickNearMemoryRejectRange(brain)));
    if (nearWithoutDetection) return false;

    bool allowPredicted = true;
    bool allowMemory = true;
    brain->get_parameter("strategy.auto_visual_kick.allow_predicted_kick_msg", allowPredicted);
    brain->get_parameter("strategy.auto_visual_kick.allow_memory_kick_msg", allowMemory);
    return (allowPredicted && brain->data->reliableBallPredict) ||
        (allowMemory && brain->tree->getEntry<bool>("ball_location_known"));
}
} // namespace brain_tree_detail

using brain_tree_detail::coordinatedWalkingKick;
using brain_tree_detail::visualKickBallUsable;
using brain_tree_detail::visualKickNearUsableBall;

tuple<double, double, double> Kick::_calcSpeed() {
    double vx, vy, msecKick;

    double vxLimit, vyLimit;
    getInput("vx_limit", vxLimit);
    getInput("vy_limit", vyLimit);
    int minMSecKick;
    getInput("min_msec_kick", minMSecKick);
    double vxFactor = brain->config->vxFactor;   // Correct for different forward and lateral speed scales.
    double yawOffset = brain->config->yawOffset; // Correct the heading bias.

    double adjustedYaw = brain->data->ball.yawToRobot + yawOffset;
    double tx = cos(adjustedYaw) * brain->data->ball.range; // Target in robot coordinates.
    double ty = sin(adjustedYaw) * brain->data->ball.range;

    if (fabs(ty) < 0.01 && fabs(adjustedYaw) < 0.01)
    { // Walk straight near the centerline to avoid dividing by a small lateral offset.
        vx = vxLimit;
        vy = 0.0;
    }
    else
    { // Fit the approach velocity to the forward and lateral speed limits.
        vy = ty > 0 ? vyLimit : -vyLimit;
        vx = vy / ty * tx * vxFactor;
        if (fabs(vx) > vxLimit)
        {
            vy *= vxLimit / vx;
            vx = vxLimit;
        }
    }

    // Allow enough time to reach the ball and complete the kick.
    double speed = norm(vx, vy);
    msecKick = speed > 1e-5 ? minMSecKick + static_cast<int>(brain->data->ball.range / speed * 1000) : minMSecKick;

    return make_tuple(vx, vy, msecKick);
}

NodeStatus Kick::onStart()
{
    _minRange = brain->data->ball.range;
    _speed = 0.1;
    bool avoidPushing;
    double kickAoSafeDist;
    brain->get_parameter("obstacle_avoidance.avoid_during_kick", avoidPushing);
    brain->get_parameter("obstacle_avoidance.kick_ao_safe_dist", kickAoSafeDist);
    string role = brain->tree->getEntry<string>("player_role");
    if (
        avoidPushing
        && (role != "goal_keeper")
        && brain->data->robotPoseToField.x < brain->config->fieldDimensions.length / 2 - brain->config->fieldDimensions.goalAreaLength
        && brain->distToObstacle(brain->data->ball.yawToRobot) < kickAoSafeDist
    ) {
        brain->client->setVelocity(-0.1, 0, 0);
        return NodeStatus::SUCCESS;
    }

    _startTime = brain->get_clock()->now();
    if (brain->config->enableStableKick && brain->threatLevel() < 0.5) _state = "stablize"; // Pause before kicking if the threat is low.
    else _state = "kick";

    if (_state == "kick") {
        double angle = brain->data->ball.yawToRobot;
        double speed = getInput<double>("speed_limit").value();
        bool softKickoff = true;
        double softKickoffSpeed = 0.3;
        brain->get_parameter("strategy.soft_kickoff", softKickoff);
        brain->get_parameter("strategy.soft_kickoff_speed", softKickoffSpeed);
        if (
            softKickoff
            && (brain->data->isFreekickKickingOff || brain->data->isKickingOff)
            ) speed = softKickoffSpeed;
        brain->client->crabWalk(angle, speed);
    } else if (_state == "stablize") {
        brain->client->setVelocity(-0.05, 0, 0, true, false, false);
    }
    return NodeStatus::RUNNING;
}

NodeStatus Kick::onRunning()
{
    auto log = [=](string msg) {
        brain->log->setTimeNow();
        brain->log->log("debug/Kick", rerun::TextLog(msg));
    };
    bool enableAbort;
    brain->get_parameter("strategy.abort_kick_when_ball_moved", enableAbort);
    auto ballRange = brain->data->ball.range;
    double MOVE_RANGE_THRESHOLD = 0.3;
    brain->get_parameter("strategy.abort_kick_ball_move_threshold", MOVE_RANGE_THRESHOLD);
    double KICK_RANGE = 1.0;
    brain->get_parameter("strategy.kick_range", KICK_RANGE);

    const double BALL_LOST_THRESHOLD = 1000;  // ms
    if (ballRange > KICK_RANGE){
        log("ball too far, abort kick");
        return NodeStatus::SUCCESS;
    }
    if (
        enableAbort
        && (
            (brain->data->ballDetected && ballRange - _minRange > MOVE_RANGE_THRESHOLD) // The ball moved away.
            || brain->msecsSince(brain->data->ball.timePoint) > BALL_LOST_THRESHOLD // The last sighting has expired.
        )
    ) {
        log("ball moved, abort kick");
        return NodeStatus::SUCCESS;
    }
    log(format("ballrange: %.1f, minRange: %.1f", ballRange, _minRange));
    if (ballRange < _minRange) _minRange = ballRange;

    bool avoidPushing;
    brain->get_parameter("obstacle_avoidance.avoid_during_kick", avoidPushing);
    double kickAoSafeDist;
    brain->get_parameter("obstacle_avoidance.kick_ao_safe_dist", kickAoSafeDist);
    if (
        avoidPushing
        && brain->data->robotPoseToField.x < brain->config->fieldDimensions.length / 2 - brain->config->fieldDimensions.goalAreaLength
        && brain->distToObstacle(brain->data->ball.yawToRobot) < kickAoSafeDist
    ) {
        brain->client->setVelocity(-0.1, 0, 0);
        return NodeStatus::SUCCESS;
    }

    if (_state == "stablize") {
        double msecs = getInput<double>("msecs_stablize").value();
        if (brain->msecsSince(_startTime) > msecs) {
            _state = "kick";
            _startTime = brain->get_clock()->now();
            double angle = brain->data->ball.yawToRobot;
            double speed = getInput<double>("speed_limit").value();
            bool softKickoff = true;
            double softKickoffSpeed = 0.3;
            brain->get_parameter("strategy.soft_kickoff", softKickoff);
            brain->get_parameter("strategy.soft_kickoff_speed", softKickoffSpeed);
            if (
                softKickoff
                && (brain->data->isFreekickKickingOff || brain->data->isKickingOff)
                ) speed = softKickoffSpeed;
                brain->client->crabWalk(angle, speed);
            }
        return NodeStatus::RUNNING;
    } else if (_state == "kick") {
        double msecs = getInput<double>("min_msec_kick").value();
        double speed = getInput<double>("speed_limit").value();
        msecs = msecs + brain->data->ball.range / speed * 1000;
        if (brain->msecsSince(_startTime) > msecs) { // The kick duration has elapsed.
            brain->client->setVelocity(0, 0, 0);
            return NodeStatus::SUCCESS;
        }
        // else
        if (brain->data->ballDetected) { // Correct the approach direction while the ball remains visible.
            double angle = brain->data->ball.yawToRobot;
            double speed = getInput<double>("speed_limit").value();
            _speed += 0.08;
            speed = min(speed, _speed);
            brain->client->crabWalk(angle, speed);
        }

        return NodeStatus::RUNNING;
    }

    // should not reach here
    prtErr("Kick: Reached impossible condition");
    return NodeStatus::SUCCESS;
}

void Kick::onHalted()
{
    _startTime -= rclcpp::Duration(100, 0);
}


rclcpp::Time RLVisionKick::_lastExitTime = rclcpp::Time(0, 0, RCL_ROS_TIME);

NodeStatus RLVisionKick::onStart()
{
    _strikerSession = brain->client->usesBHuman() && getInput<bool>("striker_session").value();
    _goalieSession = getInput<bool>("goalie_session").value();
    _coordinatedSession = brain->client->usesBHuman() &&
        brain->tree->getEntry<bool>("team_play_enabled");
    _continuousPlay = (_strikerSession || _goalieSession) && coordinatedWalkingKick(brain);
    _lostOwnershipSince = _missingBallSince = -1.;
    if (!brain->client->motionReady() || (brain->client->usesBHuman() && !brain->client->kickSpeedSupported())) {
        brain->data->tmImInVisualKick = false;
        return NodeStatus::FAILURE;
    }
    const string goalieMode = brain->tree->getEntry<string>("goalie_mode");
    const bool goalieKick = !brain->data->restartPlan && (_goalieSession || goalieMode == "block_kick" ||
        goalieMode == "intercept_kick" ||
        brain->tree->getEntry<bool>("goalie_block_kick_active"));
    _startTime = brain->get_clock()->now();
    _sessionStartTime = _startTime;
    _lastProgressTime = _startTime;
    _isDecelerating = false;
    _visionKickStarted = false;
    _visionKickRequested = false;
    _pendingRobocupWalk = false;
    _extraRoundsUsed = 0;
    _badPoseConsecutiveCount = 0;
    _ballRangeOverLimitConsecutiveCount = 0;
    _lostOwnershipConsecutiveCount = 0;
    _bestKickAlignment = std::numeric_limits<double>::infinity();
    _progressBaselineValid = brain->data->ballDetected &&
        std::isfinite(brain->data->ball.range) &&
        std::isfinite(brain->data->ball.posToField.x) &&
        std::isfinite(brain->data->ball.posToField.y);
    if (_progressBaselineValid) {
        _progressBallRange = brain->data->ball.range;
        _progressBallField = brain->data->ball.posToField;
        _progressKickDir = brain->data->kickDir;
    }

    if (!visualKickBallUsable(brain, goalieKick)) {
        brain->data->tmImInVisualKick = false;
        brain->tree->setEntry<bool>("goalie_block_kick_active", false);
        brain->data->goalieVisualKickSubState = "none";
        brain->data->goalieVisualKickTargetValid = false;
        recordExitTime();
        return NodeStatus::SUCCESS;
    }

    brain->data->tmImInVisualKick = true;
    if (_strikerSession) brain->data->strikerVisualKickSession = true;
    brain->tree->setEntry<bool>("goalie_block_kick_active",
        goalieKick);

    if (brain->client->usesBHuman()) {
        // GoToBallAndKick is continuously walking into the kick; avoid
        // inserting zero velocity and a second startup state on each bid.
        brain->pubKickMsg();
        brain->client->RLVisionKick(true,_continuousPlay || brain->data->restartKick);
        _visionKickRequested=true;
        _motionRequestTime=_startTime;
    } else {
        startDecelerate(visualKickStartupDecelerateMs(brain));
        stepDecelerate();
    }

    return NodeStatus::RUNNING;
}

NodeStatus RLVisionKick::onRunning()
{
    auto logExit = [=](const string &msg) {
        brain->log->setTimeNow();
        brain->log->log("debug/RLVisionKick", rerun::TextLog(msg));
        std::cout << "[RLVisionKick] " << msg << std::endl;
    };

    const bool goalieKick = brain->tree->getEntry<bool>("goalie_block_kick_active");
    auto clearState = [&]() {
        brain->data->tmImInVisualKick = false;
        if (_strikerSession) brain->data->strikerVisualKickSession = false;
        brain->tree->setEntry<bool>("goalie_block_kick_active", false);
        brain->data->goalieVisualKickSubState = "none";
        brain->data->goalieVisualKickTargetValid = false;
        brain->data->goalieVisualKickTargetField = {0.0, 0.0, 0.0};
    };
    auto beginExit = [&](const string &reason) -> NodeStatus {
        if (!_pendingRobocupWalk) {
            logExit("exit visual kick: " + reason);
            recordExitTime();
            // Cancel pursuit immediately and return velocity control to the strategy.
            _isDecelerating = false;
            brain->client->robocupWalk();
            _motionRequestTime = brain->get_clock()->now();
            _pendingRobocupWalk = true;
        }
        return NodeStatus::RUNNING;
    };

    if (brain->data->shouldExitRLVisionKick) {
        logExit("exit visual kick immediately: recovery requested");
        brain->data->shouldExitRLVisionKick = false;
        brain->client->setVelocity(0.0, 0.0, 0.0, false, false, false);
        if (_visionKickStarted || _visionKickRequested) brain->client->RLVisionKick(false);
        clearState();
        recordExitTime();
        _isDecelerating = false;
        _pendingRobocupWalk = false;
        return NodeStatus::SUCCESS;
    }

    if (_pendingRobocupWalk) {
        if (brain->client->visualKickAcknowledged(false)) {
            logExit("visual kick exit acknowledged: " + brain->client->motionStatus());
            _pendingRobocupWalk = false;
            clearState();
            recordExitTime();
            return NodeStatus::SUCCESS;
        }
        if (brain->client->motionConnected() &&
            (!brain->client->motionFault().empty() || brain->client->motionControlState() != 3)) {
            logExit("visual kick exit interrupted by backend fault or control handoff: " + brain->client->motionStatus());
            _pendingRobocupWalk = false;
            clearState();
            return NodeStatus::FAILURE;
        }
        // No exit deadline and no damping request here. Retry the same cancel
        // command if its ACK was lost; stopping remains the backend's concern.
        if (brain->msecsSince(_motionRequestTime) >= 500.0) {
            brain->client->retryVisualKickExit();
            _motionRequestTime = brain->get_clock()->now();
        }
        return NodeStatus::RUNNING;
    }

    if (_continuousPlay) {
        const auto& d=*brain->data;
        const double now=brain->get_clock()->now().seconds();
        const char* reason=nullptr;
        if (!coordinatedWalkingKick(brain) || brain->tree->getEntry<bool>("ball_out") ||
            brain->tree->getEntry<bool>("wait_for_opponent_kickoff") ||
            brain->tree->getEntry<bool>("gc_play_stopped") ||
            brain->tree->getEntry<bool>("gc_is_under_penalty"))
            reason="walking kick no longer allowed";
        else if (_goalieSession && d.keeperGoalThreat) reason="keeper blocks goal-bound ball";
        else if (d.passDeparted) reason="pass departed; releasing ball to receiver";
        else if (d.yieldingPassLane) reason="walking kick yields to teammate pass";
        else if (!d.tmImLead) reason="walking kick role changed";
        else if (brain_tree_detail::walkingKickDuelBlock(brain)) reason="walking kick changes to duel block";
        if (brain->bhumanBallUsable()) _missingBallSince=-1.;
        else if (_missingBallSince<0.) _missingBallSince=now;
        else if (!reason && now-_missingBallSince>.65) reason="walking kick ball lost";
        if (reason) {
            // The command publisher orders cancel before the next action.
            // Don't make the selected walking-kick role wait for status ACK.
            logExit(std::string("exit visual kick: ")+reason);
            brain->client->robocupWalk();
            clearState();
            recordExitTime();
            return NodeStatus::SUCCESS;
        }
    }
    if (brain->data->passDeparted)
        return beginExit("pass departed; releasing ball to receiver");
    if (!_continuousPlay && _goalieSession && _coordinatedSession && brain->data->ball.posToField.x >
        -brain->config->fieldDimensions.length*.5+brain->config->fieldDimensions.penaltyAreaLength+.40)
        return beginExit("ball left goalkeeper area");

    if (_visionKickRequested && !_visionKickStarted) {
        if (brain->client->visualKickAcknowledged(true)) {
            _visionKickStarted = true;
        } else if (!brain->client->motionReady() || brain->msecsSince(_motionRequestTime) > 1500.0) {
            return beginExit("motion backend start failed: " + brain->client->motionStatus());
        } else if (brain->client->usesBHuman()) brain->client->retryVisualKick(true);
        return NodeStatus::RUNNING;
    }

    if (brain->client->usesBHuman() && _visionKickStarted &&
        !brain->client->visualKickAcknowledged(true)) {
        return beginExit("motion backend ended visual kick: " + brain->client->motionStatus());
    }

    if (brain->client->usesBHuman() && brain->data->restartKick) {
        // The referee, restart taker and placed ball are checked by
        // updateSetPlay and the tree. Avoid applying the old direct-kick
        // alignment and open-play ownership rules to an elected taker.
        return NodeStatus::RUNNING;
    }
    if (_continuousPlay) return NodeStatus::RUNNING;

    if (_isDecelerating) {
        if (!visualKickBallUsable(brain, goalieKick)) {
            logExit("start cancelled: no usable ball source");
            clearState();
            recordExitTime();
            _isDecelerating = false;
            return NodeStatus::SUCCESS;
        }
        stepDecelerate();

        if (!_isDecelerating && !_visionKickStarted) {
            if (!visualKickBallUsable(brain, goalieKick)) {
                clearState();
                recordExitTime();
                return NodeStatus::SUCCESS;
            }
            if (brain->client->usesBHuman()) brain->pubKickMsg();
            brain->client->RLVisionKick(true);
            _visionKickRequested = true;
            _motionRequestTime = brain->get_clock()->now();
        }
        return NodeStatus::RUNNING;
    }

    // CamTrackBall/CamFindBall retain head control throughout this session.

    if (!visualKickBallUsable(brain, goalieKick)) {
        return beginExit("no usable/fresh ball source");
    }

    double elapsed = brain->msecsSince(_startTime);
    const double sessionElapsed = brain->msecsSince(_sessionStartTime);
    double minMsecKick = getInput<double>("min_msec_kick").value();
    double maxMsecKick = getInput<double>("max_msec_kick").value();
    double rangeThreshold = getInput<double>("range").value();

    double ballRange = brain->data->ball.range;
    double ballRobotX = brain->data->ball.posToRobot.x;
    double ballYaw = brain->data->ball.yawToRobot;
    Point ballField = brain->data->ball.posToField;
    if (!visualKickCurrentBallUsable(brain) && brain->data->reliableBallPredict) {
        ballRange = std::hypot(brain->data->ball.reliablePredictPosToRobot.x,
                               brain->data->ball.reliablePredictPosToRobot.y);
        ballRobotX = brain->data->ball.reliablePredictPosToRobot.x;
        ballYaw = std::atan2(brain->data->ball.reliablePredictPosToRobot.y,
                            brain->data->ball.reliablePredictPosToRobot.x);
        ballField = brain->data->ball.reliablePredictPosToField;
    }

    _ballRangeOverLimitConsecutiveCount =
        std::isfinite(ballRange) && ballRange > rangeThreshold
            ? _ballRangeOverLimitConsecutiveCount + 1
            : 0;
    _badPoseConsecutiveCount =
        std::isfinite(ballRange) && ballRange > 0.10 &&
        (ballRobotX < kVisionKickBadPoseBackX || std::fabs(ballYaw) > kVisionKickBadPoseYawLimit)
            ? _badPoseConsecutiveCount + 1
            : 0;
    const bool nearRealBall = visualKickNearUsableBall(brain);
    _lostOwnershipConsecutiveCount = (brain->data->tmImLead || nearRealBall)
        ? 0
        : _lostOwnershipConsecutiveCount + 1;

    double progressRangeDelta = 0.12;
    double progressBallForwardDelta = 0.15;
    double noProgressTimeout = 3500.0;
    double maxTotal = 14000.0;
    brain->get_parameter("strategy.auto_visual_kick.progress_range_delta", progressRangeDelta);
    brain->get_parameter("strategy.auto_visual_kick.progress_ball_forward_delta", progressBallForwardDelta);
    brain->get_parameter("strategy.auto_visual_kick.no_progress_timeout_ms", noProgressTimeout);
    brain->get_parameter("strategy.auto_visual_kick.max_total_ms", maxTotal);
    if (brain->client->usesBHuman() && nearRealBall) {
        // The positional distance can stay almost constant while the walking
        // policy circles behind the ball. Compare the best angular error in
        // this session, so oscillating around the ball cannot reset the timer.
        const double bearing=brain->data->robotPoseToField.theta+ballYaw;
        const auto error=std::max(std::abs(team_play::angle(brain->data->publishedKickDirection-bearing)),
                                  std::abs(ballYaw));
        if (std::isfinite(error) && error+.20<_bestKickAlignment) {
            _bestKickAlignment=error;
            _lastProgressTime=brain->get_clock()->now();
        }
    }
    if (!_progressBaselineValid && std::isfinite(ballRange) &&
        std::isfinite(ballField.x) && std::isfinite(ballField.y)) {
        _progressBaselineValid = true;
        _progressBallRange = ballRange;
        _progressBallField = ballField;
        _progressKickDir = brain->data->kickDir;
        _lastProgressTime = brain->get_clock()->now();
    } else if (_progressBaselineValid) {
        const double forwardMove =
            (ballField.x - _progressBallField.x) * std::cos(_progressKickDir) +
            (ballField.y - _progressBallField.y) * std::sin(_progressKickDir);
        if (_progressBallRange - ballRange >= progressRangeDelta ||
            forwardMove >= progressBallForwardDelta) {
            _progressBallRange = ballRange;
            _progressBallField = ballField;
            _progressKickDir = brain->data->kickDir;
            _lastProgressTime = brain->get_clock()->now();
        }
    }

    bool teammateWinsVisualKick = false;
    double minTeammateVisualKickCost = std::numeric_limits<double>::infinity();
    int minTeammateVisualKickId = 0;
    const int selfIdx = brain->config->playerId - 1;
    for (int i = 0; !_coordinatedSession && i < brain->config->numOfPlayers && i < HL_MAX_NUM_PLAYERS; ++i) {
        if (i == selfIdx) continue;
        const auto &tm = brain->data->tmStatus[i];
        if (!tm.isAlive || !tm.isInVisualKick || brain->msecsSince(tm.timeLastCom)>1100.) continue;
        if (tm.cost < minTeammateVisualKickCost) {
            minTeammateVisualKickCost = tm.cost;
            minTeammateVisualKickId = i + 1;
        }
    }
    if (minTeammateVisualKickId > 0) {
        teammateWinsVisualKick =
            minTeammateVisualKickCost < brain->data->tmMyCost - 0.05 ||
            (std::fabs(minTeammateVisualKickCost - brain->data->tmMyCost) <= 0.05 &&
             minTeammateVisualKickId < brain->config->playerId);
    }
    int maxParallel = 1;
    double yieldMyCostMin = 4.0;
    brain->get_parameter("strategy.auto_visual_kick.max_parallel_count", maxParallel);
    brain->get_parameter("strategy.auto_visual_kick.yield_my_cost_min", yieldMyCostMin);
    const bool shouldYield = !nearRealBall && teammateWinsVisualKick &&
        (maxParallel <= 1 || brain->data->tmMyCost > yieldMyCostMin);

    const bool elapsedEnough = elapsed > minMsecKick;
    const double now = brain->get_clock()->now().seconds();
    const bool coordinatedOpenPlay = _coordinatedSession && !brain->data->restartPlan &&
        !brain->tree->getEntry<bool>("penalty_kick_active") &&
        !brain->data->isKickingOff && !brain->data->isOpponentKickingOff && !brain->data->isFreekickKickingOff;
    const bool committed = coordinatedOpenPlay && ballRange<1.65 &&
        brain->client->visualKickExecuting();
    if (coordinatedOpenPlay && !brain->data->tmImLead && !committed) {
        if (_lostOwnershipSince < 0.) _lostOwnershipSince = now;
    } else _lostOwnershipSince = -1.;
    if (!brain->data->restartPlan && brain->tree->getEntry<bool>("ball_out")) return beginExit("ball out");
    // Planned K1 kicks use the walking policy to recover a poor approach.
    // The progress/visibility limits and the motion-side alignment gate still apply.
    const bool canRealign = _coordinatedSession && brain->client->kickSpeedSupported() && ballRange<1.65;
    if (!canRealign && _badPoseConsecutiveCount >= kVisionKickBadPoseMaxTicks)
        return beginExit("bad ball pose");
    if (shouldYield) return beginExit("teammate wins visual-kick slot");
    if (coordinatedOpenPlay && _lostOwnershipSince >= 0. && now-_lostOwnershipSince >= (ballRange<1.6?.95:.55))
        return beginExit("team ownership changed");
    if (!_coordinatedSession && _lostOwnershipConsecutiveCount >= 3)
        return beginExit("lost team ball ownership");
    if (sessionElapsed >= maxTotal) return beginExit("session timeout");
    if (brain->msecsSince(_lastProgressTime) >= noProgressTimeout) return beginExit("no progress");
    if (elapsedEnough && _ballRangeOverLimitConsecutiveCount >= 4) return beginExit("ball range over limit");
    if (!_coordinatedSession && elapsedEnough && !nearRealBall && brain->data->tmMyCost > 8.0)
        return beginExit("cost too high");

    if (elapsed > maxMsecKick) {
        int maxExtraRounds = 1;
        brain->get_parameter("strategy.auto_visual_kick.max_extra_rounds", maxExtraRounds);
        maxExtraRounds = std::clamp(maxExtraRounds, 0, 4);
        if (_extraRoundsUsed < maxExtraRounds && visualKickBallUsable(brain, goalieKick)) {
            ++_extraRoundsUsed;
            _startTime = brain->get_clock()->now();
            return NodeStatus::RUNNING;
        }
        return beginExit("maximum kick duration reached");
    }

    return NodeStatus::RUNNING;
}

void RLVisionKick::onHalted()
{
    const string haltMsg = "halted by behavior tree, force exit visual kick";
    brain->log->setTimeNow();
    brain->log->log("debug/RLVisionKick", rerun::TextLog(haltMsg));
    std::cout << "[RLVisionKick] " << haltMsg << std::endl;
    const auto recover = brain->client->motionRecovery();
    RCLCPP_INFO(brain->get_logger(),
        "visual_kick_halt node=%s request=%d elapsed_ms=%.0f ready=%d recovery=%d game=%s sub=%s role=%s goalie=%s guard=%d out=%d wait=%d stopped=%d penalized=%d",
        fullPath().c_str(), _visionKickRequested, brain->msecsSince(_sessionStartTime), recover.ready, recover.needed,
        brain->tree->getEntry<string>("gc_game_state").c_str(), brain->tree->getEntry<string>("gc_game_sub_state_type").c_str(),
        brain->tree->getEntry<string>("player_role").c_str(), brain->tree->getEntry<string>("goalie_mode").c_str(),
        brain->tree->getEntry<bool>("goalie_block_kick_active"), brain->tree->getEntry<bool>("ball_out"),
        brain->tree->getEntry<bool>("wait_for_opponent_kickoff"), brain->tree->getEntry<bool>("gc_play_stopped"),
        brain->tree->getEntry<bool>("gc_is_under_penalty"));
    brain->data->tmImInVisualKick = false;
    if (_strikerSession) brain->data->strikerVisualKickSession = false;
    brain->tree->setEntry<bool>("goalie_block_kick_active", false);
    brain->data->goalieVisualKickSubState = "none";
    brain->data->goalieVisualKickTargetValid = false;
    brain->client->setVelocity(0.0, 0.0, 0.0, false, false, false);
    if (_visionKickStarted || _visionKickRequested) brain->client->robocupWalk();
    recordExitTime();

    _isDecelerating = false;
    _visionKickStarted = false;
    _pendingRobocupWalk = false;
}

bool RLVisionKick::isMinIntervalSatisfied(double minIntervalMsec)
{
    if (_lastExitTime.nanoseconds() == 0) return true;
    const auto now = rclcpp::Clock(RCL_ROS_TIME).now();
    return (now - _lastExitTime).nanoseconds() / 1e6 >= minIntervalMsec;
}

void RLVisionKick::recordExitTime()
{
    _lastExitTime = brain->get_clock()->now();
    if (_strikerSession && !_continuousPlay)
        brain->data->strikerVisualRetryAfter = _lastExitTime.seconds()+.35;
}

void RLVisionKick::startDecelerate(double durationMs)
{
    if (_isDecelerating) {
        return;
    }

    _isDecelerating = true;
    _decelStartTime = brain->get_clock()->now();
    _decelDurationMs = durationMs;
}

bool RLVisionKick::stepDecelerate()
{
    if (!_isDecelerating) {
        return true;
    }

    double elapsed = brain->msecsSince(_decelStartTime);
    brain->client->setVelocity(0.0, 0.0, 0.0, false, false, false);

    if (elapsed >= _decelDurationMs) {
        _isDecelerating = false;
        return true;
    }

    return false;
}
