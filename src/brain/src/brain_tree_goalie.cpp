// Goalkeeper ball decisions, positioning, and interception.

#include "brain.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include "brain_tree_detail.h"
#include "utils/active_player.h"
#include "utils/keeper_position.h"
#include "utils/kick_geometry.h"
#include "utils/math.h"
#include "utils/misc.h"
#include "utils/pass_plan.h"
#include "utils/print.h"

using namespace std;
using namespace BT;

using brain_tree_detail::coordinatedWalkingKick;
using brain_tree_detail::walkingKickCanStart;

namespace
{
struct GoalieBallSource
{
    bool usable = false;
    bool real = false;
    bool predicted = false;
    Point field{0.0, 0.0, 0.0};
    Pose2D robot{};
    double range = std::numeric_limits<double>::infinity();
};

struct GoaliePredictTarget
{
    bool predictionReliable = false;
    bool targetValid = false;
    bool interceptEntryReady = false;
    Point targetField{0.0, 0.0, 0.0};
    double targetRobotDist = std::numeric_limits<double>::infinity();
    double currentBallRobotDist = std::numeric_limits<double>::infinity();
    double targetCloserBy = -std::numeric_limits<double>::infinity();
    double ballToTargetDist = std::numeric_limits<double>::infinity();
};

GoalieBallSource getGoalieBallSource(Brain *brain)
{
    GoalieBallSource source;
    source.real = brain->data->ballDetected;
    source.predicted = !source.real && brain->data->reliableBallPredict;
    if (source.real) {
        source.field = brain->data->ball.posToField;
        source.robot = {brain->data->ball.posToRobot.x, brain->data->ball.posToRobot.y, 0.0};
        source.range = brain->data->ball.range;
    } else if (source.predicted) {
        source.field = brain->data->ball.reliablePredictPosToField;
        source.robot = {brain->data->ball.reliablePredictPosToRobot.x,
                        brain->data->ball.reliablePredictPosToRobot.y, 0.0};
        source.range = std::hypot(source.robot.x, source.robot.y);
    }
    const auto &fd = brain->config->fieldDimensions;
    source.usable = (source.real || source.predicted) &&
        std::isfinite(source.field.x) && std::isfinite(source.field.y) &&
        std::isfinite(source.range) && source.range >= 0.0 &&
        source.field.x >= -fd.length / 2.0 - 0.7 &&
        source.field.x <= fd.length / 2.0 + 0.7 &&
        std::abs(source.field.y) <= fd.width / 2.0 + 0.7;
    return source;
}

double nearestKeeperChallenger(Brain& brain, const GoalieBallSource& source)
{
    double range = std::numeric_limits<double>::infinity();
    const auto& d = *brain.data;
    for (const auto& robot : d.getRobots()) {
        const auto age = brain.msecsSince(robot.timePoint);
        if (age < 0. || age > 400. || robot.label == "FallenRobot" ||
            !std::isfinite(robot.confidence) || robot.confidence < 50. ||
            !std::isfinite(robot.posToField.x) || !std::isfinite(robot.posToField.y) ||
            bhuman_play_ball::shirt(robot.color, d.teamShirtColors, d.opponentShirtColors) !=
                bhuman_play_ball::Shirt::opponent)
            continue;
        range = std::min(range, std::hypot(robot.posToField.x - source.field.x,
                                          robot.posToField.y - source.field.y));
    }
    return range;
}

bool keeperCoversLooseBall(Brain& brain, const GoalieBallSource& source, bool committed)
{
    const auto& d = *brain.data;
    if (!source.usable || !brain.bhumanBallUsable() || d.isKickingOff || d.isOpponentKickingOff)
        return false;
    const auto& f = brain.config->fieldDimensions;
    const auto& pose = d.robotPoseToField;
    return keeper_position::coverInsteadOfChase({source.field.x, source.field.y}, {pose.x, pose.y},
        nearestKeeperChallenger(brain, source), -f.length*.5, f.goalAreaLength, committed);
}

GoaliePredictTarget getGoaliePredictTarget(Brain *brain, const GoalieBallSource &source)
{
    GoaliePredictTarget result;
    auto &trajectory = brain->data->predictedBallPos;
    if (!trajectory.size() || brain->data->ballPosPredictTime.nanoseconds() <= 0) return result;

    const double stepMs = std::max(1.0,
        brain->get_parameter("ball_predictor.step_interval").as_double());
    const double ageMs = brain->msecsSince(brain->data->ballPosPredictTime);
    const auto startIdx = trajectory.startIndex(ageMs, stepMs, 2000.);
    if (!startIdx) return result;

    double bestDist = std::numeric_limits<double>::infinity();
    for (int i = *startIdx; i < trajectory.size(); ++i) {
        const auto p = trajectory.sample(i);
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) continue;
        const auto robot = brain->data->field2robot({p.x, p.y, 0.0});
        const double dist = std::hypot(robot.x, robot.y);
        if (dist < bestDist) {
            bestDist = dist;
            result.targetField = {p.x, p.y, 0.0};
            result.targetValid = true;
        }
    }
    result.predictionReliable = result.targetValid;
    if (!result.targetValid) return result;

    result.targetRobotDist = bestDist;
    result.currentBallRobotDist = source.usable ? source.range : std::numeric_limits<double>::infinity();
    result.targetCloserBy = result.currentBallRobotDist - result.targetRobotDist;
    result.ballToTargetDist = source.usable
        ? std::hypot(source.field.x - result.targetField.x, source.field.y - result.targetField.y)
        : std::numeric_limits<double>::infinity();
    const bool moving = brain->data->ballEstIsRolling || brain->data->ballEstSpeed > 0.15;
    result.interceptEntryReady = source.usable && moving &&
        result.targetRobotDist < 1.5 && result.targetCloserBy >= 1.0;
    return result;
}
} // namespace

NodeStatus Analyze2::tick()
{
    const string currentMode = brain->tree->getEntry<string>("goalie_mode");
    const bool active = brain->tree->getEntry<bool>("goalie_block_kick_active");
    const bool visualKickMode = currentMode == "block_kick" || currentMode == "intercept_kick";
    const bool forceHome = brain->tree->getEntry<bool>("wait_for_opponent_kickoff") ||
        brain->tree->getEntry<bool>("ball_out") ||
        brain->tree->getEntry<string>("gc_game_state") != "PLAY";
    const bool forceIdle = forceHome || brain->data->passDeparted;

    const auto source = getGoalieBallSource(brain);
    const bool kicking = active && visualKickMode;
    if (coordinatedWalkingKick(brain)) {
        const bool covers = !forceIdle && !brain->data->keeperGoalThreat &&
            keeperCoversLooseBall(*brain, source, kicking);
        // A field teammate can pursue a contested second ball while the
        // keeper recovers cover. Keep a running kick only while it is safe.
        if (covers && (kicking || brain->data->tmImLead))
            RCLCPP_INFO_THROTTLE(brain->get_logger(), *brain->get_clock(), 500,
                "team_keeper covers_loose_ball ball=(%.2f,%.2f) range=%.2f cancelled_kick=%d",
                source.field.x, source.field.y, source.range, kicking);
        if (kicking && !forceIdle && !brain->data->keeperGoalThreat && !covers)
            return NodeStatus::SUCCESS;
        const bool clear = !forceIdle && !covers && !brain->data->keeperGoalThreat && walkingKickCanStart(brain);
        brain->data->goalieVisualKickSubState = clear ? "block_kick" : "none";
        brain->data->goalieVisualKickTargetValid = false;
        brain->tree->setEntry<string>("goalie_mode", clear ? "block_kick" :
            !forceHome ? "guard_defend" : "guard_idle");
        return NodeStatus::SUCCESS;
    }
    if (brain->client->usesBHuman() && kicking && !brain->data->keeperGoalThreat)
        return NodeStatus::SUCCESS;
    const auto target = getGoaliePredictTarget(brain, source);
    double cooldownMs = 600.0;
    double maxRange = 5.0;
    double maxDirectionError = 1.2;
    brain->get_parameter("strategy.goalie_visual_kick_cooldown_ms", cooldownMs);
    brain->get_parameter("strategy.goalie_visual_kick_max_ball_range", maxRange);
    brain->get_parameter("strategy.goalie_visual_kick_max_direction_error", maxDirectionError);
    maxDirectionError = std::clamp(maxDirectionError, 0.2, M_PI);
    const bool cooldownOk = RLVisionKick::getLastExitTime().nanoseconds() == 0 ||
        brain->msecsSince(RLVisionKick::getLastExitTime()) >= cooldownMs;

    const double desiredClearanceDir = kick_geometry::directionToOpponentGoal(
        source.field.x, source.field.y, brain->config->fieldDimensions.length / 2.0);
    const double sourceDirField = kick_geometry::normalizeAngle(
        brain->data->robotPoseToField.theta + std::atan2(source.robot.y, source.robot.x));
    const double clearanceDirectionError = kick_geometry::angleDistance(
        desiredClearanceDir, sourceDirField);
    const bool clearanceDirectionReady = target.interceptEntryReady ||
        clearanceDirectionError <= maxDirectionError;

    bool teammateInVisualKick = false;
    const int selfIdx = brain->config->playerId - 1;
    for (int i = 0; i < brain->config->numOfPlayers && i < HL_MAX_NUM_PLAYERS; ++i) {
        if (i != selfIdx && brain->data->tmStatus[i].isAlive &&
            brain->data->tmStatus[i].isInVisualKick) {
            teammateInVisualKick = true;
            break;
        }
    }

    const bool coordinated=brain->tree->getEntry<bool>("team_play_enabled");
    const auto& f=brain->config->fieldDimensions;
    const bool allowedBall = coordinated
        ? active_player::keeperArea({source.field.x,source.field.y},
            {f.length*.5,f.width*.5,f.penaltyAreaLength,f.penaltyAreaWidth*.5,f.goalAreaWidth*.5,f.penaltyDist},
            brain->data->tmImLead)
        : source.field.x < -f.circleRadius-2.;
    const bool backendKickReady=brain->client->usesBHuman() && coordinated &&
        brain->client->motionReady() && brain->client->kickSpeedSupported() && brain->bhumanBallUsable();
    const bool baseReady = source.usable && brain->data->tmImLead &&
        (coordinated || !teammateInVisualKick) &&
        (brain->data->tmMyCostRank == 0 || brain->data->tmMyCost < 2.0) &&
        source.range <= maxRange && cooldownOk &&
        (clearanceDirectionReady || brain->data->passReady || backendKickReady) && allowedBall &&
        (!brain->client->usesBHuman() || backendKickReady || !coordinated);
    const double sessionMaxX = -brain->config->fieldDimensions.length / 2.0 +
        brain->config->fieldDimensions.penaltyAreaLength + 0.4;
    const bool sessionActive = active && visualKickMode && !forceIdle &&
        source.usable && source.field.x <= sessionMaxX;
    const bool visualKickReady = baseReady || sessionActive;

    if (!sessionActive && baseReady) {
        _interceptKickDisabled = false;
        _interceptKickCloseStartValid = false;
    }
    if (currentMode == "intercept_kick" && sessionActive) {
        bool disable = !target.predictionReliable || !target.targetValid || target.targetRobotDist > 2.0;
        if (target.targetValid && target.ballToTargetDist < 1.0) {
            if (!_interceptKickCloseStartValid) {
                _interceptKickCloseStartTime = brain->get_clock()->now();
                _interceptKickCloseStartValid = true;
            }
            disable = disable || brain->msecsSince(_interceptKickCloseStartTime) >= 1000.0;
        } else {
            _interceptKickCloseStartValid = false;
        }
        if (disable) _interceptKickDisabled = true;
    } else {
        _interceptKickCloseStartValid = false;
    }

    string nextMode;
    if (forceIdle) {
        nextMode = "guard_idle";
        _interceptKickDisabled = false;
    } else if (!visualKickReady) {
        nextMode = brain->data->ballDetected ? "guard_defend" : "guard_idle";
        _interceptKickDisabled = false;
    } else if (currentMode == "intercept_kick" && sessionActive && !_interceptKickDisabled) {
        nextMode = "intercept_kick";
    } else if (!_interceptKickDisabled && target.interceptEntryReady) {
        nextMode = "intercept_kick";
    } else {
        nextMode = "block_kick";
    }

    if (nextMode == "intercept_kick" && target.targetValid) {
        brain->data->goalieVisualKickSubState = "intercept_kick";
        brain->data->goalieVisualKickTargetValid = true;
        brain->data->goalieVisualKickTargetField = target.targetField;
    } else if (nextMode == "block_kick") {
        brain->data->goalieVisualKickSubState = "block_kick";
        brain->data->goalieVisualKickTargetValid = false;
    } else {
        brain->data->goalieVisualKickSubState = "none";
        brain->data->goalieVisualKickTargetValid = false;
    }
    brain->tree->setEntry<string>("goalie_mode", nextMode);
    return NodeStatus::SUCCESS;
}

NodeStatus GoalieIdleHome::tick()
{
    double distToGoalLine = 1.0, vxLimit = 0.7, vyLimit = 0.5;
    double vthetaLimit = 1.2, posTolerance = 0.12, thetaTolerance = 0.25;
    getInput("dist_to_goalline", distToGoalLine);
    getInput("vx_limit", vxLimit);
    getInput("vy_limit", vyLimit);
    getInput("vtheta_limit", vthetaLimit);
    getInput("pos_tolerance", posTolerance);
    getInput("theta_tolerance", thetaTolerance);

    const double targetX = -brain->config->fieldDimensions.length / 2.0 + distToGoalLine;
    const auto &pose = brain->data->robotPoseToField;
    const double dist = std::hypot(targetX - pose.x, pose.y);
    const double thetaError = toPInPI(-pose.theta);
    const double releaseDist = std::max(posTolerance * 1.8, posTolerance + 0.35);
    const double releaseTheta = std::max(thetaTolerance * 2.0, thetaTolerance + 0.25);

    if (_positionLocked && dist <= releaseDist && std::abs(thetaError) <= releaseTheta) {
        brain->client->setVelocity(0.0, 0.0, 0.0, false, false, false);
        return NodeStatus::SUCCESS;
    }
    _positionLocked = false;
    if (dist <= posTolerance && std::abs(thetaError) <= thetaTolerance) {
        _positionLocked = true;
        brain->client->setVelocity(0.0, 0.0, 0.0, false, false, false);
        return NodeStatus::SUCCESS;
    }
    if (std::abs(thetaError) > thetaTolerance) {
        brain->client->setVelocity(0.0, 0.0,
            std::clamp(2.5 * thetaError, -vthetaLimit, vthetaLimit), false, false, false);
        return NodeStatus::SUCCESS;
    }

    const auto targetRobot = brain->data->field2robot({targetX, 0.0, 0.0});
    double vx = std::clamp(targetRobot.x, -vxLimit, vxLimit);
    double vy = std::clamp(targetRobot.y, -vyLimit, vyLimit);
    if (dist < 1.5) {
        const double scale = std::clamp(dist / 1.5, 0.25, 1.0);
        vx *= scale;
        vy *= scale;
    }
    brain->client->setVelocity(vx, vy, 0.0, false, false, false);
    return NodeStatus::SUCCESS;
}

NodeStatus Intercept2::tick()
{
    if (coordinatedWalkingKick(brain)) {
        auto& d=*brain->data;
        const auto& f=brain->config->fieldDimensions;
        const auto source=getGoalieBallSource(brain);
        const auto look=source.usable ? source.field :
            brain->tree->getEntry<bool>("tm_ball_pos_reliable") ? d.tmBall.posToField : Point{};
        const auto guard=keeper_position::guard({look.x,look.y},-f.length*.5,f.goalWidth*.5,
                                               f.goalAreaLength,f.width*.5);
        auto target=Pose2D{guard.point.x,guard.point.y,guard.yaw};
        const bool covers=!d.keeperGoalThreat &&
            (d.passDeparted || keeperCoversLooseBall(*brain, source, false));
        const bool intercept=d.interceptRollingBall && !covers;
        if (d.keeperGoalThreat) target=d.keeperGoalBlock;
        if (intercept) target=d.rollingInterceptTarget;
        else if (!d.keeperGoalThreat && !covers && d.tmImLead && brain_tree_detail::walkingKickDuelBlock(brain))
            target={d.shotTarget.x,d.shotTarget.y,d.shotTarget.z};
        const auto p=d.field2robot(target);
        const auto& c=*brain->config;
        const pass_plan::WalkLimits limits{c.vxLimit,c.vyLimit,c.vthetaLimit};
        const auto mode=d.isKickingOff || d.isOpponentKickingOff ? pass_plan::WalkIntent::restart :
            pass_plan::WalkIntent::keeperGuard;
        const bool urgent=mode!=pass_plan::WalkIntent::restart && (intercept || d.keeperGoalThreat);
        const auto& robot=d.robotPoseToField;
        const bool recovering=mode!=pass_plan::WalkIntent::restart && !urgent &&
            (covers || !d.tmImLead) && (source.usable || brain->tree->getEntry<bool>("tm_ball_pos_reliable")) &&
            keeper_position::needsRecovery({look.x,look.y},{robot.x,robot.y},guard.point,
                                           -f.length*.5,f.penaltyAreaLength);
        const double time=urgent?d.rollingInterceptTime:0.;
        const auto walk=time>0. ? (d.keeperGoalThreat ? keeper_position::blockWalk(p.x,p.y,p.theta,time,limits) :
            pass_plan::interceptWalk(p.x,p.y,p.theta,time,limits)) :
            recovering ? keeper_position::recoverWalk(p.x,p.y,p.theta,limits) :
            pass_plan::focusWalk(p.x,p.y,p.theta,mode,limits);
        const bool contactStep=intercept && pass_plan::useInterceptStep(p.x,p.y,time);
        if (contactStep)
            brain->walkRollingIntercept(walk.vx,walk.vy,walk.yaw,time,p.theta);
        else brain->client->setVelocity(walk.vx,walk.vy,walk.yaw,false,false,false);
        if (urgent)
            RCLCPP_INFO_THROTTLE(brain->get_logger(),*brain->get_clock(),220,
                "team_keeper block_walk phase=%s eta=%.2f request=(%.2f,%.2f,%.2f) error=(%.2f,%.2f)",
                contactStep?"contact":intercept?"approach":"late",
                time,walk.vx,walk.vy,walk.yaw,p.x,p.y);
        RCLCPP_INFO_THROTTLE(brain->get_logger(),*brain->get_clock(),1000,
            "team_keeper guard=(%.2f,%.2f) target=(%.2f,%.2f) ball=(%.2f,%.2f) intercept=%d goal_threat=%d recover=%d",
            guard.point.x,guard.point.y,target.x,target.y,look.x,look.y,intercept,d.keeperGoalThreat,recovering);
        return NodeStatus::SUCCESS;
    }
    double distToGoalLine = 1.0;
    getInput("dist_to_goalline", distToGoalLine);

    const auto &fd = brain->config->fieldDimensions;
    const double halfGoalWidth = fd.goalWidth / 2.0;
    const double goalLineX = -fd.length / 2.0;
    const double anchorX = goalLineX + distToGoalLine;
    const auto &pose = brain->data->robotPoseToField;
    const auto &ball = brain->data->ball.posToField;
    const double ballVx = brain->data->ballEstVelX;
    const double ballVy = brain->data->ballEstVelY;

    double threatVx = -0.03, minPredictVx = 0.06;
    double maxGoalTime = 8.0, minPlaneTime = 0.02, maxPlaneTime = 6.0;
    brain->get_parameter("strategy.goalie_simple_threat_vxf", threatVx);
    brain->get_parameter("strategy.goalie_simple_predict_min_vxf", minPredictVx);
    brain->get_parameter("strategy.goalie_simple_t_goal_max", maxGoalTime);
    brain->get_parameter("strategy.goalie_simple_t_plane_min", minPlaneTime);
    brain->get_parameter("strategy.goalie_simple_t_plane_max", maxPlaneTime);

    bool threateningGoal = false;
    if (ballVx < threatVx) {
        const double timeToGoal = (goalLineX - ball.x) / ballVx;
        if (timeToGoal >= 0.0 && timeToGoal < maxGoalTime) {
            threateningGoal = std::abs(ball.y + timeToGoal * ballVy) <= halfGoalWidth;
        }
    }

    double targetY = std::clamp(ball.y, -halfGoalWidth, halfGoalWidth);
    if (threateningGoal && std::abs(ballVx) > minPredictVx) {
        const double timeToAnchor = (anchorX - ball.x) / ballVx;
        if (timeToAnchor > minPlaneTime && timeToAnchor < maxPlaneTime) {
            targetY = std::clamp(ball.y + timeToAnchor * ballVy,
                                 -halfGoalWidth, halfGoalWidth);
        }
    }

    double xKp = 0.9, yKp = 2.2, vxMax = 1.2, vyMax = 0.8;
    double thetaKp = 1.4, thetaMax = 1.5;
    brain->get_parameter("strategy.goalie_simple_x_kp", xKp);
    brain->get_parameter("strategy.goalie_simple_y_kp", yKp);
    brain->get_parameter("strategy.goalie_simple_vx_max", vxMax);
    brain->get_parameter("strategy.goalie_simple_vy_max", vyMax);
    brain->get_parameter("strategy.goalie_simple_vtheta_kp", thetaKp);
    brain->get_parameter("strategy.goalie_simple_vtheta_limit", thetaMax);

    const double vxField = std::clamp(xKp * (anchorX - pose.x), -vxMax, vxMax);
    const double vyField = std::clamp(yKp * (targetY - pose.y), -vyMax, vyMax);
    double vxRobot = vxField * std::cos(pose.theta) + vyField * std::sin(pose.theta);
    double vyRobot = -vxField * std::sin(pose.theta) + vyField * std::cos(pose.theta);
    vxRobot = std::clamp(vxRobot, -vxMax, vxMax);
    vyRobot = std::clamp(vyRobot, -vyMax, vyMax);
    const double vtheta = std::clamp(brain->data->ball.yawToRobot * thetaKp,
                                     -thetaMax, thetaMax);

    brain->client->setVelocity(vxRobot, vyRobot, vtheta, false, false, false);
    return NodeStatus::SUCCESS;
}
