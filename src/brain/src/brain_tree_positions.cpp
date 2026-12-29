// Support, set-play, kickoff, and ready positioning.

#include "brain.h"
#include <algorithm>
#include <cmath>
#include "brain_tree_detail.h"
#include "utils/math.h"
#include "utils/misc.h"
#include "utils/print.h"
#include "utils/velocity_limits.h"

using namespace std;
using namespace BT;

namespace brain_tree_detail
{
bool kickoffTacticalPhase(Brain *brain)
{
    return (brain->data->isKickingOff || brain->data->isOpponentKickingOff) &&
        brain->tree->getEntry<string>("gc_game_state") == "PLAY" &&
        brain->tree->getEntry<string>("player_role") == "striker";
}

int kickoffGroupRank(Brain *brain)
{
    if (brain->data->kickoffStrikerGroupLatched) {
        return std::clamp(brain->data->kickoffStrikerGroupRank, 0, 3);
    }
    return std::clamp(brain->data->tmMyStrikerCostRank, 0, 3);
}
} // namespace brain_tree_detail

using brain_tree_detail::kickoffGroupRank;
using brain_tree_detail::kickoffTacticalPhase;

NodeStatus MoveToFarSetPlaySearchArea::onStart()
{
    const int searchDirection =
        brain->tree->getEntry<int>("gc_opponent_set_play_search_direction");
    if (searchDirection == 0)
    {
        return NodeStatus::SUCCESS;
    }

    _direction = searchDirection > 0 ? 1 : -1;
    const double triggerX =
        brain->get_parameter("strategy.far_set_play_search.trigger_x").as_double();
    const double robotX = brain->data->robotPoseToField.x;
    const bool isAlreadyOnSearchSide =
        (_direction > 0 && robotX >= triggerX) ||
        (_direction < 0 && robotX <= -triggerX);
    if (isAlreadyOnSearchSide)
    {
        // Already in the expected half. Continue with an in-place scan.
        _direction = 0;
        return NodeStatus::SUCCESS;
    }

    const auto fd = brain->config->fieldDimensions;
    const double fieldTargetXRatio =
        brain->get_parameter("strategy.far_set_play_search.field_target_x_ratio").as_double();
    const double laneYRatio =
        brain->get_parameter("strategy.far_set_play_search.lane_y_ratio").as_double();

    const double targetXAbs = cap(
        fd.length * fieldTargetXRatio,
        fd.length / 2.0 - 1.0,
        0.3);
    _targetPose.x = _direction * targetXAbs;
    if (_direction > 0
        && brain->data->realGameSubState == "GOAL_KICK")
    {
        // Keep long-range search targets outside the opposing penalty area during their goal kicks.
        const double opponentPenaltyFrontX =
            fd.length / 2.0 - fd.penaltyAreaLength;
        _targetPose.x = min(
            _targetPose.x,
            opponentPenaltyFrontX - 0.5);
    }

    // Assign search lanes by player ID so changes in cost rank do not swap targets.
    static const double laneSlots[5] = {0.0, 1.0, -1.0, 0.5, -0.5};
    const int playerIndex = std::max(0, brain->config->playerId - 1) % 5;
    _targetPose.y = cap(
        laneSlots[playerIndex] * laneYRatio * fd.width,
        fd.width / 2.0 - 1.0,
        -fd.width / 2.0 + 1.0);

    if (fabs(_targetPose.y) > 0.1) {
        const double cornerY = _targetPose.y > 0.0 ? fd.width / 2.0 : -fd.width / 2.0;
        _targetPose.theta = atan2(
            cornerY - _targetPose.y,
            _direction * fd.length / 2.0 - _targetPose.x);
    } else {
        _targetPose.theta = _direction > 0 ? 0.0 : M_PI;
    }

    _maxMoveSecs =
        brain->get_parameter("strategy.far_set_play_search.max_move_secs").as_double();
    _vxLimit =
        brain->get_parameter("strategy.far_set_play_search.vx_limit").as_double();
    _vyLimit =
        brain->get_parameter("strategy.far_set_play_search.vy_limit").as_double();
    _startTime = brain->get_clock()->now();
    _arrived = false;
    _moveTimedOut = false;

    RCLCPP_INFO(
        brain->get_logger(),
        "far set-play search started: half=%s player=%d target=(%.2f, %.2f, %.2f)",
        _direction > 0 ? "OPPONENT" : "OWN",
        brain->config->playerId,
        _targetPose.x,
        _targetPose.y,
        _targetPose.theta);
    return NodeStatus::RUNNING;
}

NodeStatus MoveToFarSetPlaySearchArea::onRunning()
{
    const int searchDirection =
        brain->tree->getEntry<int>("gc_opponent_set_play_search_direction");
    const bool ballKnown =
        brain->tree->getEntry<bool>("ball_location_known") ||
        brain->tree->getEntry<bool>("tm_ball_pos_reliable");
    const bool isExpectedSetPlay =
        _direction != 0 && searchDirection == _direction;
    if (!isExpectedSetPlay)
    {
        brain->client->setVelocity(0, 0, 0);
        return NodeStatus::SUCCESS;
    }

    const double triggerX =
        brain->get_parameter("strategy.far_set_play_search.trigger_x").as_double();
    const double robotX = brain->data->robotPoseToField.x;
    const bool isOnExpectedHalf =
        (_direction > 0 && robotX >= triggerX) ||
        (_direction < 0 && robotX <= -triggerX);
    if (isOnExpectedHalf && ballKnown)
    {
        // A teammate sighting ends long-range travel only after entering the expected half.
        // Then resume normal search and positioning immediately.
        brain->client->setVelocity(0, 0, 0);
        return NodeStatus::SUCCESS;
    }

    if (!brain->tree->getEntry<bool>("odom_calibrated"))
    {
        // Scan while localization recovers to avoid walking blindly across the field.
        brain->client->setVelocity(0, 0, 0);
        return NodeStatus::RUNNING;
    }

    const double elapsedSecs =
        (brain->get_clock()->now() - _startTime).seconds();
    if (_maxMoveSecs > 0.0 && elapsedSecs >= _maxMoveSecs)
    {
        if (!_moveTimedOut)
        {
            RCLCPP_WARN(
                brain->get_logger(),
                "far set-play search timed out after %.1f seconds",
                elapsedSecs);
            _moveTimedOut = true;
        }
        brain->client->setVelocity(0, 0, 0);
        return NodeStatus::RUNNING;
    }

    const auto robotPose = brain->data->robotPoseToField;
    const double dist =
        norm(_targetPose.x - robotPose.x, _targetPose.y - robotPose.y);
    if (dist < 0.5)
    {
        if (!_arrived)
        {
            RCLCPP_INFO(
                brain->get_logger(),
                "far set-play search target reached: half=%s player=%d",
                _direction > 0 ? "OPPONENT" : "OWN",
                brain->config->playerId);
            _arrived = true;
        }
        brain->client->setVelocity(0, 0, 0);
        return NodeStatus::RUNNING;
    }

    brain->client->moveToPoseOnField3(
        _targetPose.x,
        _targetPose.y,
        _targetPose.theta,
        1.4,
        0.4,
        _vxLimit,
        _vyLimit,
        1.2,
        0.4,
        0.4,
        0.2,
        true);
    return NodeStatus::RUNNING;
}

void MoveToFarSetPlaySearchArea::onHalted()
{
    brain->client->setVelocity(0, 0, 0);
    _arrived = false;
    _moveTimedOut = false;
    _direction = 0;
}

// For our corners and goal kicks, players ranked 1 or higher wait facing the ball.
// Step sideways only to clear the lane from the ball along kickDir.
// Shared by Assist::tick for protocol v20 and GoToFreekickPosition for older protocols.
static Pose2D calcSetPlayStandPose(Brain *brain, const Pose2D &robotPose, const Point &ballPos)
{
    double corridorHalfWidth, corridorForwardRange, sideMargin;
    brain->get_parameter("strategy.set_play_stand.corridor_half_width", corridorHalfWidth);
    brain->get_parameter("strategy.set_play_stand.corridor_forward_range", corridorForwardRange);
    brain->get_parameter("strategy.set_play_stand.side_margin", sideMargin);

    const double kickDir = brain->data->kickDir;
    Pose2D targetPose;
    targetPose.x = robotPose.x;
    targetPose.y = robotPose.y;

    const double dx = robotPose.x - ballPos.x;
    const double dy = robotPose.y - ballPos.y;
    const double forwardProj = dx * cos(kickDir) + dy * sin(kickDir); // Projection along kickDir.
    const double perpDist = -dx * sin(kickDir) + dy * cos(kickDir);   // Signed perpendicular distance to the kick line.

    const bool blocksCorridor =
        forwardProj >= 0.0
        && forwardProj <= corridorForwardRange
        && fabs(perpDist) < corridorHalfWidth;
    if (blocksCorridor) {
        const double pushDist = corridorHalfWidth + sideMargin;
        const double sign = perpDist >= 0.0 ? 1.0 : -1.0;
        targetPose.x = ballPos.x + forwardProj * cos(kickDir) - sign * pushDist * sin(kickDir);
        targetPose.y = ballPos.y + forwardProj * sin(kickDir) + sign * pushDist * cos(kickDir);
    }
    targetPose.theta = atan2(ballPos.y - targetPose.y, ballPos.x - targetPose.x);
    return targetPose;
}

NodeStatus GoToFreekickPosition::onStart() {
    _isInFinalAdjust = false;
    return NodeStatus::RUNNING;
}

NodeStatus GoToFreekickPosition::onRunning() {
    string side;
    getInput("side", side);
    if (side != "attack" && side != "defense") return NodeStatus::SUCCESS;

    Pose2D targetPose = {0.0, 0.0, 0.0};
    const auto fd = brain->config->fieldDimensions;
    const bool ballLocationKnown =
        brain->tree->getEntry<bool>("ball_location_known") ||
        brain->tree->getEntry<bool>("tm_ball_pos_reliable");
    if (!ballLocationKnown) {
        brain->client->setVelocity(0.0, 0.0, 0.0);
        return NodeStatus::RUNNING;
    }
    const auto ballPos = brain->data->ball.posToField;
    const auto robotPose = brain->data->robotPoseToField;
    const double ownGoalX = -fd.length / 2.0;
    const double oppGoalX = fd.length / 2.0;

    const double kickDir = brain->data->kickDir;
    const double defenseDir = atan2(ballPos.y, ballPos.x + fd.length / 2.0);
    // Use team cost rank for free kicks, consistent with Assist.
    const int rank = brain->data->tmMyCostRank;
    const bool isCornerOrGoalKick =
        brain->data->realGameSubState == "CORNER_KICK"
        || brain->data->realGameSubState == "GOAL_KICK";

    if (side == "attack") {
        double attackDist = 0.7;
        getInput("attack_dist", attackDist);

        if (rank == 0) {
            targetPose.x = ballPos.x - attackDist * cos(kickDir);
            targetPose.y = ballPos.y - attackDist * sin(kickDir);
            targetPose.theta = kickDir;
        } else if (isCornerOrGoalKick) {
            // Only rank 0 approaches for a corner or goal kick.
            // Everyone else waits unless blocking the kick lane.
            targetPose = calcSetPlayStandPose(brain, robotPose, ballPos);
        } else if (rank == 1) {
            targetPose.x = ballPos.x - 2.0 * cos(defenseDir);
            targetPose.y = ballPos.y - 2.0 * sin(defenseDir);
            targetPose.theta = defenseDir;
        } else if (rank == 2) {
            targetPose.x = - fd.length / 2.0 + fd.penaltyDist;
            targetPose.y = fd.goalAreaWidth / 2.0;
        } else { // rank >= 3
            targetPose.x = - fd.length / 2.0 + fd.penaltyDist;
            targetPose.y = - fd.goalAreaWidth / 2.0;
        }
    } else if (side == "defense") {
        if (rank == 0) {
            targetPose.x = ballPos.x - 3.0 * cos(defenseDir);
            targetPose.y = ballPos.y - 2.5 * sin(defenseDir);
            targetPose.theta = defenseDir;
           } else if (rank == 1) {
            targetPose.x = ballPos.x - 3.5 * cos(defenseDir);
            targetPose.y = ballPos.y - 4.0 * sin(defenseDir);
            targetPose.theta = defenseDir;
            } else if (rank == 2) {
                targetPose.x = - fd.length / 2.0 + fd.penaltyDist;
                targetPose.y = fd.goalAreaWidth / 2.0;
            } else { // rank >= 3
                targetPose.x = - fd.length / 2.0 + fd.penaltyDist;
                targetPose.y = - fd.goalAreaWidth / 2.0;
        }
    }

    // Constrain the target to a playable region.
    targetPose.x = cap(targetPose.x, oppGoalX - 0.3, ownGoalX + 0.3);
    targetPose.y = cap(targetPose.y, fd.width / 2.0 - 0.6, -fd.width / 2.0 + 0.6);

    if (side == "defense"
        && !brain->tree->getEntry<bool>("gc_is_sub_state_kickoff_side")) {
        const double legalMargin = 0.5;
        if (brain->data->realGameSubState == "GOAL_KICK") {
            // Stay outside the opposing penalty area during their goal kick.
            const double opponentPenaltyFrontX =
                oppGoalX - fd.penaltyAreaLength;
            const bool overlapsPenaltyAreaWidth =
                fabs(targetPose.y) < fd.penaltyAreaWidth / 2.0 + legalMargin;
            if (overlapsPenaltyAreaWidth) {
                targetPose.x = min(
                    targetPose.x,
                    opponentPenaltyFrontX - legalMargin);
            }
        } else if (brain->data->realGameSubState == "CORNER_KICK") {
            // Add 0.5 m to the usual free-kick clearance for their corner.
            const double minimumDistance = fd.circleRadius + legalMargin;
            double dx = targetPose.x - ballPos.x;
            double dy = targetPose.y - ballPos.y;
            double targetBallDistance = norm(dx, dy);
            if (targetBallDistance < minimumDistance) {
                if (targetBallDistance < 1e-6) {
                    dx = 1.0;
                    dy = 0.0;
                    targetBallDistance = 1.0;
                }
                targetPose.x =
                    ballPos.x + dx / targetBallDistance * minimumDistance;
                targetPose.y =
                    ballPos.y + dy / targetBallDistance * minimumDistance;
            }
        }

        targetPose.x = cap(targetPose.x, oppGoalX - 0.3, ownGoalX + 0.3);
        targetPose.y = cap(targetPose.y, fd.width / 2.0 - 0.6, -fd.width / 2.0 + 0.6);
    }

    // Face the ball at fixed defensive positions for ranks 2 and above.
    if (rank >= 2) {
        targetPose.theta = atan2(ballPos.y - targetPose.y, ballPos.x - targetPose.x);
    }

    const double dist = norm(targetPose.x - robotPose.x, targetPose.y - robotPose.y);
    const double deltaDir = toPInPI(targetPose.theta - robotPose.theta);

    if ( // Check arrival tolerances.
        dist < 0.3
        && fabs(deltaDir) < 0.15
    ) {
        brain->client->setVelocity(0, 0, 0);
        return NodeStatus::SUCCESS;
    }

    static bool adjustFreekickCached = false;
    static bool enableFreekickAvoid = false;
    if (!adjustFreekickCached) {
        enableFreekickAvoid = brain->get_parameter("obstacle_avoidance.enable_freekick_avoid").as_bool();
        adjustFreekickCached = true;
    }

    if (!enableFreekickAvoid || dist < 1.5 || _isInFinalAdjust) {
        _isInFinalAdjust = true; // Begin the final adjustment.
        auto targetPose_r = brain->data->field2robot(targetPose);

        double vx = targetPose_r.x;
        double vy = targetPose_r.y;
        double vtheta = brain->data->ball.yawToRobot * 2.0; // Higher gain turns toward the ball faster.

        double linearFactor = 1 / (1 + exp(3 * (brain->data->ball.range * fabs(brain->data->ball.yawToRobot)) - 3)); // Favor turning over translation at long range.
        vx *= linearFactor;
        vy *= linearFactor;

        // Avoid stepping into the ball.
        Line path = {robotPose.x, robotPose.y, targetPose.x, targetPose.y};
        if (
            pointMinDistToLine(Point2D({ballPos.x, ballPos.y}), path) < 0.7
            && brain->data->ball.range < 1.2
        ) {
            vx = min(0.0, vx);
            vy = vy >= 0 ? vy + 0.1: vy - 0.1;
        }

        double vxLimit, vyLimit;
        getInput("vx_limit", vxLimit);
        getInput("vy_limit", vyLimit);
        vx = cap(vx, vxLimit, -0.4);         // Limit forward and reverse speed.
        vy = cap(vy, vyLimit, -vyLimit);     // Limit lateral speed.

        brain->client->setVelocity(vx, vy, vtheta, false, false, false);
        return NodeStatus::RUNNING;
    }

    double longRangeThreshold = 1.4;
    double turnThreshold = 0.4;
    double vxLimit = 0.6;
    double vyLimit = 0.5;
    double vthetaLimit = 1.5;
    bool avoidObstacle = true;
    brain->client->moveToPoseOnField3(targetPose.x, targetPose.y, targetPose.theta, longRangeThreshold, turnThreshold, vxLimit, vyLimit, vthetaLimit, 0.2, 0.2, 0.1, avoidObstacle);

    return NodeStatus::RUNNING;
}

void GoToFreekickPosition::onHalted() {
}

NodeStatus GoToGoalBlockingPosition::tick() {
    double distTolerance = getInput<double>("dist_tolerance").value();
    double thetaTolerance = getInput<double>("theta_tolerance").value();
    double distToGoalline = getInput<double>("dist_to_goalline").value();

    auto fd = brain->config->fieldDimensions;
    auto ballPos = brain->data->ball.posToField;
    auto robotPose = brain->data->robotPoseToField;

    string curRole = brain->tree->getEntry<string>("player_role");

    Pose2D targetPose;
    targetPose.x = curRole == "striker" ? (std::max(- fd.length / 2.0 + distToGoalline, ballPos.x - 1.5))
            : (- fd.length / 2.0 + distToGoalline);
    if (ballPos.x + fd.length / 2.0 < distToGoalline) {
        targetPose.y = curRole == "striker" ? (ballPos.y > 0 ? fd.goalWidth / 2.0 : -fd.goalWidth / 2.0)
            : (std::abs(ballPos.x + fd.length / 2.0) < 1e-4
                ? (ballPos.y >= 0.0 ? fd.goalWidth / 2.0 : -fd.goalWidth / 2.0)
                : std::clamp(
                    ballPos.y / (ballPos.x + fd.length / 2.0) * distToGoalline,
                    -fd.goalWidth / 2.0,
                    fd.goalWidth / 2.0));
    } else {
        targetPose.y = ballPos.y * distToGoalline / (ballPos.x + fd.length / 2.0);
        targetPose.y = curRole == "striker" ? (cap(targetPose.y, fd.goalWidth / 2.0, -fd.goalWidth / 2.0))
            : (cap(targetPose.y, fd.penaltyAreaWidth/ 2.0, -fd.penaltyAreaWidth / 2.0));
    }

    double dist = norm(targetPose.x - robotPose.x, targetPose.y - robotPose.y);
    if ( // Check arrival tolerances.
        dist < distTolerance
        && fabs(brain->data->ball.yawToRobot) < thetaTolerance
    ) {
        brain->client->setVelocity(0, 0, 0);
        return NodeStatus::SUCCESS;
    }

    auto targetPose_r = brain->data->field2robot(targetPose);
    double vx = targetPose_r.x;
    double vy = targetPose_r.y;
    double vtheta = brain->data->ball.yawToRobot * 2.0; // Higher gain turns toward the ball faster.


    double vxLimit, vyLimit;
    getInput("vx_limit", vxLimit);
    getInput("vy_limit", vyLimit);
    vx = cap(vx, vxLimit, -vxLimit);     // Limit forward and reverse speed.
    vy = cap(vy, vyLimit, -vyLimit);     // Limit lateral speed.


    brain->client->setVelocity(vx, vy, vtheta, false, false, false);
    return NodeStatus::SUCCESS;
}

NodeStatus Assist::tick() {
    auto log = [=](string msg) {
        brain->log->setTimeNow();
        brain->log->log("debug/Assist", rerun::TextLog(msg));
    };
    log("ticked");

    double distTolerance = getInput<double>("dist_tolerance").value();
    double thetaTolerance = getInput<double>("theta_tolerance").value();
    double distToGoalline = getInput<double>("dist_to_goalline").value();

    auto fd = brain->config->fieldDimensions;
    auto ballPos = brain->data->ball.posToField;
    auto robotPose = brain->data->robotPoseToField;
    Pose2D targetPose = {0.0, 0.0, 0.0};

    const double ownGoalX = -fd.length / 2.0;
    const double oppGoalX = fd.length / 2.0;
    const int rank = brain->data->tmMyCostRank;

    // Recompute cost ranks among strikers so the goalkeeper cannot occupy a support slot.
    // Rank 0 attacks, ranks 1 and 2 support, and rank 3 covers midfield.
    int strikerCostRank = 0;
    const int selfIdx = brain->config->playerId - 1;
    for (int i = 0; i < HL_MAX_NUM_PLAYERS; ++i) {
        if (i == selfIdx) {
            continue;
        }
        const auto &status = brain->data->tmStatus[i];
        if (status.isAlive
            && status.role == "striker"
            && status.cost < brain->data->tmMyCost) {
            ++strikerCostRank;
        }
    }
    const bool aggressiveAssist =
        brain->data->liveCount >= 3 && ballPos.x > 0.0;

    // On our corners and goal kicks, rank 0 uses the chase or kick branch in StrikerDecide.
    // Other players face the ball and move only to clear the lane.
    const bool isCornerOrGoalKickAttack =
        brain->data->isFreekickKickingOff
        && (brain->data->realGameSubState == "CORNER_KICK"
            || brain->data->realGameSubState == "GOAL_KICK");

    auto calcBlockLineY = [&](double targetX) {
        const double denom = ballPos.x - ownGoalX;
        if (fabs(denom) < 1e-6) {
            return 0.0;
        }
        return ballPos.y * (targetX - ownGoalX) / denom;
    };

    if (isCornerOrGoalKickAttack) {
        targetPose = calcSetPlayStandPose(brain, robotPose, ballPos);
        log(format("corner/goal kick stand, rank=%d", rank));
    } else if (aggressiveAssist) {
        if (strikerCostRank <= 2) {
            // Stagger the first two supporting strikers in the opposing half.
            const bool firstSupport = strikerCostRank <= 1;
            targetPose.x = max(
                firstSupport ? 0.8 : 0.5,
                ballPos.x - (firstSupport ? 2.0 : 3.5));
            targetPose.y = calcBlockLineY(targetPose.x)
                + (firstSupport ? 1.5 : -1.5);
            log(format(
                "aggressive support: strikerCostRank=%d target=(%.2f, %.2f)",
                strikerCostRank,
                targetPose.x,
                targetPose.y));
        } else {
            // Keep the last striker near midfield to prevent an all-out attack.
            targetPose.x = min(-0.5, ballPos.x - 4.0);
            targetPose.y = calcBlockLineY(targetPose.x);
            log(format(
                "midfield cover: strikerCostRank=%d target=(%.2f, %.2f)",
                strikerCostRank,
                targetPose.x,
                targetPose.y));
        }
    // Rank 0 may briefly remain in Assist during a role change. Use the rank 1 fallback.
    } else if (brain->data->tmMyCostRank == 0) {
        // Keep a defensive target even if no teammate is available.
        // This can happen when a teammate is penalized during Assist.
        targetPose.x = ballPos.x - 2.0;
        targetPose.x = max(targetPose.x, - fd.length / 2.0 + distToGoalline); // Maintain clearance from our goal line.
        targetPose.y = ballPos.y * (targetPose.x + fd.length / 2.0) / (ballPos.x + fd.length / 2.0); // Block the line between the ball and our goal.
        log("tmMyCostRank == 0, using default assist position");
    } else if (brain->data->tmMyCostRank == 1) {
        targetPose.x = ballPos.x - 2.0;
        targetPose.x = max(targetPose.x, - fd.length / 2.0 + distToGoalline); // Maintain clearance from our goal line.
        targetPose.y = ballPos.y * (targetPose.x + fd.length / 2.0) / (ballPos.x + fd.length / 2.0); // Block the line between the ball and our goal.
    } else if (brain->data->tmMyCostRank == 2) {  // TODO Exclude the goalkeeper when ranking defensive support players.
        // targetPose.x = ballPos.x - 2.0;
        targetPose.x = -fd.length / 2.0 + fd.penaltyAreaLength + 1;
        if (targetPose.x > ballPos.x) targetPose.x = ballPos.x - 1.0;
        targetPose.y = ballPos.y * (targetPose.x + fd.length / 2.0) / (ballPos.x + fd.length / 2.0); // Block the line between the ball and our goal.
    } else if (brain->data->tmMyCostRank == 3) {
        targetPose.x = -fd.length / 2.0 + fd.penaltyAreaLength;
        if (targetPose.x > ballPos.x) targetPose.x = ballPos.x - 0.5;
        targetPose.y = ballPos.y * (targetPose.x + fd.length / 2.0) / (ballPos.x + fd.length / 2.0); // Block the line between the ball and our goal.
    } else {
        // Use the default defensive position for ranks 4 and above.
        targetPose.x = -fd.length / 2.0 + fd.penaltyDist;
        if (targetPose.x > ballPos.x) targetPose.x = ballPos.x - 0.5;
        targetPose.y = ballPos.y * (targetPose.x + fd.length / 2.0) / (ballPos.x + fd.length / 2.0);
        log(format("tmMyCostRank = %d, using fallback position", brain->data->tmMyCostRank));
    }

    if (isCornerOrGoalKickAttack) {
        // During corners and goal kicks, support players may hold near their goal line without defensive clipping.
        targetPose.x = cap(targetPose.x, oppGoalX - 0.3, ownGoalX + 0.3);
        targetPose.y = cap(targetPose.y, fd.width / 2.0 - 0.3, -fd.width / 2.0 + 0.3);
    } else {
        // Keep support targets in bounds and clear of the far end of the opposing penalty area.
        targetPose.x = cap(targetPose.x, oppGoalX - fd.penaltyAreaLength - 0.2, ownGoalX + distToGoalline);
        targetPose.y = cap(targetPose.y, fd.width / 2.0 - 0.7, -fd.width / 2.0 + 0.7);
    }

    double dist = norm(targetPose.x - robotPose.x, targetPose.y - robotPose.y);
    if ( // Check arrival tolerances.
        dist < distTolerance
        && fabs(brain->data->ball.yawToRobot) < thetaTolerance
    ) {
        brain->client->setVelocity(0, 0, 0);
        return NodeStatus::SUCCESS;
    }

    double vx, vy, vtheta;
    auto targetPose_r = brain->data->field2robot(targetPose);
    double targetDir = atan2(targetPose_r.y, targetPose_r.x);
    double distToObstacle = brain->distToObstacle(targetDir);

    bool avoidObstacle;
    brain->get_parameter("obstacle_avoidance.avoid_during_chase", avoidObstacle);
    double oaSafeDist;
    brain->get_parameter("obstacle_avoidance.chase_ao_safe_dist", oaSafeDist);

    if (avoidObstacle && distToObstacle < oaSafeDist) {
        log("avoid obstacle");
        auto avoidDir = brain->calcAvoidDir(targetDir, oaSafeDist);
        const double speed = 0.5;
        vx = speed * cos(avoidDir);
        vy = speed * sin(avoidDir);
        vtheta = brain->data->ball.yawToRobot;
    } else {
        vx = targetPose_r.x;
        vy = targetPose_r.y;
        vtheta = brain->data->ball.yawToRobot * 2.0; // Higher gain turns toward the ball faster.
    }


    double vxLimit, vyLimit;
    getInput("vx_limit", vxLimit);
    getInput("vy_limit", vyLimit);
    vx = cap(vx, vxLimit, -0.25);     // Limit reverse speed to 0.25 m/s.
    vy = cap(vy, vyLimit, -vyLimit);     // Limit lateral speed.


    if (isCornerOrGoalKickAttack)
        velocity_limits::apply(vx, vy, vtheta, velocity_limits::kSetPlay);
    if (avoidObstacle && distToObstacle < oaSafeDist)
        velocity_limits::apply(vx, vy, vtheta, velocity_limits::kAvoidance);
    brain->client->setVelocity(vx, vy, vtheta, false, false, false);
    return NodeStatus::SUCCESS;
}

NodeStatus KickoffStand::tick()
{
    if (!kickoffTacticalPhase(brain) &&
        !(brain->data->openingPassHolding && brain->data->kickoffTargetValid)) {
        brain->client->setVelocity(0, 0, 0);
        return NodeStatus::SUCCESS;
    }

    double distTolerance, thetaTolerance, vxLimit, vyLimit, holdVthetaLimit;
    getInput("dist_tolerance", distTolerance);
    getInput("theta_tolerance", thetaTolerance);
    getInput("vx_limit", vxLimit);
    getInput("vy_limit", vyLimit);
    getInput("hold_vtheta_limit", holdVthetaLimit);
    if (brain->data->kickoffTargetValid) {
        const auto& p = brain->data->kickoffTarget;
        brain->client->moveToPoseOnField(p.x,p.y,p.theta,2.,.7,vxLimit,vyLimit,
            holdVthetaLimit,distTolerance,distTolerance,thetaTolerance,true);
        return NodeStatus::SUCCESS;
    }

    const auto fd = brain->config->fieldDimensions;
    const int rank = kickoffGroupRank(brain);
    const bool ownKickoff = brain->tree->getEntry<bool>("gc_is_kickoff_side");
    const bool ballLocationKnown =
        brain->tree->getEntry<bool>("ball_location_known") ||
        brain->tree->getEntry<bool>("tm_ball_pos_reliable");
    const auto ballPos = ballLocationKnown
        ? brain->data->ball.posToField
        : Point{0.0, 0.0, 0.0};
    const double ownGoalX = -fd.length / 2.0;
    const double oppGoalX = fd.length / 2.0;
    Pose2D targetPose{0.0, 0.0, 0.0};

    if (rank >= 2) {
        // Split the defensive group across the front of our penalty area.
        targetPose.x = ownGoalX + fd.penaltyAreaLength + 0.4;
        targetPose.y = rank == 2 ? 1.5 : -1.5;
    } else if (rank == 0) {
        // First attacker waits about 2 m beyond midfield.
        targetPose.x = fd.circleRadius + 2.0;
        targetPose.y = 0.0;
    } else {
        // Second attacker waits near their goal area on our kickoff or their penalty area on theirs.
        const double areaLength = ownKickoff ? fd.goalAreaLength : fd.penaltyAreaLength;
        targetPose.x = oppGoalX - areaLength - 0.5;
        targetPose.y = 0.0;
    }

    targetPose.x = cap(targetPose.x, oppGoalX - 0.5, ownGoalX + 0.5);
    targetPose.y = cap(targetPose.y, fd.width / 2.0 - 0.8, -fd.width / 2.0 + 0.8);
    targetPose.theta = atan2(ballPos.y - targetPose.y, ballPos.x - targetPose.x);

    const auto robotPose = brain->data->robotPoseToField;
    const double dist = norm(targetPose.x - robotPose.x, targetPose.y - robotPose.y);
    if (dist <= distTolerance) {
        // Turn in place after arriving. Localization and CamFindAndTrackBall run earlier
        // in the same tick, so turning improves coverage for both.
        holdVthetaLimit = std::clamp(
            holdVthetaLimit,
            -brain->config->vthetaLimit,
            brain->config->vthetaLimit);
        if (fabs(holdVthetaLimit) < 1e-3) {
            holdVthetaLimit = std::min(0.6, brain->config->vthetaLimit);
        }
        const double spinDirection = brain->config->playerId % 2 == 0 ? -1.0 : 1.0;
        brain->client->setVelocity(
            0.0, 0.0, spinDirection * holdVthetaLimit,
            false, false, false);
        return NodeStatus::SUCCESS;
    }

    brain->client->moveToPoseOnField2(
        targetPose.x, targetPose.y, targetPose.theta,
        1.0, 0.4, vxLimit, vyLimit, 1.2,
        distTolerance / 1.5, distTolerance / 1.5, thetaTolerance, true);
    return NodeStatus::SUCCESS;
}

NodeStatus GoToReadyPosition::tick()
{
    double distTolerance, thetaTolerance;
    getInput("dist_tolerance", distTolerance);
    getInput("theta_tolerance", thetaTolerance);
    string role = brain->tree->getEntry<string>("player_role");
    const string gameState = brain->tree->getEntry<string>("gc_game_state");
    bool isKickoff = brain->tree->getEntry<bool>("gc_is_kickoff_side");
    auto fd = brain->config->fieldDimensions;

    // default values, override with different conditions
    double tx = 0, ty = 0, ttheta = 0;
    double longRangeThreshold = 1.0;
    double turnThreshold = 0.4;
    double vxLimit, vyLimit;
    getInput("vx_limit", vxLimit);
    getInput("vy_limit", vyLimit);
    if (brain->distToBorder() > - 1.0) { // near border
        vxLimit = 0.6;
        vyLimit = 0.4;
    }
    double vthetaLimit = getInput<double>("vtheta_limit").value();
    bool avoidObstacle = true;

    if (_lastGameState != gameState && gameState == "READY") {
        _positionLocked = false;
        _lockedTargetValid = false;
    }
    _lastGameState = gameState;

    // Latch arrival in READY to suppress corrections caused by localization noise.
    // Resume walking only when the robot drifts appreciably from the target.
    if (gameState != "READY") {
        _positionLocked = false;
        _lockedTargetValid = false;
    }

    if (role == "striker") {
        int strikerRank = brain->data->myStrikerIDRank;
        if (gameState == "READY") {
            strikerRank = 0;
            const int goalieId = brain->data->activeGoaliePlayerId > 0
                ? brain->data->activeGoaliePlayerId
                : brain->data->goalkeeperPlayerId;
            for (int id = 1; id < brain->config->playerId; ++id) {
                if (id != goalieId && id <= brain->config->numOfPlayers) ++strikerRank;
            }
            strikerRank = std::clamp(strikerRank, 0, 3);
        }
        if (strikerRank == 0) {
            tx = isKickoff ? - fd.circleRadius : - fd.circleRadius * 2;
            ty = 0.0;
        } else if (strikerRank == 1) {
            tx = isKickoff ? - fd.circleRadius : - fd.circleRadius * 2;
            ty = -1.5;
        } else if (strikerRank == 2) {
            //tx = - fd.length / 2.0 + fd.penaltyDist;
            //ty = fd.goalAreaWidth / 2.0;
            tx = - fd.length / 2.0 + fd.penaltyAreaLength;
            ty = fd.circleRadius;
        } else if (strikerRank == 3) {
            tx = - fd.length / 2.0 + fd.penaltyDist;
            ty = - fd.circleRadius - 1.0;
            //ty = - fd.goalAreaWidth / 2.0;
        }
    } else if (role == "goal_keeper") {
        // Match the GoalieIdleHome depth of about 1 m in front of the goal line during PLAY.
        tx = -fd.length / 2.0 + fd.goalAreaLength / 2.0;
        ty = 0;
        ttheta = 0;
    }

    if (gameState == "READY" && brain->data->kickoffTargetValid) {
        const auto& p = brain->data->kickoffTarget;
        tx=p.x; ty=p.y; ttheta=p.theta;
        if (brain->data->openingPassTakerPose) {
            distTolerance=.15;
            thetaTolerance=.16;
            vxLimit=std::min(vxLimit,.80);
            vyLimit=std::min(vyLimit,.52);
        }
    }
    const Pose2D targetPose{tx, ty, ttheta};
    const auto robotPose = brain->data->robotPoseToField;
    const double targetDistance = norm(targetPose.x - robotPose.x, targetPose.y - robotPose.y);
    const double targetThetaError = fabs(toPInPI(targetPose.theta - robotPose.theta));

    // Clear the arrival latch when a change in role or kickoff team moves the target.
    if (!_lockedTargetValid
        || norm(targetPose.x - _lockedTargetPose.x, targetPose.y - _lockedTargetPose.y) > 0.05
        || fabs(toPInPI(targetPose.theta - _lockedTargetPose.theta)) > 0.05) {
        _lockedTargetPose = targetPose;
        _lockedTargetValid = true;
        _positionLocked = false;
    }

    const double unlockDistance = std::max(distTolerance + 0.25, distTolerance * 1.5);
    const double unlockTheta = std::max(thetaTolerance + 0.10, thetaTolerance * 1.5);
    if (_positionLocked) {
        if (targetDistance <= unlockDistance && targetThetaError <= unlockTheta) {
            brain->client->setVelocity(0, 0, 0);
            return NodeStatus::SUCCESS;
        }
        _positionLocked = false;
    }

    if (targetDistance <= distTolerance && targetThetaError <= thetaTolerance) {
        _positionLocked = true;
        brain->client->setVelocity(0, 0, 0);
        return NodeStatus::SUCCESS;
    }

    brain->client->moveToPoseOnField2(tx, ty, ttheta, longRangeThreshold, turnThreshold, vxLimit, vyLimit, vthetaLimit, distTolerance / 1.5, distTolerance / 1.5, thetaTolerance, avoidObstacle);
    return NodeStatus::SUCCESS;
}
