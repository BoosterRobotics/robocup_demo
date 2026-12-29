// Outfield decisions and kick targets consumed by action nodes.

#include "brain.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include "brain_tree_detail.h"
#include "utils/kick_geometry.h"
#include "utils/math.h"
#include "utils/print.h"

using namespace std;
using namespace BT;

using brain_tree_detail::coordinatedWalkingKick;
using brain_tree_detail::walkingKickCanStart;
using brain_tree_detail::kickoffGroupRank;
using brain_tree_detail::kickoffTacticalPhase;
using brain_tree_detail::visualKickBallUsable;
using brain_tree_detail::visualKickNearUsableBall;

namespace
{
bool kickoffBallInOpponentHalf(Brain *brain, bool ballKnown)
{
    // Keep the previous half during a brief loss or a stop at midfield to avoid swapping duties.
    constexpr double HALF_HYSTERESIS = 0.5;
    auto& half = brain->data->kickoffBallHalf;
    if (ballKnown) {
        const double x = brain->data->ball.posToField.x;
        if (x > HALF_HYSTERESIS) half = 1;
        else if (x < -HALF_HYSTERESIS) half = -1;
    }
    return half != 0 ? half > 0 : brain->tree->getEntry<bool>("gc_is_kickoff_side");
}
} // namespace

NodeStatus CalcKickDir::tick()
{
    if (!brain->tree->getEntry<bool>("ball_location_known") &&
        !brain->tree->getEntry<bool>("tm_ball_pos_reliable")) {
        return NodeStatus::SUCCESS;
    }

    const auto& bPos = brain->data->ball.posToField;
    const auto& fd = brain->config->fieldDimensions;
    const double goalLineX = fd.length / 2.0;
    if (brain->get_parameter("strategy.team_play.enable").as_bool() &&
        brain->tree->getEntry<bool>("penalty_kick_active") &&
        !brain->tree->getEntry<bool>("penalty_kick_defending")) {
        // Hold the selected side once approaching the ball with the kick policy.
        if (brain->data->tmImInVisualKick) return NodeStatus::SUCCESS;
        // Aim away from a visible keeper while keeping ample post clearance.
        double keeperY = 0.;
        for (const auto& robot : brain->data->getRobots())
            if (robot.posToField.x > goalLineX-.85 && std::abs(robot.posToField.y) < .5*fd.goalWidth)
                keeperY = robot.posToField.y;
        const double targetY = (keeperY >= 0. ? -1. : 1.) * fd.goalWidth*.24;
        brain->data->kickDir = std::atan2(targetY-bPos.y,goalLineX-bPos.x);
        brain->data->kickType = "shoot";
        return NodeStatus::SUCCESS;
    }
    if (brain->data->teamOutletSide && brain->data->tmImLead &&
        brain->client->usesBHuman() && brain->client->kickSpeedSupported() &&
        bPos.x < goalLineX-3.) {
        const double x = std::min(goalLineX-1.,bPos.x+3.5);
        const double y = fd.width*.24 * brain->data->teamOutletSide;
        brain->data->kickDir = std::atan2(y-bPos.y,x-bPos.x);
        brain->data->kickType = "pass";
        return NodeStatus::SUCCESS;
    }

    const auto narrowGoalAngle = [&]() {
        double crossThreshold;
        getInput("cross_threshold", crossThreshold);
        if (brain->data->kickType == "cross") crossThreshold += 0.1; // Prevent oscillation.
        const auto angles = brain->getGoalPostAngles(0.0);
        return kick_geometry::minorArcWidth(angles[0], angles[1]) < crossThreshold;
    };
    const bool rated = brain->data->shotTargetValid && !brain->data->isKickingOff &&
        !brain->data->isFreekickKickingOff && !brain->data->isOpponentKickingOff;
    const double shootDir = rated ?
        std::atan2(brain->data->shotTarget.y-bPos.y,brain->data->shotTarget.x-bPos.x) :
        kick_geometry::directionToOpponentGoal(bPos.x,bPos.y,goalLineX);
    string nextKickType = "shoot";
    double nextKickDir = shootDir;
    auto color = 0x00FF00FF;

    if (brain->data->restartKind==set_play::Kind::goalKick &&
        !brain->get_parameter("strategy.team_play.allow_goal_kick_shot").as_bool()) {
        // Legacy (uncoordinated) attack also clears toward the wing.
        nextKickType="cross";
        nextKickDir=std::atan2(std::copysign(.36*fd.width,bPos.y)-bPos.y,3.);
    }
    else if (
        brain->data->realGameSubState == "CORNER_KICK"
        && brain->data->isFreekickKickingOff
    ) {
        // Aim our corner kick toward the center circle.
        nextKickType = "cross";
        color = 0xFF00FFFF;
        nextKickDir = kick_geometry::directionToTarget(
            bPos.x, bPos.y, 0.0, 0.0, shootDir);
    }
    else if (bPos.x > fd.circleRadius && narrowGoalAngle()) {
        nextKickType = "cross";
        color = 0xFF00FFFF;
        nextKickDir = kick_geometry::directionToTarget(
            bPos.x, bPos.y, goalLineX - fd.penaltyDist / 2.0, 0.0, shootDir);
    }
    else if (
        brain->data->isFreekickKickingOff
        && brain->isPrimaryStriker()
        && !brain->data->isDirectShoot
        && (bPos.x < fd.length/2.0 - fd.goalAreaWidth && bPos.x > -fd.length/2.0 + fd.penaltyAreaWidth)
    ) {
        // Decide whether to cross at kickoff.
        nextKickType = "cross";
        color = 0xFF00FFFF;
        // Advance central free kicks toward goal and pass inward from the touchline.
        nextKickDir = kick_geometry::directionForIndirectSetPlay(
            bPos.x, bPos.y, goalLineX, fd.width);
    }
    else if (brain->isDefensing()) {
        nextKickType = "block";
        color = 0xFFFF00FF;
        nextKickDir = kick_geometry::directionToTarget(
            -fd.length / 2.0, 0.0, bPos.x, bPos.y, shootDir);
    }

    brain->data->kickType = nextKickType;
    brain->data->kickDir = kick_geometry::normalizeAngle(nextKickDir);

    if (!brain->log->visualDue("field/kick_dir")) return NodeStatus::SUCCESS;
    brain->log->setTimeNow();
    brain->log->log(
        "field/kick_dir",
        rerun::Arrows2D::from_vectors({{10 * cos(brain->data->kickDir), -10 * sin(brain->data->kickDir)}})
            .with_origins({{brain->data->ball.posToField.x, -brain->data->ball.posToField.y}})
            .with_colors({color})
            .with_radii(0.01)
            .with_draw_order(31)
    );

    return NodeStatus::SUCCESS;
}

namespace
{
string walkingKickDecision(Brain* brain)
{
    const auto& d = *brain->data;
    const bool otherTaker = brain->config->playerId != d.kickoffTaker;
    if (d.openingPassHolding)
        return otherTaker && d.kickoffTargetValid ? "kickoff_hold" : "position_role";
    if (d.passDeparted || d.yieldingPassLane) return "position_role";
    if (walkingKickCanStart(brain)) return "auto_visual_kick";
    if (d.tmImLead && d.interceptRollingBall) return "intercept_rolling_ball";
    if (d.tmImLead && brain_tree_detail::walkingKickDuelBlock(brain)) return "duel_block";
    if (d.isKickingOff && d.kickoffTaker > 0 && otherTaker) return "kickoff_hold";
    if (d.observeTeamBall) return "observe_team_ball";
    if (d.supportTargetValid) return "position_role";
    return d.tmImLead && brain->tree->getEntry<bool>("ball_location_known") ? "observe_team_ball" : "find";
}

bool canPowerShoot(Brain* brain)
{
    if (!brain->get_parameter("strategy.power_shoot.enable").as_bool()) return false;
    if (brain->data->isFreekickKickingOff &&
        !brain->get_parameter("strategy.power_shoot.use_for_kickoff").as_bool()) return false;
    const auto& pos = brain->data->ball.posToRobot;
    return pos.x > brain->get_parameter("strategy.power_shoot.xmin").as_double() &&
           pos.x < brain->get_parameter("strategy.power_shoot.xmax").as_double() &&
           pos.y > brain->get_parameter("strategy.power_shoot.ymin").as_double() &&
           pos.y < brain->get_parameter("strategy.power_shoot.ymax").as_double();
}

void logStrikerDecision(Brain* brain, const string& decision)
{
    if (!brain->log->enabled()) return;
    brain->log->setTimeNow();
    brain->log->logState("event/striker_decision", decision, rerun::TextLog("Decision: " + decision));
}

void logNearWalkingKick(Brain* brain, const std::string& action)
{
    const auto& d=*brain->data;
    if (!std::isfinite(d.ball.range) || d.ball.range>.85 ||
        !brain->tree->getEntry<bool>("ball_location_known")) return;
    const auto owner=brain->tree->getEntry<bool>("is_lead");
    RCLCPP_INFO_THROTTLE(brain->get_logger(),*brain->get_clock(),350,
        "walking_kick_near action=%s owner=%d range=%.2f seen_ms=%.0f ready=%d usable=%d target=%d receive=%d yield=%d departed=%d intercept=%d opponent_kickoff=%d",
        action.c_str(),owner,d.ball.range,brain->msecsSince(d.ball.timePoint),brain->client->motionReady(),
        brain->bhumanBallUsable(),d.passReady || d.shotTargetValid || d.isKickingOff,d.receiveActive,
        d.yieldingPassLane,d.passDeparted,d.interceptRollingBall,d.isOpponentKickingOff);
}
} // namespace

NodeStatus StrikerDecide::tick() {
    if (brain->data->strikerVisualKickSession) {
        // Entry tests choose when to start. The running action owns the
        // stop decision, including a completed pass or loss of the ball.
        setOutput("decision_out", std::string("auto_visual_kick"));
        return NodeStatus::SUCCESS;
    }
    if (coordinatedWalkingKick(brain)) {
        const string decision = walkingKickDecision(brain);
        setOutput("decision_out", decision);
        logNearWalkingKick(brain, decision);
        logStrikerDecision(brain, decision);
        return NodeStatus::SUCCESS;
    }

    const bool usesBHuman = brain->client->usesBHuman();
    const bool coolingDown = usesBHuman &&
        brain->get_clock()->now().seconds() < brain->data->strikerVisualRetryAfter;
    const bool enableAutoVisualKick = brain->get_parameter("strategy.enable_auto_visual_kick").as_bool() &&
        !coolingDown && (!usesBHuman || (brain->client->motionReady() && visualKickBallUsable(brain, false)));

    const bool kickoffPhase = kickoffTacticalPhase(brain);
    const bool kickoffBallKnown =
        brain->tree->getEntry<bool>("ball_location_known") ||
        brain->tree->getEntry<bool>("tm_ball_pos_reliable");
    const bool ballInOpponentHalf = kickoffBallInOpponentHalf(brain, kickoffBallKnown);
    const int kickoffRank = kickoffGroupRank(brain);
    const bool assignedOpponentHalf = kickoffRank >= 0 && kickoffRank < 2;
    const bool ownKickoffPlan = brain->data->isKickingOff && brain->data->kickoffTaker > 0;
    const bool kickoffAttack = kickoffPhase && (ownKickoffPlan ?
        brain->config->playerId == brain->data->kickoffTaker : assignedOpponentHalf == ballInOpponentHalf);
    const bool kickoffHold = kickoffPhase && !kickoffAttack;

    // No strategy calculation below may consume a placeholder ball. During a
    // kickoff we can still choose the latched stand group without a live ball.
    if (!kickoffBallKnown) {
        const string newDecision = kickoffHold ? "kickoff_hold" :
            brain->data->supportTargetValid ? "position_role" : "find";
        const auto color = kickoffHold ? 0x00AAFFFF : 0xFFFFFFFF;
        brain->data->tmImInVisualKick = false;
        hasLastDeltaDir = false;
        setOutput("decision_out", newDecision);
        logStrikerDecision(brain, newDecision);
        if (kickoffHold && brain->log->debugDue("debug/striker_decide")) {
            brain->log->log("debug/striker_decide", rerun::TextLog(format(
                "kickoff stand without current ball: groupRank=%d ballHalf=%s",
                kickoffRank, ballInOpponentHalf ? "opponent" : "own")));
        }
        if (brain->log->visualDue("tree/Decide")) {
            brain->log->logToScreen("tree/Decide", "Decision: " + newDecision + " (ball position unavailable)", color);
        }
        if (brain->log->visualDue("tree/value_threat")) {
            brain->log->logToScreen("tree/value_threat", "Threat Level: unavailable, Kick Value: unavailable",
                                    0xFFFFFFFF, 60);
        }
        return NodeStatus::SUCCESS;
    }

    const auto& ball = brain->data->ball;
    const auto& fd = brain->config->fieldDimensions;
    const double ballRange = ball.range;
    const double ballYaw = ball.yawToRobot;
    const double kickDir = brain->data->kickDir;
    const double dir_rb_f = brain->data->robotBallAngleToField;

    // Share the post angles between kicking and heading diagnostics. Keep the wider margin for narrow angles.
    auto goalAngles = brain->getGoalPostAngles(0.3);
    if (kick_geometry::minorArcWidth(goalAngles[0], goalAngles[1]) < M_PI / 3 * 2)
        goalAngles = brain->getGoalPostAngles(0.5);
    const bool angleGoodForKick = kick_geometry::isAngleWithinMinorArc(dir_rb_f, goalAngles[0], goalAngles[1]);
    const bool powerShootPossible = angleGoodForKick && canPowerShoot(brain);
    const bool avoidKick = brain->get_parameter("obstacle_avoidance.avoid_during_kick").as_bool() &&
        brain->data->robotPoseToField.x < fd.length / 2 - fd.goalAreaLength &&
        brain->distToObstacle(ballYaw) < brain->get_parameter("obstacle_avoidance.kick_ao_safe_dist").as_double();

    // Check whether the heading crossed KickDir.
    const double deltaDir = toPInPI(kickDir - dir_rb_f);
    const double maxDirectionError = std::clamp(
        brain->get_parameter("strategy.auto_visual_kick_max_direction_error").as_double(), 0.05, M_PI);
    const bool visualKickDirectionReady = fabs(deltaDir) <= maxDirectionError;
    auto now = brain->get_clock()->now();
    const double dt = hasLastDeltaDir
        ? brain->msecsSince(timeLastTick)
        : std::numeric_limits<double>::infinity();
    const bool previousSampleIsRecent = hasLastDeltaDir &&
        dt >= 0.0 && dt < 100.0;
    bool reachedKickDir =
        previousSampleIsRecent &&
        deltaDir * lastDeltaDir <= 0 &&
        fabs(deltaDir) < M_PI / 6;
    reachedKickDir = reachedKickDir || fabs(deltaDir) < 0.1;
    timeLastTick = now;
    lastDeltaDir = deltaDir;
    hasLastDeltaDir = true;

    double chaseRangeThreshold;
    getInput("chase_threshold", chaseRangeThreshold);
    string lastDecision;
    getInput("decision_in", lastDecision);
    const bool ballOut = brain->tree->getEntry<bool>("ball_out");
    const double minKickX = fd.length / 2 - 14.3;
    string newDecision;
    auto color = 0xFFFFFFFF; // for log
    const bool teamPositioning = brain->tree->getEntry<bool>("team_play_enabled") && !kickoffPhase &&
        !brain->data->isFreekickKickingOff;
    const bool nearBallVisualKick =
        enableAutoVisualKick && (!teamPositioning || brain->data->tmImLead) &&
        (!ownKickoffPlan || kickoffAttack) &&
        !ballOut &&
        (visualKickDirectionReady || (teamPositioning && usesBHuman &&
            brain->data->shotTargetValid)) &&
        visualKickNearUsableBall(brain);

    const bool coordinatedKick=teamPositioning && usesBHuman &&
        brain->client->kickSpeedSupported() && brain->data->tmImLead && enableAutoVisualKick &&
        !ballOut && ballRange<2.6;
    if (brain->data->passDeparted) {
        newDecision = "position_role";
    } else if (brain->data->observeTeamBall && !brain->data->tmImLead) {
        newDecision = "observe_team_ball";
    } else if (brain->data->receiveClaim && brain->data->tmImLead && enableAutoVisualKick &&
               !ballOut && visualKickNearUsableBall(brain,.92) &&
               (usesBHuman || visualKickDirectionReady)) {
        newDecision = "auto_visual_kick";
    }
    else if (brain->data->supportTargetValid && !brain->data->tmImLead) {
        newDecision = "position_role";
    }
    else if (coordinatedKick || nearBallVisualKick || (enableAutoVisualKick && brain->data->passReady && visualKickBallUsable(brain, false)))
    {
        newDecision = "auto_visual_kick";
        color = 0xFF00FFFF;
    }
    else if (kickoffHold)
    {
        // Park the two off-ball strikers at their assigned points while the parent tree tracks the ball.
        newDecision = "kickoff_hold";
        color = 0x00AAFFFF;
    }
    else if (
        enableAutoVisualKick &&
        brain->data->tmImLead &&
        (teamPositioning || brain->data->tmMyCostRank == 0) &&
        !ballOut &&
        !brain->data->lose_ball &&
        !powerShootPossible &&
        brain->data->tmMyCost < 7.0 &&
        ballRange < brain->get_parameter("strategy.auto_visual_kick_enable_dist_max").as_double() &&
        ballRange > brain->get_parameter("strategy.auto_visual_kick_enable_dist_min").as_double() &&
        fabs(ballYaw) < brain->get_parameter("strategy.auto_visual_kick_enable_angle").as_double() * 1.3 &&
        visualKickDirectionReady &&
        ball.posToField.x > minKickX &&
        fabs(ball.posToField.y) < 5.0 &&
        brain->data->robotPoseToField.x > minKickX &&
        fabs(brain->data->robotPoseToField.y) < 5.0
    ) {
        newDecision = "auto_visual_kick";
        color = 0xFF00FFFF;
    } else if (!brain->data->tmImLead && !kickoffAttack) {
        newDecision = teamPositioning ? "position_role" : "assist";
        color = 0x00FFFFFF;
    }
    else if (ballRange > chaseRangeThreshold * (lastDecision == "chase" ? 0.9 : 1.0))
    {
        newDecision = "chase";
        color = 0x0000FFFF;
    }
    else if (
        !coolingDown &&
        (
            (angleGoodForKick && !brain->data->isFreekickKickingOff)
            || reachedKickDir
        )
        && !avoidKick
        && brain->data->ballDetected
        && fabs(ballYaw) < brain->get_parameter("strategy.kick_theta_range").as_double()
        && ballRange < brain->get_parameter("strategy.kick_range").as_double()
    )
    {
        if (brain->data->kickType == "cross") newDecision = "cross";
        else if (powerShootPossible) newDecision = "power_kick";
        else { // kickType == kick
            newDecision = "kick";
        }
        color = 0x00FF00FF;
        brain->data->isFreekickKickingOff = false; // Entering the kick action ends the restart phase.
    }
    else
    {
        newDecision = "adjust";
        color = 0xFFFF00FF;
    }

    if (newDecision != "auto_visual_kick") {
        brain->data->tmImInVisualKick = false;
    }

    setOutput("decision_out", newDecision);
    logStrikerDecision(brain, newDecision);
    if (brain->log->debugDue("debug/striker_decide")) {
        brain->log->log("debug/striker_decide", rerun::TextLog(format(
            "decision=%s ball=(%.2f,%.2f) deltaDir=%.2f visualDirReady=%d powerShootPossible=%d groupRank=%d ballHalf=%s",
            newDecision.c_str(), ball.posToRobot.x, ball.posToRobot.y, deltaDir,
            visualKickDirectionReady, powerShootPossible, kickoffRank, ballInOpponentHalf ? "opponent" : "own")));
    }
    if (brain->log->visualDue("tree/Decide")) {
        const bool angleGoodForShoot = kick_geometry::isAngleWithinMinorArc(
            brain->data->robotPoseToField.theta, goalAngles[0], goalAngles[1]);
        brain->log->logToScreen("tree/Decide", format(
            "Decision: %s ballrange: %.2f ballyaw: %.2f kickDir: %.2f rbDir: %.2f angleGoodForKick: %d angleGoodForShoot: %d lead: %d",
            newDecision.c_str(), ballRange, ballYaw, kickDir, dir_rb_f, angleGoodForKick, angleGoodForShoot, brain->data->tmImLead),
            color);
    }
    if (brain->log->visualDue("tree/value_threat")) {
        const double kickValue = brain->kickValue(dir_rb_f);
        const double threatLevel = brain->threatLevel();
        const auto threatColor = threatLevel >= 2.0 ? 0xFF0000FF : threatLevel >= 1.0 ? 0xFFCC00FF : 0xFFFFFFFF;
        brain->log->logToScreen("tree/value_threat",
            format("Threat Level: %.1f, Kick Value: %.1f", threatLevel, kickValue), threatColor, 60);
    }
    return NodeStatus::SUCCESS;
}

NodeStatus RoleSwitchIfNeeded::tick()
{
    int aliveCount = 0;
    for (int i = 0; i < HL_MAX_NUM_PLAYERS; i++)
    {
        if (brain->data->penalty[i] == PENALTY_NONE)
            aliveCount++;
    }

    string oldRole = brain->tree->getEntry<string>("player_role");
    string newRole = oldRole;
    /**
     * When short-handed, assign each unpenalized player to attack.
     */
    if ((aliveCount < brain->config->numOfPlayers) && brain->data->penalty[brain->config->playerId - 1] == PENALTY_NONE)
    {
        brain->tree->setEntry<string>("player_role", "striker");
        newRole = "striker";
    }
    else if (aliveCount == brain->config->numOfPlayers - 1) {
        brain->tree->setEntry<string>("player_role", "goal_keeper");
        newRole = "goal_keeper";
    }

    if (brain->tree->getEntry<string>("gc_game_state") == "INITIAL") {
        brain->tree->setEntry<string>("player_role", brain->config->playerRole);
        newRole = brain->config->playerRole;
    }

    if (newRole != oldRole) {
        brain->speak("Switch to " + newRole);
    }

    return NodeStatus::SUCCESS;
}
