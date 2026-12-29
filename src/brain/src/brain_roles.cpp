// Special phases, player roles, and team strategy coordination.

#include "brain.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include "utils/math.h"
#include "utils/misc.h"
#include "utils/print.h"

using namespace std;

namespace {
bool ranksAhead(double cost, int id, double otherCost, int otherId) {
    constexpr double COST_TIE_EPS = 0.05;
    return cost < otherCost - COST_TIE_EPS ||
           (std::fabs(cost - otherCost) <= COST_TIE_EPS && id < otherId);
}
} // namespace

void Brain::startOwnKickoff(const rclcpp::Time& stamp) {
    data->isKickingOff=true;
    data->isOpponentKickingOff=false;
    data->kickoffStartTime=stamp;
    ownKickoffSimStart_=useSimBallModel_ ? simTeamTime_ : -1.;
}

double Brain::ownKickoffAge() {
    // The tactical wait and the referee's kickoff window must run on the
    // same clock, even when a paced simulation falls behind wall time.
    if (useSimBallModel_ && ownKickoffSimStart_>=0. && simTeamTime_>=ownKickoffSimStart_)
        return simTeamTime_-ownKickoffSimStart_;
    return msecsSince(data->kickoffStartTime)*.001;
}

void Brain::handleSpecialStates() {

    const double KICKOFF_DURATION = 10.0;
    string gameState = tree->getEntry<string>("gc_game_state");
    bool isKickoffSide = tree->getEntry<bool>("gc_is_kickoff_side");
    string gameSubStateType = tree->getEntry<string>("gc_game_sub_state_type");
    bool isFreekickKickoffSide = tree->getEntry<bool>("gc_is_sub_state_kickoff_side");
    auto now = get_clock()->now();

    const bool normalKickoffState = gameSubStateType == "NONE";
    const bool teamPlay = get_parameter("strategy.team_play.enable").as_bool();
    if (gameState == "SET" && normalKickoffState && isKickoffSide &&
        !tree->getEntry<bool>("gc_play_stopped") && !tree->getEntry<bool>("gc_is_under_penalty")) {
        startOwnKickoff(now);
    } else if (data->isKickingOff && ownKickoffAge() > KICKOFF_DURATION) {
        data->isKickingOff = false;
    }
    // The taker of an armed pass waits for the same departure decision as
    // the kick action. A small touch can cross the centre-based cutoff.
    const bool awaitingDeparture=openingKickoff_.playing() && openingPass_.armed &&
        !openingPass_.completed && openingPass_.flightAt<0.;
    if (data->isKickingOff && gameState == "PLAY" && !awaitingDeparture &&
        teamPlay &&
        tree->getEntry<bool>("ball_location_known") &&
        msecsSince(data->ball.timePoint) < 500. &&
        std::hypot(data->ball.posToField.x,data->ball.posToField.y) > .55) {
        data->isKickingOff = false; // release the other field positions once the kickoff was taken
    }
    if (gameState == "PLAY" && gameSubStateType == "FREE_KICK"
        && isFreekickKickoffSide && !tree->getEntry<bool>("gc_play_stopped")) {
        data->isFreekickKickingOff = true;
        data->freekickKickoffStartTime = now;
    } else if (msecsSince(data->freekickKickoffStartTime) > KICKOFF_DURATION * 1000) {
        data->isFreekickKickingOff = false;
        data->isDirectShoot = false;
    }

    static int lastScore = 0;
    if (data->score > lastScore) {
        tree->setEntry<bool>("we_just_scored", true);
        lastScore = data->score;
    }
    if (gameState == "SET") {
        tree->setEntry<bool>("we_just_scored", false);
    }
}

int Brain::selectGoaliePlayerId(bool *communicationHealthy,
                                bool *stableEnough,
                                bool *usedFallback)
{
    if (communicationHealthy) *communicationHealthy = false;
    if (stableEnough) *stableEnough = false;
    if (usedFallback) *usedFallback = true;

    double freshMs = get_parameter("strategy.cooperation.goalie_comm_fresh_msecs").as_double();
    double stableMs = get_parameter("strategy.cooperation.goalie_comm_stable_msecs").as_double();
    double tieMargin = get_parameter("strategy.cooperation.goalie_distance_tie_margin").as_double();
    const bool useGcFallback = get_parameter(
        "strategy.cooperation.goalie_fallback_use_gc_goalie").as_bool();
    freshMs = std::clamp(freshMs, 400.0, 10000.0);
    stableMs = std::clamp(stableMs, 0.0, 10000.0);
    tieMargin = std::clamp(tieMargin, 0.0, 0.8);

    const int playerCount = std::clamp(config->numOfPlayers, 1, HL_MAX_NUM_PLAYERS);
    const int selfIdx = config->playerId - 1;
    auto poseUsable = [](const Pose2D &pose) {
        return std::isfinite(pose.x) && std::isfinite(pose.y);
    };
    auto distanceToGoal = [&](const Pose2D &pose) {
        return std::hypot(pose.x + config->fieldDimensions.length / 2.0, pose.y);
    };

    int eligibleCount = 0;
    int freshPoseCount = 0;
    int selected = 0;
    double selectedDistance = std::numeric_limits<double>::infinity();
    int selectedNotKicking = 0;
    double selectedNotKickingDistance = std::numeric_limits<double>::infinity();
    auto consider = [&](int id, const Pose2D &pose, bool inVisualKick) {
        const double distance = distanceToGoal(pose);
        if (distance < selectedDistance - tieMargin ||
            (std::abs(distance - selectedDistance) <= tieMargin &&
             (selected == 0 || id < selected))) {
            selected = id;
            selectedDistance = distance;
        }
        if (!inVisualKick &&
            (distance < selectedNotKickingDistance - tieMargin ||
             (std::abs(distance - selectedNotKickingDistance) <= tieMargin &&
              (selectedNotKicking == 0 || id < selectedNotKicking)))) {
            selectedNotKicking = id;
            selectedNotKickingDistance = distance;
        }
    };

    for (int i = 0; i < playerCount; ++i) {
        if (data->penalty[i] != PENALTY_NONE) continue;
        ++eligibleCount;
        if (i == selfIdx) {
            if (poseUsable(data->robotPoseToField)) {
                consider(i + 1, data->robotPoseToField, data->tmImInVisualKick);
                ++freshPoseCount;
            }
            continue;
        }
        const auto &tm = data->tmStatus[i];
        const double ageMs = tm.timeLastCom.nanoseconds() > 0
            ? msecsSince(tm.timeLastCom)
            : std::numeric_limits<double>::infinity();
        if (!tm.isAlive || !std::isfinite(ageMs) || ageMs > freshMs ||
            !poseUsable(tm.robotPoseToField)) continue;
        consider(i + 1, tm.robotPoseToField, tm.isInVisualKick);
        ++freshPoseCount;
    }
    if (selectedNotKicking > 0) selected = selectedNotKicking;

    const bool healthy = eligibleCount > 0 && freshPoseCount == eligibleCount;
    if (communicationHealthy) *communicationHealthy = healthy;
    static bool healthySinceValid = false;
    static rclcpp::Time healthySince;
    if (healthy) {
        if (!healthySinceValid) {
            healthySince = get_clock()->now();
            healthySinceValid = true;
        }
        const bool stable = msecsSince(healthySince) >= stableMs;
        if (stableEnough) *stableEnough = stable;
        if (stable && selected > 0) {
            if (usedFallback) *usedFallback = false;
            return selected;
        }
    } else {
        healthySinceValid = false;
    }

    if (useGcFallback && data->goalkeeperPlayerId >= 1 &&
        data->goalkeeperPlayerId <= playerCount &&
        data->penalty[data->goalkeeperPlayerId - 1] == PENALTY_NONE) {
        return data->goalkeeperPlayerId;
    }
    for (int i = 0; i < playerCount; ++i) {
        if (data->penalty[i] == PENALTY_NONE) return i + 1;
    }
    return 0;
}

void Brain::handleCooperation() {
    const int CMD_COOLDOWN = 2000;
    const int COM_TIMEOUT = 5000;

    int selfId = config->playerId;
    int selfIdx = selfId - 1;
    int numOfPlayers = std::clamp(config->numOfPlayers, 1, HL_MAX_NUM_PLAYERS);

    vector<int> aliveTmIdxs;
    aliveTmIdxs.reserve(numOfPlayers);

    data->tmImAlive =
        (data->penalty[selfIdx] == PENALTY_NONE)
        && tree->getEntry<bool>("odom_calibrated");
    const bool teamStrategy = get_parameter("strategy.team_play.enable").as_bool();
    if (!teamStrategy) updateCostToKick();
    if (log->enabled()) logTeammates(numOfPlayers, selfIdx);

    int myStrikerIDRank = 0;
    for (int i = 0; i < numOfPlayers; i++) {
        if (i == selfIdx) continue;

        if (
            data->penalty[i] != PENALTY_NONE
            || msecsSince(data->tmStatus[i].timeLastCom) > COM_TIMEOUT
        ) {
            data->tmStatus[i].isAlive = false;
            data->tmStatus[i].isLead = false;
            data->tmStatus[i].isInVisualKick = false;
        }

        if (data->tmStatus[i].isAlive && (!teamStrategy || data->tmStatus[i].coordination.poseValid)) {
            aliveTmIdxs.push_back(i);
            if (i < selfIdx && data->tmStatus[i].role == "striker") ++myStrikerIDRank;
            if (!log->enabled()) continue;
            log->setTimeNow();
            log->log(format("debug/tm_cost_scalar_%d", i + 1), rerun::Scalar(data->tmStatus[i].cost));
            log->log(format("debug/tm_lead_scalar_%d", i + 1), rerun::Scalar(data->tmStatus[i].isLead));
        }
    }
    if (teamStrategy) updateSharedBall(aliveTmIdxs);
    else updateLegacyTeamBall(aliveTmIdxs);

    const bool switchRole = get_parameter("strategy.cooperation.enable_role_switch").as_bool();
    static int directedGoalieId = 0;
    static rclcpp::Time directedGoalieUntil;
    bool goalieCommHealthy = false;
    bool goalieStable = false;
    bool goalieFallback = true;
    int selectedGoalieId = 0;
    if (teamStrategy) {
        // B-Human reserves the goalkeeper position for the designated player.
        // Starting a kick can change the active player, never the keeper assignment.
        const auto eligible = [&](int id) {
            return id >= 1 && id <= numOfPlayers && data->penalty[id-1] == PENALTY_NONE;
        };
        if (eligible(data->goalkeeperPlayerId)) selectedGoalieId = data->goalkeeperPlayerId;
        else for (int id = 1; id <= numOfPlayers; ++id) {
            if (eligible(id)) { selectedGoalieId = id; break; }
        }
    } else {
        bool teamVisualKickActive = data->tmImInVisualKick;
        for (int tmIdx : aliveTmIdxs) {
            teamVisualKickActive = teamVisualKickActive || data->tmStatus[tmIdx].isInVisualKick;
        }
        if (directedGoalieId > 0 && teamVisualKickActive) {
            directedGoalieUntil = get_clock()->now() +
                rclcpp::Duration::from_nanoseconds(2000000000LL);
        }
        if (directedGoalieId > 0 && msecsSince(directedGoalieUntil) > 0.0) {
            if (data->tmMyCmd == 10 + directedGoalieId) {
                data->tmMyCmd = 0;
                ++data->tmCmdId;
                data->tmMyCmdId = data->tmCmdId;
            }
            directedGoalieId = 0;
        }
        selectedGoalieId = selectGoaliePlayerId(
            &goalieCommHealthy, &goalieStable, &goalieFallback);
        if (directedGoalieId > 0 && directedGoalieId <= numOfPlayers &&
            data->penalty[directedGoalieId - 1] == PENALTY_NONE) {
            selectedGoalieId = directedGoalieId;
        }
    }
    if (teamStrategy && data->activeGoaliePlayerId != selectedGoalieId)
        RCLCPP_INFO(get_logger(), "team_goalkeeper player=%d gc=%d", selectedGoalieId, data->goalkeeperPlayerId);
    data->activeGoaliePlayerId = selectedGoalieId;

    if (tree->getEntry<string>("gc_game_state") == "INITIAL" || !switchRole) {
        tree->setEntry<string>("player_role", config->playerRole);
    } else if (data->tmImAlive && selectedGoalieId > 0) {
        tree->setEntry<string>("player_role",
            selectedGoalieId == selfId ? "goal_keeper" : "striker");
    }

    const bool selfIsStriker = tree->getEntry<string>("player_role") == "striker";
    if (!teamStrategy) updateLegacyCostRanks(aliveTmIdxs);
    data->myStrikerIDRank = myStrikerIDRank;

    const bool kickoffTacticalPhase =
        (data->isKickingOff || data->isOpponentKickingOff) &&
        tree->getEntry<string>("gc_game_state") == "PLAY";
    if (!data->isKickingOff && !data->isOpponentKickingOff) {
        data->kickoffStrikerGroupRank = -1;
        data->kickoffStrikerGroupLatched = false;
        data->kickoffBallHalf = 0;
    } else if (kickoffTacticalPhase && selfIsStriker
        && !data->kickoffStrikerGroupLatched && !teamStrategy) {
        // Assign kickoff groups only on entry to PLAY so changes in cost cannot swap the robots' halves.
        data->kickoffStrikerGroupRank = data->tmMyStrikerCostRank;
        data->kickoffStrikerGroupLatched = true;
    }

    updateFieldIntercept(teamStrategy);
    const bool block=opponentRestart_.blockThisFrame(teamStrategy,data->interceptRollingBall,
        !selfIsStriker,data->keeperGoalThreat);
    tree->setEntry<bool>("opponent_intercept_only",block);
    if (teamStrategy) updatePassLane(aliveTmIdxs);
    const int ownerId = teamStrategy ? electActivePlayer(aliveTmIdxs) : selectLegacyOwner(aliveTmIdxs);
    previousBallOwner_ = teamStrategy ? ownerId : 0;
    if (teamStrategy && kickoffTacticalPhase && selfIsStriker && !data->kickoffStrikerGroupLatched) {
        data->kickoffStrikerGroupRank = data->tmMyStrikerCostRank;
        data->kickoffStrikerGroupLatched = true;
    }

    data->tmImLead = data->tmImAlive && ownerId == selfId;
    tree->setEntry<bool>("is_lead", data->tmImLead);
    updatePassReception(aliveTmIdxs, ownerId);
    updateTeamTactics(ownerId, aliveTmIdxs);

    if (
        !teamStrategy && get_parameter("strategy.cooperation.goalie_attack_handoff").as_bool() &&
        !data->restartPlan &&
        data->tmImAlive
        && tree->getEntry<string>("player_role") == "goal_keeper"
        && data->ballDetected
        && !data->lose_ball
        && data->ball.range < 1.2
        && (data->tmImLead || data->tmImInVisualKick)
        && msecsSince(data->tmLastCmdChangeTime) > CMD_COOLDOWN
    ) {
        auto distToGoal = [=](Pose2D pose) {
            return norm(pose.x + config->fieldDimensions.length / 2.0, pose.y);
        };
        double minDist = 1e6;
        int minIndex = -1;
        for (int tmIdx : aliveTmIdxs) {
            auto tmPose = data->tmStatus[tmIdx].robotPoseToField;
            if (!std::isfinite(tmPose.x) || !std::isfinite(tmPose.y)) continue;
            double dist = distToGoal(tmPose);
            if (dist < minDist) {
                minIndex = tmIdx;
                minDist = dist;
            }
        }
        if (minIndex >= 0) {
            data->tmLastCmdChangeTime = get_clock()->now();
            data->tmMyCmd = 10 + minIndex + 1;
            data->tmCmdId += 1;
            data->tmMyCmdId = data->tmCmdId;
            directedGoalieId = minIndex + 1;
            directedGoalieUntil = get_clock()->now() + rclcpp::Duration::from_nanoseconds(6000000000LL);
            tree->setEntry<string>("player_role", "striker");
        }
    }

    const auto cmd = data->tmReceivedCmd;
    data->tmReceivedCmd = 0;
    if (!teamStrategy && cmd != 0) {
        if (cmd == 100) { // A teammate requests possession.
            data->tmImLead = false;
            tree->setEntry<bool>("is_lead", false);
        } else if (cmd > 10 && cmd < 20) {
            int newGoalieId = cmd - 10;
            directedGoalieId = newGoalieId;
            directedGoalieUntil = get_clock()->now() + rclcpp::Duration::from_nanoseconds(6000000000LL);
            if (newGoalieId == selfId) {
                tree->setEntry<string>("player_role", "goal_keeper");
                speak("i become goalie", true);
            }
        }
    }

    tree->setEntry<bool>("is_lead", data->tmImLead);
    if (log->debugDue("debug/handleCooperation")) {
        log->setTimeNow();
        log->log("debug/handleCooperation", rerun::TextLog(format(
            "owner=%d lead=%d goalie=%d gc=%d healthy=%d stable=%d fallback=%d role=%s "
            "alive=%d peers=%zu cost=%.1f rank=%d striker_rank=%d kickoff_group=%d cmd=%d",
            ownerId, data->tmImLead, selectedGoalieId, data->goalkeeperPlayerId,
            goalieCommHealthy, goalieStable, goalieFallback, tree->getEntry<string>("player_role").c_str(),
            data->tmImAlive, aliveTmIdxs.size(), data->tmMyCost, data->tmMyCostRank,
            data->tmMyStrikerCostRank, data->kickoffStrikerGroupRank, cmd)));
    }
}

void Brain::updateLegacyTeamBall(const vector<int>& peers) {
    static rclcpp::Time lastTmBallPosTime = get_clock()->now();
    constexpr double TM_BALL_TIMEOUT = 1000.;
    int trustedTMIdx = -1;
    double minRange = 1e6;
    for (int index : peers) {
        const auto& status = data->tmStatus[index];
        if (!status.ballDetected || !(status.ballRange < minRange)) continue;
        const double dist = norm(status.ballPosToField.x - data->robotPoseToField.x,
                                 status.ballPosToField.y - data->robotPoseToField.y);
        if (dist > config->tmBallDistThreshold) {
            minRange = status.ballRange;
            trustedTMIdx = index;
        }
    }
    if (trustedTMIdx < 0) {
        if (msecsSince(lastTmBallPosTime) > TM_BALL_TIMEOUT)
            tree->setEntry<bool>("tm_ball_pos_reliable", false);
        return;
    }

    data->tmBall.posToField = data->tmStatus[trustedTMIdx].ballPosToField;
    updateRelativePos(data->tmBall);
    tree->setEntry<bool>("tm_ball_pos_reliable", true);
    lastTmBallPosTime = get_clock()->now();
    if (!tree->getEntry<bool>("ball_location_known")) {
        data->ball.posToField = data->tmBall.posToField;
        updateRelativePos(data->ball);
        data->robotBallAngleToField = atan2(
            data->ball.posToField.y - data->robotPoseToField.y,
            data->ball.posToField.x - data->robotPoseToField.x);
    }
}

// Both ranks normally come from the team election. Keep the legacy fallback for
// phases without an election, including Studio's separate restart handling.
void Brain::updateLegacyCostRanks(const vector<int>& peers) {
    const bool striker = tree->getEntry<string>("player_role") == "striker";
    int rank = 0, strikerRank = 0;
    for (int index : peers) {
        const auto& tm = data->tmStatus[index];
        if (!ranksAhead(tm.cost, index + 1, data->tmMyCost, config->playerId)) continue;
        ++rank;
        if (striker && tm.role == "striker") ++strikerRank;
    }
    data->tmMyCostRank = rank;
    data->tmMyStrikerCostRank = strikerRank;
}

int Brain::selectLegacyOwner(const vector<int>& peers) {
    data->observeTeamBall = false;
    const int selfId = config->playerId;
    const double goalieClaimBallX = -config->fieldDimensions.circleRadius - 2.0;
    const auto claimsBall = [&](const string& role, bool kicking, bool detected, double range, double x) {
        return role == "striker" || (role == "goal_keeper" &&
            (kicking || (detected && std::isfinite(range) && range < 1.5 && x < goalieClaimBallX)));
    };

    // Preserve the order for close scores and favor a player already kicking.
    int best = 0, bestKicker = 0;
    double bestCost = 0., kickerCost = 0.;
    const auto consider = [&](int id, double cost, bool kicking) {
        if (!best || ranksAhead(cost, id, bestCost, best)) {
            best = id;
            bestCost = cost;
        }
        if (kicking && (!bestKicker || ranksAhead(cost, id, kickerCost, bestKicker))) {
            bestKicker = id;
            kickerCost = cost;
        }
    };
    if (claimsBall(tree->getEntry<string>("player_role"), data->tmImInVisualKick,
                   data->ballDetected && !data->lose_ball, data->ball.range, data->ball.posToField.x))
        consider(selfId, data->tmMyCost, data->tmImInVisualKick);
    for (int index : peers) {
        const auto& tm = data->tmStatus[index];
        if (claimsBall(tm.role, tm.isInVisualKick, tm.ballDetected, tm.ballRange, tm.ballPosToField.x))
            consider(index + 1, std::isfinite(tm.cost) ? tm.cost : 1e9, tm.isInVisualKick);
    }
    if (!best && data->tmImAlive) return selfId;
    return bestKicker ? bestKicker : best;
}

double Brain::restartClock() {
    return useSimBallModel_ && simTeamTime_>=0. ? simTeamTime_ : get_clock()->now().seconds();
}

void Brain::applyOpponentRelease() {
    const auto& phase=opponentRestart_;
    tree->setEntry<bool>("wait_for_opponent_kickoff",phase.waiting());
    data->isOpponentKickingOff=phase.waiting() && phase.kind==set_play::Kind::none;
    if (data->isOpponentKickingOff) data->isKickingOff=false;
}

void Brain::updateKickoffMemory() {
    auto& phase=opponentRestart_;
    const double now=restartClock();
    if (phase.active && now<phase.since) phase.enter(phase.kind,phase.live,now);
    if (phase.live && !phase.moved) {
        const bool centre=phase.kind==set_play::Kind::none;
        const auto sample=useSimBallModel_ ? flightObservation() : flightPercept_;
        const auto& b=data->ball;
        const bool seen=sample.stamp>=phase.since && data->ballDetected && !data->lose_ball &&
            data->recoveryState==RobotRecoveryState::IS_READY;
        const bool moved=seen && phase.movement.observe(now,sample.stamp,sample.position,sample.velocity,
            b.range,centre,std::hypot(b.posToField.x,b.posToField.y),config->fieldDimensions.circleRadius);
        const bool legacyTimeout=centre && tree->getEntry<int>("gc_protocol_version")<20 && now-phase.since>=10.;
        if (moved || legacyTimeout) {
            phase.ballMoved();
            RCLCPP_INFO(get_logger(),"opponent_restart %s kind=%s cause=%s elapsed=%.2f",
                centre?"released":"movement_detected",
                centre?"kickoff":set_play::name(phase.kind),moved?"ball_moved":"legacy_timeout",now-phase.since);
        }
    }
    applyOpponentRelease();
}

vector<double> Brain::getGoalPostAngles(const double margin)
{
    double leftX, leftY, rightX, rightY;

    leftX = config->fieldDimensions.length / 2;
    leftY = config->fieldDimensions.goalWidth / 2;
    rightX = config->fieldDimensions.length / 2;
    rightY = -config->fieldDimensions.goalWidth / 2;

    for (const auto& post : data->getGoalposts()) {
        if (post.name == "OL")
        {
            leftX = post.posToField.x;
            leftY = post.posToField.y;
        }
        else if (post.name == "OR")
        {
            rightX = post.posToField.x;
            rightY = post.posToField.y;
        }
    }

    const double theta_l = atan2(leftY - margin - data->ball.posToField.y, leftX - data->ball.posToField.x);
    const double theta_r = atan2(rightY + margin - data->ball.posToField.y, rightX - data->ball.posToField.x);

    return {theta_l, theta_r};
}

void Brain::updateCostToKick() {
    // Keep the time since this robot last saw the ball as an ownership cost.
    // This intentionally keeps growing while only a teammate supplies the ball.
    const double localBallAgeCost = std::max(
        0.0, msecsSince(data->ball.timePoint) / 1000.0);
    double cost = localBallAgeCost;

    const bool localBallKnown = tree->getEntry<bool>("ball_location_known");
    const bool ballLocationKnown =
        localBallKnown || tree->getEntry<bool>("tm_ball_pos_reliable");
    if (!localBallKnown) {
        cost += 5.0;
    }

    // Ball-dependent terms are meaningful only after a local or teammate ball
    // position has been validated. Unknown data must not influence strategy.
    if (ballLocationKnown) {
        cost += data->ball.range;

        if (distToObstacle(data->ball.yawToRobot) < 1.5) {
            constexpr double OBSTACLE_COST = 0.5;
            cost += OBSTACLE_COST;
        }

        cost += fabs(data->ball.yawToRobot);

        int selfIdx = config->playerId - 1;
        for (int i = 0; i < HL_MAX_NUM_PLAYERS; i++) {
            if (i == selfIdx) continue;

            const auto& status = data->tmStatus[i];
            if (!status.isAlive || !status.ballLocationKnown) continue;

            const double dx = status.ballPosToField.x - status.robotPoseToField.x;
            const double dy = status.ballPosToField.y - status.robotPoseToField.y;
            const double range = norm(dy, dx);
            if (!(range < data->ball.range)) continue;
            const double deltaTheta = fabs(toPInPI(atan2(dy, dx) - data->robotBallAngleToField));
            constexpr double BUMP_DIST = 1.0;
            if (sin(deltaTheta) * range < BUMP_DIST) {
                cost += 2.0;
            }
        }

        const double alignmentError =
            fabs(toPInPI(data->kickDir - data->robotBallAngleToField));
        const double alignmentCost = alignmentError * 0.4 / 0.3;
        cost += alignmentCost;
    }

    if (data->recoveryState == RobotRecoveryState::HAS_FALLEN) {
        cost += 15.0;
    }

    if (!tree->getEntry<bool>("odom_calibrated")) {
        cost += 100;
    }

    double lastCost = data->tmMyCost;
    data->tmMyCost = lastCost * 0.8 + cost * 0.2;
    if (log->debugDue("debug/updateCostToKick")) {
        log->setTimeNow();
        log->log("debug/updateCostToKick", rerun::TextLog(format(
            "age=%.1f known=%d previous=%.1f cost=%.1f smoothed=%.1f",
            localBallAgeCost, ballLocationKnown, lastCost, cost, data->tmMyCost)));
    }
}

bool Brain::isPrimaryStriker() {
    string myRole = tree->getEntry<string>("player_role");
    if (myRole != "striker") return false;

    if (!config->enableCom) return true;

    // find first alive striker that is not me.
    auto firstAliveStrikerIdx = -1;
    auto myIdx = config->playerId - 1;

    for (int i = 0; i < HL_MAX_NUM_PLAYERS; i++) {
        const auto& status = data->tmStatus[i];
        if (data->penalty[i] == PENALTY_NONE && status.isAlive && status.role == "striker") {
            firstAliveStrikerIdx = i;
            break;
        }
    }

    if ( firstAliveStrikerIdx >= 0 && firstAliveStrikerIdx <  myIdx) return false; // Defer to the active striker with the lower ID.

    // This robot is the active striker with the lowest ID.
    return true;
}

bool Brain::isDefensing() {
    bool isFreeKick = tree->getEntry<string>("gc_game_sub_state_type") == "FREE_KICK";
    bool isKickoffSide = tree->getEntry<bool>("gc_is_sub_state_kickoff_side");

    return isFreeKick && (!isKickoffSide);
}

/**
 * Score a kick along the requested field bearing.
 */
double Brain::kickValue(double dir)
{
    // Favor kicks toward the opposing goal.
    auto fd = config->fieldDimensions;
    double goalDir = atan2(0.0 - data->robotPoseToField.y, fd.length/2.0 - data->robotPoseToField.x);
    double diff = fabs(toPInPI(dir - goalDir));

    // Smaller angular errors yield higher scores in [0, 1].
    return max(0.0, 1.0 - diff / M_PI);
}

/**
 * Classify pressure by distance to the nearest opponent.
 * Return 2 below 1 m, 1 from 1 m to below 2.5 m, and 0 otherwise.
 */
double Brain::threatLevel()
{
    // Treat an opponent within two meters as a threat.
    double minOpponentDist = 100.0;
    auto robots = data->getRobots();
    for(const auto& r : robots) {
        if(r.label == "Opponent") {
            double dist = r.range;
            if(dist < minOpponentDist) minOpponentDist = dist;
        }
    }

    if (minOpponentDist < 1.0) return 2.0;
    if (minOpponentDist < 2.5) return 1.0;
    return 0.0;
}
