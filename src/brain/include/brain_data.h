#pragma once
#include "ball_state_estimator.h"
#include "utils/set_play.h"
#include "utils/team_radio_budget.h"

#include <string>
#include <cstdint>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>

#include <sensor_msgs/msg/image.hpp>
#include "booster_interface/msg/odometer.hpp"


#include "locator.h"
#include "types.h"
#include "RoboCupGameControlData.h"
#include "buffer.h"
#include "utils/localization_attempt_gate.h"

using namespace std;

/**
 * @brief Mutable observations and match state used by the decision loop.
 * Keep related data processing and coordinate conversions here.
 */
class BrainData
{
public:
    BrainData();
    // Match state

    int score = 0;
    int oppoScore = 0;
    int penalty[HL_MAX_NUM_PLAYERS]{}; // Penalties for our players.
    int oppoPenalty[HL_MAX_NUM_PLAYERS]{}; // Penalties for opposing players.
    bool isKickingOff = false; // Initial phase of our kickoff.
    rclcpp::Time kickoffStartTime; // Start of our kickoff.
    bool isOpponentKickingOff = false; // Wait for ball movement or GameController clearance.
    bool isFreekickKickingOff = false; // Initial phase of a free kick.
    rclcpp::Time freekickKickoffStartTime; // Start of the free kick.
    int liveCount = 0; // Active players on our team.
    int oppoLiveCount = 0; // Active players on the opposing team.
    string realGameSubState; // Preserve the exact restart type when the blackboard groups restarts as free kicks.

    // Robot state

    // Body pose and velocity commands
    Pose2D robotPoseToOdom;  // Pose from the odometry callback.
    Pose2D odomToField;      // Field pose of the odometry origin, calibrated at a known position.
    Pose2D robotPoseToField; // Field origin at midfield, +x toward their goal, +y left, positive yaw counterclockwise.

    // Head pose from lowStateCallback
    double headPitch = 0.0; // Radians from horizontal, positive down.
    double headYaw = 0.0;   // Radians from straight ahead, positive left.
    Eigen::Matrix4d camToRobot = Eigen::Matrix4d::Identity();  // Camera-to-robot transform.

    // Ball state
    bool ballDetected = false;    // Ball visible in the current image.
    GameObject ball{};              // Local position, bounding box and other attributes.
    GameObject tmBall{};            // Ball reported by a teammate.
    double robotBallAngleToField = 0.0; // Field bearing from the robot to the ball in (-pi, pi].
    bool lose_ball = false;       // Exit visual kick when vision loses the ball.
    ball_state_estimator::BallTrajectory predictedBallPos; // Predicted field positions (x, y) in meters.
    rclcpp::Time ballPosPredictTime; // Timestamp of the last prediction.
    double ballEstVelX = 0.0;
    double ballEstVelY = 0.0;
    double ballEstSpeed = 0.0;
    bool ballEstIsRolling = false;
    bool reliableBallPredict = false;

    // Robots
    inline vector<GameObject> getRobots() const {
        std::lock_guard<std::mutex> lock(_robotsMutex);
        return _robots;
    }
    inline void setRobots(vector<GameObject> newVec) {
        std::lock_guard<std::mutex> lock(_robotsMutex);
        _robots = std::move(newVec);
    }

    // Goalposts
    inline vector<GameObject> getGoalposts() const {
        std::lock_guard<std::mutex> lock(_goalpostsMutex);
        return _goalposts;
    }
    inline void setGoalposts(vector<GameObject> newVec) {
        std::lock_guard<std::mutex> lock(_goalpostsMutex);
        _goalposts = std::move(newVec);
    }

    // Detected line intersections and field landmarks
    inline vector<GameObject> getMarkings() const {
        std::lock_guard<std::mutex> lock(_markingsMutex);
        return _markings;
    }
    inline void setMarkings(vector<GameObject> newVec) {
        std::lock_guard<std::mutex> lock(_markingsMutex);
        _markings = std::move(newVec);
    }

    // Detected field lines
    inline vector<FieldLine> getFieldLines() const {
        std::lock_guard<std::mutex> lock(_fieldLinesMutex);
        return _fieldLines;
    }
    inline void setFieldLines(const vector<FieldLine>& newVec) {
        std::lock_guard<std::mutex> lock(_fieldLinesMutex);
        _fieldLines = newVec;
    }

    // Detected obstacles
    inline vector<GameObject> getObstacles() const {
        std::lock_guard<std::mutex> lock(_obstaclesMutex);
        return _obstacles;
    }
    void getOccupiedObstaclePoints(double threshold, vector<team_play::Point>& points) const {
        std::lock_guard<std::mutex> lock(_obstaclesMutex);
        points.clear();
        points.reserve(_obstacles.size());
        for (const auto& obstacle : _obstacles) {
            if (obstacle.confidence < threshold) continue;
            points.push_back({obstacle.posToRobot.x, obstacle.posToRobot.y});
        }
    }
    inline void setObstacles(vector<GameObject> newVec) {
        std::lock_guard<std::mutex> lock(_obstaclesMutex);
        _obstacles = std::move(newVec);
    }

    /* ------------------------------------ Buffered Data ------------------------------------ */
    Buffer<sensor_msgs::msg::Image> imageBuffer{50};        // Camera frames.
    Buffer<sensor_msgs::msg::Image> depthImageBuffer{50};   // Depth frames.
    Buffer<GameObject> detectionBuffer{50};                  // Object detections.


    // Motion planning
    double kickDir = 0.; // Planned kick direction in the field frame.
    string kickType = "shoot"; // "shoot" | "cross" | "block"
    bool isDirectShoot = false; // Cleared after a direct free kick or when the restart times out.


    // Team coordination. The tm prefix denotes teammate state.
    TMStatus tmStatus[HL_MAX_NUM_PLAYERS]{}; // Indexed by player_id - 1.
    int tmCmdId = 0; // Team command sequence number, incremented on each new command.
    rclcpp::Time tmLastCmdChangeTime; // Most recent command sent or received.
    int tmMyCmd = 0; // Last command sent by this robot.
    int tmMyCmdId = 0; // Sequence number of the last local command.
    int tmReceivedCmd = 0; // Latest new command from a teammate, reset to zero after execution.
    bool tmImLead = true; // This robot owns the ball.
    bool tmImAlive = true; // Active according to the GameController.
    double tmMyCost = 0.; // Estimated time to reach and kick the ball in seconds.
    int tmMyCostRank = 0; // Cost rank across the team.
    int tmMyStrikerCostRank = 0; // Striker-only cost rank for kickoff assignments.
    int kickoffStrikerGroupRank = -1; // Fixed kickoff ranks 0 and 1 attack, 2 and 3 defend.
    bool kickoffStrikerGroupLatched = false;
    int kickoffBallHalf = 0; // Ball half during kickoff (-1 ours, 1 theirs, 0 undecided).
    int myStrikerIDRank = 0; // Rank among strikers ordered by player ID.
    bool tmImInVisualKick = false; // Currently executing a visual kick.
    bool shouldExitRLVisionKick = false; // Request an early exit from visual kick mode.
    string goalieVisualKickSubState = "none"; // none | block_kick | intercept_kick
    bool goalieVisualKickTargetValid = false;
    Point goalieVisualKickTargetField{0.0, 0.0, 0.0};
    int goalkeeperPlayerId = 0; // GameController designation, zero if unknown.
    std::array<int,2> teamShirtColors{-1,-1}, opponentShirtColors{-1,-1};
    int activeGoaliePlayerId = 0; // Goalkeeper after dynamic selection or handoff.

    // Communication
    int discoveryMsgId = 0;
    rclcpp::Time discoveryMsgTime;
    int sendId = 0;
    rclcpp::Time sendTime;
    Pose2D sentTeamPose{};
    team_play::Intent sentTeamIntent{};
    team_world::Status teamCoordination{}, sentTeamCoordination{};
    team_world::BallReport sentBall{};
    double sentBallTime = -1.; // common simulation time, otherwise steady clock
    bool sentBallKnown = false, sentTeamLead = false;
    int receiveId[HL_MAX_NUM_PLAYERS]{};
    rclcpp::Time receiveTime[HL_MAX_NUM_PLAYERS];
    string tmIP;

    // Fall recovery
    RobotRecoveryState recoveryState = RobotRecoveryState::IS_READY;
    bool isRecoveryAvailable = false; // Whether a get-up motion is available.
    int currentRobotModeIndex = -1;
    int recoveryPerformedRetryCount = 0; // Number of recovery attempts.
    bool recoveryPerformed = false;

    // Diagnostics
    rclcpp::Time timeLastDet; // Last object detection message.
    rclcpp::Time timeLastOdom; // Last odometry message.
    team_play::Intent teamIntent;
    size_t teamPacketsReceived = 0, teamPacketsSent = 0;
    bool passDeparted = false;
    bool observeTeamBall = false;
    team_play::Point tmBallVelocity;
    bool strikerVisualKickSession = false;
    double strikerVisualRetryAfter = 0.;
    bool receiveFlight = false, receiveClaim = false, receiveRequested = false;
    std::optional<double> receiveForwardLimit; // m/s, zero for lateral interception
    bool yieldingPassLane = false;
    double receiveInterceptTime = 0., rollingInterceptTime = 0.;
    Pose2D receiveTarget{}, rollingInterceptTarget{};
    bool interceptRollingBall = false;
    bool keeperGoalThreat = false;
    Pose2D keeperGoalBlock{};
    Point receiveLook{};
    Point supportLook{};
    set_play::Kind restartKind = set_play::Kind::none;
    bool restartPlan = false, restartMove = false, restartKick = false, restartDirect = false;
    bool restartReceiving = false, restartStagingWaypoint = false;
    Pose2D restartTarget{};
    Point restartLook{};
    bool restartLookValid = false;
    std::optional<set_play::DefenseArea> restartDefense;
    std::optional<double> restartScanYaw;
    team_radio::RefereeBudget radioReferee;
    int teamSecondsRemaining = 0;
    bool teamFirstHalf = true;
    double teamBallAge = 8.;
    Pose2D supportTarget{};
    bool supportTargetValid = false, receiveActive = false, passReady = false;
    bool supportWalk = false;
    Point passTarget{};
    Point shotTarget{};
    bool shotTargetValid = false;
    double plannedKickLength = 0.;
    bool plannedKickStrong = false;
    bool plannedKickJustHit = false, plannedPassJustHit = false;
    const char* plannedKickAction = "none";
    double plannedPassLength = 0.;
    double publishedKickDirection = 0.;
    Pose2D kickoffTarget{};
    Point kickoffBallTarget{};
    bool kickoffBallTargetValid = false;
    int kickoffTaker = 0;
    bool openingPassTakerPose = false, openingPassHolding = false;
    bool openingPassReady = false;
    bool kickoffTargetValid = false;
    int penaltyTaker = 0, teamOutletSide = 0;
    uint64_t odomUpdateCount = 0; // Cumulative callbacks for detecting stalled odometry.
    bool camConnected = false; // Set on receipt of the first image.
    rclcpp::Time timeLastLineDet; // Last field line detection message.
    rclcpp::Time lastSuccessfulLocalizeTime;
    LocalizationAttemptGate localizationAttempts;
    rclcpp::Time timeLastGamecontrolMsg; // Last GameController message.
    rclcpp::Time timeLastLogSave; // Last file rotation time, used to bound recording size.
    VisionBox visionBox;


    /**
     * @brief Filter observed markings by type.
     *
     * @param types Empty selects all types. Examples include LCross, TCross, XCross and PenaltyPoint.
     *
     * @return Matching observations.
     */
    vector<GameObject> getMarkingsByType(set<string> types={});

    // Collect field markers suitable for localization.
    vector<FieldMarker> getMarkersForLocator();

    // Transform a robot-relative pose into the field frame.
    Pose2D robot2field(const Pose2D &poseToRobot);

    // Transform a field pose into the robot frame.
    Pose2D field2robot(const Pose2D &poseToField);

private:
    vector<GameObject> _robots = {};
    mutable std::mutex _robotsMutex;

    vector<GameObject> _goalposts = {};
    mutable std::mutex _goalpostsMutex;

    vector<GameObject> _markings = {};
    mutable std::mutex _markingsMutex;

    vector<FieldLine> _fieldLines = {};
    mutable std::mutex _fieldLinesMutex;

    vector<GameObject> _obstacles = {};
    mutable std::mutex _obstaclesMutex;

};
