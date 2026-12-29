#pragma once

#include <iostream>
#include <string>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <rerun.hpp>
#include "utils/motion_executor.h"

#include "booster_interface/srv/rpc_service.hpp"
#include "booster_interface/msg/booster_api_req_msg.hpp"
#include "booster_msgs/msg/rpc_req_msg.hpp"
#include "booster_msgs/msg/rpc_resp_msg.hpp"

using namespace std;

class Brain;
namespace team_play { struct Point; }


/**
 * @brief Submit motion commands using the current Brain configuration and world state.
 */
class RobotClient
{
public:
    RobotClient(Brain* argBrain) : brain(argBrain) {}
    ~RobotClient();
    void stopMotionCallbacks();
    double commandedWalkSpeed() const { return std::hypot(_vx, _vy); }

    void init();

    bool kickSpeedSupported() const;
    bool interceptStepSupported() const;
    bool usesBHuman() const { return bhuman_; }
    bool motionReady() const;
    bool motionConnected() const;
    struct RecoveryStatus {
        bool fresh = false, enabled = false, needed = false, running = false, ready = false, external_localizing = false;
        int attempts = 0;
        std::string phase, runtime_id;
        int64_t completed_stamp_ns = 0;
    };
    RecoveryStatus motionRecovery() const;
    void setRecoveryAllowed(bool allowed);
    void setReentryContext(int64_t gc_stamp_ns, bool penalized, bool allowed, bool localized, bool stopPlay);
    int motionControlState() const;
    bool consumeLocalizationRequest(bool* external = nullptr);
    bool visualKickAcknowledged(bool active) const;
    bool visualKickExecuting() const;
    struct PassExecution { int token = 0; int64_t start_ns = 0, start_sim_us = -1, request_ns = 0; };
    PassExecution executingPass() const;
    void retryVisualKick(bool start);
    void retryVisualKickExit() { retryVisualKick(false); }
    std::string motionStatus() const;
    std::string motionFault() const;
    void publishBallObservation(int64_t stamp_ns, double real_age_ms,
                                double vx_robot, double vy_robot, int64_t estimate_stamp_ns, int64_t valid_until_ns,
                                double odom_x, double odom_y, double odom_yaw, const std::string &runtime_id, bool strong, bool just_hit, int avoidance_side,
                                int pass_token, double x, double y, double direction, double speed, double goal_x, double goal_y,
                                double intercept_seconds = 0., bool controlled_approach = false);

    /**
     * @brief Command head pitch and yaw in radians.
     * @return Zero when the command is submitted.
     */
    int moveHead(double pitch, double yaw);

    // Ball and odometry estimates captured for a rolling intercept.
    struct RollingIntercept {
        double x, y, vx, vy, odomX, odomY, odomYaw, seconds, yaw;
        int64_t estimateNs, seenNs, estimateSimUs, seenSimUs;
        std::string runtime;
    };

    /**
     * @brief Submit body-frame velocity commands.
     *
     * x is forward and y is left in m/s. Positive theta turns counterclockwise in rad/s.
     * The applyMin flags raise small commands above the motion controller's deadband.
     * @return Zero on submission. The backend reports execution status separately.
     */
    int setVelocity(double x, double y, double theta, bool applyMinX=true, bool applyMinY=true,
                    bool applyMinTheta=true, const RollingIntercept* intercept=nullptr,
                    const team_play::Point* ballToAvoid=nullptr,
                    const team_play::Point* restartBallAhead=nullptr,
                    std::optional<double> forwardLimit=std::nullopt);

    // Translate at the requested angle and speed without turning.
    int crabWalk(double angle, double speed);

    /**
     * @brief Walk to a field pose and align with the final heading.
     *
     * tx and ty are in meters and ttheta is in radians. Beyond longRangeThreshold,
     * turn toward the target point when its bearing exceeds turnThreshold.
     * Velocity limits use m/s and rad/s. Arrival tolerances use meters and radians.
     * Enable avoidObstacle to steer around obstacles on the way.
     * @return Zero on success.
     */
    int moveToPoseOnField(double tx, double ty, double ttheta, double longRangeThreshold, double turnThreshold, double vxLimit, double vyLimit, double vthetaLimit, double xTolerance, double yTolerance, double thetaTolerance, bool avoidObstacle = false);

    /// Alternate controller with the same units and tolerances as moveToPoseOnField.
    int moveToPoseOnField2(double tx, double ty, double ttheta, double longRangeThreshold, double turnThreshold, double vxLimit, double vyLimit, double vthetaLimit, double xTolerance, double yTolerance, double thetaTolerance, bool avoidObstacle = false);

    /// Short-range variant of moveToPoseOnField.
    int moveToPoseOnField3(double tx, double ty, double ttheta, double longRangeThreshold, double turnThreshold, double vxLimit, double vyLimit, double vthetaLimit, double xTolerance, double yTolerance, double thetaTolerance, bool avoidObstacle = false);

    /// Start or stop waving.
    int waveHand(bool doWaveHand);

    /// Request a get-up motion.
    int standUp();

    /// Request or cancel a power kick.
    int fancyKickBall(double kick_speed = 1.0, double kick_dir = 0.0, bool cancel = false);

    /// Request or cancel a kick.
    int kickBall(double kick_speed = 1.0, double kick_dir = 0.0, bool cancel = false);

    /// Resume walking mode.
    int walkMode();

    /// Switch the vision-guided RL kick on or off.
    int RLVisionKick(bool start = true, bool walkToBall = false);

    /// Select the RoboCup gait.
    int robocupWalk();

    /**
     * @brief Select the configured motion backend and exit visual kick.
     */
    int changeRobocupMode();
     
    /// Enter damping mode.
    int enterDamping();

    // Predict time to collision in milliseconds at the requested velocity.
    double msecsToCollide(double vx, double vy, double vtheta, double maxTime=10000);

    // Estimate whether the robot has remained stationary during the time window.
    bool isStandingStill(double timeBuffer = 1000);

private:
    void flushHeartbeatTrace();
    struct HeartbeatSendTrace { uint64_t seq; int64_t sent, published; };
    std::mutex heartbeatTraceMutex_;
    std::deque<HeartbeatSendTrace> heartbeatTrace_;
    uint64_t heartbeatTraceDropped_ = 0;
    uint64_t recoveryRevocations_ = 0, gameRevocations_ = 0;
    bool lastHeartbeatAllowed_ = false;
    int call(booster_interface::msg::BoosterApiReqMsg msg, int traceToken=0, int64_t* sentNs=nullptr);
    rclcpp::Publisher<booster_msgs::msg::RpcReqMsg>::SharedPtr publisher;
    rclcpp::Publisher<booster_msgs::msg::RpcReqMsg>::SharedPtr ballObservationPublisher_;
    rclcpp::Subscription<booster_msgs::msg::RpcRespMsg>::SharedPtr motionStatusSubscription_;
    rclcpp::Publisher<booster_msgs::msg::RpcReqMsg>::SharedPtr heartbeatPublisher_;
    rclcpp::TimerBase::SharedPtr heartbeatTimer_, heartbeatTraceTimer_;
    std::unique_ptr<MotionExecutor> heartbeatExecutor_;
    std::unique_ptr<MotionExecutor> motionExecutor_;
    uint64_t heartbeatSequence_ = 0;
    std::chrono::steady_clock::time_point heartbeatSentTime_{};
    bool bhuman_ = false, localizationPending_ = false;
    std::string motionSession_, motionLease_, motionOwner_ = "manual";
    std::string motionRuntime_, reentryContextLease_;
    int64_t reentryGameStampNs_ = 0;
    bool reentryPenalized_ = false, reentryAllowed_ = false, stopPlay_ = false, reentryLocalized_ = false;
    std::chrono::steady_clock::time_point reentryContextTime_{};
    mutable std::mutex motionMutex_;
    std::chrono::steady_clock::time_point motionStatusTime_{};
    bool motionReady_ = false, visualActive_ = false, kickSpeedSupported_ = false;
    bool interceptStepSupported_ = false;
    PassExecution motionPass_;
    // Only the mutually exclusive motion status callback touches this trace.
    struct KickTrace {
        bool active = false;
        std::string policy, decision;
        int detour = 0, token = 0;
        std::chrono::steady_clock::time_point logged{};
    } kickTrace_;
    bool visualKickPolicy_ = false, visualPendingStart_ = false;
    bool recoveryAllowed_ = false;
    std::chrono::steady_clock::time_point recoveryPermissionTime_{};
    RecoveryStatus recoveryStatus_;
    std::string motionState_, motionError_, motionFault_, visualRequestId_, visualAckId_;
    std::optional<booster_msgs::msg::RpcReqMsg> visualPendingRequest_;
    std::chrono::steady_clock::time_point visualPendingSentTime_{};
    Brain *brain;
    double _vx = 0., _vy = 0., _vtheta = 0.;
    int visualAvoidanceSide_ = 0;
    rclcpp::Time _lastCmdTime;
    rclcpp::Time _lastNonZeroCmdTime;
};
