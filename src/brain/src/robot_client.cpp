#include <cmath>
#include <cctype>
#include <cstdlib>
#include "brain.h"
#include "robot_client.h"
#include "booster_interface/message_utils.hpp"
#include "utils/math.h"
#include "utils/print.h"
#include "utils/misc.h"
#include "utils/velocity_limits.h"
#include <robocup_common/time.hpp>

namespace {

// API IDs for RL skills.
// kVisualKick must match the public SDK: booster::robot::b1::LocoApiId::kVisualKick = 2038
constexpr int64_t kApiIdEnableVisualKickMode = 2038;   // kVisualKick (public SDK)
constexpr int64_t kApiIdRLKickBall           = 100011;  // kRLKickBall (internal SDK)
constexpr int64_t kApiIdRLFancyKickBall      = 100012;  // kRLFancyKickBall (internal SDK)
constexpr int64_t kApiIdRobocupWalk         = 100008;  // legacy factory SDK
constexpr int kGetUpVersionV1 = 0;
constexpr int kGetUpVersionV2 = 1;

std::string BuildRLSkillKickParams(double kick_speed, double kick_dir, bool cancel)
{
    nlohmann::json body;
    body["kick_speed"] = static_cast<float>(kick_speed);
    body["kick_dir"] = static_cast<float>(kick_dir);
    body["cancel"] = cancel;
    return body.dump();
}

} // namespace

RobotClient::~RobotClient() { stopMotionCallbacks(); }

void RobotClient::stopMotionCallbacks()
{
    if (heartbeatExecutor_) heartbeatExecutor_->stop();
    if (motionExecutor_) motionExecutor_->stop();
    flushHeartbeatTrace();
}

void RobotClient::flushHeartbeatTrace()
{
    std::deque<HeartbeatSendTrace> batch;
    uint64_t dropped;
    {
        std::lock_guard<std::mutex> lock(heartbeatTraceMutex_);
        batch.swap(heartbeatTrace_);
        dropped = heartbeatTraceDropped_;
    }
    for (const auto& t : batch)
        RCLCPP_INFO(brain->get_logger(), "[motion_heartbeat_tx] session=%s seq=%llu sent_ns=%lld published_ns=%lld trace_dropped=%llu",
                    motionSession_.c_str(), static_cast<unsigned long long>(t.seq), static_cast<long long>(t.sent),
                    static_cast<long long>(t.published), static_cast<unsigned long long>(dropped));
}

void RobotClient::init()
{
    const auto backend = brain->get_parameter("motion.backend").as_string();
    if (backend != "booster" && backend != "bhuman")
        throw std::invalid_argument("motion.backend must be booster or bhuman");
    bhuman_ = backend == "bhuman";
    publisher = brain->create_publisher<booster_msgs::msg::RpcReqMsg>(
        bhuman_ ? "/bhuman_motion/request" : "LocoApiTopicReq", 10);
    if (!bhuman_) return;

    motionSession_ = gen_uuid();
    motionExecutor_ = std::make_unique<MotionExecutor>(*brain);
    rclcpp::SubscriptionOptions motionOptions;
    motionOptions.callback_group = motionExecutor_->group();
    ballObservationPublisher_ = brain->create_publisher<booster_msgs::msg::RpcReqMsg>(
        "/bhuman_motion/ball_observation", 10);
    motionStatusSubscription_ = brain->create_subscription<booster_msgs::msg::RpcRespMsg>(
        "/bhuman_motion/status", rclcpp::QoS(1).reliable(),
        [this](const booster_msgs::msg::RpcRespMsg& message) {
            try {
                const auto body = nlohmann::json::parse(message.body);
                const int64_t nowNs = robocup_common::time::wallNanoseconds();
                const int64_t statusNs = body.at("stamp_ns").get<int64_t>();
                const double age = robocup_common::time::nanosecondsBetween(nowNs, statusNs);
                if (body.at("protocol").get<int>() != 2 || age < -0.1 || age > 0.5) return;
                std::unique_lock<std::mutex> lock(motionMutex_);
                motionRuntime_ = body.at("runtime_id").get<std::string>();
                const bool owns = body.at("owner_session").get<std::string>() == motionSession_;
                if (!owns || body.at("lease") != motionLease_) visualPendingRequest_.reset();
                if (owns && body.at("owner") == "localization" && body.at("lease") != motionLease_)
                    localizationPending_ = true;
                if ((owns ? body.at("lease").get<std::string>() : "") != motionLease_) {
                    recoveryRevocations_ = gameRevocations_ = 0;
                    lastHeartbeatAllowed_ = false;
                }
                motionLease_ = owns ? body.at("lease").get<std::string>() : "";
                motionOwner_ = owns ? body.at("owner").get<std::string>() : "manual";
                motionReady_ = owns && body.at("ready").get<bool>();
                visualActive_ = body.at("visual_active").get<bool>();
                kickSpeedSupported_ = owns && body.value("kick_speed_v2", false);
                interceptStepSupported_ = owns && body.value("intercept_step_v1", false);
                const auto policy = body.value("policy", std::string{});
                visualKickPolicy_ = owns && (policy == "pass" || policy == "shoot");
                motionPass_ = visualKickPolicy_ ? PassExecution{std::clamp(body.value("pass_token",0),0,126),
                    body.value("kick_started_ns",int64_t{0}), body.value("kick_started_sim_us",int64_t{-1}),
                    body.value("kick_request_stamp_ns",int64_t{0})} : PassExecution{};
                motionState_ = body.at("state").get<std::string>();
                recoveryStatus_.enabled = body.value("recovery_enabled", false);
                recoveryStatus_.needed = body.value("recovery_needed", false);
                recoveryStatus_.running = body.value("recovery_running", false);
                recoveryStatus_.attempts = body.value("recovery_attempts", 0);
                recoveryStatus_.phase = body.value("recovery_phase", std::string{});
                recoveryStatus_.external_localizing = owns && body.value("external_recovery_phase", std::string{}) == "localizing";
                recoveryStatus_.completed_stamp_ns = body.value("recovery_completed_stamp_ns", int64_t{0});
                motionFault_ = body.at("fault").get<std::string>();
                motionError_ = motionFault_;
                if (motionError_.empty() && body.value("stopping", false))
                    motionError_ = body.value("stop_reason", std::string{});
                if (motionError_.empty()) motionError_ = body.at("error").get<std::string>();
                visualAckId_ = body.at("visual_command_id").get<std::string>();
                if (visualAckId_ == visualRequestId_ && visualActive_ == visualPendingStart_) visualPendingRequest_.reset();
                motionStatusTime_ = std::chrono::steady_clock::now();
                const bool active = owns && visualActive_;
                const bool matched = owns && !visualRequestId_.empty() && visualAckId_ == visualRequestId_;
                const auto execution = motionPass_;
                const auto now = motionStatusTime_;
                lock.unlock();

                // Capture the controller's choice, including walk within one
                // visual request. Keep entry and exit even in a burst of reports.
                if (!active && !kickTrace_.active) return;
                const auto decision = body.value("kick_decision", std::string{"unknown"});
                const int detour = body.value("kick_detour", 0);
                if (active && kickTrace_.active && policy == kickTrace_.policy &&
                    ((decision == kickTrace_.decision && detour == kickTrace_.detour &&
                      execution.token == kickTrace_.token) ||
                     now - kickTrace_.logged < std::chrono::milliseconds(75))) return;
                kickTrace_ = {active, policy, decision, detour, execution.token, now};
                RCLCPP_INFO(brain->get_logger(),
                    "[motion_kick] active=%d policy=%s kick_decision=%s range=%.3f target_mps=%.2f "
                    "detour=%d token=%d seen_ms=%.1f matched=%d request_ns=%lld status_ns=%lld",
                    active, policy.c_str(), decision.c_str(), body.value("kick_ball_range_m", -1.),
                    body.value("kick_target_mps", -1.), detour, execution.token,
                    body.value("ball_seen_age_ms", -1.), matched, static_cast<long long>(execution.request_ns),
                    static_cast<long long>(statusNs));
            } catch (const std::exception& e) {
                RCLCPP_WARN(brain->get_logger(), "Invalid BHuman status: %s", e.what());
            }
        }, motionOptions);
    const char* strategyRun = std::getenv("ROBOCUP_STRATEGY_RUN");
    const int getUpAttempts = brain->get_parameter("recovery.retry_max_count").get_value<int>();
    heartbeatPublisher_ = brain->create_publisher<booster_msgs::msg::RpcReqMsg>(
        "/bhuman_motion/heartbeat", rclcpp::QoS(32).reliable());
    heartbeatExecutor_ = std::make_unique<MotionExecutor>(*brain);
    heartbeatTraceTimer_ = brain->create_wall_timer(std::chrono::milliseconds(500), [this] { flushHeartbeatTrace(); });
    heartbeatTimer_ = brain->create_wall_timer(std::chrono::milliseconds(100),
        [this, run = std::string(strategyRun ? strategyRun : ""), getUpAttempts] {
        const auto now = std::chrono::steady_clock::now();
        const double intervalMs = heartbeatSentTime_.time_since_epoch().count() == 0 ? 0. :
            std::chrono::duration<double, std::milli>(now - heartbeatSentTime_).count();
        heartbeatSentTime_ = now;
        const auto sequence = ++heartbeatSequence_;
        booster_msgs::msg::RpcReqMsg message;
        nlohmann::json body;
        std::string lease;
        double permissionAgeMs;
        bool permitted;
        {
            std::lock_guard<std::mutex> lock(motionMutex_);
            const auto snapshotTime = std::chrono::steady_clock::now();
            permissionAgeMs = std::chrono::duration<double, std::milli>(snapshotTime - recoveryPermissionTime_).count();
            permitted = recoveryAllowed_ && permissionAgeMs >= 0. && permissionAgeMs < 500.;
            const auto reentryAge = std::chrono::duration<double>(snapshotTime-reentryContextTime_).count();
            lease = motionLease_;
            if (lastHeartbeatAllowed_ && !permitted) ++recoveryRevocations_;
            lastHeartbeatAllowed_ = permitted;
            body = {{"recovery_revocations", recoveryRevocations_}, {"game_revocations", gameRevocations_},
                {"recovery_allowed", permitted}, {"heartbeat_seq", sequence},
                {"send_interval_ms", intervalMs}, {"permission_age_ms", permissionAgeMs}};
            if (reentryAge >= 0. && reentryAge < .5 && !motionRuntime_.empty())
                body["penalty_reentry"] = {{"runtime_id", motionRuntime_}, {"context_lease", reentryContextLease_},
                    {"gc_stamp_ns", reentryGameStampNs_}, {"penalized", reentryPenalized_},
                    {"stop_play", stopPlay_}, {"allowed", reentryAllowed_}, {"localized", reentryLocalized_}};
            if (!run.empty() && body.contains("penalty_reentry")) {
                body["strategy_run"] = run;
                body["getup_attempts"] = getUpAttempts;
            }
        }
        message.body = body.dump();
        const auto sent = robocup_common::time::wallNanoseconds();
        message.header = nlohmann::json{{"api_id", 0}, {"session", motionSession_}, {"lease", lease},
                                        {"sent_at_ns", sent}}.dump();
        heartbeatPublisher_->publish(message);
        const auto published = robocup_common::time::wallNanoseconds();
        // A behavior-tree halt has no onRunning callback to retry a lost
        // cancellation. Keep retrying from the motion client until its ACK.
        retryVisualKickExit();
        std::lock_guard<std::mutex> traceLock(heartbeatTraceMutex_);
        if (heartbeatTrace_.size() < 128) heartbeatTrace_.push_back({sequence, sent, published});
        else ++heartbeatTraceDropped_;
    }, heartbeatExecutor_->group());
    heartbeatExecutor_->start();
    motionExecutor_->start();
}

bool RobotClient::kickSpeedSupported() const
{
    if (!bhuman_) return false;
    std::lock_guard<std::mutex> lock(motionMutex_);
    return kickSpeedSupported_ && std::chrono::steady_clock::now() - motionStatusTime_ < std::chrono::milliseconds(500);
}

bool RobotClient::interceptStepSupported() const
{
    if (!bhuman_) return false;
    std::lock_guard<std::mutex> lock(motionMutex_);
    return interceptStepSupported_ && motionReady_ && motionOwner_ == "strategy" &&
        std::chrono::steady_clock::now()-motionStatusTime_ < std::chrono::milliseconds(500);
}

bool RobotClient::motionReady() const
{
    if (!bhuman_) return true;
    std::lock_guard<std::mutex> lock(motionMutex_);
    return motionReady_ && std::chrono::steady_clock::now() - motionStatusTime_ < std::chrono::milliseconds(500);
}

RobotClient::RecoveryStatus RobotClient::motionRecovery() const
{
    std::lock_guard<std::mutex> lock(motionMutex_);
    auto result = recoveryStatus_;
    result.fresh = std::chrono::steady_clock::now() - motionStatusTime_ < std::chrono::milliseconds(500);
    result.ready = result.fresh && motionReady_;
    result.runtime_id = motionRuntime_;
    return result;
}

void RobotClient::setRecoveryAllowed(bool allowed)
{
    std::lock_guard<std::mutex> lock(motionMutex_);
    if (recoveryAllowed_ && !allowed) { ++recoveryRevocations_; lastHeartbeatAllowed_ = false; }
    recoveryAllowed_ = allowed;
    recoveryPermissionTime_ = std::chrono::steady_clock::now();
}

void RobotClient::setReentryContext(int64_t gc_stamp_ns, bool penalized, bool allowed, bool localized, bool stopPlay)
{
    std::lock_guard<std::mutex> lock(motionMutex_);
    if ((reentryAllowed_ && !allowed) || (!reentryPenalized_ && penalized)) ++gameRevocations_;
    reentryGameStampNs_ = gc_stamp_ns;
    reentryPenalized_ = penalized;
    reentryAllowed_ = allowed;
    stopPlay_ = stopPlay;
    // A new localization status can arrive after Brain checked for requests
    // but before this context snapshot. Do not attach the old calibration to
    // that new lease until Brain has consumed the request and reset its marker.
    reentryLocalized_ = localized && !localizationPending_;
    reentryContextLease_ = motionLease_;
    reentryContextTime_ = std::chrono::steady_clock::now();
}

bool RobotClient::consumeLocalizationRequest(bool* external)
{
    std::lock_guard<std::mutex> lock(motionMutex_);
    const bool pending = localizationPending_;
    if (external) *external = pending && recoveryStatus_.external_localizing;
    localizationPending_ = false;
    return pending;
}

int RobotClient::motionControlState() const
{
    std::lock_guard<std::mutex> lock(motionMutex_);
    if (std::chrono::steady_clock::now() - motionStatusTime_ >= std::chrono::milliseconds(500)) return 1;
    return motionOwner_ == "strategy" ? 3 : motionOwner_ == "localization" ? 2 : 1;
}

bool RobotClient::motionConnected() const
{
    if (!bhuman_) return true;
    std::lock_guard<std::mutex> lock(motionMutex_);
    return !motionState_.empty() && publisher->get_subscription_count() > 0 &&
        heartbeatPublisher_->get_subscription_count() > 0 &&
        std::chrono::steady_clock::now() - motionStatusTime_ < std::chrono::milliseconds(500);
}

bool RobotClient::visualKickAcknowledged(bool active) const
{
    if (!bhuman_) return true;
    std::lock_guard<std::mutex> lock(motionMutex_);
    // Closing the session does not require an independent stop to have finished.
    // Entry still requires readiness; both directions require a fresh matching ACK.
    return std::chrono::steady_clock::now() - motionStatusTime_ < std::chrono::milliseconds(500) &&
        visualAckId_ == visualRequestId_ && !visualRequestId_.empty() && visualActive_ == active &&
        (!active || motionReady_);
}

bool RobotClient::visualKickExecuting() const
{
    if (!bhuman_) return false;
    std::lock_guard<std::mutex> lock(motionMutex_);
    return std::chrono::steady_clock::now() - motionStatusTime_ < std::chrono::milliseconds(500) &&
        motionReady_ && visualActive_ && visualKickPolicy_ && !visualRequestId_.empty() &&
        visualAckId_ == visualRequestId_;
}

RobotClient::PassExecution RobotClient::executingPass() const
{
    std::lock_guard<std::mutex> lock(motionMutex_);
    return motionReady_ && visualActive_ && visualKickPolicy_ && !visualRequestId_.empty() &&
        visualAckId_ == visualRequestId_ &&
        std::chrono::steady_clock::now() - motionStatusTime_ < std::chrono::milliseconds(300) ?
        motionPass_ : PassExecution{};
}

void RobotClient::retryVisualKick(bool start)
{
    if (!bhuman_) return;
    std::lock_guard<std::mutex> lock(motionMutex_);
    if (!visualPendingRequest_ || visualPendingStart_!=start || visualPendingRequest_->uuid != visualRequestId_) return;
    const auto now = std::chrono::steady_clock::now();
    if (motionLease_.empty() || motionOwner_ != "strategy" ||
        now - motionStatusTime_ >= std::chrono::milliseconds(500) ||
        now - visualPendingSentTime_ < std::chrono::milliseconds(250)) return;
    auto header = nlohmann::json::parse(visualPendingRequest_->header);
    // Reuse the UUID and original lease: a retry cannot cancel a newer session
    // or acquire control after a handoff. Refresh only the transport timestamp.
    header["sent_at_ns"] = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    visualPendingRequest_->header = header.dump();
    publisher->publish(*visualPendingRequest_);
    visualPendingSentTime_ = now;
}

std::string RobotClient::motionStatus() const
{
    std::lock_guard<std::mutex> lock(motionMutex_);
    return motionState_ + ": " + motionError_;
}

std::string RobotClient::motionFault() const
{
    std::lock_guard<std::mutex> lock(motionMutex_);
    return motionFault_;
}

void RobotClient::publishBallObservation(int64_t stamp_ns, double real_age_ms,
                                       double vx_robot, double vy_robot, int64_t estimate_stamp_ns, int64_t valid_until_ns,
                                       double odom_x, double odom_y, double odom_yaw, const std::string &runtime_id, bool strong, bool just_hit, int avoidance_side,
                                       int pass_token, double x, double y, double direction, double speed, double goal_x, double goal_y,
                                       double intercept_seconds, bool controlled_approach)
{
    if (!bhuman_ || !std::isfinite(real_age_ms) || real_age_ms < 0. ||
        !std::isfinite(vx_robot) || !std::isfinite(vy_robot)) return;
    booster_msgs::msg::RpcReqMsg message;
    message.uuid = gen_uuid();
    message.header = "{}";
    std::string lease;
    { std::lock_guard<std::mutex> lock(motionMutex_); lease = motionLease_; }
    message.body = nlohmann::json{{"protocol", 2}, {"runtime_id", runtime_id},
        {"estimate_stamp_ns", estimate_stamp_ns}, {"valid_until_ns", valid_until_ns},
        {"reference_odometry", {odom_x, odom_y, odom_yaw}},
        {"lease", lease}, {"session", motionSession_}, {"stamp_ns", stamp_ns}, {"real_ball_age_ms", real_age_ms},
        {"vx", vx_robot}, {"vy", vy_robot}, {"kick_units", "m/s"}, {"kick_strong", strong}, {"kick_just_hit", just_hit},
        {"avoidance_side", avoidance_side}, {"pass_token", pass_token}, {"intercept_seconds", intercept_seconds},
        {"controlled_approach", controlled_approach},
        {"kick_snapshot", {x, y, direction, speed, goal_x, goal_y}}}.dump();
    ballObservationPublisher_->publish(message);
}

int RobotClient::call(booster_interface::msg::BoosterApiReqMsg msg, int traceToken, int64_t* sentNs)
{
    if (bhuman_ && msg.api_id != 2000 && msg.api_id != 2001 &&
        msg.api_id != 2004 && msg.api_id != 2038 && msg.api_id != 2008) {
        RCLCPP_ERROR(brain->get_logger(), "API %ld is not implemented by BHuman; request rejected", msg.api_id);
        return -1;
    }
    std::string uuid = gen_uuid();
    auto message = booster_msgs::msg::RpcReqMsg();
    message.uuid = uuid;
    message.body = msg.body;

    nlohmann::json req_header;
    req_header["api_id"] = msg.api_id;
    if (bhuman_) {
        std::lock_guard<std::mutex> lock(motionMutex_);
        req_header["lease"] = motionLease_;
        req_header["session"] = motionSession_;
        const auto stamp = robocup_common::time::wallNanoseconds();
        req_header["sent_at_ns"] = stamp;
        if (traceToken) req_header["pass_trace_token"] = traceToken;
        if (sentNs) *sentNs=stamp;
        if (msg.api_id == 2038) {
            visualRequestId_ = uuid;
            visualPendingStart_ = nlohmann::json::parse(msg.body).at("start").get<bool>();
            message.header = req_header.dump();
            visualPendingRequest_ = message;
            visualPendingSentTime_ = std::chrono::steady_clock::now();
        }
        // Publish under the same lock used by the retry. An old cancel must
        // never be published after a newer session starts.
        message.header = req_header.dump();
        publisher->publish(message);
        return 0;
    }
    message.header = req_header.dump();
    publisher->publish(message);
    return 0;
}

int RobotClient::moveHead(double pitch, double yaw)
{
    // Apply head joint soft limits.
    yaw = cap(yaw, brain->config->headYawLimitLeft, brain->config->headYawLimitRight);
    pitch = max(pitch, brain->config->headPitchLimitUp);

    brain->log->setTimeNow();
    auto level = (fabs(pitch > 2.0) || fabs(yaw > 2.0)) ? rerun::TextLogLevel::Error : rerun::TextLogLevel::Info;
    brain->log->log("debug/move_head", rerun::TextLog(format("pitch: %.1f, yaw: %.1f", pitch, yaw)).with_level(level));

    return call(booster_interface::CreateRotateHeadMsg(pitch, yaw));
}

int RobotClient::standUp()
{
    booster_interface::msg::BoosterApiReqMsg msg;
    msg.api_id = static_cast<int64_t>(booster::robot::b1::LocoApiId::kGetUp);
    if (bhuman_) {
        msg.body = nlohmann::json{{"max_attempts", brain->get_parameter("recovery.retry_max_count").get_value<int>()}}.dump();
        brain->log->log("RobotClient/standUp", rerun::TextLog("Requesting BHuman get-up in Custom: " + msg.body));
        return call(msg);
    }
    std::string versionLower;
    versionLower.reserve(brain->config->recoveryGetUpVersion.size());
    for (unsigned char c : brain->config->recoveryGetUpVersion) {
        versionLower.push_back(static_cast<char>(std::tolower(c)));
    }

    // SDK GetUpVersion uses kV1=0 and kV2=1 on the wire.
    const int getUpVersion =
        (versionLower == "kv2" || versionLower == "v2")
            ? kGetUpVersionV2
            : kGetUpVersionV1;
    nlohmann::json body;
    body["version"] = getUpVersion;
    msg.body = body.dump();

    brain->log->log(
        "RobotClient/standUp",
        rerun::TextLog(
            "Sending get-up request: version=" + brain->config->recoveryGetUpVersion +
            ", body=" + msg.body));
    return call(msg);
}

int RobotClient::kickBall(double kick_speed, double kick_dir, bool cancel)
{
    setVelocity(0.0, 0.0, 0.0, false, false, false); // Stop walking before kicking.
    std::this_thread::sleep_for(std::chrono::milliseconds(10)); // Leave a short gap so the controller accepts the kick command.

    std::string param = BuildRLSkillKickParams(kick_speed, kick_dir, cancel);

    booster_interface::msg::BoosterApiReqMsg msg;
    msg.api_id = kApiIdRLKickBall;
    msg.body = param;

    return call(msg);
}

int RobotClient::walkMode()
{
    if (bhuman_) return RLVisionKick(false);
    booster_interface::msg::BoosterApiReqMsg msg;
    msg.api_id = kApiIdRobocupWalk;
    nlohmann::json body;
    msg.body = body.dump();

    return call(msg);
}

int RobotClient::fancyKickBall(double kick_speed, double kick_dir, bool cancel)
{
    std::string param = BuildRLSkillKickParams(kick_speed, kick_dir, cancel);

    booster_interface::msg::BoosterApiReqMsg msg;
    msg.api_id = kApiIdRLFancyKickBall;
    msg.body = param;

    return call(msg);
}

int RobotClient::RLVisionKick(bool start, bool walkToBall)
{
    booster_interface::msg::BoosterApiReqMsg msg;
    // Both backends retain this API identifier; BHuman handles it on its own
    // request topic; speed and strong mode arrive via the paired ball observation.
    msg.api_id = kApiIdEnableVisualKickMode;
    nlohmann::json body;
    body["start"] = start;
    if (bhuman_ && start && walkToBall) body["walk_to_ball"] = true;
    std::string verLower;
    verLower.reserve(brain->config->RLVisionKickVisualKickVersion.size());
    for (unsigned char c : brain->config->RLVisionKickVisualKickVersion) {
        verLower.push_back(static_cast<char>(std::tolower(c)));
    }
    int visualKickVersion = 1; // SDK encoding uses 0 for kV1 and 1 for kV2.
    if (verLower == "kv1" || verLower == "v1") {
        visualKickVersion = 0;
    } else if (verLower == "kv2" || verLower == "v2") {
        visualKickVersion = 1;
    }
    body["version"] = visualKickVersion;
    msg.body = body.dump();
    std::cout << "RobotClient::RLVisionKick called with start=" << (start ? "true" : "false") << std::endl;
    return call(msg);
}

int RobotClient::robocupWalk()
{
    std::cout << "RobotClient::robocupWalk exit VisualKick(false)" << std::endl;

    // Only exit VisualKick mode; gait/mode switch is handled elsewhere.
    return RLVisionKick(false);
}

int RobotClient::changeRobocupMode()
{
    if (bhuman_) return motionConnected() ? 0 : -1;
    int ret = call(booster_interface::CreateChangeModeMsg(booster::robot::RobotMode::kSoccer));
    if (ret != 0) return ret;

    return RLVisionKick(false);
}

int RobotClient::enterDamping()
{
    return call(booster_interface::CreateChangeModeMsg(booster::robot::RobotMode::kDamping));
}

int RobotClient::waveHand(bool doWaveHand)
{
    return call(booster_interface::CreateWaveHandMsg(booster::robot::b1::HandIndex::kRightHand, doWaveHand ? booster::robot::b1::HandAction::kHandOpen : booster::robot::b1::HandAction::kHandClose));
}

int RobotClient::setVelocity(double x, double y, double theta, bool applyMinX, bool applyMinY, bool applyMinTheta,
                             const RollingIntercept* intercept, const team_play::Point* ballToAvoid,
                             const team_play::Point* restartBallAhead, std::optional<double> forwardLimit)
{
    const bool requestedHint=intercept!=nullptr;
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(theta)) {
        RCLCPP_ERROR(brain->get_logger(), "Non-finite velocity rejected; sending stop");
        x = y = theta = 0.;
        intercept = nullptr;
    }
    brain->log->setTimeNow();
    brain->log->log("RobotClient/setVelocity_in",
                    rerun::TextLog(format("vx: %.2f  vy: %.2f  vtheta: %.2f", x, y, theta)));

    // rerun::Collection<rerun::Vec2D> vxLine = {{0, 0}, {x, 0}};
    // rerun::Collection<rerun::Vec2D> vyLine = {{0, 0}, {0, -y}};
    // rerun::Collection<rerun::Vec2D> vthetaLine = {{0, 0}, {2.0 * cos(-theta), 2.0 * sin(-theta)}};

    // brain->log->log("robotframe/velocity",
    //                 rerun::LineStrips2D({vxLine, vyLine, vthetaLine})
    //                     .with_colors({0xFF0000FF, 0x00FF00FF, 0x0000FFFF})
    //                     .with_radii({0.05, 0.05, 0.02})
    //                     .with_draw_order(1.0));

    // Raise small commands above the controller deadband when requested.
    double minx = bhuman_ ? 0.0 : 0.3;
    double miny = bhuman_ ? 0.0 : 0.3;
    double mintheta = bhuman_ ? 0.0 : 0.3;
    if (applyMinX && fabs(x) < minx && fabs(x) > 1e-5)
        x = x > 0 ? minx : -minx;
    if (applyMinY && fabs(y) < miny && fabs(y) > 1e-5)
        y = y > 0 ? miny : -miny;
    if (applyMinTheta && fabs(theta) < mintheta && fabs(theta) > 1e-5)
        theta = theta > 0 ? mintheta : -mintheta;
    x = cap(x, brain->config->vxLimit, -brain->config->vxLimit);
    y = cap(y, brain->config->vyLimit, -brain->config->vyLimit);
    theta = cap(theta, brain->config->vthetaLimit, -brain->config->vthetaLimit);
    if (brain->isFreekickStartPlacing())
        velocity_limits::apply(x, y, theta, velocity_limits::kSetPlay);
    const bool avoidVisual = brain->get_parameter("obstacle_avoidance.vision_enable").as_bool();
    const bool retractArms = bhuman_ && brain->get_parameter("obstacle_avoidance.arm_clearance").as_bool();
    auto visual = avoidVisual || retractArms ? brain->visualObstacles() : std::vector<visual_avoidance::Obstacle>{};
    const unsigned armMask = retractArms ? visual_avoidance::nearbyArms(visual) : 0u;
    // The phase controller can change the translation within one step. Never
    // override visual avoidance when a ball-side or nearby body blocks it.
    if (intercept && avoidVisual && (visual_avoidance::nearbyArms(visual) ||
        visual_avoidance::ballApproachSide(visual,{intercept->x,intercept->y}) != 0))
        intercept = nullptr;

    const bool protectBall = ballToAvoid && std::hypot(ballToAvoid->x,ballToAvoid->y) < 2.5;
    if (protectBall) {
        if (!avoidVisual) visual.clear();
        // Like LibWalk, non-active players plan around the ball. The radius
        // includes foot width and vision error. It is a route obstacle only.
        visual.push_back({*ballToAvoid,.095,.30,false});
    }
    if (const double speed = std::hypot(x,y); (avoidVisual || protectBall) && speed > .05) {
        const auto route = visual_avoidance::steer(visual,std::atan2(y,x),speed,visualAvoidanceSide_);
        if (route.side != 0 || route.scale < .95) intercept = nullptr;
        visualAvoidanceSide_ = route.side;
        x = std::clamp(speed*route.scale*std::cos(route.heading),-brain->config->vxLimit,brain->config->vxLimit);
        y = std::clamp(speed*route.scale*std::sin(route.heading),-brain->config->vyLimit,brain->config->vyLimit);
        if (brain->isFreekickStartPlacing()) velocity_limits::apply(x,y,theta,velocity_limits::kSetPlay);
    } else visualAvoidanceSide_ = 0;
    // Steering can rotate a lateral receive command towards the incoming ball.
    if (forwardLimit) x=std::clamp(x,0.,*forwardLimit);
    // Steering and the lateral intercept can both deviate from the planned
    // waypoint. Recheck the next half second in field coordinates.
    auto& d=*brain->data;
    if (d.restartPlan && d.restartDefense && brain->isFreekickStartPlacing() &&
        brain->tree->getEntry<int>("control_state")==3) {
        const auto& from=d.robotPoseToField;
        const auto to=d.robot2field({.5*x,.5*y,0.});
        if (!d.restartDefense->segment({from.x,from.y},{to.x,to.y})) x=y=0.;
    }
    // Check the velocity after steering. Keep turning to track the ball
    // even when translation would cut across its path.
    if (restartBallAhead) {
        // Keep the physical check against the moving ball. A restricted
        // taker must also stay out of the current duel after steering, even
        // if the ball's estimated velocity would permit a following step.
        if (!ballToAvoid || !restart_touch::safeSupport({x,y},*ballToAvoid,*restartBallAhead) ||
            (team_play::restartYield(brain->data->teamIntent) &&
             !restart_touch::safeSupport({x,y},*ballToAvoid,*ballToAvoid,restart_touch::contestClearance)))
            x=y=0.;
    }
    // brain->log->log("RobotClient/velocity_out/x", rerun::Scalar(x));
    // brain->log->log("RobotClient/velocity_out/y", rerun::Scalar(y));
    // brain->log->log("RobotClient/velocity_out/theta", rerun::Scalar(theta));
    
    // Only the instantaneous velocity arrow is displayed. Its origin and
    // direction are known without simulating a five-second path.
    if (brain->log->visualDue("field/velocity")) {
        const auto &pose = brain->data->robotPoseToField;
        const double direction = -(pose.theta + std::atan2(y, x));
        const double speed = std::hypot(x, y);
        brain->log->log(
            "field/velocity",
            rerun::Arrows2D::from_vectors({{speed * std::cos(direction), speed * std::sin(direction)}})
                .with_origins({{pose.x, -pose.y}})
                .with_colors(0xCCCCCCFF)
                .with_radii(0.005)
                .with_draw_order(40));
    }
    _vx = x; _vy = y; _vtheta = theta; // Use the last command as an estimate of current velocity.
    _lastCmdTime = brain->get_clock()->now();
    if (fabs(_vx) > 1e-3 || fabs(_vy) > 1e-3 || fabs(_vtheta) > 1e-3) _lastNonZeroCmdTime = brain->get_clock()->now();
    brain->log->log("RobotClient/setVelocity_out",
        rerun::TextLog(format("vx: %.2f  vy: %.2f  vtheta: %.2f", x, y, theta)));
    auto command = booster_interface::CreateMoveMsg(x, y, theta);
    if (retractArms || (bhuman_ && intercept)) {
        auto payload = nlohmann::json::parse(command.body);
        if (retractArms) payload["arm_clearance_mask"] = armMask;
        if (bhuman_ && intercept) {
            const auto& i=*intercept;
            payload["intercept"]={{"runtime_id",i.runtime}, {"position",{i.x,i.y}},
                {"velocity",{i.vx,i.vy}}, {"reference_odometry",{i.odomX,i.odomY,i.odomYaw}},
                {"estimate_stamp_ns",i.estimateNs}, {"seen_stamp_ns",i.seenNs},
                {"estimate_sim_us",i.estimateSimUs}, {"seen_sim_us",i.seenSimUs},
                {"seconds",i.seconds}, {"yaw",i.yaw}};
        }
        command.body = payload.dump();
    }
    const int token=brain->receiveTraceToken();
    if (!token) return call(command);
    int64_t sent=0;
    const int ret=call(command,token,&sent);
    const char* hint=bhuman_ && intercept?"attached":requestedHint?"suppressed":"none";
    // Keep movement onsets in addition to periodic samples. A MOVE at the
    // policy boundary is a request, not a measured body or foot velocity.
    const int lateral=y>.08?1:y<-.08?-1:0;
    brain->log->passSample("pass/move_request",format("%d:%s:%d:%d",token,hint,lateral,ret),20.,[&] {
        return format("token=%d sent_ns=%lld rc=%d hint=%s body_mps=(%.3f,%.3f) yaw_rps=%.3f "
                      "hint_eta_s=%.3f hint_seen_ns=%lld",token,static_cast<long long>(sent),ret,hint,x,y,theta,
                      intercept?intercept->seconds:0.,static_cast<long long>(intercept?intercept->seenNs:0));
    });
    return ret;
}

int RobotClient::crabWalk(double angle, double speed) {
    double vxFactor = brain->config->vxFactor;   // Calibrate relative forward and lateral speeds to preserve direction.
    double yawOffset = brain->config->yawOffset; // Compensate for heading bias.
    double vxLimit = brain->config->vxLimit;
    double vyLimit = brain->config->vyLimit;

    // Compute the velocity command.
    double cmdAngle = angle + yawOffset;
    double vx = cos(cmdAngle) * speed * vxFactor;
    double vy = sin(cmdAngle) * speed;

    if (fabs(vy) > vyLimit) {
        vx *= vyLimit / fabs(vy);
        vy = vyLimit * fabs(vy) / vy;
    }

    return setVelocity(vx, vy, 0);
}



bool RobotClient::isStandingStill(double timeBuffer) {
    return fabs(_vx) < 1e-3 && fabs(_vy) < 1e-3 && fabs(_vtheta) < 1e-3 && brain->msecsSince(_lastNonZeroCmdTime) > timeBuffer;
}

int RobotClient::moveToPoseOnField(double tx, double ty, double ttheta, double longRangeThreshold, double turnThreshold, double vxLimit, double vyLimit, double vthetaLimit, double xTolerance, double yTolerance, double thetaTolerance, bool avoidObstacle) {
    Pose2D target_f, target_r; // Target pose in field and robot coordinates.
    static Pose2D target_temp_r; // Temporary avoidance waypoint.
    static rclcpp::Time timeEndTempTarget = brain->get_clock()->now(); // Follow the waypoint until this deadline.

    if (brain->get_clock()->now() < timeEndTempTarget) { // Continue the detour.
        target_r = target_temp_r;
        vxLimit = 0.4;
        vyLimit = 0.4;
    } else { // Resume travel to the original target.
        target_f.x = tx;
        target_f.y = ty;
        target_f.theta = ttheta;
        target_r = brain->data->field2robot(target_f);
    }

    double targetAngle = atan2(target_r.y, target_r.x);
    double targetDist = norm(target_r.x, target_r.y);

    // Long-range turning only assigns yaw; unspecified translation must stay zero.
    double vx = 0.0, vy = 0.0, vtheta = 0.0;

    // Check arrival tolerances.
    if (
        (fabs(brain->data->robotPoseToField.x - target_f.x) < xTolerance) && (fabs(brain->data->robotPoseToField.y - target_f.y) < yTolerance) && (fabs(toPInPI(brain->data->robotPoseToField.theta - target_f.theta)) < thetaTolerance))
    {
        return setVelocity(0, 0, 0);
    }

    // Long-range approach
    static double breakOscillate = 0.0;
    if (targetDist > longRangeThreshold - breakOscillate)
    {
        breakOscillate = 0.5;

        // Face the target before advancing.
        if (fabs(targetAngle) > turnThreshold)
        {
            vtheta = cap(targetAngle, vthetaLimit, -vthetaLimit);
        } else {
            vx = cap(target_r.x, vxLimit, -vxLimit);
            vtheta = cap(targetAngle, vthetaLimit, -vthetaLimit);

        }
    } else { // Fine adjustment near the target.
        breakOscillate = 0.0;
        vx = cap(target_r.x, vxLimit, -vxLimit);
        vy = cap(target_r.y, vyLimit, -vyLimit);
        vtheta = cap(target_r.theta, vthetaLimit, -vthetaLimit);
    }

    // Obstacle avoidance
    if (avoidObstacle) {
        double etc = msecsToCollide(vx, vy, vtheta); // estimated time to collide
        double eta = norm(target_r.x, target_r.y) / max(1e-5, norm(vx, vy)) * 1000;// estimated time to arrive

        auto color = 0x00FF00FF;
        if (etc < 3000) color = 0xFF0000FF;
        else if (etc < 5000) color = 0x00FF00FF;
        else color = 0x00FF00FF;

        brain->log->setTimeNow();
        brain->log->log(
            "tick/time_to_collide",
            rerun::LineStrips2D(rerun::LineStrip2D({{10., -200.}, {10. + min(etc / 10, 1260.), -200.}}))
                .with_colors(color)
                .with_radii(2.0)
                .with_draw_order(10)
                .with_labels({format("etc:  %.0fms", etc)})
        );
        if (etc < min(eta, 3000.)) {
            std::srand(std::time(0));
            vx = (std::rand() / (RAND_MAX / 0.02)) - 0.01; // step on spot, don't full stop
            vy = 0.0;
            vtheta = 0;

            auto rbtPose = brain->data->robotPoseToField;
            double theta0 = toPInPI(atan2(ty - rbtPose.y, tx - rbtPose.x) - rbtPose.theta);
            double theta1;
            double vx_temp, vy_temp;
            for (int i = 0; i < 9; i++) {
                theta1 = theta0 + M_PI / 9 * i;
                vx_temp = 0.4 * cos(theta1);
                vy_temp = 0.4 * sin(theta1);
                if (msecsToCollide(vx_temp, vy_temp, 0) > 3000) break;

                theta1 = theta0 - M_PI / 9 * i;
                vx_temp = 0.4 * cos(theta1);
                vy_temp = 0.4 * sin(theta1);
                if (msecsToCollide(vx_temp, vy_temp, 0) > 3000) break;
            }
            brain->log->log("debug/avoidObstacle", rerun::TextLog(format(
                "theta1 = %.2f",
                theta1
            )));
            target_temp_r.x = 1 * cos(theta1);
            target_temp_r.y = 1 * sin(theta1);
            timeEndTempTarget = brain->get_clock()->now() + rclcpp::Duration(3.5, 0.0);
        }
        else if (etc < min(eta, 6000.)) {
            vtheta += 0.2;
        }
    }

    return setVelocity(vx, vy, vtheta);
}

int RobotClient::moveToPoseOnField2(double tx, double ty, double ttheta, double longRangeThreshold, double turnThreshold, double vxLimit, double vyLimit, double vthetaLimit, double xTolerance, double yTolerance, double thetaTolerance, bool avoidObstacle) {
    static string mode = "longRange";
    static bool isBacking = false;
    static rclcpp::Time timeEndAvoid = brain->get_clock()->now();
    static double avoidDir = 1.0; // 1.0 for turn left, -1.0 for turn right
    const double SAFE_DIST = brain->config->safeDistance;
    const double AVOID_SECS = brain->config->avoidSecs;

    

    double range = norm(tx - brain->data->robotPoseToField.x, ty - brain->data->robotPoseToField.y);
    if (range > longRangeThreshold * (mode == "longRange" ? 0.9 : 1.0)) { // Use hysteresis when switching approach modes.
        mode = "longRange";
    } else {
        mode = "shortRange";
    }

    double vx, vy, vtheta;
    double tarDir = atan2(ty - brain->data->robotPoseToField.y, tx - brain->data->robotPoseToField.x);
    double faceDir = brain->data->robotPoseToField.theta;
    double tarDir_r = toPInPI(tarDir - faceDir); // Target bearing relative to the current heading.
    auto now = brain->get_clock()->now();
    if (mode == "longRange") { // Approach facing the target point.
        // Compute the nominal command before avoidance.
        if (fabs(tarDir_r) > turnThreshold) { // Turn toward the target.
            vx = 0.0;
            vy = 0.0;
            vtheta = tarDir_r;
        } else { // Advance while correcting the heading.
            vx = cap(range, vxLimit, -vxLimit);
            vy = 0.0;
            vtheta = tarDir_r;
        }
        // Override the nominal command when avoidance is active.
        if (avoidObstacle) {
            if (now < timeEndAvoid) { // Continue avoiding the obstacle.
                double distToObstacle = brain->distToObstacle(0);
                if (distToObstacle < SAFE_DIST / 2.0) { // Back away from a close obstacle.
                    isBacking = true;
                    timeEndAvoid = now + rclcpp::Duration(AVOID_SECS, 0.0);
                    avoidDir = brain->calcAvoidDir(tarDir_r, SAFE_DIST) > 0 ? 1.0 : -1.0;
                    vx = -0.2;
                    vy = avoidDir * 0.2;
                    vtheta = 0.0; 
                }else if (brain->distToObstacle(0) < SAFE_DIST + (isBacking ? 0.5 : 0.0)) { // Turn away from an obstacle ahead.
                    isBacking = false;
                    timeEndAvoid = now + rclcpp::Duration(AVOID_SECS, 0.0);
                    bool alwaysLeft = false;
                    brain->get_parameter("obstacle_avoidance.always_turn_left", alwaysLeft);
                    if (alwaysLeft) avoidDir = 1.0;
                    else avoidDir = brain->calcAvoidDir(tarDir_r, SAFE_DIST) > 0 ? 1.0 : -1.0;
                    vx = 0.0;
                    vy = 0.0;
                    vtheta = avoidDir * std::min(vthetaLimit, velocity_limits::kAvoidance.yaw);
                } else {
                    vx = std::min(vxLimit, velocity_limits::kAvoidance.x);
                    if (brain->distToObstacle(tarDir_r) < SAFE_DIST * 2) vxLimit *= 0.5;
                    vy = 0.0;
                    vtheta = 0.0;
                }
            } else {
                double distToObstacle = brain->distToObstacle(tarDir_r);
                if (distToObstacle < SAFE_DIST * 2) vxLimit = std::min(vxLimit, velocity_limits::kAvoidance.x);
                if (distToObstacle < SAFE_DIST) {
                    timeEndAvoid = now + rclcpp::Duration(AVOID_SECS, 0.0);
                    avoidDir = brain->calcAvoidDir(tarDir_r, SAFE_DIST) > 0 ? 1.0 : -1.0;

                    vx = 0.0;
                    vy = 0.0;
                    vtheta = 0.0;
                }
            }

            // double distToObstacle = brain->distToObstacle(tarDir_r);
            // double safeAngle = tarDir_r;
            // if (distToObstacle < SAFE_DIST) {
            //     cout << "distToObstacle < SAFE_DIST" << endl;
            //     // find a safe and close direction
            //     auto res = brain->findSafeDirections(tarDir_r, SAFE_DIST);
            //     bool leftFound = res[0] > 0.5;
            //     bool rightFound = res[2] > 0.5;
            //     double angleLeft = res[1];
            //     double angleRight = res[3];
            //     if (leftFound && rightFound) {
            //         if (fabs(angleLeft - faceDir) < fabs(angleRight - faceDir)) {
            //             safeAngle = angleLeft;
            //         } else {
            //             safeAngle = angleRight;
            //         }
            //     } else if (leftFound) {
            //         safeAngle = angleLeft;
            //     } else if (rightFound) {
            //         safeAngle = angleRight;
            //     }

            //     if (fabs(toPInPI(faceDir - tarDir_r)) - fabs(toPInPI(safeAngle - tarDir_r)) > 0) {
            //         vx = 0.5;
            //         vy = 0.0;
            //         vtheta = toPInPI(safeAngle - faceDir);
            //     } else {
            //         vx = 0.0;
            //         vy = 0.0;
            //         vtheta = toPInPI(safeAngle - faceDir);
            //     }
            // } else {

            // }
        }
    } else if (mode == "shortRange") { // Adjust position directly near the target.
        
        // Compute the nominal command before avoidance.
        vx = range * cos(tarDir_r);
        vy = range * sin(tarDir_r);
        vtheta = toPInPI(ttheta - faceDir); // Align with the final heading.
        if (fabs(vx) < xTolerance && fabs(vy) < yTolerance && fabs(vtheta) < thetaTolerance) {
            vx = 0.0;
            vy = 0.0;
            vtheta = 0.0;
        }


        if (avoidObstacle) { // Override the command if an obstacle blocks the route.
            double distToObstacle = brain->distToObstacle(tarDir_r);
            // TODO Back away if clearance is too small.
            if (distToObstacle < SAFE_DIST) {
                vx = 0.0;
                vy = 0.0;
                vtheta = tarDir_r; // Keep the target and obstacle in view while turning.
            }
        }
    }

    vx = cap(vx, vxLimit, -vxLimit);
    vy = cap(vy, vyLimit, -vyLimit);
    vtheta = cap(vtheta, vthetaLimit, -vthetaLimit); 
    if (avoidObstacle && (now < timeEndAvoid || brain->distToObstacle(tarDir_r) < SAFE_DIST * 2.0))
        velocity_limits::apply(vx, vy, vtheta, velocity_limits::kAvoidance);
    return setVelocity(vx, vy, vtheta);
}

int RobotClient::moveToPoseOnField3(double tx, double ty, double ttheta, double longRangeThreshold, double turnThreshold, double vxLimit, double vyLimit, double vthetaLimit, double xTolerance, double yTolerance, double thetaTolerance, bool avoidObstacle) {
    static string mode = "longRange";
    static bool should_avoid_in_move = false;
    bool isFreekickStartPlacing = brain->isFreekickStartPlacing();

    const double SAFE_DIST = isFreekickStartPlacing ? brain->get_parameter("obstacle_avoidance.freekick_start_placing_safe_distance").get_value<double>() : brain->config->safeDistance;
    const double AVOID_SECS = isFreekickStartPlacing ? brain->get_parameter("obstacle_avoidance.freekick_start_placing_avoid_secs").get_value<double>() : brain->config->avoidSecs;

    double range = norm(tx - brain->data->robotPoseToField.x, ty - brain->data->robotPoseToField.y);
    if (range > longRangeThreshold * (mode == "longRange" ? 0.9 : 1.0)) { // Use hysteresis when switching approach modes.
        mode = "longRange";
    } else {
        mode = "shortRange";
    }

    double vx, vy, vtheta;
    double tarDir = atan2(ty - brain->data->robotPoseToField.y, tx - brain->data->robotPoseToField.x);
    double faceDir = brain->data->robotPoseToField.theta;
    double tarDir_r = toPInPI(tarDir - faceDir); // Target bearing relative to the current heading.
    if (mode == "longRange") { // Approach facing the target point.
        // brain->log->log("debug/freekick_position", rerun::TextLog(format(
        //         "long range"
        // )));
        // Compute the nominal command before avoidance.
        if (fabs(tarDir_r) > turnThreshold) { // Turn toward the target.
            vx = 0.0;
            vy = 0.0;
            vtheta = tarDir_r;
        } else { // Advance while correcting the heading.
            vx = cap(range, vxLimit, -vxLimit);
            vy = 0.0;
            vtheta = tarDir_r;
        }
        // Override the nominal command when avoidance is active.
        if (avoidObstacle) {
            double mostViableDir = 0; // Preferred avoidance heading.
            double distToObstacleMostViable = brain->distToObstacle(0); // Clearance along that heading.
            for (size_t i = 1; i <= 10; i++)
            {
                double tarDir_r_temp = toPInPI(0 + M_PI / 10 * i);
                double distToObstacle_temp = brain->distToObstacle(tarDir_r_temp);
                if (distToObstacle_temp > SAFE_DIST) {
                    mostViableDir = tarDir_r_temp;
                    break;
                }

                tarDir_r_temp = toPInPI(0 - M_PI / 10 * i);
                distToObstacle_temp = brain->distToObstacle(tarDir_r_temp);
                if (distToObstacle_temp > SAFE_DIST) {
                    mostViableDir = tarDir_r_temp;
                    break;
                }
            }
            if (should_avoid_in_move) { // Continue avoiding the obstacle.
                double distToObstacle = brain->distToObstacle(0);
                // brain->log->log("debug/freekick_position", rerun::TextLog(format(
                //         "side move distToObstacle: %.2f, SAFE_DIST: %.2f",
                //         distToObstacle, SAFE_DIST
                // )));
                vx = 0;
                vy = (mostViableDir - tarDir_r > 0 ? 0.3 : -0.3); // Sidestep toward the clearest heading.
                vtheta = 0.0;
                if (distToObstacle < SAFE_DIST) { // Sidestep near an obstacle.
                    should_avoid_in_move = true;
                } else {
                    vx = std::min(vxLimit, velocity_limits::kAvoidance.x);
                    if (brain->distToObstacle(tarDir_r) < SAFE_DIST * 2) vxLimit *= 0.5;
                    vy = 0.0;
                    vtheta = 0.0;
                    should_avoid_in_move = false; // End the detour.
                }
            } else {
                double distToObstacle = brain->distToObstacle(tarDir_r);
                if (distToObstacle < SAFE_DIST * 3) vxLimit = std::min(vxLimit, velocity_limits::kAvoidance.x);
                if (distToObstacle < SAFE_DIST) {
                    should_avoid_in_move = true; // Begin the detour.

                    // brain->log->log("debug/freekick_position", rerun::TextLog(format(
                    //         "long range zero case"
                    // )));

                    vx = 0.0;
                    vy = 0.0;
                    vtheta = 0.0;
                }
            }

        }
    } else if (mode == "shortRange") { // Adjust position directly near the target.
        // brain->log->log("debug/freekick_position", rerun::TextLog(format(
        //     "shortRange"
        // )));
       // Compute the nominal command before avoidance.
        vx = range * cos(tarDir_r);
        vy = range * sin(tarDir_r);
        vtheta = toPInPI(ttheta - faceDir); // Align with the final heading.
        if (fabs(vx) < xTolerance && fabs(vy) < yTolerance && fabs(vtheta) < thetaTolerance) {
            vx = 0.0;
            vy = 0.0;
            vtheta = 0.0;

            // brain->log->log("debug/freekick_position", rerun::TextLog(format(
            //     "shortRange zero case"
            // )));
        }


        if (avoidObstacle) { // Override the command if an obstacle blocks the route.
            double distToObstacle = brain->distToObstacle(tarDir_r);

            double mostViableDir = tarDir_r; // Preferred avoidance heading.
            double distToObstacleMostViable = distToObstacle; // Clearance along that heading.
            for (size_t i = 1; i <= 10; i++)
            {
                double tarDir_r_temp = toPInPI(tarDir_r + M_PI / 10 * i);
                double distToObstacle_temp = brain->distToObstacle(tarDir_r_temp);
                if (distToObstacle_temp > SAFE_DIST) {
                    mostViableDir = tarDir_r_temp;
                    break;
                }

                tarDir_r_temp = toPInPI(tarDir_r - M_PI / 10 * i);
                distToObstacle_temp = brain->distToObstacle(tarDir_r_temp);
                if (distToObstacle_temp > SAFE_DIST) {
                    mostViableDir = tarDir_r_temp;
                    break;
                }
            }

            if (distToObstacle < SAFE_DIST) {
                // brain->log->log("debug/freekick_position", rerun::TextLog(format(
                //     "shot range: %.2f, SAFE_DIST: %.2f",
                //     distToObstacle, SAFE_DIST
                // )));
                vx = 0.0;
                vy = mostViableDir == tarDir_r ? 0.0 : (mostViableDir - tarDir_r > 0 ? 0.2 : -0.2); // Sidestep toward the clearest heading.
                vtheta = tarDir_r; // Keep the target and obstacle in view while turning.
            }
        }
    }

    vx = cap(vx, vxLimit, -vxLimit);
    vy = cap(vy, vyLimit, -vyLimit);
    vtheta = cap(vtheta, vthetaLimit, -vthetaLimit); 
    if (avoidObstacle && (should_avoid_in_move || brain->distToObstacle(tarDir_r) < SAFE_DIST * 3.0))
        velocity_limits::apply(vx, vy, vtheta, velocity_limits::kAvoidance);
    return setVelocity(vx, vy, vtheta);
}

double RobotClient::msecsToCollide(double vx, double vy, double vtheta, double maxTime) {
    auto robots = brain->data->getRobots();

    if (robots.size() == 0) return maxTime; // No nearby robots.
    if (vx < 1e-3 && vy < 1e-3) return maxTime; // Skip the prediction and avoid division by zero for small command values.

    brain->log->setTimeNow();

    // Approximate motion as straight-line travel, ignoring vtheta.
    double x0 = brain->data->robotPoseToField.x;
    double y0 = brain->data->robotPoseToField.y;
    double robotTheta = brain->data->robotPoseToField.theta;

    Line path = {
        x0, y0,
        x0 + vx * cos(robotTheta) * maxTime / 1000, y0 + vy * sin(robotTheta) * maxTime / 1000
    };

    double minDist = 1e6;
    const double SAFE_DIST = 0.6;
    for (int i = 0; i < robots.size(); i++) {
        auto pose = robots[i].posToField;
        Point2D p = {pose.x, pose.y};
        double distToPath = pointMinDistToLine(p, path);
        brain->log->log("debug/msecsToCollide", rerun::TextLog(format(
            "i = %d, rbt at (%.2f, %.2f), obstacle at (%.2f, %.2f), distToPath = %.2f",
            i, x0, y0, p.x, p.y, distToPath
        )));
        if (distToPath < SAFE_DIST) {
            Line line = {x0, y0, pose.x, pose.y};
            double angle = angleBetweenLines(line, path);
            double l = norm(pose.x - x0, pose.y - y0);
            double d = l*cos(angle) - sqrt(SAFE_DIST*SAFE_DIST - l*l*sin(angle)*sin(angle));
            brain->log->log("debug/msecsToCollide", rerun::TextLog(format(
                "angle: %.2f, l: %.2f, d: %.2f",
                angle, l, d
            )));
            if (d < minDist) minDist = d;
        }
    }

    return min(maxTime, minDist / norm(vx, vy) * 1000);
}
