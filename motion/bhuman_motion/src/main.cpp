#include "bhuman_motion/core.hpp"
#include <robocup_common/time.hpp>
#include "bhuman_motion/onnx_policy.hpp"
#include "bhuman_motion/sensor_gaps.hpp"
#include "bhuman_motion/strategy_run.hpp"
#include "bhuman_motion/walk_resume.hpp"
#include "bhuman_motion/handoff_source.hpp"

#include <booster/robot/b1/b1_loco_client.hpp>
#include <booster/robot/channel/channel_publisher.hpp>
#include <booster/robot/channel/channel_subscriber.hpp>
#include <booster/idl/b1/Kick.h>
#include <booster/idl/b1/LowCmd.h>
#include <booster/idl/b1/LowState.h>
#include <booster/idl/b1/RemoteControllerState.h>
#include <booster/idl/b1/Odometer.h>
#include <booster/idl/rpc/RpcReqMsg.h>
#include <booster/idl/rpc/RpcRespMsg.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <pthread.h>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string_view>
#include <thread>
#include <utility>
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>

namespace bm = bhuman_motion;
using robocup_common::time::nanosecondsBetween;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using booster::robot::ChannelPublisher;
using booster::robot::ChannelSubscriber;
namespace {
constexpr double kControlDeadlineSeconds = .05;
constexpr double kExternalModeTimeout = 3.;
constexpr double kExternalWaitTimeout = 30.;
constexpr double kGetUpFeedbackGrace = .025; // damping only beyond the normal LowState deadline
enum class ExternalPhase { idle, waiting, damping, switching, getting_up, preparing, holding, localizing, draining };
enum class ExternalSession { current, heartbeat_gap, heartbeat_lost, owner_lost, competing_session, run_revoked };
enum class ModeJob { idle, queued, sending, done };
constexpr int kEnterCustomApi = 3000; // operator request, isolated from factory RPC APIs
constexpr int kCompensationCalibrationBeginApi = 3001;
constexpr int kCompensationCalibrationEndApi = 3002;
constexpr int kFactoryRequestRefused = 501; // SDK kRpcStatusCodeServerRefused
constexpr int kGetUpApi = 2008;
constexpr double kTakeoverStillSeconds = .3;
constexpr double kArmPrimeSeconds = .05, kArmConfirmTimeout = 4., kArmDrainSeconds = 1.5;
constexpr float kTakeoverJointSpeed = .5f, kTakeoverGyroSpeed = .3f;
volatile std::sig_atomic_t interrupted = 0;
void signalHandler(int) { interrupted = 1; }
double nowSeconds() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }
int64_t wallNanoseconds() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
}
std::string localTimestamp(int64_t nanoseconds) {
  const auto seconds = static_cast<std::time_t>(nanoseconds / 1000000000LL);
  std::tm value{};
  localtime_r(&seconds, &value);
  std::ostringstream text;
  text << std::put_time(&value, "%Y-%m-%dT%H:%M:%S") << '.' << std::setw(3) << std::setfill('0')
       << (nanoseconds % 1000000000LL) / 1000000 << std::put_time(&value, "%z");
  return text.str();
}

float finiteFloat(const Json& value) {
  const float f = value.get<float>();
  if (!std::isfinite(f)) throw std::invalid_argument("non-finite command");
  return f;
}

booster::robot::ChannelSubscriberOptions sensorOptions() {
  booster::robot::ChannelSubscriberOptions options;
  options.executor_options.queue_capacity = 1;
  options.executor_options.overflow_policy = booster::common::DdsExecutorOverflowPolicy::kLatestOnly;
  options.executor_options.dispatch_mode = booster::common::DdsExecutorDispatchMode::kDedicated;
  return options;
}

booster::robot::ChannelSubscriberOptions heartbeatOptions() {
  booster::robot::ChannelSubscriberOptions options;
  options.reliable = true;
  options.executor_options.queue_capacity = 32;
  options.executor_options.dispatch_mode = booster::common::DdsExecutorDispatchMode::kDedicated;
  return options;
}

// The lock is held for the entire process lifetime, including shutdown damping.
class InstanceLock {
 public:
  InstanceLock() {
    fd_ = ::open("/tmp/robocup_bhuman_motion.lock", O_CREAT | O_RDWR | O_CLOEXEC, 0660);
    if (fd_ < 0 || ::flock(fd_, LOCK_EX | LOCK_NB) != 0)
      throw std::runtime_error("another bhuman_motion process holds the robot control lock");
  }
  ~InstanceLock() { if (fd_ >= 0) ::close(fd_); }
 private:
  int fd_ = -1;
};

// Shared by the runtime and deployment helper. Updates cannot race a takeover.
class DeploymentGate {
 public:
  DeploymentGate() {
    fd_ = ::open("/tmp/robocup_bhuman_deploy.lock", O_CREAT | O_RDWR | O_CLOEXEC, 0660);
    if (fd_ < 0) throw std::runtime_error("cannot open deployment gate");
  }
  ~DeploymentGate() { ::close(fd_); }
  bool acquire() { return ::flock(fd_, LOCK_SH | LOCK_NB) == 0; }
  void release() { ::flock(fd_, LOCK_UN); }
 private:
  int fd_;
};

struct Request { int api; Json body; std::string uuid, session, lease; double received; double transport_ms = 0.; int64_t sent_ns = 0, callback_ns = 0; };
struct RemoteEvent { booster_interface::msg::RemoteControllerState state; double received; };

// The K1 remote sends changes, not a stream of key repeats. Keep the
// direction until release; advance the target on the motion clock.
struct RemoteHead {
  int yaw = 0, pitch = 0;
  double repeat_after = 0., resume_at = 0.;
  bool blocked = false;

  bool held() const { return yaw || pitch; }
  bool overrides(double now) const { return held() || now < resume_at; }

  void cancel() {
    blocked = blocked || held();
    yaw = pitch = 0;
    resume_at = 0.;
  }

  void input(const booster_interface::msg::RemoteControllerState& joy, bool enabled, double now) {
    const int horizontal = (joy.hat_l() || joy.hat_lu() || joy.hat_ld()) -
                           (joy.hat_r() || joy.hat_ru() || joy.hat_rd());
    const int vertical = (joy.hat_d() || joy.hat_ld() || joy.hat_rd()) -
                         (joy.hat_u() || joy.hat_lu() || joy.hat_ru());
    if (!horizontal && !vertical) {
      if (held()) resume_at = now + .8;
      yaw = pitch = 0;
      blocked = false;
    } else if (!enabled || blocked || joy.lt() || joy.rt() || joy.lb() || joy.rb()) {
      cancel();
      blocked = true;  // require release after a mode switch or a chord
    } else if (horizontal != yaw || vertical != pitch) {
      yaw = horizontal;
      pitch = vertical;
      repeat_after = now + .1;
    }
  }
};

struct PairedBall { bm::BallSample sample; std::string session, lease; };
struct AuxRecord {
  Eigen::Vector2f velocity;
  double age, estimate_age, remaining;
  Eigen::Vector3f reference_odometry;
  std::string session, lease;
  bool strong, just_hit, controlled_approach;
  int avoidance_side, pass_token;
  float intercept_seconds;
  bm::ApproachConstraint constraint{};
  unsigned arm_mask = 0;
  std::optional<Eigen::Vector2f> kick_velocity{};
  int64_t plan_stamp_ns = 0;
  bm::DuelPath duel_path = bm::DuelPath::legacy;
};

class Runtime {
 public:
  Runtime(bm::Config config, bm::OnnxPolicy& policy, const std::string& gap_log_path, const std::string& loop_log_path,
          const std::string& strategy_run_dir)
      : strategy_run_(strategy_run_dir), config_(std::move(config)), core_(config_, policy), recovery_(config_.recovery), get_up_motion_(config_, policy), reentry_(config_.reentry), sensor_gaps_(config_.sensor_timeout),
        gap_log_path_(gap_log_path), loop_log_path_(loop_log_path),
        command_pub_("rt/joint_ctrl"), status_pub_("rt/bhuman_motion/status", true),
        control_response_pub_("rt/bhuman_motion/control_response", true),
        odom_pub_("rt/bhuman_motion/odometer"), odom_stamped_pub_("rt/bhuman_motion/odometry"),
        sensor_sub_("rt/low_state", [this](const void* p) { onSensors(p); }, sensorOptions()),
        request_sub_("rt/bhuman_motion/request", [this](const void* p) { onRequest(p); }, true),
        heartbeat_sub_("rt/bhuman_motion/heartbeat", [this](const void* p) { onHeartbeat(p); }, heartbeatOptions()),
        kick_sub_("rt/kick_ball", [this](const void* p) { onKick(p); }, true),
        aux_sub_("rt/bhuman_motion/ball_observation", [this](const void* p) { onAux(p); }, true),
        remote_sub_(config_.remote_topic, [this](const void* p) { onRemote(p); }, true) {
    const auto loop_parent = std::filesystem::path(loop_log_path_).parent_path();
    if (!loop_parent.empty()) std::filesystem::create_directories(loop_parent);
    loop_log_.open(loop_log_path_, std::ios::app);
    if (!loop_log_) throw std::runtime_error("cannot open control loop log: " + loop_log_path_);
    loop_log_ << Json{{"event", "session_start"}, {"runtime_id", runtime_id_},
                     {"time", localTimestamp(wallNanoseconds())}, {"threshold_ms", kControlDeadlineSeconds * 1000.},
                     {"control_deadline_damping", config_.control_deadline_damping}}.dump() << std::endl;
    const auto parent = std::filesystem::path(gap_log_path_).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    gap_log_.open(gap_log_path_, std::ios::app);
    if (!gap_log_) throw std::runtime_error("cannot open sensor gap log: " + gap_log_path_);
    gap_log_ << Json{{"event", "session_start"}, {"runtime_id", runtime_id_},
                    {"time", localTimestamp(wallNanoseconds())},
                    {"threshold_ms", config_.sensor_timeout * 1000.},
                    {"sensor_timeout_damping", config_.sensor_timeout_damping}}.dump() << std::endl;
    booster::robot::ChannelFactory::Instance()->Init(config_.domain, config_.interface);
    client_.Init();
    command_pub_.InitChannel();
    status_pub_.InitChannel();
    control_response_pub_.InitChannel();
    odom_pub_.InitChannel();
    odom_stamped_pub_.InitChannel();
    sensor_sub_.InitChannel();
    request_sub_.InitChannel();
    heartbeat_sub_.InitChannel();
    kick_sub_.InitChannel();
    aux_sub_.InitChannel();
    remote_sub_.InitChannel();
    low_cmd_.cmd_type(booster_interface::msg::SERIAL);
    low_cmd_.motor_cmd(std::vector<booster_interface::msg::MotorCmd>(bm::kJoints));
    mode_thread_ = std::thread([this] { monitorMode(); });
  }

  ~Runtime() {
    // Do not command any mode if this process never took control.
    if (owns_control_) {
      mode_request_.store(0);
      const auto deadline = Clock::now() + std::chrono::milliseconds(200);
      while (Clock::now() < deadline) {
        writeDamping();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    }
    running_.store(false);
    if (mode_thread_.joinable()) mode_thread_.join();
    if (owns_control_) client_.ChangeMode(booster::robot::RobotMode::kDamping);
    // Stop callbacks before destroying the mutex and their captured state.
    remote_sub_.CloseChannel();
    aux_sub_.CloseChannel(); kick_sub_.CloseChannel(); request_sub_.CloseChannel(); heartbeat_sub_.CloseChannel(); sensor_sub_.CloseChannel();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      sensor_gaps_.finish(nowSeconds(), wallNanoseconds());
    }
    gap_log_running_.store(false);
    if (gap_log_thread_.joinable()) gap_log_thread_.join();
    control_response_pub_.CloseChannel();
    odom_stamped_pub_.CloseChannel();
    odom_pub_.CloseChannel(); status_pub_.CloseChannel(); command_pub_.CloseChannel();
  }

  void run() {
    gap_log_thread_ = std::thread([this] { logSensorGaps(); });
    // Elevate only the control thread, after DDS/RPC workers have been created.
    sched_param scheduling{};
    scheduling.sched_priority = 5;
    const int scheduling_error = ::pthread_setschedparam(::pthread_self(), SCHED_FIFO, &scheduling);
    realtime_control_ = scheduling_error == 0;
    if (!realtime_control_)
      std::cerr << "Control realtime scheduling unavailable: " << std::strerror(scheduling_error) << '\n';
    else std::cout << "Control thread: SCHED_FIFO priority 5" << std::endl;
    auto next = Clock::now();
    double previous = nowSeconds(), next_policy = previous, next_status = previous, next_snapshot = previous;
    double next_ball_log = previous;
    int64_t last_snapshot_stamp = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      loop_gaps_.valid(previous, wallNanoseconds());
    }
    while (!interrupted) {
      next += std::chrono::milliseconds(2);
      double now = nowSeconds();
      const int64_t loop_wall = wallNanoseconds();
      loop_interval_ms_ = (now - previous) * 1000.;
      const bool actuating = active_ || recovery_.phase() == bm::FallRecovery::Phase::getting_up;
      if (actuating) max_active_loop_ms_ = std::max(max_active_loop_ms_, loop_interval_ms_);
      bm::Sensors sensors;
      std::deque<Request> requests;
      std::optional<PairedBall> ball;
      std::deque<RemoteEvent> remote_events;
      bool remote_overflow;
      std::string input_error;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        loop_gaps_.poll(now, loop_wall, actuating);
        loop_gaps_.valid(now, loop_wall); // one completed interval per delayed control iteration
        loop_gap_count_ = loop_gaps_.count();
        loop_last_gap_ms_ = loop_gaps_.lastGapMs();
        loop_max_gap_ms_ = loop_gaps_.maxGapMs();
        loop_gap_log_dropped_ = loop_gaps_.dropped();
        sensors = latest_sensors_;
        sensor_gaps_.poll(now, wallNanoseconds(), actuating);
        sensor_gap_count_ = sensor_gaps_.count();
        sensor_gap_open_ = sensor_gaps_.open();
        sensor_last_gap_ms_ = sensor_gaps_.lastGapMs();
        sensor_max_gap_ms_ = sensor_gaps_.maxGapMs();
        sensor_gap_log_dropped_ = sensor_gaps_.dropped();
        requests.swap(requests_);
        remote_events.swap(remote_events_);
        remote_overflow = std::exchange(remote_overflow_, false);
        ball.swap(paired_ball_);
        input_error.swap(input_error_);
      }
      // Callbacks may have supplied a sample after this tick initially read the
      // clock. Validate the snapshot against a time taken after it was copied.
      now = nowSeconds();
      if (!input_error.empty()) error_ = input_error;
      sensors_ = sensors;
      sensor_fresh_ = sensors.valid() && now - sensors.time <= config_.sensor_timeout;
      const bool was_holding = sensor_hold_;
      sensor_hold_ = active_ && !sensor_fresh_ && !config_.sensor_timeout_damping;
      if (sensor_hold_ && !was_holding) {
        // Pause inference and clear queued motion. Do not issue a mode transition.
        stopMotion("sensor_timeout");
        core_.clearBall();
        remote_velocity_.setZero(); remote_centered_ = false;
      }
      // A cached request from the hold (including the first good input
      // batch) is not a new gait or visual-kick authorization.
      if (sensor_hold_ || was_holding) resume_input_after_ = now;
      if (active_ && mode_.load() == 3 && sensor_fresh_ && pastFallAngle()) {
        if (recovery_.running() || externalBusy()) fault("recovery_fall_detected"); // fell again during standing preparation
        else detectFall(now);
      }
      if (sensor_fresh_) core_.observe(sensors, !recovery_.needed() && !externalBusy());
      bool still = sensors.valid() && now - sensors.time <= config_.sensor_timeout &&
          sensors.gyro.cwiseAbs().maxCoeff() <= kTakeoverGyroSpeed;
      for (std::size_t j = 10; j < bm::kJoints; ++j)
        still = still && std::abs(sensors.dq[j]) <= kTakeoverJointSpeed;
      const int standing_mode = mode_.load();
      if (!still || !bm::handoffSourceMode(standing_mode) || standing_mode != stationary_mode_)
        stationary_since_ = 0.;
      if (still && bm::handoffSourceMode(standing_mode) && stationary_since_ == 0.) stationary_since_ = now;
      stationary_mode_ = standing_mode;
      if (active_ && mode_.load() == 3 && !recovery_.needed() &&
          (owner_ == "strategy" || owner_ == "localization") && sessionAlive(owner_session_, now))
        reentry_.qualify(owner_session_, now);
      // A start request must see the ball received in this same input batch.
      // Ownership changes below clear it, so an old lease cannot seed a new one.
      if (ball && ball->sample.received > resume_input_after_ && ball->session == owner_session_ && ball->lease == owner_lease_ && !owner_session_.empty()) core_.setBall(ball->sample);
      // Apply at most one heartbeat per control tick. A deny and a later grant
      // must never collapse into one permission before the state machines run.
      serviceHeartbeat();
      // A calibration client is never a strategy heartbeat source. Only fresh
      // neck targets on its dedicated lease keep the manual stand reserved.
      if (calibration_ && (now >= calibration_->expires || !calibrationStance()))
        releaseCalibration("timeout or stance lost");
      for (const Request& request : requests) handle(request, now);
      if (!externalBusy()) updateReentry(now);
      if (!reentryMovementAllowed(now) && owner_ == "strategy" && (visual_ || velocity_time_ != 0.))
        stopMotion("penalty_reentry_waiting");
      external_status_watch_.store(externalBusy());
      factory_watch_.store(externalBusy() || waiting_mode_ || arm_draining_ ||
                           (!active_ && (!owns_control_ || mode_.load() != 3)));
      if (remote_overflow) disconnectRemote();
      else for (const auto& event : remote_events) handleRemote(event, now);
      const auto remote_publishers = remote_publications_.load();
      // This K1 exposes two writers. Losing one must stop a held velocity even if the other remains.
      if (remote_connected_ && (remote_publishers == 0 || remote_publishers < remote_publishers_)) disconnectRemote();
      remote_publishers_ = remote_publishers;
      const int64_t previous_recovery_stamp = recovery_completed_stamp_ns_;
      if (!externalBusy() && !owner_run_.empty() && !strategy_run_.matches(owner_run_)) {
        if (recovery_.needed()) fault("strategy_stopped", mode_.load() == 3);
        else selectOwner("manual", "", "strategy_stopped");
      }
      updateExternal(now, next_policy);
      // Strategy shutdown returns control to manual; stale clients cannot reclaim it.
      if (!owner_session_.empty() && !sessionAlive(owner_session_, now) && !canPauseRecovery() && !externalBusy()) {
        const auto session = owner_session_;
        const bool retry_python = pythonRecoveryClient() && session == walk_resume_.session();
        const auto previous_owner = walk_resume_owner_;
        selectOwner("manual", "", "heartbeat_timeout");
        if (retry_python) {
          // A stalled but still started Python client may re-establish a
          // factory baseline. Retain identity only, never its lease or grants.
          walk_resume_retry_ = WalkResumeRetry{session, previous_owner, now, 0.};
          logMotionEvent("factory_walk_resume_heartbeat_lost", "waiting for the same strategy in Prepare or Damping");
        }
      }
      if (!calibration_ && owner_ == "manual" && remote_connected_ && remote_centered_ && !stopping_) {
        velocity_ = remote_velocity_;
        velocity_time_ = now;
      }
      if (!externalBusy() && !active_ && !waiting_mode_ && !arm_draining_ && owns_control_ && mode_.load() != 3 &&
          now - mode_time_.load() < config_.mode_timeout && mode_request_.load() == -1) {
        owns_control_ = false;
        if (!recovery_.running()) deployment_gate_.release();
      }

      if (recovery_.phase() == bm::FallRecovery::Phase::getting_up && now-previous > kControlDeadlineSeconds)
        failGetUp("recovery_control_deadline_missed", now);
      const bool recovery_wrote = updateRecovery(now, next_policy);
      updateWalkResume(now);
      updateArming(now, next_policy);
      if (!remoteHeadAllowed(now)) remote_head_.cancel();
      else if (remote_head_.held() && now >= remote_head_.repeat_after)
        moveRemoteHead(45.f * static_cast<float>(std::clamp(now - previous, 0., .02)));
      if (active_) {
        if (!sensor_fresh_ && config_.sensor_timeout_damping) fault("low_state_timeout");
        else if (now - mode_time_.load() > config_.mode_timeout) fault("robot_mode_timeout");
        else if (mode_.load() != 3) fault("custom_mode_lost", false);
        else if (config_.control_deadline_damping && now - previous > kControlDeadlineSeconds)
          fault("control_deadline_missed");
      }
      if (active_) {
        const bool alive = owner_ == "manual" || sessionAlive(owner_session_, now);
        if (!alive && (visual_ || velocity_time_ != 0.)) stopMotion("heartbeat_timeout");
        else if (visual_) {
          if (core_.ballFresh(now)) visual_ball_lost_at_ = -1.;
          else if (!walk_to_ball_ || (visual_ball_lost_at_ >= 0. && now-visual_ball_lost_at_ > .65))
            stopMotion("ball_timeout");
          else if (visual_ball_lost_at_ < 0.) visual_ball_lost_at_ = now;
        }
        if (sensor_fresh_) core_.advance(std::clamp(now - previous, 0., .02));
        if (sensor_fresh_ && now >= next_policy) {
          next_policy = now + .02;
          const Eigen::Vector3f velocity = alive && !recovery_.running() && !externalBusy() && reentryMovementAllowed(now) && !stopping_ && now - velocity_time_ <= config_.command_timeout
              ? velocity_ : Eigen::Vector3f::Zero();
          try {
            const double inference_start = nowSeconds();
            const bool arms = alive && owner_ == "strategy" && !stopping_ && !recovery_.needed() &&
                !externalBusy() && reentryMovementAllowed(now) && !walkResumeStandOnly(now) &&
                now - velocity_time_ <= config_.command_timeout;
            core_.setArmClearance(arms ? arm_clearance_mask_ : 0u, arms ? keeper_mask_ : 0u);
            const auto* intercept = alive && owner_ == "strategy" && !walkResumeStandOnly(now) && !visual_ && !recovery_.needed() &&
                !externalBusy() && reentryMovementAllowed(now) && !stopping_ && intercept_ &&
                now <= intercept_->valid_until ? &*intercept_ : nullptr;
            const bool keep_stepping = arms && !visual_ && !intercept && !keeper_mask_ &&
                disable_standing_ && velocity_time_ > 0. && now - velocity_time_ <= .15;
            core_.step(now, velocity, visual_, head_pitch_, head_yaw_, walk_to_ball_, intercept, keep_stepping);
            const auto& output = core_.output();
            if (output.intercept_active && now >= next_intercept_log_) {
              next_intercept_log_ = now+.10;
              logMotionEvent("intercept_step", "rolling_ball");
            }
            inference_ms_ = (nowSeconds() - inference_start) * 1000.;
            if (inference_ms_ > 20.) fault("policy_deadline_missed");
            if (stopping_ && !core_.output().walking && !core_.output().preparing) {
              logMotionEvent("stop_completed", stop_reason_);
              stopping_ = false;
              stop_reason_.clear();
              velocity_.setZero();
              velocity_time_ = 0.;
            }
          } catch (const std::exception& e) { fault(std::string("policy_error: ") + e.what()); }
        }
        if (active_) {
          if (sensor_hold_) {
            // Keep q/kp/kd/tau exactly as last sent; no stale-state inference or gain modulation.
            if (!command_pub_.Write(&low_cmd_)) fault("joint_command_write_failed");
          } else writeCommand();
        }
      }
      if (!custom_pending_.empty()) {
        const bool settled = active_ && !core_.output().preparing && !stopping_ &&
            recoveryStill() && recoveryStanding();
        if (!settled) custom_stable_since_ = 0.;
        else if (custom_stable_since_ == 0.) custom_stable_since_ = now;
        if (now - arm_time_ > kArmConfirmTimeout + config_.prepare_seconds + 3.) fault("custom_stand_not_settled");
      }
      if (!custom_pending_.empty() && custom_stable_since_ != 0. &&
          now - custom_stable_since_ >= .5) {
        // Discard all input received before readiness. No artificial neutral event is required.
        remote_velocity_.setZero(); velocity_.setZero(); velocity_time_ = 0.;
        remote_centered_ = true;
        manual_input_after_ = now;
        controlResponse(custom_pending_, "ready", "Custom mode and BHuman manual control are ready");
        custom_pending_.clear();
        if (!walk_resume_pending_session_.empty()) {
          const auto session = std::exchange(walk_resume_pending_session_, {});
          const auto owner = walk_resume_owner_;
          const double stand_until = walk_resume_allowed_until_, move_until = walk_resume_movement_until_;
          selectOwner(owner, owner == "manual" ? "" : session, "factory_walk_resumed");
          walk_resume_.authorize(session);
          walk_resume_owner_ = owner;
          walk_resume_allowed_until_ = stand_until;
          walk_resume_movement_until_ = move_until;
          if (owner != "manual") walk_resume_hold_session_ = session;
          ++localization_generation_;
          logMotionEvent("factory_walk_resumed", "zero-speed Custom ready; fresh Demo localization required");
        }
        logMotionEvent("custom_handoff_ready", "zero-speed preparation complete and standing stable");
      }
      const bool walk_bridge = external_phase_ == ExternalPhase::switching && external_from_ == 2 &&
          sensor_fresh_ && recoveryStanding() && (mode_.load() == 2 || mode_.load() == 3);
      if (walk_bridge && !writePoseHold(external_hold_pose_))
        fault("external_walk_hold_write_failed", false);
      if (!walk_bridge && !recovery_wrote && !waiting_mode_ && !active_ &&
          ((owns_control_ && mode_.load() == 3) || externalDampingOutput()) &&
          !writeDamping() && (canPauseRecovery() || externalBusy()) && external_phase_ != ExternalPhase::draining)
        fault("recovery_damping_write_failed", mode_.load() == 3);
      // Read-only geometry must also be available in factory Walk, before
      // Custom takeover. Publish a coherent sensor/pose/odom snapshot at 100 Hz.
      // A final upright sample may already have been published as invalid while settling.
      const bool first_recovered_snapshot = recovery_completed_stamp_ns_ != previous_recovery_stamp;
      if (sensor_fresh_ && (first_recovered_snapshot || (now >= next_snapshot && sensors_.stamp_ns > last_snapshot_stamp))) {
        publishOdometry();
        last_snapshot_stamp = sensors_.stamp_ns;
        next_snapshot = now + .01;
      }
      if (now >= next_status) {
        if (!owner_session_.empty()) {
          const bool gap = !sessionAlive(owner_session_, now);
          if (gap != heartbeat_gap_open_) {
            heartbeat_gap_open_ = gap;
            logMotionEvent(gap ? "heartbeat_gap" : "heartbeat_restored", "strategy heartbeat");
          }
        }
        publishStatus();
        next_status = now + .1;
      }
      if (active_ && visual_ && now >= next_ball_log) {
        logMotionEvent("ball_control", core_.output().approach_valid ? "predictive_approach" : "physical_ball_kick");
        next_ball_log = now + 1.;
      }
      previous = now;
      if (Clock::now() > next + std::chrono::milliseconds(2)) next = Clock::now();
      std::this_thread::sleep_until(next);
    }
  }

 private:
  void setInputError(const std::string& message) {
    std::lock_guard<std::mutex> lock(mutex_);
    input_error_ = message;
  }

  void onSensors(const void* p) {
    const auto& message = *static_cast<const booster_interface::msg::LowState*>(p);
    bm::Sensors sensors;
    if (message.motor_state_serial().size() != bm::kJoints) {
      setInputError("expected 22 serial K1 joints");
      return;
    }
    for (std::size_t j = 0; j < bm::kJoints; ++j) {
      sensors.q[j] = message.motor_state_serial()[j].q();
      sensors.dq[j] = message.motor_state_serial()[j].dq();
      const unsigned temperature = message.motor_state_serial()[j].temperature();
      if (temperature > sensors.max_temperature) {
        sensors.max_temperature = temperature;
        sensors.hottest_joint = j;
      }
    }
    for (int i = 0; i < 3; ++i) {
      sensors.rpy[i] = message.imu_state().rpy()[i];
      sensors.gyro[i] = message.imu_state().gyro()[i];
    }
    sensors.time = nowSeconds();
    sensors.stamp_ns = wallNanoseconds();
    if (!sensors.valid()) { setInputError("non-finite low state"); return; }
    std::lock_guard<std::mutex> lock(mutex_);
    sensor_gaps_.valid(sensors.time, wallNanoseconds());
    latest_sensors_ = sensors;
  }

  void onRequest(const void* p) {
    try {
      const auto& msg = *static_cast<const booster_msgs::msg::RpcReqMsg*>(p);
      const auto header = Json::parse(msg.header());
      if (header.at("api_id").get<int>() == 0) {
        ++heartbeat_wrong_topic_;
        return; // old clients cannot renew authority via the command queue
      }
      // A restarted brain or a DDS backlog must not replay old movement/mode requests.
      const int64_t stamp = header.at("sent_at_ns").get<int64_t>();
      const double age = static_cast<double>(wallNanoseconds() - stamp) * 1e-9;
      if (age < -.1 || age > config_.command_timeout) throw std::invalid_argument("stale motion request");
      const auto session = header.at("session").get<std::string>();
      if (session.empty() || session.size() > 128) throw std::invalid_argument("invalid strategy session");
      Request request{header.at("api_id").get<int>(), Json::parse(msg.body()), msg.uuid(), session, header.value("lease", std::string{}), nowSeconds(), age*1000.};
      std::lock_guard<std::mutex> lock(mutex_);
      if (requests_.size() >= 64) { ++command_queue_full_; throw std::invalid_argument("motion request queue full"); }
      requests_.push_back(std::move(request));
    } catch (const std::exception& e) {
      setInputError(e.what());
    }
  }

  struct HeartbeatTrace {
    std::string session;
    uint64_t seq;
    int64_t sent, callback, processed;
    const char* result;
  };

  void heartbeatTrace(const Request& r, uint64_t seq, int64_t processed, const char* result) {
    std::lock_guard<std::mutex> lock(heartbeat_trace_mutex_);
    if (heartbeat_traces_.size() < 256)
      heartbeat_traces_.push_back({r.session, seq, r.sent_ns, r.callback_ns, processed, result});
    else ++heartbeat_trace_dropped_;
  }

  void onHeartbeat(const void* p) {
    Request r{};
    r.callback_ns = wallNanoseconds();
    r.received = nowSeconds();
    uint64_t seq = 0;
    try {
      const auto& msg = *static_cast<const booster_msgs::msg::RpcReqMsg*>(p);
      const auto header = Json::parse(msg.header());
      r.session = header.at("session").get<std::string>();
      r.lease = header.at("lease").get<std::string>();
      r.sent_ns = header.at("sent_at_ns").get<int64_t>();
      r.body = Json::parse(msg.body());
      if (header.at("api_id") != 0 || r.session.empty() || r.session.size() > 128 || r.sent_ns <= 0 ||
          !r.body.at("heartbeat_seq").is_number_unsigned() || !(seq = r.body.at("heartbeat_seq").get<uint64_t>()) ||
          !r.body.at("game_revocations").is_number_unsigned() || !r.body.at("recovery_revocations").is_number_unsigned())
        throw std::invalid_argument("invalid heartbeat");
      // Validate before updating sequence/epoch or liveness in the controller.
      (void)r.body.value("recovery_allowed", false);
      (void)r.body.value("strategy_run", std::string{});
      if (const auto ctx = r.body.find("walk_resume"); ctx != r.body.end()) {
        (void)ctx->at("runtime_id").get_ref<const std::string&>();
        (void)ctx->at("stand_allowed").get<bool>();
        (void)ctx->at("movement_allowed").get<bool>();
      }
      (void)r.body.value("getup_attempts", 0);
      (void)r.body.value("send_interval_ms", 0.);
      if (const auto ctx = r.body.find("penalty_reentry"); ctx != r.body.end()) {
        (void)ctx->at("runtime_id").get_ref<const std::string&>();
        (void)ctx->at("context_lease").get_ref<const std::string&>();
        (void)ctx->at("gc_stamp_ns").get<int64_t>();
        for (const auto key : {"allowed", "penalized", "localized"}) (void)ctx->at(key).get<bool>();
        (void)ctx->value("playing", false);
      }
      r.transport_ms = static_cast<double>(r.callback_ns-r.sent_ns) * 1e-6;
      {
        std::lock_guard<std::mutex> lock(heartbeat_mutex_);
        if (heartbeats_.size() < 32) { heartbeats_.push_back(std::move(r)); return; }
        heartbeat_overflow_ = true;
      }
      heartbeatTrace(r, seq, 0, "queue_full");
    } catch (const std::exception&) { heartbeatTrace(r, seq, 0, "malformed"); }
    ++heartbeat_rejected_;
  }

  void serviceHeartbeat() {
    std::optional<Request> sample;
    bool overflow;
    {
      std::lock_guard<std::mutex> lock(heartbeat_mutex_);
      overflow = std::exchange(heartbeat_overflow_, false);
      if (!heartbeats_.empty()) {
        sample.emplace(std::move(heartbeats_.front()));
        heartbeats_.pop_front();
      }
    }
    if (overflow && !owner_session_.empty()) {
      fault("heartbeat_queue_overflow", owns_control_ && mode_.load() == 3);
    }
    if (!sample) return;
    auto& r = *sample;
    const auto stamp = wallNanoseconds();
    const double now = nowSeconds();
    const auto seq = r.body.at("heartbeat_seq").get<uint64_t>();
    const char* result = "processed";
    try {
      if (r.transport_ms < -100.) result = "future_stamp";
      else if (std::max(0., r.transport_ms)*.001 + now-r.received > config_.command_timeout) {
        result = "stale";
        // A delayed grant cannot revive anything. A newer deny on our exact
        // lease can still stop motion, without refreshing the heartbeat clock.
        const auto it = heartbeat_history_.find(r.session);
        const bool suspended = walk_resume_retry_ && r.session == walk_resume_retry_->session;
        if ((r.session == walk_resume_.session() || suspended) &&
            it != heartbeat_history_.end() && seq > it->second.first) {
          const auto ctx = r.body.find("walk_resume");
          if (ctx != r.body.end() && ctx->at("runtime_id") == runtime_id_) {
            if (!ctx->at("stand_allowed").get<bool>()) {
              walk_resume_allowed_until_ = 0.;
              if (suspended) walk_resume_retry_->first_heartbeat = 0.;
              if (r.session != owner_session_) it->second.first = seq;
            }
            if (!ctx->at("movement_allowed").get<bool>()) walk_resume_movement_until_ = 0.;
          } else if (!r.body.value("recovery_allowed", false)) walk_resume_allowed_until_ = 0.;
        }
        if (r.session == owner_session_ && r.lease == owner_lease_ && it != heartbeat_history_.end() && seq > it->second.first) {
          it->second.first = seq;
          const auto ctx = r.body.find("penalty_reentry");
          const bool game_denied = r.body.at("game_revocations").get<uint64_t>() > heartbeat_game_epoch_ ||
              (ctx != r.body.end() && ctx->at("runtime_id") == runtime_id_ && ctx->at("context_lease") == owner_lease_ &&
               (!ctx->at("allowed").get<bool>() || ctx->at("penalized").get<bool>()));
          const bool recovery_denied = !r.body.value("recovery_allowed", false) ||
              r.body.at("recovery_revocations").get<uint64_t>() > heartbeat_recovery_epoch_;
          if (game_denied) external_allowed_until_ = walk_stand_until_ = walk_watch_allowed_until_ = reentry_movement_until_ = reentry_game_until_ = 0.;
          if (game_denied || recovery_denied) {
            if (pythonRecoveryClient()) external_allowed_until_ = 0.;
            recovery_auth_.revoke();
            recovery_allowed_ = false;
            result = "stale_deny";
          }
        }
      } else {
        for (auto it = heartbeat_history_.begin(); it != heartbeat_history_.end();) {
          if (it->first != owner_session_ && it->first != walk_watch_session_ &&
              now-it->second.second > config_.recovery.heartbeat_grace) it = heartbeat_history_.erase(it);
          else ++it;
        }
        auto it = heartbeat_history_.find(r.session);
        if (it == heartbeat_history_.end() && heartbeat_history_.size() >= 8) result = "session_limit";
        else if (it != heartbeat_history_.end() && seq <= it->second.first) result = "out_of_order";
        else if (r.session == owner_session_ && r.lease != owner_lease_) result = "old_lease";
        else {
          if (it != heartbeat_history_.end()) heartbeat_sequence_gaps_ += seq-it->second.first-1;
          heartbeat_history_[r.session] = {seq, now};
          const bool owns = r.session == owner_session_ && r.lease == owner_lease_;
          const auto game = r.body.at("game_revocations").get<uint64_t>();
          const auto recovery = r.body.at("recovery_revocations").get<uint64_t>();
          if (owns && (game < heartbeat_game_epoch_ || recovery < heartbeat_recovery_epoch_))
            result = "old_revocation_epoch";
          else {
            const bool game_edge = owns && game > heartbeat_game_epoch_;
            const bool recovery_edge = owns && recovery > heartbeat_recovery_epoch_;
            if (owns) { heartbeat_game_epoch_ = game; heartbeat_recovery_epoch_ = recovery; }
            if (recovery_edge || game_edge) r.body["recovery_allowed"] = false;
            applyHeartbeat(r, now);
            if (game_edge) {
              external_allowed_until_ = reentry_movement_until_ = 0.;
              // A missed deny/regrant edge cannot leave even a stand grant on
              // the new positive sample. A present restricted context is stand-only.
              if (!restricted_walk_context_) walk_stand_until_ = walk_watch_allowed_until_ = 0.;
              // A stop and release between two samples must still reach reentry.
              const auto ctx = r.body.find("penalty_reentry");
              if (ctx == r.body.end() || (!ctx->at("penalized").get<bool>() && ctx->at("allowed").get<bool>()))
                reentry_game_until_ = 0.;
            }
            if (recovery_edge || game_edge) result = "revocation";
          }
        }
      }
    } catch (const std::exception&) { result = "malformed"; }
    if (std::strcmp(result, "processed") && std::strcmp(result, "revocation")) ++heartbeat_rejected_;
    heartbeatTrace(r, seq, stamp, result);
  }

  void onKick(const void* p) {
    try {
      const auto& msg = *static_cast<const brain::msg::Kick*>(p);
      const int64_t stamp = int64_t(msg.header().stamp().sec()) * 1000000000LL + msg.header().stamp().nanosec();
      const double age = nanosecondsBetween(wallNanoseconds(), stamp);
      if (age < -.1 || age > config_.ball_timeout) return;
      bm::BallSample sample;
      sample.position = Eigen::Vector2f(msg.x(), msg.y());
      sample.direction = static_cast<float>(msg.dir());
      sample.power = msg.power();
      sample.request_stamp_ns = stamp;
      sample.received = nowSeconds() - std::max(0., age);
      if (!sample.position.allFinite() || !std::isfinite(sample.direction)) return;
      bm::kickVelocityInput(sample.power); // validates m/s before accepting
      std::lock_guard<std::mutex> lock(mutex_);
      kicks_[stamp] = sample;
      pairBall(stamp);
    } catch (const std::exception& e) { setInputError(e.what()); }
  }

  void onAux(const void* p) {
    try {
      const auto& msg = *static_cast<const booster_msgs::msg::RpcReqMsg*>(p);
      const auto body = Json::parse(msg.body());
      if (body.value("protocol", 0) != 2 || body.value("runtime_id", std::string{}) != runtime_id_)
        throw std::invalid_argument("ball observation protocol/runtime mismatch; rebuild brain and motion together");
      const int64_t stamp = body.at("stamp_ns").get<int64_t>();
      const double age = body.at("real_ball_age_ms").get<double>() * .001;
      if (!std::isfinite(age) || age < 0. || age > config_.ball_seen_timeout) return;
      const double estimate_age = nanosecondsBetween(stamp, body.at("estimate_stamp_ns").get<int64_t>());
      const double remaining = nanosecondsBetween(body.at("valid_until_ns").get<int64_t>(), stamp);
      const double publish_age = nanosecondsBetween(wallNanoseconds(), stamp);
      if (remaining <= 0. || remaining > config_.ball_seen_timeout ||
          age + remaining > config_.ball_seen_timeout + .001 ||
          estimate_age < 0. || estimate_age > config_.ball_timeout ||
          publish_age < -.05 || publish_age > config_.ball_timeout) return;
      if (body.value("kick_units", std::string{}) != "m/s") return;
      const bool strong=body.at("kick_strong").get<bool>();
      const auto &odom = body.at("reference_odometry");
      AuxRecord record{{finiteFloat(body.at("vx")), finiteFloat(body.at("vy"))}, age, estimate_age, remaining,
          {finiteFloat(odom.at(0)), finiteFloat(odom.at(1)), finiteFloat(odom.at(2))},
          body.at("session").get<std::string>(), body.value("lease", std::string{}), strong,
          body.value("kick_just_hit", false), body.value("controlled_approach", false),
          std::clamp(body.value("avoidance_side", 0), -1, 2),
          std::clamp(body.value("pass_token", 0), 0, 126), std::clamp(body.value("intercept_seconds", 0.f), 0.f, 4.f)};
      record.plan_stamp_ns = body.at("estimate_stamp_ns").get<int64_t>();
      const auto path = body.value("duel_path", std::string{});
      if (path == "step") record.duel_path = bm::DuelPath::step;
      else if (path == "setup") record.duel_path = bm::DuelPath::setup;
      else if (path == "clear") record.duel_path = bm::DuelPath::clear;
      else if (path == "contact") record.duel_path = bm::DuelPath::contact;
      else if (!path.empty()) return;
      if (const auto it = body.find("kick_velocity_mps"); it != body.end()) {
        if (!it->is_array() || it->size() != 2) return;
        record.kick_velocity.emplace(finiteFloat(it->at(0)), finiteFloat(it->at(1)));
      }
      const int arms = body.value("arm_clearance_mask", 0);
      if (arms < 0 || arms > 3) return;
      record.arm_mask = arms;
      if (arms) record.intercept_seconds = 0.f;
      if (const auto it=body.find("approach_constraint"); it!=body.end()) {
        auto& c = record.constraint;
        const auto kind = it->at("kind").get<std::string>();
        if (kind == "fallen") c.kind = bm::ApproachConstraint::Kind::fallen;
        else if (kind == "post") c.kind = bm::ApproachConstraint::Kind::post;
        else if (kind == "upright") c.kind = bm::ApproachConstraint::Kind::upright;
        else return;
        c.center = {finiteFloat(it->at("x")), finiteFloat(it->at("y"))};
        c.waypoint = {finiteFloat(it->at("waypoint_x")), finiteFloat(it->at("waypoint_y"))};
        c.radius = finiteFloat(it->at("radius"));
        c.speed = finiteFloat(it->at("speed_limit"));
        if (c.radius <= 0.f || c.speed < 0.f || c.speed > .65f) return;
        if (const auto guards=it->find("guards"); guards!=it->end()) {
          if (!guards->is_array() || guards->size()>c.guards.size()) return;
          for (const auto& row : *guards) {
            if (!row.is_array() || row.size()!=3 || finiteFloat(row[2])<=0.f) return;
            c.guards[c.count++] = {finiteFloat(row[0]), finiteFloat(row[1]), finiteFloat(row[2])};
          }
        }
      }
      if (const auto request=body.find("kick_snapshot"); request!=body.end()) {
        if (!request->is_array() || request->size()!=6) return;
        bm::BallSample sample;
        sample.position = {finiteFloat(request->at(0)), finiteFloat(request->at(1))};
        sample.direction = finiteFloat(request->at(2));
        sample.power = request->at(3).get<double>();
        bm::kickVelocityInput(sample.power);
        sample.received = nowSeconds()-std::max(0.,publish_age);
        sample.request_stamp_ns = stamp;
        std::lock_guard<std::mutex> lock(mutex_);
        acceptBall(stamp,sample,record);
        return;
      }
      std::lock_guard<std::mutex> lock(mutex_);
      auxiliary_[stamp] = record;
      pairBall(stamp);
    } catch (const std::exception& e) { setInputError(e.what()); }
  }

  void acceptBall(int64_t stamp, bm::BallSample sample, const AuxRecord& record) { // mutex_ held
    if (stamp <= last_ball_stamp_) return;
    sample.velocity = record.velocity;
    sample.kick_velocity = record.kick_velocity;
    sample.strong = record.strong;
    sample.just_hit = record.just_hit;
    sample.plan_stamp_ns = record.plan_stamp_ns;
    sample.duel_path = record.duel_path;
    sample.avoidance_side = record.avoidance_side;
    sample.intercept_seconds = record.intercept_seconds;
    sample.controlled_approach = record.controlled_approach;
    sample.constraint = record.constraint;
    sample.arm_mask = record.arm_mask;
    sample.pass_token = record.pass_token;
    sample.last_seen = sample.received - record.age;
    sample.estimated = sample.received - record.estimate_age;
    sample.valid_until = sample.received + record.remaining;
    sample.reference_odometry = record.reference_odometry;
    sample.has_reference_odometry = true;
    sample.cognition_snapshot = true;
    sample.valid = true;
    paired_ball_ = PairedBall{sample, record.session, record.lease};
    last_ball_stamp_ = stamp;
  }

  void pairBall(int64_t stamp) { // mutex_ held; match by stamp, never by arrival order
    const auto kick = kicks_.find(stamp);
    const auto aux = auxiliary_.find(stamp);
    if (kick != kicks_.end() && aux != auxiliary_.end()) {
      acceptBall(stamp,kick->second,aux->second);
      kicks_.erase(kick);
      auxiliary_.erase(aux);
    }
    while (kicks_.size() > 8) kicks_.erase(kicks_.begin());
    while (auxiliary_.size() > 8) auxiliary_.erase(auxiliary_.begin());
  }

  bool sessionAlive(const std::string& session, double now) const {
    const auto found = sessions_.find(session);
    return found != sessions_.end() && now - found->second <= config_.heartbeat_timeout;
  }

  void logMotionEvent(const char* event, const std::string& reason) {
    const double now = nowSeconds();
    const auto& velocity = core_.internalVelocity();
    const auto& ball = core_.ballSample();
    const auto& output = core_.output();
    Json entry = {{"event", event}, {"reason", reason}, {"time", localTimestamp(wallNanoseconds())},
        {"runtime_id", runtime_id_}, {"visual_command_id", visual_command_id_},
        {"recovery_phase", recovery_.name()}, {"recovery_attempts", recovery_.attempts()},
        {"recovery_max_attempts", recovery_.maximum()}, {"get_up_motion", getUpStage()},
        {"recovery_yaw_delta", recovery_yaw_delta_},
        {"external_recovery_phase", externalPhaseName()},
        {"external_recovery_game_age_ms", externalGameAgeMs(now)},
        {"factory_body", last_factory_body_}, {"factory_age_ms", last_factory_time_ > 0. ? (now-last_factory_time_)*1000. : -1.},
        {"torso_height", core_.kinematics().torso_to_ground.translation().z()},
        {"rpy", {sensors_.rpy.x(), sensors_.rpy.y(), sensors_.rpy.z()}},
        {"gyro", {sensors_.gyro.x(), sensors_.gyro.y(), sensors_.gyro.z()}},
        {"robot_mode", mode_.load()},
        {"owner_session", owner_session_}, {"heartbeat_seq", heartbeat_sequence_},
        {"heartbeat_age_ms", recovery_auth_.last() > 0. ? (now-recovery_auth_.last())*1000. : -1.},
        {"heartbeat_receive_interval_ms", heartbeat_receive_interval_ms_},
        {"heartbeat_send_interval_ms", heartbeat_send_interval_ms_},
        {"heartbeat_transport_ms", heartbeat_transport_ms_}, {"heartbeat_queue_ms", heartbeat_queue_ms_},
        {"heartbeat_rejected", heartbeat_rejected_.load()}, {"recovery_paused", recovery_paused_},
        {"owner", owner_}, {"lease", owner_lease_}, {"stopping", stopping_},
        {"stop_elapsed_ms", stopping_ ? (now - stop_time_) * 1000. : 0.},
        {"internal_velocity", {velocity.x(), velocity.y(), velocity.z()}},
        {"ball_valid", ball.valid}, {"ball_age_ms", ball.valid ? (now - ball.received) * 1000. : -1.},
        {"ball_seen_age_ms", ball.valid ? (now - ball.last_seen) * 1000. : -1.},
        {"approach_valid", output.approach_valid},
        {"approach_horizon_s", output.approach_valid ? output.approach.horizon : 0.f},
        {"approach_ball", {output.approach.ball.x(), output.approach.ball.y()}},
        {"approach_target", {output.approach.target.x(), output.approach.target.y()}},
        {"sensor_age_ms", (now - sensors_.time) * 1000.}};
    std::lock_guard<std::mutex> lock(mutex_);
    // File/console IO is drained by the existing diagnostic thread, not the
    // 500 Hz controller. Bound memory if the output destination is blocked.
    if (motion_events_.size() < 64) motion_events_.push_back(std::move(entry));
    else ++motion_events_dropped_;
  }

  void stopMotion(const std::string& reason) {
    const bool changed = active_ && (!stopping_ || stop_reason_ != reason);
    if (active_ && !stopping_) stop_time_ = nowSeconds();
    if (visual_) core_.endKick();
    disable_standing_ = false;
    visual_ = false;
    stopping_ = active_;
    stop_reason_ = active_ ? reason : "";
    velocity_.setZero(); velocity_time_ = 0.;
    intercept_.reset();
    arm_clearance_mask_ = keeper_mask_ = 0;
    core_.clearArms();
    if (changed) logMotionEvent("stop_started", reason);
  }

  void selectOwner(const std::string& owner, const std::string& session,
                   const std::string& reason = "owner_changed", bool preserve_reentry = false,
                   bool preserve_walk_resume = false) {
    if (calibration_) releaseCalibration(reason);
    if (!preserve_walk_resume && reason != "custom_mode_lost" && reason != "factory_walk_preparing") clearWalkResume(reason);
    if (!preserve_reentry) {
      reentry_.cancel(reason);
      reentry_guard_session_.clear();
      reentry_movement_until_ = 0.;
    }
    cancelRecovery(reason);
    stopMotion(reason);
    if (session != owner_session_) {
      owner_run_.clear();
      walk_stand_until_ = 0.;
      external_allowed_until_ = external_game_until_ = 0.;
      external_waiting_for_permission_ = false;
    }
    owner_ = owner;
    owner_session_ = session;
    recovery_allowed_ = false;
    renewLease();
  }

  void renewLease() {
    owner_lease_ = std::to_string(wallNanoseconds()) + ":" + std::to_string(++lease_sequence_);
    external_walk_context_until_ = 0.;
    restricted_walk_context_ = false;
    recovery_auth_.reset(nowSeconds());
    recovery_allowed_ = recovery_paused_ = heartbeat_gap_open_ = false;
    heartbeat_sequence_ = heartbeat_game_epoch_ = heartbeat_recovery_epoch_ = 0;
    heartbeat_receive_interval_ms_ = heartbeat_send_interval_ms_ = heartbeat_transport_ms_ = heartbeat_queue_ms_ = 0.;
    visual_command_id_.clear();
    last_visual_exit_id_.clear();
    visual_command_error_.clear();
    core_.setBall(bm::BallSample{});
    intercept_.reset();
    // A released strategy or disconnected controller must never resume an old stick value.
    remote_velocity_.setZero();
    remote_centered_ = false;
    remote_head_.cancel();
    localized_head_until_ = 0.;
  }

  void cancelRecovery(const std::string& reason) {
    if (!recovery_.running() && !recovery_.canWaitForAuthorization()) return;
    recovery_.fail(reason);
    fault_ = reason;
    logMotionEvent("recovery_cancelled", reason);
    active_ = waiting_mode_ = visual_ = false;
    core_.stop();
    if (owns_control_ && mode_.load() == 3) mode_request_.store(0);
    else {
      owns_control_ = false;
      deployment_gate_.release();
    }
  }

  bool canPauseRecovery() const { return recovery_.canWaitForAuthorization(); }

  const char* getUpStage() const {
    return recovery_.phase() == bm::FallRecovery::Phase::getting_up ? get_up_motion_.name() : "idle";
  }

  void detectFall(double now) {
    recovery_request_id_.clear();
    recovery_.fallen(now);
    pre_fall_yaw_ = core_.odometry().z();
    if (!config_.recovery.enabled || owner_ != "strategy") {
      // Manual falls and disabled recovery still release to factory damping.
      fault("fall_detected");
      return;
    }
    reentry_.cancel("fall_detected");
    reentry_guard_session_.clear();
    active_ = waiting_mode_ = visual_ = stopping_ = false;
    sensor_hold_ = false;
    stop_reason_.clear();
    velocity_.setZero(); velocity_time_ = 0.;
    core_.stop();
    fault_ = "fall_detected";
    error_.clear();
    renewLease(); // retain owner, but discard all pre-fall commands/ball samples
    logMotionEvent("fall_detected", "holding joint damping in Custom before authorized recovery");
  }

  void requestRecovery(const Request& request, double now) {
    if (walkResumeStandOnly(now)) throw std::invalid_argument("stand-only Custom handoff does not authorize get-up");
    if (owner_ != "strategy" || !owns_control_ || mode_.load() != 3)
      throw std::invalid_argument("BHuman get-up requires strategy ownership in Custom");
    if (recovery_.request(request.body.at("max_attempts").get<int>(), now)) {
      recovery_request_id_ = request.uuid;
      fault_.clear(); error_.clear();
      logMotionEvent("recovery_requested", "BHuman K1 get-up in Custom");
    }
  }

  void failGetUp(const std::string& reason, double now) {
    get_up_feedback_paused_at_ = 0.;
    if (external_phase_ != ExternalPhase::getting_up || external_allowed_until_ == 0. ||
        !externalSessionCanWait(externalSession(now))) {
      fault(reason, owns_control_ && mode_.load() == 3);
      return;
    }
    // End this attempt without erasing the strategy session. Drain our Custom
    // request first; afterward only an operator's stable factory Walk can rearm.
    recovery_.fail(reason);
    fault_ = reason;
    active_ = waiting_mode_ = visual_ = stopping_ = sensor_hold_ = false;
    stop_reason_.clear();
    velocity_.setZero(); velocity_time_ = 0.;
    core_.stop();
    owns_control_ = false;
    renewLease();
    external_walk_only_ = true;
    drainExternal(now);
    logMotionEvent("external_recovery_getup_failed", reason);
  }

  bool pauseGetUpFeedback(double now) {
    if (get_up_feedback_paused_at_ == 0.) {
      get_up_feedback_paused_at_ = now;
      get_up_feedback_sample_at_ = sensors_.time;
      get_up_feedback_q_ = sensors_.q;
      get_up_feedback_rotation_ = core_.kinematics().torso_to_ground.rotation();
      logMotionEvent("recovery_feedback_paused", "LowState expired; sending joint damping only");
    }
    if (now-get_up_feedback_sample_at_ > config_.sensor_timeout + kGetUpFeedbackGrace ||
        get_up_feedback_pause_total_ + now-get_up_feedback_paused_at_ > 2.*kGetUpFeedbackGrace)
      failGetUp("recovery_low_state_timeout", now);
    return false; // never infer or send a get-up command on stale feedback
  }

  bool updateRecovery(double now, double& next_policy) {
    if (!recovery_.running() && !canPauseRecovery()) return false;
    const bool in_custom = mode_.load() == 3;
    if (canPauseRecovery() && recovery_auth_.expired(now, config_.recovery.heartbeat_grace)) {
      fault("recovery_heartbeat_timeout", owns_control_ && in_custom);
      return false;
    }
    const auto& kinematics = core_.kinematics();
    const Eigen::AngleAxisf tilt(kinematics.torso_to_ground.rotation());
    bm::FallRecovery::Frame frame;
    frame.now = now;
    frame.in_custom = owns_control_ && in_custom;
    frame.mode_fresh = now-mode_time_.load() <= config_.mode_timeout;
    frame.sensors_fresh = sensor_fresh_;
    frame.still = recoveryStill();
    frame.standing = recoveryStanding();
    const float tilt_xy = (tilt.axis().head<2>()*tilt.angle()).cwiseAbs().maxCoeff();
    frame.handoff_ready = bm::timedStandHandoff(config_.recovery,tilt_xy,
        kinematics.torso_to_ground.translation().z(),kinematics.head_to_ground.translation().z(),frame.still);
    frame.lost_standing = tilt_xy > config_.fall_angle;
    const bool external_recovery = external_phase_ == ExternalPhase::getting_up;
    // In a handoff, an upright crouch is not a fallen posture. Keep damping
    // until either measured standing or real torso tilt allows a transition.
    frame.start_pose_ready = !external_recovery || frame.standing || tilt.angle() >= config_.fall_angle;
    frame.permitted = recovery_auth_.permitted(now, config_.heartbeat_timeout, config_.recovery.authorization_stable) &&
        owner_ == "strategy" && sessionAlive(owner_session_, now) &&
        (!external_recovery || (external_custom_feedback_ready_ && externalAuthorized(now)));
    const bool paused = !frame.permitted;
    if (paused != recovery_paused_) {
      recovery_paused_ = paused;
      logMotionEvent(recovery_paused_ ? "recovery_paused" : "recovery_resumed",
                     recovery_paused_ ? "waiting for fresh same-session/lease authorization" : "authorization stable");
    }
    frame.custom_ready = customMotionReady();
    frame.motion = get_up_result_;
    const auto old_phase = recovery_.phase();
    if (external_recovery && old_phase == bm::FallRecovery::Phase::getting_up &&
        frame.in_custom && frame.mode_fresh && frame.permitted && frame.motion == bm::GetUpResult::running) {
      if (!frame.sensors_fresh) return pauseGetUpFeedback(now);
      if (get_up_feedback_paused_at_ != 0.) {
        const double paused_for = now-get_up_feedback_paused_at_;
        const Eigen::AngleAxisf rotation(get_up_feedback_rotation_.transpose()*kinematics.torso_to_ground.rotation());
        float joint_change = 0.f;
        for (std::size_t j = 0; j < bm::kJoints; ++j)
          joint_change = std::max(joint_change, std::abs(sensors_.q[j]-get_up_feedback_q_[j]));
        if (sensors_.time-get_up_feedback_sample_at_ > config_.sensor_timeout + kGetUpFeedbackGrace ||
            get_up_feedback_pause_total_ + paused_for > 2.*kGetUpFeedbackGrace ||
            joint_change > .25f || rotation.angle() > .20f) {
          failGetUp("recovery_feedback_discontinuity", now);
          return false;
        }
        get_up_motion_.resumeAfterFeedbackGap(paused_for, now);
        get_up_feedback_pause_total_ += paused_for;
        get_up_feedback_paused_at_ = 0.;
        logMotionEvent("recovery_feedback_resumed", "fresh LowState; checking posture before continuing");
      }
    }
    const auto action = recovery_.update(frame, config_.prepare_seconds);
    if (recovery_.phase() != old_phase) logMotionEvent("recovery_phase", recovery_.name());
    if (action == bm::FallRecovery::Action::get_up) {
      get_up_feedback_paused_at_ = get_up_feedback_pause_total_ = 0.;
      get_up_motion_.start(recovery_.attempts() == 1, now, sensors_, kinematics);
      get_up_result_ = bm::GetUpResult::running;
      logMotionEvent("recovery_attempt", getUpStage());
    } else if (action == bm::FallRecovery::Action::settle) {
      head_yaw_ = sensors_.q[0]-config_.calibration[0];
      head_pitch_ = sensors_.q[1]-config_.calibration[1];
      core_.resumeAfterGetUp(now);
      active_ = true;
      next_policy = now;
    } else if (action == bm::FallRecovery::Action::complete) {
      recovery_completed_stamp_ns_ = sensors_.stamp_ns;
      recovery_yaw_delta_ = bm::normalizeAngle(core_.odometry().z() - pre_fall_yaw_);
      recovery_.completed();
      velocity_.setZero(); velocity_time_ = 0.;
      renewLease(); // only fresh post-recovery movement / ball requests may resume
      logMotionEvent("recovery_complete", "BHuman standing settled in Custom");
      if (external_recovery) finishExternal();
    } else if (action == bm::FallRecovery::Action::fail) {
      const auto reason = recovery_.error();
      if (reason == "recovery_attempts_exhausted" || reason == "recovery_low_state_timeout" ||
          reason == "recovery_custom_not_settled" || reason == "recovery_wait_timeout")
        failGetUp(reason, now);
      else fault(reason, owns_control_ && in_custom);
    }
    if (recovery_.phase() != bm::FallRecovery::Phase::getting_up) return false;
    try {
      const double started = nowSeconds();
      const std::string_view old_stage(get_up_motion_.name());
      get_up_result_ = get_up_motion_.update(now, sensors_, kinematics, frame.standing, frame.handoff_ready);
      inference_ms_ = (nowSeconds()-started)*1000.;
      if (inference_ms_ > 20.) throw std::runtime_error("get-up policy missed control deadline");
      if (old_stage != get_up_motion_.name()) logMotionEvent("recovery_motion_phase", getUpStage());
      if (get_up_result_ == bm::GetUpResult::retry)
        logMotionEvent("recovery_motion_retry", get_up_motion_.retryReason());
      if (get_up_result_ == bm::GetUpResult::retry || mode_.load() != 3) return false;
      const double transmit_at = nowSeconds();
      if (!recovery_auth_.permitted(transmit_at, config_.heartbeat_timeout, config_.recovery.authorization_stable) ||
          (external_recovery && !externalAuthorized(transmit_at))) {
        fault("recovery_authorization_lost", mode_.load() == 3);
        return false;
      }
      if (transmit_at-sensors_.time > config_.sensor_timeout) {
        if (external_recovery && get_up_result_ == bm::GetUpResult::running) return pauseGetUpFeedback(transmit_at);
        failGetUp("recovery_low_state_timeout", transmit_at);
        return false;
      }
      return writeGetUpCommand();
    } catch (const std::exception& e) {
      fault(std::string("recovery_policy_error: ")+e.what(), mode_.load() == 3);
      return false;
    }
  }

  void arm(double now) {
    if (active_ || waiting_mode_ || arm_draining_) throw std::invalid_argument("motion already owns or is switching the controller");
    if (!sensors_.valid() || now - sensors_.time > config_.sensor_timeout)
      throw std::invalid_argument("takeover requires fresh low state");
    if (std::max(std::abs(sensors_.rpy.x()), std::abs(sensors_.rpy.y())) > config_.arm_angle)
      throw std::invalid_argument("robot must be upright before takeover");
    const int source_mode = mode_.load();
    if (!bm::handoffSourceMode(source_mode) || !factoryStanding(now, true, source_mode))
      throw std::invalid_argument("factory Prepare/Walk/Soccer controller must be standing still before takeover");
    if (!deployment_gate_.acquire()) throw std::invalid_argument("motion deployment in progress");
    fault_.clear(); error_.clear();
    max_active_loop_ms_ = 0.;
    visual_ = stopping_ = false;
    stop_reason_.clear();
    velocity_.setZero(); velocity_time_ = 0.;
    head_yaw_ = sensors_.q[0] - config_.calibration[0];
    head_pitch_ = sensors_.q[1] - config_.calibration[1];
    arm_hold_pose_ = sensors_.q;
    arm_source_mode_.store(source_mode);
    arm_rpc_.store(ModeJob::idle);
    arm_rpc_sent_.store(false);
    arm_rpc_result_.store(0);
    arm_rollback_.store(ModeJob::idle);
    arm_rollback_tries_ = 0;
    arm_rollback_at_ = 0.;
    waiting_mode_ = owns_control_ = true;
    arm_time_ = now;
    arm_status_watch_.store(true);
    logMotionEvent("custom_handoff_priming", "holding the measured factory pose; source_mode=" + std::to_string(source_mode));
  }

  void updateArming(double now, double& next_policy) {
    if (!waiting_mode_ && !arm_draining_) return;
    FactoryFeedback feedback;
    { std::lock_guard<std::mutex> lock(mutex_); feedback = factory_feedback_; }
    const bool fresh = feedback.time > 0. && now-feedback.time <= .5;
    const bool custom = fresh && feedback.mode == 3 && feedback.body == 6;
    const auto job = arm_rpc_.load();
    if (arm_draining_) {
      const auto rollback = arm_rollback_.load();
      const double release_after = rollback == ModeJob::done ? arm_rollback_returned_at_.load()
          : std::max({arm_time_ + kArmConfirmTimeout, arm_fault_at_, arm_rpc_returned_at_.load()}) + kArmDrainSeconds;
      // An old factory sample cannot clear a potentially accepted mode request.
      if (job == ModeJob::idle || (job == ModeJob::done && !arm_rpc_sent_.load()) ||
          (job == ModeJob::done && fresh && bm::handoffReturnedToFactory(feedback.mode) &&
           feedback.time > release_after && rollback != ModeJob::sending)) {
        auto queued = ModeJob::queued;
        if (!arm_rollback_.compare_exchange_strong(queued, ModeJob::idle) && queued == ModeJob::sending) return;
        arm_draining_ = owns_control_ = false;
        arm_status_watch_.store(false);
        deployment_gate_.release();
        logMotionEvent("custom_handoff_drained", "no outstanding Custom switch");
      } else if (job == ModeJob::done && custom && feedback.time > arm_rpc_returned_at_.load() &&
                 (rollback == ModeJob::idle || rollback == ModeJob::done) && arm_rollback_tries_ < 3 &&
                 (arm_rollback_at_ == 0. || now-arm_rollback_at_ >= 1.5)) {
        arm_rollback_at_ = now;
        ++arm_rollback_tries_;
        arm_rollback_.store(ModeJob::queued);
      }
      return;
    }
    if (job == ModeJob::done && arm_rpc_sent_.load() && arm_rpc_result_.load() == kFactoryRequestRefused) {
      // A server refusal is explicit. Transport timeouts (100) must still wait
      // for actual mode feedback: the server may have accepted a delayed switch.
      // Preserve draining and late-confirmation protection for all failures.
      fault("custom_mode_switch_failed: ChangeMode(kCustom) returned " +
            std::to_string(arm_rpc_result_.load()), false);
      return;
    }
    if (now-arm_time_ > kArmConfirmTimeout || (job == ModeJob::done && !arm_rpc_sent_.load())) {
      fault("custom_mode_takeover_timeout", false);
      return;
    }
    const int source_mode = arm_source_mode_.load();
    if (!sensor_fresh_ || !recoveryStanding() ||
        (fresh && feedback.mode != source_mode && feedback.mode != 3)) {
      fault("custom_handoff_stance_lost", false);
      return;
    }
    if (job == ModeJob::done && custom && feedback.time > arm_rpc_returned_at_.load() && sensors_.time > feedback.time) {
      head_yaw_ = sensors_.q[0] - config_.calibration[0];
      head_pitch_ = sensors_.q[1] - config_.calibration[1];
      core_.start(now);
      active_ = owns_control_ = true;
      waiting_mode_ = false;
      arm_status_watch_.store(false);
      next_policy = now;
      logMotionEvent("custom_handoff_confirmed", "starting zero-speed preparation from fresh Custom pose");
      return;
    }
    if ((job == ModeJob::idle || job == ModeJob::queued) && !factoryStanding(now, false, source_mode)) {
      fault("custom_handoff_factory_not_standing", false);
      return;
    }
    if (!writePoseHold(arm_hold_pose_)) {
      fault("custom_handoff_joint_command_write_failed", false);
      return;
    }
    if (job == ModeJob::idle && now-arm_time_ >= kArmPrimeSeconds) {
      arm_rpc_expiry_.store(now + .35);
      arm_rpc_.store(ModeJob::queued);
      logMotionEvent("custom_handoff_switch_queued", "measured stance command is already streaming");
    }
  }

  bool customMotionReady() const {
    return sensor_fresh_ && custom_pending_.empty() && active_ && !waiting_mode_ && !core_.output().preparing && !stopping_ &&
        mode_.load() == 3 && nowSeconds() - mode_time_.load() <= config_.mode_timeout;
  }

  bool customReady() const { return !recovery_.running() && !externalBusy() && !reentry_.takingControl() && customMotionReady(); }

  bool factoryStanding(double now, bool after_failed_getup = false, int source_mode = 2) const {
    FactoryFeedback feedback;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      feedback = factory_feedback_;
    }
    if ((recovery_.needed() && !(after_failed_getup && recovery_.phase() == bm::FallRecovery::Phase::failed)) ||
        now-mode_time_.load() > config_.mode_timeout || mode_.load() != source_mode ||
        feedback.time <= 0. || now-feedback.time > .5 || feedback.mode != source_mode || feedback.action_active ||
        !bm::handoffSourceController(source_mode, feedback.body) || !sensor_fresh_ ||
        std::max(std::abs(sensors_.rpy.x()), std::abs(sensors_.rpy.y())) > config_.recovery.upright_angle ||
        core_.kinematics().torso_to_ground.translation().z() < config_.recovery.min_height ||
        sensors_.gyro.cwiseAbs().maxCoeff() > config_.recovery.gyro_limit) return false;
    for (std::size_t j = 10; j < bm::kJoints; ++j)
      if (std::abs(sensors_.dq[j]) > kTakeoverJointSpeed) return false;
    return true;
  }

  bool externalBusy() const { return external_phase_ != ExternalPhase::idle; }

  const char* externalPhaseName() const {
    switch (external_phase_) {
      case ExternalPhase::waiting: return "waiting_factory";
      case ExternalPhase::damping: return "requesting_damping";
      case ExternalPhase::switching: return "switching";
      case ExternalPhase::getting_up: return "getting_up";
      case ExternalPhase::preparing: return "preparing";
      case ExternalPhase::holding: return "holding_stand";
      case ExternalPhase::localizing: return "localizing";
      case ExternalPhase::draining: return "draining";
      default: return "idle";
    }
  }

  ExternalSession externalSession(double now) const {
    if (owner_session_.empty() || (owner_ != "strategy" && owner_ != "localization"))
      return ExternalSession::owner_lost;
    for (const auto& [session, received] : sessions_)
      if (session != owner_session_ && now-received <= config_.heartbeat_timeout)
        return ExternalSession::competing_session;
    if (!externalRunMatches(externalBusy() ? external_run_ : owner_run_)) return ExternalSession::run_revoked;
    const auto found = sessions_.find(owner_session_);
    if (found == sessions_.end() || now-found->second > config_.recovery.heartbeat_grace)
      return ExternalSession::heartbeat_lost;
    return now-found->second <= config_.heartbeat_timeout ? ExternalSession::current : ExternalSession::heartbeat_gap;
  }

  static bool externalSessionCanWait(ExternalSession session) {
    return session == ExternalSession::current || session == ExternalSession::heartbeat_gap;
  }

  static const char* externalSessionReason(ExternalSession session) {
    switch (session) {
      case ExternalSession::heartbeat_gap: return "waiting for strategy heartbeat";
      case ExternalSession::heartbeat_lost: return "strategy heartbeat grace expired";
      case ExternalSession::owner_lost: return "strategy owner changed";
      case ExternalSession::competing_session: return "another strategy session is active";
      case ExternalSession::run_revoked: return "strategy run token revoked";
      default: return "waiting for current lease";
    }
  }

  bool externalPermissionCurrent(double now) const {
    return now < external_allowed_until_ && external_lease_ == owner_lease_;
  }

  bool externalAuthorized(double now) const {
    return externalPermissionCurrent(now) && externalSession(now) == ExternalSession::current;
  }

  bool canWaitForExternalPermission(double now) const {
    // A stale context may pause acquisition, never authorize a mode request or
    // an active policy. An explicit denial clears the deadline immediately.
    return external_allowed_until_ > 0. &&
        now < external_allowed_until_ + config_.recovery.heartbeat_grace;
  }

  double externalGameAgeMs(double now) const {
    return external_game_until_ > 0. ? (now-external_game_until_+config_.recovery.external_game_timeout)*1000. : -1.;
  }

  bool externalDampingOutput() const {
    const int mode = mode_.load();
    return (external_from_ == 0 && external_phase_ == ExternalPhase::switching && sensor_fresh_ && mode == 0) ||
        ((external_phase_ == ExternalPhase::switching || external_phase_ == ExternalPhase::draining) &&
         external_rpc_.load() != ModeJob::idle && mode == 3);
  }

  void finishExternal() {
    external_phase_ = ExternalPhase::idle;
    external_rpc_.store(ModeJob::idle);
    external_run_.clear();
    external_waiting_for_permission_ = false;
    external_walk_only_ = false;
    if (!owns_control_) deployment_gate_.release();
    strategy_run_.release();
  }

  void drainExternal(double now) {
    external_rpc_expiry_.store(0.);
    auto queued = ModeJob::queued;
    external_rpc_.compare_exchange_strong(queued, ModeJob::idle);
    external_drain_not_before_ = external_phase_ == ExternalPhase::switching && external_from_ == 2
        ? external_phase_at_ + kArmConfirmTimeout + kArmDrainSeconds : 0.;
    external_phase_ = ExternalPhase::draining;
    external_phase_at_ = now;
    external_rollback_at_ = 0.;
    external_rollback_tries_ = 0;
    external_rollback_.store(ModeJob::idle);
  }

  void finishExternalDrain(double now) {
    if (!external_walk_only_) { finishExternal(); return; }
    if (external_allowed_until_ == 0. || !externalSessionCanWait(externalSession(now))) {
      fault("external_recovery_authorization_lost", false);
      finishExternal();
      return;
    }
    external_rpc_.store(ModeJob::idle);
    external_phase_ = ExternalPhase::waiting;
    external_phase_at_ = external_started_at_ = now;
    external_from_ = mode_.load();
    external_stable_at_ = 0.;
    logMotionEvent("external_recovery_waiting_for_walk", "waiting for operator's stable factory Walk");
  }

  bool pastFallAngle() const {
    return sensors_.rpy.head<2>().cwiseAbs().maxCoeff() > config_.fall_angle;
  }

  bool recoveryStill() const {
    if (!sensor_fresh_ || sensors_.gyro.cwiseAbs().maxCoeff() > config_.recovery.gyro_limit) return false;
    for (std::size_t j = 10; j < bm::kJoints; ++j)
      if (std::abs(sensors_.dq[j]) > kTakeoverJointSpeed) return false;
    return true;
  }

  bool recoveryStanding() const {
    const auto& kinematics = core_.kinematics();
    const Eigen::AngleAxisf tilt(kinematics.torso_to_ground.rotation());
    return (tilt.axis().head<2>()*tilt.angle()).cwiseAbs().maxCoeff() <= config_.recovery.upright_angle &&
        kinematics.torso_to_ground.translation().z() >= config_.recovery.min_height &&
        kinematics.head_to_ground.translation().z() >= config_.recovery.min_height+.3249f;
  }

  bool pythonRecoveryClient() const {
    return config_.soccer_python_shortcuts && !strategy_run_.configured();
  }

  bool externalRunMatches(const std::string& run) const {
    // Python owns its lifecycle through its expiring session/context instead
    // of the reference supervisor's filesystem token. The worker also checks
    // the short RPC deadline before every request.
    return pythonRecoveryClient() ? run.empty() : strategy_run_.matches(run);
  }

  bool startPythonRecovery(double now) {
    const auto session = walk_resume_.session();
    const int mode = mode_.load();
    const bool first_fall = recovery_.canWaitForAuthorization() && recovery_.attempts() == 0;
    if (!pythonRecoveryClient() || session.empty() || !config_.recovery.enabled ||
        (mode != 0 && mode != 1) || now-mode_time_.load() > config_.mode_timeout ||
        now >= python_recovery_allowed_until_ || python_recovery_attempts_ <= 0 ||
        !sessionAlive(session, now) || !sensor_fresh_ || !pastFallAngle() ||
        waiting_mode_ || arm_draining_ || !custom_pending_.empty() || reentry_.pending() ||
        (recovery_.needed() && !first_fall) ||
        !(passiveFactoryControl() || (owner_ == "strategy" && owner_session_ == session &&
                                     (active_ || first_fall)))) return false;
    for (const auto& [other, received] : sessions_)
      if (other != session && now-received <= config_.heartbeat_timeout) return false;
    if (!deployment_gate_.acquire()) return false;
    if (first_fall) recovery_.completed();
    selectOwner("strategy", session, "python_factory_recovery", false, true);
    walk_resume_hold_session_.clear();
    external_run_.clear();
    external_allowed_until_ = python_recovery_allowed_until_;
    external_game_until_ = python_recovery_game_until_;
    external_attempts_ = python_recovery_attempts_;
    external_lease_.clear(); // a fresh heartbeat must acknowledge the new lease
    external_from_ = mode;
    external_phase_ = ExternalPhase::waiting;
    external_phase_at_ = external_started_at_ = now;
    external_stable_at_ = 0.;
    active_ = owns_control_ = waiting_mode_ = visual_ = stopping_ = sensor_hold_ = false;
    velocity_.setZero(); velocity_time_ = 0.;
    stop_reason_.clear(); fault_.clear(); error_.clear();
    pre_fall_yaw_ = core_.odometry().z();
    core_.stop();
    logMotionEvent("python_factory_recovery_started", mode == 0 ? "fallen in Damping" : "fallen in Stand");
    return true;
  }

  void clearWalkWatch() {
    walk_watch_session_.clear();
    walk_watch_run_.clear();
    walk_watch_allowed_until_ = walk_watch_game_until_ = 0.;
    walk_watch_blocked_ = false;
  }

  bool resumeFactoryWalk(double now) {
    if (active_ || waiting_mode_ || arm_draining_ || owns_control_ || reentry_.engaged() ||
        walk_watch_blocked_ || now >= walk_watch_allowed_until_ || mode_.load() != 2 ||
        !sessionAlive(walk_watch_session_, now) || !factoryStanding(now, true) ||
        !strategy_run_.matches(walk_watch_run_)) return false;
    for (const auto& [session, received] : sessions_)
      if (session != walk_watch_session_ && now-received <= config_.heartbeat_timeout) return false;
    if (!deployment_gate_.acquire()) return false;
    if (!strategy_run_.reserve(walk_watch_run_)) { deployment_gate_.release(); return false; }
    selectOwner("strategy", walk_watch_session_, "factory_walk_detected");
    owner_run_ = external_run_ = walk_watch_run_;
    walk_stand_until_ = walk_watch_allowed_until_; // reservation only; new lease must confirm
    external_game_until_ = walk_watch_game_until_;
    external_walk_only_ = true;
    external_phase_ = ExternalPhase::waiting;
    external_phase_at_ = external_started_at_ = now;
    external_stable_at_ = 0.;
    external_from_ = 2;
    pre_fall_yaw_ = core_.odometry().z();
    logMotionEvent("external_walk_watch_started", "same strategy run; waiting for stable Walk and the new lease");
    return true;
  }

  void updateExternal(double now, double& next_policy) {
    const int mode = mode_.load();
    const bool mode_fresh = now-mode_time_.load() <= config_.mode_timeout;
    if (mode_fresh && (mode == 0 || mode == 1)) walk_watch_blocked_ = false;
    if (!externalBusy() && !startPythonRecovery(now) && !resumeFactoryWalk(now)) {
      // LowState can show the fall before the asynchronous GetMode poll sees
      // factory Damping. Transfer only a fall that has never started an attempt.
      const bool waiting_for_first_attempt = recovery_.canWaitForAuthorization() && recovery_.attempts() == 0;
      const bool watch_walk = mode == 2 && walk_stand_lease_ == owner_lease_ && now < walk_stand_until_;
      if ((!active_ && !waiting_for_first_attempt) || !owns_control_ || !mode_fresh || mode < 0 || mode > 2 ||
          owner_ != "strategy" || (reentry_.pending() && (!watch_walk || reentry_.engaged())) ||
          (!waiting_for_first_attempt && (!fault_.empty() || recovery_.needed() || (!watch_walk && external_lease_ != owner_lease_))) ||
          (mode == 0 && (!config_.recovery.enabled || external_attempts_ == 0)) ||
          (!canWaitForExternalPermission(now) && !watch_walk) || !externalSessionCanWait(externalSession(now)) ||
          !strategy_run_.reserve(owner_run_)) return;
      if (waiting_for_first_attempt) recovery_.completed();
      fault_.clear(); error_.clear();
      // Only reserve after an actual loss of an active strategy's Custom mode.
      // The new lease discards its old ball, speed and kick commands.
      external_run_ = owner_run_;
      external_phase_ = ExternalPhase::waiting;
      external_phase_at_ = external_started_at_ = now;
      external_stable_at_ = 0.;
      external_from_ = mode;
      active_ = owns_control_ = waiting_mode_ = visual_ = stopping_ = sensor_hold_ = false;
      stop_reason_.clear();
      velocity_.setZero(); velocity_time_ = 0.;
      if (!waiting_for_first_attempt) pre_fall_yaw_ = core_.odometry().z();
      core_.stop();
      renewLease();
      logMotionEvent("external_recovery_started", externalPhaseName());
    }
    FactoryFeedback feedback;
    { std::lock_guard<std::mutex> lock(mutex_); feedback = factory_feedback_; }
    last_factory_body_ = feedback.body;
    last_factory_time_ = feedback.time;
    const bool consistent = mode_fresh && feedback.mode == mode && feedback.time > 0. && now-feedback.time <= .5;
    const bool confirmed_custom = consistent && mode == 3 && feedback.body == 6;
    // After confirmation the mode watchdog governs while LowState is fresh.
    // A missed status poll does not mean a known Custom controller changed.
    const bool established_custom = mode_fresh && mode == 3 && feedback.mode == 3 && feedback.body == 6 &&
        feedback.time > 0. && now-feedback.time <= config_.mode_timeout;
    external_custom_feedback_ready_ = established_custom;
    auto job = external_rpc_.load();
    if (external_phase_ == ExternalPhase::holding && consistent && mode >= 0 && mode < 3) {
      // This handoff already reached confirmed Custom. A new factory mode is
      // an operator selection, not a failed RPC to roll back. Keep the run's
      // Walk watch, but do not create a Damping recovery ticket from this hold.
      active_ = owns_control_ = false;
      velocity_.setZero(); velocity_time_ = 0.;
      core_.stop();
      selectOwner("manual", "", "factory_mode_selected_while_holding");
      finishExternal();
      logMotionEvent("external_walk_hold_released", "confirmed factory mode; waiting for stable Walk");
      return;
    }
    if (external_phase_ == ExternalPhase::draining) {
      if (job == ModeJob::idle || (job == ModeJob::done && !external_rpc_sent_.load())) {
        finishExternalDrain(now);
      } else if (job == ModeJob::done && consistent && feedback.time > external_rpc_returned_at_.load()) {
        // A synchronous RPC ack can precede the change. Do not read pre-change
        // Damping as proof that a sent request is already drained.
        if (mode != 3) {
          auto queued = ModeJob::queued;
          external_rollback_.compare_exchange_strong(queued, ModeJob::idle);
          const auto rollback = external_rollback_.load();
          if (rollback != ModeJob::sending && (rollback == ModeJob::done
                  ? feedback.time > external_rollback_returned_at_.load()
                  : feedback.time >= std::max(external_drain_not_before_,
                      external_rpc_returned_at_.load()+kExternalModeTimeout))) finishExternalDrain(now);
        } else if (confirmed_custom && external_rollback_tries_ < 3 &&
                   (external_rollback_.load() == ModeJob::idle || external_rollback_.load() == ModeJob::done) &&
                   (external_rollback_at_ == 0. || now-external_rollback_at_ >= 1.5)) {
          ++external_rollback_tries_;
          external_rollback_at_ = now;
          external_rollback_.store(ModeJob::queued);
        }
      }
      return;
    }
    const auto session = externalSession(now);
    if (external_phase_ == ExternalPhase::waiting && mode_fresh && mode != external_from_) {
      external_from_ = mode;
      external_stable_at_ = 0.;
    }
    const bool walk = external_from_ == 2;
    const double handoff_until = walk ? std::max(walk_stand_until_, external_allowed_until_) : external_allowed_until_;
    const bool game_permitted = externalPermissionCurrent(now) && session == ExternalSession::current;
    const bool permitted = game_permitted || (walk && session == ExternalSession::current &&
        walk_stand_lease_ == owner_lease_ && now < walk_stand_until_);
    const bool requesting_mode = external_phase_ == ExternalPhase::switching || external_phase_ == ExternalPhase::damping;
    const bool source_unsteady = mode == external_from_ && !recoveryStill();
    if ((!permitted || source_unsteady) && requesting_mode)
      external_rpc_expiry_.store(0.); // also stop a worker still checking GetStatus
    if ((!permitted || !sensor_fresh_ || source_unsteady) && requesting_mode && job == ModeJob::queued) {
      auto queued = ModeJob::queued;
      if (external_rpc_.compare_exchange_strong(queued, ModeJob::idle)) job = ModeJob::idle;
      else job = queued; // the worker already took the request; drain if it was sent
    }
    const bool unsent_switch = requesting_mode &&
        (job == ModeJob::idle || (job == ModeJob::done && !external_rpc_sent_.load()));
    const bool passive = external_phase_ == ExternalPhase::waiting || unsent_switch ||
        (external_phase_ == ExternalPhase::getting_up && canPauseRecovery());
    // Entering localization renews the lease. Allow the existing zero-velocity
    // stand while brain acknowledges it; completion still requires that lease.
    const bool rekeying_localization = external_phase_ == ExternalPhase::localizing &&
        handoff_until > 0. && now-external_phase_at_ < config_.heartbeat_timeout &&
        external_lease_ != owner_lease_ && session == ExternalSession::current;
    // The GC clock and the brain/lease clock are independent. A late GC
    // packet alone may keep an existing upright Walk handoff at zero speed;
    // it cannot authorize a new RPC, localization scan or strategy motion.
    const bool walk_gc_hold = walk && handoff_until > 0. &&
        now >= external_game_until_ && now < external_walk_context_until_ &&
        session == ExternalSession::current && sensor_fresh_ && mode_fresh && recoveryStanding() &&
        ((external_phase_ == ExternalPhase::switching && !unsent_switch && (mode == 2 || mode == 3)) ||
         ((external_phase_ == ExternalPhase::preparing || external_phase_ == ExternalPhase::holding ||
           external_phase_ == ExternalPhase::localizing) && established_custom));
    // The factory wait and the Custom damping wait have their own deadlines.
    // Stale GC or a brief heartbeat gap may only hold damping and reset dwell.
    // Never keep a revoked run, accept a second client, or actuate on stale data.
    const bool python_passive_wait = pythonRecoveryClient() && passive &&
        owner_session_ == walk_resume_.session() && externalSessionCanWait(session);
    if (!permitted && !rekeying_localization && !walk_gc_hold && !python_passive_wait &&
        (!passive || handoff_until == 0. || !externalSessionCanWait(session))) {
      logMotionEvent("external_recovery_authorization_lost",
                     external_allowed_until_ == 0. ? "game permission revoked" :
                     session != ExternalSession::current ? externalSessionReason(session) :
                     now >= external_game_until_ ? "game context expired" : "current lease not authorized");
      fault("external_recovery_authorization_lost", false);
      return;
    }
    if (external_waiting_for_permission_ == permitted) {
      external_waiting_for_permission_ = !permitted;
      if (walk_gc_hold && external_phase_ == ExternalPhase::localizing) {
        head_yaw_ = sensors_.q[0]-config_.calibration[0];
        head_pitch_ = sensors_.q[1]-config_.calibration[1];
      }
      logMotionEvent(permitted ? "external_recovery_authorization_restored" : "external_recovery_waiting_authorization",
                     permitted ? "fresh game context for current lease" :
                     walk_gc_hold ? "holding zero-speed Walk handoff for fresh game context" :
                     now >= external_game_until_ ? "waiting for game context" : externalSessionReason(session));
    }
    if (!permitted && unsent_switch) {
      // The worker did not submit the switch; recheck the original factory
      // conditions after permission comes back instead of keeping stale dwell.
      external_rpc_.store(ModeJob::idle);
      external_phase_ = ExternalPhase::waiting;
      external_stable_at_ = 0.;
    }
    if (external_phase_ == ExternalPhase::waiting) {
      if (now-external_started_at_ > kExternalWaitTimeout || (mode_fresh && (mode < 0 || mode > 2))) {
        fault("external_recovery_factory_wait_ended", false);
        return;
      }
      const bool safe_factory = permitted &&
          ((!external_walk_only_ && mode == 0 && consistent && feedback.body == 1 && !feedback.action_active &&
            config_.recovery.enabled && external_attempts_ > 0 && recoveryStill()) ||
           (mode == 1 && pythonRecoveryClient() && consistent && feedback.body == 2 &&
            !feedback.action_active && pastFallAngle() && recoveryStill()) ||
           (mode == 2 && factoryStanding(now, external_walk_only_)));
      if (!safe_factory) external_stable_at_ = 0.;
      else if (external_stable_at_ == 0.) external_stable_at_ = now;
      else if (now-external_stable_at_ >= config_.recovery.stable_time) {
        if (external_from_ == 2) external_hold_pose_ = sensors_.q;
        external_phase_ = mode == 1 ? ExternalPhase::damping : ExternalPhase::switching;
        external_phase_at_ = now;
        logMotionEvent("external_recovery_ready_to_switch", external_from_ == 0 ? "Damping" :
                       external_from_ == 1 ? "Stand to Damping" : "Walk");
      }
      return;
    }
    if (external_phase_ == ExternalPhase::damping) {
      if (now-external_phase_at_ > kExternalModeTimeout || (mode_fresh && mode != 1 && mode != 0)) {
        fault("external_recovery_damping_unconfirmed", false);
        return;
      }
      if (job == ModeJob::idle) {
        if (!(permitted && consistent && mode == 1 && feedback.body == 2 && !feedback.action_active &&
              pastFallAngle() && recoveryStill())) {
          external_phase_ = ExternalPhase::waiting;
          external_stable_at_ = 0.;
          return;
        }
        { std::lock_guard<std::mutex> lock(mutex_); external_rpc_run_ = external_run_; }
        external_rpc_from_.store(1);
        external_rpc_sent_.store(false);
        external_rpc_expiry_.store(std::min({handoff_until, now+.35, sensors_.time+config_.sensor_timeout}));
        external_rpc_.store(ModeJob::queued);
      } else if (job == ModeJob::done && (!external_rpc_sent_.load() ||
                 (consistent && mode == 0 && feedback.body == 1 && feedback.time > external_rpc_returned_at_.load()))) {
        external_rpc_.store(ModeJob::idle);
        external_from_ = mode;
        external_phase_ = ExternalPhase::waiting;
        external_stable_at_ = 0.;
      }
      return;
    }
    if (external_phase_ == ExternalPhase::switching) {
      if ((job == ModeJob::idle || (job == ModeJob::done && !external_rpc_sent_.load())) &&
          mode_fresh && mode >= 0 && mode <= 2 && (mode != external_from_ || !sensor_fresh_)) {
        // The operator can select Stand/Walk while we are still checking the
        // original Damping. No request is outstanding, so observe the new mode.
        external_rpc_.store(ModeJob::idle);
        external_phase_ = ExternalPhase::waiting;
        external_stable_at_ = 0.;
        return;
      }
      if (now-external_phase_at_ > (external_from_ == 2 ? kArmConfirmTimeout : kExternalModeTimeout) ||
          (mode_fresh && mode != external_from_ && mode != 3)) {
        fault("external_recovery_custom_unconfirmed", false);
        return;
      }
      if (job == ModeJob::idle) {
        const bool safe_factory = external_from_ == 0
            ? consistent && mode == 0 && feedback.body == 1 && !feedback.action_active && recoveryStill()
            : factoryStanding(now, external_walk_only_);
        if (!safe_factory) {
          external_phase_ = ExternalPhase::waiting;
          external_stable_at_ = 0.;
          return;
        }
        // Seed the firmware with the right first frame for the source mode.
        if (now-external_phase_at_ >= (external_from_ == 0 ? .10 : kArmPrimeSeconds)) {
          { std::lock_guard<std::mutex> lock(mutex_); external_rpc_run_ = external_run_; }
          external_rpc_from_.store(external_from_);
          external_rpc_sent_.store(false);
          external_rpc_expiry_.store(std::min({handoff_until, now+.35, sensors_.time+config_.sensor_timeout}));
          external_rpc_.store(ModeJob::queued);
        }
      } else if (job == ModeJob::done && !external_rpc_sent_.load()) {
        // Worker rechecked status/permission and didn't send the request.
        external_rpc_.store(ModeJob::idle);
        external_phase_ = ExternalPhase::waiting;
        external_stable_at_ = 0.;
      } else if (job == ModeJob::done && confirmed_custom && feedback.time > external_rpc_returned_at_.load()) {
        // Never start the standing model from a pre-switch sample.
        if (!sensor_fresh_ || sensors_.time <= external_rpc_returned_at_.load() ||
            (external_from_ == 2 && !(recoveryStill() && recoveryStanding()))) return;
        owns_control_ = true;
        if (external_from_ == 0) {
          external_phase_ = ExternalPhase::getting_up;
          recovery_.fallen(now);
          recovery_.request(external_attempts_, now);
          fault_.clear(); error_.clear();
        } else {
          if (external_walk_only_) {
            recovery_.completed();
            fault_.clear(); error_.clear();
          }
          external_phase_ = ExternalPhase::preparing;
          head_yaw_ = sensors_.q[0]-config_.calibration[0];
          head_pitch_ = sensors_.q[1]-config_.calibration[1];
          core_.resumeAfterGetUp(now); // Same continuous IMU origin as before leaving Custom.
          active_ = true;
          next_policy = now;
        }
        external_phase_at_ = now;
        external_stable_at_ = 0.;
        logMotionEvent("external_recovery_custom_confirmed", externalPhaseName());
      }
      return;
    }
    // updateRecovery owns LowState handling throughout the get-up, including
    // replacing an active command with damping during a short sample gap.
    const bool damping_wait = external_phase_ == ExternalPhase::getting_up && canPauseRecovery();
    if (!(damping_wait ? confirmed_custom : established_custom) ||
        (!sensor_fresh_ && external_phase_ != ExternalPhase::getting_up)) {
      // GetMode still says Custom, but GetStatus has not caught up. A damping
      // wait can keep damping; updateRecovery resets dwell until both agree.
      if (external_phase_ == ExternalPhase::getting_up && canPauseRecovery() &&
          mode_fresh && mode == 3 && !consistent) return;
      if (external_phase_ == ExternalPhase::getting_up && mode_fresh && mode >= 0 && mode <= 2)
        failGetUp("recovery_external_mode", now);
      else fault("external_recovery_feedback_lost", false);
      return;
    }
    // Restart localization after official release. No head scan, velocity,
    // kick or get-up is issued by the standing phase.
    if (external_phase_ == ExternalPhase::localizing && permitted && !game_permitted) {
      head_yaw_ = sensors_.q[0]-config_.calibration[0];
      head_pitch_ = sensors_.q[1]-config_.calibration[1];
      external_phase_ = ExternalPhase::holding;
      logMotionEvent("external_walk_holding", "restricted game context; holding zero speed");
    }
    if (external_phase_ == ExternalPhase::holding) {
      if (!recoveryStanding()) { fault("external_recovery_not_standing", false); return; }
      if (!permitted && now-external_game_until_ >= kExternalWaitTimeout) {
        fault("external_walk_game_wait_timeout", false); return;
      }
      if (!game_permitted) return;
      external_phase_ = ExternalPhase::preparing;
      external_phase_at_ = now;
      external_stable_at_ = 0.;
    }
    if (external_phase_ == ExternalPhase::preparing) {
      if (!(customMotionReady() && recoveryStill() && recoveryStanding())) external_stable_at_ = 0.;
      else if (external_stable_at_ == 0.) external_stable_at_ = now;
      const bool settled = external_stable_at_ > 0. && now-external_stable_at_ >= config_.recovery.stable_time;
      if (!settled && now-external_phase_at_ > config_.prepare_seconds+3.)
        fault("external_recovery_not_standing", false);
      else if (now-external_phase_at_ > kExternalWaitTimeout)
        fault("external_walk_game_wait_timeout", false);
      else if (settled && permitted && !game_permitted) {
        external_phase_ = ExternalPhase::holding;
        logMotionEvent("external_walk_holding", "restricted game context; holding zero speed");
      } else if (settled && game_permitted) {
        external_phase_ = ExternalPhase::localizing;
        external_phase_at_ = now;
        external_localized_ = false;
        recovery_completed_stamp_ns_ = sensors_.stamp_ns;
        recovery_yaw_delta_ = bm::normalizeAngle(core_.odometry().z() - pre_fall_yaw_);
        selectOwner("localization", owner_session_, "external_walk_localizing");
        logMotionEvent("external_recovery_localizing", "factory Walk may have changed field position");
      }
    } else if (external_phase_ == ExternalPhase::localizing) {
      if (now-external_phase_at_ > kExternalWaitTimeout) fault("external_recovery_localization_timeout", false);
      else if (game_permitted && external_localized_ && customMotionReady()) {
        selectOwner("strategy", owner_session_, "external_walk_localized");
        logMotionEvent("external_recovery_complete", "strategy can use fresh commands in Custom");
        finishExternal();
      }
    }
  }

  void updateReentry(double now) {
    const bool engaged = reentry_.engaged();
    const auto before = reentry_.phase();
    if (reentry_.phase() == bm::PenaltyReentry::Phase::penalized && !reentry_.penalized() && active_ && mode_.load() == 3)
      reentry_.cancel("Custom_retained_after_penalty"); // no factory handoff was needed
    bm::PenaltyReentry::Frame frame;
    frame.now = now;
    frame.handoff_timeout = kArmConfirmTimeout+config_.prepare_seconds+3.+config_.reentry.stable_time;
    frame.mode = mode_.load();
    frame.mode_fresh = now-mode_time_.load() <= config_.mode_timeout;
    frame.game_fresh = now <= reentry_game_until_ && sessionAlive(reentry_.session(), now);
    for (const auto& candidate : sessions_)
      if (candidate.first != reentry_.session() && sessionAlive(candidate.first, now)) frame.game_fresh = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      last_factory_body_ = factory_feedback_.body;
      last_factory_time_ = factory_feedback_.time;
    }
    frame.recovery_busy = recovery_.needed();
    frame.factory_standing = !active_ && !waiting_mode_ && (frame.mode == 2 || frame.mode == 4) &&
        factoryStanding(now, false, frame.mode);
    frame.custom_ready = customMotionReady() &&
        std::max(std::abs(sensors_.rpy.x()), std::abs(sensors_.rpy.y())) <= config_.recovery.upright_angle &&
        core_.kinematics().torso_to_ground.translation().z() >= config_.recovery.min_height &&
        sensors_.gyro.cwiseAbs().maxCoeff() <= config_.recovery.gyro_limit;
    for (std::size_t j = 10; j < bm::kJoints; ++j)
      frame.custom_ready = frame.custom_ready && std::abs(sensors_.dq[j]) <= kTakeoverJointSpeed;
    const std::string session = reentry_.session();
    const auto action = reentry_.update(frame, config_.heartbeat_timeout);
    if (before != reentry_.phase() && reentry_.reason() == "reentry_authorization_lost")
      clearWalkResume("penalty reentry authorization expired");
    if (before != reentry_.phase()) logMotionEvent("penalty_reentry_phase", reentry_.name());
    if (engaged && !reentry_.pending() && action != bm::PenaltyReentry::Action::release && !recovery_.needed()) {
      const auto reason = reentry_.reason();
      fault(reason, owns_control_ && mode_.load() == 3);
      reentry_.fail(reason); // do not retry this ticket after a failed handoff
    } else if (action == bm::PenaltyReentry::Action::arm) {
      try {
        arm(now);
        reentry_guard_session_ = session;
        reentry_movement_until_ = 0.;
        reentry_guard_sequence_ = 0;
        logMotionEvent("penalty_reentry_started", "back Stand then stable Walk; requesting Custom automatically");
      } catch (const std::exception& e) {
        reentry_.fail(std::string("reentry_arm_failed: ")+e.what());
        error_ = reentry_.reason();
      }
    } else if (action == bm::PenaltyReentry::Action::localize) {
      ++localization_generation_;
      selectOwner("localization", session, "penalty_reentry_complete", true, true);
      velocity_.setZero(); velocity_time_ = 0.;
      logMotionEvent("penalty_reentry_complete", "Custom ready; automatically localizing during penalty");
    } else if (action == bm::PenaltyReentry::Action::strategy) {
      selectOwner("strategy", session, "penalty_reentry_localized", true, true);
      reentry_movement_until_ = 0.;
      logMotionEvent("penalty_reentry_localized", "strategy restored; waiting for official penalty release");
    } else if (action == bm::PenaltyReentry::Action::release) {
      selectOwner("strategy", session, "penalty_reentry_released", true, true);
      reentry_movement_until_ = 0.; // require a fresh heartbeat and commands in the new lease
      logMotionEvent("penalty_reentry_released", "official penalty release received; fresh strategy commands may resume");
    }
  }

  bool reentryMovementAllowed(double now) const {
    return reentry_guard_session_.empty() ||
        (owner_session_ == reentry_guard_session_ && reentry_.phase() == bm::PenaltyReentry::Phase::idle &&
         now <= reentry_movement_until_);
  }

  void clearWalkResume(const std::string& reason = "registration cleared") {
    python_recovery_allowed_until_ = python_recovery_game_until_ = 0.;
    python_recovery_attempts_ = 0;
    if (walk_resume_retry_) {
      logMotionEvent("factory_walk_resume_retry_cancelled", reason);
      walk_resume_retry_.reset();
    }
    walk_resume_.clear();
    walk_resume_allowed_until_ = 0.;
    walk_resume_stable_since_ = 0.;
    walk_resume_pending_session_.clear();
    walk_resume_owner_ = "manual";
    walk_resume_movement_until_ = 0.;
    walk_resume_hold_session_.clear();
  }

  bool walkResumeStandOnly(double now) const {
    return !walk_resume_hold_session_.empty() && walk_resume_hold_session_ == owner_session_ &&
        now >= walk_resume_movement_until_;
  }

  bool passiveFactoryControl() const {
    return owner_ == "manual" && !active_ && !owns_control_ && !waiting_mode_ && !arm_draining_ &&
        !reentry_.engaged() && !externalBusy() && !recovery_.needed() &&
        (fault_.empty() || fault_ == "custom_mode_lost" || fault_ == "recovery_external_mode" ||
         fault_ == "walk_resume_strategy_lost");
  }

  void updateWalkResume(double now) {
    if (!config_.soccer_python_shortcuts || walk_resume_.session().empty() || externalBusy()) return;
    const auto session = walk_resume_.session();
    const bool competing = std::any_of(sessions_.begin(), sessions_.end(), [&](const auto& entry) {
      return entry.first != session && now-entry.second <= config_.heartbeat_timeout;
    });
    const bool pending = !walk_resume_pending_session_.empty();
    if (walkResumeStandOnly(now) && (visual_ || velocity_time_ != 0.)) stopMotion("walk_resume_stand_only");
    if (competing || !sessionAlive(session, now)) {
      if (pending) fault("walk_resume_strategy_lost", mode_.load() == 3);
      else if (!competing && passiveFactoryControl()) {
        // Expire every permission and the previous Walk edge. Retain only
        // the identity that may establish a new baseline after feedback returns.
        WalkResumeRetry retry{session, walk_resume_owner_, now, 0.};
        clearWalkResume();
        walk_resume_retry_ = std::move(retry);
        logMotionEvent("factory_walk_resume_heartbeat_lost", "waiting for the same strategy in Prepare or Damping");
      } else if (!walk_resume_hold_session_.empty()) selectOwner("manual", "", "walk_resume_strategy_lost");
      else clearWalkResume();
      return;
    }
    const bool fresh = now-mode_time_.load() <= config_.mode_timeout;
    const int mode = mode_.load();
    if (pending) {
      if (now >= walk_resume_allowed_until_ || (fresh && mode != arm_source_mode_.load() && mode != 3))
        fault("walk_resume_cancelled", mode == 3);
      return;
    }
    walk_resume_.observe(mode, fresh, now, config_.recovery.wait_timeout);
    if (!fresh || !walk_resume_.requested(now) || now >= walk_resume_allowed_until_ ||
        !custom_pending_.empty() || owns_control_ || reentry_.pending() || !takeoverBlocker(now).empty()) {
      walk_resume_stable_since_ = 0.;
      return;
    }
    if (walk_resume_stable_since_ == 0.) walk_resume_stable_since_ = now;
    if (now-walk_resume_stable_since_ < config_.recovery.stable_time) return;
    // Reuse the checked, measured-pose handoff. This path never arms from
    // Damping/Prepare or a stale strategy grant. Initial registration observes
    // the current mode and cannot manufacture an operator Walk transition.
    walk_resume_.consume();
    try {
      arm(now);
      recovery_.completed();
      selectOwner("manual", "", "factory_walk_preparing");
      walk_resume_pending_session_ = session;
      custom_pending_ = "walk-resume:" + std::to_string(wallNanoseconds());
      custom_stable_since_ = 0.;
      logMotionEvent("factory_walk_resume_started", "operator selected Walk; original strategy is live and authorized");
    } catch (const std::exception& e) { error_ = e.what(); }
  }

  std::string takeoverBlocker(double now) const {
    if (recovery_.running() || canPauseRecovery() || externalBusy()) return "automatic recovery is in progress";
    if (reentry_.takingControl()) return "penalty reentry is in progress";
    if (active_ || waiting_mode_ || arm_draining_) return "BHuman already controls the robot or is preparing";
    if (now - mode_time_.load() > config_.mode_timeout) return "robot mode feedback is stale";
    const int source_mode = mode_.load();
    if (!bm::handoffSourceMode(source_mode)) return "first stand the robot in factory Prepare (1), Walk (2) or Soccer (4) mode";
    if (!sensors_.valid() || now - sensors_.time > config_.sensor_timeout) return "low state is stale or invalid";
    if (std::max(std::abs(sensors_.rpy.x()), std::abs(sensors_.rpy.y())) > config_.arm_angle)
      return "robot must be upright before takeover";
    if (stationary_since_ == 0. || now - stationary_since_ < kTakeoverStillSeconds)
      return "stop walking and hold still for at least 0.3 seconds";
    // A failed recovery may be explicitly cleared, but never interrupt a live
    // factory get-up. Recovery::needed is handled separately from its activity.
    FactoryFeedback feedback;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      feedback = factory_feedback_;
    }
    if (feedback.time <= 0. || now-feedback.time > .5 || feedback.mode != source_mode ||
        feedback.action_active || !bm::handoffSourceController(source_mode, feedback.body))
      return "waiting for an idle factory controller: Prepare (1, body 2), Walk (2, body 3/12) or Soccer (4, body 10)";
    if (!recoveryStanding() || !recoveryStill()) return "robot must be standing still at full height before takeover";
    return "";
  }

  void controlResponse(const std::string& id, const std::string& state, const std::string& detail) {
    Json body = {{"runtime_id", runtime_id_}, {"state", state}, {"detail", detail},
                 {"stamp_ns", wallNanoseconds()}};
    if (!control_results_.count(id)) control_result_order_.push_back(id);
    control_results_[id] = body;
    while (control_result_order_.size() > 32) {
      control_results_.erase(control_result_order_.front());
      control_result_order_.pop_front();
    }
    booster_msgs::msg::RpcRespMsg message;
    message.uuid(id); message.header("{}"); message.body(body.dump());
    control_response_pub_.Write(&message);
  }

  bool calibrationStance() const {
    return owner_ == "manual" && owns_control_ && customReady() && fault_.empty() &&
        !recovery_.needed() && !reentry_.pending() && !visual_ && !core_.output().walking &&
        recoveryStanding() && velocity_.isZero() && remote_velocity_.isZero() &&
        core_.internalVelocity().isZero(1e-3f);
  }

  void releaseCalibration(const std::string& reason) {
    head_pitch_ = calibration_->pitch;
    head_yaw_ = calibration_->yaw;
    calibration_.reset();
    renewLease(); // discard queued targets and require a fresh neutral stick
    logMotionEvent("compensation_calibration_released", reason);
  }

  void beginCompensationCalibration(const Request& request, double now) {
    if (request.body.value("runtime_id", std::string{}) != runtime_id_ || request.lease != owner_lease_) {
      controlResponse(request.uuid, "rejected", "motion runtime or manual lease changed");
      return;
    }
    if (calibration_ || !calibrationStance() || !recoveryStill()) {
      controlResponse(request.uuid, "rejected", "need an idle, stationary BHuman manual Custom stance");
      return;
    }
    if (std::any_of(sessions_.begin(), sessions_.end(), [&](const auto& s) { return sessionAlive(s.first, now); })) {
      controlResponse(request.uuid, "rejected", "stop strategy clients before calibrating");
      return;
    }
    calibration_ = Calibration{request.session, head_pitch_, head_yaw_, now + config_.heartbeat_timeout};
    renewLease();
    velocity_time_ = 0.;
    logMotionEvent("compensation_calibration_started", "operator field compensation calibration");
    controlResponse(request.uuid, "ready", "neck calibration control ready; body motion remains blocked");
  }

  void enterCustom(const Request& request, double now) {
    if (request.body.value("runtime_id", std::string{}) != runtime_id_) {
      controlResponse(request.uuid, "rejected",
                      "motion service restarted; run scripts/internal/motion/change_custom.sh again");
      return;
    }
    const auto old = control_results_.find(request.uuid);
    if (old != control_results_.end()) {
      const auto state = old->second.at("state").get<std::string>();
      const auto detail = old->second.at("detail").get<std::string>();
      controlResponse(request.uuid, state, detail); // retry is idempotent
      return;
    }
    if (!custom_pending_.empty()) {
      controlResponse(request.uuid, "rejected", "another Custom takeover is in progress");
      return;
    }
    if (customReady()) {
      controlResponse(request.uuid, owner_ == "manual" && !calibration_ ? "ready" : "rejected",
                      calibration_ ? "calibration in progress" :
                      owner_ == "manual" ? "BHuman is already in Custom/manual; no mode change made" :
                      "strategy/localization owns motion; use LT+X to return to manual first");
      return;
    }
    const auto blocker = takeoverBlocker(now);
    if (!blocker.empty()) { controlResponse(request.uuid, "rejected", blocker); return; }
    try {
      arm(now); // validates sensors/posture again and takes the deployment gate
      recovery_.completed(); // an explicit operator takeover clears a previous recovery failure
      // The Agent may already have registered before the terminal handoff.
      // Keep only its eligibility for a future Walk, never its old motion grant.
      const auto walk_session = walk_resume_.session();
      selectOwner("manual", "");
      if (!walk_session.empty()) walk_resume_.authorize(walk_session, arm_source_mode_.load());
      custom_pending_ = request.uuid;
      custom_stable_since_ = 0.;
      controlResponse(request.uuid, "accepted", "waiting for Custom confirmation and preparation");
    } catch (const std::exception& e) { controlResponse(request.uuid, "rejected", e.what()); }
  }

  void onRemote(const void* p) {
    const auto& state = *static_cast<const booster_interface::msg::RemoteControllerState*>(p);
    std::lock_guard<std::mutex> lock(mutex_);
    if (remote_events_.size() >= 64) {
      remote_events_.clear();
      remote_overflow_ = true;
    }
    remote_events_.push_back({state, nowSeconds()});
  }

  void disconnectRemote() {
    if (calibration_) releaseCalibration("remote disconnected");
    remote_connected_ = remote_centered_ = false;
    remote_velocity_.setZero();
    remote_buttons_ = 0;
    remote_head_.cancel();
    remote_head_.blocked = true;
    if (owner_ == "manual") stopMotion("remote_disconnected");
  }

  bool remoteHeadAllowed(double now) const {
    if (!remote_connected_ || !owns_control_ || !customReady() || !fault_.empty() ||
        calibration_ || recovery_.needed() || reentry_.pending() || visual_ || walkResumeStandOnly(now))
      return false;
    return owner_ == "manual" || now < localized_head_until_;
  }

  void moveRemoteHead(float degrees) {
    const float step = degrees * bm::kPi / 180.f;
    head_yaw_ = std::clamp(head_yaw_ + remote_head_.yaw * step, config_.lower[0], config_.upper[0]);
    head_pitch_ = std::clamp(head_pitch_ + remote_head_.pitch * step, config_.lower[1], config_.upper[1]);
  }

  void handleRemote(const RemoteEvent& event, double now) {
    const auto& joy = event.state;
    // K1 publishes controller changes as events, not a periodic velocity heartbeat.
    if (joy.event() == booster::robot::b1::REMOVE ||
        now - event.received > config_.command_timeout ||
        !std::isfinite(joy.lx()) || !std::isfinite(joy.ly()) || !std::isfinite(joy.rx())) {
      disconnectRemote();
      return;
    }
    const int buttons = config_.soccer_python_shortcuts && joy.lt() && !joy.rt() && joy.y() ? 4 :
        config_.soccer_python_shortcuts && joy.lt() && !joy.rt() && joy.x() ? 2 :
        joy.lt() && !joy.rt() ? (joy.a() ? 1 : joy.b() ? 2 : joy.x() ? 4 : 0) : 0;
    const int pressed = remote_connected_ ? buttons & ~remote_buttons_ : 0;
    remote_buttons_ = buttons;
    remote_connected_ = true;
    const bool was_held = remote_head_.held();
    remote_head_.input(joy, event.received > manual_input_after_ && remoteHeadAllowed(now), now);
    if (!was_held && remote_head_.held()) {
      // Start from the actual command, not an automatic scan target that
      // may be far ahead of the rate-limited neck. Preserve even short taps.
      head_yaw_ = core_.output().q[0];
      head_pitch_ = core_.output().q[1];
      moveRemoteHead(4.f);
    }
    if (calibration_) {
      if (buttons == 4) releaseCalibration("operator selected manual");
      return;
    }
    if (pressed == 4) {
      clearWalkWatch();
      if (!walk_resume_pending_session_.empty()) {
        fault("walk_resume_cancelled_by_operator", owns_control_ && mode_.load() == 3);
        return;
      }
      clearWalkResume("operator selected manual");
    }
    if (pressed == 4 && (externalBusy() ||
        (owner_ == "strategy" && mode_.load() != 3 && !reentry_.pending() && !recovery_.needed()))) {
      if (external_phase_ != ExternalPhase::draining || fault_ != "external_recovery_cancelled_by_operator")
        fault("external_recovery_cancelled_by_operator", false);
      return;
    }
    if (pressed == 4 && reentry_.pending()) {
      if (reentry_.takingControl()) fault("reentry_cancelled_by_operator", owns_control_ && mode_.load() == 3);
      else selectOwner("manual", "", "reentry_cancelled_by_operator");
      return;
    }
    if (pressed == 4 && recovery_.needed()) {
      // LT+X can cancel while waiting, during motion or while settling.
      if (owns_control_) fault("recovery_cancelled_by_operator", mode_.load() == 3);
      else selectOwner("manual", "", "recovery_cancelled_by_operator");
      return;
    }
    auto axis = [this](float value) {
      const float magnitude = std::clamp((std::abs(value) - config_.remote_deadzone) /
                                         (1.f - config_.remote_deadzone), 0.f, 1.f);
      return std::copysign(magnitude, value);
    };
    const float forward = axis(-joy.ly());
    Eigen::Vector3f velocity(forward * (forward >= 0.f ? config_.remote_forward : config_.remote_backward),
                             axis(-joy.lx()) * config_.remote_lateral, axis(-joy.rx()) * config_.remote_yaw);
    if (reentry_.engaged() || externalBusy()) { remote_velocity_.setZero(); return; }
    if (recovery_.running() || !sensor_fresh_ || !active_ || waiting_mode_ || core_.output().preparing || !custom_pending_.empty() ||
        mode_.load() != 3 || now - mode_time_.load() > config_.mode_timeout) {
      remote_velocity_.setZero();
      if (pressed) error_ = reentry_.pending() ? "penalty reentry: waiting for back Stand and stable Walk" :
          "run scripts/internal/motion/change_custom.sh from factory Walk before using LT+A/B/X";
      return;
    }
    try {
      if (pressed == 4) {
        selectOwner("manual", "");
        error_.clear();
      } else if (pressed == 1 || pressed == 2) {
        std::string session;
        for (const auto& candidate : sessions_) {
          if (!sessionAlive(candidate.first, now)) continue;
          if (!session.empty()) throw std::invalid_argument("multiple strategy clients; stop the extra client first");
          session = candidate.first;
        }
        if (session.empty()) throw std::invalid_argument("start strategy before LT+A/LT+B");
        selectOwner(pressed == 1 ? "localization" : "strategy", session);
        if (config_.soccer_python_shortcuts) {
          walk_resume_.authorize(session);
          walk_resume_owner_ = pressed == 1 ? "localization" : "strategy";
          walk_resume_seen_sessions_.insert(session);
        }
        error_.clear();
      }
      if (velocity.isZero()) remote_centered_ = true;
      if (owner_ == "manual" && remote_centered_ && event.received > manual_input_after_) {
        remote_velocity_ = velocity;
        // Sticks never arm; they supply velocity only after explicit readiness.
      }
    } catch (const std::exception& e) { error_ = e.what(); }
  }

  void applyHeartbeat(const Request& request, double now) {
    if (request.session == owner_session_ && request.lease == owner_lease_) localized_head_until_ = 0.;
    if (request.session == owner_session_ && request.lease == owner_lease_) restricted_walk_context_ = false;
    const bool heartbeat_gap = !sessionAlive(request.session, now);
    for (auto it = sessions_.begin(); it != sessions_.end();) {
      // Keep the selected session's last receive time for passive recovery.
      // sessionAlive() still uses the normal deadline for movement.
      const double retention = it->first == owner_session_ ? config_.recovery.heartbeat_grace : config_.heartbeat_timeout;
      if (now - it->second > retention) it = sessions_.erase(it);
      else ++it;
    }
    if (sessions_.size() < 8 || sessions_.count(request.session)) sessions_[request.session] = request.received;
    const auto walk = request.body.find("walk_resume");
    const bool stand_context = walk != request.body.end() && walk->at("runtime_id") == runtime_id_;
    const bool stand_allowed = stand_context && walk->at("stand_allowed").get<bool>();
    const int observed_mode = mode_.load();
    if (walk_resume_retry_ && request.session != walk_resume_retry_->session)
      clearWalkResume("different strategy session observed during heartbeat loss");
    bool restored = false;
    if (walk_resume_retry_) {
      // An executor stall can resume its heartbeat before its decision loop.
      // Closing the client also sends a deny and never sends a later grant.
      // Neither can register or move the robot on the strength of a deny.
      if (!stand_allowed || heartbeat_gap) walk_resume_retry_->first_heartbeat = 0.;
      if (stand_allowed && request.received > walk_resume_retry_->suspended_at) {
        if (walk_resume_retry_->first_heartbeat == 0.) walk_resume_retry_->first_heartbeat = now;
        if ((observed_mode == 0 || observed_mode == 1) && passiveFactoryControl()) {
          std::lock_guard<std::mutex> lock(mutex_);
          restored = factory_feedback_.mode == observed_mode &&
              factory_feedback_.time > walk_resume_retry_->first_heartbeat && now-factory_feedback_.time <= .5;
        }
      }
    }
    const bool first = !walk_resume_seen_sessions_.count(request.session) && walk_resume_seen_sessions_.size() < 64;
    if (config_.soccer_python_shortcuts && stand_allowed && walk_resume_.session().empty() &&
        (first || restored) && now-mode_time_.load() <= config_.mode_timeout) {
      bool exclusive = true;
      for (const auto& [other, received] : sessions_)
        if (other != request.session && now-received <= config_.heartbeat_timeout) exclusive = false;
      if (exclusive) {
        if (restored && fault_ == "walk_resume_strategy_lost") { fault_.clear(); error_.clear(); }
        walk_resume_.authorize(request.session, observed_mode);
        walk_resume_owner_ = restored ? walk_resume_retry_->owner : "strategy";
        walk_resume_retry_.reset();
        walk_resume_seen_sessions_.insert(request.session);
        logMotionEvent(restored ? "factory_walk_resume_reregistered" : "factory_walk_resume_registered",
                       "live Demo registered; waiting for a new operator Walk selection");
      }
    }
    if (request.session == walk_resume_.session()) {
      python_recovery_allowed_until_ = 0.;
      if (pythonRecoveryClient() && externalBusy() && request.session == owner_session_ && request.lease == owner_lease_)
        external_allowed_until_ = 0.;
      walk_resume_allowed_until_ = stand_allowed ? request.received + config_.heartbeat_timeout : 0.;
      const bool move = stand_allowed && walk->at("movement_allowed").get<bool>();
      walk_resume_movement_until_ = move ? request.received + config_.heartbeat_timeout : 0.;
    }
    if (const auto context = request.body.find("penalty_reentry"); context != request.body.end()) {
      const int64_t gc_stamp = context->at("gc_stamp_ns").get<int64_t>();
      const double gc_age = (wallNanoseconds()-gc_stamp)*1e-9;
      const bool valid_context = context->value("runtime_id", std::string{}) == runtime_id_ &&
          gc_stamp > 0 && gc_age >= -.1;
      const bool matches_lease = request.session == owner_session_ && request.lease == owner_lease_ &&
          context->value("context_lease", std::string{}) == owner_lease_;
      const bool penalized = context->at("penalized").get<bool>();
      const bool allowed = context->at("allowed").get<bool>();
      // During localization the scan must finish first. The same client
      // reports the confirmed field pose in its existing heartbeat.
      if (matches_lease && valid_context && gc_age <= config_.reentry.game_timeout &&
          allowed && !penalized && context->at("localized").get<bool>() &&
          !context->value("playing", false))
        localized_head_until_ = request.received + config_.heartbeat_timeout;
      const bool python_permission = pythonRecoveryClient() && request.session == walk_resume_.session() &&
          stand_allowed && walk->at("movement_allowed").get<bool>() && request.body.value("recovery_allowed", false);
      if (python_permission && valid_context && gc_age <= config_.recovery.external_game_timeout &&
          context->value("context_lease", std::string{}) == request.lease && allowed && !penalized) {
        python_recovery_game_until_ = now+config_.recovery.external_game_timeout-gc_age;
        python_recovery_allowed_until_ = std::min(request.received+config_.heartbeat_timeout, python_recovery_game_until_);
        python_recovery_attempts_ = std::clamp(request.body.value("getup_attempts", 0), 0, 10);
      }
      // A StopPlay packet explicitly marked by brain, or an otherwise
      // permitted penalty, can grant standing, never the get-up/play grant.
      const bool can_stand = allowed || context->value("stop_play", false);
      const auto run = request.body.value("strategy_run", std::string{});
      if (matches_lease && externalBusy() && external_from_ == 2) {
        const bool same_context = valid_context && run == external_run_ && can_stand;
        external_walk_context_until_ = same_context ? request.received+config_.heartbeat_timeout : 0.;
        if (!allowed || penalized || run != external_run_) external_allowed_until_ = 0.;
      }
      if (matches_lease && (!can_stand || (externalBusy() && run != external_run_)))
        walk_stand_until_ = 0.;
      if (valid_context && gc_age <= config_.recovery.external_game_timeout) {
        if (matches_lease && owner_ == "strategy" && can_stand &&
            (walk_watch_session_ != request.session || walk_watch_run_ != run) && strategy_run_.matches(run)) {
          clearWalkWatch();
          walk_watch_session_ = request.session;
          walk_watch_run_ = run;
          logMotionEvent("external_walk_watch_enabled", "factory Walk monitoring for this strategy run");
        }
        // Ownership can be cleared by a motion fault. The run token and its
        // original session may refresh the watch, never a motion command.
        if (request.session == walk_watch_session_ && !walk_watch_session_.empty() && run == walk_watch_run_) {
          walk_watch_game_until_ = now+config_.recovery.external_game_timeout-gc_age;
          walk_watch_allowed_until_ = can_stand
              ? std::min(request.received+config_.heartbeat_timeout, walk_watch_game_until_) : 0.;
        }
      }
      if (valid_context && gc_age <= config_.recovery.external_game_timeout && matches_lease &&
          (strategy_run_.configured() || (pythonRecoveryClient() && externalBusy())) && request.received > external_heartbeat_at_) {
        external_heartbeat_at_ = request.received;
        external_game_until_ = now + config_.recovery.external_game_timeout-gc_age;
        if (can_stand && !run.empty() && run == walk_watch_run_ && request.session == walk_watch_session_ &&
            (!externalBusy() || run == external_run_)) {
          owner_run_ = run;
          walk_stand_lease_ = request.lease;
          walk_stand_until_ = std::min(request.received+config_.heartbeat_timeout, external_game_until_);
          restricted_walk_context_ = !allowed || penalized;
        } else walk_stand_until_ = 0.;
        if (allowed && !penalized &&
            (pythonRecoveryClient() ? python_permission && python_recovery_attempts_ > 0 : !run.empty()) &&
            (!externalBusy() || run == external_run_)) {
          owner_run_ = run;
          external_lease_ = request.lease;
          external_attempts_ = std::clamp(request.body.value("getup_attempts", 0), 0, 10);
          external_allowed_until_ = std::min(request.received+config_.heartbeat_timeout, external_game_until_);
          external_localized_ = context->at("localized").get<bool>();
        } else {
          external_allowed_until_ = 0.;
          external_localized_ = false;
        }
      }
      if (valid_context && gc_age <= config_.reentry.game_timeout) {
        const auto old_phase = reentry_.phase();
        const auto sequence = request.body.value("heartbeat_seq", uint64_t{0});
        const bool accepted = reentry_.heartbeat(request.session, sequence, request.received,
            penalized, allowed, matches_lease && context->at("localized").get<bool>());
        if (accepted && request.session == reentry_.session())
          reentry_game_until_ = now+std::max(0., config_.reentry.game_timeout-gc_age);
        if (old_phase != reentry_.phase()) logMotionEvent("penalty_reentry_phase", reentry_.name());
        if (matches_lease && request.session == reentry_guard_session_ && sequence > reentry_guard_sequence_) {
          reentry_guard_sequence_ = sequence;
          reentry_movement_until_ = !penalized && allowed ?
              now+std::min(config_.reentry.game_timeout-gc_age, double(config_.heartbeat_timeout)) : 0.;
        }
      }
    }
    if (request.session == owner_session_ && request.lease == owner_lease_) {
      recovery_allowed_ = request.body.value("recovery_allowed", false);
      heartbeat_receive_interval_ms_ = recovery_auth_.last() > 0. ? (request.received-recovery_auth_.last())*1000. : 0.;
      heartbeat_sequence_ = request.body.value("heartbeat_seq", uint64_t{0});
      heartbeat_send_interval_ms_ = request.body.value("send_interval_ms", 0.);
      heartbeat_transport_ms_ = request.transport_ms;
      heartbeat_queue_ms_ = std::max(0., (now-request.received)*1000.);
      recovery_auth_.heartbeat(request.received, recovery_allowed_, config_.heartbeat_timeout);
      if (heartbeat_receive_interval_ms_ > 200. || now-heartbeat_log_time_ >= 1.) {
        heartbeat_log_time_ = now;
        logMotionEvent("heartbeat_received", "same session and lease");
      }
    }
  }

  void acceptIntercept(const Json& body, const Request& request, double now) {
    // Every accepted MOVE replaces the old hint. A malformed or expired
    // optional observation leaves this one command's fallback velocity intact.
    intercept_.reset();
    const auto i=body.find("intercept");
    if (i==body.end() || !i->is_object()) return;
    try {
      if (i->at("runtime_id").get<std::string>()!=runtime_id_) return;
      const auto& p=i->at("position");
      const auto& v=i->at("velocity");
      const auto& o=i->at("reference_odometry");
      if (p.size()!=2 || v.size()!=2 || o.size()!=3 || !p.is_array() || !v.is_array() || !o.is_array()) return;
      const int64_t estimate=i->at("estimate_stamp_ns").get<int64_t>();
      const int64_t seen=i->at("seen_stamp_ns").get<int64_t>();
      const int64_t wall=wallNanoseconds();
      if (seen<=0 || seen>estimate || estimate>wall) return;
      const double estimateAge = nanosecondsBetween(wall, estimate);
      const double seenAge = nanosecondsBetween(wall, seen);
      const double remaining=std::min({.18-std::max(0.,request.transport_ms*.001)-std::max(0.,now-request.received),
                                      .20-estimateAge,.25-seenAge});
      if (remaining<=0.) return;
      bm::InterceptSample sample;
      sample.position={finiteFloat(p.at(0)),finiteFloat(p.at(1))};
      sample.velocity={finiteFloat(v.at(0)),finiteFloat(v.at(1))};
      sample.reference_odometry={finiteFloat(o.at(0)),finiteFloat(o.at(1)),finiteFloat(o.at(2))};
      sample.seconds=finiteFloat(i->at("seconds"));
      sample.yaw=finiteFloat(i->at("yaw"));
      if (sample.position.norm()>6.f || sample.velocity.norm()>12.f || sample.seconds<=0.f || sample.seconds>4.f ||
          std::abs(sample.yaw)>3.142f) return;
      sample.estimated=now-estimateAge;
      sample.last_seen=now-seenAge;
      sample.valid_until=now+remaining;
      intercept_=sample;
    } catch (const std::exception&) {
      // Fall back to ordinary MOVE for an unrecognized optional hint.
    }
  }

  void handle(const Request& request, double now) {
    try {
      if (now - request.received > config_.command_timeout) {
        return;
      }
      if (request.api == kEnterCustomApi) { enterCustom(request, now); return; }
      if (request.api == kCompensationCalibrationBeginApi) {
        beginCompensationCalibration(request, now);
        return;
      }
      if (request.api == kCompensationCalibrationEndApi) {
        if (calibration_ && request.session == calibration_->session && request.lease == owner_lease_) {
          releaseCalibration("completed");
          controlResponse(request.uuid, "done", "neck target restored");
        } else controlResponse(request.uuid, "rejected", "no matching calibration lease");
        return;
      }
      if (calibration_) {
        if (request.api != 2004 || request.session != calibration_->session || request.lease != owner_lease_) return;
        const float pitch = finiteFloat(request.body.at("pitch"));
        const float yaw = finiteFloat(request.body.at("yaw"));
        if (pitch < config_.lower[1] || pitch > config_.upper[1] ||
            yaw < config_.lower[0] || yaw > config_.upper[0] ||
            pitch < 0.f || pitch > .55f || std::abs(yaw) > .5f) {
          releaseCalibration("neck target outside calibration limits");
          return;
        }
        head_pitch_ = pitch;
        head_yaw_ = yaw;
        calibration_->expires = request.received + config_.heartbeat_timeout;
        return;
      }
      // Starting a brain, replaying an arm request or sending heartbeats cannot steal manual control.
      if (request.session != owner_session_ || request.lease != owner_lease_ || !sessionAlive(request.session, now)) return;
      const auto& body = request.body;
      switch (request.api) {
        case kGetUpApi:
          requestRecovery(request, now);
          break;
        case 2000: {
          const int mode = body.at("mode").get<int>();
          if (mode == 0) fault("damping_requested");
          else if (mode != 3) throw std::invalid_argument("BHuman only accepts kCustom or kDamping");
          // change_custom.sh is the sole takeover entry; strategy mode requests cannot arm.
          break;
        }
        case 2001:
          if (owner_ == "strategy" && !walkResumeStandOnly(now) && !externalBusy() && !recovery_.running() && reentryMovementAllowed(now) && sensor_fresh_ && active_ && !stopping_) {
            if (request.received <= resume_input_after_) return;
            const int arms = body.value("arm_clearance_mask", 0), keeper = body.value("keeper_mask", 0);
            if (arms < 0 || arms > 3 || keeper < 0 || keeper > 3 || (arms && keeper))
              throw std::invalid_argument("invalid arm request");
            const bool disable_standing = body.value("disable_standing", false);
            velocity_ = Eigen::Vector3f(finiteFloat(body.at("vx")), finiteFloat(body.at("vy")), finiteFloat(body.at("vyaw")));
            disable_standing_ = disable_standing;
            arm_clearance_mask_ = arms;
            keeper_mask_ = keeper;
            velocity_time_ = request.received;
            intercept_.reset();
            if (!visual_ && !arm_clearance_mask_ && !keeper_mask_) acceptIntercept(body, request, now);
          }
          break;
        case 2004:
          if (walkResumeStandOnly(now) || (remote_head_.overrides(now) && remoteHeadAllowed(now))) break;
          if (recovery_.needed() || (externalBusy() &&
              (external_phase_ != ExternalPhase::localizing || !externalAuthorized(now)))) break;
          head_pitch_ = finiteFloat(body.at("pitch"));
          head_yaw_ = finiteFloat(body.at("yaw"));
          break;
        case 2038: {
          if (owner_ != "strategy") return;
          const bool start = body.at("start").get<bool>();
          if (start && request.received <= resume_input_after_) return;
          // A retransmitted cancellation must not erase a newer walking command
          // or cancel a subsequent visual session in the same ownership lease.
          if (start ? request.uuid == last_visual_start_id_ : request.uuid == last_visual_exit_id_) return;
          visual_command_id_ = request.uuid;
          if (start && (walkResumeStandOnly(now) || recovery_.needed() || externalBusy() || !reentryMovementAllowed(now) || !sensor_fresh_ || !active_ || stopping_ || core_.output().preparing || !core_.ballFresh(now)))
            throw std::invalid_argument("visual kick requires ready motion and a fresh ball");
          intercept_.reset();
          core_.endKick();
          disable_standing_ = false;
          visual_ = start;
          walk_to_ball_ = start && body.value("walk_to_ball", false);
          visual_ball_lost_at_ = -1.;
          // Normal VisualKick exit hands velocity control back to the strategy.
          // Do not require a stand transition or cancel a stop already requested
          // by stopMotion() (e.g. stale ball or an ownership change).
          velocity_.setZero(); velocity_time_ = 0.;
          if (error_ == visual_command_error_) error_.clear();
          visual_command_error_.clear();
          if (start) last_visual_start_id_ = request.uuid;
          else last_visual_exit_id_ = request.uuid;
          logMotionEvent(start ? "visual_started" : "visual_exited", stop_reason_);
          break;
        }
        default: throw std::invalid_argument("unsupported BHuman API " + std::to_string(request.api));
      }
    } catch (const std::exception& e) {
      error_ = e.what();
      if (request.api == 2038) {
        visual_command_error_ = e.what();
        // Rejecting a new session does not stop ordinary walking or restart an
        // existing stop. An invalid command during a live session still cancels it.
        if (visual_) stopMotion("invalid_visual_request");
        logMotionEvent("visual_rejected", visual_command_error_);
      }
    }
  }

  void logSensorGaps() {
    while (true) {
      const bool running = gap_log_running_.load();
      std::deque<bm::SensorGapEvent> events, loop_events;
      std::deque<Json> motion_events;
      uint64_t dropped, loop_dropped;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        events = sensor_gaps_.drain();
        dropped = sensor_gaps_.dropped();
        loop_events = loop_gaps_.drain();
        loop_dropped = loop_gaps_.dropped();
        motion_events.swap(motion_events_);
      }
      std::deque<HeartbeatTrace> traces;
      { std::lock_guard<std::mutex> lock(heartbeat_trace_mutex_); traces.swap(heartbeat_traces_); }
      for (const auto& t : traces)
        std::cerr << "Heartbeat rx: " << Json{{"runtime_id", runtime_id_}, {"session", t.session}, {"seq", t.seq},
            {"sent_ns", t.sent}, {"callback_ns", t.callback}, {"processed_ns", t.processed}, {"result", t.result}}.dump() << '\n';
      for (const auto& event : motion_events)
        std::cerr << "Motion transition: " << event.dump() << '\n';
      for (const auto& event : events) {
        Json entry = {{"event", event.event}, {"runtime_id", runtime_id_}, {"count", event.episode},
            {"time", localTimestamp(event.recorded_ns)}, {"time_ns", event.recorded_ns},
            {"last_valid_time", localTimestamp(event.last_valid_ns)}, {"last_valid_ns", event.last_valid_ns},
            {"threshold_crossed_time", localTimestamp(event.threshold_crossed_ns)},
            {"gap_ms", event.gap_ms}, {"over_threshold_ms", event.over_threshold_ms},
            {"threshold_ms", config_.sensor_timeout * 1000.},
            {"controlling_at_start", event.controlling_at_start},
            {"sensor_timeout_damping", config_.sensor_timeout_damping}, {"log_dropped", dropped}};
        gap_log_ << entry.dump() << '\n';
      }
      for (const auto& event : loop_events) {
        // Main-loop gaps are detected after the loop resumes: report one final
        // record per interval, not separate start/finish records at the same tick.
        if (std::strcmp(event.event, "recovered") != 0) continue;
        Json entry = {{"event", "control_loop_gap"}, {"runtime_id", runtime_id_}, {"count", event.episode},
            {"time", localTimestamp(event.recorded_ns)}, {"time_ns", event.recorded_ns},
            {"last_update_time", localTimestamp(event.last_valid_ns)}, {"last_update_ns", event.last_valid_ns},
            {"threshold_crossed_time", localTimestamp(event.threshold_crossed_ns)},
            {"gap_ms", event.gap_ms}, {"over_threshold_ms", event.over_threshold_ms},
            {"threshold_ms", kControlDeadlineSeconds * 1000.}, {"controlling", event.controlling_at_start},
            {"control_deadline_damping", config_.control_deadline_damping}, {"log_dropped", loop_dropped}};
        loop_log_ << entry.dump() << '\n';
      }
      if (!loop_events.empty()) loop_log_.flush();
      if (!loop_log_ && !loop_log_failed_.exchange(true))
        std::cerr << "Control loop gap log write failed: " << loop_log_path_ << std::endl;
      if (!events.empty()) gap_log_.flush();
      if (!gap_log_ && !gap_log_failed_.exchange(true))
        std::cerr << "Sensor gap log write failed: " << gap_log_path_ << std::endl;
      if (!running) return;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }

  void pollFactoryStatus(bool update_mode) {
    booster::robot::b1::GetStatusResponse response;
    if (client_.GetStatus(response) != 0) return;
    const int mode = static_cast<int>(response.current_mode_);
    const double received = nowSeconds();
    if (update_mode) {
      mode_.store(mode);
      mode_time_.store(received);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    factory_feedback_ = {mode, static_cast<int>(response.current_body_control_),
                         received, !response.current_actions_.empty()};
  }

  void rollbackCustom(std::atomic<ModeJob>& job, std::atomic<double>& returned_at) {
    auto queued = ModeJob::queued;
    if (!job.compare_exchange_strong(queued, ModeJob::sending)) return;
    try {
      booster::robot::b1::GetStatusResponse status;
      if (client_.GetStatus(status) == 0 && status.current_mode_ == booster::robot::RobotMode::kCustom &&
          status.current_body_control_ == booster::robot::BodyControl::kCustom) {
        const int result = client_.ChangeMode(booster::robot::RobotMode::kDamping);
        if (result != 0) setInputError("Custom rollback returned: " + std::to_string(result));
      }
    } catch (const std::exception& e) { setInputError(e.what()); }
    returned_at.store(nowSeconds());
    job.store(ModeJob::done);
  }

  void monitorMode() {
    while (running_.load()) {
      remote_publications_.store(remote_sub_.GetMatchedPublicationsCount());
      const int desired = mode_request_.exchange(-1);
      try {
        if (desired >= 0) {
          const int result = client_.ChangeMode(static_cast<booster::robot::RobotMode>(desired));
          if (result != 0) setInputError("ChangeMode failed: " + std::to_string(result));
        }
        auto queued = ModeJob::queued;
        if (arm_rpc_.compare_exchange_strong(queued, ModeJob::sending)) {
          try {
            // Recheck the actual source controller immediately before switching.
            // An ACK or a stale mode sample must not authorize takeover during
            // a factory action or after an operator changes the source mode.
            booster::robot::b1::GetStatusResponse status;
            const int source_mode = arm_source_mode_.load();
            if (nowSeconds() < arm_rpc_expiry_.load() && client_.GetStatus(status) == 0 &&
                static_cast<int>(status.current_mode_) == source_mode && status.current_actions_.empty() &&
                bm::handoffSourceController(source_mode, static_cast<int>(status.current_body_control_)) &&
                nowSeconds() < arm_rpc_expiry_.load()) {
              arm_rpc_sent_.store(true);
              const int result = client_.ChangeMode(booster::robot::RobotMode::kCustom);
              arm_rpc_result_.store(result);
              if (result != 0) setInputError("Initial Custom ChangeMode returned: " + std::to_string(result));
            }
          } catch (const std::exception& e) { setInputError(e.what()); }
          arm_rpc_returned_at_.store(nowSeconds());
          arm_rpc_.store(ModeJob::done);
        }
        queued = ModeJob::queued;
        if (external_rpc_.compare_exchange_strong(queued, ModeJob::sending)) {
          std::string run;
          { std::lock_guard<std::mutex> lock(mutex_); run = external_rpc_run_; }
          try {
            // Verify the source body controller just before taking control;
            // Walk can report mode=2 while its factory get-up is still running.
            booster::robot::b1::GetStatusResponse status;
            const int from = external_rpc_from_.load();
            if (nowSeconds() < external_rpc_expiry_.load() && client_.GetStatus(status) == 0 &&
                static_cast<int>(status.current_mode_) == from && status.current_actions_.empty() &&
                (from == 0 ? status.current_body_control_ == booster::robot::BodyControl::kDamping :
                 from == 1 ? static_cast<int>(status.current_body_control_) == 2 :
                    (status.current_body_control_ == booster::robot::BodyControl::kHumanlikeGait ||
                     status.current_body_control_ == booster::robot::BodyControl::kWBCGait)) &&
                externalRunMatches(run) && nowSeconds() < external_rpc_expiry_.load()) {
              external_rpc_sent_.store(true);
              const int result = client_.ChangeMode(from == 1 ? booster::robot::RobotMode::kDamping : booster::robot::RobotMode::kCustom);
              if (result != 0) setInputError("External ChangeMode returned: " + std::to_string(result));
            }
          } catch (const std::exception& e) { setInputError(e.what()); }
          external_rpc_returned_at_.store(nowSeconds());
          external_rpc_.store(ModeJob::done);
        }
        rollbackCustom(arm_rollback_, arm_rollback_returned_at_);
        rollbackCustom(external_rollback_, external_rollback_returned_at_);
        if (arm_status_watch_.load() || external_status_watch_.load()) {
          // A GetStatus reply already contains mode and body. Do not put it
          // behind a separate (potentially blocking) GetMode during takeover.
          pollFactoryStatus(true);
        } else {
          booster::robot::b1::GetModeResponse response;
          if (client_.GetMode(response) == 0) {
            mode_.store(static_cast<int>(response.mode_));
            mode_time_.store(nowSeconds());
            if (factory_watch_.load()) pollFactoryStatus(false);
          } else {
            // GetStatus carries the same measured mode and the body controller.
            // A lost GetMode reply alone must not discard a healthy Custom
            // session; refresh only after a successful factory response. If
            // both RPCs fail the existing mode watchdog still requests damping.
            pollFactoryStatus(true);
          }
        }
      } catch (const std::exception& e) { setInputError(e.what()); }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }

  void fault(const std::string& reason, bool request_damping = true) {
    // An operator may select a factory mode during a get-up. Cancel
    // that motion, but keep the registered strategy for a subsequent Walk edge.
    const int mode = mode_.load();
    std::optional<WalkResumeRetry> heartbeat_retry;
    if (reason == "walk_resume_strategy_lost" && pythonRecoveryClient() &&
        !walk_resume_pending_session_.empty() && !sessionAlive(walk_resume_pending_session_, nowSeconds())) {
      const auto session = walk_resume_pending_session_;
      const bool competing = std::any_of(sessions_.begin(), sessions_.end(), [&](const auto& entry) {
        return entry.first != session && nowSeconds()-entry.second <= config_.heartbeat_timeout;
      });
      if (!competing) heartbeat_retry = WalkResumeRetry{session, walk_resume_owner_, nowSeconds(), 0.};
    }
    const bool factory_interrupted_recovery = reason == "recovery_external_mode" &&
        (mode == 0 || mode == 1 || mode == 2 || mode == 4) && !externalBusy() && owner_ == "strategy" &&
        owner_session_ == walk_resume_.session() && !walk_resume_.session().empty() &&
        nowSeconds()-mode_time_.load() <= config_.mode_timeout;
    if ((reason != "custom_mode_lost" && !factory_interrupted_recovery) || !walk_resume_pending_session_.empty())
      clearWalkResume(reason);
    const bool reentry_failed = reentry_.engaged();
    const auto external_job = external_rpc_.load();
    if (external_phase_ == ExternalPhase::switching && external_from_ == 2 &&
        (external_job == ModeJob::sending || (external_job == ModeJob::done && external_rpc_sent_.load())))
      walk_watch_blocked_ = true; // do not hammer a rejected switch in the same Walk entry
    if (waiting_mode_) {
      arm_rpc_expiry_.store(0.);
      auto queued = ModeJob::queued;
      arm_rpc_.compare_exchange_strong(queued, ModeJob::idle);
      arm_draining_ = true;
      arm_fault_at_ = nowSeconds();
      arm_status_watch_.store(true);
    }
    external_walk_only_ = false;
    get_up_feedback_paused_at_ = 0.;
    if (externalBusy() && external_phase_ != ExternalPhase::draining) drainExternal(nowSeconds());
    if (externalBusy()) request_damping = false; // only drain a verified Custom handoff
    std::cerr << "[" << localTimestamp(wallNanoseconds()) << "] Motion fault: " << reason << "; loop_ms=" << loop_interval_ms_
              << "; sensor_age_ms=" << (nowSeconds() - sensors_.time) * 1000.
              << "; mode_age_ms=" << (mode_time_.load() > 0. ? std::max(0., nowSeconds() - mode_time_.load()) * 1000. : -1.)
              << "; mode_timeout_ms=" << config_.mode_timeout * 1000.
              << "; max_active_loop_ms=" << max_active_loop_ms_ << "; inference_ms=" << inference_ms_ << std::endl;
    fault_ = reason;
    if (factory_interrupted_recovery) recovery_.completed(); // discard the old request, without reporting success
    else if (recovery_.needed()) recovery_.fail(reason);
    if (!custom_pending_.empty()) {
      controlResponse(custom_pending_, "failed", reason);
      custom_pending_.clear();
    }
    selectOwner("manual", "", reason, reason == "custom_mode_lost" && !reentry_failed, factory_interrupted_recovery);
    if (heartbeat_retry) {
      walk_resume_retry_ = std::move(heartbeat_retry);
      logMotionEvent("factory_walk_resume_heartbeat_lost", "handoff cancelled; waiting for fresh factory baseline");
    }
    if (reentry_failed) reentry_.fail(reason);
    active_ = waiting_mode_ = visual_ = stopping_ = false;
    stop_reason_.clear();
    velocity_.setZero(); velocity_time_ = 0.;
    core_.stop();
    if (arm_draining_) {
      // The worker still owns any accepted late transition. It only requests
      // rollback after seeing the actual Custom body controller.
      mode_request_.store(-1);
    } else if (!request_damping) {
      // Respect an operator's switch to another controller; never switch it back.
      owns_control_ = false;
      if (!externalBusy()) deployment_gate_.release();
      mode_request_.store(-1);
    } else if (owns_control_) mode_request_.store(0);
  }

  bool writePoseHold(const bm::Joints& pose) {
    for (std::size_t j = 0; j < bm::kJoints; ++j) {
      auto& motor = low_cmd_.motor_cmd()[j];
      motor.q(pose[j]); motor.dq(0.f); motor.tau(0.f);
      motor.kp(config_.kp[j]); motor.kd(config_.kd[j]); motor.weight(1.f);
    }
    return command_pub_.Write(&low_cmd_);
  }

  bool writeDamping() {
    for (std::size_t j = 0; j < bm::kJoints; ++j) {
      auto& motor = low_cmd_.motor_cmd()[j];
      motor.q(sensors_.q[j]); motor.dq(0.f); motor.tau(0.f);
      motor.kp(0.f); motor.kd(config_.damping[j]); motor.weight(1.f);
    }
    return command_pub_.Write(&low_cmd_);
  }

  bool writeGetUpCommand() {
    const auto output = get_up_motion_.command(sensors_);
    for (std::size_t j = 0; j < bm::kJoints; ++j) {
      auto& motor = low_cmd_.motor_cmd()[j];
      motor.q(output.q[j]); motor.dq(0.f); motor.tau(output.tau[j]);
      motor.kp(output.kp[j]); motor.kd(output.kd[j]); motor.weight(1.f);
    }
    if (command_pub_.Write(&low_cmd_)) return true;
    fault("recovery_joint_command_write_failed", mode_.load() == 3);
    return false;
  }

  void writeCommand() {
    const auto& output = core_.output();
    for (std::size_t j = 0; j < bm::kJoints; ++j) {
      auto& motor = low_cmd_.motor_cmd()[j];
      const float stiffness = !output.walking && (j == 14 || j == 20)
          ? .6f + .2f * (std::sin(static_cast<float>(nowSeconds()) * 2.f * bm::kPi) + 1.f) * .5f : 1.f;
      motor.q(output.q[j] + config_.calibration[j]); motor.dq(0.f);
      motor.kp(config_.kp[j] * stiffness); motor.kd(config_.kd[j] * stiffness);
      motor.tau(j == 1 ? std::clamp((output.q[j] + config_.calibration[j] - 43.f * bm::kPi / 180.f) * 5.f, 0.f, 7.f) : 0.f);
      motor.weight(1.f);
    }
    if (!command_pub_.Write(&low_cmd_)) fault("joint_command_write_failed");
  }

  void publishOdometry() {
    const auto& pose = core_.odometry();
    booster_interface::msg::Odometer message;
    message.x(pose.x()); message.y(pose.y()); message.theta(pose.z());
    const bool odometry_valid = active_ && !recovery_.needed() &&
        (!externalBusy() || external_phase_ == ExternalPhase::localizing);
    if (odometry_valid) odom_pub_.Write(&message);
    // Same sensor snapshot that produced this odometry, not publication time.
    // LowState itself has no source header; this removes the extra brain/DDS
    // callback latency, not the hardware-to-runner latency.
    booster_msgs::msg::RpcRespMsg stamped;
    stamped.header("{}");
    const auto& geometry = core_.kinematics();
    const auto& head = geometry.head_to_ground;
    const Eigen::Quaternionf head_rotation(head.rotation());
    const auto& translation = head.translation();
    const bool odom_usable = !externalBusy() || external_phase_ == ExternalPhase::localizing;
    const int mode = mode_.load();
    const bool valid_pose = odom_usable && !recovery_.needed() && head.matrix().allFinite() && translation.z() > .1f &&
        nowSeconds()-mode_time_.load() <= config_.mode_timeout &&
        std::max(std::abs(sensors_.rpy.x()), std::abs(sensors_.rpy.y())) < config_.fall_angle &&
        (mode == 2 || (mode == 3 && active_));
    // Measured ground-frame foot centres (metres), with the same timestamp as
    // odometry. Do not infer ball contacts from factory, handoff or recovery poses.
    const auto& left = geometry.left_foot_center;
    const auto& right = geometry.right_foot_center;
    const bool feet_valid = valid_pose && odometry_valid && mode == 3 && !externalBusy() &&
        !core_.output().preparing && !stopping_ && left.allFinite() && right.allFinite();
    stamped.body(Json{{"protocol", 1}, {"runtime_id", runtime_id_}, {"stamp_ns", sensors_.stamp_ns},
        {"odometry_valid", odometry_valid}, {"pose", {pose.x(), pose.y(), pose.z()}},
        {"head_angles", {sensors_.q[0], sensors_.q[1]}},
        {"feet_valid", feet_valid}, {"feet", {left.x(), left.y(), right.x(), right.y()}},
        {"kinematics_version", 1}, {"head_pose_valid", valid_pose},
        {"head_to_ground", {translation.x(), translation.y(), translation.z(),
                            head_rotation.x(), head_rotation.y(), head_rotation.z(), head_rotation.w()}}}.dump());
    odom_stamped_pub_.Write(&stamped);
  }

  void publishStatus() {
    const auto& output = core_.output();
    Json kick_input_ball = nullptr;
    const auto& input = core_.observation();
    if (output.visual_active && output.policy != bm::PolicyKind::walk && input.size() == bm::kKickInput)
      kick_input_ball = {{"position", {input[6]*10.f, input[7]*10.f}},
          {"velocity", {input[51]*10.f, input[52]*10.f}}, {"direction", input[8]*bm::kPi}};
    const char* state = !fault_.empty() ? "fault" : recovery_.running() ? "recovering" : waiting_mode_ ? "arming" : !active_ ? "disabled" : sensor_hold_ ? "sensor_hold" :
        (output.preparing || !custom_pending_.empty()) ? "preparing" : stopping_ ? "stopping" : visual_ ?
        (output.policy == bm::PolicyKind::walk ? "approach" : bm::policyName(output.policy)) :
        output.walking ? "walk" : "stand";
    Json body = {{"protocol", 2}, {"backend", "bhuman"}, {"state", state},
        {"runtime_id", runtime_id_}, {"custom_takeover_api", kEnterCustomApi},
        {"custom_takeover_source_modes", {1, 2, 4}},
        {"external_recovery_phase", externalPhaseName()},
        {"external_recovery_authorized", externalAuthorized(nowSeconds())},
        {"external_recovery_waiting_authorization", external_waiting_for_permission_},
        {"external_recovery_walk_only", external_walk_only_},
        {"factory_walk_watch", !walk_watch_session_.empty() && strategy_run_.matches(walk_watch_run_)},
        {"get_up_feedback_paused", get_up_feedback_paused_at_ != 0.},
        {"external_recovery_game_age_ms", externalGameAgeMs(nowSeconds())},
        {"recovery_enabled", config_.recovery.enabled}, {"recovery_phase", recovery_.name()},
        {"recovery_running", recovery_.running()}, {"recovery_needed", recovery_.needed()},
        {"recovery_attempts", recovery_.attempts()}, {"recovery_max_attempts", recovery_.maximum()},
        {"get_up_motion", getUpStage()},
        {"recovery_completed_stamp_ns", recovery_completed_stamp_ns_}, {"recovery_yaw_delta", recovery_yaw_delta_},
        {"recovery_error", recovery_.error()}, {"recovery_allowed", recovery_allowed_},
        {"recovery_paused", recovery_paused_}, {"recovery_heartbeat_grace_ms", config_.recovery.heartbeat_grace*1000.},
        {"heartbeat_seq", heartbeat_sequence_},
        {"heartbeat_age_ms", recovery_auth_.last() > 0. ? (nowSeconds()-recovery_auth_.last())*1000. : -1.},
        {"heartbeat_receive_interval_ms", heartbeat_receive_interval_ms_},
        {"heartbeat_send_interval_ms", heartbeat_send_interval_ms_},
        {"heartbeat_transport_ms", heartbeat_transport_ms_}, {"heartbeat_queue_ms", heartbeat_queue_ms_},
        {"heartbeat_rejected", heartbeat_rejected_.load()}, {"heartbeat_topic", "/bhuman_motion/heartbeat"},
        {"heartbeat_wrong_topic", heartbeat_wrong_topic_.load()}, {"heartbeat_trace_dropped", heartbeat_trace_dropped_.load()},
        {"heartbeat_sequence_gaps", heartbeat_sequence_gaps_}, {"command_queue_full", command_queue_full_.load()},
        {"recovery_factory_body", last_factory_body_},
        {"recovery_factory_age_ms", last_factory_time_ > 0. ? (nowSeconds()-last_factory_time_)*1000. : -1.},
        {"penalty_reentry_enabled", config_.reentry.enabled},
        {"penalty_reentry_phase", reentry_.name()}, {"penalty_reentry_ready", reentry_.ready()},
        {"penalty_reentry_reason", reentry_.reason()}, {"penalty_reentry_session", reentry_.session()},
        {"penalty_reentry_localization_required", reentry_.phase() == bm::PenaltyReentry::Phase::localizing},
        {"penalty_reentry_waiting_release", reentry_.phase() == bm::PenaltyReentry::Phase::waiting_release},
        {"penalty_reentry_movement_allowed", reentryMovementAllowed(nowSeconds())},
        {"factory_body", last_factory_body_},
        {"factory_age_ms", last_factory_time_ > 0. ? (nowSeconds()-last_factory_time_)*1000. : -1.},
        {"takeover_ready", takeoverBlocker(nowSeconds()).empty()},
        {"takeover_blocker", takeoverBlocker(nowSeconds())},
        {"owner", owner_}, {"owner_session", owner_session_}, {"lease", owner_lease_},
        {"remote_connected", remote_connected_}, {"remote_centered", remote_centered_},
        {"remote_head_held", remote_head_.held()}, {"remote_head_enabled", remoteHeadAllowed(nowSeconds())},
        {"command_velocity", {velocity_.x(), velocity_.y(), velocity_.z()}},
        {"internal_velocity", {core_.internalVelocity().x(), core_.internalVelocity().y(), core_.internalVelocity().z()}},
        {"arm_clearance_v1", true}, {"requested_arm_mask", output.arm_requested},
        {"active_arm_mask", output.arm_clearance_active}, {"keeper_arm_mask", output.keeper_active},
        {"arm_contact", output.contact}, {"arm_error_rad", output.arm_error},
        {"arm_contact_response", config_.arm_contact_response}, {"arm_progress", output.arm_progress},
        {"avoidance_braking", output.braking}, {"max_motor_temperature", sensors_.max_temperature},
        {"hottest_joint", sensors_.hottest_joint},
        {"ball_protocol", 2}, {"ball_friction", config_.ball_friction},
        {"kick_input_ball", kick_input_ball},
        {"approach_prediction", config_.approach_prediction},
        {"approach_valid", output.approach_valid},
        {"approach_horizon_s", output.approach_valid ? output.approach.horizon : 0.f},
        {"approach_velocity_used", output.approach_valid ? output.approach.velocity_used : 0.f},
        {"approach_ball", {output.approach.ball.x(), output.approach.ball.y()}},
        {"approach_target", {output.approach.target.x(), output.approach.target.y()}},
        {"kinematics_version", 1}, {"motion_snapshot_hz", 100},
        {"ball_transport_age_ms", core_.ballSample().valid ? (nowSeconds()-core_.ballSample().received)*1000. : -1.},
        {"ball_estimate_age_ms", core_.ballSample().valid ? (nowSeconds()-core_.ballSample().estimated)*1000. : -1.},
        {"ball_seen_age_ms", core_.ballSample().valid ? (nowSeconds()-core_.ballSample().last_seen)*1000. : -1.},
        {"ball_valid_remaining_ms", core_.ballSample().valid ? (core_.ballSample().valid_until-nowSeconds())*1000. : -1.},
        {"stopping", stopping_}, {"stop_reason", stop_reason_},
        {"stop_elapsed_ms", stopping_ ? (nowSeconds() - stop_time_) * 1000. : 0.},
        {"visual_command_error", visual_command_error_}, {"motion_events_dropped", motion_events_dropped_},
        {"owns_control", owns_control_},
        {"sensor_fresh", sensor_fresh_}, {"sensor_age_ms", sensors_.time > 0. ? std::max(0., nowSeconds() - sensors_.time) * 1000. : -1.},
        {"sensor_timeout_damping", config_.sensor_timeout_damping}, {"sensor_hold", active_ && sensor_hold_},
        {"sensor_gap_count", sensor_gap_count_}, {"sensor_gap_open", sensor_gap_open_},
        {"sensor_last_gap_ms", sensor_last_gap_ms_}, {"sensor_max_gap_ms", sensor_max_gap_ms_},
        {"sensor_gap_log", gap_log_path_}, {"sensor_gap_log_dropped", sensor_gap_log_dropped_},
        {"sensor_gap_log_failed", gap_log_failed_.load()},
        {"mode_fresh", nowSeconds() - mode_time_.load() <= config_.mode_timeout},
        {"mode_age_ms", mode_time_.load() > 0. ? std::max(0., nowSeconds() - mode_time_.load()) * 1000. : -1.},
        {"mode_timeout_ms", config_.mode_timeout * 1000.},
        {"remote_publishers", remote_publications_.load()},
        {"realtime_control", realtime_control_}, {"loop_interval_ms", loop_interval_ms_},
        {"control_deadline_damping", config_.control_deadline_damping},
        {"control_loop_timeout_ms", kControlDeadlineSeconds * 1000.},
        {"control_loop_gap_count", loop_gap_count_}, {"control_loop_last_gap_ms", loop_last_gap_ms_},
        {"control_loop_max_gap_ms", loop_max_gap_ms_}, {"control_loop_log", loop_log_path_},
        {"control_loop_log_dropped", loop_gap_log_dropped_}, {"control_loop_log_failed", loop_log_failed_.load()},
        {"max_active_loop_ms", max_active_loop_ms_}, {"inference_ms", inference_ms_},
        {"localization_generation", localization_generation_},
        {"factory_walk_resume_enabled", !walk_resume_.session().empty()},
        {"factory_walk_resume_waiting_for_baseline", walk_resume_retry_.has_value()},
        {"factory_walk_resume_pending", !walk_resume_pending_session_.empty()},
        {"factory_walk_resume_owner", walk_resume_owner_},
        {"stand_only", walkResumeStandOnly(nowSeconds())},
        {"ready", customReady()}, {"kick_speed_v2", true}, {"visual_active", active_ && visual_ && (walk_to_ball_ || output.visual_active)},
        {"compensation_calibration_api", 1},
        {"calibration_session", calibration_ ? calibration_->session : ""},
        {"calibration_still", calibrationStance() && recoveryStill()},
        {"head_offsets", {config_.calibration[0], config_.calibration[1]}},
        {"head_pitch_target", head_pitch_}, {"head_yaw_target", head_yaw_},
        {"visual_command_id", visual_command_id_}, {"policy", bm::policyName(output.policy)},
        {"kick_decision", bm::kickDecisionName(output.kick_decision)},
        {"kick_ball_range_m", output.kick_ball_range}, {"kick_detour", output.kick_detour},
        {"speed_limits", {config_.vx_max, config_.vy_max, config_.yaw_max}},
        {"kick_target_mps", core_.ballSample().power},
        {"fault", fault_}, {"error", error_}, {"robot_mode", mode_.load()}, {"stamp_ns", wallNanoseconds()}};
    const bool executing = active_ && visual_ && owner_ == "strategy" && output.kick_started > 0.;
    body["pass_token"] = body["executed_token"] = executing ? output.kick_pass_token : 0;
    body["kick_request_stamp_ns"] = body["executed_request_ns"] = executing ? output.kick_request_stamp_ns : 0;
    body["executed_plan_ns"] = executing ? output.kick_plan_stamp_ns : 0;
    body["executed_speed_mps"] = executing ? output.kick_target_speed : 0.f;
    body["executed_direction_rad"] = executing ? output.kick_direction : 0.f;
    body["executed_strong"] = executing && output.kick_strong;
    body["duel_path_v1"] = true;
    body["duel_contact_v1"] = true;
    const auto& step = output.kick_step;
    if (executing && step.time > 0. && sensor_fresh_ && !sensor_hold_) {
      body["kick_step"] = {
          {"stamp_ns", wallNanoseconds() - static_cast<int64_t>((nowSeconds()-step.time)*1e9)},
          {"phase", step.phase}, {"hz", step.frequency}, {"support", step.support},
          {"feet", {step.left.x(), step.left.y(), step.right.x(), step.right.y()}}};
    }
    body["kick_started_ns"] = body["executed_start_ns"] = executing ?
        wallNanoseconds() - static_cast<int64_t>((nowSeconds()-output.kick_started)*1e9) : 0;
    body["recovery_request_id"] = recovery_request_id_;
    body["ball_seen_timeout"] = config_.ball_seen_timeout;
    body["intercept_step_v1"] = true;
    body["upright_tangent_v1"] = true;
    body["kick_velocity_v1"] = true;
    // Physical posture remains observable after factory Damping takes ownership.
    // A mode transition alone is neither a fall nor permission to drive joints.
    if (body.at("robot_mode").get<int>() == 0) {
      const char* posture = "unknown";
      if (body.at("mode_fresh").get<bool>() && sensor_fresh_ && recoveryStill()) {
        if (pastFallAngle()) posture = "fallen";
        else if (recoveryStanding()) posture = "standing";
      }
      body["damping_posture"] = posture;
    }
    booster_msgs::msg::RpcRespMsg message;
    message.uuid(visual_command_id_);
    message.header("{}");
    message.body(body.dump());
    status_pub_.Write(&message);
  }

  DeploymentGate deployment_gate_;
  std::string recovery_request_id_;
  bm::WalkResume walk_resume_;
  struct WalkResumeRetry {
    std::string session, owner;
    double suspended_at, first_heartbeat;
  };
  std::optional<WalkResumeRetry> walk_resume_retry_;
  std::string walk_resume_pending_session_;
  double walk_resume_allowed_until_ = 0., walk_resume_stable_since_ = 0.;
  double walk_resume_movement_until_ = 0.;
  double python_recovery_allowed_until_ = 0., python_recovery_game_until_ = 0.;
  int python_recovery_attempts_ = 0;
  std::string walk_resume_owner_ = "manual", walk_resume_hold_session_;
  std::set<std::string> walk_resume_seen_sessions_;
  uint64_t localization_generation_ = 0;
  bm::StrategyRun strategy_run_;
  ExternalPhase external_phase_ = ExternalPhase::idle;
  std::string owner_run_, external_run_, external_lease_, external_rpc_run_;
  double external_heartbeat_at_ = 0., external_allowed_until_ = 0., external_game_until_ = 0.;
  double external_walk_context_until_ = 0.; // same-lease brain context; never grants movement
  double external_started_at_ = 0., external_phase_at_ = 0., external_stable_at_ = 0., external_rollback_at_ = 0.;
  double external_drain_not_before_ = 0.;
  int external_from_ = -1, external_attempts_ = 0, external_rollback_tries_ = 0;
  bool external_localized_ = false, external_waiting_for_permission_ = false;
  bool external_walk_only_ = false, external_custom_feedback_ready_ = false;
  bm::Joints external_hold_pose_{};
  std::string walk_watch_session_, walk_watch_run_;
  std::string walk_stand_lease_;
  double walk_stand_until_ = 0.;
  bool restricted_walk_context_ = false;
  double walk_watch_allowed_until_ = 0., walk_watch_game_until_ = 0.;
  bool walk_watch_blocked_ = false;
  std::atomic<bool> external_status_watch_{false};
  std::atomic<ModeJob> external_rpc_{ModeJob::idle}, external_rollback_{ModeJob::idle};
  std::atomic<bool> external_rpc_sent_{false};
  std::atomic<int> external_rpc_from_{-1};
  std::atomic<double> external_rpc_expiry_{0.}, external_rpc_returned_at_{0.}, external_rollback_returned_at_{0.};
  bm::Config config_;
  bm::MotionCore core_;
  bm::FallRecovery recovery_;
  bm::GetUpMotion get_up_motion_;
  bm::GetUpResult get_up_result_ = bm::GetUpResult::running;
  double get_up_feedback_paused_at_ = 0., get_up_feedback_sample_at_ = 0., get_up_feedback_pause_total_ = 0.;
  bm::Joints get_up_feedback_q_{};
  Eigen::Matrix3f get_up_feedback_rotation_ = Eigen::Matrix3f::Identity();
  int64_t recovery_completed_stamp_ns_ = 0;
  float pre_fall_yaw_ = 0.f, recovery_yaw_delta_ = 0.f;
  bm::PenaltyReentry reentry_;
  double reentry_game_until_ = 0.;
  std::string reentry_guard_session_;
  double reentry_movement_until_ = 0.;
  uint64_t reentry_guard_sequence_ = 0;
  bm::RecoveryAuthorization recovery_auth_;
  bool recovery_paused_ = false, heartbeat_gap_open_ = false;
  uint64_t heartbeat_sequence_ = 0;
  std::atomic<uint64_t> heartbeat_rejected_{0};
  double heartbeat_receive_interval_ms_ = 0., heartbeat_send_interval_ms_ = 0., heartbeat_transport_ms_ = 0.;
  double heartbeat_queue_ms_ = 0., heartbeat_log_time_ = 0.;
  struct FactoryFeedback { int mode = -1, body = -1; double time = 0.; bool action_active = false; };
  FactoryFeedback factory_feedback_; // guarded by mutex_
  std::atomic<bool> factory_watch_{true};
  bool recovery_allowed_ = false;
  int last_factory_body_ = -1;
  double last_factory_time_ = 0.;
  bm::SensorGaps sensor_gaps_; // guarded by mutex_; disk writes use a separate thread
  bm::SensorGaps loop_gaps_{kControlDeadlineSeconds}; // same interval tracker; guarded by mutex_
  std::string gap_log_path_, loop_log_path_;
  std::ofstream gap_log_, loop_log_;
  std::atomic<bool> loop_log_failed_{false};
  uint64_t loop_gap_count_ = 0, loop_gap_log_dropped_ = 0;
  double loop_last_gap_ms_ = 0., loop_max_gap_ms_ = 0.;
  std::atomic<bool> gap_log_running_{true}, gap_log_failed_{false};
  std::thread gap_log_thread_;
  bool sensor_fresh_ = false, sensor_hold_ = false, sensor_gap_open_ = false;
  uint64_t sensor_gap_count_ = 0, sensor_gap_log_dropped_ = 0;
  double sensor_last_gap_ms_ = 0., sensor_max_gap_ms_ = 0.;
  booster::robot::b1::B1LocoClient client_;
  ChannelPublisher<booster_interface::msg::LowCmd> command_pub_;
  ChannelPublisher<booster_msgs::msg::RpcRespMsg> status_pub_, control_response_pub_;
  ChannelPublisher<booster_interface::msg::Odometer> odom_pub_;
  ChannelPublisher<booster_msgs::msg::RpcRespMsg> odom_stamped_pub_;
  ChannelSubscriber<booster_interface::msg::LowState> sensor_sub_;
  ChannelSubscriber<booster_msgs::msg::RpcReqMsg> request_sub_, heartbeat_sub_;
  std::mutex heartbeat_mutex_, heartbeat_trace_mutex_;
  std::deque<Request> heartbeats_;
  std::deque<HeartbeatTrace> heartbeat_traces_;
  bool heartbeat_overflow_ = false;
  uint64_t heartbeat_sequence_gaps_ = 0;
  std::atomic<uint64_t> command_queue_full_{0};
  uint64_t heartbeat_game_epoch_ = 0, heartbeat_recovery_epoch_ = 0;
  std::map<std::string, std::pair<uint64_t, double>> heartbeat_history_;
  std::atomic<uint64_t> heartbeat_trace_dropped_{0}, heartbeat_wrong_topic_{0};
  ChannelSubscriber<brain::msg::Kick> kick_sub_;
  ChannelSubscriber<booster_msgs::msg::RpcReqMsg> aux_sub_;
  ChannelSubscriber<booster_interface::msg::RemoteControllerState> remote_sub_;
  booster_interface::msg::LowCmd low_cmd_;
  mutable std::mutex mutex_;
  bm::Sensors latest_sensors_, sensors_;
  std::deque<Request> requests_;
  std::deque<Json> motion_events_;
  uint64_t motion_events_dropped_ = 0;
  std::map<int64_t, bm::BallSample> kicks_;
  std::map<int64_t, AuxRecord> auxiliary_;
  std::optional<PairedBall> paired_ball_;
  std::deque<RemoteEvent> remote_events_;
  bool remote_overflow_ = false, remote_connected_ = false, remote_centered_ = false;
  int remote_buttons_ = 0;
  RemoteHead remote_head_;
  double localized_head_until_ = 0.;
  std::size_t remote_publishers_ = 0;
  Eigen::Vector3f remote_velocity_ = Eigen::Vector3f::Zero();
  std::map<std::string, double> sessions_;
  std::string owner_ = "manual", owner_session_, owner_lease_;
  uint64_t lease_sequence_ = 0;
  const std::string runtime_id_ = std::to_string(wallNanoseconds()) + ":" + std::to_string(::getpid());
  std::string custom_pending_;
  std::map<std::string, Json> control_results_;
  std::deque<std::string> control_result_order_;
  double stationary_since_ = 0., manual_input_after_ = 0., custom_stable_since_ = 0.;
  int stationary_mode_ = -1;
  std::optional<bm::InterceptSample> intercept_;
  double next_intercept_log_ = 0.;
  int64_t last_ball_stamp_ = 0;
  std::string input_error_;
  std::atomic<bool> running_{true};
  std::atomic<std::size_t> remote_publications_{0};
  bool realtime_control_ = false;
  double loop_interval_ms_ = 0., max_active_loop_ms_ = 0., inference_ms_ = 0.;
  std::atomic<int> mode_{-1}, mode_request_{-1};
  std::atomic<double> mode_time_{0.};
  std::atomic<bool> arm_status_watch_{false}, arm_rpc_sent_{false};
  std::atomic<int> arm_source_mode_{-1}, arm_rpc_result_{0};
  std::atomic<ModeJob> arm_rpc_{ModeJob::idle}, arm_rollback_{ModeJob::idle};
  std::atomic<double> arm_rpc_expiry_{0.}, arm_rpc_returned_at_{0.}, arm_rollback_returned_at_{0.};
  bool arm_draining_ = false;
  double arm_fault_at_ = 0., arm_rollback_at_ = 0.;
  int arm_rollback_tries_ = 0;
  bm::Joints arm_hold_pose_{};
  std::thread mode_thread_;
  bool walk_to_ball_ = false;
  double visual_ball_lost_at_ = -1.;
  bool active_ = false, owns_control_ = false, waiting_mode_ = false, visual_ = false, stopping_ = false;
  double arm_time_ = 0., velocity_time_ = 0., resume_input_after_ = -1.;
  Eigen::Vector3f velocity_ = Eigen::Vector3f::Zero();
  unsigned arm_clearance_mask_ = 0, keeper_mask_ = 0;
  bool disable_standing_ = false;
  float head_pitch_ = 0.f, head_yaw_ = 0.f;
  struct Calibration { std::string session; float pitch, yaw; double expires; };
  std::optional<Calibration> calibration_;
  std::string fault_, error_, visual_command_id_, last_visual_start_id_, last_visual_exit_id_, visual_command_error_, stop_reason_;
  double stop_time_ = 0.;
};
} // namespace

int main(int argc, char** argv) {
  try {
    std::string config_path, models_path, interface, gap_log_path, loop_log_path;
    bool actuate = false, check = false;
    std::string strategy_run_dir;
    int domain = -1;
    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      auto value = [&]() -> std::string {
        if (++i >= argc) throw std::invalid_argument("missing value for " + argument);
        return argv[i];
      };
      if (argument == "--config") config_path = value();
      else if (argument == "--models") models_path = value();
      else if (argument == "--interface") interface = value();
      else if (argument == "--loop-gap-log") loop_log_path = value();
      else if (argument == "--sensor-gap-log") gap_log_path = value();
      else if (argument == "--strategy-run-dir") strategy_run_dir = value();
      else if (argument == "--domain") domain = std::stoi(value());
      else if (argument == "--actuate") actuate = true;
      else if (argument == "--check") check = true;
      else throw std::invalid_argument("unknown argument: " + argument);
    }
    if (config_path.empty() || models_path.empty() || (actuate == check))
      throw std::invalid_argument("usage: bhuman_motion_runner --config k1.yaml --models DIR (--check | --actuate) [--domain N] [--interface IFACE] [--sensor-gap-log FILE] [--loop-gap-log FILE] [--strategy-run-dir DIR]");
    auto config = bm::Config::load(config_path);
    if (!interface.empty()) config.interface = interface;
    if (domain >= 0) config.domain = domain;
    config.validate();
    bm::OnnxPolicy policy(models_path);
    // Warm all sessions before any hardware connection or kCustom request.
    for (const auto kind : {bm::PolicyKind::walk, bm::PolicyKind::pass, bm::PolicyKind::shoot}) {
      std::vector<float> input(kind == bm::PolicyKind::walk ? bm::kWalkInput : bm::kKickInput, 0.f);
      if (kind != bm::PolicyKind::walk) {
        input[2] = -1.f;
        input[6] = .05f;
        input[48] = kind == bm::PolicyKind::shoot ? 1.f : 0.f;
        input[56] = bm::kickVelocityInput(kind == bm::PolicyKind::shoot ? 3.4 : 2.0);
      }
      const auto result = policy.infer(kind, input);
      for (float x : result) if (!std::isfinite(x)) throw std::runtime_error("model warmup produced NaN");
    }
    for (bool fast : {true, false}) {
      bm::GetUpInput input{};
      input[fast ? 5 : 2] = -1.f;
      for (float x : policy.inferGetUp(fast, input))
        if (!std::isfinite(x)) throw std::runtime_error("get-up model warmup produced NaN");
    }
    if (check) {
      std::cout << "K1 models/config OK: walk [1,344]->[1,13], pass/shoot [1,59]->[1,13]; get-up fast/timed 72/73 -> 22. No DDS or motors opened.\n";
      std::cout << "Speed limits (m/s,m/s,rad/s): " << config.vx_max << ',' << config.vy_max << ',' << config.yaw_max
                << "; Kick.power is target ball speed in m/s (0.5–3.4)\n";
      return 0;
    }
    InstanceLock instance;
    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);
    if (gap_log_path.empty()) {
      const char* user_home = std::getenv("HOME");
      if (!user_home) throw std::runtime_error("HOME is unset; pass --sensor-gap-log FILE");
      gap_log_path = (std::filesystem::path(user_home) / ".local/share/robocup_demo/motion/sensor_gaps.jsonl").string();
    }
    if (loop_log_path.empty())
      loop_log_path = (std::filesystem::current_path() / "motion_loop_gaps.jsonl").string();
    Runtime runtime(config, policy, gap_log_path, loop_log_path, strategy_run_dir);
    runtime.run();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "bhuman_motion: " << e.what() << '\n';
    return 1;
  }
}
