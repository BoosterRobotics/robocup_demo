// K1 inference adapter derived from B-Human 2026. See LICENSE.bhuman.
#pragma once
#include "bhuman_motion/fall_recovery.hpp"
#include "bhuman_motion/intercept_step.hpp"
#include "bhuman_motion/penalty_reentry.hpp"

#include <Eigen/Geometry>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace bhuman_motion {

constexpr std::size_t kJoints = 22;
constexpr std::size_t kLegJoints = 12;
constexpr std::size_t kWalkInput = 344;
constexpr std::size_t kKickInput = 59;
constexpr float kPi = 3.14159265358979323846f;
// Deployment command ceilings; they are not a measured guarantee of ground speed.
constexpr float kMaxVx = 2.0f, kMaxVy = 1.5f, kMaxYaw = 1.8f;
using Joints = std::array<float, kJoints>;
using Legs = std::array<float, kLegJoints>;

enum class PolicyKind { walk, pass, shoot };
const char* policyName(PolicyKind kind);
enum class KickDecision { no_request, preparing, no_sample, transport_age, estimate_age,
                          observation_age, observation_deadline, distance, detour, blocked,
                          direct_alignment, interception, active, path_clearing };
const char* kickDecisionName(KickDecision decision);
// Expected ball velocity feature, not robot walking speed or a joint multiplier.
float kickVelocityInput(double target_mps);
float normalizeAngle(float angle);

struct Config {
  RecoveryConfig recovery;
  ReentryConfig reentry;
  std::string interface;
  int domain = 0;
  std::string remote_topic = "rt/remote_controller_state";
  bool soccer_python_shortcuts = false;
  float remote_deadzone = .1f;
  float remote_forward = kMaxVx, remote_backward = kMaxVx, remote_lateral = kMaxVy, remote_yaw = kMaxYaw;
  float vx_max = kMaxVx, vx_back_max = kMaxVx, vy_max = kMaxVy, yaw_max = kMaxYaw;
  float acceleration = 1.f, yaw_acceleration = 3.f;
  float forward_acceleration_scale = 1.f;
  float prepare_seconds = 1.f, stand_delay = 1.f;
  float command_timeout = .3f, heartbeat_timeout = .5f;
  float ball_timeout = .3f, ball_seen_timeout = 1.f;
  float ball_friction = -.30f; // K1 constant rolling deceleration, m/s^2
  bool approach_prediction = true;
  bool arm_contact_response = false, keeper_arms = false;
  bool arm_clearance = false; // opt-in on hardware after joint clearance checks
  float approach_time_min = 1.f, approach_time_max = 2.f;
  float approach_velocity_distance_min = .15f, approach_velocity_distance_max = 2.f;
  float approach_close_velocity = .05f;
  float sensor_timeout = .15f, mode_timeout = 2.f;
  bool control_deadline_damping = true; // missing key preserves the original watchdog
  bool sensor_timeout_damping = true; // legacy configs retain the previous behavior
  float fall_angle = .8f, arm_angle = .45f;
  float kick_enter_distance = 1.2f, kick_exit_distance = 1.8f;
  float odom_x_scale = 1.2f, odom_y_scale = 1.f;
  // Default/K1 allows 1 m/s lateral reach. The simulated K1 runner uses
  // the separate SimulatedK1 limits, without changing other walk modes.
  intercept_step::Limits intercept_limits{2.f, 1.f, 1.f, kMaxYaw, .60f, .50f, .020f, .020f};
  Joints kp{}, kd{}, damping{}, calibration{}, lower{}, upper{};
  static Config load(const std::string& path, bool simulation = false);
  void validate() const;
};

struct Sensors {
  Joints q{}, dq{};  // SDK SERIAL order, radians / radians per second.
  Eigen::Vector3f rpy = Eigen::Vector3f::Zero();
  Eigen::Vector3f gyro = Eigen::Vector3f::Zero();
  double time = 0.;  // steady_clock seconds, timestamped in the DDS callback.
  int64_t stamp_ns = 0; // same callback's wall time, for cross-process frame matching
  unsigned max_temperature = 0, hottest_joint = 0;
  bool valid() const;
};

struct ApproachConstraint {
  enum class Kind { none, fallen, post, upright } kind = Kind::none;
  Eigen::Vector2f center = Eigen::Vector2f::Zero();
  Eigen::Vector2f waypoint = Eigen::Vector2f::Zero();
  float radius = 0.f, speed = 0.f;
  // x,y,r in the same frame as center. Eigen defaults are uninitialized.
  std::array<Eigen::Vector3f, 8> guards = [] {
    std::array<Eigen::Vector3f, 8> values;
    values.fill(Eigen::Vector3f::Zero());
    return values;
  }();
  unsigned count = 0;
  bool active() const { return kind != Kind::none; }
};

// Optional physical K1 corridor classification. A setup detour only
// intersects the virtual kick pose. A step obstruction must preempt now.
enum class DuelPath { legacy, clear, setup, step, contact };

struct BallSample {
  Eigen::Vector2f position = Eigen::Vector2f::Zero(); // m, robot frame
  Eigen::Vector2f velocity = Eigen::Vector2f::Zero(); // m/s, robot frame, bounded for the approach
  float direction = 0.f;
  double power = .5; // target ball speed, m/s
  bool strong = false, just_hit = false;
  int avoidance_side = 0; // signed walking detour around a visual obstacle
  float intercept_seconds = 0.f; // transient motion override on the active walking-kick request
  bool controlled_approach = false; // referee context for this kick snapshot
  double received = 0.;
  double last_seen = 0.; // reconstructed from the actual observation age
  double estimated = 0.; // estimate epoch in steady time; zero for legacy/test samples
  double valid_until = 0.; // sender's observation/occlusion deadline, steady time
  Eigen::Vector3f reference_odometry = Eigen::Vector3f::Zero();
  bool has_reference_odometry = false;
  unsigned pass_token = 0;
  int64_t request_stamp_ns = 0;
  int64_t plan_stamp_ns = 0; // cognition frame, unchanged on transport retries
  DuelPath duel_path = DuelPath::legacy;
  bool cognition_snapshot = false; // B-Human WalkingEngine uses ballEstimate without another transform
  bool simulator_snapshot = false; // position may be newer than the kick target's odometry reference
  unsigned arm_mask = 0;
  ApproachConstraint constraint;
  bool valid = false;
  std::optional<Eigen::Vector2f> kick_velocity; // unscaled cognition snapshot for the kick network only
};

// A WALK may carry a local rolling-ball estimate in the sender's odometry
// frame. All times are translated to the receiving controller's clock.
struct InterceptSample {
  Eigen::Vector2f position = Eigen::Vector2f::Zero();
  Eigen::Vector2f velocity = Eigen::Vector2f::Zero();
  Eigen::Vector3f reference_odometry = Eigen::Vector3f::Zero();
  double estimated = 0., last_seen = 0., valid_until = 0.;
  float seconds = 0.f, yaw = 0.f;
};

struct Feet {
  Eigen::Vector3f left, right, left_knee, right_knee;
  Eigen::Matrix3f left_rotation, right_rotation;
};
Feet forwardKinematics(const Joints& q);

struct Kinematics {
  Eigen::Isometry3f torso_to_ground = Eigen::Isometry3f::Identity();
  Eigen::Isometry3f head_to_ground = Eigen::Isometry3f::Identity();
  Eigen::Vector2f left_foot_center = Eigen::Vector2f::Zero();
  Eigen::Vector2f right_foot_center = Eigen::Vector2f::Zero();
  float sole_height_delta = 0.f; // left minus right, m
};
// K1 only: same torso/neck convention as BHuman. Camera optical extrinsic is
// applied by vision once; the snapshot ends at the head pitch link.
Kinematics computeKinematics(const Joints& calibrated, const Eigen::Vector3f& rpy);

struct BallApproach {
  Eigen::Vector2f ball = Eigen::Vector2f::Zero(), target = Eigen::Vector2f::Zero();
  float horizon = 0.f, velocity_used = 0.f;
};
BallApproach predictBallApproach(const BallSample& current_ball, const Config& config);

class Policy {
 public:
  virtual ~Policy() = default;
  virtual std::array<float, 13> infer(PolicyKind kind, const std::vector<float>& input) = 0;
};

// Sampled with the policy input, not when a status packet is retransmitted.
struct KickStep {
  double time = 0.;
  float phase = 0.f, frequency = 0.f;
  int support = 0; // +1 left, -1 right, 0 double support/uncertain
  Eigen::Vector2f left = Eigen::Vector2f::Zero(), right = Eigen::Vector2f::Zero();
};

struct Output {
  Joints q{}; // calibrated joint coordinates; transport adds calibration once
  bool walking = false;
  bool preparing = true;
  bool visual_active = false;
  PolicyKind policy = PolicyKind::walk;
  KickDecision kick_decision = KickDecision::no_request;
  float kick_ball_range = -1.f;
  Eigen::Vector2f kick_observed_ball = Eigen::Vector2f::Zero();
  unsigned kick_pass_token = 0;
  int64_t kick_request_stamp_ns = 0;
  int64_t kick_plan_stamp_ns = 0;
  double kick_started = 0.;
  float kick_phase = 0.f;
  KickStep kick_step;
  float kick_direction = 0.f, kick_target_speed = 0.f;
  bool kick_strong = false, kick_just_hit = false;
  int kick_detour = 0;
  bool approach_valid = false;
  bool intercept_active = false;
  bool intercept_left_swing = false;
  float intercept_time = 0.f;
  Eigen::Vector3f intercept_step = Eigen::Vector3f::Zero();
  unsigned arm_clearance_active = 0, arm_requested = 0, contact = 0, keeper_active = 0;
  std::array<float, 2> arm_progress{}, arm_error{};
  bool braking = false;
  BallApproach approach;
};

// No DDS, ROS, filesystem, or wall-clock dependencies in the control core.
// Inference runs at 50 Hz; observe() and advance() run at the sensor rate.
class MotionCore {
 public:
  MotionCore(const Config& config, Policy& policy);
  void observe(const Sensors& sensors, bool update_translation = true);
  void start(double now);
  void resumeAfterGetUp(double now);
  void stop();
  void setBall(const BallSample& sample);
  void endKick();
  void clearBall() { ball_.valid = false; old_ball_.reset(); }
  void clearArms();
  void setArmClearance(unsigned mask, unsigned keeper = 0) {
    arm_clearance_mask_ = mask & 3u;
    keeper_mask_ = keeper & 3u;
  }
  bool ballFresh(double now) const;
  void advance(double dt);
  Output step(double now, const Eigen::Vector3f& velocity, bool visual,
              float head_pitch, float head_yaw, bool walk_to_ball = false,
              const InterceptSample* intercept = nullptr, bool disable_standing = false);
  const Eigen::Vector3f& odometry() const { return odom_; } // m, m, rad
  const Eigen::Vector3f& internalVelocity() const { return velocity_; }
  const BallSample& ballSample() const { return ball_; }
  const Kinematics& kinematics() const { return kinematics_; }
  const Output& output() const { return output_; }
  const std::vector<float>& observation() const { return observation_; }

 private:
  struct History {
    Eigen::Vector3f gravity, gyro;
    Legs measured, action;
  };
  void initializeController(double now);
  void resetHistory();
  void pushHistory(bool initialize = false);
  void buildWalkInput();
  void buildKickInput(const BallSample& ball);
  void limitVelocity(const Eigen::Vector3f& request, float dt, bool fastPursuit);
  BallSample currentBall(double now, bool for_approach = false) const;
  KickDecision ballValidity(double now) const;

  Config config_;
  Policy& policy_;
  Sensors sensors_;
  Joints measured_{}, initial_{};
  Legs last_target_{}, joint_velocity_{};
  std::array<History, 10> history_{}; // oldest -> newest, as in WalkingEngine
  std::vector<float> observation_;
  Eigen::Vector3f gravity_ = Eigen::Vector3f(0.f, 0.f, -1.f);
  Eigen::Vector3f velocity_ = Eigen::Vector3f::Zero();
  Eigen::Vector3f odom_ = Eigen::Vector3f::Zero(), ball_odom_ = Eigen::Vector3f::Zero();
  Eigen::Vector3f last_left_ = Eigen::Vector3f::Zero(), last_right_ = Eigen::Vector3f::Zero();
  std::optional<Eigen::Vector2f> old_ball_; // preceding policy step, in that step's robot frame
  BallSample ball_;
  Kinematics kinematics_;
  Output output_;
  int kick_orbit_side_ = 0, soft_detour_side_ = 0;
  unsigned walk_kick_token_ = 0;
  double soft_detour_since_ = -1., rolling_hint_since_ = -1., rolling_hint_until_ = -1.;
  double last_path_obstruction_ = -1.;
  double first_clear_seen_ = -1.;
  bool have_sensors_ = false, started_ = false, was_kicking_ = false;
  unsigned arm_clearance_mask_ = 0, keeper_mask_ = 0;
  void updateArms(Joints& target, double now, bool walking, bool fast, bool kicking);
  std::array<Joints, 5> delayed_targets_{};
  unsigned arm_samples_ = 0;
  double last_arm_sample_ = -1.;
  std::array<double, 2> error_since_{}, contact_until_{};

  enum class ArmState { normal, back, hold, cooldown };
  std::array<ArmState,2> arm_state_{};
  std::array<double,2> arm_state_since_{}, arm_back_since_{};
  float yaw_origin_ = 0.f, phase_ = 0.f, frequency_ = 1.5f, raw_frequency_ = 1.5f;
  double start_time_ = 0., last_step_ = 0., last_fast_ = 0., last_walk_ = 0.;
};

} // namespace bhuman_motion
