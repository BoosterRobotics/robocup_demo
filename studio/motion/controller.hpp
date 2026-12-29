// K1 simulation adapter for this project's B-Human motion policies. See LICENSE.bhuman.
#pragma once

#include "bhuman_motion/onnx_policy.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

namespace studio {

inline void configureSimulation(bhuman_motion::Config& config) {
  config.intercept_limits = bhuman_motion::intercept_step::Limits{};
  // SimulatedK1/motorParameters.cfg, in SDK serial order. The hardware
  // profile has softer ankle roll gains and stays unchanged.
  config.kp[15] = config.kp[21] = 65.f;
}

struct ShotPose {
  double time;
  float yaw;
  Eigen::Vector2f field_velocity;
  bool away = false;
  bool velocity_valid = true;
  // Ball velocity is expressed in the pitch Pose2D frame.
  float velocity_yaw = yaw;
};

struct Command {
  Eigen::Vector3f velocity = Eigen::Vector3f::Zero();
  bool referee_stop = false;
  bool head_valid = false;
  float head_pitch = 0.f, head_yaw = 0.f;
  unsigned arm_clearance = 0;
  bool visual = false, walk_to_ball = false;
  std::optional<bhuman_motion::BallSample> ball;
  std::optional<float> kick_direction_field;
  std::optional<ShotPose> shot_pose;
  bool open_shot = false;
  std::optional<bhuman_motion::InterceptSample> intercept;
  bool recovery_allowed = false;
  int getup_attempts = 0;
  std::string visual_id;
};

inline bool isOpenShot(const Command& command, const bhuman_motion::BallSample& ball) {
  return command.open_shot && command.kick_direction_field && ball.simulator_snapshot &&
         !ball.pass_token && !ball.controlled_approach;
}

// Studio reports the trunk pose in the team's field frame. Use both translation
// and rotation to re-express the observed ball at inference time. Keep the
// original observation timestamps and let MotionCore enforce ball timeouts.
inline bool reprojectShot(const Command& command, bhuman_motion::BallSample& ball,
                          double now, float yaw) {
  if (!command.shot_pose || !isOpenShot(command, ball) || ball.position.norm() > 1.2f) return false;
  const auto& pose = *command.shot_pose;
  const double age = now - pose.time;
  // LowState IMU is world-relative. The observer is already team-relative.
  if (pose.away) yaw = bhuman_motion::normalizeAngle(yaw + bhuman_motion::kPi);
  const float turn = bhuman_motion::normalizeAngle(yaw - pose.yaw);
  if (age < 0. || age > .12 || std::abs(turn) > .8f || pose.field_velocity.norm() > 3.5f) return false;
  const Eigen::Rotation2Df to_current(-turn);
  const Eigen::Vector2f travel = pose.field_velocity * float(age);
  ball.position = to_current * ball.position - Eigen::Rotation2Df(-yaw) * travel;
  ball.velocity = Eigen::Rotation2Df(pose.velocity_yaw - yaw) * ball.velocity;
  ball.direction = bhuman_motion::normalizeAngle(*command.kick_direction_field - yaw);
  return true;
}

inline float shotHeading(const Command& command, const bhuman_motion::BallSample& ball,
                         double now, bool projected = false) {
  // Duel just-hit requests need geometric alignment, not the open-shot bias.
  if (!isOpenShot(command, ball) || !ball.strong || ball.just_hit) return ball.direction;
  // K1 Pro, trunk origin, 95 mm ball. Strong shots curve away from the
  // striking side. Estimate that side relative to the intended line at
  // 0.50 m and blend through the centre instead of switching at y == 0.
  constexpr float max_correction = 8.f * bhuman_motion::kPi / 180.f;
  const float lateral = ball.position.y() - .50f * std::sin(ball.direction);
  // The striking side is unreliable early in the approach or on stale frames.
  // Only extend the blend window when we have a valid pose estimate.
  const double age = now - ball.last_seen;
  const float freshness = float(std::clamp(projected ? (.180 - age) / .100
                                                     : (.060 - age) / .040, 0., 1.));
  const float proximity = std::clamp((1.8f - ball.position.norm()) / .6f, 0.f, 1.f);
  return bhuman_motion::normalizeAngle(ball.direction +
      max_correction * freshness * proximity * std::clamp(lateral / .12f, -1.f, 1.f));
}

struct Result {
  bhuman_motion::Joints q{}, kp{}, kd{}, tau{};
  Eigen::Vector3f odometry = Eigen::Vector3f::Zero();
  bhuman_motion::Output output;
  bool shot_projected = false;
  double ball_seen_age_ms = -1.;
  bool ready = false, recovery_needed = false, recovery_running = false, recovery_completed = false;
  int recovery_attempts = 0;
  std::string recovery_phase, error, visual_id;
};

// One controller per simulated player. The transport supplies fresh serial
// feedback in Custom mode. All motion timestamps use the same simulation clock.
class Controller {
  using Recovery = bhuman_motion::FallRecovery;
  using Phase = Recovery::Phase;
  using Action = Recovery::Action;
  using Sensors = bhuman_motion::Sensors;

 public:
  Controller(const bhuman_motion::Config& config, bhuman_motion::OnnxPolicy& policy)
      : config_(config), policy_(policy), getup_(config_, policy), recovery_(config_.recovery) {}

  // GetUpMotion holds a reference to config_.
  Controller(const Controller&) = delete;
  Controller& operator=(const Controller&) = delete;

  void reset() {
    // stop() preserves odometry and the last sensor time across a fall. A
    // scene reset needs a fresh core or observe() will reject the new epoch.
    core_.reset();
    recovery_ = Recovery(config_.recovery);
    visual_id_.clear();
  }

  Result step(const Sensors& sensors, const Command& command) {
    const double now = sensors.time;
    if (!std::isfinite(now) || !sensors.valid())
      throw std::invalid_argument("invalid Studio K1 sensor frame");
    if (core_ && now < last_) reset();
    if (!core_) {
      core_.emplace(config_, policy_);
      core_->observe(sensors, false);
      core_->start(now);
      holdHead(sensors);
      next_inference_ = now;
    } else {
      core_->observe(sensors, !recovery_.needed());
      core_->advance(now - last_);
    }
    last_ = now;

    Result result;
    result.recovery_completed = updateRecovery(sensors, command);
    const bool normal = !recovery_.needed();
    if (normal || recovery_.phase() == Phase::settling) {
      // Timestamps and joint feedback arrive separately. Keep a 50 Hz grid
      // across small delays and microsecond truncation, never replay a backlog.
      constexpr double tolerance = .000002, period = .020;
      if (now + tolerance >= next_inference_) {
        // Do not resume a pre-fall kick on the recovery completion frame.
        if (normal && !result.recovery_completed) infer(sensors, command);
        else infer(sensors, Command{});
        next_inference_ += period;
        if (next_inference_ <= now + tolerance) next_inference_ = now + period;
      }
      result.output = core_->output();
      result.shot_projected = shot_projected_;
      const auto& sample = core_->ballSample();
      if (sample.valid) result.ball_seen_age_ms = (now - sample.last_seen) * 1000.;
      result.visual_id = visual_id_;
      result.ready = normal && !result.output.preparing;
      for (std::size_t j = 0; j < bhuman_motion::kJoints; ++j)
        result.q[j] = result.output.q[j] + config_.calibration[j];
      result.kp = config_.kp;
      result.kd = config_.kd;
    } else if (recovery_.phase() == Phase::getting_up) {
      const auto target = getup_.command(sensors);  // already in serial coordinates
      result.q = target.q;
      result.kp = target.kp;
      result.kd = target.kd;
      result.tau = target.tau;
    } else {
      // Fallen, waiting, between attempts or failed. Hold local damping.
      result.q = sensors.q;
      result.kd = config_.damping;
    }
    result.odometry = core_->odometry();
    result.recovery_needed = recovery_.needed();
    result.recovery_running = recovery_.running();
    result.recovery_attempts = recovery_.attempts();
    result.recovery_phase = recovery_.name();
    result.error = recovery_.error();
    validate(result);
    return result;
  }

 private:
  void holdHead(const Sensors& sensors) {
    head_pitch_ = sensors.q[1] - config_.calibration[1];
    head_yaw_ = sensors.q[0] - config_.calibration[0];
  }

  void infer(const Sensors& sensors, const Command& c) {
    const double now = sensors.time;
    if (c.head_valid) {
      head_pitch_ = c.head_pitch;
      head_yaw_ = c.head_yaw;
    }
    shot_projected_ = false;
    if (c.visual && c.ball && c.ball->valid) {
      auto ball = *c.ball;
      // Protocol already expressed the field heading in the pitch snapshot.
      // Applying the older cognition odometry here would rotate it twice.
      if (c.kick_direction_field && ball.simulator_snapshot)
        ball.reference_odometry = core_->odometry();
      shot_projected_ = reprojectShot(c, ball, now, sensors.rpy.z());
      ball.direction = shotHeading(c, ball, now, shot_projected_ && c.shot_pose->velocity_valid);
      core_->setBall(ball);
    } else core_->clearBall();
    core_->setArmClearance(c.visual ? 0u : c.arm_clearance);
    // Studio allows 1.5 s from the whistle, including delivery of the
    // referee packet. At 50 Hz this brakes a 2 m/s sprint in 0.64 s.
    static constexpr bhuman_motion::StopProfile stop{3.2f, 4.5f, .25f};
    core_->step(now, c.velocity, c.visual, head_pitch_, head_yaw_, c.visual && c.walk_to_ball,
                !c.visual && c.intercept ? &*c.intercept : nullptr, c.referee_stop ? &stop : nullptr);
    // Pair a cached result with the request actually evaluated at 50 Hz.
    // A new request (including cancellation) can arrive between inferences.
    visual_id_ = c.visual_id;
  }

  bool updateRecovery(const Sensors& s, const Command& c) {
    const auto& k = core_->kinematics();
    const Eigen::AngleAxisf rotation(k.torso_to_ground.rotation());
    const float tilt = (rotation.axis().head<2>() * rotation.angle()).cwiseAbs().maxCoeff();
    if (!recovery_.needed() && tilt > config_.fall_angle) {
      recovery_.fallen(s.time);
      core_->stop();
      visual_id_.clear();
    }
    if (!recovery_.needed()) return false;
    const auto& cfg = config_.recovery;
    // Studio can stay in SET or lose its strategy heartbeat for longer than
    // wait_timeout. Stay in damping and discard any pending get-up request.
    // Never resume an interrupted network, or retry an exhausted attempt.
    if (!c.recovery_allowed && recovery_.canWaitForAuthorization()) {
      recovery_.fallen(s.time);
      return false;
    }
    if (c.recovery_allowed && recovery_.phase() == Phase::failed &&
        recovery_.error() == "recovery_authorization_lost") {
      core_->stop();
      recovery_.fallen(s.time);
      return false;  // Brain must see "fallen" and issue a fresh 2008.
    }
    if (recovery_.phase() == Phase::fallen && cfg.enabled && c.recovery_allowed && c.getup_attempts > 0)
      recovery_.request(c.getup_attempts, s.time);

    Recovery::Frame frame;
    frame.now = s.time;
    frame.mode_fresh = frame.in_custom = frame.sensors_fresh = true;
    frame.permitted = c.recovery_allowed;
    frame.still = s.gyro.cwiseAbs().maxCoeff() <= cfg.gyro_limit;
    for (std::size_t j = 10; j < bhuman_motion::kJoints; ++j)
      frame.still = frame.still && std::abs(s.dq[j]) <= .5f;
    const float hip = k.torso_to_ground.translation().z();
    const float head = k.head_to_ground.translation().z();
    frame.standing = tilt <= cfg.upright_angle && hip >= cfg.min_height && head >= cfg.min_height + .3249;
    frame.handoff_ready = bhuman_motion::timedStandHandoff(cfg, tilt, hip, head, frame.still);
    frame.lost_standing = tilt > config_.fall_angle;
    frame.custom_ready = !core_->output().preparing;
    if (recovery_.phase() == Phase::getting_up && frame.permitted)
      frame.motion = getup_.update(s.time, s, k, frame.standing, frame.handoff_ready);

    const auto action = recovery_.update(frame, config_.prepare_seconds);
    if (action == Action::get_up) {
      getup_.start(recovery_.attempts() == 1, s.time, s, k);
      getup_.update(s.time, s, k, frame.standing, frame.handoff_ready);
    } else if (action == Action::settle) {
      holdHead(s);
      core_->resumeAfterGetUp(s.time);
      next_inference_ = s.time;
    } else if (action == Action::complete) {
      recovery_.completed();
      return true;
    }
    return false;
  }

  static void validate(const Result& r) {
    for (std::size_t j = 0; j < bhuman_motion::kJoints; ++j)
      if (!std::isfinite(r.q[j]) || !std::isfinite(r.tau[j]) ||
          !std::isfinite(r.kp[j]) || !std::isfinite(r.kd[j]) || r.kp[j] < 0.f || r.kd[j] < 0.f)
        throw std::runtime_error("invalid Studio K1 joint command");
    const auto& o = r.output;
    if (!r.odometry.allFinite() || !o.kick_observed_ball.allFinite() || !o.intercept_step.allFinite() ||
        !o.approach.ball.allFinite() || !o.approach.target.allFinite() || !std::isfinite(o.kick_started) ||
        !std::isfinite(o.kick_ball_range) || !std::isfinite(o.kick_phase) || !std::isfinite(o.kick_direction) ||
        !std::isfinite(o.kick_target_speed) || !std::isfinite(o.intercept_time) ||
        !std::isfinite(o.approach.horizon) || !std::isfinite(o.approach.velocity_used))
      throw std::runtime_error("invalid Studio K1 motion feedback");
  }

  const bhuman_motion::Config config_;
  bhuman_motion::OnnxPolicy& policy_;
  std::optional<bhuman_motion::MotionCore> core_;
  bhuman_motion::GetUpMotion getup_;
  Recovery recovery_;
  double last_ = 0., next_inference_ = 0.;
  float head_pitch_ = 0.f, head_yaw_ = 0.f;
  bool shot_projected_ = false;
  std::string visual_id_;
};
} // namespace studio
