// Derived from WalkingEngine, ForwardKinematic and OdometryDataPreviewProvider
// in B-Human Code Release 2026. Copyright (c) 2026 B-Human. See LICENSE.bhuman.
#include "bhuman_motion/core.hpp"
#include <robocup_common/ball_rolling.hpp>
#include <robocup_common/ball_speed.hpp>
#include <robocup_common/frame2d.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace bhuman_motion {
namespace {
using robocup_common::frame2d::rotate;
using robocup_common::propagateRollingBall;
constexpr Legs kOffset = {-.2f, 0.f, 0.f, .4f, -.25f, 0.f,
                         -.2f, 0.f, 0.f, .4f, -.25f, 0.f};
constexpr float radians(float degrees) { return degrees * kPi / 180.f; }
float approach(float old, float target, float delta) {
  return old + std::clamp(target - old, -delta, delta);
}
float fastWalkTurnFactor(float yaw) {
  // B-Human's fast-walk envelope: start reducing at 40 deg/s, zero at 180 deg/s.
  const float t = std::max(0.f, (std::abs(yaw) - radians(40)) / radians(140));
  return std::max(0.f, 1.f - t * t);
}
Eigen::Matrix3f orientation(const Eigen::Vector3f& rpy) {
  return (Eigen::AngleAxisf(rpy.z(), Eigen::Vector3f::UnitZ()) *
          Eigen::AngleAxisf(rpy.y(), Eigen::Vector3f::UnitY()) *
          Eigen::AngleAxisf(rpy.x(), Eigen::Vector3f::UnitX())).toRotationMatrix();
}
void append(std::vector<float>& out, const Eigen::Vector3f& v) {
  out.insert(out.end(), {v.x(), v.y(), v.z()});
}
Eigen::Matrix3f groundTilt(const Eigen::Vector3f& rpy) {
  // Rotation::removeZRotation: shortest rotation aligning measured gravity.
  // Simply setting Euler yaw=0 leaves a residual Z component for mixed tilt.
  const Eigen::Matrix3f full = orientation(rpy);
  const Eigen::Vector3f z_in_body = full.transpose() * Eigen::Vector3f::UnitZ();
  const Eigen::Vector3f axis = z_in_body.cross(Eigen::Vector3f::UnitZ());
  const float sine = axis.norm(), cosine = z_in_body.z();
  if (sine < 1e-6f) return cosine < 0.f ? full : Eigen::Matrix3f::Identity().eval();
  return Eigen::AngleAxisf(std::atan2(sine, cosine), axis/sine).toRotationMatrix();
}
Kinematics kinematicsFromFeet(const Joints& q, const Eigen::Vector3f& rpy, const Feet& feet) {
  Kinematics result;
  const auto tilt = groundTilt(rpy);
  const Eigen::Vector3f left = -tilt*feet.left, right = -tilt*feet.right;
  result.torso_to_ground.linear() = tilt;
  result.torso_to_ground.translation() << .5f*(left.x()+right.x()), .5f*(left.y()+right.y()),
      std::max(left.z(), right.z());
  const Eigen::Vector3f foot_offset(.065f, 0.f, 0.f); // B-Human ballContactCheckerProvider.cfg
  result.left_foot_center = (result.torso_to_ground * (feet.left + feet.left_rotation * foot_offset).eval()).head<2>();
  result.right_foot_center = (result.torso_to_ground * (feet.right + feet.right_rotation * foot_offset).eval()).head<2>();
  result.head_to_ground = result.torso_to_ground;
  result.head_to_ground.translate(Eigen::Vector3f(.0056f, 0.f, .3249f)); // K1 hipToNeckOffset
  result.head_to_ground.rotate(Eigen::AngleAxisf(q[0], Eigen::Vector3f::UnitZ()));
  result.head_to_ground.rotate(Eigen::AngleAxisf(q[1], Eigen::Vector3f::UnitY()));
  return result;
}
float soleHeight(const Eigen::Vector3f& center, const Eigen::Matrix3f& rotation) {
  float lowest = std::numeric_limits<float>::max();
  for (float x : {-.0665f, .1185f})
    for (float y : {-.035f, .035f})
      lowest = std::min(lowest, (center + rotation * Eigen::Vector3f(x, y, 0.f)).z());
  return lowest;
}
} // namespace

const char* policyName(PolicyKind kind) {
  switch (kind) {
    case PolicyKind::pass: return "pass";
    case PolicyKind::shoot: return "shoot";
    default: return "walk";
  }
}

float kickVelocityInput(double target_mps) {
  if (!robocup_common::ball_speed::validSpeed(target_mps))
    throw std::invalid_argument("kick target speed must be 0.5–3.4 m/s");
  return static_cast<float>(target_mps * robocup_common::ball_speed::modelFactor);
}

float normalizeAngle(float angle) { return std::remainder(angle, 2.f * kPi); }

bool Sensors::valid() const {
  return time > 0. && rpy.allFinite() && gyro.allFinite() &&
         std::all_of(q.begin(), q.end(), [](float x) { return std::isfinite(x); }) &&
         std::all_of(dq.begin(), dq.end(), [](float x) { return std::isfinite(x); });
}

Feet forwardKinematics(const Joints& q) {
  Feet feet;
  for (int side = 0; side < 2; ++side) {
    const int j = 10 + 6 * side;
    Eigen::Isometry3f pose = Eigen::Isometry3f::Identity();
    pose.translate(Eigen::Vector3f(0.f, side == 0 ? .096f : -.096f, 0.f));
    pose.rotate(Eigen::AngleAxisf(q[j], Eigen::Vector3f::UnitY()));
    pose.translate(Eigen::Vector3f(.012f, 0.f, -.026f));
    pose.rotate(Eigen::AngleAxisf(q[j + 1], Eigen::Vector3f::UnitX()));
    pose.rotate(Eigen::AngleAxisf(q[j + 2], Eigen::Vector3f::UnitZ()));
    pose.translate(Eigen::Vector3f(-.014f, 0.f, -.1655f));
    pose.rotate(Eigen::AngleAxisf(q[j + 3], Eigen::Vector3f::UnitY()));
    (side == 0 ? feet.left_knee : feet.right_knee) = pose.translation();
    pose.translate(Eigen::Vector3f(0.f, 0.f, -.24519f));
    pose.rotate(Eigen::AngleAxisf(q[j + 4], Eigen::Vector3f::UnitY()));
    pose.rotate(Eigen::AngleAxisf(q[j + 5], Eigen::Vector3f::UnitX()));
    pose.translate(Eigen::Vector3f(0.f, 0.f, -.038f));
    (side == 0 ? feet.left : feet.right) = pose.translation();
    (side == 0 ? feet.left_rotation : feet.right_rotation) = pose.rotation();
  }
  return feet;
}

Kinematics computeKinematics(const Joints& calibrated, const Eigen::Vector3f& rpy) {
  return kinematicsFromFeet(calibrated, rpy, forwardKinematics(calibrated));
}

BallApproach predictBallApproach(const BallSample& ball, const Config& config) {
  BallApproach result;
  result.ball = ball.position;
  if (config.approach_prediction) {
    result.horizon = std::clamp(std::max(std::abs(ball.position.x())/config.vx_max,
        std::abs(ball.position.y())/config.vy_max), config.approach_time_min, config.approach_time_max);
    const float factor = std::clamp((ball.position.norm()-config.approach_velocity_distance_min) /
        (config.approach_velocity_distance_max-config.approach_velocity_distance_min), 0.f, 1.f);
    const float speed = ball.velocity.norm();
    result.velocity_used = (1.f-factor)*std::min(speed, config.approach_close_velocity) + factor*speed;
    Eigen::Vector2f velocity = speed > 1e-6f ? (ball.velocity*(result.velocity_used/speed)).eval()
                                           : Eigen::Vector2f::Zero().eval();
    propagateRollingBall(result.ball, velocity, result.horizon, config.ball_friction, 1e-6f);
    // WalkToBallAndKickEngine::calcInterceptionPosition: when an incoming ball
    // would pass us, approach a nearby interception point instead of its far end.
    const float turn = normalizeAngle(std::atan2(ball.position.y(), ball.position.x()) -
                                     std::atan2(result.ball.y(), result.ball.x()));
    if (speed > 1e-6f && std::abs(turn) > radians(45) &&
        std::abs(ball.position.dot(ball.velocity/speed)) > .5f && result.ball.norm() > .1f) {
      const Eigen::Vector2f delta = result.ball-ball.position;
      if (delta.norm() > .5f) result.ball = ball.position + delta*(.5f/delta.norm());
    }
  }
  result.target = result.ball-rotate(Eigen::Vector2f(.4f, 0.f), ball.direction); // K1 KickInfo ballOffset
  return result;
}

MotionCore::MotionCore(const Config& config, Policy& policy) : config_(config), policy_(policy) {
  config_.validate();
  observation_.reserve(kWalkInput);
}

void MotionCore::observe(const Sensors& sensors, bool update_translation) {
  if (!sensors.valid()) throw std::invalid_argument("invalid K1 sensor frame");
  if (have_sensors_ && sensors.time <= sensors_.time) return;
  const double dt = sensors.time - sensors_.time;
  Joints calibrated{};
  for (std::size_t j = 0; j < kJoints; ++j)
    calibrated[j] = sensors.q[j] - config_.calibration[j];
  // WalkingEngine counts frames from integer milliseconds. A 4 ms gap
  // represented in seconds can compare slightly below four milliseconds.
  const auto elapsed_ms = have_sensors_ ? std::llround(dt * 1000.) : 0;
  const float frames = static_cast<float>(std::max(1LL, elapsed_ms / 2));
  for (std::size_t j = 0; j < kLegJoints; ++j) {
    // WalkingEngine prefers finite differences at 500 Hz and falls back on
    // SDK velocity after a data gap. Preserve its per-frame velocity limiter.
    const float next = !have_sensors_ || frames > 2.5f ? sensors.dq[j + 10]
        : (calibrated[j + 10] - measured_[j + 10]) * 500.f / frames;
    const float old = joint_velocity_[j];
    joint_velocity_[j] += std::clamp(next - old, std::min(-radians(100), -old),
                                    std::max(radians(100), -old));
  }
  measured_ = calibrated;
  sensors_ = sensors;
  gravity_ = orientation(sensors.rpy).transpose() * Eigen::Vector3f(0.f, 0.f, -1.f);
  const Feet feet = forwardKinematics(measured_);
  kinematics_ = kinematicsFromFeet(measured_, sensors.rpy, feet);
  const Eigen::Matrix3f tilt = kinematics_.torso_to_ground.rotation();
  const Eigen::Vector3f left = tilt * feet.left, right = tilt * feet.right;
  if (have_sensors_ && started_) {
    // Same support-foot-relative displacement as OdometryDataPreviewProvider.
    // Compare the lowest sole corners, not just the centers (SoleHeightProvider).
    const float height = soleHeight(left, tilt * feet.left_rotation) - soleHeight(right, tilt * feet.right_rotation);
    if (update_translation && std::abs(height) > (output_.walking ? .001f : .005f) &&
        sensors.time - last_walk_ < 2.) {
      Eigen::Vector2f delta = .5f * ((left - right) - (last_left_ - last_right_)).head<2>();
      if (height <= 0.f) delta = -delta;
      delta.x() *= config_.odom_x_scale;
      delta.y() *= config_.odom_y_scale;
      odom_.head<2>() += rotate(delta, odom_.z());
    }
    odom_.z() = normalizeAngle(sensors.rpy.z() - yaw_origin_);
  }
  last_left_ = left;
  last_right_ = right;
  have_sensors_ = true;
}

void MotionCore::start(double now) {
  if (!have_sensors_) throw std::logic_error("cannot start without sensors");
  // Initial/explicit takeover may follow time under factory control.
  yaw_origin_ = normalizeAngle(sensors_.rpy.z() - odom_.z());
  initializeController(now);
}

void MotionCore::resumeAfterGetUp(double now) {
  if (!have_sensors_) throw std::logic_error("cannot resume without sensors");
  // B-Human's OdometryDataPreviewProvider defers the yaw update while fallen.
  // Keep the existing IMU origin and use the newly upright yaw; never sum
  // Euler yaw changes while rolling through a near-vertical torso pose.
  odom_.z() = normalizeAngle(sensors_.rpy.z() - yaw_origin_);
  initializeController(now);
}

void MotionCore::initializeController(double now) {
  started_ = true;
  initial_ = measured_;
  start_time_ = last_step_ = last_fast_ = last_walk_ = now;
  phase_ = 0.f;
  frequency_ = raw_frequency_ = 1.5f;
  velocity_.setZero();
  was_kicking_ = false;
  old_ball_.setZero();
  kick_orbit_side_ = soft_detour_side_ = 0;
  walk_kick_token_ = 0;
  soft_detour_since_ = rolling_hint_since_ = rolling_hint_until_ = -1.;
  last_path_obstruction_ = -1.;
  ball_.valid = false;
  output_ = Output{};
  arm_clearance_mask_ = 0;
  arm_state_ = {};
  arm_state_since_ = {};
  arm_back_since_ = {};
  output_.q = measured_;
  for (std::size_t j = 0; j < kLegJoints; ++j) last_target_[j] = measured_[10 + j];
  resetHistory();
}

void MotionCore::pushHistory(bool initialize) {
  std::move(history_.begin() + 1, history_.end(), history_.begin());
  History& next = history_.back();
  next.gravity = gravity_;
  next.gyro = initialize ? Eigen::Vector3f::Zero() : sensors_.gyro;
  for (std::size_t j = 0; j < kLegJoints; ++j) {
    next.measured[j] = std::clamp(measured_[10 + j], config_.lower[10 + j], config_.upper[10 + j]);
    next.action[j] = last_target_[j];
  }
}

void MotionCore::resetHistory() {
  for (std::size_t i = 0; i < history_.size(); ++i) pushHistory(true);
}

void MotionCore::stop() {
  arm_clearance_mask_ = 0;
  arm_state_ = {};
  output_.arm_clearance_active = 0;
  started_ = false;
  output_.walking = false;
  output_.visual_active = false;
  output_.approach_valid = false;
  output_.intercept_active = false;
  output_.intercept_step.setZero();
  output_.kick_target_speed = 0.f;
  ball_.valid = false;
  velocity_.setZero();
}

void MotionCore::setBall(const BallSample& sample) {
  if (!sample.position.allFinite() || !sample.velocity.allFinite() ||
      !std::isfinite(sample.direction) || !robocup_common::ball_speed::validSpeed(sample.power) ||
      !std::isfinite(sample.estimated) || sample.estimated < 0. || !std::isfinite(sample.valid_until) ||
      (sample.has_reference_odometry && (!sample.reference_odometry.allFinite() || sample.estimated <= 0.)))
    throw std::invalid_argument("invalid ball sample");
  ball_ = sample;
  ball_odom_ = sample.has_reference_odometry ? sample.reference_odometry : odom_;
}

const char* kickDecisionName(KickDecision decision) {
  switch (decision) {
    case KickDecision::no_request: return "no_request";
    case KickDecision::preparing: return "preparing";
    case KickDecision::no_sample: return "no_sample";
    case KickDecision::transport_age: return "transport_age";
    case KickDecision::estimate_age: return "estimate_age";
    case KickDecision::observation_age: return "observation_age";
    case KickDecision::observation_deadline: return "observation_deadline";
    case KickDecision::distance: return "distance";
    case KickDecision::detour: return "detour";
    case KickDecision::blocked: return "blocked";
    case KickDecision::path_clearing: return "path_clearing";
    case KickDecision::direct_alignment: return "direct_alignment";
    case KickDecision::interception: return "interception";
    case KickDecision::active: return "active";
  }
  return "unknown";
}

KickDecision MotionCore::ballValidity(double now) const {
  if (!ball_.valid) return KickDecision::no_sample;
  if (!(now >= ball_.received && now - ball_.received <= config_.ball_timeout)) return KickDecision::transport_age;
  if (ball_.has_reference_odometry && !(now >= ball_.estimated && now-ball_.estimated <= config_.ball_timeout))
    return KickDecision::estimate_age;
  if (!(now >= ball_.last_seen && now - ball_.last_seen <= config_.ball_seen_timeout)) return KickDecision::observation_age;
  if (ball_.valid_until != 0. && now > ball_.valid_until) return KickDecision::observation_deadline;
  return KickDecision::active;
}

bool MotionCore::ballFresh(double now) const {
  return ballValidity(now) == KickDecision::active;
}

BallSample MotionCore::currentBall(double now, bool for_approach) const {
  BallSample ball = ball_;
  const float rotation = normalizeAngle(odom_.z() - ball_odom_.z());
  ball.direction = normalizeAngle(ball.direction - rotation);
  if (ball.cognition_snapshot && (!for_approach || ball.simulator_snapshot)) return ball;
  // The source already predicted up to estimated, not last_seen. Propagate only
  // the remaining transport/inference interval; never integrate camera age twice.
  const double dt = ball.estimated > 0. ? std::max(0., now - ball.estimated) : 0.;
  propagateRollingBall(ball.position, ball.velocity, dt, config_.ball_friction, 1e-6f);
  const Eigen::Vector2f world_ball = ball_odom_.head<2>() + rotate(ball.position, ball_odom_.z());
  ball.position = rotate(world_ball - odom_.head<2>(), -odom_.z());
  ball.velocity = rotate(ball.velocity, -rotation);
  return ball;
}

void MotionCore::advance(double dt) {
  if (output_.walking)
    phase_ = std::fmod(phase_ + static_cast<float>(dt) * frequency_, 1.f);
}

void MotionCore::limitVelocity(const Eigen::Vector3f& request, float dt, bool fastPursuit) {
  Eigen::Vector3f target = request;
  target.x() = std::clamp(target.x(), -config_.vx_back_max, config_.vx_max);
  target.y() = std::clamp(target.y(), -config_.vy_max, config_.vy_max);
  target.z() = std::clamp(target.z(), -config_.yaw_max, config_.yaw_max);
  const float factor = fastWalkTurnFactor(target.z());
  target.x() = std::clamp(target.x(), -config_.vx_back_max * factor, config_.vx_max * factor);
  target.y() = std::clamp(target.y(), -config_.vy_max * factor, config_.vy_max * factor);
  for (int i = 0; i < 3; ++i) {
    float acceleration = i == 2 ? config_.yaw_acceleration : config_.acceleration;
    // A clear long pursuit can spend most of its useful travel in the
    // ramp. Build forward speed sooner, with the usual ramp for braking,
    // turns, backwards starts, reversals and controlled approaches.
    if (i == 0 && fastPursuit && target.x() > velocity_.x() && velocity_.x() >= -.01f)
      acceleration *= 1.35f;
    // A clean sidestep should reach its lateral speed sooner, especially
    // when a shot is already on its way. Keep the base ramp when braking,
    // reversing, turning, or walking diagonally at the same time.
    if (i == 1 && std::abs(target.y()) > 1.05f && std::abs(target.x()) < .30f &&
        std::abs(target.z()) < .35f && std::abs(velocity_.z()) < .45f &&
        std::abs(velocity_.x()) < .35f && target.y()*velocity_.y() >= 0.f &&
        std::abs(target.y()) > std::abs(velocity_.y()))
      acceleration *= 1.4f;
    velocity_[i] = approach(velocity_[i], target[i], dt * acceleration);
  }
}

void MotionCore::buildWalkInput() {
  observation_.clear();
  for (const History& frame : history_) {
    append(observation_, frame.gravity);
    append(observation_, frame.gyro);
    for (std::size_t j = 0; j < kLegJoints; ++j) observation_.push_back(frame.measured[j] - kOffset[j]);
    for (std::size_t j = 0; j < kLegJoints; ++j) observation_.push_back(frame.action[j] - kOffset[j]);
    observation_.insert(observation_.end(), {0.f, 0.f});
  }
  append(observation_, output_.walking ? velocity_ : Eigen::Vector3f::Zero());
  observation_.push_back(output_.walking ? std::cos(2.f * kPi * phase_) : 0.f);
  observation_.push_back(output_.walking ? std::sin(2.f * kPi * phase_) : 0.f);
  for (float v : joint_velocity_) observation_.push_back(v * .1f);
  observation_.push_back(raw_frequency_);
  observation_.insert(observation_.end(), 6, 0.f);
  if (observation_.size() != kWalkInput) throw std::logic_error("walk observation size mismatch");
}

void MotionCore::buildKickInput(const BallSample& ball) {
  observation_.clear();
  Eigen::Vector2f position = ball.position;
  if (position.norm() > 2.f) position = position.normalized() * 2.f;
  if ((position - old_ball_).norm() > .2f) old_ball_ = position;
  append(observation_, gravity_);
  append(observation_, sensors_.gyro);
  observation_.insert(observation_.end(), {position.x() * .1f, position.y() * .1f,
      normalizeAngle(ball.direction) / kPi, std::cos(2.f * kPi * phase_), std::sin(2.f * kPi * phase_)});
  for (std::size_t j = 0; j < kLegJoints; ++j)
    observation_.push_back(std::clamp(measured_[10 + j], config_.lower[10 + j], config_.upper[10 + j]) - kOffset[j]);
  for (float v : joint_velocity_) observation_.push_back(v * .1f);
  for (std::size_t j = 0; j < kLegJoints; ++j) observation_.push_back(last_target_[j] - kOffset[j]);
  observation_.insert(observation_.end(), {raw_frequency_, ball.strong ? 1.f : 0.f, 0.f, ball.just_hit ? 1.f : 0.f});
  Eigen::Vector2f speed = ball.velocity;
  if (speed.norm() > 2.f) speed = speed.normalized() * 2.f;
  observation_.insert(observation_.end(), {speed.x() * .1f, speed.y() * .1f, 0.f,
      std::sin(ball.direction), std::cos(ball.direction),
      kickVelocityInput(ball.power),
      old_ball_.x() * .1f, old_ball_.y() * .1f});
  old_ball_ = position;
  if (observation_.size() != kKickInput) throw std::logic_error("kick observation size mismatch");
}

Output MotionCore::step(double now, const Eigen::Vector3f& request, bool visual,
                        float head_pitch, float head_yaw, bool walk_to_ball, const InterceptSample* intercept,
                        const StopProfile* stop) {
  if (!started_ || !request.allFinite() || !std::isfinite(head_pitch) || !std::isfinite(head_yaw))
    throw std::invalid_argument("invalid motion request");
  if (stop) {
    if (!std::isfinite(stop->deceleration) || stop->deceleration <= 0.f ||
        !std::isfinite(stop->yaw_deceleration) || stop->yaw_deceleration <= 0.f ||
        !std::isfinite(stop->stand_delay) || stop->stand_delay < 0.f)
      throw std::invalid_argument("invalid stop profile");
    visual = false;
    intercept = nullptr;
  }
  const float dt = static_cast<float>(std::clamp(now - last_step_, .001, .04));
  last_step_ = now;
  const Feet feet = forwardKinematics(measured_);
  Joints target{};
  target[0] = head_yaw;
  target[1] = head_pitch;
  target[2] = feet.left.x() * 1.5f;
  target[3] = radians(-78) + std::max(0.f, feet.left_knee.y() - .096f) * 2.5f;
  target[4] = 0.f;
  target[5] = radians(-30) + feet.left.x() * 1.95f;
  target[6] = feet.right.x() * 1.5f;
  target[7] = radians(78) + std::min(0.f, feet.right_knee.y() + .096f) * 2.5f;
  target[8] = 0.f;
  target[9] = radians(30) - feet.right.x() * 1.95f;
  const float blend = std::clamp(static_cast<float>((now - start_time_) / config_.prepare_seconds), 0.f, 1.f);
  output_.preparing = blend < 1.f;
  output_.kick_decision = !visual ? KickDecision::no_request : output_.preparing ?
      KickDecision::preparing : ballValidity(now);
  output_.visual_active = output_.kick_decision == KickDecision::active;
  const unsigned previousToken=output_.kick_pass_token;
  const double previousKickStart=output_.kick_started;
  output_.kick_ball_range = -1.f;
  output_.kick_pass_token = 0;
  output_.kick_request_stamp_ns = 0;
  output_.kick_started = 0.;
  output_.kick_phase = 0.f;
  output_.kick_direction = output_.kick_target_speed = 0.f;
  output_.kick_strong = output_.kick_just_hit = false;
  output_.kick_detour = 0;
  // The offset is a network normalization reference, not a balanced standing pose.
  // Like BHuman StandPhase, run the policy from the first frame. Only arms blend
  // from their measured initial pose; suppress locomotion/kicks during preparation.
  Eigen::Vector3f desired = output_.preparing || (visual && !output_.visual_active) ? Eigen::Vector3f::Zero() : request;
  output_.intercept_active = false;
  output_.intercept_left_swing = false;
  output_.intercept_time = 0.f;
  output_.intercept_step.setZero();
  const auto planIntercept = [&](const InterceptSample& sample) {
    if (output_.preparing || !sample.position.allFinite() || !sample.velocity.allFinite() ||
        !sample.reference_odometry.allFinite() || !std::isfinite(sample.seconds) ||
        sample.seconds <= 0.f || sample.seconds > 4.f || sample.estimated <= 0. ||
        sample.last_seen <= 0. || sample.last_seen > sample.estimated || sample.estimated > now ||
        now - sample.estimated > .20 || now - sample.last_seen > .28 || now > sample.valid_until)
      return false;
    // The intercept estimate is already predicted to its epoch. Roll it
    // forward only through transport time before expressing it at the feet.
    auto position = sample.position;
    auto rolling = sample.velocity;
    propagateRollingBall(position, rolling, now - sample.estimated, config_.ball_friction, 1e-6f);
    const float turn = normalizeAngle(sample.reference_odometry.z() - odom_.z());
    const Eigen::Vector2f offset = rotate(sample.reference_odometry.head<2>() - odom_.head<2>(), -odom_.z());
    position = offset + rotate(position, turn);
    rolling = rotate(rolling, turn);
    const Eigen::Vector2f toe(intercept_step::kInterceptX, 0.f);
    if ((toe - position).dot(rolling) <= 0.f) return false; // already past the block or no longer rolling

    const auto tilt = kinematics_.torso_to_ground.rotation();
    const bool left = output_.walking ? phase_ < .44f || phase_ > .94f :
        std::abs(position.y()) > 1e-4f ? position.y() > 0.f :
        soleHeight(tilt * feet.left, tilt * feet.left_rotation) >
            soleHeight(tilt * feet.right, tilt * feet.right_rotation);
    auto limits = config_.intercept_limits;
    limits.forward = std::min(limits.forward, config_.vx_max);
    limits.backward = std::min(limits.backward, config_.vx_back_max);
    limits.lateral = std::min(limits.lateral, config_.vy_max);
    limits.rotation = std::min(limits.rotation, config_.yaw_max);
    const auto step = intercept_step::plan(position, rolling, -config_.ball_friction, left, limits,
        velocity_.head<2>(), offset);
    if (!step.valid) return false;
    output_.intercept_active = true;
    output_.intercept_left_swing = left;
    output_.intercept_time = step.contact_time;
    output_.intercept_step << step.translation, step.rotation;
    return true;
  };
  if (!visual && intercept) planIntercept(*intercept);
  BallSample ball;
  bool use_kick = false;
  bool fastPursuit = false;
  output_.approach_valid = false;
  if (!output_.visual_active) kick_orbit_side_ = 0;
  if (!output_.visual_active || !walk_to_ball || ball_.controlled_approach ||
      ball_.pass_token!=walk_kick_token_) {
    walk_kick_token_=ball_.pass_token;
    soft_detour_side_=0;
    soft_detour_since_=rolling_hint_since_=rolling_hint_until_=-1.;
    last_path_obstruction_=-1.;
  }
  if (output_.visual_active) {
    ball = currentBall(now);
    const float range = ball.position.norm();
    output_.kick_ball_range = range;
    // A walking kick is one request. Allow a near-ball inference to finish
    // a transient change in the advisory path; a hard block is immediate.
    const float bearing = std::atan2(ball.position.y(),ball.position.x());
    const float alignment = std::abs(normalizeAngle(ball.direction-bearing));
    const bool direct_kick_aligned = ball.position.x() > .08f &&
        std::abs(bearing) < (was_kicking_ ? .94f : .67f) &&
        alignment < (was_kicking_ ? 1.10f : .78f);
    // Like B-Human's WalkToBallAndKick, let the near-ball policy handle the
    // final positioning for any ball bearing and requested kick direction.
    const float kick_distance = was_kicking_ ? config_.kick_exit_distance : config_.kick_enter_distance;
    if (walk_to_ball && !ball.controlled_approach && std::abs(ball.avoidance_side)==1 &&
        was_kicking_ && range<.72f && now-ball.last_seen<.23 && previousToken==ball.pass_token) {
      if (!soft_detour_side_) soft_detour_since_=now;
      soft_detour_side_=ball.avoidance_side;
      if (now-soft_detour_since_<.065) ball.avoidance_side=0;
    } else if (!ball.avoidance_side || ball.avoidance_side==2) {
      soft_detour_side_=0;
      soft_detour_since_=-1.;
    }
    if (walk_to_ball && ball.avoidance_side==0 && now-ball.last_seen<=.22 &&
        ball.velocity.norm()>=.30f && (ball.intercept_seconds>0.f || now<rolling_hint_until_)) {
      const auto current=currentBall(now,true);
      if (current.position.x()>=0.f && current.velocity.x()<-.05f &&
          current.position.dot(current.velocity)<0.f) {
        const auto closing=-current.position.x()/current.velocity.x();
        const auto crossing=current.position.y()+closing*current.velocity.y();
        const bool imminent=closing<.42f && std::abs(crossing)<.46f;
        const bool hinted=ball.intercept_seconds>0.f && ball.intercept_seconds<=4.f;
        if (hinted) {
          if (rolling_hint_since_<0.) rolling_hint_since_=now;
          rolling_hint_until_=now+.09;
        }
        // A real imminent cross must preempt at once. Less urgent hints
        // must persist briefly while the current kick controls the balance.
        const bool continue_block=!hinted && imminent && now<rolling_hint_until_;
        if ((hinted && (!was_kicking_ || imminent || now-rolling_hint_since_>=.060)) || continue_block) {
          InterceptSample rollingKick;
          rollingKick.position=current.position;
          rollingKick.velocity=current.velocity;
          rollingKick.reference_odometry=odom_;
          rollingKick.estimated=now;
          rollingKick.last_seen=ball.last_seen;
          rollingKick.valid_until=now;
          rollingKick.seconds=hinted?ball.intercept_seconds:std::max(.03f,closing);
          // An advisory flag alone must not take the walking-kick policy
          // out of control when it cannot supply a usable next step.
          planIntercept(rollingKick);
        }
        if (!hinted) rolling_hint_since_=-1.;
      } else rolling_hint_since_=rolling_hint_until_=-1.;
    } else rolling_hint_since_=rolling_hint_until_=-1.;
    // A congested walking-kick approach may briefly report an empty path
    // between two blocked observations. Once an obstacle actually takes
    // control, brake instead of starting the kick network for that gap.
    // A ball intercept and a cancelled request retain their normal priority.
    const bool openApproach=walk_to_ball && !ball.controlled_approach;
    if (openApproach && ball.avoidance_side) last_path_obstruction_=now;
    constexpr double clearPathTime=.060; // three 50 Hz intervals from the last detour step
    const bool confirmingPath=openApproach && last_path_obstruction_>=0. &&
        now>=last_path_obstruction_ && now-last_path_obstruction_+1e-9<clearPathTime;
    output_.kick_detour = ball.avoidance_side;
    output_.kick_decision = ball.avoidance_side == 2 ? KickDecision::blocked :
        ball.avoidance_side != 0 ? KickDecision::detour : output_.intercept_active ? KickDecision::interception :
        range > kick_distance ? KickDecision::distance :
        confirmingPath ? KickDecision::path_clearing :
        (!walk_to_ball && !direct_kick_aligned) ? KickDecision::direct_alignment : KickDecision::active;
    use_kick = output_.kick_decision == KickDecision::active;
    if (use_kick) {
      kick_orbit_side_=0;
      output_.kick_observed_ball=ball.position;
      output_.kick_pass_token=ball.pass_token;
      output_.kick_request_stamp_ns=ball.request_stamp_ns;
      output_.kick_started=previousKickStart>0. && previousToken==ball.pass_token ? previousKickStart : now;
      output_.kick_direction=ball.direction;
      output_.kick_target_speed=static_cast<float>(ball.power);
      output_.kick_strong=ball.strong;
      output_.kick_just_hit=ball.just_hit;
      desired.setZero(); // kick policy sees the physical ball, not the future waypoint
    }
    else if (output_.kick_decision==KickDecision::path_clearing) desired.setZero();
    else if (!output_.intercept_active) {
      // Walking approach still compensates between cognition and motion.
      // The learned kick itself consumes the cognition ball unchanged.
      if (ball.cognition_snapshot) {
        auto approachBall = currentBall(now, true);
        approachBall.avoidance_side = ball.avoidance_side;
        ball = approachBall;
      }
      output_.approach = predictBallApproach(ball, config_);
      output_.approach_valid = true;
      {
        // Aim the walking approach behind the ball while walking has control.
        const Eigen::Vector2f forward(std::cos(ball.direction),std::sin(ball.direction));
        const Eigen::Vector2f lateral(-forward.y(),forward.x());
        auto waypoint = (output_.approach.ball-.39f*forward).eval();
        if (alignment > 1.15f && ball.position.norm() < 1.4f) {
          if (!kick_orbit_side_) kick_orbit_side_=ball.position.dot(lateral)>0.f?-1:1;
          waypoint += lateral*(.50f*kick_orbit_side_);
        }
        if (ball.avoidance_side) {
          // Use a tangent to the approach corridor until sight clears it.
          const Eigen::Vector2f ball_side(-std::sin(bearing),std::cos(bearing));
          waypoint = ball.avoidance_side == 2 ? Eigen::Vector2f::Zero().eval() :
              (.15f * ball.position + (.68f * ball.avoidance_side) * ball_side).eval();
        }
        output_.approach.target = waypoint;
        const float range=ball.position.norm();
        const float turn = range > 1.35f ? bearing : normalizeAngle(bearing+
            .45f*normalizeAngle(ball.direction-bearing));
        if (walk_to_ball) {
          // Follow B-Human's target distance and rotation limits together.
          // Stretch the fast envelope along the waypoint direction, preserving
          // that direction when a diagonal request meets either axis limit.
          // Restart placement and obstacle detours stay on the close approach.
          const float fast = ball.controlled_approach || ball.avoidance_side ? 0.f :
              std::clamp((range-1.35f)/.95f,0.f,1.f);
          const auto cap = [fast](float near, float limit) {
            const float minimum=std::min(near,limit);
            return minimum+fast*(limit-minimum);
          };
          // Leave enough distance for the existing acceleration ramp to
          // slow down before the final approach, even on a straight sprint.
          const auto brake = [&](float near) {
            return std::sqrt(near*near + 2.f*config_.acceleration*std::max(0.f,range-1.35f));
          };
          const float yawLimit=cap(1.20f,config_.yaw_max);
          desired.z()=std::clamp(1.5f*turn,-yawLimit,yawLimit);
          const float turnFactor=fastWalkTurnFactor(desired.z());
          const float xLimit=waypoint.x()>=0.f ?
              std::min({cap(.78f,config_.vx_max),config_.vx_max*turnFactor,brake(.78f)}) :
              std::min({cap(.38f,config_.vx_back_max),config_.vx_back_max*turnFactor,brake(.38f)});
          const float yLimit=std::min({cap(.50f,config_.vy_max),config_.vy_max*turnFactor,brake(.50f)});
          const Eigen::Vector2f requested = 1.45f * waypoint;
          const float scale=std::max(1.f,std::hypot(requested.x()/xLimit,requested.y()/yLimit));
          desired.head<2>()=requested/scale;
          fastPursuit=fast>.96f && desired.x()>1.25f &&
              std::abs(desired.y())<.45f && std::abs(desired.z())<.55f;
        } else {
          // Preserve the legacy direct-kick walking fallback.
          const float fast=std::clamp((range-1.35f)/1.15f,0.f,1.f);
          const float vx=.72f+fast*(config_.vx_max-.72f);
          const float vy=.46f+fast*(config_.vy_max-.46f);
          desired.x()=std::clamp(waypoint.x(),-.34f,vx);
          desired.y()=std::clamp(waypoint.y(),-vy,vy);
          desired.z()=std::clamp(1.5f*turn,-1.15f,1.15f);
        }
        if (range>.12f && range<.74f && alignment>.90f) {
          // When redirecting a received ball, step around it before
          // advancing. A forward step while still on the wrong side can
          // bump the ball away and hand it back to the original passer.
          const Eigen::Vector2f radial=ball.position/range;
          const float toward=desired.head<2>().dot(radial);
          const float allowed=std::clamp(1.25f*(range-.50f),-.23f,.23f);
          desired.head<2>()-=std::max(0.f,toward-allowed)*radial;
        }
        if (ball.avoidance_side == 2) desired.setZero();
      }
    }
  }
  // The feasible intercept supplies its next pose directly to the walking
  // policy; the ramp would keep driving toward the previous approach target.
  if (stop) {
    desired.setZero();
    for (int i = 0; i < 3; ++i)
      velocity_[i] = approach(velocity_[i], 0.f, dt * (i == 2 ? stop->yaw_deceleration : stop->deceleration));
  } else if (output_.intercept_active) velocity_ = output_.intercept_step;
  else limitVelocity(desired, dt, fastPursuit);
  const bool fast = std::abs(velocity_.x()) >= .075f || std::abs(velocity_.y()) >= .03f ||
                    std::abs(velocity_.z()) >= radians(10);
  if (fast || use_kick || was_kicking_ || output_.intercept_active) last_fast_ = now;
  const float stand_delay = stop ? stop->stand_delay : config_.stand_delay;
  const bool walking = !output_.preparing &&
      (use_kick || output_.intercept_active || velocity_.norm() > 1e-5f || now - last_fast_ < stand_delay);
  // Releasing a completed stop alone must not restart the stepping clock.
  if (stop && !walking) last_fast_ = std::min(last_fast_, now - config_.stand_delay);
  output_.arm_clearance_active = 0;
  const bool armEligible = config_.arm_clearance && !output_.preparing && !output_.visual_active &&
      sensors_.rpy.head<2>().cwiseAbs().maxCoeff() < .30f;
  for (unsigned arm = 0; arm < 2; ++arm) {
    auto& state = arm_state_[arm];
    auto transition = [&](ArmState next) { state = next; arm_state_since_[arm] = now; };
    const bool near = armEligible && walking && fast && (arm_clearance_mask_ & (1u << arm));
    if (!armEligible) {
      if (state == ArmState::back || state == ArmState::hold) transition(ArmState::cooldown);
    } else if (state == ArmState::normal && near) {
      arm_back_since_[arm] = now;
      transition(ArmState::back);
    } else if (state == ArmState::back && !near) {
      transition(ArmState::hold);
    } else if (state == ArmState::hold && near) {
      transition(ArmState::back);
    } else if (state == ArmState::hold && now-arm_state_since_[arm] >= 1.) {
      transition(ArmState::cooldown);
    } else if (state == ArmState::cooldown && now-arm_state_since_[arm] >= .50) {
      transition(ArmState::normal);
    }
    if (!armEligible || (state != ArmState::back && state != ArmState::hold)) continue;
    output_.arm_clearance_active |= 1u << arm;
    const size_t j = 2 + 4*arm;
    const float side = arm == 0 ? 1.f : -1.f;
    // K1 back keyframe: stop arm swing, move the shoulder back and tuck
    // the upper arm. Use smaller elbow rotation for this hardware adapter.
    const float phase = std::clamp(static_cast<float>((now-arm_back_since_[arm])/1.2),0.f,1.f);
    const std::array<float,4> tucked{radians(20), side*radians(-86),
                                     side*radians(52), side*radians(-27)};
    for (size_t k=0;k<tucked.size();++k)
      target[j+k] += phase*(tucked[k]-target[j+k]);
  }
  if (!walking) phase_ = 0.f;
  else if (!output_.walking) {
    // WalkingEngine::isNextLeftPhase chooses from translation, rotation,
    // then support foot. A near kick has a WalkToBall pose even though its
    // network ignores the ordinary velocity command.
    const auto approach=use_kick ? predictBallApproach(ball,config_).target : Eigen::Vector2f::Zero().eval();
    const float side=use_kick?approach.y():desired.y();
    const float turn=use_kick?ball.direction:desired.z();
    bool left;
    if (output_.intercept_active) {
      // Native WalkPhase chooses the initial phase again from the finished
      // step, since toe placement can shrink the lateral component to zero.
      const auto tilt=kinematics_.torso_to_ground.rotation();
      left = std::abs(velocity_.y()) > 1e-5f ? velocity_.y() > 0.f :
          std::abs(velocity_.z()) > 1e-5f ? velocity_.z() > 0.f :
          soleHeight(tilt * feet.left, tilt * feet.left_rotation) >
              soleHeight(tilt * feet.right, tilt * feet.right_rotation);
    } else left = std::abs(side)>.025f ? side>0.f : std::abs(turn)>.035f ? turn>0.f :
         (kinematics_.torso_to_ground.linear()*(feet.left-feet.right)).z()>0.f;
    phase_=left?0.f:.5f;
  }
  if (use_kick) output_.kick_phase=phase_;
  output_.walking = walking;
  if (walking) last_walk_ = now;
  output_.policy = use_kick ? (ball.strong ? PolicyKind::shoot : PolicyKind::pass) : PolicyKind::walk;
  pushHistory();
  if (use_kick) buildKickInput(ball);
  else {
    if (output_.visual_active) {
      // WalkPhase carries its previous perceived ball across both policies.
      const auto range=ball.position.norm();
      old_ball_=range>2.f?(ball.position*(2.f/range)).eval():ball.position;
    }
    buildWalkInput();
  }
  const auto action = policy_.infer(output_.policy, observation_);
  if (!std::all_of(action.begin(), action.end(), [](float x) { return std::isfinite(x); }))
    throw std::runtime_error("policy returned non-finite action");
  for (std::size_t j = 0; j < kLegJoints; ++j) {
    // Native WalkingEngine feeds back nextTarget before MotionEngine
    // clamps the command. Keep that distinction in network inputs too.
    last_target_[j] = target[j+10] = std::clamp(action[j], -2.f, 2.f) + kOffset[j];
  }
  // Preserve the frequency clipping actually used by B-Human at competitions.
  raw_frequency_ = std::clamp(action[12], -.5f, .5f);
  frequency_ = 1.5f + raw_frequency_;
  for (std::size_t j = 0; j < kJoints; ++j) {
    if (j >= 2 && j < 10 && output_.preparing)
      target[j] = initial_[j] + blend * (target[j] - initial_[j]);
    else if (j < 10) target[j] = approach(output_.q[j], target[j], radians(70) * dt);
    output_.q[j] = std::clamp(target[j], config_.lower[j], config_.upper[j]);
  }
  // Interception can block one gait step next to the ball. Preserve the
  // distance hysteresis, but never report a kick model adoption on that step.
  was_kicking_ = use_kick || (output_.intercept_active && visual && was_kicking_);
  return output_;
}

} // namespace bhuman_motion
