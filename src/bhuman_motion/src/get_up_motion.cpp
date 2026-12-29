// Derived from GetUpEngine and BoosterProvider in B-Human Code Release 2026.
// Copyright (c) 2026 B-Human. See LICENSE.bhuman.
#include "bhuman_motion/get_up_motion.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bhuman_motion {
namespace {
constexpr float rad(float degrees) { return degrees * kPi / 180.f; }
constexpr Joints kFastOffset = {0,0, 0,-1.4f,-.4f,0, 0,1.4f,.4f,0,
                                -.2f,0,0,.4f,-.2f,0, -.2f,0,0,.4f,-.2f,0};
constexpr Joints kTimedOffset = {0,0, 0,0,0,0, 0,0,0,0,
                                 -.2f,0,0,.4f,-.25f,0, -.2f,0,0,.4f,-.25f,0};
// Low stiffness mapping in Default/K1/motorParameters.cfg, without waist yaw.
constexpr Joints kFastP = {10,10, 10,10,10,10, 10,10,10,10,
                           50,50,50,50,25,25, 50,50,50,50,25,25};
constexpr Joints kFastD = {1.2f,1.2f, 1,1,1,1, 1,1,1,1, 4,4,4,4,2,2, 4,4,4,4,2,2};
constexpr Joints kFastMaxTorque = {7,7, 14,14,14,14, 14,14,14,14,
                                   40,50,36,56,36,36, 40,50,36,56,36,36};
// K1 getUpEngine.cfg, SDK SERIAL order. Times below are in seconds.
constexpr Joints kFront1 = {0,-20, 0,-40,0,0, 0,40,0,0, -50,20,0,0,0,0, 50,-20,0,0,0,0};
constexpr Joints kFront2 = {0,-20, 0,-83,0,0, 0,83,0,0, -40,10,0,20,0,0, -40,-10,0,20,0,0};
constexpr Joints kBack1 = {0,20, 0,-40,0,0, 0,40,0,0, -60,20,0,0,0,0, 60,-20,0,0,0,0};
constexpr Joints kBack2 = {0,20, 0,-83,0,0, 0,83,0,0, -40,10,0,20,0,0, 40,-10,0,20,0,0};
constexpr Joints kNormal = {0,0, 0,-83,0,0, 0,83,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0};
struct TiltRange { float time, roll, pitch_min, pitch_max; };
constexpr std::array<TiltRange, 7> kFront = {{{1,40,70,130}, {2,40,70,140}, {2.5f,40,70,120},
    {3.5f,40,50,110}, {4,30,20,70}, {4.25f,20,0,60}, {5.25f,20,-30,45}}};
constexpr std::array<TiltRange, 7> kBack = {{{1,40,-110,-70}, {2.5f,40,-110,-70}, {3,40,-110,-70},
    {3.5f,40,-150,-90}, {4.25f,40,-150,-100}, {5,30,-120,-50}, {6,20,-30,30}}};
constexpr double kSpeedFactor = 1.5;

Eigen::Vector2f tiltAngles(const Kinematics& kinematics) {
  // InertialDataProvider uses the yaw-free angle-axis vector, not Euler roll
  // and pitch. This also keeps the sign on the far side of 90 degrees.
  const Eigen::AngleAxisf tilt(kinematics.torso_to_ground.rotation());
  return tilt.axis().head<2>() * tilt.angle();
}

bool outsideReference(const std::array<TiltRange, 7>& profile, float time, const Eigen::Vector2f& tilt) {
  if (time <= profile.front().time) return false;
  for (std::size_t i = 1; i < profile.size(); ++i) {
    if (time > profile[i].time && i+1 < profile.size()) continue;
    const auto& a = profile[i-1];
    const auto& b = profile[i];
    const float ratio = std::clamp((time-a.time)/(b.time-a.time), 0.f, 1.f);
    const auto blend = [ratio](float x, float y) { return rad(x+(y-x)*ratio); };
    return std::abs(tilt.x()) > blend(a.roll,b.roll) ||
        tilt.y() < blend(a.pitch_min,b.pitch_min) || tilt.y() > blend(a.pitch_max,b.pitch_max);
  }
  return true;
}
} // namespace

void GetUpMotion::start(bool fast, double now, const Sensors& sensors, const Kinematics& kinematics) {
  stage_ = fast ? Stage::fast : Stage::align;
  retry_reason_ = "";
  start_ = next_inference_ = now;
  last_sensor_ = sensors.time;
  for (std::size_t j = 0; j < kJoints; ++j)
    target_[j] = start_angles_[j] = measured_[j] = sensors.q[j]-config_.calibration[j];
  velocity_ = sensors.dq;
  last_action_.fill(0.f);
  const auto tilt = tiltAngles(kinematics);
  side_ = std::abs(tilt.x()) >= rad(40);
  front_ = tilt.y() > (fast ? 0.f : rad(30));
  min_tilt_.setConstant(-rad(20));
  max_tilt_.setConstant(rad(20));
  closest_tilt_.setZero();
  allow_break_ = false;
}

GetUpResult GetUpMotion::update(double now, const Sensors& sensors, const Kinematics& kinematics,
                               bool standing, bool timed_handoff_ready) {
  const auto tilt = tiltAngles(kinematics);
  if (sensors.time > last_sensor_) {
    const double frames = std::max(1., std::floor((sensors.time-last_sensor_)/.002));
    for (std::size_t j = 0; j < kJoints; ++j) {
      const float measured = sensors.q[j]-config_.calibration[j];
      velocity_[j] = frames > 2.5 ? sensors.dq[j] : (measured-measured_[j])*500.f/static_cast<float>(frames);
      measured_[j] = measured;
    }
    last_sensor_ = sensors.time;
  }
  if (stage_ == Stage::align) {
    const double elapsed = now-start_;
    const auto& first = side_ ? (front_ ? kFront1 : kBack1) : kNormal;
    const auto& second = side_ ? (front_ ? kFront2 : kBack2) : kNormal;
    for (std::size_t j = 0; j < kJoints; ++j) {
      const bool second_pose = side_ && elapsed >= .5;
      const float ratio = static_cast<float>(std::clamp(side_ ? 2.*elapsed-(second_pose ? 1. : 0.) : elapsed, 0., 1.));
      const float from = second_pose ? rad(first[j]) : start_angles_[j];
      const float to = rad(second_pose ? second[j] : first[j]);
      target_[j] = std::clamp(from+(to-from)*ratio, config_.lower[j], config_.upper[j]);
    }
    if (elapsed >= 1.) {
      stage_ = Stage::timed;
      start_ = next_inference_ = now;
      front_ = tilt.y() > 0.f;
    }
    return GetUpResult::running;
  }

  const bool fast = stage_ == Stage::fast;
  const auto& profile = front_ ? kFront : kBack;
  const float executed = static_cast<float>((now-start_)*kSpeedFactor);
  const float phase = std::clamp(executed/profile.back().time, 0.f, 1.f);
  if (standing && (fast || phase >= .95f)) return GetUpResult::stood_up;
  if (!fast && phase >= 1.f && timed_handoff_ready) return GetUpResult::stood_up;
  if (fast) {
    min_tilt_ = min_tilt_.cwiseMin(tilt);
    max_tilt_ = max_tilt_.cwiseMax(tilt);
    if (!allow_break_ && (front_ ? max_tilt_.y()-tilt.y() : tilt.y()-min_tilt_.y()) > rad(20)) {
      allow_break_ = true;
      closest_tilt_ = tilt;
    }
    if (allow_break_) {
      closest_tilt_.x() = std::copysign(std::min(std::abs(tilt.x()), std::abs(closest_tilt_.x())), tilt.x());
      closest_tilt_.y() = front_ ? std::max(0.f, std::min(tilt.y(), closest_tilt_.y()))
                                 : std::min(0.f, std::max(tilt.y(), closest_tilt_.y()));
    }
    if (allow_break_ && (tilt-closest_tilt_).cwiseAbs().maxCoeff() > rad(20)) retry_reason_ = "fast_tilt_regressed";
    else if (executed > 1.5f && tilt.cwiseAbs().maxCoeff() > rad(45) &&
             kinematics.head_to_ground.translation().z() < config_.recovery.min_height) retry_reason_ = "fast_head_too_low";
    else if (executed > 3.f) retry_reason_ = "fast_timeout";
  } else if (outsideReference(profile, executed, tilt)) retry_reason_ = "timed_tilt_outside_reference";
  if (*retry_reason_) return GetUpResult::retry;
  if (now < next_inference_) return GetUpResult::running;
  next_inference_ = now + .02; // Both B-Human networks were trained at 50 Hz.

  const Joints& offsets = fast ? kFastOffset : kTimedOffset;
  const Eigen::Vector3f gravity = -kinematics.torso_to_ground.rotation().row(2).transpose();
  GetUpInput input{};
  std::size_t i = 0;
  const auto append = [&](const Eigen::Vector3f& v) { for (int axis = 0; axis < 3; ++axis) input[i++] = v[axis]; };
  append(fast ? sensors.gyro : gravity);
  append(fast ? gravity : sensors.gyro);
  if (!fast) input[i++] = phase;
  Joints clipped{};
  for (std::size_t j = 0; j < kJoints; ++j) {
    clipped[j] = std::clamp(measured_[j], config_.lower[j], config_.upper[j]);
    input[i++] = clipped[j]-offsets[j];
  }
  for (float v : velocity_) input[i++] = v*.1f;
  for (std::size_t j = 0; j < kJoints; ++j) input[i++] = fast ? last_action_[j] : target_[j]-offsets[j];
  const Joints action = policy_.inferGetUp(fast, input);
  for (std::size_t j = 0; j < kJoints; ++j) {
    if (!std::isfinite(action[j])) throw std::runtime_error("non-finite K1 get-up action");
    last_action_[j] = std::clamp(action[j], -3.f, 3.f);
    const float next = last_action_[j]+(fast ? clipped[j] : offsets[j]);
    // Fast body targets are virtual targets for capped torque, like BoosterProvider.
    target_[j] = fast && j > 1 ? next : std::clamp(next, config_.lower[j], config_.upper[j]);
  }
  return GetUpResult::running;
}

GetUpCommand GetUpMotion::command(const Sensors& sensors) const {
  GetUpCommand output;
  const bool fast = stage_ == Stage::fast;
  for (std::size_t j = 0; j < kJoints; ++j) {
    const float raw_target = target_[j]+config_.calibration[j];
    if (fast && j > 1) {
      output.q[j] = sensors.q[j];
      output.kd[j] = kFastD[j];
      output.tau[j] = std::clamp((raw_target-sensors.q[j])*kFastP[j], -kFastMaxTorque[j], kFastMaxTorque[j]);
    } else {
      const float stiffness = stage_ == Stage::timed && (j == 14 || j == 20) ? .5f : 1.f;
      output.q[j] = raw_target;
      output.kp[j] = (fast ? kFastP[j] : config_.kp[j])*stiffness;
      output.kd[j] = (fast ? kFastD[j] : config_.kd[j])*stiffness;
      if (j == 1) output.tau[j] = std::clamp((raw_target-rad(43))*.5f*output.kp[j], 0.f, 7.f*stiffness);
    }
  }
  return output;
}

const char* GetUpMotion::name() const {
  switch (stage_) {
    case Stage::fast: return "fast";
    case Stage::align: return "align";
    case Stage::timed: return "timed";
    default: return "idle";
  }
}
} // namespace bhuman_motion
