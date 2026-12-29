// K1 interception, adapted from B-Human's InterceptBallProvider (LICENSE.bhuman).
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>

namespace bhuman_motion::intercept_step {

// WalkPhase limits in the learned K1 policy's SI command units. Keep the
// first four separate from the native polygon shape and step-to-step bounds.
struct Limits {
  float forward = 2.f, backward = 1.f, lateral = 1.5f, rotation = 2.0943951f;
  float forwardAtMaxSide = 1.f, sideAtMaxForward = .5f;
  float forwardAcceleration = .06f, forwardDeceleration = .02f;
  float minimumForwardStep = .02f;
  float wrongSwingLimit = 1.f, preventOutwardBefore = 0.f;
};

struct Step {
  bool valid = false;
  Eigen::Vector2f translation = Eigen::Vector2f::Zero();
  float rotation = 0.f;
  float contact_time = 0.f;
  Eigen::Vector2f contact = Eigen::Vector2f::Zero();
};

inline constexpr float kInterceptX = .05f; // ahead of the midpoint of the two sole origins
inline constexpr float kHipY = .096f, kFootLength = .118f, kToeYInset = .010f;

namespace detail {
inline float unit(float value) { return std::clamp(value, 0.f, 1.f); }

// The x/y slabs produce the first and last intersections along the line.
inline bool interceptRectangle(const Eigen::Vector2f& position, const Eigen::Vector2f& direction,
                               Eigen::Vector2f& entry, Eigen::Vector2f& exit) {
  const Eigen::Vector2f low(0.f, -kHipY), high(kInterceptX, kHipY);
  float begin = -std::numeric_limits<float>::infinity(), end = -begin;
  for (int i = 0; i < 2; ++i) {
    if (std::abs(direction[i]) <= 1e-7f) {
      if (position[i] < low[i] || position[i] > high[i]) return false;
    } else {
      const float a = (low[i] - position[i]) / direction[i];
      const float b = (high[i] - position[i]) / direction[i];
      begin = std::max(begin, std::min(a, b));
      end = std::min(end, std::max(a, b));
    }
  }
  if (begin > end) return false;
  entry = position + begin * direction;
  exit = position + end * direction;
  return true;
}

// Match the native octagonal envelope at zero commanded rotation. The
// special fast limits on x and the measured last command are asymmetric.
inline void clipTranslation(Eigen::Vector2f& step, const Limits& limits,
                            const Eigen::Vector2f& previous) {
  float forward = limits.forwardAcceleration, backward = -limits.forwardAcceleration;
  if (previous.x() > 0.f) {
    forward = previous.x() + limits.forwardAcceleration;
    backward = std::max(0.f, previous.x() - limits.forwardDeceleration);
  } else if (previous.x() < 0.f) {
    forward = std::min(0.f, previous.x() + limits.forwardDeceleration);
    backward = previous.x() - limits.forwardAcceleration;
  }
  const float maxForward = std::min(limits.forward, std::max(limits.minimumForwardStep, forward));
  const float maxBackward = std::min(limits.backward, std::max(limits.minimumForwardStep, -backward));
  const float maxSide = limits.lateral;
  step.y() = std::clamp(step.y(), -maxSide, maxSide);
  const float sideAtEnd = std::min(maxSide, limits.sideAtMaxForward);
  const float bevel = maxSide > sideAtEnd ?
      unit((std::abs(step.y()) - sideAtEnd) / (maxSide - sideAtEnd)) : 0.f;
  const float sideForward = std::min(limits.forwardAtMaxSide, limits.forward);
  const float sideBackward = std::min(limits.forwardAtMaxSide, limits.backward);
  const float front = std::min(maxForward, limits.forward + bevel * (sideForward - limits.forward));
  const float back = std::min(maxBackward, limits.backward + bevel * (sideBackward - limits.backward));
  step.x() = std::clamp(step.x(), -back, front);
}
}  // namespace detail

// All points are relative to the current ground frame (both sole origins'
// midpoint); transform the cognition estimate into this frame only once.
// fallbackDirection is the predicted end/axis point minus the observed ball,
// used only when the observed velocity is effectively zero (native 1 mm/s).
// Previous lateral odometry is relevant only to the optional final-step clip.
inline Step plan(const Eigen::Vector2f& ball, const Eigen::Vector2f& velocity, float deceleration,
                 bool leftSwing, const Limits& limits = {},
                 const Eigen::Vector2f& previousStep = Eigen::Vector2f::Zero(),
                 const Eigen::Vector2f& previousOdometry = Eigen::Vector2f::Zero(),
                 const Eigen::Vector2f& fallbackDirection = Eigen::Vector2f::Zero()) {
  Step result;
  if (!ball.allFinite() || !velocity.allFinite() || !previousStep.allFinite() ||
      !previousOdometry.allFinite() || !std::isfinite(deceleration) || deceleration <= 0.f ||
      !(limits.forward > 0.f && limits.backward > 0.f && limits.lateral > 0.f && limits.rotation > 0.f)) return result;
  Eigen::Vector2f ray = velocity;
  float speed = ray.norm();
  if (speed < .001f) {
    if (!fallbackDirection.allFinite() || fallbackDirection.squaredNorm() < 1e-10f) return result;
    speed = std::sqrt(2.f * deceleration * fallbackDirection.norm());
    ray = fallbackDirection.normalized();
  } else ray /= speed;

  const Eigen::Vector2f toe(kInterceptX, 0.f);
  const float closestAlong = (toe - ball).dot(ray);
  Eigen::Vector2f contact = ball;
  if (closestAlong > 0.f) {
    contact += closestAlong * ray;
    Eigen::Vector2f entry, exit, alternate;
    bool hasAlternate = false, inRectangle = false;
    if (detail::interceptRectangle(ball, ray, entry, exit) && std::abs(entry.x() - exit.x()) > 1e-6f) {
      // Use the point with x closest to zero so no extra forward step is needed.
      alternate = entry + detail::unit(-entry.x() / (exit.x() - entry.x())) * (exit - entry);
      hasAlternate = inRectangle = true;
    } else if (std::abs(ray.y()) > 1e-7f) {
      const float hip = ball.y() < 0.f ? -kHipY : kHipY;
      alternate = ball + ((hip - ball.y()) / ray.y()) * ray;
      hasAlternate = true;
    }
    if (hasAlternate) {
      const Eigen::Vector2f toePose = contact - toe;
      const Eigen::Vector2f alternatePose = inRectangle ? alternate : (alternate - toe).eval();
      const Eigen::Vector2f segment = alternatePose - toePose;
      if (std::abs(segment.x()) > 1e-6f && segment.squaredNorm() > 1e-10f) {
        const float blend = detail::unit(-toePose.dot(segment) / segment.squaredNorm());
        result.translation = toePose + blend * segment;
        contact += blend * (alternate - contact);
      } else result.translation = toePose;
    } else result.translation = contact - toe;
  } else result.translation = contact - toe;

  result.contact = contact;
  const float distance = (contact - ball).norm();
  const float disc = speed * speed - 2.f * deceleration * distance;
  result.contact_time = disc >= 0.f ? 2.f * distance / (speed + std::sqrt(disc)) : speed / deceleration;
  if (result.contact_time < 1.f) {
    // Tip contact instead of travelling all the way to a ball line that
    // would then pass between the feet. For diagonal balls, project the toe.
    const float shift = std::clamp(kFootLength * ray.y(), -.040f, .040f);
    const float scale = detail::unit((1.f - result.contact_time) / .5f);
    const float lo = scale * (-kHipY + kToeYInset) + std::max(shift, 0.f);
    const float hi = scale * (kHipY - kToeYInset) + std::min(shift, 0.f);
    // B-Human Rangef::limit checks the minimum first, including when
    // the oblique toe shift crosses the endpoints late in the 1 s blend.
    const float y = result.translation.y();
    const float reduction = y < lo ? lo : y > hi ? hi : y;
    if (reduction * result.translation.y() > 0.f) result.translation.y() -= reduction;
  }
  if (result.contact_time < limits.preventOutwardBefore && leftSwing == (result.translation.y() > 0.f)) {
    const float low = std::min({0.f, previousOdometry.y(), previousStep.y()});
    const float high = std::max({0.f, previousOdometry.y(), previousStep.y()});
    result.translation.y() = std::clamp(result.translation.y(), low, high);
  }
  result.translation.y() *= 2.5f; // RL walk lateral gain used by the native block
  detail::clipTranslation(result.translation, limits, previousStep);
  if (leftSwing == (result.translation.y() < 0.f)) {
    const float cap = std::max(0.f, limits.wrongSwingLimit);
    result.translation.y() = std::clamp(result.translation.y(), -cap, cap);
  }
  if (result.contact_time < 1.f) result.translation.x() = std::clamp(result.translation.x(), -.10f, .10f);

  constexpr float maxBallRollAngle = 2.6179939f, rotationStep = .6981317f;
  const float ballAngle = std::atan2(ray.y(), ray.x());
  if (std::abs(ballAngle) < maxBallRollAngle) {
    // Turn to make sideways translation easier when the ball rolls across us.
    const float turn = std::min(rotationStep, limits.rotation);
    result.rotation = ballAngle < 0.f ? turn : -turn;
  }
  result.valid = result.translation.allFinite() && result.contact.allFinite() && std::isfinite(result.contact_time);
  return result;
}
}  // namespace bhuman_motion::intercept_step
