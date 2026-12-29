// K1 GetUpEngine adapter from B-Human 2026. See LICENSE.bhuman.
#pragma once
#include "bhuman_motion/core.hpp"

namespace bhuman_motion {
constexpr std::size_t kFastGetUpInput = 72;
constexpr std::size_t kTimedGetUpInput = 73;
using GetUpInput = std::array<float, kTimedGetUpInput>;

class GetUpPolicy {
 public:
  virtual ~GetUpPolicy() = default;
  virtual Joints inferGetUp(bool fast, const GetUpInput& observation) = 0;
};

struct GetUpCommand {
  Joints q{}, kp{}, kd{}, tau{}; // SDK SERIAL coordinates including calibration
};

class GetUpMotion {
 public:
  GetUpMotion(const Config& config, GetUpPolicy& policy) : config_(config), policy_(policy) {}
  void start(bool fast, double now, const Sensors& sensors, const Kinematics& kinematics);
  // Called only with fresh sensors and authorization. The runner owns the mode,
  // retries, and settling; this class only runs a single B-Human attempt.
  GetUpResult update(double now, const Sensors& sensors, const Kinematics& kinematics,
                     bool standing, bool timed_handoff_ready = false);
  void resumeAfterFeedbackGap(double duration, double now) { start_ += duration; next_inference_ = now; }
  GetUpCommand command(const Sensors& sensors) const;
  const char* name() const;
  const char* retryReason() const { return retry_reason_; }

 private:
  enum class Stage { idle, fast, align, timed };
  const Config& config_;
  GetUpPolicy& policy_;
  Stage stage_ = Stage::idle;
  Joints target_{}, start_angles_{}, last_action_{}, measured_{}, velocity_{};
  double start_ = 0., last_sensor_ = 0., next_inference_ = 0.;
  const char* retry_reason_ = "";
  bool front_ = false, side_ = false, allow_break_ = false;
  Eigen::Vector2f min_tilt_, max_tilt_, closest_tilt_;
};
} // namespace bhuman_motion
