#pragma once

#include <string>

namespace bhuman_motion {

struct RecoveryConfig {
  bool enabled = true;
  // BHuman K1 RestrictiveFallEngine: waitAfterFalling / transitionDelay /
  // maxGyroToStartGetUp / uprightThreshold. Height from GetUpEngine.
  double fall_wait = 2., stable_time = .5, gyro_limit = .261799388;
  double upright_angle = .34906585, min_height = .43;
  // Bound waiting for permission/stillness and each local get-up attempt.
  double wait_timeout = 30., getup_timeout = 8.;
  double heartbeat_grace = 3., authorization_stable = .5;
  double external_game_timeout = 4.0;
};

// A timed network can finish in a shallow squat. Allow it to hand off to
// the zero-speed stand policy near its terminal pose, without declaring the
// robot ready for strategy or relaxing the full standing gate.
inline bool timedStandHandoff(const RecoveryConfig& c, float tilt, float hip, float head, bool still) {
  return still && tilt <= .20f && hip >= c.min_height-.012 &&
      head >= c.min_height+.3249-.012;
}

// Caller only feeds heartbeats matching the current owner session AND lease.
// No message, one fresh message, or stale game authorization cannot resume a
// paused recovery. Phase deadlines remain independent of this grace period.
class RecoveryAuthorization {
 public:
  void reset(double now) { start_ = now; last_ = stable_ = 0.; allowed_ = false; }
  void revoke() { allowed_ = false; stable_ = 0.; } // a late deny never refreshes liveness
  void heartbeat(double now, bool allowed, double timeout) {
    if (now <= last_) return;
    if (!allowed || !allowed_ || last_ == 0. || now-last_ > timeout)
      stable_ = allowed ? now : 0.;
    last_ = now; allowed_ = allowed;
  }
  bool permitted(double now, double timeout, double duration) const {
    return allowed_ && last_ > 0. && now-last_ <= timeout && stable_ > 0. && now-stable_ >= duration;
  }
  bool expired(double now, double grace) const { return now-(last_ > 0. ? last_ : start_) > grace; }
  double last() const { return last_; }
 private:
  double start_ = 0., last_ = 0., stable_ = 0.;
  bool allowed_ = false;
};

enum class GetUpResult { running, stood_up, retry };

// Transport-free coordinator for recovery while BHuman still owns Custom.
class FallRecovery {
 public:
  enum class Phase { idle, fallen, waiting, getting_up, breaking, settling, failed };
  enum class Action { none, get_up, settle, complete, fail };
  struct Frame {
    double now = 0.;
    bool mode_fresh = false, in_custom = false;
    bool sensors_fresh = false, still = false, standing = false;
    bool permitted = false, custom_ready = false, start_pose_ready = true;
    bool handoff_ready = false, lost_standing = false;
    GetUpResult motion = GetUpResult::running;
  };

  explicit FallRecovery(RecoveryConfig config) : config_(config) {}
  void fallen(double now);
  bool request(int maximum, double now);
  Action update(const Frame& frame, double prepare_seconds);
  void fail(const std::string& reason);
  void completed();
  bool running() const;
  bool canWaitForAuthorization() const;
  bool needed() const { return phase_ != Phase::idle; }
  Phase phase() const { return phase_; }
  const char* name() const;
  int attempts() const { return attempts_; }
  int maximum() const { return maximum_; }
  const std::string& error() const { return error_; }

 private:
  bool stable(bool condition, double now);
  Action failure(const char* reason);
  Action transition(Phase phase, Action action, double now);
  RecoveryConfig config_;
  Phase phase_ = Phase::idle;
  double fallen_at_ = 0., phase_at_ = 0., stable_at_ = 0.;
  int attempts_ = 0, maximum_ = 0;
  std::string error_;
};
} // namespace bhuman_motion
