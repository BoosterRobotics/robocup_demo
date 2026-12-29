#include "bhuman_motion/fall_recovery.hpp"
#include <stdexcept>

namespace bhuman_motion {
namespace {
constexpr double kBreakUpSeconds = 2.; // GetUpEngine K1 breakUpTime
}

void FallRecovery::fallen(double now) {
  transition(Phase::fallen, Action::none, now);
  fallen_at_ = now;
  attempts_ = maximum_ = 0;
  error_.clear();
}

bool FallRecovery::request(int maximum, double now) {
  if (maximum < 1 || maximum > 10)
    throw std::invalid_argument("get-up requires 1..10 attempts");
  if (running()) return false;
  if (!config_.enabled || phase_ != Phase::fallen)
    throw std::invalid_argument("get-up requires a BHuman-detected fall and enabled recovery");
  maximum_ = maximum;
  transition(Phase::waiting, Action::none, now);
  return true;
}

bool FallRecovery::stable(bool condition, double now) {
  if (!condition) { stable_at_ = 0.; return false; }
  if (stable_at_ == 0.) stable_at_ = now;
  return now - stable_at_ >= config_.stable_time;
}

FallRecovery::Action FallRecovery::failure(const char* reason) {
  fail(reason);
  return Action::fail;
}

FallRecovery::Action FallRecovery::transition(Phase phase, Action action, double now) {
  phase_ = phase;
  phase_at_ = now;
  stable_at_ = 0.;
  return action;
}

FallRecovery::Action FallRecovery::update(const Frame& f, double prepare_seconds) {
  if (!needed() || phase_ == Phase::failed) return Action::none;
  if (!f.in_custom) return failure("recovery_external_mode");
  if (!f.mode_fresh) return failure("recovery_mode_timeout");
  if (canWaitForAuthorization()) {
    if (f.now-phase_at_ > config_.wait_timeout) return failure("recovery_wait_timeout");
    if (phase_ == Phase::fallen) return Action::none; // wait for the brain request
    const double earliest = phase_ == Phase::breaking ? phase_at_ + kBreakUpSeconds : fallen_at_ + config_.fall_wait;
    if (stable(f.permitted && f.sensors_fresh && f.still && f.start_pose_ready && f.now >= earliest, f.now)) {
      if (f.standing) return transition(Phase::settling, Action::settle, f.now);
      if (attempts_ >= maximum_) return failure("recovery_attempts_exhausted");
      ++attempts_;
      return transition(Phase::getting_up, Action::get_up, f.now);
    }
  } else {
    // Waiting in local damping tolerates a heartbeat gap. Once joints are
    // actuating, never keep running or resume a partially executed attempt.
    if (!f.permitted) return failure("recovery_authorization_lost");
    if (!f.sensors_fresh) return failure("recovery_low_state_timeout");
    if (phase_ == Phase::getting_up) {
      if (f.motion == GetUpResult::stood_up && (f.standing || f.handoff_ready))
        return transition(Phase::settling, Action::settle, f.now);
      if (f.motion == GetUpResult::retry || f.now-phase_at_ > config_.getup_timeout) {
        if (attempts_ >= maximum_) return failure("recovery_attempts_exhausted");
        return transition(Phase::breaking, Action::none, f.now);
      }
    } else {
      if (f.lost_standing || f.now-phase_at_ > prepare_seconds + 3.) {
        if (attempts_ >= maximum_) return failure("recovery_custom_not_settled");
        return transition(Phase::breaking, Action::none, f.now);
      }
      if (stable(f.custom_ready && f.still && f.standing, f.now)) return Action::complete;
    }
  }
  return Action::none;
}

void FallRecovery::fail(const std::string& reason) {
  phase_ = Phase::failed;
  stable_at_ = 0.;
  error_ = reason;
}

void FallRecovery::completed() {
  phase_ = Phase::idle;
  stable_at_ = 0.;
  error_.clear();
}

bool FallRecovery::running() const {
  return phase_ == Phase::waiting || phase_ == Phase::getting_up ||
      phase_ == Phase::breaking || phase_ == Phase::settling;
}

bool FallRecovery::canWaitForAuthorization() const {
  return phase_ == Phase::fallen || phase_ == Phase::waiting || phase_ == Phase::breaking;
}

const char* FallRecovery::name() const {
  switch (phase_) {
    case Phase::idle: return "idle";
    case Phase::fallen: return "fallen";
    case Phase::waiting: return "waiting_still";
    case Phase::getting_up: return "bhuman_getup";
    case Phase::breaking: return "break_up";
    case Phase::settling: return "settling";
    case Phase::failed: return "failed";
  }
  return "failed";
}
} // namespace bhuman_motion
