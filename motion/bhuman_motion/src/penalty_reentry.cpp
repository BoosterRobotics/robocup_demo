#include "bhuman_motion/penalty_reentry.hpp"

namespace bhuman_motion {
void PenaltyReentry::qualify(const std::string& session, double now) {
  if (!config_.enabled || session.empty() || pending() || phase_ == Phase::failed) return;
  if (qualified_ != session) { sequence_ = 0; last_ = 0.; }
  qualified_ = session;
  qualified_at_ = now;
}

bool PenaltyReentry::heartbeat(const std::string& session, uint64_t sequence, double received,
                              bool penalized, bool allowed, bool localized) {
  if (!config_.enabled || phase_ == Phase::failed || session.empty()) return false;
  if (pending() ? session != session_ : (session != qualified_ || received-qualified_at_ > 2.)) return false;
  if (!sequence || sequence <= sequence_ || received <= last_) return false;
  sequence_ = sequence;
  last_ = received;
  penalized_ = penalized;
  allowed_ = allowed;
  if (phase_ == Phase::idle && penalized) {
    session_ = session;
    phase_ = Phase::penalized;
    reason_ = "penalized";
    stand_seen_ = localized_ = false;
  }
  if (phase_ == Phase::localizing && localized) localized_ = true;
  return true;
}

PenaltyReentry::Action PenaltyReentry::update(const Frame& f, double heartbeat_timeout) {
  ready_ = false;
  if (!pending()) return Action::none;
  if (last_ <= 0. || f.now-last_ > heartbeat_timeout || !f.game_fresh) {
    if (engaged()) fail("reentry_authorization_lost");
    else cancel("reentry_authorization_lost");
    return Action::none;
  }
  if (f.recovery_busy) {
    cancel("fall_recovery_has_priority");
    return Action::none;
  }
  if (!allowed_) {
    if (engaged()) fail("reentry_authorization_revoked");
    else { stable_at_ = 0.; reason_ = "game_not_permitted"; }
    return Action::none;
  }
  if (takingControl()) {
    if (f.now-arm_at_ > f.handoff_timeout) { fail("reentry_custom_timeout"); return Action::none; }
    if (!f.custom_ready) { stable_at_ = 0.; return Action::none; }
    phase_ = Phase::settling;
    if (stable_at_ == 0.) stable_at_ = f.now;
    if (f.now-stable_at_ >= config_.stable_time) {
      phase_ = Phase::localizing;
      reason_ = "localizing_at_sideline";
      return Action::localize;
    }
    return Action::none;
  }
  if (phase_ == Phase::localizing) {
    if (localized_ && f.custom_ready) {
      phase_ = Phase::waiting_release;
      reason_ = "localized_waiting_for_penalty_release";
      return Action::strategy;
    }
    return Action::none;
  }
  if (phase_ == Phase::waiting_release) {
    if (!penalized_ && f.custom_ready) {
      cancel("penalty_released");
      return Action::release;
    }
    return Action::none;
  }
  if (f.mode_fresh && f.mode == 1) {
    stand_seen_ = true;
    phase_ = Phase::waiting;
  }
  if (!stand_seen_ || !f.factory_standing) {
    stable_at_ = 0.;
    reason_ = !stand_seen_ ? "waiting_for_back_Stand" : "factory_not_standing";
    return Action::none;
  }
  if (stable_at_ == 0.) stable_at_ = f.now;
  ready_ = f.now-stable_at_ >= config_.stable_time;
  if (ready_) {
    phase_ = Phase::arming;
    arm_at_ = f.now;
    stable_at_ = 0.;
    reason_ = "stable_Walk_requesting_Custom";
    return Action::arm;
  }
  reason_ = "waiting_for_stable_stand";
  return Action::none;
}

void PenaltyReentry::fail(const std::string& reason) {
  phase_ = Phase::failed;
  qualified_.clear();
  ready_ = false;
  reason_ = reason;
}

void PenaltyReentry::cancel(const std::string& reason) {
  phase_ = Phase::idle;
  qualified_.clear(); session_.clear();
  qualified_at_ = last_ = stable_at_ = arm_at_ = 0.;
  sequence_ = 0;
  ready_ = stand_seen_ = localized_ = false;
  reason_ = reason;
}

const char* PenaltyReentry::name() const {
  switch (phase_) {
    case Phase::idle: return "idle";
    case Phase::penalized: return "penalized";
    case Phase::waiting: return "waiting_walk";
    case Phase::arming: return "arming";
    case Phase::settling: return "settling";
    case Phase::localizing: return "localizing";
    case Phase::waiting_release: return "waiting_penalty_release";
    case Phase::failed: return "failed";
  }
  return "failed";
}
} // namespace bhuman_motion
