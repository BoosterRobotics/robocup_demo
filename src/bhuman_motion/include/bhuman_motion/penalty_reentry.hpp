#pragma once

#include <cstdint>
#include <string>

namespace bhuman_motion {

struct ReentryConfig {
  bool enabled = true;
  double stable_time = .5, game_timeout = 1.;
};

// A penalty creates one ticket for the previously controlling brain. A fresh
// Stand -> stable Walk sequence starts automatic Custom/localization, even
// while penalized. Only a fresh penalty release unlocks body movement.
class PenaltyReentry {
 public:
  enum class Phase { idle, penalized, waiting, arming, settling, localizing, waiting_release, failed };
  enum class Action { none, arm, localize, strategy, release };
  struct Frame {
    double now = 0., handoff_timeout = 7.;
    bool game_fresh = false, recovery_busy = false, factory_standing = false;
    bool custom_ready = false, mode_fresh = false;
    int mode = -1;
  };
  explicit PenaltyReentry(ReentryConfig config) : config_(config) {}
  void qualify(const std::string& session, double now);
  bool heartbeat(const std::string& session, uint64_t sequence, double received,
                 bool penalized, bool allowed, bool localized = false);
  Action update(const Frame& frame, double heartbeat_timeout);
  void fail(const std::string& reason);
  void cancel(const std::string& reason);
  bool pending() const { return phase_ != Phase::idle && phase_ != Phase::failed; }
  bool takingControl() const { return phase_ == Phase::arming || phase_ == Phase::settling; }
  bool engaged() const { return takingControl() || phase_ == Phase::localizing || phase_ == Phase::waiting_release; }
  bool ready() const { return ready_; }
  bool penalized() const { return penalized_; }
  Phase phase() const { return phase_; }
  const char* name() const;
  const std::string& session() const { return session_; }
  const std::string& reason() const { return reason_; }

 private:
  ReentryConfig config_;
  Phase phase_ = Phase::idle;
  std::string qualified_, session_, reason_;
  double qualified_at_ = 0., last_ = 0., stable_at_ = 0., arm_at_ = 0.;
  uint64_t sequence_ = 0;
  bool penalized_ = false, allowed_ = false, ready_ = false, stand_seen_ = false, localized_ = false;
};
} // namespace bhuman_motion
