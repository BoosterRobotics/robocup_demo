#pragma once

#include <string>

namespace bhuman_motion {
// A previously authorized strategy may resume only after a NEW factory Walk
// selection (some K1 firmware reports Walk as Soccer, mode 4).
// Damping/Prepare are observations, never takeover permissions.
class WalkResume {
 public:
  void authorize(const std::string& session, int observed_mode = 3) {
    session_ = session;
    last_mode_ = observed_mode;
    walk_until_ = 0.;
  }
  void clear() { session_.clear(); last_mode_ = -1; walk_until_ = 0.; }
  const std::string& session() const { return session_; }
  void observe(int mode, bool fresh, double now, double timeout) {
    if (session_.empty() || !fresh) return;
    if (mode < 0 || mode > 4) { clear(); return; }
    if (mode != last_mode_) {
      walk_until_ = mode == 2 || mode == 4 ? now + timeout : 0.;
      last_mode_ = mode;
    }
  }
  bool requested(double now) const { return (last_mode_ == 2 || last_mode_ == 4) && now < walk_until_; }
  void consume() { walk_until_ = 0.; } // one attempt per Walk entry

 private:
  std::string session_;
  int last_mode_ = -1;
  double walk_until_ = 0.;
};
} // namespace bhuman_motion
