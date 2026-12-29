#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <utility>

namespace bhuman_motion {

struct SensorGapEvent {
  const char* event; // start, ongoing, recovered, interrupted
  uint64_t episode;
  int64_t recorded_ns, last_valid_ns, threshold_crossed_ns;
  double gap_ms, over_threshold_ms;
  bool controlling_at_start;
};

// All calls are serialized by the runtime input mutex. Durations use monotonic
// time; wall timestamps are labels only. No filesystem IO runs on the control thread.
class SensorGaps {
 public:
  explicit SensorGaps(double threshold) : threshold_(threshold) {}

  void valid(double now, int64_t wall) {
    if (last_valid_ > 0. && now <= last_valid_) return;
    check(now, wall); // catches a gap even if the main loop did not observe it
    if (open_) {
      emit("recovered", now, wall);
      last_gap_ms_ = (now - last_valid_) * 1000.;
      open_ = false;
    }
    last_valid_ = now;
    last_valid_wall_ = wall;
  }

  void poll(double now, int64_t wall, bool controlling) {
    controlling_ = controlling;
    check(now, wall);
    if (open_ && now - last_report_ >= 1.) emit("ongoing", now, wall);
  }

  void finish(double now, int64_t wall) {
    check(now, wall);
    if (open_) { emit("interrupted", now, wall); open_ = false; }
  }

  std::deque<SensorGapEvent> drain() {
    std::deque<SensorGapEvent> result;
    result.swap(events_);
    return result;
  }
  uint64_t count() const { return count_; }
  uint64_t dropped() const { return dropped_; }
  bool open() const { return open_; }
  double lastGapMs() const { return last_gap_ms_; }
  double maxGapMs() const { return max_gap_ms_; }

 private:
  void check(double now, int64_t wall) {
    if (last_valid_ <= 0. || now - last_valid_ <= threshold_) return;
    max_gap_ms_ = std::max(max_gap_ms_, (now - last_valid_) * 1000.);
    if (open_) return;
    ++count_;
    open_ = true;
    controlling_at_start_ = controlling_;
    emit("start", now, wall);
  }
  void emit(const char* event, double now, int64_t wall) {
    if (events_.size() >= 256) { events_.pop_front(); ++dropped_; }
    const double elapsed = std::max(0., now - last_valid_);
    events_.push_back({event, count_, wall, last_valid_wall_,
        last_valid_wall_ + static_cast<int64_t>(threshold_ * 1e9),
        elapsed * 1000., std::max(0., elapsed - threshold_) * 1000., controlling_at_start_});
    last_report_ = now;
  }
  double threshold_, last_valid_ = 0., last_report_ = 0.;
  double last_gap_ms_ = 0., max_gap_ms_ = 0.;
  int64_t last_valid_wall_ = 0;
  uint64_t count_ = 0, dropped_ = 0;
  bool open_ = false, controlling_ = false, controlling_at_start_ = false;
  std::deque<SensorGapEvent> events_;
};
} // namespace bhuman_motion
