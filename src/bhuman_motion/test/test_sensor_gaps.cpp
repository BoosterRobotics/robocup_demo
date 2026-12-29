#include "bhuman_motion/sensor_gaps.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

void require(bool condition, const char* detail) {
  if (!condition) throw std::runtime_error(detail);
}
int main() {
  try {
    bhuman_motion::SensorGaps gaps(.05);
    gaps.poll(1., 1000000000, false);
    require(gaps.count() == 0, "startup without a first sample is not counted as a feedback gap");
    gaps.valid(2., 2000000000);
    gaps.poll(2.049, 2049000000, true);
    require(gaps.count() == 0, "below threshold");
    gaps.poll(2.051, 2051000000, true);
    gaps.poll(2.07, 2070000000, true);
    auto events = gaps.drain();
    require(events.size() == 1 && gaps.count() == 1 && gaps.open(), "one start per continuous gap");
    require(events[0].controlling_at_start && events[0].threshold_crossed_ns == 2050000000,
            "record control context and exact threshold crossing");
    gaps.poll(3.1, 3100000000, false);
    events = gaps.drain();
    require(events.size() == 1 && std::string(events[0].event) == "ongoing", "long gaps produce periodic duration");
    gaps.valid(3.2, 3200000000);
    events = gaps.drain();
    require(events.size() == 1 && std::string(events[0].event) == "recovered", "recovery closes gap");
    require(std::abs(events[0].gap_ms - 1200.) < 1e-6 &&
            std::abs(events[0].over_threshold_ms - 1150.) < 1e-6, "total gap versus excess duration");
    require(!gaps.open() && gaps.count() == 1, "recovery does not double count");
    gaps.valid(3.3, 3300000000); // no main-loop poll saw this second gap
    events = gaps.drain();
    require(events.size() == 2 && gaps.count() == 2 && !gaps.open(), "callback gap preserved even if main loop missed it");
    require(!events[0].controlling_at_start, "idle context preserved");
    gaps.poll(3.36, 3360000000, true);
    gaps.finish(3.38, 3380000000);
    events = gaps.drain();
    require(std::string(events.back().event) == "interrupted", "shutdown must not claim feedback recovered");
    for (int i = 0; i < 300; ++i) gaps.valid(4. + i * .1, 4000000000LL + i * 100000000LL);
    require(gaps.drain().size() == 256 && gaps.dropped() > 0 && gaps.count() > 300,
            "bounded log backlog exposes lost records but preserves count");
    std::cout << "sensor gap interval/count/timestamp checks passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
