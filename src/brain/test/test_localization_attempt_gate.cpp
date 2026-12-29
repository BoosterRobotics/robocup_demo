#include "utils/localization_attempt_gate.h"
#include <iostream>
#include <limits>
#include <stdexcept>

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
int main() {
    LocalizationAttemptGate gate;
    constexpr int64_t ms = 1000000;
    check(!gate.allow("particle/trust_direction", 1000*ms, 0, 300), "no vision frame");
    check(!gate.allow("particle/trust_direction", 1000*ms, 1100*ms, 300), "future frame");
    check(gate.allow("particle/trust_direction", 1000*ms, 900*ms, 300), "first attempt");
    check(!gate.allow("particle/trust_direction", 1000*ms, 900*ms, 300), "duplicate BT instance in same tick");
    check(!gate.allow("particle/trust_direction", 2000*ms, 900*ms, 300), "same stale frame after cooldown");
    check(gate.allow("particle/trust_direction", 2000*ms, 1900*ms, 300), "new frame after cooldown");
    check(!gate.allow("particle/trust_direction", 2100*ms, 2000*ms, 300), "new frame too soon after failure");
    check(gate.allow("particle/trust_direction", 2300*ms, 2000*ms, 300), "skipped frame not consumed");
    check(gate.allow("marker/1m", 2300*ms, 2000*ms, 300), "fallback algorithm independent");
    check(gate.allow("particle/enter_field", 2300*ms, 2000*ms, 300), "new localization mode independent");
    check(!gate.allow("particle/trust_direction", 3000*ms, 1800*ms, 300), "out-of-order frame");
    check(gate.allow("particle/trust_direction", 100*ms, 50*ms, 300), "clock reset");
    check(gate.allow("particle/trust_direction", 101*ms, 51*ms, 0), "zero interval still accepts new frames");
    check(!gate.allow("particle/trust_direction", 102*ms, 51*ms, 0), "zero interval still deduplicates");
    check(!gate.allow("invalid", 102*ms, 51*ms, std::numeric_limits<double>::quiet_NaN()), "NaN interval");

    // 100 Hz tick / 20 Hz detection: duplicate nodes share the budget. Failure
    // retries remain bounded while another localization method is still tried.
    LocalizationAttemptGate repeatedFailures;
    int attempts = 0, fallbacks = 0;
    for (int t = 1000; t < 4000; t += 10) {
        const int64_t frame = (t / 50 * 50 - 100) * ms;
        attempts += repeatedFailures.allow("particle", t*ms, frame, 300);
        attempts += repeatedFailures.allow("particle", t*ms, frame, 300);
        fallbacks += repeatedFailures.allow("marker", t*ms, frame, 300);
    }
    check(attempts == 10 && fallbacks == 10, "bounded failure retries with independent fallback");
    std::cout << "PASS: localization frame dedup, failure interval, duplicate BT nodes, fallback, mode and clock reset\n";
}
