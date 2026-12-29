#pragma once

namespace bhuman_motion {

// Explicit operator handoff only. Recovery/reentry still use factory Walk.
constexpr bool handoffSourceMode(int mode) { return mode == 1 || mode == 2 || mode == 4; }

constexpr bool handoffSourceController(int mode, int body) {
  // Walk: Humanlike/WBC. Soccer: the K1 InsideFoot controller observed on
  // K1 units reporting kSoccer after a ChangeMode(kWalking) request.
  return (mode == 1 && body == 2) || (mode == 2 && (body == 3 || body == 12)) ||
         (mode == 4 && body == 10);
}

// A rejected/late Custom request may drain in Soccer as well as DAMP/PREP/Walk.
// Unknown modes must not release the deployment gate while a switch is pending.
constexpr bool handoffReturnedToFactory(int mode) {
  return mode == 0 || mode == 1 || mode == 2 || mode == 4;
}

}  // namespace bhuman_motion
