#include "bhuman_motion/intercept_step.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>

using bhuman_motion::intercept_step::plan;
using bhuman_motion::intercept_step::Limits;

namespace {
void require(bool pass, const char* failure) {
  if (pass) return;
  std::cerr << failure << '\n';
  std::exit(1);
}
}  // namespace

int main() {
  // The ball is already aligned with the edge of a foot: do not step far
  // enough to open a gap between the soles.
  const auto tip = plan({.4f, .078f}, {-1.6f, 0.f}, .3f, true);
  require(tip.valid && tip.contact_time < .3f && std::abs(tip.translation.y()) < .02f &&
          std::abs(tip.rotation) < 1e-6f, "roll into a foot tip without an unnecessary side step or turn");

  const auto toward = plan({.4f, .43f}, {-1.6f, 0.f}, .3f, true);
  const auto mirror = plan({.4f, -.43f}, {-1.6f, 0.f}, .3f, false);
  require(toward.valid && mirror.valid && toward.translation.y() > .75f &&
          std::abs(mirror.translation.y() + toward.translation.y()) < 1e-6f,
          "balls outside the toe contact corridor need mirrored lateral commands");
  const auto correctSwing = plan({.4f, .65f}, {-1.6f, 0.f}, .3f, true);
  const auto wrongSwing = plan({.4f, .65f}, {-1.6f, 0.f}, .3f, false);
  require(correctSwing.translation.y() > 1.30f && std::abs(wrongSwing.translation.y() - 1.f) < 1e-6f,
          "the nearly full lateral block is clipped only when the wrong sole will swing");

  // A trajectory through the standing rectangle chooses its closest valid
  // point on the line, not just the point vertically ahead of the torso.
  const Eigen::Vector2f start(.28f, .65f), velocity(-.60f, -1.40f);
  const auto diagonal = plan(start, velocity, .3f, true);
  const auto offset = diagonal.contact - start;
  require(diagonal.valid && offset.dot(velocity) > 0.f &&
          std::abs(offset.x() * velocity.y() - offset.y() * velocity.x()) < 1e-6f &&
          diagonal.rotation > .4f && std::abs(diagonal.translation.x()) <= .10f,
          "diagonal ball block uses its projected contact and turns to help lateral movement");

  // Keep the same direction with a friction-based velocity fallback only
  // when a valid end position exists; a stationary estimate needs no block.
  const auto noTrajectory = plan({.4f, 0.f}, {0.f, 0.f}, .3f, true);
  const auto fallback = plan({.4f, .10f}, {0.f, 0.f}, .3f, true, {},
                             Eigen::Vector2f::Zero(), Eigen::Vector2f::Zero(), {-.4f, 0.f});
  const auto passed = plan({-.2f, .09f}, {-1.4f, 0.f}, .3f, true);
  require(!noTrajectory.valid && fallback.valid && fallback.contact.x() < .10f &&
          passed.valid && passed.contact_time == 0.f && passed.contact.x() < 0.f,
          "slow fallback and already-passed ball remain distinct from an unsupported stationary estimate");

  Limits together;
  together.preventOutwardBefore = .2f; // native K1 default disables this optional rule
  const auto finalStep = plan({.20f, .30f}, {-1.6f, 0.f}, .3f, true, together,
                              {0.f, .015f}, {0.f, .008f});
  require(finalStep.valid && finalStep.contact_time < .2f && std::abs(finalStep.translation.y() - .0375f) < 1e-6f,
          "terminal outward swing can only continue the previous lateral step");
}
