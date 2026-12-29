// Exercise the 50 Hz policy selection without DDS, sensors or joint output.
#include "bhuman_motion/core.hpp"
#include <stdexcept>

using namespace bhuman_motion;

struct Probe : Policy {
  std::array<float, 13> infer(PolicyKind, const std::vector<float>&) override { return {}; }
};

static void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  Probe policy;
  MotionCore core(Config::load(argv[1]), policy);
  Sensors sensors;
  sensors.time = 1.;
  core.observe(sensors);
  core.start(1.);
  const auto zero = Eigen::Vector3f::Zero();
  core.step(10., zero, false, 0, 0);
  check(core.step(10.02, zero, false, 0, 0, false, nullptr, true).walking, "lost duel gait");
  check(!core.step(10.04, zero, false, 0, 0).walking, "gait leaked into stop");

  BallSample b;
  b.position = {.40f, 0.f};
  b.valid = b.just_hit = b.cognition_snapshot = true;
  b.direction = .25f;
  b.power = 1.9;
  b.plan_stamp_ns = 101;
  b.last_seen = 10.05;
  auto tick = [&](double t, int side, DuelPath path) {
    sensors.time = t;
    core.observe(sensors);
    b.estimated = b.received = t;
    b.request_stamp_ns++;
    b.avoidance_side = side;
    b.duel_path = path;
    core.setBall(b);
    core.advance(.02);
    return core.step(t, zero, true, 0, 0, true);
  };
  const auto first = tick(10.06, 0, DuelPath::clear);
  check(first.policy == PolicyKind::pass && first.kick_plan_stamp_ns == 101, "missing policy ACK");
  const auto retry = tick(10.08, 1, DuelPath::setup);
  check(retry.kick_started == first.kick_started && retry.kick_request_stamp_ns != first.kick_request_stamp_ns &&
        retry.kick_plan_stamp_ns == first.kick_plan_stamp_ns, "setup retry restarted contact");
  b.plan_stamp_ns++;
  const auto step = tick(10.10, 1, DuelPath::step);
  check(step.kick_decision == KickDecision::detour && !step.kick_plan_stamp_ns &&
        !step.kick_started && !step.kick_target_speed, "foot collision inherited grace or ACK");
  b.last_seen = 10.11;
  check(tick(10.12, 0, DuelPath::clear).kick_decision == KickDecision::path_clearing, "first clear");
  check(tick(10.14, 0, DuelPath::clear).kick_decision == KickDecision::path_clearing, "duplicate exposure");
  b.last_seen = 10.15;
  b.plan_stamp_ns++;
  b.strong = true;
  b.power = 3.4;
  const auto shot = tick(10.16, 0, DuelPath::clear);
  check(shot.policy == PolicyKind::shoot && shot.kick_started > first.kick_started &&
        shot.kick_plan_stamp_ns == 103 && shot.kick_target_speed == 3.4f, "second clear not adopted");
  b.velocity = {-1.5f, .1f};
  b.intercept_seconds = .25f;
  const auto intercept = tick(10.18, 0, DuelPath::clear);
  check(intercept.intercept_active && !intercept.kick_plan_stamp_ns, "intercept did not preempt");
  check(tick(10.20, 2, DuelPath::step).kick_decision == KickDecision::blocked, "hard block");
  b.valid_until = 10.21;
  check(tick(10.22, 0, DuelPath::clear).kick_decision == KickDecision::observation_deadline, "expired");
  b.velocity.setZero();
  b.intercept_seconds = 0.f;
  b.valid_until = 0.;
  b.last_seen = 10.24;
  check(tick(10.25, 0, DuelPath::clear).kick_started > 0., "restart");
  core.endKick();
  b.position.x() = 1.5f;
  check(tick(10.27, 0, DuelPath::clear).kick_decision == KickDecision::distance,
        "new command inherited 1.8 m exit distance");

  // A slow diagonal ball reaches a foot before crossing the robot's
  // centre line. The same hint must still preempt if the line moves.
  b.last_seen = 10.29;
  b.position = {.36f, -.07f};
  const auto adopted = tick(10.29, 0, DuelPath::clear);
  check(adopted.kick_step.time == 10.29 && adopted.kick_step.frequency == 1.5f &&
        adopted.kick_step.left.y() > 0 && adopted.kick_step.right.y() < 0, "missing inference geometry");
  b.velocity = {-.6f, -.28f};
  b.intercept_seconds = .18f;
  for (int i=1; i<=5; ++i) {
    const auto next = tick(10.29 + i*.02, 0, DuelPath::contact);
    check(next.kick_started == adopted.kick_started && next.policy == PolicyKind::shoot &&
          !next.intercept_active, "slow ball at toe interrupted contact");
  }
  b.position = {.24f, -.30f};
  b.velocity = {-.7f, -.05f};
  b.last_seen = 10.41;
  const auto wide = tick(10.41, 0, DuelPath::contact);
  check(wide.intercept_active && !wide.kick_step.time, "unreachable ball kept contact");
  b.intercept_seconds = 0.f;
  b.velocity.setZero();
  b.position = {.22f, -.05f};
  check(tick(10.43, 0, DuelPath::clear).kick_started > 0., "new contact");
  b.intercept_seconds = .15f;
  b.velocity = {-1.5f, .1f};
  check(tick(10.45, 0, DuelPath::contact).intercept_active, "fast crossing kept contact");
}
