// Run the four deployed networks against synthetic Studio serial feedback.
#include "controller.hpp"
#include "feedback.hpp"

#include <algorithm>
#include <cassert>
#include <limits>

int main(int argc, char** argv) {
  using namespace bhuman_motion;
  using namespace std::chrono_literals;
  assert(argc == 3);
  auto config = Config::load(argv[1]);
  studio::configureSimulation(config);
  assert(config.kp[15] == 65.f && config.kp[21] == 65.f);
  {
    studio::Command shot;
    shot.kick_direction_field = .5f;
    BallSample b;
    b.strong = b.simulator_snapshot = true;
    b.position = {.3f, .16f};
    assert(studio::shotHeading(shot, b, 0.) == b.direction);
    shot.open_shot = true;
    constexpr float limit = 8.f * 3.14159265f / 180.f;
    for (float side : {-1.f, 1.f}) {
      b.direction = -.3f * side;
      b.position.y() = .16f * side;
      assert(std::abs(studio::shotHeading(shot, b, 0.) - b.direction - side * limit) < 1e-5f);
      b.position.y() = .50f * std::sin(b.direction);
      assert(std::abs(studio::shotHeading(shot, b, 0.) - b.direction) < 1e-5f);
      b.position.y() += .06f * side;
      assert(std::abs(studio::shotHeading(shot, b, 0.) - b.direction - side * limit / 2) < 1e-5f);
    }
    b.direction = 0.f;
    b.last_seen = 1.;
    for (const auto& [distance, weight] : {std::pair{1.2f, 1.f}, {1.5f, .5f}, {1.8f, 0.f}}) {
      b.position = {std::sqrt(distance * distance - .16f * .16f), .16f};
      assert(std::abs(studio::shotHeading(shot, b, 1.020) - weight * limit) < 1e-5f);
      assert(std::abs(studio::shotHeading(shot, b, 1.040) - weight * limit / 2) < 1e-5f);
      assert(std::abs(studio::shotHeading(shot, b, 1.060)) < 1e-5f);
      assert(std::abs(studio::shotHeading(shot, b, 1.080, true) - weight * limit) < 1e-5f);
      assert(std::abs(studio::shotHeading(shot, b, 1.130, true) - weight * limit / 2) < 1e-5f);
      assert(std::abs(studio::shotHeading(shot, b, 1.180, true)) < 1e-5f);
    }
    b.position = {.3f, .16f};
    b.last_seen = 0.;
    b.pass_token = 7;
    assert(studio::shotHeading(shot, b, 0.) == b.direction);
    b.pass_token = 0;
    b.controlled_approach = true;
    assert(studio::shotHeading(shot, b, 0.) == b.direction);
    b.controlled_approach = b.strong = false;
    assert(studio::shotHeading(shot, b, 0.) == b.direction);
    b.strong = true;
    b.simulator_snapshot = false;
    assert(studio::shotHeading(shot, b, 0.) == b.direction);
    b.simulator_snapshot = true;
    shot.kick_direction_field.reset();
    assert(studio::shotHeading(shot, b, 0.) == b.direction);
  }
  {
    studio::Command shot;
    shot.open_shot = true;
    shot.kick_direction_field = -3.f;
    shot.shot_pose = studio::ShotPose{1., kPi - .1f, {.5f, .25f}};
    BallSample b;
    b.simulator_snapshot = b.strong = true;
    b.last_seen = .92;
    b.position = {.4f, .1f};
    b.velocity = {.2f, -.1f};
    const float yaw = -kPi + .1f;
    for (const double age : {.06, .11}) {
      auto corrected = b;
      assert(studio::reprojectShot(shot, corrected, 1. + age, yaw));
      const Eigen::Vector2f world = Eigen::Rotation2Df(shot.shot_pose->yaw) * b.position;
      const Eigen::Vector2f travel = shot.shot_pose->field_velocity * float(std::min(.12, age));
      assert((Eigen::Rotation2Df(yaw) * corrected.position + travel).isApprox(world, 1e-5f));
      assert(corrected.velocity.isApprox(Eigen::Rotation2Df(-.2f) * b.velocity, 1e-5f));
      assert(std::abs(corrected.direction - (-3.f - yaw)) < 1e-5f && corrected.last_seen == .92);
    }
    // Equivalent home and away observations must produce identical model inputs.
    auto home = b, away = b;
    assert(studio::reprojectShot(shot, home, 1.06, yaw));
    shot.shot_pose->away = true;
    away.just_hit = true;
    assert(studio::reprojectShot(shot, away, 1.06, yaw + kPi));
    assert(away.position.isApprox(home.position, 1e-5f));
    assert(std::abs(away.direction - home.direction) < 1e-5f);
    assert(studio::shotHeading(shot, away, 1.06, true) == away.direction);
    shot.shot_pose->away = false;
    const auto unchanged = [&](double now, float heading) {
      auto copy = b;
      assert(!studio::reprojectShot(shot, copy, now, heading));
      assert(copy.position == b.position && copy.direction == b.direction);
    };
    unchanged(1.4, yaw);
    unchanged(1.13, yaw);
    unchanged(.95, yaw);
    unchanged(1.05, 0.f);
    b.position.x() = 1.21f;
    unchanged(1.05, yaw);
    b.position.x() = .4f;
    shot.shot_pose->field_velocity.x() = 3.6f;
    unchanged(1.05, yaw);
    shot.shot_pose->field_velocity.x() = .5f;
    b.controlled_approach = true;
    unchanged(1.05, yaw);
    b.controlled_approach = false;
    shot.shot_pose.reset();
    unchanged(1.05, yaw);
  }
  const auto t = studio::Time{} + 10s;
  studio::Feedback f;
  assert(!f.fresh(t, 0, .15) && !f.confirmed(t));
  f.mode = f.clock = f.sensor = t;
  f.sensor_us = 100000;
  assert(f.fresh(t + 300ms, 120000, .15) && f.confirmed(t + 300ms));
  assert(!f.fresh(t + 100ms, 250000, .15));
  assert(!f.fresh(t + 1s, 120000, .15) && !f.confirmed(t + 1s));
  assert(!f.lost(false, 120000, 2.));
  assert(!f.lost(false, 120000, 2.));  // Paused, no simulation time elapsed.
  assert(!f.lost(true, 140000, 2.));
  assert(!f.lost(false, 2000000, 2.));
  assert(!f.lost(false, 3999999, 2.));
  assert(f.lost(false, 4000000, 2.));  // Missing feedback while physics runs.
  config.calibration[0] = .02f;
  config.calibration[13] = -.01f;
  OnnxPolicy policy(argv[2]);
  studio::Controller player(config, policy);
  Sensors s;
  s.q[0] = .1f;
  s.q[1] = .15f;
  studio::Command c;
  auto tick = [&](double now) {
    s.time = now;
    return player.step(s, c);
  };

  tick(90.);
  c.visual_id = "late";
  assert(tick(90.022).visual_id == "late");
  c.visual_id = "truncated";
  assert(tick(90.039999).visual_id == "truncated");
  c.visual_id = "gap";
  assert(tick(90.154).visual_id == "gap");
  c.visual_id = "next";
  assert(tick(90.156).visual_id == "gap");
  assert(tick(90.174).visual_id == "next");
  player.reset();
  c = {};
  auto r = tick(100.);
  assert(!r.ready && r.output.preparing && r.kp == config.kp && r.kd == config.kd);
  assert(std::abs(r.q[0] - s.q[0]) < 1e-6f && r.q[1] == s.q[1]);
  assert(std::abs(r.q[13] - r.output.q[13] - config.calibration[13]) < 1e-6f);
  for (int i = 1; i <= 100; ++i) r = tick(100. + .01 * i);
  assert(r.ready && !r.output.preparing && !r.recovery_needed);
  assert(std::any_of(r.q.begin()+10, r.q.end(), [](float q) { return std::abs(q) > .05f; }));

  // A normal zero MOVE still uses the training ramp. A referee stop must
  // finish the running step inside the grace period, without a new takeover.
  for (bool referee_stop : {false, true}) {
    studio::Controller runner(config, policy);
    Sensors sample;
    studio::Command move;
    move.velocity.x() = 2.f;
    auto run = [&](int i) {
      sample.time = 100. + i * .02;
      return runner.step(sample, move);
    };
    for (int i = 0; i <= 165; ++i) r = run(i);
    assert(r.ready && r.output.walking);
    move = {};
    move.referee_stop = referee_stop;
    for (int i = 166; i <= 210; ++i) r = run(i);
    assert(r.ready && r.output.walking == !referee_stop);
    if (referee_stop) {
      move.referee_stop = false;
      assert(!run(211).output.walking);
      move.velocity.x() = .5f;
      assert(run(212).output.walking);
    }
  }

  c.visual = c.walk_to_ball = true;
  c.visual_id = "pass";
  auto& ball = c.ball.emplace();
  ball.valid = true;
  ball.received = ball.estimated = ball.last_seen = 101.02;
  ball.valid_until = 101.25;
  ball.position = {.3f, .01f};
  ball.power = 1.6;
  ball.pass_token = 7;
  ball.request_stamp_ns = 12345;
  ball.reference_odometry.z() = 1.f;
  ball.has_reference_odometry = ball.cognition_snapshot = ball.simulator_snapshot = true;
  ball.direction = .2f;
  c.kick_direction_field = .7f;
  r = tick(101.02);
  assert(r.output.policy == PolicyKind::pass && r.output.visual_active);
  assert(std::abs(r.output.kick_direction - .2f) < 1e-5f);
  assert(std::abs(r.ball_seen_age_ms) < 1e-5);
  assert(r.output.kick_target_speed == 1.6f && r.output.kick_pass_token == 7);
  assert(r.output.kick_request_stamp_ns == 12345 && r.visual_id == "pass");

  // An intervening cancel cannot acknowledge the previous inference.
  c.visual = false;
  c.visual_id = "cancel";
  assert(tick(101.02).q == r.q);
  assert(tick(101.03).visual_id == "pass");
  r = tick(101.04);
  assert(r.visual_id == "cancel" && !r.output.visual_active && r.output.policy == PolicyKind::walk);
  c = {};
  c.velocity.x() = .5f;
  s.rpy.z() = .3f;
  r = tick(101.06);
  assert(r.output.walking && std::abs(r.odometry.z() - .3f) < 1e-5f);
  r = tick(100.);
  assert(!r.ready && !r.output.walking && r.odometry.isZero() && r.visual_id.empty());

  // The brain authorizes the get-up. A single request must survive the wait.
  c = {};
  s.rpy.y() = 1.4f;
  r = tick(102.);
  assert(r.recovery_phase == "fallen" && !r.ready && r.recovery_needed && !r.recovery_running);
  assert(r.kp == Joints{} && r.kd == config.damping && r.q == s.q);
  c.recovery_allowed = true;
  c.getup_attempts = 2;
  assert(tick(102.01).recovery_phase == "waiting_still");
  c.getup_attempts = 0;
  assert(tick(104.01).recovery_phase == "waiting_still");
  r = tick(104.55);
  assert(r.recovery_phase == "bhuman_getup" && r.recovery_attempts == 1);
  assert(r.kp[10] == 0.f && r.kd[10] > 0.f && r.tau != Joints{});
  s.rpy.y() = 0.f;
  r = tick(104.56);
  assert(!r.ready && r.recovery_phase == "settling" && r.kp == config.kp);
  int completions = 0;
  for (int i = 1; i <= 165; ++i) {
    r = tick(104.56 + .01 * i);
    if (r.recovery_completed) ++completions;
  }
  assert(completions == 1 && r.ready && !r.recovery_needed);

  // A failed fast attempt must brake before switching to the timed network.
  s.rpy.y() = 1.4f;
  c.getup_attempts = 2;
  assert(tick(107.).recovery_phase == "waiting_still");
  assert(tick(109.).recovery_phase == "waiting_still");
  assert(tick(109.55).recovery_attempts == 1);
  assert(tick(111.65).recovery_phase == "break_up");
  assert(tick(113.7).recovery_phase == "break_up");
  assert(tick(114.3).recovery_attempts == 2);
  tick(115.31);
  r = tick(115.33);
  assert(r.recovery_phase == "bhuman_getup" && r.kp[14] == config.kp[14] * .5f);
  c.recovery_allowed = false;
  r = tick(115.34);
  assert(!r.ready && r.error == "recovery_authorization_lost" && r.kd == config.damping);
  c.getup_attempts = 0;
  r = tick(150.);
  assert(!r.recovery_running && r.kd == config.damping && r.tau == Joints{});
  c.recovery_allowed = true;
  r = tick(150.01);
  assert(r.recovery_phase == "fallen" && r.error.empty() && r.recovery_attempts == 0);
  assert(tick(150.5).recovery_phase == "fallen");  // Permission alone cannot restart the network.
  c.getup_attempts = 1;
  assert(tick(150.55).recovery_phase == "waiting_still");
  c.getup_attempts = 0;
  assert(tick(152.02).recovery_phase == "waiting_still");
  assert(tick(152.55).recovery_phase == "bhuman_getup");
  s.rpy.y() = 0.f;
  assert(tick(152.56).recovery_phase == "settling");
  for (int i = 1; i <= 165; ++i) r = tick(152.56 + .01 * i);
  assert(r.ready && !r.recovery_needed);

  // The referee can hold a fallen robot for longer than the recovery timeout.
  s.rpy.y() = 1.4f;
  c.recovery_allowed = false;
  assert(tick(155.).recovery_phase == "fallen");
  assert(tick(190.).recovery_phase == "fallen");
  c.recovery_allowed = true;
  c.getup_attempts = 1;
  assert(tick(190.01).recovery_phase == "waiting_still");
  c.getup_attempts = 0;
  assert(tick(192.01).recovery_phase == "waiting_still");
  assert(tick(192.55).recovery_phase == "bhuman_getup");
  assert(tick(194.65).error == "recovery_attempts_exhausted");
  c.recovery_allowed = false;
  tick(194.66);
  c.recovery_allowed = true;
  assert(tick(194.67).error == "recovery_attempts_exhausted");
  player.reset();
  s.rpy.y() = 0.f;
  assert(tick(115.35).recovery_phase == "idle");

  s.q[3] = std::numeric_limits<float>::quiet_NaN();
  try {
    tick(115.36);
    assert(false);
  } catch (const std::invalid_argument&) {}
}
