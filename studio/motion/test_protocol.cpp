// Exercise Brain's ROS message payloads without ROS, a pitch, or the SDK.
#include "protocol.hpp"

#include <cassert>
#include <cmath>

namespace {
using namespace studio;
constexpr Ns ms = 1'000'000;

struct Player {
  Protocol p{bm::Config{}, "robot3"};
  Ns now = 10'000 * ms;
  double sim = simTime(1'000'000);
  Result r;
  std::string lease, runtime;

  Json pitch(bool allowed = true, bool playing = true, int generation = 0) const {
    return {{"stamp_ns", now}, {"generation", generation}, {"allowed", allowed}, {"playing", playing},
            {"simulation_field_pose", {1., 2., .5}},
            {"simulation_ball_model", {{"position", {.4, .1}}, {"velocity", {.3, .2}}, {"seen", false},
                                       {"seen_stamp_ns", now - 20 * ms}, {"frame_us", 1'000'000}, {"seen_us", 970'000}}}};
  }
  Json header(int api = 0) const {
    return {{"sent_at_ns", now}, {"api_id", api}, {"session", "brain"}, {"lease", lease}};
  }
  Json sample() const {
    return {{"protocol", 2}, {"runtime_id", runtime}, {"session", "brain"}, {"lease", lease},
            {"stamp_ns", now}, {"estimate_stamp_ns", now - 10 * ms}, {"valid_until_ns", now + 200 * ms},
            {"real_ball_age_ms", 20.}, {"kick_units", "m/s"}, {"kick_strong", false}, {"kick_just_hit", true},
            {"kick_snapshot", {.5, .2, -.1, 1.6, 3., 2.}}, {"vx", 0.}, {"vy", 0.}, {"pass_token", 17},
            {"reference_odometry", {.1, .2, .3}}, {"controlled_approach", true}};
  }
  Json status() const { return p.status(r, now, true); }
  Command command() { return p.command(now, sim); }
  void send(int api, const Json& body, const std::string& uuid = "request") {
    now += ms;
    p.request(uuid, header(api), body, now, sim);
  }
  void connect() {
    p.heartbeat(header(), {{"recovery_allowed", true}}, now);
    auto s = status();
    assert(s["protocol"] == 2 && s["owner"] == "strategy" && s["owner_session"] == "brain");
    assert(s["kick_speed_v2"] == true && s["intercept_step_v1"] == true);
    lease = s["lease"].get<std::string>();
    runtime = s["runtime_id"].get<std::string>();
    assert(!lease.empty() && !runtime.empty());
  }
  Player() {
    assert(status()["owner"] == "manual");
    assert(!p.pitch(pitch(), now));
    connect();
    r.ready = true;
    p.feedback(r, now);
  }
};

const Json moveBody = {{"vx", 1.}, {"vy", -.1}, {"vyaw", .2}};
const Json startKick = {{"start", true}, {"walk_to_ball", true}};

void leaseAndTimeouts() {
  Player a;
  assert(a.status()["ready"] == true);
  assert(!a.command().recovery_allowed);  // The first heartbeat has no lease.
  auto h = a.header(2001);
  h["lease"] = "other";
  a.p.request("stale", h, moveBody, a.now, a.sim);
  assert(a.command().velocity.isZero());
  a.now += ms;
  h = a.header();
  h["session"] = "other";
  a.p.heartbeat(h, {{"recovery_allowed", true}}, a.now);
  assert(a.status()["owner_session"] == "brain");
  a.send(2001, moveBody);
  assert(a.command().velocity.x() == 1.f);
  h = a.header(2000);
  h["sent_at_ns"] = a.now - ms;
  a.p.request("late", h, Json::object(), a.now, a.sim);
  assert(a.command().velocity.x() == 1.f);
  a.now += 200 * ms;
  a.p.pitch(a.pitch(), a.now);
  a.now += 110 * ms;
  assert(a.command().velocity.isZero());  // Walk expired while simulation time stood still.
  a.send(2001, moveBody);
  a.now += 100 * ms;
  a.p.pitch(a.pitch(), a.now);
  a.now += 100 * ms;
  assert(a.status()["owner"] == "manual" && a.command().velocity.isZero());
  assert(a.p.poseFresh(a.now) && a.status()["ready"] == false);
  const auto old = a.lease;
  a.connect();
  assert(old != a.lease);
  assert(a.status()["ready"] == true);
  h = a.header(2001);
  h["lease"] = old;
  a.p.request("prior", h, moveBody, a.now, a.sim);
  assert(a.command().velocity.isZero());
}

void refereeAndOdometry() {
  Player a;
  a.r.odometry = {.5f, .25f, -.5f};
  auto odom = a.p.odometry(a.r, a.now, true);
  assert(odom["protocol"] == 1 && odom["runtime_id"] == a.runtime && odom["odometry_valid"] == true);
  assert(odom["pose"] == Json({.5, .25, -.5}));
  assert(odom["simulation_field_pose"] == a.pitch()["simulation_field_pose"]);
  assert(odom["simulation_ball_model"] == a.pitch()["simulation_ball_model"]);
  assert(a.p.odometry(a.r, a.now, false)["odometry_valid"] == false);
  assert(a.p.status(a.r, a.now, false)["ready"] == false);
  a.now += ms;
  a.p.pitch(a.pitch(true, false), a.now);  // READY permits walking but forbids kicks.
  a.send(2038, startKick);
  a.send(2004, {{"pitch", .3}, {"yaw", -.2}});
  a.send(2001, moveBody);
  auto c = a.command();
  assert(!c.referee_stop && !c.visual && c.head_valid && c.head_pitch == .3f && c.head_yaw == -.2f && c.velocity.x() == 1.f);
  a.send(2000, Json::object());
  assert(!a.command().referee_stop && !a.command().head_valid && a.command().velocity.isZero());
  a.p.pitch(a.pitch(false, false), a.now);
  a.send(2001, moveBody);
  assert(a.command().referee_stop && a.command().velocity.isZero());
  a.p.pitch(a.pitch(), a.now);
  assert(!a.command().referee_stop && a.command().velocity.isZero());
  a.send(2001, moveBody);
  a.now += 251 * ms;
  assert(!a.p.poseFresh(a.now) && a.command().velocity.isZero());
  assert(a.p.odometry(a.r, a.now, true)["odometry_valid"] == false);
  assert(a.p.pitch(a.pitch(true, true, 1), a.now));
  assert(a.status()["runtime_id"] != a.runtime && a.status()["owner"] == "manual");
  a.send(2001, moveBody);
  assert(a.command().velocity.isZero());
  a.connect();
  a.send(2038, startKick);
  assert(!a.command().visual);  // The previous generation's ready bit cannot authorize a kick.
  a.p.reset();
  odom = a.p.odometry(a.r, a.now, true);
  assert(odom["simulation_field_pose"].is_null() && odom["simulation_ball_model"].is_null());
}

void intercept() {
  Player a;
  Json move = moveBody;
  move["intercept"] = {{"runtime_id", a.runtime}, {"position", {.75, 0.}}, {"velocity", {-.5, 0.}},
                       {"reference_odometry", {1., 2., 3.}}, {"seconds", .5}, {"yaw", .1},
                       {"estimate_stamp_ns", a.now - 10 * ms}, {"seen_stamp_ns", a.now - 20 * ms},
                       {"estimate_sim_us", 990'000}, {"seen_sim_us", 950'000}};
  a.send(2001, move);
  auto c = a.command();
  assert(c.intercept && c.intercept->estimated == simTime(990'000) && c.intercept->last_seen == simTime(950'000));
  assert(c.intercept->velocity.x() == -.5f && c.intercept->reference_odometry.y() == 2.f);
  assert(!a.p.command(a.now, a.sim + .2).intercept);
  a.now += 181 * ms;
  assert(!a.command().intercept && a.command().velocity.x() == 1.f);
  move["arm_clearance_mask"] = 3;
  a.send(2001, move);
  assert(!a.command().intercept && a.command().arm_clearance == 3);
  move.erase("arm_clearance_mask");
  move["intercept"]["velocity"] = {1.};  // A bad hint still allows the base walk.
  move["vx"] = .5;
  a.send(2001, move);
  assert(!a.command().intercept && a.command().velocity.x() == .5f);
}

void passAndCancel() {
  Player a;
  a.r.ready = false;
  a.p.feedback(a.r, a.now);
  a.send(2038, startKick, "early");
  assert(!a.command().visual);
  a.r.ready = true;
  a.p.feedback(a.r, a.now);
  a.send(2038, startKick, "pass");
  auto b = a.sample();
  b["pass_token"] = 127;
  a.p.observe(b, a.now, a.sim);
  assert(!a.command().ball);
  a.p.observe(a.sample(), a.now, a.sim);
  auto c = a.command();
  assert(c.visual && c.walk_to_ball && c.visual_id == "pass" && c.ball && c.ball->valid);
  assert(c.ball->simulator_snapshot && c.ball->position.x() == .4f && c.ball->velocity.y() == .2f);
  assert(c.ball->estimated == simTime(970'000) && c.ball->last_seen == c.ball->estimated);
  assert(c.ball->power == 1.6 && c.ball->pass_token == 17 && c.ball->request_stamp_ns == a.now);
  assert(c.ball->just_hit && !c.ball->strong && c.ball->controlled_approach);
  assert(a.status()["visual_command_id"] == "");
  auto& o = a.r.output;
  o.visual_active = true;
  o.policy = bm::PolicyKind::pass;
  o.kick_started = a.sim;
  o.kick_pass_token = c.ball->pass_token;
  o.kick_request_stamp_ns = c.ball->request_stamp_ns;
  a.r.visual_id = c.visual_id;
  const auto started = a.now;
  a.p.feedback(a.r, a.now);
  a.now += 20 * ms;
  a.p.feedback(a.r, a.now);
  auto s = a.status();
  assert(s["visual_active"] == true && s["visual_command_id"] == "pass" && s["policy"] == "pass");
  assert(s["pass_token"] == 17 && s["kick_request_stamp_ns"] == started);
  assert(s["kick_started_ns"] == started && s["kick_started_sim_us"] == 1'000'000);
  a.now += 181 * ms;
  assert(!a.command().ball);
  a.p.pitch(a.pitch(false, false), a.now);
  a.send(2038, {{"start", false}}, "cancel");
  // SET can repeat before the motion engine evaluates the cancellation.
  a.p.pitch(a.pitch(false, false), a.now);
  s = a.status();
  assert(s["visual_command_id"] == "" && s["visual_active"] == false && s["pass_token"] == 0);
  a.r.visual_id = a.command().visual_id;
  o = {};
  a.p.feedback(a.r, a.now);
  assert(a.status()["visual_command_id"] == "cancel");
}

void fieldHeading() {
  Player a;
  a.send(2038, startKick);
  auto b = a.sample();
  b["kick_direction_field"] = -3.1;
  b["open_shot"] = true;
  b["pass_token"] = 0;
  b["controlled_approach"] = false;
  b["kick_strong"] = true;
  a.p.observe(b, a.now, a.sim);
  auto updatePose = [&](double yaw) {
    a.now += ms;
    auto p = a.pitch();
    p["simulation_field_pose"][2] = yaw;
    a.p.pitch(p, a.now);
  };
  updatePose(3.1);
  auto c = a.command();
  assert(c.open_shot && c.ball && std::abs(c.ball->direction - .0831853f) < 1e-5f);
  assert(!c.shot_pose);
  a.now += ms;
  auto pitch = a.pitch();
  pitch["away"] = true;
  pitch["pose_us"] = 940'000;
  auto& model = pitch["simulation_ball_model"];
  model["seen"] = true;
  model["shot_pose"] = {{"us", 940'000}, {"yaw", .7}, {"velocity", {.5, .25}}};
  pitch["field_velocity"] = {.5, .25};
  a.p.pitch(pitch, a.now);
  c = a.command();
  assert(!c.shot_pose);
  pitch["stamp_ns"] = (a.now += ms);
  model["shot_pose"]["us"] = 970'000;
  a.p.pitch(pitch, a.now);
  c = a.command();
  assert(c.shot_pose && c.shot_pose->away && c.shot_pose->yaw == .7f && c.shot_pose->time == simTime(970'000));
  assert(c.shot_pose->field_velocity.isApprox(Eigen::Vector2f(.5f, .25f)));
  auto ball = *c.ball;
  const float imu = .8f - bm::kPi;
  assert(!reprojectShot(c, ball, 1.15, imu));
  assert(ball.velocity.isApprox(Eigen::Vector2f(.3f, .2f)));
  assert(std::abs(ball.direction - bm::normalizeAngle(-3.1f - .5f)) < 1e-5f);
  assert(reprojectShot(c, ball, a.sim, imu));
  assert(ball.velocity.isApprox(Eigen::Rotation2Df(-.3f) * c.ball->velocity, 1e-5f));
  assert(std::abs(ball.direction - bm::normalizeAngle(-3.1f - .8f)) < 1e-5f);
  updatePose(-3.);
  assert(!a.command().shot_pose);
  for (int i = 0; i < 2; ++i)
    assert(std::abs(a.command().ball->direction + .1f) < 1e-5f);
  a.r.output.kick_decision = bm::KickDecision::active;
  a.r.output.kick_ball_range = .25f;
  a.r.ball_seen_age_ms = 40.;
  const auto status = a.status();
  assert(status["kick_decision"] == "active" && status["kick_ball_range_m"] == .25 &&
         status["ball_seen_age_ms"] == 40.);
  // An older strategy only supplies the relative heading in kick_snapshot.
  a.p.observe(a.sample(), a.now, a.sim);
  updatePose(.5);
  c = a.command();
  assert(!c.kick_direction_field && !c.open_shot && c.ball && c.ball->direction == -.1f);
}

void ballFreshness() {
  Player a;
  a.send(2038, startKick);
  auto b = a.sample();
  b["runtime_id"] = "old";
  a.p.observe(b, a.now, a.sim);
  assert(!a.command().ball);
  b = a.sample();
  b["valid_until_ns"] = a.now;
  a.p.observe(b, a.now, a.sim);
  assert(!a.command().ball);
  b = a.sample();
  b["valid_until_ns"] = a.now + 500 * ms;
  a.p.observe(b, a.now, a.sim);
  assert(a.command().ball && a.command().ball->valid);
  a.now += 100 * ms;
  auto missing = a.pitch();
  missing["simulation_ball_model"]["seen_us"] = -1;
  missing["simulation_ball_model"]["seen_stamp_ns"] = 0;
  a.p.pitch(missing, a.now);
  assert(!a.command().ball || !a.command().ball->valid);
  a.now += 205 * ms;
  a.p.pitch(a.pitch(), a.now);
  assert(!a.command().ball);  // An up-to-date field ball cannot renew Brain's stale kick target.
}

void visualDropout() {
  Player a;
  a.send(2038, startKick, "walk");
  auto report = [&](bool valid) {
    a.r.visual_id = a.command().visual_id;
    a.r.output.visual_active = valid;
    a.p.feedback(a.r, a.now);
    return a.status();
  };
  // No grace before acquiring the ball and acknowledging the current UUID.
  assert(report(false)["visual_command_id"] == "");
  assert(report(true)["visual_command_id"] == "walk");
  a.r.output.policy = bm::PolicyKind::pass;
  a.r.output.kick_started = a.sim;
  a.r.output.kick_pass_token = 7;
  auto s = report(false);
  assert(s["visual_active"] == true && s["visual_command_id"] == "walk");
  assert(s["policy"] == "walk" && s["pass_token"] == 0 && s["kick_started_ns"] == 0);
  a.sim += .64;
  assert(report(true)["visual_active"] == true);  // Reacquisition resets the timer.
  a.sim += .1;
  assert(report(false)["visual_active"] == true);
  a.sim += .4;
  a.send(2038, startKick, "walk");  // A retry cannot extend the grace period.
  assert(report(false)["visual_active"] == true);
  a.sim += .26;
  assert(!a.command().visual && a.status()["visual_active"] == false);
  a.send(2038, startKick, "walk");
  assert(!a.command().visual);
  a.send(2038, {{"start", true}}, "direct");
  assert(report(true)["visual_command_id"] == "direct");
  assert(report(false)["visual_active"] == false && !a.command().visual);
  a.send(2038, startKick, "next");
  report(true);
  assert(report(false)["visual_active"] == true);
  a.send(2038, startKick, "replacement");
  assert(report(false)["visual_active"] == false);
  report(true);
  report(false);
  a.p.pitch(a.pitch(false, false), a.now);
  assert(!a.command().visual && a.status()["visual_active"] == false);
}

void retryVisual() {
  Player a;
  const Json cancel = {{"start", false}};
  a.send(2038, startKick, "walk");
  a.send(2038, cancel, "exit");
  a.r.visual_id = a.command().visual_id;
  a.p.feedback(a.r, a.now);
  assert(a.status()["visual_command_id"] == "exit");
  a.send(2001, moveBody);
  a.send(2038, cancel, "exit");
  a.send(2038, startKick, "walk");
  assert(!a.command().visual && a.command().velocity.x() == 1.f);
  a.send(2038, startKick, "another");
  a.send(2038, cancel, "exit");
  assert(a.command().visual && a.command().visual_id == "another");
  a.now += 600 * ms;
  a.p.pitch(a.pitch(), a.now);
  a.connect();
  a.send(2038, startKick, "another");
  assert(a.command().visual);  // Deduplication is scoped to a lease.
  a.send(2038, cancel, "exit");
  assert(!a.command().visual);
}

void recovery() {
  Player a;
  a.send(2001, moveBody);
  a.r.ready = false;
  a.r.recovery_needed = true;
  a.r.recovery_phase = "fallen";
  a.p.feedback(a.r, a.now);
  assert(a.command().velocity.isZero());
  a.send(2008, {{"max_attempts", 2}});
  assert(a.command().getup_attempts == 0);
  a.now += ms;
  a.p.heartbeat(a.header(), {{"recovery_allowed", true}}, a.now);
  a.send(2008, {{"max_attempts", 2}});
  assert(a.command().recovery_allowed && a.command().getup_attempts == 2);
  a.r.recovery_running = true;
  a.r.recovery_phase = "bhuman_getup";
  a.r.recovery_attempts = 1;
  a.p.feedback(a.r, a.now);
  auto s = a.status();
  assert(s["state"] == "getting_up" && s["recovery_needed"] == true && s["recovery_running"] == true);
  assert(s["recovery_phase"] == "bhuman_getup" && s["recovery_attempts"] == 1);
  assert(a.command().getup_attempts == 0);
  a.r.recovery_phase = "failed";
  a.r.recovery_running = false;
  a.p.feedback(a.r, a.now);
  a.send(2008, {{"max_attempts", 2}});
  assert(a.command().getup_attempts == 0);  // No queued restart while interrupted.
  a.r.recovery_phase = "fallen";
  a.p.feedback(a.r, a.now);
  a.send(2008, {{"max_attempts", 2}});
  assert(a.command().getup_attempts == 2);
  a.r = {};
  a.r.recovery_completed = a.r.ready = true;
  a.p.feedback(a.r, a.now);
  assert(a.status()["recovery_completed_stamp_ns"] == a.now);
  a.now += ms;
  a.p.heartbeat(a.header(), {{"recovery_allowed", false}}, a.now);
  assert(!a.command().recovery_allowed);
}
} // namespace

int main() {
  leaseAndTimeouts();
  refereeAndOdometry();
  intercept();
  passAndCancel();
  fieldHeading();
  ballFreshness();
  visualDropout();
  retryVisual();
  recovery();
}
