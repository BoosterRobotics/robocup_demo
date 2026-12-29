// Studio transport for the Brain motion protocol. See LICENSE.bhuman.
#pragma once
#include "controller.hpp"
#include "booster_interface/third_party/nlohmann_json/json.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>

namespace studio {
using Json = nlohmann::json;
using Ns = std::int64_t;
namespace bm = bhuman_motion;

// Simulation time drives the policies. Deadlines from Brain are wall time
// and must also expire if Studio stalls or pauses.
inline double simTime(Ns us) { return 100. + us * 1e-6; }
inline double seconds(Ns newer, Ns older) { return (double(newer) - double(older)) * 1e-9; }
inline Ns integer(const Json& value) {
  if (!value.is_number_integer() || (value.is_number_unsigned() && value.get<uint64_t>() > INT64_MAX))
    throw std::invalid_argument("expected integer");
  return value.get<Ns>();
}
inline float number(const Json& value) {
  const auto f = value.get<float>();
  if (!value.is_number() || !std::isfinite(f)) throw std::invalid_argument("expected finite number");
  return f;
}
template<int N>
Eigen::Matrix<float, N, 1> vectorOf(const Json& values) {
  if (!values.is_array() || values.size() != N) throw std::invalid_argument("wrong vector size");
  Eigen::Matrix<float, N, 1> v;
  for (int i = 0; i < N; ++i) v[i] = number(values.at(i));
  return v;
}

class Protocol {
 public:
  Protocol(const bm::Config& config, std::string id) : config_(config), id_(std::move(id)) { reset(); }

  void reset() {
    runtime_ = id_ + "-" + std::to_string(++epoch_);
    session_.clear();
    lease_.clear();
    heartbeat_ = completed_ = pitch_stamp_ = kick_ns_ = 0;
    kick_start_ = 0.;
    pose_ = model_ = nullptr;
    shot_pose_.reset();
    ready_ = accepts_getup_ = false;
    allowed_ = playing_ = has_pose_ = false;
    clear();
  }

  // A changed generation also requires resetting the motion engine's
  // sensor history, odometry and any in-flight recovery.
  bool pitch(const Json& p, Ns now) {
    const Ns stamp = integer(p.at("stamp_ns"));
    if (stamp <= pitch_stamp_ || !fresh(stamp, now, .25)) return false;
    const auto generation = integer(p.at("generation"));
    const auto& pose = p.at("simulation_field_pose");
    const auto& model = p.at("simulation_ball_model");
    const bool allowed = p.at("allowed").get<bool>() && !pose.is_null();
    const bool playing = p.at("playing").get<bool>() && allowed;
    std::optional<ShotPose> shot_pose;
    if (!pose.is_null()) {
      vectorOf<3>(pose);
      // Pose2D receipt time is not the capture time of the relative ball.
      if (model.contains("shot_pose") && model.at("seen").get<bool>()) {
        const auto& capture = model.at("shot_pose");
        const auto us = integer(capture.at("us"));
        if (us >= 0 && us == integer(model.at("seen_us"))) {
          const auto& velocity = capture.at("velocity");
          shot_pose = ShotPose{simTime(us), number(capture.at("yaw")),
                               velocity.is_null() ? Eigen::Vector2f(0.f, 0.f) : vectorOf<2>(velocity),
                               p.at("away").get<bool>(), !velocity.is_null(), number(pose.at(2))};
        }
      }
      vectorOf<2>(model.at("position"));
      vectorOf<2>(model.at("velocity"));
      integer(model.at("frame_us"));
      integer(model.at("seen_us"));
      integer(model.at("seen_stamp_ns"));
    }
    const bool changed = generation_ != -1 && generation != generation_;
    if (changed) reset();
    if (!allowed || !permitted(now) || (playing_ && !playing)) stopForReferee(now);
    generation_ = generation;
    pitch_stamp_ = stamp;
    has_pose_ = !pose.is_null();
    shot_pose_ = shot_pose;
    pose_ = pose;
    model_ = model;
    allowed_ = allowed;
    playing_ = playing;
    return changed;
  }

  void heartbeat(const Json& h, const Json& b, Ns now) {
    const auto stamp = integer(h.at("sent_at_ns"));
    const auto session = h.at("session").get<std::string>();
    if (session.empty() || !b.is_object() || !fresh(stamp, now, config_.heartbeat_timeout) ||
        stamp <= heartbeat_ || (alive(now) && session_ != session)) return;
    if (!alive(now)) {
      clear();
      last_visual_start_id_.clear();
      last_visual_exit_id_.clear();
      session_ = session;
      lease_ = runtime_ + "-" + std::to_string(++connection_);
      last_request_ = last_ball_ = 0;
    }
    heartbeat_ = stamp;
    command_.recovery_allowed = owns(h) && b.value("recovery_allowed", false);
    if (!command_.recovery_allowed) command_.getup_attempts = 0;
  }

  void request(const std::string& uuid, const Json& h, const Json& b, Ns now, double sim) {
    const auto stamp = integer(h.at("sent_at_ns"));
    if (!owns(h) || !alive(now) || stamp < last_request_ || !fresh(stamp, now, config_.command_timeout)) return;
    const auto api = integer(h.at("api_id"));
    if (api == 2000) {
      clear();
    } else if (api == 2038) {
      const bool start = b.at("start").get<bool>();
      if (uuid.empty() || (start && (!permitted(now) || !playing_ || !ready_))) return;
      // Brain retries 2038 with a new timestamp but the original UUID.
      // A late retry must not erase a newer MOVE or visual session.
      auto& previous = start ? last_visual_start_id_ : last_visual_exit_id_;
      if (uuid == previous) return;
      const bool approach = start && b.value("walk_to_ball", false);
      previous = uuid;
      visual_acquired_ = false;
      visual_lost_at_ = -1.;
      command_.visual = start;
      command_.walk_to_ball = approach;
      command_.visual_id = uuid;
      if (!start) command_.ball.reset();
      stopWalk();
    } else if (permitted(now)) {
      if (api == 2001) {
        const Eigen::Vector3f velocity{number(b.at("vx")), number(b.at("vy")), number(b.at("vyaw"))};
        const auto mask = integer(b.value("arm_clearance_mask", Json(0)));
        if (mask < 0 || mask > 3) return;
        command_.velocity = velocity;
        command_.arm_clearance = unsigned(mask);
        walk_stamp_ = stamp;
        command_.intercept.reset();
        if (b.contains("intercept") && !mask) {
          // An invalid optional hint must not suppress the fallback MOVE.
          try { intercept(b.at("intercept"), now, sim, stamp); }
          catch (const std::exception&) {}
        }
      } else if (api == 2004) {
        const float pitch = number(b.at("pitch")), yaw = number(b.at("yaw"));
        command_.head_pitch = pitch;
        command_.head_yaw = yaw;
        command_.head_valid = true;
      } else if (api == 2008 && accepts_getup_ && command_.recovery_allowed) {
        const auto attempts = integer(b.at("max_attempts"));
        if (attempts >= 1 && attempts <= 10) command_.getup_attempts = int(attempts);
      }
    }
    last_request_ = stamp;
  }

  void observe(const Json& b, Ns now, double sim) {
    if (!permitted(now) || !playing_ || !alive(now) || !ready_ || !owns(b) ||
        b.at("protocol") != 2 || b.at("runtime_id") != runtime_ || b.at("kick_units") != "m/s") return;
    const Ns stamp = integer(b.at("stamp_ns")), until = integer(b.at("valid_until_ns"));
    const double age = number(b.at("real_ball_age_ms")) * .001;
    const double estimate = seconds(stamp, integer(b.at("estimate_stamp_ns")));
    const auto token = integer(b.at("pass_token"));
    if (stamp <= last_ball_ || !fresh(stamp, now, config_.ball_timeout) || until <= now ||
        age < 0. || age + seconds(until, stamp) > config_.ball_seen_timeout + .001 ||
        estimate < 0. || estimate > config_.ball_timeout || token < 0 || token > 126) return;
    const auto& snapshot = b.at("kick_snapshot");
    const auto v = vectorOf<6>(snapshot);
    bm::BallSample ball;
    ball.position = v.head<2>();
    ball.velocity = {number(b.at("vx")), number(b.at("vy"))};
    ball.direction = v[2];
    ball.power = snapshot.at(3).get<double>();
    bm::kickVelocityInput(ball.power);  // Validate m/s, leave normalization to MotionCore.
    ball.strong = b.at("kick_strong").get<bool>();
    ball.just_hit = b.value("kick_just_hit", false);
    ball.avoidance_side = std::clamp(b.value("avoidance_side", 0), -1, 2);
    ball.intercept_seconds = std::clamp(number(b.value("intercept_seconds", Json(0))), 0.f, 4.f);
    ball.controlled_approach = b.value("controlled_approach", false);
    ball.pass_token = unsigned(token);
    ball.request_stamp_ns = stamp;
    ball.received = sim - std::max(0., seconds(now, stamp));
    ball.estimated = ball.received - estimate;
    ball.last_seen = ball.received - age;
    ball.valid_until = sim + seconds(until, now);
    ball.reference_odometry = vectorOf<3>(b.at("reference_odometry"));
    ball.has_reference_odometry = ball.cognition_snapshot = ball.valid = true;
    const bool shot = b.value("open_shot", false);
    command_.kick_direction_field = b.contains("kick_direction_field")
        ? std::optional<float>{number(b.at("kick_direction_field"))} : std::nullopt;
    command_.open_shot = shot;
    command_.ball = ball;
    last_ball_ = stamp;
    ball_until_ = until;
  }

  Command command(Ns now, double sim) {
    sim_ = sim;
    if (!permitted(now) || !alive(now)) stopForReferee(now);
    if (visual_lost_at_ >= 0. && sim - visual_lost_at_ > .65) stopVisual();
    if (!fresh(walk_stamp_, now, config_.command_timeout)) stopWalk();
    if (command_.ball && (now >= ball_until_ || !fresh(last_ball_, now, config_.ball_timeout)))
      command_.ball.reset();
    Command c = command_;
    c.referee_stop = !permitted(now);
    if (c.intercept && (c.intercept->valid_until <= sim || now >= intercept_until_)) c.intercept.reset();
    if (c.ball && c.visual) {
      // Use the same robot-relative ball as Brain. DDS may deliver a pitch
      // frame just before its clock tick. Never advance last_seen on reuse.
      auto& ball = *c.ball;
      const auto seen = integer(model_.at("seen_us"));
      ball.valid = seen >= 0 && fresh(integer(model_.at("seen_stamp_ns")), now, config_.ball_seen_timeout);
      ball.estimated = ball.last_seen = std::min(sim, simTime(seen));
      ball.position = vectorOf<2>(model_.at("position"));
      ball.velocity = vectorOf<2>(model_.at("velocity"));
      c.shot_pose = shot_pose_;
      if (c.kick_direction_field)
        ball.direction = bm::normalizeAngle(*c.kick_direction_field - number(pose_.at(2)));
      ball.simulator_snapshot = true;
    }
    return c;
  }

  void feedback(const Result& r, Ns now) {
    accepts_getup_ = r.recovery_needed && r.recovery_phase == "fallen";
    if (!accepts_getup_) command_.getup_attempts = 0;
    ready_ = r.ready;
    if (r.recovery_needed || r.recovery_completed) {
      stopVisual();
    } else if (command_.visual && r.visual_id == command_.visual_id) {
      // Only an acquired walk-to-ball session tolerates a short dropout.
      // MotionCore still suppresses the kick until the ball is fresh again.
      if (r.output.visual_active) {
        visual_acquired_ = true;
        visual_lost_at_ = -1.;
      } else if (visual_acquired_) {
        if (!command_.walk_to_ball) stopVisual();
        else if (visual_lost_at_ < 0.) visual_lost_at_ = sim_;
      }
    }
    if (r.recovery_completed) completed_ = now;
    if (r.output.kick_started != kick_start_) {
      kick_start_ = r.output.kick_started;
      kick_ns_ = kick_start_ > 0. ? now : 0;
    }
  }

  bool poseFresh(Ns now) const { return has_pose_ && fresh(pitch_stamp_, now, .25); }

  Json status(const Result& r, Ns now, bool custom) const {
    const auto& o = r.output;
    const bool active = alive(now);
    const bool ready = active && custom && r.ready && poseFresh(now);
    const bool visual = ready && playing_ && permitted(now) && (o.visual_active || visual_lost_at_ >= 0.) &&
                        command_.visual && r.visual_id == command_.visual_id;
    const bool kicking = visual && o.visual_active && o.policy != bm::PolicyKind::walk && o.kick_started > 0.;
    const bool ack = active && custom && r.visual_id == command_.visual_id &&
                     (visual || (!command_.visual && !o.visual_active));
    return {{"protocol", 2}, {"stamp_ns", now}, {"runtime_id", runtime_},
            {"owner_session", session_}, {"owner", active ? "strategy" : "manual"}, {"lease", lease_},
            {"ready", ready}, {"state", r.recovery_running ? "getting_up" : ready ? "ready" : "preparing"},
            {"visual_active", visual}, {"visual_command_id", ack ? r.visual_id : ""},
            {"kick_speed_v2", true}, {"intercept_step_v1", true},
            {"policy", kicking ? bm::policyName(o.policy) : "walk"},
            {"kick_decision", bm::kickDecisionName(o.kick_decision)},
            {"kick_ball_range_m", o.kick_ball_range}, {"kick_target_mps", o.kick_target_speed},
            {"kick_detour", o.kick_detour}, {"ball_seen_age_ms", r.ball_seen_age_ms},
            {"pass_token", kicking ? o.kick_pass_token : 0},
            {"kick_request_stamp_ns", kicking ? o.kick_request_stamp_ns : 0},
            {"kick_started_ns", kicking ? kick_ns_ : 0},
            {"kick_started_sim_us", kicking ? std::llround((o.kick_started - 100.) * 1e6) : -1LL},
            {"fault", ""}, {"error", r.error}, {"stopping", false},
            {"recovery_enabled", config_.recovery.enabled}, {"recovery_needed", r.recovery_needed},
            {"recovery_running", r.recovery_running}, {"recovery_attempts", r.recovery_attempts},
            {"recovery_phase", r.recovery_phase}, {"recovery_completed_stamp_ns", completed_}};
  }

  Json odometry(const Result& r, Ns now, bool custom) const {
    const auto& o = r.odometry;
    return {{"protocol", 1}, {"runtime_id", runtime_}, {"stamp_ns", now},
            {"odometry_valid", custom && r.ready && poseFresh(now)}, {"pose", {o.x(), o.y(), o.z()}},
            {"simulation_field_pose", pose_}, {"simulation_ball_model", model_}};
  }

 private:
  bool alive(Ns now) const { return fresh(heartbeat_, now, config_.heartbeat_timeout); }
  bool permitted(Ns now) const { return allowed_ && poseFresh(now); }
  bool owns(const Json& h) const {
    return !session_.empty() && h.at("session") == session_ && h.at("lease") == lease_;
  }
  static bool fresh(Ns stamp, Ns now, double limit) {
    return stamp > 0 && seconds(now, stamp) >= -.05 && seconds(now, stamp) < limit;
  }

  void stopWalk() {
    command_.velocity.setZero();
    command_.arm_clearance = 0;
    command_.intercept.reset();
    walk_stamp_ = 0;
  }

  void stopVisual() {
    stopWalk();
    if (command_.visual) command_.visual_id.clear();
    command_.visual = command_.walk_to_ball = false;
    command_.ball.reset();
    visual_acquired_ = false;
    visual_lost_at_ = -1.;
  }

  void clear() {
    command_ = Command{};
    visual_acquired_ = false;
    visual_lost_at_ = -1.;
  }

  void stopForReferee(Ns now) {
    // A cancel may arrive during SET, before another pitch frame or inference.
    const auto cancel = !command_.visual && alive(now) ? command_.visual_id : std::string{};
    clear();
    command_.visual_id = cancel;
  }

  void intercept(const Json& i, Ns now, double sim, Ns sent) {
    if (i.at("runtime_id") != runtime_) return;
    const Ns estimate = integer(i.at("estimate_stamp_ns")), seen = integer(i.at("seen_stamp_ns"));
    if (seen <= 0 || seen > estimate || estimate > now) return;
    const double remaining = std::min({.18 - seconds(now, sent), .20 - seconds(now, estimate),
                                       .25 - seconds(now, seen)});
    bm::InterceptSample sample;
    sample.position = vectorOf<2>(i.at("position"));
    sample.velocity = vectorOf<2>(i.at("velocity"));
    sample.reference_odometry = vectorOf<3>(i.at("reference_odometry"));
    sample.seconds = number(i.at("seconds"));
    sample.yaw = number(i.at("yaw"));
    if (remaining <= 0. || sample.position.norm() > 6.f || sample.velocity.norm() > 12.f ||
        sample.seconds <= 0.f || sample.seconds > 4.f || std::abs(sample.yaw) > 3.142f) return;
    const auto sim_estimate = i.value("estimate_sim_us", Ns(-1)), sim_seen = i.value("seen_sim_us", Ns(-1));
    sample.estimated = sim_estimate >= 0 ? std::min(sim, simTime(sim_estimate)) : sim - seconds(now, estimate);
    sample.last_seen = sim_seen >= 0 ? std::min(sim, simTime(sim_seen)) : sim - seconds(now, seen);
    sample.valid_until = sim + remaining;
    intercept_until_ = now + Ns(remaining * 1e9);
    command_.intercept = sample;
  }

  const bm::Config config_;
  const std::string id_;
  std::string session_, lease_, runtime_, last_visual_start_id_, last_visual_exit_id_;
  Ns generation_ = -1, epoch_ = 0, connection_ = 0, heartbeat_ = 0, completed_ = 0, pitch_stamp_ = 0;
  Ns last_request_ = 0, last_ball_ = 0, walk_stamp_ = 0, ball_until_ = 0, intercept_until_ = 0, kick_ns_ = 0;
  double kick_start_ = 0., sim_ = 0., visual_lost_at_ = -1.;
  Json pose_, model_;
  std::optional<ShotPose> shot_pose_;
  bool has_pose_ = false, allowed_ = false, playing_ = false, ready_ = false, accepts_getup_ = false;
  bool visual_acquired_ = false;
  Command command_;
};
} // namespace studio
