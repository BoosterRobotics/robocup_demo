#include "bhuman_motion/core.hpp"
#include <robocup_common/ball_physics.hpp>
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace bhuman_motion {
namespace {
Joints readJoints(const YAML::Node& node, const char* name, bool degrees = false) {
  const auto values = node[name].as<std::vector<float>>();
  if (values.size() != kJoints) throw std::invalid_argument(std::string(name) + " must contain 22 K1 joints");
  Joints result{};
  for (std::size_t i = 0; i < kJoints; ++i)
    result[i] = values[i] * (degrees ? kPi / 180.f : 1.f);
  return result;
}
} // namespace

Config Config::load(const std::string& path) {
  const auto yaml = YAML::LoadFile(path);
  if (yaml["robot"].as<std::string>() != "K1") throw std::invalid_argument("this backend supports K1 only");
  Config c;
  c.interface = yaml["network_interface"].as<std::string>("");
  c.domain = yaml["domain_id"].as<int>(0);
  const auto remote = yaml["remote"];
  if (remote) {
    c.remote_topic = remote["topic"].as<std::string>(c.remote_topic);
    c.remote_deadzone = remote["deadzone"].as<float>(c.remote_deadzone);
    c.remote_forward = remote["forward"].as<float>(c.remote_forward);
    c.remote_backward = remote["backward"].as<float>(c.remote_backward);
    c.remote_lateral = remote["lateral"].as<float>(c.remote_lateral);
    c.remote_yaw = remote["yaw"].as<float>(c.remote_yaw);
  }
  const auto speed = yaml["speed"];
  c.vx_max = speed["forward"].as<float>();
  c.vx_back_max = speed["backward"].as<float>();
  c.vy_max = speed["lateral"].as<float>();
  c.yaw_max = speed["yaw"].as<float>();
  c.acceleration = speed["acceleration"].as<float>();
  c.yaw_acceleration = speed["yaw_acceleration"].as<float>();
  const auto limits = yaml["timing"];
  c.prepare_seconds = limits["prepare_seconds"].as<float>();
  c.stand_delay = limits["stand_delay"].as<float>();
  c.command_timeout = limits["command_timeout"].as<float>();
  c.heartbeat_timeout = limits["heartbeat_timeout"].as<float>();
  c.ball_timeout = limits["ball_timeout"].as<float>();
  if (limits["ball_friction"])
    throw std::invalid_argument("Remove timing.ball_friction; use robocup_common/config/ball_physics.yaml");
  if (const auto approach = yaml["ball_approach"]) {
    c.approach_prediction = approach["prediction"].as<bool>(c.approach_prediction);
    c.approach_time_min = approach["time_min"].as<float>(c.approach_time_min);
    c.approach_time_max = approach["time_max"].as<float>(c.approach_time_max);
    c.approach_velocity_distance_min = approach["velocity_distance_min"].as<float>(c.approach_velocity_distance_min);
    c.approach_velocity_distance_max = approach["velocity_distance_max"].as<float>(c.approach_velocity_distance_max);
    c.approach_close_velocity = approach["close_velocity"].as<float>(c.approach_close_velocity);
  }
  c.ball_seen_timeout = limits["ball_seen_timeout"].as<float>();
  c.sensor_timeout = limits["sensor_timeout"].as<float>();
  c.sensor_timeout_damping = limits["sensor_timeout_damping"].as<bool>(true);
  c.mode_timeout = limits["mode_timeout"].as<float>();
  c.control_deadline_damping = limits["control_deadline_damping"].as<bool>(true);
  c.fall_angle = yaml["fall_angle"].as<float>();
  c.arm_angle = yaml["arm_angle"].as<float>();
  c.arm_clearance = limits["arm_clearance"].as<bool>(false);
  if (const auto recovery = yaml["recovery"]) {
    c.recovery.enabled = recovery["enabled"].as<bool>(c.recovery.enabled);
    c.recovery.fall_wait = recovery["fall_wait"].as<double>(c.recovery.fall_wait);
    c.recovery.stable_time = recovery["stable_time"].as<double>(c.recovery.stable_time);
    c.recovery.gyro_limit = recovery["gyro_limit"].as<double>(c.recovery.gyro_limit);
    c.recovery.upright_angle = recovery["upright_angle"].as<double>(c.recovery.upright_angle);
    c.recovery.min_height = recovery["min_height"].as<double>(c.recovery.min_height);
    c.recovery.wait_timeout = recovery["wait_timeout"].as<double>(c.recovery.wait_timeout);
    c.recovery.getup_timeout = recovery["getup_timeout"].as<double>(c.recovery.getup_timeout);
    c.recovery.external_game_timeout = recovery["external_game_timeout"].as<double>(c.recovery.external_game_timeout);
    c.recovery.heartbeat_grace = recovery["heartbeat_grace"].as<double>(c.recovery.heartbeat_grace);
    c.recovery.authorization_stable = recovery["authorization_stable"].as<double>(c.recovery.authorization_stable);
  }
  c.kick_enter_distance = yaml["kick_enter_distance"].as<float>();
  if (const auto reentry = yaml["penalty_reentry"]) {
    c.reentry.enabled = reentry["enabled"].as<bool>(c.reentry.enabled);
    c.reentry.stable_time = reentry["stable_time"].as<double>(c.reentry.stable_time);
    c.reentry.game_timeout = reentry["game_timeout"].as<double>(c.reentry.game_timeout);
  }
  c.kick_exit_distance = yaml["kick_exit_distance"].as<float>();
  c.odom_x_scale = yaml["odometry_scale"]["x"].as<float>();
  c.odom_y_scale = yaml["odometry_scale"]["y"].as<float>();
  const auto joints = yaml["joints"];
  c.kp = readJoints(joints, "kp");
  c.kd = readJoints(joints, "kd");
  c.damping = readJoints(joints, "damping");
  c.calibration = readJoints(joints, "calibration_deg", true);
  c.lower = readJoints(joints, "lower_deg", true);
  c.upper = readJoints(joints, "upper_deg", true);
  c.validate();
  return c;
}

Config Config::loadHardware(const std::string& path, const std::string& physicsPath) {
  auto config = load(path);
  const auto calibration = physicsPath.empty()
      ? (std::filesystem::path(path).parent_path() / "ball_physics.yaml").string() : physicsPath;
  config.ball_friction = -static_cast<float>(robocup_common::loadRollingDeceleration(calibration));
  return config;
}

void Config::validate() const {
  if (!std::isfinite(reentry.stable_time) || reentry.stable_time < .5 || reentry.stable_time > 2. ||
      !std::isfinite(reentry.game_timeout) || reentry.game_timeout <= 0. || reentry.game_timeout > 2.)
    throw std::invalid_argument("invalid penalty reentry limits");
  for (double value : {recovery.fall_wait, recovery.stable_time, recovery.gyro_limit,
                      recovery.upright_angle, recovery.min_height, recovery.wait_timeout, recovery.getup_timeout,
                      recovery.heartbeat_grace, recovery.authorization_stable, recovery.external_game_timeout})
    if (!std::isfinite(value) || value <= 0.) throw std::invalid_argument("invalid recovery parameter");
  if (recovery.fall_wait < 2. || recovery.stable_time < .5 || recovery.upright_angle > arm_angle ||
      recovery.min_height < .4 || recovery.min_height > .5 || recovery.wait_timeout < recovery.fall_wait + recovery.stable_time ||
      recovery.getup_timeout < 5. || recovery.heartbeat_grace <= heartbeat_timeout ||
      recovery.heartbeat_grace > recovery.wait_timeout || recovery.authorization_stable < .5 ||
      recovery.external_game_timeout < .5 || recovery.external_game_timeout > 4.)
    throw std::invalid_argument("invalid K1 recovery handoff limits");
  if (!std::isfinite(ball_friction) || ball_friction >= 0.f)
    throw std::invalid_argument("ball_friction must be finite and negative");
  for (float value : {approach_time_min, approach_time_max, approach_velocity_distance_min,
                      approach_velocity_distance_max, approach_close_velocity})
    if (!std::isfinite(value) || value <= 0.f) throw std::invalid_argument("invalid ball approach parameters");
  if (approach_time_min > approach_time_max || approach_time_max > 2.f ||
      approach_velocity_distance_min >= approach_velocity_distance_max)
    throw std::invalid_argument("invalid ball approach horizon/distance range");
  if (remote_topic.rfind("rt/", 0) != 0 || !std::isfinite(remote_deadzone) ||
      remote_deadzone < 0.f || remote_deadzone >= .5f)
    throw std::invalid_argument("invalid remote topic or deadzone");
  for (const auto& pair : {std::pair{remote_forward, vx_max}, {remote_backward, vx_back_max},
                          {remote_lateral, vy_max}, {remote_yaw, yaw_max}})
    if (!std::isfinite(pair.first) || pair.first <= 0.f || pair.first > pair.second)
      throw std::invalid_argument("remote speed exceeds motion limits");
  for (float x : {vx_max, vx_back_max, vy_max, yaw_max, acceleration, yaw_acceleration,
      prepare_seconds, stand_delay, command_timeout, heartbeat_timeout, ball_timeout,
      ball_seen_timeout, sensor_timeout, mode_timeout, fall_angle, arm_angle,
      kick_enter_distance, kick_exit_distance,
      odom_x_scale, odom_y_scale})
    if (!std::isfinite(x) || x <= 0.f) throw std::invalid_argument("motion parameters must be finite and positive");
  if (domain < 0 || domain > 232 || kick_enter_distance >= kick_exit_distance ||
      arm_angle >= fall_angle || prepare_seconds < .5f || sensor_timeout > .15f ||
      ball_seen_timeout > 1.f || vx_max > kMaxVx || vx_back_max > kMaxVx || vy_max > kMaxVy || yaw_max > kMaxYaw)
    throw std::invalid_argument("configuration exceeds the K1 deployment envelope");
  for (std::size_t i = 0; i < kJoints; ++i) {
    if (!std::isfinite(kp[i]) || !std::isfinite(kd[i]) || !std::isfinite(damping[i]) ||
        !std::isfinite(calibration[i]) || !std::isfinite(lower[i]) || !std::isfinite(upper[i]) ||
        kp[i] <= 0.f || kp[i] > 100.f || kd[i] < 0.f || kd[i] > 10.f || damping[i] < 0.f ||
        damping[i] > 10.f || lower[i] >= upper[i])
      throw std::invalid_argument("invalid K1 joint limits or gains");
  }
}
} // namespace bhuman_motion
