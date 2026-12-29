// Virtual K1 only. The factory RPC is used solely to read/switch robot mode.
// All joint targets, gains and torques come from this repository's motion stack.
#include "feedback.hpp"
#include "protocol.hpp"

#include <booster_interface/msg/low_cmd.hpp>
#include <booster_interface/msg/low_state.hpp>
#include <booster_msgs/msg/rpc_req_msg.hpp>
#include <booster_msgs/msg/rpc_resp_msg.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <unistd.h>

namespace studio {
using namespace std::chrono_literals;
using Request = booster_msgs::msg::RpcReqMsg;
using Response = booster_msgs::msg::RpcRespMsg;
using PoseStamped = geometry_msgs::msg::PoseStamped;
using State = booster_interface::msg::LowState;
using LowCmd = booster_interface::msg::LowCmd;
using String = std_msgs::msg::String;

volatile std::sig_atomic_t stopping = 0;
void stop(int) { stopping = 1; }

Ns wallNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
}

void warmup(bm::OnnxPolicy& policy) {
  const auto check = [](const auto& values) {
    for (float v : values)
      if (!std::isfinite(v)) throw std::runtime_error("nonfinite ONNX output");
  };
  check(policy.infer(bm::PolicyKind::walk, std::vector<float>(bm::kWalkInput)));
  check(policy.infer(bm::PolicyKind::shoot, std::vector<float>(bm::kKickInput)));
  check(policy.inferGetUp(true, bm::GetUpInput{}));
  check(policy.inferGetUp(false, bm::GetUpInput{}));
}

class Player : public rclcpp::Node {
  static constexpr int custom = 3, damping = 0, walk = 2;
 public:
  Player(const std::string& name, const bm::Config& config, bm::OnnxPolicy& policy,
         const std::string& dir)
      : Node("bs_motion", "/k1_demo/" + name), name_(name), file_(dir + "/" + name + ".motion"),
        id_(name + "-" + std::to_string(getpid()) + "-" + std::to_string(wallNs())),
        config_(config), controller_(config, policy), protocol_(config, id_) {
    const std::string robot = "/" + name;
    const std::string rpc = "/LocoApiTopic/" + name;
    const std::string base = "/k1_demo/" + name + "/bhuman_motion/";
    const auto latest = rclcpp::QoS(1).best_effort();
    joints_ = create_publisher<LowCmd>(robot + "/joint_ctrl", 1);
    modes_ = create_publisher<Request>(rpc + "Req", 10);
    status_ = create_publisher<Response>(base + "status", 1);
    odometry_ = create_publisher<Response>(base + "odometry", 1);
    cmd_.cmd_type = LowCmd::CMD_TYPE_SERIAL;
    cmd_.motor_cmd.resize(bm::kJoints);
    for (auto& motor : cmd_.motor_cmd) motor.weight = 1.f;
    // LowState has no timestamp. Studio publishes this robot's head pose
    // on the same 50 Hz physics cycle. Use only its simulation timestamp,
    // avoiding five subscriptions to the high-rate global /clock.
    clock_ = create_subscription<PoseStamped>(robot + "/head_pose_stamped", latest, [this](const PoseStamped& msg) {
      const auto& stamp = msg.header.stamp;
      if (stamp.sec < 0 || stamp.nanosec >= 1000000000u) return;
      const Ns us = Ns(stamp.sec) * 1000000 + stamp.nanosec / 1000;
      if (us == sim_us_) return;
      if (us < sim_us_) {
        reset();
        feedback_ = {};
        engaged_ = false;
        mode_ = -1;
        queries_.clear();
        last_query_ = last_switch_ = {};
      }
      sim_us_ = us;
      feedback_.clock = Steady::now();
      step(feedback_.clock);
    });
    low_ = create_subscription<State>(robot + "/low_state", latest, [this](const State& msg) {
      if (msg.motor_state_serial.size() < bm::kJoints) return invalidFrame();
      for (std::size_t i = 0; i < bm::kJoints; ++i) {
        sensors_.q[i] = msg.motor_state_serial[i].q;
        sensors_.dq[i] = msg.motor_state_serial[i].dq;
      }
      for (int i = 0; i < 3; ++i) {
        sensors_.rpy[i] = msg.imu_state.rpy[i];
        sensors_.gyro[i] = msg.imu_state.gyro[i];
      }
      sensors_.time = simTime(sim_us_);
      sensors_.stamp_ns = wallNs();
      if (!sensors_.valid()) return invalidFrame();
      feedback_.sensor_us = sim_us_;
      feedback_.sensor = Steady::now();
      step(feedback_.sensor);
    });
    reply_ = create_subscription<Response>(rpc + "Resp", 10, [this](const Response& msg) {
      parse([&] { receiveMode(msg); });
    });
    pitch_ = create_subscription<String>(base + "pitch", 1, [this](const String& msg) {
      parse([&] { if (protocol_.pitch(Json::parse(msg.data), wallNs())) reset(false); });
    });
    heartbeat_ = create_subscription<Request>(base + "heartbeat", 4, [this](const Request& msg) {
      parse([&] { protocol_.heartbeat(Json::parse(msg.header), Json::parse(msg.body), wallNs()); });
    });
    request_ = create_subscription<Request>(base + "request", 10, [this](const Request& msg) {
      parse([&] { protocol_.request(msg.uuid, Json::parse(msg.header), Json::parse(msg.body),
                                    wallNs(), simTime(sim_us_)); });
    });
    ball_ = create_subscription<Request>(base + "ball_observation", 1, [this](const Request& msg) {
      parse([&] { protocol_.observe(Json::parse(msg.body), wallNs(), simTime(sim_us_)); });
    });
    tick_ = create_wall_timer(10ms, [this] { tick(); });
  }

  void release() {
    if (!engaged_ && mode_ != custom) return;
    const auto now = Steady::now();
    const bool standing = fresh(now) && sensors_.rpy.head<2>().cwiseAbs().maxCoeff() < config_.arm_angle &&
                          !result_.recovery_needed;
    changeMode(standing ? walk : damping, now);
    engaged_ = false;
    // Give DDS a chance to deliver the final request before the publisher exits.
    modes_->wait_for_all_acked(200ms);
  }

 private:
  template<class F> void parse(F callback) {
    try { callback(); }
    catch (const std::exception& e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000, "Invalid motion packet: %s", e.what());
    }
  }

  void reset(bool reset_protocol = true) {
    if (reset_protocol) protocol_.reset();
    controller_.reset();
    result_ = {};
    last_frame_ = last_used_ = {};
    last_us_ = -1;
  }

  void invalidFrame() {
    feedback_.sensor_us = -1;
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000, "Missing or invalid serial feedback");
  }

  bool fresh(Time now) const {
    return feedback_.fresh(now, sim_us_, config_.sensor_timeout);
  }

  void receiveMode(const Response& msg) {
    auto found = queries_.find(msg.uuid);
    if (found == queries_.end()) return;
    const auto sent = found->second;
    queries_.erase(found);
    if (sent <= feedback_.mode || Steady::now() - sent >= Feedback::timeout) return;
    if (integer(Json::parse(msg.header).at("status")) != 0) return;
    const auto mode = integer(Json::parse(msg.body).at("mode"));
    if (mode < 0 || mode > INT_MAX) return;
    feedback_.mode = sent;
    mode_ = int(mode);
    if (mode_ != custom && engaged_) {
      engaged_ = false;
      reset();
    }
  }

  std::string rpc(int api, const Json& body) {
    Request req;
    req.uuid = id_ + "-" + std::to_string(++sequence_);
    req.header = Json{{"api_id", api}, {"expect_response", true}}.dump();
    req.body = body.dump();
    modes_->publish(req);
    return req.uuid;
  }

  void changeMode(int mode, Time now) {
    queries_.clear();  // A reply to a pre-switch query cannot confirm the switch.
    mode_ = -1;
    last_switch_ = now;
    rpc(2000, {{"mode", mode}});
  }

  void publish(const bm::Joints& q, const bm::Joints& kp, const bm::Joints& kd, const bm::Joints& tau) {
    for (std::size_t i = 0; i < bm::kJoints; ++i) {
      auto& m = cmd_.motor_cmd[i];
      m.q = q[i];
      m.kp = kp[i];
      m.kd = kd[i];
      m.tau = tau[i];
      m.dq = 0.f;
    }
    joints_->publish(cmd_);
  }

  void step(Time now) {
    if (!fresh(now) || !feedback_.confirmed(now) || feedback_.sensor == last_used_ || sim_us_ == last_us_) return;
    if (!engaged_) {
      if (mode_ < 0) return;
      if (mode_ != custom) {
        if (now - last_switch_ < 500ms) return;
        publish(sensors_.q, config_.kp, config_.kd, {});
        changeMode(custom, now);
      }
      engaged_ = true;
    }
    sensors_.time = simTime(sim_us_);
    const auto ns = wallNs();
    result_ = controller_.step(sensors_, protocol_.command(ns, sensors_.time));
    publish(result_.q, result_.kp, result_.kd, result_.tau);
    protocol_.feedback(result_, ns);
    last_us_ = sim_us_;
    last_used_ = feedback_.sensor;
    last_frame_ = now;
    ++frames_;
  }

  void tick() {
    const auto now = Steady::now();
    if (now - last_query_ >= 200ms) {
      for (auto it = queries_.begin(); it != queries_.end();) {
        if (now - it->second >= Feedback::timeout) it = queries_.erase(it);
        else ++it;
      }
      queries_[rpc(2017, Json::object())] = last_query_ = now;
    }
    const bool valid = fresh(now) && feedback_.confirmed(now);
    if (feedback_.lost(valid, sim_us_, config_.mode_timeout) &&
        (engaged_ || (mode_ == custom && now - last_switch_ >= 500ms))) {
      changeMode(damping, now);
      engaged_ = false;
      reset();
    }
    if (now - last_report_ < 32ms) return;
    last_report_ = now;
    const bool taken = valid && engaged_ && mode_ == custom && now - last_frame_ < Feedback::timeout;
    const Ns ns = wallNs();
    const auto status = protocol_.status(result_, ns, taken);
    Response msg;
    msg.header = "{}";
    msg.body = status.dump();
    status_->publish(msg);
    msg.body = protocol_.odometry(result_, ns, taken).dump();
    odometry_->publish(msg);
    const auto& o = result_.output;
    const std::string policy = result_.recovery_needed ? result_.recovery_phase : bm::policyName(o.policy);
    if (taken && o.kick_started > 0. && o.kick_ball_range < .6f &&
        (sim_us_ < last_kick_log_ || sim_us_ - last_kick_log_ >= 100000)) {
      last_kick_log_ = sim_us_;
      std::cout << "[K1 kick] " << name_ << " sim_us=" << sim_us_ << " policy=" << policy
                << " request_ns=" << o.kick_request_stamp_ns << " ball_xy_m=" << o.kick_observed_ball.x()
                << "," << o.kick_observed_ball.y() << " direction_rad=" << o.kick_direction
                << " phase=" << o.kick_phase << " seen_ms=" << result_.ball_seen_age_ms
                << " shot_projected=" << result_.shot_projected << std::endl;
    }
    const bool ready = status.at("ready").get<bool>();
    const bool waiting = sim_us_ < 0 || now - feedback_.clock >= Feedback::timeout;
    Json info = {{"mode", feedback_.confirmed(now) ? mode_ : -1}, {"custom", taken}, {"ready", ready},
                 {"policy", policy}, {"waiting_clock", waiting}, {"walking", o.walking},
                 {"visual_active", status.at("visual_active")}, {"token", status.at("pass_token")},
                 {"error", result_.error}};
    if (info != previous_) {
      std::cout << "[K1] " << name_ << " mode=" << info.at("mode") << " policy=" << policy
                << " ready=" << ready << " walking=" << o.walking << " visual_active=" << info.at("visual_active")
                << " token=" << info.at("token") << " speed_mps=" << o.kick_target_speed
                << " decision=" << bm::kickDecisionName(o.kick_decision) << " sim_us=" << sim_us_
                << " frames=" << frames_ << " error=" << result_.error << std::endl;
      previous_ = info;
    }
    if (now - last_write_ < 500ms) return;
    last_write_ = now;
    info["pid"] = getpid();
    info["sim_us"] = sim_us_;
    info["frames"] = frames_;
    std::ofstream out(file_ + ".tmp");
    out << info.dump() << '\n';
    out.close();
    if (!out) throw std::runtime_error("cannot write " + file_);
    std::filesystem::rename(file_ + ".tmp", file_);
  }

  const std::string name_, file_, id_;
  const bm::Config config_;
  Controller controller_;
  Protocol protocol_;
  bm::Sensors sensors_;
  Result result_;
  Json previous_;
  LowCmd cmd_;
  Ns sim_us_ = -1, last_us_ = -1, frames_ = 0, sequence_ = 0;
  Ns last_kick_log_ = -100000;
  int mode_ = -1;
  bool engaged_ = false;
  std::map<std::string, Time> queries_;
  Feedback feedback_;
  Time last_query_{}, last_switch_{}, last_frame_{}, last_used_{}, last_report_{}, last_write_{};
  rclcpp::Publisher<LowCmd>::SharedPtr joints_;
  rclcpp::Publisher<Request>::SharedPtr modes_;
  rclcpp::Publisher<Response>::SharedPtr status_, odometry_;
  rclcpp::Subscription<PoseStamped>::SharedPtr clock_;
  rclcpp::Subscription<State>::SharedPtr low_;
  rclcpp::Subscription<String>::SharedPtr pitch_;
  rclcpp::Subscription<Response>::SharedPtr reply_;
  rclcpp::Subscription<Request>::SharedPtr heartbeat_, request_, ball_;
  rclcpp::TimerBase::SharedPtr tick_;
};
} // namespace studio

int main(int argc, char** argv) {
  using namespace studio;
  try {
    if (argc != 3) throw std::invalid_argument("usage: bs_motion robot{1..10}|--self-test SHARE");
    const std::string name(argv[1]), share(argv[2]);
    auto config = bm::Config::load(share + "/config/k1.yaml");
    configureSimulation(config);
    bm::OnnxPolicy policy(share + "/models");
    warmup(policy);
    if (name == "--self-test") {
      std::cout << "K1 ONNX walk, kick, fast stand-up and timed get-up passed" << std::endl;
      return 0;
    }
    const char* dir = std::getenv("K1_STUDIO_STATE_DIR");
    const bool valid_robot = name == "robot10" ||
        (name.size() == 6 && name.compare(0, 5, "robot") == 0 && name[5] >= '1' && name[5] <= '9');
    if (!dir || !*dir || !valid_robot)
      throw std::invalid_argument("expected a Studio 5v5 player and K1_STUDIO_STATE_DIR");
    rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
    std::signal(SIGTERM, stop);
    std::signal(SIGINT, stop);
    auto player = std::make_shared<Player>(name, config, policy, dir);
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(player);
    try {
      while (!stopping && rclcpp::ok()) executor.spin_once(20ms);
    } catch (...) {
      player->release();
      throw;
    }
    player->release();
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[K1] bs_motion: " << e.what() << std::endl;
    return 1;
  }
}
