// Same B-Human MotionCore as hardware; transport and inference owned by Python.
// See LICENSE.bhuman. No SDK, ROS or ONNX C++ library is needed for this bridge.
#include "bhuman_motion/core.hpp"
#include "bhuman_motion/get_up_motion.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
namespace bm = bhuman_motion;
namespace {
using Inference = int (*)(int, const float*, int, float*, int);
thread_local std::string last_error;
struct CallbackPolicy : bm::Policy, bm::GetUpPolicy {
  Inference callback;
  explicit CallbackPolicy(Inference fn) : callback(fn) {
    if (!fn) throw std::invalid_argument("missing inference callback");
  }
  template<std::size_t N> std::array<float,N> run(int kind, const float* input, int size) {
    std::array<float,N> result{};
    if (callback(kind, input, size, result.data(), N) != 0 ||
        !std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
      throw std::runtime_error("simulation policy inference failed");
    return result;
  }
  std::array<float,13> infer(bm::PolicyKind kind, const std::vector<float>& input) override {
    return run<13>(kind == bm::PolicyKind::walk ? 0 : 1, input.data(), input.size());
  }
  bm::Joints inferGetUp(bool fast, const bm::GetUpInput& input) override {
    return run<bm::kJoints>(fast ? 2 : 3, input.data(), fast ? bm::kFastGetUpInput : bm::kTimedGetUpInput);
  }
};
struct Simulation {
  bm::Config config;
  CallbackPolicy policy;
  bm::MotionCore core;
  bm::GetUpMotion getup;
  bm::Sensors sensors;
  std::optional<bm::InterceptSample> intercept;
  explicit Simulation(const char* path, Inference fn)
      : config(bm::Config::load(path, true)), policy(fn), core(config, policy), getup(config, policy) {}
};
template<class F> int checked(F fn) {
  try { fn(); last_error.clear(); return 0; }
  catch (const std::exception& e) { last_error=e.what(); return -1; }
}
}
extern "C" {
const char* bhm_error() { return last_error.c_str(); }
void* bhm_create(const char* config, Inference callback) {
  try { return new Simulation(config, callback); }
  catch (const std::exception& e) { last_error=e.what(); return nullptr; }
}
void bhm_destroy(void* handle) { delete static_cast<Simulation*>(handle); }
int bhm_observe(void* handle, double now, const float* q, const float* dq,
                const float* rpy, const float* gyro, int translate) {
  return checked([&] {
    auto& s=*static_cast<Simulation*>(handle);
    std::copy_n(q,22,s.sensors.q.begin()); std::copy_n(dq,22,s.sensors.dq.begin());
    s.sensors.rpy=Eigen::Map<const Eigen::Vector3f>(rpy);
    s.sensors.gyro=Eigen::Map<const Eigen::Vector3f>(gyro);
    s.sensors.time=now; s.sensors.stamp_ns=static_cast<int64_t>(now*1e9);
    if (!s.sensors.valid()) throw std::invalid_argument("invalid 22-joint sensor snapshot");
    s.core.observe(s.sensors, translate != 0);
  });
}
int bhm_start(void* handle, double now) {
  return checked([&] { static_cast<Simulation*>(handle)->core.start(now); });
}
int bhm_ball_snapshot_v2(void* handle, const double* values, int valid, int strong, int just_hit,
                         int avoidance_side, unsigned token, int64_t stamp, int controlled, double intercept_seconds,
                         const double* kick_velocity) {
  return checked([&] {
    bm::BallSample b;
    if (valid) {
      b.position={float(values[0]),float(values[1])}; b.velocity={float(values[2]),float(values[3])};
      if (kick_velocity) b.kick_velocity.emplace(float(kick_velocity[0]), float(kick_velocity[1]));
      b.direction=values[4]; b.power=values[5]; b.received=values[6]; b.estimated=values[7];
      b.last_seen=values[8]; b.valid_until=values[9];
      b.reference_odometry={float(values[10]),float(values[11]),float(values[12])};
      b.has_reference_odometry=true; b.valid=true; b.strong=strong != 0;
      b.pass_token=token; b.request_stamp_ns=stamp;
      b.cognition_snapshot=b.simulator_snapshot=true;
      b.controlled_approach=controlled != 0; b.intercept_seconds=intercept_seconds;
      b.just_hit=just_hit != 0; b.avoidance_side=std::clamp(avoidance_side,-1,2);
    }
    static_cast<Simulation*>(handle)->core.setBall(b);
  });
}
int bhm_ball_snapshot(void* handle, const double* values, int valid, int strong, int just_hit,
                      int avoidance_side, unsigned token, int64_t stamp, int controlled, double intercept_seconds) {
  return bhm_ball_snapshot_v2(handle, values, valid, strong, just_hit, avoidance_side, token, stamp,
                              controlled, intercept_seconds, nullptr);
}
// Versioned extensions leave the original 13-double snapshot ABI intact.
// [kind, x, y, radius, speed, waypoint x/y, additional (x,y,r)...].
int bhm_clear_arms(void* handle) {
  return checked([&] { static_cast<Simulation*>(handle)->core.clearArms(); });
}
int bhm_ball_guard(void* handle, unsigned arms, const double* values, unsigned size) {
  return checked([&] {
    auto& core = static_cast<Simulation*>(handle)->core;
    auto sample = core.ballSample();
    sample.arm_mask = arms & 3u;
    if (size) {
      auto& c = sample.constraint;
      if (!values || size < 7 || size > 31 || (size-7)%3 || (values[0]!=1 && values[0]!=2))
        throw std::invalid_argument("invalid ball guard");
      c.count = 0;
      c.kind = values[0]==1 ? bm::ApproachConstraint::Kind::fallen : bm::ApproachConstraint::Kind::post;
      c.center = {float(values[1]),float(values[2])};
      c.radius = values[3]; c.speed = values[4];
      c.waypoint = {float(values[5]),float(values[6])};
      for (unsigned i=7;i<size;i+=3)
        c.guards[c.count++] = {float(values[i]),float(values[i+1]),float(values[i+2])};
    }
    core.setBall(sample);
  });
}
int bhm_arms(void* handle, unsigned mask, unsigned keeper) {
  static_cast<Simulation*>(handle)->core.setArmClearance(mask,keeper);
  return 0;
}
unsigned bhm_arm_status(void* handle) {
  const auto& out = static_cast<Simulation*>(handle)->core.output();
  return out.arm_requested | (out.arm_clearance_active<<2) | (out.contact<<4) | (out.keeper_active<<6);
}
// Optional diagnostics for the last completed policy step. Keep the 96-float
// bhm_step ABI intact, including for older Studio agents using this library.
const char* bhm_kick_status_v1(void* handle, int* detour, int* braking, float* range, float* speed) {
  const auto& out = static_cast<Simulation*>(handle)->core.output();
  *detour = out.kick_detour;
  *braking = out.braking;
  *range = out.kick_ball_range;
  *speed = out.kick_target_speed;
  return bm::kickDecisionName(out.kick_decision);
}
int bhm_planned_ball(void* handle, const double* values, int valid, int strong, int just_hit, int avoidance_side) {
  return bhm_ball_snapshot(handle, values, valid, strong, just_hit, avoidance_side, 0, 0, 0, 0.);
}
// Optional MOVE observation in simulator clock coordinates. Values are
// position[2], velocity[2], odometry[3], estimate, seen, deadline, seconds, yaw.
int bhm_walk_intercept(void* handle, const double* values) {
  return checked([&] {
    auto& hint=static_cast<Simulation*>(handle)->intercept;
    if (!values) { hint.reset(); return; }
    bm::InterceptSample sample;
    sample.position={float(values[0]),float(values[1])};
    sample.velocity={float(values[2]),float(values[3])};
    sample.reference_odometry={float(values[4]),float(values[5]),float(values[6])};
    sample.estimated=values[7]; sample.last_seen=values[8]; sample.valid_until=values[9];
    sample.seconds=values[10]; sample.yaw=values[11];
    hint=sample;
  });
}
int bhm_ball(void* handle, const double* values, int valid, int strong) {
  return bhm_planned_ball(handle, values, valid, strong, 0, 0);
}
// output: q[22], kp[22], kd[22], tau[22], odometry[3], preparing, walking, visual, policy, height.
int bhm_step(void* handle, double now, double dt, const float* velocity,
             int visual, float pitch, float yaw, float* out) {
  return checked([&] {
    auto& s=*static_cast<Simulation*>(handle);
    if (!std::isfinite(dt)) throw std::invalid_argument("invalid simulation step interval");
    // Python supplies elapsed simulation time between policy calls. A delayed
    // call must advance the full interval so gait phase follows physics time.
    s.core.advance(std::max(dt,0.));
    const auto o=s.core.step(now,Eigen::Map<const Eigen::Vector3f>(velocity),visual != 0,pitch,yaw,true,
                             s.intercept ? &*s.intercept : nullptr);
    for (int j=0;j<22;++j) {
      out[j]=o.q[j]+s.config.calibration[j]; out[22+j]=s.config.kp[j];
      out[44+j]=s.config.kd[j]; out[66+j]=j==1 ? std::clamp((out[j]-43.f*bm::kPi/180.f)*5.f,0.f,7.f) : 0.f;
    }
    for (int j=0;j<3;++j) out[88+j]=s.core.odometry()[j];
    out[91]=o.preparing; out[92]=o.walking; out[93]=o.visual_active;
    out[94]=o.policy==bm::PolicyKind::walk ? 0 : o.policy==bm::PolicyKind::pass ? 1 : 2;
    out[95]=s.core.kinematics().torso_to_ground.translation().z();
  });
}
int bhm_snapshot(void* handle, float* pose) {
  return checked([&] {
    auto& s=*static_cast<Simulation*>(handle);
    for (int j=0;j<3;++j) pose[j]=s.core.odometry()[j];
    pose[3]=s.core.kinematics().torso_to_ground.translation().z();
  });
}
int bhm_resume(void* handle, double now) {
  return checked([&] { static_cast<Simulation*>(handle)->core.resumeAfterGetUp(now); });
}
int bhm_getup_start(void* handle, double now, int fast) {
  return checked([&] { auto& s=*static_cast<Simulation*>(handle);
    s.core.stop(); s.getup.start(fast != 0,now,s.sensors,s.core.kinematics()); });
}
int bhm_getup_step(void* handle, double now, int standing, float* out) {
  int result=0;
  const int code=checked([&] {
    auto& s=*static_cast<Simulation*>(handle);
    const auto& geometry=s.core.kinematics();
    const Eigen::AngleAxisf rotation(geometry.torso_to_ground.rotation());
    const float tilt=(rotation.axis().head<2>()*rotation.angle()).cwiseAbs().maxCoeff();
    const bool still=s.sensors.gyro.cwiseAbs().maxCoeff() <= s.config.recovery.gyro_limit &&
        std::all_of(s.sensors.dq.begin()+10,s.sensors.dq.end(),[](float v){ return std::abs(v)<=.5f; });
    const bool handoff=bm::timedStandHandoff(s.config.recovery, tilt, geometry.torso_to_ground.translation().z(),
                                             geometry.head_to_ground.translation().z(), still);
    const auto state=s.getup.update(now,s.sensors,geometry,standing != 0,handoff);
    const auto cmd=s.getup.command(s.sensors);
    for (int j=0;j<22;++j) {out[j]=cmd.q[j];out[22+j]=cmd.kp[j];out[44+j]=cmd.kd[j];out[66+j]=cmd.tau[j];}
    result=state==bm::GetUpResult::stood_up ? 1 : state==bm::GetUpResult::retry ? 2 : 0;

  });
  return code<0 ? code : result;
}
}
