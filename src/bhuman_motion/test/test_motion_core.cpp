#include "bhuman_motion/core.hpp"
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace bm = bhuman_motion;
namespace {
void check(bool value, const char* what) { if (!value) throw std::runtime_error(what); }
void near(float a, float b, const char* what) { check(std::abs(a - b) < 1e-5f, what); }
class FakePolicy final : public bm::Policy {
 public:
  std::array<float, 13> infer(bm::PolicyKind kind, const std::vector<float>& input) override {
    last_kind = kind;
    observation = input;
    std::array<float, 13> output{};
    output[0] = hip_correction;
    output[12] = .2f;
    if (invalid) output[0] = std::numeric_limits<float>::quiet_NaN();
    return output;
  }
  bm::PolicyKind last_kind = bm::PolicyKind::walk;
  std::vector<float> observation;
  bool invalid = false;
  float hip_correction = 0.f;
};
bm::Sensors sensors(double time) {
  bm::Sensors s;
  s.time = time;
  for (int leg : {10, 16}) { s.q[leg] = -.2f; s.q[leg + 3] = .4f; s.q[leg + 4] = -.25f; }
  return s;
}
bm::BallSample ball(double time, double power, float distance = .5f) {
  bm::BallSample sample;
  sample.position = Eigen::Vector2f(distance, .1f);
  sample.velocity = Eigen::Vector2f(.2f, -.1f);
  sample.direction = .25f;
  sample.power = power;
  sample.received = sample.last_seen = time;
  sample.valid = true;
  return sample;
}
} // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 2, "config argument required");
    const auto config = bm::Config::load(argv[1]);
    {
      bm::Joints q{};
      const auto upright = bm::computeKinematics(q, Eigen::Vector3f::Zero());
      near(upright.torso_to_ground.translation().z(), .47469f, "K1 straight-leg hip height");
      near(upright.head_to_ground.translation().x(), .0076f, "feet-centred ground origin plus K1 neck offset");
      near(upright.head_to_ground.translation().z(), .79959f, "head link ends before camera extrinsic");
      const auto yawed = bm::computeKinematics(q, {0.f, 0.f, 1.3f});
      check(upright.head_to_ground.matrix().isApprox(yawed.head_to_ground.matrix(), 1e-5f),
            "world yaw must not rotate local camera projection twice");
      q[0] = .4f; q[1] = .6f; q[13] = .7f; // head turns; left knee raises left foot
      const Eigen::Vector3f rpy(.13f, -.09f, 1.2f);
      const auto tilted = bm::computeKinematics(q, rpy);
      const Eigen::Matrix3f full = (Eigen::AngleAxisf(rpy.z(), Eigen::Vector3f::UnitZ()) *
          Eigen::AngleAxisf(rpy.y(), Eigen::Vector3f::UnitY()) *
          Eigen::AngleAxisf(rpy.x(), Eigen::Vector3f::UnitX())).toRotationMatrix();
      check((tilted.torso_to_ground.rotation().transpose()*Eigen::Vector3f::UnitZ()).isApprox(
            full.transpose()*Eigen::Vector3f::UnitZ(), 1e-5f), "measured gravity preserved by yaw-free tilt");
      const auto feet = bm::forwardKinematics(q);
      const Eigen::Vector3f left = tilted.torso_to_ground*feet.left;
      const Eigen::Vector3f right = tilted.torso_to_ground*feet.right;
      near(std::min(left.z(), right.z()), 0.f, "lower sole defines ground height");
      near(left.x()+right.x(), 0.f, "ground origin follows feet midpoint x");
      near(left.y()+right.y(), 0.f, "ground origin follows feet midpoint y");
      const auto expected_rotation = tilted.torso_to_ground.rotation() *
          Eigen::AngleAxisf(q[0], Eigen::Vector3f::UnitZ()) * Eigen::AngleAxisf(q[1], Eigen::Vector3f::UnitY());
      check(tilted.head_to_ground.rotation().isApprox(expected_rotation, 1e-5f), "measured head yaw then pitch");
    }
    {
      const auto rad = [](float degrees) { return degrees*bm::kPi/180.f; };
      FakePolicy policy;
      bm::MotionCore core(config, policy);
      auto initial = sensors(30.);
      initial.rpy.z() = rad(165.f);
      core.observe(initial);
      core.start(30.);
      auto before_fall = sensors(30.02);
      before_fall.rpy.z() = rad(179.f);
      core.observe(before_fall);
      const auto pre_fall_odom = core.odometry();
      near(pre_fall_odom.z(), rad(14.f), "initial takeover sets the IMU reference");
      core.stop();
      auto lying = sensors(31.);
      lying.rpy = {1.3f, 1.55f, rad(-42.f)};
      lying.q[13] = 1.2f;
      core.observe(lying, false);
      check(core.odometry().isApprox(pre_fall_odom), "lying pose cannot move odometry");
      auto upright = sensors(32.);
      upright.rpy.z() = rad(-136.f);
      core.observe(upright, false);
      core.resumeAfterGetUp(32.);
      near(core.odometry().z(), rad(59.f), "preserve the net +45-degree turn through the IMU wrap");
      auto settling = sensors(32.1);
      settling.rpy.z() = rad(-131.f);
      settling.q[13] = .9f;
      core.observe(settling, false);
      near(core.odometry().z(), rad(64.f), "include the turn while settling exactly once");
      check(core.odometry().head<2>().isApprox(pre_fall_odom.head<2>()), "no foot odometry until standing settles");
      core.stop();
      auto next_takeover = sensors(33.);
      next_takeover.rpy.z() = rad(-60.f);
      core.observe(next_takeover);
      core.start(33.);
      near(core.odometry().z(), rad(64.f), "explicit takeover still preserves the last odometry heading");
    }
    {
      auto sample = ball(10., 3.4, 3.f);
      sample.position.y() = 0.f; sample.velocity.setZero(); sample.direction = 0.f;
      auto approach = bm::predictBallApproach(sample, config);
      near(approach.horizon, 1.5f, "arrival time from axis speed limits");
      near(approach.target.x(), 2.6f, "stationary ball retains old 400 mm kick offset");
      sample.velocity = {0.f, 1.f};
      approach = bm::predictBallApproach(sample, config);
      near(approach.ball.y(), 1.1625f, "lateral approach leads rolling ball with friction");
      const auto pitch = bm::Config::loadHardware(argv[1]);
      const auto path = std::filesystem::path(argv[1]).parent_path() / "ball_physics.yaml";
      const float a = YAML::LoadFile(path.string())["ball_physics"]["rolling_deceleration"].as<float>();
      const auto real = bm::predictBallApproach(sample, pitch);
      const float t = std::min(real.horizon, 1.f / a);
      near(real.ball.y(), t - .5f*a*t*t, "hardware approach must use the shared pitch until the ball stops");
      near(sample.position.y(), 0.f, "approach never rewrites physical ball");
      sample.velocity = {-4.f, 0.f};
      approach = bm::predictBallApproach(sample, config);
      near(approach.ball.x(), 2.5f, "incoming crossing target is limited to 500 mm ahead along path");
      sample.position = {.1f, 0.f}; sample.velocity = {1.f, 0.f};
      approach = bm::predictBallApproach(sample, config);
      near(approach.horizon, 1.f, "minimum arrival horizon");
      near(approach.velocity_used, .05f, "near ball lead velocity softened");
      near(approach.ball.x(), .10416667f, "slow ball lead stops at friction stopping point");
      sample.position.x() = 10.f;
      near(bm::predictBallApproach(sample, config).horizon, 2.f, "maximum arrival horizon");
      auto no_prediction = config; no_prediction.approach_prediction = false;
      near(bm::predictBallApproach(sample, no_prediction).target.x(), 9.6f, "explicit prediction opt-out");
      // The near kick policy keeps its real ball input with prediction enabled.
      FakePolicy kick_policy;
      bm::MotionCore kick_core(config, kick_policy);
      kick_core.observe(sensors(10.)); kick_core.start(10.);
      kick_core.step(11.1, Eigen::Vector3f::Zero(), false, 0, 0);
      sample = ball(11.2, 3.4, .4f); sample.velocity = {1.f, 0.f};
      kick_core.setBall(sample); kick_core.step(11.2, Eigen::Vector3f::Zero(), true, 0, 0);
      near(kick_policy.observation[6], .04f, "kick uses current physical ball, not interception waypoint");
      check(!kick_core.output().approach_valid, "prediction is only the walk approach branch");
    }
    {
      FakePolicy timing_policy;
      bm::MotionCore timing_core(config, timing_policy);
      timing_core.observe(sensors(100.)); timing_core.start(100.);
      timing_core.step(101.1, Eigen::Vector3f::Zero(), false, 0, 0);
      auto sample = ball(101.95, 3.4, .4f);
      sample.position.y() = 0.; sample.velocity = {1.f, 0.f}; sample.direction = 0.;
      sample.last_seen = 101.75; sample.estimated = 101.9;
      sample.has_reference_odometry = true;
      sample.reference_odometry = {.10f, .05f, .2f};
      timing_core.setBall(sample);
      timing_core.step(102., Eigen::Vector3f::Zero(), true, 0, 0);
      near(timing_policy.observation[6]*10, .10f+.4985f*std::cos(.2f), "ball referenced to sender odometry, not arrival pose");
      near(timing_policy.observation[7]*10, .05f+.4985f*std::sin(.2f), "100 ms ball propagation, not 250 ms camera age");
      near(timing_policy.observation[51]*10, .97f*std::cos(.2f), "ball velocity transformed with position");
      near(timing_policy.observation[52]*10, .97f*std::sin(.2f), "friction and reference rotation");
      near(timing_policy.observation[8], .2f/bm::kPi, "kick direction transformed from sender frame");
      // Repeating the same sample must not compound prediction.
      timing_core.setBall(sample);
      timing_core.step(102., Eigen::Vector3f::Zero(), true, 0, 0);
      near(timing_policy.observation[7]*10, .05f+.4985f*std::sin(.2f), "prediction never mutates input ball");
      sample.cognition_snapshot = true;
      timing_core.setBall(sample);
      timing_core.step(102., Eigen::Vector3f::Zero(), true, 0, 0);
      near(timing_policy.observation[6]*10, .4f, "B-Human kick consumes cognition ball x unchanged");
      near(timing_policy.observation[7], 0.f, "B-Human kick consumes cognition ball y unchanged");
      near(timing_policy.observation[51]*10, 1.f, "B-Human kick consumes cognition velocity unchanged");
      near(timing_policy.observation[8], .2f/bm::kPi, "only kick heading is adjusted for execution yaw");
      sample.valid_until = 102.01;
      timing_core.setBall(sample);
      check(!timing_core.ballFresh(102.02), "sender occlusion deadline does not get extended by transport timeout");
      sample.valid_until = 0.;
      sample.received = 102.21; // fresh publication must not hide an old estimate
      timing_core.setBall(sample);
      check(!timing_core.ballFresh(102.22), "estimate age bound independent of publication age");
      sample = ball(103., 3.4, .4f);
      sample.position.y() = 0.; sample.velocity = {.03f, 0.f};
      sample.estimated = 103.; sample.has_reference_odometry = true;
      timing_core.setBall(sample);
      timing_core.step(103.2, Eigen::Vector3f::Zero(), true, 0, 0);
      near(timing_policy.observation[6]*10, .4015f, "rolling stops without reversing");
      near(timing_policy.observation[51], 0.f, "stopped rolling velocity is zero");
    }
    {
      FakePolicy policy;
      bm::MotionCore core(config, policy);
      core.observe(sensors(70.)); core.start(70.);
      core.step(71.10, Eigen::Vector3f::Zero(), false, 0, 0);
      bm::InterceptSample intercept;
      intercept.position = {.45f, .26f};
      intercept.velocity = {-1.8f, -.35f};
      intercept.estimated = 71.11;
      intercept.last_seen = 71.06;
      intercept.valid_until = 71.32;
      intercept.seconds = .24f;
      const Eigen::Vector3f fallback(.45f, -.35f, 0.f);
      auto result = core.step(71.12, fallback, false, 0, 0, false, &intercept);
      check(result.intercept_active && result.intercept_left_swing && result.walking &&
            policy.last_kind == bm::PolicyKind::walk, "standing starts the intercept toward the ball with the walk policy");
      check(result.intercept_step.y() > 0.f && std::abs(result.intercept_step.x()) <= .10001f &&
            core.internalVelocity().isApprox(result.intercept_step), "terminal geometry directly replaces stale fallback velocity");
      auto next = intercept;
      next.estimated = 71.42; next.last_seen = 71.36; next.valid_until = 71.58;
      core.advance(.31); // .527 at the fake policy's 1.7 Hz
      result = core.step(71.43, fallback, false, 0, 0, false, &next);
      check(result.intercept_active && !result.intercept_left_swing,
            "live walking selects the next swing from phase, not the same ball side every cycle");
      result = core.step(71.46, fallback, true, 0, 0, true, &next);
      check(!result.intercept_active, "an unrelated MOVE hint must not take over a kick request");
      auto incoming=ball(71.47,3.4,.49f);
      incoming.velocity={-1.8f,-.2f};
      incoming.intercept_seconds=.27f;
      core.setBall(incoming);
      result=core.step(71.48,fallback,true,0,0,true);
      check(result.visual_active && result.intercept_active && result.kick_decision==bm::KickDecision::interception &&
            result.policy==bm::PolicyKind::walk && result.kick_started==0.,
            "the kick snapshot asks to block without ending the walking-kick request or reporting adoption");
      incoming.received=incoming.last_seen=71.49;
      incoming.position={-.04f,.15f};
      incoming.velocity={-1.f,-1.f};
      core.setBall(incoming);
      result=core.step(71.50,fallback,true,0,0,true);
      check(!result.intercept_active && result.policy==bm::PolicyKind::pass,
            "a hinted ball already across the feet does not suppress the learned kick");
      incoming.received=incoming.last_seen=71.51;
      incoming.position={.02f,.1f}; // still in front of the origin, already past the toe target
      incoming.velocity={-1.8f,0.f};
      core.setBall(incoming);
      result=core.step(71.52,fallback,true,0,0,true);
      check(!result.intercept_active && result.policy==bm::PolicyKind::pass,
            "a kick hint without a remaining intercept step does not inhibit inference");
      incoming.received=incoming.last_seen=71.53;
      incoming.velocity.setZero();
      core.setBall(incoming);
      result=core.step(71.54,fallback,true,0,0,true);
      check(result.visual_active && !result.intercept_active && result.policy==bm::PolicyKind::pass,
            "after the block, the same request resumes learned kicking next frame");
      result = core.step(71.62, fallback, false, 0, 0, false, &next);
      check(!result.intercept_active, "expired intercept request falls back to ordinary walking");
      next.estimated = 71.63; next.valid_until = 71.8;
      result = core.step(71.65, fallback, false, 0, 0, false, &next);
      check(!result.intercept_active, "a new estimate epoch must not hide stale camera observations");

      auto crossing = intercept;
      crossing.position = {.18f,.05f};
      crossing.velocity = {-1.8f,0.f};
      crossing.estimated = 71.66;
      crossing.last_seen = 71.64;
      crossing.valid_until = 71.84;
      crossing.seconds = .09f;
      result = core.step(71.68, fallback, false, 0, 0, false, &crossing);
      check(result.intercept_active && result.intercept_time < .065f,
            "a still valid receive hint predicts only the remaining transport interval");
      result = core.step(71.78, fallback, false, 0, 0, false, &crossing);
      check(!result.intercept_active && result.policy==bm::PolicyKind::walk,
            "an unexpired packet must not steer after the ball has crossed");
    }
    {
      FakePolicy phasePolicy;
      bm::MotionCore motion(config,phasePolicy);
      motion.observe(sensors(55.)); motion.start(55.);
      motion.step(56.10,Eigen::Vector3f::Zero(),false,0,0);
      auto request=ball(56.12,3.,.6f);
      request.position.y()=-.3f; request.direction=0.;
      request.pass_token=22; request.request_stamp_ns=100;
      motion.setBall(request);
      auto output=motion.step(56.12,Eigen::Vector3f::Zero(),true,0,0,true);
      near(output.kick_phase,.5f,"right-side approach starts on B-Human's right phase");
      check(output.kick_pass_token==22 && output.kick_started==56.12 &&
            output.kick_request_stamp_ns==100,"inference reports the selected atomic request");
      request.request_stamp_ns=101; motion.setBall(request);
      output=motion.step(56.14,Eigen::Vector3f::Zero(),true,0,0,true);
      check(output.kick_started==56.12 && output.kick_request_stamp_ns==101,
            "new ball estimates do not move the start of the same skill");
      request.pass_token=23; request.request_stamp_ns=102; motion.setBall(request);
      output=motion.step(56.16,Eigen::Vector3f::Zero(),true,0,0,true);
      check(output.kick_started==56.16 && output.kick_pass_token==23,
            "a new pass starts at the first inference using it");
    }
    {
      FakePolicy policy;
      bm::MotionCore motion(config, policy);
      motion.observe(sensors(100.));
      motion.start(100.);
      auto s = sensors(102.);
      motion.observe(s);
      s.time = 102.004; // The binary representation is just below an exact 4 ms gap.
      s.q[10] += .002f;
      motion.observe(s);
      motion.setBall(ball(s.time, 3.));
      motion.step(s.time, Eigen::Vector3f::Zero(), true, 0., 0., true);
      near(policy.observation[23], .05f, "4 ms joint gap feeds 0.5 rad/s and not twice that velocity");
    }
    near(bm::kickVelocityInput(3.), .30f, "3 m/s maps directly to input .30");
    near(bm::kickVelocityInput(3.4), .34f, "upper end of model envelope");
    for (double invalid : {-1., 0., 4., 105.5, std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()}) {
      bool rejected = false;
      try { bm::kickVelocityInput(invalid); } catch (const std::invalid_argument&) { rejected = true; }
      check(rejected, "invalid/legacy kick speed rejected");
    }

    FakePolicy policy;
    bm::MotionCore core(config, policy);
    core.observe(sensors(10.));
    core.start(10.);
    policy.hip_correction = .1f;
    core.setBall(ball(10.5, 3.4));
    core.step(10.5, Eigen::Vector3f(.4f, .2f, .3f), true, 0.f, 0.f);
    check(core.output().preparing && policy.observation.size() == 344, "standing policy must run during preparation");
    check(policy.last_kind == bm::PolicyKind::walk && !core.output().visual_active && !core.output().walking,
          "preparation suppresses walking/kick commands but keeps balance inference");
    near(core.output().q[10], -.1f, "preparation must apply network feedback, not a fixed offset pose");
    for (int index : {320, 321, 322, 323, 324})
      near(policy.observation[index], 0.f, "preparation uses zero speed and standing phase");
    policy.hip_correction = 0.f;
    core.observe(sensors(11.02));
    core.step(11.02, Eigen::Vector3f::Zero(), false, 0.f, 0.f);
    check(policy.observation.size() == 344, "walk observation size");
    near(policy.observation[2], -1.f, "projected gravity");
    near(policy.observation[6], 0.f, "joint offset removed");
    near(policy.observation[18], 0.f, "last action offset removed");

    core.setBall(ball(11.04, 3.));
    core.step(11.04, Eigen::Vector3f::Zero(), true, 0.f, 0.f);
    check(policy.last_kind == bm::PolicyKind::pass, "soft model selected");
    check(policy.observation.size() == 59, "kick observation size");
    near(policy.observation[6], .05f, "ball m * .1, not mm twice");
    near(policy.observation[8], .25f/bm::kPi, "direction normalized by pi");
    near(policy.observation[48], 0.f, "soft kick flag");
    near(policy.observation[51], .02f, "ball velocity scaling");
    near(policy.observation[54], std::sin(.25f), "sin(direction)");
    near(policy.observation[56], .30f, "target speed reaches the actual model input");

    auto strong=ball(11.06, 3.4); strong.strong=true;
    core.setBall(strong);
    core.step(11.06, Eigen::Vector3f::Zero(), true, 0.f, 0.f);
    check(policy.last_kind == bm::PolicyKind::shoot, "explicit flag selects strong kick");
    near(policy.observation[48], 1.f, "strong flag");
    near(policy.observation[56], .34f, "configured shot strength reaches the model input");
    // A negotiated distance kick uses the main model without enabling the
    // strong flag. Exercise the tensor with a separate controller/clock.
    {
      FakePolicy rated_policy;
      bm::MotionCore rated(config, rated_policy);
      rated.observe(sensors(20.));
      rated.start(20.);
      auto aligned = ball(21.02,std::sqrt(2.4));
      aligned.direction = .2f;
      rated.setBall(aligned);
      rated.step(21.02,Eigen::Vector3f::Zero(),true,0.f,0.f);
      check(rated_policy.last_kind == bm::PolicyKind::pass, "distance kicks do not select strong mode");
      near(rated_policy.observation[48],0.f,"distance kicks are not strong shots");
      near(rated_policy.observation[56],std::sqrt(2.4f)*.1f,"4m range converted to model speed");
      auto oblique = ball(21.04,std::sqrt(2.4));
      oblique.direction = -2.48f;
      rated.setBall(oblique);
      rated.step(21.04,Eigen::Vector3f::Zero(),true,0.f,0.f);
      check(rated_policy.last_kind == bm::PolicyKind::walk && rated.output().approach_valid,
            "logged backwards request goes to the walking approach instead of the kick model");
      auto atFeet = ball(21.06,3.4,.32f);
      atFeet.position.y()=0.f;
      atFeet.velocity.setZero();
      atFeet.direction=2.35f;
      rated.setBall(atFeet);
      rated.step(21.06,Eigen::Vector3f::Zero(),true,0.f,0.f);
      check(rated_policy.last_kind == bm::PolicyKind::walk && rated_policy.observation[320]<=0.f,
            "a close ball at a large redirect angle must not get a forward approach step");
    }
    {
      FakePolicy policy;
      auto limits=config;
      limits.upper[10]=.3f;
      bm::MotionCore core(limits,policy);
      core.observe(sensors(30.));
      core.start(30.);
      policy.hip_correction=1.f;
      auto request=ball(31.02,3.);
      core.setBall(request);
      const auto contact=core.step(31.02,Eigen::Vector3f::Zero(),true,0.f,0.f,true);
      near(contact.q[10],.3f,"the physical joint command respects the configured limit");
      auto turned=sensors(31.04);
      turned.rpy.z()=.15f;
      core.observe(turned);
      const auto next=core.step(31.04,Eigen::Vector3f::Zero(),true,0.f,0.f,true);
      near(policy.observation[35],1.f,"the kick network sees its previous unmodified action");
      near(next.kick_direction,.10f,"command heading accounts for odometry since the ball request");
      near(policy.observation[54],std::sin(next.kick_direction),"audited heading is the same as model input");
      near(next.kick_target_speed,3.f,"audited power belongs to the model that produced the joints");
    }
    {
      FakePolicy pass_policy;
      bm::MotionCore passing(config, pass_policy);
      passing.observe(sensors(25.));
      passing.start(25.);
      for (int i = 0; i < 19; ++i) {
        const double now = 26.04 + i*.02;
        auto input = ball(now,3.);
        input.just_hit = true;
        input.pass_token = 52;
        input.avoidance_side = i==1 ? 1 : i>=5 ? -1 : 0;
        passing.setBall(input);
        passing.step(now,Eigen::Vector3f::Zero(),true,0.f,0.f,true);
        if (i < 9) {
          check(pass_policy.last_kind==bm::PolicyKind::pass,
                "a single detour frame does not interrupt near-ball inference");
          check(passing.output().kick_pass_token == 52, "report the token used by the current inference");
          near(pass_policy.observation[48],0.f,"precision mode is independent of strong shot mode");
          near(pass_policy.observation[50],1.f,"B-Human just-hit flag reaches the model tensor");
          near(pass_policy.observation[56],.30f,"current path does not change pass speed");
        } else check(pass_policy.last_kind==bm::PolicyKind::walk,
                     "a persistent obstacle path still prevents ball model inference");
      }
      check(pass_policy.last_kind==bm::PolicyKind::walk && passing.output().kick_decision==bm::KickDecision::detour,
            "current near obstacle selects the walking detour");
      check(passing.output().kick_pass_token == 0, "a walking detour cannot acknowledge the requested pass");
      auto clear = ball(26.42,3.);
      passing.setBall(clear);
      passing.step(26.42,Eigen::Vector3f::Zero(),true,0.f,0.f,true);
      check(pass_policy.last_kind==bm::PolicyKind::pass,"a new pass does not inherit the old detour");
      clear = ball(26.60,3.);
      clear.just_hit = true;
      clear.pass_token = 53;
      passing.setBall(clear);
      passing.step(26.60,Eigen::Vector3f::Zero(),true,0.f,0.f,true);
      check(pass_policy.last_kind==bm::PolicyKind::pass && passing.output().kick_pass_token==53,
            "after the detour only the latest pass is acknowledged");
      clear.received = clear.last_seen = 26.62;
      clear.direction = 2.2f;
      passing.setBall(clear);
      passing.step(26.62,Eigen::Vector3f::Zero(),true,0.f,0.f,true);
      check(pass_policy.last_kind==bm::PolicyKind::pass && !passing.output().approach_valid,
            "changing the requested direction does not interrupt an active walking kick");
      auto blocked = ball(26.64,3.);
      blocked.avoidance_side=2;
      passing.setBall(blocked);
      passing.step(26.64,Eigen::Vector3f::Zero(),true,0.f,0.f,true);
      check(pass_policy.last_kind==bm::PolicyKind::walk && passing.output().kick_decision==bm::KickDecision::blocked,
            "fully blocked route immediately inhibits kick");
    }
    {
      // Blue #5: a walking detour, a two-frame gap, then both sides blocked.
      FakePolicy policy;
      bm::MotionCore motion(config,policy);
      motion.observe(sensors(30.)); motion.start(30.);
      auto tick=[&](double t,int hint,bool visual=true,bool restart=false) {
        auto sample=ball(t,3.4,.56f);
        sample.avoidance_side=hint; sample.strong=true; sample.controlled_approach=restart;
        motion.setBall(sample);
        return motion.step(t,Eigen::Vector3f::Zero(),visual,0.f,0.f,true);
      };
      check(tick(31.10,-1).kick_decision==bm::KickDecision::detour, "start on a real detour");
      for (double t:{31.12,31.14}) {
        const auto pending=tick(t,0);
        check(pending.policy==bm::PolicyKind::walk && pending.kick_decision==bm::KickDecision::path_clearing &&
              !pending.approach_valid && !pending.kick_started && !pending.kick_target_speed,
              "brief gap between obstacles neither claims a kick nor follows the old detour");
      }
      check(tick(31.16,2).kick_decision==bm::KickDecision::blocked,"a new hard block preempts immediately");
      check(tick(31.18,0).kick_decision==bm::KickDecision::path_clearing &&
            tick(31.20,0).kick_decision==bm::KickDecision::path_clearing &&
            tick(31.22,0).policy==bm::PolicyKind::shoot, "rearm promptly when the same path stays clear");
      tick(31.24,2);
      check(tick(31.26,0,false).kick_decision==bm::KickDecision::no_request &&
            tick(31.28,0).policy==bm::PolicyKind::shoot, "cancel clears the old approach");
      check(tick(31.30,2,true,true).kick_decision==bm::KickDecision::blocked &&
            tick(31.32,0,true,true).policy==bm::PolicyKind::shoot, "controlled restarts still use their own gate");
    }
    {
      auto arm_config = config;
      arm_config.arm_clearance = true;
      FakePolicy arms_policy;
      bm::MotionCore arms(arm_config, arms_policy);
      arms.observe(sensors(20.));
      arms.start(20.);
      for(int i=1; i<=90; ++i)
        arms.step(20.+i*.02, Eigen::Vector3f::Zero(), false,0.f,0.f);
      const auto normal = arms.output().q;
      arms.setArmClearance(1);
      for(int i=91; i<=120; ++i)
        arms.step(20.+i*.02, Eigen::Vector3f::Zero(), false,0.f,0.f);
      check(arms.output().arm_clearance_active == 0,"stationary robot must not retract");
      for(int i=121; i<=230; ++i)
        arms.step(20.+i*.02, Eigen::Vector3f(.30f,0.f,0.f), false,0.f,0.f);
      check(arms.output().q[2] > normal[2]+.2f,"only requested arm withdraws");
      near(arms.output().q[6],normal[6],"opposite arm keeps its normal gait");
      arms.setArmClearance(0);
      arms.step(24.62,Eigen::Vector3f(.3f,0.f,0.f),false,0.f,0.f);
      check(arms.output().arm_clearance_active == 1,"brief visual loss holds the arm back");
      for(int i=232; i<=292; ++i)
        arms.step(20.+i*.02,Eigen::Vector3f(.3f,0.f,0.f),false,0.f,0.f);
      check(arms.output().arm_clearance_active == 0,"clear path returns to normal gait");
    }
    strong=ball(11.08, 3.4, 1.6f); strong.strong=true;
    core.setBall(strong);
    core.step(11.08, Eigen::Vector3f::Zero(), true, 0.f, 0.f);
    check(policy.last_kind == bm::PolicyKind::shoot, "kick hysteresis keeps near model");
    core.setBall(ball(11.10, 3.4, 2.f));
    core.step(11.10, Eigen::Vector3f::Zero(), true, 0.f, 0.f);
    check(policy.last_kind == bm::PolicyKind::walk, "far ball uses walk model");
    core.setBall(ball(11.12, 3.4, 1.6f));
    core.step(11.12, Eigen::Vector3f::Zero(), true, 0.f, 0.f);
    check(policy.last_kind == bm::PolicyKind::walk, "approach hysteresis prevents chatter");
    core.setBall(ball(11.14, 3.4));
    core.step(11.14, Eigen::Vector3f::Zero(), false, 0.f, 0.f);
    check(policy.last_kind == bm::PolicyKind::walk && !core.output().visual_active, "exit overrides fresh kick messages");
    core.step(12., Eigen::Vector3f::Zero(), true, 0.f, 0.f);
    check(policy.last_kind == bm::PolicyKind::walk && !core.output().visual_active, "stale ball cannot kick");

    // All signed velocity axes survive the adapter and occupy indices 320..322.
    for (int i = 0; i < 60; ++i) core.step(12.02 + i * .02, Eigen::Vector3f(-.3f, -.2f, -.3f), false, 0.f, 0.f);
    near(policy.observation[320], -.3f, "reverse velocity in m/s");
    near(policy.observation[321], -.2f, "right strafe in m/s");
    near(policy.observation[322], -.3f, "clockwise yaw in rad/s");
    for (int i = 0; i < 150; ++i) core.step(13.22 + i * .02, Eigen::Vector3f::Zero(), false, 0.f, 0.f);
    check(!core.output().walking, "zero command settles to stand");
    near(policy.observation[323], 0.f, "stand phase cosine is zero");
    near(policy.observation[324], 0.f, "stand phase sine is zero");
    policy.invalid = true;
    bool rejected = false;
    try { core.step(17., Eigen::Vector3f::Zero(), false, 0.f, 0.f); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "non-finite network action rejected");
    // Exercise clipping all the way to the network input, in both directions.
    // Each axis is tested separately because translation is reduced during fast turns.
    for (int axis = 0; axis < 3; ++axis) {
      for (float sign : {-1.f, 1.f}) {
        FakePolicy speed_policy;
        bm::MotionCore speed_core(config, speed_policy);
        speed_core.observe(sensors(20.));
        speed_core.start(20.);
        Eigen::Vector3f request = Eigen::Vector3f::Zero();
        request[axis] = sign * 10.f;
        for (int i = 0; i < 220; ++i)
          speed_core.step(20.02 + i * .02, request, false, 0.f, 0.f);
        const float expected = sign * (axis == 0 ? 2.f : axis == 1 ? 1.5f : 1.8f);
        near(speed_policy.observation[320 + axis], expected, "signed command saturates at new speed ceiling");
        for (int other = 0; other < 3; ++other)
          if (other != axis) near(speed_policy.observation[320 + other], 0.f, "unused speed axis remains zero");
      }
    }
    // High yaw must not suppress all translation, as the former 90 deg/s
    // envelope did at the newly requested 1.8 rad/s ceiling.
    FakePolicy combined_policy;
    bm::MotionCore combined(config, combined_policy);
    combined.observe(sensors(30.));
    combined.start(30.);
    for (int i = 0; i < 220; ++i)
      combined.step(30.02 + i * .02, Eigen::Vector3f(10.f, 10.f, 10.f), false, 0.f, 0.f);
    check(combined_policy.observation[320] > 1.5f && combined_policy.observation[320] < 2.f,
          "fast turn retains reduced forward translation");
    check(combined_policy.observation[321] > 1.f && combined_policy.observation[321] < 1.5f,
          "fast turn retains reduced lateral translation");
    near(combined_policy.observation[322], 1.8f, "combined command respects yaw ceiling");
    {
      const bm::StopProfile brake{3.f, 4.f, .25f};
      const auto before = combined.internalVelocity();
      bm::InterceptSample incoming;
      incoming.position = {.45f, .26f};
      incoming.velocity = {-1.8f, -.35f};
      incoming.estimated = incoming.last_seen = 34.40;
      incoming.valid_until = 34.60;
      incoming.seconds = .24f;
      combined.setBall(ball(34.40, 3.4));
      const auto halted = combined.step(34.43, Eigen::Vector3f::Ones(), true, 0.f, 0.f, true, &incoming, &brake);
      check(!halted.visual_active && !halted.intercept_active && halted.policy == bm::PolicyKind::walk,
            "external stop supersedes a fresh kick and intercept");
      check((before - combined.internalVelocity()).isApprox(Eigen::Vector3f(.09f, .09f, .12f), 1e-5f),
            "stop uses elapsed time and independent translation and turn limits");
      for (int i = 1; i <= 50; ++i)
        combined.step(34.43 + i*.02, Eigen::Vector3f::Ones(), false, 0.f, 0.f, false, nullptr, &brake);
      check(combined.internalVelocity().isZero() && !combined.output().walking,
            "external stop settles without reversing despite a simultaneous move request");
      for (auto invalid : {bm::StopProfile{0.f, 4.f, .25f}, bm::StopProfile{3.f, -1.f, .25f},
                           bm::StopProfile{3.f, 4.f, std::numeric_limits<float>::quiet_NaN()}}) {
        bool rejected_stop = false;
        try { combined.step(35.45, Eigen::Vector3f::Zero(), false, 0.f, 0.f, false, nullptr, &invalid); }
        catch (const std::invalid_argument&) { rejected_stop = true; }
        check(rejected_stop, "invalid stop profile rejected");
      }
    }

    // Visual kick's far-ball approach uses the same walking limits. Refresh the
    // real-ball timestamp each tick; no fake hardware or actual motors are used.
    FakePolicy approach_policy;
    bm::MotionCore approach_core(config, approach_policy);
    approach_core.observe(sensors(40.));
    approach_core.start(40.);
    for (int i = 0; i < 220; ++i) {
      const double now = 40.02 + i * .02;
      auto sample = ball(now, 3.4);
      sample.position = Eigen::Vector2f(5.f, 0.f);
      sample.velocity.setZero(); // this speed/exit regression approaches a stationary ball
      sample.direction = 0.f;
      approach_core.setBall(sample);
      approach_core.step(now, Eigen::Vector3f::Zero(), true, 0.f, 0.f);
    }
    check(approach_policy.last_kind == bm::PolicyKind::walk && approach_core.output().visual_active,
          "far-ball visual session uses walking policy");
    near(approach_policy.observation[320], 2.f, "visual approach reaches the shared forward ceiling");

    const auto walkKickSpeed = [](const bm::Config& settings, Eigen::Vector2f where,
                                  bool controlled=false, int detour=0) -> Eigen::Vector3f {
      FakePolicy policy;
      bm::MotionCore core(settings, policy);
      core.observe(sensors(40.));
      core.start(40.);
      for (int i=0; i<220; ++i) {
        const double now=40.02+i*.02;
        auto sample=ball(now,3.4);
        sample.position=where;
        sample.velocity.setZero();
        sample.direction=0.f;
        sample.avoidance_side=detour;
        sample.controlled_approach=controlled;
        core.setBall(sample);
        core.step(now,Eigen::Vector3f::Zero(),true,0.f,0.f,true);
      }
      check(policy.last_kind==bm::PolicyKind::walk && core.output().approach_valid,
            "a walking-kick speed sample is taken from the actual walking network input");
      return {policy.observation[320], policy.observation[321], policy.observation[322]};
    };
    near(walkKickSpeed(config,{3.20f,0.f}).x(),2.f,"clear open-play pursuit reaches full forward speed");
    check(walkKickSpeed(config,{2.34f,0.f}).x()<1.7f,
          "leave enough distance to decelerate from pursuit speed into the kick");
    near(walkKickSpeed(config,{-4.f,0.f}).z(),1.8f,"distant pursuit can use the full turn limit");
    const auto diagonal=walkKickSpeed(config,{3.39f,2.f});
    check(diagonal.x() > 1.35f && diagonal.y() > .90f && diagonal.y() < 1.15f,
          "distant diagonal pursuit uses both axes without maxing out both together");
    near(diagonal.x()/diagonal.y(),1.5f,"diagonal pursuit preserves the approach waypoint direction");
    const auto sideways=walkKickSpeed(config,{0.f,4.f});
    check(sideways.y() > 1.1f && sideways.y() < 1.3f,
          "large simultaneous turn trims the lateral speed available for distant pursuit");
    {
      FakePolicy sprintPolicy;
      bm::MotionCore sprint(config,sprintPolicy);
      sprint.observe(sensors(50.));
      sprint.start(50.);
      const auto tick = [&](int i,float range) {
        const double now=50.02+i*.02;
        auto sample=ball(now,3.4);
        sample.position={range,0.};
        sample.velocity.setZero();
        sprint.setBall(sample);
        sprint.step(now,Eigen::Vector3f::Zero(),true,0.f,0.f,true);
        return sprintPolicy.observation[320];
      };
      for (int i=0;i<120;++i) tick(i,5.f);
      check(tick(120,5.f)>1.9f,"clear sustained pursuit reaches the high end sooner than the default ramp");
      const auto before=tick(121,5.f);
      const auto after=tick(122,1.4f);
      near(before-after,.02f,"a close ball does not use the fast pursuit acceleration as the brake");
    }
    {
      FakePolicy sidePolicy;
      bm::MotionCore sidestep(config,sidePolicy);
      sidestep.observe(sensors(60.));
      sidestep.start(60.);
      for (int i=0;i<90;++i)
        sidestep.step(60.02+i*.02,Eigen::Vector3f(0.f,1.5f,0.f),false,0.f,0.f);
      check(sidePolicy.observation[321]>1.10f,"pure fast sidestep builds useful speed before one second");
      const float before=sidePolicy.observation[321];
      sidestep.step(61.82,Eigen::Vector3f(0.f,-1.5f,0.f),false,0.f,0.f);
      near(before-sidePolicy.observation[321],.02f,"sidestep reversal keeps the ordinary deceleration");
    }
    near(walkKickSpeed(config,{4.f,0.f},true).x(),.78f,"distant restart stays on a controlled approach");
    near(walkKickSpeed(config,{1.28f,0.f}).x(),.78f,"walking just outside kick range keeps a low speed");
    const auto bypass=walkKickSpeed(config,{4.f,0.f},false,1);
    check(bypass.x() > .20f && bypass.x() < .78f && bypass.y() > .20f && bypass.y() < .51f,
          "a distant obstacle detour does not use the clear pursuit envelope");
    auto slower=config;
    slower.vx_max=slower.remote_forward=.65f;
    slower.vy_max=slower.remote_lateral=.42f;
    slower.yaw_max=slower.remote_yaw=.8f;
    near(walkKickSpeed(slower,{4.f,0.f}).x(),.65f,"pursuit follows the deployment limit");
    near(walkKickSpeed(slower,{4.f,0.f},true).x(),.65f,"controlled approach respects a lower deployment limit");

    // Exit while approaching at full speed: accept a fresh walk target in the
    // very next inference, preserving acceleration limits rather than stopping.
    approach_core.step(44.42, Eigen::Vector3f(2.f, .4f, -.6f), false, 0.f, 0.f);
    check(approach_policy.last_kind == bm::PolicyKind::walk && !approach_core.output().visual_active &&
          approach_core.output().walking, "visual exit returns directly to ongoing walking");
    near(approach_policy.observation[320], 2.f, "exit does not force forward velocity to zero");
    near(approach_policy.observation[321], .02f, "fresh lateral target starts immediately with acceleration limit");
    near(approach_policy.observation[322], -.06f, "fresh yaw target starts immediately with acceleration limit");
    auto oblique = ball(44.44, 3.);
    oblique.position = {.44f, .64f};
    oblique.velocity.setZero();
    oblique.direction = -.7f;
    oblique.just_hit = true;
    approach_core.setBall(oblique);
    approach_core.step(44.44, Eigen::Vector3f::Zero(), true, 0.f, 0.f, true);
    check(approach_policy.last_kind == bm::PolicyKind::pass && !approach_core.output().approach_valid,
          "walking kick starts for an oblique fresh ball in range even in just-hit mode");
    oblique.received = oblique.last_seen = 44.46;
    oblique.position = {-.12f, .24f};
    approach_core.setBall(oblique);
    approach_core.step(44.46, Eigen::Vector3f::Zero(), true, 0.f, 0.f, true);
    check(approach_policy.last_kind == bm::PolicyKind::pass,
          "an active walking kick stays active as the ball passes behind the body");
    approach_core.step(45.22, Eigen::Vector3f::Ones(), true, 0.f, 0.f, true);
    check(approach_policy.last_kind == bm::PolicyKind::walk && !approach_core.output().visual_active,
          "walking kick immediately suppresses inference on an expired ball");
    approach_core.stop();
    check(!approach_core.output().approach_valid, "stopped core does not report a live approach target");
    for (int axis = 0; axis < 4; ++axis) {
      auto excessive = config;
      float* limits[] = {&excessive.vx_max, &excessive.vx_back_max, &excessive.vy_max, &excessive.yaw_max};
      *limits[axis] += .01f;
      bool rejected_limit = false;
      try { excessive.validate(); } catch (const std::invalid_argument&) { rejected_limit = true; }
      check(rejected_limit, "configuration above requested command ceilings rejected");
    }
    std::cout << "motion core contract checks passed\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
