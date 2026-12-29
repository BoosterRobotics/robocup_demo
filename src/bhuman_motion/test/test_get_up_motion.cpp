#include "bhuman_motion/get_up_motion.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace bm = bhuman_motion;
using Result = bm::GetUpResult;
constexpr float rad(float deg) { return deg * bm::kPi / 180.f; }
void check(bool ok, const char* label) { if (!ok) throw std::runtime_error(label); }
void near(float actual, float expected, const char* label) { check(std::abs(actual-expected) < .0001f, label); }

struct Policy : bm::GetUpPolicy {
  bm::GetUpInput last{};
  bm::Joints output{};
  int calls = 0;
  bool used_fast = false;
  bm::Joints inferGetUp(bool fast, const bm::GetUpInput& input) override {
    used_fast = fast; last = input; ++calls;
    return output;
  }
};

int main(int argc, char** argv) {
  try {
    check(argc == 2, "requires a config path");
    auto c = bm::Config::load(argv[1]);
    c.calibration[10] = .1f;
    Policy p;
    bm::GetUpMotion motion(c, p);
    bm::Sensors s;
    s.time = 10.; s.q[10] = -.1f; s.gyro << .2f, -.4f, .6f; s.dq[10] = 2.f;
    s.rpy.y() = rad(90);
    auto k = bm::computeKinematics(s.q, s.rpy);
    motion.start(true, 10., s, k);
    p.output[0] = 200.f; p.output[10] = 200.f;
    check(motion.update(10., s, k, false) == Result::running && p.calls == 1 && p.used_fast, "fast policy starts directly");
    near(p.last[0], .2f, "fast gyro comes first");
    near(p.last[3], 1.f, "gravity in body coordinates");
    near(p.last[6+10], 0.f, "offset and calibrated hip input");
    near(p.last[6+22+10], .2f, "velocity scaled by .1");
    near(p.last[6+44+10], 0.f, "first fast action is zero");
    auto cmd = motion.command(s);
    near(cmd.q[0], c.upper[0], "head position remains within its limit");
    near(cmd.q[10], s.q[10], "fast body command uses measured joint position");
    near(cmd.kp[10], 0.f, "fast body command uses torque, not position control");
    near(cmd.tau[10], 40.f, "fast hip torque capped at B-Human K1 limit");
    motion.update(10.01, s, k, false);
    check(p.calls == 1, "controller publishes the target between 50 Hz inferences");
    s.time = 10.02; s.dq[10] = 3.f;
    motion.update(10.021, s, k, false);
    near(p.last[6+22+10], .3f, "SDK velocity after a sensor gap");
    near(p.last[6+44+10], 3.f, "fast history receives clipped policy output");
    check(motion.update(12.1, s, k, false) == Result::retry, "fast attempt cannot run indefinitely");

    s.rpy << rad(50), 0.f, 0.f; k = bm::computeKinematics(s.q, s.rpy);
    motion.start(false, 20., s, k);
    const int prior = p.calls;
    motion.update(20.5, s, k, false);
    check(p.calls == prior, "timed retry first executes the side recovery keyframes");
    near(motion.command(s).q[10], rad(-60)+c.calibration[10], "side/back alignment uses first back keyframe");
    // An equivalent Euler representation for -110 degree pitch selects the back model profile.
    s.rpy << bm::kPi, rad(-70), bm::kPi; k = bm::computeKinematics(s.q, s.rpy);
    motion.update(21., s, k, false);
    near(motion.command(s).q[10], rad(-40)+c.calibration[10], "alignment reaches second keyframe");
    p.output.fill(0.f);
    motion.update(21.01, s, k, false);
    check(!p.used_fast && p.calls == prior+1, "timed model follows alignment");
    near(p.last[0], std::sin(rad(-110)), "timed gravity comes first");
    near(p.last[3], .2f, "timed gyro follows gravity");
    near(p.last[6], .0025f, "timed phase uses the six-second back profile at 1.5x");
    near(p.last[7+44+10], rad(-40)+.2f, "timed history sees previous angle minus offset");
    cmd = motion.command(s);
    near(cmd.q[10], -.2f+c.calibration[10], "timed result is an absolute position with offset and calibration");
    near(cmd.kp[14], .5f*c.kp[14], "timed ankle pitch has half stiffness");
    near(cmd.tau[10], 0.f, "timed model uses position control");
    check(motion.update(21.9, s, k, false) == Result::running, "back reference accepts negative pitch past 90 degrees");
    s.rpy.setZero(); k = bm::computeKinematics(s.q, s.rpy);
    check(motion.update(22., s, k, false) == Result::retry, "timed model aborts on out-of-profile tilt");

    motion.start(true, 30., s, k);
    p.output[0] = std::numeric_limits<float>::quiet_NaN();
    bool rejected = false;
    try { motion.update(30., s, k, false); } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "nonfinite result must not reach joint output");
    std::cout << "K1 get-up: observations, keyframes, gain mapping, torque limits and aborts passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
