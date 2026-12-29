#include "bhuman_motion/fall_recovery.hpp"
#include <iostream>
#include <stdexcept>

using Recovery = bhuman_motion::FallRecovery;
using Action = Recovery::Action;
using Result = bhuman_motion::GetUpResult;
void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }

struct Fixture {
  Recovery recovery{bhuman_motion::RecoveryConfig{}};
  Recovery::Frame frame;
  Fixture() {
    recovery.fallen(10.);
    frame.in_custom = frame.mode_fresh = frame.sensors_fresh = frame.still = frame.permitted = true;
    check(tick(10.05) == Action::none, "fall alone cannot authorize get-up");
    check(recovery.request(2, 10.1), "first request accepted");
    check(!recovery.request(2, 10.2), "duplicate cannot restart recovery");
  }
  Action tick(double time) {
    frame.now = time;
    return recovery.update(frame, 1.);
  }
  void getUp() {
    check(tick(11.9) == Action::none, "must wait after fall");
    check(tick(12.01) == Action::none, "must hold still");
    check(tick(12.52) == Action::get_up && recovery.attempts() == 1, "authorized Custom feedback starts the first attempt");
  }
};

int main() {
  try {
    {
      bhuman_motion::RecoveryAuthorization auth;
      auth.reset(10.);
      check(!auth.permitted(10., .5, .5), "no implicit permission at recovery start");
      for (int i=0; i<7; ++i) auth.heartbeat(10.+i*.1, true, .5);
      check(auth.permitted(10.61, .5, .5), "continuous current-lease permission allows recovery");
      check(!auth.permitted(11.2, .5, .5) && !auth.expired(11.2, 3.), "brief loss pauses within grace");
      auth.heartbeat(11.3, true, .5);
      check(!auth.permitted(11.31, .5, .5), "one heartbeat cannot resume after dropout");
      for (int i=1; i<7; ++i) auth.heartbeat(11.3+i*.1, true, .5);
      check(auth.permitted(11.91, .5, .5), "fresh continuous authorization resumes");
      auth.heartbeat(12., false, .5);
      check(!auth.permitted(12.01, .5, .5) && auth.expired(15.01, 3.), "revocation is immediate and grace is bounded");
      auth.reset(16.);
      check(!auth.permitted(16., .5, .5), "new lease discards old permission");
    }
    {
      Fixture f;
      f.frame.permitted = false;
      f.tick(12.); f.tick(30.);
      check(f.tick(40.2) == Action::fail, "pausing cannot extend the wait deadline");
    }
    {
      Fixture f; f.getUp();
      f.frame.motion = Result::stood_up;
      check(f.tick(13.) == Action::none, "policy success cannot bypass measured standing height");
      f.frame.standing = true;
      check(f.tick(13.1) == Action::settle, "standing starts local preparation");
      check(f.tick(14.2) == Action::none, "preparation must finish first");
      f.frame.custom_ready = true;
      f.tick(14.3);
      f.frame.still = false;
      check(f.tick(15.) == Action::none, "movement resets standing stability");
      f.frame.still = true; f.tick(15.1);
      check(f.tick(15.7) == Action::complete, "complete after still, upright Custom preparation");
      f.recovery.completed();
      bool rejected = false;
      try { f.recovery.request(2, 16.); } catch (const std::invalid_argument&) { rejected = true; }
      check(rejected && !f.recovery.needed(), "a delayed request cannot restart recovery");
    }
    {
      Fixture f; f.getUp();
      const auto c = bhuman_motion::RecoveryConfig{};
      check(bhuman_motion::timedStandHandoff(c,.129f,.426f,.749f,true),
            "logged terminal pose can try the standing controller");
      check(!bhuman_motion::timedStandHandoff(c,.129f,.398f,.720f,true),
            "a deep crouch cannot hand off");
      f.frame.motion = Result::stood_up;
      f.frame.handoff_ready = true;
      check(f.tick(17.) == Action::settle, "timed handoff does not need to reach the final standing height");
      f.frame.custom_ready = true;
      check(f.tick(18.) == Action::none && f.tick(18.8) == Action::none,
            "strategy remains inhibited while full standing is false");
      f.frame.lost_standing = true;
      check(f.tick(18.9) == Action::none && f.recovery.phase() == Recovery::Phase::breaking,
            "loss of balance in settling uses the existing bounded retry budget");
    }
    {
      Fixture f; f.getUp();
      f.frame.motion = Result::retry;
      check(f.tick(13.) == Action::none && f.recovery.canWaitForAuthorization(), "failed attempt first enters local damping");
      f.tick(14.99); f.tick(15.01);
      f.frame.sensors_fresh = false; f.tick(15.5);
      f.frame.sensors_fresh = true; f.tick(15.6);
      check(f.tick(16.12) == Action::get_up && f.recovery.attempts() == 2, "second attempt requires continuously fresh stability");
      f.frame.motion = Result::running;
      check(f.tick(24.2) == Action::fail && f.recovery.error() == "recovery_attempts_exhausted", "configured attempts and timeout bound retries");
    }
    {
      Fixture f; f.getUp(); f.frame.permitted = false;
      check(f.tick(12.6) == Action::fail && f.recovery.error() == "recovery_authorization_lost", "revocation stops active get-up");
    }
    {
      Fixture f; f.getUp(); f.frame.sensors_fresh = false;
      check(f.tick(12.6) == Action::fail, "stale low state stops active get-up");
    }
    {
      Fixture f; f.frame.mode_fresh = false;
      check(f.tick(12.) == Action::fail, "stale Custom feedback cannot arm recovery");
    }
    {
      Fixture f; f.getUp(); f.frame.in_custom = false;
      check(f.tick(12.6) == Action::fail && f.recovery.error() == "recovery_external_mode", "operator mode change cancels recovery");
    }
    {
      Fixture f; f.frame.standing = true;
      f.tick(12.01);
      check(f.tick(12.52) == Action::settle && f.recovery.attempts() == 0, "already standing skips the get-up policy");
    }
    std::cout << "Custom recovery: authorization, stillness, settling, retries, timeout and mode loss passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
