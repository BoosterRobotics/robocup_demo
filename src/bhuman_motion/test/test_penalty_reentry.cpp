#include "bhuman_motion/penalty_reentry.hpp"

#include <iostream>
#include <stdexcept>

using Reentry = bhuman_motion::PenaltyReentry;
void check(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }

struct Fixture {
  Reentry reentry{bhuman_motion::ReentryConfig{}};
  Reentry::Frame frame;
  uint64_t seq = 0;
  Fixture() { reentry.qualify("brain", 10.); frame.game_fresh = frame.mode_fresh = true; frame.mode = 3; }
  Reentry::Action tick(double now, bool penalized = true, bool allowed = true, bool localized = false) {
    reentry.heartbeat("brain", ++seq, now, penalized, allowed, localized);
    frame.now = now;
    return reentry.update(frame, .5);
  }
  void ticket() {
    tick(10.1);
    check(reentry.phase() == Reentry::Phase::penalized, "prior Custom owner gains penalty ticket");
  }
  void arm() {
    ticket(); frame.mode = 1; tick(10.2);
    frame.mode = 2; frame.factory_standing = true;
    for (int i=3; i<=7; ++i) tick(10.+i*.1);
    check(tick(10.9) == Reentry::Action::arm, "Stand then stable Walk automatically arms during penalty");
  }
  void localize() {
    arm(); frame.custom_ready = true;
    for (int i=0; i<=4; ++i) tick(11.+i*.1);
    check(tick(11.6) == Reentry::Action::localize, "stable Custom automatically enters localization");
  }
};

int main() {
  try {
    {
      Fixture f; f.localize();
      check(f.tick(11.7) == Reentry::Action::none, "failed localization stays blocked");
      check(f.tick(11.8,true,true,true) == Reentry::Action::strategy, "successful localization restores strategy while penalized");
      check(f.tick(11.9) == Reentry::Action::none && f.reentry.phase()==Reentry::Phase::waiting_release,
            "strategy waits for official release, not a local countdown");
      check(f.tick(12.,false) == Reentry::Action::release, "fresh unpenalized message releases strategy");
      check(!f.reentry.pending(), "release consumes this ticket exactly once");
    }
    {
      Fixture f; f.ticket(); f.frame.mode=2; f.frame.factory_standing=true;
      for(int i=2;i<=20;++i) check(f.tick(10.+i*.1)==Reentry::Action::none, "Walk without Stand must not arm");
      check(f.reentry.phase()==Reentry::Phase::penalized, "no artificial Stand edge");
    }
    {
      Fixture f; f.ticket(); f.frame.mode=1; f.tick(10.2); f.frame.mode=2;
      for(int i=3;i<=15;++i) check(f.tick(10.+i*.1)==Reentry::Action::none, "get-up body or unstable posture prevents arming");
      f.frame.factory_standing=true; f.tick(11.6); f.frame.factory_standing=false; f.tick(11.9);
      f.frame.factory_standing=true; f.tick(12.);
      check(f.tick(12.4)==Reentry::Action::none, "motion resets continuous stability");
      check(f.tick(12.6)==Reentry::Action::arm, "standing again allows automatic handoff");
    }
    {
      Fixture f; f.ticket(); f.frame.mode=1; f.frame.mode_fresh=false; f.tick(10.2);
      f.frame.mode_fresh=true; f.frame.mode=2; f.frame.factory_standing=true;
      for(int i=3;i<=12;++i) check(f.tick(10.+i*.1)==Reentry::Action::none, "stale Stand feedback cannot confirm back-button cycle");
    }
    {
      Fixture f; f.localize();
      check(f.tick(11.7,false)==Reentry::Action::none, "early penalty release does not skip localization");
      check(f.tick(11.8,false,true,true)==Reentry::Action::strategy, "still complete localization first");
      check(f.tick(11.9,false)==Reentry::Action::release, "then release without extra buttons");
    }
    {
      Fixture f; f.arm(); f.tick(11.,true,false);
      check(f.reentry.phase()==Reentry::Phase::failed, "StopPlay cancels active handoff");
      check(f.tick(11.1)==Reentry::Action::none, "failed handoff never automatically retries");
    }
    {
      Fixture f; f.ticket(); f.frame.mode=1; f.tick(10.2); f.frame.mode=2; f.frame.factory_standing=true;
      for(int i=3;i<=12;++i) check(f.tick(10.+i*.1,true,false)==Reentry::Action::none, "StopPlay blocks arming");
    }
    {
      Fixture f; f.arm(); f.frame.recovery_busy=true; f.tick(11.);
      check(!f.reentry.pending(), "fall recovery has priority");
    }
    {
      Fixture f; f.ticket(); f.frame.game_fresh=false; f.tick(10.2);
      check(!f.reentry.pending(), "stale GameController cancels ticket");
      f.frame.game_fresh=true; f.tick(10.3);
      check(!f.reentry.pending(), "fresh messages alone cannot recreate old ticket");
    }
    {
      Fixture f; f.arm(); f.frame.now=11.6; f.reentry.update(f.frame,.5);
      check(f.reentry.phase()==Reentry::Phase::failed, "brain loss cancels takeover");
    }
    {
      Fixture f; f.ticket();
      check(!f.reentry.heartbeat("other",100,10.2,true,true), "foreign session rejected");
      check(!f.reentry.heartbeat("brain",1,10.3,true,true), "replayed sequence rejected");
      f.frame.now=11.; f.reentry.update(f.frame,.5);
      check(!f.reentry.pending(), "replay cannot renew authorization");
    }
    {
      Fixture f; f.arm(); f.reentry.cancel("LT+X"); f.tick(11.);
      check(!f.reentry.pending(), "LT+X cancels one automatic episode");
    }
    {
      Fixture f; f.arm();
      for(int i=0;i<=72;++i) f.tick(11.+i*.1);
      check(f.reentry.phase()==Reentry::Phase::failed, "handoff timeout is bounded despite fresh heartbeats");
    }
    {
      Fixture f;
      check(!f.reentry.heartbeat("brain",1,13.,true,true), "historical ownership cannot create ticket");
    }
    std::cout << "Automatic penalty reentry: Stand/Walk, penalized localization, strategy wait/release, identity, recovery priority and cancellation passed\n";
  } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
