#include "utils/active_player.h"
#include <cassert>

int main() {
    using namespace active_player;
    const Field field{7., 4.5, 3., 3., 2., 2.};
    const Ball truth{{0., .14}, {0., 1.2}, 0., true, false};
    const Ball delayed{{0., -.14}, {0., 1.2}, .23, true, false};
    Agent upper, lower;
    upper.id = 2;
    lower.id = 3;
    upper.position = {-.55, .33};
    lower.position = {-.55, -.33};
    upper.ball = lower.ball = truth;

    // A delayed but agreeing radio sample reverses a close bid.
    for (int self : {2, 3}) {
        const auto normal = elect({upper, lower}, self, delayed, field, .3, false);
        const auto studio = elect({upper, lower}, self, delayed, field, .3, false, true, true);
        assert(normal.player == 3 && distance(normal.reference, delayed.position) < 1e-9);
        assert(studio.player == 2 && distance(studio.reference, truth.position) < 1e-9);
        assert(studio.slowTruth && !normal.slowTruth);
    }

    // A packet crossing the 1.25 m/s threshold must not change the same frame's contest.
    auto distant = upper;
    distant.position = {-2., 0.};
    distant.ball = {{0., 0.}, {1.24, 0.}, 0., true, false};
    const Ball faster{{-.12, 0.}, {1.27, 0.}, .1, true, false};
    assert(elect({distant}, 2, faster, field, .3, false).contest == Selection::rolling);
    const auto fixed = elect({distant}, 2, faster, field, .3, false, true, true);
    assert(fixed.contest == Selection::approach && fixed.rollingWeight == 0.);

    // Even a requested override may only use a fresh and eligible local observation.
    const auto choose = [&](const Agent& me) {
        return elect({me, lower}, me.id, delayed, field, .3, false, true, true);
    };
    auto stale = upper;
    stale.ball.age = .31;
    assert(distance(choose(stale).reference, delayed.position) < 1e-9);
    auto lost = upper;
    lost.ball.disappeared = true;
    assert(distance(choose(lost).reference, delayed.position) < 1e-9);
    auto blocked = upper;
    blocked.lastKicker = true;
    assert(choose(blocked).player == lower.id);
    assert(distance(choose(blocked).reference, delayed.position) < 1e-9);
    assert(!choose(blocked).slowTruth && !choose(stale).slowTruth);

    // A blind player can still observe a valid team ball, but cannot claim it.
    lost.ball.known = false;
    const auto observer = elect({lost}, lost.id, delayed, field, .3, false, true, true);
    assert(observer.observer == lost.id && observer.player == 0);
    assert(distance(observer.reference, stopPoint(delayed, .3)) < 1e-9);
    const auto absent = elect({lost}, lost.id, {}, field, .3, false, true, true);
    assert(absent.observer == 0 && absent.player == 0);

    // A real 2 -> 3 -> 2 reversal. The next radio packet corrected
    // player 2's bid from 2.84 to 2.38 while player 3's bid was unchanged.
    auto kicker = upper;
    kicker.position = {-.9, truth.position.y};
    kicker.reportLag = kicker.ball.age = .348;
    kicker.reportedActive = kicker.kicking = true;
    auto challenge = elect({kicker, lower}, lower.id, delayed, field, .3, false, true, true);
    assert(challenge.slowTruth);
    challenge.previous = 2;
    challenge.player = 3;
    challenge.selectedTime = 2.52046;
    challenge.reference = truth.position;
    challenge.contest = Selection::close;
    challenge.bids = {{2, 2.83731}, {3, challenge.selectedTime}};
    HandoffConfirmation pending;
    const auto retain = [&](Selection vote, Agent old, double dt, bool ordinary=true) {
        const bool kept = pending.retain(vote, 2, {old, lower}, ordinary, 176.446 + dt);
        assert(vote.player == (kept ? 2 : 3));
        if (kept) assert(vote.selectedTime == vote.bids.front().second);
        return kept;
    };
    assert(retain(challenge, kicker, 0.));
    assert(retain(challenge, kicker, .13));
    assert(retain(challenge, kicker, .34));
    assert(!retain(challenge, kicker, .36));
    auto fallback = challenge;
    fallback.slowTruth = false;
    assert(retain(fallback, kicker, 0.));
    assert(!retain(fallback, kicker, .13));
    auto idle = kicker;
    idle.kicking = false;
    assert(retain(challenge, idle, 0.));
    assert(!retain(challenge, idle, .13));

    // Hard eligibility changes and a clear interception still win immediately.
    auto clear = challenge;
    clear.bids.front().second = clear.selectedTime + .36;
    assert(!retain(clear, kicker, 0.));
    auto fallen = kicker, lastKicker = kicker, blind = kicker, offline = kicker;
    fallen.upright = false;
    lastKicker.lastKicker = true;
    blind.ball.known = false;
    offline.reportLag = .76;
    for (const auto& invalid : {fallen, lastKicker, blind, offline}) {
        assert(retain(challenge, kicker, 0.));
        assert(!retain(challenge, invalid, .01));
        assert(pending.owner == 0);
    }
    assert(!retain(challenge, kicker, 0., false));
    // A fast ball at the feet can have zero rolling weight. Keep the
    // ordinary 120 ms handoff even in this close contest.
    auto fast = upper;
    fast.position = {-.3, truth.position.y};
    fast.ball.velocity = {8.52, 0.};
    const auto contact = choose(fast);
    assert(contact.contest == Selection::close && contact.rollingWeight == 0. && !contact.slowTruth);
    auto passing = challenge;
    passing.slowTruth = contact.slowTruth;
    assert(retain(passing, kicker, 0.));
    assert(!retain(passing, kicker, .13));
    auto intercept = challenge;
    intercept.contest = Selection::rolling;
    intercept.selectedTime = .6;
    intercept.bids = {{2, .7}, {3, .6}};
    assert(!retain(intercept, kicker, 0.));
}
