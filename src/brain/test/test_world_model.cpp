#include "utils/bhuman_play_ball.h"
#include "utils/opponent_model.h"
#include "utils/team_radio.h"
#include "utils/teammate_pose_estimator.h"
#include <cstdlib>
#include <iostream>

namespace {
using namespace team_world;
constexpr Point field{7., 4.5};

void check(bool ok, const char* message) {
    if (!ok) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

void ballHistory() {
    TeamBallModel<5> model;
    BallSource packet{{2, {1., 0.}, {1., 0.}, .4, 0., 1., 90.}, 10., 1, {}};
    const auto update = [&](double now) { return model.update(now, true, 0, {packet}, field, .3); };
    auto ball = update(10.2);
    check(ball.sources == 1 && std::abs(ball.position.x - 1.194) < 1e-8 && std::abs(ball.age - .6) < 1e-8,
          "propagate the transmitted state by transport lag, not total observation age");
    for (int i = 0; i < 50; ++i) ball = update(10.2 + i * .01);
    packet = {{2, {3., 0.}, {.2, 0.}, 1.1, 0., 1., 90.}, 10.71, 2, {}};
    ball = update(10.8);
    check(ball.sources == 1 && std::abs(ball.position.x - 1.704) < 1e-8 && std::abs(ball.age - 1.2) < 1e-8,
          "packet jitter, repeated strategy ticks and stale estimates cannot move the observation clock");
    packet.packet++;
    packet.report.velocity.x = 2.;
    ball = update(10.81);
    check(ball.velocity.x > 1.9 && std::abs(ball.age - 1.21) < 1e-8 && !update(11.91).sources,
          "a kick can change the speed, but cannot extend the original visual lifetime");
    packet = {{2, {7.4, 0.}, {2., 0.}, .02, 0., 1., 90.}, 12., 4, {}};
    check(!update(12.2).sources, "reject balls that roll off the carpet in transit");
    packet = {{2, {1., 0.}, {}, .02, 0., 1., 90.}, 13., 5, {}};
    check(update(13.1).sources && !model.update(13.2, true, 0, {}, field, .3).sources && !update(13.3).sources,
          "withdrawing an unavailable player also invalidates a cached copy of the packet");
    packet.sentAt = 13.5;
    packet.packet++;
    check(update(13.6).sources && !model.update(13.7, true, 6, {packet}, field, .3).sources &&
          !update(13.8).sources, "a new corner placement must invalidate even an otherwise fresh ball");
    packet.sentAt = 14.;
    packet.packet++;
    check(update(14.1).sources && !update(1.).sources, "rewinding the simulation clears future reports");
    packet.sentAt = 2.;
    packet.packet = uint64_t{7} << 32 | 11;
    check(update(2.1).sources, "a new post-reset measurement is usable");
    packet.observer.x = 3.;
    packet.sentAt = 2.2;
    ++packet.packet;
    check(!update(2.3).sources && !update(2.4).sources, "quarantine an implausible localization jump");
    packet.sentAt = 2.5;
    ++packet.packet;
    check(update(2.6).sources, "a post-jump observation restores the source");
    packet.sentAt = 2.7;
    packet.packet = uint64_t{8} << 32 | 1;
    check(!update(2.8).sources, "a new radio session cannot inherit the previous ball");
    check(fuseBall({{1, {}, {}, .9, .1, 2., 95.}, {2, {}, {}, .1, .05, 2., 95., true}},
                   field, .3).age == .9, "a poorly localized player cannot refresh an interception bid");
    check(useTeamBall(true, 1.3, false, true, .5) && useTeamBall(true, .4, true, true, .2) &&
          !useTeamBall(true, .4, false, true, .2) && !useTeamBall(true, 1.3, true, true, 1.4),
          "attention follows a newer team ball only after local loss or disappearance");
}

void teammateMotion() {
    team_radio::Snapshot radio;
    radio.player = 2;
    radio.sequence = radio.session = 1;
    radio.status.walk = {{1., 0.}, 1.};
    radio.intent.readyToken = 12;
    const auto bytes = team_radio::encode(radio);
    team_radio::Snapshot decoded;
    check(team_radio::decode(bytes.data(), bytes.size(), decoded) && !decoded.intent.offerTo &&
          decoded.intent.readyToken == 12, "broadcasting a support run preserves the pass acknowledgement");
    teammate_pose::Filter fast, slow;
    const auto advance = [&](teammate_pose::Filter& filter, double age) {
        filter.updateCommunication(1, predict({}, decoded.status.walk, age), .09, age);
    };
    for (int i = 0; i <= 100; ++i) advance(fast, i * .02);
    advance(slow, 0.);
    advance(slow, 2.);
    check(fast.estimate().position.x == 1. && fast.estimate().variance > .09 &&
          std::abs(slow.estimate().variance - fast.estimate().variance) < 1e-9,
          "a walking prediction accumulates uncertainty independently of the strategy rate");
    fast.updateCommunication(uint64_t{1} << 32 | 1, {.8, 0.}, .09, 0.);
    check(fast.estimate().position.x == .8, "session change resets even a small innovation");
}
void opponentHistory() {
    OpponentModel model;
    const OpponentModel::Footprint view{{{6., 3.}, {6., -3.}, {.1, -.4}, {.1, .4}}};
    const OpponentModel::Percept defender{{2., 0.}, .04, .19, Shirt::opponent, false, 12};
    const auto estimates = [&](double t) { return model.estimates(t, {}, 0., field); };
    const auto laneOpen = [&](double t) {
        std::vector<Point> rivals;
        for (const auto& o : estimates(t))
            if (o.age <= OpponentModel::interceptionAge) rivals.push_back(o.position);
        return bhuman_play_ball::passDelivery({}, {4., 0.}, {4., 0.}, {7., 4.5, 2.6, 1., 3., 1.5, 2.1},
                                              rivals, .3).valid();
    };
    for (int i = 0; i < 20; ++i) model.update(1., {}, view, {defender});
    check(estimates(1.).empty() && laneOpen(1.), "replaying one image cannot create a defender");
    for (int i = 1; i <= 3; ++i) model.update(1. + .05 * i, {}, view, {defender});
    check(estimates(1.2).size() == 1 && estimates(1.2).front().identified && !laneOpen(1.2),
          "independent images close an otherwise playable pass");
    auto wrongShirt = defender;
    wrongShirt.shirt = Shirt::own;
    model.update(1.2, {}, view, {wrongShirt});
    check(!laneOpen(1.21), "a single colour error cannot erase a confirmed defender");
    const auto rotated = model.estimates(1.2, {1., 1.}, 1.57079632679, field);
    check(rotated.size() == 1 && team_play::distance(rotated[0].position, {1., 3.}) < .001 &&
          model.estimates(1.2, {6., 0.}, 0., field).empty(),
          "pose correction reprojects once and rejects out-of-field hypotheses");
    const auto lookingAway = OpponentModel::Footprint{{{-6., 3.}, {-6., -3.}, {-.1, -.4}, {-.1, .4}}};
    for (int i = 0; i < 40; ++i) model.update(1.5 + .02 * i, {}, lookingAway, {});
    check(!laneOpen(2.3), "a head turn must not clear the marked passing lane");
    const OpponentModel::Percept mate{{1., 0.}, .04, .19, Shirt::own, false, 17};
    for (int i = 0; i < 40; ++i) model.update(2.3 + .02 * i, {}, view, {mate});
    check(!laneOpen(3.1) && estimates(3.1).size() == 1, "do not count occluded frames as negative evidence");
    auto missed = model;
    for (int i = 0; i < 36; ++i) missed.update(3.1 + .02 * i, {}, view, {});
    check(missed.estimates(3.9, {}, 0., field).empty(), "persistent clear views retire the old opponent early");
    check(laneOpen(4.) && !estimates(4.).empty() && estimates(6.2).empty(),
          "an old position loses interception priority before expiry even if images stop arriving");
    model.clear();
    auto unknown = defender;
    unknown.shirt = Shirt::unknown;
    for (int i = 0; i < 3; ++i) model.update(7. + .05 * i, {}, view, {unknown});
    model.associateTeammate(unknown.localId);
    check(estimates(7.2).empty(), "a locally identified teammate cannot persist as an opponent");
}
} // namespace

int main() {
    ballHistory();
    teammateMotion();
    opponentHistory();
}
