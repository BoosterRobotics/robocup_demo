#include "utils/set_play.h"
#include "utils/set_play_model.h"
#include <cstdlib>
#include <iostream>

namespace {
using team_play::Point;
using team_play::distance;

void require(bool ok, const char* why) {
    if (!ok) {
        std::cerr << why << '\n';
        std::exit(EXIT_FAILURE);
    }
}

void request(set_play::Kind kind, Point origin) {
    using set_play::FreeKickReception;
    const int context = set_play::restartContext(kind, true);
    team_world::Status sender;
    sender.restart = context;
    sender.taker = 4;
    sender.passOriginValid = true;
    sender.passOrigin = origin;
    const auto requested = [&](double age, double now, double epoch) {
        return FreeKickReception::request(sender, 4, context, origin, age, now, epoch);
    };
    require(set_play::freeKickPass(sender) && requested(.3, 12., 10.) && requested(9.99, 21.69, 10.) &&
                !requested(10., 21.7, 10.),
            "age the addressed report, not the time since the last strategy tick");
    require(!requested(.3, 12., 11.95) && !requested(-.1, 12., 10.),
            "an earlier restart or a future report cannot start reception");
    sender.restart = set_play::restartContext(kind, false);
    require(!set_play::freeKickPass(sender) && !requested(.1, 12., 10.),
            "an opponent restart cannot turn a teammate into our passer");
    sender.restart = set_play::restartContext(
        kind == set_play::Kind::throwIn ? set_play::Kind::indirect : set_play::Kind::throwIn, true);
    require(!requested(.1, 12., 10.), "a different restart at the same place is not the same request");
    sender.restart = context;
    sender.passOrigin.y += 1.5;
    require(!requested(.1, 12., 10.), "do not walk to a plan from another placement");
    sender.passOrigin = origin;
    sender.restartTakerReleased = true;
    require(!requested(.1, 12., 10.), "a released taker cannot renew the receive request");
    sender.restartTakerReleased = false;
    sender.taker = 2;
    require(!requested(.1, 12., 10.), "a relayed taker vote is not a pass");
    FreeKickReception reception;
    require(!reception.continuing(0.), "no continuation without a request");
    reception.lastRequest = 12.;
    require(reception.continuing(12.49) && !reception.continuing(12.5) && !reception.continuing(11.9),
            "a disappearing passTarget allows a half-second of preparation, never a new flight");
    require(!set_play::acknowledgePreparation(reception.active(), false, false, .1, .05) &&
                !set_play::acknowledgePreparation(reception.active(), false, true, .1, .05) &&
                set_play::acknowledgePreparation(false, false, false, .1, .05) &&
                set_play::acknowledgePreparation(false, true, false, .1, .05) &&
                !set_play::acknowledgePreparation(false, true, true, .1, .05),
            "neither reaching the target nor launch sends a free kick ACK; keep other handshakes");
}

void receive(double side) {
    const Point flag{6.98, side * 4.48}, target{6., side * .375}, pitch{7., 4.5};
    request(set_play::Kind::corner, flag);
    const Point goalKick{-6., side * 1.5}, throwIn{.5, side * 4.45};
    request(set_play::Kind::goalKick, goalKick);
    request(set_play::Kind::throwIn, throwIn);
    require(distance(pass_plan::receivePosition(goalKick, {-4., goalKick.y}, pitch, true),
                     {-2., goalKick.y}) < 1e-6 &&
                distance(pass_plan::receivePosition(throwIn, {.5, side * 2.}, pitch, true),
                         {.5, side * .45}) < 1e-6,
            "prepare downfield for a short goal kick and infield for a short kick-in");

    const Point shortTarget{5.98, side * 3.48};
    const Point position = pass_plan::receivePosition(flag, shortTarget, pitch, true);
    require(std::abs(distance(position, flag) - 4.) < 1e-6 &&
                std::abs((flag.x - position.x) - side * (flag.y - position.y)) < 1e-6 &&
                std::abs(pass_plan::faceBall(position, flag, 0.) - side * std::atan(1.)) < 1e-6,
            "prepare four metres down the short diagonal facing the corner");
    require(distance(pass_plan::receivePosition(flag, target, pitch, true), target) < 1e-6 &&
                distance(pass_plan::receivePosition(flag, shortTarget, pitch, false), shortTarget) < 1e-6,
            "preserve the advertised long cross and the exact target on open play and kickoff");
    pass_plan::ReceivePreparation preparation{flag};
    const Point moving{flag.x-.8,flag.y-side*.6}, velocity{-1.6,-side*1.2};
    preparation.observe({flag.x-.02,flag.y},velocity,true);
    preparation.observe(moving,velocity,false);
    const Point robot{4.,side*2.};
    require(!preparation.moving && distance(preparation.position(robot,shortTarget,pitch,true,false),position)<1e-6 &&
            distance(preparation.position(robot,shortTarget,pitch,true,true),robot)<1e-6,
            "noisy velocity and stale observations cannot drag the preparation ray");
    preparation.observe(moving,velocity,true);
    preparation.observe(flag,{},false);
    require(preparation.moving && distance(preparation.position(robot,shortTarget,pitch,true,false),robot)<1e-6,
            "a moving cross retires the four-metre extension even without a flight packet");

    const pass_plan::ReservedLane lane{flag,shortTarget,3,10.};
    require(lane.matches(10.1,moving,velocity) && lane.matches(11.99,moving,velocity) &&
            !lane.matches(12.,moving,velocity) && !lane.matches(9.99,moving,velocity) &&
            !lane.matches(10.1,moving,{1.6,side*1.2}) && !lane.matches(10.1,{flag.x-.9,flag.y},velocity),
            "yield to a recent cutback only while both velocity and ball position agree");
}

void track() {
    // The second recorded GC gap lasted 9.32 s. A retained packet carries
    // the run only as far as its destination, without authorizing new roles.
    constexpr uint64_t packet = (uint64_t{3} << 32) | 407;
    set_play::PlayerModel mate;
    team_play::Intent intent;
    intent.capability = team_play::protocol;
    intent.tactic = team_play::uprightBit;
    const Point start{4., -3.};
    const team_world::Walk walk{{4., 0.}, 1.};
    const auto canTrack = [&](uint64_t key, double age, bool alive) {
        return mate.canTrackFreeKick(key, age, 41. + age, 39., alive, intent);
    };
    require(canTrack(packet, .1, true), "initialize from a live player in this free kick");
    mate.update(packet, start, walk, .1, .09, true);
    require(canTrack(packet, 5.1, false) && !canTrack(packet + 1, .1, false),
            "silence can preserve the old track but an explicit inactive report revokes it");
    mate.update(packet, start, walk, 5.1, .09, true);
    require(std::abs(mate.position.y + .45) < 1e-6 && mate.freeKickAvailable(46.1, false),
            "the old 2.3/3.6/5 second timeouts cannot erase the receiving run");
    mate.update(packet, start, walk, 9.32, .09, true);
    require(distance(mate.position, walk.target) < 1e-6 && !mate.freeKickAvailable(50.32, true),
            "cap the prediction at the walk target and keep poor localization ineligible");
    require(mate.observe({4.1, -.05}, .04, 50.3) && mate.freeKickAvailable(50.32, true) &&
                !mate.freeKickAvailable(50.7, true),
            "a fresh jersey fix can temporarily corroborate an uncertain pose");
    intent.tactic = 0;
    require(!canTrack(packet, 9.4, false), "a fallen receiver is not a pass target");
    intent.tactic = team_play::uprightBit;
    require(!canTrack(packet + (uint64_t{1} << 32), 9.4, false),
            "a different sender session cannot borrow the old prediction");
    mate.clear(); // GC penalty, new restart or lost identity
    require(!canTrack(packet, 9.5, false) && !mate.canTrackFreeKick(packet, .4, 41.4, 41.3, true, intent),
            "after removal the cached report cannot recreate a player from an earlier free kick");
    mate.update(packet, start, walk, 9.5, .09, true);
    require(!mate.valid(), "a stale packet cannot seed a new track");
}

void vision() {
    using namespace pass_identity;
    Memory memory;
    Report report{{3, {4., 0.}, .35, 6., true}, {}, true, true, {4., 0.}, 1, true};
    Observation seen{{4.1, .15}, {}, 1., .05, .04, Shirt::own, 0, false,
                     teammate_pose::VisualClass::fieldPlayer, memory, false, {7., -4.5}, true};
    const auto observe = [&] {
        seen.stamp += .05;
        return associate({seen}, {report}, 0.).front().teammate;
    };
    require(!observe() && !observe() && !observe() && observe() == 3,
            "reacquire a silent teammate only after multiple independent own-shirt detections");
    seen.shirt = Shirt::unknown;
    require(!observe(), "stale radio alone cannot clear a body from the pass lane");
    seen.shirt = Shirt::own;
    report.freeKickTrack = false;
    require(!observe() && !observe() && !observe() && !observe(),
            "the extended visual association is exclusive to own free kicks");
}
} // namespace

int main() {
    request(set_play::Kind::direct, {1., -.8});
    request(set_play::Kind::indirect, {1., -.8});
    team_world::Status other;
    require(!set_play::freeKickPass(other), "open play needs its own communication policy");
    other.restart = set_play::restartContext(set_play::Kind::penalty, true);
    require(!set_play::freeKickPass(other), "a penalty does not use free kick passing");
    receive(-1.);
    receive(1.);
    track();
    vision();
}
