#include "utils/bhuman_play_ball.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace bhuman_play_ball;

// A fixed sequence of observations, with one PlayBall instance retaining its
// choice between frames. No ROS clock, live radio or simulation dependencies.
// The transcript started with the original evaluator (5d7ad6f). After the
// 7:5 match, the pressure case uses the teammate's pose for the next-shot
// score, and the sub-3 m own-half outlet is rejected by native pass range.
struct Frame {
    const char* label;
    Point ball;
    Point robot;
    std::vector<Mate> mates;
    std::vector<Point> opponents;
    double deceleration;
    bool allowShot;
    bool keeper;
};

const std::array<Frame, 7> observations{{
    {"carpet_pass", {}, {-.25, 0.}, {{3, {4., 0.}, false}}, {}, .30, false, false},
    {"simulation_pass", {}, {-.25, 0.}, {{3, {4., 0.}, false}}, {}, .95, false, false},
    {"pressured_pass", {}, {-.25, 0.}, {{3, {4., 0.}, false}}, {{.55, .42}}, .95, false, false},
    {"closed_exit", {}, {-.25, 0.}, {{3, {4., 0.}, false}}, {{.25, .20}}, .95, false, false},
    {"receiver_lost", {.03, 0.}, {-.25, 0.}, {{3, {4., 0.}, false, false}}, {}, .95, false, false},
    {"open_goal", {5., .45}, {4.72, .42}, {}, {}, .95, true, false},
    {"own_goal_outlet", {-6., 0.}, {-6.2, .15}, {{2, {-3.8, 1.5}, false}},
        {{-4.4, .65}}, .95, false, true},
}};

const char* actionName(Choice::Action action) {
    switch (action) {
    case Choice::shoot: return "shoot";
    case Choice::passTo: return "pass";
    case Choice::clear: return "clear";
    case Choice::dribbleTo: return "dribble";
    }
    return "unknown";
}

double printable(double n) {
    // Round the transcript to 0.1 mm / 0.1 mm/s and normalize signed zero.
    const auto units = std::llround(n * 10000.);
    return static_cast<double>(units) / 10000.;
}

void writePoint(std::ostream& out, Point p) {
    out << printable(p.x) << ' ' << printable(p.y);
}

void writeKick(std::ostream& out, const Kick& kick) {
    out << kick.action << ' ' << kick.receiver << ' ';
    writePoint(out, kick.target);
    out << ' ' << printable(kick.length) << ' ' << printable(kick.rating)
        << ' ' << kick.strong << ' ' << kick.justHit << '\n';
}

std::string replay() {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(4);
    const Field field{7., 4.5, 2.6, .6, 3., .75};
    PlayBall play;
    for (const auto& frame : observations) {
        const auto dribble = dribbleTarget(frame.ball, field, frame.opponents);
        const auto escape = [&] { return clear(frame.ball, field, frame.mates, frame.opponents, 0.); };
        const auto search = [&](const Mate& mate) {
            return searchDelivery(frame.ball, mate, field, frame.mates, frame.opponents, {},
                frame.deceleration, false);
        };
        const auto choice = play.choose(frame.ball, frame.ball, distance(frame.ball, frame.robot),
            field, frame.mates, frame.opponents, true, dribble, frame.keeper, escape, frame.allowShot,
            search);
        out << frame.label << ' ' << actionName(choice.action) << ' ' << choice.receiver
            << ' ' << play.lastReceiver << ' ' << printable(choice.value)
            << ' ' << printable(play.clearBias) << '\n';
        for (const auto& candidate : choice.candidates) {
            out << "  candidate " << candidate.id << ' ' << candidate.state << ' '
                << printable(candidate.value) << ' ' << printable(candidate.penalty) << ' ';
            writePoint(out, candidate.pass.target);
            out << '\n';
        }
        if (choice.action == Choice::passTo) {
            const auto mate = std::find_if(frame.mates.begin(), frame.mates.end(),
                [&](const Mate& candidate) { return candidate.id == choice.receiver; });
            const auto delivery = search(*mate);
            out << "  delivery " << printable(delivery.speed) << ' '
                << printable(delivery.length) << ' ' << printable(delivery.ballTime) << '\n';
        } else if (choice.action == Choice::shoot) {
            std::vector<Obstacle> blockers;
            for (Point point : frame.opponents)
                blockers.push_back({point});
            out << "  ";
            writeKick(out, shot(frame.ball, field, blockers, true));
        } else if (choice.action == Choice::clear) {
            out << "  ";
            writeKick(out, escape());
        }
    }

    const Mate mate{4, {4., 0.}, false};
    const auto outlet = duelKick({}, {-.25, 0.}, 0., field, {{{1., 0.}, .36}}, {1., .6}, &mate);
    const auto fallback = duelKick({}, {-.6, 0.}, 0., field, {{{2., 0.}, .36}}, {1., .6}, nullptr);
    DuelPose pose;
    out << "duel_initial ";
    writeKick(out, pose.update(outlet, mate.id, {}, 1., true));
    out << "duel_retained ";
    writeKick(out, pose.update(fallback, 0, {.03, 0.}, 1.05, true));
    out << "duel_reselected ";
    writeKick(out, pose.update(fallback, 0, {.03, 0.}, 1.11, true));
    out << "goal_kick_clear ";
    writeKick(out, deepRestartClear({-5.8, 0.}, field, {{2, {-4.8, 1.25}, false}}, {{-4.5, 0.}},.95));
    out << "near_post_clear ";
    writeKick(out, ownGoalClear({-6.7, -1.15}, {-6.53, -.91}, -2.56, field, {}));
    return out.str();
}
}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: test_play_ball_replay EXPECTED_TRANSCRIPT | --print\n";
        return 2;
    }
    const auto actual = replay();
    if (std::string_view(argv[1]) == "--print") {
        std::cout << actual;
        return 0;
    }
    std::ifstream expectedFile(argv[1]);
    if (!expectedFile) {
        std::cerr << "Could not open " << argv[1] << '\n';
        return 2;
    }
    std::istringstream actualLines(actual);
    std::string expected;
    std::string current;
    std::size_t line = 1;
    while (std::getline(expectedFile, expected)) {
        if (!std::getline(actualLines, current) || current != expected) {
            std::cerr << "PlayBall replay differs at line " << line << "\nExpected: " << expected
                      << "\nActual:   " << current << '\n';
            return 1;
        }
        ++line;
    }
    if (std::getline(actualLines, current)) {
        std::cerr << "PlayBall replay has an extra line " << line << ": " << current << '\n';
        return 1;
    }
}
