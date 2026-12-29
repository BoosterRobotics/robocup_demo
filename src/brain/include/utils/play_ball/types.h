#pragma once

// Inputs and kick decisions shared by the PlayBall evaluators.
#include "utils/team_play.h"

namespace bhuman_play_ball {
using team_play::Point;
using team_play::distance;
constexpr double degree=3.141592653589793/180.;
struct Field {
    double x, y, goalWidth, goalAreaLength, penaltyLength, circleRadius;
    double penaltyMark=2.1, postRadius=.05, goalDepth=.55, lineWidth=.05;
    double penaltyHalfWidth=2.5, carpetBorder=1.;
};
struct Mate { int id; Point position; bool keeper; bool available=true; };
struct Obstacle { Point position; double width=.36; double age=0.; int teammate=0; };

struct Kick {
    Point target;
    double length=0., rating=-1.;
    bool strong=false;
    const char* action="advance";
    bool justHit=false;
    int receiver=0;
};
}  // namespace bhuman_play_ball
