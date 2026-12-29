#pragma once

#include "brain.h"
#include "utils/formation.h"

namespace brain_team_play_detail {
inline team_play::Point point(const Point& p) { return {p.x,p.y}; }
inline team_play::Point point(const Pose2D& p) { return {p.x,p.y}; }
}  // namespace brain_team_play_detail

// Motion updates independently. Snapshot feedback before restart handling so
// every pass confirmation in this frame sees the same data.
struct Brain::TacticsFrame {
    int self;
    int owner;
    const std::vector<int>& peers;
    bool previouslyYielded;
    bool upright;
    double now;
    RobotClient::PassExecution execution;
};

struct Brain::TacticsBall {
    team_play::Point position;
    team_play::Point shared;
    team_play::Point focus;
    bool sharedKnown;
    bool tracked;
};

struct Brain::TeamFormation {
    bool published;
    int proposal;
    int tactic;
    std::vector<team_play::Player> players;
    std::vector<formation::Slot> slots;
};

struct Brain::TacticalRobots {
    std::vector<bhuman_play_ball::Mate> mates;
    std::vector<team_play::Point> opponents;
    std::vector<bhuman_play_ball::PassRisk> passRisks;
    std::vector<team_play::Point> visibleCenters;
    std::vector<bhuman_play_ball::DuelApproach> approaches;
    std::vector<team_play::Point> shotBlockers;
    std::vector<bhuman_play_ball::Obstacle> visibleBlockers;
    std::vector<bhuman_play_ball::Obstacle> tacticalBlockers;
};

struct Brain::PassObservation {
    double executionClock;
    bool fresh;
    team_play::Point velocity;
    BallFlightSample sample;
};
