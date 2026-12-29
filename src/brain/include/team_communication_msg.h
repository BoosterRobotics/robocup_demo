#pragma once

#include <cstddef>
#include "types.h"

#define VALIDATION_COMMUNICATION_LEGACY 31202
#define VALIDATION_COMMUNICATION 31203
struct TeamCommunicationMsg
{
    int validation = VALIDATION_COMMUNICATION; // validate msg, to determine if it's sent by us.
    int communicationId;
    int teamId;
    int playerId;
    int playerRole; // 1: striker, 2: goal_keeper, 3: unknown
    bool isAlive; // On the field and unpenalized.
    bool isLead; // Currently owns the ball.
    bool ballDetected;
    bool ballLocationKnown;
    double ballConfidence;
    double ballRange;
    double cost; // Estimated cost to reach and kick the ball.
    Point ballPosToField;
    Pose2D robotPoseToField;
    double kickDir;
    double thetaRb;
    int cmdId; // Increment for each new command to preserve ordering.
    int cmd; // Hundreds digit requests possession. Tens digit requests a goalkeeper handoff to the player in the units digit.
    // Append new fields here to preserve offsets in the original 120-byte packet.
    bool isInVisualKick; // Currently executing a vision-guided kick.
    // With capability 0xa8 the formerly unused ground-plane z stores ball age
    // in seconds and legacy kickDir/thetaRb carry field ball velocity (m/s).
    // These values are never decoded as V2 by receivers without the marker.
    team_play::Intent intent{};
};

static_assert(sizeof(TeamCommunicationMsg) == 128, "team packet layout changed");

constexpr std::size_t TEAM_COMMUNICATION_LEGACY_SIZE =
    offsetof(TeamCommunicationMsg, isInVisualKick);
static_assert(TEAM_COMMUNICATION_LEGACY_SIZE == 120,
              "legacy team packet prefix must remain byte-compatible");

// Original 120-byte packet. Keep an explicit decoder type instead of copying
// only a prefix into TeamCommunicationMsg.
struct TeamCommunicationMsgLegacy
{
    int validation = VALIDATION_COMMUNICATION_LEGACY;
    int communicationId;
    int teamId;
    int playerId;
    int playerRole;
    bool isAlive;
    bool isLead;
    bool ballDetected;
    bool ballLocationKnown;
    double ballConfidence;
    double ballRange;
    double cost;
    Point ballPosToField;
    Pose2D robotPoseToField;
    double kickDir;
    double thetaRb;
    int cmdId;
    int cmd;
};
static_assert(sizeof(TeamCommunicationMsgLegacy) == TEAM_COMMUNICATION_LEGACY_SIZE,
              "legacy team packet layout changed");

// A transitional 128-byte format inserted isInVisualKick between the existing flags.
// Accept it during rolling upgrades. Send only the append-only layout above.
struct TeamCommunicationMsgInsertedV1
{
    int validation = VALIDATION_COMMUNICATION_LEGACY;
    int communicationId;
    int teamId;
    int playerId;
    int playerRole;
    bool isAlive;
    bool isLead;
    bool isInVisualKick;
    bool ballDetected;
    bool ballLocationKnown;
    double ballConfidence;
    double ballRange;
    double cost;
    Point ballPosToField;
    Pose2D robotPoseToField;
    double kickDir;
    double thetaRb;
    int cmdId;
    int cmd;
};
static_assert(sizeof(TeamCommunicationMsgInsertedV1) == 128,
              "transitional team packet layout changed");
