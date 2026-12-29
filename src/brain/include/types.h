/**
 * @file types.h
 * @brief Data structures and enums shared by the brain.
 */
#pragma once

#include <string>
#include <array>
#include <chrono>
#include <vector>
#include <numeric>
#include <iterator>
#include <limits>
#include "utils/team_radio.h"
#include <rclcpp/rclcpp.hpp>

using namespace std;

/* ------------------ Struct ------------------------*/

// Field dimensions in meters. Length follows the field x-axis and width follows the y-axis.
struct FieldDimensions
{
    double length = 0.0;            // Goal line to goal line.
    double width = 0.0;             // Touchline to touchline.
    double penaltyDist = 0.0;       // Penalty mark to goal line.
    double goalWidth = 0.0;         // Goal width.
    double circleRadius = 0.0;      // Center circle radius.
    double penaltyAreaLength = 0.0; // Penalty area depth.
    double penaltyAreaWidth = 0.0;  // Penalty area width.
    double goalAreaLength = 0.0;    // Goal area depth.
    double goalAreaWidth = 0.0;     // Goal area width.
                              // The penalty area is larger than the goal area. The names follow the competition rules.
};
const FieldDimensions FD_KIDSIZE{9, 6, 1.5, 2.6, 0.75, 2, 5, 1, 3};
const FieldDimensions FD_ADULTSIZE{14, 9, 2.1, 2.6, 1.5, 3, 6, 1, 4};
// const FieldDimensions FD_ADULTSIZE{14.16, 9.22, 2.242, 2.6, 1.54, 3.24, 6.192, 1.345, 4};
// const FieldDimensions FD_ROBOLEAGUE{22, 14, 3.6, 2.6, 2, 2.25, 6.9, 0.75, 3.9};
const FieldDimensions FD_ROBOLEAGUE{22, 14, 3.5, 2.6, 2, 5, 8, 2, 5};
// const FieldDimensions FD_ROBOLEAGUE{22.003, 14.126, 3.635, 2.6, 1.99, 5.221, 8.121, 2.307, 5.083};

// Planar position and heading.
struct Pose2D
{
    double x = 0;
    double y = 0;
    double theta = 0; // Radians counterclockwise from positive x.
};

// Point in three dimensions.
struct Point
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

// Point in the plane.
struct Point2D
{
    double x = 0.0;
    double y = 0.0;
};

// BoundingBox
struct BoundingBox
{
    double xmin = 0.0;
    double xmax = 0.0;
    double ymin = 0.0;
    double ymax = 0.0;
};

// Detection enriched with field coordinates and object-specific state.
struct GameObject
{
    // Fields derived from /detect
    string label;                // Detected class.
    string color;                // Team color for distinguishing players.
    BoundingBox boundingBox;     // Pixel bounds from the top left, +x right and +y down.
    Point2D precisePixelPoint;   // Precise ground landmark location in pixels.
    double confidence = 0.0;     // Detection confidence, or count of above-threshold points in an obstacle cell.
    std::array<double, 4> positionCovariance{}, positionCovarianceStand{}; // m^2, raw robot-frame observation
    double obstacleHalfWidth = 0.; // metres, projected robot footprint
    Point posToRobot;            // Planar position in the robot frame. Ignore z.

    // Values derived by processDetectedObject
    Point posToField;                                 // Field position, +x forward and +y left. Ignore z.
    double range = 0.0;                               // Ground distance from the robot center.
    double pitchToRobot = 0.0, yawToRobot = 0.0;      // Radians from straight ahead, positive down and left.
    rclcpp::Time timePoint = rclcpp::Time();                           // Detection time.

    // Additional fields available for specific object types
    int id = -1;    // Unknown until identified.
    string name;  // human readable id
    double idConfidence = 0.0; // Identification confidence in [0, 1].
    string info; // Additional object metadata.

    // Only the trajectory predictor updates this position during brief gaps in ball visibility.
    Point reliablePredictPosToField;
    Point reliablePredictPosToRobot;
    unsigned visualTrackId = 0; // Local obstacle track, independent of radio player numbers.
};

// Line segment described by its endpoints in a common coordinate frame.
struct Line {
    double x0 = 0.0, y0 = 0.0, x1 = 0.0, y1 = 0.0;
};

struct FieldLineRef {
    std::string name;
    double x0 = 0.0, y0 = 0.0, x1 = 0.0, y1 = 0.0; // Endpoints in meters.
    bool isVertical = false;
};

// enum LineID {
//     LT, // left touch line
//     RT, // right touch line
//     M, // middle line
//     SB, // self bottom (goal line)
//     OB, // opposite bottom (goal line)
//     SGL, // self goal area left
//     SGH, // self goal area horizontal
//     SGR, // self goal area right
//     OGL, // opposite goal area left
//     OGH, // opposite goal area horizontal
//     OGR, // opposite goal area right
//     SPL, // self penalty area left
//     SPH, // self penalty area horizontal
//     SPR, // self penalty area right
//     OPL, // opposite penalty area left
//     OPH, // opposite penalty area horizontal
//     OPR // opoosite penalty area right
// };

enum class LineHalf {
    NA,
    Self,
    Opponent
};

enum class LineDir {
    NA,
    Horizontal,
    Vertical
};

enum class LineSide {
    NA,
    Left,
    Right
};

enum class LineType {
    NA,
    TouchLine,
    MiddleLine,
    GoalLine,
    GoalArea,
    PenaltyArea
};

// An observed or mapped field line.
struct FieldLine {
    Line posToField;
    Line posToRobot;
    Line posOnCam;
    rclcpp::Time timePoint = rclcpp::Time();
    LineDir dir = LineDir::NA;
    LineHalf half = LineHalf::NA;
    LineSide side = LineSide::NA;
    LineType type = LineType::NA;
    double confidence = 0.0;
};

// Reference position of a field landmark.
struct MapMarking {
    double x = 0.0;
    double y = 0.0;
    string type; // TCross | LCross | XCross | PenaltyPoint
    string name; // Four characters encode type (L/T/X/P), half (S/M/O), side (L/M/R) and feature (boundary, penalty area, goal area or circle).
};

// Visible region of the field.
struct VisionBox {
    vector<double> posToRobot;
    rclcpp::Time timePoint = rclcpp::Time();                           // Observation time.
};

struct TimestampedData {
    vector<double> data;
    rclcpp::Time timePoint = rclcpp::Time();
};

// Fall recovery
struct RobotRecoveryStateData {
    uint8_t state = 0; // IS_READY = 0, IS_FALLING = 1, HAS_FALLEN = 2, IS_GETTING_UP = 3,
    uint8_t is_recovery_available = 0; // 1 for available, 0 for not available
    uint8_t current_planner_index = 0;
};

// Status reported by a teammate.
struct TMStatus {
    string role = "not initialized"; // triker, goal_keeper
    bool isAlive = false; // Active, unpenalized and still communicating.
    bool ballDetected = false;
    bool ballLocationKnown = false;
    double ballConfidence = 0.;
    double ballRange = 0.;
    double cost = 0.; // Estimated cost to reach and kick the ball.
    bool isLead = true; // Owns the ball.
    bool isInVisualKick = false; // Avoid competing for the ball during a visual kick.
    Point ballPosToField;
    Pose2D robotPoseToField;
    double kickDir = 0.; // Intended kick direction.
    double thetaRb = 0.; // Robot-to-ball bearing in the field frame.
    team_play::Intent intent;
    team_play::Point ballVelocity;
    team_play::Point trackedPosition;
    team_play::Point walkingVelocity;
    team_world::Status coordination;
    team_radio::Sequence radioSequence;
    uint32_t poseSequence = 0; // Last applied pose; ignored packets still advance radioSequence.
    bool modernRadio = false;
    double simSourceTime = -1.;
    double ageOnArrival = 0.;
    bool trustedSourceTime = false;
    std::chrono::steady_clock::time_point receivedAt{};
    double ballAge = 8.;
    int communicationSequence = -1;
    int cmd = 0; // Last command issued.
    int cmdId = 0; // Sequence number of the last command.
    rclcpp::Time timeLastCom = rclcpp::Time(); // Last communication time.
};


enum class RobotRecoveryState {
    IS_READY = 0,
    IS_FALLING = 1,
    HAS_FALLEN = 2,
    IS_GETTING_UP = 3
};
