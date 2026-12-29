#pragma once

#include <string>
#include <ostream>
#include <vector>

#include "types.h"
#include "utils/math.h"
#include "utils/play_ball/contact_step.h"
#include "RoboCupGameControlData.h"


using namespace std;

/**
 * @brief Configuration loaded at startup and shared by the decision loop.
 * Keep mutable match state in BrainData.
 * The launch file loads config/config.yaml first.
 * Optional settings in config/config_local.yaml override those defaults.
 *
 */
class BrainConfig
{
public:
    // ---------- start config from config.yaml ---------------------------------------------
    // Add a member here for each ROS parameter read by the brain.
    // Parameter loading overwrites member initializers, even if YAML omits a setting.
    // Set parameter defaults in declare_parameter in brain_parameters.cpp.
    int teamId;                 // game.team_id
    int playerId;               // game.player_id
    string fieldType;           // game.field_type selects the field dimensions.
    string playerRole;          // game.player_role selects the starting role.
    string playerStartPos;      // game.player_start_pos selects the left or right entry sideline.

    double robotHeight;         // robot.robot_height in meters, used to estimate range.
    double robotOdomFactor;     // robot.odom_factor scales odometry to match measured travel.
    double vxFactor;            // robot.vx_factor compensates for forward speed error.
    double yawOffset;           // robot.yaw_offset corrects lateral bias in range estimates.

    bool enableCom;             // enable_com controls team communication.
    bhuman_play_ball::ShotStability shotStability;

    bool rerunLogEnableTCP;     // rerunLog.enable_tcp enables streaming.
    string rerunLogServerIP;    // rerunLog.server_ip identifies the Rerun server.
    bool rerunLogEnableFile;    // rerunLog.enable_file enables local recording.
    string rerunLogLogDir;      // rerunLog.log_dir sets the recording directory.
    double rerunLogMaxFileMins;         // Rotate recordings to keep individual files manageable.

    int rerunLogImgInterval;    // Record one image per interval to limit storage and bandwidth.
    double rerunLogVisualHz = 5.0;
    double rerunLogTimeseriesHz = 5.0;
    double rerunLogDebugHz = 2.0;
    double rerunLogImageHz = 2.0;
    double rerunLogDepthHz = 1.0;

    string treeFilePath;        // Behavior tree path supplied by launch.py.
    // ----------  end config from config.yaml ---------------------------------------------

    // Field geometry and team size
    FieldDimensions fieldDimensions; // Field dimensions in meters.
    vector<FieldLine> mapLines;       // Reference lines for matching detections.
    vector<MapMarking> mapMarkings;   // Reference landmarks for matching detections.

    int numOfPlayers = 2;            // Team size used for coordination.

    // Obstacle avoidance
    double collisionThreshold;        // Threshold for detecting a collision risk.
    double safeDistance;              // Required clearance around obstacles.
    double avoidSecs;                 // Duration of each detour in seconds.

    // Camera defaults can be overridden by configuration.
    // Image resolution in pixels
    double camPixX = 1280;
    double camPixY = 720;

    // Field of view in radians
    double camAngleX = deg2rad(90);
    double camAngleY = deg2rad(65);

    // Camera intrinsics
    double camfx = 643.898;
    double camfy = 643.216;
    double camcx = 649.038;
    double camcy = 357.21;

    // Camera extrinsics
    Eigen::Matrix4d camToHead;


    // Head joint soft limits in radians
    double headYawLimitLeft = 1.1;
    double headYawLimitRight = -1.1;
    double headPitchLimitUp = 0.2; // Keep the field in view and limit background clutter.

    // Velocity limits
    double vxLimit = 1.2;
    double vyLimit = 0.4;
    double vthetaLimit = 1.5;

    // Strategy settings
    double ballConfidenceThreshold;        // Reject ball detections below this confidence.
    bool enableStableKick = false;        // Wait for stability before low-risk kicks.
    bool treatPersonAsRobot = false;     // Treat detected people as robots during testing.
    double ballOutThreshold = 2.0;        // Threshold for detecting an out-of-bounds ball.
    double tmBallDistThreshold = 2.0;      // Ignore nearby teammate estimates where localization errors can reverse the bearing.
    bool limitNearBallSpeed = true;        // Limit approach speed during a chase.
    double nearBallSpeedLimit = 0.6;       // Maximum approach speed near the ball.
    double nearBallRange = 2.0;            // Apply the speed limit inside this radius.

    // Particle filter localization
    int pfMinMarkerCnt = 5; // Minimum number of observed landmarks.
    double pfMaxResidual = 0.3; // Reject estimates with excessive weighted residuals.

    // Audio
    bool soundEnable = false;
    string soundPack = "espeak"; // Use "espeak" or a pack under sound_play/sounds/<name>/.

    // Visual kick
    string RLVisionKickVisualKickVersion; // RLVisionKick.visual_kick_version

    // Get-up motion
    string recoveryGetUpVersion; // recovery.get_up_version

    // Precompute the field line and landmark maps.
    void calcMapLines();
    void calcMapMarkings();

    // Validate parameters and build the field map using the final dimensions.
    void handle(const vector<double>& simulationField = {});

    // Write the configuration to a stream for diagnostics.
    void print(ostream &os);
};
