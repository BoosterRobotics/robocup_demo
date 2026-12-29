#pragma once

#include <array>
#include <atomic>
#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <deque>
#include <mutex>
#include <optional>
#include <chrono>
#include <rclcpp/rclcpp.hpp>
#include <rerun.hpp>
#include <opencv2/opencv.hpp>
#include <std_msgs/msg/string.hpp>
#include <sensor_msgs/msg/joy.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <vision_interface/msg/detections.hpp>
#include <vision_interface/msg/line_segments.hpp>
#include <vision_interface/msg/cal_param.hpp>
#include <vision_interface/msg/segmentation_result.hpp>
#include <game_controller_interface/msg/game_control_data.hpp>
#include <booster/robot/b1/b1_api_const.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.hpp>

#include "booster_interface/msg/odometer.hpp"
#include "booster_interface/msg/low_state.hpp"
#include "booster_interface/msg/raw_bytes_msg.hpp"
#include "booster_interface/msg/remote_controller_state.hpp"
#include "booster_msgs/msg/rpc_req_msg.hpp"
#include "booster_msgs/msg/rpc_resp_msg.hpp"

#include "RoboCupGameControlData.h"
#include "team_communication_msg.h"
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <sys/un.h>
#include <unistd.h>
#include <stdexcept>
#include "brain/msg/kick.hpp"

#include "brain_config.h"
#include "brain_data.h"
#include "brain_log.h"
#include "brain_tree.h"
#include "brain_communication.h"
#include "locator.h"
#include "robot_client.h"
#include "ball_state_estimator.h"
#include "utils/field_pose_ukf.h"
#include "utils/visual_avoidance.h"
#include "utils/active_player.h"
#include "utils/opponent_model.h"
#include "utils/pass_plan.h"
#include "utils/opening_pass.h"
#include "utils/bhuman_play_ball.h"
#include "utils/play_ball/contact_step.h"
#include "utils/play_ball/pass_search.h"
#include "utils/set_play.h"
#include "utils/set_play_defense.h"
#include "utils/set_play_model.h"
#include "utils/play_ball/pass_identity.h"
#include "utils/restart_touch.h"
#include "utils/restart_release.h"
#include "utils/depth_obstacle_grid.h"
#include "utils/teammate_pose_estimator.h"
#include <yaml-cpp/yaml.h>


using namespace std;

/**
 * @brief ROS 2 node coordinating perception, team communication and behavior execution.
 * Keep startup parameters in BrainConfig and mutable match state in BrainData.
 * Behavior tree nodes access both through their shared Brain reference.
 *
 * Avoid duplicating state on the blackboard unless the tree needs to read it.
 */
class Brain : public rclcpp::Node
{
public:
    friend class BrainCommunication;
    // Strategy-thread diagnostic context, never used as a control input.
    int receiveTraceToken() const;
    bool usesContinuousFieldLocalization();
    bool confirmEntryPose(const Pose2D& pose);
    std::vector<visual_avoidance::Obstacle> visualObstacles();
    // Parameters loaded at startup.
    std::shared_ptr<BrainConfig> config;
    // Rerun recording and streaming.
    std::shared_ptr<BrainLog> log;
    // Live match state and observations.
    std::shared_ptr<BrainData> data;
    // Motion commands and robot status.
    std::shared_ptr<RobotClient> client;
    // Field localization.
    std::shared_ptr<Locator> locator;

    // Behavior tree and blackboard.
    std::shared_ptr<BrainTree> tree;
    // Teammate and GameController communication.
    std::shared_ptr<BrainCommunication> communication;
    std::unique_ptr<ball_state_estimator::BallStateEstimator> ballStateEstimator;

    // Construct the Brain ROS 2 node.
    Brain();

    ~Brain();

    // Call once before ticking the tree. Initialization errors propagate to main.
    void init();

    // Run one decision cycle.
    void tick();

    // Track restart phases such as kickoffs and free kicks.
    void handleSpecialStates();

    /**
     * @brief Compute bearings from the ball to the opposing posts in field coordinates.
     *
     * @param margin Inset each aim point in meters to avoid hitting a post.
     *
     * @return Left and right bearings in that order, looking toward the opposing goal.
     */
    vector<double> getGoalPostAngles(const double margin = 0.3);

    // Score a kick along the given field bearing.
    double kickValue(double dir);

    // Opponent pressure increases from 0 (clear) to 1 (nearby) to 2 (close).
    double threatLevel();

    // Check whether the ball has crossed a field boundary.
    bool isBallOut(double locCompareDist = 3.0, double lineCompareDist = 1.0);

    // Refresh ball_out on the blackboard.
    void updateBallOut();

    // Update the predicted ball trajectory.
    void updateBallPrediction();

    // Maximum distance beyond a field boundary, negative inside the field.
    double distToBorder();

    // Check whether the team must defend, for example before an opponent's free kick.
    bool isDefensing();

    // Test whether a detection lies in the central region of the image.
    bool isBoundingBoxInCenter(BoundingBox boundingBox, double xRatio = 0.8, double yRatio = 0.8);

    // Align odometry with a known robot pose in the field frame.
    void calibrateOdom(double x, double y, double theta, bool alignToVisionTime = false);

    double msecsSince(rclcpp::Time time);

    bool isFreekickStartPlacing();

    // Read the timestamp from the message header.
    rclcpp::Time timePointFromHeader(std_msgs::msg::Header header);

    // Play a sound, block further requests for blockMsecs, and optionally suppress repeats.
    void playSound(string soundName, double blockMsecs = 1000, bool allowRepeat = false);

    // Speak English text locally with eSpeak.
    void speak(string text, bool allowRepeat = false);

    // Publish ball position and kick direction for motion-controller tests.
    void pubKickMsg();

    // Adjust vision calibration at runtime.
    void pubCalParamMsg(double pitch, double yaw, double z);

    bool isPrimaryStriker();

    // Select the player nearest our goal when communications are reliable. Otherwise use a stable fallback.
    int selectGoaliePlayerId(bool *communicationHealthy = nullptr,
                             bool *stableEnough = nullptr,
                             bool *usedFallback = nullptr);

    // Estimate the cost of reaching the ball to assign possession.
    void updateCostToKick();



    // ROS callbacks
    // ------------------------------------------------------ SUB CALLBACKS ------------------------------------------------------

    // Read gamepad buttons during manual testing.
    void joystickCallback(const booster_interface::msg::RemoteControllerState &msg);

    // Process GameController updates.
    void gameControlCallback(const game_controller_interface::msg::GameControlData &msg);
    unsigned kickoffWhistleEpoch();
    void kickoffWhistle(unsigned epoch);

    // Process object detections.
    void detectionsCallback(const vision_interface::msg::Detections &msg);

    // Process field line detections.
    void fieldLineCallback(const vision_interface::msg::LineSegments &msg);

    // Process segmentation results.
    void segmentationResultCallback(const vision_interface::msg::SegmentationResult &msg);

    // Record camera images for diagnostics.
    void imageCallback(const sensor_msgs::msg::Image &msg);

    // Process depth images.
    void depthImageCallback(const sensor_msgs::msg::Image &msg);

    // Process odometry.
    void odometerCallback(const booster_interface::msg::Odometer &msg);
    void stampedOdometerCallback(const booster_msgs::msg::RpcRespMsg &msg);
    void applyOdometry(const booster_interface::msg::Odometer &msg, const rclcpp::Time &stamp);
    bool bhumanBallUsable();
    void walkRollingIntercept(double vx, double vy, double yawVelocity, double seconds, double facing);
    void lookAtBHumanBallModel();

    // Read the IMU and head joints to determine camera orientation.
    void lowStateCallback(const booster_interface::msg::LowState &msg);

    // Append a sample to the head pose history.
    // void updateHeadPosBuffer(double pitch, double yaw);

    // Use recent head motion to judge whether range estimates are reliable.
    // bool isHeadStable(double msecSpan = 200);

    // Inspect the head pose relative to the feet for debugging.
    void headPoseCallback(const geometry_msgs::msg::PoseStamped &msg);

    // Process fall and recovery status.
    void recoveryStateCallback(const booster_interface::msg::RawBytesMsg &msg);

    // Recompute robot-relative measurements from obj.posToField.
    void updateRelativePos(GameObject &obj);

    // Recompute obj.posToField from robot-relative measurements.
    void updateFieldPos(GameObject &obj);

    /**
     * @brief Estimate the distance to an obstacle along the requested heading.
     *
     * @param angle Robot-relative heading in radians.
     *
     * @return Distance in meters.
     */
    double distToObstacle(double angle);

    vector<double> findSafeDirections(double startAngle, double safeDist, double step=deg2rad(10));

    double calcAvoidDir(double startAngle, double safeDist);


    bool canResumeBHumanStrategy(const RobotClient::RecoveryStatus &recovery);
    bool canUseLocalizationFrame(int64_t stampNs);

private:
    void loadConfig();
    void syncMotionState();
    void configureBallTracking(const YAML::Node &visionConfig);
    bool acceptBallObservation(const GameObject &ball);
    void applyBallObservationResult(const GameObject *accepted, bool countVisibilityMiss);
    void drainBallObservationQueue();
    void logBallTracking();
    void resetBallTracking(const std::string &reason);
    void updateBallEstimate();
    void updateObjectMeasurements(GameObject &obj);
    void projectObjectToField(GameObject &obj);
    ball_state_estimator::Parameters ballTrackingParameters_;
    ball_state_estimator::Estimate ballEstimate_;
    ball_state_estimator::Estimate simBallEstimate_;
    bool useSimBallModel_ = false;
    bool stabilizeDuelDirection_ = false;
    bool simulatedCarpet_ = false;
    double simTeamTime_ = -1., simBallSeenTime_ = -1.;
    double strategyBallAge();
    double passRolloutDeceleration_=.30, openingRolloutDeceleration_=.30;
    double teamReportAge(const TMStatus& mate);
    team_radio::RefereeClock refereeClock_;
    Pose2D ballReferenceOdom_;
    std::string odomRuntimeId_;
    bool bhumanHeadPose_ = false;
    rclcpp::Subscription<booster_msgs::msg::RpcRespMsg>::SharedPtr stampedOdometerSubscription_;
    GameObject rawBall_{};
    struct BallFlightSample {
        team_play::Point position, velocity;
        double stamp=-1.;
    } flightPercept_;
    BallFlightSample flightObservation() const;
    struct BallObservationFrame {
        std::optional<GameObject> ball;
        rclcpp::Time stamp;
        std::chrono::steady_clock::time_point received;
        bool waitingForOdometry = false;
    };
    std::deque<BallObservationFrame> ballObservationQueue_;
    std::string ballTrackingConfigText_, ballTrackingReason_ = "no_observation";
    double ballTrackingLastLog_ = 0., ballObservationAgeMs_ = 0., ballOdomAgeMs_ = -1.;
    double ballStandingSince_ = 0.;
    bool ballMeasurementInStand_ = false;
    uint64_t ballInputRejected_ = 0;
    uint64_t ballOdomRejected_ = 0, ballOdomDeferred_ = 0, ballOdomRecovered_ = 0;
    rclcpp::Time lastDetectionFrameTime_{0, 0, RCL_ROS_TIME};
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr ballTrackingPublisher_;

    // Update the bearing of an unseen ball using its last field position and current odometry.
    void updateBallMemory();

    // Expire stale robot observations.
    void updateRobotMemory();

    // Refresh remembered obstacles.
    void updateObstacleMemory();

    // Handle kickoffs.
    void updateKickoffMemory();

    // Expire stale ball estimates and update the relative pose of an unseen ball.
    void updateMemory();

    // Coordinate decisions with teammates.
    void handleCooperation();
    void updateLegacyTeamBall(const std::vector<int>& peers);
    void updateLegacyCostRanks(const std::vector<int>& peers);
    int selectLegacyOwner(const std::vector<int>& peers);
    void logTeammates(int numOfPlayers, int selfIdx);
    void updateSharedBall(const std::vector<int>& peers);
    void updateTeamTactics(int owner, const std::vector<int>& peers);

    // Per-frame inputs and intermediate results are defined in brain_team_play_detail.h.
    struct TacticsFrame;
    struct TacticsBall;
    struct TeamFormation;
    struct TacticalRobots;
    struct PassObservation;

    bool beginTeamTactics(int owner);
    bool updateCoordinatedRestart(const TacticsFrame& frame, int oldSlot);
    void updateKickoffLineup(const std::string& state, bool penalty, int self);
    void assignPenaltyTaker(int self);
    void clearOpenPlayPlans();
    void updateRestartTouchAndReception(const TacticsFrame& frame, bool open);
    int selectSearchPlayer(const TacticsFrame& frame);
    void updateKickoffOutlet(const TacticsFrame& frame, team_play::Point ball, int oldSlot);

    bool hasUsableFormationReport(int index);
    TeamFormation proposeTeamFormation(const TacticsFrame& frame, const TacticsBall& ball);
    TacticalRobots collectTacticalRobots(const std::vector<int>& peers, bool prepareKick);
    void updateSupportPositions(const TacticsFrame& frame, const TacticsBall& ball, int searchPlayer,
                                TeamFormation& formation, const TacticalRobots& robots);

    bool continueRestartPass(bool trackingBall, double now);
    void endOpenPass(const TacticsFrame& frame, double executionClock, const char* reason,
                     const bhuman_play_ball::PassDelivery* rejected = nullptr, bool observeContact = true);
    void relayOpenPass(const TacticsFrame& frame, double executionClock);
    void requestOpenPass(const TacticsFrame& frame, double executionClock);
    bool updatePassFlight(const TacticsFrame& frame, const TacticsBall& ball, const PassObservation& pass);
    bool holdOpenPlayKick(const TacticsFrame& frame, const TacticsBall& ball, double executionClock);
    void selectOpenPlayKick(const TacticsFrame& frame, const TacticsBall& ball, const PassObservation& pass,
                            const TacticalRobots& robots, bool published);
    void commitOpenPass(const TacticsFrame& frame, const PassObservation& pass, team_play::Point base,
                        int receiver, const bhuman_play_ball::PassDelivery& delivery,
                        const bhuman_play_ball::Choice& choice);

    void updateTeammatePoseEstimates(const std::vector<int>& peers);
    void updatePassIdentities(const std::vector<teammate_pose::Teammate>& teammates);
    bool hasTeammatePoseEstimate(int id) const;
    team_play::Point teammatePosePosition(int id, team_play::Point fallback) const;
    int electActivePlayer(const std::vector<int>& peers);
    void updateFieldIntercept(bool teamStrategy);
    void updatePassLane(const std::vector<int>& peers);
    void updatePassReception(const std::vector<int>& peers, int owner);
    bool updateLocalInterception(const std::vector<int>& peers);
    bool updateOpeningPass(int owner, const std::vector<int>& peers, bool playing, bool upright);
    struct SetPlayFrame;
    void updateSetPlay(const std::vector<int>& peers);
    formation::SupportState positionRole_, restartPositionRole_;
    set_play::CornerSecondBall cornerSecondBall_;
    struct IncomingPass {
        int sender = 0;
        uint8_t token = 0;
        uint32_t session = 0, sequence = 0;
        team_play::Point target, origin;
        double lastAnnouncement = 0., flyingAt = 0., capturedAt = 0., lastOnRoute=0.;
        double nearContactAt=0., trajectoryAt=0., lastInterceptAt=0., lastInterceptEta=0.;
        double trapSeenAt=-1.; // local observation of a braking/deflected pass at our feet
        Pose2D lastInterceptPose{};
        team_play::Point previousVelocity;
        bool heldWhileActive=false;
        pass_plan::ReceivePreparation preparation;
        pass_plan::ReceiveLaunch launch;
        set_play::FreeKickReception freeKick;
        pass_plan::OpeningArrival arrival;
        pass_plan::OpeningLaneWatch openingLane;
        pass_plan::ReceiveStop stop;
        pass_plan::ReceiveApproach approach;
        pass_plan::ReceiveRebound rebound;
        pass_plan::ReceiveRelease release;
        team_play::Point incomingDirection{};
        double armedAt=-1.;
        bool armed = false, setPlay = false, opening = false;
        team_play::PassControl control;
        bool finished = false, confirmedFlight = false;
    } incomingPass_;
    struct Restart {
        set_play::Kind kind = set_play::Kind::none;
        bool own = false, anchorKnown = false, departed = false, passLaunched = false;
        bool restartingStop = false, direct = false, strong = false, dribble = false, passArmed = false;
        bool ownerConfirmed = false, takerAuthorized = false;
        set_play::TakerAgreement agreement;
        set_play::Shape shape = set_play::Shape::regular;
        set_play::Scan scan;
        std::array<set_play::PlayerModel, HL_MAX_NUM_PLAYERS + 1> players{};
        std::array<bool, HL_MAX_NUM_PLAYERS> releasedTakers{};
        int owner = 0, receiver = 0, secondsRemaining = 0;
        int goalSearchSide = 0, approachSide = 0;
        int wallPlayer = 0;
        set_play::FreeKickWall wall;
        set_play::PlacementConfirmation placement;
        set_play::PlacementWatch placementWatch;
        uint8_t token = 0;
        double unpaused = 0., readySince = 0.;
        double placementEpoch = 0., anchorTime = 0., departedAt = 0., stagedAt = 0.;
        double ownerUnavailableSince = -1.;
        double passLength = 0., kickHeading = 0., planAt = 0.;
        double approachProgressAt = 0., approachProgressRange = 0.;
        int64_t requestedAfter = 0;
        double passRating = 0.;
        std::optional<double> clearHeading;
        team_play::Point anchor, target;
        restart_release::TakerDeparture departure;
        pass_plan::LaunchEvidence launch;
    } restart_;
    restart_touch::Guard restartTouch_;
    bhuman_play_ball::PlayBall playBall_;
    bhuman_play_ball::PassSearchWorker passSearch_;
    struct OpenPassTelemetry {
        int receiver=0;
        uint8_t token=0;
        double started=0., releasedAt=0., launchCandidateAt=-1., interruptedAt=-1.;
        double lastSampleAt=-1., lastSampleRange=0., executionUntil=0.;
        bool usedFinalStepWindow=false;
        int64_t requestedAfter=0;
        pass_plan::KickAdoption adoption;
        bool armed=false;
        bool quick=false;
        double length=0.;
        team_play::Point origin, target, initialVelocity, lastSampleVelocity;
        pass_plan::LaunchEvidence evidence;
    } openPass_;
    // A canceled request may already have touched the ball before the next
    // delayed camera frame arrives. This copy can announce a measured flight
    // but cannot issue another motion command.
    OpenPassTelemetry canceledPass_;
    double canceledPassUntil_=0.;
    bhuman_play_ball::ContactStep finalKickStep_;
    void resetContactStep(const char* reason);
    bool kickoffAimValid_ = false;
    team_play::Point kickoffAim_;
    opening_pass::Opening openingKickoff_;
    restart_release::OpeningWhistle openingWhistle_;
    restart_release::Opponent opponentRestart_;
    double restartClock();
    void applyOpponentRelease();
    double ownKickoffSimStart_ = -1.;
    void startOwnKickoff(const rclcpp::Time& stamp);
    double ownKickoffAge();
    struct OpeningPass {
        int receiver=0;
        double at=-1., offeredAt=-1., flightAt=-1., length=0.;
        int64_t requestedAfter=0;
        bool armed=false, completed=false;
        team_play::Point nominal, origin, target;
        opening_pass::ReceiverScan scan;
        pass_plan::OpeningDeparture departure;
        pass_plan::OpeningLaneWatch slotLane;
    } openingPass_;
    double restartPassUntil_ = 0.;
    team_play::Point restartPassOrigin_;
    unsigned teamPassSequence_ = 0;
    int previousBallOwner_ = 0;
    int previousReceiverBid_ = 0;
    active_player::RoleHistory<HL_MAX_NUM_PLAYERS> activeRoles_;
    active_player::BallVisibility ballVisibility_;
    active_player::FieldIntercept fieldIntercept_;
    pass_plan::ReceiveContact fieldContact_;
    pass_plan::LocalBlock localBlock_;
    pass_plan::ReservedLane reservedLane_;
    double interceptFrame_ = -1.;
    bool duelActive_ = false;
    bool dribbleClose_ = false;
    std::string_view oldKickAction_;
    double oldKickHeading_=0., oldKickSpeed_=0., kickLogAt_=0.;
    int oldKickFlags_=0;
    std::array<double, HL_MAX_NUM_PLAYERS> lastUprightAt_{};
    std::array<active_player::BallAgreement, HL_MAX_NUM_PLAYERS> activeBallAgreement_{};
    team_world::Tactic teamTactic_;
    team_world::TeamBallModel<HL_MAX_NUM_PLAYERS> teamBallModel_;
    double worldTime() const;
    struct VisualTrack {
        team_play::Point odom;
        rclcpp::Time time;
        double radius = .18;
        double range = 0.;
        double positionVariance = .25;
        double fallen = 0.;
        bool post = false;
        int teammate = 0;
        bhuman_play_ball::Shirt shirt = bhuman_play_ball::Shirt::unknown;
        teammate_pose::VisualClass teammateClass = teammate_pose::VisualClass::any;
        unsigned sightings = 1;
        bool teammateMatchFresh = false;
        unsigned teammateSightings = 0;
        unsigned trackId = 0;
        bool passOnly = false;
        bool clipped = false, passFallen = false;
        int shirtColor = -1;
        double lastIdentityLog = -1.;
        bhuman_play_ball::Shirt passShirt = bhuman_play_ball::Shirt::unknown;
        pass_identity::Memory passMemory{};
        pass_identity::Decision passIdentity{};
        bhuman_play_ball::DuelMotion duelMotion{};
    };
    unsigned nextVisualTrackId_ = 0;
    std::vector<VisualTrack> visualTracks_;
    team_world::OpponentModel opponentModel_;
    std::vector<team_world::OpponentModel::Estimate> fieldOpponents();
    // Protected by brainStateMutex_. Reuse allocations across ticks, but
    // only reuse readings within the same tick after refreshing memory.
    struct ObstacleScan {
        std::vector<team_play::Point> occupied;
        std::vector<visual_avoidance::Obstacle> visual;
        bool visionEnabled = false;
        bool inTick = false, depthReady = false, visualReady = false;
        void invalidate() { depthReady = visualReady = false; }
        struct Tick {
            ObstacleScan& scan;
            explicit Tick(ObstacleScan& s) : scan(s) { scan.inTick = true; }
            ~Tick() { scan.inTick = false; scan.invalidate(); }
        };
    } obstacleScan_;
    const std::vector<visual_avoidance::Obstacle>& visualObstacleView();
    std::array<teammate_pose::Filter, HL_MAX_NUM_PLAYERS + 1> teammatePoseFilters_;
    void observeVisualObstacles(std::vector<GameObject>& robots, const std::vector<GameObject>& posts);

    // Odometry, vision and the strategy tick share BrainData across threads. Use the same lock for all three.
    mutable std::recursive_mutex brainStateMutex_;

    void updateFallLocalizationHoldState(bool holdActive);
    bool isFallLocalizationHoldActive() const;
    bool isTrueFallRecoveryState(RobotRecoveryState state) const;
    bool hasBHumanRecoveryOdometry(const RobotClient::RecoveryStatus &recovery);
    void projectOdometryToField();
    void initializeFieldUkf();
    bool poorFieldLocalization();
    void updateFieldUkf(const rclcpp::Time& stamp, const std::vector<field_localization::Segment>& lines,
                        const std::vector<GameObject>& landmarks, bool lineFrame);
    field_localization::FieldPoseTracker fieldUkf_;
    field_localization::EntryPoseConfirmation entryPoseConfirmation_;
    bool fieldUkfEntered_ = false;
    std::vector<field_localization::Segment> fieldUkfLines_;
    std::vector<field_localization::Landmark> fieldUkfLandmarks_;
    int64_t fieldUkfStamp_ = 0, lastUkfLineNs_ = 0, lastUkfMarkNs_ = 0;
    void reanchorFrozenPoseToCurrentOdom(const Pose2D &targetPose);
    void storeRobotPoseToOdomSample(const rclcpp::Time &stamp, const Pose2D &pose);
    bool lookupRobotPoseToOdomAt(const rclcpp::Time &stamp, Pose2D &pose, double *ageMs = nullptr, double maxAgeMs = 500., bool requireCloseBracket = false, bool allowNearest = true,
                                std::optional<ball_state_estimator::FootSample> *feet = nullptr) const;
    std::optional<ball_state_estimator::FootSample> stampedFeet_;

    struct OdomPoseSample
    {
        rclcpp::Time stamp;
        Pose2D pose = {};
        std::optional<ball_state_estimator::FootSample> feet;
    };
    mutable std::mutex odomPoseBufferMutex_;
    std::deque<OdomPoseSample> odomPoseBuffer_;

    // Vision processing

    void identifyFieldLine(FieldLine& line, const vector<GameObject>& markings,
                           const vector<GameObject>& goalposts, bool checkRestartBall);

    void identifyMarking(GameObject& marking);

    void identifyGoalpost(GameObject& goalpost);

    // Transform a field line into field coordinates.
    void updateLinePosToField(FieldLine &line);

    // Process detected field lines.
    vector<FieldLine> processFieldLines(vector<FieldLine> lines);

    // Enrich detections with field coordinates and robot-relative bearings.
    vector<GameObject> getGameObjects(const vision_interface::msg::Detections& msg, const rclcpp::Time& timePoint);
    // Update the ball estimate.
    void detectProcessBalls(const vector<GameObject> &ballObjs, const rclcpp::Time &stamp);

    // Associate detected field landmarks with the map.
    void detectProcessMarkings(vector<GameObject> markings);

    // Refine robot detections.
    void detectProcessRobots(vector<GameObject> robots);

    void detectProcessGoalposts(vector<GameObject> goalposts);

    // Process the field of view reported by the detector.
    void detectProcessVisionBox(const vision_interface::msg::Detections& msg, const rclcpp::Time& timePoint);

    // log detection to rerun
    void logDetection(const vector<GameObject> &gameObjects, bool logBoundingBox = true);

    void logMemRobots(const vector<GameObject>& robots);

    void logObstacles();

    void logDepth(const depth_obstacles::Grid &grid, const depth_obstacles::Parameters &parameters);
    depth_obstacles::Grid depthObstacleGrid_; // Reused by the single ROS executor.

    // Send diagnostic data to Rerun.
    void logDebugInfo();

    void updateLogFile();
    void traceOpeningPass(const char* gate, double elapsed, double offered, bool ready);
    void tracePassReception(const char* phase, const char* reason);
    void tracePassRadio(const team_radio::Snapshot& packet, bool sending,
                        const char* disposition, double age, bool retry = false);
    std::chrono::steady_clock::time_point receiveTraceUntil_{};
    int receiveTraceToken_ = 0;
    void setupLowFrequencyDiagnostics();
    void sendModeQueryIfNeeded(const rclcpp::Time &now);
    void locoApiResponseCallback(const booster_msgs::msg::RpcRespMsg &msg);
    void logLowFrequencyDiagnostics(const rclcpp::Time &now);
    std::string makeLowFrequencyFieldAscii(
        const Pose2D &robotPose,
        const Point &ballField,
        bool ballKnown) const;
    std::string modeNameFromIndex(int mode) const;
    char headingChar(double theta) const;

    rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr joySubscription;
    rclcpp::Subscription<game_controller_interface::msg::GameControlData>::SharedPtr gameControlSubscription;
    rclcpp::Subscription<vision_interface::msg::Detections>::SharedPtr detectionsSubscription;
    rclcpp::Subscription<vision_interface::msg::LineSegments>::SharedPtr subFieldLine;
    rclcpp::Subscription<booster_interface::msg::Odometer>::SharedPtr odometerSubscription;
    rclcpp::Subscription<booster_interface::msg::LowState>::SharedPtr lowStateSubscription;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr imageSubscription;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depthImageSubscription;
    rclcpp::Subscription<vision_interface::msg::SegmentationResult>::SharedPtr segmentationResultSubscription;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr headPoseSubscription;
    rclcpp::Subscription<booster_interface::msg::RawBytesMsg>::SharedPtr recoveryStateSubscription;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pubSoundPlay;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pubSpeak;
    rclcpp::Publisher<brain::msg::Kick>::SharedPtr pubKickBall;
    // tick publishes; the ROS executor samples the count every five seconds.
    std::atomic<std::uint64_t> kickMsgPublishedCount_{0};
    std::chrono::steady_clock::time_point kickMsgRateWindowStart_;
    rclcpp::TimerBase::SharedPtr kickMsgRateTimer_;
    rclcpp::Publisher<booster_msgs::msg::RpcReqMsg>::SharedPtr modeQueryPublisher_;
    rclcpp::Subscription<booster_msgs::msg::RpcRespMsg>::SharedPtr locoApiResponseSubscription_;
    rclcpp::Publisher<vision_interface::msg::CalParam>::SharedPtr pubCalParam;
    rclcpp::TimerBase::SharedPtr timer_;

    // Diagnostic logging
    void logLags();
    void statusReport();
    void playSoundForFun();
    std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

    // Keep receiving odometry during falls and recovery while protecting the field pose from jumps.
    int64_t bhumanLocalizationAfterNs_ = 0; // reject vision captured before post-fall standing
    bool fallLocalizationHoldActive_ = false;
    Pose2D fallLocalizationHoldPose_ = {};
    Pose2D fallLocalizationHoldOdomToField_ = {};

    bool lowFrequencyStatusEnable_ = false;
    bool lowFrequencyStatusModeEnable_ = true;
    bool lowFrequencyStatusFieldAsciiEnable_ = true;
    double lowFrequencyStatusLogIntervalMs_ = 2000.0;
    double lowFrequencyStatusModeQueryIntervalMs_ = 2000.0;
    double lowFrequencyStatusModeQueryTimeoutMs_ = 1000.0;
    double lowFrequencyStatusFieldAsciiIntervalMs_ = 5000.0;
    double lowFrequencyStatusFieldAsciiCharAspect_ = 2.0;
    int lowFrequencyStatusFieldAsciiWidth_ = 45;
    mutable std::mutex lowFrequencyStatusMutex_;
    std::string pendingModeQueryUuid_;
    rclcpp::Time pendingModeQueryTime_;
    rclcpp::Time lastModeQueryTime_;
    rclcpp::Time lastLowFrequencyStatusLogTime_;
    rclcpp::Time lastFieldAsciiLogTime_;
    int sdkRobotMode_ = -1;
    int sdkRobotModeStatus_ = -1;
    rclcpp::Time sdkRobotModeTime_;
    std::string sdkRobotModeError_ = "no_response_yet";
    bool lowFrequencyStatusBallSeenOnce_ = false;
};
