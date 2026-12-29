// ROS node assembly and the per-frame call order.

#include "brain.h"
#include <chrono>
#include <functional>
#include <stdexcept>

using namespace std;

using std::placeholders::_1;

#define SUB_STATE_QUEUE_SIZE 1

Brain::~Brain()
{
    communication.reset(); // join UDP workers before shared state and its mutex are destroyed
    if (client) client->stopMotionCallbacks(); // join before destroying Brain state
}

void Brain::init()
{

    config = std::make_shared<BrainConfig>();
    loadConfig();

    data = std::make_shared<BrainData>();
    ballStateEstimator = std::make_unique<ball_state_estimator::BallStateEstimator>(ballTrackingParameters_);
    locator = std::make_shared<Locator>();
    log = std::make_shared<BrainLog>(this);
    tree = std::make_shared<BrainTree>(this);
    client = std::make_shared<RobotClient>(this);
    communication = std::make_shared<BrainCommunication>(this);


    locator->init(config->fieldDimensions, config->pfMinMarkerCnt, config->pfMaxResidual);
    initializeFieldUkf();
    if (get_parameter("strategy.team_play.parallel_pass_search").as_bool()) {
        try {
            passSearch_.start();
        } catch (const std::system_error& error) {
            RCLCPP_WARN(get_logger(), "Using serial pass search: %s", error.what());
        }
    }


    tree->init();


    client->init();
    if (bhumanHeadPose_ && !client->usesBHuman())
        throw std::invalid_argument("factory backend requires camera.pose_source=head_pose_stamped");

    log->prepare();



    // Finish all shared-state initialization before communication threads are
    // allowed to read and publish it.
    const auto now = get_clock()->now();
    data->lastSuccessfulLocalizeTime = now;
    data->timeLastDet = now;
    data->timeLastLineDet = now;
    data->timeLastGamecontrolMsg = now;
    data->ball.timePoint = rclcpp::Time(0, 0, RCL_ROS_TIME);

    for (int i = 0; i < HL_MAX_NUM_PLAYERS; i++) {
        data->tmStatus[i].isAlive = false;
        data->tmStatus[i].timeLastCom = now;
    }
    data->tmLastCmdChangeTime = now;

    communication->initCommunication();


    detectionsSubscription = create_subscription<vision_interface::msg::Detections>("/booster_vision/detection", rclcpp::QoS(1), bind(&Brain::detectionsCallback, this, _1));
    subFieldLine = create_subscription<vision_interface::msg::LineSegments>("/booster_vision/line_segments", SUB_STATE_QUEUE_SIZE, bind(&Brain::fieldLineCallback, this, _1));

    // Keep only the newest sensor sample and match the Booster publisher's best-effort QoS.
    // A reliable subscriber cannot match a best-effort publisher, leaving odometry stale.
    const auto latestSensorQos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort().durability_volatile();
    const auto latestReliableQos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().durability_volatile();
    if (client->usesBHuman()) {
        stampedOdometerSubscription_ = create_subscription<booster_msgs::msg::RpcRespMsg>(
            "/bhuman_motion/odometry", latestSensorQos, bind(&Brain::stampedOdometerCallback, this, _1));
    } else {
        odometerSubscription = create_subscription<booster_interface::msg::Odometer>("/odometer_state", latestSensorQos, bind(&Brain::odometerCallback, this, _1));
    }
    lowStateSubscription = create_subscription<booster_interface::msg::LowState>("/low_state", latestSensorQos, bind(&Brain::lowStateCallback, this, _1));
    if (!bhumanHeadPose_)
        headPoseSubscription = create_subscription<geometry_msgs::msg::PoseStamped>("/head_pose_stamped", latestSensorQos, bind(&Brain::headPoseCallback, this, _1));
    recoveryStateSubscription = create_subscription<booster_interface::msg::RawBytesMsg>("fall_down_recovery_state", latestReliableQos, bind(&Brain::recoveryStateCallback, this, _1));

    if (config->rerunLogEnableFile || config->rerunLogEnableTCP) {
        string imageTopic = get_parameter("vision.image_topic").as_string();
        imageSubscription = create_subscription<sensor_msgs::msg::Image>(imageTopic, rclcpp::SensorDataQoS().keep_last(1), bind(&Brain::imageCallback, this, _1));
    }
    string depthTopic = get_parameter("vision.depth_image_topic").as_string();
    depthImageSubscription = create_subscription<sensor_msgs::msg::Image>(depthTopic, SUB_STATE_QUEUE_SIZE, bind(&Brain::depthImageCallback, this, _1));

    pubSoundPlay = create_publisher<std_msgs::msg::String>("/play_sound", 10);
    pubSpeak = create_publisher<std_msgs::msg::String>("/speak", 10);
    pubKickBall = create_publisher<brain::msg::Kick>("/kick_ball", 10);
    ballTrackingPublisher_ = create_publisher<std_msgs::msg::String>(
        "/brain/ball_tracking_diagnostics", rclcpp::QoS(1).reliable().transient_local());
    setupLowFrequencyDiagnostics();

    kickMsgRateWindowStart_ = std::chrono::steady_clock::now();
    kickMsgRateTimer_ = create_wall_timer(std::chrono::seconds(5),
        [this]() {
            const auto now = std::chrono::steady_clock::now();
            const double elapsedSeconds = std::chrono::duration<double>(now - kickMsgRateWindowStart_).count();
            const auto sent = kickMsgPublishedCount_.exchange(0, std::memory_order_relaxed);
            kickMsgRateWindowStart_ = now;
            RCLCPP_INFO(get_logger(),
                "[kick_msg_rate] topic=/kick_ball avg_fps=%.2f sent=%llu window=%.3fs",
                static_cast<double>(sent) / elapsedSeconds,
                static_cast<unsigned long long>(sent), elapsedSeconds);
        });
}

void Brain::tick()
{
    // The strategy tick and ROS executor run on separate threads. Serialize access to BrainData
    // so odometerCallback and calibrateOdom cannot overwrite a partially updated Pose2D.
    std::lock_guard<std::recursive_mutex> stateLock(brainStateMutex_);

    syncMotionState();

    // Update diagnostics and recording.
    logDebugInfo();
    logLags();
    statusReport();
    playSoundForFun();
    updateLogFile();

    updateMemory();
    ObstacleScan::Tick scan(obstacleScan_);
    handleSpecialStates();
    handleCooperation();

    tree->tick();
    // Publish the goalkeeper target to the motion controller in the same tick the tree computes it.
    pubKickMsg();
    logBallTracking();
    if (lowFrequencyStatusEnable_) {
        const auto now = get_clock()->now();
        sendModeQueryIfNeeded(now);
        logLowFrequencyDiagnostics(now);
    }
}

double Brain::msecsSince(rclcpp::Time time)
{
    auto now = this->get_clock()->now();
    if (time.get_clock_type() != now.get_clock_type()) return 1e18;
    return (now - time).nanoseconds() / 1e6;
}

rclcpp::Time Brain::timePointFromHeader(std_msgs::msg::Header header) {
    auto stamp = header.stamp;
    // Zero nanoseconds is valid on an exact second. Preserve it so vision and odometry align.
    // A completely zero timestamp remains invalid and triggers the caller's fallback.
    if (stamp.sec < 0 || (stamp.sec == 0 && stamp.nanosec == 0))
        return rclcpp::Time(0, 0, RCL_ROS_TIME);
    return rclcpp::Time(stamp.sec, stamp.nanosec, RCL_ROS_TIME);
}
