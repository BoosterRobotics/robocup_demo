// Camera and object observations entering the world model.

#include "brain.h"
#include <algorithm>
#include <chrono>
#include <utility>
#include <cmath>
#include <Eigen/Geometry>
#include "utils/math.h"
#include "utils/misc.h"
#include "utils/print.h"

using namespace std;

namespace
{
double pitchToGroundObject(double robotHeight, double horizontalRange)
{
    // GameObject::range is the XY-plane distance, not the camera-to-object
    // hypotenuse. atan2 is therefore the correct geometry and stays defined
    // for a ground object directly below the robot (horizontalRange == 0).
    return std::atan2(robotHeight, horizontalRange);
}
} // namespace

bool Brain::isBoundingBoxInCenter(BoundingBox boundingBox, double xRatio, double yRatio) {
    double x = (boundingBox.xmin + boundingBox.xmax) / 2.0;
    double y = (boundingBox.ymin + boundingBox.ymax) / 2.0;

    return (x  > config->camPixX * (1 - xRatio) / 2)
        && (x < config->camPixX * (1 + xRatio) / 2)
        && (y > config->camPixY * (1 - yRatio) / 2)
        && (y < config->camPixY * (1 + yRatio) / 2);
}

void Brain::detectionsCallback(const vision_interface::msg::Detections &msg)
{
    std::lock_guard<std::recursive_mutex> stateLock(brainStateMutex_);

    data->camConnected = true;
    auto timePoint = timePointFromHeader(msg.header);

    auto now = get_clock()->now();
    if (const auto reason=ball_state_estimator::captureRejection(timePoint.nanoseconds(),
            lastDetectionFrameTime_.nanoseconds(),now.nanoseconds(),ballTrackingParameters_.maxObservationAge)) {
        RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),2500,
            "vision frame discarded reason=%s age_ms=%.1f",reason,(now-timePoint).seconds()*1000.);
        return;
    }
    lastDetectionFrameTime_=timePoint;
    data->timeLastDet = timePoint; // Retain the source timestamp for latency diagnostics.

    const auto gameObjects = getGameObjects(msg, timePoint);
    vector<GameObject> balls, goalposts, robots, markings;
    for (const auto& obj : gameObjects) {
        if (obj.label == "Ball") {
            if (!useSimBallModel_) balls.push_back(obj);
        } else if (obj.label == "Goalpost") {
            goalposts.push_back(obj);
        } else if (obj.label == "Opponent" || obj.label == "Robot" || obj.label == "FallenRobot" ||
                   (obj.label == "Person" && config->treatPersonAsRobot)) {
            robots.push_back(obj);
        } else if (obj.label == "LCross" || obj.label == "TCross" ||
                   obj.label == "XCross" || obj.label == "PenaltyPoint") {
            markings.push_back(obj);
        }
    }

    // Update each group separately.
    updateFieldUkf(timePoint, {}, markings, false);
    if (!useSimBallModel_) detectProcessBalls(balls, timePoint);
    if (msg.corner_pos.size() >= 8) detectProcessVisionBox(msg, timePoint);
    observeVisualObstacles(robots,goalposts);
    detectProcessGoalposts(std::move(goalposts));
    detectProcessMarkings(std::move(markings));
    detectProcessRobots(std::move(robots));

    logDetection(gameObjects);
}

void Brain::imageCallback(const sensor_msgs::msg::Image &msg)
{

    // Always update dimensions; only logging/encoding is sampled.
    config->camPixX = msg.width;
    config->camPixY = msg.height;
    static uint64_t counter = 0;
    if (counter++ % std::max(1, config->rerunLogImgInterval) == 0 && log->imageDue())
    {
        log->log("debug/imageCallback", rerun::TextLog(format("img width: %.d, img height: %.d", msg.width, msg.height)));

        cv::Mat image;
        // Convert supported image encodings to BGR.
        if (msg.encoding == "nv12" || msg.encoding == "NV12") {
            // NV12: Y plane (H x W) + interleaved UV (H/2 x W)
            size_t expected = (size_t)(msg.width * msg.height * 3 / 2);
            if (msg.data.size() < expected) {
                prtErr(format("NV12 buffer too small. got %zu expect >= %zu", msg.data.size(), expected));
                return;
            }
            cv::Mat yuv(msg.height + msg.height / 2, msg.width, CV_8UC1, const_cast<uint8_t*>(msg.data.data()));
            cv::cvtColor(yuv, image, cv::COLOR_YUV2BGR_NV12);
        } else if (msg.encoding == "bgra8") {
            // Wrap the BGRA image as an OpenCV matrix.
            image = cv::Mat(msg.height, msg.width, CV_8UC4, const_cast<uint8_t *>(msg.data.data()));
            cv::Mat imageBGR;
            // Drop the alpha channel.
            cv::cvtColor(image, imageBGR, cv::COLOR_BGRA2BGR);
            image = imageBGR;
        } else if (msg.encoding == "bgr8") {
            // BGR8 is already in the desired order.
            image = cv::Mat(msg.height, msg.width, CV_8UC3, const_cast<uint8_t *>(msg.data.data()));
        } else if (msg.encoding == "rgb8") {
            // Swap red and blue for RGB8 input.
            image = cv::Mat(msg.height, msg.width, CV_8UC3, const_cast<uint8_t *>(msg.data.data()));
            cv::cvtColor(image, image, cv::COLOR_RGB2BGR);
        } else {
            // Report unsupported encodings.
            prtErr(format("Unsupported image encoding: %s", msg.encoding.c_str()));
            return;
        }

        // Compress the frame before logging.
        std::vector<uint8_t> compressed_image;
        std::vector<int> compression_params = {cv::IMWRITE_JPEG_QUALITY, 10}; // Use low JPEG quality to reduce bandwidth.
        cv::imencode(".jpg", image, compressed_image, compression_params);

        // Send the compressed image to Rerun.
        // double time = msg.header.stamp.sec + static_cast<double>(msg.header.stamp.nanosec) * 1e-9;
        // log->setTimeSeconds(time);
        log->setTimeSeconds(timePointFromHeader(msg.header).seconds());
        log->log("image/img", rerun::EncodedImage::from_bytes(compressed_image));
    }
}

void Brain::headPoseCallback(const geometry_msgs::msg::PoseStamped& stamped)
{
    std::lock_guard<std::recursive_mutex> stateLock(brainStateMutex_);

    const auto &msg = stamped.pose;
    if (stamped.header.stamp.sec < 0 || stamped.header.stamp.nanosec >= 1000000000u) return;
    const rclcpp::Time sourceTime(stamped.header.stamp, RCL_ROS_TIME);
    if (sourceTime.nanoseconds() <= 0 || msecsSince(sourceTime) < -50. || msecsSince(sourceTime) > 1000.) return;
    // Construct the head-to-base transform.
    Eigen::Matrix4d headToBase = Eigen::Matrix4d::Identity();

    // Derive rotation from the normalized quaternion.
    Eigen::Quaterniond q(
        msg.orientation.w,
        msg.orientation.x,
        msg.orientation.y,
        msg.orientation.z
    );
    if (!q.coeffs().allFinite() || q.norm() < 1e-6 ||
        !std::isfinite(msg.position.x) || !std::isfinite(msg.position.y) || !std::isfinite(msg.position.z)) return;
    q.normalize();
    headToBase.block<3,3>(0,0) = q.toRotationMatrix();

    // Set the translation.
    headToBase.block<3,1>(0,3) = Eigen::Vector3d(
        msg.position.x,
        msg.position.y,
        msg.position.z
    );

    // Compose with the calibrated camera-to-head transform.
    data->camToRobot = headToBase * config->camToHead;
}

vector<GameObject> Brain::getGameObjects(const vision_interface::msg::Detections& detections,
                                         const rclcpp::Time& timePoint)
{
    vector<GameObject> res;
    res.reserve(detections.detected_objects.size());
    for (const auto& obj : detections.detected_objects) {
        if (obj.position_projection.size() < 2 || !std::isfinite(obj.position_projection[0]) ||
            !std::isfinite(obj.position_projection[1])) continue;

        auto& gObj = res.emplace_back();
        gObj.timePoint = timePoint;
        gObj.label = obj.label;
        gObj.color = obj.color;

        if (obj.target_uv.size() == 2)
        { // Precise pixel location of a field landmark.
            gObj.precisePixelPoint.x = static_cast<double>(obj.target_uv[0]);
            gObj.precisePixelPoint.y = static_cast<double>(obj.target_uv[1]);
        }

        gObj.boundingBox.xmax = obj.xmax;
        gObj.boundingBox.xmin = obj.xmin;
        gObj.boundingBox.ymax = obj.ymax;
        gObj.boundingBox.ymin = obj.ymin;
        gObj.confidence = obj.confidence;
        if ((gObj.label == "Robot" || gObj.label == "Opponent" || gObj.label == "FallenRobot") && obj.target_uv.size() == 3 &&
            std::isfinite(obj.target_uv[2])) gObj.obstacleHalfWidth = obj.target_uv[2];
        gObj.positionCovariance = obj.position_covariance;
        gObj.positionCovarianceStand = obj.position_covariance_stand;
        gObj.posToRobot.x = obj.position_projection[0];
        gObj.posToRobot.y = obj.position_projection[1];
        updateObjectMeasurements(gObj);

        // Transform the observation into field coordinates.
        transCoord(
            gObj.posToRobot.x, gObj.posToRobot.y, 0,
            data->robotPoseToField.x, data->robotPoseToField.y, data->robotPoseToField.theta,
            gObj.posToField.x, gObj.posToField.y, gObj.posToField.z // The planar transform only uses x and y downstream.
        );
    }

    return res;
}

void Brain::detectProcessBalls(const vector<GameObject> &ballObjs, const rclcpp::Time &stamp)
{
    const GameObject *candidate = nullptr;
    for (const auto &ball : ballObjs) {
        if (!std::isfinite(ball.posToRobot.x) || !std::isfinite(ball.posToRobot.y) ||
            ball.posToRobot.x < -.5 || ball.posToRobot.x > 15. ||
            !std::isfinite(ball.confidence) || ball.confidence <= 0. ||
            (!client->usesBHuman() && ball.confidence < config->ballConfidenceThreshold))
            continue;
        if (!candidate || ball.confidence > candidate->confidence)
            candidate = &ball;
    }
    ballObservationQueue_.push_back({candidate ? std::optional<GameObject>(*candidate) : std::nullopt,
                                     stamp, std::chrono::steady_clock::now()});
    drainBallObservationQueue();
}

void Brain::applyBallObservationResult(const GameObject *accepted, bool countVisibilityMiss)
{
    const auto now = get_clock()->now();
    if (accepted)
    { // Confirmed observation; all consumers receive the filtered model.
        data->ballDetected = true;

        data->ball = *accepted;

        tree->setEntry<bool>("ball_location_known", true);
        updateBallPrediction();
        updateBallOut();
        data->lose_ball = false;
    }
    else
    { // No ball detection in this frame.
        data->ballDetected = false;
        data->ball.boundingBox.xmin = 0;
        data->ball.boundingBox.xmax = 0;
        data->ball.boundingBox.ymin = 0;
        data->ball.boundingBox.ymax = 0;

        if (data->ball.timePoint.seconds() > 0.0)
        {
            double msecs = (now - data->ball.timePoint).nanoseconds() / 1e6;
            data->lose_ball = (msecs > get_parameter("strategy.ball_lost_msecs").as_double());
        }
        else
        {
            data->lose_ball = false;
        }
    }

    // A deferred frame is neither a detection nor a miss until its odometry
    // is available or its wait expires. Count visibility in capture order.
    const auto &p = data->ball.posToRobot;
    bool expectedVisible = false;
    if (countVisibilityMiss && ballEstimate_.valid && p.x > .13) {
        const double range = std::hypot(p.x, p.y);
        expectedVisible = range < 1. &&
            std::abs(toPInPI(std::atan2(p.y, p.x) - data->headYaw)) < config->camAngleX * .5 &&
            std::abs(pitchToGroundObject(config->robotHeight, range) - data->headPitch) < config->camAngleY * .5;
    }
    ballVisibility_.observe(data->ballDetected, expectedVisible);

    // Compute the field bearing from the robot to the ball.
    // Use a neutral value until a valid ball estimate is available.
    if (tree->getEntry<bool>("ball_location_known") ||
        tree->getEntry<bool>("tm_ball_pos_reliable")) {
        data->robotBallAngleToField = atan2(
            data->ball.posToField.y - data->robotPoseToField.y,
            data->ball.posToField.x - data->robotPoseToField.x);
    } else {
        data->robotBallAngleToField = 0.0;
    }
}

void Brain::detectProcessMarkings(vector<GameObject> markings)
{
    constexpr double confidenceValve = 50;
    size_t crosses = 0;
    field_localization::Point firstCross = field_localization::Point::Zero();
    double crossSeparation = 0.;
    for (const auto& obj : markings) {
        if (obj.label != "XCross" || obj.confidence < confidenceValve) continue;
        const field_localization::Point p(obj.posToRobot.x,obj.posToRobot.y);
        if (++crosses == 1) firstCross = p;
        else crossSeparation = (p-firstCross).norm();
    }
    const bool rejectCrosses = field_localization::conflictingDiameter(crosses,crossSeparation,
        config->fieldDimensions.circleRadius);
    if (rejectCrosses) RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
        "field_projection reason=circle_diameter crosses=%zu measured_m=%.2f expected_m=%.2f",
        crosses,crossSeparation,2.*config->fieldDimensions.circleRadius);
    markings.erase(std::remove_if(markings.begin(), markings.end(), [&](const GameObject& marking) {
        return marking.confidence < confidenceValve || (rejectCrosses && marking.label == "XCross") ||
               marking.posToRobot.x < -0.5 || marking.posToRobot.x > 15.0;
    }), markings.end());
    for (auto& marking : markings) identifyMarking(marking);
    if (!log->visualDue("field/identified_markings")) {
        data->setMarkings(std::move(markings));
        return;
    }
    data->setMarkings(markings);
    log->setTimeNow();
    vector<rerun::LineStrip2D> circles = {};
    vector<string> labels = {};

    for (const auto& m : markings) {
        if (m.id >= 0) {
            circles.push_back(log->circle(m.posToField.x, -m.posToField.y, 0.3));
            labels.push_back(format("%s c=%.2f", m.name.c_str(), m.idConfidence));
        }
    }

    log->log("field/identified_markings",
        rerun::LineStrips2D(rerun::Collection<rerun::components::LineStrip2D>(circles))
       .with_radii(0.01)
       .with_labels(labels)
       .with_colors(0xFFFFFFFF));
}

void Brain::detectProcessGoalposts(vector<GameObject> goalposts)
{
    goalposts.erase(std::remove_if(goalposts.begin(), goalposts.end(),
        [](const GameObject& post) { return post.confidence < 50; }), goalposts.end());
    for (auto& post : goalposts) identifyGoalpost(post);
    data->setGoalposts(std::move(goalposts));
}

void Brain::detectProcessRobots(vector<GameObject> robots)
{
    robots.erase(std::remove_if(robots.begin(), robots.end(),
        [](const GameObject& robot) { return robot.confidence < 50; }), robots.end());
    data->setRobots(std::move(robots));
}

void Brain::detectProcessVisionBox(const vision_interface::msg::Detections& msg, const rclcpp::Time& timePoint) {
    auto& box = data->visionBox;
    box.timePoint = timePoint;
    auto& points = box.posToRobot;
    points.assign(msg.corner_pos.begin(), msg.corner_pos.end());

    // Identify the two far corners from the original four vertices before clipping.
    const auto behindCamera = [&](int corner) {
        const int a = 2 * ((corner + 3) % 4);
        const int b = 2 * ((corner + 1) % 4);
        const int c = 2 * corner;
        return (points[a] - points[c]) * (points[b + 1] - points[c + 1]) -
               (points[a + 1] - points[c + 1]) * (points[b] - points[c]) < 0.;
    };
    const bool clip[] = {behindCamera(3), behindCamera(2)};
    constexpr double VISION_LIMIT = 20.;
    for (int i = 0; i < 2; ++i) {
        if (!clip[i]) continue;
        auto& x = points[2 * i];
        auto& y = points[2 * i + 1];
        const double length = std::hypot(x, y);
        if (length > 0.) {
            x = -x / length * VISION_LIMIT;
            y = -y / length * VISION_LIMIT;
        }
    }
}

void Brain::updateRelativePos(GameObject &obj) {
    const auto pr = data->field2robot({obj.posToField.x, obj.posToField.y, 0.});
    obj.posToRobot.x = pr.x;
    obj.posToRobot.y = pr.y;
    updateObjectMeasurements(obj);
}

void Brain::updateObjectMeasurements(GameObject &obj) {
    obj.range = norm(obj.posToRobot.x, obj.posToRobot.y);
    obj.yawToRobot = atan2(obj.posToRobot.y, obj.posToRobot.x);
    obj.pitchToRobot = pitchToGroundObject(config->robotHeight, obj.range);
}

void Brain::projectObjectToField(GameObject &obj) {
    const auto pf = data->robot2field({obj.posToRobot.x, obj.posToRobot.y, 0.});
    obj.posToField.x = pf.x;
    obj.posToField.y = pf.y;
}

void Brain::updateFieldPos(GameObject &obj) {
    projectObjectToField(obj);
    updateObjectMeasurements(obj);
}
