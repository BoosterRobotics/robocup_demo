// Odometry, field pose history, and per-frame object memory.

#include "brain.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include "utils/math.h"
#include "utils/misc.h"
#include "utils/print.h"

using namespace std;

void Brain::updateMemory()
{
    updateBallMemory();
    updateRobotMemory();
    updateObstacleMemory();
    updateKickoffMemory();
}

void Brain::updateObstacleMemory() {

    auto obstacles = data->getObstacles();
    const double expiryMs = get_parameter("obstacle_avoidance.obstacle_memory_msecs").as_double();
    obstacles.erase(std::remove_if(obstacles.begin(), obstacles.end(), [&](const GameObject& obs) {
        return obs.label == "Ball" || msecsSince(obs.timePoint) > expiryMs;
    }), obstacles.end());
    for (auto& obs : obstacles) updateRelativePos(obs);

    const bool ballLocationKnown =
        tree->getEntry<bool>("ball_location_known") ||
        tree->getEntry<bool>("tm_ball_pos_reliable");
    if (ballLocationKnown &&
        ((get_parameter("obstacle_avoidance.enable_freekick_avoid").as_bool() && isFreekickStartPlacing())
         || tree->getEntry<string>("gc_game_state") == "READY")) {
        obstacles.push_back(data->ball);
    }

    data->setObstacles(std::move(obstacles));
    logObstacles();
}

void Brain::updateBallMemory()
{
    drainBallObservationQueue();
    updateBallEstimate();
    if (useSimBallModel_ && ballEstimate_.valid) {
        // Check field bounds using the estimate before the round trip through field coordinates.
        data->ball.range = norm(data->ball.posToRobot.x, data->ball.posToRobot.y);
        updateBallOut();
    }
    const double ballAgeMs = msecsSince(data->ball.timePoint);
    if (ballAgeMs > ballTrackingParameters_.maxObservationAge * 1000.)
        data->ballDetected = false;
    data->lose_ball = data->ball.timePoint.nanoseconds() > 0 &&
        ballAgeMs > get_parameter("strategy.ball_lost_msecs").as_double();

    if (ballAgeMs / 1000. > get_parameter("strategy.ball_memory_timeout").as_double())
    {
        tree->setEntry<bool>("ball_location_known", false);
        tree->setEntry<bool>("ball_out", false);
    }

    const bool localBall = tree->getEntry<bool>("ball_location_known");
    const bool teamBall = tree->getEntry<bool>("tm_ball_pos_reliable");
    const bool ballLocationKnown = localBall || teamBall;
    if (ballLocationKnown) {
        updateRelativePos(data->ball);
        data->robotBallAngleToField = atan2(
            data->ball.posToField.y - data->robotPoseToField.y,
            data->ball.posToField.x - data->robotPoseToField.x);
    } else {
        if (ballEstimate_.valid) updateObjectMeasurements(data->ball);
        data->robotBallAngleToField = 0.0;
    }
    if (teamBall) {
        updateRelativePos(data->tmBall);
    }

    data->reliableBallPredict = false;
    if (!data->ballDetected && ballEstimate_.valid && ballAgeMs <= 1000. &&
        data->ballPosPredictTime.nanoseconds() > 0) {
        const double stepMs = std::max(1.0, get_parameter("ball_predictor.step_interval").as_double());
        const double ageMs = msecsSince(data->ballPosPredictTime);
        auto& trajectory = data->predictedBallPos;
        if (const auto idx = trajectory.startIndex(ageMs, stepMs, 1000.)) {
            const auto pred = trajectory.sample(*idx);
            if (std::isfinite(pred.x) && std::isfinite(pred.y)) {
                data->ball.reliablePredictPosToField = {pred.x, pred.y, 0.0};
                const auto predRobot = data->field2robot({pred.x, pred.y, 0.0});
                data->ball.reliablePredictPosToRobot = {predRobot.x, predRobot.y, 0.0};
                data->reliableBallPredict = true;
            }
        }
    }
    tree->setEntry<double>("ball_range", ballLocationKnown ? data->ball.range : 0.0);

    if (!log->enabled()) return;
    log->setTimeNow();
    log->logBall(
        "field/ball",
        data->ball.posToField,
        data->ballDetected ? 0x00FF00FF : 0x006600FF,
        data->ballDetected,
        localBall
        );
    log->logBall(
        "field/tmBall",
        data->tmBall.posToField,
        0xFFFF00FF,
        teamBall,
        teamBall
        );
}

void Brain::updateBallPrediction()
{
    updateBallEstimate();
    if (ballEstimate_.valid) updateObjectMeasurements(data->ball);
}

// Observation and calibration callbacks use the original robot-relative estimate.
// Restore the final relative pose before computing angles during memory updates.
void Brain::updateBallEstimate()
{
    const auto now = get_clock()->now();
    const bool standing = client->motionConnected() && client->motionStatus().rfind("stand:", 0) == 0;
    if (!standing) ballStandingSince_ = 0.;
    else if (ballStandingSince_ <= 0.) ballStandingSince_ = now.seconds();
    const auto &odom = data->robotPoseToOdom;
    ballReferenceOdom_ = odom;
    ballEstimate_ = useSimBallModel_ ? simBallEstimate_ :
        ballStateEstimator->estimate(now.seconds(), {odom.x, odom.y, odom.theta});
    const bool odomFresh = data->timeLastOdom.nanoseconds() > 0 && msecsSince(data->timeLastOdom) <= 500.;
    if (!ballEstimate_.valid || !odomFresh ||
        now.seconds() - ballEstimate_.lastSeen > get_parameter("strategy.ball_memory_timeout").as_double()) {
        ballEstimate_.valid = false;
        data->ballDetected = false;
        tree->setEntry<bool>("ball_location_known", false);
        data->ballEstVelX = data->ballEstVelY = data->ballEstSpeed = 0.;
        data->ballEstIsRolling = data->reliableBallPredict = false;
        data->predictedBallPos.clear();
        return;
    }
    if (useSimBallModel_) tree->setEntry<bool>("ball_location_known", true);
    data->ball.posToRobot = {ballEstimate_.position.x(), ballEstimate_.position.y(), 0.};
    projectObjectToField(data->ball);
    const double yaw = data->robotPoseToField.theta;
    const Eigen::Vector2d fieldVelocity = Eigen::Rotation2Dd(yaw) * ballEstimate_.velocity;
    const Point estimatePosition = data->ball.posToField;
    const ball_state_estimator::Vec2 estimateVelocity{fieldVelocity.x(), fieldVelocity.y()};

    const double stepSec = std::max(0.001,
        get_parameter("ball_predictor.step_interval").as_double() / 1000.0);
    const int stepCnt = std::max(1,
        static_cast<int>(get_parameter("ball_predictor.step_cnt").as_int()));
    data->ballEstVelX = estimateVelocity.x;
    data->ballEstVelY = estimateVelocity.y;
    data->ballEstSpeed = estimateVelocity.norm();
    data->ballEstIsRolling = ballEstimate_.rolling && data->ballEstSpeed >= ballTrackingParameters_.minSpeed;

    const auto& fd = config->fieldDimensions;
    data->predictedBallPos.reset({estimatePosition.x, estimatePosition.y}, estimateVelocity,
                                 {fd.length / 2., fd.width / 2.}, ballTrackingParameters_.friction,
                                 stepSec, stepCnt);
    data->ballPosPredictTime = now;
}

void Brain::updateRobotMemory() {
    auto robots = data->getRobots();
    robots.erase(std::remove_if(robots.begin(), robots.end(), [&](const GameObject& robot) {
        return msecsSince(robot.timePoint) > 1000;
    }), robots.end());
    for (auto& robot : robots) updateRelativePos(robot);
    logMemRobots(robots);
    data->setRobots(std::move(robots));
}

bool Brain::isBallOut(double locCompareDist, double lineCompareDist)
{
    const auto& ball = data->ball;
    auto fd = config->fieldDimensions;

    if (fabs(ball.posToField.x) > fd.length / 2 + locCompareDist)
        return true;
    if (fabs(ball.posToField.y) > fd.width / 2 + locCompareDist)
        return true;

    for (const auto& line : data->getFieldLines()) {
        if (
            (line.type == LineType::TouchLine || line.type == LineType::GoalLine)
            && line.confidence > 1.0
         ) {
            Point2D p = {ball.posToField.x, ball.posToField.y};
            // prtWarn(format("Ball: %.2f, %.2f PerpDist: %.2f", ball.posToField.x, ball.posToField.y, pointPerpDistToLine(p, line.posToField)));
            if (pointPerpDistToLine(p, line.posToField) > lineCompareDist) return true;
        }
    }
    return false;
}

void Brain::updateBallOut() {
    bool lastBallOut = tree->getEntry<bool>("ball_out");
    double range = lastBallOut ? 4.0 : 2.5;
    double threshold = config->ballOutThreshold;
    threshold += (data->isFreekickKickingOff ? 1.0 : 0.0); // Allow a wider margin during a free kick.
    threshold *= (lastBallOut ? 1.0 : 1.5); // Require a larger margin to enter the out-of-bounds state.
    tree->setEntry<bool>("ball_out", isBallOut(threshold, 10.0) && data->ball.range < range); // Use field position only for nearby observations.
}

double Brain::distToBorder() {
    vector<Line> borders;
    auto fd = config->fieldDimensions;
    borders.push_back({fd.length / 2, fd.width / 2, -fd.length / 2, fd.width / 2});
    borders.push_back({fd.length / 2, -fd.width / 2, -fd.length / 2, -fd.width / 2});
    borders.push_back({fd.length / 2, fd.width / 2, fd.length / 2, -fd.width / 2});
    borders.push_back({-fd.length / 2, fd.width / 2, -fd.length / 2, -fd.width / 2});
    double maxDist = -100;
    Point2D robot = {data->robotPoseToField.x, data->robotPoseToField.y};
    for (int i = 0; i < borders.size(); i++) {
        auto line = borders[i];
        double dist = pointPerpDistToLine(robot, line);
        if (dist > maxDist) maxDist = dist;
    }
    return maxDist;
}

bool Brain::canUseLocalizationFrame(int64_t stampNs)
{
    if (!client->usesBHuman()) return true;
    if (fallLocalizationHoldActive_ || stampNs < bhumanLocalizationAfterNs_) return false;
    const auto recovery = client->motionRecovery();
    return !recovery.external_localizing || hasBHumanRecoveryOdometry(recovery);
}

void Brain::projectOdometryToField()
{
    transCoord(data->robotPoseToOdom.x, data->robotPoseToOdom.y, data->robotPoseToOdom.theta,
               data->odomToField.x, data->odomToField.y, data->odomToField.theta,
               data->robotPoseToField.x, data->robotPoseToField.y, data->robotPoseToField.theta);
}

void Brain::updateFallLocalizationHoldState(bool holdActive)
{
    if (holdActive && !fallLocalizationHoldActive_) {
        fallLocalizationHoldActive_ = true;
        fieldUkf_.clear();
        fallLocalizationHoldPose_ = data->robotPoseToField;
        fallLocalizationHoldOdomToField_ = data->odomToField;
        RCLCPP_WARN(
            get_logger(),
            "Freezing field localization during fall recovery at (%.3f, %.3f, %.3f)",
            fallLocalizationHoldPose_.x,
            fallLocalizationHoldPose_.y,
            fallLocalizationHoldPose_.theta);
    } else if (!holdActive && fallLocalizationHoldActive_) {
        fallLocalizationHoldActive_ = false;
        RCLCPP_INFO(
            get_logger(),
            "Released fall localization hold at (%.3f, %.3f, %.3f)",
            fallLocalizationHoldPose_.x,
            fallLocalizationHoldPose_.y,
            fallLocalizationHoldPose_.theta);
    }
}

void Brain::reanchorFrozenPoseToCurrentOdom(const Pose2D &targetPose)
{
    const double xOr =
        -cos(data->robotPoseToOdom.theta) * data->robotPoseToOdom.x -
        sin(data->robotPoseToOdom.theta) * data->robotPoseToOdom.y;
    const double yOr =
        sin(data->robotPoseToOdom.theta) * data->robotPoseToOdom.x -
        cos(data->robotPoseToOdom.theta) * data->robotPoseToOdom.y;
    const double thetaOr = -data->robotPoseToOdom.theta;
    transCoord(
        xOr, yOr, thetaOr,
        targetPose.x, targetPose.y, targetPose.theta,
        data->odomToField.x, data->odomToField.y, data->odomToField.theta);
    data->robotPoseToField = targetPose;
}

void Brain::storeRobotPoseToOdomSample(const rclcpp::Time &stamp, const Pose2D &pose)
{
    if (stamp.nanoseconds() <= 0)
        return;

    constexpr int64_t kOdomPoseBufferNs = 5'000'000'000LL;
    std::lock_guard<std::mutex> lock(odomPoseBufferMutex_);
    odomPoseBuffer_.push_back(OdomPoseSample{stamp, pose, stampedFeet_});
    const int64_t newestNs = stamp.nanoseconds();
    while (!odomPoseBuffer_.empty() &&
           odomPoseBuffer_.front().stamp.get_clock_type() == stamp.get_clock_type() &&
           newestNs - odomPoseBuffer_.front().stamp.nanoseconds() > kOdomPoseBufferNs) {
        odomPoseBuffer_.pop_front();
    }
    while (odomPoseBuffer_.size() > 1000)
        odomPoseBuffer_.pop_front();
}

bool Brain::lookupRobotPoseToOdomAt(
    const rclcpp::Time &stamp, Pose2D &pose, double *ageMs, double maxAgeMs, bool requireCloseBracket,
    bool allowNearest, std::optional<ball_state_estimator::FootSample> *feet) const
{
    if (feet) feet->reset();
    if (ageMs != nullptr)
        *ageMs = -1.0;
    if (stamp.nanoseconds() <= 0)
        return false;

    const int64_t kMaxLookupAgeNs = static_cast<int64_t>(maxAgeMs * 1e6);
    std::lock_guard<std::mutex> lock(odomPoseBufferMutex_);
    if (odomPoseBuffer_.empty())
        return false;

    const int64_t targetNs = stamp.nanoseconds();
    auto upperIt = std::lower_bound(
        odomPoseBuffer_.begin(), odomPoseBuffer_.end(), targetNs,
        [](const OdomPoseSample &sample, int64_t target) {
            return sample.stamp.nanoseconds() < target;
        });

    if (upperIt != odomPoseBuffer_.end() && upperIt->stamp.get_clock_type() == stamp.get_clock_type() &&
        upperIt->stamp.nanoseconds() == targetNs) {
        pose = upperIt->pose;
        if (feet) *feet = upperIt->feet;
        if (ageMs) *ageMs = 0.;
        return true;
    }
    if (upperIt != odomPoseBuffer_.end() && upperIt != odomPoseBuffer_.begin()) {
        const auto lowerIt = std::prev(upperIt);
        if (lowerIt->stamp.get_clock_type() == stamp.get_clock_type() &&
            upperIt->stamp.get_clock_type() == stamp.get_clock_type()) {
            const int64_t lowerNs = lowerIt->stamp.nanoseconds();
            const int64_t upperNs = upperIt->stamp.nanoseconds();
            const int64_t nearestAbsDiffNs = std::min(targetNs - lowerNs, upperNs - targetNs);
            if (nearestAbsDiffNs >= 0 && nearestAbsDiffNs <= kMaxLookupAgeNs &&
                (!requireCloseBracket || (targetNs-lowerNs <= kMaxLookupAgeNs &&
                                          upperNs-targetNs <= kMaxLookupAgeNs))) {
                const double denom = static_cast<double>(upperNs - lowerNs);
                const double alpha = denom > 0.0
                    ? static_cast<double>(targetNs - lowerNs) / denom : 0.0;
                pose.x = lowerIt->pose.x + alpha * (upperIt->pose.x - lowerIt->pose.x);
                pose.y = lowerIt->pose.y + alpha * (upperIt->pose.y - lowerIt->pose.y);
                pose.theta = toPInPI(
                    lowerIt->pose.theta +
                    alpha * toPInPI(upperIt->pose.theta - lowerIt->pose.theta));
                if (feet && lowerIt->feet && upperIt->feet) {
                    const auto &a = *lowerIt->feet, &b = *upperIt->feet;
                    *feet = ball_state_estimator::FootSample{a.left + alpha * (b.left-a.left),
                        a.right + alpha * (b.right-a.right), stamp.seconds()};
                }
                if (ageMs != nullptr)
                    *ageMs = static_cast<double>(nearestAbsDiffNs) / 1e6;
                return true;
            }
        }
    }

    if (!allowNearest) return false;
    auto bestIt = odomPoseBuffer_.end();
    int64_t bestAbsDiffNs = std::numeric_limits<int64_t>::max();
    for (auto it = odomPoseBuffer_.begin(); it != odomPoseBuffer_.end(); ++it) {
        if (it->stamp.get_clock_type() != stamp.get_clock_type())
            continue;
        const int64_t absDiffNs = std::llabs(it->stamp.nanoseconds() - targetNs);
        if (absDiffNs < bestAbsDiffNs) {
            bestAbsDiffNs = absDiffNs;
            bestIt = it;
        }
    }
    if (bestIt == odomPoseBuffer_.end() || bestAbsDiffNs > kMaxLookupAgeNs)
        return false;
    pose = bestIt->pose;
    if (ageMs != nullptr)
        *ageMs = static_cast<double>(bestAbsDiffNs) / 1e6;
    return true;
}

void Brain::calibrateOdom(double x, double y, double theta, bool alignToVisionTime)
{
    std::lock_guard<std::recursive_mutex> stateLock(brainStateMutex_);
    obstacleScan_.invalidate();

    updateFallLocalizationHoldState(isTrueFallRecoveryState(data->recoveryState));
    if (isFallLocalizationHoldActive()) {
        if (!client->usesBHuman()) {
            reanchorFrozenPoseToCurrentOdom(fallLocalizationHoldPose_);
            fallLocalizationHoldOdomToField_ = data->odomToField;
        }
        return;
    }

    auto markings = data->getMarkings();
    Pose2D calibrationOdom = data->robotPoseToOdom;
    bool odomTimeMatched = false;
    double odomTimeAgeMs = -1.0;

    // Estimate the odometry-to-field transform at the time of the landmark observation.
    // Then project the current odometry through that transform.
    rclcpp::Time localizationFrameTime;
    for (const auto &marking : markings) {
        if (marking.timePoint.nanoseconds() <= 0)
            continue;
        if (localizationFrameTime.nanoseconds() <= 0 ||
            marking.timePoint.nanoseconds() > localizationFrameTime.nanoseconds()) {
            localizationFrameTime = marking.timePoint;
        }
    }

    if (alignToVisionTime && localizationFrameTime.nanoseconds() > 0 &&
        data->timeLastOdom.nanoseconds() > 0 &&
        data->timeLastOdom.get_clock_type() == localizationFrameTime.get_clock_type())
        odomTimeMatched = lookupRobotPoseToOdomAt(
            localizationFrameTime, calibrationOdom, &odomTimeAgeMs);

    double x_or, y_or, theta_or; // or = odom to robot
    x_or = -cos(calibrationOdom.theta) * calibrationOdom.x - sin(calibrationOdom.theta) * calibrationOdom.y;
    y_or = sin(calibrationOdom.theta) * calibrationOdom.x - cos(calibrationOdom.theta) * calibrationOdom.y;
    theta_or = -calibrationOdom.theta;


    transCoord(x_or, y_or, theta_or,
               x, y, theta,
               data->odomToField.x, data->odomToField.y, data->odomToField.theta);


    transCoord(
        data->robotPoseToOdom.x, data->robotPoseToOdom.y, data->robotPoseToOdom.theta,
        data->odomToField.x, data->odomToField.y, data->odomToField.theta,
        data->robotPoseToField.x, data->robotPoseToField.y, data->robotPoseToField.theta);


    // Refresh predictions from the local filter so localization corrections do not look like ball motion.
    updateBallPrediction();

    auto robots = data->getRobots();
    for (auto& robot : robots) updateFieldPos(robot);
    data->setRobots(robots);

    if (!log->enabled()) return;
    if (log->debugDue("debug/odom_calibration")) {
        log->setTimeNow();
        log->log("debug/odom_calibration", rerun::TextLog(format(
                "vision_odom_matched=%d age_ms=%.1f source=(%.3f, %.3f, %.3f) current=(%.3f, %.3f, %.3f) field=(%.3f, %.3f, %.3f)",
                odomTimeMatched ? 1 : 0,
                odomTimeAgeMs,
                calibrationOdom.x,
                calibrationOdom.y,
                calibrationOdom.theta,
                data->robotPoseToOdom.x,
                data->robotPoseToOdom.y,
                data->robotPoseToOdom.theta,
                data->robotPoseToField.x,
                data->robotPoseToField.y,
                data->robotPoseToField.theta)));
    }

    // Reproject these snapshots for display only. Clear the previous display even on empty frames.
    auto goalposts = data->getGoalposts();
    vector<GameObject> gameObjects;
    if (data->ballDetected || !markings.empty() || !robots.empty() || !goalposts.empty()) {
        if (!log->visualDue("field/detection_points") && !log->visualDue("image/detection_boxes")) return;
        for (auto& post : goalposts) updateFieldPos(post);
        for (auto& marking : markings) updateFieldPos(marking);
        gameObjects.reserve(1 + markings.size() + robots.size() + goalposts.size());
        if (data->ballDetected) gameObjects.push_back(data->ball);
        for (auto& marking : markings) gameObjects.push_back(std::move(marking));
        for (auto& robot : robots) gameObjects.push_back(std::move(robot));
        for (auto& post : goalposts) gameObjects.push_back(std::move(post));
    }
    log->setTimeNow();
    logDetection(gameObjects);
}

void Brain::odometerCallback(const booster_interface::msg::Odometer &msg)
{
    applyOdometry(msg, get_clock()->now());
}

void Brain::applyOdometry(const booster_interface::msg::Odometer &msg, const rclcpp::Time &callbackTime)
{
    std::lock_guard<std::recursive_mutex> stateLock(brainStateMutex_);
    // Reject duplicate/out-of-order source frames without resetting a valid track.
    if (data->timeLastOdom.nanoseconds() > 0 && callbackTime <= data->timeLastOdom) return;
    const double odomScale = client->usesBHuman() ? 1.0 : config->robotOdomFactor;
    if (!std::isfinite(msg.x) || !std::isfinite(msg.y) || !std::isfinite(msg.theta)) return;
    if (data->timeLastOdom.nanoseconds() > 0) {
        const double dt = (callbackTime-data->timeLastOdom).seconds();
        const double distance = std::hypot(msg.x*odomScale-data->robotPoseToOdom.x,
                                          msg.y*odomScale-data->robotPoseToOdom.y);
        const double turn = std::abs(toPInPI(msg.theta-data->robotPoseToOdom.theta));
        if (dt <= 0 || dt > 1. || distance > .2+4.*dt || turn > .2+4.*dt) {
            fieldUkf_.clear();
            resetBallTracking("odometry_discontinuity");
            std::lock_guard<std::mutex> odomLock(odomPoseBufferMutex_);
            odomPoseBuffer_.clear();
        }
    }
    data->timeLastOdom = callbackTime;
    ++data->odomUpdateCount;

    data->robotPoseToOdom.x = msg.x * odomScale;
    data->robotPoseToOdom.y = msg.y * odomScale;
    data->robotPoseToOdom.theta = msg.theta;
    storeRobotPoseToOdomSample(callbackTime, data->robotPoseToOdom);

    updateFallLocalizationHoldState(isTrueFallRecoveryState(data->recoveryState));
    if (!isFallLocalizationHoldActive()) {
        if (!usesContinuousFieldLocalization()) fieldUkf_.clear();
        projectOdometryToField();
    } else if (!client->usesBHuman()) {
        // The factory odometer may reset during recovery. Keep its existing hold.
        reanchorFrozenPoseToCurrentOdom(fallLocalizationHoldPose_);
        fallLocalizationHoldOdomToField_ = data->odomToField;
    }
    // BHuman preserves its odom frame: retain the field transform even when a
    // recovered odom sample arrives before the corresponding ready status.

    // Publish the transform from odom to base_link.
    geometry_msgs::msg::TransformStamped transform;
    transform.header.stamp = callbackTime;
    transform.header.frame_id = "odom";
    transform.child_frame_id = "base_link";

    // Set the translation.
    transform.transform.translation.x = data->robotPoseToOdom.x;
    transform.transform.translation.y = data->robotPoseToOdom.y;
    transform.transform.translation.z = 0.0;

    // Convert planar yaw to a quaternion.
    tf2::Quaternion q;
    q.setRPY(0, 0, data->robotPoseToOdom.theta);
    transform.transform.rotation.x = q.x();
    transform.transform.rotation.y = q.y();
    transform.transform.rotation.z = q.z();
    transform.transform.rotation.w = q.w();

    log->setTimeNow();
    log->log("debug/odom_callback", rerun::TextLog(format("x: %.3f, y: %.3f, theta: %.3f update_count: %llu", data->robotPoseToOdom.x, data->robotPoseToOdom.y, data->robotPoseToOdom.theta, static_cast<unsigned long long>(data->odomUpdateCount))));

    // Broadcast the TF transform.
    tf_broadcaster_->sendTransform(transform);

    // Log the odometry sample.

    log->setTimeNow();
    auto color = 0x00FF00FF;
    if (!data->tmImAlive) color = 0x006600FF;
    else if (!data->tmImLead) color = 0x00CC00FF;
    string label = format("Cost: %.1f", data->tmMyCost);
    log->logRobot("field/robot", data->robotPoseToField, color, label, true);
    drainBallObservationQueue();
}

void Brain::lowStateCallback(const booster_interface::msg::LowState &msg)
{
    std::lock_guard<std::recursive_mutex> stateLock(brainStateMutex_);

    data->headYaw = msg.motor_state_serial[0].q;
    data->headPitch = msg.motor_state_serial[1].q;
    log->setTimeNow();
    log->log("debug/head_angles", rerun::TextLog(format("pitch: %.1f, yaw: %.1f", data->headPitch, data->headYaw)));
}

void Brain::depthImageCallback(const sensor_msgs::msg::Image &msg)
{
    try {
        // Validate the depth image.
        if (msg.data.empty() || msg.height == 0 || msg.width == 0) {
            RCLCPP_WARN(get_logger(), "Received empty depth image");
            return;
        }

        depth_obstacles::Encoding encoding;
        if (msg.encoding == "16UC1" || msg.encoding == "mono16") {
            encoding = depth_obstacles::Encoding::millimeters16;
        } else if (msg.encoding == "32FC1") {
            encoding = depth_obstacles::Encoding::meters32;
        } else {
            RCLCPP_ERROR(get_logger(), "Unsupported depth image encoding: %s", msg.encoding.c_str());
            return;
        }
        const depth_obstacles::ImageView image(msg.data.data(), msg.data.size(), msg.width,
                                               msg.height, msg.step, msg.is_bigendian, encoding);
        depth_obstacles::Parameters parameters{};
        parameters.gridSize = get_parameter("obstacle_avoidance.grid_size").as_double();
        parameters.maxX = get_parameter("obstacle_avoidance.max_x").as_double();
        parameters.maxY = get_parameter("obstacle_avoidance.max_y").as_double();
        parameters.minHeight = get_parameter("obstacle_avoidance.obstacle_min_height").as_double();
        parameters.exclusionX = get_parameter("obstacle_avoidance.exclusion_x").as_double();
        parameters.exclusionY = get_parameter("obstacle_avoidance.exclusion_y").as_double();
        parameters.ballRadius = get_parameter("obstacle_avoidance.ball_exclusion_radius").as_double();
        parameters.ballHeight = get_parameter("obstacle_avoidance.ball_exclusion_height").as_double();
        const auto sampleStep = get_parameter("obstacle_avoidance.depth_sample_step").as_int();
        if (sampleStep <= 0 || sampleStep > std::numeric_limits<int>::max())
            throw std::invalid_argument("Invalid obstacle_avoidance.depth_sample_step");
        parameters.sampleStep = static_cast<int>(sampleStep);
        Eigen::Matrix4d camToRobot;
        double visionLeft, visionRight;
        {
            // Sampling is pure computation on a coherent snapshot; do not hold
            // the strategy lock during the pixel loop.
            std::lock_guard<std::recursive_mutex> stateLock(brainStateMutex_);
            parameters.fx = config->camfx; parameters.fy = config->camfy;
            parameters.cx = config->camcx; parameters.cy = config->camcy;
            parameters.ballKnown = tree->getEntry<bool>("ball_location_known") ||
                                   tree->getEntry<bool>("tm_ball_pos_reliable");
            parameters.ballX = data->ball.posToRobot.x;
            parameters.ballY = data->ball.posToRobot.y;
            camToRobot = data->camToRobot;
            visionLeft = data->headYaw + config->camAngleX / 2;
            visionRight = data->headYaw - config->camAngleX / 2;
        }
        const bool logDepthFrame = log->depthDue();
        depthObstacleGrid_.fill(image, parameters, camToRobot, logDepthFrame);
        const auto &grid = depthObstacleGrid_;
        const int grid_x_count = grid.width(), grid_y_count = grid.height();
        const double grid_size = parameters.gridSize;
        const double x_min = 0., y_min = -parameters.maxY;

        // Serialize the read/merge/write of obstacle memory against tick.
        std::unique_lock<std::recursive_mutex> stateLock(brainStateMutex_);
        auto obs_old = data->getObstacles();
        vector<GameObject> obs_new;
        obs_new.reserve(grid.cells().size() + obs_old.size());
        const auto observationTime = get_clock()->now();

        // Add an obstacle at the center of each occupied grid cell.
        for (int i = 0; i < grid_x_count; i++) {
            for (int j = 0; j < grid_y_count; j++) {
                if (grid.at(i, j) > 0) {
                    auto& obj = obs_new.emplace_back();
                    obj.label = "Obstacle";
                    obj.timePoint = observationTime;
                    obj.posToRobot.x = x_min + (i + 0.5) * grid_size;
                    obj.posToRobot.y = y_min + (j + 0.5) * grid_size;
                    obj.confidence = grid.at(i, j);
                    updateFieldPos(obj);
                }
            }
        }

        const double mergeDistance = 0.5 * grid_size;
        // Keep older obstacles outside the current field of view.
        for (auto& obs : obs_old) {
            // Expand each obstacle by the offset when estimating its angular extent.
            const double offset = 0.20;
            double obsYawLeft = atan2(obs.posToRobot.y - offset, obs.posToRobot.x + offset);
            double obsYawRight = atan2(obs.posToRobot.y + offset, obs.posToRobot.x + offset);
            if (obsYawLeft < visionLeft && obsYawRight > visionRight) continue;

            // Deduplicate nearby observations at the edge of the field of view.
            bool found = false;
            for (const auto& obs_n : obs_new) {
                const double dx = obs.posToRobot.x - obs_n.posToRobot.x;
                const double dy = obs.posToRobot.y - obs_n.posToRobot.y;
                if (fabs(dx) > mergeDistance || fabs(dy) > mergeDistance) continue;
                if (norm(dx, dy) < mergeDistance) {
                    found = true;
                    break;
                }
            }
            if (!found) obs_new.push_back(std::move(obs));
        }


        data->setObstacles(std::move(obs_new)); // The strategy tick expires stale obstacles.
        log->setTimeSeconds(timePointFromHeader(msg.header).seconds());
        logObstacles();
        stateLock.unlock();
        // The single ROS executor owns the depth grid. Building the point
        // cloud and mesh needs no access to the live strategy state.
        if (logDepthFrame) logDepth(grid, parameters);

    } catch (const std::exception& e) {
        RCLCPP_ERROR(get_logger(), "Exception in depth image callback: %s", e.what());
    }
}

double Brain::distToObstacle(double angle) {
    auto& scan = obstacleScan_;
    if (!scan.depthReady) {
        const double threshold = get_parameter("obstacle_avoidance.occupancy_threshold").as_int();
        data->getOccupiedObstaclePoints(threshold, scan.occupied);
        scan.visionEnabled = get_parameter("obstacle_avoidance.vision_enable").as_bool();
        scan.depthReady = scan.inTick;
    }
    const team_play::Point direction{cos(angle), sin(angle)};
    const double depth = visual_avoidance::depthClearance(scan.occupied, direction, config->collisionThreshold);
    if (!scan.visionEnabled) return depth;
    return std::min(depth, visual_avoidance::clearance(visualObstacleView(), direction));
}

vector<double> Brain::findSafeDirections(double startAngle, double safeDist, double step) {
    if (distToObstacle(startAngle) > safeDist)
        return {1., toPInPI(startAngle), 1., toPInPI(startAngle)};
    double safeAngleLeft = startAngle;
    double safeAngleRight = startAngle;
    double leftFound = 0;
    double rightFound = 0;
    for (double angle = startAngle + step; angle < startAngle + M_PI; angle += step) {
        if (distToObstacle(angle) > safeDist) {
            safeAngleLeft = angle;
            leftFound = 1;
            break;
        }
    }
    for (double angle = startAngle - step; angle > startAngle - M_PI; angle -= step) {
        if (distToObstacle(angle) > safeDist) {
            safeAngleRight = angle;
            rightFound = 1;
            break;
        }
    }

    return vector<double>{leftFound, toPInPI(safeAngleLeft), rightFound, toPInPI(safeAngleRight)};
}

double Brain::calcAvoidDir(double startAngle, double safeDist) {
    auto res = findSafeDirections(startAngle, safeDist);
    bool leftFound = res[0] > 0.5;
    bool rightFound = res[2] > 0.5;
    double angleLeft = res[1];
    double angleRight = res[3];
    double determinedAngle = 0;
    if (leftFound && rightFound) {
        determinedAngle = fabs(angleLeft) < fabs(angleRight) ? angleLeft : angleRight;
    } else if (leftFound) {
        determinedAngle = angleLeft;
    } else if (rightFound) {
        determinedAngle = angleRight;
    } else {
        return 0;
    }
    return toPInPI(determinedAngle);
}
