#include "brain.h"

namespace {
using namespace field_localization;
Pose asPose(const Pose2D& p) { return {p.x, p.y, p.theta}; }
int landmarkKind(const std::string& label) {
    if (label == "LCross") return 0;
    if (label == "TCross") return 1;
    if (label == "XCross") return 2;
    return label == "PenaltyPoint" ? 3 : -1;
}
}

void Brain::initializeFieldUkf() {
    for (const auto& line : config->mapLines) {
        const auto& p = line.posToField;
        fieldUkfLines_.push_back({{p.x0, p.y0}, {p.x1, p.y1}});
    }
    for (const auto& mark : config->mapMarkings)
        fieldUkfLandmarks_.push_back({{mark.x, mark.y}, landmarkKind(mark.type)});
}

bool Brain::confirmEntryPose(const Pose2D& pose) {
    if (tree->getEntry<int>("control_state") != 2) return true;
    const auto& capture = data->timeLastDet;
    Pose2D odom;
    const double age = msecsSince(capture);
    if (age < 0. || age > 220. || !lookupRobotPoseToOdomAt(capture,odom,nullptr,85.,true)) return false;
    const bool confirmed = entryPoseConfirmation_.observe(capture.seconds(),asPose(pose),asPose(odom));
    if (!confirmed) RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
        "entry_pose awaiting_confirmation stamp=%.6f field=(%.2f,%.2f,%.2f)",
        capture.seconds(), pose.x, pose.y, pose.theta);
    return confirmed;
}

bool Brain::poorFieldLocalization() {
    return fieldUkfEntered_ && fieldUkf_.poorQuality(get_clock()->now().seconds());
}

bool Brain::usesContinuousFieldLocalization() {
    if (!get_parameter("localization.continuous_ukf").as_bool() ||
        !tree->getEntry<bool>("odom_calibrated") ||
        tree->getEntry<bool>("gc_is_under_penalty")) {
        fieldUkfEntered_ = false;
        return false;
    }
    const auto state = tree->getEntry<std::string>("gc_game_state");
    const auto& field = config->fieldDimensions;
    const auto& pose = data->robotPoseToField;
    // After legal entry, READY/SET/PLAY use the same hypothesis. An explicit
    // lost-calibration or penalty re-entry still permits the old field seed.
    if (state != "READY" && state != "SET" && state != "PLAY") {
        fieldUkfEntered_ = false;
        return false;
    }
    fieldUkfEntered_ |= std::abs(pose.y) <= field.width*.5 && std::abs(pose.x) <= field.length*.5;
    return fieldUkfEntered_;
}

void Brain::updateFieldUkf(const rclcpp::Time& stamp, const std::vector<field_localization::Segment>& lines,
                           const std::vector<GameObject>& landmarks, bool lineFrame) {
    if (!usesContinuousFieldLocalization()) { fieldUkf_.clear(); return; }
    auto& lastFrame = lineFrame ? lastUkfLineNs_ : lastUkfMarkNs_;
    const auto ns = stamp.nanoseconds();
    const double age = msecsSince(stamp);
    if (ns <= lastFrame || !canUseLocalizationFrame(ns) || isFallLocalizationHoldActive()) return;
    if (age < 0. || age > 220.) {
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
            "field_ukf reason=capture_age stamp=%.6f age_ms=%.1f",stamp.seconds(),age);
        return;
    }
    Pose2D capture;
    if (!lookupRobotPoseToOdomAt(stamp, capture, nullptr, 85., true)) {
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
            "field_ukf reason=no_capture_odometry stamp=%.6f",stamp.seconds());
        return;
    }
    lastFrame = ns;
    const auto odom = asPose(capture);
    if (!fieldUkf_.initialized()) {
        fieldUkf_.seed(field_localization::compose(asPose(data->odomToField), odom), odom);
        fieldUkfStamp_ = ns;
    }
    // The two camera topics may arrive in opposite order. Express observations
    // in the last prediction frame via odometry rather than rewinding the UKF.
    Pose2D filterOdom = capture;
    if (ns < fieldUkfStamp_) {
        if (fieldUkfStamp_ - ns > 70'000'000 || !lookupRobotPoseToOdomAt(
                rclcpp::Time(fieldUkfStamp_, RCL_ROS_TIME), filterOdom, nullptr, 85., true)) return;
    } else {
        if (!fieldUkf_.predict(odom)) return;
        fieldUkfStamp_ = ns;
    }
    const auto delta = field_localization::relative(asPose(filterOdom), odom);
    const auto point = [&](const field_localization::Point& value) {
        const auto p = field_localization::compose(delta, {value.x(), value.y(), 0.});
        return field_localization::Point(p.x(), p.y());
    };
    std::vector<field_localization::Segment> frameLines;
    std::vector<field_localization::Landmark> frameLandmarks;
    for (const auto& line : lines) {
        if (frameLines.size() >= 18) break;
        if ((line.a-line.b).squaredNorm() >= .35*.35)
            frameLines.push_back({point(line.a), point(line.b)});
    }
    for (const auto& mark : landmarks) {
        if (frameLandmarks.size() >= 20) break;
        const int kind = landmarkKind(mark.label);
        if (kind < 0 || !std::isfinite(mark.confidence) || mark.confidence < 55.) continue;
        frameLandmarks.push_back({point({mark.posToRobot.x, mark.posToRobot.y}), kind, mark.confidence});
    }
    const auto& field = config->fieldDimensions;
    const bool standing = client->motionConnected() && client->motionStatus().rfind("stand:",0) == 0 &&
                          ballStandingSince_ > 0. && stamp.seconds() >= ballStandingSince_;
    const bool ownHalfRequired = tree->getEntry<std::string>("gc_game_state") == "SET" &&
        data->realGameSubState == "NONE" && tree->getEntry<int>("gc_set_play") == 0 &&
        (!tree->getEntry<bool>("gc_is_kickoff_side") ||
         (data->kickoffTaker > 0 && data->kickoffTaker != config->playerId));
    const field_localization::FrameContext frame{stamp.seconds(),field.circleRadius,standing,ownHalfRequired};
    const int accepted = fieldUkf_.observe(frameLines, frameLandmarks, fieldUkfLines_, fieldUkfLandmarks_,
                                           field.length*.5, field.width*.5, frame);
    const auto before = data->odomToField;
    if (accepted) {
        const auto p = fieldUkf_.poseAt(asPose(data->robotPoseToOdom));
        if (!p.allFinite()) return;
        reanchorFrozenPoseToCurrentOdom({p.x(), p.y(), p.z()});
        data->lastSuccessfulLocalizeTime = get_clock()->now();
        if (fieldUkf_.recovered()) RCLCPP_INFO(get_logger(),
            "field_ukf recovery=circle_diameter stamp=%.6f pose=(%.2f,%.2f,%.2f)",
            frame.stamp,p.x(),p.y(),p.z());
    }
    const auto& after = data->odomToField;
    const auto& pose = data->robotPoseToField;
    const char* reason = fieldUkf_.conflictingCrosses() ? "circle_diameter" :
        accepted ? "registered" : (frameLines.empty() && frameLandmarks.empty()) ? "no_features" : "no_match";
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
        "field_ukf accepted=%d source=%s pose=(%.2f, %.2f, %.2f) stamp=%.6f reason=%s standing=%d "
        "registration=%.2f poor=%d delta_odom_to_field=(%.3f,%.3f,%.3f)", accepted,lineFrame ? "lines" : "landmarks",
        pose.x,pose.y,pose.theta,frame.stamp,reason,standing,fieldUkf_.registrationRate(),poorFieldLocalization(),
        after.x-before.x,after.y-before.y,std::remainder(after.theta-before.theta,2.*M_PI));
}
