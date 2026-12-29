#pragma once

#include <cmath>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include "booster_vision/base/data_syncer.hpp"

namespace booster_vision {
inline bool ValidFieldProjectionTime(double imageStamp, double poseStamp) {
    return std::isfinite(imageStamp) && std::isfinite(poseStamp) &&
        imageStamp > 0. && poseStamp > 0. && std::abs(imageStamp-poseStamp) <= .040;
}

// The publisher's pose retains its K1 head-to-base convention. frame_id is
// metadata, not a reason to invert the transform or substitute a T2 extrinsic.
inline bool DecodeStampedHeadPose(const geometry_msgs::msg::PoseStamped &msg,
                                  PoseDataBlock &out) {
    if (msg.header.stamp.sec < 0 || msg.header.stamp.nanosec >= 1000000000u) return false;
    const int64_t ns = int64_t(msg.header.stamp.sec) * 1000000000LL + msg.header.stamp.nanosec;
    const auto &p = msg.pose.position;
    const auto &q = msg.pose.orientation;
    const double norm = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
    if (ns <= 0 || !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
        !std::isfinite(norm) || norm < 1e-12) return false;
    const double scale = 1. / std::sqrt(norm);
    out = PoseDataBlock(Pose(p.x, p.y, p.z, q.x*scale, q.y*scale, q.z*scale, q.w*scale), ns*1e-9);
    return true;
}

inline bool DecodeMotionHeadPose(const std::string &body, PoseDataBlock &out, std::string &runtime,
                                 int64_t *source_ns = nullptr) {
    // JSON is valid YAML; reuse the existing yaml-cpp dependency in vision and
    // calibration rather than adding a second configuration/parser dependency.
    const auto node = YAML::Load(body);
    if (node["protocol"].as<int>(0) != 1 || node["kinematics_version"].as<int>(0) != 1 ||
        !node["head_pose_valid"].as<bool>(false)) return false;
    runtime = node["runtime_id"].as<std::string>();
    const int64_t ns = node["stamp_ns"].as<int64_t>();
    const auto pose = node["head_to_ground"];
    if (runtime.empty() || ns <= 0 || ns/1000000000LL > INT32_MAX || !pose.IsSequence() || pose.size() != 7)
        return false;
    geometry_msgs::msg::PoseStamped message;
    message.header.stamp.sec = ns/1000000000LL;
    message.header.stamp.nanosec = ns%1000000000LL;
    message.pose.position.x = pose[0].as<double>();
    message.pose.position.y = pose[1].as<double>();
    message.pose.position.z = pose[2].as<double>();
    message.pose.orientation.x = pose[3].as<double>();
    message.pose.orientation.y = pose[4].as<double>();
    message.pose.orientation.z = pose[5].as<double>();
    message.pose.orientation.w = pose[6].as<double>();
    const bool valid = DecodeStampedHeadPose(message, out);
    if (valid && source_ns) *source_ns = ns;
    return valid;
}
} // namespace booster_vision
