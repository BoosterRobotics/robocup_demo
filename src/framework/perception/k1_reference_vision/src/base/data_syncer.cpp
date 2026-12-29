#include "booster_vision/base/data_syncer.hpp"

#include <tf2/LinearMath/Quaternion.h>
#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <regex>
#include <cfloat>
#include <cmath>

namespace booster_vision {

void DataSyncer::LoadData(const std::string &data_dir) {
    if (!std::filesystem::is_directory(data_dir)) {
        throw std::runtime_error("data directory does not exist: " + data_dir);
    }
    data_dir_ = data_dir;
    // list all files in the directory
    std::vector<std::string> files;
    for (const auto &entry : std::filesystem::directory_iterator(data_dir)) {
        files.push_back(entry.path().filename());
    }
    // regex for matching file names color_xx.xx.jpg, parse xx.xx as timestamp
    std::regex color_file_regex("color_([0-9]+\\.[0-9]+)\\.jpg");
    std::smatch m;
    for (const std::string &file : files) {
        if (std::regex_match(file, m, color_file_regex)) {
            double timestamp = std::stod(m[1].str());
            // std::cout << std::fixed << timestamp << std::endl;
            std::cout << "found timestamp : " << std::fixed << timestamp << std::endl;
            time_stamp_list_.push_back(timestamp);
        }
    }
    std::sort(time_stamp_list_.begin(), time_stamp_list_.end());
    data_index_ = 0;
    std::cout << "loaded " << time_stamp_list_.size() << " data" << std::endl;
}

void DataSyncer::AddDepth(const DepthDataBlock &depth_data) {
    if (!enable_depth_) return;
    std::lock_guard<std::mutex> lock(depth_buffer_mutex_);
    depth_buffer_.push_back(depth_data);
}

void DataSyncer::AddPose(const PoseDataBlock &pose_data) {
    std::lock_guard<std::mutex> lock(pose_buffer_mutex_);
    if (!std::isfinite(pose_data.timestamp) || pose_data.timestamp <= 0. ||
        (!pose_buffer_.empty() && pose_data.timestamp <= pose_buffer_.back().timestamp)) return;
    pose_buffer_.push_back(pose_data);
}

void DataSyncer::ResetPose() {
    std::lock_guard<std::mutex> lock(pose_buffer_mutex_);
    pose_buffer_.clear();
}

SyncedDataBlock DataSyncer::getSyncedDataBlock() {
    std::string color_file_path = data_dir_ + "/color_" + std::to_string(time_stamp_list_[data_index_]) + ".jpg";
    std::string depth_file_path = data_dir_ + "/depth_" + std::to_string(time_stamp_list_[data_index_]) + ".png";
    std::string pose_file_path = data_dir_ + "/pose_" + std::to_string(time_stamp_list_[data_index_]) + ".yaml";
    double timestamp = time_stamp_list_[data_index_];
    SyncedDataBlock synced_data;

    if (std::filesystem::exists(color_file_path)) {
        ColorDataBlock color_data;
        color_data.data = cv::imread(color_file_path);
        color_data.timestamp = timestamp;
        synced_data.color_data = color_data;
    } else {
        std::cout << "color file not found: " << color_file_path << std::endl;
    }

    if (enable_depth_) {
        if (std::filesystem::exists(depth_file_path)) {
            DepthDataBlock depth_data;
            depth_data.data = cv::imread(depth_file_path, cv::IMREAD_ANYDEPTH);
            depth_data.timestamp = timestamp;
            synced_data.depth_data = depth_data;
        } else {
            std::cout << "depth file not found: " << depth_file_path << std::endl;
        }
    }

    if (std::filesystem::exists(pose_file_path)) {
        PoseDataBlock pose_data;
        YAML::Node pose_node = YAML::LoadFile(pose_file_path);
        if (pose_node["pose"]) {
            pose_data.data = pose_node["pose"].as<Pose>();
        } else {
            pose_data.data = pose_node.as<Pose>();
        }
        pose_data.timestamp = timestamp;
        synced_data.pose_data = pose_data;
    } else {
        std::cout << "pose file not found: " << pose_file_path << std::endl;
    }

    data_index_ = (data_index_ + 1) % time_stamp_list_.size();
    if (data_index_ == 0) {
        std::cout << "looped all data, reset index to 0" << std::endl;
    }
    return synced_data;
}

SyncedDataBlock DataSyncer::getSyncedDataBlock(const ColorDataBlock &color_data, double max_pose_span) {
    SyncedDataBlock synced_data;
    synced_data.color_data = color_data;

    const double color_timestamp = color_data.timestamp;
    // Search under the buffer lock and retain only the chosen sample. Mats are
    // reference-counted: evicting a buffered frame cannot invalidate this result.
    // Keep the original newest-first selection and tie-breaking semantics.
    if (enable_depth_) {
        std::lock_guard<std::mutex> lock(depth_buffer_mutex_);
        double smallest_diff = DBL_MAX;
        for (auto it = depth_buffer_.rbegin(); it != depth_buffer_.rend(); ++it) {
            const double diff = std::abs(it->timestamp - color_timestamp);
            if (diff < smallest_diff) {
                smallest_diff = diff;
                synced_data.depth_data = *it;
            } else {
                break;
            }
        }
    }
    PoseDataBlock before, after;
    {
        std::lock_guard<std::mutex> lock(pose_buffer_mutex_);
        const auto it = std::lower_bound(pose_buffer_.begin(), pose_buffer_.end(), color_timestamp,
            [](const PoseDataBlock &sample, double stamp) { return sample.timestamp < stamp; });
        if (it != pose_buffer_.end()) after = *it;
        if (it != pose_buffer_.begin()) before = *std::prev(it);
    }
    // Never extrapolate through a dropout or across a motion runtime reset.
    // Fallback keeps the real sample timestamp for the existing age checks.
    const double span = after.timestamp - before.timestamp;
    if (before.timestamp > 0. && after.timestamp > color_timestamp && span <= max_pose_span) {
        const double alpha = (color_timestamp - before.timestamp) / span;
        auto rotation = [](const Pose &p) {
            const auto q = p.getQuaternionVec();
            return tf2::Quaternion(q[0], q[1], q[2], q[3]).normalized();
        };
        const auto q = rotation(before.data).slerp(rotation(after.data), alpha);
        const auto a = before.data.getTranslationVec(), b = after.data.getTranslationVec();
        auto at = [&](int i) { return a[i] + alpha * (b[i] - a[i]); };
        synced_data.pose_data = {Pose(at(0), at(1), at(2), q.x(), q.y(), q.z(), q.w()), color_timestamp};
        synced_data.pose_span = span;
    } else {
        synced_data.pose_data = after.timestamp > 0. && (before.timestamp == 0. ||
            after.timestamp - color_timestamp <= color_timestamp - before.timestamp) ? after : before;
    }
    return synced_data;
}

} // namespace booster_vision
