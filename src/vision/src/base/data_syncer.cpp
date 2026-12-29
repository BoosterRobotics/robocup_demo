#include "booster_vision/base/data_syncer.hpp"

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
    // Keep the filename spelling. Converting a timestamp back to text can
    // round it or add trailing zeros and select the wrong frame.
    std::vector<std::pair<double, std::string>> frames;
    const std::regex color_name(R"(color_([0-9]+\.[0-9]+)\.jpg)");
    for (const auto &entry : std::filesystem::directory_iterator(data_dir)) {
        const std::string file = entry.path().filename().string();
        std::smatch match;
        if (!entry.is_regular_file() || !std::regex_match(file, match, color_name))
            continue;
        const std::string stamp = match[1].str();
        const auto pose = entry.path().parent_path() / ("pose_" + stamp + ".yaml");
        if (!std::filesystem::is_regular_file(pose)) {
            std::cerr << "Skipping " << file << " because its pose file is missing." << std::endl;
            continue;
        }
        frames.emplace_back(std::stod(stamp), stamp);
    }
    if (frames.empty())
        throw std::runtime_error("No matching color and pose files in " + data_dir);
    std::sort(frames.begin(), frames.end());
    data_dir_ = data_dir;
    recorded_frames_ = std::move(frames);
    data_index_ = 0;
    std::cout << "Loaded " << recorded_frames_.size() << " frames." << std::endl;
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
    if (recorded_frames_.empty())
        throw std::logic_error("Load a recording before requesting an offline frame.");
    const auto &[timestamp, stamp] = recorded_frames_[data_index_];
    const std::string color_file = data_dir_ + "/color_" + stamp + ".jpg";
    const std::string pose_file = data_dir_ + "/pose_" + stamp + ".yaml";
    SyncedDataBlock synced_data;
    synced_data.color_data = ColorDataBlock(cv::imread(color_file), timestamp);
    if (synced_data.color_data.data.empty())
        throw std::runtime_error("Cannot read color image " + color_file);

    if (enable_depth_) {
        const std::string depth_file = data_dir_ + "/depth_" + stamp + ".png";
        synced_data.depth_data = DepthDataBlock(cv::imread(depth_file, cv::IMREAD_ANYDEPTH), timestamp);
        if (synced_data.depth_data.data.empty())
            throw std::runtime_error("Cannot read depth image " + depth_file);
    }

    const YAML::Node pose = YAML::LoadFile(pose_file);
    synced_data.pose_data = PoseDataBlock(pose.IsMap() && pose["pose"] ? pose["pose"].as<Pose>() : pose.as<Pose>(),
                                          timestamp);
    data_index_ = (data_index_ + 1) % recorded_frames_.size();
    return synced_data;
}

SyncedDataBlock DataSyncer::getSyncedDataBlock(const ColorDataBlock &color_data) {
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
    {
        std::lock_guard<std::mutex> lock(pose_buffer_mutex_);
        double smallest_diff = DBL_MAX;
        for (auto it = pose_buffer_.rbegin(); it != pose_buffer_.rend(); ++it) {
            const double diff = std::abs(it->timestamp - color_timestamp);
            if (diff < smallest_diff) {
                smallest_diff = diff;
                synced_data.pose_data = *it;
            } else {
                break;
            }
        }
    }
    return synced_data;
}

} // namespace booster_vision
