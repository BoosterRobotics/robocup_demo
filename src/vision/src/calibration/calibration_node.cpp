#include <cstdlib>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <atomic>
#include <memory>
#include <string>
#include <vector>
#include <functional>
#include <filesystem>
#include <limits>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <fstream>
#include <regex>
#include <stdexcept>
#include <thread>

#include <opencv2/opencv.hpp>

#include <rclcpp/rclcpp.hpp>
#include <yaml-cpp/yaml.h>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <image_transport/image_transport.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>

#include "booster_vision/base/intrin.h"
#include "booster_vision/base/pose.h"
#include "booster_vision/base/data_syncer.hpp"
#include "booster_vision/base/data_logger.hpp"
#include "booster_vision/base/misc_utils.hpp"
#include "booster_vision/img_bridge.h"
#include "booster_vision/calibration/calibration.h"
#include "booster_vision/calibration/board_detector.h"
#include "booster_vision/pose_estimator/pose_estimator.h"
#include "booster_vision/pose_estimator/hungarian_matching.hpp"
#include "booster_vision/model/detector.h"

namespace {

char ReadConsoleKey() {
    char key = 0;
    if (!(std::cin >> key)) {
        std::cin.clear();
        std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        return 'n';
    }
    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    return key;
}

bool WriteYamlFile(const YAML::Node &node, const std::string &path) {
    std::ofstream output(path);
    if (!output) {
        std::cerr << "failed to open YAML file for writing: " << path << std::endl;
        return false;
    }
    output << node;
    output.close();
    if (!output) {
        std::cerr << "failed to write YAML file: " << path << std::endl;
        return false;
    }
    return true;
}

bool WriteYamlFileAtomically(const YAML::Node &node, const std::string &path) {
    const std::string temporary_path = path + ".tmp";
    if (!WriteYamlFile(node, temporary_path)) {
        return false;
    }

    std::error_code error;
    std::filesystem::rename(temporary_path, path, error);
    if (error) {
        std::filesystem::remove(temporary_path);
        std::cerr << "failed to replace YAML file '" << path << "': "
                  << error.message() << std::endl;
        return false;
    }
    return true;
}

bool IsFinitePose(const booster_vision::Pose &pose) {
    const cv::Mat matrix = pose.toCVMat();
    return matrix.rows == 4 && matrix.cols == 4 && matrix.type() == CV_32F &&
        cv::checkRange(matrix);
}

std::string ReadTextFile(const std::filesystem::path &path) {
    std::ifstream input(path);
    if (!input) {
        return {};
    }
    std::ostringstream contents;
    contents << input.rdbuf();
    return contents.str();
}

bool ParseFloat3(const std::string &value, float *x, float *y, float *z) {
    std::istringstream input(value);
    return static_cast<bool>(input >> *x >> *y >> *z);
}

std::filesystem::path ResolveConfigPath(
    const std::string &configured_path, const std::string &config_path) {
    const std::filesystem::path path(configured_path);
    if (path.is_absolute() || std::filesystem::is_regular_file(path)) {
        return path;
    }
    const std::filesystem::path config_dir =
        std::filesystem::path(config_path).parent_path();
    const std::array<std::filesystem::path, 2> candidates{
        config_dir / path,
        config_dir.parent_path() / path};
    for (const auto &candidate : candidates) {
        if (std::filesystem::is_regular_file(candidate)) {
            return candidate;
        }
    }
    return path;
}

std::string ExtractXmlAttribute(const std::string &xml,
                                const std::string &attribute) {
    const std::regex attribute_regex(attribute + "\\s*=\\s*\"([^\"]*)\"");
    std::smatch match;
    if (std::regex_search(xml, match, attribute_regex) && match.size() >= 2) {
        return match[1].str();
    }
    return {};
}

bool LoadFixedJointChildToParentPose(
    const std::filesystem::path &urdf_path,
    const std::string &child_link,
    booster_vision::Pose *child2parent) {
    if (!child2parent) {
        return false;
    }
    const std::string urdf = ReadTextFile(urdf_path);
    if (urdf.empty()) {
        std::cerr << "Failed to read URDF: " << urdf_path << std::endl;
        return false;
    }
    size_t search_pos = 0;
    while (true) {
        const size_t joint_start = urdf.find("<joint", search_pos);
        if (joint_start == std::string::npos) {
            break;
        }
        const size_t joint_end = urdf.find("</joint>", joint_start);
        if (joint_end == std::string::npos) {
            break;
        }
        search_pos = joint_end + std::string("</joint>").size();
        const std::string joint_xml = urdf.substr(joint_start, search_pos - joint_start);
        if (joint_xml.find("<child") == std::string::npos ||
            joint_xml.find("link=\"" + child_link + "\"") == std::string::npos) {
            continue;
        }
        std::smatch origin_match;
        if (!std::regex_search(joint_xml, origin_match,
                               std::regex("<origin\\b[^>]*/?>"))) {
            return false;
        }
        const std::string origin = origin_match[0].str();
        float x = 0.0f, y = 0.0f, z = 0.0f;
        float roll = 0.0f, pitch = 0.0f, yaw = 0.0f;
        const std::string xyz = ExtractXmlAttribute(origin, "xyz");
        const std::string rpy = ExtractXmlAttribute(origin, "rpy");
        if ((!xyz.empty() && !ParseFloat3(xyz, &x, &y, &z)) ||
            (!rpy.empty() && !ParseFloat3(rpy, &roll, &pitch, &yaw))) {
            return false;
        }
        *child2parent = booster_vision::Pose(x, y, z, roll, pitch, yaw);
        return true;
    }
    std::cerr << "URDF child link not found: " << child_link
              << " in " << urdf_path << std::endl;
    return false;
}

} // namespace

namespace booster_vision {

// calibratiion node
class CalibrationNode : public rclcpp::Node {
public:
    CalibrationNode(const std::string &node_name);
    ~CalibrationNode() override;

    bool Init(const std::string cfg_path, bool offline_mode = false, std::string calibration_mode = "handeye");
    void ColorCallback(const sensor_msgs::msg::Image::ConstSharedPtr &msg);
    void PoseCallback(const geometry_msgs::msg::PoseStamped::ConstSharedPtr msg);
    void CameraInfoCallback(
        const sensor_msgs::msg::CameraInfo::ConstSharedPtr msg);
    void RunOfflineCalibrationProcess();
    void RunExtrinsicCalibrationProcess(const SyncedDataBlock &data_block);
    void RunExtrinsicOffsetCalibrationProcess(const SyncedDataBlock &data_block);

private:
    bool is_offline_ = false;
    bool new_log_path_ = true;
    std::atomic<bool> exit_requested_{false};

    int board_w_ = 0;
    int board_h_ = 0;
    float board_square_size_ = 0.05;
    std::string calibration_mode_ = "handeye";
    std::string camera_type_ = "";
    std::string head_pose_topic_ = "/head_pose_stamped";
    double sync_time_diff_ms_ = 80.0; // ms; source-stamp freshness threshold
    double pose_interpolation_max_gap_ms_ = 40.0;

    std::string input_cfg_path_;
    std::string log_path_;

    YAML::Node cfg_node_;

    Intrinsics intr_;
    Pose p_eye2head_;
    std::shared_ptr<rclcpp::Node> nh_;
    SyncedDataBlock data_block_;

    std::shared_ptr<image_transport::ImageTransport> it_;
    image_transport::Subscriber color_sub_;

    // Pose ingestion runs on a private executor so the GUI callback can stay
    // on the process main thread without allowing the pose queue to grow stale.
    std::shared_ptr<rclcpp::Node> pose_node_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
    std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> pose_executor_;
    std::thread pose_executor_thread_;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_sub_;
    int camera_info_received_count_ = 0;
    bool camera_info_subscription_disabled_ = false;
    // Diagnostics only: number of head pose samples accepted since startup.
    // samples == 0  => the head pose topic never delivered a usable sample
    //                  (wrong topic/QoS, publisher not running, or all samples
    //                  rejected as invalid by PoseCallback).
    // samples > 0   => samples arrive but their stamps do not line up with the
    //                  image stamps (different time base, or very stale data).
    std::atomic<uint64_t> pose_samples_received_{0};

    std::shared_ptr<DataSyncer> data_syncer_;
    std::shared_ptr<DataLogger> data_logger_;
    std::vector<SyncedDataBlock> cali_data_;

    std::shared_ptr<BoardDetector> board_detector_;

    std::shared_ptr<YoloV8Detector> detector_;
    std::shared_ptr<PoseEstimator> pose_estimator_;
    std::vector<MarkerCoordinates> gt_marker_coords_;
    std::vector<std::vector<MarkerCoordinates>> marker_coords_vec_;

    // for display
    cv::Mat board_position_mask_;

    // for offset calibration
    double exclude_distance_;
    bool zero_translation_;

    bool auto_calibrate_ = false;
    bool auto_calibrate_pose_ready_ = false;
    Pose p_headpoint2pitchlink_{0.0613f, 0.0f, 0.108f, 0.0f, 0.0f, 0.0f};
    Pose p_camera_link2pitchlink_;

    bool InitAutoCalibrationPoseAdapter(const std::string &cfg_path);
    Pose AdaptHeadPoseForAutoCalibration(const Pose &headpoint2base) const;
};

CalibrationNode::CalibrationNode(const std::string &node_name) :
    rclcpp::Node(node_name) {
    this->declare_parameter<int>("board_w", 11);
    this->declare_parameter<int>("board_h", 8);
    this->declare_parameter<float>("board_square_size", 0.05);
}

bool CalibrationNode::InitAutoCalibrationPoseAdapter(const std::string &cfg_path) {
    auto_calibrate_ = as_or<bool>(cfg_node_["calibration"]["auto_calibrate"], false);
    auto_calibrate_pose_ready_ = false;
    if (!auto_calibrate_) {
        std::cout << "auto_calibrate: false" << std::endl;
        return true;
    }

    // Offline logs already contain the pose that VisionNode used after its
    // adapter was applied. Applying the fixed link transform a second time
    // would corrupt the hand-eye result.
    if (is_offline_) {
        auto_calibrate_pose_ready_ = true;
        std::cout << "auto_calibrate: true (offline adapted pose input)"
                  << std::endl;
        return true;
    }

    const std::filesystem::path config_dir =
        std::filesystem::path(cfg_path).parent_path();
    const std::array<std::filesystem::path, 5> urdf_candidates{
        config_dir / "T2_31dof.urdf",
        config_dir.parent_path() / "config" / "T2_31dof.urdf",
        std::filesystem::path("/opt/booster/vision/config/T2_31dof.urdf"),
        std::filesystem::path("/opt/booster/robot_models/T2/T2_31dof.urdf"),
        std::filesystem::path("/home/booster/etc/robot_models/T2/T2_v1p2_31dof.urdf")};
    std::filesystem::path urdf_path;
    try {
        const auto package_urdf =
            std::filesystem::path(ament_index_cpp::get_package_share_directory("vision")) /
            "config" / "T2_31dof.urdf";
        if (std::filesystem::is_regular_file(package_urdf)) {
            urdf_path = package_urdf;
        }
    } catch (const std::exception &) {
    }
    for (const auto &candidate : urdf_candidates) {
        if (!urdf_path.empty()) {
            break;
        }
        if (std::filesystem::is_regular_file(candidate)) {
            urdf_path = candidate;
            break;
        }
    }
    if (urdf_path.empty()) {
        std::cerr << "auto_calibrate enabled, but T2_31dof.urdf was not found"
                  << std::endl;
        return false;
    }
    if (!LoadFixedJointChildToParentPose(
            urdf_path, "head_booster_stereo_rgb_link", &p_camera_link2pitchlink_)) {
        return false;
    }

    auto_calibrate_pose_ready_ = true;
    std::cout << "auto_calibrate: true, urdf: " << urdf_path << std::endl;
    return true;
}

Pose CalibrationNode::AdaptHeadPoseForAutoCalibration(
    const Pose &headpoint2base) const {
    if (!auto_calibrate_pose_ready_ || is_offline_) {
        return headpoint2base;
    }
    return headpoint2base * p_headpoint2pitchlink_.inverse() *
        p_camera_link2pitchlink_;
}

CalibrationNode::~CalibrationNode() {
    if (pose_executor_) {
        pose_executor_->cancel();
    }
    if (pose_executor_thread_.joinable()) {
        pose_executor_thread_.join();
    }
}

bool CalibrationNode::Init(const std::string cfg_path, bool is_offline, std::string calibration_mode) {
    if (!std::filesystem::exists(cfg_path)) {
        std::cerr << "Error: Configuration file '" << cfg_path << "' does not exist." << std::endl;
        return false;
    }

    input_cfg_path_ = cfg_path;
    is_offline_ = is_offline;
    cfg_node_ = YAML::LoadFile(cfg_path);
    if (cfg_node_["calibration"] && cfg_node_["calibration"]["sync_max_time_diff_ms"]) {
        sync_time_diff_ms_ = std::max(
            0.0, as_or<double>(
                cfg_node_["calibration"]["sync_max_time_diff_ms"],
                sync_time_diff_ms_));
    }

    if (!cfg_node_["camera"]) {
        std::cerr << "no camera param found here" << std::endl;
        return false;
    } else {
        camera_type_ = cfg_node_["camera"]["type"].as<std::string>();
        intr_ = Intrinsics(cfg_node_["camera"]["intrin"]);
        p_eye2head_ = as_or<Pose>(cfg_node_["camera"]["extrin"], Pose());
        const std::string extrin_direction = as_or<std::string>(
            cfg_node_["camera"]["extrin_direction"], "camera_to_head");
        if (extrin_direction == "head_to_camera") {
            p_eye2head_ = p_eye2head_.inverse();
        } else if (extrin_direction != "camera_to_head") {
            throw std::invalid_argument(
                "camera.extrin_direction must be camera_to_head or head_to_camera");
        }
    }
    if (cfg_node_["head_pose"] && cfg_node_["head_pose"]["topic"]) {
        head_pose_topic_ = cfg_node_["head_pose"]["topic"].as<std::string>();
    }
    if (cfg_node_["head_pose"] && cfg_node_["head_pose"]["max_interpolation_gap_ms"]) {
        pose_interpolation_max_gap_ms_ = std::max(
            0.0, as_or<double>(
                cfg_node_["head_pose"]["max_interpolation_gap_ms"],
                pose_interpolation_max_gap_ms_));
    }
    std::cout << "intrinsics from yaml: \n" << intr_ << std::endl;

    calibration_mode_ = calibration_mode;
    if (calibration_mode_ != "handeye") {
        pose_estimator_ = std::make_shared<PoseEstimator>(intr_);
        pose_estimator_->Init(YAML::Node());

        std::string detector_model_path;
        if (cfg_node_["detection_model"] && cfg_node_["detection_model"]["model_path"]) {
            detector_model_path = cfg_node_["detection_model"]["model_path"].as<std::string>();
            const std::filesystem::path configured_path(detector_model_path);
            if (!configured_path.is_absolute()) {
                const std::filesystem::path config_dir =
                    std::filesystem::path(cfg_path).parent_path();
                const std::array<std::filesystem::path, 3> candidates{
                    config_dir / configured_path,
                    config_dir.parent_path() / configured_path,
                    std::filesystem::current_path() / configured_path};
                for (const auto &candidate : candidates) {
                    if (std::filesystem::is_regular_file(candidate)) {
                        detector_model_path = candidate.string();
                        break;
                    }
                }
            }
        }
        detector_ = YoloV8Detector::CreateYoloV8Detector(
            cfg_node_["detection_model"], detector_model_path);
        if (!detector_) {
            std::cerr << "failed to initialize detection model for offset calibration"
                      << std::endl;
            return false;
        }

        if (!cfg_node_["calibration"]["offset"]) {
            std::cerr << "no offset calibration param found here" << std::endl;
            return false;
        } else {
            const std::string gt_marker_path =
                ResolveConfigPath(
                    cfg_node_["calibration"]["offset"]["field_marker_path"].as<std::string>(),
                    cfg_path).string();
            exclude_distance_ = cfg_node_["calibration"]["offset"]["exclude_distance"].as<double>();
            zero_translation_ = cfg_node_["calibration"]["offset"]["zero_translation"].as<bool>();

            gt_marker_coords_.clear();
            YAML::Node field_node;
            try {
                field_node = YAML::LoadFile(gt_marker_path);
            } catch (const std::exception &error) {
                std::cerr << "failed to load field marker YAML '"
                          << gt_marker_path << "': " << error.what() << std::endl;
                return false;
            }
            for (auto name : field_node) {
                auto coordinate_node = name.second;
                cv::Point3f coordinate(coordinate_node[0].as<float>(), coordinate_node[1].as<float>(), 0);
                gt_marker_coords_.emplace_back(coordinate, name.first.as<std::string>());
            }
        }
    }

    if (!InitAutoCalibrationPoseAdapter(cfg_path)) {
        std::cerr << "failed to initialize automatic calibration pose adapter"
                  << std::endl;
        return false;
    }

    std::string color_topic;
    std::string intrin_topic;
    if (camera_type_.find("zed") != std::string::npos) {
        color_topic = "/boostercamera/head/rgb";
        intrin_topic = "/boostercamera/head/rgb/camera_info";
    } else if (camera_type_ == "d-robotics") {
        color_topic = "/boostercamera/head/rgb";
        intrin_topic = "/boostercamera/head/rgb/camera_info";
    } else if (camera_type_ == "orbbec") {
        color_topic = "/boostercamera/head/rgb";
        intrin_topic = "/boostercamera/head/rgb/camera_info";
    } else {
        // realsense
        color_topic = "/boostercamera/head/rgb";
        intrin_topic = "/boostercamera/head/rgb/camera_info";
    }

    it_ = std::make_shared<image_transport::ImageTransport>(shared_from_this());
    // The node owns its default callback group for its entire lifetime.
    // A group held only in a local variable expires when Init returns and
    // would prevent the executor from receiving any color callbacks.
    color_sub_ = it_->subscribe(color_topic, 2, &CalibrationNode::ColorCallback, this);
    if (!is_offline_) {
        camera_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
            intrin_topic, 10,
            std::bind(&CalibrationNode::CameraInfoCallback, this, std::placeholders::_1));
    }

    this->get_parameter("board_w", board_w_);
    this->get_parameter("board_h", board_h_);
    this->get_parameter("board_square_size", board_square_size_);

    board_detector_ = std::make_shared<BoardDetector>(cv::Size(board_w_, board_h_), board_square_size_, intr_);

    // Use the independently received pose history without blocking the GUI.
    data_syncer_ = std::make_shared<DataSyncer>(
        false, pose_interpolation_max_gap_ms_, 0.0, 0.0);
    data_logger_ = std::make_shared<DataLogger>(".", false);

    if (!is_offline_) {
        // Keep HighGUI on the main executor, but receive poses independently.
        // Otherwise a costly chessboard callback can leave the newest pose
        // sample queued for about one second (as observed on the robot).
        pose_node_ = std::make_shared<rclcpp::Node>(
            "calibration_pose_sync",
            rclcpp::NodeOptions().use_global_arguments(false));
        const auto pose_qos = rclcpp::SensorDataQoS().keep_last(100);
        pose_sub_ = pose_node_->create_subscription<geometry_msgs::msg::PoseStamped>(
            head_pose_topic_, pose_qos,
            std::bind(&CalibrationNode::PoseCallback, this, std::placeholders::_1));
        pose_executor_ = std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
        pose_executor_->add_node(pose_node_);
        pose_executor_thread_ = std::thread([this]() {
            pose_executor_->spin();
        });
        RCLCPP_INFO(
            get_logger(),
            "Calibration head pose: topic=%s "
            "qos=best_effort/volatile depth=100 executor=dedicated",
            head_pose_topic_.c_str());
    }

    if (is_offline_) {
        std::string data_dir = cfg_path.substr(0, cfg_path.find_last_of("/"));
        data_syncer_->LoadData(data_dir);
        log_path_ = data_dir;
    }
    return true;
}

void CalibrationNode::RunExtrinsicCalibrationProcess(const SyncedDataBlock &data_block) {
    if (data_block.color_data.data.empty()) {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "Calibration received an empty color frame");
        return;
    }
    if (!board_detector_) {
        RCLCPP_ERROR_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "Calibration board detector is not initialized");
        return;
    }
    if (!is_offline_ && new_log_path_) {
        const char *home = std::getenv("HOME");
        std::string log_root = (home ? std::string(home) : std::string("/tmp")) +
            "/Workspace/calibration_log/handeye/" + getTimeString();
        log_path_ = log_root;
        data_logger_->ChangeLogPath(log_root);
        data_logger_->LogYAML(cfg_node_, "vision_local.yaml");
        new_log_path_ = false;
    }
    auto img = data_block.color_data.data;
    double timestamp = data_block.color_data.timestamp;
    const bool valid_pose = data_block.pose_valid &&
        std::isfinite(timestamp) &&
        std::isfinite(data_block.pose_data.timestamp);
    const double pose_source_diff_ms = valid_pose
        ? (std::isfinite(data_block.pose_data.nearest_source_diff)
               ? data_block.pose_data.nearest_source_diff * 1000.0
               : std::abs(data_block.pose_data.timestamp - timestamp) * 1000.0)
        : std::numeric_limits<double>::infinity();
    const bool pose_synced = valid_pose && pose_source_diff_ms <= sync_time_diff_ms_;
    if (!pose_synced) {
        // samples == 0    : the head pose topic never delivered a sample, i.e.
        //                   the publisher is not running or the topic/QoS does
        //                   not match the configured head_pose.topic.
        // samples > 0     : samples arrive but the stamps do not line up with
        //                   the image stamps (different time base, or stale).
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "Calibration image has no synchronized head pose (topic=%s): "
            "samples=%llu pose_valid=%d image_stamp=%.6f pose_stamp=%.6f "
            "diff=%.1fms limit=%.1fms",
            head_pose_topic_.c_str(),
            static_cast<unsigned long long>(pose_samples_received_.load(std::memory_order_relaxed)),
            data_block.pose_valid ? 1 : 0, timestamp,
            data_block.pose_valid ? data_block.pose_data.timestamp : 0.0,
            pose_source_diff_ms, sync_time_diff_ms_);
    }

    // extract chessboard corners
    bool found = board_detector_->DetectBoard(img);
    std::vector<cv::Point2f> corners = board_detector_->getBoardUVs();

    // Periodic visibility of the actual image/pose stamp difference so that the
    // sync limit can be tuned on site from the terminal alone (the window shows
    // the same value). dt is |nearest pose stamp - image stamp|.
    RCLCPP_INFO_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "head pose sync: dt=%.1fms limit=%.1fms samples=%llu synced=%d "
        "collected=%zu board=%d",
        pose_source_diff_ms, sync_time_diff_ms_,
        static_cast<unsigned long long>(pose_samples_received_.load(std::memory_order_relaxed)),
        pose_synced ? 1 : 0, cali_data_.size(), found ? 1 : 0);

    // draw board history position
    double alpha = 0.25;
    cv::Mat display_img = img.clone();
    if (board_position_mask_.empty() ||
        board_position_mask_.size() != img.size() ||
        board_position_mask_.type() != img.type()) {
        board_position_mask_ = cv::Mat::zeros(img.size(), img.type());
    }
    cv::addWeighted(board_position_mask_, alpha, display_img, 1 - alpha, 0, display_img);

    // draw boards on image
    cv::drawChessboardCorners(display_img, cv::Size(board_w_, board_h_), corners, found);
    std::string progress_status_text = std::to_string(cali_data_.size()) + "/8 frames collected";
    std::ostringstream sync_status;
    if (std::isfinite(pose_source_diff_ms)) {
        sync_status << "pose dt: " << std::fixed << std::setprecision(1)
                    << pose_source_diff_ms << " ms / " << sync_time_diff_ms_ << " ms";
    } else {
        sync_status << "pose dt: unavailable / " << sync_time_diff_ms_ << " ms";
    }
    if (!pose_synced) progress_status_text += " (waiting pose)";
    cv::putText(display_img, progress_status_text, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
    cv::putText(display_img, sync_status.str(), cv::Point(10, 50), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(255, 0, 0), 2);
    cv::putText(display_img, "press h for help info in terminal", cv::Point(10, 70), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(255, 0, 0), 2);

    // draw valid area
    cv::Rect valid_area(img.cols * 0.15, img.rows * 0.15, img.cols * 0.7, img.rows * 0.7);
    cv::rectangle(display_img, valid_area, cv::Scalar(0, 0, 255), 2);
    cv::imshow("chessboard", display_img);

    int wait_time = is_offline_ ? 0 : 10;
    const char key = cv::waitKey(wait_time);
    switch (key) {
    case 's': {
        std::cout << "select current snap short for calibration!" << std::endl;
        // TODO(GW): order check
        if (!pose_synced) {
            std::cout << "cannot save frame: color and pose are not synchronized" << std::endl;
        } else if (found) {
            // update board mask
            cv::Mat mask = board_detector_->getBoardMask(img);
            cv::putText(mask, std::to_string(cali_data_.size()), cv::Point(corners[0].x, corners[0].y + 10),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 2);
            cv::bitwise_or(mask, board_position_mask_, board_position_mask_);

            cali_data_.emplace_back(data_block);

            if (!is_offline_) {
                data_logger_->LogDataBlock(data_block);
            }
        } else {
            std::cout << "cannot save frame: chessboard was not detected" << std::endl;
        }
        break;
    }
    case 'c': {
        // calibrate
        if (cali_data_.size() < 8) {
            std::cout << "need at least 8 valid frames before calibration; current count: "
                      << cali_data_.size() << std::endl;
            break;
        }
        std::cout << "start calibration computation!" << std::endl;
        // prepare data for calibration
        std::vector<std::vector<cv::Point3f>> all_corners_3d_;
        std::vector<std::vector<cv::Point2f>> all_corners_2d_;
        std::vector<Pose> p_head2bases;
        std::vector<Pose> p_board2cameras;

        YAML::Node calib_data_node;
        for (size_t i = 0; i < cali_data_.size(); i++) {
            cv::Mat img = cali_data_[i].color_data.data.clone();
            if (board_detector_->DetectBoard(img)) {
                const Pose board_pose = board_detector_->getBoardPose();
                if (!board_detector_->boardPoseValid()) {
                    std::cout << "skip frame " << i
                              << ": solvePnP failed" << std::endl;
                    continue;
                }
                all_corners_3d_.push_back(board_detector_->getBoardPoints());
                all_corners_2d_.push_back(board_detector_->getBoardUVsSubpixel());
                p_head2bases.push_back(cali_data_[i].pose_data.data);
                p_board2cameras.push_back(board_pose);

                auto corner_3d = all_corners_3d_.back();
                auto corner_2d = all_corners_2d_.back();
                auto p_head2base = p_head2bases.back();
                auto p_board2camera = p_board2cameras.back();
                
                auto calib_res = YAML::Node();
                calib_res["corner_3d"] = YAML::Node();
                for (auto &corner : corner_3d) {
                    YAML::Node corner_node(YAML::NodeType::Sequence);
                    corner_node.push_back(corner.x);
                    corner_node.push_back(corner.y);
                    corner_node.push_back(corner.z);
                    calib_res["corner_3d"].push_back(corner_node);
                }
                calib_res["corner_2d"] = YAML::Node();
                for(auto &corner : corner_2d) {
                    YAML::Node corner_node(YAML::NodeType::Sequence);
                    corner_node.push_back(corner.x);
                    corner_node.push_back(corner.y);
                    calib_res["corner_2d"].push_back(corner_node);
                }
                calib_res["head2base"] = p_head2base;
                calib_res["board2camera"] = p_board2camera;
                calib_data_node[std::to_string(i)] = calib_res;
                
                std::cout << "number " << i << " th board detected!" << std::endl;
                std::cout << "board pose: \n"
                          << p_board2cameras.back() << std::endl;
                std::cout << "head pose: \n"
                          << p_head2bases.back() << std::endl;
            }
        }
        if (all_corners_2d_.size() < 8 ||
            all_corners_2d_.size() != p_head2bases.size() ||
            all_corners_2d_.size() != p_board2cameras.size()) {
            std::cout << "calibration aborted: only " << all_corners_2d_.size()
                      << " valid board poses were reconstructed; need at least 8"
                      << std::endl;
            break;
        }
        std::string date = getTimeString();
        std::string calib_data_log_yaml = log_path_ + "/calib_data_log.yaml." + date;
        if (!WriteYamlFile(calib_data_node, calib_data_log_yaml)) {
            std::cerr << "calibration data dump was not written; continuing with calibration"
                      << std::endl;
        }


        double reprojection_error = std::numeric_limits<double>::max();
        Pose p_eye2head_best;
        Pose p_board2base_best;

        EyeInHandCalibration(&reprojection_error,
                             &p_eye2head_best, &p_board2base_best,
                             p_board2cameras, p_head2bases,
                             all_corners_3d_, all_corners_2d_, intr_);

        if (!std::isfinite(reprojection_error) ||
            reprojection_error == std::numeric_limits<double>::max() ||
            !IsFinitePose(p_eye2head_best) || !IsFinitePose(p_board2base_best)) {
            std::cout << "calibration aborted: no valid hand-eye solution was produced"
                      << std::endl;
            break;
        }

        // save res
        std::cout << "old extrin: \n"
                  << cfg_node_["camera"]["extrin"].as<Pose>() << std::endl;
        std::cout << "new extrin: \n"
                  << p_eye2head_best << std::endl;
        std::cout << "new board2base: \n"
                  << p_board2base_best << std::endl;


        // Clone before editing so cfg_node_ remains the original input used
        // for the backup written below.
        YAML::Node new_cfg_node = YAML::Clone(cfg_node_);
        new_cfg_node["camera"]["extrin"] = p_eye2head_best;
        new_cfg_node["camera"]["extrin_direction"] = "camera_to_head";

        // clear compensation
        new_cfg_node["camera"]["pitch_compensation"] = 0.0;
        new_cfg_node["camera"]["yaw_compensation"] = 0.0;
        new_cfg_node["camera"]["z_compensation"] = 0.0;

        YAML::Node cali_node = new_cfg_node["calibration"];
        if (!cali_node) {
            cali_node = YAML::Node();
        }
        if (!cali_node["handeye"]) {
            cali_node["handeye"] = YAML::Node();
        }
        cali_node["handeye"]["calibration_time"] = date;
        cali_node["handeye"]["reprojection_error"] = reprojection_error;

        std::string results_name = "vision_local.yaml.calbration_res_" + date;
        std::cout << "saving calibration result to " << results_name << std::endl;

        data_logger_->LogYAML(new_cfg_node, results_name);
        data_logger_->Flush();

        if (!is_offline_) {
            // wait input to overwrite config
            std::cout << "overwrite input config with new config? y/n" << std::endl;
            // wait for input
            const char key = ReadConsoleKey();
            if (key == 'y' || key == 'Y') {
                // backup original config
                std::string backup_cfg_path = log_path_ + "/vision_local.yaml.input_backup_" + date;
                std::cout << "backuping original config to " << backup_cfg_path << std::endl;
                if (!WriteYamlFile(cfg_node_, backup_cfg_path)) {
                    std::cerr << "input config was not overwritten because its backup failed"
                              << std::endl;
                } else if (WriteYamlFileAtomically(new_cfg_node, input_cfg_path_)) {
                    std::cout << "overwriting input config with new config" << std::endl;
                } else {
                    std::cerr << "failed to overwrite input config: " << input_cfg_path_
                              << std::endl;
                }
            } else {
                std::cout << "not overwrite input config" << std::endl;
            }
            
            // New: ask to save to system directory
            std::cout << "save calibration result to /opt/booster/vision.yaml? y/n" << std::endl;
            const char key_sys = ReadConsoleKey();
            if (key_sys == 'y' || key_sys == 'Y') {
                try {
                    std::filesystem::create_directories("/opt/booster");
                } catch (const std::exception &e) {
                    std::cerr << "failed to ensure /opt/booster exists: " << e.what() << std::endl;
                }
                if (!WriteYamlFileAtomically(new_cfg_node, "/opt/booster/vision.yaml")) {
                    // Fallback: write to /tmp and print the next-step command.
                    std::ostringstream oss;
                    oss << new_cfg_node;
                    std::string tmp_path = "/tmp/vision.yaml";
                    {
                        std::ofstream tmp_out(tmp_path);
                        if (tmp_out) {
                            tmp_out << oss.str();
                            if (tmp_out) {
                                std::cout << "[fallback] Wrote temporary file: " << tmp_path << std::endl;
                            } else {
                                std::cerr << "[fallback] Failed while writing temporary file: "
                                          << tmp_path << std::endl;
                            }
                        } else {
                            std::cerr << "[fallback] Failed to write temporary file: " << tmp_path << std::endl;
                        }
                    }
                } else {
                    std::cout << "saved to /opt/booster/vision.yaml" << std::endl;
                }
            }
        }
        std::cout << "finish extrinsics calibration process" << std::endl;
        std::cout << "auto exit after calibration" << std::endl;
        exit_requested_.store(true);
        rclcpp::shutdown();
        return;
    }
    case 'r': {
        std::cout << "rest extrinsics calibration process!!!" << std::endl;
        new_log_path_ = true;
        cali_data_.clear();
        board_position_mask_ = cv::Mat();
        break;
    }
    case 'q': {
        // exit
        std::cout << "exit extrinsics calibration process" << std::endl;
        exit_requested_.store(true);
        rclcpp::shutdown();
        return;
    }
    case 'h': {
        std::cout << std::endl
                  << "operation key binding:" << std::endl
                  << "s: save data for calibration" << std::endl
                  << "c: start calibration if data number exceeds 8" << std::endl
                  << "r: restart calibration process" << std::endl
                  << "q: exit" << std::endl;
        break;
    }
    default: {
        break;
    }
    }
}

void CalibrationNode::RunExtrinsicOffsetCalibrationProcess(const SyncedDataBlock &data_block) {
    if (data_block.color_data.data.empty()) {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "Offset calibration received an empty color frame");
        return;
    }
    if (!is_offline_ && new_log_path_) {
        const char *home = std::getenv("HOME");
        std::string log_root = (home ? std::string(home) : std::string("/tmp")) +
            "/Workspace/calibration_log/offset/" + getTimeString();
        log_path_ = log_root;
        data_logger_->ChangeLogPath(log_root);
        data_logger_->LogYAML(cfg_node_, "vision_local.yaml");
        new_log_path_ = false;
    }
    auto img = data_block.color_data.data;
    double timestamp = data_block.color_data.timestamp;
    const bool valid_pose = data_block.pose_valid &&
        std::isfinite(timestamp) &&
        std::isfinite(data_block.pose_data.timestamp);
    const double pose_source_diff_ms = valid_pose
        ? (std::isfinite(data_block.pose_data.nearest_source_diff)
               ? data_block.pose_data.nearest_source_diff * 1000.0
               : std::abs(data_block.pose_data.timestamp - timestamp) * 1000.0)
        : std::numeric_limits<double>::infinity();
    const bool pose_synced = valid_pose && pose_source_diff_ms <= sync_time_diff_ms_;
    if (!pose_synced) {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "Offset calibration image has no synchronized head pose (topic=%s): "
            "samples=%llu image_stamp=%.6f pose_stamp=%.6f diff=%.1fms limit=%.1fms",
            head_pose_topic_.c_str(),
            static_cast<unsigned long long>(pose_samples_received_.load(std::memory_order_relaxed)), timestamp,
            data_block.pose_valid ? data_block.pose_data.timestamp : 0.0,
            pose_source_diff_ms, sync_time_diff_ms_);
    }

    std::vector<DetectionRes> detections;
    std::vector<MarkerCoordinates> marker_coords;
    if (pose_synced && detector_ && pose_estimator_) {
        auto p_head2base = data_block.pose_data.data;
        auto p_eye2base = p_head2base * p_eye2head_;
        detections = detector_->Inference(img);
        for (auto &detection : detections) {
            if (detection.class_id < 0 ||
                detection.class_id >= static_cast<int>(detector_->kClassLabels.size())) {
                continue;
            }
            detection.class_name = detector_->kClassLabels[detection.class_id];

            if (detection.class_name.find("Cross") != std::string::npos || detection.class_name == "PenaltyPoint") {
                Pose obj_pose = pose_estimator_->EstimateByColor(p_eye2base, detection, img);
                auto xyz = obj_pose.getTranslationVec();
                cv::Point3f position(xyz[0], xyz[1], xyz[2]);

                cv::Point2f uv(detection.bbox.x + detection.bbox.width / 2, detection.bbox.y + detection.bbox.height / 2);
                cv::Point3f ray = intr_.BackProject(uv);

                marker_coords.emplace_back(position, ray, std::vector<MarkerCoordinates>(), detection.class_name);
            }
        }
    }

    auto display_img = detections.empty() ? img.clone() : YoloV8Detector::DrawDetection(img, detections);
    std::string progress_status_text = std::to_string(cali_data_.size()) + " frames collected";
    std::ostringstream sync_status;
    if (std::isfinite(pose_source_diff_ms)) {
        sync_status << "pose dt: " << std::fixed << std::setprecision(1)
                    << pose_source_diff_ms << " ms / " << sync_time_diff_ms_ << " ms";
    } else {
        sync_status << "pose dt: unavailable / " << sync_time_diff_ms_ << " ms";
    }
    if (!pose_synced) progress_status_text += " (waiting pose)";
    cv::putText(display_img, progress_status_text, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
    cv::putText(display_img, sync_status.str(), cv::Point(10, 50), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(255, 0, 0), 2);
    cv::imshow("detection", display_img);

    int wait_time = is_offline_ ? 0 : 10;
    const char key = cv::waitKey(wait_time);
    switch (key) {
    case 's': {
        std::cout << "select current snap short for calibration!" << std::endl;
        if (!pose_synced) {
            std::cout << "cannot save frame: color and pose are not synchronized" << std::endl;
        } else if (!marker_coords.empty()) {
            cali_data_.push_back(data_block);
            // add marker_corrds to marker_coords_vector
            marker_coords_vec_.push_back(marker_coords);
            if (!is_offline_) {
                data_logger_->LogDataBlock(data_block);
            }
        } else {
            std::cout << "cannot save frame: no valid field marker was detected" << std::endl;
        }
        break;
    }
    case 'c': {
        // calibrate
        if (marker_coords_vec_.size() < 3) {
            std::cout << "need at least 3 valid offset frames before calibration; current count: "
                      << marker_coords_vec_.size() << std::endl;
            break;
        }
        std::cout << "start extrinsics offset calibration process" << std::endl;

        // prepare data for calibration
        std::vector<Pose> p_head2bases;
        std::vector<cv::Point3f> computed_rays;
        std::vector<cv::Point3f> old_points;
        std::vector<cv::Point3f> gt_3ds;

        std::vector<cv::Point3f> selected_computed_rays;
        std::vector<cv::Point3f> selected_gt_3ds;
        std::vector<Pose> selected_p_head2bases;
        std::vector<bool> selected_flags;

        for (size_t i = 0; i < marker_coords_vec_.size(); i++) {
            marker_coords = marker_coords_vec_[i];
            std::vector<std::pair<int, int>> matching;
            HungarianMatching(&matching, marker_coords, gt_marker_coords_);

            for (auto &pair : matching) {
                std::cout << marker_coords[pair.first].name << " -> " << gt_marker_coords_[pair.second].name << " "
                          << marker_coords[pair.first].position << " -> " << gt_marker_coords_[pair.second].position << std::endl;
                auto &computed_marker = marker_coords[pair.first];
                auto &gt_marker = gt_marker_coords_[pair.second];

                auto ray = computed_marker.ray;
                auto old_point = computed_marker.position;
                auto gt_3d = gt_marker.position;
                auto pose = cali_data_[i].pose_data.data;

                computed_rays.push_back(ray);
                old_points.push_back(old_point);
                gt_3ds.push_back(gt_3d);
                p_head2bases.push_back(pose);

                if (cv::norm(gt_3d - old_point) <= exclude_distance_) {
                    selected_computed_rays.push_back(ray);
                    selected_gt_3ds.push_back(gt_3d);
                    selected_p_head2bases.push_back(pose);
                    selected_flags.push_back(true);
                } else {
                    std::cerr << "distance bigger than threhsold, jumpy point pair: " << old_point << ", " << gt_3d << std::endl;
                    selected_flags.push_back(false);
                }
            }
        }

        double euclidian_error = std::numeric_limits<double>::max();
        Pose p_head2head_prime;

        std::cout << selected_gt_3ds.size() << " of " << gt_3ds.size() << " points selected for extrinsic offset calibration" << std::endl;
        if (selected_gt_3ds.size() < 3 ||
            selected_gt_3ds.size() != selected_computed_rays.size() ||
            selected_gt_3ds.size() != selected_p_head2bases.size()) {
            std::cout << "offset calibration aborted: fewer than 3 valid point pairs remain"
                      << std::endl;
            break;
        }
        EyeInHandOffsetCalibration(&euclidian_error,
                                   &p_head2head_prime,
                                   p_eye2head_,
                                   selected_p_head2bases,
                                   selected_computed_rays,
                                   selected_gt_3ds,
                                   zero_translation_);

        if (!std::isfinite(euclidian_error) ||
            euclidian_error == std::numeric_limits<double>::max() ||
            !IsFinitePose(p_head2head_prime)) {
            std::cout << "offset calibration aborted: optimizer returned an invalid error"
                      << std::endl;
            break;
        }

        std::cout << "p_head2head_prime: \n"
                  << p_head2head_prime << std::endl;

        double euclidian_error_all_before = Compute3dError(computed_rays, gt_3ds, p_head2bases, p_eye2head_, Pose());
        double euclidian_error_all_after = Compute3dError(computed_rays, gt_3ds, p_head2bases, p_eye2head_, p_head2head_prime);
        if (!std::isfinite(euclidian_error_all_after)) {
            std::cout << "offset calibration aborted: final 3D error is invalid"
                      << std::endl;
            break;
        }
        std::cout << "all points error before optimization: " << euclidian_error_all_before << std::endl
                  << "all points error after optimization: " << euclidian_error_all_after << std::endl;

        // save res
        Pose p_eye2head_best = p_head2head_prime * p_eye2head_;
        std::cout << "old extrin: \n"
                  << p_eye2head_ << std::endl
                  << "new extrin: \n"
                  << p_eye2head_best << std::endl;

        std::string date = getTimeString();
        // Keep the loaded configuration unchanged until the user explicitly
        // chooses where to save the calibrated result.
        YAML::Node new_cfg_node = YAML::Clone(cfg_node_);
        new_cfg_node["camera"]["extrin"] = p_eye2head_best;
        new_cfg_node["camera"]["extrin_direction"] = "camera_to_head";
        // clear compensation
        new_cfg_node["camera"]["pitch_compensation"] = 0.0;
        new_cfg_node["camera"]["yaw_compensation"] = 0.0;
        new_cfg_node["camera"]["z_compensation"] = 0.0;

        YAML::Node cali_node = new_cfg_node["calibration"];
        if (!cali_node) {
            cali_node = YAML::Node();
        }
        if (!cali_node["offset"]) {
            cali_node["offset"] = YAML::Node();
        }
        cali_node["offset"]["calibration_time"] = date;
        cali_node["offset"]["3d_error"] = euclidian_error_all_after;

        std::string results_name = "vision_local.yaml.offset_calbration_res_" + date;
        std::cout << "saving calibration result to " << results_name << std::endl;

        data_logger_->LogYAML(new_cfg_node, results_name);
        data_logger_->Flush();

        // New: ask to save to system directory (offset mode)
        if (!is_offline_) {
            std::cout << "save calibration result to /opt/booster/vision.yaml? y/n" << std::endl;
            const char key_sys = ReadConsoleKey();
            if (key_sys == 'y' || key_sys == 'Y') {
                try {
                    std::filesystem::create_directories("/opt/booster");
                } catch (const std::exception &e) {
                    std::cerr << "failed to ensure /opt/booster exists: " << e.what() << std::endl;
                }
                if (!WriteYamlFileAtomically(new_cfg_node, "/opt/booster/vision.yaml")) {
                    // Fallback: write to /tmp and print the next-step command.
                    std::ostringstream oss;
                    oss << new_cfg_node;
                    std::string tmp_path = "/tmp/vision.yaml";
                    {
                        std::ofstream tmp_out(tmp_path);
                        if (tmp_out) {
                            tmp_out << oss.str();
                            if (tmp_out) {
                                std::cout << "[fallback] Wrote temporary file: " << tmp_path << std::endl;
                            } else {
                                std::cerr << "[fallback] Failed while writing temporary file: "
                                          << tmp_path << std::endl;
                            }
                        } else {
                            std::cerr << "[fallback] Failed to write temporary file: " << tmp_path << std::endl;
                        }
                    }
                } else {
                    std::cout << "saved to /opt/booster/vision.yaml" << std::endl;
                }
            }
        }
        // // save points
        // std::vector<cv::Point3f> computed_points;
        // for (size_t i = 0; i < computed_rays.size(); i++) {
        //     auto computed_point = booster_vision::CalculatePositionByIntersection(p_head2bases[i] * p_head2head_prime * p_eye2head_, computed_rays[i]);
        //     computed_points.push_back(computed_point);
        // }

        // YAML::Node optimization_res;
        // for (size_t i = 0; i < computed_points.size(); i++) {
        //     auto gt_3d = gt_3ds[i];
        //     auto old_3d = old_points[i];
        //     auto new_3d = computed_points[i];
        //     bool selected = selected_flags[i];

        //     YAML::Node point_res;
        //     point_res["gt_3d"] = std::vector<float>{gt_3d.x, gt_3d.y, gt_3d.z};
        //     point_res["old_3d"] = std::vector<float>{old_3d.x, old_3d.y, old_3d.z};
        //     point_res["opt_3d"] = std::vector<float>{new_3d.x, new_3d.y, new_3d.z};
        //     point_res["selected"] = selected;
        //     optimization_res["point_" + std::to_string(i)] = point_res;
        // }
        // std::string optimization_res_path = "optimization_res_" + booster_vision::getTimeString() + ".yaml";
        // data_logger_->LogYAML(optimization_res, optimization_res_path);

        std::cout << "finish extrinsics offset calibration process" << std::endl;
        std::cout << "auto exit after calibration" << std::endl;
        exit_requested_.store(true);
        rclcpp::shutdown();
        return;
    }
    case 'r': {
        std::cout << "rest extrinsics offset calibration process" << std::endl;
        new_log_path_ = true;
        cali_data_.clear();
        marker_coords_vec_.clear();
        break;
    }
    case 'q': {
        // exit
        std::cout << "exit extrinsics offset calibration process" << std::endl;
        exit_requested_.store(true);
        rclcpp::shutdown();
        return;
    }
    case 'h': {
        std::cout << std::endl
                  << "operation key binding:" << std::endl
                  << "s: save data for calibration" << std::endl
                  << "c: start calibration if data number exceeds 8" << std::endl
                  << "r: restart calibration process" << std::endl
                  << "q: exit" << std::endl;
        break;
    }
    default: {
        break;
    }
    }
}

void CalibrationNode::RunOfflineCalibrationProcess() {
    while (rclcpp::ok() && !exit_requested_.load()) {
        if (calibration_mode_ == "handeye") {
            RunExtrinsicCalibrationProcess(data_syncer_->getSyncedDataBlock());
        } else {
            RunExtrinsicOffsetCalibrationProcess(data_syncer_->getSyncedDataBlock());
        }
    }
}

void CalibrationNode::ColorCallback(const sensor_msgs::msg::Image::ConstSharedPtr &msg) {
    // std::cout << "new color received" << std::endl;
    if (!msg) {
        std::cerr << "empty image message." << std::endl;
        return;
    }

    cv::Mat img;
    try {
        img = toCVMat(*msg);
    } catch (std::exception &e) {
        std::cerr << "cv_bridge exception: " << e.what() << std::endl;
        return;
    }

    if (img.empty()) {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "Received an empty color image");
        return;
    }

    double timestamp = msg->header.stamp.sec + static_cast<double>(msg->header.stamp.nanosec) * 1e-9;
    if (!std::isfinite(timestamp) || timestamp <= 0.0) {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "Color image has invalid timestamp %d.%09u; pose synchronization disabled",
            msg->header.stamp.sec, msg->header.stamp.nanosec);
    }
    auto data_block = data_syncer_->getSyncedDataBlock(ColorDataBlock(img, timestamp));
    try {
        if (calibration_mode_ == "handeye") {
            RunExtrinsicCalibrationProcess(data_block);
        } else {
            RunExtrinsicOffsetCalibrationProcess(data_block);
        }
    } catch (const cv::Exception &e) {
        RCLCPP_ERROR_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "OpenCV error in calibration callback: %s", e.what());
    } catch (const std::exception &e) {
        RCLCPP_ERROR_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "Calibration callback failed: %s", e.what());
    }
}

void CalibrationNode::PoseCallback(
    const geometry_msgs::msg::PoseStamped::ConstSharedPtr msg) {
    if (!msg) {
        return;
    }

    const int64_t stamp_ns =
        static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
        static_cast<int64_t>(msg->header.stamp.nanosec);
    const auto &position = msg->pose.position;
    const auto &orientation = msg->pose.orientation;
    const double quaternion_norm_sq =
        orientation.x * orientation.x + orientation.y * orientation.y +
        orientation.z * orientation.z + orientation.w * orientation.w;
    if (stamp_ns <= 0 || !std::isfinite(quaternion_norm_sq) ||
        quaternion_norm_sq < 1e-12 || !std::isfinite(position.x) ||
        !std::isfinite(position.y) || !std::isfinite(position.z) ||
        !std::isfinite(orientation.x) || !std::isfinite(orientation.y) ||
        !std::isfinite(orientation.z) || !std::isfinite(orientation.w)) {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "Ignoring invalid head pose sample");
        return;
    }

    const double inv_norm = 1.0 / std::sqrt(quaternion_norm_sq);
    const Pose pose(
        static_cast<float>(position.x),
        static_cast<float>(position.y),
        static_cast<float>(position.z),
        static_cast<float>(orientation.x * inv_norm),
        static_cast<float>(orientation.y * inv_norm),
        static_cast<float>(orientation.z * inv_norm),
        static_cast<float>(orientation.w * inv_norm));
    const double timestamp = static_cast<double>(stamp_ns) * 1e-9;
    const double receive_age_ms =
        (get_clock()->now().seconds() - timestamp) * 1000.0;
    if (std::isfinite(receive_age_ms) && std::abs(receive_age_ms) > 500.0) {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "Head pose source stamp is %.1f ms from callback time; "
            "check publisher timestamping if this remains after executor=dedicated",
            receive_age_ms);
    }
    data_syncer_->AddPose(PoseDataBlock(
        AdaptHeadPoseForAutoCalibration(pose), timestamp));
    pose_samples_received_.fetch_add(1, std::memory_order_relaxed);
}

void CalibrationNode::CameraInfoCallback(
    const sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) {
    if (!msg || camera_info_subscription_disabled_) {
        std::cerr << "empty camera info message." << std::endl;
        return;
    }

    float fx = msg->k[0];
    float fy = msg->k[4];
    float cx = msg->k[2];
    float cy = msg->k[5];

    if (!std::isfinite(fx) || !std::isfinite(fy) ||
        !std::isfinite(cx) || !std::isfinite(cy) || fx <= 0.0f || fy <= 0.0f) {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "Ignoring invalid camera intrinsics");
        return;
    }

    std::vector<float> distortion_coeffs(msg->d.begin(), msg->d.end());

    std::cout << "update camera intrinsics" << std::endl;
    auto distotion_model = camera_type_ == "realsense" ? Intrinsics::DistortionModel::kInverseBrownConrady : Intrinsics::DistortionModel::kBrownConrady;
    bool has_distortion = false;
    for (auto coeff : distortion_coeffs) {
        if (!std::isfinite(coeff)) {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 5000,
                "Ignoring camera intrinsics with non-finite distortion");
            return;
        }
        has_distortion = has_distortion || std::abs(coeff) > std::numeric_limits<float>::epsilon();
    }
    if (!has_distortion) {
        intr_ = Intrinsics(fx, fy, cx, cy);
    } else {
        intr_ = Intrinsics(fx, fy, cx, cy, distortion_coeffs, distotion_model);
    }
    cfg_node_["camera"]["intrin"] = intr_;

    // Apply even a single valid CameraInfo message. The board pose and the
    // reprojection optimizer must use the same intrinsics throughout a run.
    pose_estimator_ = std::make_shared<PoseEstimator>(intr_);
    board_detector_ = std::make_shared<BoardDetector>(cv::Size(board_w_, board_h_), board_square_size_, intr_);

    // if recevied count execeeds 10, disable this callback
    camera_info_received_count_++;
    if (camera_info_received_count_ > 10) {
        camera_info_subscription_disabled_ = true;
        camera_info_sub_.reset();
        std::cout << "disable camera info callback" << std::endl;
        std::cout << "updated camera intrinsics: \n" << intr_ << std::endl;
    }
}

cv::Point3f CalculatePositionByIntersection(const Pose &p_eye2base, const cv::Point2f target_uv, const Intrinsics &intr) {
    cv::Point3f normalized_point3d = intr.BackProject(target_uv);

    cv::Mat mat_obj_ray = (cv::Mat_<float>(3, 1) << normalized_point3d.x, normalized_point3d.y, normalized_point3d.z);
    cv::Mat mat_rot = p_eye2base.getRotationMatrix();
    cv::Mat mat_trans = p_eye2base.toCVMat().col(3).rowRange(0, 3);

    cv::Mat mat_rot_obj_ray = mat_rot * mat_obj_ray;

    float scale = -mat_trans.at<float>(2, 0) / mat_rot_obj_ray.at<float>(2, 0);

    cv::Mat mat_position = mat_trans + scale * mat_rot_obj_ray;
    return cv::Point3f(mat_position.at<float>(0, 0), mat_position.at<float>(1, 0), mat_position.at<float>(2, 0));
}
} // namespace booster_vision

const std::string kArguments = "{help h usage ? |         | print this message}"
                               "{@mode          | handeye | calibration mode: handeye or offset}"
                               "{@config_file   | <none>  | config file path}"
                               "{offline of     |         | offline mode}"
                               "{field_yaml     |         | field yaml file}"
                               "{matching_yaml     |         | point matching yaml file}"
                               "{exclude_distance ed | 2     | exclude distance}"
                               "{without_translation wot| true | without translation}"
                               "{point_yaml     |         | point yaml file}";

int main(int argc, char **argv) {
    cv::CommandLineParser parser(argc, argv, kArguments);
    if (parser.has("help")) {
        parser.printMessage();
        return 0;
    }
    std::string config_path = parser.get<std::string>("@config_file");
    std::string mode = parser.get<std::string>("@mode");
    bool offline_mode = parser.has("offline");
    float exclude_distance = parser.get<float>("exclude_distance");
    std::cout << "exclude distance: " << exclude_distance << std::endl;
    bool without_translation = parser.get<bool>("without_translation");

    if (!parser.check()) {
        parser.printErrors();
        return -1;
    }

    if (mode != "handeye" && mode != "offset") {
        std::cerr << "invalid calibration mode: " << mode << std::endl;
        return -1;
    }

    rclcpp::init(argc, argv);

    std::string node_name = "calibration_node";
    auto node = std::make_shared<booster_vision::CalibrationNode>(node_name);

    std::cout << "offline mode: " << offline_mode << std::endl;

    bool initialized = false;
    try {
        initialized = node->Init(config_path, offline_mode, mode);
    } catch (const std::exception &e) {
        std::cerr << "calibration node initialization failed: " << e.what() << std::endl;
    }
    if (!initialized) {
        std::cerr << "calibration node initialization failed" << std::endl;
        rclcpp::shutdown();
        return -2;
    }
    std::cout << "calibration node initialized" << std::endl;

    if (offline_mode) {
        node->RunOfflineCalibrationProcess();
        if (!rclcpp::ok()) {
            return 0;
        }
    }

    // Calibration callbacks contain the OpenCV HighGUI calls. Keep the
    // executor on the process main thread so imshow/waitKey are never invoked
    // from a worker thread. This is local to calibration_node and does not
    // change the normal vision executor.
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();

    rclcpp::shutdown();
    return 0;
}
