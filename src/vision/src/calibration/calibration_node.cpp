#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <memory>
#include <string>
#include <vector>
#include <functional>
#include <filesystem>
#include <iostream>

#include <opencv2/opencv.hpp>

#include <rclcpp/rclcpp.hpp>
#include <yaml-cpp/yaml.h>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <image_transport/image_transport.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <booster_msgs/msg/rpc_resp_msg.hpp>
#include "booster_vision/base/stamped_pose.hpp"

#include <eigen3/Eigen/Dense>

#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include "calibration_files.hpp"
#include "booster_vision/base/intrin.h"
#include "booster_vision/base/pose.h"
#include "booster_vision/base/data_syncer.hpp"
#include "booster_vision/base/data_logger.hpp"
#include "booster_vision/base/misc_utils.hpp"
#include "booster_vision/img_bridge.h"
#include "booster_vision/calibration/optimizor.hpp"
#include "booster_vision/calibration/calibration.h"
#include "booster_vision/calibration/board_detector.h"
#include "booster_vision/pose_estimator/pose_estimator.h"
#include "booster_vision/pose_estimator/hungarian_matching.hpp"
#include "booster_vision/model/detector.h"

namespace booster_vision {

namespace {

constexpr std::size_t kMinimumFrames = 8;

bool Confirm(const std::string &question) {
    std::cout << question << " [y/N] " << std::flush;
    std::string answer;
    return std::getline(std::cin, answer) && (answer == "y" || answer == "Y");
}

} // namespace

class CalibrationNode : public rclcpp::Node {
public:
    CalibrationNode(const std::string &node_name);
    ~CalibrationNode() = default;
    int exit_code() const { return exit_code_; }

    void Init(const std::string cfg_path, bool offline_mode = false, std::string calibration_mode = "handeye");
    void ColorCallback(const sensor_msgs::msg::Image::ConstSharedPtr &msg);
    void PoseCallback(const geometry_msgs::msg::PoseStamped::SharedPtr msg);
    void MotionPoseCallback(const booster_msgs::msg::RpcRespMsg::SharedPtr msg);
    void CameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
    void RunOfflineCalibrationProcess();
    void RunExtrinsicCalibrationProcess(const SyncedDataBlock &data_block);
    void RunExtrinsicOffsetCalibrationProcess(const SyncedDataBlock &data_block);

private:
    void FinishCalibration(bool success);
    int exit_code_ = EXIT_SUCCESS;
    bool SaveCalibration(const YAML::Node &config, const std::string &results_name, const std::string &date);

    bool is_offline_ = false;
    bool new_log_path_ = true;

    int board_w_ = 0;
    int board_h_ = 0;
    float board_square_size_ = 0.05;
    std::string calibration_mode_ = "handeye";
    std::string camera_type_ = "";
    std::string pose_source_ = "head_pose_stamped", pose_runtime_;
    rclcpp::Subscription<booster_msgs::msg::RpcRespMsg>::SharedPtr motion_pose_sub_;
    int sync_time_diff_ms_ = 1500; // ms

    std::string input_cfg_path_;
    std::string log_path_;
    std::filesystem::path log_root_;

    YAML::Node cfg_node_;

    Intrinsics intr_;
    Pose p_eye2head_;
    rclcpp::CallbackGroup::SharedPtr pose_callback_group_;

    std::shared_ptr<image_transport::ImageTransport> it_;
    image_transport::Subscriber color_sub_;

    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_sub_;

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
};

CalibrationNode::CalibrationNode(const std::string &node_name) :
    rclcpp::Node(node_name) {
    this->declare_parameter<int>("board_w", 11);
    this->declare_parameter<int>("board_h", 8);
    this->declare_parameter<float>("board_square_size", 0.05);
}

void CalibrationNode::Init(const std::string cfg_path, bool is_offline, std::string calibration_mode) {
    if (!std::filesystem::is_regular_file(cfg_path))
        throw std::invalid_argument("Expected a configuration file at " + cfg_path);

    input_cfg_path_ = cfg_path;
    cfg_node_ = YAML::LoadFile(cfg_path);
    if (cfg_node_["calibration"] && cfg_node_["calibration"]["sync_max_time_diff_ms"]) {
        sync_time_diff_ms_ = cfg_node_["calibration"]["sync_max_time_diff_ms"].as<int>();
    }

    if (!cfg_node_["camera"]) {
        throw std::invalid_argument("Missing camera configuration.");
    } else {
        camera_type_ = cfg_node_["camera"]["type"].as<std::string>();
        pose_source_ = cfg_node_["camera"]["pose_source"].as<std::string>("head_pose_stamped");
        if (pose_source_ != "bhuman" && pose_source_ != "head_pose_stamped")
            throw std::invalid_argument("invalid camera.pose_source");
        intr_ = Intrinsics(cfg_node_["camera"]["intrin"]);
        p_eye2head_ = as_or<Pose>(cfg_node_["camera"]["extrin"], Pose());
    }
    std::cout << "intrinsics from yaml: \n" << intr_ << std::endl;

    calibration_mode_ = calibration_mode;
    if (calibration_mode_ != "handeye") {
        pose_estimator_ = std::make_shared<PoseEstimator>(intr_);
        pose_estimator_->Init(YAML::Node());

        detector_ = YoloV8Detector::CreateYoloV8Detector(cfg_node_["detection_model"], "");
        if (!detector_)
            throw std::runtime_error("Failed to initialize the offset detection model.");

        if (!cfg_node_["calibration"]["offset"]) {
            throw std::invalid_argument("Missing offset calibration configuration.");
        } else {
            std::string gt_marker_path = cfg_node_["calibration"]["offset"]["field_marker_path"].as<std::string>();
            exclude_distance_ = cfg_node_["calibration"]["offset"]["exclude_distance"].as<double>();
            zero_translation_ = cfg_node_["calibration"]["offset"]["zero_translation"].as<bool>();

            gt_marker_coords_.clear();
            YAML::Node field_node = YAML::LoadFile(gt_marker_path);
            if (!field_node.IsMap() || field_node.size() == 0)
                throw std::invalid_argument("Expected a non-empty field marker map in " + gt_marker_path);
            for (auto name : field_node) {
                auto coordinate_node = name.second;
                cv::Point3f coordinate(coordinate_node[0].as<float>(), coordinate_node[1].as<float>(), 0);
                gt_marker_coords_.emplace_back(coordinate, name.first.as<std::string>());
            }
        }
    }

    is_offline_ = is_offline;
    if (!is_offline_) {
        const char *home = std::getenv("HOME");
        if (!home || !*home)
            throw std::invalid_argument("Set HOME to a writable directory for the calibration logs.");

        log_root_ = std::filesystem::path(home) / "Workspace/calibration_log" / calibration_mode_;

        // Serialize images with camera-info updates because they share the
        // intrinsics and detector. Keep the pose subscription active while
        // the operator interacts with the display.
        it_ = std::make_shared<image_transport::ImageTransport>(shared_from_this());
        color_sub_ = it_->subscribe("/boostercamera/head/rgb", 2, &CalibrationNode::ColorCallback, this);
        pose_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions pose_options;
        pose_options.callback_group = pose_callback_group_;
        if (pose_source_ == "bhuman")
            motion_pose_sub_ = create_subscription<booster_msgs::msg::RpcRespMsg>(
                "/bhuman_motion/odometry", rclcpp::SensorDataQoS().keep_last(100),
                std::bind(&CalibrationNode::MotionPoseCallback, this, std::placeholders::_1), pose_options);
        else
            pose_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
                "/head_pose_stamped", rclcpp::SensorDataQoS().keep_last(100),
                std::bind(&CalibrationNode::PoseCallback, this, std::placeholders::_1), pose_options);
        camera_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
            cfg_node_["camera"]["camera_info_topic"].as<std::string>("/boostercamera/head/rgb/camera_info"),
            rclcpp::SensorDataQoS(),
            std::bind(&CalibrationNode::CameraInfoCallback, this, std::placeholders::_1));
    }

    this->get_parameter("board_w", board_w_);
    this->get_parameter("board_h", board_h_);
    this->get_parameter("board_square_size", board_square_size_);

    board_detector_ = std::make_shared<BoardDetector>(cv::Size(board_w_, board_h_), board_square_size_, intr_);

    data_syncer_ = std::make_shared<DataSyncer>(false);
    if (is_offline_) {
        std::string data_dir = std::filesystem::absolute(cfg_path).parent_path().string();
        data_syncer_->LoadData(data_dir);
        log_path_ = data_dir;
    } else {
        data_logger_ = std::make_shared<DataLogger>(".", false);
    }
}

void CalibrationNode::FinishCalibration(bool success) {
    // Drain queued recordings before the launcher reads the result.
    data_logger_.reset();
    exit_code_ = success ? EXIT_SUCCESS : EXIT_FAILURE;
    rclcpp::shutdown();
}

bool CalibrationNode::SaveCalibration(const YAML::Node &config, const std::string &results_name, const std::string &date) {
    // Write synchronously before exiting. The background image logger may
    // still have queued frames when the user finishes calibration.
    const auto result_path = std::filesystem::path(log_path_) / results_name;
    if (!calibration::SaveYaml(result_path, config))
        return false;
    if (is_offline_)
        return true;

    if (calibration_mode_ == "handeye" && Confirm("Overwrite the input configuration?")) {
        const auto backup_path = std::filesystem::path(log_path_) / ("vision_local.yaml.input_backup_" + date);
        std::error_code error;
        if (std::filesystem::copy_file(input_cfg_path_, backup_path, error)) {
            std::cout << "Backed up the original configuration to " << backup_path << std::endl;
            if (!calibration::SaveYaml(input_cfg_path_, config))
                return false;
        } else {
            std::cerr << "Cannot create backup " << backup_path << ". Keeping the input configuration unchanged. "
                      << error.message() << std::endl;
            return false;
        }
    }

    const std::filesystem::path system_path = "/opt/booster/vision.yaml";
    if (Confirm("Save the calibration to " + system_path.string() + "?") &&
        !calibration::SaveYaml(system_path, config, std::getenv("ROBOCUP_CALIBRATION_FALLBACK"))) {
        std::cerr << "The calibration is still available in " << result_path << std::endl;
        return false;
    }
    return true;
}

void CalibrationNode::RunExtrinsicCalibrationProcess(const SyncedDataBlock &data_block) {
    if (!is_offline_ && new_log_path_) {
        log_path_ = (log_root_ / getTimeString()).string();
        data_logger_->ChangeLogPath(log_path_);
        data_logger_->LogYAML(cfg_node_, "vision_local.yaml");
        new_log_path_ = false;
    }
    auto img = data_block.color_data.data;
    double timestamp = data_block.color_data.timestamp;
    double color_pose_timediff = std::abs(data_block.pose_data.timestamp - timestamp) * 1000;
    if (color_pose_timediff > sync_time_diff_ms_) {
        std::cerr << "color and pose data not synced, time diff(ms): "
                  << color_pose_timediff << " > " << sync_time_diff_ms_ << std::endl;
        return;
    }

    // extract chessboard corners
    bool found = board_detector_->DetectBoard(img);
    std::vector<cv::Point2f> corners = board_detector_->getBoardUVs();

    // draw board history position
    double alpha = 0.25;
    cv::Mat display_img = img.clone();
    if (board_position_mask_.empty()) {
        board_position_mask_ = cv::Mat::zeros(img.size(), img.type());
    }
    cv::addWeighted(board_position_mask_, alpha, display_img, 1 - alpha, 0, display_img);

    // draw boards on image
    cv::drawChessboardCorners(display_img, cv::Size(board_w_, board_h_), corners, found);
    std::string progress_status_text = std::to_string(cali_data_.size()) + "/8 frames collected";
    cv::putText(display_img, progress_status_text, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
    cv::putText(display_img, "press h for help info in terminal", cv::Point(10, 50), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 0, 0), 2);

    // draw valid area
    cv::Rect valid_area(img.cols * 0.15, img.rows * 0.15, img.cols * 0.7, img.rows * 0.7);
    cv::rectangle(display_img, valid_area, cv::Scalar(0, 0, 255), 2);
    cv::imshow("chessboard", display_img);

    int wait_time = is_offline_ ? 0 : 10;
    const char key = cv::waitKey(wait_time);
    switch (key) {
    case 's': {
        std::cout << "Selecting the current frame for calibration." << std::endl;
        if (found) {
            // update board mask
            cv::Mat mask = board_detector_->getBoardMask(img);
            cv::putText(mask, std::to_string(cali_data_.size()), cv::Point(corners[0].x, corners[0].y + 10),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 2);
            cv::bitwise_or(mask, board_position_mask_, board_position_mask_);

            cali_data_.emplace_back(data_block);

            if (!is_offline_) {
                data_logger_->LogDataBlock(data_block);
            }
        }
        break;
    }
    case 'c': {
        if (cali_data_.size() < kMinimumFrames) {
            std::cerr << "Collect at least " << kMinimumFrames << " frames before calibrating." << std::endl;
            break;
        }
        std::cout << "Computing hand-eye calibration." << std::endl;
        // prepare data for calibration
        std::vector<std::vector<cv::Point3f>> all_corners_3d_;
        std::vector<std::vector<cv::Point2f>> all_corners_2d_;
        std::vector<Pose> p_head2bases;
        std::vector<Pose> p_board2cameras;

        YAML::Node calib_data_node;
        for (std::size_t i = 0; i < cali_data_.size(); i++) {
            cv::Mat img = cali_data_[i].color_data.data.clone();
            if (board_detector_->DetectBoard(img)) {
                all_corners_3d_.push_back(board_detector_->getBoardPoints());
                all_corners_2d_.push_back(board_detector_->getBoardUVsSubpixel());
                p_head2bases.push_back(cali_data_[i].pose_data.data);
                p_board2cameras.push_back(board_detector_->getBoardPose());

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
                for (auto &corner : corner_2d) {
                    YAML::Node corner_node(YAML::NodeType::Sequence);
                    corner_node.push_back(corner.x);
                    corner_node.push_back(corner.y);
                    calib_res["corner_2d"].push_back(corner_node);
                }
                calib_res["head2base"] = p_head2base;
                calib_res["board2camera"] = p_board2camera;
                calib_data_node[std::to_string(i)] = calib_res;

                std::cout << "Detected the calibration board in frame " << i << "." << std::endl;
                std::cout << "board pose: \n"
                          << p_board2cameras.back() << std::endl;
                std::cout << "head pose: \n"
                          << p_head2bases.back() << std::endl;
            }
        }
        if (p_board2cameras.size() < kMinimumFrames) {
            std::cerr << "Too few frames contain a detectable board. Collect more samples." << std::endl;
            break;
        }
        std::string date = getTimeString();
        std::string calib_data_log_yaml = log_path_ + "/calib_data_log.yaml." + date;
        if (!calibration::SaveYaml(calib_data_log_yaml, calib_data_node)) {
            FinishCalibration(false);
            return;
        }

        double reprojection_error = std::numeric_limits<double>::max();
        Pose p_eye2head_best;
        Pose p_board2base_best;

        EyeInHandCalibration(&reprojection_error,
                             &p_eye2head_best, &p_board2base_best,
                             p_board2cameras, p_head2bases,
                             all_corners_3d_, all_corners_2d_, intr_);

        if (!std::isfinite(reprojection_error) || reprojection_error == std::numeric_limits<double>::max() ||
            !cv::checkRange(p_eye2head_best.toCVMat())) {
            std::cerr << "No valid hand-eye solution. Check the board and collect more samples." << std::endl;
            break;
        }

        std::cout << "old extrin: \n"
                  << cfg_node_["camera"]["extrin"].as<Pose>() << std::endl;
        std::cout << "new extrin: \n"
                  << p_eye2head_best << std::endl;
        std::cout << "new board2base: \n"
                  << p_board2base_best << std::endl;

        YAML::Node new_cfg_node = YAML::Clone(cfg_node_);
        new_cfg_node["camera"]["extrin"] = p_eye2head_best;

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
        const bool saved = SaveCalibration(new_cfg_node, results_name, date);
        if (saved)
            std::cout << "Calibration complete." << std::endl;
        FinishCalibration(saved);
        return;
    }
    case 'r': {
        std::cout << "Restarting extrinsic calibration." << std::endl;
        new_log_path_ = true;
        cali_data_.clear();
        board_position_mask_ = cv::Mat();
        break;
    }
    case 'q': {
        std::cout << "Exiting calibration." << std::endl;
        FinishCalibration(true);
        return;
    }
    case 'h': {
        std::cout << std::endl
                  << "Keyboard controls:" << std::endl
                  << "s: save data for calibration" << std::endl
                  << "c: start calibration after collecting at least 8 frames" << std::endl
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
    if (!is_offline_ && new_log_path_) {
        log_path_ = (log_root_ / getTimeString()).string();
        data_logger_->ChangeLogPath(log_path_);
        data_logger_->LogYAML(cfg_node_, "vision_local.yaml");
        new_log_path_ = false;
    }
    auto img = data_block.color_data.data;
    auto p_head2base = data_block.pose_data.data;
    auto p_eye2base = p_head2base * p_eye2head_;
    double timestamp = data_block.color_data.timestamp;
    double color_pose_timediff = std::abs(data_block.pose_data.timestamp - timestamp) * 1000;
    if (color_pose_timediff > sync_time_diff_ms_) {
        std::cerr << "color and pose data not synced, time diff(ms): "
                  << color_pose_timediff << " > " << sync_time_diff_ms_ << std::endl;
        return;
    }

    auto detections = detector_->Inference(img);
    std::vector<MarkerCoordinates> marker_coords;
    for (auto &detection : detections) {
        if (detection.class_id < 0 || static_cast<std::size_t>(detection.class_id) >= detector_->kClassLabels.size())
            throw std::runtime_error("Detection class ID is outside the configured label range.");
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

    auto display_img = YoloV8Detector::DrawDetection(img, detections);
    std::string progress_status_text = std::to_string(cali_data_.size()) + " frames collected";
    cv::putText(display_img, progress_status_text, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
    cv::imshow("detection", display_img);

    int wait_time = is_offline_ ? 0 : 10;
    const char key = cv::waitKey(wait_time);
    switch (key) {
    case 's': {
        std::cout << "Selecting the current frame for calibration." << std::endl;
        if (!marker_coords.empty()) {
            cali_data_.push_back(data_block);
            marker_coords_vec_.push_back(marker_coords);
            if (!is_offline_) {
                data_logger_->LogDataBlock(data_block);
            }
        }
        break;
    }
    case 'c': {
        if (cali_data_.size() < kMinimumFrames) {
            std::cerr << "Collect at least " << kMinimumFrames << " frames before calibrating." << std::endl;
            break;
        }
        std::cout << "Computing extrinsic offset calibration." << std::endl;

        // prepare data for calibration
        std::vector<Pose> p_head2bases;
        std::vector<cv::Point3f> computed_rays;
        std::vector<cv::Point3f> gt_3ds;

        std::vector<cv::Point3f> selected_computed_rays;
        std::vector<cv::Point3f> selected_gt_3ds;
        std::vector<Pose> selected_p_head2bases;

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
                gt_3ds.push_back(gt_3d);
                p_head2bases.push_back(pose);

                if (cv::norm(gt_3d - old_point) <= exclude_distance_) {
                    selected_computed_rays.push_back(ray);
                    selected_gt_3ds.push_back(gt_3d);
                    selected_p_head2bases.push_back(pose);
                } else {
                    std::cerr << "Distance exceeds the threshold. Skipping point pair: " << old_point << ", " << gt_3d << std::endl;
                }
            }
        }

        double euclidian_error = std::numeric_limits<double>::max();
        Pose p_head2head_prime;

        std::cout << selected_gt_3ds.size() << " of " << gt_3ds.size() << " points selected for extrinsic offset calibration" << std::endl;
        if (selected_gt_3ds.empty()) {
            std::cerr << "No matching field markers. Check the field coordinates and collect more samples." << std::endl;
            break;
        }
        EyeInHandOffsetCalibration(&euclidian_error,
                                   &p_head2head_prime,
                                   p_eye2head_,
                                   selected_p_head2bases,
                                   selected_computed_rays,
                                   selected_gt_3ds,
                                   zero_translation_);

        std::cout << "p_head2head_prime: \n"
                  << p_head2head_prime << std::endl;

        double euclidian_error_all_before = Compute3dError(computed_rays, gt_3ds, p_head2bases, p_eye2head_, Pose());
        double euclidian_error_all_after = Compute3dError(computed_rays, gt_3ds, p_head2bases, p_eye2head_, p_head2head_prime);
        std::cout << "all points error before optimization: " << euclidian_error_all_before << std::endl
                  << "all points error after optimization: " << euclidian_error_all_after << std::endl;

        if (!std::isfinite(euclidian_error) || !std::isfinite(euclidian_error_all_after) ||
            !cv::checkRange(p_head2head_prime.toCVMat())) {
            std::cerr << "No valid offset solution. Check the field markers and collect more samples." << std::endl;
            break;
        }

        Pose p_eye2head_best = p_head2head_prime * p_eye2head_;
        std::cout << "old extrin: \n"
                  << p_eye2head_ << std::endl
                  << "new extrin: \n"
                  << p_eye2head_best << std::endl;

        std::string date = getTimeString();
        YAML::Node new_cfg_node = YAML::Clone(cfg_node_);
        new_cfg_node["camera"]["extrin"] = p_eye2head_best;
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
        const bool saved = SaveCalibration(new_cfg_node, results_name, date);
        if (saved)
            std::cout << "Calibration complete." << std::endl;
        FinishCalibration(saved);
        return;
    }
    case 'r': {
        std::cout << "Restarting the extrinsic offset calibration." << std::endl;
        new_log_path_ = true;
        cali_data_.clear();
        marker_coords_vec_.clear();
        break;
    }
    case 'q': {
        std::cout << "Exiting calibration." << std::endl;
        FinishCalibration(true);
        return;
    }
    case 'h': {
        std::cout << std::endl
                  << "Keyboard controls:" << std::endl
                  << "s: save data for calibration" << std::endl
                  << "c: start calibration after collecting at least 8 frames" << std::endl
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
    while (rclcpp::ok()) {
        if (calibration_mode_ == "handeye") {
            RunExtrinsicCalibrationProcess(data_syncer_->getSyncedDataBlock());
        } else {
            RunExtrinsicOffsetCalibrationProcess(data_syncer_->getSyncedDataBlock());
        }
    }
}

void CalibrationNode::ColorCallback(const sensor_msgs::msg::Image::ConstSharedPtr &msg) {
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

    double timestamp = msg->header.stamp.sec + static_cast<double>(msg->header.stamp.nanosec) * 1e-9;
    auto data_block = data_syncer_->getSyncedDataBlock(ColorDataBlock(img, timestamp));
    if (timestamp <= 0 || data_block.pose_data.timestamp <= 0) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Waiting for a timestamped image and head pose.");
        return;
    }
    try {
        if (calibration_mode_ == "handeye") {
            RunExtrinsicCalibrationProcess(data_block);
        } else {
            RunExtrinsicOffsetCalibrationProcess(data_block);
        }
    } catch (const std::exception &error) {
        std::cerr << "Calibration failed. " << error.what() << std::endl;
        FinishCalibration(false);
    }
}

void CalibrationNode::PoseCallback(const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
    PoseDataBlock sample;
    if (!msg || !DecodeStampedHeadPose(*msg, sample)) return;
    data_syncer_->AddPose(sample);
}

void CalibrationNode::MotionPoseCallback(const booster_msgs::msg::RpcRespMsg::SharedPtr msg) {
    try {
        PoseDataBlock sample;
        std::string runtime;
        if (!msg || !DecodeMotionHeadPose(msg->body, sample, runtime)) return;
        const double age = get_clock()->now().seconds()-sample.timestamp;
        if (age < -.05 || age > 1.) return;
        if (runtime != pose_runtime_) {
            data_syncer_->ResetPose();
            pose_runtime_ = runtime;
        }
        data_syncer_->AddPose(sample);
    } catch (const std::exception &e) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Invalid motion pose: %s", e.what());
    }
}

void CalibrationNode::CameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    if (!msg) {
        std::cerr << "empty camera info message." << std::endl;
        return;
    }

    // Keep all selected frames and the recorded snapshot on one camera model.
    if (!cali_data_.empty()) {
        camera_info_sub_.reset();
        return;
    }
    float fx = msg->k[0];
    float fy = msg->k[4];
    float cx = msg->k[2];
    float cy = msg->k[5];

    std::vector<float> distortion_coeffs(msg->d.begin(), msg->d.end());

    const bool distorted = std::any_of(distortion_coeffs.begin(), distortion_coeffs.end(), [](float value) {
        return std::abs(value) > std::numeric_limits<float>::epsilon();
    });
    if (!std::isfinite(fx) || !std::isfinite(fy) || fx <= 0 || fy <= 0 || !std::isfinite(cx) || !std::isfinite(cy) ||
        std::any_of(distortion_coeffs.begin(), distortion_coeffs.end(), [](float value) { return !std::isfinite(value); }) ||
        (distorted && distortion_coeffs.size() < 5)) {
        RCLCPP_WARN(get_logger(), "Ignoring invalid camera intrinsics.");
        return;
    }
    const auto model = camera_type_ == "realsense" ? Intrinsics::kInverseBrownConrady : Intrinsics::kBrownConrady;
    intr_ = distorted ? Intrinsics(fx, fy, cx, cy, distortion_coeffs, model) : Intrinsics(fx, fy, cx, cy);
    cfg_node_["camera"]["intrin"] = intr_;
    if (!new_log_path_)
        data_logger_->LogYAML(cfg_node_, "vision_local.yaml");
    if (pose_estimator_)
        pose_estimator_->SetIntrinsics(intr_);
    board_detector_ = std::make_shared<BoardDetector>(cv::Size(board_w_, board_h_), board_square_size_, intr_);
    camera_info_sub_.reset();
    std::cout << "Updated camera intrinsics from CameraInfo.\n" << intr_ << std::endl;
}

} // namespace booster_vision

const std::string kArguments = "{help h usage ? |         | print this message}"
                               "{@mode          | handeye | calibration mode: handeye or offset}"
                               "{@config_file   | <none>  | config file path}"
                               "{offline of     |         | replay frames alongside the configuration}";

int main(int argc, char **argv) {
    cv::CommandLineParser parser(argc, argv, kArguments);
    if (parser.has("help")) {
        parser.printMessage();
        return 0;
    }
    std::string config_path = parser.get<std::string>("@config_file");
    std::string mode = parser.get<std::string>("@mode");
    bool offline_mode = parser.has("offline");

    if (!parser.check()) {
        parser.printErrors();
        return -1;
    }

    if (mode != "handeye" && mode != "offset") {
        std::cerr << "invalid calibration mode: " << mode << std::endl;
        return -1;
    }

    rclcpp::init(argc, argv);

    int exit_code = EXIT_SUCCESS;
    try {
        auto node = std::make_shared<booster_vision::CalibrationNode>("calibration_node");
        node->Init(config_path, offline_mode, mode);
        std::cout << "Calibration node initialized in " << (offline_mode ? "offline" : "live") << " mode." << std::endl;
        if (offline_mode) {
            node->RunOfflineCalibrationProcess();
        } else {
            rclcpp::executors::MultiThreadedExecutor executor;
            executor.add_node(node);
            executor.spin();
        }
        exit_code = node->exit_code();
    } catch (const std::exception &error) {
        std::cerr << "Calibration failed. " << error.what() << std::endl;
        rclcpp::shutdown();
        return EXIT_FAILURE;
    }
    if (rclcpp::ok())
        rclcpp::shutdown();
    return exit_code;
}
