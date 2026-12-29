#include "booster_vision/vision_node.h"

#include <cstdlib>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <fstream>
#include <stdexcept>

#include <yaml-cpp/yaml.h>
#include "ament_index_cpp/get_package_share_directory.hpp"

#include "vision_interface/msg/detected_object.hpp"
#include "vision_interface/msg/detections.hpp"
#include "vision_interface/msg/cal_param.hpp"

#include "booster_vision/base/data_syncer.hpp"
#include "booster_vision/base/stamped_pose.hpp"
#include "booster_vision/base/data_logger.hpp"
#include "booster_vision/base/misc_utils.hpp"
#include "booster_vision/model//detector.h"
#include "booster_vision/pose_estimator/pose_estimator.h"
#include "booster_vision/img_bridge.h"

namespace booster_vision {

namespace {

bool IntrinsicsEquivalent(const Intrinsics &lhs, const Intrinsics &rhs) {
    constexpr float kTolerance = 1e-5f;
    const auto nearly_equal = [kTolerance](float a, float b) {
        return std::abs(a - b) <= kTolerance * std::max(1.0f, std::max(std::abs(a), std::abs(b)));
    };
    if (!nearly_equal(lhs.fx, rhs.fx) || !nearly_equal(lhs.fy, rhs.fy) ||
        !nearly_equal(lhs.cx, rhs.cx) || !nearly_equal(lhs.cy, rhs.cy) ||
        lhs.model != rhs.model || lhs.distortion_coeffs.size() != rhs.distortion_coeffs.size()) {
        return false;
    }
    for (size_t i = 0; i < lhs.distortion_coeffs.size(); ++i) {
        if (!nearly_equal(lhs.distortion_coeffs[i], rhs.distortion_coeffs[i])) {
            return false;
        }
    }
    return true;
}

std::string NormalizeCameraInfoModel(std::string model) {
    std::transform(model.begin(), model.end(), model.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    model.erase(std::remove_if(model.begin(), model.end(), [](unsigned char c) {
        return std::isspace(c) != 0;
    }), model.end());
    return model;
}

void DrawPositionLabels(cv::Mat &image,
                        const std::vector<DetectionRes> &detections,
                        const std::vector<cv::Point2f> &positions) {
    const size_t count = std::min(detections.size(), positions.size());
    constexpr double kFontScale = 0.5;
    constexpr int kTextThickness = 1;
    constexpr int kPadding = 3;

    for (size_t i = 0; i < count; ++i) {
        const auto &position = positions[i];
        if (!std::isfinite(position.x) || !std::isfinite(position.y)) {
            continue;
        }

        std::ostringstream stream;
        stream << std::fixed << std::setprecision(2)
               << "d=" << std::hypot(position.x, position.y)
               << "m x=" << position.x << " y=" << position.y;
        const std::string label = stream.str();

        int baseline = 0;
        const cv::Size text_size = cv::getTextSize(
            label, cv::FONT_HERSHEY_SIMPLEX, kFontScale, kTextThickness, &baseline);
        const auto &bbox = detections[i].bbox;
        const int max_text_x = std::max(0, image.cols - text_size.width - 2 * kPadding);
        const int text_x = std::clamp(bbox.x, 0, max_text_x) + kPadding;

        int text_y = bbox.y + bbox.height + text_size.height + 2 * kPadding;
        if (text_y + baseline + kPadding >= image.rows) {
            text_y = bbox.y - 2 * kPadding;
        }
        text_y = std::clamp(
            text_y, text_size.height + kPadding,
            std::max(text_size.height + kPadding, image.rows - baseline - kPadding));

        const cv::Point background_top_left(
            text_x - kPadding, text_y - text_size.height - kPadding);
        const cv::Point background_bottom_right(
            text_x + text_size.width + kPadding, text_y + baseline + kPadding);
        cv::rectangle(image, background_top_left, background_bottom_right,
                      cv::Scalar(0, 0, 0), cv::FILLED);
        cv::putText(image, label, cv::Point(text_x, text_y),
                    cv::FONT_HERSHEY_SIMPLEX, kFontScale,
                    cv::Scalar(255, 255, 255), kTextThickness, cv::LINE_AA);
    }
}

bool IsFiniteProjection(const std::vector<float> &position) {
    return position.size() >= 3 &&
           std::all_of(position.begin(), position.begin() + 3,
                       [](float value) { return std::isfinite(value); });
}

} // namespace

VisionNode::VisionNode(const std::string &node_name) :
    rclcpp::Node(node_name) {
    this->declare_parameter<bool>("offline_mode", false);
    this->declare_parameter<bool>("show_det", false);
    this->declare_parameter<bool>("show_distance", true);
    this->declare_parameter<bool>("show_seg", false);
    this->declare_parameter<bool>("save_data", true);
    this->declare_parameter<bool>("save_depth", true);
    this->declare_parameter<int>("save_fps", 3);
    this->declare_parameter<std::string>("detection_model_path", "");
    this->declare_parameter<std::string>("camera_type", "");
    this->declare_parameter<std::string>("camera_transport", "");
    this->declare_parameter<std::string>("k1_config_path", "");
    this->declare_parameter<int>("jersey_team_id", 0);
    line_parameters_.circleRadius = static_cast<float>(declare_parameter<double>("circle_radius_m"));
    if (!(line_parameters_.circleRadius > 0 && line_parameters_.circleRadius < 10))
        throw std::invalid_argument("circle_radius_m must be between 0 and 10 metres");
    this->declare_parameter<std::string>("camera_info_topic", "");
    this->declare_parameter<double>("intrinsics_wait_timeout_sec", -1.0);
}

VisionNode::~VisionNode() {
    StopDetection();
}

void VisionNode::StopDetection() {
    if (performance_timer_) performance_timer_->cancel();
    if (tcp_camera_) tcp_camera_->Stop();
    detection_queue_.Stop();
    prepared_queue_.Stop();
    forward_queue_.Stop();
    line_queue_.Stop();
    if (prepare_thread_.joinable()) prepare_thread_.join();
    if (detection_thread_.joinable()) detection_thread_.join();
    if (forward_thread_.joinable()) forward_thread_.join();
    if (line_thread_.joinable()) line_thread_.join();
}

// TODO(GW): oneline offline
void VisionNode::Init(const std::string &cfg_template_path, const std::string &cfg_path) {
    // Brain owns temporal tracking; relay its bounded diagnostics to vision.log.
    ball_tracking_diagnostics_ = create_subscription<std_msgs::msg::String>(
        "/brain/ball_tracking_diagnostics", rclcpp::QoS(1).reliable().transient_local(),
        [this](const std_msgs::msg::String &msg) {
            RCLCPP_INFO(get_logger(), "[ball_tracking] %s", msg.data.c_str());
        });
    if (!std::filesystem::exists(cfg_template_path)) {
        // TODO(SS): throw exception here
        std::cerr << "Error: Configuration template file '" << cfg_template_path << "' does not exist." << std::endl;
        return;
    }

    YAML::Node node = YAML::LoadFile(cfg_template_path);
    if (!std::filesystem::exists(cfg_path)) {
        std::cout << "Warning: Configuration file empty!" << std::endl;
    } else {
        YAML::Node cfg_node = YAML::LoadFile(cfg_path);
        // merge input cfg to template cfg
        MergeYAML(node, cfg_node);
    }

    std::cout << "loaded file: " << std::endl
              << node << std::endl;

    if (node["ball_tracking"] && node["ball_tracking"]["max_camera_pose_age"])
        max_ball_camera_pose_age_ = node["ball_tracking"]["max_camera_pose_age"].as<double>();
    pose_source_ = as_or<std::string>(node["camera"]["pose_source"], "head_pose_stamped");
    if (pose_source_ != "bhuman" && pose_source_ != "head_pose_stamped")
        throw std::invalid_argument("camera.pose_source must be bhuman or head_pose_stamped");
    if (!std::isfinite(max_ball_camera_pose_age_) || max_ball_camera_pose_age_ <= 0.)
        throw std::invalid_argument("invalid ball camera-pose age limit");
    RCLCPP_INFO(get_logger(), "[ball_projection_config] max_camera_pose_age_ms=%.1f",
                max_ball_camera_pose_age_ * 1000.);

    this->get_parameter<bool>("show_det", show_det_);
    this->get_parameter<bool>("show_distance", show_distance_);
    this->get_parameter<bool>("show_seg", show_seg_);
    this->get_parameter<bool>("save_data", save_data_);
    this->get_parameter<bool>("save_depth", save_depth_);
    this->get_parameter<bool>("offline_mode", offline_mode_);
    this->get_parameter<std::string>("camera_type", camera_type_);
    this->get_parameter<std::string>("detection_model_path", detection_model_path);
    std::cout << "detection_model_path origin: " << detection_model_path << std::endl;

    if(!detection_model_path.empty()){
        if(detection_model_path[0] == '/') {
            // absolute path, do nothing
        } else {
            std::string package_path = ament_index_cpp::get_package_share_directory("k1_reference_vision");
            detection_model_path = std::filesystem::path(package_path) / detection_model_path;
        }
    }

    int save_fps = 0;
    this->get_parameter<int>("save_fps", save_fps);
    save_depth_ = save_depth_ && save_data_;
    std::cout << "offline_mode: " << offline_mode_ << std::endl;
    std::cout << "show_det: " << show_det_ << std::endl;
    std::cout << "show_seg: " << show_seg_ << std::endl;
    std::cout << "save_data: " << save_data_ << std::endl;
    std::cout << "save_depth: " << save_depth_ << std::endl;
    std::cout << "save_fps: " << save_fps << std::endl;
    std::cout << "camera_type: " << camera_type_ << std::endl;
    std::cout << "detection_model_path: " << detection_model_path << std::endl;
    save_every_n_frame_ = std::max(1, save_fps > 0 ? 30 / save_fps : 1);
    std::cout << "save_every_n_frame: " << save_every_n_frame_ << std::endl;

    // read camera param
    if (!node["camera"]) {
        // TODO(SS): throw exception here
        std::cerr << "no camera param found here" << std::endl;
        return;
    } else {
        if(camera_type_.empty())
        {
            std::cout << "camera type not overridden by launch file, using default: " << node["camera"]["type"].as<std::string>() << std::endl;
            camera_type_ = node["camera"]["type"].as<std::string>();
        }
        yaml_intr_ = Intrinsics(node["camera"]["intrin"]);
        intr_ = yaml_intr_;
        camera_transport_ = as_or<std::string>(node["camera"]["transport"], "topic");
        std::string transport_override;
        get_parameter("camera_transport", transport_override);
        if (!transport_override.empty()) camera_transport_ = transport_override;
        if (offline_mode_) camera_transport_ = "topic";
        if (camera_transport_ != "topic" && camera_transport_ != "tcp")
            throw std::invalid_argument("camera.transport must be topic or tcp");
        if (camera_transport_ == "tcp" && camera_type_ != "d-robotics")
            throw std::invalid_argument("BHuman TCP requires camera.type: d-robotics");
        const auto tcp = node["camera"]["tcp"];
        if (tcp) {
            tcp_host_ = as_or<std::string>(tcp["host"], tcp_host_);
            tcp_port_ = as_or<int>(tcp["port"], tcp_port_);
            tcp_frame_id_ = as_or<std::string>(tcp["frame_id"], tcp_frame_id_);
        }
        if (tcp_port_ <= 0 || tcp_port_ > 65535) throw std::invalid_argument("Invalid TCP camera port");
        forward_topic_ = as_or<std::string>(node["camera"]["forward_topic"], forward_topic_);
        if (forward_topic_.empty() || forward_topic_.front() != '/' ||
            forward_topic_ == "/boostercamera/head/rgb")
            throw std::invalid_argument("camera.forward_topic must be absolute and differ from the input RGB topic");
        forward_fps_ = as_or<double>(node["camera"]["forward_fps"], forward_fps_);
        if (!std::isfinite(forward_fps_) ||
            (forward_fps_ != 0.0 && (forward_fps_ < 0.1 || forward_fps_ > 1000.0)))
            throw std::invalid_argument("camera.forward_fps must be 0 (unlimited) or between 0.1 and 1000 Hz");
        if (forward_fps_ > 0.0)
            forward_period_ = std::chrono::duration_cast<DetectionQueue::Clock::duration>(
                std::chrono::duration<double>(1.0 / forward_fps_));
        const std::string configured_camera_info_topic = as_or<std::string>(
            node["camera"]["camera_info_topic"], camera_info_topic_);
        if (!configured_camera_info_topic.empty()) {
            camera_info_topic_ = configured_camera_info_topic;
        }
        intrinsics_wait_timeout_sec_ = std::max(
            0.0, as_or<double>(
                node["camera"]["intrin_wait_timeout_sec"], intrinsics_wait_timeout_sec_));
        std::string camera_info_topic_override;
        double intrinsics_wait_timeout_override = -1.0;
        this->get_parameter<std::string>("camera_info_topic", camera_info_topic_override);
        this->get_parameter<double>(
            "intrinsics_wait_timeout_sec", intrinsics_wait_timeout_override);
        if (!camera_info_topic_override.empty()) {
            camera_info_topic_ = camera_info_topic_override;
        }
        if (std::isfinite(intrinsics_wait_timeout_override) &&
            intrinsics_wait_timeout_override >= 0.0) {
            intrinsics_wait_timeout_sec_ = intrinsics_wait_timeout_override;
        }
        p_eye2head_ = as_or<Pose>(node["camera"]["extrin"], Pose());

        float pitch_comp = as_or<float>(node["camera"]["pitch_compensation"], 0.0);
        float yaw_comp = as_or<float>(node["camera"]["yaw_compensation"], 0.0);
        float z_comp = as_or<float>(node["camera"]["z_compensation"], 0.0);

        p_headprime2head_ = Pose(0, 0, z_comp, 0, pitch_comp * M_PI / 180, yaw_comp * M_PI / 180);
        RCLCPP_INFO(
            get_logger(), "[head_pose] camera compensation pitch_deg=%.3f yaw_deg=%.3f z_m=%.3f",
            pitch_comp, yaw_comp, z_comp);
    }

    // init detector
    if (!node["detection_model"]) {
        std::cerr << "no detection model param here" << std::endl;
        return;
    } else {
        detector_ = YoloV8Detector::CreateYoloV8Detector(node["detection_model"], detection_model_path);
        if (!detector_) throw std::runtime_error("Failed to initialize detection model");
        classnames_ = node["detection_model"]["classnames"].as<std::vector<std::string>>();
        // detector post processing
        float default_threshold = as_or<float>(node["detection_model"]["confidence_threshold"], 0.2);
        if (node["detection_model"]["post_process"]) {
            enable_post_process_ = true;
            single_ball_assumption_ = as_or<bool>(node["detection_model"]["post_process"]["single_ball_assumption"], false);
            if (node["detection_model"]["post_process"]["confidence_thresholds"]) {
                for (const auto &item : node["detection_model"]["post_process"]["confidence_thresholds"]) {
                    confidence_map_[item.first.as<std::string>()] = item.second.as<float>();
                }
                // set default confidence for other classes
                for (const auto &classname : classnames_) {
                    if (confidence_map_.find(classname) == confidence_map_.end()) {
                        confidence_map_[classname] = default_threshold;
                    }
                }
            } else {
                std::cout << "all class apply same default threshold: " << default_threshold << std::endl;
            }
        }
    }

    if (node["segmentation_model"] && as_or<bool>(node["segmentation_model"]["enabled"], false))
        RCLCPP_WARN(get_logger(), "Ignoring obsolete segmentation_model.enabled; K1 uses B-Human field lines");
    if (const auto config = node["field_lines"]) {
        line_parameters_.width = as_or<float>(config["width_m"], line_parameters_.width);
    }
    if (!(line_parameters_.width > 0 && line_parameters_.width < 1))
        throw std::invalid_argument("field_lines.width_m must be between 0 and 1 metre");
    RCLCPP_INFO(get_logger(), "[field_lines] B-Human scanlines, width=%.3f m, circle=%.3f m, YOLO segmentation off",
                line_parameters_.width, line_parameters_.circleRadius);

    // init data_syncer
    use_depth_ = as_or<bool>(node["use_depth"], false);
    if (camera_transport_ == "tcp") {
        use_depth_ = false;
        save_depth_ = false;
        // The BHuman X5 sender replaces start_camera/start_stereo. Keep pose
        // estimation on its existing geometric path, with no stale depth input.
        node["ball_pose_estimator"]["use_depth"] = false;
        node["human_like_pose_estimator"]["use_depth"] = false;
        RCLCPP_INFO(get_logger(), "[vision] BHuman TCP RGB enabled; X5 depth is unavailable in this mode");
    }
    data_syncer_ = std::make_shared<DataSyncer>(use_depth_);
    bool save_data_nonstationary = as_or<bool>(node["misc"]["save_data_nonstationary"], true);
    std::string log_root = std::string(std::getenv("HOME")) + "/Workspace/vision_log/" + getTimeString();
    data_logger_ = save_data_ ? std::make_shared<DataLogger>(log_root, save_data_nonstationary) : nullptr;
    if (data_logger_) {
        data_logger_->LogYAML(node, "vision_local.yaml");
    }

    auto k1_path = get_parameter("k1_config_path").as_string();
    if (k1_path.empty())
        k1_path = ament_index_cpp::get_package_share_directory("k1_reference_vision") + "/config/k1.yaml";
    const auto shirt_config = YAML::LoadFile(k1_path)["robot_color_classifier"];
    const bool classify_shirts = shirt_config && shirt_config["enabled"].as<bool>(false);
    RCLCPP_INFO(get_logger(), "robot_color_classifier.enabled=%s (%s)",
                classify_shirts ? "true" : "false", k1_path.c_str());
    if (classify_shirts) {
        color_classifier_ = std::make_shared<ColorClassifier>();
        color_classifier_->Init(shirt_config);
        const int team = get_parameter("jersey_team_id").as_int();
        if (team > 0) {
            jersey_sub_ = create_subscription<std_msgs::msg::String>(
                "/soccer/game_controller", 1, [this, team](std_msgs::msg::String::ConstSharedPtr msg) {
                    // Decode the existing JSON off the detection thread. Never wait
                    // for a referee packet before processing a camera exposure.
                    try {
                        const auto colors = JerseyTeams::FromGame(YAML::Load(msg->data), team);
                        std::lock_guard<std::mutex> lock(jersey_mutex_);
                        jersey_teams_ = colors;
                        jersey_until_ = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    } catch (const YAML::Exception &) {
                        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Ignoring invalid jersey palette");
                    }
                });
        }
    }

    // init pose estimator
    pose_estimator_ = std::make_shared<PoseEstimator>(intr_);
    pose_estimator_->Init(YAML::Node());
    pose_estimator_map_["default"] = pose_estimator_;

    if (node["ball_pose_estimator"]) {
        pose_estimator_map_["ball"] = std::make_shared<BallPoseEstimator>(intr_);
        pose_estimator_map_["ball"]->Init(node["ball_pose_estimator"]);
    }

    if (node["human_like_pose_estimator"]) {
        pose_estimator_map_["human_like"] = std::make_shared<HumanLikePoseEstimator>(intr_);
        pose_estimator_map_["human_like"]->Init(node["human_like_pose_estimator"]);
    }

    if (node["field_marker_pose_estimator"]) {
        pose_estimator_map_["field_marker"] = std::make_shared<FieldMarkerPoseEstimator>(intr_);
        pose_estimator_map_["field_marker"]->Init(node["field_marker_pose_estimator"]);
    }

    intrinsics_wait_start_ = std::chrono::steady_clock::now();
    if (offline_mode_) {
        intrinsics_source_ = IntrinsicsSource::kYamlFallback;
        RCLCPP_INFO(
            get_logger(),
            "[vision][intrinsics] offline mode: using YAML intrinsics "
            "fx=%.6f fy=%.6f cx=%.6f cy=%.6f",
            yaml_intr_.fx, yaml_intr_.fy, yaml_intr_.cx, yaml_intr_.cy);
    } else if (camera_transport_ != "tcp") {
        intrinsics_fallback_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(100),
            [this]() { ActivateYamlIntrinsicsIfTimedOut(); });
        RCLCPP_INFO(
            get_logger(),
            "[vision][intrinsics] waiting up to %.3f s for CameraInfo topic %s",
            intrinsics_wait_timeout_sec_, camera_info_topic_.c_str());
    }

    // init ros related

    std::cout << "current camera_type : " << camera_type_ << std::endl;
    std::string color_topic;
    std::string depth_topic;
    if (camera_type_.find("zed") != std::string::npos) {
        color_topic = "/boostercamera/head/rgb";
        depth_topic = "/boostercamera/head/depth";
    } else if (camera_type_ == "d-robotics") {
        color_topic = "/boostercamera/head/rgb";
        depth_topic = "/boostercamera/head/depth";
    } else if (camera_type_ == "orbbec") {
        color_topic = "/boostercamera/head/rgb";
        depth_topic = "/boostercamera/head/depth";
    } else {
        // realsense
        color_topic = "/boostercamera/head/rgb";
        depth_topic = "/boostercamera/head/depth";
    }

    callback_group_sub_1_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    callback_group_sub_3_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    callback_group_sub_4_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    auto sub_opt_1 = rclcpp::SubscriptionOptions();
    sub_opt_1.callback_group = callback_group_sub_1_;
    auto sub_opt_3 = rclcpp::SubscriptionOptions();
    sub_opt_3.callback_group = callback_group_sub_3_;
    auto sub_opt_4 = rclcpp::SubscriptionOptions();
    sub_opt_4.callback_group = callback_group_sub_4_;

    it_ = std::make_shared<image_transport::ImageTransport>(shared_from_this());
    image_transport::TransportHints hints(this, "compressed");
    // Subscribe to both raw and compressed image topics for color
    if (camera_transport_ == "tcp") {
        // TCP delivers the same NV12 Image to ColorCallback without a DDS round trip.
    } else if (camera_type_.find("compressed") != std::string::npos) {
        color_sub_ = it_->subscribe(color_topic, 1, &VisionNode::ColorCallback, this, &hints, sub_opt_1);
    } else {
        color_sub_ = it_->subscribe(color_topic, 1, &VisionNode::ColorCallback, this, nullptr, sub_opt_1);
    }
    if (use_depth_) {
        depth_sub_ = it_->subscribe(depth_topic, 1, &VisionNode::DepthCallback, this, nullptr, sub_opt_3);
    }
    if (!offline_mode_ && camera_transport_ == "topic") {
        const auto camera_info_qos = rclcpp::SensorDataQoS();
        camera_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
            camera_info_topic_, camera_info_qos,
            std::bind(&VisionNode::CameraInfoCallback, this, std::placeholders::_1), sub_opt_1);
    }

    detection_pub_ = this->create_publisher<vision_interface::msg::Detections>("/booster_vision/detection", rclcpp::QoS(1));
    if (const char* path = std::getenv("SOCCER_K1_OBSERVATIONS"); path && *path) {
        observation_ring_ = ObservationRing::open(path, false);
        if (!observation_ring_) throw std::runtime_error("Cannot open K1 match observation ring");
        RCLCPP_INFO(get_logger(), "K1 shared observations enabled");
    }
    rgb_pub_ = create_publisher<sensor_msgs::msg::Image>(forward_topic_, rclcpp::SensorDataQoS().keep_last(1));
    rgb_info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>(
        forward_topic_ + "/camera_info", rclcpp::SensorDataQoS().keep_last(1));

    field_line_pub_ = create_publisher<vision_interface::msg::LineSegments>(
        "/booster_vision/line_segments", rclcpp::QoS(1));
    ball_pub_ = this->create_publisher<vision_interface::msg::Ball>("/booster_vision/ball", rclcpp::QoS(1));

    if (offline_mode_) {
        pose_tf_sub_ = this->create_subscription<geometry_msgs::msg::TransformStamped>("/booster_vision/t_head2base", 10, std::bind(&VisionNode::PoseTFCallBack, this, std::placeholders::_1));
    } else {
        if (pose_source_ == "bhuman") {
            motion_pose_sub_ = create_subscription<booster_msgs::msg::RpcRespMsg>(
                "/bhuman_motion/odometry", rclcpp::SensorDataQoS().keep_last(100),
                std::bind(&VisionNode::MotionPoseCallback, this, std::placeholders::_1), sub_opt_4);
        } else {
            pose_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
                "/head_pose_stamped", rclcpp::SensorDataQoS().keep_last(100),
                std::bind(&VisionNode::PoseCallBack, this, std::placeholders::_1), sub_opt_4);
        }
        RCLCPP_INFO(get_logger(), "[head_pose] source=%s; source timestamps; K1 camera extrinsics unchanged", pose_source_.c_str());
        calParam_sub_ = this->create_subscription<vision_interface::msg::CalParam>("/booster_vision/cal_param", 10, std::bind(&VisionNode::CalParamCallback, this, std::placeholders::_1));
        pose_tf_pub_ = this->create_publisher<geometry_msgs::msg::TransformStamped>("/booster_vision/t_head2base", rclcpp::QoS(10));
    }
    performance_stats_.Take(); // Exclude model loading from the first 5 s window.
    performance_callback_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    performance_timer_ = this->create_wall_timer(
        std::chrono::seconds(5), std::bind(&VisionNode::LogPerformance, this), performance_callback_group_);
    prepare_thread_ = std::thread(&VisionNode::PrepareLoop, this);
    detection_thread_ = std::thread(&VisionNode::DetectionLoop, this);
    forward_thread_ = std::thread(&VisionNode::ForwardLoop, this);
    line_thread_ = std::thread(&VisionNode::FieldLineLoop, this);
    if (camera_transport_ == "tcp") {
        intrinsics_wait_timeout_sec_ = 5.;
        intrinsics_wait_start_ = std::chrono::steady_clock::now();
        intrinsics_fallback_timer_ = create_wall_timer(std::chrono::seconds(5),
            [this]() { ActivateYamlIntrinsicsIfTimedOut(); });
        const auto tcp = node["camera"]["tcp"];
        const bool rotate_180 = tcp && tcp["rotate_180"].as<bool>(false);
        RCLCPP_INFO(get_logger(), "[vision][intrinsics] waiting up to 5 s for TCP left rectified calibration; rotate_180=%s",
                    rotate_180 ? "true" : "false");
        tcp_camera_ = std::make_unique<TcpCameraReceiver>(tcp_host_, static_cast<uint16_t>(tcp_port_),
            [this](TcpCameraReceiver::Frame &&frame) { TcpFrame(std::move(frame)); },
            [this](const TcpCameraReceiver::Calibration &c) {
                ActivateYamlIntrinsicsIfTimedOut(); // enforce deadline even if the ROS timer hasn't run
                ApplyRuntimeIntrinsics(Intrinsics(c.fx, c.fy, c.cx, c.cy), IntrinsicsSource::kTcp, c.width, c.height);
            }, rotate_180);
        tcp_camera_->Start();
    }
    RCLCPP_INFO(get_logger(), "[vision] RGB transport=%s, brain/Rerun topic=%s, forward_limit_hz=%.1f",
                camera_transport_.c_str(), forward_topic_.c_str(), forward_fps_);
}

void VisionNode::UpdatePoseEstimatorIntrinsicsLocked() {
    for (auto &item : pose_estimator_map_) {
        if (item.second) {
            item.second->SetIntrinsics(intr_);
        }
    }
}

void VisionNode::ApplyRuntimeIntrinsics(const Intrinsics &intrinsics, IntrinsicsSource source,
                                        uint32_t image_width, uint32_t image_height) {
    if (!std::isfinite(intrinsics.fx) || !std::isfinite(intrinsics.fy) ||
        !std::isfinite(intrinsics.cx) || !std::isfinite(intrinsics.cy) ||
        intrinsics.fx <= 0.0f || intrinsics.fy <= 0.0f) {
        return;
    }

    bool changed = false;
    {
        std::unique_lock<std::shared_mutex> lock(intrinsics_mutex_);
        if (source == IntrinsicsSource::kTcp && intrinsics_source_ != IntrinsicsSource::kWaiting) return;
        if (image_width > 0 && image_height > 0 && active_camera_image_width_ > 0 &&
            active_camera_image_height_ > 0 &&
            (active_camera_image_width_ != image_width || active_camera_image_height_ != image_height)) {
            return;
        }

        if (source == IntrinsicsSource::kTopic || source == IntrinsicsSource::kTcp) {
            camera_info_width_ = image_width;
            camera_info_height_ = image_height;
        }
        changed = intrinsics_source_ != source || !IntrinsicsEquivalent(intr_, intrinsics);
        if (changed) {
            intr_ = intrinsics;
            UpdatePoseEstimatorIntrinsicsLocked();
            intrinsics_source_ = source;
        }
    }

    if (intrinsics_fallback_timer_) {
        intrinsics_fallback_timer_->cancel();
    }
    if (changed) {
        RCLCPP_INFO(
            get_logger(),
            "[vision][intrinsics] using %s intrinsics: fx=%.6f fy=%.6f cx=%.6f cy=%.6f",
            source == IntrinsicsSource::kTcp ? "received TCP left rectified" :
                (source == IntrinsicsSource::kTopic ? "CameraInfo topic" : "YAML fallback"),
            intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy);
    }
}

void VisionNode::UpdateActiveCameraImageSize(uint32_t image_width, uint32_t image_height) {
    if (image_width == 0 || image_height == 0) {
        return;
    }

    bool reverted_to_yaml = false;
    uint32_t info_width = 0;
    uint32_t info_height = 0;
    {
        std::unique_lock<std::shared_mutex> lock(intrinsics_mutex_);
        active_camera_image_width_ = image_width;
        active_camera_image_height_ = image_height;
        if (intrinsics_source_ == IntrinsicsSource::kTopic && camera_info_width_ > 0 &&
            camera_info_height_ > 0 &&
            (camera_info_width_ != image_width || camera_info_height_ != image_height)) {
            info_width = camera_info_width_;
            info_height = camera_info_height_;
            intr_ = yaml_intr_;
            UpdatePoseEstimatorIntrinsicsLocked();
            intrinsics_source_ = IntrinsicsSource::kYamlFallback;
            reverted_to_yaml = true;
        }
    }

    if (reverted_to_yaml) {
        RCLCPP_WARN(
            get_logger(),
            "[vision][intrinsics] CameraInfo size %ux%u does not match image size %ux%u; "
            "using YAML intrinsics for the current image",
            info_width, info_height, image_width, image_height);
    }
}

void VisionNode::ActivateYamlIntrinsicsIfTimedOut() {
    const double elapsed_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - intrinsics_wait_start_).count();
    if (elapsed_sec < intrinsics_wait_timeout_sec_) {
        return;
    }

    bool activated = false;
    {
        std::unique_lock<std::shared_mutex> lock(intrinsics_mutex_);
        if (intrinsics_source_ == IntrinsicsSource::kWaiting) {
            intr_ = yaml_intr_;
            UpdatePoseEstimatorIntrinsicsLocked();
            intrinsics_source_ = IntrinsicsSource::kYamlFallback;
            activated = true;
        }
    }
    if (intrinsics_fallback_timer_) {
        intrinsics_fallback_timer_->cancel();
    }
    if (activated) {
        RCLCPP_WARN(
            get_logger(),
            "[vision][intrinsics] no valid %s received within %.3f s; "
            "using YAML fallback (fx=%.6f fy=%.6f cx=%.6f cy=%.6f)",
            camera_transport_ == "tcp" ? "TCP left rectified calibration" : "CameraInfo",
            intrinsics_wait_timeout_sec_, yaml_intr_.fx, yaml_intr_.fy, yaml_intr_.cx, yaml_intr_.cy);
    }
}

bool VisionNode::EnsureIntrinsicsReady() {
    {
        std::shared_lock<std::shared_mutex> lock(intrinsics_mutex_);
        if (intrinsics_source_ != IntrinsicsSource::kWaiting) {
            return true;
        }
    }
    ActivateYamlIntrinsicsIfTimedOut();
    std::shared_lock<std::shared_mutex> lock(intrinsics_mutex_);
    return intrinsics_source_ != IntrinsicsSource::kWaiting;
}

void VisionNode::CameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    if (!msg) {
        return;
    }

    const float fx = static_cast<float>(msg->k[0]);
    const float fy = static_cast<float>(msg->k[4]);
    const float cx = static_cast<float>(msg->k[2]);
    const float cy = static_cast<float>(msg->k[5]);
    if (msg->width == 0 || msg->height == 0 ||
        !std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy) ||
        fx <= 0.0f || fy <= 0.0f) {
        RCLCPP_WARN(get_logger(), "[vision][intrinsics] ignoring invalid CameraInfo dimensions or K matrix");
        return;
    }

    uint32_t image_width = 0;
    uint32_t image_height = 0;
    {
        std::shared_lock<std::shared_mutex> lock(intrinsics_mutex_);
        image_width = active_camera_image_width_;
        image_height = active_camera_image_height_;
    }
    if (image_width > 0 && image_height > 0 &&
        (image_width != msg->width || image_height != msg->height)) {
        RCLCPP_WARN(
            get_logger(),
            "[vision][intrinsics] ignoring CameraInfo size %ux%u for image size %ux%u",
            msg->width, msg->height, image_width, image_height);
        return;
    }

    const uint32_t effective_binning_x = msg->binning_x == 0 ? 1 : msg->binning_x;
    const uint32_t effective_binning_y = msg->binning_y == 0 ? 1 : msg->binning_y;
    const bool nontrivial_binning = effective_binning_x != 1 || effective_binning_y != 1;
    const bool roi_dimensions_set = msg->roi.width != 0 || msg->roi.height != 0;
    const bool roi_is_full_image =
        msg->roi.x_offset == 0 && msg->roi.y_offset == 0 &&
        (!roi_dimensions_set ||
         (msg->roi.width == msg->width && msg->roi.height == msg->height));
    const bool nontrivial_roi = !roi_is_full_image || msg->roi.do_rectify;
    if (nontrivial_binning || nontrivial_roi) {
        RCLCPP_WARN(
            get_logger(),
            "[vision][intrinsics] ignoring CameraInfo with binning/ROI that does not match "
            "the raw image (binning=%ux%u, roi=(%u,%u,%u,%u), rectify=%d)",
            effective_binning_x, effective_binning_y,
            msg->roi.x_offset, msg->roi.y_offset, msg->roi.width, msg->roi.height,
            msg->roi.do_rectify ? 1 : 0);
        return;
    }

    std::vector<float> distortion_coeffs(msg->d.begin(), msg->d.end());
    if (std::any_of(distortion_coeffs.begin(), distortion_coeffs.end(),
                    [](float coeff) { return !std::isfinite(coeff); })) {
        RCLCPP_WARN(get_logger(), "[vision][intrinsics] ignoring CameraInfo with non-finite distortion coefficients");
        return;
    }

    const std::string model_name = NormalizeCameraInfoModel(msg->distortion_model);
    const bool has_distortion = std::any_of(
        distortion_coeffs.begin(), distortion_coeffs.end(),
        [](float coeff) { return std::abs(coeff) > std::numeric_limits<float>::epsilon(); });
    Intrinsics::DistortionModel model = Intrinsics::DistortionModel::kNone;
    size_t minimum_coefficients = 0;
    if (model_name.empty() || model_name == "none") {
        model = Intrinsics::DistortionModel::kNone;
    } else if (model_name == "plumb_bob") {
        model = Intrinsics::DistortionModel::kBrownConrady;
        minimum_coefficients = 5;
    } else if (model_name == "rational_polynomial") {
        model = Intrinsics::DistortionModel::kBrownConrady;
        minimum_coefficients = 8;
    } else if (model_name == "inverse_brown_conrady") {
        model = Intrinsics::DistortionModel::kInverseBrownConrady;
        minimum_coefficients = 5;
    } else {
        RCLCPP_WARN(
            get_logger(), "[vision][intrinsics] unsupported CameraInfo distortion_model '%s'",
            msg->distortion_model.c_str());
        return;
    }
    if (has_distortion && (model == Intrinsics::DistortionModel::kNone ||
                           distortion_coeffs.size() < minimum_coefficients)) {
        RCLCPP_WARN(
            get_logger(),
            "[vision][intrinsics] distortion_model '%s' has insufficient coefficients (%zu, need %zu)",
            msg->distortion_model.c_str(), distortion_coeffs.size(), minimum_coefficients);
        return;
    }

    if (!has_distortion) {
        ApplyRuntimeIntrinsics(
            Intrinsics(fx, fy, cx, cy), IntrinsicsSource::kTopic, msg->width, msg->height);
    } else {
        ApplyRuntimeIntrinsics(
            Intrinsics(fx, fy, cx, cy, distortion_coeffs, model),
            IntrinsicsSource::kTopic, msg->width, msg->height);
    }
    std::lock_guard<std::mutex> lock(forward_info_mutex_);
    forward_info_ = msg;
}

void VisionNode::ProcessData(SyncedDataBlock &synced_data,
                             vision_interface::msg::Detections &detection_msg,
                             VisionFrameTimings &timings, const cv::Mat &input) {
    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](Clock::time_point begin, Clock::time_point end) {
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    const cv::Mat &color = synced_data.color_data.data;
    auto detections = detector_->InferPrepared(color, input);
    timings.objects = detections.size();
    const auto &model_timings = detector_->getLastTimings();
    timings.ms[VisionFrameTimings::Preprocess] += model_timings.preprocess_ms;
    timings.ms[VisionFrameTimings::Inference] = model_timings.inference_ms;
    timings.ms[VisionFrameTimings::Postprocess] = model_timings.postprocess_ms;

    const auto result_start = Clock::now();
    // Inference does not need camera calibration. Hold this lock only while
    // projecting results, so CameraInfo/calibration updates are not GPU-blocked.
    std::shared_lock<std::shared_mutex> intrinsics_lock(intrinsics_mutex_);
    const double timestamp = synced_data.color_data.timestamp;
    const double depth_time_diff = (timestamp - synced_data.depth_data.timestamp) * 1000;
    const double pose_time_diff = (timestamp - synced_data.pose_data.timestamp) * 1000;
    if (use_depth_ && depth_time_diff > 40) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                             "color depth time diff: %.3f ms", depth_time_diff);
    }
    if (pose_time_diff > 40) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                             "color pose time diff: %.3f ms", pose_time_diff);
    }
    const Pose &p_head2base = synced_data.pose_data.data;
    const Pose p_eye2base = p_head2base * p_headprime2head_ * p_eye2head_;
    std::vector<float> received_pos;

    auto get_estimator = [&](const std::string &class_name) {
        const char *key = "default";
        if (class_name == "Ball") key = "ball";
        else if (class_name == "Person" || class_name == "Opponent" || class_name == "Goalpost") key = "human_like";
        else if (class_name.find("Cross") != std::string::npos || class_name == "PenaltyPoint") key = "field_marker";
        const auto found = pose_estimator_map_.find(key);
        return found != pose_estimator_map_.end() ? found->second : pose_estimator_;
    };

    // Filter indices rather than repeatedly copying detections. Preserve order,
    // including placing the first highest-confidence ball last in single-ball mode.
    std::vector<size_t> selected;
    selected.reserve(detections.size());
    size_t best_ball = detections.size();
    for (size_t i = 0; i < detections.size(); ++i) {
        const auto &detection = detections[i];
        if (detection.class_id < 0 || static_cast<size_t>(detection.class_id) >= classnames_.size() ||
            static_cast<size_t>(detection.class_id) >= YoloV8Detector::kClassLabels.size()) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Ignoring invalid detection class ID");
            continue;
        }
        const auto &classname = classnames_[detection.class_id];
        if (enable_post_process_ && !confidence_map_.empty() &&
            detection.confidence < confidence_map_[classname]) continue;
        if (enable_post_process_ && single_ball_assumption_ && classname == "Ball") {
            if (best_ball == detections.size() || detection.confidence > detections[best_ball].confidence) best_ball = i;
        } else {
            selected.push_back(i);
        }
    }
    if (best_ball != detections.size()) selected.push_back(best_ball);

    // Reuse this exposure's decoded pixels, pose, calibration and detector boxes.
    // The CPU worker only keeps the latest pending frame and never waits for ROS depth.
    if (synced_data.pose_data.timestamp > 0 && std::abs(pose_time_diff) <= 40. && color.type() == CV_8UC3) {
        LineFrame frame{detection_msg.header, color, p_eye2base, intr_, {}};
        for (const auto index : selected) {
            const auto& d = detections[index];
            const auto& label = classnames_[d.class_id];
            if (label == "Ball" || label == "Person" || label == "Opponent" || label == "Goalpost")
                frame.obstacles.push_back(d.bbox);
        }
        line_queue_.Push(std::move(frame));
    } else {
        ++line_pose_rejected_;
    }

    vision_interface::msg::Ball ball_msg;
    ball_msg.header = detection_msg.header;
    ball_msg.confidence = 0;
    cv::Mat depth_float;
    bool depth_prepared = false;
    const Pose invalid_pose;
    std::vector<DetectionRes> detections_for_display;
    std::vector<cv::Point2f> positions_for_display;
    JerseyTeams teams;
    cv::Matx44f base_to_eye;
    bool have_camera = false;
    detection_msg.detected_objects.reserve(selected.size());
    if (show_det_) {
        detections_for_display.reserve(selected.size());
        positions_for_display.reserve(selected.size());
    }
    for (const size_t index : selected) {
        auto &detection = detections[index];
        detection.class_name = YoloV8Detector::kClassLabels[detection.class_id];
        const bool robot_candidate = detection.class_name == "Opponent";
        const auto pose_estimator = get_estimator(detection.class_name);
        if (robot_candidate && (!std::isfinite(pose_time_diff) || std::abs(pose_time_diff) > 85.))
            continue;
        if (detection.class_name == "Ball" &&
            (!std::isfinite(pose_time_diff) || std::abs(pose_time_diff) > max_ball_camera_pose_age_ * 1000.)) {
            ++ball_pose_time_rejected_;
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "[ball_projection] status=camera_pose_time_mismatch delta_ms=%.1f rejected=%llu",
                pose_time_diff, static_cast<unsigned long long>(ball_pose_time_rejected_));
            continue;
        }
        const Pose pose_obj_by_color = pose_estimator->EstimateByColor(p_eye2base, detection, color);
        auto projected_position = pose_obj_by_color.getTranslationVec();
        const bool valid_projection = pose_obj_by_color != invalid_pose && IsFiniteProjection(projected_position);
        bool fallen_robot = false;
        float footprint = 0.f;
        if (robot_candidate && valid_projection) {
            const auto& box = detection.bbox;
            const float bottom = static_cast<float>(box.y+box.height);
            // Do not infer a fall from a cropped torso. Like RobotBallPerceptor,
            // use the lower edge for ground projection and estimate left/right.
            if (box.y > 1 && bottom < color.rows-1 && box.x > 1 && box.x+box.width < color.cols-1)
                fallen_robot = box.width > 1.08f*box.height;
            cv::Point3f left,right;
            if (bottom < color.rows-1 &&
                TryCalculatePositionByIntersection(p_eye2base,{static_cast<float>(box.x),bottom},
                                                   intr_,0.f,left) &&
                TryCalculatePositionByIntersection(p_eye2base,{static_cast<float>(box.x+box.width),bottom},
                                                   intr_,0.f,right)) {
                footprint = std::clamp(.5f*std::hypot(left.x-right.x,left.y-right.y),
                                       fallen_robot?.19f:.10f,fallen_robot?.55f:.34f);
                projected_position[0] = (left.x+right.x)*.5f;
                projected_position[1] = (left.y+right.y)*.5f;
            }
        }
        auto ball_estimator = detection.class_name == "Ball"
            ? std::dynamic_pointer_cast<BallPoseEstimator>(pose_estimator) : nullptr;
        if (ball_estimator) {
            const auto &b = ball_estimator->projectionInfo();
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                "[ball_projection] stamp=%.6f age_ms=%.1f pose_delta_ms=%.1f status=%s accepted=%llu rejected=%llu "
                "radius_px=%.2f expected_px=%.2f xy=(%.3f,%.3f) cov=(%.6g,%.6g,%.6g) "
                "pose_source=%s camera_xyz=(%.4f,%.4f,%.4f) pose_span_ms=%.1f",
                timestamp, (get_clock()->now().seconds()-timestamp)*1000., pose_time_diff, b.reason.c_str(),
                static_cast<unsigned long long>(b.accepted), static_cast<unsigned long long>(b.rejected),
                b.observedRadius,b.expectedRadius,projected_position[0],projected_position[1],
                b.covariance[0],b.covariance[1],b.covariance[3],pose_source_.c_str(),
                p_eye2base.getTranslationVec()[0],p_eye2base.getTranslationVec()[1],p_eye2base.getTranslationVec()[2],
                synced_data.pose_span * 1000.);
        }

        // The ball topic historically uses the first valid color estimate even
        // when the detection topic rejects the depth estimate. Retain that rule.
        if (detection.class_name == "Ball" && ball_msg.confidence == 0 && detection.confidence > 0 &&
            valid_projection && projected_position[0] >= -2 && projected_position[0] <= 10 &&
            projected_position[1] >= -5 && projected_position[1] <= 5) {
            ball_msg.x = projected_position[0];
            ball_msg.y = projected_position[1];
            ball_msg.confidence = detection.confidence;
        }
        Pose pose_obj_by_depth = invalid_pose;
        if (pose_estimator->use_depth_) {
            if (!depth_prepared) {
                const cv::Mat &depth = synced_data.depth_data.data;
                if (!depth.empty() && depth.depth() == CV_16U) depth.convertTo(depth_float, CV_32F, 0.001, 0);
                else depth_float = depth;
                depth_prepared = true;
            }
            pose_obj_by_depth = pose_estimator->EstimateByDepth(p_eye2base, detection, color, depth_float);
        }
        if (pose_estimator->use_depth_ && detection.class_name == "Ball" && pose_obj_by_depth == invalid_pose) continue;
        if (!valid_projection) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                                 "discarding %s detection with invalid ground intersection", detection.class_name.c_str());
            continue;
        }

        vision_interface::msg::DetectedObject detection_obj;
        detection_obj.position_projection = projected_position;
        if (ball_estimator) {
            detection_obj.position_covariance = ball_estimator->projectionInfo().covariance;
            detection_obj.position_covariance_stand = ball_estimator->projectionInfo().covarianceStand;
        }
        detection_obj.position = pose_obj_by_depth.getTranslationVec();
        if (received_pos.empty()) {
            const auto xyz = p_head2base.getTranslationVec();
            const auto rpy = p_head2base.getEulerAnglesVec();
            received_pos = {xyz[0], xyz[1], xyz[2], static_cast<float>(rpy[0] / CV_PI * 180),
                static_cast<float>(rpy[1] / CV_PI * 180), static_cast<float>(rpy[2] / CV_PI * 180)};
        }
        detection_obj.received_pos = received_pos;
        detection_obj.confidence = detection.confidence * 100;
        detection_obj.xmin = detection.bbox.x;
        detection_obj.ymin = detection.bbox.y;
        detection_obj.xmax = detection.bbox.x + detection.bbox.width;
        detection_obj.ymax = detection.bbox.y + detection.bbox.height;
        detection_obj.label = fallen_robot ? "FallenRobot" : detection.class_name;
        if (footprint > 0.f) // robot target_uv extends (u, v) with the projected half width in metres
            detection_obj.target_uv = {detection.bbox.x+detection.bbox.width*.5f,
                static_cast<float>(detection.bbox.y+detection.bbox.height),footprint};
        if (color_classifier_ && robot_candidate && !fallen_robot && footprint > 0.f) {
            if (!have_camera) {
                base_to_eye = p_eye2base.inverse().toCVMat();
                have_camera = true;
                std::lock_guard<std::mutex> lock(jersey_mutex_);
                if (std::chrono::steady_clock::now() < jersey_until_) teams = jersey_teams_;
            }
            std::string conflict;
            detection_obj.color = color_classifier_->Classify(
                color, detection.bbox, {projected_position[0], projected_position[1]}, base_to_eye, intr_, teams,
                &conflict);
            if (!conflict.empty())
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 10000,
                    "[jerseys] observed=%s unassigned or shared (own=0x%x other=0x%x); check GC colors",
                    conflict.c_str(), teams.own, teams.other);
        }
        if (show_det_) {
            // "Opponent" is a detector category for all robots, not a team.
            if (robot_candidate && color_classifier_) {
                detection.class_name = fallen_robot ? "FallenRobot" : "Robot";
                if (!detection_obj.color.empty() && detection_obj.color != "None")
                    detection.class_name += " " + detection_obj.color;
            }
            detections_for_display.push_back(detection);
            positions_for_display.emplace_back(projected_position[0], projected_position[1]);
        }
        detection_msg.detected_objects.push_back(std::move(detection_obj));
    }

    const cv::Point2f corner_uvs[] = {{0, 0}, {static_cast<float>(color.cols - 1), 0},
        {static_cast<float>(color.cols - 1), static_cast<float>(color.rows - 1)},
        {0, static_cast<float>(color.rows - 1)}, {color.cols / 2.0f, color.rows / 2.0f}};
    detection_msg.corner_pos.reserve(10);
    for (const auto &uv : corner_uvs) {
        const auto corner_pos = CalculatePositionByIntersection(p_eye2base, uv, intr_);
        detection_msg.corner_pos.push_back(corner_pos.x);
        detection_msg.corner_pos.push_back(corner_pos.y);
    }
    intrinsics_lock.unlock();
    const auto publish_start = Clock::now();
    timings.ms[VisionFrameTimings::Result] = elapsed(result_start, publish_start);
    if (observation_ring_)
        observation_ring_->publish(detection_msg, get_clock()->now().nanoseconds());
    detection_pub_->publish(detection_msg);
    const auto published = Clock::now();
    performance_stats_.Published();
    if (detection_publications_ > 0) {
        timings.publication_interval_ms = elapsed(last_detection_publication_, published);
    }
    last_detection_publication_ = published;
    timings.publication = ++detection_publications_;
    if (!offline_mode_ && timestamp > 0) {
        timings.publish_age_ms = (get_clock()->now().seconds() - timestamp) * 1000;
    }
    ball_pub_->publish(ball_msg);
    const auto aux_start = Clock::now();
    timings.ms[VisionFrameTimings::Publish] = elapsed(publish_start, aux_start);

    if (show_det_) {
        // imshow and the jersey classifier both consume BGR.
        cv::Mat img_out = YoloV8Detector::DrawDetection(color, detections_for_display);
        if (show_distance_) DrawPositionLabels(img_out, detections_for_display, positions_for_display);
        if (!detection_window_initialized_) {
            cv::namedWindow("Detection", cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
            // Enlarge only the display; keep subsequent user resizing intact.
            cv::resizeWindow("Detection", img_out.cols * 2, img_out.rows * 2);
            detection_window_initialized_ = true;
        }
        cv::imshow("Detection", img_out);
        if (show_seg_) {
            cv::Mat preview;
            {
                std::lock_guard<std::mutex> guard(preview_mutex_);
                preview = std::move(line_preview_);
            }
            if (!preview.empty()) cv::imshow("Field lines", preview);
        }
        cv::waitKey(1);
    }
    if (save_data_ && ++save_cnt_ % save_every_n_frame_ == 0) {
        save_cnt_ = 0;
        data_logger_->LogDataBlock(synced_data);
    }
    timings.ms[VisionFrameTimings::Aux] = elapsed(aux_start, Clock::now());
}

void VisionNode::ColorCallback(const sensor_msgs::msg::Image::ConstSharedPtr &msg) {
    if (!msg) return;
    detection_queue_.Push(msg);
    if (rgb_pub_ && (rgb_pub_->get_subscription_count() || rgb_info_pub_->get_subscription_count()))
        forward_queue_.Push(msg);
}

void VisionNode::TcpFrame(TcpCameraReceiver::Frame &&frame) {
    const double age = get_clock()->now().seconds() - static_cast<double>(frame.timestamp_ns) * 1e-9;
    // Preserve exposure time for head-pose matching; never hide clock skew by
    // replacing it with arrival time. chrony must synchronize X5 with Orin.
    if (age < -0.05 || age > 0.5 || frame.timestamp_ns / 1000000000ULL > INT32_MAX) {
        ++timestamp_rejected_;
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
            "[TCP Camera] rejecting timestamp age %.1f ms; check X5/Orin chrony", age * 1000);
        return;
    }
    const auto &c = frame.calibration;
    if (!EnsureIntrinsicsReady()) return;
    double fx, fy, cx, cy;
    {
        std::shared_lock<std::shared_mutex> lock(intrinsics_mutex_);
        // The YAML K is for the 544x448 rectified capture. A calibrated
        // stream must still match the startup selection after reconnecting.
        const bool compatible = intrinsics_source_ == IntrinsicsSource::kYamlFallback
            ? c.width == 544 && c.height == 448
            : c.width == camera_info_width_ && c.height == camera_info_height_ &&
              static_cast<float>(c.fx) == intr_.fx &&
              static_cast<float>(c.fy) == intr_.fy && static_cast<float>(c.cx) == intr_.cx &&
              static_cast<float>(c.cy) == intr_.cy;
        if (!compatible) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                "[vision][intrinsics] TCP frame does not match startup calibration; dropping frame");
            return;
        }
        fx = intr_.fx; fy = intr_.fy; cx = intr_.cx; cy = intr_.cy;
    }
    if (tcp_calibration_connection_ != frame.connection) {
        auto info = std::make_shared<sensor_msgs::msg::CameraInfo>();
        info->width = c.width;
        info->height = c.height;
        info->distortion_model = "plumb_bob";
        info->d.assign(5, 0.);
        info->k = {fx, 0., cx, 0., fy, cy, 0., 0., 1.};
        info->r = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
        info->p = {fx, 0., cx, 0., 0., fy, cy, 0., 0., 0., 1., 0.};
        {
            std::lock_guard<std::mutex> lock(forward_info_mutex_);
            forward_info_ = std::move(info);
        }
        tcp_calibration_connection_ = frame.connection;
    }
    auto msg = std::make_shared<sensor_msgs::msg::Image>();
    msg->header.stamp.sec = static_cast<int32_t>(frame.timestamp_ns / 1000000000ULL);
    msg->header.stamp.nanosec = static_cast<uint32_t>(frame.timestamp_ns % 1000000000ULL);
    msg->header.frame_id = tcp_frame_id_;
    msg->width = c.width;
    msg->height = c.height;
    msg->step = c.width;
    msg->encoding = "nv12";
    msg->data = std::move(frame.nv12);
    ColorCallback(msg);
}

void VisionNode::ForwardLoop() {
    DetectionQueue::Frame frame;
    auto next_publication = DetectionQueue::Clock::now();
    while (forward_queue_.Wait(frame)) {
        // Pace only this ROS publishing worker. TCP reception, detection and
        // field lines keep their original rates. No catch-up bursts after stalls.
        if (forward_period_ > DetectionQueue::Clock::duration::zero() &&
            !forward_queue_.WaitLatestUntil(frame, next_publication)) break;
        const auto publication_start = DetectionQueue::Clock::now();
        try {
            if (rgb_pub_->get_subscription_count()) {
                rgb_pub_->publish(*frame.value);
                ++forwarded_;
            }
            if (rgb_info_pub_->get_subscription_count()) {
                sensor_msgs::msg::CameraInfo::SharedPtr info;
                {
                    std::lock_guard<std::mutex> lock(forward_info_mutex_);
                    if (forward_info_) info = std::make_shared<sensor_msgs::msg::CameraInfo>(*forward_info_);
                }
                if (info && info->width == frame.value->width && info->height == frame.value->height) {
                    info->header = frame.value->header;
                    rgb_info_pub_->publish(*info);
                }
            }
        } catch (const std::exception &error) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "RGB forwarding failed: %s", error.what());
        }
        next_publication = publication_start + forward_period_;
        frame.value.reset();
    }
}

void VisionNode::FieldLineLoop() {
    LatestFrameQueue<LineFrame>::Frame frame;
    while (line_queue_.Wait(frame)) {
        try { ProcessFieldLines(frame.value); }
        catch (const std::exception &error) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "Field line extraction failed: %s", error.what());
        }
        frame.value.color.release();
    }
}

void VisionNode::PrepareLoop() {
    using Clock = DetectionQueue::Clock;
    DetectionQueue::Frame frame;
    while (detection_queue_.Wait(frame)) {
        try {
            PreparedFrame prepared;
            prepared.start = Clock::now();
            prepared.header = frame.value->header;
            auto &timings = prepared.timings;
            timings.ms[VisionFrameTimings::Schedule] =
                std::chrono::duration<double, std::milli>(prepared.start - frame.received).count();
            const auto &stamp = prepared.header.stamp;
            const double timestamp = stamp.sec + stamp.nanosec * 1e-9;
            if (!offline_mode_ && timestamp > 0)
                timings.input_age_ms = (get_clock()->now().seconds() - timestamp) * 1000;
            prepared.color = toCVMat(*frame.value);
            if (frame.value->encoding == "rgb8")
                cv::cvtColor(prepared.color, prepared.color, cv::COLOR_RGB2BGR);
            const auto decoded = Clock::now();
            prepared.input = detector_->Prepare(prepared.color);
            timings.ms[VisionFrameTimings::Image] =
                std::chrono::duration<double, std::milli>(decoded - prepared.start).count();
            timings.ms[VisionFrameTimings::Preprocess] =
                std::chrono::duration<double, std::milli>(Clock::now() - decoded).count();
            prepared_queue_.Push(std::move(prepared));
        } catch (const std::exception &error) {
            performance_stats_.Failed();
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "Image preparation failed: %s", error.what());
        }
        frame.value.reset();
    }
}

void VisionNode::DetectionLoop() {
    LatestFrameQueue<PreparedFrame>::Frame frame;
    while (prepared_queue_.Wait(frame)) {
        try {
            frame.value.timings.ms[VisionFrameTimings::Schedule] +=
                std::chrono::duration<double, std::milli>(DetectionQueue::Clock::now() - frame.received).count();
            ProcessColorFrame(frame.value);
        } catch (const std::exception &error) {
            performance_stats_.Failed();
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "Detection frame failed: %s", error.what());
        }
    }
}

void VisionNode::ProcessColorFrame(PreparedFrame &frame) {
    using Clock = std::chrono::steady_clock;
    const auto start = frame.start;
    auto &timings = frame.timings;
    const double timestamp = frame.header.stamp.sec + frame.header.stamp.nanosec * 1e-9;
    UpdateActiveCameraImageSize(frame.color.cols, frame.color.rows);
    if (!EnsureIntrinsicsReady()) {
        performance_stats_.Waiting();
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                             "[vision][intrinsics] dropping color frame while waiting for CameraInfo topic %s",
                             camera_info_topic_.c_str());
        return;
    }
    const auto sync_start = Clock::now();
    auto synced_data = data_syncer_->getSyncedDataBlock(
        ColorDataBlock(frame.color, timestamp), std::min(.04, max_ball_camera_pose_age_));
    const auto sync_end = Clock::now();
    timings.ms[VisionFrameTimings::Sync] = std::chrono::duration<double, std::milli>(sync_end - sync_start).count();
    vision_interface::msg::Detections detection_msg;
    detection_msg.header = frame.header;
    ProcessData(synced_data, detection_msg, timings, frame.input);
    const auto end = Clock::now();
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000,
                         "[Detection] frame=%llu raw=%zu projected=%zu callback_ms=%.1f",
                         static_cast<unsigned long long>(timings.publication), timings.objects,
                         detection_msg.detected_objects.size(),
                         std::chrono::duration<double, std::milli>(end - start).count());
    const auto logged = Clock::now();
    timings.ms[VisionFrameTimings::Log] = std::chrono::duration<double, std::milli>(logged - end).count();
    timings.ms[VisionFrameTimings::Total] = std::chrono::duration<double, std::milli>(logged - start).count();
    performance_stats_.Add(timings);
}

void VisionNode::LogPerformance() {
    const auto stats = performance_stats_.Take();
    const auto counts = detection_queue_.TakeCounts();
    const auto prepared = prepared_queue_.TakeCounts();
    const double denominator = stats.frames > 0 ? static_cast<double>(stats.frames) : 1.0;
    constexpr const char *names[] = {"image_ms", "sync_ms", "pre_ms", "infer_transfer_ms", "post_ms",
        "result_ms", "publish_ms", "aux_ms", "log_ms", "schedule_ms", "total_ms"};
    std::ostringstream log;
    log << std::fixed << std::setprecision(3)
        << "[Vision Perf] window_s=" << stats.seconds
        << " fps=" << (stats.seconds > 0 ? stats.published / stats.seconds : 0)
        << " published=" << stats.published << " samples=" << stats.frames << " received=" << counts.received
        << " superseded=" << counts.superseded + prepared.superseded << " failed=" << stats.failed
        << " waiting=" << stats.waiting << " raw_superseded=" << counts.superseded
        << " prepared_superseded=" << prepared.superseded;
    for (size_t i = 0; i < VisionFrameTimings::StageCount; ++i) {
        log << " avg_" << names[i] << "=" << stats.sum_ms[i] / denominator;
    }
    log << " avg_input_age_ms=";
    if (stats.input_age_samples) log << stats.input_age_ms / stats.input_age_samples;
    else log << "n/a";
    log << " avg_publish_age_ms=";
    if (stats.publish_age_samples) log << stats.publish_age_ms / stats.publish_age_samples;
    else log << "n/a";
    log << " age_samples=" << stats.input_age_samples << "/" << stats.publish_age_samples << '\n';
    const auto forward_counts = forward_queue_.TakeCounts();
    const auto line_counts = line_queue_.TakeCounts();
    const double seconds = stats.seconds > 0 ? stats.seconds : 1.;
    log << "[Camera Perf] transport=" << camera_transport_
        << " input_fps=" << counts.received / seconds
        << " forward_limit_hz=" << forward_fps_
        << " forwarded_fps=" << forwarded_.exchange(0) / seconds
        << " forward_superseded=" << forward_counts.superseded
        << " line_fps=" << line_frames_.exchange(0) / seconds
        << " line_segments=" << line_segments_.exchange(0)
        << " line_pose_rejected=" << line_pose_rejected_.exchange(0)
        << " line_superseded=" << line_counts.superseded
        << " timestamp_rejected=" << timestamp_rejected_.exchange(0);
    if (tcp_camera_) {
        const auto tcp = tcp_camera_->GetStats();
        log << " tcp_rx_fps=" << (tcp.frames - last_tcp_frames_) / seconds
            << " connections=" << tcp.connections << " receive_errors=" << tcp.errors;
        last_tcp_frames_ = tcp.frames;
    }
    log << '\n';
    std::cout << log.str() << std::flush;
}

void VisionNode::ProcessFieldLines(const LineFrame& frame) {
    const cv::Mat transform = frame.eye_to_base.toCVMat();
    field_lines::Camera camera;
    for (int i = 0; i < 3; ++i) {
        camera.origin[i] = transform.at<float>(i, 3);
        for (int j = 0; j < 3; ++j) camera.rotation(i, j) = transform.at<float>(i, j);
    }
    camera.ray = [&](const field_lines::Point& uv) {
        const auto p = frame.intrinsics.BackProject({uv.x(), uv.y()});
        return Eigen::Vector3f(p.x, p.y, p.z);
    };
    camera.pixel = [&](const Eigen::Vector3f& p) {
        const auto uv = frame.intrinsics.Project({p.x(), p.y(), p.z()});
        return field_lines::Point(uv.x, uv.y);
    };

    // Never paint over the shared detector/logging image.
    cv::Mat image = frame.color;
    if (!frame.obstacles.empty()) {
        image = frame.color.clone();
        for (const auto& box : frame.obstacles) cv::rectangle(image, box, cv::Scalar(), cv::FILLED);
    }
    const auto lines = field_lines::extract({image.data, image.cols, image.rows, image.step[0]},
                                            camera, line_parameters_);
    vision_interface::msg::LineSegments msg;
    msg.header = frame.header;
    for (const auto& line : lines) {
        for (const auto& end : {line.first, line.last}) {
            msg.coordinates.push_back(end.ground.x());
            msg.coordinates.push_back(end.ground.y());
            msg.coordinates_uv.push_back(end.pixel.x());
            msg.coordinates_uv.push_back(end.pixel.y());
        }
    }
    field_line_pub_->publish(msg);
    ++line_frames_;
    line_segments_ += lines.size();
    if (show_seg_) {
        cv::Mat preview = frame.color.clone();
        for (const auto& line : lines) {
            const auto& a = line.first.pixel;
            const auto& b = line.last.pixel;
            cv::line(preview, cv::Point(cvRound(a.x()), cvRound(a.y())), cv::Point(cvRound(b.x()), cvRound(b.y())),
                     cv::Scalar(0, 100, 255), 2, cv::LINE_AA);
        }
        // GTK requires both windows to be serviced by the same thread.
        if (show_det_) {
            std::lock_guard<std::mutex> guard(preview_mutex_);
            line_preview_ = std::move(preview);
        } else {
            cv::imshow("Field lines", preview);
            cv::waitKey(1);
        }
    }
}

void VisionNode::DepthCallback(const sensor_msgs::msg::Image::ConstSharedPtr &msg) {
    // cv_bridge::CvImagePtr cv_ptr;
    cv::Mat img;
    try {
        // TODO(SS): check if the image is 16-bit for zed camera
        // cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::TYPE_16UC1);
        img = toCVMat(*msg);
    } catch (std::exception &e) {
        std::cerr << "cv_bridge exception " << e.what() << std::endl;
        return;
    }

    if (img.empty()) {
        std::cerr << "empty image recevied." << std::endl;
        return;
    }

    // Check if the image is indeed 16-bit
    if (img.depth() != CV_16U && img.depth() != CV_32F) {
        std::cerr << "image is either 16u or 32f." << std::endl;
        return;
    }

    double timestamp = msg->header.stamp.sec + static_cast<double>(msg->header.stamp.nanosec) * 1e-9;
    data_syncer_->AddDepth(DepthDataBlock(img, timestamp));
}

void VisionNode::PoseTFCallBack(const geometry_msgs::msg::TransformStamped::SharedPtr msg) {
    double timestamp = msg->header.stamp.sec + static_cast<double>(msg->header.stamp.nanosec) * 1e-9;
    const PoseDataBlock pose_data(Pose(*msg), timestamp);
    data_syncer_->AddPose(pose_data);
}

void VisionNode::PoseCallBack(const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
    PoseDataBlock sample;
    if (!msg || !DecodeStampedHeadPose(*msg, sample)) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "[head_pose] invalid stamped pose rejected");
        return;
    }
    const double age = get_clock()->now().seconds() - sample.timestamp;
    if (age < -0.05 || age > 1.) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "[head_pose] source age %.1f ms rejected", age*1000.);
        return;
    }
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
        "[head_pose] source=head_pose_stamped source_stamp=%.6f age_ms=%.1f frame=%s "
        "position=(%.4f,%.4f,%.4f) quaternion=(%.5f,%.5f,%.5f,%.5f)",
        sample.timestamp, age*1000., msg->header.frame_id.c_str(),
        msg->pose.position.x,msg->pose.position.y,msg->pose.position.z,
        msg->pose.orientation.x,msg->pose.orientation.y,msg->pose.orientation.z,msg->pose.orientation.w);
    data_syncer_->AddPose(sample);

    if (!offline_mode_) {
        auto tf_msg = sample.data.toRosTFMsg();
        tf_msg.header.stamp = msg->header.stamp;

        pose_tf_pub_->publish(tf_msg);
    }
}

void VisionNode::MotionPoseCallback(const booster_msgs::msg::RpcRespMsg::SharedPtr msg) {
    try {
        PoseDataBlock sample;
        std::string runtime;
        int64_t source_ns = 0;
        if (!msg || !DecodeMotionHeadPose(msg->body, sample, runtime, &source_ns)) return;
        const double age = get_clock()->now().seconds()-sample.timestamp;
        if (age < -.05 || age > 1.) return;
        if (runtime != pose_runtime_) {
            data_syncer_->ResetPose();
            pose_runtime_ = runtime;
        }
        data_syncer_->AddPose(sample);
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
            "[head_pose] source=bhuman stamp=%.6f age_ms=%.1f height=%.3f runtime=%s",
            sample.timestamp, age*1000., sample.data.getTranslationVec()[2], runtime.c_str());
        if (pose_tf_pub_) {
            auto tf = sample.data.toRosTFMsg();
            tf.header.stamp = rclcpp::Time(source_ns, RCL_ROS_TIME);
            tf.header.frame_id = "bhuman_ground";
            tf.child_frame_id = "aahead_pitch_link";
            pose_tf_pub_->publish(tf);
        }
    } catch (const std::exception &e) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "[head_pose] invalid motion snapshot: %s", e.what());
    }
}

void VisionNode::CalParamCallback(const vision_interface::msg::CalParam::SharedPtr msg) {
    float pitch_comp = msg->pitch_compensation;
    float yaw_comp = msg->yaw_compensation;
    float z_comp = msg->z_compensation;
    std::unique_lock<std::shared_mutex> lock(intrinsics_mutex_);
    p_headprime2head_ = Pose(0, 0, z_comp, 0, pitch_comp * M_PI / 180, yaw_comp * M_PI / 180);
}

} // namespace booster_vision
