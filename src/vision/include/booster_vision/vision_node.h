#pragma once

#include <memory>
#include <map>
#include <string>
#include <chrono>
#include <cstdint>
#include <shared_mutex>
#include <vector>
#include <thread>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <image_transport/image_transport.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <booster_msgs/msg/rpc_resp_msg.hpp>
#include "vision_interface/msg/detections.hpp"

#include "vision_interface/msg/line_segments.hpp"
#include "vision_interface/msg/cal_param.hpp"
#include "vision_interface/msg/ball.hpp"

#include <yaml-cpp/yaml.h>

#include "booster_vision/base/intrin.h"
#include "booster_vision/base/pose.h"
#include "booster_vision/base/latest_frame_queue.hpp"
#include "booster_vision/base/performance_stats.hpp"
#include "booster_vision/tcp_camera.hpp"
#include "booster_vision/field_lines.hpp"

#include "booster_vision/color_classifier.hpp"

namespace booster_vision {

class DataLogger;
class DataSyncer;
class PoseEstimator;
class YoloV8Detector;
class YoloV8Segmentor;
class SyncedDataBlock;

class VisionNode : public rclcpp::Node {
public:
    VisionNode(const std::string &node_name);
    ~VisionNode() override;

    void Init(const std::string &cfg_template_path, const std::string &cfg_path);
    void StopDetection();
    void ColorCallback(const sensor_msgs::msg::Image::ConstSharedPtr &msg);
    void CameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
    void FieldLineCallback(const sensor_msgs::msg::Image::ConstSharedPtr &msg);
    void DepthCallback(const sensor_msgs::msg::Image::ConstSharedPtr &msg);
    void PoseTFCallBack(const geometry_msgs::msg::TransformStamped::SharedPtr msg);
    void PoseCallBack(const geometry_msgs::msg::PoseStamped::SharedPtr msg);
    void MotionPoseCallback(const booster_msgs::msg::RpcRespMsg::SharedPtr msg);
    void CalParamCallback(const vision_interface::msg::CalParam::SharedPtr msg);
    void ProcessFieldLines(SyncedDataBlock &synced_data, vision_interface::msg::LineSegments &field_line_segs_msg);

private:
    using DetectionQueue = LatestFrameQueue<sensor_msgs::msg::Image::ConstSharedPtr>;
    void DetectionLoop();
    void ProcessColorFrame(const DetectionQueue::Frame &frame);
    void ProcessData(SyncedDataBlock &synced_data, vision_interface::msg::Detections &detections,
                     VisionFrameTimings &timings);
    void LogPerformance();
    void TcpFrame(TcpCameraReceiver::Frame &&frame);
    void ForwardLoop();
    void FieldLineLoop();

    std::string camera_transport_{"topic"};
    std::string pose_source_{"head_pose_stamped"}, pose_runtime_;
    rclcpp::Subscription<booster_msgs::msg::RpcRespMsg>::SharedPtr motion_pose_sub_;
    std::string tcp_host_{"192.168.127.10"};
    int tcp_port_ = 7654;
    std::string tcp_frame_id_{"head_color_optical_frame"};
    std::string forward_topic_{"/booster_vision/rgb"};
    double forward_fps_ = 20.0;
    DetectionQueue::Clock::duration forward_period_{};
    std::unique_ptr<TcpCameraReceiver> tcp_camera_;
    uint64_t tcp_calibration_connection_ = 0;
    uint64_t last_tcp_frames_ = 0;
    std::atomic<uint64_t> timestamp_rejected_{0}, forwarded_{0};
    std::atomic<uint64_t> line_frames_{0}, line_segments_{0};
    FieldLineParameters field_line_parameters_;
    DetectionQueue forward_queue_, line_queue_;
    std::thread forward_thread_, line_thread_;
    std::mutex forward_info_mutex_;
    sensor_msgs::msg::CameraInfo::SharedPtr forward_info_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr rgb_pub_;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr rgb_info_pub_;

    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr ball_tracking_diagnostics_;
    double max_ball_camera_pose_age_ = 0.04;
    uint64_t ball_pose_time_rejected_ = 0;
    DetectionQueue detection_queue_;
    std::thread detection_thread_;
    VisionPerformanceStats performance_stats_;
    rclcpp::TimerBase::SharedPtr performance_timer_;
    rclcpp::CallbackGroup::SharedPtr performance_callback_group_;
    uint64_t detection_publications_ = 0;
    std::chrono::steady_clock::time_point last_detection_publication_;

    enum class IntrinsicsSource {
        kWaiting,
        kYamlFallback,
        kTopic,
        kTcp,
    };

    bool EnsureIntrinsicsReady();
    void ActivateYamlIntrinsicsIfTimedOut();
    void ApplyRuntimeIntrinsics(const Intrinsics &intrinsics, IntrinsicsSource source,
                                uint32_t image_width = 0, uint32_t image_height = 0);
    void UpdateActiveCameraImageSize(uint32_t image_width, uint32_t image_height);
    void UpdatePoseEstimatorIntrinsicsLocked();

    bool use_depth_ = false;
    bool show_det_ = false;
    bool detection_window_initialized_ = false;
    bool show_seg_ = false;
    bool save_data_ = false;
    bool save_depth_ = false;
    bool offline_mode_ = false;
    std::string detection_model_path;

    int save_cnt_ = 0;
    int save_every_n_frame_ = 0;

    std::string camera_type_;
    std::string img_log_path_;

    Intrinsics intr_;
    Intrinsics yaml_intr_;
    IntrinsicsSource intrinsics_source_{IntrinsicsSource::kWaiting};
    std::string camera_info_topic_{"/boostercamera/head/rgb/camera_info"};
    double intrinsics_wait_timeout_sec_{3.0};
    uint32_t active_camera_image_width_{0};
    uint32_t active_camera_image_height_{0};
    uint32_t camera_info_width_{0};
    uint32_t camera_info_height_{0};
    std::chrono::steady_clock::time_point intrinsics_wait_start_;
    mutable std::shared_mutex intrinsics_mutex_;
    rclcpp::TimerBase::SharedPtr intrinsics_fallback_timer_;
    Pose p_eye2head_;
    Pose p_headprime2head_;
    Pose p_previous_head2base_;
    float z_compensation_ = 0;
    int line_segment_area_threshold_ = 10; // threshold for line segment detection

    // post processing
    bool enable_post_process_ = false;
    bool single_ball_assumption_ = false;
    std::vector<std::string> classnames_;
    // std::vector<float> duration_list_;
    // std::vector<std::string> duration_name_list_;
    std::map<std::string, float> confidence_map_;
    // std::string profiler_log_path_;
    // bool first_write_profiler_log_ = true;


    std::shared_ptr<rclcpp::Node> nh_;
    rclcpp::Publisher<vision_interface::msg::Detections>::SharedPtr detection_pub_;
    rclcpp::Publisher<vision_interface::msg::LineSegments>::SharedPtr field_line_pub_;
    rclcpp::Publisher<vision_interface::msg::Ball>::SharedPtr ball_pub_;

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr detection_img_pub_;

    rclcpp::Publisher<geometry_msgs::msg::TransformStamped>::SharedPtr pose_tf_pub_;
    rclcpp::Subscription<geometry_msgs::msg::TransformStamped>::SharedPtr pose_tf_sub_;

    std::shared_ptr<image_transport::ImageTransport> it_;
    image_transport::Subscriber color_sub_;
    image_transport::Subscriber depth_sub_;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
    rclcpp::Subscription<vision_interface::msg::CalParam>::SharedPtr calParam_sub_; // Sub for calibration params

    rclcpp::CallbackGroup::SharedPtr callback_group_sub_1_;
    rclcpp::CallbackGroup::SharedPtr callback_group_sub_3_;
    rclcpp::CallbackGroup::SharedPtr callback_group_sub_4_;

    std::shared_ptr<ColorClassifier> color_classifier_;

    std::shared_ptr<DataLogger> data_logger_;
    std::shared_ptr<DataSyncer> data_syncer_;
    std::shared_ptr<DataSyncer> line_data_syncer_;
    std::shared_ptr<YoloV8Detector> detector_;
    std::shared_ptr<YoloV8Segmentor> segmentor_;
    std::shared_ptr<PoseEstimator> pose_estimator_;
    std::map<std::string, std::shared_ptr<PoseEstimator>> pose_estimator_map_;
};

} // namespace booster_vision
