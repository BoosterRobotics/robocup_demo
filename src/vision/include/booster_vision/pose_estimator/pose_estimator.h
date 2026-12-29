#pragma once

#include <memory>
#include <array>

#include <yaml-cpp/yaml.h>
#include <opencv2/opencv.hpp>

#include "booster_vision/base/intrin.h"
#include "booster_vision/base/pose.h"
#include "booster_vision/model//detector.h"

namespace booster_vision {

class PoseEstimator {
public:
    using Ptr = std::shared_ptr<PoseEstimator>;
    PoseEstimator(const Intrinsics &intr) :
        intr_(intr) {
    }
    ~PoseEstimator() = default;

    virtual void Init(const YAML::Node &node){};

    // CameraInfo may arrive after the estimator objects have been created.
    void SetIntrinsics(const Intrinsics &intr) { intr_ = intr; }

    virtual Pose EstimateByColor(const Pose &p_eye2base, const DetectionRes &detection, const cv::Mat &rgb);
    virtual Pose EstimateByDepth(const Pose &p_eye2base, const DetectionRes &detection, const cv::Mat &rgb, const cv::Mat &depth);

    bool use_depth_ = false;
protected:
    Intrinsics intr_;
};

class BallPoseEstimator : public PoseEstimator {
public:
    BallPoseEstimator(const Intrinsics &intr) :
        PoseEstimator(intr) {
    }
    ~BallPoseEstimator() = default;
    struct ProjectionInfo {
        std::array<double, 4> covariance{}, covarianceStand{};
        cv::Point2f center;
        float expectedRadius = 0.f, observedRadius = 0.f;
        std::string reason = "uninitialized";
        uint64_t accepted = 0, rejected = 0;
    };
    const ProjectionInfo &projectionInfo() const { return projection_info_; }

    void Init(const YAML::Node &node) override;
    Pose EstimateByColor(const Pose &p_eye2base, const DetectionRes &detection, const cv::Mat &rgb) override;
    Pose EstimateByDepth(const Pose &p_eye2base, const DetectionRes &detection, const cv::Mat &rgb, const cv::Mat &depth) override;

private:
    Pose EstimateByColorWithoutCompensation(const Pose &p_eye2base,
                                            const DetectionRes &detection) const;
    Pose ApplyXYCompensation(const Pose &pose) const;

    mutable ProjectionInfo projection_info_;
    mutable cv::Size image_size_;
    float radiusFactor_ = .5f, radiusOffset_ = 2.f;
    cv::Vec2f rotationDeviation_{.02f, .06f}, rotationDeviationStand_{.02f, .04f};
    float radius_;
    float downsample_leaf_size_;
    float cluster_distance_threshold_;
    float fitting_distance_threshold_;
    float filter_distance_;
    float x_compensation_ = 0.0f;
    float y_compensation_ = 0.0f;
    int minimum_cluster_size_;
    bool check_ball_height_;
};

class HumanLikePoseEstimator : public PoseEstimator {
public:
    HumanLikePoseEstimator(const Intrinsics &intr) :
        PoseEstimator(intr) {
    }
    ~HumanLikePoseEstimator() = default;

    void Init(const YAML::Node &node) override;
    Pose EstimateByColor(const Pose &p_eye2base, const DetectionRes &detection, const cv::Mat &rgb) override;
    Pose EstimateByDepth(const Pose &p_eye2base, const DetectionRes &detection, const cv::Mat &rgb, const cv::Mat &depth) override;

private:
    float downsample_leaf_size_;
    float statistic_outlier_multiplier_;
    float fitting_distance_threshold_;
};

class FieldMarkerPoseEstimator : public PoseEstimator {
public:
    FieldMarkerPoseEstimator(const Intrinsics &intr) :
        PoseEstimator(intr) {
    }
    ~FieldMarkerPoseEstimator() = default;

    void Init(const YAML::Node &node) override;
    Pose EstimateByColor(const Pose &p_eye2base, const DetectionRes &detection, const cv::Mat &rgb) override;

private:
    bool refine_;
};

cv::Point3f CalculatePositionByIntersection(const Pose &p_eye2base,
                                            const cv::Point2f target_uv,
                                            const Intrinsics &intr);
cv::Point3f CalculatePositionByIntersection(const Pose &p_eye2base,
                                            const cv::Point2f target_uv,
                                            const Intrinsics &intr,
                                            float plane_z);
bool TryCalculatePositionByIntersection(const Pose &p_eye2base,
                                        const cv::Point2f target_uv,
                                        const Intrinsics &intr,
                                        float plane_z,
                                        cv::Point3f &position);

struct FieldLineSegment {
    std::vector<cv::Point> contour_2d_points;
    std::vector<cv::Point3f> contour_3d_points;
    std::vector<cv::Point3f> line_model;
    std::vector<cv::Point2f> end_points_2d;
    std::vector<cv::Point3f> end_points_3d;
    unsigned int inlier_count;
    float accu_distance;
    double area;
};

std::vector<FieldLineSegment> FitFieldLineSegments(const Pose &p_eye2base,
                                                   const Intrinsics &intr,
                                                   const std::vector<std::vector<cv::Point>> &contours,
                                                   const int &line_segment_area_threshold);
cv::Mat DrawFieldLineSegments(cv::Mat &img, const std::vector<FieldLineSegment> &segs);

} // namespace booster_vision
