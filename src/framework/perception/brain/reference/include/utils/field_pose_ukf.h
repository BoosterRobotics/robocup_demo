#pragma once
#include <Eigen/Core>
#include <array>
#include <vector>

namespace field_localization {
using Pose = Eigen::Vector3d; // metres and radians
using Point = Eigen::Vector2d;
struct Segment { Point a, b; };
struct Landmark { Point point; int kind; };

Pose compose(const Pose& a, const Pose& b);
Pose relative(const Pose& from, const Pose& to);

// B-Human-style pose hypothesis: odometry prediction, map registration, then
// a sigma-point update using either a landmark or line distance and heading.
class PoseUkf {
public:
    void seed(const Pose& field, const Pose& odom);
    void clear() { initialized_ = false; }
    bool initialized() const { return initialized_; }
    Pose poseAt(const Pose& odom) const;
    const Eigen::Matrix3d& covariance() const { return covariance_; }
    bool predict(const Pose& odom);
    bool landmark(const Landmark& observation, const std::vector<Landmark>& map, std::vector<bool>& used);
    // Return the constrained position axis as a bit mask, or zero if rejected.
    unsigned line(const Segment& observation, const std::vector<Segment>& map,
                  std::vector<bool>& used, double circleDiameter);
    double innovation() const { return innovation_; }
private:
    bool update(const Point& observed, const Point& mapPoint, int lineAxis, double lineLength = 0.);
    Pose mean_ = Pose::Zero(), odom_ = Pose::Zero();
    Eigen::Matrix3d covariance_ = Eigen::Matrix3d::Identity();
    double innovation_ = 0.;
    bool initialized_ = false;
};

// Maintain several UKF hypotheses about the entry seed. Verify associations
// independently and switch only on sustained evidence to avoid a pose jump
// at a single ambiguous marking. Restrict recovery to the vicinity of the
// current pose; field markings alone cannot resolve its 180-degree symmetry.
class FieldPoseTracker {
public:
    void clear() { initialized_ = false; }
    bool initialized() const { return initialized_; }
    void seed(const Pose& field, const Pose& odom);
    bool predict(const Pose& odom);
    Pose poseAt(const Pose& odom) const { return candidates_[best_].filter.poseAt(odom); }
    // Row-major covariance of the selected pose, plus whether another
    // supported mode has a comparable score but disagrees geometrically.
    bool diagnostics(double* covariance, bool& ambiguous) const;
    int observe(const std::vector<Segment>& lines, const std::vector<Landmark>& landmarks,
                const std::vector<Segment>& mapLines, const std::vector<Landmark>& mapLandmarks,
                double halfLength, double halfWidth, double exposure = 0.);
private:
    struct Candidate {
        PoseUkf filter;
        double score = 0.;
        int consecutive = 0;
        unsigned geometryHistory = 0; // last eight updates with independent constraints
    };
    // ROS lines and landmarks can arrive in separate callbacks for one image.
    // Geometry alone cannot distinguish a short bad view from a new pose.
    struct Challenge {
        size_t index = 0;
        unsigned views = 0;
        double first = 0., last = 0.;
        Pose startOdom = Pose::Zero();
    } challenge_;
    bool confirm(size_t index, double exposure, double shift);
    double lastCorrection_ = 0.;
    double lastExposure_ = 0.;
    void seedAlternatives(const Pose& field, double positionOffset, double headingOffset);
    std::array<Candidate, 7> candidates_{};
    Pose odom_ = Pose::Zero();
    size_t best_ = 0;
    unsigned unsupportedFrames_ = 0;
    bool initialized_ = false;
};
}
