#pragma once
#include <Eigen/Core>
#include <array>
#include <vector>

namespace field_localization {
using Pose = Eigen::Vector3d; // metres and radians
using Point = Eigen::Vector2d;
struct Segment { Point a, b; };
struct Landmark { Point point; int kind; double confidence = 100.; };

struct FrameContext {
    double stamp; // image capture seconds
    double circleRadius;
    bool standing;
    bool ownHalfRequired;
};

Pose compose(const Pose& a, const Pose& b);
Pose relative(const Pose& from, const Pose& to);
bool conflictingDiameter(size_t crosses, double separation, double radius);

// One LT+A request needs mutually consistent poses from separate images.
class EntryPoseConfirmation {
public:
    void start(double requestTime) { after_ = requestTime; last_ = -1.; }
    bool observe(double stamp, const Pose& field, const Pose& odom);
private:
    double after_ = -1., last_ = -1.;
    Pose field_ = Pose::Zero(), odom_ = Pose::Zero();
};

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
    bool landmark(const Landmark& observation, const std::vector<Landmark>& map, bool standing = true);
    bool line(const Segment& observation, const std::vector<Segment>& map, bool standing = true);
    double innovation() const { return innovation_; }
private:
    bool update(const Point& observed, const Point& mapPoint, int lineAxis, const Eigen::Matrix2d& noise);
    Pose mean_ = Pose::Zero(), odom_ = Pose::Zero();
    Eigen::Matrix3d covariance_ = Eigen::Matrix3d::Identity();
    double innovation_ = 0.;
    bool initialized_ = false;
};

// Maintain several UKF hypotheses about the entry seed. Verify associations
// independently and switch only on sustained evidence to avoid a pose jump
// at a single ambiguous marking. Repeated centre-circle diameters provide
// an independent pose when the field side or prior heading resolves the mirror.
class FieldPoseTracker {
public:
    void clear() { initialized_ = false; }
    bool initialized() const { return initialized_; }
    void seed(const Pose& field, const Pose& odom);
    bool predict(const Pose& odom);
    Pose poseAt(const Pose& odom) const { return candidates_[best_].filter.poseAt(odom); }
    const Eigen::Matrix3d& covariance() const { return candidates_[best_].filter.covariance(); }
    int observe(const std::vector<Segment>& lines, const std::vector<Landmark>& landmarks,
                const std::vector<Segment>& mapLines, const std::vector<Landmark>& mapLandmarks,
                double halfLength, double halfWidth, const FrameContext& frame);
    bool poorQuality(double now) const;
    double registrationRate() const { return registrationRate_; }
    bool conflictingCrosses() const { return conflictingCrosses_; }
    bool recovered() const { return recovered_; }
private:
    struct Candidate { PoseUkf filter; double score = 0.; int consecutive = 0; };
    void seedAlternatives(const Pose& field, double positionOffset, double headingOffset);
    bool observeDiameter(const std::vector<Landmark>& landmarks, const FrameContext& frame,
                         double halfLength, double halfWidth);
    std::array<Candidate, 7> candidates_{};
    Pose odom_ = Pose::Zero();
    size_t best_ = 0;
    size_t diameterCandidate_ = candidates_.size();
    unsigned unsupportedFrames_ = 0;
    Pose diameterPose_ = Pose::Zero(), diameterOdom_ = Pose::Zero();
    double diameterStart_ = -1., diameterStamp_ = -1.;
    unsigned diameterFrames_ = 0, diameterRegistrations_ = 0;
    bool conflictingCrosses_ = false, recovered_ = false;
    double lastSupport_ = -1., registrationRate_ = 0.;
    bool initialized_ = false;
};
}
