#pragma once

#include <Eigen/Core>
#include <robocup_common/time.hpp>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

namespace ball_state_estimator {
struct Vec2 {
    double x = 0., y = 0.;
    double norm() const;
};
struct BallPhysics {
    static constexpr double MAX_BALL_SPEED = 35.; // BHuman K1 ballSpeedUpperBound, m/s
    static void clampVelocity(double &vx, double &vy);
    static void propagateWithSpeedFriction(double &px, double &py, double &vx, double &vy, double dt,
                                           double friction, double speedFactor);
    static Vec2 getEndPositionWithSpeedFriction(double px, double py, double vx, double vy, double friction,
                                                double speedFactor);
};

// Cache one prediction per frame before team fusion. Integrate only as far as
// the lost-ball handler or goalkeeper needs.
class BallTrajectory {
  public:
    void reset(Vec2 position, Vec2 velocity, Vec2 halfField, double friction, double stepSeconds, int count);
    void clear();
    int size() const { return count_; }
    std::optional<int> startIndex(double ageMs, double stepMs, double maxAgeMs) const;
    Vec2 sample(int index);

  private:
    Vec2 position_, velocity_, halfField_;
    double friction_ = 0., stepSeconds_ = 0.;
    int count_ = 0;
    std::vector<Vec2> samples_;
};

// BHuman Default/K1 defaults converted from mm to metres. Noise values are
// standard deviations (not variances); odometry deviations are relative errors.
struct Parameters {
    double positionDeviation = .0001, velocityDeviation = .001;
    double odometryTranslationDeviation = .5, odometryRotationDeviation = .5;
    double initialWeight = .1, friction = -.30, minSpeed = .08, maxSpeed = 35.;
    double previousPerceptTimeout = .7, resetTimeout = 4., perceptBufferTimeout = .6;
    int rollingMeasurements = 8, maxHypotheses = 10, nearCount = 2, farCount = 1;
    double nearDistance = .4, farDistance = .8, farThreshold = 1.337;
    // Integration limits, not BHuman model parameters.
    double maxObservationAge = 1., maxOdomLookupAge = .05, logInterval = 1.;
    void validate() const;
};
struct OdomPose {
    double x = 0., y = 0., yaw = 0.;
};
struct FootSample {
    Eigen::Vector2d left, right; // K1 sole centre plus the B-Human foot offset
    double time = 0.;
};
struct Estimate {
    bool valid = false, rolling = false;
    Eigen::Vector2d position = Eigen::Vector2d::Zero(), velocity = Eigen::Vector2d::Zero();
    Eigen::Matrix2d covariance = Eigen::Matrix2d::Identity();
    double time = 0., lastSeen = 0.;
};
// The detector, estimator and obstacle consumers must share the same
// capture ordering. Queue latency never renews an old observation.
inline const char* captureRejection(int64_t stamp,int64_t last,int64_t now,double maxAge) {
    if (stamp<=0 || stamp>now) return "invalid_capture_time";
    if (stamp<=last) return "duplicate_or_out_of_order";
    if (robocup_common::time::nanosecondsBetween(now, stamp)>maxAge) return "stale_capture";
    return nullptr;
}
// nullptr means usable. Track freshness is measured from the actual percept.
const char *controlRejection(const Estimate &estimate, double now, const Parameters &parameters);

// Local robot-frame hypotheses are advanced with camera-time odometry. Global
// localization never enters the filter. Read-only estimates can be propagated
// to publication time without consuming the next delayed camera measurement.
class BallStateEstimator {
  public:
    explicit BallStateEstimator(const Parameters &parameters = {});
    bool observe(const Eigen::Vector2d &position, const Eigen::Matrix2d &covariance, double time,
                 const OdomPose &odometry, bool acceptImmediately = false,
                 const std::optional<FootSample> &feet = {}, bool guessed = false, bool kicking = false);
    void miss(double time, const OdomPose &odometry, const std::optional<FootSample> &feet = {});
    Estimate estimate(double time, const OdomPose &odometry) const;
    void reset();
    const Parameters &parameters() const { return parameters_; }
    const std::string &reason() const { return reason_; }
    size_t stationaryCount() const { return stationary_.size(); }
    size_t rollingCount() const { return rolling_.size(); }
    uint64_t accepted = 0, rejected = 0, contacts = 0;

  private:
    struct Hypothesis {
        Eigen::Vector4d x = Eigen::Vector4d::Zero();
        Eigen::Matrix4d p = Eigen::Matrix4d::Zero();
        int measurements = 0;
        double nll = 0., score = 0.;
        Eigen::Vector2d lastPosition = Eigen::Vector2d::Zero();
        bool rolling = false;
    };
    struct Percept {
        Eigen::Vector2d position;
        Eigen::Matrix2d covariance;
        double time;
    };
    void advance(double time, const OdomPose &odometry, double processNoiseScale = 1.);
    void integrateFeet(double frameTime, const std::optional<FootSample> &feet);
    void correct(const Percept &percept);
    void selectBest();
    bool verifyGuessedBall(const Percept &observation) const;
    Parameters parameters_;
    std::vector<Hypothesis> stationary_, rolling_;
    std::deque<Percept> seen_;
    std::deque<Percept> candidates_;
    Percept lastPercept_{};
    Hypothesis best_;
    bool valid_ = false, initialized_ = false, hasLastPercept_ = false;
    double time_ = 0., lastSeen_ = 0., lastInputTime_ = 0.;
    double lastKick_ = 0.;
    OdomPose odometry_;
    std::optional<FootSample> previousFeet_;
    std::string reason_ = "uninitialized";
};
} // namespace ball_state_estimator
