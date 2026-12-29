// Adapted from B-Human Code Release 2026 BallStateEstimator, BallPerceptFilter
// and BallStateEstimateFilters. Copyright (c) B-Human. See LICENSE.bhuman.
#include "ball_state_estimator.h"
#include <robocup_common/ball_rolling.hpp>
#include <robocup_common/frame2d.hpp>
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ball_state_estimator {
namespace {
Eigen::Matrix2d rotation(double angle) {
    return robocup_common::frame2d::rotationMatrix(angle);
}
double normalized(double angle) {
    return std::remainder(angle, 2. * std::acos(-1.));
}
bool finite(const OdomPose &p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.yaw);
}
bool validCovariance(const Eigen::Matrix2d &p) {
    return p.allFinite() && p.isApprox(p.transpose(), 1e-6) && p(0, 0) > 0. && p(1, 1) > 0. &&
           p.determinant() > 1e-20;
}
double weight(double nll, const Eigen::Matrix2d &p) {
    return nll + .5 * std::log(std::max(1e-30, p.determinant()));
}
void propagate(Eigen::Vector2d &position, Eigen::Vector2d &velocity, double dt, double friction) {
    robocup_common::propagateRollingBall(position, velocity, dt, friction, 1e-9);
}
} // namespace

double Vec2::norm() const {
    return std::hypot(x, y);
}
const char *controlRejection(const Estimate &e, double now, const Parameters &p) {
    if (!e.valid || !e.position.allFinite() || !e.velocity.allFinite())
        return "invalid_estimate";
    if (e.lastSeen <= 0. || !(now >= e.lastSeen && now - e.lastSeen < p.maxObservationAge))
        return "observation_age";
    if (!(now >= e.time && now - e.time <= .3))
        return "estimate_age";
    return nullptr;
}

void Parameters::validate() const {
    for (double x :
         {positionDeviation, velocityDeviation, odometryTranslationDeviation, odometryRotationDeviation,
          initialWeight, minSpeed, maxSpeed, previousPerceptTimeout, resetTimeout, perceptBufferTimeout,
          nearDistance, farDistance, farThreshold, maxObservationAge, maxOdomLookupAge, logInterval})
        if (!std::isfinite(x) || x <= 0.)
            throw std::invalid_argument("invalid ball tracking parameter");
    if (!std::isfinite(friction) || friction >= 0. || initialWeight > 1. || minSpeed >= maxSpeed ||
        rollingMeasurements < 2 || maxHypotheses < 2 || maxHypotheses > 100 || nearCount < 1 ||
        farCount < 1 || nearCount > 30 || farCount > 30 || previousPerceptTimeout > resetTimeout ||
        maxObservationAge > resetTimeout)
        throw std::invalid_argument("invalid ball tracking limits");
}
void BallPhysics::clampVelocity(double &vx, double &vy) {
    const double speed = std::hypot(vx, vy);
    if (speed > MAX_BALL_SPEED) {
        vx *= MAX_BALL_SPEED / speed;
        vy *= MAX_BALL_SPEED / speed;
    }
}
void BallPhysics::propagateWithSpeedFriction(double &px, double &py, double &vx, double &vy, double dt,
                                             double friction, double speedFactor) {
    if (!std::isfinite(dt) || dt <= 0.)
        return;
    // Compatibility helper. Production uses BHuman's constant friction (factor=0).
    Eigen::Vector2d p(px, py), v(vx, vy);
    if (speedFactor == 0.)
        propagate(p, v, dt, friction);
    else
        for (double left = dt; left > 1e-9;) {
            const double step = std::min(.01, left);
            propagate(p, v, step, friction * (1. + speedFactor * v.norm()));
            left -= step;
        }
    px = p.x();
    py = p.y();
    vx = v.x();
    vy = v.y();
}
Vec2 BallPhysics::getEndPositionWithSpeedFriction(double px, double py, double vx, double vy, double friction,
                                                  double speedFactor) {
    propagateWithSpeedFriction(px, py, vx, vy, std::hypot(vx, vy) / -friction, friction, speedFactor);
    return {px, py};
}
void BallTrajectory::clear() {
    count_ = 0;
    samples_.clear();
}

void BallTrajectory::reset(Vec2 position, Vec2 velocity, Vec2 halfField, double friction, double stepSeconds, int count) {
    position_ = position;
    velocity_ = velocity;
    halfField_ = halfField;
    friction_ = friction;
    stepSeconds_ = stepSeconds;
    count_ = std::max(1, count);
    samples_.clear();
}

std::optional<int> BallTrajectory::startIndex(double ageMs, double stepMs, double maxAgeMs) const {
    if (!count_ || !std::isfinite(ageMs) || ageMs < 0. || ageMs > std::min(maxAgeMs, stepMs * (count_ - 1)))
        return std::nullopt;
    return std::clamp(static_cast<int>(ageMs / stepMs), 0, count_ - 1);
}

Vec2 BallTrajectory::sample(int index) {
    if (index < 0 || index >= count_) throw std::out_of_range("ball prediction index");
    if (samples_.empty()) samples_.reserve(count_);
    while (static_cast<int>(samples_.size()) <= index) {
        if (!samples_.empty()) {
            if (velocity_.x == 0. && velocity_.y == 0.) return samples_.back();
            BallPhysics::propagateWithSpeedFriction(position_.x, position_.y, velocity_.x, velocity_.y,
                                                    stepSeconds_, friction_, 0.);
        }
        // Clamp only the published position. Integrate the next step from the unclamped position.
        samples_.push_back({std::clamp(position_.x, -halfField_.x, halfField_.x),
                            std::clamp(position_.y, -halfField_.y, halfField_.y)});
    }
    return samples_[index];
}

BallStateEstimator::BallStateEstimator(const Parameters &p) : parameters_(p) {
    p.validate();
}
void BallStateEstimator::reset() {
    stationary_.clear();
    rolling_.clear();
    seen_.clear();
    candidates_.clear();
    previousFeet_.reset();
    valid_ = initialized_ = hasLastPercept_ = false;
    time_ = lastSeen_ = lastInputTime_ = 0.;
    lastKick_ = 0.;
    reason_ = "reset";
}
void BallStateEstimator::advance(double time, const OdomPose &odom, double processNoiseScale) {
    if (!initialized_) {
        time_ = time;
        odometry_ = odom;
        initialized_ = true;
        return;
    }
    const double dt = time - time_;
    const double yaw = normalized(odom.yaw - odometry_.yaw);
    const Eigen::Matrix2d r = rotation(-yaw);
    const Eigen::Vector2d delta =
        rotation(-odometry_.yaw) * Eigen::Vector2d(odom.x - odometry_.x, odom.y - odometry_.y);
    const Eigen::Vector2d translation = -r * delta;
    const Eigen::Vector2d odomVariance = (delta * parameters_.odometryTranslationDeviation).array().square();
    const Eigen::Matrix2d uncertaintyRotation = rotation(-yaw * parameters_.odometryRotationDeviation);
    auto move = [&](Hypothesis &h) {
        Eigen::Matrix4d a = Eigen::Matrix4d::Zero();
        a.topLeftCorner<2, 2>() = a.bottomRightCorner<2, 2>() = r;
        if (h.rolling)
            a.topRightCorner<2, 2>() = r * dt;
        Eigen::Vector2d p = h.x.head<2>(), v = h.x.tail<2>();
        h.lastPosition = p;
        if (h.rolling)
            propagate(p, v, dt, parameters_.friction);
        h.x.head<2>() = r * p + translation;
        h.x.tail<2>() = r * v;
        h.p = (a * h.p * a.transpose()).eval();
        h.p.topLeftCorner<2, 2>().diagonal().array() +=
            parameters_.positionDeviation * parameters_.positionDeviation * processNoiseScale;
        h.p.topLeftCorner<2, 2>().diagonal() +=
            odomVariance + (uncertaintyRotation * h.x.head<2>() - h.x.head<2>()).array().square().matrix();
        if (h.rolling) {
            h.p.bottomRightCorner<2, 2>().diagonal().array() +=
                parameters_.velocityDeviation * parameters_.velocityDeviation * processNoiseScale;
            h.p.bottomRightCorner<2, 2>().diagonal() +=
                (uncertaintyRotation * h.x.tail<2>() - h.x.tail<2>()).array().square().matrix();
        }
    };
    for (auto &h : stationary_)
        move(h);
    for (auto it = rolling_.begin(); it != rolling_.end();) {
        move(*it);
        if (it->x.tail<2>().norm() < parameters_.minSpeed) {
            auto h = *it;
            h.rolling = false;
            h.x.tail<2>().setZero();
            h.p.bottomRows<2>().setZero();
            h.p.rightCols<2>().setZero();
            h.lastPosition = h.x.head<2>();
            stationary_.push_back(h);
            it = rolling_.erase(it);
        } else
            ++it;
    }
    auto movePercept = [&](Percept &p) {
        p.position = r * p.position + translation;
        p.covariance = (r * p.covariance * r.transpose()).eval();
        p.covariance.diagonal() +=
            odomVariance + (uncertaintyRotation * p.position - p.position).array().square().matrix();
    };
    for (auto &p : seen_)
        movePercept(p);
    for (auto &p : candidates_)
        p.position = r * p.position + translation;
    if (hasLastPercept_)
        movePercept(lastPercept_);
    time_ = time;
    odometry_ = odom;
    selectBest();
}

void BallStateEstimator::integrateFeet(double frameTime, const std::optional<FootSample> &feet) {
    const auto previous = previousFeet_;
    previousFeet_ = feet;
    // B-Human BallContactCheckerProvider: check measured feet only after the
    // ball has been unseen for 50 ms, and only while the last track is recent.
    const double age = frameTime - lastSeen_;
    if (!previous || !feet || age < .05 || age > 2. || lastSeen_ <= 0.)
        return;
    const double dt = feet->time - previous->time;
    if (!(dt > 0. && dt <= .2))
        return;
    constexpr double radius = .045 + .095; // Default/K1 foot and ball radii
    auto cross = [](const Eigen::Vector2d &a, const Eigen::Vector2d &b) {
        return a.x() * b.y() - a.y() * b.x();
    };
    auto collide = [&](Hypothesis &h) {
        Eigen::Vector2d p = h.x.head<2>(), v = h.x.tail<2>();
        const Eigen::Vector2d startingFeet[]{previous->left, previous->right};
        const Eigen::Vector2d endingFeet[]{feet->left, feet->right};
        double first = 2.;
        int hit = -1;
        Eigen::Vector2d impact = Eigen::Vector2d::Zero();
        for (int foot = 0; foot < 2; ++foot) {
            const Eigen::Vector2d start = h.lastPosition + (endingFeet[foot] - startingFeet[foot]);
            const Eigen::Vector2d direction = p - start, base = start - startingFeet[foot];
            const double a = direction.squaredNorm(), b = direction.dot(base);
            const double discriminant = b * b - a * (base.squaredNorm() - radius * radius);
            if (a <= 0. || discriminant < 0.) continue;
            const double f = (-b - std::sqrt(discriminant)) / a;
            if (f >= 0. && f <= 1. && f <= first) {
                first = f;
                hit = foot;
                impact = start + f * direction;
            }
        }
        bool changed = hit >= 0;
        if (changed) {
            p = impact;
            const Eigen::Vector2d normal = (impact - startingFeet[hit]).normalized();
            const double speed = std::clamp(normal.dot(endingFeet[hit] - startingFeet[hit]) / dt *
                                            (.1 / .3), 0., parameters_.maxSpeed);
            v = normal * speed;
            p += v * ((1. - first) * dt);
        } else {
            const Eigen::Vector2d between = feet->right - feet->left, travel = p - h.lastPosition;
            const double determinant = cross(between, travel);
            if (determinant != 0.) {
                const Eigen::Vector2d base = h.lastPosition - feet->left;
                const double a = cross(base, travel) / determinant, b = cross(base, between) / determinant;
                if (a > 0. && a < 1. && b > 0. && b < 1.) {
                    changed = true;
                    p = feet->left + a * between;
                    v.setZero();
                }
            }
        }
        Eigen::Vector2d shift = Eigen::Vector2d::Zero();
        for (const auto &foot : endingFeet) {
            const Eigen::Vector2d offset = p - foot;
            const double distance = offset.norm();
            if (distance > 0. && distance < radius) shift += offset * ((radius - distance) / distance);
        }
        if (!changed && shift.isZero()) return false;
        h.x.head<2>() = p + shift;
        h.x.tail<2>() = v;
        if (h.rolling || v.norm() >= parameters_.minSpeed) {
            if (!h.rolling) h.p.bottomRightCorner<2, 2>().diagonal().setConstant(1e-6);
            h.p.bottomRightCorner<2, 2>().diagonal() +=
                (v.isZero() ? Eigen::Vector2d::Constant(1e-6).eval() : v.array().square().matrix().eval());
        }
        return true;
    };
    bool hit = false;
    for (auto &h : rolling_) hit = collide(h) || hit;
    for (auto it = stationary_.begin(); it != stationary_.end();) {
        if (!collide(*it)) {
            ++it;
        } else {
            hit = true;
            if (it->x.tail<2>().norm() >= parameters_.minSpeed) {
                it->rolling = true;
                rolling_.push_back(*it);
                it = stationary_.erase(it);
            } else {
                it->x.tail<2>().setZero();
                ++it;
            }
        }
    }
    if (hit) {
        ++contacts;
        selectBest();
    }
}

void BallStateEstimator::miss(double time, const OdomPose &odom, const std::optional<FootSample> &feet) {
    if (!initialized_ || !std::isfinite(time) || time <= lastInputTime_ || !finite(odom))
        return;
    advance(time, odom);
    integrateFeet(time, feet);
    lastInputTime_ = time;
}
void BallStateEstimator::selectBest() {
    valid_ = false;
    const auto less = [](const Hypothesis &a, const Hypothesis &b) { return a.score < b.score; };
    const auto stationary = std::min_element(stationary_.begin(), stationary_.end(), less);
    const auto rolling = std::min_element(rolling_.begin(), rolling_.end(), less);
    // Match BHuman: choose the best rolling candidate first, then test maturity.
    // Do not substitute a worse mature rolling hypothesis for a better new one.
    if (rolling != rolling_.end() && rolling->measurements >= parameters_.rollingMeasurements &&
        (stationary == stationary_.end() || rolling->score < stationary->score)) {
        best_ = *rolling; valid_ = true;
    } else if (stationary != stationary_.end()) {
        best_ = *stationary; valid_ = true;
    }
}
void BallStateEstimator::correct(const Percept &percept) {
    auto update = [&](Hypothesis &h) {
        const Eigen::Vector2d innovation = percept.position - h.x.head<2>();
        h.nll += .5 * innovation.dot(percept.covariance.ldlt().solve(innovation));
        // BHuman scores with the pre-update covariance.
        h.score = weight(h.nll, h.p.topLeftCorner<2, 2>());
        const Eigen::Matrix2d s = h.p.topLeftCorner<2, 2>() + percept.covariance;
        const Eigen::Matrix<double, 4, 2> k = h.p.leftCols<2>() * s.inverse();
        h.x += k * innovation;
        // Joseph form is algebraically equivalent and preserves positive covariance.
        Eigen::Matrix4d a = Eigen::Matrix4d::Identity();
        a.leftCols<2>() -= k;
        h.p = (a * h.p * a.transpose() + k * percept.covariance * k.transpose()).eval();
        h.p = ((h.p + h.p.transpose()) * .5).eval();
        ++h.measurements;
    };
    for (auto &h : stationary_)
        update(h);
    for (auto &h : rolling_)
        update(h);
    double minimum = std::numeric_limits<double>::infinity();
    for (const auto &h : stationary_)
        minimum = std::min(minimum, h.nll);
    for (const auto &h : rolling_)
        minimum = std::min(minimum, h.nll);
    auto prune = [&](auto &hs) {
        for (auto &h : hs) {
            h.nll -= minimum;
        }
        std::sort(hs.begin(), hs.end(), [](const auto &a, const auto &b) { return a.score < b.score; });
        if (hs.size() >= static_cast<size_t>(parameters_.maxHypotheses))
            hs.resize(parameters_.maxHypotheses - 1);
    };
    prune(stationary_);
    prune(rolling_);
    selectBest();
    Hypothesis h;
    h.x.head<2>() = percept.position;
    h.p.topLeftCorner<2, 2>() = percept.covariance;
    h.measurements = 1;
    h.nll = -std::log(parameters_.initialWeight);
    h.score = std::numeric_limits<double>::max();
    h.lastPosition = percept.position;
    stationary_.push_back(h);
    const double dt = percept.time - lastPercept_.time;
    if (hasLastPercept_ && dt > 0. && dt < parameters_.previousPerceptTimeout) {
        const Eigen::Vector2d delta = percept.position - lastPercept_.position;
        const double speed = delta.norm() / dt + .5 * parameters_.friction * dt;
        if (speed > parameters_.minSpeed && speed < parameters_.maxSpeed) {
            h.rolling = true;
            h.measurements = 2;
            h.x.tail<2>() = delta.normalized() * speed;
            h.p.topRightCorner<2, 2>() = h.p.bottomLeftCorner<2, 2>() = percept.covariance / dt;
            h.p.bottomRightCorner<2, 2>() = (percept.covariance + lastPercept_.covariance) / (dt * dt);
            rolling_.push_back(h);
        }
    }
    if (!valid_)
        selectBest();
    lastPercept_ = percept;
    hasLastPercept_ = true;
    lastSeen_ = percept.time;
}

bool BallStateEstimator::verifyGuessedBall(const Percept &p) const {
    // Default BallPerceptFilter: accept a guess near both recent seen
    // percepts, a trail receding after a kick, or a coherent rolling trail.
    if (seen_.size() >= 2) {
        const auto nearby = [&](const Percept &seen) {
            const double angle = normalized(std::atan2(seen.position.y(), seen.position.x()) -
                                            std::atan2(p.position.y(), p.position.x()));
            return (seen.position - p.position).norm() <= .20 && std::abs(angle) <= .2617994;
        };
        if (nearby(seen_[0]) && nearby(seen_[1])) return true;
    }
    if (p.time - lastKick_ <= 2.) {
        double previousDistance = std::numeric_limits<double>::infinity();
        unsigned count = 0;
        for (const auto &sample : candidates_) {
            const double distance = sample.position.norm();
            if (sample.time <= lastKick_) break;
            if (distance >= previousDistance) { count = 0; break; }
            previousDistance = distance;
            ++count;
        }
        if (count >= 5) return true;
    }
    size_t count = 0;
    while (count < candidates_.size() && p.time - candidates_[count].time < 1.5) ++count;
    if (count < 5) return false;
    // Same two-axis least squares and residual test as BallPerceptFilter,
    // with metres in place of millimetres.
    const double startTime = candidates_[count - 1].time;
    Eigen::Vector2d mean = Eigen::Vector2d::Zero(), accum = Eigen::Vector2d::Zero();
    double durationSquared = 0.;
    auto segment = [&](size_t i) {
        const auto &older = candidates_[i + 1], &newer = candidates_[i];
        const double dt = newer.time - older.time;
        return std::make_pair(dt, (newer.position - older.position +
            Eigen::Vector2d::Constant(-.5 * parameters_.friction * dt * dt + dt * (older.time - startTime))).eval());
    };
    for (size_t i = 0; i < count; ++i) {
        mean += candidates_[i].position;
        if (i + 1 == count) break;
        const auto [dt, displacement] = segment(i);
        accum += dt * displacement;
        durationSquared += dt * dt;
    }
    if (durationSquared <= 0.) return false;
    mean /= count;
    const Eigen::Vector2d startVelocity = accum / durationSquared;
    double moving = 0., stationary = 0.;
    for (size_t i = 0; i < count; ++i) {
        stationary += (candidates_[i].position - mean).squaredNorm();
        if (i + 1 == count) break;
        const auto [dt, displacement] = segment(i);
        moving += (dt * startVelocity - displacement).squaredNorm();
    }
    moving /= count - 1;
    stationary /= count;
    const double speed = startVelocity.norm() + parameters_.friction * (p.time - startTime);
    return moving < stationary && moving < .10 * .10 && speed > .9 && speed < parameters_.maxSpeed;
}

bool BallStateEstimator::observe(const Eigen::Vector2d &p, const Eigen::Matrix2d &cov, double time,
                                 const OdomPose &odom, bool acceptImmediately,
                                 const std::optional<FootSample> &feet, bool guessed, bool kicking) {
    auto reject = [&](const char *reason) {
        reason_ = reason;
        ++rejected;
        return false;
    };
    if (!p.allFinite() || !validCovariance(cov) || !finite(odom) || !std::isfinite(time) || time <= 0.)
        return reject("invalid_observation");
    if (lastInputTime_ > 0. && time <= lastInputTime_)
        return reject("duplicate_or_out_of_order");
    if (initialized_ && time - (hasLastPercept_ ? lastSeen_ : time_) >= parameters_.resetTimeout)
        reset();
    advance(time, odom);
    integrateFeet(time, feet);
    lastInputTime_ = time;
    while (!seen_.empty() && time - seen_.back().time > parameters_.perceptBufferTimeout)
        seen_.pop_back();
    if (kicking) lastKick_ = time;
    const Percept percept{p, cov, time};
    candidates_.push_front(percept);
    while (candidates_.size() > 60 || time - candidates_.back().time >= 2.)
        candidates_.pop_back();
    const bool far = p.norm() > parameters_.farThreshold;
    const int count = far ? parameters_.farCount : parameters_.nearCount;
    const double distance = far ? parameters_.farDistance : parameters_.nearDistance;
    bool usable = seen_.size() >= static_cast<size_t>(count);
    for (int i = 0; usable && i < count; ++i) {
        const auto delta = p - seen_[i].position;
        if (delta.norm() <= distance)
            continue;
        if (!valid_ || best_.x.tail<2>().norm() <= .01) {
            usable = false;
            break;
        }
        const Eigen::Vector2d path = best_.x.tail<2>() * 3.;
        const double alpha = std::clamp(delta.dot(path) / path.squaredNorm(), 0., 1.);
        usable = (delta - alpha * path).norm() <= distance;
    }
    if (guessed) {
        usable = verifyGuessedBall(percept);
    } else {
        seen_.push_front(percept);
        while (seen_.size() > 60) seen_.pop_back();
    }
    if (!usable && !acceptImmediately)
        return reject("percept_consistency");
    // Like BHuman, deliver a previously buffered perception when bootstrapping,
    // so velocity hypotheses can use an earlier, odometry-compensated sample.
    for (auto it = seen_.rbegin(); it != seen_.rend(); ++it)
        if (it->time > lastSeen_ && it->time < time) {
            lastPercept_ = *it;
            hasLastPercept_ = true;
            break;
        }
    correct(percept);
    ++accepted;
    reason_ = "accepted";
    return true;
}
Estimate BallStateEstimator::estimate(double time, const OdomPose &odom) const {
    Estimate result;
    if (!valid_ || !std::isfinite(time) || time < time_ || time - lastSeen_ >= parameters_.resetTimeout ||
        !finite(odom))
        return result;
    // Forecast the selected mode without reselecting freshly seeded hypotheses
    // before they have received another measurement (BHuman's selection rule).
    // This includes rolling->stationary conversion without consuming images.
    BallStateEstimator forecast(parameters_);
    forecast.initialized_ = true;
    forecast.time_ = time_;
    forecast.odometry_ = odometry_;
    (best_.rolling ? forecast.rolling_ : forecast.stationary_).push_back(best_);
    forecast.advance(time, odom, (time-time_) / .02);
    if (!forecast.valid_) return result;
    result.valid = true;
    result.rolling = forecast.best_.rolling;
    result.lastSeen = lastSeen_;
    result.time = time;
    result.position = forecast.best_.x.head<2>();
    result.velocity = forecast.best_.x.tail<2>();
    result.covariance = forecast.best_.p.topLeftCorner<2, 2>();
    return result;
}
} // namespace ball_state_estimator
