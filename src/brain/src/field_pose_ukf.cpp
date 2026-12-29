#include "utils/field_pose_ukf.h"
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace field_localization {
namespace {
constexpr double pi = 3.141592653589793;
constexpr double w = 1. / 8.;
double wrap(double angle) { return std::remainder(angle, 2. * pi); }
double axial(double angle) { return std::remainder(angle, pi); }
using Sigma = std::array<Pose, 7>;
bool points(const Pose& mean, const Eigen::Matrix3d& covariance, Sigma& p) {
    Eigen::LLT<Eigen::Matrix3d> factor(4. * covariance);
    if (factor.info() != Eigen::Success) return false;
    const Eigen::Matrix3d root = factor.matrixL();
    p[0] = mean;
    for (int i = 0; i < 3; ++i) {
        p[1+i] = mean + root.col(i);
        p[4+i] = mean - root.col(i);
    }
    return true;
}
double weight(int index) { return index == 0 ? .25 : w; }
Point xy(const Pose& pose, const Point& local) {
    return pose.head<2>() + Eigen::Rotation2Dd(pose.z()) * local;
}
// Ground-plane projection is more sensitive to pitch with increasing range.
// The radial term grows quadratically, the transverse bearing error linearly.
Eigen::Matrix2d projectionNoise(const Point& p, bool standing) {
    const double range = p.norm();
    const double radial = .08 + .018*range + .009*range*range;
    const double transverse = .08 + .018*range;
    const Point direction = p / std::max(1e-6, range);
    return (standing ? 1. : 3.) * (transverse*transverse * Eigen::Matrix2d::Identity() +
        (radial*radial-transverse*transverse) * direction*direction.transpose());
}
}

Pose compose(const Pose& a, const Pose& b) {
    const Point p = xy(a, b.head<2>());
    return {p.x(), p.y(), wrap(a.z() + b.z())};
}
Pose relative(const Pose& from, const Pose& to) {
    const Point p = Eigen::Rotation2Dd(-from.z()) * (to.head<2>() - from.head<2>());
    return {p.x(), p.y(), wrap(to.z() - from.z())};
}

bool EntryPoseConfirmation::observe(double stamp, const Pose& field, const Pose& odom) {
    if (!std::isfinite(stamp) || stamp <= after_ || stamp <= last_ || stamp <= 0. ||
        !field.allFinite() || !odom.allFinite()) return false;
    const Pose predicted = compose(field_, relative(odom_, odom));
    const Pose gap = relative(predicted, field);
    const bool confirmed = last_ > 0. && stamp-last_ <= 1.2 &&
        gap.head<2>().norm() <= .35 && std::abs(gap.z()) <= .15;
    field_ = field;
    odom_ = odom;
    last_ = stamp;
    return confirmed;
}

bool conflictingDiameter(size_t crosses, double separation, double radius) {
    if (crosses < 2) return false;
    const double diameter = 2.*radius;
    return crosses != 2 || !std::isfinite(separation) || !(diameter > 0.) ||
        std::abs(separation-diameter) > std::clamp(.15*diameter, .20, .45);
}

void PoseUkf::seed(const Pose& field, const Pose& odom) {
    initialized_ = field.allFinite() && odom.allFinite();
    mean_ = field; odom_ = odom;
    covariance_ = Pose(.12, .12, .035).asDiagonal();
}
Pose PoseUkf::poseAt(const Pose& odom) const { return compose(mean_, relative(odom_, odom)); }

bool PoseUkf::predict(const Pose& odom) {
    if (!initialized_ || !odom.allFinite()) return false;
    const Pose delta = relative(odom_, odom);
    if (delta.squaredNorm() < 1e-12) return true;
    Sigma p;
    if (!points(mean_, covariance_, p)) return false;
    const Pose reference = compose(mean_, delta);
    Pose next = Pose::Zero();
    for (int i = 0; i < 7; ++i) {
        p[i] = compose(p[i], delta);
        p[i].z() = reference.z() + wrap(p[i].z() - reference.z());
        next += weight(i) * p[i];
    }
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (int i = 0; i < 7; ++i) {
        Pose d = p[i] - next;
        cov += weight(i) * d * d.transpose();
    }
    const double distance = delta.head<2>().norm(), angle = std::abs(delta.z());
    cov.diagonal() += Pose(.012*distance+.003*angle, .018*distance+.003*angle,
                           .006*distance+.009*angle);
    mean_ = next; mean_.z() = wrap(mean_.z());
    covariance_ = cov; odom_ = odom;
    return true;
}

bool PoseUkf::landmark(const Landmark& obs, const std::vector<Landmark>& map, bool standing) {
    if (!initialized_ || !obs.point.allFinite() || obs.point.norm() > 6.) return false;
    const Point expected = xy(mean_, obs.point);
    double best = .85, second = std::numeric_limits<double>::infinity();
    const Landmark* picked = nullptr;
    for (const auto& mark : map) if (mark.kind == obs.kind) {
        const double error = (mark.point - expected).norm();
        if (error < best) { if (picked) second = best; best = error; picked = &mark; }
        else second = std::min(second, error);
    }
    return picked && second-best > .15 && update(obs.point, picked->point, -1, projectionNoise(obs.point, standing));
}

bool PoseUkf::line(const Segment& obs, const std::vector<Segment>& map, bool standing) {
    if (!initialized_ || !obs.a.allFinite() || !obs.b.allFinite()) return false;
    const Point direction = obs.b - obs.a, center = (obs.a + obs.b) * .5;
    if (direction.norm() < .35 || center.norm() > 6.) return false;
    const double heading = std::atan2(direction.y(), direction.x());
    const Point a = xy(mean_, obs.a), b = xy(mean_, obs.b);
    double best = .75, second = std::numeric_limits<double>::infinity();
    Point model = Point::Zero();
    int axis = -1;
    for (const auto& line : map) {
        const Point d = line.b-line.a;
        if (d.norm() < .1 || std::min(std::abs(d.x()), std::abs(d.y())) > .06) continue;
        const int normal = std::abs(d.x()) > std::abs(d.y()) ? 1 : 0, along = 1-normal;
        const double angle = normal == 1 ? 0. : pi/2.;
        const double headingError = std::abs(axial(heading + mean_.z() - angle));
        if (headingError > .22) continue;
        const double lo = std::min(line.a[along], line.b[along]), hi = std::max(line.a[along], line.b[along]);
        if (std::max(a[along], b[along]) < lo - .15 || std::min(a[along], b[along]) > hi + .15) continue;
        const double perpendicular = std::abs((a[normal]+b[normal])*.5 - line.a[normal]);
        const double score = perpendicular + headingError + .3 *
            (std::max(0., lo-std::min(a[along],b[along])) + std::max(0., std::max(a[along],b[along])-hi));
        // Adjacent collinear map segments are the same measurement.
        if (axis == normal && std::abs(model.x()-line.a[normal]) < .01) continue;
        if (score < best) { if (axis != -1) second = best; best = score; model = {line.a[normal], angle}; axis = normal; }
        else second = std::min(second, score);
    }
    if (axis == -1 || second-best < .11) return false;
    double normalAngle = heading + (axis == 1 ? pi/2. : -pi/2.);
    if (std::cos(normalAngle + mean_.z() - (axis == 1 ? pi/2. : 0.)) < 0.) normalAngle += pi;
    const Point normal(std::cos(normalAngle), std::sin(normalAngle));
    const double distanceVariance = normal.dot(projectionNoise(center, standing)*normal) + .05*.05;
    const double angleSigma = std::clamp(.06 + .025*center.norm()/direction.norm(), .08, .30);
    const Point variance(distanceVariance, angleSigma*angleSigma*(standing ? 1. : 3.));
    return update(Point(normal.dot(center), heading), model, axis, variance.asDiagonal());
}

bool PoseUkf::update(const Point& observed, const Point& model, int axis, const Eigen::Matrix2d& noise) {
    Sigma p;
    if (!points(mean_, covariance_, p)) return false;
    std::array<Point, 7> z;
    Point predicted = Point::Zero();
    for (int i = 0; i < 7; ++i) {
        const Pose& pose = p[i];
        if (axis < 0)
            z[i] = Eigen::Rotation2Dd(-pose.z()) * (model-pose.head<2>());
        else {
            const double heading = model.y()-pose.z();
            z[i] = Point(model.x()-pose[axis], i == 0 ? heading : z[0].y()+axial(heading-z[0].y()));
        }
        predicted += weight(i)*z[i];
    }
    Eigen::Matrix2d innovationCov = noise;
    Eigen::Matrix<double,3,2> cross = Eigen::Matrix<double,3,2>::Zero();
    for (int i = 0; i < 7; ++i) {
        const Point dz = z[i]-predicted;
        innovationCov += weight(i)*dz*dz.transpose();
        cross += weight(i)*(p[i]-mean_)*dz.transpose();
    }
    Point residual = observed-predicted;
    if (axis >= 0) residual.y() = axial(residual.y());
    Eigen::LDLT<Eigen::Matrix2d> solver(innovationCov);
    if (solver.info() != Eigen::Success || !solver.isPositive()) return false;
    const double innovation = residual.dot(solver.solve(residual));
    if (!std::isfinite(innovation) || innovation > 9.21) return false;
    const Eigen::Matrix<double,3,2> gain = solver.solve(cross.transpose()).transpose();
    const Pose correction = gain*residual;
    if (!correction.allFinite() || correction.head<2>().norm() > .65 || std::abs(correction.z()) > .24) return false;
    Eigen::Matrix3d cov = covariance_ - gain*cross.transpose();
    cov = ((cov+cov.transpose())*.5).eval();
    cov.diagonal().array() += 1e-7;
    if (Eigen::LLT<Eigen::Matrix3d>(cov).info() != Eigen::Success) return false;
    mean_ += correction; mean_.z() = wrap(mean_.z()); covariance_ = cov;
    innovation_ = innovation;
    return true;
}

void FieldPoseTracker::seedAlternatives(const Pose& field, double shift, double turn) {
    diameterCandidate_ = candidates_.size();
    diameterRegistrations_ = 0;
    const std::array<Pose, 6> offsets{{{shift,0.,0.},{-shift,0.,0.},{0.,shift,0.},
                                      {0.,-shift,0.},{0.,0.,turn},{0.,0.,-turn}}};
    size_t offset = 0;
    for (size_t i = 0; i < candidates_.size(); ++i) {
        if (i == best_) continue;
        candidates_[i] = Candidate{};
        candidates_[i].filter.seed(compose(field, offsets[offset++]), odom_);
    }
}

void FieldPoseTracker::seed(const Pose& field, const Pose& odom) {
    best_ = 0;
    unsupportedFrames_ = 0;
    diameterFrames_ = 0;
    diameterStamp_ = lastSupport_ = -1.;
    registrationRate_ = 0.;
    conflictingCrosses_ = recovered_ = false;
    odom_ = odom;
    candidates_[best_] = Candidate{};
    candidates_[best_].filter.seed(field, odom);
    initialized_ = candidates_[best_].filter.initialized();
    if (initialized_) seedAlternatives(field, .55, .18);
}

bool FieldPoseTracker::predict(const Pose& odom) {
    if (!initialized_ || !candidates_[best_].filter.predict(odom)) return false;
    for (size_t i = 0; i < candidates_.size(); ++i)
        if (i != best_ && !candidates_[i].filter.predict(odom)) candidates_[i].filter.clear();
    odom_ = odom;
    return true;
}

bool FieldPoseTracker::observeDiameter(const std::vector<Landmark>& marks, const FrameContext& frame,
                                       double halfLength, double halfWidth) {
    std::array<const Landmark*,2> crosses{};
    size_t count = 0;
    for (const auto& mark : marks) {
        if (mark.kind != 2) continue;
        if (count < crosses.size()) crosses[count] = &mark;
        ++count;
    }
    if (count < 2) return false;
    const Point axis = crosses[1]->point - crosses[0]->point;
    // The field has exactly two X markings, where the halfway line crosses the circle.
    conflictingCrosses_ = conflictingDiameter(count, axis.norm(), frame.circleRadius);
    if (conflictingCrosses_) { diameterFrames_ = 0; return false; }
    if (crosses[0]->confidence < 70. || crosses[1]->confidence < 70. ||
        crosses[0]->point.norm() > 6. || crosses[1]->point.norm() > 6. ||
        frame.stamp <= diameterStamp_) return false;

    const Point centre = (crosses[0]->point + crosses[1]->point)*.5;
    const auto fromHeading = [&](double heading) -> Pose {
        const Point position = Eigen::Rotation2Dd(heading)*(-centre);
        return {position.x(),position.y(),wrap(heading)};
    };
    Pose measured = fromHeading(pi*.5 - std::atan2(axis.y(),axis.x()));
    const Pose prior = poseAt(odom_);
    if (frame.ownHalfRequired && std::abs(measured.x()) > .35) {
        if (measured.x() > 0.) measured = fromHeading(measured.z()+pi);
    } else {
        if (std::abs(wrap(measured.z()-prior.z())) > pi*.5) measured = fromHeading(measured.z()+pi);
        if (std::abs(wrap(measured.z()-prior.z())) > .60) { diameterFrames_ = 0; return false; }
    }
    if (std::abs(measured.x()) > halfLength+.3 || std::abs(measured.y()) > halfWidth+.3) {
        diameterFrames_ = 0;
        return false;
    }
    const Pose predicted = compose(diameterPose_, relative(diameterOdom_, odom_));
    const Pose error = relative(predicted, measured);
    if (!diameterFrames_ || frame.stamp-diameterStamp_ > .40 ||
        frame.stamp-diameterStart_ > 1.5 || error.head<2>().norm() > .35 || std::abs(error.z()) > .14) {
        diameterPose_ = measured;
        diameterStart_ = frame.stamp;
        diameterFrames_ = 1;
        diameterRegistrations_ = 0;
    } else {
        ++diameterFrames_;
        diameterPose_ = compose(predicted, error/static_cast<double>(diameterFrames_));
    }
    diameterOdom_ = odom_;
    diameterStamp_ = frame.stamp;
    if (diameterFrames_ < 6 || frame.stamp-diameterStart_ < .20) return false;
    const Pose change = relative(prior, diameterPose_);
    if (change.head<2>().norm() < .45 && std::abs(change.z()) < .18) return false;
    if (diameterCandidate_ < candidates_.size() && diameterCandidate_ != best_) {
        const auto& filter = candidates_[diameterCandidate_].filter;
        const Pose delta = relative(filter.poseAt(odom_), diameterPose_);
        if (filter.initialized() && delta.head<2>().norm() < .35 && std::abs(delta.z()) < .14)
            return true;
    }
    // Preserve the current winner. The alternative still has to register
    // observations on successive frames before it can supply the field pose.
    diameterCandidate_ = best_ == 0 ? 1 : 0;
    for (size_t i = 0; i < candidates_.size(); ++i)
        if (i != best_ && candidates_[i].score < candidates_[diameterCandidate_].score) diameterCandidate_ = i;
    auto& candidate = candidates_[diameterCandidate_];
    candidate = Candidate{};
    candidate.filter.seed(diameterPose_, odom_);
    diameterRegistrations_ = 0;
    return true;
}

bool FieldPoseTracker::poorQuality(double now) const {
    if (!initialized_ || lastSupport_ < 0. || now-lastSupport_ > 3. || registrationRate_ < .28)
        return true;
    const auto& cov = covariance();
    if (std::max(cov(0,0), cov(1,1)) > .36 || cov(2,2) > .16) return true;
    const auto bestPose = poseAt(odom_);
    for (size_t i = 0; i < candidates_.size(); ++i) {
        const auto& c = candidates_[i];
        if (i == best_ || c.consecutive < 3 || c.score < candidates_[best_].score*.85) continue;
        const Pose delta = relative(bestPose, c.filter.poseAt(odom_));
        if (delta.head<2>().norm() > .65 || std::abs(delta.z()) > .30) return true;
    }
    return false;
}

int FieldPoseTracker::observe(const std::vector<Segment>& lines, const std::vector<Landmark>& landmarks,
                              const std::vector<Segment>& mapLines, const std::vector<Landmark>& mapLandmarks,
                              double halfLength, double halfWidth, const FrameContext& frame) {
    conflictingCrosses_ = recovered_ = false;
    if (!initialized_ || (lines.empty() && landmarks.empty())) return 0;
    const bool verifiedDiameter = observeDiameter(landmarks, frame, halfLength, halfWidth);
    std::array<int, 7> accepted{};
    for (size_t i = 0; i < candidates_.size(); ++i) {
        auto& candidate = candidates_[i];
        const PoseUkf priorFilter = candidate.filter;
        double evidence = 0.;
        for (const auto& line : lines) {
            if (accepted[i] >= 4) break;
            if (candidate.filter.line(line, mapLines, frame.standing)) {
                ++accepted[i];
                evidence += 1. - .05*candidate.filter.innovation();
            }
        }
        for (const auto& landmark : landmarks) {
            if (accepted[i] >= 5) break;
            if (landmark.kind == 2 && conflictingCrosses_) continue;
            if (candidate.filter.landmark(landmark, mapLandmarks, frame.standing)) {
                ++accepted[i];
                evidence += 1.3 - .07*candidate.filter.innovation();
            }
        }
        const auto p = candidate.filter.poseAt(odom_);
        if (std::abs(p.x()) > halfLength+.85 || std::abs(p.y()) > halfWidth+.85) {
            evidence = 0.;
            accepted[i] = 0;
            candidate.filter = priorFilter;
        }
        candidate.score = candidate.score*.85 + evidence;
        candidate.consecutive = accepted[i] ? std::min(8, candidate.consecutive+1) : 0;
    }
    const auto prior = candidates_[best_].filter.poseAt(odom_);
    if (verifiedDiameter)
        diameterRegistrations_ = accepted[diameterCandidate_] ? std::min(4u,diameterRegistrations_+1) : 0;
    size_t next = best_;
    for (size_t i = 0; i < candidates_.size(); ++i) {
        const auto& c = candidates_[i];
        const bool independent = verifiedDiameter && i == diameterCandidate_;
        if (i == best_ || (independent ? diameterRegistrations_ < 3 : c.consecutive < 4)) continue;
        const bool wrongHalf = independent && frame.ownHalfRequired && prior.x() > .35 &&
            c.filter.poseAt(odom_).x() < -.35;
        if (!wrongHalf && c.score < candidates_[next].score+1.5) continue;
        const auto delta = relative(prior, c.filter.poseAt(odom_));
        if (independent || (delta.head<2>().norm() < 1.4 && std::abs(delta.z()) < .46)) next = i;
        if (wrongHalf) break;
    }
    recovered_ = next != best_ && next == diameterCandidate_;
    best_ = next;
    const auto possible = std::min<size_t>(5, std::min<size_t>(4,lines.size()) + landmarks.size());
    const double fraction = static_cast<double>(accepted[best_])/possible;
    registrationRate_ = registrationRate_*.85 + .15*fraction;
    if (accepted[best_]) lastSupport_ = std::max(lastSupport_,frame.stamp);
    if (accepted[best_]) unsupportedFrames_ = 0;
    else if (++unsupportedFrames_ >= 15 && !verifiedDiameter) {
        seedAlternatives(candidates_[best_].filter.poseAt(odom_), .85, .25);
        unsupportedFrames_ = 0;
    }
    return accepted[best_];
}
}
