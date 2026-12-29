#include "utils/field_pose_ukf.h"
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <bitset>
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
}

Pose compose(const Pose& a, const Pose& b) {
    const Point p = xy(a, b.head<2>());
    return {p.x(), p.y(), wrap(a.z() + b.z())};
}
Pose relative(const Pose& from, const Pose& to) {
    const Point p = Eigen::Rotation2Dd(-from.z()) * (to.head<2>() - from.head<2>());
    return {p.x(), p.y(), wrap(to.z() - from.z())};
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

bool PoseUkf::landmark(const Landmark& obs, const std::vector<Landmark>& map, std::vector<bool>& used) {
    if (!initialized_ || !obs.point.allFinite() || obs.point.norm() > 6.) return false;
    const Point expected = xy(mean_, obs.point);
    double best = obs.kind == 3 ? .75 : .50, second = std::numeric_limits<double>::infinity();
    const Landmark* picked = nullptr;
    for (const auto& mark : map) if (mark.kind == obs.kind) {
        const double error = (mark.point - expected).norm();
        if (error < best) { if (picked) second = best; best = error; picked = &mark; }
        else second = std::min(second, error);
    }
    // Do not assign a duplicate to the second-nearest landmark.
    if (!picked || second-best <= .15 || used[picked - map.data()] ||
        !update(obs.point, picked->point, -1)) return false;
    used[picked - map.data()] = true;
    return true;
}

unsigned PoseUkf::line(const Segment& obs, const std::vector<Segment>& map,
                       std::vector<bool>& used, double circleDiameter) {
    if (!initialized_ || !obs.a.allFinite() || !obs.b.allFinite()) return false;
    const Point direction = obs.b - obs.a, center = (obs.a + obs.b) * .5;
    const double length = direction.norm();
    if (length < .40 || center.norm() > 6.) return 0;
    const double heading = std::atan2(direction.y(), direction.x());
    const Point a = xy(mean_, obs.a), b = xy(mean_, obs.b);
    double best = .75, second = std::numeric_limits<double>::infinity();
    Point model = Point::Zero();
    int axis = -1;
    size_t picked = 0;
    for (const auto& line : map) {
        const Point d = line.b-line.a;
        if (length > 1.25*d.norm() || std::min(std::abs(d.x()), std::abs(d.y())) > .06) continue;
        const int normal = std::abs(d.x()) > std::abs(d.y()) ? 1 : 0, along = 1-normal;
        const double angle = normal == 1 ? 0. : pi/2.;
        const double headingError = std::abs(axial(heading + mean_.z() - angle));
        if (headingError > pi/12.) continue;
        // Short, distant arcs near the center circle can resemble the halfway line.
        if (normal == 0 && std::abs(line.a.x()) < .01 && length < circleDiameter &&
            std::min(obs.a.norm(), obs.b.norm()) > circleDiameter) continue;
        const double lo = std::min(line.a[along], line.b[along]), hi = std::max(line.a[along], line.b[along]);
        auto distance = [&](const Point& p) {
            return std::hypot(p[normal]-line.a[normal], p[along]-std::clamp(p[along], lo, hi));
        };
        const double start = distance(a), end = distance(b);
        if (std::max(start, end) > .40) continue;
        const double score = (start + end) * .5 + headingError;
        // Adjacent collinear map segments are the same measurement.
        if (axis == normal && std::abs(model.x()-line.a[normal]) < .01) continue;
        if (score < best) {
            if (axis != -1) second = best;
            best = score; model = {line.a[normal], angle}; axis = normal;
            picked = &line - map.data();
        }
        else second = std::min(second, score);
    }
    if (axis == -1 || second-best < .11 || used[picked]) return 0;
    double normalAngle = heading + (axis == 1 ? pi/2. : -pi/2.);
    if (std::cos(normalAngle + mean_.z() - (axis == 1 ? pi/2. : 0.)) < 0.) normalAngle += pi;
    const Point normal(std::cos(normalAngle), std::sin(normalAngle));
    if (!update(Point(normal.dot(center), heading), model, axis, length)) return 0;
    used[picked] = true;
    return 1u << axis;
}

bool PoseUkf::update(const Point& observed, const Point& model, int axis, double lineLength) {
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
    const double sigma = axis < 0 ? .08+.018*observed.norm() : .11;
    // B-Human UKFRobotPoseHypothesis: endpoint uncertainty translates to
    // much larger angular noise for short segments. Keep a calibration floor.
    const double sigma2 = axis < 0 ? sigma : std::max(.08, std::atan2(2.*sigma, lineLength));
    Eigen::Matrix2d innovationCov = Point(sigma*sigma, sigma2*sigma2).asDiagonal();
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
    challenge_ = {};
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
    lastCorrection_ = lastExposure_ = 0.;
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

bool FieldPoseTracker::diagnostics(double* covariance, bool& ambiguous) const {
    if (!initialized_) return false;
    const auto& chosen = candidates_[best_];
    const auto& cov = chosen.filter.covariance();
    if (!cov.allFinite()) return false;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) covariance[3*i+j] = cov(i,j);
    const auto best = chosen.filter.poseAt(odom_);
    ambiguous = false;
    for (const auto& candidate : candidates_) {
        if (&candidate == &chosen || !candidate.filter.initialized() ||
            candidate.consecutive < 4 || candidate.score < .90 * chosen.score) continue;
        const auto delta = relative(best, candidate.filter.poseAt(odom_));
        if (delta.head<2>().norm() > .45 || std::abs(delta.z()) > .18) {
            ambiguous = true;
            break;
        }
    }
    return true;
}

bool FieldPoseTracker::confirm(size_t index, double exposure, double shift) {
    // As in SelfLocator, compare validity across images, not sensor callbacks.
    // The geometric gate already passed. Require the same alternative to keep
    // winning on distinct exposures before moving the field under the robot.
    if (challenge_.index != index || !challenge_.views)
        challenge_ = {index, 0, exposure, 0., odom_};
    if (exposure <= challenge_.last) return false;
    challenge_.last = exposure;
    ++challenge_.views;
    const Pose motion = relative(challenge_.startOdom, odom_);
    const bool moving = motion.head<2>().norm() > .035 || std::abs(motion.z()) > .045;
    const bool recent = lastCorrection_ > 0. && exposure - lastCorrection_ < .65;
    // Standing still repeats nearly identical geometry. Be more conservative
    // there and when a second large correction would immediately undo one.
    const double duration = recent ? .24 : moving ? .10 : .18;
    return challenge_.views >= (shift > .80 ? 6u : 4u) && exposure - challenge_.first >= duration;
}

int FieldPoseTracker::observe(const std::vector<Segment>& lines, const std::vector<Landmark>& landmarks,
                              const std::vector<Segment>& mapLines, const std::vector<Landmark>& mapLandmarks,
                              double halfLength, double halfWidth, double exposure) {
    if (!initialized_ || (lines.empty() && landmarks.empty())) return 0;
    const bool fresh = exposure <= 0. || exposure > lastExposure_;
    if (fresh) {
        lastExposure_ = exposure;
        // Do not bridge a blind spell (the field observer drops images
        // older than 220 ms). Allow sparse marks between valid line views.
        if (exposure - challenge_.last > .22) challenge_ = {};
    }
    std::array<int, 7> accepted{};
    std::array<bool, 7> corroborated{};
    // Compare alternatives to the prediction before any measurement. A
    // single weak match can itself pull the active filter towards a rival.
    const Pose prior = candidates_[best_].filter.poseAt(odom_);
    std::vector<bool> usedLines(mapLines.size()), usedMarks(mapLandmarks.size());
    // The two X intersections are at (0, +/-radius) for both field presets.
    double circleDiameter = 0.;
    for (const auto& mark : mapLandmarks)
        if (mark.kind == 2 && std::abs(mark.point.x()) < .01)
            circleDiameter = std::max(circleDiameter, 2.*std::abs(mark.point.y()));
    for (size_t i = 0; i < candidates_.size(); ++i) {
        std::fill(usedLines.begin(), usedLines.end(), false);
        std::fill(usedMarks.begin(), usedMarks.end(), false);
        auto& candidate = candidates_[i];
        const PoseUkf priorFilter = candidate.filter;
        double lineEvidence = 0., markEvidence = 0.;
        unsigned axes = 0;
        for (const auto& line : lines) {
            if (accepted[i] >= 4) break;
            if (const unsigned axis = candidate.filter.line(line, mapLines, usedLines, circleDiameter)) {
                axes |= axis;
                ++accepted[i];
                lineEvidence += 1. - .05*candidate.filter.innovation();
            }
        }
        int matchedMarks = 0;
        for (const auto& landmark : landmarks) {
            if (accepted[i] >= 5) break;
            if (candidate.filter.landmark(landmark, mapLandmarks, usedMarks)) {
                ++matchedMarks;
                ++accepted[i];
                markEvidence += 1. - .05*candidate.filter.innovation();
            }
        }
        corroborated[i] = axes == 3 || matchedMarks >= 2 || (axes && matchedMarks);
        // Like SelfLocator, score the fraction of available features matched.
        // The two ROS sources arrive separately; cap denominators at the
        // update budgets so dense frames cannot dominate a whole history.
        double evidence = lineEvidence / std::clamp<size_t>(lines.size(), 1, 4)
                        + 3. * markEvidence / std::clamp<size_t>(landmarks.size(), 1, 5);
        const auto p = candidate.filter.poseAt(odom_);
        const auto correction = relative(prior, p);
        if (std::abs(p.x()) > halfLength+.85 || std::abs(p.y()) > halfWidth+.85 ||
            (i == best_ && !corroborated[i] &&
             (correction.head<2>().norm() > .40 || std::abs(correction.z()) > .15))) {
            evidence = 0.;
            accepted[i] = 0;
            candidate.filter = priorFilter;
        }
        candidate.score = candidate.score*.85 + evidence;
        candidate.consecutive = accepted[i] ? std::min(8, candidate.consecutive+1) : 0;
        candidate.geometryHistory = accepted[i] ?
            ((candidate.geometryHistory << 1) | unsigned(corroborated[i])) & 0xffu : 0;
    }
    size_t next = best_;
    for (size_t i = 0; i < candidates_.size(); ++i) {
        const auto& c = candidates_[i];
        if (c.consecutive < 4 || c.score < candidates_[best_].score+1.5 ||
            c.score < 1.1*candidates_[best_].score || c.score <= candidates_[next].score) continue;
        const auto delta = relative(prior, c.filter.poseAt(odom_));
        const double shift = delta.head<2>().norm();
        // A streak of single T points followed by one stray L must not
        // authorize a large jump. Require repeated independent geometry.
        if (shift > .40 || std::abs(delta.z()) > .15) {
            const size_t required = shift > .80 ? 6 : 4;
            if (!corroborated[i] || std::bitset<8>(c.geometryHistory).count() < required) continue;
        }
        if (shift < 1.4 && std::abs(delta.z()) < .46) next = i;
    }
    if (exposure > 0. && next != best_) {
        const Pose delta = relative(prior, candidates_[next].filter.poseAt(odom_));
        const double shift = delta.head<2>().norm();
        if (shift > .40 || std::abs(delta.z()) > .15) {
            if (exposure < lastExposure_ || !confirm(next, exposure, shift))
                next = best_;
            else
                lastCorrection_ = exposure;
        }
    } else if (challenge_.views && exposure > challenge_.last && corroborated[best_] &&
               candidates_[best_].score >= candidates_[challenge_.index].score) {
        challenge_ = {};
    }
    if (next != best_) challenge_ = {};
    best_ = next;
    if (accepted[best_]) unsupportedFrames_ = 0;
    else if (fresh && ++unsupportedFrames_ >= 15 && !challenge_.views) {
        seedAlternatives(candidates_[best_].filter.poseAt(odom_), .85, .25);
        unsupportedFrames_ = 0;
    }
    return accepted[best_];
}
}
