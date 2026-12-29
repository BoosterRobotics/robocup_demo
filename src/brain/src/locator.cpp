#include "locator.h"
#include <utility>
#include "utils/math.h"
#include "utils/misc.h"

void Locator::init(FieldDimensions fd, int minMarkerCntParam, double residualToleranceParam, double muOffestParam, bool enableLogParam, string logIPParam)
{
    fieldDimensions = fd;
    calcFieldMarkers(fd);
    minMarkerCnt = minMarkerCntParam;
    residualTolerance = residualToleranceParam;
    muOffset = muOffestParam;
    enableLog = enableLogParam;
    logIP = logIPParam;
    if (enableLog) {
        auto connectError = log.connect(logIP);
        if (connectError.is_err()) prtErr(format("Rerun log connect Error: %s", connectError.description.c_str()));
        auto saveError = log.save("/home/booster/log.rrd");
        if (saveError.is_err()) prtErr(format("Rerun log save Error: %s", saveError.description.c_str()));
    }

}

void Locator::calcFieldMarkers(FieldDimensions fd)
{
    // Halfway line intersections with the center circle.
    fieldMarkers.push_back(FieldMarker{'X', 0.0, -fd.circleRadius});
    fieldMarkers.push_back(FieldMarker{'X', 0.0, fd.circleRadius});

    // Penalty marks.
    fieldMarkers.push_back(FieldMarker{'P', fd.length / 2 - fd.penaltyDist, 0.0});
    fieldMarkers.push_back(FieldMarker{'P', -fd.length / 2 + fd.penaltyDist, 0.0});

    // Touchline intersections with the halfway line.
    fieldMarkers.push_back(FieldMarker{'T', 0.0, fd.width / 2});
    fieldMarkers.push_back(FieldMarker{'T', 0.0, -fd.width / 2});

    // Penalty areas.
    fieldMarkers.push_back(FieldMarker{'L', (fd.length / 2 - fd.penaltyAreaLength), fd.penaltyAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'L', (fd.length / 2 - fd.penaltyAreaLength), -fd.penaltyAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'L', -(fd.length / 2 - fd.penaltyAreaLength), fd.penaltyAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'L', -(fd.length / 2 - fd.penaltyAreaLength), -fd.penaltyAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'T', fd.length / 2, fd.penaltyAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'T', fd.length / 2, -fd.penaltyAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'T', -fd.length / 2, fd.penaltyAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'T', -fd.length / 2, -fd.penaltyAreaWidth / 2});

    // Goal areas.
    fieldMarkers.push_back(FieldMarker{'L', (fd.length / 2 - fd.goalAreaLength), fd.goalAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'L', (fd.length / 2 - fd.goalAreaLength), -fd.goalAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'L', -(fd.length / 2 - fd.goalAreaLength), fd.goalAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'L', -(fd.length / 2 - fd.goalAreaLength), -fd.goalAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'T', fd.length / 2, fd.goalAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'T', fd.length / 2, -fd.goalAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'T', -fd.length / 2, fd.goalAreaWidth / 2});
    fieldMarkers.push_back(FieldMarker{'T', -fd.length / 2, -fd.goalAreaWidth / 2});

    // Field corners.
    fieldMarkers.push_back(FieldMarker{'L', fd.length / 2, fd.width / 2});
    fieldMarkers.push_back(FieldMarker{'L', fd.length / 2, -fd.width / 2});
    fieldMarkers.push_back(FieldMarker{'L', -fd.length / 2, fd.width / 2});
    fieldMarkers.push_back(FieldMarker{'L', -fd.length / 2, -fd.width / 2});
}

namespace
{
// Reuse one rotation for all observations of a particle.
struct MarkerTransform
{
    Pose2D pose;
    double c = std::cos(pose.theta);
    double s = std::sin(pose.theta);

    FieldMarker operator()(const FieldMarker& marker) const
    {
        return {marker.type, c * marker.x - s * marker.y + pose.x,
                s * marker.x + c * marker.y + pose.y, 0.};
    }
};
}

FieldMarker Locator::markerToFieldFrame(FieldMarker marker_r, Pose2D pose_r2f)
{
    return MarkerTransform{pose_r2f}(marker_r);
}

int Locator::genInitialParticles(int num)
{
    unsigned long long seed = chr::duration_cast<std::chrono::milliseconds>(chr::system_clock::now().time_since_epoch()).count();
    srand(seed);
    hypos.resize(num, 6);
    hypos.leftCols(3) = Eigen::ArrayXXd::Random(num, 3);

    auto [xmin, xmax, ymin, ymax, thetamin, thetamax] = constraints;
    hypos.col(0) = hypos.col(0) * (xmax - xmin) / 2 + (xmin + xmax) / 2;
    hypos.col(1) = hypos.col(1) * (ymax - ymin) / 2 + (ymin + ymax) / 2;
    hypos.col(2) = hypos.col(2) * (thetamax - thetamin) / 2 + (thetamin + thetamax) / 2;

    logParticles();

    return 0;
}

int Locator::genParticles()
{
    int num = static_cast<int>(hypos.rows() * numShrinkRatio);
    if (num <= 0)
        return 1;
    Eigen::ArrayXXd old_hypos = std::move(hypos);
    hypos.resize(num, 6);
    hypos.setZero();
    Eigen::ArrayXd rands = (Eigen::ArrayXd::Random(num) + 1) / 2;

    // Sample a parent particle from the cumulative distribution.
    for (int i = 0; i < rands.size(); i++)
    {
        double rand = rands(i);
        int j;
        for (j = 0; j < old_hypos.rows(); j++)
        {
            if (old_hypos(j, 5) >= rand)
                break;
        }
        hypos.row(i).head(3) = old_hypos.row(j).head(3);
    }

    // Perturb the parent pose.
    offsetX *= offsetShrinkRatio;
    offsetY *= offsetShrinkRatio;
    offsetTheta *= offsetShrinkRatio;
    Eigen::ArrayXXd offsets = Eigen::ArrayXXd::Random(num, 3);
    offsets.col(0) *= offsetX;
    offsets.col(1) *= offsetY;
    offsets.col(2) *= offsetTheta;
    hypos.leftCols(3) += offsets;

    // Keep the result within the search bounds.
    hypos.col(0) = hypos.col(0).cwiseMax(constraints.xmin).cwiseMin(constraints.xmax);
    hypos.col(1) = hypos.col(1).cwiseMax(constraints.ymin).cwiseMin(constraints.ymax);
    hypos.col(2) = hypos.col(2).cwiseMax(constraints.thetamin).cwiseMin(constraints.thetamax);

    logParticles();

    return 0;
}

static double nearestDistance(const FieldMarker& marker, const vector<FieldMarker>& candidates)
{
    double minSquared = std::numeric_limits<double>::infinity();
    for (const auto& target : candidates)
    {
        if (target.type != marker.type) continue;
        const double dx = target.x - marker.x;
        const double dy = target.y - marker.y;
        minSquared = std::min(minSquared, dx * dx + dy * dy);
    }
    return std::sqrt(minSquared);
}

double Locator::minDist(FieldMarker marker)
{
    return nearestDistance(marker, fieldMarkers);
}

vector<double> Locator::getOffset(FieldMarker marker)
{
    double minDist = std::numeric_limits<double>::infinity();
    const FieldMarker* nearestTarget = nullptr;
    for (const auto& target : fieldMarkers)
    {
        if (target.type != marker.type) continue;
        const double dist = std::hypot(target.x - marker.x, target.y - marker.y);
        if (dist < minDist)
        {
            minDist = dist;
            nearestTarget = &target;
        }
    }
    if (!nearestTarget) return {0., 0.};
    return {nearestTarget->x - marker.x, nearestTarget->y - marker.y};
}

double Locator::residual(const vector<FieldMarker>& markers_r, Pose2D pose)
{
    double res = 0;
    const MarkerTransform toField{pose};
    for (const auto& marker : markers_r)
    {
        const double dist = max(norm(marker.x, marker.y), 0.1);
        res += minDist(toField(marker)) / dist * 3;
    }

    return res;
}

Pose2D Locator::finalAdjust(const vector<FieldMarker>& markers_r, Pose2D pose)
{
    if (markers_r.size() == 0)
        return Pose2D{0, 0, 0};

    double dx = 0;
    double dy = 0;
    const MarkerTransform toField{pose};
    for (const auto& marker : markers_r)
    {
        auto offset = getOffset(toField(marker));
        dx += offset[0];
        dy += offset[1];
    }
    dx /= markers_r.size();
    dy /= markers_r.size();

    return Pose2D{pose.x + dx, pose.y + dy, pose.theta};
}

// Share observation ranges and marker candidates across particles and iterations.
struct Locator::PreparedMarkers
{
    struct Match {
        FieldMarker observation;
        double range;
        vector<FieldMarker> candidates;
    };
    vector<Match> matches;

    PreparedMarkers(const vector<FieldMarker>& observations, const vector<FieldMarker>& field)
    {
        matches.reserve(observations.size());
        for (const auto& marker : observations)
        {
            matches.push_back({marker, max(norm(marker.x, marker.y), 0.1), {}});
            auto& candidates = matches.back().candidates;
            candidates.reserve(field.size());
            for (const auto& target : field)
                if (target.type == marker.type) candidates.push_back(target);
        }
    }

    double residual(Pose2D pose) const
    {
        const MarkerTransform toField{pose};
        double res = 0.;
        for (const auto& m : matches)
            res += nearestDistance(toField(m.observation), m.candidates) / m.range * 3;
        return res;
    }
};

int Locator::calcProbs(const vector<FieldMarker>& markers_r)
{
    return scoreParticles(PreparedMarkers(markers_r, fieldMarkers));
}

int Locator::scoreParticles(const PreparedMarkers& markers)
{
    int rows = hypos.rows();
    if (rows < 1)
        return 1; // No residuals to score.

    for (int i = 0; i < rows; i++)
    {
        Pose2D pose{hypos(i, 0), hypos(i, 1), hypos(i, 2)};
        double res = markers.residual(pose);
        hypos(i, 3) = res;

        if (res < bestResidual)
        {
            bestResidual = res;
            bestPose = pose;
        }
    }

    double mean = hypos.col(3).mean();
    double sqSum = ((hypos.col(3) - mean).square().sum());
    double sigma = std::sqrt(sqSum / (rows - 1));
    double mu = hypos.col(3).minCoeff() - muOffset * sigma; // Shift the scoring distribution below the best residual.

    for (int i = 0; i < rows; i++)
    {
        hypos(i, 4) = probDesity(hypos(i, 3), mu, sigma);
    }

    double probSum = hypos.col(4).sum();
    if (fabs(probSum) < 1e-5)
        return 1; // The weights are too small to normalize.

    hypos.col(4) = hypos.col(4) / probSum; // Normalize the particle weights.

    // Store cumulative probabilities for the next resampling step.
    double acc = 0;
    for (int i = 0; i < rows; i++)
    {
        acc += hypos(i, 4);
        hypos(i, 5) = acc;
    }

    return 0;
}

bool Locator::isConverged()
{
    return (
        (hypos.col(0).maxCoeff() - hypos.col(0).minCoeff() < convergeTolerance)    // x
        && (hypos.col(1).maxCoeff() - hypos.col(1).minCoeff() < convergeTolerance) // y
        && (hypos.col(2).maxCoeff() - hypos.col(2).minCoeff() < convergeTolerance) // Heading spread in radians.
    );
}

LocateResult Locator::locateRobot(const vector<FieldMarker>& markers_r, PoseBox2D constraintsParam, int numParticles, double offsetXParam, double offsetYParam, double offsetThetaParam)
{
    auto start_time = chr::high_resolution_clock::now();
    LocateResult res;
    double bigEnoughNum = 1e6;
    res.residual = bigEnoughNum;
    bestResidual = bigEnoughNum;
    bestPose = Pose2D{0.0, 0.0, 0.0};

    if (markers_r.size() < minMarkerCnt)
    { // Too few markers.
        res.success = false;
        res.code = 4;
        res.msecs = msecsSince(start_time);
        return res;
    }


    constraints = constraintsParam;
    offsetX = offsetXParam;
    offsetY = offsetYParam;
    offsetTheta = offsetThetaParam;

    const PreparedMarkers markers(markers_r, fieldMarkers);
    genInitialParticles(numParticles);
    if (scoreParticles(markers))
    { // Insufficient particle weights.
        res.success = false;
        res.code = 5;
        res.msecs = msecsSince(start_time);
        return res;
    }

    // else
    for (int i = 0; i < maxIteration; i++)
    {
        res.residual = bestResidual / markers_r.size();
        if (isConverged())
        {
            // Reject convergence on a poor match.
            if (res.residual > residualTolerance)
            { // Residual above the acceptance threshold.
                res.success = false;
                res.code = 2;
                res.msecs = msecsSince(start_time);
                return res;
            }
            // pose = finalAdjust(markers_r, bestPose);
            res.success = true;
            res.code = 0;
            res.pose = bestPose;
            res.pose.theta = toPInPI(res.pose.theta);
            res.msecs = msecsSince(start_time);
            return res;
        }

        // Resample if the particles have yet to converge.
        if (genParticles())
        { // Particle generation failed.
            res.success = false;
            res.code = 1;
            res.msecs = msecsSince(start_time);
            return res;
        }

        if (scoreParticles(markers))
        { // Insufficient particle weights.
            res.success = false;
            res.code = 5;
            res.msecs = msecsSince(start_time);
            return res;
        }
    }

    // Reached the iteration limit without convergence.
    res.success = false;
    res.code = 3;
    res.msecs = msecsSince(start_time);
    return res;
}

void Locator::logParticles()
{
    if (!enableLog) return;
    vector<rerun::Position2D> points;
    points.reserve(hypos.rows());
    for (int i = 0; i < hypos.rows(); i++)
    {
        auto hypo = hypos.row(i);
        points.push_back(rerun::Position2D{static_cast<float>(hypo(0)), static_cast<float>(hypo(1))});
    }
    log.log(
        "field/hypos",
        rerun::Points2D(points).with_draw_order(20.0).with_colors({rerun::Color{255, 0, 0, 255}}).with_radii({0.05}).with_draw_order(20));
}
