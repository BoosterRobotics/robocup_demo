#pragma once

#include <cmath>
#include <vector>
#include <Eigen/Dense>
#include <string>
#include <stdexcept>
#include "../types.h"
#include "./print.h"

using namespace std;

// Convert degrees to radians.
inline double deg2rad(double deg)
{
    return deg / 180.0 * M_PI;
}

// Convert radians to degrees.
inline double rad2deg(double rad)
{
    return rad / M_PI * 180.0;
}

// Arithmetic mean.
inline double mean(double x, double y)
{
    return (x + y) / 2;
}

// Clamp a value to a closed interval.
inline double cap(double x, double upper_limit, double lower_limit)
{
    return max(min(x, upper_limit), lower_limit);
}

// Euclidean norm of a planar vector.
inline double norm(double x, double y)
{
    return sqrt(x * x + y * y);
}

// Euclidean norm of the first two components.
inline double norm(vector<double> v)
{
    return sqrt(v[0] * v[0] + v[1] * v[1]);
}

// Normalize radians to [-pi, pi).
inline double toPInPI(double theta)
{
    int n = static_cast<int>(fabs(theta / 2 / M_PI)) + 1;
    return fmod(theta + M_PI + 2 * n * M_PI, 2 * M_PI) - M_PI;
}

// Bearing relative to positive x in [-pi, pi).
inline double thetaToX(vector<double> v)
{
    double ang = atan2(v[1], v[0]);
    return toPInPI(ang);
}

// Express p0 in a frame rotated by theta relative to its original frame.
inline Point2D transform(Point2D p0, double theta)
{
    Point2D p1;
    p1.x = p0.x * cos(theta) + p0.y * sin(theta);
    p1.y = -p0.x * sin(theta) + p0.y * cos(theta);
    return p1;
}

/**
 * @brief Transform a planar pose from the source frame to the target frame.
 *
 * The source pose is (xs, ys, thetas).
 * The source origin in the target frame is (xst, yst, thetast).
 * Store the result in (xt, yt, thetat). All headings are in radians.
 */
inline void transCoord(const double &xs, const double &ys, const double &thetas, const double &xst, const double &yst, const double &thetast, double &xt, double &yt, double &thetat)
{
    thetat = toPInPI(thetas + thetast);
    xt = xst + xs * cos(thetast) - ys * sin(thetast);
    yt = yst + xs * sin(thetast) + ys * cos(thetast);
}

/**
 * @brief Transform a pose between world and local coordinates.
 *
 * The input pose is (x, y, theta).
 * The local frame has world pose (xf, yf, thetaf).
 * @param dir Use "forth" for world to local and "back" for local to world.
 *
 * @return Transformed pose {x, y, theta}.
 */
inline vector<double> trans(double x, double y, double theta, double xf, double yf, double thetaf, string dir = "forth") {
    Eigen::Matrix3d T;
    T << cos(thetaf), -sin(thetaf), xf,
         sin(thetaf),  cos(thetaf), yf,
         0,            0,           1;

    Eigen::Vector3d pose(x, y, 1);

    if (dir == "forth") {
        Eigen::Vector3d transformed_pose = T.inverse() * pose;
        return {transformed_pose(0), transformed_pose(1), toPInPI(theta - thetaf)};
    } else if (dir == "back") {
        Eigen::Vector3d transformed_pose = T * pose;
        return {transformed_pose(0), transformed_pose(1), toPInPI(theta + thetaf)};
    } else {
        throw std::invalid_argument("Invalid direction. Use 'forth' or 'back'.");
    }
}

// Signed cross product of two planar vectors.
inline double crossProduct(const vector<double> a, const vector<double> b) {
    return a[0] * b[1]- a[1] * b[0];
}

inline double innerProduct(const vector<double> a, const vector<double> b) {
    return a[0] * b[0] + a[1] * b[1];
}

// Sigmoid function.
inline double sigmoid(double x, double shift = 0., double scale = 1.) {
    return 1 / (1 + std::exp(scale * (x - shift)));
}

// Mean of a vector.
inline double mean(vector<double> v) {
    if (v.size() == 0) return 0.;

    double sum = 0.;
    for (int i = 0; i < v.size(); i++) sum += v[i];

    return sum/v.size();
}

inline bool linesIntersect(const Line l1, const Line l2) {
    vector<double> AB = {l1.x1 - l1.x0, l1.y1 - l1.y0};
    vector<double> AC = {l2.x0 - l1.x0, l2.y0 - l1.y0};
    vector<double> AD = {l2.x1 - l1.x0, l2.y1 - l1.y0};
    bool cross1 = crossProduct(AB, AC) * crossProduct(AB, AD) <= 0;

    vector<double> CD = {l2.x1 - l2.x0, l2.y1 - l2.y0};
    vector<double> CA = {l1.x0 - l2.x0, l1.y0 - l2.y0};
    vector<double> CB = {l1.x1 - l2.x0, l1.y1 - l2.y0};
    bool cross2 = crossProduct(CD, CA) * crossProduct(CD, CB) <= 0;

    return cross1 && cross2;
}

inline double angleBetweenLines(const Line l1, const Line l2) {
    vector<double> AB = {l1.x1 - l1.x0, l1.y1 - l1.y0};
    vector<double> CD = {l2.x1 - l2.x0, l2.y1 - l2.y0};
    auto normProdut = norm(AB) * norm(CD);
    if (normProdut == 0) return 0.;

    auto angle = acos((innerProduct(AB, CD)) / normProdut);
    if (angle > M_PI / 2) angle = M_PI - angle;

    return angle;
}

inline double lineLength(const Line l) {
    return norm(l.x1 - l.x0, l.y1 - l.y0);
}

// Signed distance from a line, positive on the side opposite the origin.
inline double pointPerpDistToLine(const Point2D p, const Line l) {
    const double length = lineLength(l);
    if (length == 0.) return 0.;

    // Preserve endpoint order to determine the sign of the perpendicular distance.
    if (l.x0 * l.y1 - l.y0 * l.x1 > 0.)
        return ((l.x0 - l.x1) * (p.y - l.y1) - (l.y0 - l.y1) * (p.x - l.x1)) / length;
    return ((l.x1 - l.x0) * (p.y - l.y0) - (l.y1 - l.y0) * (p.x - l.x0)) / length;
}

inline double pointMinDistToLine(const Point2D p, const Line l) {
    const double ax = p.x - l.x0, ay = p.y - l.y0;
    if ((l.x1 - l.x0) * ax + (l.y1 - l.y0) * ay < 0.) return norm(ax, ay);

    const double bx = p.x - l.x1, by = p.y - l.y1;
    if ((l.x0 - l.x1) * bx + (l.y0 - l.y1) * by < 0.) return norm(bx, by);
    return fabs(pointPerpDistToLine(p, l));
}

inline double boxDistToLine(const BoundingBox b, const Line l) {

    // Test each edge for intersection with the segment.
    vector<Line> lines = {{b.xmax, b.ymax, b.xmin, b.ymax},
                          {b.xmin, b.ymax, b.xmin, b.ymin},
                          {b.xmin, b.ymin, b.xmax, b.ymin},
                          {b.xmax, b.ymin, b.xmax, b.ymax}};
    for (int i = 0; i < 4; i++) {
        auto line = lines[i];
        if (linesIntersect(line, l)) return 0.;
    }

    // Find the minimum distance from the four corners to the line.
    double minDist = 1e9;
    vector<Point2D> points = {{b.xmin, b.ymin}, {b.xmin, b.ymax}, {b.xmax, b.ymin}, {b.xmax, b.ymax}};
    for (int i = 0; i < 4; i++) {
        auto point = points[i];
        auto dist = fabs(pointPerpDistToLine(point, l));
        if (dist < minDist) {
            minDist = dist;
        }
    }
    return minDist; // Intersections use the finite segment, while perpendicular distances use the infinite line.
}

// Extend both ends of a segment by length.
inline Line extendLine(const Line l, const double length) {
    if (lineLength(l) == 0) return l;

    double dir = atan2(l.y1 - l.y0, l.x1 - l.x0);
    Line res = l;
    res.x0 -= length * cos(dir);
    res.y0 -= length * sin(dir);
    res.x1 += length * cos(dir);
    res.y1 += length * sin(dir);
    return res;
}


// Compare segment orientations within angleTolerance.
inline bool isSameLine(const Line line1, const Line line2, const double angleTolerance = 0.1, const double extendLength = 0.5, const double maxPerpDist = 0.2, const double maxPointDist = 0.5) {

    auto l1 = extendLine(line1, extendLength);
    auto l2 = extendLine(line2, extendLength);

    Point2D A = {l1.x0, l1.y0};
    Point2D B = {l1.x1, l1.y1};

    return angleBetweenLines(l1, l2) < angleTolerance
        && fabs(pointPerpDistToLine(A, l2)) < maxPerpDist
        && fabs(pointPerpDistToLine(B, l2)) < maxPerpDist
        && (
            pointMinDistToLine(A, l2) < maxPointDist
            || pointMinDistToLine(B, l2) < maxPointDist
            || linesIntersect(l1, l2)
        );
}

// Estimate how closely segment l1 follows line l2.
inline double probPartOfLine(const Line l1, const Line l2) {
    Point2D p0 = {l1.x0, l1.y0};
    Point2D p1 = {l1.x1, l1.y1};

    auto dist = (pointMinDistToLine(p0, l2) + pointMinDistToLine(p1, l2))/2;
    // return sigmoid(dist, 0.5, 8);
    return cap(1 - dist / 3.0, 1, 0);
}


inline Line mergeLines(const Line l1, const Line l2) {
    Line res;

    vector<Point2D> points = {{l1.x0, l1.y0}, {l1.x1, l1.y1}, {l2.x0, l2.y0}, {l2.x1, l2.y1}};

    double maxDist = 0;
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            auto dist = norm(points[i].x - points[j].x, points[i].y - points[j].y);
            if (dist > maxDist) {
                maxDist = dist;
                res.x0 = points[i].x;
                res.y0 = points[i].y;
                res.x1 = points[j].x;
                res.y1 = points[j].y;
            }
        }
    }
    return res;
}

/**
 * @brief Fit y = ax + b.
 *
 * @param x Independent samples.
 * @param y Dependent samples.
 * @param calcR2 Compute the coefficient of determination.
 * @return Slope, intercept and R squared.
 */
inline vector<double> linearFit(const vector<double>& x, const vector<double>& y, bool calcR2 = false) {
    const int n = x.size();
    if (n < 2 || n != y.size()) return {0, 0, 0};

    double sum_x = 0, sum_y = 0, sum_xy = 0, sum_xx = 0;

    for(int i = 0; i < n; ++i) {
        sum_x += x[i];
        sum_y += y[i];
        sum_xy += x[i] * y[i];
        sum_xx += x[i] * x[i];
    }

    // Compute slope and intercept.
    double denominator = n * sum_xx - sum_x * sum_x;
    double a = denominator == 0 ? 0 : (n * sum_xy - sum_x * sum_y) / denominator;
    double b = (sum_y - a * sum_x) / n;

    vector<double> res = {a, b};

    // Compute R squared.
    if (calcR2) {
        double y_mean = sum_y / n;
        double ss_tot = 0, ss_res = 0;
        for(int i = 0; i < n; ++i) {
            double y_pred = a * x[i] + b;
            ss_res += (y[i] - y_pred) * (y[i] - y_pred);
            ss_tot += (y[i] - y_mean) * (y[i] - y_mean);
        }
        double r_squared = ss_tot == 0 ? 0 : 1 - ss_res / ss_tot;
        res.push_back(r_squared);
    }

    return res;
}
