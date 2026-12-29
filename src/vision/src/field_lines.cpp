// Adapted from B-Human's ScanLineRegionizer, RelativeFieldColors and LinePerceptor
// (Felix Thielke, Lukas Monnerjahn et al.). Copyright (c) 2026 B-Human. See ../LICENSE.bhuman.
#include "booster_vision/field_lines.hpp"

#include <algorithm>
#include <cmath>

namespace booster_vision {
namespace {
using Point = cv::Point2f;
constexpr float kMaxFitError = .05f; // metres
constexpr int kMinSpots = 4;
constexpr int kScanStep = 4; // pixels at K1 resolution
constexpr float kMinLength = .15f;
constexpr float kMaxRange = 8.f;
constexpr float kWidthTolerancePx = 20.f;

struct Camera {
    const Intrinsics& intr;
    cv::Matx33f rotation;
    cv::Vec3f origin;

    bool ground(Point pixel, Point& out) const {
        const cv::Vec3f ray = rotation * cv::Vec3f(intr.BackProject(pixel));
        if (!(ray[2] < -1e-4f))
            return false;
        const auto p = origin - ray * (origin[2] / ray[2]);
        out = {p[0], p[1]};
        return out.dot(out) <= kMaxRange * kMaxRange;
    }

    bool project(Point p, Point& pixel) const {
        const auto ray = rotation.t() * (cv::Vec3f(p.x, p.y, 0.f) - origin);
        if (!(ray[2] > 0.f))
            return false;
        pixel = intr.Project(cv::Point3f(ray));
        return std::isfinite(pixel.x) && std::isfinite(pixel.y);
    }
};

enum class Color { field, white, other };
struct Region {
    Color color;
    int begin, end; // half open
    int luminance;
    int size() const { return end - begin; }
};

int luminance(const cv::Vec3b& bgr) { return (bgr[0] + 2 * bgr[1] + bgr[2]) / 4; }

Color classify(const cv::Vec3b& bgr) {
    const int b = bgr[0], g = bgr[1], r = bgr[2];
    const int high = std::max({r, g, b}), low = std::min({r, g, b});
    if (luminance(bgr) >= 75 && 3 * (high - low) <= high)
        return Color::white;
    if (g >= 30 && g > r + 6 && g > b + 2 && 5 * (g - low) >= g)
        return Color::field;
    return Color::other;
}

struct Spot {
    Point pixel, ground;
    Point scan_delta; // metres per pixel along this scan, for checking the fitted line width
    int pixels;
};

struct Candidate {
    std::vector<Spot> spots;
    Point mean, direction;
    float xx = 0, xy = 0, yy = 0;

    // Incremental orthogonal least-squares fit in the ground plane.
    void add(const Spot& s) {
        spots.push_back(s);
        const Point delta = s.ground - mean;
        mean += delta * (1.f / spots.size());
        const Point centered = s.ground - mean;
        xx += delta.x * centered.x;
        xy += delta.x * centered.y;
        yy += delta.y * centered.y;
        const float angle = .5f * std::atan2(2.f * xy, xx - yy);
        direction = {std::cos(angle), std::sin(angle)};
    }

    float error(Point p) const { return std::abs(direction.cross(p - mean)); }
    Point onLine(Point p) const { return mean + direction * (p - mean).dot(direction); }
};

bool isWhite(const cv::Mat& image, Point p) {
    return p.x >= 0 && p.x <= image.cols - 1 && p.y >= 0 && p.y <= image.rows - 1 &&
           classify(image.at<cv::Vec3b>(cvRound(p.y), cvRound(p.x))) == Color::white;
}

bool whiteBetween(const cv::Mat& image, Point a, Point b) {
    const int steps = std::max(2, cvCeil(cv::norm(b - a) / 3.));
    int white = 0;
    for (int i = 1; i < steps; ++i)
        white += isWhite(image, a + (b - a) * (float(i) / steps));
    return 4 * white >= 3 * (steps - 1);
}

// A short arc can fit a straight line. Check for continued white paint along the
// known centre circle on either side of its chord, outside the straight stripe.
bool onCircle(const Camera& camera, const cv::Mat& image, const FieldLine& line,
              const FieldLineParameters& params) {
    const Point chord = line.end - line.start;
    const float length = cv::norm(chord), radius = params.circle_radius;
    if (length >= 2 * radius || length * length > 8 * radius * kMaxFitError * 2)
        return false;
    const Point uv = line.end_uv - line.start_uv;
    const float uvLength = cv::norm(uv);
    const Point tangent = chord * (1.f / length);
    const Point mid = (line.start + line.end) * .5f;
    for (float sign : {-1.f, 1.f}) {
        const Point normal(-sign * tangent.y, sign * tangent.x);
        // Mean sagitta of a shallow arc relative to its tangent.
        const Point center = mid + normal * (radius - length * length / (24 * radius));
        int white = 0;
        for (int i = -10; i <= 10; ++i) {
            const float angle = i * .09f;
            const Point p = center + (tangent * std::sin(angle) - normal * std::cos(angle)) * radius;
            if (std::abs(normal.dot(p - mid)) <= params.width)
                continue;
            Point pixel;
            if (!camera.project(p, pixel))
                continue;
            // A thin arc may shift one pixel after fitting and reprojecting.
            // Only search adjacent pixels away from the straight stripe itself.
            const bool away = std::abs(uv.cross(pixel - line.start_uv)) > 2.f * uvLength;
            if (isWhite(image, pixel) ||
                (away && (isWhite(image, pixel + Point(1, 0)) || isWhite(image, pixel - Point(1, 0)) ||
                          isWhite(image, pixel + Point(0, 1)) || isWhite(image, pixel - Point(0, 1)))))
                ++white;
        }
        if (white >= 5)
            return true;
    }
    return false;
}

void finish(const Candidate& candidate, const Camera& camera, const cv::Mat& image,
            const FieldLineParameters& params, std::vector<FieldLine>& lines) {
    if (candidate.spots.size() < kMinSpots)
        return;
    FieldLine line;
    int supported = 0;
    size_t first = 0, last = 0;
    for (size_t i = 0; i < candidate.spots.size(); ++i) {
        const auto& spot = candidate.spots[i];
        const float scale = std::abs(candidate.direction.cross(spot.scan_delta));
        // B-Human allows 20 pixels of deviation. Bound it on the ground as well:
        // K1 pitches can have 5-12 cm paint and a distant stripe may span just one pixel.
        const float width = spot.pixels * scale;
        const float tolerance = std::min(kWidthTolerancePx * scale, .12f);
        if (width + scale < .35f * params.width || width > params.width + tolerance + scale ||
            candidate.error(spot.ground) > kMaxFitError)
            continue;
        const Point ground = candidate.onLine(spot.ground);
        Point pixel;
        if (!camera.project(ground, pixel) || !isWhite(image, pixel))
            continue;
        if (!supported) {
            first = i;
            line.start = ground;
            line.start_uv = pixel;
        }
        ++supported;
        last = i;
        line.end = ground;
        line.end_uv = pixel;
    }
    // Trim unreliable ends. A few pixels near the horizon can project to a
    // long, poorly oriented chord, even when the metric length passes.
    if (supported < kMinSpots || 4 * supported < 3 * int(last - first + 1) ||
        cv::norm(line.end - line.start) < kMinLength || cv::norm(line.end_uv - line.start_uv) < 20 ||
        onCircle(camera, image, line, params))
        return;
    lines.push_back(line);
}

void scan(const cv::Mat& image, const Camera& camera, const FieldLineParameters& params, bool rows,
          std::vector<FieldLine>& lines) {
    const int count = rows ? image.rows : image.cols, size = rows ? image.cols : image.rows;
    const Point axis = rows ? Point(1, 0) : Point(0, 1);
    std::vector<Candidate> active;
    std::vector<Region> regions;
    for (int index = kScanStep / 2; index < count; index += kScanStep) {
        const auto point = [&](float offset) { return rows ? Point(offset, index) : Point(index, offset); };
        // Keep established candidates across short gaps (e.g. a crossing).
        active.erase(std::remove_if(active.begin(), active.end(),
                                    [&](const Candidate& c) {
                                        const Point last = c.spots.back().pixel;
                                        if (index - (rows ? last.y : last.x) <=
                                            kScanStep * (c.spots.size() == 1 ? 1 : 6))
                                            return false;
                                        finish(c, camera, image, params, lines);
                                        return true;
                                    }),
                     active.end());

        regions.clear();
        for (int j = 0; j < size; ++j) {
            const auto& pixel = rows ? image.at<cv::Vec3b>(index, j) : image.at<cv::Vec3b>(j, index);
            const auto color = classify(pixel);
            if (regions.empty() || regions.back().color != color)
                regions.push_back({color, j, j, 0});
            ++regions.back().end;
            regions.back().luminance += luminance(pixel);
        }
        for (int j = 1; j + 1 < int(regions.size()); ++j) {
            const Region& stripe = regions[j];
            if (stripe.color != Color::white)
                continue;
            int left = j - 1, right = j + 1;
            while (left > 0 && j - left <= 2 && regions[left].size() <= 2)
                --left;
            while (right + 1 < int(regions.size()) && right - j <= 2 && regions[right].size() <= 2)
                ++right;
            const auto& before = regions[left];
            const auto& after = regions[right];
            const int brightness = stripe.luminance / stripe.size();
            if (before.color != Color::field || after.color != Color::field ||
                brightness < 22 + std::max(before.luminance / before.size(), after.luminance / after.size()))
                continue;

            Spot spot;
            spot.pixel = point(.5f * (stripe.begin + stripe.end - 1));
            spot.pixels = stripe.size();
            Point next;
            if (!camera.ground(spot.pixel, spot.ground) || !camera.ground(spot.pixel + axis, next))
                continue;
            spot.scan_delta = next - spot.ground;
            const float step_size = cv::norm(spot.scan_delta);
            if (!(step_size > 0))
                continue;
            const float green = std::max(2.f, 4 * params.width / step_size);
            if ((before.size() < green && before.begin != 0) || (after.size() < green && after.end != size))
                continue;

            Candidate* best = nullptr;
            float best_error = kMaxFitError;
            for (auto& candidate : active) {
                const auto& last = candidate.spots.back();
                const Point delta = spot.pixel - last.pixel;
                const float along = std::abs(delta.dot(axis)), across = std::abs(delta.cross(axis));
                if (across == 0 || along > across + 1)
                    continue;
                const Point step = spot.ground - last.ground;
                const bool seed = candidate.spots.size() == 1;
                const float error = seed ? kMaxFitError : candidate.error(spot.ground);
                if (error > best_error ||
                    (!seed && std::abs(candidate.direction.dot(step)) < .707f * cv::norm(step)) ||
                    !whiteBetween(image, last.pixel, spot.pixel))
                    continue;
                best_error = error;
                best = &candidate;
            }
            if (!best) {
                active.emplace_back();
                best = &active.back();
            }
            best->add(spot);
        }
    }
    for (const auto& c : active)
        finish(c, camera, image, params, lines);
}

} // namespace

std::vector<FieldLine> ExtractFieldLines(const cv::Mat& bgr, const Intrinsics& intr,
                                         const cv::Matx44f& transform, const FieldLineParameters& params) {
    if (bgr.empty() || bgr.type() != CV_8UC3 || !(intr.fx > 0 && intr.fy > 0 && transform(2, 3) > 0) ||
        !std::isfinite(intr.fx) || !std::isfinite(intr.fy) || !std::isfinite(intr.cx) ||
        !std::isfinite(intr.cy) || !cv::checkRange(transform) ||
        !(params.width > 0 && params.circle_radius > params.width) || !std::isfinite(params.circle_radius))
        return {};
    const auto n = intr.distortion_coeffs.size();
    if (intr.model != Intrinsics::kNone &&
        ((n != 5 && n != 8 && n != 12 && n != 14) ||
         !std::all_of(intr.distortion_coeffs.begin(), intr.distortion_coeffs.end(),
                      [](float value) { return std::isfinite(value); })))
        return {};
    const Camera camera{
        intr, transform.get_minor<3, 3>(0, 0), {transform(0, 3), transform(1, 3), transform(2, 3)}};
    std::vector<FieldLine> lines;
    scan(bgr, camera, params, true, lines);
    scan(bgr, camera, params, false, lines);
    // The UKF consumes a bounded number of observations. Keep long segments
    // first and remove overlapping detections from the two scan directions.
    std::sort(lines.begin(), lines.end(), [](const auto& a, const auto& b) {
        return cv::norm(a.end - a.start) > cv::norm(b.end - b.start);
    });
    std::vector<FieldLine> result;
    for (const auto& line : lines) {
        const bool duplicate = std::any_of(result.begin(), result.end(), [&](const auto& prev) {
            const Point d = prev.end - prev.start;
            const Point mid = (line.start + line.end) * .5f - prev.start;
            return mid.dot(d) >= 0 && mid.dot(d) <= d.dot(d) &&
                   std::max(std::abs(d.cross(line.start - prev.start)),
                            std::abs(d.cross(line.end - prev.start))) <= kMaxFitError * cv::norm(d);
        });
        if (!duplicate)
            result.push_back(line);
    }
    return result;
}
} // namespace booster_vision
