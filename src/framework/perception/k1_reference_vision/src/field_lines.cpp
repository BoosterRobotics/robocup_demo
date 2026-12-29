// K1 adaptation of B-Human LinePerceptor (Felix Thielke, Lukas Monnerjahn)
// and RelativeFieldColors, BHumanCodeRelease 8ab2b6e5. See LICENSE.bhuman.
// Scan BGR directly instead of requiring B-Human's ECImage/blackboard. All
// geometry and fitting thresholds here use metres instead of millimetres.
#include "booster_vision/field_lines.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace booster_vision::field_lines {

bool Camera::toGround(const Point& uv, Point& ground) const {
    const Eigen::Vector3f direction = rotation * ray(uv);
    if (!(origin.z() > 0 && direction.z() < -1e-5f)) return false;
    ground = origin.head<2>() - direction.head<2>() * (origin.z() / direction.z());
    return ground.allFinite() && ground.squaredNorm() <= 64.f;
}

bool Camera::toImage(const Point& ground, Point& uv) const {
    const Eigen::Vector3f p = rotation.transpose() * (Eigen::Vector3f(ground.x(), ground.y(), 0) - origin);
    if (!(p.z() > 1e-5f)) return false;
    uv = pixel(p);
    return uv.allFinite();
}

namespace {
constexpr int minSpots = 4;
constexpr float maxFitError = .05f;
constexpr float minLength = .35f; // downstream FieldTracking rejects shorter segments
constexpr int scanStep = 4;

Point normal(const Point& d) { return {-d.y(), d.x()}; }

struct Color {
    int luminance, saturation;
    bool field;
};

Color colorAt(const Image& image, int x, int y) {
    const auto* p = image.bgr + y * image.stride + 3 * x;
    const int b = p[0], g = p[1], r = p[2];
    const int high = std::max({b, g, r}), low = std::min({b, g, r});
    const int saturation = 255 * (high - low) / std::max(1, high);
    const int luminance = (29*b + 150*g + 77*r) >> 8;
    return {luminance, saturation, g > r && g > b && saturation >= 35 && luminance <= 200};
}

struct Colors {
    int minWhite = 90, maxSaturation = 100;

    explicit Colors(const Image& image) {
        int count = 0, light = 0, saturation = 0;
        for (int y = 0; y < image.height; y += 8)
            for (int x = 0; x < image.width; x += 8) {
                const auto c = colorAt(image, x, y);
                light += c.luminance;
                saturation += c.saturation;
                ++count;
            }
        minWhite = std::max(minWhite, light / count);
        maxSaturation = std::min(maxSaturation, saturation / count);
    }

    bool white(Color c) const {
        return c.luminance >= minWhite && c.saturation <= maxSaturation;
    }
    bool contrast(Color c, Color turf) const {
        return white(c) && turf.field && c.luminance >= turf.luminance + 15 &&
               c.saturation + 15 <= turf.saturation;
    }
};

struct Candidate {
    Spot first, last;
    int count = 0;
    Point mean = Point::Zero(), direction = Point::Zero();
    float xx = 0, xy = 0, yy = 0;

    // Orthogonal least squares on ground spots, with incremental centered sums.
    void add(const Spot& spot) {
        if (!count) first = spot;
        last = spot;
        const Point d = spot.ground - mean;
        mean += d / static_cast<float>(++count);
        const Point e = spot.ground - mean;
        xx += d.x()*e.x();
        xy += d.x()*e.y();
        yy += d.y()*e.y();
        if (count > 1) {
            const float angle = .5f * std::atan2(2*xy, xx-yy);
            direction = {std::cos(angle), std::sin(angle)};
        }
    }
    float distance(const Point& p) const { return std::abs(normal(direction).dot(p - mean)); }
    Point project(const Point& p) const { return mean + direction * direction.dot(p - mean); }
};

class Perceptor {
    Image image;
    const Camera& camera;
    const Parameters& params;
    Colors colors;
    std::vector<Spot> spots;
    std::vector<Line> lines;

    bool inside(const Point& uv) const {
        return uv.x() >= 0 && uv.y() >= 0 && uv.x() <= image.width-1 && uv.y() <= image.height-1;
    }
    Color sample(const Point& uv) const {
        return colorAt(image, std::lround(uv.x()), std::lround(uv.y()));
    }

    // Check the white stripe against the local turf on its normal, accounting
    // for foreshortening. Crossings can obscure one or both reference pixels.
    bool isWhite(const Spot& a, const Spot& b, const Point& n) const {
        const int steps = std::max(2, static_cast<int>(std::ceil((b.pixel-a.pixel).norm() / 8.f)));
        int missed = 0;
        for (int i = 0; i <= steps; ++i) {
            const Point uv = a.pixel + (b.pixel-a.pixel) * (static_cast<float>(i)/steps);
            const auto c = sample(uv);
            Point ground;
            bool valid = false;
            if (colors.white(c) && camera.toGround(uv, ground)) {
                for (float sign : {-1.f, 1.f}) {
                    Point ref;
                    if (camera.toImage(ground + sign * 2.f * params.width * n, ref) && inside(ref) &&
                        colors.contrast(c, sample(ref))) {
                        valid = true;
                        break;
                    }
                }
            }
            if (!valid && ++missed * 4 > steps + 1) return false;
        }
        return true;
    }

    void connect(const Spot& spot, bool horizontal, std::vector<Candidate>& candidates) {
        const int axis = horizontal ? 1 : 0;
        Candidate* best = nullptr;
        float bestError = maxFitError;
        for (auto& c : candidates) {
            const Point delta = spot.pixel - c.last.pixel;
            if (delta[axis] <= 0) continue;
            const Point d = spot.ground - c.last.ground;
            if (d.squaredNorm() < 1e-8f) continue;
            if (c.count == 1 && (delta[axis] > scanStep || std::abs(delta[1-axis]) > delta[axis])) continue;
            const float error = c.count == 1 ? maxFitError : c.distance(spot.ground);
            if (error > bestError) continue;
            if (c.count > 2 && std::abs(d.normalized().dot(c.direction)) < .7071f) continue;
            if (!isWhite(c.last, spot, normal(c.count > 2 ? c.direction : d.normalized()))) continue;
            best = &c;
            bestError = error;
        }
        if (!best) {
            candidates.emplace_back();
            best = &candidates.back();
        }
        best->add(spot);
    }

    void scan(bool horizontal) {
        std::vector<Candidate> candidates;
        const int length = horizontal ? image.width : image.height;
        const int rows = horizontal ? image.height : image.width;
        std::vector<Color> row(length);
        for (int j = scanStep/2; j < rows; j += scanStep) {
            // An unmatched spot can only seed a segment on the next scanline.
            candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [&](const Candidate& c) {
                return c.count == 1 && j - c.last.pixel[horizontal ? 1 : 0] > scanStep;
            }), candidates.end());
            for (int i = 0; i < length; ++i)
                row[i] = horizontal ? colorAt(image, i, j) : colorAt(image, j, i);
            for (int i = 0; i < length;) {
                if (!colors.white(row[i])) { ++i; continue; }
                const int start = i;
                while (i < length && colors.white(row[i])) ++i;
                const float mid = (start + i - 1) * .5f;
                const auto white = row[static_cast<int>(mid)];
                // Skip narrow transition regions from blur / NV12 chroma subsampling.
                int left = start-1, right = i;
                while (left >= 0 && start-left <= 2 && !row[left].field) --left;
                while (right < length && right-i < 2 && !row[right].field) ++right;
                if (left < 0 || right >= length || !colors.contrast(white, row[left]) ||
                    !colors.contrast(white, row[right])) continue;

                Spot s;
                const float fixed = static_cast<float>(j);
                s.pixel = horizontal ? Point(mid, fixed) : Point(fixed, mid);
                if (!camera.toGround(s.pixel, s.ground) || s.ground.squaredNorm() < 1e-6f) continue;
                const Point radial = s.ground.normalized() * params.width;
                Point edge;
                if (!camera.toImage(s.ground + (horizontal ? normal(radial) : radial), edge)) continue;
                const float expected = (edge-s.pixel).norm();
                if (std::abs(expected - (i-start)) > 20.f || i-start > expected*3.f + 2.f) continue;
                const int green = std::max(2, static_cast<int>(4*expected));
                int l = left, r = right;
                while (l >= 0 && left-l < green && row[l].field) --l;
                while (r < length && r-right < green && row[r].field) ++r;
                if ((l >= 0 && left-l < green) || (r < length && r-right < green)) continue;
                spots.push_back(s);
                connect(s, horizontal, candidates);
            }
        }
        for (const auto& c : candidates) {
            if (c.count < minSpots) continue;
            Line line;
            line.first.ground = c.project(c.first.ground);
            line.last.ground = c.project(c.last.ground);
            if ((line.last.ground-line.first.ground).norm() < minLength ||
                !camera.toImage(line.first.ground, line.first.pixel) || !inside(line.first.pixel) ||
                !camera.toImage(line.last.ground, line.last.pixel) || !inside(line.last.pixel) ||
                !isWhite(line.first, line.last, normal(c.direction))) continue;
            // Merge coincident horizontal/vertical detections only across white paint.
            bool merged = false;
            for (auto& other : lines) {
                if (c.distance(other.first.ground) > maxFitError || c.distance(other.last.ground) > maxFitError)
                    continue;
                Spot lo = line.first, hi = line.last;
                const Point axis = hi.ground - lo.ground;
                for (const auto& end : {other.first, other.last}) {
                    if (axis.dot(end.ground-lo.ground) < 0) lo = end;
                    if (axis.dot(end.ground-hi.ground) > 0) hi = end;
                }
                if (!isWhite(lo, hi, normal(c.direction))) continue;
                other = {lo, hi};
                merged = true;
                break;
            }
            if (!merged) lines.push_back(line);
        }
    }

    // The UKF map contains only straight segments. Seed a known-radius circle
    // from each chord and test the other spots. Require continuous angular
    // coverage: a few unrelated line intersections must not validate a circle.
    void removeCircle() {
        if (spots.size() < 10) return;
        const float r = params.circleRadius;
        Point bestCenter = Point::Zero();
        int bestSupport = 9;
        for (const auto& line : lines) {
            const Point d = line.last.ground - line.first.ground;
            if (d.norm() >= 2*r) continue;
            const Point mid = (line.first.ground + line.last.ground) * .5f;
            const Point offset = normal(d.normalized()) * std::sqrt(std::max(0.f, r*r - .25f*d.squaredNorm()));
            for (float sign : {-1.f, 1.f}) {
                const Point center = mid + sign * offset;
                int support = 0;
                std::array<bool, 36> bins{};
                for (const auto& s : spots) {
                    const Point v = s.ground - center;
                    if (std::abs(v.norm()-r) > maxFitError) continue;
                    ++support;
                    const float angle = std::atan2(v.y(), v.x()) + 3.141593f;
                    bins[static_cast<int>(angle * 18.f / 3.141593f) % 36] = true;
                }
                if (support <= bestSupport) continue;
                int run = 0;
                for (int i = 0; i < 36+5; ++i) {
                    run = bins[i % 36] ? run+1 : 0;
                    if (run >= 6) {
                        bestSupport = support;
                        bestCenter = center;
                        break;
                    }
                }
            }
        }
        if (bestSupport < 10) return;
        const auto onCircle = [&](const Point& p) { return std::abs((p-bestCenter).norm()-r) <= .15f; };
        lines.erase(std::remove_if(lines.begin(), lines.end(), [&](const Line& l) {
            return onCircle(l.first.ground) && onCircle(l.last.ground) &&
                   onCircle((l.first.ground+l.last.ground)*.5f);
        }), lines.end());
    }

public:
    Perceptor(Image image, const Camera& camera, const Parameters& params)
        : image(image), camera(camera), params(params), colors(image) {}
    std::vector<Line> run() {
        scan(true);
        scan(false);
        removeCircle();
        std::sort(lines.begin(), lines.end(), [](const Line& a, const Line& b) {
            return (a.first.ground-a.last.ground).squaredNorm() > (b.first.ground-b.last.ground).squaredNorm();
        });
        return std::move(lines);
    }
};
} // namespace

std::vector<Line> extract(Image image, const Camera& camera, const Parameters& params) {
    if (!image.bgr || image.width < 4 || image.height < 4 ||
        image.stride < 3u * image.width || !camera.ray || !camera.pixel ||
        !camera.rotation.allFinite() || !camera.origin.allFinite() ||
        !(params.width > 0 && params.circleRadius > 0)) return {};
    return Perceptor(image, camera, params).run();
}

} // namespace booster_vision::field_lines
