#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace depth_obstacles {

enum class Encoding { millimeters16, meters32 };

// Non-owning sensor image view: honor row padding, byte order and unaligned
// buffers without converting/copying the full image just to sample a few pixels.
class ImageView {
public:
    ImageView(const uint8_t *data, std::size_t size, uint32_t width, uint32_t height,
              uint32_t step, bool bigEndian, Encoding encoding)
        : data_(data), width_(width), height_(height), step_(step), encoding_(encoding) {
        const std::size_t bytes = encoding == Encoding::millimeters16 ? 2 : 4;
        if (!data || !width || !height || !step || width > step / bytes || height > size / step)
            throw std::invalid_argument("Invalid depth image dimensions, stride or buffer length");
        const uint16_t one = 1;
        swap_ = bigEndian != (*reinterpret_cast<const uint8_t *>(&one) == 0);
    }
    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    float meters(uint32_t x, uint32_t y) const {
        const auto *row = data_ + static_cast<std::size_t>(y) * step_;
        if (encoding_ == Encoding::millimeters16) {
            uint16_t value;
            std::memcpy(&value, row + static_cast<std::size_t>(x) * 2, 2);
            if (swap_) value = static_cast<uint16_t>((value >> 8) | (value << 8));
            // Match OpenCV's CV_16U -> CV_32F conversion, including rounding
            // at grid/height boundaries: convertScale uses a float scale.
            return value * .001f;
        }
        uint32_t bits;
        std::memcpy(&bits, row + static_cast<std::size_t>(x) * 4, 4);
        if (swap_) bits = (bits >> 24) | ((bits >> 8) & 0xff00u) |
                          ((bits << 8) & 0xff0000u) | (bits << 24);
        float value;
        std::memcpy(&value, &bits, 4);
        return value;
    }
private:
    const uint8_t *data_;
    uint32_t width_, height_, step_;
    Encoding encoding_;
    bool swap_;
};

struct Parameters {
    double fx, fy, cx, cy;
    double gridSize, maxX, maxY, minHeight, exclusionX, exclusionY;
    double ballRadius, ballHeight, ballX, ballY;
    int sampleStep;
    bool ballKnown;
};

class Grid {
public:
    void fill(const ImageView &image, const Parameters &p, const Eigen::Matrix4d &camToRobot,
              bool collectPoints) {
        if (p.sampleStep <= 0 || !std::isfinite(p.fx) || !std::isfinite(p.fy) || p.fx <= 0 || p.fy <= 0 ||
            !std::isfinite(p.cx) || !std::isfinite(p.cy) || !camToRobot.allFinite() ||
            !std::isfinite(p.gridSize) || p.gridSize <= 0 ||
            !std::isfinite(p.maxX) || p.maxX <= 0 || !std::isfinite(p.maxY) || p.maxY <= 0)
            throw std::invalid_argument("Invalid depth sampling, intrinsics or grid parameters");
        const double nx = p.maxX / p.gridSize, ny = 2. * p.maxY / p.gridSize;
        if (nx < 1 || ny < 1 || nx >= std::numeric_limits<int>::max() || ny >= std::numeric_limits<int>::max())
            throw std::invalid_argument("Invalid depth grid dimensions");
        width_ = static_cast<int>(nx);
        height_ = static_cast<int>(ny);
        if (static_cast<std::size_t>(width_) > cells_.max_size() / height_)
            throw std::invalid_argument("Depth grid exceeds container capacity");
        cells_.resize(static_cast<std::size_t>(width_) * height_);
        std::fill(cells_.begin(), cells_.end(), 0); // retains capacity across frames
        points_.clear();
        if (collectPoints)
            points_.reserve(((static_cast<std::size_t>(image.width()) - 1) / p.sampleStep + 1) *
                            ((static_cast<std::size_t>(image.height()) - 1) / p.sampleStep + 1));
        const bool excludeBall = p.ballKnown && p.ballRadius > 0.;
        // Wider loop counters cannot wrap around at a uint32 image boundary.
        for (uint64_t y = 0; y < image.height(); y += p.sampleStep) {
            for (uint64_t x = 0; x < image.width(); x += p.sampleStep) {
                const float depth = image.meters(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
                if (!std::isfinite(depth) || depth <= 0) continue;
                const Eigen::Vector4d camera((x - p.cx) * depth / p.fx,
                                             (y - p.cy) * depth / p.fy, depth, 1.);
                const Eigen::Vector4d point = camToRobot * camera;
                if (collectPoints)
                    points_.push_back({static_cast<float>(point.x()), static_cast<float>(point.y()),
                                       static_cast<float>(point.z())});
                // Keep the original positive comparisons: NaNs must fail the
                // range check before any floating-to-integer grid conversion.
                if (!(point.z() > p.minHeight && point.x() >= 0 && point.x() < p.maxX &&
                      point.y() >= -p.maxY && point.y() < p.maxY)) continue;
                if (point.x() >= -p.exclusionX && point.x() <= p.exclusionX &&
                    point.y() >= -p.exclusionY && point.y() <= p.exclusionY) continue;
                if (excludeBall && std::abs(point.x() - p.ballX) < p.ballRadius &&
                    std::abs(point.y() - p.ballY) < p.ballRadius && point.z() < p.ballHeight) continue;
                const int gx = static_cast<int>(point.x() / p.gridSize);
                const int gy = static_cast<int>((point.y() + p.maxY) / p.gridSize);
                // Non-integral configured extents can leave a partial edge cell.
                if (gx < width_ && gy < height_) ++cells_[static_cast<std::size_t>(gx) * height_ + gy];
            }
        }
    }
    int width() const { return width_; }
    int height() const { return height_; }
    int at(int x, int y) const { return cells_[static_cast<std::size_t>(x) * height_ + y]; }
    const std::vector<int> &cells() const { return cells_; }
    const std::vector<std::array<float, 3>> &points() const { return points_; }
private:
    int width_ = 0, height_ = 0;
    std::vector<int> cells_;
    std::vector<std::array<float, 3>> points_;
};

} // namespace depth_obstacles
