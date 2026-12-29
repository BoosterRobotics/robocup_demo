#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace booster_vision::field_lines {

using Point = Eigen::Vector2f;
struct Spot {
    Point pixel, ground; // image pixels and robot-relative metres, respectively
};
struct Line {
    Spot first, last;
};

// Camera callbacks use the same (possibly distorted) optics as object detection.
struct Camera {
    Eigen::Matrix3f rotation; // optical frame to robot ground frame
    Eigen::Vector3f origin;
    std::function<Eigen::Vector3f(const Point&)> ray;
    std::function<Point(const Eigen::Vector3f&)> pixel;
    bool toGround(const Point& pixel, Point& ground) const;
    bool toImage(const Point& ground, Point& pixel) const;
};

struct Image {
    const uint8_t* bgr;
    int width, height;
    std::size_t stride;
};

struct Parameters {
    float width = .05f; // painted width, metres
    float circleRadius = 0.f; // Required from the pitch preset at startup.
};

std::vector<Line> extract(Image image, const Camera& camera, const Parameters& parameters);

} // namespace booster_vision::field_lines
