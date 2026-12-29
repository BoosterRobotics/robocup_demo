#pragma once

#include "booster_vision/base/intrin.h"

#include <vector>

namespace booster_vision {

struct FieldLine {
    cv::Point2f start, end;       // Robot base frame, metres.
    cv::Point2f start_uv, end_uv; // Same endpoints in the input image, pixels.
};

struct FieldLineParameters {
    float width = 0.05f;
    float circle_radius = 1.5f;
};

std::vector<FieldLine> ExtractFieldLines(const cv::Mat& bgr, const Intrinsics& intrinsics,
                                         const cv::Matx44f& camera_to_base,
                                         const FieldLineParameters& parameters = {});

} // namespace booster_vision
