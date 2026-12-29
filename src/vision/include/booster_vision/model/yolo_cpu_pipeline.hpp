#pragma once

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>
#include <opencv2/opencv.hpp>

#include "booster_vision/model/data_types.h"

namespace booster_vision {

// One instance per model/worker. Preserve the existing top-left padding,
// uint8 INTER_LINEAR resize, RGB order and float normalization exactly.
class YoloCpuPreprocessor {
public:
    void Prepare(const cv::Mat &image, int input_size, float *output) {
        CV_Assert(!image.empty() && image.type() == CV_8UC3 && input_size > 0);
        const int side = std::max(image.cols, image.rows);
        if (source_size_ != image.size()) {
            padded_.create(side, side, CV_8UC3);
            padded_.setTo(cv::Scalar(114, 114, 114));
            source_size_ = image.size();
        }
        cv::Mat roi = padded_(cv::Rect(0, 0, image.cols, image.rows));
        cv::cvtColor(image, roi, cv::COLOR_BGR2RGB);
        cv::resize(padded_, resized_, cv::Size(input_size, input_size), 0, 0, cv::INTER_LINEAR);
        // Split while still uint8: avoid writing and rereading a full interleaved
        // float image. Each channel uses the same OpenCV conversion/rounding.
        cv::split(resized_, channels_);
        const size_t area = static_cast<size_t>(input_size) * input_size;
        for (size_t c = 0; c < 3; ++c) {
            cv::Mat plane(input_size, input_size, CV_32F, output + c * area);
            channels_[c].convertTo(plane, CV_32F, 1.0 / 255.0);
        }
    }

private:
    cv::Size source_size_;
    cv::Mat padded_, resized_, channels_[3];
};

// Decode [1, 4 + classes, candidates] directly, without transposing the tensor
// or constructing a cv::Mat/minMaxLoc call for each candidate.
class YoloCpuDecoder {
public:
    std::vector<DetectionRes> Decode(const float *output, int channels, int candidates,
                                     float factor_x, float factor_y, cv::Size image_size,
                                     float confidence, float nms_score, float nms_iou) {
        CV_Assert(output && channels > 4 && candidates > 0);
        scores_.assign(candidates, -std::numeric_limits<float>::infinity());
        labels_.assign(candidates, 0);
        for (int c = 4; c < channels; ++c) {
            const float *class_scores = output + static_cast<size_t>(c) * candidates;
            for (int i = 0; i < candidates; ++i) {
                // Strict comparison preserves minMaxLoc's first-class tie break.
                if (class_scores[i] > scores_[i]) {
                    scores_[i] = class_scores[i];
                    labels_[i] = c - 4;
                }
            }
        }
        boxes_.clear();
        confidences_.clear();
        class_ids_.clear();
        for (int i = 0; i < candidates; ++i) {
            if (!(scores_[i] > confidence)) continue;
            const float x = output[i];
            const float y = output[candidates + i];
            const float w = output[2 * candidates + i];
            const float h = output[3 * candidates + i];
            const int left = static_cast<int>((x - 0.5f * w) * factor_x);
            const int top = static_cast<int>((y - 0.5f * h) * factor_y);
            const int width = static_cast<int>(w * factor_x);
            const int height = static_cast<int>(h * factor_y);
            const int clipped_left = std::max(0, left);
            const int clipped_top = std::max(0, top);
            const int clipped_width = std::min(image_size.width, left + width) - clipped_left;
            const int clipped_height = std::min(image_size.height, top + height) - clipped_top;
            if (clipped_width < 3 || clipped_height < 3) continue;
            boxes_.emplace_back(clipped_left, clipped_top, clipped_width, clipped_height);
            confidences_.push_back(scores_[i]);
            class_ids_.push_back(labels_[i]);
        }
        kept_.clear();
        cv::dnn::NMSBoxes(boxes_, confidences_, nms_score, nms_iou, kept_);
        std::vector<DetectionRes> detections;
        detections.reserve(kept_.size());
        for (const int i : kept_) {
            DetectionRes detection;
            detection.bbox = boxes_[i];
            detection.confidence = confidences_[i];
            detection.class_id = class_ids_[i];
            detections.push_back(std::move(detection));
        }
        return detections;
    }

private:
    std::vector<float> scores_, confidences_;
    std::vector<int> labels_, class_ids_, kept_;
    std::vector<cv::Rect> boxes_;
};

} // namespace booster_vision
