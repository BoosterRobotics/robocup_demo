// CPU-only regression tests: no ROS, CUDA, TensorRT, model files or robot IO.
#include <cstring>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

#include "booster_vision/model/yolo_cpu_pipeline.hpp"
#include "booster_vision/base/latest_frame_queue.hpp"
#include "booster_vision/base/performance_stats.hpp"

using namespace booster_vision;

static void Check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

static std::vector<float> OriginalPreprocess(const cv::Mat &image) {
    cv::Mat rgb;
    cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
    const int side = std::max(image.rows, image.cols);
    cv::Mat padded(side, side, CV_8UC3, cv::Scalar(114, 114, 114));
    rgb.copyTo(padded(cv::Rect(0, 0, image.cols, image.rows)));
    cv::Mat resized;
    cv::resize(padded, resized, cv::Size(640, 640), 0, 0, cv::INTER_LINEAR);
    resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);
    std::vector<float> result(3 * 640 * 640);
    for (int c = 0; c < 3; ++c) {
        cv::Mat plane(640, 640, CV_32F, result.data() + c * 640 * 640);
        cv::extractChannel(resized, plane, c);
    }
    return result;
}

static std::vector<DetectionRes> OriginalDecode(const std::vector<float> &output, int channels,
                                                int candidates, cv::Size size, float threshold) {
    cv::Mat tensor(channels, candidates, CV_32F, const_cast<float *>(output.data()));
    cv::Mat transposed;
    cv::transpose(tensor, transposed);
    std::vector<cv::Rect> boxes;
    std::vector<float> confidences;
    std::vector<int> classes, keep;
    const float factor = static_cast<float>(std::max(size.width, size.height)) / 640;
    for (int i = 0; i < candidates; ++i) {
        const float *data = transposed.ptr<float>(i);
        cv::Mat scores(1, channels - 4, CV_32F, const_cast<float *>(data + 4));
        double confidence;
        cv::Point label;
        cv::minMaxLoc(scores, nullptr, &confidence, nullptr, &label);
        if (confidence > threshold) {
            const int left = static_cast<int>((data[0] - 0.5f * data[2]) * factor);
            const int top = static_cast<int>((data[1] - 0.5f * data[3]) * factor);
            const int width = static_cast<int>(data[2] * factor);
            const int height = static_cast<int>(data[3] * factor);
            const int x = std::max(0, left), y = std::max(0, top);
            const int w = std::min(size.width, left + width) - x;
            const int h = std::min(size.height, top + height) - y;
            if (w < 3 || h < 3) continue;
            boxes.emplace_back(x, y, w, h);
            confidences.push_back(confidence);
            classes.push_back(label.x);
        }
    }
    cv::dnn::NMSBoxes(boxes, confidences, 0.25, 0.4, keep);
    std::vector<DetectionRes> result;
    for (const int i : keep) {
        DetectionRes detection;
        detection.bbox = boxes[i];
        detection.class_id = classes[i];
        detection.confidence = confidences[i];
        result.push_back(detection);
    }
    return result;
}

static void TestPreprocess() {
    YoloCpuPreprocessor processor;
    cv::RNG rng(12345);
    // Repeat shapes and change aspect ratios without changing the padded side.
    const cv::Size sizes[] = {{640, 480}, {640, 480}, {480, 640}, {640, 640},
        {1280, 720}, {1280, 1024}, {1920, 1080}, {577, 513}, {513, 577}, {1, 1}};
    for (const auto &size : sizes) {
        cv::Mat storage(size.height + 4, size.width + 6, CV_8UC3);
        rng.fill(storage, cv::RNG::UNIFORM, 0, 256);
        cv::Mat image = storage(cv::Rect(2, 1, size.width, size.height));
        const cv::Mat original = image.clone();
        const auto expected = OriginalPreprocess(image);
        std::vector<float> result(expected.size() + 2, -123.0f);
        processor.Prepare(image, 640, result.data() + 1);
        Check(std::memcmp(expected.data(), result.data() + 1, expected.size() * sizeof(float)) == 0,
              "preprocessing changed model input bits");
        Check(result.front() == -123 && result.back() == -123, "preprocessing overran buffer");
        Check(cv::norm(original, image, cv::NORM_INF) == 0, "preprocessing mutated source image");
    }
}

static void TestDecode() {
    YoloCpuDecoder decoder;
    cv::RNG rng(23456);
    constexpr int channels = 13, candidates = 8400;
    for (int trial = 0; trial < 16; ++trial) {
        std::vector<float> output(channels * candidates);
        cv::Mat coordinates(4, candidates, CV_32F, output.data());
        rng.fill(coordinates, cv::RNG::UNIFORM, -50.0, 700.0);
        cv::Mat scores(channels - 4, candidates, CV_32F, output.data() + 4 * candidates);
        rng.fill(scores, cv::RNG::UNIFORM, 0.0, 0.19);
        for (int i = 0; i < 250; ++i) {
            const int anchor = rng.uniform(0, candidates);
            output[rng.uniform(4, channels) * candidates + anchor] = rng.uniform(0.2f, 1.0f);
        }
        // Equal-score classes, score thresholds, all-NaN scores and duplicate boxes.
        for (int i = 0; i < 5; ++i) {
            output[i] = 100; output[candidates + i] = 100;
            output[2 * candidates + i] = 50; output[3 * candidates + i] = 50;
            output[4 * candidates + i] = output[5 * candidates + i] = 0.7f;
        }
        output[4 * candidates + 5] = 0.2f;
        output[4 * candidates + 6] = 0.25f;
        for (int c = 4; c < channels; ++c) output[c * candidates + 7] = std::numeric_limits<float>::quiet_NaN();
        if (trial == 0) std::fill(output.begin() + 4 * candidates, output.end(), 0.0f);
        const cv::Size size = trial % 2 ? cv::Size(1280, 720) : cv::Size(480, 640);
        const float factor = static_cast<float>(std::max(size.width, size.height)) / 640;
        const float threshold = trial % 3 ? 0.2f : 0.7f;
        const auto expected = OriginalDecode(output, channels, candidates, size, threshold);
        const auto result = decoder.Decode(output.data(), channels, candidates, factor, factor, size, threshold, 0.25f, 0.4f);
        Check(expected.size() == result.size(), "decoder changed detection count");
        for (size_t i = 0; i < result.size(); ++i) {
            Check(expected[i].bbox == result[i].bbox && expected[i].class_id == result[i].class_id &&
                  expected[i].confidence == result[i].confidence, "decoder changed box, score, class or order");
        }
    }
}

static void TestQueue() {
    LatestFrameQueue<int> queue;
    LatestFrameQueue<int>::Frame frame{};
    const auto received = LatestFrameQueue<int>::Clock::now();
    queue.Push(1, received);
    queue.Push(2, received);
    Check(queue.Wait(frame) && frame.value == 2 && frame.received == received, "queue did not choose latest frame");
    const auto counts = queue.TakeCounts();
    Check(counts.received == 2 && counts.superseded == 1, "queue counters incorrect");
    Check(queue.TakeCounts().received == 0, "queue counters did not reset");
    auto waiter = std::async(std::launch::async, [&]() { return queue.Wait(frame); });
    queue.Stop();
    Check(waiter.wait_for(std::chrono::seconds(2)) == std::future_status::ready && !waiter.get(), "stop did not wake waiter");
    queue.Push(3);
    Check(queue.TakeCounts().received == 0 && !queue.Wait(frame), "stopped queue accepted work");

    LatestFrameQueue<int> concurrent;
    auto consumer = std::async(std::launch::async, [&]() {
        LatestFrameQueue<int>::Frame item{};
        int previous = -1;
        while (concurrent.Wait(item)) {
            Check(item.value > previous, "queue reordered frames");
            previous = item.value;
            if (item.value == 9999) return true;
        }
        return false;
    });
    for (int i = 0; i < 10000; ++i) concurrent.Push(i);
    if (consumer.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
        concurrent.Stop();
        throw std::runtime_error("latest frame was never delivered");
    }
    Check(consumer.get(), "consumer stopped early");
    concurrent.Stop();
}

static void TestStatistics() {
    VisionPerformanceStats stats;
    const auto start = VisionPerformanceStats::Clock::now();
    stats.Take(start);
    VisionFrameTimings timing;
    timing.ms[VisionFrameTimings::Inference] = 10;
    timing.input_age_ms = 4;
    stats.Published(); stats.Add(timing);
    timing.input_age_ms = -1;
    timing.publish_age_ms = 12;
    stats.Published(); stats.Add(timing);
    stats.Waiting(); stats.Failed();
    const auto window = stats.Take(start + std::chrono::seconds(5));
    Check(window.frames == 2 && window.published == 2 && window.seconds == 5 && window.failed == 1 && window.waiting == 1,
          "statistics window counters incorrect");
    Check(window.sum_ms[VisionFrameTimings::Inference] == 20 && window.input_age_samples == 1 &&
          window.input_age_ms == 4 && window.publish_age_samples == 1 && window.publish_age_ms == 12,
          "statistics included invalid age samples or lost durations");
    const auto empty = stats.Take(start + std::chrono::seconds(10));
    Check(empty.frames == 0 && empty.published == 0 && empty.seconds == 5 && empty.input_age_samples == 0,
          "empty window repeated stale statistics");
}

int main() {
    try {
        TestPreprocess(); std::cout << "PASS: bit-exact preprocessing across sizes/strides/reuse\n";
        TestDecode(); std::cout << "PASS: decoder boxes/scores/classes/order match original NMS pipeline\n";
        TestQueue(); std::cout << "PASS: bounded latest-frame queue, concurrency and shutdown\n";
        TestStatistics(); std::cout << "PASS: timing windows, publication counts and missing timestamps\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
