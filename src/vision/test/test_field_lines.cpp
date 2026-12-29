#include "booster_vision/field_lines.hpp"
#include "utils/field_pose_ukf.h"
#include <gtest/gtest.h>

#include <cmath>
#include <limits>

namespace {
using namespace booster_vision;
using Point = cv::Point2f;
const Intrinsics intr(213.f, 213.f, 277.5f, 231.5f);

// Render paint by intersecting each pixel ray with the ground, independently of the extractor.
struct Field {
    cv::Mat image{448, 544, CV_8UC3, cv::Scalar(42, 119, 38)};
    cv::Matx44f pose;
    explicit Field(float pitch = .55f, float yaw = 0) {
        float c = std::cos(pitch), s = std::sin(pitch), cy = std::cos(yaw), sy = std::sin(yaw);
        pose = {sy, -cy * s, cy * c, .06f, -cy, -sy * s, sy * c, .035f, 0, -c, -s, .88f, 0, 0, 0, 1};
    }
    Point ground(Point uv) const {
        auto ray =
            pose.get_minor<3, 3>(0, 0) * cv::Vec3f((uv.x - intr.cx) / intr.fx, (uv.y - intr.cy) / intr.fy, 1);
        if (ray[2] >= 0)
            return {100, 100};
        return {.06f - .88f * ray[0] / ray[2], .035f - .88f * ray[1] / ray[2]};
    }
    template <class Distance> void paint(Distance distance, float width = .05f) {
        for (int y = 0; y < image.rows; ++y)
            for (int x = 0; x < image.cols; ++x)
                if (std::abs(distance(ground(Point(x, y)))) <= width / 2)
                    image.at<cv::Vec3b>(y, x) = {218, 222, 225};
    }
    std::vector<FieldLine> extract() const { return ExtractFieldLines(image, intr, pose); }
};

TEST(FieldLines, CrossingsPreserveGroundAndPixelEndpoints) {
    for (float width : {.05f, .10f, .12f}) {
        Field scene;
        scene.paint([](Point p) { return p.x - 1.8f; }, width);
        scene.paint([](Point p) { return p.y - .35f; }, width);
        auto lines = scene.extract();
        bool transverse = false, longitudinal = false;
        for (const auto& line : lines) {
            EXPECT_LT(cv::norm(scene.ground(line.start_uv) - line.start), .001);
            EXPECT_LT(cv::norm(scene.ground(line.end_uv) - line.end), .001);
            if (cv::norm(line.end - line.start) < .8)
                continue;
            transverse |= std::max(std::abs(line.start.x - 1.8f), std::abs(line.end.x - 1.8f)) < .04f;
            longitudinal |= std::max(std::abs(line.start.y - .35f), std::abs(line.end.y - .35f)) < .06f;
        }
        EXPECT_TRUE(transverse) << width;
        EXPECT_TRUE(longitudinal) << width;
    }
}

TEST(FieldLines, DiagonalInDimLightWithNoiseAndOcclusion) {
    Field scene(.8f, .23f);
    scene.paint([](Point p) { return (p.x - p.y - 1.f) * .7071f; });
    scene.image *= .65;
    cv::Mat noisy;
    scene.image.convertTo(noisy, CV_16SC3);
    cv::Mat noise(noisy.size(), noisy.type());
    cv::RNG(123).fill(noise, cv::RNG::NORMAL, 0, 3);
    noisy += noise;
    noisy.convertTo(scene.image, CV_8UC3);
    cv::rectangle(scene.image, {200, 0, 35, 448}, {20, 20, 20}, cv::FILLED);
    auto lines = scene.extract();
    ASSERT_FALSE(lines.empty());
    EXPECT_GT(cv::norm(lines.front().end - lines.front().start), .7);
    for (const auto& line : lines) {
        for (auto p : {line.start, line.end})
            EXPECT_NEAR(p.x - p.y, 1.f, .08);
        EXPECT_FALSE(std::min(line.start_uv.x, line.end_uv.x) < 200 &&
                     std::max(line.start_uv.x, line.end_uv.x) > 235);
    }
}

TEST(FieldLines, RejectsUnpaintedGroundWideObjectsAndAboveHorizon) {
    Field scene;
    EXPECT_TRUE(scene.extract().empty());
    scene.paint([](Point p) { return p.x - 1.f; }, .3f);
    EXPECT_TRUE(scene.extract().empty());
    scene.image.setTo(cv::Scalar(50, 50, 50));
    scene.paint([](Point p) { return p.x - 1.f; });
    EXPECT_TRUE(scene.extract().empty());
    scene.image.setTo(cv::Scalar(40, 120, 40));
    cv::rectangle(scene.image, {0, 15, 544, 6}, {200, 200, 200}, cv::FILLED);
    EXPECT_TRUE(scene.extract().empty());
}

TEST(FieldLines, RejectsInvalidGeometry) {
    Field scene;
    scene.paint([](Point p) { return p.x - 1.f; });
    EXPECT_TRUE(ExtractFieldLines({}, intr, scene.pose).empty());
    EXPECT_TRUE(ExtractFieldLines(scene.image, {}, scene.pose).empty());
    EXPECT_TRUE(ExtractFieldLines(scene.image, intr, scene.pose, {0, 1.5f}).empty());
    auto invalid = intr;
    invalid.model = Intrinsics::kBrownConrady;
    invalid.distortion_coeffs.resize(6);
    EXPECT_TRUE(ExtractFieldLines(scene.image, invalid, scene.pose).empty());
    scene.pose(2, 3) = std::numeric_limits<float>::infinity();
    EXPECT_TRUE(scene.extract().empty());
}

TEST(FieldLines, SuppressesCentreCircleButKeepsHalfwayLine) {
    for (float width : {.05f, .10f}) {
        for (auto view : {Point(.55f, 0), Point(.45f, .2f)}) {
            SCOPED_TRACE(::testing::Message() << "width=" << width << " pitch/yaw=" << view);
            Field scene(view.x, view.y);
            scene.paint([](Point p) { return cv::norm(p - Point(2.45f, 0)) - 1.5; }, width);
            for (const auto& line : scene.extract())
                EXPECT_LT(cv::norm(line.end - line.start), .35) << line.start << line.end;
            scene.paint([](Point p) { return p.x - 2.45f; }, width);
            auto lines = scene.extract();
            ASSERT_FALSE(lines.empty());
            EXPECT_GT(cv::norm(lines.front().end - lines.front().start), 1.);
            for (const auto& line : lines) {
                if (cv::norm(line.end - line.start) < .35)
                    continue;
                EXPECT_NEAR(line.start.x, 2.45, .06);
                EXPECT_NEAR(line.end.x, 2.45, .06);
            }
        }
    }
}

TEST(FieldLines, ExtractedLinesAndSeparateLandmarksCorrectBiasedUkfSeed) {
    namespace fl = field_localization;
    Field scene;
    scene.paint([](Point p) { return p.x - 1.8f; });
    scene.paint([](Point p) { return p.y - .35f; });
    std::vector<fl::Segment> segments;
    for (const auto& line : scene.extract())
        if (cv::norm(line.end - line.start) >= .35)
            segments.push_back({{line.start.x, line.start.y}, {line.end.x, line.end.y}});
    const std::vector<fl::Segment> map = {{{1.8, -4.5}, {1.8, 4.5}}, {{-7, .35}, {7, .35}}};
    const std::vector<fl::Landmark> marks = {{{1.8, .35}, 2, 95.}};
    fl::FieldPoseTracker tracker;
    const fl::Pose odom = fl::Pose::Zero(), seed(.22, -.15, .06);
    tracker.seed(seed, odom);
    for (int i = 0; i < 10; ++i) {
        ASSERT_TRUE(tracker.predict(odom));
        const fl::FrameContext frame{1. + .04 * i, 1.5, true, false};
        EXPECT_GT(tracker.observe(segments, {}, map, marks, 7., 4.5, frame), 0);
        EXPECT_GT(tracker.observe({}, marks, map, marks, 7., 4.5, frame), 0);
    }
    const auto pose = tracker.poseAt(odom);
    EXPECT_LT(pose.head<2>().norm(), .04) << pose;
    EXPECT_LT(std::abs(pose.z()), .02) << pose;
    RecordProperty("position_error_mm", int(std::round(1000 * pose.head<2>().norm())));
    RecordProperty("heading_error_mrad", int(std::round(1000 * std::abs(pose.z()))));
}

TEST(FieldLines, MovingCameraCorrectsOdometryDriftWithIntermittentLandmarks) {
    namespace fl = field_localization;
    const std::vector<fl::Segment> map = {{{0., -4.5}, {0., 4.5}}, {{-7., 4.5}, {7., 4.5}}};
    const std::vector<fl::Landmark> marks = {{{0., 4.5}, 1}};
    const fl::Pose start(-2.4, 3.6, 0.);
    fl::FieldPoseTracker tracker;
    tracker.seed(start, fl::Pose::Zero());
    fl::Pose truth, odom;
    for (int i = 1; i <= 20; ++i) {
        SCOPED_TRACE(i);
        truth = start + fl::Pose(.04 * i, .01 * i, .012 * i);
        odom = {.046 * i, .006 * i, .015 * i};
        // Render the halfway line ending at the touchline, in the moving camera's frame.
        Field scene(.55f, .10f);
        const float c = std::cos(truth.z()), s = std::sin(truth.z());
        scene.paint([&](Point p) {
            const float x = truth.x() + c * p.x - s * p.y;
            const float y = truth.y() + s * p.x + c * p.y;
            return y < 4.5f ? std::min(std::abs(x), 4.5f - y) : y - 4.5f;
        });
        std::vector<fl::Segment> segments;
        for (const auto& line : scene.extract())
            if (cv::norm(line.end - line.start) >= .35)
                segments.push_back({{line.start.x, line.start.y}, {line.end.x, line.end.y}});
        ASSERT_TRUE(tracker.predict(odom));
        const fl::FrameContext frame{1. + .05 * i, 1.5, false, false};
        EXPECT_GT(tracker.observe(segments, {}, map, marks, 7., 4.5, frame), 0);
        if (i % 4 == 0) {
            const auto cross = fl::relative(truth, {0., 4.5, 0.});
            EXPECT_GT(tracker.observe({}, {{cross.head<2>(), 1, 95.}}, map, marks, 7., 4.5, frame), 0);
        }
    }
    const fl::Pose error = tracker.poseAt(odom) - truth;
    EXPECT_LT(error.head<2>().norm(), .06) << error;
    EXPECT_LT(std::abs(error.z()), .03) << error;
    RecordProperty("position_error_mm", int(std::round(1000 * error.head<2>().norm())));
    RecordProperty("heading_error_mrad", int(std::round(1000 * std::abs(error.z()))));
}
} // namespace
