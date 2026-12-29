#include <gtest/gtest.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include "booster_vision/base/data_logger.hpp"
#include "booster_vision/base/stamped_pose.hpp"

using namespace booster_vision;

namespace {
class RecordedFrame : public testing::Test {
protected:
    std::filesystem::path root;
    DataSyncer sync{false};

    void SetUp() override {
        auto pattern = (std::filesystem::temp_directory_path() / "vision replay.XXXXXX").string();
        ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
        root = pattern;
    }

    void TearDown() override {
        if (!root.empty())
            std::filesystem::remove_all(root);
    }
};

TEST_F(RecordedFrame, RejectsEmptyAndIncompleteRecordings) {
    EXPECT_THROW(sync.getSyncedDataBlock(), std::logic_error);
    EXPECT_THROW(sync.LoadData(root.string()), std::runtime_error);
    std::ofstream(root / "color_1.0.jpg") << "incomplete";
    EXPECT_THROW(sync.LoadData(root.string()), std::runtime_error);
    std::ofstream(root / "pose_1.0.yaml") << YAML::Node(Pose());
    sync.LoadData(root.string());
    EXPECT_THROW(sync.getSyncedDataBlock(), std::runtime_error);
}

TEST_F(RecordedFrame, PreservesFilenamesWhenSortingAndReplayingFrames) {
    const cv::Mat image(8, 8, CV_8UC3, cv::Scalar(90, 100, 110));
    for (const std::string stamp : {"13.123456789", "2.0"}) {
        ASSERT_TRUE(cv::imwrite((root / ("color_" + stamp + ".jpg")).string(), image));
        std::ofstream(root / ("pose_" + stamp + ".yaml")) << YAML::Node(Pose());
    }
    sync.LoadData(root.string());
    const auto first = sync.getSyncedDataBlock();
    EXPECT_EQ(first.color_data.data.size(), image.size());
    EXPECT_DOUBLE_EQ(first.pose_data.timestamp, 2.0);
    EXPECT_DOUBLE_EQ(sync.getSyncedDataBlock().color_data.timestamp, 13.123456789);
    EXPECT_DOUBLE_EQ(sync.getSyncedDataBlock().color_data.timestamp, 2.0);
    sync.LoadData(root.string());
    EXPECT_DOUBLE_EQ(sync.getSyncedDataBlock().color_data.timestamp, 2.0);
    EXPECT_DOUBLE_EQ(sync.getSyncedDataBlock().color_data.timestamp, 13.123456789);
}

TEST_F(RecordedFrame, RestartKeepsQueuedWritesInTheirOriginalSession) {
    const auto next = root / "next";
    {
        DataLogger logger(root.string());
        for (int index = 0; index < 32; ++index)
            logger.LogYAML(YAML::Node(index), "sample_" + std::to_string(index) + ".yaml");
        logger.ChangeLogPath(next.string());
        logger.LogYAML(YAML::Node(100), "sample_0.yaml");
    }
    // Destruction drains both sessions, even on a quick quit after restart.
    for (int index = 0; index < 32; ++index)
        EXPECT_EQ(YAML::LoadFile((root / ("sample_" + std::to_string(index) + ".yaml")).string()).as<int>(), index);
    EXPECT_EQ(YAML::LoadFile((next / "sample_0.yaml").string()).as<int>(), 100);
    EXPECT_FALSE(std::filesystem::exists(next / "sample_1.yaml"));
}
} // namespace

TEST(StampedHeadPose, FieldProjectionNeedsMatchedSourceTimes) {
    EXPECT_TRUE(ValidFieldProjectionTime(100.,100.035));
    EXPECT_TRUE(ValidFieldProjectionTime(100.,99.965));
    EXPECT_FALSE(ValidFieldProjectionTime(100.,100.045));
    EXPECT_FALSE(ValidFieldProjectionTime(100.,99.955));
    EXPECT_FALSE(ValidFieldProjectionTime(.01,0.));
    EXPECT_FALSE(ValidFieldProjectionTime(NAN,100.));
}

TEST(StampedHeadPose, PreservesSourceTimeAndK1Position) {
    geometry_msgs::msg::PoseStamped msg;
    msg.header.stamp.sec = 100;
    msg.header.stamp.nanosec = 25000000;
    msg.header.frame_id = "aahead_pitch_link";
    msg.pose.position.x = .133; msg.pose.position.z = .861;
    msg.pose.orientation.w = 2.; // normalize, do not change frames
    PoseDataBlock sample;
    ASSERT_TRUE(DecodeStampedHeadPose(msg, sample));
    EXPECT_DOUBLE_EQ(sample.timestamp, 100.025);
    EXPECT_NEAR(sample.data.getTranslationVec()[0], .133, 1e-6);
    EXPECT_NEAR(sample.data.getTranslationVec()[2], .861, 1e-6);
    DataSyncer sync(false);
    sync.AddPose(sample);
    msg.header.stamp.nanosec = 75000000;
    msg.pose.position.x = .5;
    ASSERT_TRUE(DecodeStampedHeadPose(msg, sample)); sync.AddPose(sample);
    // Out-of-order arrivals cannot poison nearest-source-time lookup.
    sample.timestamp = 100.01; sync.AddPose(sample);
    const auto matched = sync.getSyncedDataBlock(ColorDataBlock(cv::Mat(), 100.03));
    EXPECT_DOUBLE_EQ(matched.pose_data.timestamp, 100.025);
    EXPECT_NEAR(matched.pose_data.data.getTranslationVec()[0], .133, 1e-6);
}

TEST(StampedHeadPose, RejectsMissingTimeAndInvalidQuaternion) {
    geometry_msgs::msg::PoseStamped msg;
    PoseDataBlock sample;
    EXPECT_FALSE(DecodeStampedHeadPose(msg, sample));
    msg.header.stamp.sec = 10;
    msg.pose.orientation.w = 0.;
    EXPECT_FALSE(DecodeStampedHeadPose(msg, sample));
    msg.pose.orientation.w = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(DecodeStampedHeadPose(msg, sample));
    msg.pose.orientation.w = 1.; msg.header.stamp.nanosec = 1000000000u;
    EXPECT_FALSE(DecodeStampedHeadPose(msg, sample));
}

TEST(StampedHeadPose, MotionSnapshotKeepsGroundPoseAndSourceEpoch) {
    const std::string body = R"({"protocol":1,"kinematics_version":1,"runtime_id":"k1-run",
        "head_pose_valid":true,"stamp_ns":100025000000,"pose":[9,8,1],
        "head_to_ground":[0.0076,0,0.79959,0,0,0,1]})";
    PoseDataBlock sample;
    std::string runtime;
    int64_t ns = 0;
    ASSERT_TRUE(DecodeMotionHeadPose(body, sample, runtime, &ns));
    EXPECT_EQ(ns, 100025000000);
    EXPECT_EQ(runtime, "k1-run");
    EXPECT_NEAR(sample.data.getTranslationVec()[0], .0076, 1e-6); // no odom x added
    EXPECT_NEAR(sample.data.getTranslationVec()[2], .79959, 1e-6);
    auto node = YAML::Load(body);
    node["head_pose_valid"] = false;
    EXPECT_FALSE(DecodeMotionHeadPose(YAML::Dump(node), sample, runtime));
    node["head_pose_valid"] = true;
    node["kinematics_version"] = 0;
    EXPECT_FALSE(DecodeMotionHeadPose(YAML::Dump(node), sample, runtime));
    DataSyncer sync(false);
    sync.AddPose(PoseDataBlock(Pose(), 100.));
    sync.ResetPose();
    EXPECT_DOUBLE_EQ(sync.getSyncedDataBlock(ColorDataBlock(cv::Mat(), 100.)).pose_data.timestamp, 0.);
}
