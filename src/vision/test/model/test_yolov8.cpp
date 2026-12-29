#include <gtest/gtest.h>
#include <iostream>
#include "booster_vision/model/detector.h"
#include <opencv2/opencv.hpp>

using booster_vision::YoloV8Detector;
using booster_vision::DetectionRes;


std::string g_cfg_path = "";
std::string g_img_path = "";
class YoloV8DetectorTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Initialize the detector with a configuration node
        YAML::Node config = YAML::LoadFile(g_cfg_path);
        detector = YoloV8Detector::CreateYoloV8Detector(config["detection_model"], "");
        ASSERT_TRUE(detector);
    }

    std::shared_ptr<YoloV8Detector> detector;
};

TEST_F(YoloV8DetectorTest, SetAndGetParams) {
    float original_confidence_threshold = detector->getConfidenceThreshold();
    float original_nms_threshold = detector->getNMSThreshold();

    float confidence_threshold = 0.5f;
    detector->setConfidenceThreshold(confidence_threshold);
    float retrieved_threshold = detector->getConfidenceThreshold();
    ASSERT_EQ(retrieved_threshold, confidence_threshold);

    float nms_threshold = 0.2;
    detector->setNMSThreshold(nms_threshold);
    float retrieved_nms_threshold = detector->getNMSThreshold();
    ASSERT_EQ(retrieved_nms_threshold, nms_threshold);

    // Reset the original values
    detector->setConfidenceThreshold(original_confidence_threshold);
    detector->setNMSThreshold(original_nms_threshold);
}

TEST_F(YoloV8DetectorTest, DetectObjects) {
    float orginal_threshold = detector->getConfidenceThreshold();
    // read image
    cv::Mat img = cv::imread(g_img_path);
    ASSERT_FALSE(img.empty()) << g_img_path;

    std::vector<DetectionRes> objects = detector->Inference(img);
    int num_objs = static_cast<int>(objects.size());
    ASSERT_GT(num_objs, 0);

    detector->setConfidenceThreshold(0.99f);
    objects = detector->Inference(img);
    int num_objs_new = static_cast<int>(objects.size());
    ASSERT_GE(num_objs, num_objs_new);

    detector->setConfidenceThreshold(orginal_threshold);
}

TEST_F(YoloV8DetectorTest, DetectObjectsOnEmptyImage) {
    cv::Mat img = cv::Mat::zeros(cv::Size(640, 640), CV_8UC3);
    std::vector<DetectionRes> objects = detector->Inference(img);
    ASSERT_EQ(objects.size(), 0);
}

TEST(DetectionCudaGraph, ReplayedInferenceReadsEachNewImage) {
    auto config = YAML::LoadFile(g_cfg_path)["detection_model"];
    if (!config["cuda_graph"] || config["model_path"].as<std::string>().find(".engine") == std::string::npos)
        GTEST_SKIP() << "Requires a TensorRT detector configured for the CUDA Graph comparison";
    const auto scene = cv::imread(g_img_path);
    ASSERT_FALSE(scene.empty());
    const cv::Mat blank = cv::Mat::zeros(640, 640, CV_8UC3);
    // Warm up on the scene, capture on the blank frame, then replay with changing pixels.
    const std::vector<cv::Mat> images{scene, blank, scene, blank, scene};
    config["cuda_graph"] = false;
    auto ordinary = YoloV8Detector::CreateYoloV8Detector(config, "");
    ASSERT_TRUE(ordinary);
    std::vector<std::vector<DetectionRes>> expected;
    for (const auto& image : images) expected.push_back(ordinary->Inference(image));
    ASSERT_FALSE(expected.front().empty());
    ASSERT_TRUE(expected[1].empty());
    ordinary.reset();

    config["cuda_graph"] = true;
    auto graph = YoloV8Detector::CreateYoloV8Detector(config, "");
    ASSERT_TRUE(graph);
    for (size_t i = 0; i < images.size(); ++i) {
        SCOPED_TRACE(i);
        const auto detections = graph->Inference(images[i]);
        ASSERT_EQ(detections.size(), expected[i].size());
        for (size_t j = 0; j < detections.size(); ++j) {
            EXPECT_EQ(detections[j].bbox, expected[i][j].bbox);
            EXPECT_EQ(detections[j].class_id, expected[i][j].class_id);
            EXPECT_EQ(detections[j].confidence, expected[i][j].confidence);
        }
    }
}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    if (argc != 3) {
        std::cerr << "Usage: test_yolov8 CONFIG IMAGE\n";
        return 2;
    }

    g_cfg_path = argv[1];
    g_img_path = argv[2];
    return RUN_ALL_TESTS();
}
