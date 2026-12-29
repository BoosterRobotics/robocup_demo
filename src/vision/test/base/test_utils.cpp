#include <iostream>
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>

#include <yaml-cpp/yaml.h>

#include "booster_vision/base/misc_utils.hpp"
#include "booster_vision/color_classifier.hpp"

namespace booster_vision {
TEST(ConfigUtilsTest, MergeConfig) {
  YAML::Node template_node = YAML::Load("{\
    a: 1,          \
    b: {           \
      c: 2,        \
      d: 3         \
    }              \
  }");
  YAML::Node input_node = YAML::Load("{\
    b: {           \
      c: 4         \
    },             \
    e: 5           \
  }");

  auto merge_node = YAML::Clone(template_node);
  MergeYAML(merge_node, input_node);
  
  
  std::cout << "template node: " << template_node << std::endl;
  std::cout << "input node: " << input_node << std::endl;
  std::cout << "merged node: " << merge_node << std::endl;
}

TEST(ColorClassifierConfigTest, LocalSwitchControlsClassification) {
  auto config = YAML::Load("robot_color_classifier: {enabled: false}");
  EXPECT_FALSE(ColorClassifier::FromConfig(config["robot_color_classifier"]));

  MergeYAML(config, YAML::Load("robot_color_classifier: {enabled: true}"));
  const auto classifier = ColorClassifier::FromConfig(config["robot_color_classifier"]);
  ASSERT_TRUE(classifier);
  EXPECT_EQ("red", classifier->Classify(cv::Mat(16, 16, CV_8UC3, cv::Scalar(0, 0, 255))));

  MergeYAML(config, YAML::Load("robot_color_classifier: {enabled: false}"));
  EXPECT_FALSE(ColorClassifier::FromConfig(config["robot_color_classifier"]));
}

TEST(ColorClassifierConfigTest, LegacyConfigUsesSectionPresence) {
  const auto missing = YAML::Load("{}");
  EXPECT_FALSE(ColorClassifier::FromConfig(missing["robot_color_classifier"]));
  const auto legacy = YAML::Load("robot_color_classifier: {}");
  EXPECT_TRUE(ColorClassifier::FromConfig(legacy["robot_color_classifier"]));
}

}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
