#pragma once

#include <memory>
#include <string>
#include <vector>

#include "booster_vision/model/detector.h"

namespace booster_vision {

class YoloV8DetectorRhino : public YoloV8Detector {
public:
    YoloV8DetectorRhino(const std::string &model_path,
                        std::string function_name,
                        std::string memory_region);
    ~YoloV8DetectorRhino() override;

    void Init(std::string model_path) override;
    std::vector<DetectionRes> Inference(const cv::Mat &img) override;

private:
    struct Impl;

    std::unique_ptr<Impl> impl_;
    std::string function_name_;
    std::string memory_region_;
};

} // namespace booster_vision
