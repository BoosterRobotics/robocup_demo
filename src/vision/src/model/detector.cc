#include "booster_vision/model/detector.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <filesystem>

#ifdef ENABLE_TENSORRT
#include "booster_vision/model/trt/impl.h"
#endif
#ifdef ENABLE_ONNX
#include "booster_vision/model/onnx/detection_impl.h"
#endif
#ifdef ENABLE_RHINO
#include "booster_vision/model/rhino/detection_impl.h"
#endif

namespace booster_vision {

const std::vector<std::string> YoloV8Detector::kClassLabels{"Ball", "Goalpost", "Person", "LCross",
                                                            "TCross", "XCross", "PenaltyPoint", "Opponent", "BRMarker"};

std::shared_ptr<YoloV8Detector> YoloV8Detector::CreateYoloV8Detector(const YAML::Node &node, const std::string model_path_override) {
    try {        
        std::string model_path = model_path_override.empty() ? node["model_path"].as<std::string>() : model_path_override;
        float conf_thresh = node["confidence_threshold"].as<float>();
        float nms_thresh = node["nms_threshold"].as<float>();
        std::string preprocess_backend = node["preprocess_backend"]
            ? node["preprocess_backend"].as<std::string>() : "cpu";
        std::string decode_backend = node["decode_backend"]
            ? node["decode_backend"].as<std::string>() : "cpu";
        std::string backend = node["backend"]
            ? node["backend"].as<std::string>() : "";
        std::transform(backend.begin(), backend.end(), backend.begin(),
                       [](unsigned char ch) { return std::tolower(ch); });
        if (backend.empty()) {
            std::string extension = std::filesystem::path(model_path).extension().string();
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char ch) { return std::tolower(ch); });
            if (extension == ".onnx") {
                backend = "onnx";
            } else if (extension == ".ref") {
                backend = "rhino";
            } else if (extension == ".engine") {
                backend = "tensorrt";
            } else {
                throw std::invalid_argument(
                    "cannot infer detection backend from model path: " + model_path);
            }
        }
        if (backend == "trt") {
            backend = "tensorrt";
        }

        std::shared_ptr<YoloV8Detector> detector_ptr = nullptr;
        bool requires_explicit_init = false;
        if (backend == "onnx") {
#ifdef ENABLE_ONNX
            detector_ptr = std::shared_ptr<YoloV8Detector>(new YoloV8DetectorONNX(model_path));
#else
            throw std::runtime_error("vision was built without the ONNX backend");
#endif
        } else if (backend == "tensorrt") {
#ifdef ENABLE_TENSORRT
            detector_ptr = std::shared_ptr<YoloV8Detector>(new YoloV8DetectorTRT(model_path));
            requires_explicit_init = true;
#else
            throw std::runtime_error("vision was built without the TensorRT backend");
#endif
        } else if (backend == "rhino") {
#ifdef ENABLE_RHINO
            const std::string function_name = node["function_name"]
                ? node["function_name"].as<std::string>() : "";
            const std::string memory_region = node["memory_region"]
                ? node["memory_region"].as<std::string>() : "high";
            detector_ptr = std::shared_ptr<YoloV8Detector>(
                new YoloV8DetectorRhino(model_path, function_name, memory_region));
            requires_explicit_init = true;
#else
            throw std::runtime_error("vision was built without the Rhino backend");
#endif
        } else {
            throw std::invalid_argument("unsupported detection backend: " + backend);
        }
        if (detector_ptr) {
            detector_ptr->setConfidenceThreshold(conf_thresh);
            detector_ptr->setNMSThreshold(nms_thresh);
            detector_ptr->setPreprocessBackend(preprocess_backend);
            detector_ptr->setDecodeBackend(decode_backend);
            if (requires_explicit_init) {
                detector_ptr->Init(model_path);
            }
            std::cout << "detection backend: " << backend << std::endl;
        }
        return detector_ptr;
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return nullptr;
    }
}

cv::Mat YoloV8Detector::DrawDetection(const cv::Mat &img, const std::vector<DetectionRes> &detections) {
    static std::unordered_map<int, cv::Scalar> class_colors;
    auto get_color_for_class = [&](int class_id) {
        if (class_colors.find(class_id) == class_colors.end()) {
            // Generate a random color for the class
            cv::RNG rng(class_id);
            class_colors[class_id] = cv::Scalar(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256));
        }
        return class_colors[class_id];
    };

    cv::Mat img_out = img.clone();
    for (const auto &detection : detections) {
        cv::rectangle(img_out, detection.bbox, get_color_for_class(detection.class_id), 2);
        std::stringstream ss;
        ss << std::fixed << std::setprecision(2) << detection.confidence * 100;
        std::string conf(ss.str());
        std::string display_text = kClassLabels[detection.class_id] + ": " + conf;
        cv::putText(img_out, display_text, cv::Point(detection.bbox.x, detection.bbox.y + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 2);
    }
    return img_out;
}

} // namespace booster_vision
