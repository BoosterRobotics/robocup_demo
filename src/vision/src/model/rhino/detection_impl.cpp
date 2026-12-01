#include "booster_vision/model/rhino/detection_impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <opencv2/dnn.hpp>

#include <hxilbuf.h>
#include <hxilerror.h>
#include <rhino_api.h>
#include <rhino_status.h>
#include <rhino_types.h>
#include <rhino_version.h>

namespace booster_vision {
namespace {

void CheckRhino(RhinoStatus_t status, const char *operation) {
    if (!RHINO_STATUS_IS_OK(status)) {
        throw std::runtime_error(
            std::string(operation) + " failed, code=" +
            std::to_string(RHINO_GET_STATUS_CODE(status)));
    }
}

void CheckHxil(HxilError error, const char *operation) {
    if (error != HxilError_Success) {
        throw std::runtime_error(
            std::string(operation) + " failed, code=" +
            std::to_string(static_cast<uint32_t>(error)));
    }
}

std::vector<uint8_t> ReadBinaryFile(const std::filesystem::path &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("cannot open Rhino REF: " + path.string());
    }
    const std::streamsize size = file.tellg();
    if (size <= 0) {
        throw std::runtime_error("Rhino REF is empty: " + path.string());
    }
    std::vector<uint8_t> data(static_cast<size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(data.data()), size)) {
        throw std::runtime_error("cannot read Rhino REF: " + path.string());
    }
    return data;
}

uint64_t ElementCount(const RhinoDimension_t &shape) {
    if (shape.dim_num == 0) {
        return 0;
    }
    uint64_t count = 1;
    for (uint32_t i = 0; i < shape.dim_num; ++i) {
        if (shape.val[i] == 0 ||
            count > std::numeric_limits<uint64_t>::max() / shape.val[i]) {
            return 0;
        }
        count *= shape.val[i];
    }
    return count;
}

bool IsContiguous(const RhinoDimension_t &shape,
                  const RhinoDimension_t &step) {
    if (shape.dim_num != step.dim_num || shape.dim_num == 0) {
        return false;
    }
    uint64_t expected = 1;
    for (uint32_t i = shape.dim_num; i-- > 0;) {
        if (step.val[i] != expected) {
            return false;
        }
        expected *= shape.val[i];
    }
    return true;
}

std::string ShapeString(const RhinoDimension_t &shape) {
    std::ostringstream stream;
    for (uint32_t i = 0; i < shape.dim_num; ++i) {
        if (i != 0) {
            stream << 'x';
        }
        stream << shape.val[i];
    }
    return stream.str();
}

struct HxilBuffer {
    HxilBufObj object = nullptr;
    void *cpu = nullptr;
    uint64_t size = 0;
    RhinoRPUAddr_t address = RHINO_RPU_ADDR_INITIALIZER;
};

HxilBuffer AllocateRawBuffer(HxilBufModule module, uint64_t size,
                             HxilMemRegion region) {
    HxilBufAttrList attributes = nullptr;
    HxilBufAttrList conflicts = nullptr;
    HxilBufObj object = nullptr;
    try {
        CheckHxil(HxilBufAttrListCreate(module, &attributes),
                  "HxilBufAttrListCreate");

        HxilBufType type = HxilBufType_RawBuffer;
        bool need_cpu_access = true;
        bool enable_cpu_cache = true;
        uint64_t alignment = 4096;
        HxilBufAttrKeyValuePair pairs[] = {
            {HxilBufGeneralAttrKey_Types, &type, sizeof(type)},
            {HxilBufGeneralAttrKey_NeedCpuAccess, &need_cpu_access,
             sizeof(need_cpu_access)},
            {HxilBufGeneralAttrKey_EnableCpuCache, &enable_cpu_cache,
             sizeof(enable_cpu_cache)},
            {HxilBufGeneralAttrKey_DmabufHeapRegion, &region, sizeof(region)},
            {HxilBufRawBufferAttrKey_Size, &size, sizeof(size)},
            {HxilBufRawBufferAttrKey_Align, &alignment, sizeof(alignment)},
        };
        CheckHxil(HxilBufAttrListSetAttrs(
                      attributes, pairs, sizeof(pairs) / sizeof(pairs[0])),
                  "HxilBufAttrListSetAttrs");

        const HxilBufAttrList lists[] = {attributes};
        CheckHxil(HxilBufAttrListReconcileAndObjAlloc(
                      lists, 1, &object, &conflicts),
                  "HxilBufAttrListReconcileAndObjAlloc");

        void *cpu = nullptr;
        CheckHxil(HxilBufObjGetCpuPtr(object, &cpu), "HxilBufObjGetCpuPtr");
        HxilBufAttrListFree(attributes);
        if (conflicts != nullptr) {
            HxilBufAttrListFree(conflicts);
        }

        HxilBuffer buffer;
        buffer.object = object;
        buffer.cpu = cpu;
        buffer.size = size;
        buffer.address = RhinoRPUAddr_t(object);
        return buffer;
    } catch (...) {
        if (object != nullptr) {
            HxilBufObjFree(object);
        }
        if (conflicts != nullptr) {
            HxilBufAttrListFree(conflicts);
        }
        if (attributes != nullptr) {
            HxilBufAttrListFree(attributes);
        }
        throw;
    }
}

struct PreprocessTransform {
    float scale = 1.0f;
    float pad_x = 0.0f;
    float pad_y = 0.0f;
};

PreprocessTransform PreProcess(const cv::Mat &image, int input_width,
                               int input_height, float *destination) {
    if (image.empty() || image.type() != CV_8UC3 || destination == nullptr) {
        throw std::invalid_argument(
            "Rhino detector requires a non-empty CV_8UC3 image");
    }

    const float scale = std::min(
        static_cast<float>(input_width) / image.cols,
        static_cast<float>(input_height) / image.rows);
    const int resized_width = std::max(
        1, static_cast<int>(std::round(image.cols * scale)));
    const int resized_height = std::max(
        1, static_cast<int>(std::round(image.rows * scale)));
    const int pad_x = (input_width - resized_width) / 2;
    const int pad_y = (input_height - resized_height) / 2;

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(resized_width, resized_height),
               0.0, 0.0, cv::INTER_LINEAR);
    cv::Mat letterbox(input_height, input_width, CV_8UC3,
                      cv::Scalar(114, 114, 114));
    resized.copyTo(letterbox(
        cv::Rect(pad_x, pad_y, resized_width, resized_height)));

    cv::Mat rgb;
    cv::cvtColor(letterbox, rgb, cv::COLOR_BGR2RGB);
    cv::Mat normalized;
    rgb.convertTo(normalized, CV_32FC3, 1.0 / 255.0);

    const size_t plane_size =
        static_cast<size_t>(input_width) * input_height;
    for (int channel = 0; channel < 3; ++channel) {
        cv::Mat output_plane(input_height, input_width, CV_32FC1,
                             destination + channel * plane_size);
        cv::extractChannel(normalized, output_plane, channel);
    }

    return {scale, static_cast<float>(pad_x), static_cast<float>(pad_y)};
}

cv::Rect RestoreBoundingBox(const float *box,
                            const PreprocessTransform &transform,
                            int image_width, int image_height) {
    if (transform.scale <= 0.0f ||
        !std::all_of(box, box + 4,
                     [](float value) { return std::isfinite(value); })) {
        return {};
    }

    const float left =
        (box[0] - 0.5f * box[2] - transform.pad_x) / transform.scale;
    const float top =
        (box[1] - 0.5f * box[3] - transform.pad_y) / transform.scale;
    const float right =
        (box[0] + 0.5f * box[2] - transform.pad_x) / transform.scale;
    const float bottom =
        (box[1] + 0.5f * box[3] - transform.pad_y) / transform.scale;

    const int clipped_left = static_cast<int>(std::floor(
        std::clamp(left, 0.0f, static_cast<float>(image_width))));
    const int clipped_top = static_cast<int>(std::floor(
        std::clamp(top, 0.0f, static_cast<float>(image_height))));
    const int clipped_right = static_cast<int>(std::ceil(
        std::clamp(right, 0.0f, static_cast<float>(image_width))));
    const int clipped_bottom = static_cast<int>(std::ceil(
        std::clamp(bottom, 0.0f, static_cast<float>(image_height))));
    if (clipped_right - clipped_left < 3 ||
        clipped_bottom - clipped_top < 3) {
        return {};
    }
    return cv::Rect(clipped_left, clipped_top,
                    clipped_right - clipped_left,
                    clipped_bottom - clipped_top);
}

} // namespace

struct YoloV8DetectorRhino::Impl {
    HxilBufModule hxil_module = nullptr;
    RhinoRuntime_t runtime = RHINO_RUNTIME_INITIALIZER;
    RhinoModuleHandle_t module = RHINO_HANDLE_INITIALIZER;
    RhinoFunctionHandle_t function = RHINO_HANDLE_INITIALIZER;
    RhinoStream_t stream = RHINO_STREAM_INITIALIZER;
    RhinoEvent_t finish = RHINO_EVENT_INITIALIZER;
    HxilBuffer input;
    HxilBuffer output;
    bool runtime_created = false;
    bool module_loaded = false;
    bool stream_created = false;
    bool event_created = false;
    bool task_enqueued = false;
    int input_width = 0;
    int input_height = 0;
    int feature_count = 0;
    int anchor_count = 0;
    bool feature_major = true;
    std::mutex inference_mutex;

    ~Impl() {
        Cleanup();
    }

    void Cleanup() noexcept {
        if (task_enqueued && stream_created) {
            (void)RhinoStreamSynchronize(stream);
            task_enqueued = false;
        }
        if (event_created) {
            (void)RhinoDestroyEvent(&finish);
            event_created = false;
        }
        if (stream_created) {
            (void)RhinoDestroyStream(&stream);
            stream_created = false;
        }
        if (module_loaded) {
            (void)RhinoOffloadModule(&module);
            module_loaded = false;
        }
        if (runtime_created) {
            (void)RhinoDestroyRuntime(&runtime);
            runtime_created = false;
        }
        if (output.object != nullptr) {
            HxilBufObjFree(output.object);
            output.object = nullptr;
        }
        if (input.object != nullptr) {
            HxilBufObjFree(input.object);
            input.object = nullptr;
        }
        if (hxil_module != nullptr) {
            HxilBufModuleClose(hxil_module);
            hxil_module = nullptr;
        }
    }
};

YoloV8DetectorRhino::YoloV8DetectorRhino(
    const std::string &model_path, std::string function_name,
    std::string memory_region)
    : YoloV8Detector(model_path),
      function_name_(std::move(function_name)),
      memory_region_(std::move(memory_region)) {}

YoloV8DetectorRhino::~YoloV8DetectorRhino() = default;

void YoloV8DetectorRhino::Init(std::string model_path) {
    if (impl_) {
        throw std::runtime_error("Rhino detector is already initialized");
    }
    if (getPreprocessBackend() != "cpu") {
        throw std::invalid_argument(
            "Rhino detector supports preprocess_backend='cpu' only");
    }
    if (getDecodeBackend() != "cpu") {
        throw std::invalid_argument(
            "Rhino detector supports decode_backend='cpu' only");
    }

    HxilMemRegion region = HxilBufMemRegion_Invalid;
    if (memory_region_ == "high") {
        region = HxilBufMemRegion_High;
    } else if (memory_region_ == "low") {
        region = HxilBufMemRegion_Low;
    } else {
        throw std::invalid_argument(
            "detection_model.memory_region must be 'low' or 'high'");
    }

    auto implementation = std::make_unique<Impl>();
    model_path_ = std::move(model_path);
    const std::vector<uint8_t> ref = ReadBinaryFile(model_path_);

    CheckRhino(RhinoApiVersionCheck(nullptr, RHINO_RT_API_VERSION),
               "RhinoApiVersionCheck");
    RhinoVersion_t supported_ref{};
    RhinoVersion_t model_ref{};
    CheckRhino(RhinoGetSupportedRefVersion(&supported_ref),
               "RhinoGetSupportedRefVersion");
    CheckRhino(RhinoGetRefVersionFromBuffer(&model_ref, ref.data(), ref.size()),
               "RhinoGetRefVersionFromBuffer");
    if (supported_ref.major != model_ref.major ||
        supported_ref.minor != model_ref.minor ||
        supported_ref.patch != model_ref.patch) {
        throw std::runtime_error(
            "REF version is incompatible with the installed RhinoRuntime");
    }

    CheckHxil(HxilBufModuleOpen(&implementation->hxil_module),
              "HxilBufModuleOpen");
    RhinoSystemAllocator_t allocator = RHINO_SYSTEM_ALLOCATOR_INITIALIZER;
    RhinoLogger_t logger = RHINO_LOGGER_INITIALIZER;
    CheckRhino(RhinoCreateRuntime(
                   &implementation->runtime, &allocator, &logger),
               "RhinoCreateRuntime");
    implementation->runtime_created = true;
    CheckRhino(RhinoLoadModuleFromSystemMem(
                   &implementation->module, ref.data(), ref.size(),
                   implementation->runtime),
               "RhinoLoadModuleFromSystemMem");
    implementation->module_loaded = true;

    uint32_t function_count = 0;
    CheckRhino(RhinoGetFunctionNum(
                   &function_count, implementation->module),
               "RhinoGetFunctionNum");
    if (function_name_.empty()) {
        if (function_count != 1) {
            throw std::runtime_error(
                "Rhino REF contains multiple functions; set detection_model.function_name");
        }
        CheckRhino(RhinoGetFunctionHandles(
                       &implementation->function, implementation->module),
                   "RhinoGetFunctionHandles");
    } else {
        CheckRhino(RhinoGetFunctionHandleByName(
                       &implementation->function, implementation->module,
                       function_name_.c_str()),
                   "RhinoGetFunctionHandleByName");
    }

    uint32_t input_count = 0;
    uint32_t output_count = 0;
    CheckRhino(RhinoGetFunctionInputNum(
                   &input_count, implementation->function),
               "RhinoGetFunctionInputNum");
    CheckRhino(RhinoGetFunctionOutputNum(
                   &output_count, implementation->function),
               "RhinoGetFunctionOutputNum");
    if (input_count != 1 || output_count != 1) {
        throw std::runtime_error(
            "Rhino detector REF must contain exactly one input and one output");
    }

    RhinoTensorHandle_t input_tensor = RHINO_HANDLE_INITIALIZER;
    RhinoTensorHandle_t output_tensor = RHINO_HANDLE_INITIALIZER;
    CheckRhino(RhinoGetFunctionInputTensorHandle(
                   &input_tensor, implementation->function, 0),
               "RhinoGetFunctionInputTensorHandle");
    CheckRhino(RhinoGetFunctionOutputTensorHandle(
                   &output_tensor, implementation->function, 0),
               "RhinoGetFunctionOutputTensorHandle");

    RhinoDataType_e input_type = kRhinoDataTypeNum;
    RhinoDataType_e output_type = kRhinoDataTypeNum;
    RhinoDimension_t input_shape = RHINO_DIMENSION_INITIALIZER;
    RhinoDimension_t output_shape = RHINO_DIMENSION_INITIALIZER;
    RhinoDimension_t input_step = RHINO_DIMENSION_INITIALIZER;
    RhinoDimension_t output_step = RHINO_DIMENSION_INITIALIZER;
    CheckRhino(RhinoGetTensorDataType(&input_type, input_tensor),
               "RhinoGetTensorDataType(input)");
    CheckRhino(RhinoGetTensorDataType(&output_type, output_tensor),
               "RhinoGetTensorDataType(output)");
    CheckRhino(RhinoGetTensorSize(&input_shape, input_tensor),
               "RhinoGetTensorSize(input)");
    CheckRhino(RhinoGetTensorSize(&output_shape, output_tensor),
               "RhinoGetTensorSize(output)");
    CheckRhino(RhinoGetTensorStep(&input_step, input_tensor),
               "RhinoGetTensorStep(input)");
    CheckRhino(RhinoGetTensorStep(&output_step, output_tensor),
               "RhinoGetTensorStep(output)");

    const int expected_features =
        4 + static_cast<int>(YoloV8Detector::kClassLabels.size());
    if (input_type != kRhinoDataTypeF32 || input_shape.dim_num != 4 ||
        input_shape.val[0] != 1 || input_shape.val[1] != 3 ||
        input_shape.val[2] == 0 || input_shape.val[3] == 0 ||
        !IsContiguous(input_shape, input_step)) {
        throw std::runtime_error(
            "unsupported Rhino detector input: expected contiguous FP32 NCHW batch 1");
    }
    if (output_type != kRhinoDataTypeF32 || output_shape.dim_num != 3 ||
        output_shape.val[0] != 1 || !IsContiguous(output_shape, output_step)) {
        throw std::runtime_error(
            "unsupported Rhino detector output: expected contiguous FP32 rank 3");
    }

    const int output_dim1 = static_cast<int>(output_shape.val[1]);
    const int output_dim2 = static_cast<int>(output_shape.val[2]);
    implementation->feature_count = std::min(output_dim1, output_dim2);
    implementation->anchor_count = std::max(output_dim1, output_dim2);
    implementation->feature_major = output_dim1 < output_dim2;
    if (implementation->feature_count != expected_features ||
        implementation->anchor_count <= implementation->feature_count) {
        throw std::runtime_error(
            "unsupported Rhino detector output shape: " +
            ShapeString(output_shape));
    }

    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    CheckRhino(RhinoGetTensorMemSize(&input_bytes, input_tensor),
               "RhinoGetTensorMemSize(input)");
    CheckRhino(RhinoGetTensorMemSize(&output_bytes, output_tensor),
               "RhinoGetTensorMemSize(output)");
    if (input_bytes != ElementCount(input_shape) * sizeof(float) ||
        output_bytes != ElementCount(output_shape) * sizeof(float)) {
        throw std::runtime_error(
            "Rhino detector tensor memory is not densely packed FP32");
    }

    implementation->input_width = static_cast<int>(input_shape.val[3]);
    implementation->input_height = static_cast<int>(input_shape.val[2]);
    implementation->input = AllocateRawBuffer(
        implementation->hxil_module, input_bytes, region);
    implementation->output = AllocateRawBuffer(
        implementation->hxil_module, output_bytes, region);
    std::memset(implementation->output.cpu, 0, implementation->output.size);
    CheckHxil(HxilBufObjFlushCpuCacheRange(
                  implementation->output.object, 0,
                  implementation->output.size),
              "flush initial Rhino output cache");
    CheckRhino(RhinoRPUAddrWarmUp(implementation->input.address),
               "RhinoRPUAddrWarmUp(input)");
    CheckRhino(RhinoRPUAddrWarmUp(implementation->output.address),
               "RhinoRPUAddrWarmUp(output)");

    RhinoResourceBudget_t budget = RHINO_RESOURCE_BUDGET_INITIALIZER;
    CheckRhino(RhinoCreateResourceBudget(
                   &budget, &implementation->function, 1),
               "RhinoCreateResourceBudget");
    const RhinoStatus_t create_stream = RhinoCreateStream(
        &implementation->stream, implementation->runtime, budget, 0);
    const RhinoStatus_t destroy_budget = RhinoDestroyResourceBudget(&budget);
    if (RHINO_STATUS_IS_OK(create_stream)) {
        implementation->stream_created = true;
    }
    CheckRhino(create_stream, "RhinoCreateStream");
    CheckRhino(destroy_budget, "RhinoDestroyResourceBudget");
    CheckRhino(RhinoCreateEvent(
                   &implementation->finish, implementation->runtime, 0),
               "RhinoCreateEvent");
    implementation->event_created = true;

    std::cout << "Rhino detector initialized: input="
              << ShapeString(input_shape) << " output="
              << ShapeString(output_shape) << " memory_region="
              << memory_region_ << std::endl;
    impl_ = std::move(implementation);
}

std::vector<DetectionRes> YoloV8DetectorRhino::Inference(
    const cv::Mat &image) {
    if (!impl_) {
        throw std::runtime_error("Rhino detector is not initialized");
    }
    std::lock_guard<std::mutex> lock(impl_->inference_mutex);

    const PreprocessTransform transform = PreProcess(
        image, impl_->input_width, impl_->input_height,
        static_cast<float *>(impl_->input.cpu));
    CheckHxil(HxilBufObjFlushCpuCacheRange(
                  impl_->input.object, 0, impl_->input.size),
              "flush Rhino input cache");

    const RhinoRPUAddr_t input_bindings[] = {impl_->input.address};
    const RhinoRPUAddr_t output_bindings[] = {impl_->output.address};
    CheckRhino(RhinoEnqueueAsync(
                   impl_->function, input_bindings, output_bindings,
                   impl_->stream, nullptr, nullptr, &impl_->finish),
               "RhinoEnqueueAsync");
    impl_->task_enqueued = true;
    CheckRhino(RhinoEventSynchronize(
                   impl_->finish, 60U * 1000U * 1000U),
               "RhinoEventSynchronize");
    impl_->task_enqueued = false;
    CheckHxil(HxilBufObjFlushCpuCacheRange(
                  impl_->output.object, 0, impl_->output.size),
              "flush Rhino output cache");

    const float *output = static_cast<const float *>(impl_->output.cpu);
    const auto value_at = [&](int feature, int anchor) {
        return impl_->feature_major
            ? output[feature * impl_->anchor_count + anchor]
            : output[anchor * impl_->feature_count + feature];
    };

    std::vector<int> class_ids;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;
    class_ids.reserve(impl_->anchor_count);
    confidences.reserve(impl_->anchor_count);
    boxes.reserve(impl_->anchor_count);

    const int class_count = impl_->feature_count - 4;
    for (int anchor = 0; anchor < impl_->anchor_count; ++anchor) {
        int best_class = 0;
        float best_score = value_at(4, anchor);
        for (int class_id = 1; class_id < class_count; ++class_id) {
            const float score = value_at(4 + class_id, anchor);
            if (score > best_score) {
                best_score = score;
                best_class = class_id;
            }
        }
        if (!std::isfinite(best_score) || best_score < confidence_) {
            continue;
        }
        const float box[4] = {
            value_at(0, anchor), value_at(1, anchor),
            value_at(2, anchor), value_at(3, anchor)};
        const cv::Rect restored = RestoreBoundingBox(
            box, transform, image.cols, image.rows);
        if (restored.empty()) {
            continue;
        }
        class_ids.push_back(best_class);
        confidences.push_back(best_score);
        boxes.push_back(restored);
    }

    std::vector<int> kept_indices;
    for (int class_id = 0; class_id < class_count; ++class_id) {
        std::vector<cv::Rect> class_boxes;
        std::vector<float> class_confidences;
        std::vector<int> source_indices;
        for (size_t index = 0; index < boxes.size(); ++index) {
            if (class_ids[index] == class_id) {
                class_boxes.push_back(boxes[index]);
                class_confidences.push_back(confidences[index]);
                source_indices.push_back(static_cast<int>(index));
            }
        }
        std::vector<int> keep;
        cv::dnn::NMSBoxes(class_boxes, class_confidences, confidence_,
                          nms_threshold_, keep);
        for (const int index : keep) {
            kept_indices.push_back(source_indices[index]);
        }
    }

    std::vector<DetectionRes> detections;
    detections.reserve(kept_indices.size());
    for (const int index : kept_indices) {
        DetectionRes result;
        result.class_id = class_ids[index];
        result.class_name = kClassLabels[result.class_id];
        result.confidence = confidences[index];
        result.bbox = boxes[index];
        detections.push_back(std::move(result));
    }
    return detections;
}

} // namespace booster_vision
