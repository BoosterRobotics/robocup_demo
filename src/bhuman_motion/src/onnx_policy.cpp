#include "bhuman_motion/onnx_policy.hpp"
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <filesystem>
#include <stdexcept>

namespace bhuman_motion {
struct OnnxPolicy::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "bhuman_motion"};
  Ort::SessionOptions options;
  struct Network {
    Ort::Session session{nullptr};
    std::string input_name, output_name;
    std::vector<int64_t> shape;
  };
  std::array<Network, 4> networks;

  template<std::size_t N>
  std::array<float, N> run(std::size_t index, const float* input, std::size_t size) {
    auto& net = networks[index];
    if (size != static_cast<std::size_t>(net.shape.back())) throw std::invalid_argument("wrong observation size");
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(memory, const_cast<float*>(input), size,
                                                 net.shape.data(), net.shape.size());
    const char* input_name = net.input_name.c_str();
    const char* output_name = net.output_name.c_str();
    auto result = net.session.Run(Ort::RunOptions{nullptr}, &input_name, &tensor, 1, &output_name, 1);
    std::array<float, N> action{};
    std::copy_n(result[0].GetTensorData<float>(), action.size(), action.begin());
    return action;
  }
  explicit Impl(const std::string& directory) {
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    Ort::AllocatorWithDefaultOptions allocator;
    const std::array<const char*, 4> files = {"K1_walk.onnx", "K1_kick_inner.onnx",
                                              "K1_fast_standup.onnx", "K1_getup.onnx"};
    constexpr std::array<int64_t, 4> inputs = {kWalkInput, kKickInput, kFastGetUpInput, kTimedGetUpInput};
    for (std::size_t i = 0; i < networks.size(); ++i) {
      auto& net = networks[i];
      const auto path = std::filesystem::path(directory) / files[i];
      net.session = Ort::Session(env, path.c_str(), options);
      if (net.session.GetInputCount() != 1 || net.session.GetOutputCount() != 1)
        throw std::runtime_error("unexpected model IO: " + path.string());
      const auto input_type = net.session.GetInputTypeInfo(0);
      const auto input = input_type.GetTensorTypeAndShapeInfo();
      const auto output_type = net.session.GetOutputTypeInfo(0);
      const auto output = output_type.GetTensorTypeAndShapeInfo();
      net.shape = input.GetShape();
      auto output_shape = output.GetShape();
      // CompiledNN hides the batch dimension. The ONNX files retain [1, N]
      // (or a dynamic first dimension), which must be passed to ORT explicitly.
      if (net.shape.size() == 2 && net.shape[0] <= 0) net.shape[0] = 1;
      if (output_shape.size() == 2 && output_shape[0] <= 0) output_shape[0] = 1;
      const int64_t outputs = i < 2 ? 13 : kJoints;
      const auto matches = [i](const std::vector<int64_t>& shape, int64_t size) {
        return shape == std::vector<int64_t>{1, size} || (i >= 2 && shape == std::vector<int64_t>{size});
      };
      if (input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          !matches(net.shape, inputs[i]) || !matches(output_shape, outputs))
        throw std::runtime_error("unexpected float32 tensor shape: " + path.string());
      net.input_name = net.session.GetInputNameAllocated(0, allocator).get();
      net.output_name = net.session.GetOutputNameAllocated(0, allocator).get();
    }
  }
};

OnnxPolicy::OnnxPolicy(const std::string& directory) : impl_(std::make_unique<Impl>(directory)) {}
OnnxPolicy::~OnnxPolicy() = default;
std::array<float, 13> OnnxPolicy::infer(PolicyKind kind, const std::vector<float>& input) {
  const std::size_t index = kind == PolicyKind::walk ? 0 : 1;
  return impl_->run<13>(index, input.data(), input.size());
}

Joints OnnxPolicy::inferGetUp(bool fast, const GetUpInput& input) {
  return impl_->run<kJoints>(fast ? 2 : 3, input.data(), fast ? kFastGetUpInput : kTimedGetUpInput);
}
} // namespace bhuman_motion
