#pragma once
#include "bhuman_motion/get_up_motion.hpp"
#include <memory>

namespace bhuman_motion {
class OnnxPolicy final : public Policy, public GetUpPolicy {
 public:
  explicit OnnxPolicy(const std::string& directory);
  ~OnnxPolicy() override;
  std::array<float, 13> infer(PolicyKind kind, const std::vector<float>& input) override;
  Joints inferGetUp(bool fast, const GetUpInput& observation) override;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace bhuman_motion
