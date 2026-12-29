# Component licenses and acknowledgments

This product includes software developed by B-Human (http://www.b-human.de).

The repository contains components with different terms. The [root
license](LICENSE) and [Brain license](src/brain/LICENSE) contain Apache
License 2.0. Keep the per-file notices and component licenses when copying
code. This inventory records the materials in the tree and the items that
still need review. It grants no additional rights.

## B-Human Code Release 2026

The strategy, motion controller, common math, vision and X5 camera tool
carry copies of the upstream terms. Examples include the ball state
estimator, walk and get-up engines, field-line extraction and TCP camera
receiver.

- [Brain](src/brain/LICENSE.bhuman) and [motion](src/bhuman_motion/LICENSE.bhuman)
- [Shared code](src/robocup_common/LICENSE.bhuman) and [vision](src/vision/LICENSE.bhuman)
- [X5 utility](scripts/x5/LICENSE.bhuman) and [its provenance](scripts/x5/README.md)

The text covers retention of copyright, conditions and disclaimer in source
and binary distributions, as well as the end-user acknowledgment above.
Read clause 4 before using these components in a competition. Where it
applies, teams announce the version and components on the HSL mailing list
at least one month before first use in competition. For major use, the
clause also describes the team's own contribution in the announcement,
and the annual release and announcement by year end of the source used
in the last RoboCup game of that year under terms allowing other teams to
use it.

The upstream release separately acknowledges Nao Devils. The [referenced
license](LICENSES/LicenseNaoDevils.txt) is included for review. Check which
files in each distributed bundle have that origin. For those components the
upstream acknowledgment reads as follows.

This product includes software developed by Nao Devils (https://naodevils.de).

## Vendored code and libraries

| Material | Location and terms in this tree |
| --- | --- |
| JSON for Modern C++ 3.11.2 | [Single header](src/booster_ros2_interface/include/booster_interface/booster_interface/third_party/nlohmann_json/json.hpp) with author tags and [MIT notice](src/booster_ros2_interface/LICENSE.nlohmann-json) |
| NVIDIA TensorRT logging helper | [Apache-2.0 header](src/vision/include/booster_vision/model/trt/logging.h). Review SDK and engine terms separately. |
| Ceres Solver | [Headers](src/vision/thirdparty/include/ceres/), [ARM64 libraries](src/vision/thirdparty/lib/) and [BSD notice](src/vision/thirdparty/LICENSE.ceres) from the public header |
| GoogleTest | [Vendored test framework](src/vision/thirdparty/googletest/) and [BSD notice](src/vision/thirdparty/LICENSE.googletest) |
| munkres-cpp | [Headers](src/vision/thirdparty/include/munkres-cpp/) by John Weaver and Gluttton, [GNU GPL version 2](src/vision/thirdparty/COPYING.munkres-cpp) or any later version per the headers |
| ONNX Runtime 1.22.0 ARM64 | [Dependency cache](deps/README.md) containing the Microsoft MIT license and install source record. Check matching third-party notices for the wheel library before distributing it. |
| Rerun C++ SDK 0.19.0 ARM64 | [Dependency cache](deps/README.md) containing Rerun's MIT and Apache texts and the Arrow LICENSE and NOTICE files |
| Studio K1 Demo | [BehaviorTree.CPP notice](studio/LICENSE.behaviortree_cpp), [Boost license](studio/LICENSE.boost) and ONNX Runtime license and third-party notices from the external CPU distribution |
| Studio B-Human opponent | See the [package instructions](studio/opponent/README.md) and the original distributor's terms for Red. The legacy Blue wrapper includes the [ONNX Runtime license](studio/opponent/LICENSE.onnxruntime) alongside the B-Human license. |

The optional [calibration executable](src/vision/src/calibration/calibration_node.cpp)
includes [Hungarian matching](src/vision/include/booster_vision/pose_estimator/hungarian_matching.hpp),
which uses the GPL-licensed headers. The build option
`VISION_BUILD_CALIBRATION` defaults to off. A source checkout still contains
the headers. Review license compatibility, source availability and notice
requirements for the exact combination of components before distributing
a built calibration tool. Installing the notices alone does not resolve that review.

## Items requiring confirmation

- The [booster_msgs](src/booster_msgs/package.xml) and
  [booster_interface](src/booster_ros2_interface/package.xml) manifests
  contain pending license declarations. Obtain explicit terms from their
  rights holders. Confirm the BSD variant and notice for the
  [vision package](src/vision/package.xml).
- Record the source, version, owner and permitted uses of each
  [motion model](src/bhuman_motion/models/), [vision engine](src/vision/model/),
  exported model, test image, logo and X5 executable. File hashes identify
  content. They cannot establish permission to redistribute it.
- Check the separately obtained Booster SDK, robot firmware, CUDA, TensorRT,
  simulator, Studio images and opponent package against the actual release
  contents, including any libraries copied into generated bundles.

Use the [release checklist](CONTRIBUTING.md#release-checklist) to document the outcome
for the exact revision and distribution format.
