# Sources of the notice texts

Use the [component inventory](../docs/THIRD_PARTY.md) to determine which notices
apply. This directory also accompanies source-only copies in which the
corresponding binary artifacts are absent. The original B-Human and Nao Devils
terms are retained alongside the relevant source.

| Text | Reference |
| --- | --- |
| [BoosterSDK.txt](BoosterSDK.txt) | `booster_robotics_sdk/LICENSE` in the [pinned Booster SDK archive](../deps/README.md) at `87a9a26d06a94ddd50968e7576f1170f6fa5a80f`. The nested headers below retain their own terms. |
| [NlohmannJSON.txt](NlohmannJSON.txt) | [nlohmann/json v3.11.2](https://github.com/nlohmann/json/blob/v3.11.2/LICENSE.MIT), as identified in `include/booster/third_party/nlohmann_json/json.hpp`. |
| [FoonathanMemory.txt](FoonathanMemory.txt) | [foonathan/memory Zlib notice](https://github.com/foonathan/memory/blob/v0.7-3/LICENSE), matching the 2015–2023 copyright and SPDX identifier under `include/booster_fastdds/foonathan/memory/`. The tag identifies the notice, not the exact SDK fork revision. |
| [BSL-1.0.txt](BSL-1.0.txt) | [Boost Software License 1.0](https://www.boost.org/LICENSE_1_0.txt), cited by Howard Hinnant's notice in `include/booster_fastdds/fastrtps/utils/shared_mutex.hpp`. |
| [BoosterFastddsMD5.txt](BoosterFastddsMD5.txt) | Original header notice in `include/booster_fastdds/fastrtps/utils/md5.h`, derived from the RSA Data Security, Inc. BoosterFastddsMD5 Message-Digest Algorithm. |
| [ONNXRuntime.txt](ONNXRuntime.txt) and [ONNXRuntime-ThirdPartyNotices.txt](ONNXRuntime-ThirdPartyNotices.txt) | [Microsoft v1.22.0 license](https://github.com/microsoft/onnxruntime/blob/v1.22.0/LICENSE) and [notices](https://github.com/microsoft/onnxruntime/blob/v1.22.0/ThirdPartyNotices.txt). The license matches the archive. Both texts match the [PyPI wheel](https://pypi.org/project/onnxruntime/1.22.0/#files) for CPython 3.10, Linux ARM64, SHA-256 `468c9502a12f6f49ec335c2febd22fdceecc1e4cc96dfc27e419ba237dff5aff`. Verify the packaged library separately. |
| [Ceres.txt](Ceres.txt) | Notice from the vendored Ceres headers in the [complete vision package](../src/framework/perception/k1_reference_vision/README.md). |
| [GPL-2.0.txt](GPL-2.0.txt) | GPL version 2. The Munkres headers in the complete vision package allow version 2 or any later version. |
