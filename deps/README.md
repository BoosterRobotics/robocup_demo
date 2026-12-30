# K1 dependency cache

`manifest.json` pins archive/asset SHA-256 values. `scripts/install.sh` verifies
them before installation. Large archives, vision binaries and motion ONNX files
are tracked with Git LFS. A Git LFS pointer is not an installable archive.

Included ARM64 caches:

- ONNX Runtime 1.22.0: official v1.22.0 C++ headers, with an independent copy of
  the matching runtime from the K1's Python wheel. The archive contains its
  source record and MIT license. Installing it does not require Python ONNX.
- Rerun C++ SDK 0.19.0: a relocatable export of the verified K1 installation,
  including its four static libraries (Rerun C++, Rerun C, Arrow, Arrow bundled
  dependencies), public headers, CMake config and upstream MIT/Apache licenses,
  including Arrow 10.0.1 LICENSE/NOTICE (the version selected by Rerun 0.19).
  This is a prebuilt deployment cache, not the upstream source ZIP. It is only
  intended for the matching Ubuntu 22.04 ARM64 environment.

Upstream references:

- https://github.com/microsoft/onnxruntime/tree/v1.22.0
- https://github.com/rerun-io/rerun/tree/0.19.0

The default visual engines and Ceres binaries stay in their original
`src/vision` locations. They are not duplicated in cache archives.
Booster SDK remains a separate sibling
repository. CUDA, TensorRT, ROS and camera/motor services are not bundled.

The default K1 configuration uses `src/vision/model/k1_digua_20260611_det.engine`
for detection and CPU scanlines for field lines. The installer checks the
engines selected by `vision.yaml` and `vision_local.yaml` against the manifest
when listed. It requires a segmentation engine only when
`segmentation_model.enabled` is true. Check TensorRT and device compatibility
before selecting another engine.
The K1 motion backend uses the walk, two kick, and two get-up ONNX files
under `src/bhuman_motion/models/`. All five are verified by the installer.

## Fetch only the files you will use

To avoid downloading large files during checkout, set `GIT_LFS_SKIP_SMUDGE=1`
for the `git clone` command. The [desktop test suite](../README.md#offline-tests)
runs with LFS pointers.
For [Booster Studio 5v5](../README.md#booster-studio-5v5), fetch the motion
models below. The build expects a simulator checkout at `../robocup-simulator`
with ONNX Runtime 1.22.x (Linux x86_64 CPU) in its `.deps/onnxruntime`
directory. To use other locations, set `ROBOCUP_SIMULATOR_ROOT` and
`ONNXRUNTIME_ROOT`, respectively.

```bash
git lfs install --local
git lfs pull --include="src/bhuman_motion/models/*.onnx" --exclude=""
```

On a connected K1, run `./scripts/install.sh` as the robot user with the
matching Booster SDK available. It installs missing apt packages and pulls
the required archives and assets. For a disconnected K1, use the commands
below from a connected checkout of the same revision for the default X5
configuration. Include any other engines enabled by local overrides.

```bash
git lfs install --local
git lfs pull --include="deps/cache/*.tar.gz,src/bhuman_motion/models/*.onnx,src/vision/thirdparty/lib/*,src/vision/model/k1_digua_20260611_det.engine" --exclude=""
git lfs ls-files --long
```

Transfer the working tree with the downloaded files to the K1. Install
system packages in advance. Run `./scripts/install.sh --offline` on the robot,
then `./scripts/install.sh --check`. Pass the same custom `--sdk-root` and
`--prefix` to both commands if needed. Neither mode downloads files or calls
apt. Check mode leaves the installation unchanged.

## Prepare a public release

Review the [component notices](../THIRD_PARTY_NOTICES.md) and
[release checklist](../CONTRIBUTING.md#release-checklist), including repository
history and the contents of bundled archives. Adding LFS attributes alone
does not transfer the objects. Check a clean clone from the release remote
with read access equivalent to the public audience. The following checks
require **every** indexed object, including inactive models and images.

```bash
git lfs pull --include="*" --exclude=""
git lfs fsck --pointers HEAD
git lfs fsck --objects HEAD
python3 -B scripts/check_repository.py --require-assets --strict-licenses
```
