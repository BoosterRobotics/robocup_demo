# Native K1 vision

The complete hardware tree contains a ROS 2 package here. It consumes camera
frames and publishes projected detections and field observations. Its shared
observation ring also supplies the native K1 player.

**Source-only copies include metadata only.**
See the [distribution inventory](../../../../docs/THIRD_PARTY.md) before including
the implementation in a public release. The [upstream record](UPSTREAM.json)
identifies the original project and file hashes. It is not a drop-in copy of
this project's modified package.

For a hardware build, use a separately authorized, matching revision of the
complete package (including its `config/`, `include/`, `src/` and `thirdparty/`
trees, build files and notices). The [engine manifest](MODELS.json) identifies
the detector needed by this node. Run the [K1 checks](../../../../README.md#first-k1-deployment)
after installation. The offline Python examples and standalone C++ motion
builds do not load this package.

真机完整包的主配置在 `config/vision.yaml`，场线检测在 `src/field_lines.cpp`，
观测共享内存在 `src/observation_ring.cpp`。纯源码发行版仅含说明、来源和清单，
不能直接在 K1 上启动视觉。详见[相机配置](../../../../docs/README.md)。
