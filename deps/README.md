# K1 native dependencies · 真机 C++ 开发依赖

[K1 setup](../README.md#first-k1-deployment) · [Asset inventory](assets.json) · [Distribution notes](../docs/THIRD_PARTY.md)

The complete distribution keeps two pinned Linux ARM64 archives in `deps/cache/`.
The K1 installer verifies them before extracting into `build/k1-deps/`. A source-only
copy omits the archives. Supply verified, authorized copies or point
`BOOSTER_SDK_ROOT` and `ONNXRUNTIME_ROOT` at compatible SDK installations.
The workstation examples do not require either SDK.

完整发行包中，`scripts/install.sh` 使用 `deps/cache/` 的两个 ARM64 压缩包，校验值和安装位置见 [k1_native_deps.sh](../scripts/internal/k1/k1_native_deps.sh)。纯源码版不附带归档。已有合规的开发包可直接指定上述两个环境变量。不要传输已解压的 `build/`。

- `onnxruntime-1.22.0-linux-aarch64.tar.gz`：Microsoft ONNX Runtime v1.22.0 C/C++ 头文件及 Linux ARM64 1.22.0 wheel 的共享库。来源说明在包内 `INSTALL_SOURCE.txt`。保留 `libonnxruntime.so`、`libonnxruntime.so.1` 和实际库之间的软链接。
- `booster-robotics-sdk-87a9a26-linux-aarch64.tar.gz`：Booster Robotics SDK 的 ARM64 静态库、头文件与许可声明。更新时可在对应 SDK 仓库执行：

```bash
git archive --format=tar.gz --prefix=booster_robotics_sdk/ \
  87a9a26d06a94ddd50968e7576f1170f6fa5a80f LICENSE include lib/aarch64 \
  > booster-robotics-sdk-87a9a26-linux-aarch64.tar.gz
```

升级后同步更新安装脚本中的归档文件名和 SHA-256，在 K1 上运行 `./scripts/install.sh` 和 `./scripts/build_real.sh --motion-only --no-deploy-motion` 验证。
