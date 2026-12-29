# K1 真机常用脚本

[返回首次部署](../README.zh-CN.md#k1-首次部署) · [配置文件索引](configuration.md) · [English quick start](../README.md#first-k1-deployment)

以下命令在 **K1 Orin 的项目根目录**用普通用户执行。比赛中先按 **LT+X** 返回手动，站稳后执行 `./scripts/stop.sh`。切换相机、标定或维护前，退出其他 Agent、预览和控制客户端。

**停止策略后独立运控仍能响应摇杆。** 部署、切换或停止运控前，先可靠支撑机器人，按原厂流程切到阻尼模式，确认关节控制已释放。涉及运动的操作要清空周边，安排操作员随时准备急停。

## 1. 检查 Orin 和 X5 校时

TCP 图像使用相机的采集时间。如果图像时间戳比 Orin 的时钟快超过 50 ms 或慢超过 500 ms，视觉会丢弃该帧。相机切换脚本不会校时。

在 Orin 检查 UTC 时间和 chrony 同步源，再通过 SSH 检查 X5。相机板地址不同的机器请先设置 `X5_HOST`。

```bash
date -u
chronyc tracking
chronyc sources -v
ssh "root@${X5_HOST:-192.168.127.10}" 'date -u; chronyc tracking; chronyc sources -v'
```

检查两端是否选中了可用时钟源（`*`），并查看 `System time` 和 `Leap status`。离线场地可将 Orin 指向局域网内时间准确的 NTP 服务器，X5 跟随 Orin。待两端同步稳定后再启动视觉。若重启后日期反复重置，请检查实时时钟和电池。

## 2. 切换 TCP 和 Topic

[相机脚本](../scripts/camera_transport.sh)默认通过 SSH 判断 X5 服务类型。使用已配置的 SSH 密钥，或安装 `sshpass` 后按提示输入密码。先查状态，再按需选择一种传输方式。

| 用途 | 命令 |
| --- | --- |
| 查看 X5 服务或自动识别的 Orin 接收服务 | `./scripts/camera_transport.sh status` |
| 仅查看本机 Orin 桥接服务 | `./scripts/camera_transport.sh status --orin-bridge` |
| 比赛用 TCP 直连 X5，接收 RGB | `./scripts/camera_transport.sh tcp` |
| 手眼标定用 ROS 2 图像话题和 CameraInfo | `./scripts/camera_transport.sh topic` |

切换会调整相机服务和源码、安装目录中已有的视觉配置。看到 `Camera transport: tcp` 或 `Camera transport: topic` 后重启视觉和 Brain。切换前的主配置和服务状态保存在 `${XDG_STATE_HOME:-$HOME/.local/state}/robocup_demo/camera/` 下。仅传 `camera_transport:=tcp` 不会切换相机服务。

部分机器的 X5 固定发送 TCP，由 Orin 桥接到 Topic。这类机器可在切换命令后加 `--orin-bridge`。首次安装 X5 发送端前，请核对[工具来源和适用机型](../scripts/x5/README.md)。`./scripts/install_x5_tcp.sh --install` 会使用 sudo、替换相机服务并配置 chrony，已部署的机器日常切换无需重装。

## 3. 预览与手眼标定

构建完成后单独运行 `./scripts/start_vision.sh`，无图形界面时加 `show_det:=false`。TCP 模式下启动视觉可能暂停原厂视频和其他接收端。查看 `[Camera Perf]` 的 `tcp_rx_fps` 判断实际收帧率。没有 ROS 图像订阅者时，`forwarded_fps` 为零是正常现象。按 Ctrl+C 退出。

手眼标定需要图形界面、有效的头部姿态、Ceres 和一块 **11 × 8 内角点、方格边长 0.05 m** 的棋盘。先停止预览，再执行以下命令。

```bash
./scripts/camera_transport.sh topic
./scripts/start_calibration.sh
```

1. 确认图像、相机内参和姿态正常。从不同位置和角度采集棋盘，按 `s` 选帧，至少选 8 帧。
2. 按 `c` 计算，`r` 重新采集，`q` 退出。结果保存在 `~/Workspace/calibration_log/`。
3. 检查结果后分别决定是否覆盖输入 YAML 和 `/opt/booster/vision.yaml`。输入 `y` 确认，直接回车跳过。仅编译可运行 `./scripts/start_calibration.sh --build-only`。
4. 若更改了源码配置，重新构建视觉。比赛走 TCP 时执行 `./scripts/camera_transport.sh tcp`，再次预览并退出。更多选项见[标定说明](../src/vision/README.md#camera-calibration)。

## 4. 安装、构建与运控

构建前，在每台 K1 的 [`src/brain/config/config.yaml`](../src/brain/config/config.yaml) 中设置队号、球衣号、角色和裁判机 IP。安装环境记录在 `~/.config/robocup_demo/build.env`。使用自定义 SDK 或依赖目录时，安装和检查要传相同的 `--sdk-root` 和 `--prefix`。

| 用途 | 命令 |
| --- | --- |
| 安装系统包和[依赖](../deps/README.md)，按需下载模型 | `./scripts/install.sh --sdk-root ../booster_robotics_sdk` |
| 只检查已有安装，SDK 路径与安装时保持一致 | `./scripts/install.sh --check --sdk-root ../booster_robotics_sdk` |
| 编译全仓，保留当前运控服务 | `./build.sh --no-deploy-motion` |
| 编译 Brain、运控及其依赖，保留当前服务 | `./scripts/build_brain.sh --no-deploy-motion` |
| 部署已编译的运控，启动并启用开机自启 | `./scripts/deploy_motion.sh` |
| 查看独立服务状态 | `./scripts/deploy_motion.sh status` |
| 核对运行中的服务、工作区、构建和 DDS 域 | `./scripts/deploy_motion.sh check` |
| 检查实时运控状态和接管条件 | `./scripts/change_custom.sh --check` |

`./build.sh` 和 `./scripts/build_brain.sh` 省略 `--no-deploy-motion` 时都会自动部署。若同时装有 Python 和 C++ 两套服务，用 `booster` 用户执行 `./scripts/k1-motion status`。确认已释放关节控制后，按需运行 `./scripts/k1-motion cpp` 或 `./scripts/k1-motion python` 切换，操作可能重启服务。只停止空闲运控用 `./scripts/deploy_motion.sh stop`，开机自启设置保留。

## 5. 启动、接管与停止

1. 执行 `./scripts/start.sh --check`，核对 `Player` 行的队号、球衣号、角色、裁判机地址和相机模式。临时覆盖参数时，预检和启动要带上同一组参数，例如 `role:=striker gc_ip:=192.0.2.10`，请使用实际地址。
2. 确认现场保护到位，在原厂 **Walk** 模式站稳、松开摇杆后运行 `./scripts/start.sh`。脚本会替换本工作区旧的比赛进程组，启动视觉、裁判通信和 Brain，默认请求 Custom。等待 `Custom ready` 并确认视觉正常。
3. 按 **LT+A** 定位，在 `brain.log` 核对位姿，再按 **LT+B** 交给策略。无手柄时依次使用 `./scripts/remote_button.sh localize` 和 `./scripts/remote_button.sh strategy`，每一步都要等上一步确认完成。
4. 按 **LT+X** 或执行 `./scripts/remote_button.sh manual` 返回手动，站稳后运行 `./scripts/stop.sh`。判罚解除后从 Stand 切回 Walk 或起身完成时，策略可能重新接管。搬动前先停策略。**停止脚本不能代替急停。**
