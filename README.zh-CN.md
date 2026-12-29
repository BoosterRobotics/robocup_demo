# Soccer C++ · Booster K1 机器人足球

[English](README.md) · [真机常用脚本](docs/README.md) · [Booster Studio 5v5](#booster-studio-5v5) · [离线测试](#离线测试)

## 拉取代码和模型

安装 Git、Git LFS、Make、Python 3.10+ 和 PyYAML（Ubuntu 包名为 `python3-yaml`）。克隆仓库后，所有命令均在项目根目录执行。使用以下命令下载并校验全部模型和依赖。

```bash
git lfs install --local
git lfs pull --include="*" --exclude=""
make assets
```

## K1 首次部署

适用于 Jetson Orin 主板的 Booster K1，参考系统为 ARM64 Ubuntu 22.04、JetPack 6.2、CUDA 12.6、TensorRT 10.3 和 ROS 2 Humble。需保留原厂相机和电机服务，另行准备匹配的 Booster Robotics SDK。

在 **K1 的 Orin 主板**上使用普通用户操作。将仓库放在可写目录，按实际路径指定 SDK。安装脚本会按需下载模型和依赖。离线部署请先准备[依赖和模型文件](deps/README.md)，再使用 `--offline`。

```bash
./scripts/install.sh --sdk-root ../booster_robotics_sdk
./scripts/install.sh --check --sdk-root ../booster_robotics_sdk
```

### 1. 校时与视频流

按[真机手册](docs/README.md)同步 Orin 与 X5 相机板的系统时间，确认 Orin 可以通过 SSH 访问 X5。默认使用 TCP。先停止比赛、预览和标定，再检查相机服务。仅当需要切换时执行第二条命令。

```bash
./scripts/camera_transport.sh status
./scripts/camera_transport.sh tcp
```

### 2. 配置球员并构建

在每台 K1 上直接编辑 [`src/brain/config/config.yaml`](src/brain/config/config.yaml)。在 `game` 下填写裁判机登记的队号（`team_id`）、队内唯一的球衣号（`player_id`，1–5）和角色（`player_role`，`striker` 或 `goal_keeper`）。将 `game_control_ip` 设为裁判机的 IPv4 地址。

**`./build.sh` 默认部署、启动独立运控服务并启用开机自启。** 只编译时使用 `./build.sh --no-deploy-motion`。部署前先停止策略，可靠支撑机器人，切回原厂阻尼模式并确认关节控制已释放。

```bash
./build.sh
./scripts/deploy_motion.sh check
```

首次上场前按[真机手册](docs/README.md)检查图像、手眼标定和相机传输模式。

### 3. 预检、启动和停止

先运行 `./scripts/start.sh --check`，核对队号、球衣号、角色、裁判机 IP 和相机模式。

可靠支撑机器人，清空周边。在原厂 **Walk** 模式下站稳并松开摇杆后，执行 `./scripts/start.sh`。等待 **Custom ready**，确认视觉正常，再按顺序操作。

| 操作 | 手柄 | 终端 |
| --- | --- | --- |
| 定位 | LT+A | `./scripts/remote_button.sh localize` |
| 交给策略 | LT+B | `./scripts/remote_button.sh strategy` |
| 返回手动 | LT+X | `./scripts/remote_button.sh manual` |

停止时先返回手动，站稳后执行 `./scripts/stop.sh`。**独立运控仍可响应手动行走指令。**

## Booster Studio 5v5

默认对阵为**红色主队 B-Human Red 2.0.0**（`robot1` 至 `robot5`）和**蓝色客队 K1 Demo**（`robot6` 至 `robot10`）。两队球衣号各为 1 至 5。Demo 使用本仓库的 `bhuman_motion`。

首次运行前，请准备[红队原包](studio/opponent/README.md)，按[首次构建指南](studio/README.zh-CN.md#首次构建)编译仿真程序。修改 C++ 后先执行 `./studio/build.sh --home-only` [重新构建 Demo](studio/README.zh-CN.md#构建与迭代)。

1. 确认 Docker 正在运行。用 Booster Studio 打开**项目根目录**（含 `agent.toml` 和 `.vscode/tasks.json`），选择**本地 K1 虚拟机器人**，确认场景为 **Soccer Tournament (5v5 Pro)**。
2. 点击工具栏的 **▶ 运行**。Studio 会打包 Demo，先启动临时阵容（红队 Demo、蓝队 Booster AI）。
3. 在底部的 **OUTPUT（输出）** 面板中选择 **Agent Dev**，等待出现 `[start-agent] success`。裁判保持在 `initial`。
4. 点击左上角菜单 **终端 → 运行任务…**，选择 `BS 5v5 - Run Demo vs B-Human`。任务会切换双方，确认主队为 `de.bhuman.studio.red`、客队为 `com.booster.k1demo.five`。
5. 在任务终端查看两队状态。若提示 `Waiting for simulation clock`，先在仿真视口恢复播放，等几秒后通过 **终端 → 运行任务…** 选择 `BS 5v5 - Show team status` 复查。
6. 确认以下五项均为 **5/5**，再点击计分板上的**开始**。

```text
K1 Brain 5/5  •  bhuman_motion 5/5  •  Custom 5/5  •  B-Human 5/5  •  Blue ready 5/5
```

**使用旧阵容** 时，第 4 步改为在项目根目录执行 `python3 scripts/bs/bs_opponent.py --legacy --wait-home`。Demo 为红队，B-Human 为蓝队，最后一项应为 `Red ready 5/5`。

**对战内置 Booster AI** 时，完成前 3 步后，直接通过 **终端 → 运行任务…** 选择 `BS 5v5 - Show team status`。忽略 B-Human 计数，确认红队其余四项均为 **5/5**、蓝队五人到场后，点击**开始**。

## 离线测试

在 Ubuntu 22.04 上安装依赖后即可运行，无需 ROS、GPU、模型或机器人。

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git patch libeigen3-dev libgtest-dev \
  libopencv-dev libyaml-cpp-dev python3-yaml
make check
make demo
make test
```

`make check` 检查仓库并测试 Studio 工具，`make demo` 回放进攻决策并对照基准，`make test` 运行完整 CPU 测试。更多选项见[贡献指南](CONTRIBUTING.md)。

[Apache 2.0](LICENSE) · [第三方许可与参赛条款](THIRD_PARTY_NOTICES.md) · [发布清单](CONTRIBUTING.md#release-checklist) · [变更记录](CHANGELOG.md)

This product includes software developed by B-Human (http://www.b-human.de).
