# Soccer C++ · Booster K1 机器人足球

[English](README.md)

## 拉取代码和模型

安装 Git、Git LFS、Make、Python 3.10+ 和 PyYAML。克隆仓库后，所有命令均在项目根目录执行。使用以下命令下载并校验全部模型和依赖。

```bash
git lfs install --local
git lfs pull --include="*" --exclude=""
make assets
```

## Booster Studio 5v5

1. 启动 Docker。在 Booster Studio 中选择 **文件 → 打开文件夹…**，打开 Demo 根目录。
2. 选择**本地 K1 虚拟机器人**，确认场景为 **Soccer Tournament (5v5 Pro)**。首次使用可点 **添加机器人 → 创建虚拟机器人**，类型选 **本地**，型号选 **Booster K1**。
3. 点击工具栏的 **▶ 运行**，在底部 **输出 → Agent Dev** 中等待 `[start-agent] success`。此时默认对战 Booster AI。

### 对战 Booster AI（Demo 红队）

在 **终端 → 运行任务…** 中选择 `BS 5v5 - Show team status`。确认 `K1 Brain`、`bhuman_motion`、`Custom`、`Red ready` 均为 `5/5`，蓝队 5 人到场后，点击计分板的 **开始**。

实测Studio中比赛情况
| 场次 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 比分 | 8:0 | 9:0 | 7:0 | 9:0 | 7:0 | 9:0 | 9:0 | 8:0 | 9:0 | 7:0 |

![对战 Booster AI 进球集锦。Demo 红队中场远射、边路内切、禁区反抢破门。](docs/highlights/vs-booster-ai.gif)

### 可选对战 B-Human（Demo 蓝队）

1. 在 **终端 → 运行任务…** 中选择 `BS 5v5 - Run Demo vs B-Human`。
2. 等任务终端的五项计数全部达到 `5/5`，最后一项为 `Blue ready 5/5`，再点击计分板的 **开始**。

实测Studio中比赛情况
| 场次 | 1 | 2 | 3 | 4 | 5 |
| --- | :---: | :---: | :---: | :---: | :---: |
| 比分 | 2:0 | 1:1 | 3:1 | 2:1 | 1:2 |

![对战 B-Human 进球集锦。Demo 蓝队打入三球，最后由 8 号边路长传，7 号抢射锁定 3:1。](docs/highlights/vs-bhuman.gif)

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

在 K1 上编辑 [`src/brain/config/config.yaml`](src/brain/config/config.yaml)。填写裁判机登记的队号（`team_id`）、唯一的球衣号（`player_id`，1–5）和角色（`striker` 或 `goal_keeper`）。将 `game_control_ip` 设为裁判机的 IPv4 地址。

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
