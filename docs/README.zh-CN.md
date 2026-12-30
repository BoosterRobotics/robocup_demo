# Soccer Python · Booster K1 机器人足球

[English](../README.md) · [真机常用脚本](README.md) · [离线示例](#离线示例)

同一套 Python 五人制足球策略可在 Booster K1 真机和 Booster Studio 中运行。每名球员根据自己的观测和队友广播决定走位、传球和射门。

## 拉取代码和模型

在工作电脑上安装 Git、Git LFS、Python 3.10 和 Make。克隆仓库后，进入项目根目录拉取并校验模型和依赖：

```bash
git lfs install --local
git lfs pull
make assets
```

看到 `Source checks passed. Asset hashes verified.` 即表示校验通过。以下命令均在项目根目录执行。只跑仿真可直接跳到 [Booster Studio](#booster-studio-5v5)。

## Booster Studio 5v5

### 1. 首次部署

在 Linux x86_64 工作电脑上安装 Docker 和 带有 K1 Pro 5v5 场景的Booster Studio。

在项目根目录下创建或编辑 `.booster-studio/project.json`。设置以下字段，保留其他已有配置。

```json
{
  "version": 2,
  "scene": {
    "mode": "pinned",
    "id": "football_match_pro_pitch_10_K1"
  },
  "projectMode": "soccer-match"
}
```

在 Studio 中打开 `soccer-python` 项目根目录，选择本地 K1 虚拟机器人，点击 **构建运行**。球场加载后，在工作电脑的项目根目录查询容器名。

```bash
docker ps --filter label=simulator.protocol --format '{{.Names}}'
```

将下文所有命令中的 `48elh-k1` 替换为实际容器名，执行以下命令初始化运控环境。重建容器或修改运控代码、模型、配置后需重新执行。

```bash
./scripts/setup_sim_container.sh --container 48elh-k1 --backend cpu --motion-backend bhuman
```

`--motion-backend bhuman` 只选择 soccer-python 的运控模块，不会切换对手。

此时对战默认配置红队为本项目代码，蓝队为Booster AI。

### 2. 默认对手：Booster AI

1. 确认**红队为 soccer-python，蓝队为 Booster AI**。两队就绪后，在裁判面板点击 **开始**。

2. 下面列出与Booster AI的五场测试结果：

| 场次    | soccer-python（红队）进球 | Booster AI（蓝队）进球 |
| ------- | :-----------------------: | :--------------------: |
| 第 1 场 |             6             |           0            |
| 第 2 场 |             8             |           0            |
| 第 3 场 |             6             |           0            |
| 第 4 场 |             8             |           0            |
| 第 5 场 |             6             |           0            |

![红队进球集锦](assets/red-goals.gif)

### 3. 切换对手：以 B-Human 为例

本示例需要**已适配 Booster Studio 的 B-Human 对手包**。

1. 结束当前比赛，保持球场和仿真容器运行。复用默认对战时由 Studio 构建的 soccer-python 包。
2. 将 B-Human 对手包放到项目的 `build/`，命名为‘de.bhuman.studio.red-2.0.0.agent‘。如果放在其他位置，在下方部署命令末尾追加 `--red-agent-source /实际路径/对手包.agent`。
3. 在工作电脑的项目根目录依次执行以下命令，校验 soccer-python 包，再用 `--match` 重新部署两队。

   ```bash
   ./scripts/verify_agent_artifact.sh --write-checksum --allow-sim-x86-only       build/com.boosterobotics.pysoccer-0.1.0.agent
   python3 scripts/deploy_sim_agent.py --container 48elh-k1 --match
   ```

4. 确认**红队为 B-Human，蓝队为 soccer-python**。两队就绪后，直接在裁判面板点击 **开始**。此时不要再点 **构建运行**，否则可能恢复默认对阵。

5. 下面列出与bhuman的两场测试结果：

| 场次    | soccer-python（蓝队）进球 | B-Human（红队）进球 |
| ------- | :-----------------------: | :-----------------: |
| 第 1 场 |             3             |          2          |
| 第 2 场 |             2             |          4          |
| 第 3 场 |             1             |          2          |

![蓝队进球集锦](assets/blue-goals.gif)

若修改了 Python 策略或配置，先执行 `./scripts/internal/agent/build_agent.sh` 重新构建 soccer-python 包。然后重复第 3、4 步。

## K1 首次部署

适用于搭载 Jetson Orin 的 Booster K1 教育版和专业版（Ubuntu 22.04、JetPack 6、ROS 2 Humble）。

将校验后的完整项目复制到 K1 上任意可写目录，例如 `/home/booster/soccer-python`。进入该目录后再安装和构建。更新时保留各机的 `config/local/`；如果更换部署目录，请在新目录重新安装和构建。

### 1. 校时与视频流

先停止比赛、标定和视觉预览。在 **K1 的 Orin 主板**上运行一次，按提示配置到 X5 相机板的 SSH 连接：

```bash
./scripts/camera_transport.sh --setup-ssh
```

如果每次断电重启后系统时间都回到 1970 年，请检查实时时钟（RTC）的纽扣电池，电量不足时更换。比赛网络无法访问互联网时，可用时间正确的工作电脑通过局域网给 K1 校时。

推荐使用 TCP 直连 X5。根据机器人时间选择**一条**命令：

| 情况     | 在哪里执行 | 命令                                                                 |
| -------- | ---------- | -------------------------------------------------------------------- |
| 时间不准 | 工作电脑   | `./scripts/fix_camera.sh 192.168.10.102 /home/booster/soccer-python` |
| 时间正确 | K1 Orin    | `./scripts/camera_transport.sh tcp`                                  |

`fix_camera.sh` 的两个参数分别是 **Orin 的 IP** 和 **K1 上的项目路径**，请按实际情况替换。两条命令都会同步 X5 时间、切换到 TCP 并检查图像。

支持 60 Hz 采集的相机可通过 TCP 提供约 60 帧/秒的 RGB 输入。在 Orin 上用 `python3 scripts/check_camera.py tcp --measure-fps` [实测帧率](README.md#2-k1-上切换-tcp-和-topic)。

### 2. 配置球员并构建

在 **K1** 上编辑 [config/local/player.json](../config/local/player.json)，填写裁判机登记的队号（1–255）、队内唯一的球衣号（1–5）和裁判机 IPv4 地址：

```json
{"team_id": 70, "player_id": 2, "field_type": "MField", "game_controller_ip": "192.168.30.131"}
```

`field_type` 选择[场地预设](../config/README.md)：`SField` 为 9 × 6 米，`MField` 为 14 × 9 米（默认），`LField` 为 22 × 14 米。K1 视觉、定位和相机标定共用同一预设。升级后在 K1 上执行一次 `./scripts/build_real.sh --ros-only`。以后切换场地只需修改 `field_type`，重启比赛或视觉预览即可。

退出其他比赛和 Agent，确认机器人在原厂模式下站稳、摇杆回中。用普通用户执行：

```bash
./scripts/install.sh
./scripts/build_real.sh
```

构建会按需部署运控服务。首次上场前，按[视觉补偿标定指南](README.md#3-k1-上标定视觉补偿)校准相机。

### 3. 预检、启动和停止

在 **K1** 上执行第一条命令，核对队号、球衣号和裁判机 IP。预检通过且现场保护到位后，再执行第二条：

```bash
./scripts/start_real.sh --check
./scripts/start_real.sh
```

裁判机处于 INITIAL 时先定位，确认位姿后再准备。没有手柄时，可在 K1 上按阶段逐条执行对应命令。

| 操作               | 手柄  | 终端                         |
| ------------------ | :---: | ---------------------------- |
| 定位               | LT+A  | `./scripts/k1_shortcut.sh A` |
| 准备               | LT+B  | `./scripts/k1_shortcut.sh B` |
| 开始，跟随裁判指令 | LT+X  | `./scripts/k1_shortcut.sh X` |
| 返回手动           | LT+Y  | `./scripts/k1_shortcut.sh Y` |

停止时先返回手动，站稳后执行 `./scripts/stop.sh`。

**修改 `player.json` 或 [camera.json](../config/local/camera.json) 后重启比赛即可生效，无需编译。** 单独预览时重启视觉即可加载新的补偿角。修改 ROS 包或 C++ 代码后重新运行 `./scripts/build_real.sh`。

## 离线示例

只需 Python 3.10，无需机器人或 ROS。

```bash
python3 -S -m scripts.examples.decision  # 射门与裁判叫停
python3 -S -m scripts.examples.kickoff   # 收到接应确认时传球，超时则踢向空当
```

[Apache 2.0](../LICENSE) · [第三方许可与参赛条款](THIRD_PARTY.md)

This product includes software developed by B-Human (http://www.b-human.de).

This product includes software developed by Nao Devils (https://naodevils.de).
