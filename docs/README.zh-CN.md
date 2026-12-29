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

| 情况 | 在哪里执行 | 命令 |
| --- | --- | --- |
| 时间不准 | 工作电脑 | `./scripts/fix_camera.sh 192.168.10.102 /home/booster/soccer-python` |
| 时间正确 | K1 Orin | `./scripts/camera_transport.sh tcp` |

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

| 操作 | 手柄 | 终端 |
| --- | --- | --- |
| 定位 | LT+A | `./scripts/k1_shortcut.sh A` |
| 准备 | LT+B | `./scripts/k1_shortcut.sh B` |
| 开始，跟随裁判指令 | LT+X | `./scripts/k1_shortcut.sh X` |
| 返回手动 | LT+Y | `./scripts/k1_shortcut.sh Y` |

停止时先返回手动，站稳后执行 `./scripts/stop.sh`。

**修改 `player.json` 或 [camera.json](../config/local/camera.json) 后重启比赛即可生效，无需编译。** 单独预览时重启视觉即可加载新的补偿角。修改 ROS 包或 C++ 代码后重新运行 `./scripts/build_real.sh`。

## Booster Studio 5v5

在 Linux x86_64 工作电脑上安装 Docker 和 Booster Studio。使用 Studio 自带的 K1 Pro 5v5 场景，无需另行生成。

Studio 中的决策、队友广播、消息有效期和运控重试都按 ROS `/clock` 计时。暂停仿真时，消息不会因现实时间流逝而过期。真机仍使用原有时钟。

### 1. 首次配置场景和运控

在项目根目录的 `.booster-studio/project.json` 中设置以下字段，保留其他已有配置。文件不存在时可手动创建。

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

在 Studio 中打开 `soccer-python` 项目根目录，选择本地 K1 虚拟机器人，点击 **仿真** 启动容器。球场加载后，在宿主机项目根目录查询容器名。

```bash
docker ps --filter label=simulator.protocol --format '{{.Names}}'
```

将下文的 `48elh-k1` 替换为实际容器名。首次使用时初始化本项目的运控环境，重建容器或修改运控代码、模型、配置后需重新执行。

```bash
./scripts/setup_sim_container.sh --container 48elh-k1 --backend cpu --motion-backend bhuman
```

`--motion-backend bhuman` 指本项目使用的运控模块。对战 Studio 自带的 Booster AI 无需准备 B-Human 源码。

### 2. 默认对战（红队 soccer-python，蓝队 Booster AI）

Studio 在己方开球和非点球定位球阶段使用球员检测。运动战中，仅将最近 0.25 秒内经确认的对手轨迹提供给战术决策，行走和出脚接近避障保留原输入。在 [src/param.py](../src/param.py) 中设置 `STUDIO_TACTICAL_PLAYER_DETECTION = False` 可恢复为仅己方重启时检测，设置 `STUDIO_PLAYER_DETECTION = False` 可全部关闭。修改后重新构建 Agent。两个开关均不影响真机或独立的 B-Human 对手包。

在 Studio 中打开本项目，选中 K1 虚拟机器人，点击 **构建运行**。两队就绪后，在裁判面板点击 **开始**。

### 3. 切换对手（红队 B-Human，蓝队 soccer-python）

保持球场打开。切换对手时只需构建红队 B-Human，蓝队复用上一步由 Studio 构建的 soccer-python 包。

将 `BHUMAN_SOURCE` 指向 B-Human 源码。若使用原版 Release（已验证 `8ab2b6e5`），另设 `BHUMAN_STUDIO_PORT` 指向包含 `Make/BoosterStudio/`、`Src/Apps/BoosterStudio/`、场景和打包配置的 Studio 适配仓库。补丁只应用到临时构建目录。构建环境需提供签名配置 `AGENT_SIGN_KEYSTORE_PASSWD`。

```bash
export BHUMAN_SOURCE=/path/to/BHumanCodeRelease
./scripts/internal/studio/build_bhuman_sim_agent.sh 48elh-k1
./scripts/verify_agent_artifact.sh --write-checksum --allow-sim-x86-only build/com.boosterobotics.pysoccer-0.1.0.agent
python3 scripts/deploy_sim_agent.py --container 48elh-k1 --match
```

部署完成后，直接在裁判面板点击 **开始**。不要再次点击 **构建运行**，否则可能恢复默认对阵。

红队使用各自相机的球员检测。查看 `/robot1/bhuman/decision` 至 `/robot5/bhuman/decision` 中的 `obstaclesRelativeMm`（自身坐标下的 x、y、类型）和 `opponentsOnFieldMm`（对手的球场坐标）。`playerPosePaired` 表示是否匹配到拍摄时刻的位姿。踢球或盘带时，`targetDirectionRad` 表示相对自身的目标方向。

再次对战 B-Human 时，点击 **仿真** 加载球场，复用已有的红队包。若修改了 Python 策略或策略配置，先执行 `./scripts/internal/agent/build_agent.sh` 重新构建蓝队。然后依次执行上面的校验和部署命令。

## 离线示例

只需 Python 3.10，无需机器人或 ROS。

```bash
python3 -S -m scripts.examples.decision  # 射门与裁判叫停
python3 -S -m scripts.examples.kickoff   # 收到接应确认时传球，超时则踢向空当
```

[Apache 2.0](../LICENSE) · [第三方许可与参赛条款](THIRD_PARTY.md)

This product includes software developed by B-Human (http://www.b-human.de).

This product includes software developed by Nao Devils (https://naodevils.de).
