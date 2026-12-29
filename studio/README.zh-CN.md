# 在 Booster Studio 中运行 K1 Demo

[English](README.md) · [仓库说明](../README.zh-CN.md) · [B-Human 对手包](opponent/README.md)

默认由 **B-Human Red 2.0.0 担任红色主队，K1 Demo 担任蓝色客队**。也可让 Demo 担任红色主队，对阵旧版 B-Human Blue 或 Studio 内置 AI。首次编译 Demo 依赖外部 `robocup-simulator` 仓库。仅运行[离线测试](#离线测试)时，无需准备该仓库、仿真器或对手包。

用 Booster Studio（BS）打开含有 `agent.toml` 的**仓库根目录**。工程固定使用 **Soccer Tournament (5v5 Pro)**，场景 ID 为 `football_match_pro_pitch_10_K1`。参考环境为 Linux x86_64、Docker Desktop、BS `1.16.0-daily.20261223.56cc6575` 和 ROS 2 Humble。

**首次切换到蓝队前，先重建并重新部署 Demo。** 新版支持 `robot1` 至 `robot10`，为每名 Demo 球员启动一个 `brain_node` 和一个 `bs_motion`，由本仓库的 `bhuman_motion` 在 K1 的 Custom 模式下直接控制关节。旧版运控只接受主队编号。工具栏会复用 `res/brain/` 中的程序。

## 首次构建

请在**宿主机**终端进入仓库根目录，准备 Docker、Python 3.10 或更高版本、Git LFS、rsync 和 GNU patch。构建前启动 Docker，在 BS 资源库中安装 K1 模型和 5v5 Pro 场景。

1. 从维护者获取兼容的 `robocup-simulator` 仓库，默认与本仓库并列存放。它不随本仓库发布。若另放在其他路径，请将 `ROBOCUP_SIMULATOR_ROOT` 设为绝对路径。确认其中有以下文件。即使只运行 `--check`，也会执行该仓库的 Python 脚本来准备临时源码副本，请先确认来源可信。

   ```text
   scripts/prepare_demo_sim.py
   third_party/strategy_deps/compat/cmake/Findrerun_sdk.cmake
   third_party/strategy_deps/compat/include/rerun.hpp
   ```

2. 准备 **Linux x86_64 CPU 版 ONNX Runtime 1.22**，默认路径为仿真器仓库下的 `.deps/onnxruntime`。已有完整发行目录时，将 `ONNXRUNTIME_ROOT` 指向包含 `include/`（API 22 头文件）、`lib/libonnxruntime.so.1` 或 `lib/libonnxruntime.so`、`LICENSE` 和 `ThirdPartyNotices.txt` 的根目录。实机 ARM64 库不兼容。另一种方法是使用仿真器仓库的安装脚本，需 Python venv 和 `BHumanCodeRelease/Util/onnxruntime/include` 下的 1.22 头文件。按实际位置调整以下路径。

   ```bash
   export ROBOCUP_SIMULATOR_ROOT="$(realpath ../robocup-simulator)"
   export ROBOCUP_BHUMAN_ROOT="$(realpath ../BHumanCodeRelease)"
   "$ROBOCUP_SIMULATOR_ROOT/scripts/setup_native_onnxruntime.sh"
   ```

3. 下载运控模型。构建会按 [sha256.json](../src/bhuman_motion/models/sha256.json) 校验行走 `K1_walk.onnx`、踢球 `K1_kick_inner.onnx` 和起身 `K1_fast_standup.onnx`、`K1_getup.onnx`。只下载到 Git LFS 指针时校验会失败。

   ```bash
   git lfs pull --include="src/bhuman_motion/models/*.onnx"
   ```

4. 选择一种对手并执行对应命令。`--check` 需要宿主机能找到 Docker 命令，但不会连接 Docker 服务、检查镜像或更改工程、缓存和已构建的包。

   **默认对战 B-Human Red** 时，将[指定的红队原包](opponent/README.md)放到 `studio/opponent/packages/de.bhuman.studio.red-2.0.0.agent`，也可设置 `BS_BHUMAN_RED_AGENT` 指向原包的绝对路径。构建和换队时都会校验 SHA-256，启动时原样安装。外部包由 Git 忽略，换机器或重新克隆后需单独准备。

   ```bash
   ./studio/build.sh --check
   ./studio/build.sh
   ```

   **使用 Studio 内置 AI** 时，只需构建 Demo。`--home-only` 沿用早期命名，生成的 Demo 包可用于主客两侧。

   ```bash
   ./studio/build.sh --home-only --check
   ./studio/build.sh --home-only
   ```

   **重建旧阵容** 时，将 `de.bhuman.studio.blue-2.0.0.agent` 放入同一目录，或用 `BS_BHUMAN_AGENT` 指定蓝队原包。详见[旧包查找顺序](opponent/README.md#source-and-compatibility)。

   ```bash
   ./studio/build.sh --legacy --check
   ./studio/build.sh --legacy
   ```

使用任务时应从设置好环境变量的终端启动 BS，让任务继承这些变量。也可直接在宿主机终端构建，再进入 BS 部署。

## 开始比赛

1. 确认 Docker 正在运行。用 Booster Studio 打开含 `agent.toml` 和 `.vscode/tasks.json` 的**项目根目录**，选择**本地 K1 虚拟机器人**，确认场景为 **Soccer Tournament (5v5 Pro)**。若工作区处于受限模式，核实代码后信任此目录以启用任务。
2. 完成[首次构建](#首次构建)后，点击工具栏的 **▶ 运行**。Studio 先启动红队 Demo 和蓝队 Booster AI。在底部的 **OUTPUT（输出）** 面板中选择 **Agent Dev**，等待出现 `[start-agent] success`。裁判保持在 `initial`。
3. 点击左上角菜单 **终端 → 运行任务…**，选择 `BS 5v5 - Run Demo vs B-Human`。任务校验两个包后停止临时阵容，将 B-Human 原包安装为红色主队，将同一个 Demo 包安装为蓝色客队，再启动双方。使用旧阵容或内置 AI 时按下文操作。
4. 在任务终端查看两队状态。若提示 `Waiting for simulation clock`，先在仿真视口恢复播放，等几秒后再查。可随时通过 **终端 → 运行任务…** 选择 `BS 5v5 - Show team status` 查看当前状态。对战 B-Human 时，确认下表中的两个 Agent ID 正确且以下五项均为 **5/5**，再点击计分板上的**开始**。

```text
K1 Brain 5/5  •  bhuman_motion 5/5  •  Custom 5/5  •  B-Human 5/5  •  Blue ready 5/5
```

| 队伍 | 场上球员 / 门将 | 仿真实例 | Agent ID |
| --- | --- | --- | --- |
| 主队 B-Human Red | 红 / 蓝 | robot1 至 robot5 | `de.bhuman.studio.red` |
| 客队 K1 Demo | 蓝 / 黄 | robot6 至 robot10 | `com.booster.k1demo.five` |

开局主队守左，客队守右。两队各自使用 1 至 5 号，裁判日志中的 `away:2` 对应 `robot7`。计分板可能仍显示 Challenger、Booster AI 或 HOME、AWAY，以任务输出的 Agent ID 为准。

- **旧阵容**　第 3 步改为在仓库根目录执行 `python3 scripts/bs/bs_opponent.py --legacy --wait-home`。红队为 Demo，蓝队 ID 为 `local.bhuman.k1blue5v5`，最后一项计数为 `Red ready 5/5`。
- **内置 AI**　跳过第 3 步。确认客队 ID 为 `com.booster.default3v3ai`，视口可见五名客队球员。忽略 B-Human 计数，确认 Demo 的四项计数均为 **5/5**。

## 在同一场地再踢一场

只点「开始」会沿用上一场的球员位置。对阵 B-Human 时，按以下顺序恢复开局站位。

1. 等比赛自然结束，或在计分板点**结束**。
2. 运行 **BS 5v5 - Stop both Agents**，等待任务确认双方都已停止。保持仿真视口打开。
3. 点视口右上角竖排工具条中的圆箭头**重置**，等十名球员回到两侧边线、球回到中圈。
   如果修改过 Demo 代码，先运行 **BS 5v5 - Build both Agents** 并等待构建成功。下一步只部署磁盘上的包，不会编译代码。
4. 运行 **BS 5v5 - Redeploy after pitch reset**，使用现有包恢复 B-Human 红队和 Demo 蓝队。要恢复旧阵容，在仓库根目录执行 `python3 scripts/bs/bs_opponent.py --legacy --redeploy`。确认五项计数均为 5/5 后再点**开始**。

如果已关闭仿真，要用工具栏重新打包 Demo，或使用 Studio 内置 AI，从上面的「开始比赛」流程重新运行。每次工具栏重新部署默认客队后，如要对阵 B-Human，需再运行一次换队任务。

## 构建与迭代

`./studio/build.sh` 会按 Git 中的 `.booster-studio/project.template.json` 创建或更新本机的 `.booster-studio/project.json`，固定 5v5 Pro 场景并保留已选设备。该本机文件不纳入 Git。若只清理了本机工程配置，可执行 `python3 scripts/bs/prepare_project.py` 恢复场景，再选择 K1 虚拟机器人。

场景设置只写入工程配置。官方打包器会拒绝含有 `[booster_studio]` 的 `agent.toml`。

仓库根目录的 `./build.sh` 用于实机部署，仿真只需运行 `./studio/build.sh`。构建脚本在仿真源码副本中应用 [brain.patch](brain.patch)，保留实机代码不变。若补丁与新版源码不匹配，构建会停止，需核对对应代码并更新补丁。

[打包脚本](../scripts/bs/bundle_agent.sh) 只挂载临时打包目录，固定使用 `agent-dev` 镜像自带的仿真开发密钥库，覆盖宿主机的同名签名变量。该密码为共享开发默认值，拥有同一镜像的人都能使用同一身份。请勿用它验证发布者身份或签署正式发布包。个人密钥与密码请勿提交至仓库。

默认镜像为 BS 的 `virtual-robot:0.9.14-alpha-humble` 和 `agent-dev:0.11.18-alpha-humble`。可用 `BS_VIRTUAL_ROBOT_IMAGE` 和 `AGENT_DEV_IMAGE` 指定完整镜像名。C++ 构建默认用 2 个并行任务、4 GiB 内存上限，可用 `BS_BUILD_JOBS` 和 `BS_BUILD_MEMORY` 调整。

| 改动 | 在仓库根目录执行 |
| --- | --- |
| 编译 Demo 并校验 B-Human Red 原包 | `./studio/build.sh` 或 **BS 5v5 - Build both Agents** |
| 检查已缓存的 Demo 资源 | `./studio/build.sh --home-only --skip-brain --check` |
| 升级旧版 Demo 包，或更新 Demo 策略、运控、模型、配置或行为树 | `./studio/build.sh --home-only` |
| 只更新 Demo Python 适配 | 在 BS 工具栏重新运行，或执行 `./studio/build.sh --home-only --skip-brain` |
| 重建 Demo 和旧蓝队 | `./studio/build.sh --legacy` |
| 只更新旧蓝队封装 | `python3 scripts/bs/build_opponent.py` |

C++ 增量缓存按构建镜像 ID 隔离，位于 `build/bs/brain-humble/<镜像 ID>/`。构建 Demo 时会运行运控协议和控制器测试，检查动态库链接并执行 `bs_motion --self-test`，再把程序、配置、行为树和模型复制到 `res/brain/`。工具栏直接打包这些资源，**不会自动重编 C++**。`--skip-brain` 同时复用策略和运控，只适用于已有完整新版资源时的 Python 修改。仿真构建排除实机的 `config_local.yaml` 和 `vision_local.yaml`。包和缓存均不纳入 Git。

`0.9.10-alpha-humble` 和 `0.9.14-alpha-humble` 虚拟机器人镜像的 BehaviorTree.CPP 版本不同。Demo 包携带编译时使用的 BehaviorTree.CPP、Boost.Python 和 ONNX Runtime 动态库。Demo 子进程优先加载包内动态库与 Booster SDK 自带的 NumPy 1.26.4，以兼容 `cv_bridge`。无需修改虚拟机器人系统的 Python 环境。

BS 工具栏会选取 `build/` 顶层最新的 Agent 包。该目录顶层只放 Demo 包 `com.booster.k1demo.five-1.7.0.agent`。B-Human Red 原包留在 `studio/opponent/packages/`，旧蓝队构建产物保存在 `build/bs/local.bhuman.k1blue5v5-1.0.0.agent`。

## 确认 Demo 运控接管

运行 **BS 5v5 - Show team status**，或在宿主机仓库根目录执行 `python3 scripts/bs/bs_opponent.py --status`。这一步只查询状态，可以在比赛中使用。

| 看到的结果 | 含义和处理 |
| --- | --- |
| `K1 Brain 5/5` 和 `bhuman_motion 5/5` | Demo 五个策略进程和五个运控进程均已启动。 |
| `Custom 5/5` | Demo 五台均已接管关节控制。每台都上报 `custom=True`、`mode=3` 和 `waiting_clock=False`。 |
| `B-Human 5/5` | 默认红队五名球员的就绪记录与进程、队号、球衣号和机器人编号一致。旧阵容只检查蓝队五个球员进程。 |
| `Blue ready 5/5`（旧阵容或内置 AI 为 `Red ready 5/5`） | Demo 五台都已接管且 `ready=True`。即使 `Custom 5/5`，也要等这一项满员再开赛。 |
| `mode=3`、`ready=True`、`policy=walk` | 本仓库运控已就绪，正在站立或步行。`walk` 是模型名称，K1 的原厂 Walk 模式由 `mode=2` 表示。 |
| `mode=2` 或 `Custom inactive` | 此时不能确认本仓库在控制关节。若仿真时钟正常推进且状态持续不变，先检查 Demo 日志，暂缓开赛。 |
| `ready=False` | 刚启动、比赛中倒地或起身时可能暂时未就绪。若持续如此，检查视口是否暂停、场地位姿是否更新，再按 `robotN`、`policy` 和可能出现的 `error` 查对应球员的 Agent 日志。 |
| `Waiting for simulation clock` 或 `No valid motion status` | 恢复视口仿真，等几秒再查。若仍未接管，检查 Demo 日志中对应的机器人编号、运控进程和模式反馈。 |
| 旧版 Agent、缺少 `bs_motion` 或模型 | 结束当前比赛，停止双方 Agent。执行 `./studio/build.sh --home-only`，再从工具栏运行并执行换队任务。 |

## 排查启动问题

- 换队任务最多等待 BS 部署 180 秒。若红队原包缺失或校验未通过，执行 `python3 scripts/bs/bs_opponent.py --check-red` 检查路径和版本。旧阵容会先查找 `build/bs/` 中的蓝队成品，缺失时使用 `studio/opponent/packages/` 中的同名备份，两处都没有时尝试从本机蓝队原包重建。
- 换队或复赛部署完成后，任务最多用 45 秒检查就绪状态。双方各五个球员进程和 Demo 五个运控进程连续稳定运行至少 4 秒，且 Demo 五台均已接管并就绪，任务才会提示开赛。若提示 `Timed out waiting for players`，按上表检查缺员或未就绪的球员。
- 若进程稳定、Demo 五台都在等待仿真时钟且各自的 `sim_us` 连续 4 秒不变，任务会提示恢复仿真。此时尚未确认接管，请恢复视口仿真后运行 **BS 5v5 - Show team status** 复查。
- 若出现 `_ARRAY_API not found`、`undefined symbol`、`K1 5v5 team exited unexpectedly` 或人数不足，请先查看 **输出 → Agent Dev**、双方 Agent 日志和容器内的 `/tmp/booster_agent_deploy/football_team_runner/logs/`。使用旧包时按[构建与迭代](#构建与迭代)重建对应队伍，再按[开始比赛](#开始比赛)重新部署。只重新点击工具栏「运行」会复用旧的 `res/brain/`。
- 若要对阵 B-Human，但客队仍是 `com.booster.default3v3ai`，说明 BS 默认 AI 仍在运行。主队已满员且裁判处于 `initial` 时，执行 **BS 5v5 - Run Demo vs B-Human**，并检查五项计数。
- 如果提示缺少 `res/brain`，先执行 `./studio/build.sh --home-only`。没有 B-Human 原包时可直接使用 Studio 内置 AI。若提示缺少模拟器仓库，检查[首次构建](#首次构建)中的路径。自定义环境变量应让启动 BS 的进程继承，也可以在设置好变量的宿主机终端直接执行构建脚本。
- 任务根据本工程选中的虚拟机器人查找 Docker 容器。若匹配到多个实例，可在宿主机用 `docker ps` 确认目标，再运行 `python3 scripts/bs/bs_opponent.py --container <容器名> --status`。将 `--status` 换为 `--wait-home` 可在工具栏部署后切换阵容。不要在比赛进行中换队。

## 排查开球、主罚和换人

对照 Demo 的 `agent_*.log`、裁判的 `game-control/events.jsonl` 和仿真器的 `BallTouchTracker` 日志。裁判的 `simTime` 按仿真秒计。运控按仿真时间推进推理，策略心跳和命令有效期还要看实际经过的时间。

- **开球传球**　按同一个 `team_opening_pass` 的 `token` 查找 `plan → commit → armed → released`。前两步只表示策略已选好人和目标。检查对应球员的 `/k1_demo/robotN/bhuman_motion/status` 中的 `ready`、`visual_active`、`policy`、`pass_token` 和 `kick_started_sim_us`，区分运控收到请求、开始出脚和球实际离脚。`armed` 本身不能证明触球。用裁判的 `ball_touch` 核实首触，再看 `STABLE TOUCH` 确认下一位触球者，同队连续触球可能只出现在后者。
- **我方定位球**　看 `team_setplay taker_confirm` 的球衣号和 `taker_approach_allowed` 的授权，再看 `staged → execute → departed`。多台机器人可以各自确认同一人。`taker_wait` 中的候选变化不代表换了主罚人，检查 `taker_release` 和后续授权可确认是否发生交接。BS 在此阶段暂停普通选人，只由已获授权的主罚人报告领踢。
- **运动战**　`team_active` 记录每台机器人本地的选人结果。按同一个 `robotN` 对照 `sim_time`、`local_seen_age`、`bids` 和 `walking kick role changed`。BS 优先按当前帧球位估算到球时间。队友报告仍新鲜、原领踢者正近距离走踢慢球且竞争者仅略占优势时，交接确认期从 0.12 延至 0.35 个仿真秒。倒地、二次触球限制和明确的抢截机会保留原有处理。
- **模拟视觉**　每名球员独立订阅 `/robotN/soccer/sim/vision/detections`（`Detection2DArray`）。从 Ball 的 `result.pose.pose.position` 读取机器人相对坐标（米），不回退到全场球位真值。最新帧见球且观测不足 100 毫秒时标为可见，空帧和重复帧不刷新最后见球时间。墙钟或仿真时间达到 500 毫秒后估计失效。可见球员和场地点标记转发至各自的 `booster_vision/detection`。门将按本队场上队员颜色识别。
- **自身定位**　与 B-Human Red 一样订阅 `/team{1或2}/robotN/soccer/sim/ground_truth/robot_pose`（`Pose2D`）和 `/clock`。位置用米，朝向用弧度。定位、时钟和视觉均为 `BEST_EFFORT`，队列深度 1。定位消息无采样时间戳，`pose_us` 记录接收时最近的仿真时钟。定位超过 500 毫秒未更新时停止授权，时钟回退时清空全队缓存。该检查不能测出 GameControl 发布前的积压。视觉的 `vision/robot_pose_stamped` 仅用于匹配同一曝光时刻的球观测，估算球速和短时丢球位置。

## 排查停步处罚和踢球偏差

- **Demo 停步**　按本场 `match_started` 到 `match_finished` 的时间范围筛选裁判日志。只统计 `type=penalty` 且 `outcome.reason=stopped_motion` 的记录，避免把同一次处罚的 `penalty_started` 重复计入。查看 `evidence.measurements` 中的位移和停表时长。Studio 桥接层在撤销移动许可时立即通知运控，取消追球和踢球，并在保持平衡控制的同时加快收步。裁判规则保持原样。
- **Demo 射门**　用 `robotN` 和 `request_ns` 关联策略 `team_kick` 和运控 `[K1 kick]`，两处日志均有采样。前者的 `direction_field` 是场地目标角，后者的 `direction_rad` 是送入模型的机器人相对角。比较时要先统一坐标系。`sim_us` 是仿真微秒，`seen_ms` 是球观测年龄。运动战的普通射门和对抗射门在距球 1.2 米内使用与球检测同一仿真时刻的视觉位姿。运控将客队 IMU 朝向旋转 π 后再计算转角。若观测仍有效、帧龄不超过 120 毫秒且转角不超过 0.8 弧度，运控更新相对球位和目标角，记录 `shot_projected=1`。缺少可靠速度时只修正旋转。该标记不代表实际触球。只有非 `just_hit` 的强射才叠加经验偏角。开球、传球和定位球均跳过射门修正。
- **B-Human Red**　查看红队的 `/robotN/bhuman/decision` 和裁判触球记录。原包使用物理真值定位和 Studio 检测，未叠加本仓库旧蓝队的横向补偿。
- **旧版 B-Human Blue 踢球**　按 `robotN` 和 `simMs` 查客队的 `blue_kick`。当 `frameMatched=true` 且 `rawBallMm` 有值时，送入原生模块的横向球位为 `rawBallMm[1] + correctionYMm`，单位为毫米，向左为正。用 `receiveAgeMs` 和 `appliedAgeMs` 核对延迟与补偿区间。用裁判触球和球的运动核实出脚效果。详见[旧蓝队球模型和日志](opponent/README.md#ball-model-and-kick-diagnostics)。

## 近距离争球方向保持

Studio 在 `agent/protocol.py` 中开启 `strategy.stabilize_duel_direction`，Brain 默认关闭。球距不超过 0.75 m，且最近可见对手距球大于 0.30 m 时，非紧急对抗中仍安全的射门、解围或抢球方向可保持 250 ms。新增逻辑允许 15° 以内修正，变化达到 45° 时还要求新方向稳定 100 ms。两段时间可重叠，期间继续执行原方案。距离按场地平面上的对手中心到球心计算。

快速逼抢时，同一名已识别对手的至少三次连续观测用于估算速度。对手距球不超过 1 m、观测帧龄不超过 150 ms、朝当前球位的速度达到 0.8 m/s 时，预测最多 200 ms 后的封堵位置，预测止于 0.30 m 紧急边界。若只有新方向预计受阻，可延长原方向保持至发出后 400 ms。若只有原方向预计受阻，立即解除额外保持。预测不覆盖实际封堵检查。可搜索 `team_duel rush` 查看判断。

对手距球不超过 0.30 m、没有可见对手、球位失效、原路线不安全或需要防守保护时，跳过新增保持，交给原策略处理。已有触球保护仍然生效。可将上述开关设为 `False` 后重新打包，进行对照测试。

## 仿真验证范围

Demo 在 `/k1_demo/robotN` 命名空间中分别运行本仓库的 C++ `brain_node` 和 `bs_motion`。Python 桥接层转换 BS 裁判 v20 消息，将本队定位真值和每台机器人的模拟视觉球模型交给运控和 Brain。Brain 保留行为树、比赛决策、分工和队内通信，仿真参数固定为 `motion.backend=bhuman`。

每个 `bs_motion` 通过 ROS 2 读取对应 K1 的关节和 IMU 反馈，在 Custom 模式下用本仓库 `src/bhuman_motion` 的 MotionCore、ONNX 模型和起身逻辑生成关节指令，并向 Brain 返回运控状态与里程计。仿真使用独立的 ROS 2 适配程序，不需要部署实机运控服务或执行 `change_custom.sh`。实机 QNN 相机感知、硬件通信与实机接管流程不在本场景验证范围内。

BS 的 `/robotN/low_state` 没有时间戳。每台运控使用同一机器人的 `/robotN/head_pose_stamped` 消息头获取 50 Hz 仿真时间，并等待新的关节反馈再计算指令。若单台一直提示 `Waiting for simulation clock`，检查对应的头部位姿时间戳是否递增。时钟或反馈过期时，运控暂停发送关节指令并撤销就绪状态。只有仿真时钟继续推进且反馈持续失效 2 个仿真秒时才切换到阻尼模式。场地时钟回退后会重新确认控制模式。Brain 心跳过期也会撤销就绪状态。

BS 适配层将两侧踝关节横滚轴的比例增益设为 65，与 SimulatedK1 的设置一致。实机配置保持原值。

同一场地复赛时，BS 可能从 `FINISHED` 直接跳到 `READY`。若新局为常规赛上半场、双方均未得分、未暂停、没有定位球且开球队明确，桥接层会先给 Brain 补发一次 `INITIAL`，至少间隔一个桥接周期后再发 `READY`，让首传策略重新生效。

Demo 按裁判队号处理处罚。5v5 Pro 场景已为客队镜像定位坐标，仅视觉曝光位姿需从世界系转换。默认 B-Human Red 上报 `poseSource=physics_ground_truth` 和 `visionSource=studio_detections`。双方的定位与球观测同源，各自的滤波、场线处理和动作保护仍有差异。旧版 B-Human Blue 使用模拟检测、场线和机器人传感器数据自行定位。修改相邻的 `BHumanCodeRelease` 源码不会自动更新预编译包。

## 离线测试

宿主机需 Python 3.10 或更高版本、PyYAML（Ubuntu 软件包 `python3-yaml`）、Git 和支持 C++17 的 `c++` 编译器。测试使用临时文件与模拟的启动器响应，无需 ROS、Docker 服务、仿真器或 B-Human 原包。

```bash
python3 -B -m unittest discover -s tests/studio
```

This product includes software developed by B-Human (http://www.b-human.de).
