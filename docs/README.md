# K1 真机常用脚本

[返回首次部署](README.zh-CN.md#k1-首次部署) · [English quick start](../README.md#first-k1-deployment)

以下命令均在项目根目录执行。若比赛正在运行，先用 **LT+Y** 或 `./scripts/k1_shortcut.sh Y` 返回手动，站稳后执行 `./scripts/stop.sh`。操作前退出其他 Agent、标定和相机客户端。

## 1. 工作电脑给真机校时

首次使用先在 **K1 Orin** 上配置到 X5 相机板的 SSH 连接。按提示确认主机指纹、输入 X5 密码。看到 `X5 SSH access OK` 即可。

```bash
./scripts/camera_transport.sh --setup-ssh
./scripts/camera_transport.sh --check-ssh
```

如果 K1 每次断电后都回到 1970 年，检查 RTC 纽扣电池，必要时更换。现场没有互联网时，只要工作电脑时间正确、能通过 SSH 连接 Orin，就可以从**工作电脑**执行[校时脚本](../scripts/fix_camera.sh)。第一个参数是 Orin 的 IP，第二个是**真机上的项目根目录**。可在真机项目目录执行 `pwd` 查看路径。

```bash
./scripts/fix_camera.sh 192.168.10.102 /home/booster/soccer-python
```

脚本以 `booster` 登录 Orin。相对路径从该用户的主目录算起，例如 `soccer-python` 等同于 `/home/booster/soccer-python`。省略路径时沿用旧默认值 `~/Workspace/demo_call_bhuman_kick/soccer-python`。

脚本会按需校正 Orin 时间，再同步 X5，**并切换到 TCP**。看到 `X5 time sync OK` 和 `Camera input OK` 即通过，无需重复切换。使用 Topic 时，校时后按下一节切回。

## 2. K1 上切换 TCP 和 Topic

在 **Orin** 上按需选择一条[切换命令](../scripts/camera_transport.sh)。`status` 也会同步 X5 时间；只验证连接用 `--check-ssh`。

```bash
./scripts/camera_transport.sh status  # 查看当前配置和服务
./scripts/camera_transport.sh tcp     # 直连 X5 视频流
./scripts/camera_transport.sh topic   # 使用 ROS 2 图像话题和 CameraInfo
```

切换后脚本会更新配置并检查图像和相机内参。确认输出 `Camera transport: tcp` 或 `Camera transport: topic`。

**实测 TCP 输入帧率。** 保持比赛和预览关闭，在 Orin 上执行：

```bash
python3 scripts/check_camera.py tcp --measure-fps
```

脚本采样 2 秒。看 `timestamp_fps`（X5 图像时间戳）和 `tcp_rx_fps`（Orin 实际收帧率）。两者都接近 60，表示 RGB 输入约为 60 帧/秒。切换 TCP 不会自动提高相机的采集频率，输入帧率也不等于视觉推理帧率。

**预览画面。** 有图形界面或通过 `ssh -X` 连接时，运行 `./scripts/start_vision.sh` 确认画面方向和时间戳，再按 Ctrl+C 退出。

## 3. K1 上标定视觉补偿

完成真机构建和运控部署后，先在 [player.json](../config/local/player.json) 设置标定场地的 `field_type`。脚本使用本机预设。将双脚中点放在己方半场边线上，与己方罚球点对齐，身体正对该点。保持站稳、摇杆回中，现场有人保护。

| 场地 | 左侧边线（米），−90° | 右侧边线（米），+90° |
| --- | --- | --- |
| `SField` | (−3, +3) | (−3, −3) |
| `MField` | (−4.9, +4.5) | (−4.9, −4.5) |
| `LField` | (−8.5, +7) | (−8.5, −7) |

左侧运行 `./scripts/calibrate_compensation.sh --left`，右侧运行 `./scripts/calibrate_compensation.sh --right`。

[标定脚本](../scripts/calibrate_compensation.sh)会进入 Custom 手动站立模式，自动转头采集 6 个视角。检查残差和俯仰、偏航补偿角后，按 `y` 保存，`n` 跳过，`q` 退出。

按 `y` 会更新源码和安装目录的 `vision.yaml`，创建或更新 `config/local/camera.json`，并将相同的 `camera.json` 备份到本次采样目录 `~/Workspace/compensation_calibration/<时间戳>/`。重启视觉或比赛即可生效，无需重新编译。按 `n` 或 `q` 只保留采样图片和 `samples.jsonl`。

手动编辑 [config/local/camera.json](../config/local/camera.json) 或将备份复制到这里后，重启视觉预览或比赛即可，**无需执行 `--config-only`**。真机源码模式每次启动时，使用 JSON 中的 `pitch_compensation`（俯仰）和 `yaw_compensation`（偏航）覆盖安装目录的 `vision.yaml` 对应值，单位为度。两个值默认为 0，只有文件不存在时才沿用 YAML 的补偿角。时间戳目录的备份不会自动加载。
