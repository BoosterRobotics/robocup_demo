# 配置 · Configuration

[首次部署](../docs/README.zh-CN.md#k1-首次部署) · [K1 setup](../README.md#first-k1-deployment)

| 文件 | 用途 |
| --- | --- |
| [defaults.json](defaults.json) | 通用参数 / Shared defaults |
| [scenarios/5v5.json](scenarios/5v5.json) | 五人制战术 / Match rules and timing |
| [platforms/](platforms/) | 平台参数 / Platform overrides |
| [local/player.json](local/player.json) | 真机队号、球衣号、场地和裁判机 IP / K1 team, player, pitch and referee IP |
| [local/camera.json](local/camera.json) | 本机俯仰和偏航补偿（度） / [Camera calibration](../docs/README.md) |
| `local/k1.json` | 可选的真机战术覆盖 / Optional K1 policy overrides |

真机源码模式启动时优先读取 `player.json` 和 `camera.json`，重启比赛生效，无需编译。旧配置若缺少 `game_controller_ip`，先读取 `SOCCER_GAME_CONTROLLER_IP`，未设置时使用 `192.168.30.131`。Git 跟踪这两个文件，忽略其余本机配置。

| `field_type` | 长 × 宽（米） | 边界线宽 | 点球点 x（米） | 中圈半径（米） |
| --- | ---: | ---: | ---: | ---: |
| `SField` | 9 × 6 | 5 cm | ±3 | 0.75 |
| `MField`（默认） | 14 × 9 | 5 cm | ±4.9 | 1.5 |
| `LField` | 22 × 14 | 10 cm | ±8.5 | 2 |

真机源码模式下，比赛、视觉预览和相机标定都读取 `player.json` 的 `field_type`。启动时从 [FIELD_PRESETS](../src/framework/perception/localization/localization/field_dimensions.py) 读取中圈半径，通过 ROS 2 参数 `circle_radius_m` 传给视觉节点。视觉 YAML 的 `field_lines` 只保留检测线宽 `width_m: 0.05`。只有 Studio 仿真会根据 `/soccer/field_info` 更新场地尺寸。

比赛中可用 `ros2 param get /reference_vision circle_radius_m` 查看视觉使用的半径，用 `ros2 topic echo /soccer/localization/field_dimensions --qos-durability transient_local --once` 查看定位尺寸（第 5 项为中圈半径）。

同名战术参数按默认值 → 场景 → 平台 → 本机顺序覆盖。每台 K1 单独备份 `config/local/`，不要跨机复制。Studio 团队包只包含公共默认值、5v5 场景和 Studio 平台配置，修改后需重新打包。

K1 默认启用 `first_touch_priority`，在常规比赛最后一步优先完成可执行的踢球。做对照测试时，可在 `config/local/k1.json` 中加入 `"first_touch_priority": false` 并重启策略。该开关不关闭实体避障，不改变定位球规则。

Rerun 中的 `contact_state` 表示终步状态：`pending` 等待运动确认，`adopted` 已确认，`path_wait` 等待绕行或路径恢复，`free` 允许重新选球。`contact_control` 表示策略本帧沿用了终步指令，`contact_exit` 记录释放原因。实际踢球网络是否执行以运动端 `kick_decision=active` 为准。

Later layers override earlier ones. Keep `config/local/` on its own K1. Rebuild the Studio Agent after changing public match settings.
