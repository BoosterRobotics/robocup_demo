# Python 比赛策略

本目录包含原 C++ 五人比赛策略的 Python 实现，运行时只依赖 Python 标准库。
[输入适配](../../../../match/inputs.py)将观测转换成 `adapter.Frame`，每台机器的 [MatchStrategy](../../../../five_player_strategy.py) 持有独立的
`adapter.Session`，通过 `Session.step(frame, peers, obstacles)` 获取决策。
可从包入口直接导入 `Session`、`Frame`、`Decision`、`Peer`、`Obstacle`、`MatchPolicy`、`load_policy`、`Pitch` 和 `Pose2D`。参见[独立示例](../../../../../scripts/examples/decision.py)。UDP 实际发送成功后调用 `Session.confirmSend()` 提交已发送快照。

- [policy.py](policy.py)：平台参数和报告有效性；时钟、球权声明、传球、阵型分别检查。
- [ownership.py](ownership.py)：同球声明、近脚优先级和短期交叉轨迹；不替代定位球、门将和拦截权。
- [执行前观察](../../../../match/attention.py)与[行走仲裁](../../../../match/movement.py)：从本帧决策生成头部、手臂、步行与拦截请求。
- [pass_protocol.py](pass_protocol.py)：共享传球编号、确认校验和生命周期；具体出球证据由各技能提供。
- [search_cache.py](search_cache.py)：只复用同一会话、几何键完全相等的短期搜索结果，不复用动作或安全许可。
- [adapter.py](adapter.py)：保留对外入口，按裁判状态、开球记忆、观测、战术、动作和报文顺序推进一帧。普通比赛先读队友包、[复核远处人形旁的疑似球](ball_conflict.py)，再检查本机出界记忆。被否决的曝光不能清除出界状态、续期搜索记忆或作为本机球转发。
- [match_frame.py](match_frame.py)：单帧输入 `Frame`、`Peer`、`Obstacle` 和输出 `Decision`。
- [match_radio.py](match_radio.py)：处理队友新包与重复报文，准备本机发送快照。
- [world_model.py](world_model.py)：维护每台球员的当前估计和最近 3 秒的世界模型历史，供站位、传球与防守评估使用。
- [actions.py](actions.py)：选择动作、行走速度和踢球方向；[kick_session.py](kick_session.py) 管理视觉踢球会话。
- [state.py](state.py) 定义传感器、配置和跨帧状态；[strategy.py](strategy.py) 显式组合行为并保留原有类型导入路径。各行为模块只读取状态定义，不再依赖导入时修改类。
- [shared_ball.py](shared_ball.py) 选择可用报告；[team_world.py](utils/team_world.py) 计算团队球一致性与不确定度；[active_player.py](active_player.py) 计算拦截和主攻。
- [team_play.py](team_play.py) 按比赛阶段和触球限制分派任务；[opening.py](opening.py) 管开局握手；[positioning.py](positioning.py) 管阵型、镜像投票和传球走廊；[play_ball.py](play_ball.py) 管持球决策、出球证据和近身争抢。
- [delivery_guard.py](delivery_guard.py) 在送出踢球动作前复核传球路线，失效时撤回本次邀请。
- [receive_pass.py](receive_pass.py) 处理接球；[set_play.py](set_play.py) 管理定位球生命周期，按[阶段](#定位球流程)推进。
- `kickoff.py`、`opponent_release.py`、`shootout.py`：开球、对方定位球放行和点球大战。
- `radio_budget.py`、`utils/team_radio*.py`：通信预算、时钟和数据包编解码。
- `utils/play_ball/`：传球、带球、射门、解围和对抗评估。原 `pass.h` 对应
  `passing.py`，以避开 Python 的 `pass` 关键字。对抗候选共享的几何量见 [duel_rating.py](utils/play_ball/duel_rating.py)。
- `_runtime.py`：整数编码、值复制、几何搜索和确定性随机采样的公共辅助函数。

## 定位球流程

`updateSetPlay` 先根据裁判状态开始、暂停或结束一次定位球。结束时处理二次触球保护和仍在飞行的传球。跨帧记忆由会话持有，以下模块的输入对象只用于当前帧。

| 阶段 | 职责 |
| --- | --- |
| [model.py](restarts/model.py) · [placement.py](restarts/placement.py) | 整理本机球和团队球证据，确认放球点；未确认时搜索或先落防守位。 |
| [lineup.py](restarts/lineup.py) | 收集可用球员，分配人墙和阵型位置，按提议、投票和承诺选主罚人。 |
| [scene.py](restarts/scene.py) | 确定视线和移动球跟踪目标，区分接球队友、传球路线上的障碍和可参与争抢的对手。 |
| [support.py](restarts/support.py) | 处理接应、守门、人墙、角球盯防和让出传球路线。 |
| [departure.py](restarts/departure.py) · [taker.py](restarts/taker.py) | 检查球是否已经离开放球点。主罚人评估传射、接近球、等待配合并在出脚前复核路线。 |

几何、合法距离和阵型模板在 [utils/set_play.py](utils/set_play.py)。对方开球后的放行证据在 [opponent_release.py](opponent_release.py)。

## 验证与兼容性

在仓库根目录运行 `make demo` 查看决策示例。

默认 57 字节 RDT4，兼容接收 51 字节 RDT3 和 75 字节 RDT5。运动控制模块继续独立运行。
`brain/CMakeLists.txt` 生成 `Kick.msg` 并构建参考球估计器、场地 UKF；策略不再构建或加载
`libsoccer_five_strategy.so`。修改后需要重新打包 Agent，已有 `.agent` 不会自动更新。

许可见本目录的 `LICENSE` 和 `LICENSE.bhuman`。

BHuman 五人队使用参考感知与执行入口，配合传接球只在支持球速协议的 BHuman 后端启用。
参考模型统一存放于 `src/framework/perception/vision/models`，使用 `make assets` 校验。
