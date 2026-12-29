# K1 configuration

Edit the source files below and rebuild before starting the robot. The launchers
read the installed package configurations. Run `./scripts/start.sh --check`
and verify the `Player` line. If an existing `config_local.yaml` is installed
alongside Brain's `config.yaml`, its settings take precedence.

| Component | Source file | Settings |
| --- | --- | --- |
| Brain | [config.yaml](../src/brain/config/config.yaml) | Under `brain_node.ros__parameters`, set `game.team_id`, `game.player_id`, `game.player_role` and `game_control_ip` on each K1. |
| Vision | [vision.yaml](../src/vision/config/vision.yaml) | Check camera transport, calibration and model paths. |
| Motion | [k1.yaml](../src/bhuman_motion/config/k1.yaml) | Rebuild and redeploy after editing. |
| Ball physics | [ball_physics.yaml](../src/robocup_common/config/ball_physics.yaml) | Use the same value across the team. Rebuild all consumers and redeploy motion. |

For a one-off launch, pass the same overrides to preflight and startup.
See [first deployment](../README.md#first-k1-deployment) for the control sequence.

[fastdds.xml](examples/fastdds.xml) is an optional UDP profile. Review its interface
allowlist before setting `FASTRTPS_DEFAULT_PROFILES_FILE` to its absolute path.
By default, [runtime setup](../scripts/internal/runtime_env.sh) uses the
factory UDP profile if present. Match the motion service's `ROS_DOMAIN_ID`.
