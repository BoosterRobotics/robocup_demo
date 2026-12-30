# Soccer C++ · Booster K1

[中文](README.zh-CN.md) · [K1 scripts (中文)](docs/README.md) · [Booster Studio 5v5](#booster-studio-5v5) · [Offline tests](#offline-tests)

## Get the code and models

Install Git, Git LFS, Make, Python 3.10+ and PyYAML (`python3-yaml` on Ubuntu). Clone the repository and run all commands from its root. These commands download and verify the full set of models and dependencies.

```bash
git lfs install --local
git lfs pull --include="*" --exclude=""
make assets
```

Look for `0 pointers` and `Repository checks passed`. For a smaller download, [fetch only the files for your platform](deps/README.md#fetch-only-the-files-you-will-use). [Offline tests](#offline-tests) need no LFS downloads.

## Booster Studio 5v5

1. Start Docker. In Booster Studio, choose **File → Open Folder…** and open the Demo project root.
2. Select a **local K1 virtual robot** and confirm the scene is **Soccer Tournament (5v5 Pro)**. To create your first robot, choose **Add Robot → Create a Virtual Robot**, set the type to **Local** and select **Booster K1** as the model.
3. Click **▶ Run** on the toolbar. In the bottom panel, select **OUTPUT → Agent Dev** and wait for `[start-agent] success`. The default opponent is Booster AI.

### Play Booster AI (Demo in red)

Choose **Terminal → Run Task…** and select `BS 5v5 - Show team status`. Once `K1 Brain`, `bhuman_motion`, `Custom` and `Red ready` each show `5/5` and all five blue players are on the pitch, click **Start** on the scoreboard.

Competition test result in stdio
| Match | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Score (Demo first) | 8:0 | 9:0 | 7:0 | 9:0 | 7:0 | 9:0 | 9:0 | 8:0 | 9:0 | 7:0 |

![Three goals against Booster AI. Demo in red scores from midfield, cuts in from the wing, then wins the ball back in the box for the sixth goal.](docs/highlights/vs-booster-ai.gif)

### Optional match against B-Human (Demo in blue)

1. Before kickoff, choose **Terminal → Run Task…** and select `BS 5v5 - Run Demo vs B-Human`.
2. Wait for all five counts in the task terminal to show `5/5`, ending with `Blue ready 5/5`. Then click **Start** on the scoreboard.

Competition test result in stdio
| Match | 1 | 2 | 3 | 4 | 5 |
| --- | :---: | :---: | :---: | :---: | :---: |
| Score (Demo first) | 2:0 | 1:1 | 3:1 | 2:1 | 1:2 |

![All three Demo goals against B-Human. The blue team finishes with a long pass from robot8 on the wing to robot7 for the 3–1 goal.](docs/highlights/vs-bhuman.gif)

## First K1 deployment

The target is a Booster K1 with a Jetson Orin running ARM64 Ubuntu 22.04, JetPack 6.2, CUDA 12.6, TensorRT 10.3 and ROS 2 Humble. Keep the factory camera and motor services installed and obtain the matching Booster Robotics SDK.

On the **K1 Orin**, use a writable checkout and run as the robot user. Adjust the SDK path below. The installer downloads required models and dependencies. For a disconnected robot, prepare the [packages and LFS files](deps/README.md) first and add `--offline`.

```bash
./scripts/install.sh --sdk-root ../booster_robotics_sdk
./scripts/install.sh --check --sdk-root ../booster_robotics_sdk
```

### 1. Synchronize clocks and check video

Synchronize the Orin and X5 camera board clocks with chrony. Verify SSH access from the Orin to the X5. Stop any match, preview or calibration session before changing the camera service. Run the second command only if you need to switch to the default TCP transport.

```bash
./scripts/camera_transport.sh status
./scripts/camera_transport.sh tcp
```

### 2. Configure a player and build

On the K1, edit [`src/brain/config/config.yaml`](src/brain/config/config.yaml). Set the registered team number (`team_id`), a unique shirt number (`player_id`, 1–5) and the role (`striker` or `goal_keeper`). Set `game_control_ip` to the GameController IPv4 address.

**By default, `./build.sh` deploys the independent motion service, starts it and enables it at boot.** To compile only, use `./build.sh --no-deploy-motion`. Before deploying, stop strategy, support the robot, return to factory damping mode and confirm that joint control has been released.

```bash
./build.sh
./scripts/deploy_motion.sh check
```

Before the first match, [verify video and hand-eye calibration](src/vision/README.md#camera-calibration). Restore the match transport after calibration.

### 3. Check, start and stop

Run `./scripts/start.sh --check` and verify the team, player, role, GameController address and camera transport. Preflight does not start nodes or request control. It cannot verify live frames or motion.

Support the robot, clear the area and have an operator ready to use the emergency stop. Stand still in factory **Walk**, release both sticks and run `./scripts/start.sh`. Wait for **Custom ready** and confirm that vision is working before proceeding.

| Action | Gamepad | Terminal |
| --- | --- | --- |
| Localize | LT+A | `./scripts/remote_button.sh localize` |
| Grant strategy control after checking the pose in `brain.log` | LT+B | `./scripts/remote_button.sh strategy` |
| Return to manual | LT+X | `./scripts/remote_button.sh manual` |

Return to manual, wait for the robot to stand still and run `./scripts/stop.sh`. **Motion remains active for manual walking. Use the robot’s emergency stop in an emergency.**

## Offline tests

On Ubuntu 22.04, install the packages below. The tests run without ROS, a GPU, models or a robot.

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git patch libeigen3-dev libgtest-dev \
  libopencv-dev libyaml-cpp-dev python3-yaml
make check
make demo
make test
```

`make check` validates the checkout and tests the Studio tools. `make demo` replays play-ball decisions against a baseline. `make test` runs the full CPU suite. See [Contributing](CONTRIBUTING.md) for more profiles.

[Apache 2.0](LICENSE) · [Component licenses and competition terms](THIRD_PARTY_NOTICES.md) · [Release checklist](CONTRIBUTING.md#release-checklist) · [Changelog](CHANGELOG.md)

This product includes software developed by B-Human (http://www.b-human.de).
