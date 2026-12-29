# Soccer C++ · Booster K1

[中文](README.zh-CN.md) · [K1 scripts (中文)](docs/README.md) · [Booster Studio 5v5](#booster-studio-5v5) · [Offline tests](#offline-tests)

## Get the code and models

Install Git, Git LFS, Make, Python 3.10+ and PyYAML (`python3-yaml` on Ubuntu). Clone the repository and run all commands from its root. These commands download and verify the full set of models and dependencies.

```bash
git lfs install --local
git lfs pull --include="*" --exclude=""
make assets
```

Look for `0 pointers` and `Repository checks passed`. For a smaller download, [fetch only the files for your platform](deps/README.md#fetch-only-the-files-you-will-use). [Offline tests](#offline-tests) need no LFS downloads. For simulation, skip to [Booster Studio](#booster-studio-5v5).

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

On each K1, edit [`src/brain/config/config.yaml`](src/brain/config/config.yaml) before building. Under `game`, set the registered team number (`team_id`), a unique shirt number (`player_id`, 1–5) and the role (`player_role`, `striker` or `goal_keeper`). Set `game_control_ip` to the GameController IPv4 address.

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

## Booster Studio 5v5

The default match pairs **B-Human Red 2.0.0 at home** (`robot1`–`robot5`) with **K1 Demo in blue away** (`robot6`–`robot10`). Each team uses jerseys 1–5. Demo runs this repository's `bhuman_motion`.

Before your first match, provide the [original Red Agent package](studio/opponent/README.md) and [build the simulation programs](studio/README.md#first-build). After editing C++, [rebuild Demo](studio/README.md#rebuild-after-a-change) with `./studio/build.sh --home-only`.

1. Make sure Docker is running. Open the **project root** containing `agent.toml` and `.vscode/tasks.json` in Booster Studio. Select a **local K1 virtual robot** and confirm the scene is **Soccer Tournament (5v5 Pro)**.
2. Click **▶ Run** on the toolbar. Studio packages Demo and starts a temporary match with Demo in red and Booster AI in blue.
3. In the **OUTPUT** panel at the bottom, select **Agent Dev** and wait for `[start-agent] success`. Keep the referee in `initial`.
4. Choose **Terminal → Run Task…** and select `BS 5v5 - Run Demo vs B-Human`. The task switches both teams. Check for home ID `de.bhuman.studio.red` and away ID `com.booster.k1demo.five`.
5. Check the task terminal. If you see `Waiting for simulation clock`, resume playback in the simulation viewport. After a few seconds, choose **Terminal → Run Task…** and select `BS 5v5 - Show team status` to check again.
6. Once all five counts below show **5/5**, click **Start** on the scoreboard.

```text
K1 Brain 5/5  •  bhuman_motion 5/5  •  Custom 5/5  •  B-Human 5/5  •  Blue ready 5/5
```

**For the previous lineup**, replace step 4 with `python3 scripts/bs/bs_opponent.py --legacy --wait-home` from the repository root. Demo plays in red against B-Human Blue, so the last count should read `Red ready 5/5`.

**To play the built-in Booster AI**, follow steps 1–3, then choose **Terminal → Run Task…** and select `BS 5v5 - Show team status`. Ignore the B-Human count. Click **Start** when the four red counts show **5/5** and all five blue players are on the pitch.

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
