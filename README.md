# Soccer Python · Booster K1

[简体中文](docs/README.zh-CN.md) · [K1 setup scripts (中文)](docs/README.md) · [Offline examples](#offline-examples)

Run the same five-player Python soccer strategy on Booster K1 robots and in Booster Studio. Each player uses its own observations and team messages to decide when to move, pass or shoot.

## Get the code and models

Install Git, Git LFS, Python 3.10 and Make on your workstation. After cloning the repository, run these commands from the project root to download and verify the models and dependencies.

```bash
git lfs install --local
git lfs pull
make assets
```

Look for `Source checks passed. Asset hashes verified.` Run the remaining commands from the project root. For simulation, skip to [Booster Studio](#booster-studio-5v5).

## Booster Studio 5v5

### 1. First-time setup

On a Linux x86_64 workstation, install Docker and a version of Booster Studio that includes the K1 Pro 5v5 scene.

In the project root, create `.booster-studio/project.json` if it doesn't exist. Set the following fields and keep any other settings.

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

Open the `soccer-python` project root in Studio, select your local virtual K1 and click **Build and Run**. Once the field loads, run this command from the project root on your workstation to find the container name.

```bash
docker ps --filter label=simulator.protocol --format '{{.Names}}'
```

Replace `48elh-k1` throughout this section with your container name. Run the following command once to set up motion control. Repeat it if you recreate the container or change the motion code, models or configuration.

```bash
./scripts/setup_sim_container.sh --container 48elh-k1 --backend cpu --motion-backend bhuman
```

The `--motion-backend bhuman` option selects the motion controller for soccer-python. It leaves the opponent unchanged.

### 2. Default opponent — Booster AI

Check that **soccer-python is red** and **Booster AI is blue**. Once both teams are ready, click **Start** in the referee panel.

The table shows the scores from five test matches against Booster AI.

| Match | soccer-python (red) | Booster AI (blue) |
| --- | ---: | ---: |
| 1 | 6 | 0 |
| 2 | 8 | 0 |
| 3 | 6 | 0 |
| 4 | 8 | 0 |
| 5 | 6 | 0 |

![Red team goal highlights against Booster AI](docs/assets/red-goals.gif)

### 3. Switch to B-Human

This example requires **a B-Human opponent package adapted for Booster Studio**.

1. End the current match. Keep the field open and the simulation container running. Reuse the soccer-python package that Studio built for the default matchup.
2. Save the B-Human package as `build/de.bhuman.studio.red-2.0.0.agent`. If you keep it elsewhere, append `--red-agent-source /path/to/opponent.agent` to the deployment command in step 3.
3. From the project root on your workstation, verify the soccer-python package, then deploy both teams with `--match`.

   ```bash
   ./scripts/verify_agent_artifact.sh --write-checksum --allow-sim-x86-only build/com.boosterobotics.pysoccer-0.1.0.agent
   python3 scripts/deploy_sim_agent.py --container 48elh-k1 --match
   ```

4. Check that **B-Human is red** and **soccer-python is blue**. Once both teams are ready, click **Start** in the referee panel. Clicking **Build and Run** again may restore the default teams.

The table shows the scores from two test matches against B-Human.

| Match | soccer-python (blue) | B-Human (red) |
| --- | ---: | ---: |
| 1 | 3 | 2 |
| 2 | 2 | 4 |
| 3 | 1 | 2 |

![Blue team goal highlights against B-Human](docs/assets/blue-goals.gif)

If you change the Python strategy or its configuration, run `./scripts/internal/agent/build_agent.sh` to rebuild the soccer-python package. Then repeat steps 3 and 4.

## First K1 deployment

These steps cover the Education and Pro editions of Booster K1 with Jetson Orin, Ubuntu 22.04, JetPack 6 and ROS 2 Humble.

Copy the verified project to any writable directory on the K1, such as `/home/booster/soccer-python`. Install and build from that directory. Preserve each robot's `config/local/` when updating. If you move the project, install and build again in the new location.

### 1. Set the clocks and camera stream

Stop matches, calibration and camera previews. On the **K1 Orin**, run this once and follow the prompts to set up SSH access to the X5 camera board.

```bash
./scripts/camera_transport.sh --setup-ssh
```

If the system clock resets to 1970 after every power cycle, check the real-time clock (RTC) coin cell and replace it if depleted. On a competition network without internet access, use a workstation with the correct time to sync the K1 over the local network.

We recommend a direct TCP connection to the X5. Choose **one** command based on the Orin clock.

| Orin clock | Run on | Command |
| --- | --- | --- |
| Incorrect | Workstation | `./scripts/fix_camera.sh 192.168.10.102 /home/booster/soccer-python` |
| Correct | K1 Orin | `./scripts/camera_transport.sh tcp` |

Replace the two arguments to `fix_camera.sh` with the **Orin IP address** and **project directory on the K1**. Both commands sync the X5 clock, switch to TCP and check the video feed.

Cameras configured for 60 Hz can deliver about 60 RGB frames per second over TCP. On the Orin, run `python3 scripts/check_camera.py tcp --measure-fps` to [measure the actual frame rate](docs/README.md#2-k1-上切换-tcp-和-topic).

### 2. Configure and build each player

On the **K1**, edit [config/local/player.json](config/local/player.json) with the registered team number (1–255), unique jersey number (1–5) and referee IPv4 address.

```json
{"team_id": 70, "player_id": 2, "field_type": "MField", "game_controller_ip": "192.168.30.131"}
```

Set `field_type` to `SField` (9 × 6 m), `MField` (14 × 9 m, default) or `LField` (22 × 14 m). K1 vision, localization and camera calibration use the same [preset](config/README.md). After upgrading, run `./scripts/build_real.sh --ros-only` once on the K1. To switch pitches later, change only `field_type` and restart the match or vision preview.

Stop other matches and Agents. Keep the robot standing steadily in factory mode with the sticks centered. Run the following commands as a regular user.

```bash
./scripts/install.sh
./scripts/build_real.sh
```

The build deploys the motion service if needed. [Calibrate the camera](docs/README.md#3-k1-上标定视觉补偿) before the first match.

### 3. Check, start and stop a match

On the **K1**, run the first command and verify the team, jersey and referee IP. Run the second only after the check passes and a spotter is present.

```bash
./scripts/start_real.sh --check
./scripts/start_real.sh
```

Localize during INITIAL and check the pose before preparing. Without a gamepad, run the corresponding command on the K1 at each stage.

| Action | Gamepad | Terminal |
| --- | --- | --- |
| Localize | LT+A | `./scripts/k1_shortcut.sh A` |
| Prepare | LT+B | `./scripts/k1_shortcut.sh B` |
| Play under referee control | LT+X | `./scripts/k1_shortcut.sh X` |
| Return to manual control | LT+Y | `./scripts/k1_shortcut.sh Y` |

To stop, return to manual control, wait until stable and run `./scripts/stop.sh`.

**Restart the match after editing `player.json` or [camera.json](config/local/camera.json). No rebuild is needed.** Restart a standalone preview to reload camera offsets. After changing ROS packages or C++ code, rerun `./scripts/build_real.sh`.

## Offline examples

Python 3.10 only. No robot or ROS required.

```bash
python3 -S -m scripts.examples.decision  # Shoot, then stop on the referee signal
python3 -S -m scripts.examples.kickoff   # Pass on confirmation or kick into space on timeout
```

[Apache 2.0](LICENSE) · [Third-party licenses and competition terms](docs/THIRD_PARTY.md)

This product includes software developed by B-Human (http://www.b-human.de).

This product includes software developed by Nao Devils (https://naodevils.de).
