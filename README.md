# Soccer Python · Booster K1

[简体中文](docs/README.zh-CN.md) · [K1 camera guide (中文)](docs/README.md) · [Offline examples](#offline-examples)

Run the same five-player Python soccer strategy on Booster K1 robots and in Booster Studio. Each player uses its own observations and team messages to decide when to move, pass or shoot.

## Get the code and models

Install Git, Git LFS, Python 3.10 and Make on your workstation. After cloning the repository, run these commands from the project root to download and verify the models and dependencies:

```bash
git lfs install --local
git lfs pull
make assets
```

Look for `Source checks passed. Asset hashes verified.` Run the remaining commands from the project root. For simulation, skip to [Booster Studio](#booster-studio-5v5).

## First K1 deployment

These steps cover the Education and Pro editions of Booster K1 with Jetson Orin, Ubuntu 22.04, JetPack 6 and ROS 2 Humble.

Copy the verified project to any writable directory on the K1, such as `/home/booster/soccer-python`. Install and build from that directory. Preserve each robot's `config/local/` when updating. If you move the project, install and build again in the new location.

### 1. Set the clocks and camera stream

Stop matches, calibration and camera previews. On the **K1 Orin**, run this once and follow the prompts to set up SSH access to the X5 camera board:

```bash
./scripts/camera_transport.sh --setup-ssh
```

If the system clock resets to 1970 after every power cycle, check the real-time clock (RTC) coin cell and replace it if depleted. On a competition network without internet access, use a workstation with the correct time to sync the K1 over the local network.

We recommend a direct TCP connection to the X5. Choose **one** command based on the Orin clock:

| Orin clock | Run on | Command |
| --- | --- | --- |
| Incorrect | Workstation | `./scripts/fix_camera.sh 192.168.10.102 /home/booster/soccer-python` |
| Correct | K1 Orin | `./scripts/camera_transport.sh tcp` |

Replace the two arguments to `fix_camera.sh` with the **Orin IP address** and **project directory on the K1**. Both commands sync the X5 clock, switch to TCP and check the video feed.

Cameras configured for 60 Hz can deliver about 60 RGB frames per second over TCP. On the Orin, run `python3 scripts/check_camera.py tcp --measure-fps` to measure the actual input rate.

### 2. Configure and build each player

On the **K1**, edit [config/local/player.json](config/local/player.json) with the registered team number (1–255), unique jersey number (1–5) and referee IPv4 address:

```json
{"team_id": 70, "player_id": 2, "field_type": "MField", "game_controller_ip": "192.168.30.131"}
```

Choose a pitch with `field_type`: `SField` (9 × 6 m), `MField` (14 × 9 m, default) or `LField` (22 × 14 m). K1 vision, localization and camera calibration use the same [preset](config/README.md). After upgrading, run `./scripts/build_real.sh --ros-only` once on the K1. To switch pitches later, change only `field_type` and restart the match or vision preview.

Stop other matches and Agents. Keep the robot standing steadily in factory mode with the sticks centered. Run as a regular user:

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

## Booster Studio 5v5

Install Docker and Booster Studio on a Linux x86_64 workstation. Studio includes the K1 Pro 5v5 scene, so you can skip scene generation.

In Studio, decisions, team broadcasts, message expiry and motion retries follow the ROS `/clock` topic. Pausing simulation freezes message ages. Physical robots keep their existing clocks.

### 1. Set up the scene and motion control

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

Open the `soccer-python` project root in Studio, select your local virtual K1 and click **Simulate** to start the container. Once the field loads, run this command from the project root on your workstation to find the container name.

```bash
docker ps --filter label=simulator.protocol --format '{{.Names}}'
```

Replace `48elh-k1` throughout this section with your container name. Run the following command once to set up motion control. Repeat it if you recreate the container or change the motion code, models or configuration.

```bash
./scripts/setup_sim_container.sh --container 48elh-k1 --backend cpu --motion-backend bhuman
```

The `--motion-backend bhuman` option selects the motion controller for soccer-python. You can play against Studio's built-in Booster AI without the B-Human source code.

### 2. Play against Booster AI

Studio uses player detections on our kickoffs and non-penalty restarts. In open play, only confirmed opponents seen within 0.25 s enter tactical decisions. Walking and kick approach guards keep their original inputs. Set `STUDIO_TACTICAL_PLAYER_DETECTION = False` for restart-only behavior, or `STUDIO_PLAYER_DETECTION = False` to disable both in [src/param.py](src/param.py) and rebuild the Agent. These switches do not affect physical robots or the B-Human opponent.

With the project open in Studio and the virtual K1 selected, click **Build and Run**. By default, **red runs soccer-python** and **blue runs Booster AI**. Once both teams are ready, click **Start** in the referee panel.

### 3. Switch to B-Human Release

End the match and keep the field open. In this matchup, **red runs B-Human** and **blue runs soccer-python**. Build only the red team and reuse the soccer-python package that Studio built in the previous step.

Set `BHUMAN_SOURCE` to your B-Human checkout. For a plain release (tested with `8ab2b6e5`), also set `BHUMAN_STUDIO_PORT` to a Studio checkout containing `Make/BoosterStudio/`, `Src/Apps/BoosterStudio/`, the scenario and packaging files. The build applies patches only to a temporary copy. The build environment must provide `AGENT_SIGN_KEYSTORE_PASSWD` for signing.

```bash
export BHUMAN_SOURCE=/path/to/BHumanCodeRelease
./scripts/internal/studio/build_bhuman_sim_agent.sh 48elh-k1
./scripts/verify_agent_artifact.sh --write-checksum --allow-sim-x86-only build/com.boosterobotics.pysoccer-0.1.0.agent
python3 scripts/deploy_sim_agent.py --container 48elh-k1 --match
```

After deployment, click **Start** in the referee panel. Avoid clicking **Build and Run** again because it may restore the default teams.

Each red player uses its own camera detections. Inspect `/robot1/bhuman/decision` through `/robot5/bhuman/decision` for `obstaclesRelativeMm` (relative x, y and type) and `opponentsOnFieldMm` (opponent field positions). `playerPosePaired` indicates an exact capture-time pose match. When kicking or dribbling, `targetDirectionRad` gives the requested direction relative to the robot.

For another match against B-Human, click **Simulate** to load the field and reuse the existing red team package. If you changed the Python strategy or its configuration, run `./scripts/internal/agent/build_agent.sh` to rebuild the blue team first. Then repeat the verification and deployment commands above, in that order.

## Offline examples

Python 3.10 only. No robot or ROS required.

```bash
python3 -S -m scripts.examples.decision  # Shoot, then stop on the referee signal
python3 -S -m scripts.examples.kickoff   # Compare a confirmed pass with a lost reply
```

[Apache 2.0](LICENSE) · [Third-party licenses and competition terms](docs/THIRD_PARTY.md)

This product includes software developed by B-Human (http://www.b-human.de).

This product includes software developed by Nao Devils (https://naodevils.de).
