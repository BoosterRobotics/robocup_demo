# K1 Demo in Booster Studio

[简体中文](README.zh-CN.md) · [Repository guide](../README.md) · [B-Human package details](opponent/README.md)

On the **Soccer Tournament (5v5 Pro)** pitch, the default match pairs
**B-Human Red 2.0.0 at home** with **K1 Demo in blue as the away team**.
Demo can also play at home against the legacy B-Human Blue package or
Studio's built-in AI. Compiling Demo requires an external `robocup-simulator`
checkout. The [offline tests](#offline-tests) run without that checkout.

Open the **repository root** containing `agent.toml` in Booster Studio (BS).
The project pins scene `football_match_pro_pitch_10_K1`. The reference setup
uses Linux x86_64, Docker Desktop, BS `1.16.0-daily.20261223.56cc6575` and
ROS 2 Humble in the virtual robot image. Other Studio versions may use a
different launcher or scene API.

**Rebuild and redeploy Demo before switching to blue for the first time.**
The previous controller accepted only home robot names. Each Demo player runs
`brain_node` and `bs_motion`, which uses this repository's `bhuman_motion`
controller in Custom mode. The toolbar reuses the programs in `res/brain/`.

## First build

Run the commands below from the repository root on the **host**. Use
`./studio/build.sh` for simulation. The top-level `./build.sh` targets
the physical robot.

1. Install Docker, Python 3.10 or newer, Git LFS, `rsync` and GNU `patch`.
   Start Docker before building. In Studio's resource library, install the
   K1 model and 5v5 Pro pitch.
2. Obtain a compatible **robocup-simulator** checkout from its maintainer.
   It is distributed separately. By default, place it at `../robocup-simulator`.
   For a different location, export `ROBOCUP_SIMULATOR_ROOT` as an absolute
   path. Check that it contains all three files below. The build runs the
   Python helper to create a temporary source tree, then applies
   [brain.patch](brain.patch) there. Use a trusted checkout and review the
   helper before running it, including for `--check`.

   ```text
   scripts/prepare_demo_sim.py
   third_party/strategy_deps/compat/cmake/Findrerun_sdk.cmake
   third_party/strategy_deps/compat/include/rerun.hpp
   ```

3. Provide the **Linux x86_64 CPU build of ONNX Runtime 1.22**. By default,
   Studio uses `.deps/onnxruntime` under the simulator checkout. If you have a
   complete distribution, set `ONNXRUNTIME_ROOT` to its root. It must contain
   `include/` with API 22 headers, `lib/libonnxruntime.so.1` or
   `lib/libonnxruntime.so`, `LICENSE` and `ThirdPartyNotices.txt`. The robot's
   ARM64 library is incompatible. Alternatively, use the simulator's setup
   script with Python `venv` and the 1.22 headers in
   `BHumanCodeRelease/Util/onnxruntime/include`. Adjust both paths if needed.

   ```bash
   export ROBOCUP_SIMULATOR_ROOT="$(realpath ../robocup-simulator)"
   export ROBOCUP_BHUMAN_ROOT="$(realpath ../BHumanCodeRelease)"
   "$ROBOCUP_SIMULATOR_ROOT/scripts/setup_native_onnxruntime.sh"
   ```

4. Fetch the motion models. The build verifies `K1_walk.onnx`,
   `K1_kick_inner.onnx`, `K1_fast_standup.onnx` and `K1_getup.onnx` against
   [sha256.json](../src/bhuman_motion/models/sha256.json). Git LFS pointers
   alone will fail verification.

   ```bash
   git lfs pull --include="src/bhuman_motion/models/*.onnx"
   ```

5. Choose an opponent and run **one** of the following command pairs. The
   local check requires the Docker CLI on `PATH` but does not contact the
   daemon, inspect images, or update the project, cache or packages.

   **B-Human Red (default)** requires the [original Red archive](opponent/README.md).
   Place it in `studio/opponent/packages/de.bhuman.studio.red-2.0.0.agent`
   or set `BS_BHUMAN_RED_AGENT` to its absolute path. The build and match task
   verify its SHA-256 digest. The task installs the archive unchanged.
   Git ignores external packages, so copy them separately to a new checkout.

   ```bash
   ./studio/build.sh --check
   ./studio/build.sh
   ```

   **Studio AI** only requires Demo. The historical `--home-only` option
   builds a Demo package that works on either side.

   ```bash
   ./studio/build.sh --home-only --check
   ./studio/build.sh --home-only
   ```

   **Legacy B-Human Blue** builds from the [original Blue archive](opponent/README.md#source-and-compatibility).
   Place it in the same directory or set `BS_BHUMAN_AGENT` to its absolute path.

   ```bash
   ./studio/build.sh --legacy --check
   ./studio/build.sh --legacy
   ```

When using tasks, launch Studio from a shell that has the same environment
variables. You can also build in the host terminal and deploy from Studio.
The build updates the ignored `.booster-studio/project.json` from the
[shared template](../.booster-studio/project.template.json) and preserves
the selected device. To restore only the scene binding, run
`python3 scripts/bs/prepare_project.py`. The official bundler rejects
`[booster_studio]` settings in `agent.toml`.

## Start a match

1. Make sure Docker is running. Open the **project root** containing
   `agent.toml` and `.vscode/tasks.json` in Booster Studio. Select a **local K1
   virtual robot** and confirm the scene is **Soccer Tournament (5v5 Pro)**.
   If tasks are disabled in restricted mode, review the workspace before
   granting trust.
2. After the [first build](#first-build), click **▶ Run** on the toolbar.
   Studio packages Demo and temporarily runs Demo in red against Booster AI
   in blue. In the **OUTPUT**
   panel at the bottom, select **Agent Dev** and wait for `[start-agent] success`.
   Leave the referee panel in `initial` while the players finish starting.
3. For **B-Human Red**, choose **Terminal → Run Task…** from the top-left menu
   and select `BS 5v5 - Run Demo vs B-Human`. The task verifies the packages,
   stops the temporary teams and starts B-Human at home and Demo away.
   For the legacy lineup or Studio AI, see the options below.
4. Check the task terminal. If you see `Waiting for simulation clock`, resume
   playback in the simulation viewport and wait a few seconds. To check the
   current status at any time, choose **Terminal → Run Task…** and select
   `BS 5v5 - Show team status`. Verify the Agent IDs and counts below before
   clicking **Start** on the scoreboard.

| Team | Outfield / keeper | Instances | Agent ID |
| --- | --- | --- | --- |
| B-Human Red, home | Red / blue | `robot1`–`robot5` | `de.bhuman.studio.red` |
| K1 Demo, away | Blue / yellow | `robot6`–`robot10` | `com.booster.k1demo.five` |

For the default match, wait for all five counts to reach **5/5**.

```text
K1 Brain 5/5  •  bhuman_motion 5/5  •  Custom 5/5  •  B-Human 5/5  •  Blue ready 5/5
```

Use the task's Agent IDs to identify the teams. The scoreboard may still show
Challenger, Booster AI, HOME or AWAY. Red starts on the left. Both sides number
their players 1–5, so `away:2` in the referee log identifies `robot7`.

- **Legacy B-Human Blue.** Replace step 3 with
  `python3 scripts/bs/bs_opponent.py --legacy --wait-home` from the repository root.
  Demo stays in red and the away ID becomes `local.bhuman.k1blue5v5`.
  The last count should read `Red ready 5/5`.
- **Studio AI.** Skip step 3. Check for away ID `com.booster.default3v3ai`
  and five blue players in the viewport. Ignore the B-Human count and verify
  all four Demo counts, including `Red ready 5/5`.

### Replay on the same pitch

Clicking **Start** again retains the previous player positions. To restore
the opening formation for a B-Human match, follow this sequence.

1. Wait for the match to finish or click **End** in the referee panel.
2. Run **BS 5v5 - Stop both Agents**. Wait for confirmation and keep the
   viewport open.
3. Click the circular **Reset** arrow in the viewport's upper-right toolbar.
   Wait for ten players on the sidelines and the ball in the center circle.
   If you changed Demo code, run **BS 5v5 - Build both Agents** and wait for
   the build to succeed. Redeploy uses the packages on disk without recompiling.
4. Run **BS 5v5 - Redeploy after pitch reset** to restore B-Human Red and
   Demo in blue from existing packages. To restore the legacy lineup, run
   `python3 scripts/bs/bs_opponent.py --legacy --redeploy` from the repository
   root instead. Repeat the readiness checks before clicking **Start**.

If you close the simulator, rebuild Demo through the toolbar, or
want to use Studio AI, follow [Start a match](#start-a-match) again.

## Rebuild after a change

| Change | Command from the repository root |
| --- | --- |
| Rebuild Demo and verify B-Human Red | `./studio/build.sh` or **BS 5v5 - Build both Agents** |
| Demo C++, patch, configuration, behavior trees or models | `./studio/build.sh --home-only` |
| Demo Python adapter only | `./studio/build.sh --home-only --skip-brain` or toolbar **Run** |
| Rebuild Demo and legacy B-Human Blue | `./studio/build.sh --legacy` |
| Legacy Blue wrapper only | `python3 scripts/bs/build_opponent.py` |
| Verify cached Demo resources | `./studio/build.sh --home-only --skip-brain --check` |

The toolbar bundles the existing `res/brain/` directory. **It does not
recompile C++.** The `--skip-brain` option reuses both the strategy and
controller. It checks the cached files and model hashes but cannot detect
every source change. Use a full Demo build after changing native code or
runtime resources.

The C++ cache lives under `build/bs/brain-humble/<image-id>/`. A Demo build
runs controller and protocol tests, checks dynamic linking, runs
`bs_motion --self-test` and validates ROS message serialization. It then
refreshes `res/brain/`, excluding robot-local `config_local.yaml` and
`vision_local.yaml`. Build outputs and caches stay out of Git.

Studio selects the newest `.agent` directly under `build/`. Keep this
directory reserved for `build/com.booster.k1demo.five-1.7.0.agent`.
Keep B-Human Red in `studio/opponent/packages/`. The legacy Blue builder
writes `build/bs/local.bhuman.k1blue5v5-1.0.0.agent`.

| Setting | Default | Purpose |
| --- | --- | --- |
| `BS_VIRTUAL_ROBOT_IMAGE` | `virtual-robot:0.9.14-alpha-humble` | Full image name for C++ builds and checks |
| `AGENT_DEV_IMAGE` | `agent-dev:0.11.18-alpha-humble` | Full image name for packaging |
| `BS_BUILD_JOBS` | `2` | Positive integer for parallel builds and Docker CPU limit |
| `BS_BUILD_MEMORY` | `4g` | Docker memory limit during compilation |

The [bundler helper](../scripts/bs/bundle_agent.sh) mounts only the staged
Agent and uses the simulator development keystore bundled with `agent-dev`.
Its password is a shared development default. Anyone with that image can use
the same identity. Never rely on it to authenticate a release or sign
production artifacts. The helper overrides host signing variables. Keep
personal keys and passwords out of the repository.

Studio virtual robot images `0.9.10-alpha-humble` and `0.9.14-alpha-humble`
use incompatible BehaviorTree.CPP builds. The Demo Agent ships its build-time
BehaviorTree.CPP, Boost.Python and ONNX Runtime libraries. It loads them and
the Booster SDK's NumPy 1.26.4 first for `cv_bridge` compatibility. Leave
the virtual robot's system Python environment unchanged.

## Diagnose startup and readiness

Use **BS 5v5 - Show team status** or `python3 scripts/bs/bs_opponent.py --status`
on the host. This command is read-only and works during a match.

| Status | What to check |
| --- | --- |
| `K1 Brain 5/5` and `bhuman_motion 5/5` | All five Demo strategies and controllers are running. |
| `Custom 5/5` | Every Demo robot reports `custom=True`, `mode=3` and `waiting_clock=False`. |
| `Blue ready 5/5` (`Red ready 5/5` for legacy or AI) | Every Demo controller is in Custom mode and reports `ready=True`. Wait for this count before kickoff. |
| `B-Human 5/5` | Each Red player's ready record matches its process, team, jersey and robot. For legacy Blue, the check counts the five player processes. |
| `mode=3`, `ready=True`, `policy=walk` | The controller is ready to stand or walk. The policy name identifies the model. Stock K1 Walk mode is `mode=2`. |
| `mode=2` or `Custom inactive` | Joint control is unconfirmed. If the simulation clock is advancing, check the Demo logs before kickoff. |
| `ready=False` | Temporary during startup, a fall or recovery. If persistent, check the viewport, pose updates, `robotN`, `policy` and any `error` in the corresponding Agent log. |
| `Waiting for simulation clock` or `No valid motion status` | Resume the viewport and recheck. If one player still waits, verify that `/robotN/head_pose_stamped` timestamps advance and the motion process receives joint feedback. |
| Outdated Demo or missing `bs_motion`, models or `res/brain/` | End the match, stop both Agents, rebuild with `./studio/build.sh --home-only` and repeat the toolbar and match task steps. |

- **Deployment timeout.** The switch task waits up to 180 seconds for the
  toolbar deployment. Run `python3 scripts/bs/bs_opponent.py --check-red` to
  check the Red archive. With `--legacy`, the script searches `build/bs/` and then
  `studio/opponent/packages/` for the packaged Blue Agent before attempting
  to rebuild it. Check the paths and environment inherited by Studio.
- **Player timeout.** After deployment the task checks readiness for up to
  45 seconds. All 15 processes must be stable for four seconds. When all
  Demo players wait on unchanged `sim_us` values for four seconds, the task
  asks you to resume the simulation. Check the counts again after resuming.
- **Missing players or runtime errors.** For `_ARRAY_API not found`,
  `undefined symbol` or `K1 5v5 team exited unexpectedly`, check
  **Output → Agent Dev**, both Agent logs and the container's
  `/tmp/booster_agent_deploy/football_team_runner/logs/`. Rebuild outdated
  packages before repeating the launch.
- **Unexpected default AI.** If you want B-Human and the away ID still shows
  `com.booster.default3v3ai`, check that all home players are running and
  the referee remains in `initial`. Run the switch task again.
- **Multiple local containers.** Use `docker ps` to identify the selected
  virtual robot. Run `python3 scripts/bs/bs_opponent.py --container NAME --status`.
  Replace `--status` with `--wait-home` to switch both teams after a toolbar
  deployment. Never switch during play.

## Read the match logs

Compare Demo's `agent_*.log` with referee `game-control/events.jsonl`
and simulator `BallTouchTracker` logs. The referee's `simTime` is in simulated
seconds. Motion inference follows simulation time. Strategy heartbeats and
command expiry also depend on elapsed wall time.

- **Opening pass.** Follow one `team_opening_pass` token through
  `plan → commit → armed → released`. Planning and committing select the players
  and target. Inspect `ready`, `visual_active`, `policy`, `pass_token` and
  `kick_started_sim_us` on `/k1_demo/robotN/bhuman_motion/status`. An armed
  request does not prove ball contact. Use referee `ball_touch` for first
  contact and `STABLE TOUCH` for subsequent contacts, including consecutive
  touches by teammates.
- **Own set play.** Match `team_setplay taker_confirm` to the jersey and
  `taker_approach_allowed` authorization. Follow `staged → execute → departed`.
  Several players may confirm the same taker. A candidate change in `taker_wait`
  alone does not imply a handover. Check `taker_release` and the following
  authorization. Ordinary elections pause and only an authorized taker claims
  the active role.
- **Open play.** Each `team_active` line records a local election. Compare
  `sim_time`, `local_seen_age`, `bids` and `walking kick role changed` for the
  same robot. Studio estimates time to the ball using the current frame. If
  teammate reports are fresh, the current player is walking into a close,
  slow ball and a challenger has only a small advantage, handover confirmation
  increases from 0.12 to 0.35 simulated seconds. Falls, second-touch restrictions
  and clear interception opportunities keep their usual handling.
- **Simulated vision.** Each robot reads its own `Detection2DArray` on
  `/robotN/soccer/sim/vision/detections`. Ball positions are robot-relative
  metres. There is no global ball fallback. Visible players and field points
  go to the robot's private `booster_vision/detection` topic. Keepers use
  their team's field colour. Only a current detection under 100 ms is seen.
  Empty or repeated frames never renew the last sighting. The estimate expires
  at 500 ms on either clock. A matching `vision/robot_pose_stamped` exposure
  pose supports velocity estimation and short-term tracking after sight loss.
- **Localization.** Like B-Human Red, Demo subscribes to `/clock` and
  `/team{1|2}/robotN/soccer/sim/ground_truth/robot_pose` (Pose2D, metres
  and radians). Clock, pose and vision use best effort with depth 1. Pose2D
  has no timestamp. The last simulation clock at receipt supplies `pose_us`.
  Motion permission expires after 500 ms without a fresh pose. This cannot
  detect delays before GameControl publishes. Clock rewind resets all players.

## Check stop penalties and kick accuracy

- **Demo stops.** Select the interval from `match_started` to `match_finished`.
  Count only `type=penalty` events with `outcome.reason=stopped_motion`.
  A corresponding `penalty_started` describes the same incident. Inspect the
  distance and elapsed time in `evidence.measurements`. When movement permission
  ends, the Studio bridge immediately signals motion to cancel pursuit and
  kicks and brake faster while maintaining balance. Referee rules are unchanged.
- **Demo shots.** Match sampled `team_kick` and `[K1 kick]` lines by robot and
  `request_ns` where both are present. Convert the strategy's field angle
  `direction_field` and the model's robot-relative `direction_rad` to a common
  frame before comparing them. `sim_us` is simulation time in microseconds
  and `seen_ms` is ball observation age. For open-play `shoot` and `duel_shot` within
  1.2 m, motion uses the observer pose captured at the ball detection stamp.
  Away IMU yaw is rotated by π into team coordinates. `shot_projected=1`
  means motion updated the ball and heading from a fresh observation within
  120 ms and 0.8 rad of rotation. It does not confirm contact. Without a
  reliable velocity, only rotation is applied. Only strong shots without
  `just_hit` receive the empirical angle offset. Kickoffs, passes and set
  plays skip shot corrections.
- **B-Human Red kicks.** Compare `/robotN/bhuman/decision` with referee
  touches. Red runs the original package without the legacy Blue correction.
- **Legacy B-Human Blue kicks.** Look up `blue_kick` by robot and `simMs`. For matched frames
  with a detection, the native module receives `rawBallMm[1] + correctionYMm`
  as lateral position in millimetres, positive to the left. Compare
  `receiveAgeMs` and `appliedAgeMs` to check timing. Verify contact against
  referee touches and ball motion. See the
  [legacy Blue diagnostics](opponent/README.md#ball-model-and-kick-diagnostics).

## Close duel direction control

Studio enables `strategy.stabilize_duel_direction` in `agent/protocol.py`. Brain defaults to off. Within 0.75 m of the ball, a safe shot, clearance or steal can keep its direction for 250 ms. Corrections up to 15° pass through the new filter. Changes of 45° or more require a consistent candidate for 100 ms, which can overlap the hold. The robot continues executing the safe option during confirmation.

For a fast challenge, Brain estimates velocity from at least three consecutive observations of an identified opponent. Within 1 m of the ball, with observations at most 150 ms old and closing speed at least 0.8 m/s toward the current ball, it predicts a blocker up to 200 ms ahead, stopping at the 0.30 m emergency boundary. If only the proposed lane is threatened, the extra hold can extend to 400 ms from issuance. If only the current lane is threatened, the extra hold ends immediately. Measured blockers still take precedence. Search logs for `team_duel rush`.

A visible opponent center within 0.30 m of the ball in the field plane bypasses the filter. Missing opponents, invalid ball data, unsafe lanes and defensive protection also defer to the original logic. Existing contact safeguards remain active. Set the override to `False` and rebuild the package for comparison.

## What this simulation validates

Each Demo namespace `/k1_demo/robotN` runs the C++ Brain and `bs_motion`.
The [Python bridge](agent/team.py) converts Studio referee v20 messages and
uses simulated detections for each relative ball model. Brain runs the behavior tree, decisions, role assignment and team
communication with `motion.backend=bhuman`. The [ROS 2 adapter](motion/)
uses MotionCore, ONNX models and recovery logic from
[bhuman_motion](../src/bhuman_motion/) to send joint commands in Custom mode
and return status and odometry. The ankle roll proportional gain is 65 on
both sides in this simulation only.

Studio's `/robotN/low_state` has no timestamp. The controller gets the 50 Hz
simulation clock from `/robotN/head_pose_stamped` and waits for new joint
feedback. Stale clocks or feedback suspend commands and clear readiness.
Damping activates after two simulated seconds of missing feedback while the
clock continues advancing. A clock rewind triggers a mode recheck. An expired
Brain heartbeat also clears readiness.

On a replay, Studio may jump from `FINISHED` directly to `READY`. The bridge
inserts `INITIAL` at least one bridge cycle before `READY` when the new match
is in the first half of normal time, the score is 0–0, play is unpaused, no
set play is active and the kicking side is known. This restores the opening
pass plan.

Demo reads team poses under `/team1/` or `/team2/` and applies
penalties by referee team number. The Pro pitch already mirrors away-team
coordinates. Only the world-frame exposure pose needs mirroring. B-Human Red reports `poseSource=physics_ground_truth` and
`visionSource=studio_detections`. Legacy Blue localizes using simulated
detections, field lines and robot sensors. Demo and Red share pose and ball sources but differ in filtering,
line processing and motion safeguards. Use the score to exercise the match workflow. Camera perception on
QNN, physical hardware communication and hardware control handover require
separate validation. Leave the physical motion service and `change_custom.sh`
out of the Studio workflow.

## Offline tests

From a checkout with Python 3.10+, PyYAML (`python3-yaml` on Ubuntu), Git and
a C++17 compiler named `c++`, run the suite below. It uses temporary files
and simulated launcher responses. No running simulator, Docker daemon, ROS
installation or B-Human archive is required.

```bash
python3 -B -m unittest discover -s tests/studio
```

This product includes software developed by B-Human (http://www.b-human.de).
