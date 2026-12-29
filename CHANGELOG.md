# Changelog

## Unreleased

### Brain strategy and parameter changes

- Defend opponent restarts while searching for the placed ball. Assign
  cover, scan likely spots and recheck restricted areas after steering.
  Only an interceptable crossing interrupts coordinated positioning.
  Challenging for the ball still requires referee release.
- Let the active kickoff receiver meet a slow, aligned pass after two
  consistent local observations. Keep lateral cover for fast deliveries
  and finish close blocks before handing off. Log `opening_roll` separately
  from possession confirmation.
- Let the active receiver resume PlayBall after a confirmed rebound, a
  collectable short stop or two observations of a ball moving away from
  its feet. Keep possession confirmation and live interception independent.
- When a recent pass receiver still leads and is clearly closer to the ball,
  compare approach bids at the current ball and retain near ties. Log the
  receiver used for the vote and trace flight reports for all pass types.
- Recheck the exit past a challenger before keeping a kick. Add short
  walking steals, stabilize close-ball handoffs and aim inside screened
  goal openings. Keep posts and fallen robots in the approach checks.
  Log motion policy changes, stale vision and controller shirt colors.
- Split Brain's team tracking, open-play decisions, restart stages and
  status reporting. Reuse frame observations and generate predicted ball
  positions on demand. The existing decision replay fixtures are unchanged.
- Replace the 30-tick console dump with team details in the low-frequency status report.
  Log unchanged pass identities every five seconds and changes immediately.
- Retire seven ignored Studio overrides and 16 unused Brain parameters.
  The `strategy.power_shoot` settings remain active. ROS clients can remove
  the following keys from parameter queries and overrides.
  - Under `strategy`, remove `ball_confidence_decay_rate`, `abort_shoot_when_ball_moved`,
    `limit_speed_near_border`, `near_border_speed_limit`, `near_border_dist_threshold`,
    `enable_bypass`, `enable_shoot` and `enable_directional_kick`.
  - Under `strategy.shoot`, remove `threat_threshold`, `xmin`, `xmax`, `ymin` and `ymax`.
  - Also remove `strategy.cooperation.ball_control_cost_threshold`,
    `obstacle_avoidance.kick_ao_use_shoot` and `debug.log_ball_pos`.

### Release preparation and operator changes

- Move the [configuration guide](docs/configuration.md) and [Fast DDS example](docs/examples/fastdds.xml)
  into `docs/`. If `FASTRTPS_DEFAULT_PROFILES_FILE` points to the old example,
  update it to the absolute path of `docs/examples/fastdds.xml`.
- Split the English and Chinese quick starts and consolidate [K1 operations](docs/README.md).
  Document player setup in the existing [Brain configuration](src/brain/config/config.yaml).
  `./scripts/start.sh --check` now shows the team, player, role, referee address
  and camera transport with local and launch overrides applied.
- Add `make check`, `make demo`, `make test`, `make assets` and `make studio-check`.
  Move launcher and Studio tests to `tests/` and shared shell and Python
  helpers to `scripts/internal/`. The public launch commands are unchanged.

- Add the [release checklist](CONTRIBUTING.md#release-checklist), [component notices](THIRD_PARTY_NOTICES.md),
  source and asset checks, and desktop and ROS CI coverage. Remove the broken
  `robocup_sim` Git link. Studio still uses a separate simulator checkout.
- Translate code comments, launcher messages and Studio task names into
  English. See the [Chinese quick start](README.zh-CN.md) and [Studio guide](studio/README.zh-CN.md)
  for the updated commands.
- Handle help before setup or deployment. A normal `./build.sh` still deploys
  motion after compilation. Use `--no-deploy-motion` to compile only.
  `./scripts/build_debug.sh` now leaves the motion service untouched.
- Validate launch arguments and referee addresses before replacing an
  existing strategy. Embedded B-Human motion debugging requires
  `--no-custom` during preflight and startup.
- Remove obsolete `distribution/` package and uninstall scripts, the
  `utils/` assist service installer and unit, and the `scripts/assist.sh`
  and `scripts/calibrate.sh` launchers. Their behavior trees are absent.
  Use the [K1 workflow](README.md#first-k1-deployment) for supported builds.
  `start_calibration.sh` is for camera calibration.
- Reject truncated and oversized referee datagrams. Correct invalid behavior
  tree XML and verify all strategy entry points in desktop tests.
- [Vision log tools](src/vision/README.md) now copy by default. Source
  removal requires `--remove-source`. Cleanup previews changes unless
  `--apply` is set and can remove unarchived data. Review existing jobs
  before enabling deletion. Calibration now reports failed saves.

### Simulation, strategy and motion

- Default to the original B-Human Red 2.0.0 package at home and K1 Demo
  in blue away. Support Demo on either side of the 5v5 Pro pitch and
  keep the previous lineup available through a separate Studio task.

- Run K1 Demo's own `bhuman_motion` controller in Booster
  Studio. Each player uses a separate `bs_motion` process to drive the
  simulated K1 joints over ROS 2 in Custom mode. Bundle the CPU runtime
  and four K1 ONNX models. The team status task now reports controller
  counts and Custom takeover separately. [Rebuild and redeploy
  Demo](studio/README.md) when upgrading from the SDK-based adapter.

- Add a Booster Studio K1 5v5 project, build and match tasks, and simulation
  tests for playing the demo against B-Human. Load the Pro scene from a
  shared project template so the official bundler accepts the Agent manifest.
  Keep the selected virtual robot and generated packages local.

- Use B-Human's PassTargetEvaluator on our goal kicks, throw-ins and
  direct/indirect free kicks as well as corners. Announce the receiving player
  and target without a ready handshake, wait on lane quality, and use native
  pass strength. An unaddressed clearance avoids both goals when direct
  shooting is disabled. Taker authorization and touch protection still apply.

- Hold the receiver's depth on our lateral kickoffs. Both local vision and
  an announced pass can trigger a sidestep and turn, but only a confirmed
  short ball permits advancing to collect it. Keep normal interceptions
  in open play and on other restarts.

- Fix automatic Custom startup failing after a successful preflight because
  the supervisor imported the ROS package lookup from the wrong module.

- Intercept a reachable incoming ball from local vision even when the
  departure message is missing. Yield to passes for other players and keep
  restart touch restrictions. On corners, extend short targets to 4 m only
  while preparing. Once the ball rolls, walk to the predicted contact stance
  and face the incoming path before committing the final step.

- On own corners, use B-Human's pass sectors, waiting rules and kick strength.
  Announce the receiver and landing point without waiting for a ready reply.
  Keep the wait running through small pose changes and look for an infield
  cutback when no player can receive. Taker election, observed departure and
  double-touch protection still apply.

- Upgrade team broadcasts to 59-byte RDT5 with per-sender referee clock
  synchronization and time-based message budgeting. Short referee gaps can
  use a validated clock offset and the local balance. Upgrade the whole team
  together: old nodes cannot read RDT5. See [team communication](src/brain/src/brain_communication.cpp).

- Keep the last open-play shot direction and kick mode for up to 240 ms
  when a late change is proposed within 35 cm of the ball. Recheck the
  full shot lane and motion feedback each frame. Tune the extra hold in
  `strategy.team_play.shot_stability`.

- Confirm our restart kicks using the ball position at motion start and
  consecutive observations of travel and velocity. A single jump no longer
  ends the kick. During double-touch protection, field players who took the
  restart move away from the contest and plan support at least 1.8 m from the ball.

- Configure real pitch rolling deceleration once in
  [ball_physics.yaml](src/robocup_common/config/ball_physics.yaml) for tracking,
  interception, passing and motion. Set `ball_physics.rolling_deceleration`
  to a positive magnitude (trial: 0.10 m/s²). Remove old overrides, rebuild
  the whole team, redeploy motion and restart Brain. The simulated carpet
  and K1 kick length conversion keep their own calibration.

- Track opponents across head turns for open play and defending restarts.
  Fuse one time-aligned ball estimate per player, invalidate old placements
  and predict support runs using the existing V4 walk fields. Inspect
  `team_world` and replay the [world model checks](src/brain/test/test_world_model.cpp).

- Run `./build.sh` or `./scripts/build.sh` to compile Brain alongside the other
  nodes by default. Package selections retain all launch dependencies.
  Skip legacy TensorRT sources and stub converters on 10.3, and build hand-eye
  calibration on demand with `./scripts/start_calibration.sh`. Inspect existing
  colcon logs with `python3 scripts/build_timing.py`.

- Keep the standalone test project out of colcon and skip package tests in
  deployment builds. Use `./scripts/test.sh` for the standalone suite or pass
  `--cmake-args -DBUILD_TESTING=ON` to build package tests. Reuse the Brain
  precompiled header and the image bridge across their consumers, and honor
  the configured per-package job limit when `MAKEFLAGS` is unset.

- On own goal kicks, send one field player to a roughly 5.6 m outlet
  and reject passes of 5 m or less. Track distant jerseys up to 12 m
  separately from avoidance. Predict teammates from walking targets in
  the existing 57-byte packet, fuse visual corrections and accumulate
  jersey evidence across frames. Sweep both wings while waiting, keep
  observed defenders in the lane check and reacquire the ball before
  kicking.

- Share visual teammate identification across open passes, throw-ins,
  goal kicks and corners. Keep confirmed opponents in interception checks.
  A likely teammate still blocks the physical lane but only lowers the
  pass score nearby. Log the evidence in `team_pass_identity`.

- Extract K1 field lines with B-Human-style scanlines on the CPU by default.
  Keep YOLO object and landmark detection, the line segment topic, sideline
  particle filter and on-field UKF unchanged. Only load and require the YOLO
  segmentation engine when `segmentation_model.enabled` is explicitly true.
- Resume off-ball support as soon as a kickoff, set play or open-play
  pass leaves the kicker. Keep sending the flight report while moving.
  Check the taker's next step against the rolling ball and retain the
  second-touch restriction until another player's touch is observed.
- Widen placement tolerances for our throw-ins, goal kicks and corners.
  Stabilize the initial taker vote and prioritize its broadcast. With one
  participating teammate, allow the confirmed taker to approach after a
  missing acknowledgement only with a trusted nomination, a broadcast claim
  and 1.2 seconds of agreement. Keep the local ball check before kicking.
- Stop treating the predicted wall as a defender on our goal kicks. Keep
  interception and arrival checks for observed opponents. Lower pass scores
  near older sightings and when a visible robot obscures the predicted wall.
- Predict rolling distance and arrival speed for addressed passes. Approach
  short balls at a capped speed once aligned, brake before contact, and
  recover a confirmed rebound immediately. Keep the taker's retry area clear.
- Start lateral cover on a locally observed kickoff pass.
  Give a uniquely tracked teammate more weight when aiming passes, including
  opening passes to a receiver reporting poor localization.
- Split the team tactics coordinator into match-phase handling, support
  positioning, pass tracking and kick selection in `brain_team_play.cpp`.
  See the [source guide](CONTRIBUTING.md#source-guide) for related modules.
- Pace regulation team traffic toward a 1,000-packet finish balance. Use
  the current ball for close active-player bids, keep the last usable kick
  ray through contact, and retire superseded pass offers at the receiver.
- Hold marginal close-ball handoffs briefly and keep the chosen shot or
  clearance through motion adoption. Use the kick approach pose to check
  nearby obstacles during open play.
- Use spare team radio budget for fresher ball and role reports without
  reducing the end-of-match reserve or extending referee timeouts.
- Compare active-player bids on the same near-ball position or rolling path.
  Give an acknowledged close kick one step before changing the kick plan.
- Use the same referee budget guard for every team send path. Stop all sends
  on a stale or low GameController balance and bound priority traffic so it
  cannot consume the second half's allowance.
- Keep the assigned wide receiver and pass direction on kickoff after a goal,
  even if a teammate pose report is delayed.
- Match B-Human's ordinary pass candidate distances and prioritize a clear
  shot over speculative close-range outlets. Keep off-ball defenders in
  their assigned regions and constrain pass-lane yielding to those regions.
- Split Brain observation handling, world updates, team strategy and action
  execution into named sources. Split play-ball decisions into pass, shot,
  duel, clearance and dribble modules without tuning tactics.
- Share ball speed, rolling physics, frame conventions and timestamp
  conversions across the strategy, MotionCore and simulator build.
- Add a shared test command, CPU/ROS CI profiles and a deterministic play-ball
  replay of the previous behavior.
- Normalize first-party source line endings to LF and document contribution
  and public release checks.
- Store the remaining K1 motion models in Git LFS and keep local diagnostics
  and brain overrides out of the tracked source tree.
