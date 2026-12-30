# Contributing to Soccer C++

For a behavior change, describe the input scenario, expected decision and
observable motion or team outcome. Keep structural changes, formatting and
tactic tuning in separate changes.

## Source guide

| Area | Start here |
| --- | --- |
| Strategy | Follow the [Brain update loop](src/brain/src/brain.cpp) through [registered nodes](src/brain/src/brain_tree.cpp) and [behavior trees](src/brain/behavior_trees/). |
| Perception | [Vision](src/vision/README.md) covers camera inputs, field lines, recording and calibration. |
| Match state | See the [referee receiver](src/game_controller/README.md) and [teammate messages](src/brain/src/brain_communication.cpp). |
| Motion | [bhuman_motion](src/bhuman_motion/) owns the controller and models. [robocup_common](src/robocup_common/) provides shared math and ball physics. |
| ROS 2 interfaces | Review [robot services](src/booster_ros2_interface/README.md), [robot messages](src/booster_msgs/) and [soccer interfaces](src/robocup_ros2_interface/README.md) together. |
| Configuration | Edit [player settings](src/brain/config/config.yaml) in Brain. See the [configuration guide](docs/configuration.md) for other components. |
| Operations | Use the [K1 launchers](docs/README.md) and keep their implementation helpers in [scripts/internal](scripts/internal/). Follow the [Booster Studio 5v5 instructions](README.md#booster-studio-5v5) to run a simulated match. |
| Tests | [tests](tests/) contains the CPU suite, [launcher tests](tests/scripts/) and [Studio tests](tests/studio/). Package-specific tests live next to their code. |

## Local checks

Install the [Ubuntu dependencies](README.md#offline-tests) and run these
commands from the repository root. A checkout with LFS pointers works here.

```bash
make check
make test
git diff --check
git diff --cached --check
```

`make check` inspects tracked and new non-ignored files for script syntax,
configuration formats, local documentation links, package declarations and
pinned assets. It also runs the Studio tooling tests. `make test` builds and
runs CTest in `build/checks`. Use `make test BUILD_DIR=/path/to/build` to
select another directory or `make demo` for a single play-ball replay.
Run `make studio-check` after preparing the [Studio dependencies](deps/README.md#fetch-only-the-files-you-will-use).
This check executes code from the simulator checkout.

## Test profiles

Use `./scripts/test.sh --ros` with ROS 2 Humble, `ros-humble-launch-ros`,
`ros-humble-tf2` and `libpcl-dev` installed to add the ROS geometry, executor
and launch tests. CI runs both profiles without a robot, GPU or LFS models.
Filter a run with CTest options after `--`, for example
`./scripts/test.sh -- -R play_ball_replay`.

The play-ball replay feeds the same world states and timestamps to the
decision code and checks receiver, target, direction and speed against a
baseline from before the split. For a refactor the baseline should stay the
same. If behavior changes intentionally, review the output and explain the
changed decisions before updating the fixture. Use a fixed simulator scene
and seed for a separate integration check when changing a transport adapter.

Run `./scripts/test.sh --help` for optional SDK, DDS and TensorRT checks.
These profiles require the matching workspace, SDK or models. They are
separate from portable CI. First follow the
[dependency and LFS instructions](deps/README.md) where applicable.

## Style and changes

Use UTF-8 and LF. Write code comments, CLI help, diagnostics and log
messages in English. Keep translated guides and localized metadata in
their own language. Keep message fields, ROS topic names, configuration
keys and machine-readable output stable unless the change includes an
explicit migration. Use the root `.clang-format` for new C++ code and format
only edited code. Avoid reformatting vendor code or whole legacy files while
changing behavior. `.editorconfig` sets the default whitespace. CMake
enables `-Wall -Wextra -Wpedantic` on project runtime targets with GCC or Clang.
Keep a necessary legacy suppression scoped to the affected target.

Update the [changelog](CHANGELOG.md) for changes to behavior, compatibility,
deployment or developer workflows. Keep machine overrides and raw diagnostic
captures local. Use sanitized inputs for checked-in reproductions.

## Release checklist

Record the revision, deliverables (source, K1 binaries or Studio Agents),
platforms, reviewers and results. Repeat checks on the final candidate.
Keep private review material outside the distribution.

- [ ] Confirm the licenses for [booster_msgs](src/booster_msgs/package.xml)
  and [booster_interface](src/booster_ros2_interface/package.xml) with their
  rights holders. Replace the placeholders, ship the required texts and
  remove both temporary exceptions in the [checker](scripts/check_repository.py)
  and its [tests](tests/scripts/test_check_repository.py). Confirm the BSD
  variant and copyright notice for [vision](src/vision/package.xml).
- [ ] Replace `maintainers@example.invalid` in [bhuman_motion](src/bhuman_motion/package.xml)
  and [robocup_common](src/robocup_common/package.xml) with an approved
  public address. Review all public contacts.
- [ ] Review [third-party notices](THIRD_PARTY_NOTICES.md) for each deliverable.
  Resolve the GPL-2.0-or-later review for munkres-cpp in calibration. Check
  model, image, X5, SDK and bundled library redistribution rights. Retain
  upstream credits. Review B-Human clause 4 before competition use.
- [ ] Inspect the file list and history of all public branches and tags.
  Check local overrides, calibration, recordings, device identifiers, personal
  paths, credentials, build outputs and Agent archives. Keep the shared
  Studio development identity limited to simulation. Review the
  [changelog](CHANGELOG.md) for migration instructions.

In a fresh clone of the candidate with the intended audience's access,
run the local checks above with LFS downloads skipped. Then verify the
complete release, including optional assets. Require each command to succeed
and confirm a clean working tree.

```bash
git rev-parse HEAD
git ls-tree -r --name-only HEAD
git lfs install --local
git lfs pull --include="*" --exclude=""
git lfs fsck --pointers HEAD
git lfs fsck --objects HEAD
python3 -B scripts/check_repository.py --require-assets --strict-licenses
git status --short
```

- [ ] Verify the [manifest](deps/manifest.json) and any downloadable source
  archives. Check that the release remote serves all [vision engines](src/vision/model/),
  including those disabled in the default configuration. Run `make assets`
  and confirm it reports `0 pointers`. Review any model removals together
  with the affected configurations, manifest and tests.
- [ ] Repeat the [CI interface build and import checks](.github/workflows/tests.yml)
  under ROS 2 Humble and run `./scripts/test.sh --ros`.
- [ ] For [Booster Studio 5v5](README.md#booster-studio-5v5), check and build the supported teams
  from clean inputs. Deploy to virtual robots, verify readiness and play a
  short match. Record the simulator, image versions and readiness counts.
- [ ] For [K1](README.md#first-k1-deployment), test a clean installation,
  `./build.sh --no-deploy-motion` and applicable loopback and model profiles.
  Record the camera transport, calibration, engine and SDK versions.
  With a trained operator and the robot supported, verify deployment,
  preflight, Custom takeover, localization, strategy, return to manual and
  shutdown. `./scripts/stop.sh` leaves motion active.

Identify untested platforms explicitly in the release notes.
