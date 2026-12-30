# B-Human opponents for Booster Studio

## Optional match with B-Human Red

Booster Studio runs the original **B-Human Red 2.0.0** package at home
(`robot1`–`robot5`) and K1 Demo away (`robot6`–`robot10`). Place the
external archive in `studio/opponent/packages/de.bhuman.studio.red-2.0.0.agent`
or set `BS_BHUMAN_RED_AGENT` to its absolute path. Git ignores these archives.
From the repository root, verify the package without starting Docker.

```bash
python3 scripts/bs/bs_opponent.py --check-red
```

The build and match task check the Agent ID, K1 simulation support and the
following SHA-256 digest. The match task installs the original bytes.

```text
49b65b066c8a04434253f1f1f78de8db12e739dce1596c384aa32694bd5560b0
```

Follow the [Studio launch steps](../../README.md#booster-studio-5v5), then
select the [B-Human match](../../README.md#optional-match-against-b-human-demo-in-blue)
before kickoff. Red reports
physics ground-truth localization and Studio detections on
`/robotN/bhuman/decision`. Refer to the original distributor's terms for Red.
To play without an external archive, build with `./studio/build.sh --home-only`
and keep Studio's default AI.

The remaining sections cover the **legacy B-Human Blue** adapter and its
kick diagnostics. Only the legacy match uses this wrapper.

## Source and compatibility

The original `de.bhuman.studio.blue-2.0.0.agent` is an external binary.
Obtain the exact archive from its distributor. The reference file came from
`scripts/build_blue_sim_detection.sh` in a separate `soccer-python` checkout,
using `BHumanCodeRelease` and `scripts/bhuman_studio_detections.patch`. The
archive does not record its upstream commit. Changes to a neighboring
BHumanCodeRelease checkout have no effect on the packaged players.
Rebuilding from a different revision may produce an incompatible file.

The adapter checks the original archive against this SHA-256 digest before
extracting files or applying version-specific changes.

```text
2524ac74c18e768dde908556e85c768fc4588305b55706eddda071bc58c696b1
```

From the repository root, check the file without running Docker, then package
it using the Studio `agent-dev` image.

```bash
export BS_BHUMAN_AGENT="/absolute/path/to/de.bhuman.studio.blue-2.0.0.agent"
python3 scripts/bs/build_opponent.py --check
python3 scripts/bs/build_opponent.py
```

The builder looks for the archive in this order.

1. The positional path, for example `python3 scripts/bs/build_opponent.py --check /path/to/blue.agent`.
2. `BS_BHUMAN_AGENT`. A missing explicit path fails immediately.
3. `studio/opponent/packages/de.bhuman.studio.blue-2.0.0.agent` in this checkout.
4. `../soccer-python/build/de.bhuman.studio.blue-2.0.0.agent` relative to the repository root.
5. `soccer-python/build/de.bhuman.studio.blue-2.0.0.agent` under the system
   Downloads folder reported by `xdg-user-dir DOWNLOAD`, falling back to
   `~/Downloads` when unavailable.

Use `./studio/build.sh --legacy` to rebuild both Demo and the legacy Blue
package. For automatic rebuilds outside the default paths, make sure Studio
inherits `BS_BHUMAN_AGENT`.
The builder stages the native module, runtime libraries, models, configuration
and ROS 2 bridge in a temporary directory. It adapts timestamps, camera
intrinsics, referee values and process cleanup for Studio 1.16. It verifies
the resulting package and writes `build/bs/local.bhuman.k1blue5v5-1.0.0.agent`.
After a toolbar run, use `python3 scripts/bs/bs_opponent.py --legacy --wait-home`
from the repository root. The command first looks for that output, then a
backup with the same name in `studio/opponent/packages/`.
If both are missing, it attempts to rebuild from the Blue archive.
To specify a packaged Blue Agent explicitly after a toolbar run, use
`python3 scripts/bs/bs_opponent.py --legacy --wait-home --away-package /path/to/local.bhuman.k1blue5v5-1.0.0.agent`.

## Runtime and attribution

Each player uses its own simulated detections, field lines, joint and
inertial data from `robot6` through `robot10` and receives v20 referee
messages. B-Human handles ball tracking, localization, tactics, motion
selection and joint control. Inspect a topic such as `/robot6/bhuman/decision`
for player decisions.

## Ball model and kick diagnostics

The K1 Pro 5v5 scene uses a ball with a radius of 95 mm and a mass of
0.30 kg. The builder copies the archive's K1 ball specification over its
Studio scenario override (110 mm, 0.41 kg). Check the scene's ball geometry
and mass before using another pitch. Studio supplies metric detections, so
the Studio filter accepts the first close-range sighting after occlusion.
It keeps the far-range verification settings.

Studio reports the ball relative to the midpoint of the two soles at
exposure. During a turn or a sidestep that origin moves before the kick
policy sees the ball. When the latest native motion request is
`walkToBallAndKick` or `dribble`, the bridge estimates this change from the
player's serial joint encoders and IMU. It adjusts only the ball's lateral
coordinate (positive Y to the player's left). The original X, image pixels,
exposure time and other landmarks stay unchanged. The estimate assumes a
stationary support foot and leaves ball velocity estimation to B-Human.
Slipping, fast ball motion and delays after receipt can still affect alignment.

The correction is capped at 100 mm. It tapers to zero between 600 and 800 mm
and ramps up between 20 and 60 ms of sensor history. A fall, a long sensor
gap, inconsistent samples or a frame older than 350 ms disables correction
for that observation. To compare against unadjusted detections, set
`BS_BLUE_BALL_COMPENSATION=0` in the away agent's runtime environment
before launching the players. This leaves the K1 ball and filter settings
in place.

Look for `blue_kick` in the away-team log. Samples cover the final approach
within 800 mm, up to 500 ms after losing sight of a close ball, and native
kick transitions. `simMs` identifies the exposure consumed by Cognition.
`rawBallMm` holds that frame's sensor measurement. It is null when no ball
was detected or the frame could not be matched (`frameMatched=false`).
`correctionYMm` is the signed amount added to raw Y. `receiveAgeMs` measures
exposure age at receipt, `appliedAgeMs` the interval covered by the motion
estimate (zero when bypassed), and `frameAgeMs` exposure age at logging.
`seenAgeMs` gives the age of B-Human's latest sighting relative to the
decision's frame timestamp. Compare `inWalkKick` and
`lastKickMs` with the referee's touch events to check for actual contact.

## License

This product includes software developed by B-Human (http://www.b-human.de).

The legacy Blue bundle includes this document, `LICENSE.bhuman` and the
[ONNX Runtime license](LICENSE.onnxruntime) together under `res/`. The
builder copies the B-Human license from `src/bhuman_motion/LICENSE.bhuman`
in the source repository. Review the terms for the original archive and
its components before redistribution.
