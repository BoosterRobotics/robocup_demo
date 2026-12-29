"""Paired trials in the same Studio MuJoCo world with K1 motion and ONNX policies."""

import argparse
import json
import math
import multiprocessing
import sys
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, median

import mujoco as mj
import numpy as np

from scripts.internal.repo.test_duel import CONFIG, DuelTest, body
from src.framework.perception.bhuman_sim.bhuman_sim.controller import guard_values
from src.framework.perception.bhuman_sim.bhuman_sim.native import NativeCore
from src.framework.perception.brain.strategy import Session
from src.framework.perception.brain.strategy.match_frame import Action_kick
from src.framework.perception.brain.strategy.policy import load_policy


# Only the isolated strategy sees a physical frame. Both paths always send
# their decisions to the same simulation bridge. There is no robot transport.
def policy(mode):
    studio = load_policy(CONFIG, "studio")
    k1 = load_policy(CONFIG, "k1")
    if mode == "studio":
        return studio
    if mode == "stock":
        return k1
    if mode != "k1":
        raise ValueError(mode)
    return replace(
        k1,
        roll_deceleration=studio.roll_deceleration,
        pass_deceleration=studio.pass_deceleration,
        opening_deceleration=studio.opening_deceleration,
    )


def sensors(d):
    w, x, y, z = d.sensordata[:4]
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(np.clip(2 * (w * y - z * x), -1, 1)),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def init(scene_file, bridge):
    global core, model
    core = NativeCore(bridge, "motion/bhuman_motion/config/k1.yaml", "motion/bhuman_motion/models")
    model = mj.MjModel.from_binary_path(str(scene_file))
    # The first two free bases and their 22 serial joints follow the ball.
    if not (
        model.opt.timestep == 0.002
        and model.body(3).name == "ball"
        and model.body(20).name == "robot1_left_foot_link"
        and model.body(26).name == "robot1_right_foot_link"
        and model.body(27).name == "robot2_Trunk"
        and list(model.jnt_qposadr[[1, 24]]) == [7, 36]
        and model.actuator(0).name == "robot1_AAHead_yaw"
        and model.sensor(0).name == "robot1_orientation"
    ):
        raise ValueError("Expected the Studio 5v5 K1 serial model with a 2 ms physics step")
    model.opt.enableflags |= mj.mjtEnableBit.mjENBL_SLEEP
    model.tree_sleep_policy[3:] = mj.mjtSleepPolicy.mjSLEEP_INIT


def run(args):
    mode, case, bx, by, degrees, distance, dx, dy = args
    scene = DuelTest()
    scene.setUp()
    scene.session = Session(session=42, policy_override=policy(mode))
    yaw0 = math.radians(degrees)
    d = mj.MjData(model)
    d.qpos[:3] = [0.0, 0.0, 0.11]
    d.qpos[7:14] = [-2.0, 0.0, 0.552, 1.0, 0.0, 0.0, 0.0]
    mj.mj_forward(model, d)
    core.reset()
    last = None
    start = 0
    switches = jumps = detours = 0
    first = touch = fall = opponent = bump = None
    foot = None
    prevkick = executing = False
    initial = displacement = forward = active_touch = None
    elapsed_after = 0
    # 90 settling ticks, up to 150 ticks to reach the ball, then observe
    # another 200 ms of travel. One motion tick covers ten physics steps.
    for i in range(-90, 161):
        if i >= 150 and touch is None:
            break
        now = 10.0 + i * 0.02
        oy = by + dy if dy is not None else None
        if case == "closing" and i >= 0:
            oy = by + math.copysign(max(0.30, abs(dy) - 0.38 * i * 0.02), dy)
        if i == 0:
            # Apply the same rigid transform to a settled stance on both runs.
            turn = yaw0 - sensors(d)[2]
            q = np.zeros(4)
            mj.mju_mulQuat(q, np.array([math.cos(turn / 2), 0, 0, math.sin(turn / 2)]), d.qpos[10:14])
            d.qpos[10:14] = q
            d.qpos[7:9] = [bx - distance * math.cos(yaw0), by - distance * math.sin(yaw0)]
            d.qvel[6:8] = [
                math.cos(turn) * d.qvel[6] - math.sin(turn) * d.qvel[7],
                math.sin(turn) * d.qvel[6] + math.cos(turn) * d.qvel[7],
            ]
            d.qpos[:3] = [bx, by, 0.11]
            d.qvel[:6] = 0
            if dx is not None:
                d.qpos[36:43] = [bx + dx, oy, 0.552, 0.0, 0.0, 0.0, 1.0]
                d.qvel[34:62] = 0
            mj.mj_forward(model, d)
        rpy = sensors(d)
        core.observe(now, d.qpos[14:36], d.qvel[12:34], rpy, d.sensordata[4:7], False)
        if i == -90:
            core.start(now)
        kick = False
        if i >= 0:
            if d.qpos[9] < 0.35 or max(abs(x) for x in rpy[:2]) > 0.8:
                fall = round(i * 0.02, 3)
                break
            x, y = d.qpos[7:9]
            yaw = rpy[2]
            c, s = math.cos(yaw), math.sin(yaw)
            vx, vy = d.qvel[:2]
            scene.place(x, y, yaw, *d.qpos[:2], vx=vx, vy=vy, simulation=mode == "studio", age=0.01)
            obs = (
                []
                if dx is None
                else [
                    body(
                        bx + dx,
                        oy,
                        velocity=(0.0, -math.copysign(0.38, dy))
                        if case == "closing" and abs(oy - by) > 0.30
                        else (0.0, 0.0),
                    )
                ]
            )
            f = replace(
                scene.frame,
                now=now,
                ballEstimateTime=now,
                kicking=prevkick,
                visualAcknowledged=prevkick,
                visualExecuting=executing,
                requestNs=round((now - 0.02) * 1e9) if executing else 0,
                startNs=start if executing else 0,
                monotonicNs=round(now * 1e9),
            )
            if i == 0 and case == "receive":
                # Recreate the first free decision after a pass has settled.
                scene.session.incomingPass_.nearContactAt = now - .04
                scene.session.incomingPass_.flyingAt = now - 1.
            a = scene.session.step(f, obstacles=obs)
            cfg = scene.session.config
            assert cfg.physicalK1 == (mode != "studio") and cfg.studioTactics == (mode == "studio")
            kick = a.action == Action_kick
            if kick:
                core.ball(
                    [
                        f.rx,
                        f.ry,
                        c * vx + s * vy,
                        c * vy - s * vx,
                        math.remainder(a.kickHeading - yaw, math.tau),
                        a.speed,
                        now,
                        now,
                        now - f.age,
                        now + 0.15,
                        *core.snapshot()[:3],
                    ],
                    a.strong,
                    a.justHit,
                    a.avoidanceSide,
                    a.token,
                    round(now * 1e9),
                    False,
                    a.interceptSeconds,
                )
                guards = guard_values({"approach_constraint": asdict(a.approach)}) if a.approach else []
                if guards or a.arm_mask:
                    core.ball_guard(a.arm_mask, guards)
                if (
                    touch is None
                    and prevkick
                    and (
                        abs(math.remainder(a.kickHeading - last.kickHeading, math.tau)) >= math.pi / 6 - 1e-9
                        or abs(a.speed - last.speed) >= 0.6 - 1e-9
                    )
                ):
                    jumps += 1
                detours += bool(a.avoidanceSide and touch is None)
            else:
                core.ball()
            if i == 0:
                initial = (
                    a.skill,
                    round(math.degrees(math.remainder((a.kickHeading or 0) - yaw, math.tau)), 1),
                    a.avoidanceSide,
                )
            last = a
        out = np.array(core.step(now, 0.02, [0.0, 0.0, 0.0], kick, 0.45, 0.0))
        active = bool(out[94])
        if active and not executing:
            start = round(now * 1e9)
            if touch is None and first is None:
                first = round(i * 0.02, 3)
        if touch is None and executing and not active:
            switches += 1
        executing, prevkick = active, kick
        for j in range(10):
            d.ctrl[:22] = out[22:44] * (out[:22] - d.qpos[14:36]) - out[44:66] * d.qvel[12:34] + out[66:88]
            if dx is not None and i >= 0:
                # Hold one standing opponent at its measured position.
                d.qpos[36:43] = [bx + dx, oy, 0.552, 0.0, 0.0, 0.0, 1.0]
                d.qpos[43:65] = 0
                d.qvel[34:62] = 0
            mj.mj_step(model, d)
            if i < 0:
                continue
            t = round(0.02 * i + 0.002 * (j + 1), 3)
            if touch is not None:
                elapsed_after += 1
                if elapsed_after == 100:
                    displacement = round(math.hypot(d.qpos[0] - bx, d.qpos[1] - by), 4)
                    forward = round(d.qpos[0] - bx, 4)
                    break
                continue
            for g, h in d.contact.geom:
                u, v = sorted((model.geom_bodyid[g], model.geom_bodyid[h]))
                if u == 3 and 4 <= v < 27 and touch is None:
                    foot = model.body(v).name
                    touch = t
                    active_touch = active
                if u == 3 and 27 <= v < 50 and opponent is None:
                    opponent = t
                if 4 <= u < 27 and 27 <= v < 50 and bump is None:
                    bump = t
            if opponent is not None:
                break
        if elapsed_after >= 100 or opponent is not None:
            break
    return {
        "mode": mode,
        "case": case,
        "bx": bx,
        "by": by,
        "degrees": degrees,
        "distance": distance,
        "dx": dx,
        "dy": dy,
        "initial": initial,
        "first": first,
        "touch": touch,
        "foot": foot,
        "fall": fall,
        "opponent": opponent,
        "bump": bump,
        "active_touch": active_touch,
        "displacement": displacement,
        "forward": forward,
        "switches": switches,
        "jumps": jumps,
        "detours": detours,
    }


def trials(modes):
    for bx in (-4.0, -1.0, 1.0):
        for dist in (0.35, 0.55, 0.72):
            for sign in (-1, 1):
                for case, yaw, dx, dy in [
                    ("open", 0, None, None),
                    ("open", 50, None, None),
                    ("back", 110, None, None),
                    ("back", 150, None, None),
                    ("front", 0, 0.48, 0.04),
                    ("front", 40, 0.65, 0.08),
                    ("side", 65, 0.15, -0.65),
                    ("side", 80, 0.3, -0.60),
                    ("support", 65, -0.60, -0.30),
                    ("support", 50, -0.72, -0.15),
                    ("closing", 25, 0.62, -0.68),
                    ("closing", 75, 0.25, -0.85),
                ]:
                    for mode in modes:
                        yield (
                            mode,
                            case,
                            bx,
                            sign * 1.0,
                            sign * yaw,
                            dist,
                            dx,
                            sign * dy if dx is not None else None,
                        )


def first_touch_trials(modes):
    for sign in (-1, 1):
        for yaw in (70, 85, 100, 120):
            for dist in (.24, .34, .45, .55):
                for mode in modes:
                    yield mode, "receive", -.56, sign * 2.43, -sign * yaw, dist, None, None
        for yaw in (110, 130, 145, 160):
            for dist in (.30, .40, .55, .70):
                for mode in modes:
                    yield mode, "wing", -5.63, sign * 3.56, sign * yaw, dist, None, None


def active_foot(row):
    return bool(row["active_touch"] and row["foot"].endswith("foot_link") and row["touch"] <= 3.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("build/kick-accuracy-1215/studio.mjb"))
    parser.add_argument(
        "--bridge",
        type=Path,
        default=Path("build/studio-humble/install_motion_sim/lib/libbhuman_motion_sim.so"),
    )
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("stock", "studio", "k1"),
        default=["k1", "studio", "stock"],
        help="stock = K1, studio = Studio, k1 = K1 with Studio ball calibration",
    )
    parser.add_argument("--case", choices=sorted({a[1] for a in trials(["stock"])} | {"receive", "wing"}))
    args = parser.parse_args()
    if args.jobs < 1 or not args.scene.is_file() or not args.bridge.is_file():
        parser.error("Provide the Studio scene and native bridge, and use at least one worker")
    # Validate dependencies before starting workers so missing libraries fail once.
    init(args.scene, args.bridge)
    core.close()
    suite = first_touch_trials if args.case in ("receive", "wing") else trials
    jobs = [a for a in suite(args.modes) if not args.case or a[1] == args.case]
    groups = {mode: [] for mode in args.modes}
    with multiprocessing.get_context("fork").Pool(
        args.jobs, initializer=init, initargs=(args.scene, args.bridge)
    ) as pool:
        for result in pool.imap(run, jobs, chunksize=2):
            if result["bump"] == 0.002 or result["touch"] == 0.002:
                raise RuntimeError(f"Overlapping initial geometry: {result}")
            groups[result["mode"]].append(result)
            print(json.dumps(result), flush=True)
    for mode, rows in groups.items():
        times = [r["touch"] for r in rows if active_foot(r)]
        capped = mean(r["touch"] if active_foot(r) else 3.0 for r in rows)
        print(
            f"{mode} active foot {len(times)}/{len(rows)}, within 1 s {sum(t <= 1 for t in times)}, "
            f"median {median(times) if times else None}, capped mean {capped:.3f} s",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
