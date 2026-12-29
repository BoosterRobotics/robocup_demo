"""Small, bounded snapshots only. The optional recorder owns ROS image IO and Rerun."""

import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .diagnostics.rerun_snapshots import _debug, _metrics, _scene, _states, _world
from .diagnostics.rerun_snapshots import _jerseys as _jerseys


def _k1_config_path():
    source = Path(__file__).resolve().parents[2] / "motion/bhuman_motion/config/k1.yaml"
    if source.is_file():
        return source
    from ament_index_python.packages import PackageNotFoundError, get_package_share_directory

    try:
        return Path(get_package_share_directory("k1_reference_vision")) / "config/k1.yaml"
    except PackageNotFoundError:
        return None


def _settings():
    path = _k1_config_path()
    if path is not None and path.is_file():
        document = yaml.safe_load(path.read_text()) or {}
        if "rerunLog" in document:
            options = document["rerunLog"]
            if not isinstance(options, dict):
                raise ValueError(f"{path}: rerunLog must be a YAML mapping")
            for key in ("enable_tcp", "enable_file"):
                if not isinstance(options.get(key, False), bool):
                    raise ValueError(f"rerunLog.{key} must be true or false")
            return options

    # Support older deployments without a rerunLog section.
    address = os.getenv("PYSOCCER_RERUN_ADDR")
    if address is None:
        try:
            address = Path("/etc/soccer-python/rerun-address").read_text()
        except FileNotFoundError:
            address = ""
    return {"enable_tcp": bool(address.strip()), "server_ip": address.strip()}


def connect_rerun(info, logger, *, simulation=False):
    try:
        options = _settings()
        if not (options.get("enable_tcp") or options.get("enable_file")):
            return None
        for key, default in (
            ("visual_hz", 5),
            ("timeseries_hz", 5),
            ("debug_hz", 2),
            ("image_hz", 2),
            ("max_log_file_mins", 3),
        ):
            value = float(options.get(key, default))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"rerunLog.{key} must be finite and nonnegative")
            options[key] = value
        if simulation:
            options["image_hz"] = 0
        options.update(team=info.team_id, player=info.player_id, robot=info.robot_name)
        return RerunLive(options, logger, simulation=simulation)
    except Exception as exc:
        logger.warning(f"Could not enable Rerun: {exc}")
        return None


class RerunLive:
    """One nonblocking, message-oriented socket; never wait for the writer in a tick."""

    def __init__(self, options, logger, *, simulation=False):
        self._sim_time = 0.0 if simulation else None
        self.logger = logger
        self.periods = {
            k: 1 / options[k] for k in ("visual_hz", "timeseries_hz", "debug_hz") if options[k] > 0
        }
        self.next_sample = {}
        self.states = {}
        self.peak_ms = 0.0
        self.dropped = 0
        self.congested_until = 0.0
        self.failed = False
        self.socket, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.socket.setblocking(False)
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            RAYON_NUM_THREADS="1",
            PYTHONPATH=os.pathsep.join(sys.path),
        )
        with child:
            self.process = subprocess.Popen(
                [sys.executable, "-u", "-m", f"{__package__}.rerun_worker", json.dumps(options)],
                stdin=child,
                env=env,
                start_new_session=True,
            )

    def _now(self):
        return time.monotonic() if self._sim_time is None else self._sim_time

    def sample_due(self, key, *, consume=True):
        now = self._now()
        if key == "visual_hz" and now < self.congested_until:
            return False
        if self.failed or key not in self.periods or now < self.next_sample.get(key, 0.0):
            return False
        if consume:
            self.next_sample[key] = now + self.periods[key]
        return True

    def disable(self, exc):
        self.failed = True
        self.socket.close()
        self.logger.warning(f"Rerun logging disabled: {exc}")

    def _send(self, data):
        if self.failed:
            return False
        try:
            packet = json.dumps(data, separators=(",", ":"), default=str).encode()
            if len(packet) <= 65536:
                self.socket.send(packet)
                return True
        except BlockingIOError:
            # Let the recorder drain before constructing more field scenes.
            # Keep changes in decision/motion state and timing samples live.
            self.congested_until = self._now() + 1.0
        except OSError as exc:
            self.disable(exc)
        self.dropped += 1
        return False

    def record(self, ctx, store, player, tick_ms):
        if self.failed:
            return
        if self._sim_time is not None:
            if ctx.now < self._sim_time:
                self.next_sample.clear()
                self.congested_until = 0.0
            self._sim_time = ctx.now
        self.peak_ms = max(self.peak_ms, tick_ms)
        status = ctx.get("reference.status") or {}
        states = _states(ctx, store, player, status)
        changes = {k: v for k, v in states.items() if v != self.states.get(k)}
        data = {"time": ctx.now}
        if changes:
            data["events"] = changes
        if self.sample_due("timeseries_hz"):
            data["metrics"] = _metrics(ctx, status, self.peak_ms, self.dropped)
        if self.sample_due("debug_hz") or (
            "debug_hz" in self.periods
            and "decision" in changes
            and player.visual_kick_active
            and self._now() >= self.congested_until
        ):
            data["debug"] = _debug(ctx, status, store.five_player)
            session = getattr(store.five_player, "session", None)
            world = getattr(session, "world", None)
            if world and world.current and world.current.stamp == ctx.now:
                data["world"] = _world(world.current)
        if len(data) > 1 and self._send(data):
            self.states = states
            if "metrics" in data:
                self.peak_ms = 0.0

    def scene(self, ctx, navigation, roles, search, marks):
        self._send(dict(time=ctx.now, scene=_scene(ctx, navigation, roles, search, marks)))

    def close(self):
        self.socket.close()  # EOF after queued packets, including when the parent crashes.
        try:
            self.process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=0.5)
