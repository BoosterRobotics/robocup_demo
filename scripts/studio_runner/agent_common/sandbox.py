#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


__all__ = [
    "SandboxError",
    "SandboxManager",
]

DEFAULT_BASE_DIR = Path("/run/football_team_runner")
CGROUP_ROOT = Path("/sys/fs/cgroup/football_team_runner")
HOST_BOOSTER_DATA_DIR = Path("/opt/booster/booster_agent_data")
HOST_BOOSTER_AGENTS_DIR = HOST_BOOSTER_DATA_DIR / "data/agents"
REQUIRED_COMMANDS = ("bash", "cp", "mount", "nsenter", "unshare")
SANDBOX_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

class SandboxError(RuntimeError):
    pass


@dataclass
class SandboxState:
    name: str
    sandbox_dir: str
    log_file: str
    cgroup_dir: str


class SandboxPaths:
    def __init__(self, base_dir: Path, name: str, cgroup_root: Path = CGROUP_ROOT):
        self.base_dir = base_dir
        self.name = name
        self.sandbox_dir = base_dir / name
        self.data_dir = self.sandbox_dir / "data"
        self.booster_data_dir = self.data_dir / "booster_agent_data"
        self.agent_tmp_dir = self.data_dir / "tmp/booster_agent"
        self.agent_log_dir = self.data_dir / "var/log/booster_agent"
        self.ready_file = self.data_dir / ".ready"
        self.state_file = self.sandbox_dir / "state.json"
        self.log_file = self.sandbox_dir / "sandbox.log"
        self.cgroup_dir = cgroup_root / name


def shell_join(args: Iterable[object]) -> str:
    return " ".join(shlex.quote(str(arg)) for arg in args)


def run(cmd: Sequence[object], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(part) for part in cmd],
        check=True,
        text=True,
        capture_output=capture,
    )


def require_root() -> None:
    if os.geteuid() != 0:
        raise SandboxError("this command must be run as root")


def require_commands() -> None:
    missing = [cmd for cmd in REQUIRED_COMMANDS if shutil.which(cmd) is None]
    if missing:
        raise SandboxError(f"missing required commands: {', '.join(missing)}")


def validate_name(name: str) -> None:
    if not name or any(not SANDBOX_NAME_RE.fullmatch(part) or part in (".", "..")
                       for part in name.split('/')):
        raise SandboxError(
            "invalid sandbox path; use relative directory names without dot segments"
        )


def ensure_cgroup_v2() -> None:
    if not (Path("/sys/fs/cgroup/cgroup.controllers").is_file()):
        raise SandboxError("cgroup v2 is required")


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def prepare_layout(paths: SandboxPaths) -> None:
    paths.booster_data_dir.mkdir(parents=True, exist_ok=True)
    (paths.data_dir / ".host_agents").mkdir(parents=True, exist_ok=True)
    (paths.booster_data_dir / "data").mkdir(parents=True, exist_ok=True)
    (paths.booster_data_dir / "data/agents").mkdir(parents=True, exist_ok=True)
    (paths.booster_data_dir / "data/agent_storage").mkdir(parents=True, exist_ok=True)
    paths.agent_tmp_dir.mkdir(parents=True, exist_ok=True)
    paths.agent_log_dir.mkdir(parents=True, exist_ok=True)
    if not HOST_BOOSTER_DATA_DIR.exists():
        return
    host_agent_storage_dir = HOST_BOOSTER_DATA_DIR / "data/agent_storage"
    if host_agent_storage_dir.exists():
        run(["cp", "-a", f"{host_agent_storage_dir}/.", paths.booster_data_dir / "data/agent_storage"])


def build_bootstrap_script(
    paths: SandboxPaths,
    agents_dir: Path = HOST_BOOSTER_AGENTS_DIR,
) -> str:
    return "\n".join(
        [
            "set -euo pipefail",
            "mount --make-rprivate /",
            "mkdir -p /tmp/booster_agent",
            "mkdir -p /opt/booster/booster_agent_data",
            "mkdir -p /var/log/booster_agent",
            "mount --bind "
            + f"{shlex.quote(str(agents_dir))} {shlex.quote(str(paths.data_dir / '.host_agents'))}",
            "mount -o remount,bind,ro "
            + shlex.quote(str(paths.data_dir / ".host_agents")),
            # Preserve sources before the private booster_agent_data mount hides
            # installations, logs and state stored below that directory.
            "mount --bind "
            + f"{shlex.quote(str(paths.agent_log_dir))} /var/log/booster_agent",
            f"mount --bind {shlex.quote(str(paths.agent_tmp_dir))} /tmp/booster_agent",
            "mount --bind "
            + f"{shlex.quote(str(paths.booster_data_dir))} /opt/booster/booster_agent_data",
            "mount --bind "
            + f"{shlex.quote(str(paths.data_dir / '.host_agents'))} /opt/booster/booster_agent_data/data/agents",
            "mount -o remount,bind,ro /opt/booster/booster_agent_data/data/agents",
            f"touch {shlex.quote(str(paths.ready_file))}",
            "exec /bin/bash -lc \"trap 'exit 0' TERM INT; exec /bin/sleep infinity\"",
        ]
    )


def load_state(base_dir: Path, name: str, cgroup_root: Path = CGROUP_ROOT) -> SandboxState:
    paths = SandboxPaths(base_dir, name, cgroup_root)
    if not paths.state_file.is_file():
        raise SandboxError(f"sandbox {name!r} does not exist")
    return state_from_dict(json.loads(paths.state_file.read_text()))


def state_from_dict(data: dict[str, object]) -> SandboxState:
    return SandboxState(
        name=str(data["name"]),
        sandbox_dir=str(data["sandbox_dir"]),
        log_file=str(data["log_file"]),
        cgroup_dir=str(data["cgroup_dir"]),
    )


def write_state(paths: SandboxPaths, state: SandboxState) -> None:
    paths.state_file.write_text(json.dumps(asdict(state), indent=2) + "\n")


def remove_sandbox_dir(paths: SandboxPaths) -> None:
    if paths.sandbox_dir.exists():
        shutil.rmtree(paths.sandbox_dir)


def remove_cgroup_dir(cgroup_dir: Path) -> None:
    if cgroup_dir.exists():
        try:
            cgroup_dir.rmdir()
        except OSError as exc:
            raise SandboxError(f"failed to remove cgroup {cgroup_dir}: {exc}") from exc


def list_cgroup_pids(cgroup_dir: Path) -> list[int]:
    procs_file = cgroup_dir / "cgroup.procs"
    if not procs_file.is_file():
        return []
    pids: list[int] = []
    for line in procs_file.read_text().splitlines():
        line = line.strip()
        if line:
            pids.append(int(line))
    return pids


def kill_cgroup(cgroup_dir: Path) -> None:
    kill_file = cgroup_dir / "cgroup.kill"
    if not kill_file.is_file():
        raise SandboxError(f"cgroup.kill is required: {kill_file}")
    pids = list_cgroup_pids(cgroup_dir)
    print(f"[SANDBOX] kill cgroup {cgroup_dir} pids={pids}", flush=True)
    kill_file.write_text("1\n")


def cgroup_has_processes(cgroup_dir: Path) -> bool:
    return bool(list_cgroup_pids(cgroup_dir))


def pick_cgroup_pid(cgroup_dir: Path) -> int | None:
    for pid in list_cgroup_pids(cgroup_dir):
        if pid_alive(pid):
            return pid
    return None


def wait_cgroup_empty(cgroup_dir: Path, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not cgroup_has_processes(cgroup_dir):
            return True
        time.sleep(0.1)
    return not cgroup_has_processes(cgroup_dir)


def wait_path(path: Path, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            return True
        time.sleep(0.1)
    return path.exists()


class SandboxManager:
    def __init__(self, base_dir: Path = DEFAULT_BASE_DIR, *, cgroup_root: Path = CGROUP_ROOT):
        self.base_dir = base_dir.resolve()
        self.cgroup_root = cgroup_root
        self._children: dict[str, list[subprocess.Popen]] = {}

    def create(
        self, name: str, *, agents_dir: Path = HOST_BOOSTER_AGENTS_DIR,
        detached: bool = True,
    ) -> None:
        require_root()
        require_commands()
        ensure_cgroup_v2()
        validate_name(name)

        paths = SandboxPaths(self.base_dir, name, self.cgroup_root)
        if paths.sandbox_dir.exists():
            raise SandboxError(f"sandbox {name!r} already exists")

        prepare_layout(paths)
        paths.cgroup_dir.mkdir(parents=True, exist_ok=False)

        bootstrap = build_bootstrap_script(paths, agents_dir)
        wrapper = "\n".join(
            [
                "set -euo pipefail",
                f"echo $$ > {shlex.quote(str(paths.cgroup_dir / 'cgroup.procs'))}",
                "exec "
                + shell_join(["unshare", "--mount", "bash", "-lc", bootstrap]),
            ]
        )

        log_fd = open(paths.log_file, "ab", buffering=0)
        proc: subprocess.Popen[bytes] | None = None
        try:
            proc = subprocess.Popen(
                ["bash", "-lc", wrapper],
                stdout=log_fd,
                stderr=log_fd,
                stdin=subprocess.DEVNULL if detached else None,
                start_new_session=detached,
            )
            deadline = time.time() + 5.0
            while time.time() < deadline:
                if pid_alive(proc.pid):
                    break
                time.sleep(0.1)
            if not pid_alive(proc.pid):
                raise SandboxError(
                    f"failed to start sandbox {name!r}, check {paths.log_file}"
                )
            if not wait_path(paths.ready_file, 5.0):
                raise SandboxError(
                    f"failed to initialize sandbox {name!r}, check {paths.log_file}"
                )

            state = SandboxState(
                name=name,
                sandbox_dir=str(paths.sandbox_dir),
                log_file=str(paths.log_file),
                cgroup_dir=str(paths.cgroup_dir),
            )
            write_state(paths, state)
            self._children.setdefault(name, []).append(proc)
            return
        except Exception:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
            if paths.cgroup_dir.exists():
                kill_cgroup(paths.cgroup_dir)
                try:
                    remove_cgroup_dir(paths.cgroup_dir)
                except SandboxError:
                    pass
            remove_sandbox_dir(paths)
            raise
        finally:
            log_fd.close()

    def destroy(self, name: str) -> None:
        require_root()
        validate_name(name)
        paths = SandboxPaths(self.base_dir, name, self.cgroup_root)
        cgroup_dir = paths.cgroup_dir

        try:
            if not paths.sandbox_dir.exists() and not cgroup_dir.exists():
                raise SandboxError(f"sandbox {name!r} does not exist")

            if cgroup_dir.exists():
                kill_cgroup(cgroup_dir)
                wait_cgroup_empty(cgroup_dir, 5.0)
                wait_cgroup_empty(cgroup_dir, 1.0)

            if cgroup_dir.exists():
                remove_cgroup_dir(cgroup_dir)
        finally:
            # Reap owned children even if cgroup cleanup failed. Stop every
            # child before waiting so one slow exit cannot delay the others.
            children = self._children.pop(name, [])
            for child in children:
                if child.poll() is None:
                    child.kill()
            for child in children:
                child.wait(timeout=2)

    def exec_async(self, name: str, command: Sequence[str], *, detached: bool = False) -> subprocess.Popen[bytes]:
        """Return the supervisor handle; destroy() owns child cleanup and reaping."""
        if not command:
            raise SandboxError("exec_background requires a command")
        require_root()
        validate_name(name)
        state = load_state(self.base_dir, name, self.cgroup_root)
        cgroup_dir = Path(state.cgroup_dir)
        leader_pid = pick_cgroup_pid(cgroup_dir)
        if leader_pid is None:
            raise SandboxError(f"sandbox {name!r} is not running")
        wrapper = "\n".join(
            [
                "set -euo pipefail",
                f"echo $$ > {shlex.quote(str(cgroup_dir / 'cgroup.procs'))}",
                "exec " + shell_join(["nsenter", "-t", leader_pid, "-m", "--", *command]),
            ]
        )
        log_fd = open(state.log_file, "ab", buffering=0)
        try:
            proc = subprocess.Popen(
                ["bash", "-lc", wrapper],
                stdout=log_fd,
                stderr=log_fd,
                stdin=subprocess.DEVNULL if detached else None,
                start_new_session=detached,
            )
        finally:
            log_fd.close()
        self._children.setdefault(name, []).append(proc)
        return proc
