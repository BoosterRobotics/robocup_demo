"""Agent package metadata, environment and lifecycle IPC shared by runners."""
from __future__ import annotations

import fcntl
import json
import os
import platform
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable


FASTDDS_PROFILE = Path("/opt/booster/BoosterRos2/fastdds_profile.xml")
AGENT_ROOT = Path("/opt/booster/booster_agent_data/data/agents/extract")
AGENT_UDS_DIR = Path("/tmp/booster_agent/uds")
FLOCK_PATH = Path("/tmp/booster_agent/run.lock")
AGENT_STATE_UDS_PATH = AGENT_UDS_DIR / "global_agent_state.uds"
AGENT_ACTIVE_MARKER = Path("/tmp/booster_agent/agent-active")
LEGACY_PROTOCOL_MODULE = Path("/opt/booster/BoosterAgent/install/booster_agent_framework_protocol")
AGENT_MANAGER_API_LEVEL = 131
START_TIME = time.monotonic()
U32_FORMAT = "<I" if struct.pack("=I", 1) == struct.pack("<I", 1) else ">I"
CDR_U32_FORMAT = "<I"


def log_prefix(level: str) -> str:
    elapsed = time.monotonic() - START_TIME
    return f"[{elapsed:06.1f}s/{level}/SUPERVISOR]"


def info(message: str) -> None:
    print(f"{log_prefix('INFO')} {message}", flush=True)


def error(message: str) -> None:
    print(f"{log_prefix('ERROR')} {message}", file=sys.stderr, flush=True)


def append_env_path(env: dict[str, str], key: str, value: Path | str) -> None:
    value_str = str(value)
    if not Path(value_str).exists():
        return
    current = env.get(key, "")
    env[key] = f"{value_str}:{current}" if current else value_str


def load_agent_meta(
    agent_id: str,
    agent_dir: Path | None = None,
) -> tuple[Path, str, str, str]:
    if not agent_id or agent_id in {".", ".."} or not re.fullmatch(
        r"[A-Za-z0-9_.-]+", agent_id
    ):
        raise RuntimeError(f"invalid agent id: {agent_id!r}")

    if agent_dir is None:
        agent_dir = AGENT_ROOT / agent_id
    meta_file = agent_dir / "agent.json"
    if not meta_file.is_file():
        raise RuntimeError(f"agent.json not found: {meta_file}")

    data = json.loads(meta_file.read_text())
    if not isinstance(data, dict) or data.get("id") != agent_id:
        raise RuntimeError(
            f"agent id mismatch for {meta_file}: expected {agent_id!r}"
        )
    ros2 = data.get("ros2")
    if not isinstance(ros2, dict):
        raise RuntimeError(f"ros2 config missing in {meta_file}")
    return agent_dir, agent_id, ros2["package_name"], ros2["launch_file"]


def build_agent_env(agent_id: str, agent_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "FASTRTPS_DEFAULT_PROFILES_FILE": str(FASTDDS_PROFILE),
            "RCUTILS_COLORIZED_OUTPUT": "0",
            "RCUTILS_LOGGING_USE_STDOUT": "0",
            "ROS_LOG_DIR": f"/tmp/booster_agent/{agent_id}/ros_logs",
            "IMAGE_LOAD_PATH": str(agent_dir),
            "DEBUG_MODE": "0",
        }
    )

    image_agent_dir = agent_dir / "agent"
    for child in sorted(image_agent_dir.iterdir()) if image_agent_dir.is_dir() else []:
        if not child.is_dir():
            continue
        append_env_path(env, "AMENT_PREFIX_PATH", child)
        append_env_path(env, "PYTHONPATH", child / "lib/python3.10/site-packages")
        append_env_path(env, "PYTHONPATH", child / "local/lib/python3.10/dist-packages")
        append_env_path(env, "LD_LIBRARY_PATH", child / "lib")

    arch = platform.machine()
    if arch == "x86_64":
        append_env_path(env, "PYTHONPATH", agent_dir / "libs/python-x86_64")
        append_env_path(env, "AMENT_PREFIX_PATH", agent_dir / "libs/ros2-x86_64")
        append_env_path(env, "PYTHONPATH", agent_dir / "libs/ros2-x86_64/lib/python3.10/site-packages")
        append_env_path(env, "PYTHONPATH", agent_dir / "libs/ros2-x86_64/local/lib/python3.10/dist-packages")
        append_env_path(env, "LD_LIBRARY_PATH", agent_dir / "libs/ros2-x86_64/lib")
    elif arch == "aarch64":
        append_env_path(env, "PYTHONPATH", agent_dir / "libs/python-aarch64")
        append_env_path(env, "AMENT_PREFIX_PATH", agent_dir / "libs/ros2-aarch64")
        append_env_path(env, "PYTHONPATH", agent_dir / "libs/ros2-aarch64/lib/python3.10/site-packages")
        append_env_path(env, "PYTHONPATH", agent_dir / "libs/ros2-aarch64/local/lib/python3.10/dist-packages")
        append_env_path(env, "LD_LIBRARY_PATH", agent_dir / "libs/ros2-aarch64/lib")

    return env


def build_log_file(agent_id: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(f"/var/log/booster_agent/{agent_id}/start_{ts}.log")


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = sock.recv(size - len(chunks))
        if not chunk:
            raise RuntimeError("uds connection closed")
        chunks.extend(chunk)
    return bytes(chunks)


def send_packet(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack(U32_FORMAT, len(payload)) + payload)


def recv_packet(sock: socket.socket) -> bytes:
    size = struct.unpack(U32_FORMAT, recv_exact(sock, 4))[0]
    return recv_exact(sock, size)


def cdr_padding(offset: int) -> int:
    return (-offset) & 3


def cdr_encode_strings(*values: str) -> bytes:
    chunks: list[bytes] = []
    offset = 0
    for value in values:
        pad = cdr_padding(offset)
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        raw = value.encode("utf-8") + b"\x00"
        chunks.append(struct.pack(CDR_U32_FORMAT, len(raw)))
        chunks.append(raw)
        offset += 4 + len(raw)
    return b"".join(chunks)


def cdr_decode_strings(payload: bytes, count: int) -> list[str]:
    values: list[str] = []
    offset = 0
    size = len(payload)
    for _ in range(count):
        pad = cdr_padding(offset)
        if offset + pad + 4 > size:
            raise RuntimeError("invalid cdr payload")
        offset += pad
        string_size = struct.unpack(CDR_U32_FORMAT, payload[offset : offset + 4])[0]
        offset += 4
        if string_size == 0 or offset + string_size > size:
            raise RuntimeError("invalid cdr string size")
        raw = payload[offset : offset + string_size]
        offset += string_size
        if raw[-1] != 0:
            raise RuntimeError("invalid cdr string terminator")
        values.append(raw[:-1].decode("utf-8"))
    return values


def pb_varint(value: int) -> bytes:
    if value < 0:
        raise RuntimeError("negative protobuf varint is not supported")
    chunks = bytearray()
    while value >= 0x80:
        chunks.append((value & 0x7F) | 0x80)
        value >>= 7
    chunks.append(value)
    return bytes(chunks)


def pb_read_varint(payload: bytes, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while offset < len(payload):
        byte = payload[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, offset
        shift += 7
        if shift >= 64:
            raise RuntimeError("protobuf varint too long")
    raise RuntimeError("truncated protobuf varint")


def pb_field(field_number: int, value: int | bytes) -> bytes:
    wire_type = 2 if isinstance(value, bytes) else 0
    encoded = value if isinstance(value, bytes) else pb_varint(value)
    if wire_type == 2:
        encoded = pb_varint(len(encoded)) + encoded
    return pb_varint((field_number << 3) | wire_type) + encoded


def pb_fields(payload: bytes):
    offset = 0
    size = len(payload)
    while offset < size:
        key, offset = pb_read_varint(payload, offset)
        field_number = key >> 3
        wire_type = key & 0x07
        if field_number == 0:
            raise RuntimeError("invalid protobuf field number")
        if wire_type == 0:
            value, offset = pb_read_varint(payload, offset)
        elif wire_type == 2:
            length, offset = pb_read_varint(payload, offset)
            if offset + length > size:
                raise RuntimeError("truncated protobuf bytes field")
            value = payload[offset : offset + length]
            offset += length
        elif wire_type in (1, 5):
            length = 8 if wire_type == 1 else 4
            if offset + length > size:
                raise RuntimeError("truncated protobuf fixed field")
            value = payload[offset : offset + length]
            offset += length
        else:
            raise RuntimeError(f"unsupported protobuf wire type: {wire_type}")
        yield field_number, value


class AgentIpcCodec:
    state_names = {
        0: "Unknown",
        1: "Uninitialized",
        2: "Inactive",
        3: "Active",
        4: "Finalized",
    }

    def __init__(self, legacy: bool) -> None:
        self.legacy = legacy
        self.name = "legacy-cdr-json" if legacy else "protobuf"

    def build_activate_request(self) -> bytes:
        if self.legacy:
            request = {
                "request": "agent_management",
                "agent_manager_api_level": AGENT_MANAGER_API_LEVEL,
                "params": {"operation": "lifecycle_activate"},
            }
            return cdr_encode_strings(json.dumps(request, ensure_ascii=False))

        header = pb_field(3, AGENT_MANAGER_API_LEVEL)
        agent_management = pb_field(1, 1)
        return pb_field(1, header) + pb_field(4, agent_management)

    def parse_response(self, payload: bytes) -> dict[str, object]:
        if self.legacy:
            [body] = cdr_decode_strings(payload, 1)
            return json.loads(body)

        status_code = 0
        error_message = ""
        header = next(
            (value for field, value in pb_fields(payload)
             if field == 1 and isinstance(value, bytes)),
            None,
        )
        for field, value in pb_fields(header or b""):
            if field == 3 and isinstance(value, int):
                status_code = value
            elif field == 4 and isinstance(value, bytes):
                error_message = value.decode("utf-8", "replace")
        return {"status_code": status_code, "error_message": error_message}

    def parse_state_event(self, payload: bytes) -> tuple[str | None, str | None]:
        if self.legacy:
            _, body = cdr_decode_strings(payload, 2)
            state = json.loads(body)
            event = state.get("event")
            body = state.get("body")
            if event == "agent_state_transition" and isinstance(body, dict):
                return event, body.get("to")
            return event, None

        transition = next(
            (value for field, value in pb_fields(payload)
             if field == 10 and isinstance(value, bytes)),
            None,
        )
        for field, value in pb_fields(transition or b""):
            if field == 2 and isinstance(value, int):
                return "agent_state_transition", self.state_names.get(value, f"Unknown({value})")
        return "protobuf_agent_event", None


def make_agent_ipc_codec() -> AgentIpcCodec:
    return AgentIpcCodec(LEGACY_PROTOCOL_MODULE.exists())


def ensure_uds_dir() -> None:
    AGENT_UDS_DIR.mkdir(parents=True, exist_ok=True)


def acquire_run_flock():
    FLOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fp = FLOCK_PATH.open("a+")
    fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fp


class AgentServiceClient:
    def __init__(self, agent_id: str, codec: AgentIpcCodec) -> None:
        self.agent_uds_path = AGENT_UDS_DIR / f"{agent_id}_general.uds"
        self.codec = codec
        self.sock: socket.socket | None = None
        self.lock = threading.Lock()

    def close(self) -> None:
        if self.sock is None:
            return
        try:
            self.sock.close()
        finally:
            self.sock = None

    def request_activate(self) -> dict[str, object]:
        response = self.request(self.codec.build_activate_request())
        return self.codec.parse_response(response)

    def connect(self) -> socket.socket:
        if self.sock is not None:
            return self.sock
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(str(self.agent_uds_path))
        self.sock = sock
        return sock

    def request(self, payload: bytes) -> bytes:
        with self.lock:
            return self.request_locked(payload)

    def request_locked(self, payload: bytes) -> bytes:
        sock = self.connect()
        try:
            send_packet(sock, payload)
            return recv_packet(sock)
        except Exception:
            self.close()
            sock = self.connect()
            send_packet(sock, payload)
            return recv_packet(sock)


class AgentStateServer:
    def __init__(self, codec: AgentIpcCodec) -> None:
        self.codec = codec
        self.thread = threading.Thread(
            target=self.serve,
            name="agent-state-uds",
            daemon=True,
        )
        self.stop_event = threading.Event()
        self.listen_sock: socket.socket | None = None
        self.cond = threading.Condition()
        self.state = ""

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.stop_event.set()
        if self.listen_sock is None:
            return
        try:
            self.listen_sock.close()
        except OSError:
            pass

    def serve(self) -> None:
        ensure_uds_dir()
        AGENT_STATE_UDS_PATH.unlink(missing_ok=True)

        listen_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listen_sock = listen_sock
        try:
            listen_sock.bind(str(AGENT_STATE_UDS_PATH))
            listen_sock.listen(1)
            conn, _ = listen_sock.accept()
            info("agent_state uds server connected")
            with conn:
                while not self.stop_event.is_set():
                    payload = recv_packet(conn)
                    event, new_state = self.codec.parse_state_event(payload)
                    if new_state is not None:
                        info(f"recv agent_state_change: {self.state}=>{new_state}")
                        with self.cond:
                            self.state = new_state
                            self.cond.notify_all()
                    else:
                        info(f"recv agent_event: {event}")
        except Exception as exc:
            error(f"agent_state uds server failed: {exc}")
        finally:
            try:
                listen_sock.close()
            except OSError:
                pass
            try:
                AGENT_STATE_UDS_PATH.unlink()
            except FileNotFoundError:
                pass

    def wait_state(self, expected: str, timeout: float, is_alive: Callable[[], bool]) -> bool:
        deadline = time.monotonic() + timeout
        with self.cond:
            while self.state != expected:
                if not is_alive():
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self.cond.wait(timeout=min(0.1, remaining))
            return True


def log_wait_state_failure(proc: subprocess.Popen[bytes], expected_state: str) -> None:
    rc = proc.poll()
    if rc is None:
        error(f"wait agent {expected_state.lower()} timeout")
    else:
        error(f"agent exited before {expected_state.lower()}: {rc}")


def run_agent_control(
    cli: AgentServiceClient,
    stat: AgentStateServer,
    proc: subprocess.Popen,
    timeout: float,
) -> bool:
    # Both lifecycle states share the caller's startup budget.
    deadline = time.monotonic() + timeout
    is_alive = lambda: proc.poll() is None
    if not stat.wait_state("Inactive", max(0.0, deadline - time.monotonic()), is_alive):
        log_wait_state_failure(proc, "Inactive")
        return False

    response = cli.request_activate()
    status_code = response.get("status_code", 0)
    if status_code != 0:
        error(f"activate request failed: status_code={status_code} error={response.get('error_message', '')}")
        return False

    if not stat.wait_state("Active", max(0.0, deadline - time.monotonic()), is_alive):
        log_wait_state_failure(proc, "Active")
        return False

    return True
