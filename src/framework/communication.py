"""Exchange team reports on UDP port 10000 + team_id. Five-player teams send RDT4 by default or RDT5 by
configuration. Receivers also understand RDT3, Demo v9 and legacy v10 envelopes.
"""

from __future__ import annotations

import select
import socket
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .logging import get_logger

if TYPE_CHECKING:
    from .context import Context

_MAGIC = b"SC"
PROTOCOL_VERSION = 9
_PACKET = struct.Struct("!2sBBBBB4f")
_AVAILABLE, _BALL_VALID = 1, 2
_MAX_BALL_FRAME_AGE_SEC = 0.5  # Do not advertise older images as new sightings.


@dataclass
class TeammateState:
    """Local receipt stamps use ROS simulation time in Studio, wall and monotonic time on K1."""

    player_id: int = 0
    team_id: int = 0
    received_at: float = 0.0
    available: bool = False
    role: int = 6
    pose_x: float = 0.0
    pose_y: float = 0.0
    ball_valid: bool = False
    ball_field_x: float = 0.0
    ball_field_y: float = 0.0

    tactics_packet: bytes = b""
    received_monotonic_ns: int = 0

    def encode(self) -> bytes:
        if self.tactics_packet:
            # Reference robots expect the RDT header at offset zero.
            return self.tactics_packet
        flags = (_AVAILABLE if self.available else 0) | (
            _BALL_VALID if self.ball_valid else 0
        )
        return _PACKET.pack(
            _MAGIC,
            10 if self.tactics_packet else PROTOCOL_VERSION,
            self.player_id & 0xFF,
            self.team_id & 0xFF,
            flags,
            self.role,
            self.pose_x,
            self.pose_y,
            self.ball_field_x,
            self.ball_field_y,
        ) + self.tactics_packet

    @staticmethod
    def decode(data: bytes, *, sim_time_ns: int | None = None) -> TeammateState:
        """Reject incompatible layouts before interpreting player and ball positions."""
        if data[:3] == b"RDT":
            from .perception.brain.strategy.utils import team_radio
            report = team_radio.Snapshot()
            if not team_radio.decode(data, len(data), report):
                raise ValueError("invalid reference tactical snapshot")
            if not 1 <= report.player <= 5 or report.intent.offerTo > 5:
                raise ValueError("invalid reference player identity")
            return TeammateState(
                player_id=report.player, team_id=report.team,
                received_at=time.time() if sim_time_ns is None else sim_time_ns / 1e9,
                received_monotonic_ns=time.monotonic_ns() if sim_time_ns is None else sim_time_ns,
                available=report.alive, role=3 if report.keeper else 0 if report.active else 1,
                pose_x=report.pose.x, pose_y=report.pose.y,
                ball_valid=report.ballSeen, ball_field_x=report.ball.x,
                ball_field_y=report.ball.y, tactics_packet=bytes(data))
        if len(data) not in (_PACKET.size, _PACKET.size + 51, _PACKET.size + 57):
            raise ValueError(f"invalid packet size: {len(data)}, expected {_PACKET.size}")
        magic, version, player_id, team_id, flags, role, x, y, bx, by = _PACKET.unpack_from(data)
        tactics = data[_PACKET.size:]
        if tactics and (tactics[:4] != (b"RDT\x04" if len(tactics) == 57 else b"RDT\x03") or tactics[12:14] != bytes((team_id, player_id))):
            raise ValueError("invalid tactical snapshot identity")
        if tactics:
            report = TeammateState.decode(tactics, sim_time_ns=sim_time_ns)
            if (report.player_id, report.team_id) != (player_id, team_id):
                raise ValueError("invalid tactical snapshot identity")
        if magic != _MAGIC:
            raise ValueError(f"invalid magic: {magic!r}")
        if version != (10 if tactics else PROTOCOL_VERSION):
            raise ValueError(
                f"protocol version mismatch: got {version}, expected {PROTOCOL_VERSION}"
            )
        if tactics:
            return report
        return TeammateState(
            player_id=player_id,
            team_id=team_id,
            received_at=time.time() if sim_time_ns is None else sim_time_ns / 1e9,
            received_monotonic_ns=time.monotonic_ns() if sim_time_ns is None else sim_time_ns,
            available=bool(flags & _AVAILABLE),
            role=role,
            ball_valid=bool(flags & _BALL_VALID),
            tactics_packet=tactics,
            pose_x=x,
            pose_y=y,
            ball_field_x=bx,
            ball_field_y=by,
        )


_BROADCAST_ADDR = "255.255.255.255"
_RECV_TIMEOUT_SEC = 0.5  # Bound select latency so stop() can wake the receive loop.


class TeammateCommService:
    """Own the UDP socket and provide thread-safe broadcasts and snapshots. Call start() before use and
    stop() on shutdown.
    """

    def __init__(
        self,
        player_id: int,
        team_id: int,
        broadcast_rate_hz: float = 2.0,
        stale_timeout_sec: float = 2.0,
        enabled: bool = True,
        logger=None,
        link_stats=None,
        sim_clock_ns: Callable[[], int] | None = None,
    ) -> None:
        """Configure the service without opening a socket. The team selects the port and the player number
        filters loopback. broadcast_rate_hz limits sends; stale_timeout_sec limits snapshot retention.
        """
        self._player_id = player_id
        self._team_id = team_id
        self._port = 10000 + team_id
        self._min_interval = 1.0 / broadcast_rate_hz
        self._stale_timeout = stale_timeout_sec
        self._five_player_match = False
        self._enabled = enabled
        self._logger = get_logger(__name__, logger)
        self._link_stats = link_stats
        self._sim_clock_ns = sim_clock_ns
        self._last_sim_ns = None

        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._teammates: dict[int, TeammateState] = {}
        self._sequences = {}
        self._stop_event = threading.Event()
        self._recv_thread: threading.Thread | None = None
        self._last_send_time = -float("inf")
        self._radio_budget = None
        self._receive_count = 0
        self._last_team_packet = -float("inf")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Open the socket and start a single receiver. Repeated calls are safe."""
        if self._recv_thread is not None:
            return
        self._stop_event.clear()
        try:
            self._sock = self._create_socket()
        except OSError:
            self._logger.exception(
                "Could not start teammate communication: player_id=%d team_id=%d port=%d",
                self._player_id,
                self._team_id,
                self._port,
            )
            raise
        thread = threading.Thread(
            target=self._recv_loop,
            name=f"teammate_comm_recv_p{self._player_id}",
            daemon=True,
        )
        try:
            thread.start()
        except Exception:
            self._sock.close()
            self._sock = None
            raise
        self._recv_thread = thread
        self._logger.info(
            "TeammateCommService started: player_id=%d team_id=%d port=%d",
            self._player_id,
            self._team_id,
            self._port,
        )

    def stop(self) -> None:
        """Signal the receiver to stop and close the socket."""
        self._stop_event.set()
        # Allow up to 0.5 s for select. Retire the old reader before replacing its socket.
        if self._recv_thread is not None:
            self._recv_thread.join(timeout=2.0)
            if self._recv_thread.is_alive():
                raise RuntimeError("Teammate receiver did not stop")
            self._recv_thread = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        with self._lock:
            self._teammates.clear()
        self._logger.info("TeammateCommService stopped.")

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable communication. Disabling clears cached reports."""
        with self._lock:
            self._enabled = enabled
            if not enabled:
                # Empty the live view, not the replay filter. Re-enabling a
                # receiver does not start a new session on a teammate.
                self._teammates.clear()
        self._logger.info("TeammateCommService enabled=%s", enabled)

    def reinit(self, player_id: int, team_id: int) -> None:
        """Restart the receiver with a new identity. Player changes affect loopback filtering; team changes
        affect the port.
        """
        self._logger.info(
            "TeammateCommService reinit: player_id %d->%d, team_id %d->%d (port %d->%d)",
            self._player_id,
            player_id,
            self._team_id,
            team_id,
            self._port,
            10000 + team_id,
        )
        self.stop()
        self._player_id = player_id
        self._team_id = team_id
        self._port = 10000 + team_id
        self._last_send_time = -float("inf")
        self._radio_budget = None
        self._receive_count = 0
        self._last_team_packet = -float("inf")
        with self._lock:
            self._teammates.clear()
            self._sequences.clear()
        if self._enabled:
            self.start()

    # ------------------------------------------------------------------
    # Transmission
    # ------------------------------------------------------------------

    def _simulation_time_locked(self) -> int | None:
        # Sample inside the lock so a delayed receive thread cannot look like a rewind.
        if self._sim_clock_ns is None:
            return None
        ns = self._sim_clock_ns()
        if self._last_sim_ns is not None and ns < self._last_sim_ns:
            self._teammates.clear()
            self._sequences.clear()
            self._last_send_time = self._last_team_packet = -float("inf")
            self._radio_budget = None
            self._receive_count = 0
        self._last_sim_ns = ns
        return ns

    def send(self, state: TeammateState) -> bool:
        """Send local state without blocking. Skip disabled or rate-limited broadcasts."""
        if not self._enabled:
            return False

        if self._sim_clock_ns is None:
            now = time.monotonic()
        else:
            with self._lock:
                ns = self._simulation_time_locked()
                if not ns:
                    return False
                now = ns / 1e9
        return self._send_at(state, now)

    def _send_at(self, state: TeammateState, now: float) -> bool:
        # The v20 policy has already checked team spacing, budget and its
        # 160 ms per-player limit. The fixed v9 rate would suppress pass events.
        interval = .16 if state.tactics_packet and self._radio_budget is not None else self._min_interval
        elapsed = now - self._last_send_time
        if self._sim_clock_ns is not None:
            elapsed = round(elapsed, 9)  # Preserve an exact interval at ROS nanosecond resolution.
        if elapsed < interval:
            return False

        if self._sock is None:
            if self._link_stats:
                self._link_stats.emit("team_tx", False)
            return False

        try:
            data = state.encode()
            self._sock.sendto(data, (_BROADCAST_ADDR, self._port))
            self._last_send_time = now
            if self._link_stats:
                self._link_stats.team("team_tx", state.tactics_packet)
            return True
        except OSError as e:
            if self._link_stats:
                self._link_stats.emit("team_tx", False)
            self._logger.warning("send failed: %s", e)
            return False

    def publish_context(self, ctx: Context, *, role: int, is_fallen: bool, tactics_packet: bytes = b"") -> bool:
        """Send pose and eligibility. Only fresh local sightings can guide another player's search."""
        pose, ball = ctx.self_pose, ctx.ball
        if ctx.game is not None:
            self._five_player_match = ctx.game.players_per_team == 5
        five = self._five_player_match
        if five and (not tactics_packet or ctx.game is None):
            # A missing frame must never reset the budget or fall through to v9.
            return False
        if five:
            from .team_radio_budget import RadioBudget
            # RefereeBudget.accept replaces the record in place. Never expose
            # a partially updated referee to the UDP receive thread.
            with self._lock:
                ns = self._simulation_time_locked()
                if ns is not None and (not ns or not 0 < ctx.game.arrival_ns <= ns):
                    return False
                now = time.monotonic() if ns is None else ns / 1e9
                if self._radio_budget is None:
                    self._radio_budget = RadioBudget()
                budget = self._radio_budget
                if not budget.due(ctx, tactics_packet, now, self._receive_count, self._last_team_packet):
                    return False
            state = TeammateState(player_id=ctx.player_id, team_id=ctx.team_id, tactics_packet=tactics_packet)
            # Use the same Studio tick for the budget, rate limit and pass retry.
            sent = self.send(state) if ns is None else self._enabled and self._send_at(state, now)
            if sent:
                with self._lock:
                    budget.sent(now)
            return sent
        with self._lock:
            self._radio_budget = None
        available = not is_fallen and pose is not None
        health = ctx.get("perception.health") if available else None
        if health and (health.hold or health.limited or ctx.get("referee.link") in ("offline", "resync", "late")):
            available = False
        ball_valid = False
        if (
            available
            and ball is not None
            and ball.is_currently_detected
            and ball.is_position_consistent
        ):
            # Use the exposure the tracker actually accepted, not the time
            # of a later independent localization message.
            if getattr(ball, "reference_usable", None) is not None:
                ball_valid = ball.reference_usable and 0. <= ctx.now - ball.reference_seen_stamp <= _MAX_BALL_FRAME_AGE_SEC
            elif ctx.detections is not None:
                stamp = ctx.detections.header.stamp
                frame_time = stamp.sec + stamp.nanosec * 1e-9
                ball_valid = 0.0 <= ctx.now - frame_time <= _MAX_BALL_FRAME_AGE_SEC
        sent = self.send(
            TeammateState(
                player_id=ctx.player_id,
                team_id=ctx.team_id,
                available=available,
                tactics_packet=tactics_packet,
                role=role,
                pose_x=pose.x if available else 0.0,
                pose_y=pose.y if available else 0.0,
                ball_valid=ball_valid,
                ball_field_x=ball.field_x if ball_valid else 0.0,
                ball_field_y=ball.field_y if ball_valid else 0.0,
            )
        )

        return sent

    # ------------------------------------------------------------------
    # Snapshots
    # ------------------------------------------------------------------

    def get_teammates(self) -> dict[int, TeammateState]:
        """Return a copy of fresh reports excluding this player, or an empty mapping when disabled."""
        if not self._enabled:
            return {}
        with self._lock:
            ns = self._simulation_time_locked()
            now = time.time() if ns is None else ns / 1e9
            monotonic_ns = time.monotonic_ns() if ns is None else ns
            fresh = {}
            for pid, state in self._teammates.items():
                age = ((monotonic_ns - state.received_monotonic_ns)/1e9
                    if state.received_monotonic_ns else now-state.received_at)
                if 0. <= age <= (5.0 if self._five_player_match or state.tactics_packet else self._stale_timeout):
                    fresh[pid] = state
            self._teammates = fresh
            return dict(self._teammates)

    # ------------------------------------------------------------------
    # Socket implementation
    # ------------------------------------------------------------------

    def _create_socket(self) -> socket.socket:
        """Bind the team broadcast socket. SO_REUSEPORT allows simulated teammates on the same host."""
        self._logger.info("Opening teammate UDP socket: port=%d", self._port)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            # Allow multiple simulator processes to bind the team port.
            if hasattr(socket, "SO_REUSEPORT"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            sock.bind(("", self._port))
        except OSError:
            sock.close()
            raise
        self._logger.info("Teammate UDP socket bound: port=%d", self._port)
        return sock

    def _recv_loop(self) -> None:
        """Poll with a timeout so the receiver observes stop() and changes to enabled."""
        while not self._stop_event.is_set():
            # Keep a local reference so stop() clearing self._sock
            # cannot invalidate the reference between select and recvfrom.
            sock = self._sock
            if sock is None:
                break
            try:
                ready, _, _ = select.select([sock], [], [], _RECV_TIMEOUT_SEC)
            except (OSError, ValueError):
                # Socket closed.
                break

            if not ready:
                continue

            try:
                data, _ = sock.recvfrom(512)
            except OSError:
                break

            with self._lock:
                ns = self._simulation_time_locked()
                if ns == 0:
                    continue
                try:
                    state = TeammateState.decode(data, sim_time_ns=ns)
                except ValueError as e:
                    self._logger.debug("recv: discard packet: %s", e)
                    continue
                # Do not cache packets from a previous identity or an inactive receiver.
                if (
                    self._stop_event.is_set()
                    or not self._enabled
                    or state.player_id == self._player_id
                    or state.team_id != self._team_id
                ):
                    continue
                # Count valid datagrams before the tactics replay filter.
                if self._link_stats and 1 <= state.player_id <= 5:
                    self._link_stats.team(f"p{state.player_id}_rx", state.tactics_packet)
                if state.tactics_packet:
                    from .perception.brain.strategy.utils.team_radio import Sequence
                    tracker = self._sequences.get(state.player_id)
                    if tracker is None:
                        tracker = self._sequences[state.player_id] = Sequence()
                    if not tracker.accept_packet(state.tactics_packet):
                        continue
                budget = self._radio_budget
                now = time.monotonic() if ns is None else ns / 1e9
                if (budget is None or
                        (budget.state.referee.counted() and budget.state.referee.fresh(now))):
                    self._receive_count += 1
                self._last_team_packet = now
                self._teammates[state.player_id] = state
