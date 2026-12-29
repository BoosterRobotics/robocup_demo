"""GameController v4 status replies, owned by the active real-robot Agent.

The receiver supplies the validated UDP source address. Replying does not grant
motion control or mean the robot has completed localization.
"""

import json
import socket
import struct
import time
from threading import Lock

from .context.domains.referee.state import supports_game_controller_version


RETURN_STRUCT = struct.Struct("<4s4B6f")
_RECEIVE_WINDOW = 2.0
_RETRY_DELAY = 0.2


class GameControllerReturn:
    def __init__(
        self, *, identity, logger, fallen=lambda: True, sock=None, clock=time.monotonic, link_stats=None
    ):
        self._identity = identity
        self._fallen = fallen
        self._logger = logger
        self._socket = sock if sock is not None else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setblocking(False)
        self._clock = clock
        self._last_sent = {}
        self._lock = Lock()
        self._target = None
        self._next_due = 0.0
        self._retry = False
        self._link_stats = link_stats

    def receive(self, message):
        try:
            data = json.loads(message.data)
            if not supports_game_controller_version(data.get("version")):
                return
            address = data["sourceIp"]
            socket.inet_pton(socket.AF_INET, address)
            identity = self._identity()
            team, player = identity.team_id, identity.player_id
            if not (1 <= team <= 255 and 1 <= player <= data["playersPerTeam"] <= 20):
                return
            if team not in [item["teamNumber"] for item in data["teams"]]:
                return
            key = (address, team, player)
            now = self._clock()
            # Only a new, validated UDP datagram may extend the reply window.
            # A ROS callback delayed by scheduling cannot renew it.
            stamp = data.get("receivedMonotonicNs")
            if stamp is not None and (type(stamp) is not int or not 0 <= now - stamp * 1e-9 < _RECEIVE_WINDOW):
                return
            sequence = data.get("packetNumber")
            if sequence is not None and (type(sequence) is not int or not 0 <= sequence <= 255):
                return
            with self._lock:
                if stamp is not None:
                    same_target = self._target and self._target[0] == key
                    if self._target:
                        _, old_stamp, old_sequence = self._target
                        if stamp <= old_stamp:
                            return
                        if (same_target and stamp - old_stamp < _RECEIVE_WINDOW * 1e9
                                and sequence is not None and old_sequence is not None
                                and not 0 < (sequence - old_sequence) % 256 < 128):
                            return  # A duplicate UDP packet cannot extend the reply window.
                    self._target = key, stamp, sequence
                    if same_target and self._retry:
                        return
                else:
                    # Older publishers lack receipt timestamps. Reply once
                    # on the callback, never schedule a repeat from them.
                    self._target = None
                self._retry = False
                self._send(key, now)
        except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
            self._logger.warning(f"GameController return skipped: {exc}")

    def tick(self):
        """B-Human's 1 s alive cadence inside its 2 s receive window only."""
        if not self._target or self._clock() < self._next_due:
            return
        with self._lock:
            if not self._target:
                return
            key, stamp, _ = self._target
            now = self._clock()
            if now < self._next_due:
                return
            identity = self._identity()
            if not 0 <= now - stamp * 1e-9 < _RECEIVE_WINDOW or key[1:] != (identity.team_id, identity.player_id):
                self._target = None
                return
            try:
                self._send(key, now)
            except (ValueError, TypeError, OSError, OverflowError) as exc:
                self._target = None
                self._logger.warning(f"GameController return skipped: {exc}")

    def _send(self, key, now):
        due = self._last_sent.get(key, float("-inf")) + 1.0
        if now < due:
            self._next_due = due
            return
        address, team, player = key
        payload = RETURN_STRUCT.pack(
            b"RGrt", 4, player, team, int(bool(self._fallen())), 0.0, 0.0, 0.0, -1.0, 0.0, 0.0
        )
        try:
            self._socket.sendto(payload, (address, 3939))
        except OSError as exc:
            if self._link_stats:
                self._link_stats.emit("gc_tx", False)
            # A failed nonblocking send did not use the alive slot. Retry
            # once, only within the current local UDP receipt window.
            if self._target and not self._retry:
                self._retry = True
                self._next_due = now + _RETRY_DELAY
            else:
                self._target = None
            self._logger.warning(f"GameController return skipped: {exc}")
            return
        self._retry = False
        if self._link_stats:
            self._link_stats.emit("gc_tx")
        self._last_sent = {k: t for k, t in self._last_sent.items() if now - t < 1.0}
        self._last_sent[key] = now
        self._next_due = now + 1.0
        if getattr(self, "_logged_identity", None) != key:
            self._logger.info(
                f"GameController online reply: team={team}, player={player}, destination={address}:3939"
            )
            self._logged_identity = key

    def close(self):
        self._socket.close()
