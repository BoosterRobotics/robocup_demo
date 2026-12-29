"""Passive K1 link accounting. Never send a probe or alter the radio budget."""
from collections import deque
from datetime import datetime
import json
import math
import os
from queue import Empty, Full, Queue
import struct
import threading
import time


def _counters():
    return dict(expected=0, actual=0, unsequenced=0, duplicate=0, late=0,
                resets=0, max_burst=0, max_loss_gap_s=0., max_silence_s=0.)


def _summary(counter):
    row = dict(counter)
    missing = row["expected"] - row["actual"]
    row["missing"] = missing
    row["loss_pct"] = round(100 * missing / row["expected"], 2) if row["expected"] else None
    for key in ("max_loss_gap_s", "max_silence_s"):
        row[key] = round(row[key], 3)
    return row


class Link:
    """One direction. Only the background consumer owns this state."""
    def __init__(self, name):
        self.name = name
        self.tx = name.endswith("_tx")
        self.gc = name.startswith("gc_")
        self.window = _counters()
        self.total = _counters()
        self.session = self.last_seq = self.last_at = self.last_good = None
        self.retired = deque(maxlen=8)
        self.recent = deque(maxlen=64)
        self.pending = {}
        self.ids = []
        self.failed_at = None
        self.failures = 0

    def _add(self, key, n=1):
        self.window[key] += n
        self.total[key] += n

    def _peak(self, key, value):
        self.window[key] = max(self.window[key], value)
        self.total[key] = max(self.total[key], value)

    def _good(self, now):
        if self.last_good is not None:
            self._peak("max_silence_s", now - self.last_good)
        self.last_good = now

    def _delta(self, seq):
        # GC uses all 256 values. RDT skips zero on wrap.
        return (seq - self.last_seq) % (256 if self.gc else 0xffffffff)

    def _commit(self, seq, stamp, delta):
        self._add("expected", delta)
        self._add("actual")
        if delta > 1:
            self._peak("max_burst", delta - 1)
            self._peak("max_loss_gap_s", stamp - self.last_at)
        self.last_seq = seq
        self.last_at = stamp if self.last_at is None else max(stamp, self.last_at)
        self.recent.append(seq)

    def drain(self, now, final=False):
        # Hold a hole for 500 ms. A late packet can fill it even across
        # report boundaries. Charge a confirmed hole only once.
        while self.pending:
            seq = min(self.pending, key=self._delta)
            delta = self._delta(seq)
            if delta > 1 and not final and now - min(self.pending.values()) < .5:
                break
            self._commit(seq, self.pending.pop(seq), delta)

    def _reset(self, session):
        self.drain(0., final=True)
        if self.session is not None:
            self._add("resets")
            if not self.gc and session != self.session:
                self.retired.append(self.session)
        self.session = session
        self.last_seq = self.last_at = None
        self.recent.clear()

    def record(self, now, ok, session, seq, wall_ms):
        if self.tx:
            self._add("expected")
            if ok:
                if self.failed_at is not None:
                    self._peak("max_loss_gap_s", now - self.failed_at)
                    self.failures = 0
                    self.failed_at = None
                self._add("actual")
                self._good(now)
                if not self.gc and seq is not None:
                    self.ids.append((wall_ms, session, seq))
                elif not self.gc:
                    self._add("unsequenced")
            else:
                if self.failed_at is None:
                    self.failed_at = now
                self.failures += 1
                self._peak("max_burst", self.failures)
            return
        if seq is None:
            self._add("unsequenced")
            self._good(now)
            return
        # Log both ends of the UDP -> ROS handoff too. The 8-bit GC
        # counter must be matched within a time window, not by number alone.
        self.ids.append((wall_ms, session, seq))
        if not self.gc:
            if session in self.retired:
                self._add("late")
                return
        if self.session != session:
            self._reset(session)
        self.drain(now)
        delta = 1 if self.last_seq is None else self._delta(seq)
        # Beyond half a GC cycle the direction is ambiguous. Never
        # manufacture hundreds of losses on a controller restart.
        if self.last_at is not None:
            elapsed = now - self.last_at
            if self.gc and (elapsed >= 60. or
                            (seq < 8 and 8 < self.last_seq - seq < 192 and delta > 8)):
                self._reset(session)
                delta = 1
            elif delta == 0 or seq in self.pending or (seq in self.recent and delta >= (128 if self.gc else 2**31)):
                self._add("duplicate")
                return
            elif delta >= (128 if self.gc else 2**31):
                self._add("late")
                return
        self._good(now)
        if self.last_seq is None:
            self._commit(seq, now, 1)
        else:
            self.pending[seq] = now
            self.drain(now)

    def report(self, now, final=False):
        self.drain(now, final)
        if self.failed_at is not None:
            self._peak("max_loss_gap_s", now - self.failed_at)
        silence = None if self.last_good is None else round(max(0., now - self.last_good), 3)
        if silence is not None:
            self._peak("max_silence_s", silence)
        row = dict(window=_summary(self.window), total=_summary(self.total), silence_s=silence)
        if not self.tx:
            row.update(session=self.session, last_seq=self.last_seq, pending=len(self.pending))
        if self.ids:
            row["packets"] = self.ids
        self.ids = []
        self.window = _counters()
        return row


class LinkStats:
    """One bounded, non-blocking input queue per process, no I/O in callbacks."""
    def __init__(self, run, role, interval, logger, path="communication.log"):
        self.run, self.role, self.interval = run, role, interval
        self.logger, self.path = logger, path
        player = int(run.rsplit(":P", 1)[1])
        names = ["gc_rx"] if role == "gc" else [
            "team_tx", "gc_tx", "gc_ros", *(f"p{i}_rx" for i in range(1, 6) if i != player)]
        self.links = {name: Link(name) for name in names}
        self.events = Queue(maxsize=1024)
        self.dropped = 0
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._write, daemon=True, name="comm_stats")
        self.worker.start()

    def team(self, name, packet):
        if packet and len(packet) >= 12 and packet[:3] == b"RDT":
            session, seq = struct.unpack_from("<II", packet, 4)
            self.emit(name, True, session, seq)
        else:
            self.emit(name)

    def emit(self, name, ok=True, session=None, sequence=None):
        if self.stop.is_set():
            return
        try:
            self.events.put_nowait((name, time.monotonic(), ok, session, sequence, time.time_ns() // 1000000))
        except Full:
            self.dropped += 1

    def _write(self):
        try:
            # Linux O_APPEND, one write per JSON line. GC and brain share
            # a file without a process lock or any extra network traffic.
            with open(self.path, "ab", buffering=0) as output:
                start = time.monotonic()
                start_ms = time.time_ns() // 1000000
                while True:
                    try:
                        event = self.events.get(timeout=max(0., min(.1, start + self.interval - time.monotonic())))
                        name, *values = event
                        if name in self.links:
                            self.links[name].record(*values)
                    except Empty:
                        pass
                    now = time.monotonic()
                    final = self.stop.is_set() and self.events.empty()
                    if not final and now - start < self.interval:
                        continue
                    end_ms = time.time_ns() // 1000000
                    record = dict(run=self.run, role=self.role, time=datetime.now().astimezone().isoformat(timespec="milliseconds"),
                                  start_ms=start_ms, end_ms=end_ms, period_s=round(now-start, 3),
                                  final=final, dropped=self.dropped,
                                  links={k: v.report(now, final) for k, v in self.links.items()})
                    data = (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode()
                    if output.write(data) != len(data):
                        raise OSError("short communication log write")
                    if final:
                        break
                    start, start_ms = now, end_ms
        except Exception as exc:
            self.stop.set()
            self.logger.warning(f"Communication statistics disabled: {exc}")

    def close(self):
        self.stop.set()
        self.worker.join(timeout=.4)


def start_stats(role, logger):
    run = os.getenv("SOCCER_K1_COMM_RUN")
    if not run:
        return None
    try:
        interval = float(os.getenv("SOCCER_K1_COMM_INTERVAL_SEC", "5"))
        if interval == 0:
            return None
        if not math.isfinite(interval) or not 1. <= interval <= 3600.:
            raise ValueError("SOCCER_K1_COMM_INTERVAL_SEC must be 0 or 1..3600")
        return LinkStats(run, role, interval, logger)
    except Exception as exc:
        logger.warning(f"Communication statistics disabled: {exc}")
        return None
