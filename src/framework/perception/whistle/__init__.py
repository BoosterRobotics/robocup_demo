"""Native K1 SET whistle observer. The official GC packet is never modified."""
from dataclasses import replace
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from ...context.domains.referee.link import controller_status
from ...context.domains.referee.state import GameState, Penalty, SetPlay
from ..brain.strategy.utils import team_play, team_radio


# A single local detection can start our own kickoff. A single remote
# detection needs the stricter confidence tier, not just the legacy bit.
STRONG_CONFIDENCE = 2.
STRONG_WINDOW = 1.4


class Listener:
    def __init__(self, config, log):
        self.log = log
        self.socket, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.socket.setblocking(False)
        self.dead = False
        self.next_arm = 0.
        self.epoch = 0
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with child:
            self.process = subprocess.Popen(
                [sys.executable, "-u", "-m", __name__ + ".worker",
                 str(config.get("device", "default")), "duerwen" if config.get("duerwen", True) else "mono"],
                stdin=child, env=env)

    def poll(self, epoch, now):
        if self.dead:
            return None
        try:
            if epoch != self.epoch or (epoch and now >= self.next_arm):
                self.socket.send(f"{epoch} {now + .75}".encode())
                self.epoch, self.next_arm = epoch, now + .25
            data = self.socket.recv(128)
            if not data:
                raise OSError("whistle worker exited")
            generation, stamp, score = data.split()
            if epoch and int(generation) == epoch:
                return float(stamp), float(score)
        except BlockingIOError:
            pass
        except (OSError, ValueError) as exc:
            self.dead = True
            self.log.warning("[whistle] audio unavailable: %s", exc)
        return None

    def close(self):
        self.socket.close()
        try:
            self.process.wait(timeout=1.)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class WhistleObserver:
    """A whistle starts a provisional SET action, never Ball Free."""
    def __init__(self, listener, log, start=True):
        self.listener, self.log, self.start = listener, log, start
        self.clock = team_radio.RefereeClock()
        self.key = None
        self.epoch = 0
        self.source = ""
        self.started = -1.
        self.since = 0.
        self.first_set_ns = 0
        self.anchors = ()

    def register_context(self, ctx):
        ctx.register("referee.local_whistle", False)
        ctx.register("referee.whistle_anchors", ())
        ctx.register("referee.whistle", "")

    def _heard_by_team(self, ctx, now):
        # Only direct observations count. A repeated packet cannot vote twice.
        votes = []
        for pid, mate in ctx.teammates.items():
            if (pid == ctx.player_id or not 1 <= pid <= 5 or mate.player_id != pid
                    or mate.team_id != ctx.team_id or not ctx.game.is_active_player(ctx.team_id, pid)
                    or not mate.available or not mate.received_monotonic_ns):
                continue
            packet = mate.tactics_packet
            if not packet or len(packet) not in (team_radio.packetSize, team_radio.extendedPacketSize) or not packet[14] & 64:
                continue
            report = team_radio.Snapshot()
            if (not team_radio.decode(packet, len(packet), report) or not report.whistle
                    or not report.alive or report.team != ctx.team_id or report.player != pid):
                continue
            received = mate.received_monotonic_ns
            timing = team_radio.reportTime(report, self.clock, received)
            if not timing.trusted or timing.age < 0.:
                continue
            sent = received * 1.e-9 - timing.age
            if not (self.since < sent <= now and now - sent <= .55):
                continue
            if report.strongWhistle:
                # The sender pins retries to a GC observation made BEFORE
                # confirmation. Reject even a new retry after a SET reset.
                if (not report.status.poseValid or not team_play.upright(report.intent)
                        or report.status.restart or timing.clock != "referee"
                        or self.clock.received[report.refereePacket] < self.first_set_ns):
                    continue
                self.log.info("[whistle] strong peer=%d seq=%d packet=%d age_ms=%.1f",
                              pid, report.sequence, report.refereePacket, (now - sent)*1000.)
                return sent
            votes.append(sent)
        return min(votes) if len(votes) >= 2 else None

    def update(self, ctx):
        game = ctx.get("referee.game_controller")
        now = time.monotonic()
        link = controller_status(game, round(now * 1.e9)) if game else "offline"
        eligible = (link in ("online", "late") and ctx.game is game and game.players_per_team == 5
                    and game.state in (GameState.READY, GameState.SET) and game.set_play == SetPlay.NONE
                    and game.sub_state in ("", "PLAY")
                    and game.permits_motion_context(ctx.team_id, ctx.player_id)
                    and game.is_active_player(ctx.team_id, ctx.player_id)
                    and game.has_kicking_team() and game.get_team_state(game.kicking_team) is not None
                    and not any(p.penalty == Penalty.MOTION_IN_SET
                                for t in game.teams for p in t.players[:5]))
        fresh = eligible and link == "online"
        if not eligible or game.state != GameState.SET:
            self.key = None
            # Negative epochs calibrate background only. An event returned
            # while entering READY cannot authorize a provisional kickoff.
            self.listener.poll(-1 if fresh else 0, now)
            return
        key = (ctx.team_id, ctx.player_id, game.first_half, game.kicking_team,
               game.game_phase, game.motion_revocations, game.controller_source,
               tuple((t.score, t.penalty_shot) for t in game.teams))
        if not fresh:
            # Pause on a late GC link, but do not forget a verified whistle
            # if the *same* SET resumes before controller resynchronization.
            if self.key != key:
                self.key = None
            self.listener.poll(0, now)
            return
        if self.key != key:
            self.key, self.since = key, now
            self.epoch += 1
            self.log.info("[whistle] SET epoch=%d stamp=%.3f packet=%d", self.epoch, ctx.now, game.packet_number)
            self.source = ""
            self.started = -1.
            self.first_set_ns = game.arrival_ns
            self.anchors = ()
            self.clock = team_radio.RefereeClock()
        for number, stamp in game.clock_samples:
            self.clock.observe(number, stamp)
        self.clock.observe(game.packet_number, game.arrival_ns)
        started = bool(self.source)
        event = self.listener.poll(self.epoch if not started else 0, now)
        if not self.source and event:
            stamp, score = event
            if self.since < stamp <= now and now - stamp <= .7 and math.isfinite(score) and score > 1.15:
                self.source = "local"
                self.started = now
                if score >= STRONG_CONFIDENCE:
                    samples = (*game.clock_samples, (game.packet_number, game.arrival_ns))
                    self.anchors = tuple((n, t) for n, t in reversed(samples)
                                         if t >= self.first_set_ns and now - t * 1.e-9 < 2.)[:2]
                self.log.info("[whistle] local confidence=%.2f age_ms=%.1f", score, (now-stamp)*1000.)
        if not self.source and not game.is_penalty_shootout():
            sent = self._heard_by_team(ctx, now)
            if sent is not None:
                self.source, self.started = "team", sent
        if not self.source:
            return
        if not started:
            self.log.info("[whistle] source=%s team=%d start=%s", self.source, game.kicking_team, self.start)
        elapsed = now - self.started
        if elapsed >= 10.:
            return
        ctx.set("referee.whistle", self.source)
        if self.start:
            if game.is_penalty_shootout():
                # No team traffic and no centre-circle countdown in a shootout.
                ctx.game = replace(game, state=GameState.PLAYING)
            else:
                if self.source == "local" and elapsed < (STRONG_WINDOW if self.anchors else .5):
                    ctx.set("referee.local_whistle", True)
                    ctx.set("referee.whistle_anchors", self.anchors)
                ctx.game = replace(game, state=GameState.PLAYING, secondary_time=math.ceil(10. - elapsed))

    def close(self):
        self.listener.close()


def connect(log):
    import yaml
    path = Path(__file__).resolve().parents[4] / "motion/bhuman_motion/config/k1.yaml"
    try:
        config = yaml.safe_load(path.read_text()).get("whistle", {})
        if not isinstance(config, dict) or any(not isinstance(config.get(key, True), bool)
                for key in ("enabled", "duerwen", "start_on_whistle")):
            raise ValueError("invalid whistle settings")
        if not config.get("enabled", False):
            return None
        start = config.get("start_on_whistle", False)
        log.info("[whistle] READY warmup, SET only, device=%s start_on_whistle=%s", config.get("device", "default"), start)
        return WhistleObserver(Listener(config, log), log, start)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        log.warning("[whistle] unavailable: %s", exc)
        return None
