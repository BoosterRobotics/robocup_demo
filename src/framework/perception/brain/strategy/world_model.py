"""Per-player field model, updated once before tactical selection.

All field coordinates are metres in our attacking frame. Source timestamps
belong to the observation, never to the decision tick that reuses it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math

from .utils import set_play, team_play, team_world
from .policy import DEFAULT
from .utils.play_ball import team_colors, types
from .visual_tracking import associate


@dataclass(frozen=True, slots=True)
class BallEstimate:
    x: float
    y: float
    vx: float
    vy: float
    seen: float
    sources: int


@dataclass(frozen=True, slots=True)
class PlayerEstimate:
    number: int
    x: float
    y: float
    vx: float
    vy: float
    stamp: float
    trusted: bool
    visual_id: int = 0
    target: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class WorldFrame:
    stamp: float
    state: int
    restart: int
    pose: tuple[float, float, float]
    local_ball: BallEstimate | None
    team_ball: BallEstimate | None
    teammates: tuple[PlayerEstimate, ...]
    opponents: tuple[PlayerEstimate, ...]
    unknown: tuple[tuple[float, float], ...]
    closing: tuple[int, ...]


class WorldModel:
    """Bounded tactical history; perception and radio retain their own filters."""

    def __init__(self):
        self.current: WorldFrame | None = None
        self._history = deque(maxlen=61)
        self._epoch = None
        self._placement = None
        self._last_time = -math.inf
        self._ball_floor = -math.inf
        self.outside_since = None
        self._inside_stamp = None
        self._visual_floor = -math.inf
        self._active = False
        self.rejoined_at = -math.inf
        self._jumping = False
        self.policy = DEFAULT
        self._pose = None
        self._players = {}
        self.groups = None
        self.observations = []

    @property
    def history(self) -> tuple[WorldFrame, ...]:
        """Read-only time order; at most three seconds, sampled at up to 20 Hz."""
        return tuple(self._history)

    def begin(self, session, frame):
        """Reset before accepting packets, including on a simulation rewind."""
        now = frame.now
        active = bool(frame.perceptionReady and not frame.stopped and frame.localized and frame.upright and frame.roster & (1 << frame.self_id)
                      and frame.state in (2, 3) and not frame.shootout)
        # A missing odometry sample does not identify a different origin.
        identity = (frame.team, frame.self_id, frame.firstHalf)
        odom = frame.odomKey
        if odom is None and self._epoch and self._epoch[:3] == identity:
            odom = self._epoch[3]
        epoch = (*identity, odom,
                 frame.teamColors, frame.opponentColors, frame.shootout)
        placement = ((frame.restart, frame.restartTeam if frame.restartTeam is not None else frame.kickingTeam)
                     if frame.restart in (set_play.Kind_goalKick, set_play.Kind_corner) else None)
        dt = now - self._last_time
        jumped = (self._pose is not None and 0. <= dt <= .5 and
                  math.hypot(frame.pose.x - self._pose[0], frame.pose.y - self._pose[1]) > .85 + 1.5 * dt)
        self.policy = session.policy
        # A late /soccer/field_info update replaces the initial pitch. Old
        # placements, passes and READY targets belong to the previous map.
        pitch_changed = self._epoch is not None and frame.pitch != session.config.fieldDimensions
        discontinuity = (self._epoch is not None and
                         (pitch_changed or dt < 0. or identity != self._epoch[:3]
                          or (self._epoch[3] is not None and odom != self._epoch[3])
                          or (frame.poseJump and not self._jumping)))
        self._jumping = frame.poseJump
        if discontinuity:
            # Invalidate all field-space commitments together. Do not lose the
            # double-touch guard or grant motion permission after a correction.
            from . import state
            from .utils import bhuman_play_ball
            from .utils.play_ball.contact_step import ContactStep
            session.origin_epoch = (session.origin_epoch + 1) & 65535
            session.openPass_ = state.OpenPassTelemetry()
            session.openingPass_ = state.OpeningPass()
            session.incomingPass_ = state.IncomingPass()
            session.restart_ = state.Restart()
            session.restartPassUntil_ = 0.
            session.playBall_ = bhuman_play_ball.PlayBall()
            session.positionRole_.reset()
            session.restartPositionRole_.reset()
            session.finalKickStep_ = ContactStep()
            session.data.teamIntent = team_play.Intent(capability=team_play.protocol)
            session.data.sentTeamCoordination.poseValid = False
            session.data.sentBallKnown = False
            session.data.shotTargetValid = session.data.supportTargetValid = False
            if pitch_changed:
                session.data.kickoffTargetValid = session.kickoffAimValid_ = False
                session.kickoffMemory.ready_locked_target = None
            session.referenceKick_ = None
            session.referenceKickContinuous_ = False
        reset = self._epoch is not None and (discontinuity or
            epoch != self._epoch or dt < 0. or dt > 3. or jumped or active != self._active
        )
        if reset:
            self.rejoined_at = now if active and not self._active else -math.inf
            session.searches.entries.clear()
            self._visual_floor = now
            for mate in session.data.tmStatus:
                mate.pending_reference = mate.shared_reference = None
                mate.clock.clear()
            if dt < 0.:
                session.referee = type(session.referee)()
            session.visualAssociations_ = {}
            session.recent_challengers = {}
            session.kickApproach = None
            session.studioPlay = type(session.studioPlay)()
            session.duel_execution.sent.clear()
            session.duel_execution.current = None
        if not active or reset or (placement and placement != self._placement and self._epoch is not None):
            self._history.clear()
            self._ball_floor = now
            session.rejected_ball_stamp = -math.inf
            session.local_confirmation = None
        if reset or not active or frame.state != 3 or frame.restart or frame.penalty or frame.simulation:
            self.outside_since = self._inside_stamp = None
        self.current = None
        self._last_time, self._epoch, self._placement = now, epoch, placement
        self._active = active
        self._pose = (frame.pose.x, frame.pose.y, frame.pose.theta)
        # Apply the same epoch boundary to action selection, flight samples
        # and radio as to history. READY and shootout have separate lifetimes.
        invalid = (not frame.perceptionReady or frame.stopped or
                   (active and not self.accepts_ball(now - frame.age)))
        if invalid:
            session.referenceKick_ = None
            session.referenceKickContinuous_ = False
            frame = replace(frame, known=False, detected=False, ballUsable=False, ballOut=False,
                            age=8., confidence=0., vx=0., vy=0., flightSample=None, odomBall=None)
        elif active and frame.flightSample and not self.accepts_ball(frame.flightSample.stamp):
            frame = replace(frame, flightSample=None)
        return frame

    def apply_boundary(self, frame):
        # A missed detection is not a return to play. Stop on the first
        # out observation, resume on two fresh, distinct infield sightings.
        if (not self._active or frame.state != 3 or frame.restart or frame.penalty
                or frame.simulation):
            return frame
        if not frame.known or frame.odomKey is None:
            # Neither an unobserved ball nor missing odometry proves re-entry.
            self._inside_stamp = None
            if self.outside_since is not None:
                return replace(frame, ballOut=True, ballUsable=False)
            return frame
        if frame.ballOut:
            self.outside_since = frame.now - frame.age
            self._inside_stamp = None
        if self.outside_since is None:
            return frame
        if frame.detected and not frame.ballOut and 0. <= frame.age <= .23:
            seen = frame.flightSample.stamp if frame.flightSample else frame.now - frame.age
            if seen > self.outside_since:
                if self._inside_stamp is None or seen - self._inside_stamp > .25:
                    self._inside_stamp = seen
                elif seen - self._inside_stamp >= .015:
                    self.outside_since = self._inside_stamp = None
                    return frame
        return replace(frame, ballOut=True, ballUsable=False)

    @property
    def ball_floor(self):
        return self._ball_floor

    def accepts_ball(self, seen):
        return self._active and self._ball_floor <= seen <= self._last_time

    def accepts_report_ball(self, mate):
        # Check the source, not this tick. Replaying a cached jump packet
        # after quarantine must not make its old field coordinates credible.
        seen = mate.timeLastCom.value - mate.ballAge
        return (mate.ballLocationKnown and mate.isAlive and mate.coordination.poseValid
                and (not mate.modernRadio or mate.trustedSourceTime)
                and team_world.within_ball_horizon(self._last_time - seen,
                                                   math.hypot(mate.ballVelocity.x, mate.ballVelocity.y))
                and mate.timeLastCom.value >= mate.pose_jump_until
                and seen >= mate.pose_jump_until - 1.
                and 0. <= mate.field_variance <= 1.
                and not mate.coordination.ballDisappeared
                and self.accepts_ball(seen))

    def teammate(self, number):
        return self._players.get(number)

    def receiver(self, number, *, max_age=None):
        if max_age is None:
            max_age = self.policy.receiver_age
        p = self.teammate(number)
        if p and p.trusted and 0. <= self._last_time - p.stamp <= max_age:
            return p
        return None

    def lead(self, number):
        """Short look-ahead beyond radio delay, only before target agreement."""
        p = self.receiver(number, max_age=.45)
        if not p or not .18 <= math.hypot(p.vx, p.vy) <= 1.25:
            return None
        speed = math.hypot(p.vx, p.vy)
        dt = min(.38, .30 / speed)
        if p.target is not None:
            # A visual correction may have put the receiver beyond the target.
            along = (p.target[0] - p.x) * p.vx + (p.target[1] - p.y) * p.vy
            if along <= 0.:
                return None
            dt = min(dt, along / (speed * speed))
        return team_play.Point(p.x + dt * p.vx, p.y + dt * p.vy)

    def self_velocity(self):
        """Use the same short, continuous pose history as the closing-rival test."""
        if not self.current:
            return 0., 0.
        x,y,_ = self.current.pose
        for old in reversed(self._history):
            dt = self._last_time - old.stamp
            if dt < .16:
                continue
            if dt > .35 or old.restart != self.current.restart:
                break
            vx,vy = (x-old.pose[0])/dt, (y-old.pose[1])/dt
            if .15 < math.hypot(vx,vy) <= 2.:
                return vx,vy
            break
        return 0., 0.

    def allows_track(self, stamp):
        return stamp >= self._visual_floor

    def _teammates(self, session, peers):
        """One estimate for open play and restarts, not a new radio observation."""
        players = {}
        for i in peers:
            mate = session.data.tmStatus[i]
            quality = session.peer_quality(i)
            if not quality.formation:
                continue
            x, y = mate.trackedPosition.x, mate.trackedPosition.y
            vx, vy = mate.walkingVelocity.x, mate.walkingVelocity.y
            t = min(quality.age, self.policy.projection)
            if mate.walk_target is not None and quality.election:
                dx, dy = mate.walk_target[0] - x, mate.walk_target[1] - y
                remaining = math.hypot(dx, dy)
                speed = min(1.25, mate.walk_speed)
                if remaining <= speed * t:
                    x, y = mate.walk_target
                    vx = vy = 0.
                else:
                    vx, vy = speed * dx / remaining, speed * dy / remaining
            players[i + 1] = PlayerEstimate(
                i + 1, x + t * vx, y + t * vy, vx, vy, mate.timeLastCom.value,
                quality.election and quality.upright, target=mate.walk_target,
            )
        return players

    def _fuse_own_shirt(self, frame, track, age):
        # Association has already enforced one-to-one radio identity and a
        # distance gate. An anonymous shirt must never acquire a pass token.
        player = self._players.get(track.teammate)
        if (not player or not player.trusted or track.sightings < 3 or age > .20
                or track.fallen or track.confidence < 65. or not track.track_id):
            return
        lag = frame.now - player.stamp
        if lag <= age or lag >= 1.25:
            return
        p = track.posToField
        if math.hypot(p.x - player.x, p.y - player.y) > .40:
            return
        weight = min(.6, (lag - age) * .9)
        self._players[player.number] = PlayerEstimate(
            player.number, player.x + weight * (p.x - player.x), player.y + weight * (p.y - player.y),
            player.vx, player.vy, player.stamp, player.trusted, track.track_id, player.target,
        )

    def _closing(self, ball, rivals):
        """Require both sustained closing in history and a near-term threat."""
        if not ball or self._last_time - ball.seen > .25 or not any(r.vx or r.vy for r in rivals):
            return ()
        past = next((row for row in reversed(self._history) if row.stamp <= self._last_time - .20), None)
        if (past is None or self._last_time - past.stamp > .45 or not past.local_ball
                or past.stamp - past.local_ball.seen > .25):
            return ()
        closing = []
        for rival in rivals:
            if not rival.visual_id or not (rival.vx or rival.vy):
                continue
            other = next((p for p in past.opponents if p.visual_id == rival.visual_id), None)
            if other is None or rival.stamp - other.stamp < .12:
                continue
            dx, dy = rival.x - ball.x, rival.y - ball.y
            distance = math.hypot(dx, dy)
            prior = math.hypot(other.x - past.local_ball.x, other.y - past.local_ball.y)
            # Compare relative motion, not the rival's distance to where
            # a rolling ball was a third of a second ago.
            if (distance < 1.35 and prior - distance >= .09
                    and math.hypot(dx + .35 * (rival.vx - ball.vx),
                                   dy + .35 * (rival.vy - ball.vy)) < .85):
                closing.append(rival.visual_id)
        return tuple(closing)

    def update(self, session, frame, peers):
        data = session.data
        self._players = self._teammates(session, peers)
        # A formation-only pose cannot identify an unknown visual obstacle
        # and thereby remove a possible rival from the local race.
        mates = [types.Mate(p.number, team_play.Point(p.x, p.y), p.number == frame.keeper)
                 for p in self._players.values()
                 if p.trusted or not data.tmStatus[p.number - 1].modernRadio] if session.config.enableCom else []
        self.observations = []
        self.groups = associate(session, mates, observations=self.observations)
        if not self._active:
            return
        local = team = None
        if frame.known and self.accepts_ball(frame.now - frame.age):
            local = BallEstimate(frame.bx, frame.by, frame.vx, frame.vy, frame.now - frame.age, 1)
        if session.match.tm_ball_pos_reliable:
            p, v = data.tmBall.posToField, data.tmBallVelocity
            team = BallEstimate(p.x, p.y, v.x, v.y, frame.now - data.teamBallAge, data.teamBallSources)
        opponents, unknown = [], []
        for track, p, age, side in self.observations:
            if track.fallen:
                unknown.append((p.x, p.y))
            elif side == team_colors.Shirt_own:
                self._fuse_own_shirt(frame, track, age)
            elif not track.teammate:
                if side == team_colors.Shirt_opponent and track.sightings >= 3:
                    vx, vy = getattr(p, "vx", 0.), getattr(p, "vy", 0.)
                    opponents.append(PlayerEstimate(0, p.x, p.y, vx, vy, track.timePoint.value,
                                                    True, track.track_id))
                else:
                    unknown.append((p.x, p.y))
        self.current = WorldFrame(
            frame.now, frame.state, frame.restart, self._pose, local, team, tuple(self._players.values()),
            tuple(opponents), tuple(unknown), self._closing(local, opponents),
        )
        while self._history and frame.now - self._history[0].stamp > 3.:
            self._history.popleft()
        if not self._history or frame.now - self._history[-1].stamp >= .05 - 1e-6:
            self._history.append(self.current)
