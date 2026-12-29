"""Kickoff memory from Brain::updateKickoffMemory / handleSpecialStates."""

from dataclasses import dataclass
import math

from .utils.pass_plan import FocusWalk, kK1WalkLimits
from .utils.set_play import Kind_throwIn, Kind_corner, Kind_goalKick
from ._runtime import clamp


@dataclass
class KickoffMemory:
    ball_free: bool = False
    ball: tuple = (0., 0.)
    wait_since: float = 0.
    primary: bool = False
    opponent_restart: bool = False
    own_since: float = 0.
    free_pass_until: float = 0.
    opponent_since: float = 0.
    ready_locked_target: tuple | None = None
    ready_long_range: bool = True
    hold_long_range: bool = False

    def ready_velocity(self, frame, target, side_pass_taker):
        """GoToReadyPosition tolerances and approach limits for either kickoff side."""
        pose = frame.pose
        dx, dy = target.x - pose.x, target.y - pose.y
        distance = math.hypot(dx, dy)
        turn = math.remainder(target.theta - pose.theta, math.tau)
        dist_tol, yaw_tol = (.15, .16) if side_pass_taker else (.60, .20)
        locked = self.ready_locked_target
        if locked is not None:
            if (math.hypot(target.x - locked[0], target.y - locked[1]) <= .05
                    and abs(math.remainder(target.theta - locked[2], math.tau)) <= .05
                    and distance <= max(dist_tol + .25, dist_tol * 1.5)
                    and abs(turn) <= max(yaw_tol + .10, yaw_tol * 1.5)):
                return FocusWalk()
            self.ready_locked_target = None
        if distance <= dist_tol and abs(turn) <= yaw_tol:
            self.ready_locked_target = (target.x, target.y, target.theta)
            return FocusWalk()

        vx_max, vy_max = kK1WalkLimits.forward, kK1WalkLimits.lateral
        if min(frame.pitch.length * .5 - abs(pose.x), frame.pitch.width * .5 - abs(pose.y)) < 1.:
            vx_max, vy_max = .60, .40
        if side_pass_taker:
            vx_max, vy_max = min(vx_max, .80), min(vy_max, .52)
        heading = math.remainder(math.atan2(dy, dx) - pose.theta, math.tau)
        self.ready_long_range = distance > (.90 if self.ready_long_range else 1.)
        if self.ready_long_range:
            vx = distance if abs(heading) <= .4 else 0.
            vy, turn = 0., heading
        else:
            vx, vy = distance * math.cos(heading), distance * math.sin(heading)
        return FocusWalk(clamp(vx, -vx_max, vx_max), clamp(vy, -vy_max, vy_max),
                         clamp(turn, -kK1WalkLimits.yaw, kK1WalkLimits.yaw))

    def hold_velocity(self, pose, target):
        """KickoffStand uses a wider stop band once play begins."""
        dx, dy = target.x - pose.x, target.y - pose.y
        turn = math.remainder(target.theta - pose.theta, math.tau)
        if abs(dx) < .5 and abs(dy) < .5 and abs(turn) < .2:
            return FocusWalk()
        distance = math.hypot(dx, dy)
        heading = math.remainder(math.atan2(dy, dx) - pose.theta, math.tau)
        self.hold_long_range = distance > (1.5 if self.hold_long_range else 2.)
        vx, vy = distance * math.cos(heading), distance * math.sin(heading)
        if self.hold_long_range:
            if abs(heading) > .7:
                vx = 0.
            vy, turn = 0., heading
        return FocusWalk(clamp(vx, -.6, .6), clamp(vy, -.5, .5), clamp(turn, -.6, .6))

    def update(self, session, frame):
        d, m = session.data, session.match
        own = m.gc_is_kickoff_side
        if frame.state != 3:
            self.hold_long_range = False
        if frame.state != 1 or frame.penalty or frame.restart:
            self.ready_locked_target = None
            self.ready_long_range = True
        # A delayed GC can go straight from SET to Ball Free (255).
        self.ball_free = (frame.state == 3 and not frame.stopped and not frame.penalty
                          and not frame.restart and frame.kickingTeam == 255)
        if not self.ball_free or not session.openingKickoff_.playing():
            self.free_pass_until = 0.
        if self.ball_free:
            m.wait_for_opponent_kickoff = self.primary = self.opponent_restart = False
            d.isOpponentKickingOff = False
            if (frame.known and frame.age < .22 and
                    (math.hypot(frame.bx, frame.by) > .45 or math.hypot(frame.vx, frame.vy) > .35)):
                self.free_pass_until = 0.
            d.isKickingOff = bool(frame.now < self.free_pass_until and not session.openingPass_.completed)
            return
        opponent_restart = bool(frame.restart and not m.gc_is_sub_state_kickoff_side)
        if opponent_restart and frame.restart in (Kind_throwIn, Kind_corner, Kind_goalKick):
            # OpponentRelease clears the effective restart and this wait
            # together. A change in robot-relative range alone cannot do it.
            self.opponent_restart = m.wait_for_opponent_kickoff = True
            self.primary = d.isKickingOff = d.isOpponentKickingOff = False
            return
        # SET can be missed over Wi-Fi. A live opponent kickoff countdown
        # still protects the centre until the ball-in-play observer releases it.
        if (frame.state == 3 and not frame.restart and not frame.stopped and not frame.penalty
                and not own and 0 < frame.kickingTeam < 255 and frame.secondary > 0):
            m.wait_for_opponent_kickoff = self.primary = d.isOpponentKickingOff = True
            d.isKickingOff = self.opponent_restart = False
            return
        preparation = frame.state in (1, 2) and not own
        restart_preparation = (m.gc_game_sub_state in ("GET_READY", "SET")
                               and not m.gc_is_sub_state_kickoff_side)
        if not opponent_restart and self.opponent_restart:
            m.wait_for_opponent_kickoff, self.primary = False, False
        elif (preparation or restart_preparation
              or (opponent_restart and frame.stopped)
              or (opponent_restart and not self.opponent_restart)):
            self.ball, self.wait_since = (frame.rx, frame.ry), frame.now
            m.wait_for_opponent_kickoff, self.primary = True, preparation
        elif m.wait_for_opponent_kickoff:
            moved = (frame.detected and math.dist(self.ball, (frame.rx, frame.ry))
                     > max(.3, .15 * math.hypot(frame.rx, frame.ry)))
            if ((self.primary and frame.state == 3 and frame.secondary <= 0)
                    or (not self.primary and (moved or frame.now-self.wait_since > 10.))):
                m.wait_for_opponent_kickoff, self.primary = False, False
        self.opponent_restart = opponent_restart

        normal = m.gc_game_sub_state_type == "NONE"
        if frame.state == 2 and normal and not frame.stopped:
            d.isKickingOff, d.isOpponentKickingOff = own, not own
            if own:
                self.own_since = frame.now
            else:
                self.opponent_since = frame.now
        elif frame.now-self.own_since > 10.:
            d.isKickingOff = False
        if (d.isKickingOff and frame.state == 3 and frame.known
                and frame.age < .5 and math.hypot(frame.bx, frame.by) > .55):
            d.isKickingOff = False
        if (d.isOpponentKickingOff and normal and frame.state == 3
                and not frame.stopped and not m.wait_for_opponent_kickoff):
            d.isOpponentKickingOff = False
