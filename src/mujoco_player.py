"""MuJoCo transport for the K1 match strategy. No ROS or robot services on the host."""
import heapq
import math
import os
import random
from dataclasses import replace
from pathlib import Path

from .framework.perception.brain.strategy import load_policy

from .five_player_strategy import Action, MatchStrategy
from .framework.behaviors.head_control import HeadController
from .framework.behaviors.reference_actions import ReferenceLocomotion, kick_geometry
from .framework.communication import TeammateState
from .framework.context import Context
from .framework.context.domains.ball.state import BallState
from .framework.context.domains.field import FieldDimensions
from .framework.context.domains.match import MatchState
from .framework.context.domains.referee.state import (
    GameControlState, GamePhase, GameState, Penalty, PlayerState, SetPlay, TeamState,
)
from .framework.navigation import Pose
from .framework.perception.brain.reference_perception.visual import VisualTracker
from .framework.perception.brain.strategy.adapter import Obstacle
from .framework.perception.brain.strategy.strategy import FlightSample
from .framework.perception.brain.strategy.utils.team_play import Point
from .framework.team_radio_budget import RadioBudget
from .utils.geometry import normalize_rad, transform_point_2d

# MatchStrategy's timers, radio and MotionCore use positive timestamps. Simulated
# time (including while paused or fast-forwarding) is the only clock in this adapter.
EPOCH_US = 100_000_000


def sim_seconds(us):
    return (EPOCH_US + us) / 1e6


def referee(packet, team_ids, now_ns):
    # Wire team indexes are always blue=0/red=1, even after the half-time side swap.
    penalties = (Penalty.NONE, Penalty.ILLEGAL_POSITIONING, Penalty.MOTION_IN_SET,
                 Penalty.MOTION_IN_STOP, Penalty.LOCAL_GAME_STUCK, Penalty.INCAPABLE_ROBOT,
                 Penalty.PICKED_UP, Penalty.BALL_HOLDING, Penalty.LEAVING_THE_FIELD,
                 Penalty.PLAYING_WITH_ARMS_HANDS, Penalty.PUSHING, Penalty.CAUTIONED,
                 Penalty.SENT_OFF, Penalty.SUBSTITUTE)
    teams = [TeamState(team_number=team_ids[i], field_player_colour=i, goalkeeper_colour=i,
                       goalkeeper=1, score=t.score, message_budget=t.message_budget,
                       players=[PlayerState(penalty=penalties[p.penalty], secs_till_unpenalised=p.secs_till_unpenalised)
                                for p in t.players[:packet.players_per_team]]) for i, t in enumerate(packet.teams)]
    return GameControlState(version=20, players_per_team=packet.players_per_team,
                            packet_number=packet.packet_number, state=list(GameState)[packet.state],
                            game_phase=list(GamePhase)[packet.game_phase], set_play=list(SetPlay)[packet.set_play],
                            stopped=bool(packet.stopped), first_half=bool(packet.first_half),
                            kicking_team=team_ids[packet.kicking_team] if packet.kicking_team in (0, 1) else 255,
                            secondary_time=packet.secondary_time, secs_remaining=packet.secs_remaining,
                            arrival_ns=now_ns, teams=teams)


class MujocoPlayer:
    motion_backend = 'bhuman'

    def __init__(self, ipc, player_id, team_ids, dimensions):
        self.ipc = ipc
        self.player_id, self.team_ids = player_id, team_ids
        self.field = FieldDimensions(*dimensions)
        self.game = self.pending_gc = self.feedback = self.model = self.camera = self.exposure = None
        self.inbox = []
        self.budget = RadioBudget()
        self.last_team = -math.inf
        self.received = 0
        self.last_time = None
        self.profile = os.getenv("SOCCER_MUJOCO_PROFILE", "nominal")
        if self.profile not in ("nominal", "ideal", "k1", "fault"):
            raise ValueError(f"Unknown SOCCER_MUJOCO_PROFILE: {self.profile}")
        self.reset()

    def reset(self):
        # Matches the synthetic K1 camera in realistic_ball_perception.h.
        policy = load_policy(Path(__file__).resolve().parents[1] / "config", "mujoco")
        if self.profile == "ideal":
            policy = replace(policy, coordinate_claims=False, opening_tolerance=False)
        elif self.profile in ("k1", "fault"):
            policy = replace(policy, coordinate_claims=True, opening_tolerance=True, radio_version=5)
        self.strategy = MatchStrategy(camera_half_view=math.radians(52.5), platform="mujoco", policy=policy)
        self.radio_rng = random.Random(int(os.getenv("SOCCER_RADIO_SEED", "5")) * 10 + self.player_id)
        self.delayed, self.serial = [], 0
        # Lower edge of the measured exit/request ratios for long attacking
        # restarts on this K1 policy and carpet. Not a hardware calibration.
        self.strategy.session.config.attackingRestartTransfer = 1.03
        self.locomotion = ReferenceLocomotion()
        self.head = HeadController(self.rotate_head, studio_k1=True)
        self.visual = VisualTracker()
        self.teammates = {}
        self.last_image = -1
        self.misses = 0
        self.flight = None
        self.kick_requested = False
        self.last_log = None
        self.last_log_us = -1
        self.last_kick_heading = None

    def receive(self, kind, payload):
        ipc, types = self.ipc, self.ipc.MessageType
        if kind == types.GAME_CONTROLLER_DATA:
            self.pending_gc = ipc.from_payload(payload, ipc.GameControllerMsg)
        elif kind == types.TEAM_COM_INCOMING:
            mate = TeammateState.decode(payload)
            if mate.team_id == self.team_ids[0] and mate.player_id != self.player_id:
                self.inbox.append(mate)
        elif kind == types.ROBOT_OBSERVATION:
            self.camera = ipc.from_payload(payload, ipc.RobotObservationMsg)
        elif kind == types.BALL_OBSERVATION:
            self.exposure = ipc.from_payload(payload, ipc.BallObservationMsg)
        elif kind == types.JOINT_FEEDBACK:
            feedback = ipc.from_payload(payload, ipc.JointFeedback)
            if feedback.version != ipc.NATIVE_JOINT_VERSION:
                raise ValueError(f'incompatible joint protocol {feedback.version}')
            if self.feedback and feedback.reset_generation != self.feedback.reset_generation:
                self.reset()
                self.inbox.clear()
            self.feedback = feedback
        elif kind == types.SIM_BALL_MODEL:
            self.model = ipc.from_payload(payload, ipc.SimBallModelMsg)
        elif kind == types.GROUND_TRUTH:
            yield from self.tick(ipc.from_payload(payload, ipc.GroundTruthMsg))

    def delivered(self, now):
        """Apply receiver-side impairment only in the selected simulation profile."""
        for mate in self.inbox:
            if self.profile == "fault" and self.radio_rng.random() < .25:
                continue
            if self.profile in ("k1", "fault"):
                jitter = .08 if self.profile == "fault" else .02
                self.serial += 1
                heapq.heappush(self.delayed, (now+.12+self.radio_rng.uniform(-jitter,jitter),self.serial,mate))
            else:
                yield mate
        self.inbox.clear()
        while self.delayed and self.delayed[0][0] <= now:
            yield heapq.heappop(self.delayed)[2]

    def context(self, gt):
        us = gt.timestamp_us
        now = sim_seconds(us)
        ns = (EPOCH_US + us) * 1000
        if self.pending_gc is not None:
            self.game = referee(self.pending_gc, self.team_ids, ns)
            self.pending_gc = None
        for mate in self.delivered(now):
            mate.received_monotonic_ns = ns
            self.teammates[mate.player_id] = mate
            self.last_team, self.received = now, self.received + 1
        pose = Pose(gt.x, gt.y, gt.yaw)  # Already expressed in the team's attacking frame.
        ball = BallState(reference_usable=False)
        model, fb = self.model, self.feedback
        if (model and fb and model.reset_generation == fb.reset_generation and model.timestamp_us == us
                and 0 <= model.last_seen_us <= us):
            age = (us - model.last_seen_us) * 1e-6
            fx, fy = transform_point_2d(model.x, model.y, gt.x, gt.y, gt.yaw)
            vx, vy = transform_point_2d(model.vx, model.vy, 0., 0., gt.yaw)
            ball = BallState(is_known=age <= 3., rel_x=model.x, rel_y=model.y, field_x=fx, field_y=fy,
                             vel_x=vx, vel_y=vy, age=age, confidence=1., is_currently_detected=bool(model.seen),
                             reference_usable=age < 1., reference_estimate_stamp=now,
                             last_seen_time=sim_seconds(model.last_seen_us), reference_seen_stamp=sim_seconds(model.last_seen_us))
        cam, exposure = self.camera, self.exposure
        if cam and fb and cam.reset_generation == fb.reset_generation and cam.timestamp_us > self.last_image:
            stamp = sim_seconds(cam.timestamp_us)
            self.last_image = cam.timestamp_us
            source = tuple(cam.observer_pose)
            if exposure and exposure.timestamp_us == cam.timestamp_us:
                if exposure.visible:
                    xy = transform_point_2d(exposure.rel_x, exposure.rel_y, *source)
                    vxy = transform_point_2d(exposure.rel_vx, exposure.rel_vy, 0., 0., source[2])
                    self.flight = FlightSample(Point(*xy), Point(*vxy), stamp)
                    self.misses = 0
                else:
                    self.misses += 1
            bodies = []
            for i in range(min(cam.count, self.ipc.MAX_ROBOTS)):
                prob = cam.own_team_prob[i]
                color = 'blue' if prob > .6 else 'red' if prob < .4 else ''
                obj = dict(label='FallenRobot' if cam.fallen[i] else 'Robot',
                           color=color, position=(cam.rel_x[i], cam.rel_y[i]), confidence=100.)
                bodies.append((obj, {'blue': 1, 'red': 2}.get(color, 0)))
            self.visual.observe_frame(bodies, stamp, now, source)
        # Capture poses already use field coordinates, so field is our tracking frame.
        self.visual.prune(now)
        tracks = [Obstacle(t.odom[0], t.odom[1], t.radius, now-t.stamp, t.color,
                           'FallenRobot' if t.fallen > .52 else 'Robot', t.teammate, t.sightings,
                           t.fallen > .52, False, t.track_id, 100., velocity=t.velocity, span=t.span) for t in self.visual.tracks]
        dt = 0. if self.last_time is None else max(0., now - self.last_time)
        self.last_time = now
        return Context(self.player_id, self.team_ids[0], now=now, dt=dt, game=self.game,
                       self_pose=pose, ball=ball, teammates=self.teammates, field=self.field,
                       values={'match': MatchState(localization_valid=True), 'reference.active': True,
                               'reference.tracks': tracks, 'reference.robots': tracks,
                               'reference.visual_tracker': self.visual, 'reference.flight_sample': self.flight,
                               'reference.ball_misses': self.misses,
                               'reference.capture_stamp': sim_seconds(self.last_image) if self.last_image >= 0 else 0.})

    def tick(self, gt):
        ipc, types = self.ipc, self.ipc.MessageType
        self.command = ipc.CommandMsg(type=ipc.CommandType.STAND)
        self.sample = ipc.MotionBallSample(timestamp_us=gt.timestamp_us)
        self.intercept = None
        ctx = self.context(gt)
        fb, game = self.feedback, self.game
        if fb and game and ctx.now - game.arrival_ns * 1e-9 < 2.:
            active = game.is_active_player(ctx.team_id, ctx.player_id)
            permitted = active and game.allows_body_motion()
            ready = bool(fb.ready and not fb.recovery_phase)
            visual = bool(fb.visual_active)
            self.strategy.session.passTrace_ = {}
            decision = self.strategy.step(ctx, 1 if game.players_per_team > 1 else 0, self.kick_requested,
                simulation=True, motion_ready=ready, upright=not fb.recovery_phase, visual_acknowledged=visual,
                visual_cancel_pending=visual and not self.kick_requested, visual_executing=visual and fb.policy in (1, 2),
                execution=((fb.kick_flags >> 8) & 127, fb.kick_request_stamp_ns,
                           (EPOCH_US+fb.kick_started_us)*1000 if fb.kick_started_us >= 0 else 0) if visual else (0, 0, 0),
                monotonic_ns=(EPOCH_US + gt.timestamp_us)*1000)
            if permitted and ready:
                decision.execute(ctx, self)
            elif permitted and fb.recovery_phase == 1:
                self.command.type = ipc.CommandType.GET_UP
            self.kick_requested = self.command.type == ipc.CommandType.KICK
            claim = ipc.ActivePlayerClaim(fb.reset_generation, bool(permitted and ready and decision.owner == self.player_id))
            yield types.ACTIVE_PLAYER_CLAIM, claim
            if active and self.budget.due(ctx, decision.packet, ctx.now, self.received, self.last_team):
                yield types.TEAM_COM_BROADCAST, decision.packet
            self.log_decision(gt, ctx, decision)
        if self.intercept:
            yield types.NATIVE_INTERCEPT, self.intercept
        yield types.MOTION_BALL_SAMPLE, self.sample
        yield types.COMMAND, self.command

    def log_decision(self, gt, ctx, decision):
        # Only the MuJoCo player writes this trace. Log changes immediately;
        # a steady kick/restart gets a heartbeat, not one line per control tick.
        stamp_us = gt.timestamp_us
        fb, game, cmd = self.feedback, ctx.game, self.command
        session = self.strategy.session
        restart, step = session.restart_, session.finalKickStep_
        locked = step.active() and step.adopted
        kicking = cmd.type == self.ipc.CommandType.KICK
        walking = cmd.type == self.ipc.CommandType.WALK
        yielding = session.restartTouch_.waiting
        outside = abs(ctx.self_pose.y) > self.field.width * .5
        b, data = ctx.ball, session.data
        # A guard can keep the same skill and owner while crossing the entire
        # goal. Include the shared estimate even if the keeper lost sight.
        guard = decision.skill == b'guard'
        goal_area = -self.field.length * .5 + self.field.goalAreaLength + .5
        near_goal = guard and ((b.is_known and b.field_x < goal_area) or
                               (session.match.tm_ball_pos_reliable and data.tmBall.posToField.x < goal_area))
        receiving = decision.skill == b'receive' and session.incomingPass_.flyingAt > 0.
        pass_trace = session.passTrace_ or {}
        offer = session.openPass_
        heading = normalize_rad(ctx.self_pose.theta + cmd.kick_dir) if kicking else None
        key = (game.first_half, game.state, game.set_play, game.kicking_team, game.stopped,
               decision.skill, decision.owner, decision.taker, decision.slot, cmd.type, restart.wallPlayer,
               restart.receiver, restart.token, decision.token, fb.policy, fb.visual_active, fb.kick_started_us,
               locked, yielding, outside, offer.armed, offer.receiver)
        track_motion = kicking or yielding or outside
        interval_us = 100_000 if near_goal or receiving else 500_000 if track_motion else 1_000_000
        hazard = walking and any(t.fallen and math.hypot(t.x-ctx.self_pose.x,t.y-ctx.self_pose.y)<3.
                                 for t in ctx.get("reference.tracks", ()))
        if hazard:
            interval_us = 200_000
        periodic = (walking or guard or receiving or track_motion or game.is_set_play_active()) and stamp_us - self.last_log_us >= interval_us
        turned = (heading is not None and self.last_kick_heading is not None and
                  abs(normalize_rad(heading - self.last_kick_heading)) >= math.radians(20))
        if self.last_log == key and not periodic and not turned and 'offer_end' not in pass_trace:
            return
        self.last_log, self.last_log_us, self.last_kick_heading = key, stamp_us, heading
        ball = f'({b.field_x:.2f},{b.field_y:.2f})' if b.is_known else 'unknown'
        pose = ctx.self_pose
        line = (f't={stamp_us / 1e6:.3f} state={game.state.name} skill={decision.skill.decode()} '
                f'owner={decision.owner} command={cmd.type} half={1 if game.first_half else 2} '
                f'restart={game.set_play.name} kicking_team={game.kicking_team} stopped={int(game.stopped)} '
                f'taker={decision.taker} pose_xy=({pose.x:.2f},{pose.y:.2f}) yaw_deg={math.degrees(pose.theta):.1f} '
                f'ball_xy={ball} ball_age_s={b.age if b.is_known else -1.:.3f} '
                f'target_xy=({decision.target.x:.2f},{decision.target.y:.2f}) '
                f'policy={fb.policy} visual={int(fb.visual_active)} restart_yield={int(yielding)}')
        line += f' ownership={self.strategy.session.ownership_phase} owner_reason={self.strategy.session.owner_reason}'
        if walking:
            # Final body-frame command, after obstacle and second-touch checks.
            line += f' arm_request={cmd.getup_side} attention={decision.attention}'
            if hazard:
                distance = min(math.hypot(t.x-pose.x,t.y-pose.y) for t in ctx.get("reference.tracks") if t.fallen)
                line += f' fallen_m={distance:.2f}'
            line += f' walk_vxy=({cmd.dx:.3f},{cmd.dy:.3f}) walk_yaw={cmd.da:.3f}'
        if kicking or 'offer_end' in pass_trace:
            line += (f' open_receiver={offer.receiver} open_token={offer.token} open_armed={int(offer.armed)}'
                     f' duel={int(session.duelActive_)}')
            for name, value in pass_trace.items():
                line += f' {name}={value}'
        if guard:
            team_ball = data.tmBall.posToField
            line += (f' keeper_threat={int(data.keeperGoalThreat)} shared_valid={int(session.match.tm_ball_pos_reliable)} '
                     f'shared_xy=({team_ball.x:.2f},{team_ball.y:.2f}) shared_age_s={data.teamBallAge:.3f}')
            if 0 < decision.owner <= len(data.tmStatus) and decision.owner != self.player_id:
                mate = data.tmStatus[decision.owner-1]
                if mate.isAlive and mate.coordination.poseValid:
                    p = mate.robotPoseToField
                    line += (f' owner_report_xy=({p.x:.2f},{p.y:.2f}) owner_report_age_s={session.teamReportAge(mate):.3f}'
                             f' owner_kicking={int(mate.isInVisualKick)}')
        if (guard or receiving) and b.is_known and not kicking:
            line += f' ball_vxy=({b.vel_x:.2f},{b.vel_y:.2f})'
        if game.is_set_play_active():
            anchor = f'({restart.anchor.x:.2f},{restart.anchor.y:.2f})' if restart.anchorKnown else 'unknown'
            line += (f' anchor_xy={anchor} wall_player={restart.wallPlayer} slot={decision.slot} '
                     f'look_xy=({decision.look.x:.2f},{decision.look.y:.2f}) focus={int(decision.focus)} '
                     f'receiver={restart.receiver} committed={int(session.data.teamCoordination.restartCommitted)}')
            if restart.own and restart.owner == self.player_id and restart.anchorKnown:
                line += (f' restart_target_xy=({restart.target.x:.2f},{restart.target.y:.2f}) '
                         f'restart_offer_token={restart.token} restart_remaining_s={restart.secondsRemaining}')
            if restart.own and restart.owner == self.player_id and restart.approachProgressAt > 0:
                # The progress tracker advances on 0.20 m improvements toward
                # the waiting pose. This is not distance to the ball, nor time
                # spent standing still (the player may be moving sideways).
                line += (f' since_approach_progress_s={ctx.now - restart.approachProgressAt:.2f} '
                         f'last_waiting_pose_error_m={restart.approachProgressRange:.2f} '
                         f'staged={int(restart.stagedAt > 0)}')
        incoming = session.incomingPass_
        if incoming.sender and not incoming.finished:
            line += (f' offer_from={incoming.sender} offer_token={incoming.token} '
                     f'flight_confirmed={int(incoming.confirmedFlight)} receive_active={int(session.data.receiveActive)} '
                     f'intercept_s={decision.intercept_seconds:.3f}')
        if game.is_set_play_active() or (kicking and turned):
            # Log observations, never identify opponents using simulation truth.
            # Positions refer to the camera exposure; head angle is measured now.
            cam = self.camera
            line += f' head_yaw_deg={math.degrees(gt.head_yaw):.1f}'
            if cam and cam.reset_generation == fb.reset_generation and 0 <= cam.timestamp_us <= stamp_us:
                rivals = [transform_point_2d(cam.rel_x[i], cam.rel_y[i], *cam.observer_pose)
                          for i in range(min(cam.count, self.ipc.MAX_ROBOTS)) if cam.own_team_prob[i] < .4]
                positions = ';'.join(f'{x:.2f},{y:.2f}' for x, y in rivals)
                line += f' camera_age_ms={(stamp_us-cam.timestamp_us)/1000:.0f} seen_rivals_xy=[{positions}]'
        if kicking:
            line += (f' kick_field_deg={math.degrees(heading):.1f} kick_body_deg={math.degrees(cmd.kick_dir):.1f} '
                     f'target_mps={cmd.kick_power:.2f} ball_vxy=({b.vel_x:.2f},{b.vel_y:.2f}) '
                     f'token={decision.token} final_step_adopted={int(locked)} '
                     f'motion_start_us={fb.kick_started_us} feedback_body_deg={math.degrees(fb.kick_direction):.1f} '
                     f'request_ns={self.sample.request_stamp_ns} feedback_request_ns={fb.kick_request_stamp_ns}')
        print(line, flush=True)

    def confirm_radio(self):
        self.budget.sent(self.last_time)
        self.strategy.sent()

    def rotate_head(self, pitch, yaw):
        self.command.head_valid = True
        self.command.head_yaw, self.command.head_pitch = yaw, pitch

    def look_at_ball(self, ctx):
        if ctx.ball.is_known and ctx.ball.age <= 2.:
            b = ctx.ball
            self.head.look_at_field_point(ctx, b.field_x + .2*b.vel_x, b.field_y + .2*b.vel_y)
        else:
            self.head.track_ball(ctx)

    def look_at_field_point(self, ctx, x, y):
        self.head.look_at_field_point(ctx, x, y)

    def track_pass_ball(self, ctx, x, y):
        self.head.track_pass_ball(ctx, x, y)

    def execute_reference(self, ctx, decision):
        cmd, sample, fb = self.command, self.sample, self.feedback
        if decision.action == Action.KICK and ctx.ball.reference_usable:
            model = self.model
            cmd.type = self.ipc.CommandType.KICK
            cmd.kick_dir, (cmd.kick_goal_x, cmd.kick_goal_y) = kick_geometry(ctx, decision)
            cmd.kick_ball_x, cmd.kick_ball_y, cmd.kick_power = model.x, model.y, decision.speed
            cmd.getup_side = int(decision.strong) | (int(decision.just_hit) << 1) | (decision.token << 8)
            game = ctx.game
            controlled = game.has_kicking_team() or game.is_set_play_active() or game.is_penalty_shootout()
            cmd.dx, cmd.dy, cmd.da = decision.avoidance_side, 3. if controlled or decision.approach else 1., decision.intercept_seconds
            sample.valid, sample.vx, sample.vy = True, model.vx, model.vy
            sample.seen_age = ctx.ball.age
            sample.valid_seconds = min(.18, 1. - ctx.ball.age)
            sample.request_stamp_ns = (EPOCH_US + model.timestamp_us) * 1000
            sample.reference_odometry[:] = fb.odometry
            cmd.ball_target_valid, cmd.ball_target_x, cmd.ball_target_y = True, decision.target.x, decision.target.y
        elif decision.action in (Action.WALK, Action.SEARCH):
            cmd.type = self.ipc.CommandType.WALK
            request = self.locomotion.request(ctx, decision)
            cmd.dx, cmd.dy, cmd.da = request.vx, request.vy, request.yaw
            cmd.getup_side = request.arms
            cmd.robot_target_valid = decision.action == Action.WALK
            cmd.robot_target_has_yaw = True
            cmd.robot_target_x, cmd.robot_target_y, cmd.robot_target_yaw = decision.target.x, decision.target.y, decision.target.theta
            if (request.intercept > 0. and not request.arms
                    and ctx.ball.reference_usable and ctx.ball.age <= .25):
                m = self.model
                step = self.ipc.MotionInterceptSample(estimated_us=m.timestamp_us, seen_us=m.last_seen_us,
                    deadline_us=min(m.timestamp_us+180_000, m.last_seen_us+250_000), seconds=decision.intercept_seconds,
                    yaw=normalize_rad(decision.target.theta - ctx.self_pose.theta))
                step.position[:], step.velocity[:], step.reference_odometry[:] = (m.x, m.y), (m.vx, m.vy), fb.odometry
                self.intercept = step
