"""Translate strategy output into a player command and its gaze target."""

from dataclasses import dataclass, field
from enum import IntEnum

from ..framework.navigation import Obstacle, Velocity
from ..framework.perception.brain.strategy.restarts.placement import blind_side_limit
from ..framework.perception.brain.strategy.strategy import Pose2D as StrategyPose
from ..framework.perception.brain.strategy.utils import set_play
from ..framework.perception.brain.strategy.utils.team_play import Point
from ..framework.perception.brain.strategy.utils.visual_avoidance import ApproachConstraint
from ..param import POSITION_BALL_CLEARANCE_M
from ..utils.kick_power import PlannedKick, visual_kick_power


class Action(IntEnum):
    HOLD = 0
    WALK = 1
    SEARCH = 2
    KICK = 3


@dataclass
class Decision:
    action: int = Action.HOLD
    owner: int = 0
    taker: int = 0
    slot: int = 0
    receive: int = 0
    tactic: int = 0
    avoid_ball: bool = True
    target: StrategyPose = field(default_factory=StrategyPose)
    look: Point = field(default_factory=Point)
    length: float = 0.0
    speed: float = 0.0
    strong: bool = False
    just_hit: bool = False
    avoidance_side: int = 0
    token: int = 0
    focus: bool = False
    paced: bool = False
    velocity: StrategyPose = field(default_factory=StrategyPose)
    skill: bytes = b"hold"
    packet: bytes = b""
    intercept_seconds: float = 0.0
    kick_heading: float | None = None
    ball_obstacle: Point | None = None
    restart_ball_path: tuple[Point, ...] | None = None
    limited: bool = False
    teammates: tuple = ()
    arm_mask: int = 0
    keeper_mask: int = 0
    exclusion_radius: float = 0.0
    side_limit: float | None = None
    staging: bool = False
    own_half: bool = False
    exclude_box: bool = False
    attention: str = "ball"
    approach: ApproachConstraint | None = None
    duel_path: str = ""

    @classmethod
    def from_strategy(cls, decision):
        return cls(
            action=decision.action,
            owner=decision.owner,
            taker=decision.taker,
            slot=decision.slot,
            receive=decision.receive,
            tactic=decision.tactic,
            avoid_ball=bool(decision.avoidBall),
            target=decision.target,
            look=decision.look,
            length=decision.length,
            speed=decision.speed,
            strong=bool(decision.strong),
            just_hit=bool(decision.justHit),
            avoidance_side=decision.avoidanceSide,
            token=decision.token,
            focus=bool(decision.focus),
            paced=bool(decision.paced),
            velocity=StrategyPose(decision.velocity.vx, decision.velocity.vy, decision.velocity.yaw),
            skill=decision.skill.encode("ascii"),
            packet=bytes(decision.packet),
            intercept_seconds=decision.interceptSeconds,
            kick_heading=decision.kickHeading,
            ball_obstacle=decision.ballObstacle,
            restart_ball_path=decision.restartBallPath,
            approach=decision.approach,
            duel_path=decision.duelPath,
            arm_mask=decision.arm_mask,
        )

    def apply_restart_limits(self, frame, session) -> None:
        """Carry referee spacing and staging constraints into the movement planner."""
        restart = session.restart_
        data = session.data
        side_restarts = (set_play.Kind_throwIn, set_play.Kind_corner)
        self.staging = bool(
            self.skill in (b"restart_position", b"corner_staging")
            and restart.kind in side_restarts
            and data.restartPlan
            and restart.own
            and restart.owner == frame.self_id
            and not restart.departed
            and restart.anchorKnown
            and not frame.stopped
        )
        self.own_half = frame.state == 1 and not frame.penalty and not frame.restart
        if data.restartPlan and not restart.own:
            self.exclude_box = frame.restart == set_play.Kind_goalKick
            if restart.anchorKnown:
                self.ball_obstacle = restart.anchor
                self.exclusion_radius = set_play.restart_clearance(frame.pitch.circleRadius)
            elif self.skill == b"restart_position" and frame.restart in side_restarts:
                self.side_limit = blind_side_limit(
                    frame.pitch.length * 0.5,
                    frame.pitch.width * 0.5,
                    frame.pitch.circleRadius,
                    frame.restart == set_play.Kind_corner,
                )
        elif data.isOpponentKickingOff or (self.own_half and frame.kickingTeam != frame.team):
            self.ball_obstacle = Point()
            self.exclusion_radius = frame.pitch.circleRadius + 0.12

    def execute(self, ctx, player):
        if getattr(player, "motion_backend", None) == "bhuman":
            player.execute_reference(ctx, self)
            if (
                self.action == Action.HOLD
                and not getattr(player, "motion_simulation", True)
                and ctx.get("localization.quality") == "poor"
                and ctx.match.localization_valid
                and not ctx.match.penalized
                and not player.is_fallen
                and not ctx.game.is_stopped()
                and ctx.get("referee.link") == "online"
            ):
                player.scan_field(ctx)
                return
        elif self.action == Action.KICK:
            skill = self.skill.decode("ascii")
            if skill.endswith("clear") or skill.startswith("clear_"):
                skill = "clear"
            elif skill.endswith("shot"):
                skill = "shoot"
            player.attack(
                ctx,
                (self.target.x, self.target.y),
                power=visual_kick_power(skill, self.length),
                plan=PlannedKick(
                    self.speed,
                    bool(self.strong),
                    bool(self.just_hit),
                    self.avoidance_side,
                    self.token,
                    self.intercept_seconds,
                ),
            )
        elif self.action == Action.WALK:
            from geometry_msgs.msg import Pose2D

            pose = Pose2D(x=self.target.x, y=self.target.y, theta=self.target.theta)
            pace = (
                {"direct_velocity": Velocity(self.velocity.x, self.velocity.y, self.velocity.theta)}
                if self.paced
                else {}
            )
            if self.paced and self.intercept_seconds > 0.0:
                pace["intercept_seconds"] = self.intercept_seconds
            if self.ball_obstacle is not None:
                pace["ball_obstacle"] = Obstacle(
                    self.ball_obstacle.x, self.ball_obstacle.y, POSITION_BALL_CLEARANCE_M
                )
            if self.skill == b"corner_staging":
                player.walk_to(ctx, pose, avoid_ball=False, field_margin=-0.70, **pace)
            elif self.skill == b"guard" and (ctx.game.is_penalty_kick() or ctx.game.is_penalty_shootout()):
                player.walk_to(ctx, pose, avoid_ball=False, field_margin=0.0)
            else:
                player.walk_to(ctx, pose, avoid_ball=bool(self.avoid_ball), **pace)
        elif self.action == Action.SEARCH:
            player.search_ball(ctx)
        else:
            player.reset_action()
        if self.skill == b"receive":
            player.track_pass_ball(ctx, self.look.x, self.look.y)
        elif self.focus:
            player.look_at_field_point(ctx, self.look.x, self.look.y)
        else:
            player.look_at_ball(ctx)
