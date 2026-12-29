"""Per-frame match strategy shared by K1 source mode, Studio players and Agents."""

from dataclasses import dataclass, field
from enum import Enum

from .five_player_strategy import MatchStrategy
from .formation import FivePlayerFormation
from .framework.context import Context
from .framework.context.domains.referee.state import GameState, SetPlay
from .framework.navigation import Obstacle
from .framework.perception.brain.strategy import MatchPolicy
from .framework.perception.brain.strategy.utils.set_play import restart_clearance
from .match.positioning import clamp_position_to_field as _clamp_position_to_field
from .match.positioning import guard_pose as _compute_guard_pose
from .match.positioning import make_ball_facing_pose as _make_ball_facing_pose  # noqa: F401
from .match.positioning import ready_pose as _compute_ready_pose
from .match.positioning import restart_defense_pose as _compute_restart_defense_pose
from .match.positioning import retreat_pose as _compute_retreat_pose
from .match.positioning import support_pose as _compute_support_pose
from .match.roles import Role, assign_roles
from .match.roles import ball_position_for_team as _get_ball_position
from .match.roles import collect_players as _collect_players_for_role_assignment
from .match.roles import compute_team_roles as _compute_team_roles
from .match.roles import select_keeper as _get_goalkeeper_id
from .param import RESTART_KICK_FORWARD_M, RESTART_KICK_SIDE_M
from .player import Player
from .utils.geometry import distance_between_points
from .utils.kick_power import visual_kick_power


class Phase(Enum):
    NORMAL = "normal"
    OUR_KICKOFF = "our_kickoff"
    OPP_KICKOFF = "opp_kickoff"
    OUR_SET_PLAY = "our_set_play"
    OPP_SET_PLAY = "opp_set_play"
    READY = "ready"
    STOPPED = "stopped"


@dataclass
class StrategyState:
    """Cross-frame strategy memory, separate from Context observations and Player execution."""

    identity: tuple[int, int] | None = None
    team_roles: dict[int, Role] = field(default_factory=dict)
    formation: FivePlayerFormation = field(default_factory=FivePlayerFormation)

    five_player: MatchStrategy | None = None
    policy: MatchPolicy | None = None

    @property
    def role(self) -> Role:
        """Read the local role or INACTIVE when excluded."""
        if self.identity is None:
            return Role.INACTIVE
        return self.team_roles.get(self.identity[1], Role.INACTIVE)

    @property
    def attacker_id(self) -> int | None:
        """Return the sole attacker number or None if unassigned."""
        return next(
            (pid for pid, role in self.team_roles.items() if role == Role.ATTACKER),
            None,
        )

    def update_role_assignment(self, ctx: Context, player: Player) -> None:
        """Recompute roles and carry the attacker forward only for an unchanged identity."""
        identity = (ctx.team_id, ctx.player_id)
        previous_attacker_id = self.attacker_id if identity == self.identity else None
        five_playing = (
            ctx.game is not None and ctx.game.players_per_team == 5 and ctx.game.state == GameState.PLAYING
        )
        if identity != self.identity or (self.formation.slots and not five_playing):
            self.formation = FivePlayerFormation()
        if five_playing:
            self.team_roles = _compute_team_roles(ctx, player, previous_attacker_id, self.formation)
        else:
            self.team_roles = _compute_team_roles(ctx, player, previous_attacker_id)
        self.identity = identity


def _uses_five_player_strategy(game, store: StrategyState, player: Player) -> bool:
    if getattr(player, "motion_backend", "bhuman") == "booster":
        return False
    if game is None:
        # Keep the session alive until the referee stream resumes.
        return store.five_player is not None
    return game.players_per_team == 5 or (game.is_penalty_shootout() and 1 <= game.players_per_team <= 5)


def play_frame(ctx: Context, store: StrategyState, player: Player, broadcast) -> None:
    """Select the match phase, assign roles, check readiness, act and broadcast. Read ctx as an immutable
    observation. Keep identity and roles in store. Player owns local skill progress.
    """
    if _uses_five_player_strategy(ctx.game, store, player):
        _play_five(ctx, store, player, broadcast)
        return
    store.five_player = None
    # Read the phase from the current referee snapshot.
    phase = get_phase(ctx)
    # Compute roles independently from local and teammate state.
    store.update_role_assignment(ctx, player)

    # Skip actions when unready but still broadcast.
    if ensure_ready_to_act(ctx, player):
        health = ctx.get("perception.health")
        if health and (health.hold or health.limited or ctx.get("referee.link") == "late"):
            player.reset_action()
            broadcast(ctx, role=Role.INACTIVE, is_fallen=player.is_fallen)
            return
        # Execute only the local role for the current phase.
        if phase == Phase.READY:
            act_ready(ctx, player)
        elif phase == Phase.STOPPED:
            act_stopped(ctx, store, player)
        elif phase == Phase.OUR_KICKOFF:
            act_our_kickoff(ctx, store, player)
        elif phase == Phase.OPP_KICKOFF:
            act_opponent_kickoff(ctx, store, player)
        elif phase == Phase.OUR_SET_PLAY:
            act_our_set_play(ctx, store, player)
        elif phase == Phase.OPP_SET_PLAY:
            act_opponent_set_play(ctx, store, player)
        else:
            act_normal_play(ctx, store, player)

    # Share local state for teammate coordination.
    broadcast(ctx, role=store.role, is_fallen=player.is_fallen)


def _play_five(ctx: Context, store: StrategyState, player: Player, broadcast) -> None:
    identity = (ctx.team_id, ctx.player_id)
    if store.identity != identity or (
        store.five_player is not None and ctx.now < store.five_player.session.nowSeconds
    ):
        store.five_player = None
    store.identity = identity
    shootout = ctx.game is not None and ctx.game.is_penalty_shootout()
    if shootout and (
        ctx.game.state in (GameState.INITIAL, GameState.FINISHED)
        or ctx.match.penalized
        or not ctx.game.has_kicking_team()
    ):
        player.reset_action()
        if store.five_player is not None:
            store.five_player.suspend(ctx.now)
        store.team_roles = {}
        return
    ready = ensure_ready_to_act(ctx, player)
    if ctx.game is None or not 1 <= ctx.player_id <= 5:
        if ready:
            player.reset_action()
        if store.five_player is not None:
            store.five_player.suspend(ctx.now)
        store.team_roles = {}
        return
    if ready and (ctx.field is None or ctx.self_pose is None):
        player.reset_action()
        ready = False
    if store.five_player is None:
        store.five_player = MatchStrategy(policy=store.policy)
    keeper = _get_goalkeeper_id(ctx)
    if store.policy and store.policy.fielded_players and not player.motion_simulation and not shootout:
        # The practice roster cannot promote an outfielder to the GC role.
        team = ctx.game.get_team_state(ctx.team_id)
        keeper = team.goalkeeper if team else None
    feedback = getattr(player, "kick_feedback", None)
    if feedback is None:
        feedback = dict(
            execution=player.kick_execution,
            visual_executing=getattr(player, "visual_kick_executing", False),
            visual_acknowledged=getattr(player, "visual_kick_acknowledged", None),
            visual_cancel_pending=getattr(player, "visual_kick_exit_pending", False),
        )
    decision = store.five_player.step(
        ctx,
        keeper,
        player.visual_kick_active,
        simulation=player.motion_simulation,
        backend="bhuman",
        motion_ready=bool(ready),
        upright=not player.is_fallen,
        kick_speed_supported=getattr(player, "kick_speed_supported", True),
        **feedback,
    )
    if not ready:
        store.team_roles = {}
        # Advertise loss of availability on the same sequence and budget as play.
        if (
            not shootout
            and not ctx.match.penalized
            and not ctx.game.is_stopped()
            and not ctx.game.is_timeout()
            and ctx.game.state in (GameState.READY, GameState.SET, GameState.PLAYING)
            and ctx.game.is_active_player(ctx.team_id, ctx.player_id)
            and broadcast(
                ctx, role=Role.INACTIVE, is_fallen=player.is_fallen, tactics_packet=bytes(decision.packet)
            )
        ):
            store.five_player.sent()
        return
    if shootout:
        role = Role.ATTACKER if ctx.game.kicking_team == ctx.team_id else Role.GUARD
        store.team_roles = {decision.owner: role} if decision.owner else {}
        decision.execute(ctx, player)
        return
    positions, _ = _collect_players_for_role_assignment(ctx, player)
    if store.policy and store.policy.fielded_players and not player.motion_simulation:
        positions = {n: pose for n, pose in positions.items() if n in store.policy.fielded_players}
    store.team_roles = assign_roles(positions, keeper, decision.owner)
    decision.execute(ctx, player)
    if broadcast(ctx, role=store.role, is_fallen=player.is_fallen, tactics_packet=bytes(decision.packet)):
        store.five_player.sent()


# Match phases


def get_phase(ctx: Context) -> Phase:
    """Use the referee state. Release a regular kickoff only when kicking_team clears."""
    game = ctx.game
    if game is None or game.is_stopped() or game.is_timeout():
        return Phase.STOPPED
    if game.state == GameState.READY:
        return Phase.READY
    if game.state != GameState.PLAYING:
        return Phase.STOPPED
    if game.is_set_play_active() and game.has_kicking_team():
        if game.is_restart_for_team(ctx.team_id):
            return Phase.OUR_SET_PLAY
        return Phase.OPP_SET_PLAY
    kickoff = _get_kickoff_owner(ctx)
    if kickoff == "ours":
        return Phase.OUR_KICKOFF
    if kickoff == "opponent":
        return Phase.OPP_KICKOFF
    return Phase.NORMAL


def act_ready(ctx: Context, player: Player) -> None:
    """Track the READY target while watching the ball."""
    player.walk_to(ctx, _compute_ready_pose(ctx), avoid_ball=False)
    player.look_at_ball(ctx)


def act_stopped(ctx: Context, store: StrategyState, player: Player) -> None:
    """Stop match actions."""
    player.reset_action()
    player.look_at_ball(ctx)


def act_normal_play(ctx: Context, store: StrategyState, player: Player) -> None:
    """Execute local attack, goalkeeping or support."""
    role = store.role
    if role == Role.ATTACKER:
        _attack(ctx, player)
    elif role == Role.GUARD:
        player.walk_to(ctx, _compute_guard_pose(ctx))
    elif role == Role.SUPPORT:
        player.walk_to(ctx, _compute_support_pose(ctx, store))
    else:
        player.reset_action()
    player.look_at_ball(ctx)


def act_our_kickoff(ctx: Context, store: StrategyState, player: Player) -> None:
    """Only the selected attacker takes our kickoff."""
    if store.role == Role.ATTACKER:
        _attack(ctx, player)
    else:
        player.reset_action()
    player.look_at_ball(ctx)


def act_opponent_kickoff(ctx: Context, store: StrategyState, player: Player) -> None:
    """Hold position until the referee releases the opposing kickoff."""
    player.reset_action()
    player.look_at_ball(ctx)


def act_our_set_play(ctx: Context, store: StrategyState, player: Player) -> None:
    """Let our attacker take the restart while others adopt their assigned positions."""
    act_normal_play(ctx, store, player)


def act_opponent_set_play(ctx: Context, store: StrategyState, player: Player) -> None:
    """In 3v3 defend opposing throws by jersey. Otherwise retreat without touching the ball."""
    ball = _get_ball_position(ctx)
    out_restarts = (SetPlay.THROW_IN, SetPlay.CORNER_KICK, SetPlay.GOAL_KICK)
    if store.role == Role.INACTIVE:
        player.reset_action()
    elif (
        ball is not None
        and ctx.field is not None
        and ctx.game.players_per_team == 3
        and ctx.game.set_play in out_restarts
    ):
        # Plan positioning and avoidance around the same restart point.
        target = _compute_restart_defense_pose(ctx, ball)
        player.walk_to(ctx, target, ball_obstacle=Obstacle(*ball, restart_clearance(ctx.field.circleRadius)))
    else:
        player.walk_to(ctx, _compute_retreat_pose(ctx))
    player.look_at_ball(ctx)


# Actions within each phase


def _attack(ctx: Context, player: Player) -> None:
    """Shoot when possible, play short on kickoffs and indirect restarts, or search without a local ball."""
    game = ctx.game
    kickoff_owner = _get_kickoff_owner(ctx)
    # Even the attacker must not touch the ball on opposing restarts.
    opponent_has_restart = kickoff_owner == "opponent" or (
        game is not None and game.is_set_play_active() and game.is_restart_for_opponent(ctx.team_id)
    )
    if opponent_has_restart:
        player.reset_action()
        return

    # Search if local ball, field or pose is unavailable. The team ball can guide search.
    if ctx.ball is None or not ctx.ball.is_known or ctx.field is None or ctx.self_pose is None:
        player.search_ball(ctx)
        return
    # Play short on our kickoff, indirect free kick or throw. Otherwise shoot.
    short_kick = kickoff_owner == "ours" or (
        game is not None
        and game.is_restart_for_team(ctx.team_id)
        and game.set_play in (SetPlay.INDIRECT_FREE_KICK, SetPlay.THROW_IN)
    )
    if short_kick:
        ball_x, ball_y = ctx.ball.field_x, ctx.ball.field_y
        pass_target_x = ball_x + RESTART_KICK_FORWARD_M
        pass_target_y = ball_y + (-RESTART_KICK_SIDE_M if ball_y > 0.0 else RESTART_KICK_SIDE_M)
        kick_target_position, kick_action = (
            _clamp_position_to_field(ctx, pass_target_x, pass_target_y),
            "pass",
        )
    else:
        kick_target_position, kick_action = (ctx.field.length / 2.0, 0.0), "shoot"

    # Select visual kick power from target distance to avoid overshooting.
    kick_distance = distance_between_points(ctx.ball.field_x, ctx.ball.field_y, *kick_target_position)
    player.attack(ctx, kick_target_position, power=visual_kick_power(kick_action, kick_distance))


# Readiness and referee transitions


def ensure_ready_to_act(ctx: Context, player: Player) -> bool:
    """Check recovery and motion mode under referee constraints before localizing or acting."""
    game = ctx.game
    if (
        game is None
        or game.is_stopped()
        or game.is_substitute(ctx.team_id, ctx.player_id)
        or game.state == GameState.FINISHED
    ):
        player.reset_action()
        return False

    allow_get_up = game.allows_body_motion() and not ctx.match.penalized
    # A goal can change PLAYING to READY mid-get-up. reset_action() would
    # revoke the runner's recovery lease even if regranted in this same tick.
    # Real revocations (including intervening STOPs) still go via the GC epoch.
    keep_recovery = player.action == "recover" and allow_get_up
    if ctx.match.repositioned or (
        ctx.match.referee_changed and player.action != "localization" and not keep_recovery
    ):
        player.reset_action()

    # Recovery and mode changes require permission. Scanning and tracking always require ready motion.
    if not player.ensure_ready(
        allow_get_up=allow_get_up,
        allow_mode_switch=not ctx.match.penalized,
    ):
        return False
    if ctx.match.penalized or game.is_timeout() or game.state == GameState.INITIAL:
        if player.ensure_localized(ctx):
            player.reset_action()
            player.look_at_ball(ctx)
        return False
    return player.ensure_localized(ctx)


# Game state queries


def _get_kickoff_owner(ctx: Context) -> str | None:
    """Only the referee clearing kicking_team releases a kickoff. Do not infer release from time or
    displacement.
    """
    game = ctx.game
    if (
        game is None
        or game.state != GameState.PLAYING
        or game.is_stopped()
        or game.is_timeout()
        or game.set_play != SetPlay.NONE
        or not game.has_kicking_team()
    ):
        return None
    return "ours" if game.is_restart_for_team(ctx.team_id) else "opponent"
