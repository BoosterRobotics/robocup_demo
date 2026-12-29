"""Own match lifecycle transitions, penalties and global localization validity."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .referee.state import GamePhase, GameState, SetPlay

if TYPE_CHECKING:
    from ..core import Context


@dataclass(frozen=True)
class MatchState:
    """Facts for this frame, independent of action execution and strategy memory."""

    penalized: bool = False
    referee_changed: bool = False
    repositioned: bool = False
    ball_replaced: bool = False
    ball_stopped: bool = False
    localization_valid: bool = False
    localization_generation: int = 0


@dataclass(frozen=True)
class _RefereeState:
    identity: tuple[int, int]
    state: GameState
    phase: GamePhase
    penalized: bool
    substitute: bool
    stopped: bool
    set_play: SetPlay = field(compare=False)
    kicking_team: int = field(compare=False)


class MatchObserver:
    """Handle transitions before ball observers. Reject localization results from older requests."""

    def __init__(self) -> None:
        self._previous: _RefereeState | None = None
        self._generation = 0
        self._valid = False
        self._last_time: float | None = None

    @property
    def localization_generation(self) -> int:
        return self._generation

    def register_context(self, context: "Context") -> None:
        context.register("match", MatchState())
        context.register("localization.confirmed_generation")

    def update(self, ctx: "Context") -> None:
        game = ctx.game
        confirmed = ctx.get("localization.confirmed_generation")
        valid = confirmed == self._generation and ctx.self_pose is not None
        previous = self._previous
        rewound = self._last_time is not None and ctx.now < self._last_time
        self._last_time = ctx.now
        if game is None:
            if previous is not None or self._valid or rewound:
                self._generation += 1
            self._previous = None
            self._valid = False
            ctx.set("match", MatchState(
                ball_replaced=True, localization_generation=self._generation,
            ))
            return
        identity = (ctx.team_id, ctx.player_id)
        penalty = game.is_under_penalty(*identity)
        if game.players_per_team <= 0 and previous is not None and previous.identity == identity:
            penalty |= previous.penalized
        current = _RefereeState(
            identity=identity, state=game.state, phase=game.game_phase,
            penalized=penalty, substitute=game.is_substitute(*identity),
            stopped=game.is_stopped(), set_play=game.set_play, kicking_team=game.kicking_team,
        )
        changed = current != previous
        # Only possible repositioning requires relocalization. Keep pending requests across ordinary phase changes.
        repositioned = rewound or (changed and (
            previous is None or current.identity != previous.identity
            or (previous.phase != current.phase and GamePhase.PENALTY_SHOOT_OUT in (previous.phase, current.phase))
            or (current.state == GameState.INITIAL and current.state != previous.state)
            or (game.is_timeout() and previous.phase != current.phase)
            or (previous.phase == GamePhase.TIMEOUT and not game.is_timeout() and valid)
            or (penalty and not previous.penalized)
            or current.substitute != previous.substitute
            or (previous.penalized and not penalty and valid)
        ))
        # Clear ball history on successful localization to discard clues in the old coordinate system.
        ball_replaced = repositioned or (valid and not self._valid) or (previous is not None and (
            (changed and current.state in (GameState.INITIAL, GameState.READY))
            or (current.set_play != previous.set_play and current.set_play != SetPlay.NONE)
            or current.kicking_team != previous.kicking_team
        ))
        if repositioned:
            self._generation += 1
            valid = False
        self._previous, self._valid = current, valid
        ctx.set("match", MatchState(
            penalized=penalty, referee_changed=changed, repositioned=repositioned,
            ball_replaced=ball_replaced,
            ball_stopped=(previous is not None and previous.state != current.state
                          and current.state == GameState.SET),
            localization_valid=valid,
            localization_generation=self._generation,
        ))
