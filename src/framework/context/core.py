"""Manage observation buffers, synchronization and the observer pipeline. Strategy memory and Player action
progress live outside Context.
"""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from .domains.match import MatchObserver, MatchState

if TYPE_CHECKING:
    from geometry_msgs.msg import Pose2D
    from vision_msgs.msg import Detection2DArray

    from .domains.ball.state import BallState, TeamBallState
    from .domains.camera import CameraParams
    from .domains.field import FieldDimensions
    from .domains.referee.state import GameControlState
    from ..communication import TeammateState
    from ..navigation import Obstacle


class ContextObserver(Protocol):
    """Compute derived state from the current frame."""

    def update(self, context: "Context") -> None: ...


@runtime_checkable
class RegisteringContextObserver(ContextObserver, Protocol):
    """Declare extra state when joining the observer pipeline."""

    def register_context(self, context: "Context") -> None: ...


_IMMUTABLE_TYPES = frozenset((tuple, str, bytes, float, int, bool, type(None)))


def _copy_value(value: Any) -> Any:
    if type(value) in _IMMUTABLE_TYPES:
        return value
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, list):
        return list(value)
    try:
        return copy.copy(value)
    except Exception:
        return value


_EMPTY_MATCH = MatchState()  # Frozen; only used before the match observer runs.
_BUILTIN_KEYS = {
    "game",
    "self_pose",
    "ball",
    "teammates",
    "obstacles",
    "detections",
    "camera",
    "field",
    "set_phase_ball_pose",
}
_BUILTIN_DEFAULTS = {
    "game": None,
    "self_pose": None,
    "teammates": {},
    "detections": None,
    "camera": None,
    "field": None,
}


@dataclass(frozen=True)
class _ObserverEntry:
    priority: int
    order: int
    observer: ContextObserver


class Context:
    """Register state, topics and observers at startup. Each snapshot copies callback inputs once, runs the
    observers, and returns a stable frame shared by strategy and Player. Later callbacks affect only
    subsequent frames.
    """

    def __init__(
        self,
        player_id: int = 0,
        team_id: int = 0,
        *,
        now: float = 0.0,
        dt: float = 0.0,
        game: GameControlState | None = None,
        self_pose: Pose2D | None = None,
        # Local tracking, including short memory, drives pursuit, visual kicks and gaze.
        # Only fresh sightings are broadcast. Roles prefer this estimate, then team_ball.
        ball: BallState | None = None,
        teammates: dict[int, TeammateState] | None = None,
        # Field-space obstacle disks include a clearance margin.
        # Player may add temporary ball exclusion zones to a copy for a single move.
        obstacles: list[Obstacle] | None = None,
        detections: Detection2DArray | None = None,
        camera: CameraParams | None = None,
        field: FieldDimensions | None = None,
        # Last local SET ball position in field coordinates (Pose2D x/y only).
        # Refresh or clear during SET; freeze on exit to guide yielding and search.
        # Only the referee authorizes contact. Clear on placement, INITIAL or missing game state.
        set_phase_ball_pose: Pose2D | None = None,
        values: dict[str, object] | None = None,
        registered_keys: frozenset[str] | set[str] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.player_id = int(player_id)
        self.team_id = int(team_id)
        self._registered: set[str] = set(registered_keys or ())
        self._values: dict[str, object] = {}
        self._observers: list[_ObserverEntry] = []
        self._observer_order = 0
        self._last_tick: float | None = None
        self._frame_values: dict[str, object] = dict(values or {})
        self._set_frame(
            now=now,
            dt=dt,
            game=game,
            self_pose=self_pose,
            ball=ball,
            teammates=teammates,
            obstacles=obstacles,
            detections=detections,
            camera=camera,
            field=field,
            set_phase_ball_pose=set_phase_ball_pose,
        )

        if registered_keys is None:
            for key, default in _BUILTIN_DEFAULTS.items():
                self.register(key, default)
            # Also support constructing a ready-to-use current-frame Context in
            # tests or small integrations. Observer registration still supplies
            # defaults for values that were not provided here.
            for key in _BUILTIN_KEYS:
                value = getattr(self, key)
                if value is not None:
                    self._values[key] = _copy_value(value)
        else:
            self._values = {
                key: _copy_value(value) for key, value in self._frame_values.items()
            }

    def _set_frame(
        self,
        *,
        now: float,
        dt: float,
        game: GameControlState | None,
        self_pose: Pose2D | None,
        ball: BallState | None,
        teammates: dict[int, TeammateState] | None,
        obstacles: list[Obstacle] | None,
        detections: Detection2DArray | None,
        camera: CameraParams | None,
        field: FieldDimensions | None,
        set_phase_ball_pose: Pose2D | None,
    ) -> None:
        self.now = float(now)
        self.dt = float(dt)
        self.game = game
        self.self_pose = self_pose
        self.ball = ball
        self.teammates = {} if teammates is None else teammates
        self.obstacles = [] if obstacles is None else obstacles
        self.detections = detections
        self.camera = camera
        self.field = field
        self.set_phase_ball_pose = set_phase_ball_pose

    def get(self, key: str, default: Any = None) -> Any:
        if key in _BUILTIN_KEYS:
            return getattr(self, key)
        return self._frame_values.get(key, default)

    def set(self, key: str, value: Any) -> None:
        if key in _BUILTIN_KEYS:
            setattr(self, key, value)
            return
        if key not in self._registered:
            raise KeyError(f"context state is not registered: {key}")
        self._frame_values[key] = value

    def __getitem__(self, key: str) -> Any:
        return self.get(key)

    def __setitem__(self, key: str, value: Any) -> None:
        self.set(key, value)

    @property
    def values(self) -> dict[str, object]:
        """Extension state for this frame. Callers normally use get()."""
        return self._frame_values

    @property
    def registered_keys(self) -> frozenset[str]:
        return frozenset(self._registered)

    @property
    def team_ball(self) -> TeamBallState | None:
        """Fuse local and teammate sightings in field coordinates for roles, positioning, avoidance and
        search. Robots can disagree briefly. Use ctx.ball for robot-relative kicks.
        """
        return self.get("team_ball")

    @property
    def match(self) -> MatchState:
        return self.get("match", _EMPTY_MATCH)

    @property
    def ball_memory(self) -> TeamBallState | None:
        """Historical search and gaze hint only. Never use it for kicks or broadcasts."""
        return self.get("ball_memory")

    def confirm_localization(self, pose: Pose2D, generation: int) -> None:
        """Store the localization result and request generation atomically. Validate on the next frame."""
        with self._lock:
            for entry in self._observers:
                observer = entry.observer
                if (
                    isinstance(observer, MatchObserver)
                    and generation != observer.localization_generation
                ):
                    return
            self.update("self_pose", pose)
            self.update("localization.confirmed_generation", generation)

    # Framework registration and input handling

    def register(self, key: str, default: object = None) -> None:
        """Register a state key without replacing an existing value."""
        with self._lock:
            if key not in self._registered:
                self._registered.add(key)
                self._values[key] = _copy_value(default)

    def update(self, key: str, value: object) -> None:
        """Update a registered input. Reject unknown keys to catch misspelled topics."""
        with self._lock:
            if key not in self._registered:
                raise KeyError(f"context state is not registered: {key}")
            self._values[key] = _copy_value(value)

    def register_observer(
        self, observer: ContextObserver, *, priority: int = 100
    ) -> None:
        """Append an observer to the frame pipeline."""
        if isinstance(observer, RegisteringContextObserver):
            observer.register_context(self)
        with self._lock:
            self._observer_order += 1
            self._observers.append(
                _ObserverEntry(priority, self._observer_order, observer)
            )
            self._observers.sort(key=lambda item: (item.priority, item.order))

    def register_domains(self, *observers: ContextObserver) -> None:
        for observer in observers:
            self.register_observer(observer)

    def set_player_team(
        self, player_id: int | None = None, team_id: int | None = None
    ) -> None:
        with self._lock:
            if player_id is not None:
                self.player_id = int(player_id)
            if team_id is not None:
                self.team_id = int(team_id)

    def identity(self) -> tuple[int, int]:
        with self._lock:
            return self.player_id, self.team_id

    def set_self_pose(self, pose: Pose2D | None) -> None:
        self.update("self_pose", pose)

    def set_detections(self, detections: Detection2DArray | None) -> None:
        self.update("detections", detections)

    def set_camera(self, camera: CameraParams | None) -> None:
        self.update("camera", camera)

    def set_field(self, field_dimensions: FieldDimensions | None) -> None:
        self.update("field", field_dimensions)

    def set_teammates(self, teammates: dict[int, TeammateState]) -> None:
        self.update("teammates", teammates)

    def snapshot(
        self,
        now: float | None = None,
        *,
        advance_clock: bool = True,
        inputs: dict[str, object] | None = None,
    ) -> "Context":
        """Copy inputs, run observers and return a stable frame. Merge tick-local inputs such as UDP reports
        before observers run, without updating the callback cache or advancing the clock twice. Strategy
        memory is separate.
        """
        tick_now = time.monotonic() if now is None else float(now)
        with self._lock:
            registered = frozenset(self._registered)
            if inputs:
                unknown = inputs.keys() - (_BUILTIN_KEYS | registered)
                if unknown:
                    raise KeyError(
                        f"context state is not registered: {sorted(unknown)}"
                    )
            previous = self._last_tick if advance_clock else None
            if advance_clock:
                self._last_tick = tick_now
            values = {key: _copy_value(value) for key, value in self._values.items()}
            observers = tuple(self._observers)
            player_id, team_id = self.player_id, self.team_id

        if inputs:
            values.update({key: _copy_value(value) for key, value in inputs.items()})
        frame_inputs = {key: values.pop(key) for key in _BUILTIN_KEYS if key in values}
        frame = Context(
            player_id=player_id,
            team_id=team_id,
            now=tick_now,
            dt=0.0 if previous is None else max(0.0, tick_now - previous),
            values=values,
            registered_keys=registered,
            **frame_inputs,
        )
        for entry in observers:
            entry.observer.update(frame)
        return frame
