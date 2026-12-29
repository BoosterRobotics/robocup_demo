"""Match policy is validated once per session. Durations are seconds, lengths metres."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from ..reference_perception.physics import ROLL_DECELERATION


@dataclass(frozen=True)
class MatchPolicy:
    radio_version: int = 4
    # None selects the historical platform default. Joint/ball dynamics
    # must not implicitly change radio arbitration or opening timeouts.
    coordinate_claims: bool | None = None
    opening_tolerance: bool | None = None
    clock_retry: float = 0.15
    projection: float = 0.50
    receiver_age: float = 1.50
    opening_ack_age: float = 1.25
    claim_age: float = 1.25
    offer_age: float = 2.50
    opening_deadline: float = 6.0
    restart_replan: float = 0.35
    pass_deceleration: float = 0.30
    opening_deceleration: float = 0.30
    repeat_window: float = 0.045
    # Optional K1 short-sided practice roster, never a substitute for GC eligibility.
    fielded_players: tuple[int, ...] | None = None
    # Physical K1, open play only. Keep the last playable kick through contact.
    first_touch_priority: bool = True
    # Platforms without a separate rolling calibration retain their pass-specific receiver model.
    roll_deceleration: float | None = None
    studio_tactics: bool = False

    @property
    def prediction_deceleration(self) -> float:
        return self.roll_deceleration if self.roll_deceleration is not None else ROLL_DECELERATION

    def __post_init__(self):
        if type(self.radio_version) is not int or self.radio_version not in (4, 5):
            raise ValueError("radio_version must be 4 or 5")
        for name, value in vars(self).items():
            if name == "studio_tactics":
                if type(value) is not bool:
                    raise ValueError("Expected boolean: studio_tactics")
                continue
            if name == "roll_deceleration" and value is None:
                continue
            if name == "fielded_players":
                if value is not None:
                    if (
                        not isinstance(value, (list, tuple))
                        or not value
                        or any(type(p) is not int or not 1 <= p <= 5 for p in value)
                        or len(set(value)) != len(value)
                    ):
                        raise ValueError("fielded_players must contain distinct numbers from 1 to 5")
                    object.__setattr__(self, name, tuple(sorted(value)))
                continue
            if name in ("coordinate_claims", "opening_tolerance"):
                if value is not None and type(value) is not bool:
                    raise ValueError(f"Expected boolean or null: {name}")
                continue
            if name == "first_touch_priority":
                if type(value) is not bool:
                    raise ValueError(f"Expected boolean: {name}")
                continue
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"Invalid numeric policy: {name}")
        if not (
            0 <= self.clock_retry <= 0.25
            and 0 <= self.projection <= 0.5
            and 0.1 <= self.opening_ack_age <= self.receiver_age <= 1.5
            and 0 < self.claim_age <= 1.25
            and self.receiver_age <= self.offer_age <= 2.5
            and 3.8 <= self.opening_deadline <= 8.0
            and 0.15 <= self.restart_replan <= 0.6
            and 0.1 <= self.prediction_deceleration <= 1.5
            and 0.1 <= self.pass_deceleration <= 1.5
            and 0.1 <= self.opening_deceleration <= 1.5
            and 0 <= self.repeat_window <= 0.06
        ):
            raise ValueError("Match policy outside timing or physical bounds")


DEFAULT = MatchPolicy()
SIMULATION = MatchPolicy(pass_deceleration=0.95, opening_deceleration=0.75)


def load_policy(root: Path, platform: str, scenario="5v5") -> MatchPolicy:
    if platform not in ("k1", "studio", "mujoco") or scenario not in ("5v5", "3v3", "shootout"):
        raise ValueError("Unsupported platform or scenario")
    values = asdict(DEFAULT if platform == "k1" else SIMULATION)
    for path in (
        root / "defaults.json",
        root / "scenarios" / f"{scenario}.json",
        root / "platforms" / f"{platform}.json",
        root / "local" / f"{platform}.json",
    ):
        if not path.exists():
            continue
        layer = json.loads(path.read_text())
        if not isinstance(layer, dict) or layer.keys() - values.keys():
            raise ValueError(f"Unknown policy fields in {path}")
        values.update(layer)
    if platform != "studio" and values["studio_tactics"]:
        raise ValueError("studio_tactics requires the Studio platform")
    return MatchPolicy(**values)


@dataclass(frozen=True, slots=True)
class PeerValidity:
    """Do not turn a cached pose, extrapolated pose or visual match into an ACK."""

    age: float
    available: bool
    trusted: bool
    upright: bool
    pose_stable: bool
    policy: MatchPolicy

    @property
    def formation(self):
        return self.available and 0 <= self.age < 5.0

    @property
    def election(self):
        return self.formation and self.trusted and self.pose_stable

    @property
    def receiver(self):
        return self.election and self.upright and self.age <= self.policy.receiver_age

    @property
    def offer(self):
        return self.election and self.upright and self.age <= self.policy.offer_age

    def rejection(self, deadline):
        if not self.available:
            return "unavailable"
        if not self.trusted:
            return "clock"
        if not self.pose_stable:
            return "pose_jump"
        if not self.upright:
            return "fallen"
        if not 0.0 <= self.age < deadline:
            return "expired"
        return ""


def validity(session, mate) -> PeerValidity:
    from .utils.team_play import upright

    return PeerValidity(
        session.teamReportAge(mate),
        mate.isAlive and mate.coordination.poseValid,
        mate.trustedSourceTime,
        upright(mate.intent),
        # Elapsed time alone cannot confirm a teammate's new pose. Require
        # a post-jump report for elections, pass claims and visual association.
        mate.timeLastCom.value >= mate.pose_jump_until - 0.75,
        session.policy,
    )
