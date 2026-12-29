"""Strategy representation of GameController v20+ state."""

from dataclasses import dataclass, field
from enum import Enum


MIN_GAMECONTROLLER_VERSION = 20
KICKING_TEAM_NONE = 255


def supports_game_controller_version(version: object) -> bool:
    return isinstance(version, int) and MIN_GAMECONTROLLER_VERSION <= version <= 255


class CompetitionType(Enum):
    """Competition size reported by the GameController."""

    SMALL = "SMALL"
    MIDDLE = "MIDDLE"
    LARGE = "LARGE"


class GamePhase(Enum):
    """Regulation, shootout, overtime or timeout."""

    NORMAL = "NORMAL"
    PENALTY_SHOOT_OUT = "PENALTY_SHOOT_OUT"
    EXTRA_TIME = "EXTRA_TIME"
    TIMEOUT = "TIMEOUT"


class GameState(Enum):
    """Main state used to select INITIAL, READY, SET, PLAY or FINISHED."""

    INITIAL = "INITIAL"
    READY = "READY"
    SET = "SET"
    PLAYING = "PLAYING"
    FINISHED = "FINISHED"


class SetPlay(Enum):
    """Restart type."""

    NONE = "NONE"
    DIRECT_FREE_KICK = "DIRECT_FREE_KICK"
    INDIRECT_FREE_KICK = "INDIRECT_FREE_KICK"
    PENALTY_KICK = "PENALTY_KICK"
    THROW_IN = "THROW_IN"
    GOAL_KICK = "GOAL_KICK"
    CORNER_KICK = "CORNER_KICK"


class Penalty(Enum):
    """Penalty code. A substitute is not an ordinary penalized player."""

    NONE = "NONE"
    ILLEGAL_POSITIONING = "ILLEGAL_POSITIONING"
    MOTION_IN_SET = "MOTION_IN_SET"
    MOTION_IN_STOP = "MOTION_IN_STOP"
    LOCAL_GAME_STUCK = "LOCAL_GAME_STUCK"
    INCAPABLE_ROBOT = "INCAPABLE_ROBOT"
    PICKED_UP = "PICKED_UP"
    BALL_HOLDING = "BALL_HOLDING"
    LEAVING_THE_FIELD = "LEAVING_THE_FIELD"
    PLAYING_WITH_ARMS_HANDS = "PLAYING_WITH_ARMS_HANDS"
    PUSHING = "PUSHING"
    SENT_OFF = "SENT_OFF"
    CAUTIONED = "CAUTIONED"
    SUBSTITUTE = "SUBSTITUTE"


@dataclass
class PlayerState:
    """Penalty and warning information for one player."""

    penalty: Penalty = Penalty.NONE
    secs_till_unpenalised: int = 0
    warnings: int = 0
    cautions: int = 0


@dataclass
class TeamState:
    """Score, keeper, communication budget and player status for one team."""

    team_number: int = 1
    field_player_colour: int = 0
    goalkeeper_colour: int = 0
    goalkeeper: int = 0
    score: int = 0
    penalty_shot: int = 0
    single_shots: int = 0
    message_budget: int = 0
    players: list[PlayerState] = field(default_factory=lambda: [PlayerState() for _ in range(20)])


@dataclass
class GameControlState:
    """Match state as seen by strategy."""

    version: int = MIN_GAMECONTROLLER_VERSION
    packet_number: int = 0
    players_per_team: int = 0
    competition_type: CompetitionType = CompetitionType.MIDDLE
    stopped: bool = False
    game_phase: GamePhase = GamePhase.NORMAL
    state: GameState = GameState.INITIAL
    set_play: SetPlay = SetPlay.NONE
    first_half: bool = True
    kicking_team: int = KICKING_TEAM_NONE
    secs_remaining: int = 0
    secondary_time: int = 0
    teams: list[TeamState] = field(default_factory=lambda: [TeamState(team_number=i + 1) for i in range(2)])

    arrival_ns: int = 0  # ROS time in Studio, monotonic receipt time on K1.
    received_wall_ns: int = 0  # Runner stamp, wall time on K1 and ROS time in Studio.
    motion_revocations: int = 0
    sub_state: str = ""  # Optional legacy STOP / GET_READY / SET metadata.
    restart_team: int | None = None
    controller_synced: bool = True
    controller_source: str = ""
    # Previous validated UDP arrivals in this stream, for team clock
    # conversion only. Never use them for motion permission or budgeting.
    clock_samples: tuple[tuple[int, int], ...] = ()

    def permits_motion_context(self, team_id: int, player_id: int) -> bool:
        return (supports_game_controller_version(self.version) and 0 < player_id <= self.players_per_team
                and self.state != GameState.FINISHED and not self.is_timeout()
                and not self.is_substitute(team_id, player_id) and not self.is_stopped())

    def is_game_state(self, state: GameState) -> bool:
        """Check the main state."""
        return self.state == state

    def is_timeout(self) -> bool:
        """Check for a timeout."""
        return self.game_phase == GamePhase.TIMEOUT

    def allows_body_motion(self) -> bool:
        """Whether the phase permits movement. Check individual penalties separately."""
        return (
            supports_game_controller_version(self.version)
            and self.state in (GameState.READY, GameState.PLAYING)
            and not self.is_stopped()
            and not self.is_timeout()
        )

    def is_penalty_shootout(self) -> bool:
        """Check for a penalty shootout."""
        return self.game_phase == GamePhase.PENALTY_SHOOT_OUT

    def is_stopped(self) -> bool:
        """Whether the referee requires all match actions to pause."""
        return self.stopped or (self.is_set_play_active() and self.sub_state == "STOP")

    def has_kicking_team(self) -> bool:
        """Whether the restart has an assigned team."""
        return self.kicking_team != KICKING_TEAM_NONE

    def is_kickoff_for_team(self, team_id: int) -> bool:
        """Whether the given team takes the regular kickoff."""
        return self.set_play == SetPlay.NONE and self.kicking_team == team_id

    def is_restart_for_team(self, team_id: int) -> bool:
        """Whether the specified team takes this restart."""
        return self.has_kicking_team() and self.kicking_team == team_id

    def is_restart_for_opponent(self, team_id: int) -> bool:
        """Whether the opponents take this restart."""
        return self.has_kicking_team() and self.kicking_team != team_id

    def is_set_play_active(self) -> bool:
        """Whether a set play other than an ordinary kickoff is active."""
        return self.set_play != SetPlay.NONE

    def is_set_play_for_team(self, team_id: int) -> bool:
        """Whether this set play belongs to the specified team."""
        return self.is_set_play_active() and self.kicking_team == team_id

    def is_general_free_kick(self) -> bool:
        """Check for a free kick, throw-in, goal kick or corner."""
        return self.set_play in {
            SetPlay.DIRECT_FREE_KICK,
            SetPlay.INDIRECT_FREE_KICK,
            SetPlay.THROW_IN,
            SetPlay.GOAL_KICK,
            SetPlay.CORNER_KICK,
        }

    def is_penalty_kick(self) -> bool:
        """Check for a penalty kick."""
        return self.set_play == SetPlay.PENALTY_KICK

    def is_active_player(self, team_id: int, player_id: int) -> bool:
        """Whether the player can take a tactical role."""
        player = self.get_player_state(team_id, player_id)
        if player is None:
            return False
        return player.penalty == Penalty.NONE

    def is_substitute(self, team_id: int, player_id: int) -> bool:
        """Check whether the player is a substitute."""
        player = self.get_player_state(team_id, player_id)
        if player is None:
            return True
        return player.penalty == Penalty.SUBSTITUTE

    def is_under_penalty(self, team_id: int, player_id: int) -> bool:
        """Check for any penalty other than substitution."""
        player = self.get_player_state(team_id, player_id)
        if player is None:
            return True
        return player.penalty not in (Penalty.NONE, Penalty.SUBSTITUTE)

    def get_team_state(self, team_id: int) -> TeamState | None:
        """Look up a team by its number."""
        for team in self.teams:
            if team.team_number == team_id:
                return team
        return None

    def get_player_state(self, team_id: int, player_id: int) -> PlayerState | None:
        """Find a player by team number and one-based jersey number."""
        team = self.get_team_state(team_id)
        if team is None:
            return None
        if player_id < 1 or player_id > len(team.players):
            return None
        return team.players[player_id - 1]
