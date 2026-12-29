"""Five-player strategy implemented entirely in Python.

The strategy keeps one session per robot with explicitly composed behaviors.
"""

from .state import Pitch, Pose2D
from .strategy import Strategy
from . import active_player, receive_pass, set_play, team_play
from .adapter import Decision, Frame, Obstacle, Peer, Session
from .policy import MatchPolicy, load_policy

__all__ = [
    "Decision", "Frame", "MatchPolicy", "Obstacle", "Peer", "Session", "load_policy",
    "Pitch", "Pose2D", "Strategy", "active_player", "receive_pass", "set_play", "team_play",
]
