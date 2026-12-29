"""Entry point for Booster Studio and packaged Agents."""

from booster_agent_framework import AgentBase
from typing_extensions import override

from .framework.agent import SoccerAgentBase
from .framework.context import Context
from .player import Player
from .strategy import StrategyState, play_frame


class SoccerAgent(SoccerAgentBase, AgentBase):
    # Create fresh strategy memory on activation and reuse it for every tick of the session.
    store_type = StrategyState

    @override
    def play(self, ctx: Context, store: StrategyState, player: Player) -> None:
        play_frame(ctx, store, player, self.broadcast)
