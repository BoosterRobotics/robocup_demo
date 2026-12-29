from __future__ import annotations

import atexit
import os
from abc import abstractmethod
from pathlib import Path
from typing import Any, ClassVar

from ament_index_python.packages import get_package_share_directory
from booster_agent_framework import (
    AgentBase,
    AgentFeatures,
    DefaultStateIconComponent,
    LocaleString,
)

from ..player import Player
from ..team_processes import TeamProcesses
from .config import PlayerInfo, load_startup_config
from .context import Context
from .perception.brain.strategy.policy import load_policy
from .runtime import SoccerRuntime


class SoccerAgentBase(AgentBase):
    """Manage platform interaction. Subclasses implement match behavior in play."""

    # The runtime constructs fresh strategy memory on each activation.
    store_type: ClassVar[type[Any]]

    def __init__(self) -> None:
        super().__init__(AgentFeatures(enable_orchestration=False))
        self._team = TeamProcesses() if 'SOCCER_ROBOT_NAMES' in os.environ else None
        if self._team:
            self.setup_components()
            # The embedded interpreter can finalize on SIGINT before a lifecycle close arrives.
            atexit.register(self.on_agent_deactivated)
            return
        player_info, config = load_startup_config(self)
        self.logger.info(
            f"Agent startup parameters: player_info={player_info}, config={config}"
        )
        root = Path(get_package_share_directory("brain")) / "config"
        policy = load_policy(root, "studio" if config.is_virtual_robot else "k1")
        self._runtime = SoccerRuntime(
            player_info=player_info,
            config=config,
            play=self.play,
            create_store=lambda: self.store_type(policy=policy),
            logger=self.logger,
        )
        self.setup_components()

    @property
    def player_info(self) -> PlayerInfo:
        return self._runtime.player_info

    @abstractmethod
    def play(
        self,
        ctx: Context,
        store: Any,
        player: Player,
    ) -> None:
        """Read one frame, update private strategy memory, execute actions and broadcast explicitly."""
        raise NotImplementedError

    def broadcast(self, ctx: Context, *, role: int, is_fallen: bool, tactics_packet: bytes = b"") -> bool:
        """Strategy selects the message; runtime owns the transport."""
        runtime = self._runtime
        if tactics_packet:
            return runtime.broadcast(ctx, role=role, is_fallen=is_fallen, tactics_packet=tactics_packet)
        return runtime.broadcast(ctx, role=role, is_fallen=is_fallen)

    def on_agent_activated(self) -> None:
        if self._team:
            self._team.start()
        else:
            self._runtime.start()

    def on_agent_deactivated(self) -> None:
        if self._team:
            self._team.close()

    def on_agent_close(self) -> None:
        if self._team:
            self.on_agent_deactivated()
            atexit.unregister(self.on_agent_deactivated)
        else:
            self._runtime.close()

    def _select_component(self, component, ids) -> None:
        manager = self.component_manager
        for component_id in ids:
            other = manager.get_component(component_id)
            if other is not None:
                other.state = component_id == component.id
                manager.update_component(other)

    def _on_game_control_clicked(self, component) -> None:
        if self._team:
            self._team.set_game_control(component.id)
        else:
            self._runtime.set_game_control(component.id)
        self._select_component(component, ["locate", "ready", "play", "stop"])

    def setup_components(self) -> None:
        """Register team and player settings and manual game controls."""
        manager = self.component_manager

        def player_info_callback(name, prefix, ids):
            def clicked(component):
                value = int(component.id.removeprefix(prefix))
                self._runtime.set_player_info(**{name: value})
                self._select_component(component, ids)

            return clicked

        def label(en, zh):
            return LocaleString({"en": en, "zh": zh})

        manager.add_components(
            [
                DefaultStateIconComponent(
                    command,
                    label(en, zh),
                    f"res/{command}.png",
                    command == "locate",
                    self._on_game_control_clicked,
                    command,
                )
                for command, en, zh in (
                    ("locate", "Locate", "定位"),
                    ("ready", "Ready", "准备"),
                    ("play", "Play", "比赛"),
                    ("stop", "Stop", "停止"),
                )
            ]
        )

        if self._team:
            return  # GameControl owns team identities for the lifetime of this match.
        for name, value, prefix, count, en, zh in (
            ("team_id", self.player_info.team_id, "team", 2, "Team", "队伍"),
            ("player_id", self.player_info.player_id, "player", 5, "Player", "球员"),
        ):
            ids = [f"{prefix}{i}" for i in range(1, count + 1)]
            callback = player_info_callback(name, prefix, ids)
            manager.add_components(
                [
                    DefaultStateIconComponent(
                        component_id,
                        label(f"{en} {i}", f"{zh}{i}"),
                        f"res/team{i}.png" if prefix == "team" else "res/striker.png",
                        value == i,
                        callback,
                    )
                    for i, component_id in enumerate(ids, 1)
                ]
            )
