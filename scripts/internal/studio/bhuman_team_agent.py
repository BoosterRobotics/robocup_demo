"""Run five independent native B-Human players in a Studio team sandbox."""
import atexit
import os
from pathlib import Path
import subprocess
import sys

from booster_agent_framework import AgentBase, AgentFeatures
from .team_roster import player_stopped, team_players


class BHumanTeamAgent(AgentBase):
    team_id = 1

    def __init__(self):
        super().__init__(AgentFeatures(enable_orchestration=False))
        self.workers = {}
        self.roster = team_players()
        if self.roster[0]['team_id'] != self.team_id:
            raise ValueError(f'This B-Human package requires team {self.team_id}')
        atexit.register(self.on_agent_deactivated)

    def on_agent_activated(self):
        if self.workers and all(p.poll() is None for p in self.workers.values()):
            return
        self.on_agent_deactivated()
        here = Path(__file__).resolve()
        runtime = next(p / 'res/bhuman' for p in here.parents if (p / 'res/bhuman/Config').is_dir())
        env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1'}
        udp = Path('/opt/booster/BoosterRos2/fastdds_profile_udp_only.xml')
        if udp.is_file():
            env['FASTRTPS_DEFAULT_PROFILES_FILE'] = str(udp)
        try:
            for identity in self.roster:
                number = identity['player_id']
                self.workers[number] = subprocess.Popen(
                    [sys.executable, str(here.with_name('player.py')), str(number), '--runtime', str(runtime)],
                    cwd=runtime, env=env)
        except BaseException:
            self.on_agent_deactivated()
            raise

    def on_agent_deactivated(self):
        for worker in self.workers.values():
            if worker.poll() is None:
                worker.terminate()
        for worker in self.workers.values():
            try:
                worker.wait(timeout=8)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        self.workers.clear()
        for identity in self.roster:
            player_stopped(identity)

    def on_agent_close(self):
        self.on_agent_deactivated()
        atexit.unregister(self.on_agent_deactivated)


class BlueTeamAgent(BHumanTeamAgent):
    team_id = 2
