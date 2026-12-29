"""Team/player differences: paths, roster expansion and ROS launch identity."""
from dataclasses import dataclass
import os
from pathlib import Path
import re

AGENT_ROOT = Path('/opt/booster/booster_agent_data/data/agents/extract')
AGENT_READY_TIMEOUT = 45.0
LAUNCH_TIMEOUT = 60.0
STOP_TIMEOUT = 3.0
REPLACE_STOP_TIMEOUT = 5.0
PUBLISHED_LOGS = Path('/var/log/booster_agent/3v3_football_log')


@dataclass(frozen=True)
class Profile:
    mode: str
    root: Path
    cgroup: Path
    private_scripts: str
    runtime_profile: str
    robots: tuple

    @property
    def per_player(self):
        return self.mode == 'player'

    @property
    def imported_key(self):
        return f'football_imports/{self.runtime_profile}/away'

    def bindings(self, team, agent_id, key=None):
        validate_agent(agent_id)
        if key and (team != '2' or key != self.imported_key):
            raise ValueError('Invalid imported Agent directory key for this team/profile')
        common = dict(agentId=agent_id, teamId=int(team))
        if key:
            common['agentDirKey'] = key
        if self.per_player:
            return [dict(common, robotId=r['robotId'], namespace=r['namespace'], playerId=r['playerId'],
                         sandbox=f'team_{team}/{r["robotId"]}') for r in self.robots if r['teamId'] == int(team)]
        return [dict(common, robotId=f'team_{team}', sandbox=f'team_{team}')]

    def environment(self, binding):
        if self.per_player:
            return {}
        team = binding['teamId']
        names = lambda n: ','.join(r['robotId'] for r in self.robots if r['teamId'] == n)
        return dict(SOCCER_TEAM_ID=str(team), SOCCER_ROBOT_NAMES=names(team),
                    SOCCER_OPPONENT_ROBOT_NAMES=names(3-team),
                    SOCCER_MATCH_FORMAT='5v5' if self.runtime_profile == 'football5v5' else '3v3',
                    SOCCER_PLAYERS_PER_TEAM=str(len(self.robots)//2))


def validate_agent(agent_id):
    if not isinstance(agent_id, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', agent_id) or agent_id in ('.', '..'):
        raise ValueError('Invalid Agent id')


def profile(mode, root=None):
    if mode not in ('team', 'player'):
        raise ValueError('Expected team or player mode')
    per_player = mode == 'player'
    match = '3v3' if per_player else os.environ.get('MATCH_FORMAT', '3v3').strip().lower()
    if match not in ('3v3', '5v5'):
        raise ValueError('MATCH_FORMAT must be 3v3 or 5v5')
    size = 3 if match == '3v3' else 5
    if not per_player and int(os.environ.get('GAME_CONTROL_PLAYERS_PER_TEAM') or size) != size:
        raise ValueError('GAME_CONTROL_PLAYERS_PER_TEAM does not match MATCH_FORMAT')
    home = os.environ.get('GAME_CONTROL_HOME_ROBOTS') if not per_player else None
    away = os.environ.get('GAME_CONTROL_AWAY_ROBOTS') if not per_player else None
    if bool(home) != bool(away) or (match == '5v5' and not home):
        raise ValueError('Both GameControl rosters are required for the selected match')
    robots = []
    for team, raw in [(1, home), (2, away)]:
        names = [item.strip().split(':')[0] for item in raw.split(',') if item.strip()] if raw else [
            f'robot{i}' for i in range((team-1)*size+1, team*size+1)]
        if len(names) != size or any(not re.fullmatch(r'[A-Za-z0-9_]+', name) for name in names):
            raise ValueError('Invalid GameControl roster or player count')
        robots.extend(dict(robotId=name, namespace=name, teamId=team, playerId=i) for i, name in enumerate(names, 1))
    if len({r['robotId'] for r in robots}) != len(robots):
        raise ValueError('GameControl rosters must contain unique robot names')
    return Profile(mode, Path(root or ('/run/football_player_runner' if per_player else '/run/football_team_runner')).resolve(),
                   Path('/sys/fs/cgroup/football_player_runner' if per_player else '/sys/fs/cgroup/football_team_runner'),
                   'football_player_runner' if per_player else 'football_team_runner',
                   'football-player' if per_player else f'football{match}', tuple(robots))
