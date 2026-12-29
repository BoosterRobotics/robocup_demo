"""Studio team sandbox roster and initialized player records (also shipped with Blue)."""
import json
import os
from pathlib import Path

READY_DIR = Path('/tmp/booster_agent')


def team_players():
    team = int(os.environ['SOCCER_TEAM_ID'])
    names = os.environ['SOCCER_ROBOT_NAMES'].split(',')
    expected = [f'robot{(team - 1) * 5 + i}' for i in range(1, 6)]
    if team not in (1, 2) or names != expected:
        raise ValueError(f'Expected the ordered K1 5v5 roster {expected}, received {names}')
    return [dict(team_id=team, player_id=i, namespace=name, robot_type='sim')
            for i, name in enumerate(names, 1)]


def player_ready(identity):
    path = READY_DIR / (identity['namespace'] + '.ready.json')
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(identity, pid=os.getpid())))
    temporary.replace(path)


def player_stopped(identity):
    (READY_DIR / (identity['namespace'] + '.ready.json')).unlink(missing_ok=True)
