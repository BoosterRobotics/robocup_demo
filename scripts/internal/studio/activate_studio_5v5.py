#!/usr/bin/python3
"""Open the selected local K1 through Booster Studio's device UI (no Agent Run/build)."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
SCENE = 'soccer_python_5v5_K1'
DEADLINE = 120


def output(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=7).strip()


def running(container):
    return output('docker', 'inspect', '-f', '{{.State.Running}}', container) == 'true'


def simulator_window(name):
    """Match the named simulator, not the editor/project, a terminal or another robot."""
    result = subprocess.run(['xdotool', 'search', '--onlyvisible', '--class', '^booster[- ]studio$'],
                            capture_output=True, text=True, timeout=5)
    for wid in result.stdout.split():
        try:
            title = output('xdotool', 'getwindowname', wid)
        except subprocess.CalledProcessError:
            continue
        # Match localized titles supplied by Studio, regardless of the CLI language.
        if title in (f'Simulator - {name}', f'仿真 - {name}', f'模拟器 - {name}'):
            return wid
    return None


def target(container):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*-k1', container):
        raise ValueError(f'Select a local Studio K1 container: {container!r}')
    serial = container[:-3]
    path = Path.home()/'.config/Booster Studio/database/data.db'
    with sqlite3.connect(path.as_uri()+'?mode=ro', uri=True) as db:
        row = db.execute('select name,model,preferred_scene_key from remote_virtual_robots '
                         'where serial_number=?', (serial,)).fetchone()
        if not row or 'K1' not in row[1]:
            raise ValueError(f'No local K1 named {serial} in Studio')
        if db.execute('select count(*) from remote_virtual_robots where name=?',
                      (row[0],)).fetchone()[0] != 1:
            raise ValueError(f'Multiple virtual robots are named {row[0]!r}. Give each a unique display name.')
    return row


def field_ready(container):
    try:
        boot = output('docker', 'exec', container, 'cat', '/root/.env')
        vals = dict(line.split('=', 1) for line in boot.splitlines() if '=' in line)
        key = vals.get('SCENE_KEY', '')
        if key and key != SCENE:
            raise ValueError(f'Studio is using {key}. Select {SCENE} and reactivate the local K1.')
        info = json.loads(output('docker', 'exec', container, 'curl', '-fsS', '--max-time', '2',
                                 'http://127.0.0.1:38383/status'))
        return key == SCENE and info['game']['playersPerTeam'] == 5
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, KeyError, json.JSONDecodeError):
        return False


def find_controls(name):
    import pyatspi as at
    desktop = at.Registry.getDesktop(0)
    frames = [f for app in desktop if app and app.name == 'booster-studio' for f in app
              if f and ROOT.name in (f.name or '') and 'Booster Studio' in (f.name or '')]
    if len(frames) != 1:
        return {}, False
    result = {}
    seen = 0
    queue = [frames[0]]
    while queue:
        node = queue.pop()
        if not node:
            continue
        try:
            role = node.getRoleName()
            title = node.name or ''
            if role in ('terminal', 'entry', 'text', 'tree table', 'tree'):
                continue
            seen += 1
            if node.getState().contains(at.STATE_SHOWING):
                if role == 'push button' and title in ('仿真', 'Simulation', 'Simulator'):
                    # Confirm the target robot on the same device detail card.
                    peers = list(node.parent)
                    peers.extend(grandchild for peer in list(peers) if peer for grandchild in peer)
                    if any(n and n.name == name for n in peers):
                        result['simulation'] = node
                if role == 'toggle button' and title in ('机器人', 'Robots', 'Robot'):
                    result['sidebar'] = node
                if role in ('tree item', 'list item', 'push button', 'section', 'static') and (
                        title == name or title == f'{name} {name}'):
                    result.setdefault('device_candidates', []).append(node)
            queue.extend(reversed(list(node)))
        except (RuntimeError, LookupError):
            continue
    return result, seen > 20


def press(node):
    """Press accessibility actions, never blind screen coordinates."""
    a = node.queryAction()
    for i in range(a.nActions):
        if a.getName(i).lower() in ('press', 'click', 'open', 'activate', 'select', 'clickancestor') and a.doAction(i):
            return True
    return False


def open_device(container, name):
    """Let Studio own the lease. The Simulation button activates an offline device too."""
    if not os.environ.get('DISPLAY'):
        raise ValueError('Run this command in the local Studio desktop session.')
    try:
        import pyatspi as at
    except ImportError as exc:
        raise ValueError('Install python3-pyatspi and run with /usr/bin/python3.') from exc
    end = time.monotonic() + DEADLINE
    attempted = set()
    started = False
    navigated = ''
    while time.monotonic() < end:
        if simulator_window(name) and running(container) and field_ready(container):
            print(f'{container}: Studio 3D is open and the 5v5 referee is online.', flush=True)
            return
        if not started:
            controls, accessible = find_controls(name)
            if 'simulation' in controls:
                if press(controls['simulation']):
                    print(f'Opening the 3D simulation for {name} from the Studio device panel...', flush=True)
                    started = True
            elif not accessible and 'launch' not in attempted:
                exe = shutil.which('booster-studio')
                if not exe:
                    raise ValueError('Could not find the local booster-studio launcher.')
                subprocess.Popen([exe, '--force-renderer-accessibility', str(ROOT)], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                attempted.add('launch')
            elif accessible and controls.get('sidebar') and not navigated:
                if not controls['sidebar'].getState().contains(at.STATE_CHECKED):
                    press(controls['sidebar'])
                navigated = 'sidebar'
            elif accessible and navigated == 'sidebar':
                for candidate in controls.get('device_candidates', []):
                    # Only use a robot row; never click the Agent toolbar target selector.
                    if (candidate.getRoleName() == 'static' and candidate.name == name
                            and candidate.parent.getRoleName() != 'push button'):
                        for node in [candidate.parent, candidate.parent.parent, candidate]:
                            if node.getRoleName() not in ('section','list item','tree item','push button','static'):
                                continue
                            try:
                                if press(node):
                                    navigated = 'device'
                                    break
                            except NotImplementedError:
                                pass
                        if navigated == 'device':
                            break
            if not accessible and 'launch' in attempted and end - time.monotonic() < DEADLINE - 22:
                raise ValueError('Cannot read the Studio device panel. Run booster-studio --force-renderer-accessibility '
                                 'to reopen this workspace, or open Simulation for the device in the Robots panel.')
        time.sleep(0.7)
    raise RuntimeError(f'Timed out waiting for Studio 3D and the 5v5 referee on {container}. Check the preferred scene and Studio notifications.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--container', required=True)
    arg = parser.parse_args()
    name, _, preferred = target(arg.container)
    if not running(arg.container) and preferred != SCENE:
        raise ValueError(f'{name} currently prefers {preferred!r}. Select {SCENE} first.')
    open_device(arg.container, name)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, sqlite3.Error, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f'[Studio 5v5] {exc}')
