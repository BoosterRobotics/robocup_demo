"""Manage the five soccer-python players of a Studio team."""
import json
import subprocess
import sys
import threading
import time

from .team_roster import READY_DIR, player_stopped, team_players


class TeamProcesses:
    def __init__(self):
        self.roster = team_players()
        self.workers = {}
        self.command = None
        self.lock = threading.RLock()

    def start(self):
        with self.lock:
            if len(self.workers) == len(self.roster) and all(p.poll() is None for p in self.workers.values()):
                return
            self.close()
            try:
                for identity in self.roster:
                    args = [sys.executable, '-m', f'{__package__}.team_worker', str(identity['player_id'])]
                    if self.command:
                        args.append(self.command)
                    self.workers[identity['namespace']] = subprocess.Popen(args, stdin=subprocess.PIPE, text=True)
                self._wait_ready()
            except BaseException:
                self.close()
                raise

    def _wait_ready(self):
        deadline = time.monotonic() + 35
        while True:
            waiting = []
            for name, process in self.workers.items():
                if process.poll() is not None:
                    raise RuntimeError(f'{name} strategy exited with status {process.returncode}')
                try:
                    record = json.loads((READY_DIR / (name + '.ready.json')).read_text())
                except FileNotFoundError:
                    record = {}
                if record.get('pid') != process.pid:
                    waiting.append(name)
            if not waiting:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Strategy initialization timed out: {waiting}')
            time.sleep(.05)

    def set_game_control(self, command):
        with self.lock:
            self.command = command
            for process in self.workers.values():
                if process.poll() is None:
                    try:
                        process.stdin.write(command + '\n')
                        process.stdin.flush()
                    except BrokenPipeError:
                        # The child exited between poll() and write().
                        continue

    def close(self):
        with self.lock:
            for process in self.workers.values():
                # EOF also reaches each player if the team Agent dies.
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            deadline = time.monotonic() + 8
            for process in self.workers.values():
                try:
                    process.wait(timeout=max(0., deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            self.workers.clear()
            for identity in self.roster:
                player_stopped(identity)
