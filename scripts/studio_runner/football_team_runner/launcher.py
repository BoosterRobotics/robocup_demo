#!/usr/bin/env python3
"""Team Agent entry for the shared football process controller."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent_common.football_launcher import entry

if __name__ == '__main__':
    raise SystemExit(entry('team', Path(__file__).resolve().parent))
