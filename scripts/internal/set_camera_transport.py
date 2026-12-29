#!/usr/bin/env python3
"""Set only camera.transport, preserving YAML comments and other settings."""
from pathlib import Path
import re
import sys

root, mode = Path(sys.argv[1]), sys.argv[2]
if mode not in ('tcp', 'topic'):
    raise SystemExit('Expected tcp or topic')
seen = set()
for directory in (root / 'src/vision/config', root / 'install/vision/share/vision/config',
                  root / 'install/share/vision/config'):
    for name in ('vision.yaml', 'vision_local.yaml'):
        path = directory / name
        if not path.exists() or path.resolve() in seen:
            continue
        seen.add(path.resolve())
        original = path.read_bytes()
        text = original.decode()
        match = re.search(r'^camera:\s*(?:#[^\r\n]*)?\r?\n(?:(?:[ \t]+[^\r\n]*|)[\r\n]+)*', text, re.M)
        if not match:
            if name == 'vision.yaml':
                raise SystemExit(f'{path}: expected a block-style camera mapping')
            continue
        block = match.group()
        pattern = r'^(  transport:)[^\r\n]*'
        if re.search(pattern, block, re.M):
            block = re.sub(pattern, rf'\1 {mode}', block, flags=re.M)
        elif name == 'vision.yaml':
            newline = '\r\n' if '\r\n' in block else '\n'
            start = block.index(newline) + len(newline)
            block = block[:start] + f'  transport: {mode}{newline}' + block[start:]
        result = text[:match.start()] + block + text[match.end():]
        if result.encode() != original:
            path.write_bytes(result.encode())
            print(f'{path}: camera.transport={mode}')
