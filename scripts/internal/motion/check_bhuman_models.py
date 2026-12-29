#!/usr/bin/env python3
"""Check the pinned K1 model hashes, or import a complete verified model set."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / 'motion/bhuman_motion/models'
REQUIRED = ('K1_walk.onnx', 'K1_kick_inner.onnx', 'K1_fast_standup.onnx', 'K1_getup.onnx')


def check(directory, required=REQUIRED):
    manifest = json.loads((DEFAULT / 'sha256.json').read_text())
    failures = []
    for name in required:
        path = directory / name
        if not path.is_file():
            failures.append(f'{name}: missing (obtain the actual Git LFS object from the reference Demo)')
        elif path.read_bytes().startswith(b'version https://git-lfs.github.com/spec/v1'):
            failures.append(f'{name}: Git LFS pointer, not an ONNX model')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]:
            failures.append(f'{name}: SHA-256 mismatch')
    if failures:
        raise ValueError('\n'.join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from', dest='source', type=Path, help='Import verified models for the selected profile (also copies available get-up models in sim)' )
    parser.add_argument('--directory', type=Path, default=DEFAULT, help='Directory to check/import into')
    parser.add_argument('--profile', choices=('real','sim'), default='real', help='sim requires only walk/kick; get-up is optional')
    args = parser.parse_args()
    required = REQUIRED if args.profile == 'real' else REQUIRED[:2]
    if args.profile == 'sim':
        directory = args.source or args.directory
        required += tuple(name for name in REQUIRED[2:] if (directory/name).exists())
    try:
        check(args.source or args.directory, required)
        if args.source and args.source.resolve() != args.directory.resolve():
            args.directory.mkdir(parents=True, exist_ok=True)
            for name in required:
                shutil.copy2(args.source / name, args.directory / name)
        print(f'K1 model SHA-256 check passed: {args.directory}')
    except (OSError, ValueError) as error:
        parser.exit(1, f'B-Human models:\n{error}\n')


if __name__ == '__main__':
    main()
