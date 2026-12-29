#!/usr/bin/env python3
"""Read or update the K1 vision transport without reformatting calibration data."""
import argparse
import os
from pathlib import Path

import yaml


def config_dirs(root):
    # agent_real.launch.py resolves the installed package via FindPackageShare.
    share = Path('share/k1_reference_vision/config')
    yield root / 'install/k1_reference_vision' / share
    yield root / 'install' / share  # colcon --merge-install
    yield root / 'src/framework/perception/k1_reference_vision/config'


def current(root, overrides):
    options = dict(arg.split(':=', 1) for arg in overrides if ':=' in arg)
    if options.get('offline_mode', '').lower() in ('true', '1'):
        return 'offline'
    if options.get('camera_transport'):
        return options['camera_transport']
    directories = list(config_dirs(root))
    if options.get('vision_config_path'):
        directories.insert(0, Path(options['vision_config_path']))
    for directory in directories:
        if not (directory / 'vision.yaml').is_file():
            continue
        mode = 'topic'
        for name in ('vision.yaml', 'vision_local.yaml'):
            path = directory / name
            if path.is_file():
                config = yaml.safe_load(path.read_text()) or {}
                mode = (config.get('camera') or {}).get('transport', mode)
        return mode
    raise SystemExit('No k1_reference_vision/config/vision.yaml found')


def updated(path, text, mode):
    # Replace only the YAML scalar, retaining comments, indentation and line endings.
    document = yaml.compose(text, Loader=yaml.SafeLoader)
    if document is None and path.name == 'vision_local.yaml':
        return text
    if not isinstance(document, yaml.MappingNode):
        raise SystemExit(f'{path}: expected a YAML mapping')
    camera = next((v for k, v in document.value if k.value == 'camera'), None)
    if isinstance(camera, yaml.MappingNode):
        for key, value in camera.value:
            if key.value == 'transport':
                if (not isinstance(value, yaml.ScalarNode) or value.start_mark.index < key.end_mark.index
                        or value.style in ('|', '>')):
                    raise SystemExit(f'{path}: expected a scalar camera.transport')
                if value.value == mode:
                    return text
                prefix = text[:value.start_mark.index]
                if prefix.endswith(':'):
                    prefix += ' '
                return prefix + mode + text[value.end_mark.index:]
    if path.name == 'vision_local.yaml':
        return text  # Do not introduce a new override in local calibration files.
    if not isinstance(camera, yaml.MappingNode):
        raise SystemExit(f'{path}: expected a camera mapping')
    if camera.flow_style:
        index = camera.start_mark.index + 1
        separator = ', ' if camera.value else ''
        return text[:index] + f'transport: {mode}' + separator + text[index:]
    index = camera.start_mark.index
    newline = '\r\n' if '\r\n' in text else '\n'
    return text[:index] + f'transport: {mode}' + newline + ' ' * camera.start_mark.column + text[index:]


def update(root, mode, backup_only):
    if not any((directory / 'vision.yaml').is_file() for directory in config_dirs(root)):
        raise SystemExit('No k1_reference_vision/config/vision.yaml found')
    seen = set()
    changes = {}
    for directory in config_dirs(root):
        for name in ('vision.yaml', 'vision_local.yaml'):
            path = directory / name
            if not path.is_file() or path.resolve() in seen:
                continue  # colcon --symlink-install
            seen.add(path.resolve())
            original = path.read_bytes()
            result = updated(path, original.decode(), mode).encode()
            if result != original:
                if not os.access(path, os.W_OK):
                    raise SystemExit(f'{path}: not writable')
                if yaml.safe_load(result).get('camera', {}).get('transport') != mode:
                    raise SystemExit(f'{path}: could not set camera.transport')
            if backup_only:
                backup = backup_only / path.relative_to(root)
                backup.parent.mkdir(parents=True, exist_ok=True)
                backup.write_bytes(original)
            elif result != original:
                changes[path] = result
    for path, result in changes.items():
        path.write_bytes(result)
        print(f'{path}: camera.transport={mode}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=('tcp', 'topic', 'current'))
    parser.add_argument('overrides', nargs='*', help='ROS launch arguments for current')
    parser.add_argument('--backup-only', type=Path, help='validate and back up files without modifying them')
    args = parser.parse_args()
    if args.mode == 'current':
        print(current(args.root, args.overrides))
    else:
        update(args.root, args.mode, args.backup_only)
