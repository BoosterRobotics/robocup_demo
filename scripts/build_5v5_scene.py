#!/usr/bin/env python3
"""Build a ten-player K1 scene or adapt a distributed copy for another Studio installation."""
import argparse
import ast
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

STUDIO = Path('/usr/share/booster-studio/resources/app/booster-native/statics/virtual-robot')
KEY = 'soccer_python_5v5_K1'
BUILD = Path(__file__).resolve().parents[1] / 'build'


def studio_setting(path, name):
    """Read one assignment without importing Studio, MuJoCo or ROS on the host."""
    if path.is_file():
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            else:
                continue
            if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                return node.value
    return None


def dict_entry(node, name):
    if isinstance(node, ast.Dict):
        return next((v for k, v in zip(node.keys, node.values)
                     if isinstance(k, ast.Constant) and k.value == name), None)
    return None


def local_profile(studio, requested=None, packaged=None):
    core = studio / 'robocup_sim_src/core'
    declaration = studio_setting(core / 'physics_transport.py', 'SUPPORTED_RUNTIME_PROFILES')
    supported = None
    if isinstance(declaration, (ast.List, ast.Tuple, ast.Set)) and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) for e in declaration.elts):
        supported = {e.value for e in declaration.elts}

    candidates = set()
    if requested is not None:
        candidates.add(requested)
    else:
        # Some releases declare the ten-player pitch without shipping a .bscene for it.
        policies = studio_setting(core / 'local_library_bootstrap.py', '_LOCAL_SCENE_POLICIES')
        value = dict_entry(dict_entry(policies, 'football_pitch_10_K1'), 'runtime_profile')
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            candidates.add(value.value)
        for path in sorted((studio / 'library-seed/scenes').glob('*.bscene')):
            with ZipFile(path) as package:
                manifest = json.loads(package.read('manifest.json'))
                if manifest.get('robot_model') != 'K1' or len(manifest.get('robot_instances', [])) != 10:
                    continue
                extensions = json.loads(package.read('extensions.json'))
                if any(e.get('name') == 'game_control' and e.get('point') == 'extension_process'
                       and str(e.get('params', {}).get('players_per_team')) == '5' for e in extensions):
                    value = manifest.get('runtime_profile')
                    if isinstance(value, str):
                        candidates.add(value)
        if not candidates and supported is not None and packaged in supported:
            candidates.add(packaged)

    if supported is not None:
        candidates.intersection_update(supported)
    candidates = {name for name in candidates if name.strip()}
    if len(candidates) == 1:
        return candidates.pop()
    available = ', '.join(sorted(supported)) if supported is not None else 'unavailable'
    raise ValueError(f'Cannot determine the K1 5v5 profile for {studio}. Available profiles: {available}. '
                     'Pass --studio-root with the target virtual-robot directory '
                     'or --runtime-profile with the target 5v5 profile name.')


def write_scene(original, output, updates):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        with ZipFile(staged, 'w') as package:
            for item in original.infolist():
                data = json.dumps(updates[item.filename]).encode() if item.filename in updates else original.read(item)
                package.writestr(item, data)
        staged.replace(output)


def default_template(studio):
    # Recent Studio releases ship recipes; the local library contains the compiled scene.
    config = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home()/'.config')
    local = config/'Booster Studio/simulator-library/scenes'
    for count in (10, 6):
        for directory in (local, studio/'library-seed/scenes'):
            path = directory/f'football_match_pro_pitch_{count}_K1.bscene'
            if path.is_file():
                with ZipFile(path) as package:
                    if 'model.mjspec.zip' in package.namelist():
                        return path
    raise ValueError('Open the K1 Pro field in Studio first or pass --source with a compiled Pro scene')


def match_extensions(original):
    if 'model.mjspec.zip' not in original.namelist():
        raise ValueError('Use the compiled Pro scene from the Studio library, not a seed recipe')
    extensions = json.loads(original.read('extensions.json'))
    referee, = (e['params'] for e in extensions if e['name'] == 'game_control'
                and e['point'] == 'extension_process')
    referee.update(protocol_version='20', initial_home_team_name='Challenger',
                   initial_away_team_name='soccer-python')
    return extensions, referee


def prepare_import(source, output, studio, requested=None):
    if source.resolve() == output.resolve():
        raise ValueError('The import copy must use a different path from the distributed scene')
    with ZipFile(source) as original:
        manifest = json.loads(original.read('manifest.json'))
        if manifest.get('id') != KEY or len(manifest.get('robot_instances', [])) != 10:
            raise ValueError('Use --source to specify the distributed ten-player .bscene')
        profile = local_profile(studio, requested, manifest.get('runtime_profile'))
        manifest['runtime_profile'] = profile
        extensions, _ = match_extensions(original)
        write_scene(original, output, {'manifest.json': manifest, 'extensions.json': extensions})
    return profile


def build_scene(source, output, runtime_profile=None, *, studio=STUDIO):
    if source.resolve() == output.resolve():
        raise ValueError('Choose an output path different from the original Pro scene')
    profile = local_profile(studio) if runtime_profile is None else runtime_profile
    if not profile.strip():
        raise ValueError('The runtime profile name cannot be empty')
    with ZipFile(source) as original:
        manifest = json.loads(original.read('manifest.json'))
        if (manifest['id'] not in ('football_match_pro_pitch_6_K1', 'football_match_pro_pitch_10_K1')
                or manifest['schema_version'] != 2):
            raise ValueError('The Booster Studio K1 Pro v2 scene package is required')
        extensions, referee = match_extensions(original)
        robots = manifest['robot_instances']
        if len(robots) == 6:
            home, away = robots[0], robots[3]
            robots = []
            for team, template in enumerate((home, away)):
                names = []
                for player in range(1, 6):
                    name = f'robot{5 * team + player}'
                    names.append(f'{name}:{player}')
                    x = (1 if team else -1) * (1 + (player - 1) * 1.25)
                    robots.append(dict(template, name=name, root_body=name + '_Trunk',
                                       pos=[x, *template['pos'][1:]]))
                referee['away_robots' if team else 'home_robots'] = ','.join(names)
            referee['players_per_team'] = '5'
        if len(robots) != 10 or str(referee['players_per_team']) != '5':
            raise ValueError('Expected ten K1 robots and five players per team')
        manifest.update(id=KEY, name='PySoccer K1 5v5', description='Ten K1 robots with GameController',
                        robot_instances=robots, runtime_profile=profile,
                        origin='user', deletable=True, legacy_fallback='football',
                        scene_policy=dict(entry='selectable', switch_away=True, edit=False))
        for key in ('builtin_id', 'builtin_revision', 'display_order'):
            manifest.pop(key, None)
        write_scene(original, output, {'manifest.json': manifest, 'extensions.json': extensions})
    return profile


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--for-import', action='store_true', help='Adapt the distributed scene to the local Studio installation')
    parser.add_argument('--studio-root', type=Path, default=STUDIO, help='Studio virtual-robot installation directory')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--runtime-profile', help='Override the detected Studio 5v5 profile name')
    args = parser.parse_args()
    name = KEY + '.bscene'
    try:
        if args.for_import:
            output = args.output or BUILD/'local'/name
            profile = prepare_import(args.source or BUILD/name, output, args.studio_root, args.runtime_profile)
        else:
            source = args.source or default_template(args.studio_root)
            output = args.output or BUILD/name
            profile = build_scene(source, output, args.runtime_profile, studio=args.studio_root)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.exit(1, f'Could not prepare the 5v5 scene: {error}\n')
    print(f'{output} (runtime_profile={profile})')
