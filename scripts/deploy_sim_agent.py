#!/usr/bin/env python3
"""Deploy soccer-python on blue, optionally with Studio's Booster AI or B-Human on red."""
import argparse
import ast
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
BHUMAN_AGENT_ID = 'de.bhuman.studio.red'
BHUMAN_VERSION = '2.0.0'
DEFAULT_BHUMAN_PACKAGE = ROOT / 'build' / f'{BHUMAN_AGENT_ID}-{BHUMAN_VERSION}.agent'
STUDIO_SCRIPTS = Path('/usr/share/booster-studio/resources/app/booster-native/statics/scripts')
BOOSTER_AGENT_ID = 'com.booster.default3v3ai'
DEFAULT_BOOSTER_PACKAGE = STUDIO_SCRIPTS.parent / 'ai-agent/football3v3' / f'{BOOSTER_AGENT_ID}.agent'
BUNDLED_RUNNER = ROOT / 'scripts/studio_runner'
RUNNER_MODULES = (
    'agent_common/agent_framework.py', 'agent_common/football_launcher.py',
    'agent_common/football_profiles.py', 'agent_common/football_runtime.py',
    'agent_common/install_agent_package.py', 'agent_common/loco_compat.py',
    'agent_common/ros_env.py', 'agent_common/sandbox.py', 'agent_common/supervisor.py',
)
RUNNER_FILES = ('football_team_runner/launcher.py', *RUNNER_MODULES)
PRIVATE_RUNNER = '/opt/soccer-python-team-runner'
LAUNCHER_CANDIDATES = (
    '/tmp/booster_agent_deploy/football_team_runner/launcher.py',
    '/opt/booster/football_team_runner/launcher.py',
    PRIVATE_RUNNER + '/football_team_runner/launcher.py',
)


def run(command, *, capture=False, stdin=None):
    command = list(map(str, command))
    print('+ ' + shlex.join(command), flush=True)
    return subprocess.run(command, check=True, text=True, stdin=stdin,
                          stdout=subprocess.PIPE if capture else None)


def json_result(result):
    # The official launcher may print ROS environment diagnostics before JSON.
    return json.loads(result.stdout.strip().splitlines()[-1])


def default_value(node, env_key):
    """Resolve only literals and os.environ.get(KEY, literal), never execute code."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and ast.unparse(node.func) == 'os.environ.get' and len(node.args) == 2
            and ast.literal_eval(node.args[0]) == env_key and not node.keywords):
        node = node.args[1]
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        return None


def read_sim_manifest(archive):
    meta = json.loads(archive.read('agent.json'))
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', meta.get('id', '')):
        raise ValueError('Invalid Agent ID in package')
    requirements = meta.get('requirements', {})
    if 'Booster K1' not in requirements.get('models', []):
        raise ValueError('Package does not support Booster K1')
    if 'sim_x86_64' not in requirements.get('platforms', []):
        raise ValueError('Package does not support sim_x86_64')
    package = meta['ros2']['package_name']
    if not any(n.endswith('/' + package + '/team_roster.py') for n in archive.namelist()):
        raise ValueError('Package lacks roster support. Rebuild the team Agent.')
    prefix = f'agent/{package}/share/{package}/launch/'
    archive.getinfo(prefix + meta['ros2']['launch_file'])
    return meta, prefix


def check_bhuman_package(path):
    if path == DEFAULT_BHUMAN_PACKAGE and not path.is_file():
        raise ValueError(f'Missing red B-Human package {path}. Run ./scripts/internal/studio/build_bhuman_sim_agent.sh CONTAINER')
    with zipfile.ZipFile(path) as archive:
        meta, _ = read_sim_manifest(archive)
        if (meta.get('id'), meta.get('version')) != (BHUMAN_AGENT_ID, BHUMAN_VERSION):
            raise ValueError(f'Red requires {BHUMAN_AGENT_ID} {BHUMAN_VERSION}, '
                             f'found {meta.get("id")} {meta.get("version")}')
        if not meta.get('entry', '').endswith(':BHumanTeamAgent'):
            raise ValueError('Red requires a B-Human team package. Run ./scripts/internal/studio/build_bhuman_sim_agent.sh CONTAINER')
        threads = 'res/bhuman/Config/Scenarios/BoosterStudio/threads.cfg'
        if threads not in archive.namelist() or b'StudioGroundTruthPoseProvider' not in archive.read(threads):
            raise ValueError('Outdated red localization. Rebuild with scripts/internal/studio/build_bhuman_sim_agent.sh CONTAINER')


def check_package(path):
    """Validate the artifact itself, since editing source does not update a built Agent."""
    with zipfile.ZipFile(path) as archive:
        meta, prefix = read_sim_manifest(archive)
        launch = ast.parse(archive.read(prefix + meta['ros2_launches']['sim_x86_64']).decode())
        configs = [n for n in archive.namelist() if n.endswith('/framework/config.py')]
        if len(configs) != 1:
            raise ValueError('Expected exactly one framework/config.py in the package')
        config = ast.parse(archive.read(configs[0]).decode())
        python_root = configs[0].removesuffix('framework/config.py')
        source = ROOT / 'src'
        required = {python_root + path.relative_to(source).as_posix()
                    for module in ('match', 'framework/diagnostics', 'framework/perception/brain/strategy')
                    for path in (source / module).rglob('*.py')}
        required.update(python_root + name for name in (
            'five_player_strategy.py', 'strategy.py',
            'framework/perception/__init__.py', 'framework/perception/brain/__init__.py'))
        if not required.issubset(archive.namelist()):
            raise ValueError('Missing five-player strategy. Run scripts/internal/agent/build_agent.sh again')

    defaults = {}
    for node in config.body:
        if isinstance(node, ast.ClassDef) and node.name == 'RuntimeConfig':
            for field in node.body:
                if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name):
                    if field.target.id in ('sim_detection', 'motion_backend'):
                        defaults[field.target.id] = ast.literal_eval(field.value)
    runtime = None
    for node in config.body:
        if not isinstance(node, ast.Assign):
            continue
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if 'RUNTIME_CONFIG' in names:
            runtime = node.value
    if not (isinstance(runtime, ast.Call) and isinstance(runtime.func, ast.Name)
            and runtime.func.id == 'RuntimeConfig' and not runtime.args):
        raise ValueError('Cannot resolve RUNTIME_CONFIG in the package. Use RuntimeConfig(...)')
    for keyword in runtime.keywords:
        if keyword.arg is None:
            raise ValueError('RUNTIME_CONFIG cannot use dynamic keyword arguments')
        if keyword.arg in ('sim_detection', 'motion_backend'):
            defaults[keyword.arg] = ast.literal_eval(keyword.value)

    def literal_assignments(tree):
        values = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        try:
                            values[target.id] = ast.literal_eval(node.value)
                        except (ValueError, TypeError):
                            pass
        return values

    config_teams = literal_assignments(config).get('SIM_TEAM_MOTION_BACKENDS', {})
    launch_values = literal_assignments(launch)
    launch_teams = launch_values.get('SIM_TEAM_MOTION_BACKENDS', {})
    if config_teams != launch_teams:
        raise ValueError('Strategy and perception disagree on SIM_TEAM_MOTION_BACKENDS. Rebuild the package')
    if (not isinstance(config_teams, dict)
            or any(type(k) is not int or v not in ('booster', 'bhuman')
                   for k, v in config_teams.items())):
        raise ValueError('Invalid SIM_TEAM_MOTION_BACKENDS')
    launch_defaults = {}
    for node in ast.walk(launch):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == 'DeclareLaunchArgument' and node.args
                and isinstance(node.args[0], ast.Constant)):
            name = node.args[0].value
            for keyword in node.keywords:
                if keyword.arg == 'default_value':
                    if (name == 'motion_backend' and isinstance(keyword.value, ast.Call)
                            and isinstance(keyword.value.func, ast.Name)
                            and keyword.value.func.id == 'default_motion_backend'):
                        launch_defaults[name] = launch_values.get('DEFAULT_MOTION_BACKEND')
                        continue
                    launch_defaults[name] = default_value(keyword.value, {
                        'motion_backend': 'SOCCER_MOTION_BACKEND',
                        'bhuman_sim_prefix': 'SOCCER_BHUMAN_SIM_PREFIX',
                    }.get(name))
    detection = defaults.get('sim_detection')
    backend = defaults.get('motion_backend')
    if type(detection) is not bool or backend not in ('booster', 'bhuman'):
        raise ValueError('Cannot determine sim_detection or motion_backend from the package')
    if launch_defaults.get('sim_detection') != str(detection).lower():
        raise ValueError('Strategy and perception disagree on sim_detection. Align them and run scripts/internal/agent/build_agent.sh')
    if launch_defaults.get('motion_backend') != backend:
        raise ValueError('Strategy and perception disagree on motion_backend. Align them and run scripts/internal/agent/build_agent.sh')
    motion_prefix = launch_defaults.get('bhuman_sim_prefix')
    if (config_teams.get(2, backend) == 'bhuman'
            and (not isinstance(motion_prefix, str) or not Path(motion_prefix).is_absolute())):
        raise ValueError('The default bhuman_sim_prefix must be an absolute path inside the container, '
                         'such as /opt/soccer-python/current/install_motion_sim. Rebuild after changing it')
    return dict(id=meta['id'], motion_backend=backend, sim_team_motion_backends=config_teams, sim_detection=detection,
                bhuman_sim_prefix=motion_prefix)


def find_launcher(execute, requested=None):
    candidates = [requested] if requested else list(LAUNCHER_CANDIDATES)
    return json_result(run(execute + ['python3', '-c',
        'import json, pathlib, sys; '
        'print(json.dumps(next((p for p in json.loads(sys.argv[1]) '
        'if pathlib.Path(p).is_file() and '
        'all((pathlib.Path(p).parent.parent/f).is_file() for f in json.loads(sys.argv[2]))), None)))',
        json.dumps(candidates), json.dumps(RUNNER_MODULES)], capture=True))


def host_runner_source(requested=None):
    for source in ([requested] if requested else [STUDIO_SCRIPTS, BUNDLED_RUNNER]):
        if all((source / file).is_file() for file in RUNNER_FILES):
            return source
    if requested:
        missing = ', '.join(file for file in RUNNER_FILES if not (requested / file).is_file())
        raise ValueError(f'--runner-source {requested} lacks {missing}')
    raise ValueError(f'Missing team launcher. Restore {BUNDLED_RUNNER} from the distribution '
                     'or point --runner-source to a directory containing football_team_runner and agent_common.')


def check_motion_resources(execute, package):
    if package['sim_team_motion_backends'].get(2, package['motion_backend']) != 'bhuman':
        return
    run(execute + ['python3', '-c', '''
import ctypes
import hashlib
import json
from pathlib import Path
import sys
p = Path(sys.argv[1])
config = p / 'share/bhuman_motion/config/k1.yaml'
if not config.is_file():
    raise SystemExit(f'Missing B-Human configuration: {config}. On the host, run '
                     './scripts/setup_sim_container.sh --container NAME --motion-backend bhuman')
core = ctypes.CDLL(str(p / 'lib/libbhuman_motion_sim.so'))
if not hasattr(core, 'bhm_ball_snapshot'):
    raise SystemExit('Update simulator motion on the host: '
                     './scripts/setup_sim_container.sh --container NAME --motion-backend bhuman')
models = p / 'share/bhuman_motion/models'
manifest = json.loads((models / 'sha256.json').read_text())
for name in ('K1_walk.onnx', 'K1_kick_inner.onnx', 'K1_fast_standup.onnx', 'K1_getup.onnx'):
    path = models / name
    if name in ('K1_fast_standup.onnx', 'K1_getup.onnx') and not path.is_file():
        continue
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]:
        raise SystemExit(f'Missing or invalid B-Human model: {path}')
print('B-Human motion, configuration and models verified. The Agent checks inference at startup.')
''', package['bhuman_sim_prefix']])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--container', required=True, help='Running Studio virtual robot container name or ID')
    parser.add_argument('--agent-source', '--blue-agent-source', type=Path, help='Blue soccer-python package (default: newest valid package in build/)')
    parser.add_argument('--red-agent-source', type=Path, help='Override the selected opponent package path')
    parser.add_argument('--project', type=Path, help='Compatibility option; display only, does not modify the Studio project')
    parser.add_argument('--docker-bin', default='docker')
    parser.add_argument('--launcher', help='Absolute path to football_team_runner/launcher.py inside the container')
    parser.add_argument('--runner-source', type=Path,
                        help='Host source for a missing launcher (default: local Studio source, then scripts/studio_runner)')
    parser.add_argument('--check-runtime', action='store_true', help='Only check the container and launcher; no package, installation or launch required')
    parser.add_argument('--dry-run', action='store_true', help='Validate local packages and print the plan without accessing Docker')
    opponent = parser.add_mutually_exclusive_group()
    opponent.add_argument('--match', action='store_true', help='Restart both teams with B-Human on red')
    opponent.add_argument('--booster-ai', action='store_true', help='Restart both teams with Studio SoccerAI on red')
    args = parser.parse_args(argv)
    red_id = None
    if args.booster_ai:
        red_id = BOOSTER_AGENT_ID
    elif args.match:
        red_id = BHUMAN_AGENT_ID
    if args.red_agent_source and not red_id:
        parser.error('--red-agent-source requires --match or --booster-ai')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.container):
        raise ValueError('Invalid container name or ID')
    if args.launcher and (not args.launcher.startswith('/') or '\n' in args.launcher):
        raise ValueError('--launcher must be an absolute path inside the container')
    package = None
    if not args.check_runtime:
        if args.agent_source is None:
            args.agent_source = Path(run([ROOT/'scripts/internal/agent/resolve_agent_artifact.sh', '--allow-sim-x86-only'],
                                         capture=True).stdout.strip())
        package = check_package(args.agent_source)
        print(f'Blue soccer-python: {args.agent_source.resolve()}\nPackage configuration: {json.dumps(package, ensure_ascii=False)}', flush=True)
        if red_id:
            if args.booster_ai:
                args.red_agent_source = args.red_agent_source or DEFAULT_BOOSTER_PACKAGE
                with zipfile.ZipFile(args.red_agent_source) as archive:
                    if json.loads(archive.read('agent.json')).get('id') != red_id:
                        raise ValueError('Expected the SoccerAI package from Booster Studio')
            else:
                args.red_agent_source = args.red_agent_source or DEFAULT_BHUMAN_PACKAGE
                check_bhuman_package(args.red_agent_source)
            if package['id'] == red_id:
                raise ValueError('Red and blue must use distinct Agent IDs')
            print(f'Red {red_id}: {args.red_agent_source.resolve()}', flush=True)
    if args.project:
        print(f'Project reference (read only): {args.project}', flush=True)
    if args.dry_run:
        print('Plan: check the running x86_64 container and team launcher; ' + (
            'read current status only.' if args.check_runtime else
            f'start {red_id} on red robot1..robot5 and soccer-python on blue robot6..robot10.' if red_id else
            'check motion assets, install and restart blue robot6..robot10, and keep red processes and bindings.'))
        return

    docker = [args.docker_bin]
    execute = docker + ['exec', '-u', '0', '-w', '/', args.container]
    state = json.loads(run(docker + ['inspect', '--type', 'container', args.container], capture=True).stdout)[0]
    if not state['State']['Running']:
        raise ValueError('Container is not running. Open the virtual robot and match scene in Studio first')
    if run(execute + ['uname', '-m'], capture=True).stdout.strip() != 'x86_64':
        raise ValueError('This launcher supports only the validated Linux x86_64 simulator')
    launcher_path = find_launcher(execute, args.launcher)
    if args.launcher and not launcher_path:
        raise ValueError(f'Team launcher missing or incomplete: {args.launcher}')
    if args.check_runtime:
        if launcher_path:
            with (ROOT/'scripts/internal/studio/start_sim_team.py').open() as helper_source:
                command = docker + ['exec', '-i', '-u', '0', '-w', '/', args.container,
                                    'python3', '-', '--launcher', launcher_path, '--status']
                print(run(command, stdin=helper_source, capture=True).stdout, flush=True)
        else:
            print('No 5v5 team launcher is installed in this container.')
        return
    source = None
    if not launcher_path:
        source = host_runner_source(args.runner_source)
    check_motion_resources(execute, package)
    remote_stage = run(execute + ['mktemp', '-d', '/tmp/soccer-agent.XXXXXX'], capture=True).stdout.strip()
    helper = remote_stage + '/start_sim_team.py'
    remote_package = remote_stage + '/soccer.agent'
    remote_red = remote_stage + '/red.agent'
    try:
        if source:
            stage = remote_stage + '/runner'
            run(execute + ['mkdir', stage])
            for name in ('football_team_runner', 'agent_common'):
                run(docker + ['cp', source/name, f'{args.container}:{stage}/'])
            run(execute + ['flock', PRIVATE_RUNNER + '.lock', 'sh', '-ec',
                           """if [ ! -d "$2" ]; then
                               stage=$(mktemp -d "$2.XXXXXX")
                               trap 'rm -rf -- "$stage"' EXIT
                               cp -a "$1/." "$stage"
                               mv -T "$stage" "$2"
                           fi""", 'install-team-runner', stage, PRIVATE_RUNNER])
            launcher_path = PRIVATE_RUNNER + '/football_team_runner/launcher.py'
        launcher = execute + ['python3', launcher_path]
        run(docker + ['cp', args.agent_source.resolve(), f'{args.container}:{remote_package}'])
        if red_id:
            run(docker + ['cp', args.red_agent_source.resolve(), f'{args.container}:{remote_red}'])
            team_args = ['--team', '1', '--agent', red_id, '--package', remote_red,
                         '--blue-agent', package['id'], '--blue-package', remote_package]
        else:
            team_args = ['--team', '2', '--agent', package['id'], '--package', remote_package]
        run(docker + ['cp', ROOT/'scripts/internal/studio/start_sim_team.py', f'{args.container}:{helper}'])
        result = run(execute + ['python3', helper, '--launcher', launcher_path, *team_args], capture=True)
        print(result.stdout, flush=True)
    finally:
        try:
            if source:
                run(execute + ['rm', '-rf', remote_stage + '/runner'])
            run(execute + ['rm', '-f', remote_package, remote_red, helper])
            run(execute + ['rmdir', remote_stage])
        except (OSError, subprocess.CalledProcessError) as error:
            print(f'Could not remove temporary files (deployment result unchanged): {error}', file=sys.stderr)

    report = json_result(result)
    if args.booster_ai:
        print(f'Team 1 ({report["teams"]["1"]}) ready as a single team Agent.')
    for team, players in report['players'].items():
        print(f'Team {team} ({report["teams"][team]}) ready: {", ".join(players)}')
    if package['sim_team_motion_backends'].get(2, package['motion_backend']) == 'bhuman':
        print('Agent activation does not confirm motion takeover. Check ready, owner and fault on /robot6/bhuman_motion/status.')
    print('Stop blue only:' + shlex.join(launcher + ['--team', '2', '--stop']))
    print('Show team status:' + shlex.join(launcher + ['--status']))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, IndexError, TypeError, SyntaxError, OSError,
            zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        raise SystemExit(f'[deploy_sim_agent] {error}')
