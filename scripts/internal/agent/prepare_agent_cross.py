#!/usr/bin/env python3
"""Build the missing std_msgs package offline in the official agent-dev ARM64 sysroot."""
import argparse
import fcntl
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile


STD_MSGS_CMAKE = '''cmake_minimum_required(VERSION 3.8)
project(std_msgs)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
file(GLOB interfaces RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "msg/*.msg")
rosidl_generate_interfaces(${PROJECT_NAME} ${interfaces} DEPENDENCIES builtin_interfaces)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
'''


def ensure_std_msgs(cross_root, host_prefix, jobs=2):
    """Compile target libraries from installed message definitions; never copy host binaries."""
    target = cross_root/'sysroot/opt/ros'/host_prefix.name
    toolchain = cross_root/'toolchain.cmake'
    if not toolchain.is_file() or not target.is_dir():
        raise ValueError(f'Missing ARM64 toolchain or sysroot: {cross_root}')
    with (cross_root/'.soccer-std-msgs.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = target/'share/std_msgs/cmake/std_msgsConfig.cmake'
        library = target/'lib/libstd_msgs__rosidl_generator_c.so'
        if config.is_file() and library.is_file():
            print('[agent_cross] ARM64 std_msgs is ready', flush=True)
            return
        source = host_prefix/'share/std_msgs'
        if not (source/'msg/Header.msg').is_file() or not (source/'package.xml').is_file():
            raise ValueError(f'Missing host ROS message definitions: {source}')
        print('[agent_cross] Building ARM64 std_msgs offline for the cross-compilation sysroot', flush=True)
        with tempfile.TemporaryDirectory(prefix='soccer-std-msgs-') as temporary:
            work = Path(temporary)
            shutil.copytree(source/'msg', work/'msg')
            shutil.copy2(source/'package.xml', work/'package.xml')
            (work/'CMakeLists.txt').write_text(STD_MSGS_CMAKE)
            commands = [
                ['cmake', '-S', str(work), '-B', str(work/'build'), '-DBUILD_TESTING=OFF',
                 f'-DCMAKE_TOOLCHAIN_FILE={toolchain}', f'-DCMAKE_INSTALL_PREFIX={target}'],
                ['cmake', '--build', str(work/'build'), '--parallel', str(jobs)],
                ['cmake', '--install', str(work/'build')],
            ]
            for index, command in enumerate(commands):
                log = work/f'{index}.log'
                with log.open('w') as output:
                    result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
                if result.returncode:
                    print(log.read_text(errors='replace')[-16000:], flush=True)
                    raise subprocess.CalledProcessError(result.returncode, command)
        print('[agent_cross] Built ARM64 std_msgs', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--cross-root', type=Path, default=Path(os.environ.get(
        'PYAGENT_XCOMPILER_ROOT', '/tmp/booster_agent_xcompiler')))
    parser.add_argument('--host-prefix', type=Path, default=Path('/opt/ros/humble'))
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('--jobs must be a positive integer')
    # agent-dev's official bundler uses this same TOML dependency on Python 3.10.
    import toml
    config = toml.load(args.project/'build.toml')
    supports = config.get('platform', {}).get('supports', ['real_jetson'])
    if platform.machine().lower() not in ('x86_64', 'amd64') or not any(
            p in ('sim_aarch64', 'real_jetson', 'real_qcom') for p in supports):
        return
    ensure_std_msgs(args.cross_root.resolve(), args.host_prefix.resolve(), args.jobs)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f'[agent_cross] {error}')
