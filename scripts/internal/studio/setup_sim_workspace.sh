#!/usr/bin/env bash
# Internal worker: invoked only in a new permanent run by setup_sim_container.sh.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
BACKEND=cpu
MOTION_BACKEND=booster
APT_MIRROR=tsinghua
SKIP_ROSDEP=0
STAGE=preflight
READY="$ROOT/.soccer-ready.json"
MIRROR_CHANGED=0

die() { printf '[setup_workspace][ERROR] %s\n' "$*" >&2; exit 1; }
trap 'status=$?; if ((status)); then printf "[setup_workspace][ERROR] stage=%s status=%s workspace=%s\n" "$STAGE" "$status" "$ROOT" >&2; fi' EXIT
stage() { STAGE="$1"; printf '\n[setup_workspace] %s\n' "$STAGE"; }
while (($#)); do
  case "$1" in
    --motion-backend|--backend|--apt-mirror)
      (($# >= 2)) || die "$1 requires a value"
      case "$1" in
        --backend) BACKEND="$2" ;;
        --motion-backend) MOTION_BACKEND="$2" ;;
        --apt-mirror) APT_MIRROR="$2" ;;
      esac
      shift 2 ;;
    --skip-rosdep) SKIP_ROSDEP=1; shift ;;
    -h|--help)
      printf '%s\n' 'Internal worker: setup_sim_workspace.sh [--backend cpu|openvino|gpu] [--apt-mirror tsinghua|aliyun|huawei|none] [--motion-backend booster|bhuman] [--skip-rosdep]' \
        'Use setup_sim_container.sh from the host; this worker installs dependencies.'
      exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done
case "$MOTION_BACKEND" in booster|bhuman) ;; *) die "motion-backend must be booster or bhuman" ;; esac
case "$BACKEND" in cpu|openvino|gpu) ;; *) die 'backend must be cpu, openvino, or gpu' ;; esac
case "$APT_MIRROR" in tsinghua|aliyun|huawei|none) ;; *) die 'apt-mirror must be tsinghua, aliyun, huawei, or none' ;; esac

apply_apt_mirror() {
  local mirror="$1"
  [[ "$mirror" != "none" ]] || return 0

  local ubuntu_mirror=""
  local ros_mirror=""
  case "$mirror" in
    tsinghua)
      ubuntu_mirror="https://mirrors.tuna.tsinghua.edu.cn/ubuntu"
      ros_mirror="https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu"
      ;;
    aliyun)
      ubuntu_mirror="https://mirrors.aliyun.com/ubuntu"
      ros_mirror="https://mirrors.aliyun.com/ros2/ubuntu"
      ;;
    huawei)
      ubuntu_mirror="https://repo.huaweicloud.com/ubuntu"
      ros_mirror="https://repo.huaweicloud.com/ros2/ubuntu"
      ;;
    *) die "unsupported apt-mirror: $mirror" ;;
  esac

  printf '[setup_workspace] Configuring apt mirrors (%s)...\n' "$mirror"
  local before after
  if [[ -f /etc/apt/sources.list ]]; then
    before="$(md5sum /etc/apt/sources.list | awk '{print $1}')"
    [[ -f /etc/apt/sources.list.orig ]] || cp -p /etc/apt/sources.list /etc/apt/sources.list.orig
    sed -E -i "s#https?://[a-zA-Z0-9._-]+/ubuntu/?#${ubuntu_mirror}/#g" /etc/apt/sources.list
    after="$(md5sum /etc/apt/sources.list | awk '{print $1}')"
    if [[ "$before" != "$after" ]]; then
      MIRROR_CHANGED=1
    fi
  fi

  shopt -s nullglob
  for list_file in /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
    before="$(md5sum "$list_file" | awk '{print $1}')"
    [[ -f "${list_file}.orig" ]] || cp -p "$list_file" "${list_file}.orig"
    sed -E -i \
      -e "s#https?://[^ ]+/ros2?/ubuntu/?#${ros_mirror}/#g" \
      -e "s#https?://(packages\.ros\.org/ros2?|repo\.ros2\.org)/ubuntu/?#${ros_mirror}/#g" \
      -e "s#^Types:.*deb-src.*#Types: deb#g" \
      -e "s#^deb-src .+# #g" \
      "$list_file"
    after="$(md5sum "$list_file" | awk '{print $1}')"
    if [[ "$before" != "$after" ]]; then
      MIRROR_CHANGED=1
    fi
  done
  shopt -u nullglob
}

# Do not let an inherited project interpreter or Python optimization setting
# affect dependency tools or assertion-based smoke checks.
unset VIRTUAL_ENV PYTHONHOME PYTHONOPTIMIZE COLCON_DEFAULTS_FILE

[[ "$(id -u)" == 0 ]] || die 'container root is required'
[[ -f /opt/ros/humble/setup.bash ]] || die 'ROS Humble setup missing'
for tool in uv apt-get dpkg-query timeout; do
  command -v "$tool" >/dev/null || die "required tool not found: $tool"
done
for file in pyproject.toml uv.lock scripts/internal/k1/setup_booster_env.sh scripts/internal/studio/start_sim.sh; do
  [[ -f "$ROOT/$file" ]] || die "source file missing: $file"
done
[[ -x "$ROOT/scripts/internal/studio/start_sim.sh" ]] || die 'startup script is not executable'
# The public entry creates the run; this guard also prevents accidental in-place
# execution from a developer workspace or an already-built version.
[[ -f "$ROOT/../../.soccer-sim-workspace" && ! -L "$ROOT/../../.soccer-sim-workspace" ]] \
  || die 'not in a managed container run; use setup_sim_container.sh'
[[ "$(<"$ROOT/../../.soccer-sim-workspace")" == soccer-sim-v1 && "$(basename -- "$(dirname -- "$ROOT")")" == runs ]] \
  || die 'invalid managed workspace'
for path in .venv build install log .soccer-ready.json; do
  [[ ! -e "$ROOT/$path" && ! -L "$ROOT/$path" ]] || die "candidate is not fresh: $path"
done
/usr/bin/python3 -I -c '
import pathlib, re, sys
if sys.version_info[:2] != (3, 10):
    raise SystemExit("System Python 3.10 is required")
release = pathlib.Path("/etc/os-release").read_text()
if not re.search(r"^ID=\"?ubuntu\"?$", release, re.M) or not re.search(r"^VERSION_ID=\"?22.04\"?$", release, re.M):
    raise SystemExit("Ubuntu 22.04 is required")
'
cd -P -- "$ROOT"

stage system-dependencies
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l

need_update=0
if [[ "$APT_MIRROR" != "none" ]]; then
  apply_apt_mirror "$APT_MIRROR"
  ((MIRROR_CHANGED)) && need_update=1
fi

missing=()
motion_packages=()
if [[ "$MOTION_BACKEND" == bhuman ]]; then motion_packages=(libeigen3-dev libyaml-cpp-dev); fi
for package in "${motion_packages[@]}" build-essential cmake procps python3-dev python3-colcon-common-extensions python3-rosdep ros-humble-cv-bridge; do
  if [[ "$(dpkg-query -W -f='${Status}' "$package" 2>/dev/null || true)" != 'install ok installed' ]]; then
    missing+=("$package")
  fi
done
if ((${#missing[@]})); then
  need_update=1
fi

# rosdep may need packages that are absent even when the base tools above are
# installed. Refresh their versions too; cached mirror indexes can point at
# archives that have already been replaced and return 404 during rosdep install.
if ((!SKIP_ROSDEP)); then
  need_update=1
fi

# Refresh a missing ROS 2 package index before rosdep install in the container.
shopt -s nullglob
ros_lists=(/var/lib/apt/lists/*ros2*Packages* /var/lib/apt/lists/*ros*Packages*)
shopt -u nullglob
if [[ "${#ros_lists[@]}" -eq 0 ]]; then
  need_update=1
fi

if ((need_update)); then
  printf '[setup_workspace] Updating package lists via apt...\n'
  apt-get update -o Acquire::http::Timeout=15 -o Acquire::https::Timeout=15 \
    -o Acquire::Retries=2 -o APT::Update::Error-Mode=any
else
  printf '[setup_workspace] Base dependencies present and rosdep skipped; keeping cached apt indexes\n'
fi

if ((${#missing[@]})); then
  printf '[setup_workspace] Installing missing system packages: %s\n' "${missing[*]}"
  apt-get install -y --no-install-recommends "${missing[@]}"
fi

# ROS setup scripts are not nounset-safe. Do not rewrite DDS/domain settings.
set +u
# shellcheck disable=SC1091
source "$ROOT/scripts/internal/k1/setup_booster_env.sh"
set -u
command -v rosdep >/dev/null || die 'rosdep unavailable after system dependency installation'
command -v colcon >/dev/null || die 'colcon unavailable after system dependency installation'
stage ros-dependencies
if ((SKIP_ROSDEP)); then
  printf '[setup_workspace] Skipping rosdep (--skip-rosdep requested)\n'
else
  if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then
    rosdep init || true
  fi
  rosdep update --rosdistro humble || printf '[setup_workspace][WARN] rosdep update failed; continuing with rosdep install\n' >&2
  rosdep install --from-paths src --ignore-src --rosdistro humble -r -y
fi

stage python-dependencies
# Never inherit an activated project environment or let uv fetch another Python.
export COLCON_HOME="$ROOT/.colcon"
SHARED_VENV="$(cd -- "$ROOT/../.." && pwd -P)/.venv"

if [[ ! -f "$SHARED_VENV/pyvenv.cfg" ]]; then
  printf '[setup_workspace] Creating shared virtualenv at %s...\n' "$SHARED_VENV"
  uv venv "$SHARED_VENV" --python /usr/bin/python3 --system-site-packages --no-managed-python --no-python-downloads
else
  printf '[setup_workspace] Reusing shared virtualenv at %s\n' "$SHARED_VENV"
fi

# Link candidate .venv to the persistent shared virtualenv
ln -sfn "$SHARED_VENV" "$ROOT/.venv"
if [[ -f "$SHARED_VENV/bin/activate" ]]; then
  sed -i "s#^VIRTUAL_ENV=.*#VIRTUAL_ENV='$SHARED_VENV'#g" "$SHARED_VENV/bin/activate"
fi

export UV_PROJECT_ENVIRONMENT="$SHARED_VENV" UV_PYTHON_DOWNLOADS=never
uv sync --locked --extra "$BACKEND" --extra sim-check --python "$SHARED_VENV/bin/python3" --no-managed-python --no-python-downloads
set +u
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
set -u
python_prefix="$(python3 -c 'import sys; print(sys.prefix)')"
[[ "$python_prefix" == "$ROOT/.venv" || "$python_prefix" == "$SHARED_VENV" ]] || die 'venv Python is not active'

if [[ "$MOTION_BACKEND" == bhuman ]]; then
  stage bhuman-sim-core
  ./scripts/internal/motion/build_bhuman_sim.sh
fi

stage colcon-build
python3 "$(command -v colcon)" --log-base "$ROOT/log" build \
  --build-base "$ROOT/build" --install-base "$ROOT/install"
[[ -f install/setup.bash ]] || die 'colcon did not produce install/setup.bash'
set +u
# shellcheck disable=SC1091
source "$ROOT/install/setup.bash"
set -u

stage smoke-checks
# No rclpy.init(), ChannelFactory construction, robot connection or node startup.
# Keep PYTHONPATH from ROS/colcon setup for generated messages and rclpy.
# This is the user's project code, not an untrusted archive-reader process.
timeout --kill-after=5s 120s python3 - "$ROOT" "$BACKEND" <<'PY'
import importlib.metadata as metadata
import os
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
backend = sys.argv[2]
venv = root / '.venv'
assert sys.version_info[:2] == (3, 10), 'Python must be 3.10'
assert Path(sys.prefix).resolve() == venv.resolve(), 'Wrong Python environment'
assert Path(sys.executable).parent in (venv / 'bin', venv.resolve() / 'bin'), 'Wrong Python executable'
assert 'include-system-site-packages = true' in (venv.resolve() / 'pyvenv.cfg').read_text().lower()

sys.path.insert(0, str(root))
from src.player import Player
from src.framework.context.ros.source import RosContextSource
import rclpy
from cv_bridge import CvBridge
import cv2
import numpy as np
from soccer_interfaces.action import EnterField
from booster_robotics_sdk_python import ChannelFactory, Odometer, B1OdometerStateSubscriber
from boosteros.robots.booster import BoosterRobot, FallDownState, SoccerKickManager
import onnxruntime as ort
from ament_index_python.packages import get_package_share_directory

assert int(np.__version__.split('.')[0]) < 2, 'NumPy 2 is incompatible with this ROS/ORT stack'
assert Path(ort.__file__).resolve().is_relative_to(venv.resolve()), 'ORT was loaded outside the new venv'
expected_dist = {'cpu': 'onnxruntime', 'openvino': 'onnxruntime-openvino', 'gpu': 'onnxruntime-gpu'}[backend]
# System site-packages may advertise another distribution. Only this venv must
# contain exactly one of the mutually exclusive ORT wheels.
local_ort = set()
for dist in metadata.distributions():
    name = dist.metadata.get('Name', '').lower().replace('_', '-')
    if name in {'onnxruntime', 'onnxruntime-openvino', 'onnxruntime-gpu'}:
        if Path(dist.locate_file('')).resolve().is_relative_to(venv.resolve()):
            local_ort.add(name)
assert local_ort == {expected_dist}, f'Wrong ORT distributions in venv: {local_ort}'

for package, name in [('game_controller', 'game_controller_node'),
                      ('localization', 'localization_node'), ('vision', 'vision_node'), ('vision', 'obstacle_node')]:
    node = root / 'install' / package / 'lib' / package / name
    assert node.is_file() and os.access(node, os.X_OK), f'Missing executable: {node}'
    shebang = node.open('rb').readline().decode().strip()
    assert shebang.startswith('#!'), f'Missing shebang: {node}'
    interpreter = Path(shebang[2:])
    # Compare lexical paths: venv Python usually resolves to /usr/bin/python3.
    assert (interpreter.parent in (venv / 'bin', venv.resolve() / 'bin')) and interpreter.is_file(), f'Wrong interpreter in {node}: {shebang}'
    subprocess.run([str(interpreter), '-I', '-c',
                    'import sys; from pathlib import Path; assert Path(sys.prefix).resolve() == Path(sys.argv[1]).resolve()', str(venv)], check=True, timeout=10)
    print(f'[setup_workspace] entry OK: {node}')

from launch import LaunchContext
from launch.launch_description_sources import PythonLaunchDescriptionSource

launch_dir = root / 'src/framework/perception/launch'
for name in ('agent_sim.launch.py', 'agent_real.launch.py', 'agent_qcom.launch.py'):
    launch_file = launch_dir / name
    assert launch_file.is_file(), f'Missing source launch file: {name}'
    PythonLaunchDescriptionSource(str(launch_file)).get_launch_description(LaunchContext())
vision = Path(get_package_share_directory('vision'))
assert vision.resolve().is_relative_to(root / 'install'), 'Models came from an older workspace'
for name in ('obj_det_sim.onnx', 'field_line_sim.onnx'):
    assert (vision / 'models' / name).is_file(), f'Missing installed model: {name}'
print('[setup_workspace] Python/ROS/SDK imports, entries, launch and models OK')
PY

if [[ "$MOTION_BACKEND" == bhuman ]]; then
  timeout --kill-after=5s 60s python3 - "$ROOT/install_motion_sim" <<'PY_BHUMAN'
from pathlib import Path
import sys
from bhuman_sim.native import NativeCore
prefix = Path(sys.argv[1])
core = NativeCore(prefix / 'lib/libbhuman_motion_sim.so',
                  prefix / 'share/bhuman_motion/config/k1.yaml',
                  prefix / 'share/bhuman_motion/models')
try:
    core.observe(1., [0.]*22, [0.]*22, [0.]*3, [0.]*3)
    core.start(1.)
    command = core.step(1., .02, [0.]*3, False, 0., 0.)
    assert len(command) == 96
    print(f'[setup_workspace] B-Human native/ONNX inference OK; get-up models: {core.recovery_enabled}')
finally:
    core.close()
PY_BHUMAN
fi

timeout --kill-after=5s 60s python3 -I - "$BACKEND" <<'PY'
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

backend = sys.argv[1]
provider = {'cpu': 'CPUExecutionProvider', 'gpu': 'CUDAExecutionProvider',
            'openvino': 'OpenVINOExecutionProvider'}[backend]
print('[setup_workspace] advertised providers:', ort.get_available_providers(), flush=True)
assert provider in ort.get_available_providers(), f'Requested provider unavailable: {provider}'
graph = helper.make_graph(
    [helper.make_node('MatMul', ['x', 'y'], ['z'])], 'backend-smoke',
    [helper.make_tensor_value_info('x', TensorProto.FLOAT, [2, 2]),
     helper.make_tensor_value_info('y', TensorProto.FLOAT, [2, 2])],
    [helper.make_tensor_value_info('z', TensorProto.FLOAT, [2, 2])])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
model.ir_version = 8
onnx.checker.check_model(model)
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
session = ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=[provider])
session.disable_fallback()
assert provider in session.get_providers(), f'Session fell back from {provider}: {session.get_providers()}'
x = np.array([[1, 2], [3, 4]], dtype=np.float32)
y = np.array([[2, 0], [0, 2]], dtype=np.float32)
result = session.run(['z'], {'x': x, 'y': y})[0]
assert np.isfinite(result).all(), 'Non-finite inference result'
np.testing.assert_allclose(result, x @ y, rtol=1e-5, atol=1e-6)
assert provider in session.get_providers(), 'Provider disappeared during inference'
print(f'[setup_workspace] {provider}: session initialization and inference passed '
      '(does not prove every operator ran on the accelerator)')
PY

# Validate a fixed preview, independent of inherited runtime team/device defaults.
preview="$(timeout --kill-after=5s 15s bash "$ROOT/scripts/internal/studio/start_sim.sh" --dry-run \
  --team-a-id 1 --team-b-id 2 --perception-mode real --vision-device cpu)"
printf '%s\n' "$preview"
timeout --kill-after=5s 15s python3 -I -c '
import shlex, sys
from pathlib import Path
launch_file = Path(sys.argv[2]) / "src/framework/perception/launch/agent_sim.launch.py"
commands = [shlex.split(line) for line in sys.argv[1].splitlines() if line and not line.startswith("[start_sim]")]
assert len(commands) == 10, "Expected ten startup commands"
for index, command in enumerate(commands, 1):
    assert command[1:3] == ["launch", str(launch_file)]
    assert f"namespace:=robot{index}" in command
' "$preview" "$ROOT"

stage ready
python3 -I - "$READY" "$BACKEND" <<'PY'
import json
import sys
with open(sys.argv[1], 'x') as output:
    json.dump({'version': 1, 'backend': sys.argv[2]}, output)
    output.write('\n')
PY
printf '[setup_workspace] Verified workspace: %s (backend=%s); no robots started\n' "$ROOT" "$BACKEND"
