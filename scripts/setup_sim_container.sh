#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
CONTAINER=""
WORKSPACE=/opt/soccer-python
BACKEND=cpu
MOTION_BACKEND=booster
APT_MIRROR=tsinghua
SKIP_ROSDEP=0
DOCKER_BIN="${DOCKER_BIN:-docker}"
DRY_RUN=0

usage() {
  printf '%s\n' \
    'Usage: scripts/setup_sim_container.sh --container NAME [options]' \
    '' \
    'Prepare an existing container for ten ordinary ROS 2 robot stacks.' \
    'Run on the host/WSL, not inside the virtual-robot container.' \
    'Does not start robots, restart the container, or deploy Agent packages.' \
    '' \
    '  --container NAME        Existing running container (required)' \
    '  --workspace DIR         Managed container root (default: /opt/soccer-python)' \
    '                          Absolute path using letters, digits, /, _, -, .' \
    '                          No dot components, symlink parents, or bind mounts' \
    '  --motion-backend NAME  booster or bhuman (default: booster)' \
    '  --backend BACKEND       cpu, openvino, or gpu (default: cpu)' \
    '  --apt-mirror MIRROR     tsinghua, aliyun, huawei, or none (default: tsinghua)' \
    '  --skip-rosdep           Skip rosdep init, update, and dependency installation' \
    '  --docker-bin PATH       Docker executable (default: DOCKER_BIN or docker)' \
    '  --dry-run               Preview without Docker, temporary files, or changes' \
    '  -h, --help              Show help' \
    '' \
    'Requires host Bash, Git, tar, Python 3 and Docker; container root,' \
    'Ubuntu 22.04, ROS Humble, Python 3.10, uv, tar, flock and timeout.' \
    'Installs missing system/Python dependencies and builds a fresh version.' \
    'Old and failed runs are retained; system package changes are not rolled back.'
}

die() { printf '[setup_sim][ERROR] %s\n' "$*" >&2; exit 1; }

while (($#)); do
  case "$1" in
    --motion-backend|--container|--workspace|--backend|--apt-mirror|--docker-bin)
      (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || die "$1 requires a value"
      case "$1" in
        --container) CONTAINER="$2" ;;
        --workspace) WORKSPACE="$2" ;;
        --backend) BACKEND="$2" ;;
        --motion-backend) MOTION_BACKEND="$2" ;;
        --apt-mirror) APT_MIRROR="$2" ;;
        --docker-bin) DOCKER_BIN="$2" ;;
      esac
      shift 2 ;;
    --skip-rosdep) SKIP_ROSDEP=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

[[ "$CONTAINER" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die '--container requires a valid container name or ID'
case "$MOTION_BACKEND" in booster|bhuman) ;; *) die "motion-backend must be booster or bhuman" ;; esac
case "$BACKEND" in cpu|openvino|gpu) ;; *) die 'backend must be cpu, openvino, or gpu' ;; esac
case "$APT_MIRROR" in tsinghua|aliyun|huawei|none) ;; *) die 'apt-mirror must be tsinghua, aliyun, huawei, or none' ;; esac
[[ "$WORKSPACE" =~ ^/[a-zA-Z0-9_./-]+$ && "$WORKSPACE" != */ && "$WORKSPACE" != *//* ]] \
  || die 'workspace must be an absolute path without whitespace or special characters'
case "$WORKSPACE/" in */./*|*/../*) die 'workspace must not contain dot components' ;; esac
case "$WORKSPACE" in
  /bin/*|/boot/*|/dev/*|/etc/*|/lib/*|/lib64/*|/proc/*|/run/*|/sbin/*|/sys/*|/usr/*)
    die 'workspace must not be inside a system directory' ;;
esac
[[ "$WORKSPACE" == /*/* ]] || die 'workspace must be a dedicated directory, not a system root'

printf '[setup_sim] container=%s workspace=%s backend=%s apt-mirror=%s skip-rosdep=%s source=%s\n' \
  "$CONTAINER" "$WORKSPACE" "$BACKEND" "$APT_MIRROR" "$SKIP_ROSDEP" "$REPO_ROOT"
if ((DRY_RUN)); then
  printf '%s\n' \
    '[setup_sim] Preview only: validate container; archive current source; create runs/<id>;' \
    '  install missing apt/rosdep dependencies; uv sync --locked with one backend;' \
    '  build with venv Python; verify imports, node entries and backend inference;' \
    '  atomically promote current after success. No robots will be started.'
  exit 0
fi

for tool in git tar python3 "$DOCKER_BIN"; do
  command -v "$tool" >/dev/null 2>&1 || die "executable not found: $tool"
done
for file in pyproject.toml uv.lock scripts/internal/k1/setup_booster_env.sh \
    scripts/internal/studio/{setup_sim_workspace,start_sim,run_sim_container}.sh; do
  [[ -f "$REPO_ROOT/$file" ]] || die "required source file missing: $file"
done
[[ -d "$REPO_ROOT/src" ]] || die 'src directory missing'
[[ "$(git -C "$REPO_ROOT" rev-parse --show-toplevel)" == "$REPO_ROOT" ]] || die 'script must be in the repository root workspace'
inspection="$("$DOCKER_BIN" inspect --type container --format '{{.Id}} {{.State.Running}}' "$CONTAINER")" \
  || die "cannot inspect container: $CONTAINER (check Docker access)"
read -r container_id running <<< "$inspection"
[[ "$container_id" =~ ^[a-f0-9]{64}$ ]] || die 'Docker returned an invalid container ID'
[[ "$running" == true ]] || die "container is not running: $CONTAINER"

# This coordinator owns the lock for upload, build and publication. stdin is
# exclusively the archive; neither the worker nor its commands may consume it.
IFS= read -r -d '' REMOTE_SETUP <<'REMOTE' || true
set -Eeuo pipefail
root="$1"
backend="$2"
apt_mirror="${3:-tsinghua}"
skip_rosdep="${4:-0}"
motion_backend="${5:-booster}"
[[ "$(id -u)" == 0 ]] || { printf 'Container must run as root\n' >&2; exit 1; }
((BASH_VERSINFO[0] > 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] >= 1)))
[[ -f /opt/ros/humble/setup.bash ]] || { printf 'ROS Humble setup missing\n' >&2; exit 1; }
for tool in uv tar flock timeout apt-get dpkg-query tee; do
  command -v "$tool" >/dev/null || { printf 'Missing container tool: %s\n' "$tool" >&2; exit 1; }
done
/usr/bin/python3 -I -c '
import os, pathlib, re, sys
if sys.version_info[:2] != (3, 10):
    raise SystemExit("System Python 3.10 is required")
release = pathlib.Path("/etc/os-release").read_text()
if not re.search(r"^ID=\"?ubuntu\"?$", release, re.M) or not re.search(r"^VERSION_ID=\"?22.04\"?$", release, re.M):
    raise SystemExit("Ubuntu 22.04 is required")
root = pathlib.Path(sys.argv[1])
if str(root.resolve()) != str(root):
    raise SystemExit("Workspace and parents must not be symlinks")
for line in pathlib.Path("/proc/self/mountinfo").read_text().splitlines():
    mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), line.split()[4])
    if mount != "/" and (str(root) == mount or str(root).startswith(mount + "/")):
        raise SystemExit("Workspace must not be inside a mounted directory: " + mount)
marker = root / ".soccer-sim-workspace"
if root.exists():
    if not root.is_dir() or marker.is_symlink():
        raise SystemExit("Refusing unmanaged workspace: " + str(root))
    if not marker.is_file():
        # Migrate the layout used by older setup scripts.  The old workspace
        # consisted of /opt/soccer-python/current as a real directory, while
        # managed runs use current as a link into runs/.  Adopt only that
        # exact shape and retain the old directory as a failed-run-free backup.
        entries = list(root.iterdir())
        legacy = root / "current"
        if (len(entries) != 1 or legacy not in entries or legacy.is_symlink()
                or not legacy.is_dir()):
            raise SystemExit("Refusing unmanaged workspace: " + str(root))
        runs = root / "runs"
        runs.mkdir()
        backup = runs / "legacy-current"
        if backup.exists() or backup.is_symlink():
            raise SystemExit("Unsafe managed path: " + str(backup))
        legacy.rename(backup)
        marker.write_text("soccer-sim-v1\n")
    elif marker.read_text() != "soccer-sim-v1\n":
        raise SystemExit("Refusing unmanaged workspace: " + str(root))
else:
    root.mkdir(parents=True)
    marker.write_text("soccer-sim-v1\n")
for name in ("runs", ".venv", ".setup.lock"):
    p = root / name
    if p.is_symlink() or (p.exists() and (not p.is_dir() if name in ("runs", ".venv") else not p.is_file())):
        raise SystemExit("Unsafe managed path: " + str(p))
    if name == ".setup.lock" and p.exists() and p.stat().st_nlink != 1:
        raise SystemExit("Unsafe managed path: " + str(p))
' "$root"
# Append-only opening prevents a lock-conflict attempt from truncating a hardlink target.
exec 9>>"$root/.setup.lock"
flock -n 9 || { printf 'Another preparation holds the workspace lock\n' >&2; exit 1; }

# Validate current before creating a candidate; never overwrite an unknown path.
VALIDATE_CURRENT='
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
current = root / "current"
if current.is_symlink():
    target = current.resolve(strict=True)
    if target.parent != root / "runs" or target.is_symlink() or not target.is_dir():
        raise SystemExit("Unsafe current link")
    ready = target / ".soccer-ready.json"
    if ready.is_symlink() or not ready.is_file() or json.loads(ready.read_text()).get("version") != 1:
        raise SystemExit("current is not a verified workspace")
elif current.exists():
    raise SystemExit("Refusing to overwrite non-symlink current")
'
/usr/bin/python3 -I -c "$VALIDATE_CURRENT" "$root"
mkdir -p -- "$root/runs"
run="$(mktemp -d -- "$root/runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
printf '[setup_sim] candidate=%s (history and failed runs are retained)\n' "$run"
(
  stage=upload
  published=0
  trap 'status=$?; if ((status)); then printf "[setup_sim][ERROR] stage=%s status=%s candidate=%s log=%s/prepare.log published=%s\n" "$stage" "$status" "$run" "$run" "$published" >&2; fi' EXIT
  /usr/bin/python3 -I -c '
import pathlib, shutil, sys, tarfile
run = pathlib.Path(sys.argv[1])
archive = run / ".source.tar.gz"
with archive.open("xb") as output:
    shutil.copyfileobj(sys.stdin.buffer, output)
with tarfile.open(archive, "r:gz") as tar:
    seen = set()
    for member in tar.getmembers():
        p = pathlib.PurePosixPath(member.name)
        if p.is_absolute() or ".." in p.parts or member.name in seen or not (member.isfile() or member.issym()):
            raise SystemExit("Unsafe archive member: " + member.name)
        seen.add(member.name)
        if member.issym():
            destination = (run / p.parent / member.linkname).resolve()
            if not destination.is_relative_to(run):
                raise SystemExit("Archive link escapes workspace: " + member.name)
    # No file may be written through a symlink directory, regardless of order.
    links = {m.name for m in tar.getmembers() if m.issym()}
    for name in seen:
        if any(str(parent) in links for parent in pathlib.PurePosixPath(name).parents):
            raise SystemExit("Archive member traverses a symlink: " + name)
' "$run"
  tar --extract --gzip --file "$run/.source.tar.gz" --directory "$run" --no-same-owner --no-same-permissions
  stage=prepare
  prepare_args=(--backend "$backend" --apt-mirror "$apt_mirror" --motion-backend "$motion_backend")
  if [[ "$skip_rosdep" == "1" ]]; then
    prepare_args+=(--skip-rosdep)
  fi
  bash "$run/scripts/internal/studio/setup_sim_workspace.sh" "${prepare_args[@]}" </dev/null
  stage=publish
  /usr/bin/python3 -I -c "$VALIDATE_CURRENT" "$root"
  /usr/bin/python3 -I -c '
import json, os, pathlib, sys
root, run = map(pathlib.Path, sys.argv[1:3])
ready = run / ".soccer-ready.json"
if ready.is_symlink() or json.loads(ready.read_text()) != {"version": 1, "backend": sys.argv[3]}:
    raise SystemExit("Candidate ready metadata is missing or incorrect")
temporary = root / (".current-" + run.name)
os.symlink("runs/" + run.name, temporary)
os.replace(temporary, root / "current")
' "$root" "$run" "$backend"
  published=1
  printf '[setup_sim] Ready: %s/current -> %s\n' "$root" "$run"
) 2>&1 | tee "$run/prepare.log"
REMOTE

# A read-only preflight runs before even creating host temporary files.
"$DOCKER_BIN" exec "$container_id" bash --noprofile --norc -c '
set -e
[[ "$(id -u)" == 0 ]] || { printf "Container must run as root\n" >&2; exit 1; }
[[ -f /opt/ros/humble/setup.bash ]] || { printf "ROS Humble setup missing\n" >&2; exit 1; }
command -v uv >/dev/null || { printf "uv is required in the container\n" >&2; exit 1; }
/usr/bin/python3 -I -c "import sys; assert sys.version_info[:2] == (3, 10), \"System Python 3.10 is required\""
' || die 'container preflight failed; no source was uploaded'

temp_dir="$(mktemp -d -t soccer-sim-source-XXXXXXXX)"
trap 'rm -rf -- "$temp_dir"' EXIT
# Git supplies filenames, not committed blobs. Keep dirty/untracked source and
# models, but never transport host environments, private files or build outputs.
python3 -I - "$REPO_ROOT" "$temp_dir/files" <<'PY'
import os
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
excluded = {'.git', '.venv', 'build', 'install', 'log', 'dist', 'release',
            '__pycache__', '.eggs', '.pytest_cache', '.mypy_cache', '.ruff_cache',
            '.vscode', '.idea', '.ref', '.temp', '.claude', '.antigravitycli'}
files = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z', '--cached', '--others', '--exclude-standard'])
with open(sys.argv[2], 'wb') as output:
    for raw in sorted(set(files.split(b'\0')) - {b''}):
        name = os.fsdecode(raw)
        p = Path(name)
        if (name.startswith('config/local/')
                or any(part in excluded or part.endswith('.egg-info') for part in p.parts)
                or p.suffix in {'.agent', '.pyc', '.pyo', '.so'}
                or p.name in {'.DS_Store', 'Thumbs.db', '.soccer-ready.json', 'prepare.log', '.source.tar.gz'}):
            continue
        source = root / p
        if not source.exists() and not source.is_symlink():
            continue
        if p.is_absolute() or '..' in p.parts or any(parent.is_symlink() for parent in source.parents if parent != root):
            raise SystemExit('Unsafe source path: ' + name)
        if source.is_symlink():
            if not source.resolve().is_relative_to(root):
                raise SystemExit('Source symlink escapes repository: ' + name)
            if Path(os.readlink(source)).is_absolute():
                raise SystemExit('Source symlink must be relative for container relocation: ' + name)
        elif not source.is_file():
            raise SystemExit('Source is not a regular file: ' + name)
        output.write(raw + b'\0')
PY

tar --create --gzip --hard-dereference --file "$temp_dir/source.tar.gz" \
  --directory "$REPO_ROOT" --null --verbatim-files-from --no-recursion \
  --files-from "$temp_dir/files"
printf '[setup_sim] Source archive complete; preparing container %s\n' "$container_id"
"$DOCKER_BIN" exec -i "$container_id" bash --noprofile --norc -c "$REMOTE_SETUP" \
  setup-sim "$WORKSPACE" "$BACKEND" "$APT_MIRROR" "$SKIP_ROSDEP" "$MOTION_BACKEND" <"$temp_dir/source.tar.gz" \
  || die 'preparation failed; inspect the candidate log above. No startup was requested; system dependency changes are not rolled back.'

printf '\n[setup_sim] Preparation passed; robots have NOT been started.\n'
printf '[setup_sim] Simulator inputs and the /soccer/game_controller ROS bridge must be ready.\n'
for mode in real perfect; do
  printf '\n# Start with %s perception (run separately):\n' "$mode"
  startup=("$SCRIPT_DIR/internal/studio/run_sim_container.sh" --container "$CONTAINER")
  if [[ "$WORKSPACE" != /opt/soccer-python ]]; then
    startup+=(--workspace "$WORKSPACE")
  fi
  if [[ "$DOCKER_BIN" != docker ]]; then
    startup+=(--docker-bin "$DOCKER_BIN")
  fi
  startup+=(--perception-mode "$mode")
  if [[ "$MOTION_BACKEND" == bhuman ]]; then startup+=(--motion-backend bhuman); fi
  printf '%q ' "${startup[@]}"
  printf '\n'
done
