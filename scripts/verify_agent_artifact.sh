#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
allow_sim_only=0
real_jetson=0
write_checksum=0
if [[ "${1:-}" == --write-checksum ]]; then
  write_checksum=1
  shift
fi
if [[ "${1:-}" == --allow-sim-x86-only ]]; then
  allow_sim_only=1
  shift
elif [[ "${1:-}" == --real-jetson ]]; then
  real_jetson=1
  shift
fi
AGENT_FILE="${1:-}"

if [[ $# != 1 || -z "$AGENT_FILE" ]]; then
  printf 'Usage: %s [--write-checksum] [--allow-sim-x86-only|--real-jetson] PATH_TO_AGENT\n' "$0" >&2
  exit 2
fi
[[ -f "$AGENT_FILE" ]] || { printf 'agent package not found: %s\n' "$AGENT_FILE" >&2; exit 1; }

if (( real_jetson && ! write_checksum )); then
  # Check this exact file, even if the adjacent checksum lists another archive.
  [[ -f "${AGENT_FILE}.sha256" ]] || { echo "Missing ${AGENT_FILE}.sha256" >&2; exit 1; }
  (cd "$(dirname "$AGENT_FILE")"
   name=$(basename "$AGENT_FILE")
   [[ "$(sha256sum -- "$name")" == "$(cat -- "$name.sha256")" ]] ||
     { echo "Checksum mismatch: $name" >&2; exit 1; })
elif (( ! write_checksum )) && [[ -f "${AGENT_FILE}.sha256" ]]; then
  (cd "$(dirname "$AGENT_FILE")" && sha256sum --check "$(basename "${AGENT_FILE}.sha256")")
fi

expected_id="$(grep -m1 '^id[[:space:]]*=' "$PROJECT_DIR/agent.toml" | awk -F'"' '{print $2}')"
expected_version="$(grep -m1 '^version[[:space:]]*=' "$PROJECT_DIR/agent.toml" | awk -F'"' '{print $2}')"
platform_line="$(awk '
  /^[[:space:]]*\[platform\][[:space:]]*(#.*)?$/ { in_platform=1; next }
  /^[[:space:]]*\[/ { in_platform=0 }
  in_platform && /^[[:space:]]*supports[[:space:]]*=/ {
    sub(/#.*/, ""); print; exit
  }
' "$PROJECT_DIR/build.toml")"
expected_platforms="$(printf '%s\n' "$platform_line" | sed 's/[^a-zA-Z0-9_.-]/ /g' | awk '{$1=""; print}')"

if (( real_jetson )); then expected_platforms=real_jetson; fi
[[ -n "$expected_id" && -n "$expected_version" && -n "$expected_platforms" ]] \
  || { printf 'could not read id/version/platform.supports from source configs\n' >&2; exit 1; }

python3 - "$AGENT_FILE" "$expected_id" "$expected_version" "$expected_platforms" "$PROJECT_DIR" "$allow_sim_only" <<'PY'
from __future__ import annotations

import json
import hashlib
import sys
import zipfile
from pathlib import Path

agent_file = Path(sys.argv[1])
expected_id = sys.argv[2]
expected_version = sys.argv[3]
expected_platforms = set(sys.argv[4].split())

with zipfile.ZipFile(agent_file) as archive:
    names = set(archive.namelist())
    try:
        metadata = json.loads(archive.read("agent.json"))
    except KeyError as exc:
        raise SystemExit("agent package is missing agent.json") from exc

if metadata.get("id") != expected_id:
    raise SystemExit(f"agent id mismatch: package={metadata.get('id')!r} source={expected_id!r}")
if metadata.get("version") != expected_version:
    raise SystemExit(
        f"agent version mismatch: package={metadata.get('version')!r} source={expected_version!r}"
    )

strategy_roots = [name.removesuffix("adapter.py") for name in names
                  if name.endswith("/framework/perception/brain/strategy/adapter.py")]
if len(strategy_roots) != 1:
    raise SystemExit("missing unique Python five-player strategy package")
strategy_root = strategy_roots[0]
python_root = strategy_root.removesuffix("framework/perception/brain/strategy/")
source = Path(sys.argv[5]) / "src"
required_strategy = {path.relative_to(source).as_posix()
                     for module in ("match", "framework/diagnostics", "framework/perception/brain/strategy")
                     for path in (source / module).rglob("*.py")}
required_strategy.update(("five_player_strategy.py", "strategy.py", "team_worker.py"))
missing_strategy = {python_root + name for name in required_strategy} - names
brain_root = strategy_root.removesuffix("strategy/")
missing_strategy.update({brain_root + "__init__.py",
                         brain_root.removesuffix("brain/") + "__init__.py"} - names)
if missing_strategy:
    raise SystemExit("missing Python strategy modules: " + ", ".join(sorted(missing_strategy)))
with zipfile.ZipFile(agent_file) as archive:
    for target, platform in (("sim_x86_64", "studio"), ("real_jetson", "k1")):
        if target not in expected_platforms:
            continue
        for layer in ("defaults.json", "scenarios/5v5.json", f"platforms/{platform}.json"):
            member = "agent/brain/share/brain/config/" + layer
            if member not in names or archive.read(member) != (source.parent / "config" / layer).read_bytes():
                raise SystemExit(f"missing or stale {target} policy: {layer}; rebuild Agent")
    stale_strategy = [name for name in required_strategy
                      if archive.read(python_root + name) != (source / name).read_bytes()]
if stale_strategy:
    raise SystemExit("stale Python strategy modules; rebuild Agent: " + ", ".join(sorted(stale_strategy)))

actual_platforms = set(metadata.get("requirements", {}).get("platforms", []))
if sys.argv[6] == '1' and actual_platforms == {'sim_x86_64'} and actual_platforms <= expected_platforms:
    expected_platforms = actual_platforms
missing_platforms = expected_platforms - actual_platforms
unexpected_platforms = actual_platforms - expected_platforms
if missing_platforms or unexpected_platforms:
    details = []
    if missing_platforms:
        details.append("missing=" + ",".join(sorted(missing_platforms)))
    if unexpected_platforms:
        details.append("unexpected=" + ",".join(sorted(unexpected_platforms)))
    raise SystemExit(
        "agent platform metadata differs from build.toml: " + " ".join(details)
    )

# Strategy-only packages no longer contain everything needed by BHuman.
required_suffixes = [
    '/reference_perception/filters.py', '/reference_perception/timeline.py',
    '/reference_perception/field.py', '/reference_perception/visual.py', '/reference_perception/relocalize.py',
    '/vision/reference_bridge.py', '/lib/vision/reference_vision_bridge',
]
# The bundler uses an unsuffixed brain/ directory for single-architecture
# packages. Inspect the ELF machine rather than guessing its directory name.
machines = set()
with zipfile.ZipFile(agent_file) as archive:
    for name in names:
        if not name.endswith('/lib/libsoccer_reference_perception.so'):
            continue
        with archive.open(name) as library:
            header = library.read(20)
        if len(header) >= 20 and header[:6] == b'\x7fELF\x02\x01':
            machines.add(int.from_bytes(header[18:20], 'little'))
for arch, machine, platforms in (
    ('x86_64', 62, {'sim_x86_64'}),
    ('aarch64', 183, {'sim_aarch64', 'real_jetson'}),
):
    if actual_platforms & platforms and machine not in machines:
        raise SystemExit('missing reference perception ELF library for ' + arch)
if 'real_jetson' in actual_platforms:
    required_suffixes.append('/lib/k1_reference_vision/vision_node')
missing_reference = [suffix for suffix in required_suffixes
                     if not any(name.endswith(suffix) for name in names)]
if missing_reference:
    raise SystemExit('missing reference perception runtime; rebuild Agent: '
                     + ', '.join(missing_reference))
manifest = json.loads((Path(sys.argv[5]) /
    'src/framework/perception/k1_reference_vision/MODELS.json').read_text())
with zipfile.ZipFile(agent_file) as archive:
    for filename, expected in manifest['files'].items():
        candidates = [name for name in names if name.endswith('/share/vision/models/' + filename)]
        if len(candidates) != 1:
            raise SystemExit('missing unique packaged reference model: ' + filename)
        info = archive.getinfo(candidates[0])
        digest = hashlib.sha256()
        with archive.open(info) as model:
            for chunk in iter(lambda: model.read(1024 * 1024), b''):
                digest.update(chunk)
        if info.file_size != expected['size'] or digest.hexdigest() != expected['sha256']:
            raise SystemExit('packaged reference model failed verification: ' + filename)

launches = metadata.get("ros2_launches", {})
ros2_package = metadata.get("ros2", {}).get("package_name")
if not ros2_package:
    raise SystemExit("agent metadata is missing ros2.package_name")

missing_launches = []
for platform in sorted(expected_platforms):
    launch_name = launches.get(platform)
    launch_path = (
        f"agent/{ros2_package}/share/{ros2_package}/launch/{launch_name}"
        if launch_name
        else None
    )
    if not launch_path or launch_path not in names:
        missing_launches.append(f"{platform}:{launch_path or '<missing>'}")
if missing_launches:
    raise SystemExit("agent package is missing launch files: " + ", ".join(missing_launches))

print(
    f"verified {agent_file.name}: id={expected_id} version={expected_version} "
    f"platforms={','.join(sorted(actual_platforms))}"
)
PY

if (( write_checksum )); then
  cd "$(dirname "$AGENT_FILE")"
  artifact_name=$(basename "$AGENT_FILE")
  checksum_tmp=$(mktemp -- "${artifact_name}.sha256.XXXXXX")
  trap 'rm -f -- "$checksum_tmp"' EXIT
  sha256sum -- "$artifact_name" > "$checksum_tmp"
  chmod 644 "$checksum_tmp"
  mv -f -- "$checksum_tmp" "${artifact_name}.sha256"
fi
