#!/usr/bin/env bash
# Run on the workstation. Keep the robot's own transport and X5 login method.
set -euo pipefail

usage() {
    echo "Usage: $0 [robot-host-or-IP [robot-project-dir]]"
    echo "Defaults: 192.168.10.102, Workspace/demo_call_bhuman_kick/soccer-python"
    echo "Use an absolute path on the Orin or a path relative to the booster home directory."
    echo "Stop play, calibration and vision first. Sync Orin and X5, then select and check TCP."
}
host=${1:-192.168.10.102}
if [[ $host == -h || $host == --help ]]; then usage; exit 0; fi
project_dir=${2-Workspace/demo_call_bhuman_kick/soccer-python}
if [[ $# -gt 2 || -z $project_dir || ! $host =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then usage >&2; exit 2; fi
if (( $(date +%s) < 1704067200 )); then
    echo "Correct the workstation clock first." >&2
    exit 1
fi
helper="$(dirname "${BASH_SOURCE[0]}")/x5/sync_clock.py"
payload=$(base64 -w0 "$helper")

# Authenticate before sampling time. Reuse one connection for this invocation only.
tmp=$(mktemp -d)
conn=(-S "$tmp/control" -o ConnectTimeout=8 "booster@$host")
cleanup() {
    ssh -O exit "${conn[@]}" >/dev/null 2>&1 || true
    rm -rf -- "$tmp"
}
trap cleanup EXIT
ssh -fMN -o ControlPersist=30 "${conn[@]}"

remote=$(cat <<'REMOTE'
set -euo pipefail
target=$1
read -r uptime _ < /proc/uptime
now=$(date +%s)
echo "Orin: $(hostname)  $(date -u)"
project_dir=$3
case "$project_dir" in
    /*) ;;
    '~/'*) project_dir="$HOME/${project_dir:2}" ;;
    *) project_dir="$HOME/$project_dir" ;;
esac
cd -- "$project_dir"
helper=scripts/x5/sync_clock.py
[[ -x scripts/camera_transport.sh && -f $helper && ! -L $helper ]] || {
    echo "Missing camera scripts or unexpected symlink in $PWD" >&2
    exit 1
}
exec 9>"${XDG_RUNTIME_DIR:-/run/user/$UID}/soccer-python.lock"
if ! flock -n 9 || pgrep -x vision_node >/dev/null; then
    echo "Stop play, calibration and vision first." >&2
    exit 1
fi

# Only replace the known pre-fix helper. Never overwrite a robot-specific edit.
if [[ $(base64 -w0 "$helper") != "$2" ]]; then
    old=d72e7843d5e1d666ac73b2102f282d3197ba0cd82090bec75c88db101711aa5a
    if [[ $(sha256sum "$helper") != "$old  $helper" ]]; then
        echo "Unrecognized $helper on Orin; compare it with the workstation copy first." >&2
        exit 1
    fi
    state="${XDG_STATE_HOME:-$HOME/.local/state}/soccer-python/camera"
    mkdir -p "$state"
    backup=$(mktemp -d "$state/clock.XXXXXXXX")
    cp -p "$helper" "$backup/"
    staged=$(mktemp "$helper.XXXXXXXX")
    trap 'rm -f -- "$staged"' EXIT
    base64 -d <<<"$2" > "$staged"
    chmod --reference="$helper" "$staged"
    mv "$staged" "$helper"
    trap - EXIT
    echo "Updated X5 clock helper. Backup: $backup"
fi

if (( now < target - 2 || now > target + 2 )); then
    sudo -v
    # Include time spent waiting for the sudo password, even on a 1970 boot.
    read -r current _ < /proc/uptime
    sudo date -u -s "@$((target + ${current%.*} - ${uptime%.*}))"
    sudo hwclock --systohc || echo "Could not save RTC; repeat after power loss." >&2
fi
exec 9>&-
exec ./scripts/camera_transport.sh tcp
REMOTE
)
# SSH passes a command string to the login shell. Quote the directory as one literal argument.
ssh -t -o BatchMode=yes "${conn[@]}" "bash -c '${remote//\'/\'\\\'\'}' fix-camera $(date +%s) $payload '${project_dir//\'/\'\\\'\'}'"
