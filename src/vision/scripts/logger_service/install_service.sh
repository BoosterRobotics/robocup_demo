#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' \
        "Usage: ${0##*/} [-h|--help]" \
        "With no arguments, install the archive scripts in /opt/booster/vision," \
        "then enable and restart booster-vision-data.service using sudo." \
        "Mount /mnt/vision_data and grant the booster account write access first."
}

if (( $# )); then
    if [[ $# == 1 && ( $1 == -h || $1 == --help ) ]]; then
        usage
        exit 0
    fi
    usage >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
unit=booster-vision-data.service
unit_source="$script_dir/../../systemd/$unit"
destination=/opt/booster/vision
archive=/mnt/vision_data

if ! mountpoint -q "$archive"; then
    echo "Mount the archive volume at $archive before installing the service." >&2
    exit 1
fi
if ! id booster >/dev/null 2>&1 || ! sudo -u booster test -w "$archive"; then
    echo "The booster user needs write access to $archive." >&2
    exit 1
fi

sudo install -d -m 0755 "$destination"
sudo install -m 0644 "$script_dir"/{log_sessions,move_data_to_storage,disk_cleanup}.py "$destination/"
sudo install -m 0644 "$unit_source" /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable "$unit"
sudo systemctl restart "$unit"
sudo systemctl --no-pager status "$unit"
