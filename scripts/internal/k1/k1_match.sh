# The user's systemd scope is now registered; allow stop.sh during startup.
set -euo pipefail
exec 8>&-
trap 'exit 130' INT TERM
./scripts/internal/motion/change_custom.sh
exec ros2 launch scripts/internal/k1/k1_source.launch.py "$@"
