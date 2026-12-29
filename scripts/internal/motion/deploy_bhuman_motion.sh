#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
if [[ ${1:-deploy} == deploy && -f install/setup.bash ]]; then
    # The one-time service migration checks live feedback from the old runner.
    source scripts/internal/k1/k1_env.sh
    k1_source_ros built
fi
exec python3 scripts/internal/motion/motion_service.py "$@"
