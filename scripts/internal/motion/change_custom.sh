#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Usage: scripts/internal/motion/change_custom.sh [--check] [--timeout SECONDS]'
    echo 'From standing factory Prepare (1), Walk (2) or Soccer/InsideFoot (4), request Custom and wait for readiness.'
    echo '--check only reads status and never requests takeover.'
    exit 0
fi
set +u
source scripts/internal/k1/setup_booster_env.sh
if [[ ! -f install/setup.bash ]]; then
    echo 'Missing install/setup.bash. Build the K1 workspace first: ./scripts/build_real.sh' >&2
    exit 1
fi
set +u
source install/setup.bash
set -u
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
if [[ -z "${FASTRTPS_DEFAULT_PROFILES_FILE:-}" && -f /opt/booster/BoosterRos2/fastdds_profile_udp_only.xml ]]; then
    export FASTRTPS_DEFAULT_PROFILES_FILE=/opt/booster/BoosterRos2/fastdds_profile_udp_only.xml
fi
python3 scripts/internal/motion/motion_service.py check
exec python3 scripts/internal/motion/change_custom.py "$@"
