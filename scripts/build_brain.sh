#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source ./scripts/internal/build_env.sh
run_robocup_build --packages-up-to brain bhuman_motion "$@"
