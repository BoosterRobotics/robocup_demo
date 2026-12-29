#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
    -h|--help)
        echo 'Usage: scripts/install.sh [--offline]  (Jetson K1, ordinary user)'
        echo 'Uses bundled native dependencies and verified deps/wheels/aarch64/ wheels first.'
        echo '--offline installs from local files only; run git lfs pull and make assets on the workstation first.'
        exit ;;
    --offline|'') ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
esac
source "$(dirname "${BASH_SOURCE[0]}")/internal/k1/k1_env.sh"
if (( EUID == 0 )); then echo 'Run as the K1 user; only apt requires sudo.' >&2; exit 1; fi

# Always install the bundled C++ packages, including in offline mode.
k1_ensure_native_deps

mapfile -t missing < <(missing_k1_packages)
if (( ${#missing[@]} )); then
    echo "Missing apt packages: ${missing[*]}"
    [[ ${1:-} != --offline ]] || exit 1
    sudo apt-get install --no-remove -y "${missing[@]}" || {
        sudo apt-get update
        sudo apt-get install --no-remove -y "${missing[@]}"
    }
fi
k1_source_ros
python3 -m scripts.internal.k1.k1_python_deps --install "$@"
exec bash scripts/internal/k1/check_env.sh
