# Sourced by K1 install, check and motion builds. No writes until install.sh.
k1_deps_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
k1_native_prefix="$k1_deps_root/build/k1-deps"
export ONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT:-$k1_native_prefix/onnxruntime-linux-aarch64-1.22.0}"

# Accept either the SDK checkout layout or the layout created by its install.sh.
# Never combine headers from one SDK with a static library from a different one.
k1_resolve_sdk() {
    local bundled="$k1_native_prefix/booster_robotics_sdk" prefix libdir
    local -a prefixes
    if [[ -n ${BOOSTER_SDK_ROOT:-} ]]; then
        prefixes=("$BOOSTER_SDK_ROOT")
    else
        IFS=: read -r -a prefixes <<< "${CMAKE_PREFIX_PATH:-}"
        prefixes=("$bundled" "${prefixes[@]}" /usr/local /usr)
    fi
    for prefix in "${prefixes[@]}"; do
        [[ -n "$prefix" && -s "$prefix/include/booster/robot/b1/b1_loco_client.hpp" ]] || continue
        for libdir in lib/aarch64 lib/aarch64-linux-gnu lib lib64; do
            if [[ -s "$prefix/$libdir/libbooster_robotics_sdk.a" ]]; then
                export BOOSTER_SDK_ROOT="$prefix"
                k1_sdk_library="$prefix/$libdir/libbooster_robotics_sdk.a"
                return
            fi
        done
    done
    # On a fresh checkout this selects the location install.sh will populate.
    export BOOSTER_SDK_ROOT="${BOOSTER_SDK_ROOT:-$bundled}"
    k1_sdk_library="$BOOSTER_SDK_ROOT/lib/aarch64/libbooster_robotics_sdk.a"
}
k1_resolve_sdk

k1_install_bundle() (
    set -euo pipefail
    local variable=$1 directory=$2 archive="$k1_deps_root/deps/cache/$3" digest=$4
    local target="$k1_native_prefix/$directory" staging
    # Explicit paths are managed by the caller. check_env.sh validates them.
    if [[ ${!variable} != "$target" ]]; then
        echo "Using external $variable: ${!variable}"
        return
    fi
    if [[ ! -s "$archive" ]]; then
        echo "Missing $archive. Copy deps/cache/ with the soccer-python checkout." >&2
        exit 1
    fi
    if ! printf '%s  %s\n' "$digest" "$archive" | sha256sum --check --status; then
        echo "Invalid SHA-256 for $archive. Restore the bundled archive and retry." >&2
        exit 1
    fi
    if [[ -d "$target" && ! -L "$target" && -f "$target/.bundle-$digest" ]] &&
       (cd "$target" && sha256sum --check --status ".bundle-$digest" 2>/dev/null); then
        return
    fi
    staging=$(mktemp -d "$k1_native_prefix/.install.XXXXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    tar -xzf "$archive" -C "$staging" --no-same-owner
    (cd "$staging/$directory" && find include lib \( -type f -o -type l \) -print0 |
        xargs -0 sha256sum > ".bundle-$digest")
    if [[ -e "$target" || -L "$target" ]]; then
        mv -T -- "$target" "$staging/previous"
    fi
    if ! mv -T -- "$staging/$directory" "$target"; then
        if [[ -e "$staging/previous" || -L "$staging/previous" ]]; then
            mv -T -- "$staging/previous" "$target"
        fi
        exit 1
    fi
    echo "Installed $target"
)

k1_ensure_native_deps() (
    set -euo pipefail
    mkdir -p "$k1_native_prefix"
    exec 8>"$k1_deps_root/build/k1-build.lock"
    flock -n 8 || { echo 'Another K1 install, build or calibration is in progress.' >&2; exit 1; }
    k1_install_bundle BOOSTER_SDK_ROOT booster_robotics_sdk \
        booster-robotics-sdk-87a9a26-linux-aarch64.tar.gz \
        1f45f609e3e854aeeccf54ee4188f0fa572946c6b4d4cccd28afdb87303e83a0
    k1_install_bundle ONNXRUNTIME_ROOT onnxruntime-linux-aarch64-1.22.0 \
        onnxruntime-1.22.0-linux-aarch64.tar.gz \
        348ca7ec347ce63536759b58c6484d467ca843f0c6df7b33145278262525a710
)
