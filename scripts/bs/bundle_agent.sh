#!/usr/bin/env bash
# Internal helper for the two Studio builds. Mount only the staged Agent.
set -euo pipefail

usage() {
    echo "Usage: bash scripts/bs/bundle_agent.sh STAGE {k1demo|opponent}"
    echo "To build a team from source, run ./studio/build.sh --help."
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if [[ $# != 2 || ! $2 =~ ^(k1demo|opponent)$ || ! -f $1/agent.toml || ! -f $1/build.toml ]]; then
    usage >&2
    exit 2
fi

stage=$(cd "$1" && pwd)
target="/workspace/src/$2"
image=${AGENT_DEV_IMAGE:-booster-robotics-registry.cn-beijing.cr.aliyuncs.com/agent-dev/agent-dev:0.11.18-alpha-humble}

# Public simulator development identity bundled with agent-dev. Keep personal
# signing credentials out of the container, even when the host exports them.
export AGENT_SIGN_KEYSTORE=/.agent_dev/keystore.p12
export AGENT_SIGN_KEYSTORE_PASSWD=123456
exec docker run --rm --network none --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$stage,dst=$target" --workdir "$target" \
    --env AGENT_SIGN_KEYSTORE --env AGENT_SIGN_KEYSTORE_PASSWD \
    "$image" /sdk/agent_bundler/build_pyagent "$target"
