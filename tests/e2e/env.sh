# Environment of the end-to-end tests on the CPU pod; source it from bash.
#
# Builds go to $CARGO_TARGET_DIR, scratch (venv, wheels, daemon slot files
# and sockets) to $KVPOOL_E2E_SCRATCH. Both default to /nvme because slot
# files need O_DIRECT, which the pod's tmpfs /tmp lacks.
#   source tests/e2e/env.sh
#   tests/e2e/run.sh build        # release binaries + wheel + venv
#   tests/e2e/run.sh test [args]  # pytest tests/e2e

E2E_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export E2E_ROOT
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/nvme/wangzhongqi/kvpool-v2-target/e2e}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-12}"
export NIXL_LIB_DIR="${NIXL_LIB_DIR:-/mnt/shared-storage-user/dnacoding/wangzhongqi/Code/Project/dynamo-vllm-kvpool-deepseek-v4.1-flash-h200-tp4xN/.venv/lib/python3.12/site-packages/.nixl_cu13.mesonpy.libs}"
export NIXL_PLUGIN_DIR="${NIXL_PLUGIN_DIR:-$NIXL_LIB_DIR/plugins}"
export KVPOOL_E2E_SCRATCH="${KVPOOL_E2E_SCRATCH:-/nvme/wangzhongqi/kvpool-v2-scratch/e2e}"
export KVPOOL_NODE_BIN="${KVPOOL_NODE_BIN:-$CARGO_TARGET_DIR/release/kvpool-node}"
export KVPOOL_ROUTER_BIN="${KVPOOL_ROUTER_BIN:-$CARGO_TARGET_DIR/release/kvpool-router}"
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://mirror.sjtu.edu.cn/pypi/web/simple}"
export E2E_VENV="$KVPOOL_E2E_SCRATCH/venv"
mkdir -p "$KVPOOL_E2E_SCRATCH"
