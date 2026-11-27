# Environment of the end-to-end tests; source it from bash.
#
# Builds go to $CARGO_TARGET_DIR, scratch (venv, wheels, daemon slot files
# and sockets) to $KVPOOL_E2E_SCRATCH. Both default to target/ in the
# repository. Slot files need O_DIRECT, so the scratch directory must not be
# on tmpfs. The nixl build of kvpool-node needs NIXL_LIB_DIR (the directory
# containing libnixl_capi). Machine-specific settings (paths, proxies) go in
# tests/e2e/env.local.sh, which is sourced first and not tracked.
#   source tests/e2e/env.sh
#   tests/e2e/run.sh build        # release binaries + wheel + venv
#   tests/e2e/run.sh test [args]  # pytest tests/e2e

E2E_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export E2E_ROOT
[ -f "$E2E_ROOT/tests/e2e/env.local.sh" ] && source "$E2E_ROOT/tests/e2e/env.local.sh"
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$E2E_ROOT/target}"
if [ -n "${NIXL_LIB_DIR:-}" ]; then
    export NIXL_LIB_DIR
    export NIXL_PLUGIN_DIR="${NIXL_PLUGIN_DIR:-$NIXL_LIB_DIR/plugins}"
fi
export KVPOOL_E2E_SCRATCH="${KVPOOL_E2E_SCRATCH:-$E2E_ROOT/target/e2e-scratch}"
export KVPOOL_NODE_BIN="${KVPOOL_NODE_BIN:-$CARGO_TARGET_DIR/release/kvpool-node}"
export KVPOOL_ROUTER_BIN="${KVPOOL_ROUTER_BIN:-$CARGO_TARGET_DIR/release/kvpool-router}"
export E2E_VENV="$KVPOOL_E2E_SCRATCH/venv"
mkdir -p "$KVPOOL_E2E_SCRATCH"
