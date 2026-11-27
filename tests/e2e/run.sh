#!/usr/bin/env bash
# Builds and runs the end-to-end tests on the CPU pod (never on the dev box).
#   tests/e2e/run.sh build          release kvpool-node (nixl) and kvpool-router,
#                                   the kvpool wheel and a venv with it and pytest
#   tests/e2e/run.sh test [ARGS]    pytest tests/e2e ARGS (without -m: not slow)
#   tests/e2e/run.sh clean          removes the scratch directory
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$E2E_ROOT"

with_proxy() {
    local ep=/mnt/shared-storage-user/dnacoding/wangzhongqi/clash/pod-endpoint
    if [ -r "$ep" ]; then
        http_proxy="$(cat "$ep")" https_proxy="$(cat "$ep")" HTTP_PROXY="$(cat "$ep")" HTTPS_PROXY="$(cat "$ep")" \
            no_proxy=127.0.0.1,localhost,10.0.0.0/8,100.64.0.0/10,.pjlab.org.cn,.pjlab.local,.svc \
            NO_PROXY=127.0.0.1,localhost,10.0.0.0/8,100.64.0.0/10,.pjlab.org.cn,.pjlab.local,.svc "$@"
    else
        "$@"
    fi
}

case "${1:-test}" in
build)
    cargo build --release -p kvpool-node --features nixl --bin kvpool-node
    cargo build --release -p kvpool-router --bin kvpool-router
    [ -x "$E2E_VENV/bin/python" ] || with_proxy uv venv -p 3.12 "$E2E_VENV"
    rm -rf "$KVPOOL_E2E_SCRATCH/wheels"
    (cd python && maturin build --release -i "$E2E_VENV/bin/python" -o "$KVPOOL_E2E_SCRATCH/wheels")
    with_proxy uv pip install -p "$E2E_VENV/bin/python" --reinstall-package kvpool \
        "$KVPOOL_E2E_SCRATCH"/wheels/kvpool-*.whl pytest ||
        uv pip install --offline -p "$E2E_VENV/bin/python" --reinstall-package kvpool \
            "$KVPOOL_E2E_SCRATCH"/wheels/kvpool-*.whl pytest
    ;;
test)
    shift || true
    case " $* " in *" -m "*) ;; *) set -- -m "not slow" "$@" ;; esac
    # Imported from the venv's wheel, not from python/ (the native module is not there).
    exec "$E2E_VENV/bin/python" -m pytest -p no:cacheprovider tests/e2e "$@"
    ;;
clean)
    rm -rf "$KVPOOL_E2E_SCRATCH"
    ;;
*)
    echo "usage: $0 build|test [pytest args]|clean" >&2
    exit 2
    ;;
esac
