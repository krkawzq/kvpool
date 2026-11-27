#!/usr/bin/env bash
# Builds and runs the end-to-end tests.
#   tests/e2e/run.sh build          release kvpool-node (nixl) and kvpool-router,
#                                   the kvpool wheel and a venv with it and pytest
#   tests/e2e/run.sh test [ARGS]    pytest tests/e2e ARGS (without -m: not slow)
#   tests/e2e/run.sh clean          removes the scratch directory
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$E2E_ROOT"

case "${1:-test}" in
build)
    cargo build --release -p kvpool-node --features nixl --bin kvpool-node
    cargo build --release -p kvpool-router --bin kvpool-router
    [ -x "$E2E_VENV/bin/python" ] || uv venv -p 3.12 "$E2E_VENV"
    rm -rf "$KVPOOL_E2E_SCRATCH/wheels"
    (cd python && maturin build --release -i "$E2E_VENV/bin/python" -o "$KVPOOL_E2E_SCRATCH/wheels")
    uv pip install -p "$E2E_VENV/bin/python" --reinstall-package kvpool \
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
