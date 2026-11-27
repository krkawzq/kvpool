#!/usr/bin/env bash
# Fails if a core crate or the core Python package depends on an inference
# backend. Adapters (adapters/*) are exempt by construction.
#
#   scripts/check-deps.sh            # static checks (manifests and sources)
#   scripts/check-deps.sh --cargo    # also resolve the dependency graph with cargo
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

backends='vllm|dynamo|sglang|torch|tch|pytorch'
core_crates=(kvpool-proto kvpool-core kvpool-node kvpool-router kvpool-sdk kvpool-cuda kvpool-py)
fail=0

note() { echo "check-deps: $*" >&2; fail=1; }

# Rust: no backend crate in any core manifest, no backend path in sources.
for c in "${core_crates[@]}"; do
    manifest="crates/$c/Cargo.toml"
    [[ -f "$manifest" ]] || { note "missing $manifest"; continue; }
    if grep -nEi "^[[:space:]]*\"?(${backends})[-_a-z0-9]*\"?[[:space:]]*=" "$manifest"; then
        note "$manifest declares a backend dependency"
    fi
    if grep -rnE "\b(extern crate|use)[[:space:]]+(${backends})(_[a-z0-9_]+)?\b" "crates/$c/src" 2>/dev/null; then
        note "crates/$c/src uses a backend crate"
    fi
done

# Python: python/kvpool and tests/e2e import no backend (comments and
# docstrings are not imports; only import statements are checked).
for dir in python/kvpool tests/e2e; do
    [[ -d "$dir" ]] || continue
    if grep -rnE "^[[:space:]]*(import|from)[[:space:]]+(${backends})(\.|[[:space:]]|$)" --include='*.py' --include='*.pyi' "$dir"; then
        note "$dir imports a backend package"
    fi
done
if grep -nEi "^[[:space:]]*\"(${backends})([<>=~! ].*)?\"" python/pyproject.toml; then
    note "python/pyproject.toml depends on a backend package"
fi

# Optional: the resolved graph of every core crate.
if [[ "${1:-}" == "--cargo" ]]; then
    for c in "${core_crates[@]}"; do
        if cargo tree -p "$c" -e normal,build --prefix none --offline 2>/dev/null | grep -Ei "^(${backends})([-_][a-z0-9_-]+)? v"; then
            note "$c resolves a backend crate"
        fi
    done
fi

if [[ $fail -ne 0 ]]; then
    exit 1
fi
echo "check-deps: ok"
