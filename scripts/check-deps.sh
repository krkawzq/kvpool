#!/usr/bin/env bash
# Dependency and version rules of the repository:
#   - the core (crates/*, python/kvpool, tests/e2e) depends on no inference
#     backend and on no adapter;
#   - adapters (adapters/*) may depend on backends, depend on the core
#     package at exactly the release version, and are not workspace crates;
#   - every crate, package and the C header carry the same release version.
#
#   scripts/check-deps.sh            # static checks (manifests and sources)
#   scripts/check-deps.sh --cargo    # also resolve the dependency graph with cargo
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

backends='vllm|dynamo|sglang|torch|tch|pytorch'
adapters='kvpool_vllm|kvpool_dynamo'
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
    grep -qE '^version\.workspace[[:space:]]*=[[:space:]]*true' "$manifest" || note "$manifest does not take the workspace version"
done
for d in crates/*/; do
    c="$(basename "$d")"
    [[ " ${core_crates[*]} " == *" $c "* ]] || note "crates/$c is not listed as a core crate here"
done
if grep -nE '"adapters/' Cargo.toml; then
    note "Cargo.toml makes an adapter a workspace member"
fi

# Python: python/kvpool and tests/e2e import no backend and no adapter
# (comments and docstrings are not imports; only import statements are
# checked).
for dir in python/kvpool tests/e2e; do
    [[ -d "$dir" ]] || continue
    if grep -rnE "^[[:space:]]*(import|from)[[:space:]]+(${backends}|${adapters})(\.|[[:space:]]|$)" --include='*.py' --include='*.pyi' "$dir"; then
        note "$dir imports a backend or adapter package"
    fi
done
if grep -nEi "^[[:space:]]*\"(${backends}|kvpool[-_](vllm|dynamo))([<>=~! ].*)?\"" python/pyproject.toml; then
    note "python/pyproject.toml depends on a backend or adapter package"
fi

# Versions: the workspace, the Python packages, their __version__ and the
# C header agree.
version="$(sed -nE '/^\[workspace\.package\]/,/^\[/ s/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' Cargo.toml)"
[[ -n "$version" ]] || note "no [workspace.package] version in Cargo.toml"
IFS=. read -r vmaj vmin vpat <<<"$version"
for spec in "KVPOOL_VERSION_MAJOR:$vmaj" "KVPOOL_VERSION_MINOR:$vmin" "KVPOOL_VERSION_PATCH:$vpat"; do
    grep -qE "^#define ${spec%%:*} ${spec#*:}\$" include/kvpool.h || note "include/kvpool.h: ${spec%%:*} is not ${spec#*:}"
done
if grep -nE 'version[[:space:]]*=[[:space:]]*"[0-9]' Cargo.toml | grep -vE "\"$version\"" | grep -E 'kvpool-'; then
    note "Cargo.toml pins a kvpool crate at another version than $version"
fi
pyprojects=(python/pyproject.toml adapters/*/pyproject.toml)
for p in "${pyprojects[@]}"; do
    v="$(sed -nE '/^\[project\]/,/^\[/ s/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "$p")"
    [[ "$v" == "$version" ]] || note "$p has version '$v', not $version"
done
for f in python/kvpool/__init__.py adapters/*/kvpool_*/__init__.py; do
    grep -qE "^__version__[[:space:]]*=[[:space:]]*\"$version\"" "$f" || note "$f: __version__ is not $version"
done

# Adapters: each is a Python package outside the workspace that depends on
# the core package at exactly this version (backends are allowed).
for d in adapters/*/; do
    a="$(basename "$d")"
    [[ -f "$d/pyproject.toml" ]] || { note "adapters/$a has no pyproject.toml"; continue; }
    [[ -f "$d/Cargo.toml" ]] && note "adapters/$a is a Rust crate; adapters are Python packages"
    grep -qE "\"kvpool==$version\"" "$d/pyproject.toml" || note "adapters/$a/pyproject.toml does not depend on kvpool==$version"
done

# Optional: the resolved graph of every core crate.
if [[ "${1:-}" == "--cargo" ]]; then
    for c in "${core_crates[@]}"; do
        if cargo tree -p "$c" -e normal,build --prefix none --offline 2>/dev/null | grep -Ei "^(${backends})([-_][a-z0-9_-]+)? v"; then
            note "$c resolves a backend crate"
        fi
    done
    members="$(cargo metadata --no-deps --format-version 1 --offline 2>/dev/null | python3 -c '
import json, sys
m = json.load(sys.stdin)
for p in m["packages"]:
    print(p["name"], p["version"], p["manifest_path"])
')" || note "cargo metadata failed"
    while read -r name ver path; do
        [[ -z "$name" ]] && continue
        [[ "$ver" == "$version" ]] || note "$name resolves version $ver, not $version"
        [[ "$path" == "$root/adapters/"* ]] && note "$name is an adapter inside the cargo workspace"
    done <<<"$members"
fi

if [[ $fail -ne 0 ]]; then
    exit 1
fi
echo "check-deps: ok"
