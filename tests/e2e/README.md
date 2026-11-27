# tests/e2e: full-stack end-to-end tests (CPU)

Every component runs as a separate process:

- release builds of `kvpool-node --features nixl`, which peer with each other
  over `ucx` rails;
- a primary and a standby `kvpool-router`.

The tests drive these processes only through the Python package `kvpool`, the
same interface the adapters use, and read the processes' state from their
Prometheus endpoints. Imports of vllm, dynamo, sglang and torch are blocked for
the whole session, which demonstrates that the core does not depend on any
inference backend.

## Layout

### `conftest.py`

- Locates the binaries, building them with cargo if they are missing.
- Provides daemon and router process fixtures. Temporary directories go
  under `KVPOOL_E2E_SCRATCH`; on failure, the logs are kept in
  `failed/<test name>/`.
- Scrapes metrics.
- Blocks the backend imports.

### `mock_engine.py`

The mock engine:

- **`MockGpuCache`**: a bytearray standing in for GPU KV, paged per layer.
- **`MockTransfer`**: memcpy between GPU blocks and the mapped host pool,
  following the fixed slot data layout, with epoch semantics.
- **`MockEngine`**:
  - a scheduler session: query / acquire / reserve / commit / touch /
    report / flush, waiting on `wakeup_fd`, GPU events and snapshot resyncs;
  - a worker session: pool mapping.
- **`MockFrontend`**: a `RouterClient` that computes keys locally.

Block contents are a pure function of the key, and every block read is
checked byte for byte.

### Other helpers

- `workload.py`: a multi-turn, long-conversation workload.
- `hicache_kvpool.py`: a class shaped like SGLang's `HiCacheStorage`, built
  on `kvpool` as described in
  [docs/integrations/sglang.md](../../docs/integrations/sglang.md) (tests
  only).

### Tests

| File | Covers |
| --- | --- |
| `test_workload.py` | Stickiness, hits per tier, cross-node gathers, backend independence |
| `test_faults.py` | The fault injection matrix |
| `test_sglang_hicache.py` | Consistency of the L3 mapping |
| `test_metrics_registry.py` | Exported names against [docs/metrics.md](../../docs/metrics.md) |
| `test_soak.py` | Concurrent soak test (`slow`) |

## Running

Run these on a machine with enough memory and a local disk for slot files.
Slot files need O_DIRECT, so the scratch directory must not be on tmpfs.

```sh
tests/e2e/run.sh build                 # release binaries + kvpool wheel + venv ($KVPOOL_E2E_SCRATCH/venv)
tests/e2e/run.sh test                  # everything except slow tests
tests/e2e/run.sh test -m slow          # soak test, KVPOOL_E2E_SOAK_S seconds (default 240)
KVPOOL_E2E_TRACE=1 tests/e2e/run.sh test -k gather   # full daemon/router traces in the logs
tests/e2e/run.sh clean
```

The environment variables are set in `env.sh`: `CARGO_TARGET_DIR`,
`NIXL_LIB_DIR`, `KVPOOL_E2E_SCRATCH`, `KVPOOL_NODE_BIN` and
`KVPOOL_ROUTER_BIN`. Set them before running, to suit your machine.
