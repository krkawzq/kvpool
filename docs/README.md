# kvpool documentation

kvpool is a cluster-wide KV cache pool and cache-aware request router for LLM
inference. Each node runs a pool daemon (`kvpool-node`). The cluster runs one
router (`kvpool-router`) and, optionally, a standby. Engines and frontends
connect through the SDK, which is available as a Rust crate, a C ABI and the
Python package `kvpool`. The core does not depend on any inference backend;
engine-specific code lives in the thin adapters under `adapters/`.

## Guides

| Document | Contents |
| --- | --- |
| [architecture.md](architecture.md) | Components, dependency direction, processes and data flow |
| [kvpool-node.md](kvpool-node.md) | The node daemon: slot classes, host pool, disk tier, index and eviction, sessions, cross-node transfer, directory sync, operation |
| [router.md](router.md) | The router: replica identity, cluster view, TTFT scoring, holds, gathers, GPU view, high availability |
| [deployment.md](deployment.md) | Building, testing and the command-line reference of every binary |

## Integrations

| Document | Contents |
| --- | --- |
| [integrations/vllm.md](integrations/vllm.md) | The vLLM adapter `kvpool_vllm` and the engine extension points it needs |
| [integrations/dynamo.md](integrations/dynamo.md) | The Dynamo frontend placement plugin `kvpool_dynamo` |
| [integrations/sglang.md](integrations/sglang.md) | How SGLang's HiCache L3 storage interface maps onto kvpool (no adapter is shipped) |

## Reference

| Document | Contents |
| --- | --- |
| [design.md](design.md) | Goals, principles, architecture and the reasoning behind the main design choices |
| [contract.md](contract.md) | Interface contract: wire protocol, key rule, index, SDK, transfer engine, daemon internals (authoritative) |
| [metrics.md](metrics.md) | Metrics registry and sampled traces (authoritative) |

## Conventions

- `contract.md`, together with the source files it lists, defines interface
  semantics. `metrics.md` defines metric names, and tests check it against what
  the components export. Every other document is an overview. When an overview
  disagrees with the contract or the registry, the contract or the registry
  wins, and the overview should be fixed.
- These documents describe the components themselves. How to provision
  machines, supervise processes or roll out releases depends on your
  environment and is not covered here.
- A change to the design, the protocol or a parameter must update the
  documents that describe it in the same change.
