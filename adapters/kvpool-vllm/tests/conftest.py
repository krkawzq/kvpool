"""Fixtures: a DeepSeek-V4.1-like offloading config, fake vLLM requests and
the SDK's fake daemon (``kvpool_sdk::testing``, run through the
``fake_server`` example binary named by ``KVPOOL_FAKE_SERVER``)."""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import kvpool
from vllm.v1.kv_offload.base import OffloadKey, ReqContext, make_offload_key

GROUP = 8
BLOCK_TOKENS = 64
SLOT_BYTES = 116_928
REPLAY = 128


def offloading_config(
    *,
    tp: int = 4,
    replicated: bool = True,
    extra: dict[str, Any] | None = None,
    groups: list[SimpleNamespace] | None = None,
    replay: int = REPLAY,
    worker_bytes: int = SLOT_BYTES,
) -> SimpleNamespace:
    """The fields of ``OffloadingConfig`` the adapter reads."""
    return SimpleNamespace(
        groups=tuple(
            groups
            or [SimpleNamespace(group_id=GROUP, tokens_per_block=BLOCK_TOKENS, layer_names=("l",), sliding_window_size_in_chunks=None)]
        ),
        worker_kv_bytes_per_block=worker_bytes,
        enable_kv_cache_events=False,
        extra_config={"kvpool_socket": "/nonexistent", "kvpool_fingerprint": "d5f41a64", **(extra or {})},
        engine_id="engine-0",
        cache=SimpleNamespace(tokens_per_hash=BLOCK_TOKENS, blocks_per_chunk=1, prefix_replay_tokens=replay, num_gpu_blocks=1000),
        parallel=SimpleNamespace(
            rank=0,
            world_size=tp,
            tp_size=tp,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
        replicated_layout=replicated,
        canonical_layout=False,
        kv_cache_layout=None,
    )


class FakeRequest(SimpleNamespace):
    def __init__(self, tokens: list[int], **kw: Any) -> None:
        super().__init__(all_token_ids=list(tokens), cache_salt=None, lora_request=None, mm_features=None, prompt_embeds=None, **kw)

    @property
    def num_tokens(self) -> int:
        return len(self.all_token_ids)


class Ctx(ReqContext):
    """A scheduler request context over a fake request."""

    def __init__(self, req_id: str, request: Any) -> None:
        super().__init__(req_id=req_id)
        self._request = request

    @property
    def request(self) -> Any:
        return self._request

    def chunk_key(self, index: int, group: int = GROUP) -> OffloadKey:
        key = make_offload_key(f"{self.req_id}:{index}".encode(), group)
        self.set_offload_key_position(key, (index + 1) * BLOCK_TOKENS)
        return key

    def chunk_keys(self, start: int, end: int, group: int = GROUP) -> list[OffloadKey]:
        return [self.chunk_key(i, group) for i in range(start, end)]


def tokens(blocks: int, seed: int = 0) -> list[int]:
    return [(t * 7919 + seed * 104729) % 100_000 for t in range(blocks * BLOCK_TOKENS)]


def fake_server_binary() -> str:
    path = os.environ.get("KVPOOL_FAKE_SERVER", "")
    if not path or not os.access(path, os.X_OK):
        pytest.skip("KVPOOL_FAKE_SERVER does not name the fake_server binary")
    return path


class FakeDaemon:
    def __init__(self, sock: Path, schema: kvpool.Schema, nslots: int = 256) -> None:
        schema_file = sock.with_suffix(".json")
        schema_file.write_text(schema.to_json())
        self.proc = subprocess.Popen(
            [fake_server_binary(), "daemon", str(sock), str(schema_file), str(nslots)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline().strip()
        assert line.startswith("ready "), line
        self.endpoint = line.split(" ", 1)[1]

    def cmd(self, line: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        answer = self.proc.stdout.readline().strip()
        assert not answer.startswith("error"), answer
        return answer

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = json.loads(self.cmd("stats"))
        return out

    def close(self) -> None:
        if self.proc.poll() is None:
            assert self.proc.stdin is not None
            self.proc.stdin.close()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def wait_for(cond: Callable[[], bool], timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.002)
    return cond()


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    base = Path("/tmp") / f"kvvl-{os.getpid()}-{time.monotonic_ns()}"
    base.mkdir()
    yield base
    for p in base.iterdir():
        p.unlink()
    base.rmdir()
