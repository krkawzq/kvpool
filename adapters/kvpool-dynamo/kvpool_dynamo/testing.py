"""A scripted kvpool-router frontend port for tests (needs ``msgpack``).

It speaks the v2 wire protocol (``[u32 len][u32 flags][u64 req_id]`` +
MessagePack maps, ``kvpool-proto`` ``front``) on a Unix socket, so a real
``kvpool.RouterClient`` talks to it. ``decide(route)`` receives each decoded
``route`` request and returns what to send back: ``None`` (stay silent), one
reply, or a list of replies and float delays in seconds. Build replies with
``routed``, ``held`` and ``error``. ``answer_lookup(lookup)`` does the same for
``lookup`` requests (``looked_up`` builds the answer; by default every lookup
gets an empty one). Every decoded request is recorded in ``requests``.
"""

from __future__ import annotations

import socket
import struct
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import msgpack

_HEADER = struct.Struct("<IIQ")
REPLY = 1
MORE = 2

Decide = Callable[[dict[str, Any]], Any]


def routed(
    route: Mapping[str, Any],
    replica: str,
    attrs: Mapping[str, str] | None = None,
    *,
    node: str = "n0",
    cached: Mapping[str, int] | None = None,
    held_ms: int = 0,
    est_ttft_ms: float = 1.0,
    keys: bytes | None = None,
    generation: int = 1,
) -> dict[str, Any]:
    tiers = {"gpu": 0, "host": 0, "disk": 0, "remote": 0, **(cached or {})}
    return {
        "kind": "routed",
        "id": route["id"],
        "replica": {
            "name": replica,
            "node": node,
            "generation": generation,
            "attrs": dict(attrs or {}),
        },
        "cached": tiers,
        "prompt_tokens": route.get("prompt_tokens", 0),
        "held_ms": held_ms,
        "est_ttft_ms": est_ttft_ms,
        "keys": keys,
        "gathering": False,
    }


def looked_up(
    lookup: Mapping[str, Any],
    replicas: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """A ``lookup`` answer: ``replicas`` maps names to their fields
    (``hit_tokens``, ``queued_tokens``, ...; the rest default to 0)."""
    reps = []
    for name, fields in (replicas or {}).items():
        rep = {
            "name": name,
            "attached": True,
            "hit_tokens": 0,
            "gpu_tokens": 0,
            "queued_tokens": 0,
            "inflight": 0,
            "waiting": 0,
            "prefilling": 0,
            "decoding": 0,
            "decoding_kv_tokens": 0,
            "kv_usage": 0.0,
        }
        rep.update(fields)
        reps.append(rep)
    return {
        "kind": "lookup",
        "prompt_tokens": lookup.get("prompt_tokens", 0),
        "hit_tokens": max((r["hit_tokens"] for r in reps if r["attached"]), default=0),
        "replicas": reps,
    }


def held(route: Mapping[str, Any], until_ms: int) -> dict[str, Any]:
    return {"kind": "held", "id": route["id"], "until_ms": until_ms}


def error(message: str = "refused by the fake router") -> dict[str, Any]:
    return {"kind": "error", "code": "bad_request", "message": message}


def _hello_reply() -> dict[str, Any]:
    return {
        "kind": "hello",
        "proto_major": 2,
        "proto_minor": 0,
        "server": "router",
        "server_name": "fake-router",
        "node": "",
        "session": 1,
        "pool": None,
        "limits": {
            "max_frame": 64 << 20,
            "max_batch_ops": 4096,
            "max_keys_per_op": 1 << 16,
            "max_ttl_ms": 600_000,
            "max_inflight": 256,
        },
        "active": True,
    }


class FakeRouter:
    """One fake router listening on ``path`` until ``close``."""

    def __init__(
        self,
        path: str | Path,
        decide: Decide | None = None,
        answer_lookup: Decide | None = None,
    ) -> None:
        self.path = str(path)
        self.decide: Decide = decide or (lambda route: None)
        self.answer_lookup: Decide = answer_lookup or (lambda lookup: looked_up(lookup))
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._conns: list[socket.socket] = []
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(self.path)
        self._listener.listen(16)
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def __enter__(self) -> FakeRouter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def ops(self, op: str) -> list[dict[str, Any]]:
        with self._lock:
            return [r for r in self.requests if r.get("op") == op]

    def wait_for(self, cond: Callable[[FakeRouter], bool], timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond(self):
                return True
            time.sleep(0.002)
        return cond(self)

    def close(self) -> None:
        self._closed.set()
        try:
            self._listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._listener.close()
        with self._lock:
            conns, self._conns = self._conns, []
        for c in conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            c.close()
        self._thread.join(timeout=5)
        Path(self.path).unlink(missing_ok=True)

    # -- server --------------------------------------------------------------

    def _accept(self) -> None:
        while not self._closed.is_set():
            try:
                conn, _ = self._listener.accept()
            except OSError:
                return
            with self._lock:
                self._conns.append(conn)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        write_lock = threading.Lock()

        def send(flags: int, req_id: int, body: Mapping[str, Any]) -> None:
            data = msgpack.packb(body, use_bin_type=True)
            with write_lock:
                try:
                    conn.sendall(_HEADER.pack(len(data), flags, req_id) + data)
                except OSError:
                    pass

        try:
            while True:
                header = _read(conn, _HEADER.size)
                if header is None:
                    return
                size, _, req_id = _HEADER.unpack(header)
                body = _read(conn, size)
                if body is None:
                    return
                request = msgpack.unpackb(body, raw=False)
                with self._lock:
                    self.requests.append(request)
                op = request.get("op")
                if op == "hello":
                    send(REPLY, req_id, _hello_reply())
                elif op == "route":
                    threading.Thread(
                        target=self._answer, args=(send, req_id, request), daemon=True
                    ).start()
                elif op == "lookup":
                    threading.Thread(
                        target=self._answer,
                        args=(send, req_id, request, self.answer_lookup),
                        daemon=True,
                    ).start()
                elif op in ("started", "finished"):
                    send(REPLY, req_id, {"kind": "ok"})
                elif op == "ping":
                    send(REPLY, req_id, {"kind": "pong"})
                elif op == "stats":
                    send(REPLY, req_id, {"kind": "stats", "counters": {}, "info": {}})
        except OSError:
            return

    def _answer(
        self,
        send: Callable[[int, int, Mapping[str, Any]], None],
        req_id: int,
        route: dict[str, Any],
        decide: Decide | None = None,
    ) -> None:
        replies = (decide or self.decide)(route)
        if replies is None:
            return
        if isinstance(replies, Mapping):
            replies = [replies]
        frames = [r for r in replies if isinstance(r, Mapping)]
        sent = 0
        for item in replies:
            if isinstance(item, (int, float)):
                time.sleep(item)
                continue
            sent += 1
            final = sent == len(frames) and item.get("kind") != "held"
            send(REPLY if final else REPLY | MORE, req_id, item)


def _read(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = conn.recv(n - len(buf))
        except OSError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


__all__ = ["FakeRouter", "error", "held", "looked_up", "routed"]
