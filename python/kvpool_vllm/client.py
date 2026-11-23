"""Synchronous client for the kvpool-node control socket.

Frames are a little-endian u32 length followed by a MessagePack map (see
`crates/kvpool-node/src/proto.rs`). Keys travel as one byte string of
concatenated 16-byte little-endian block keys. One connection is one daemon
session: its pins and unfinished stores are dropped when it disconnects.
"""

from __future__ import annotations

import array
import os
import socket
import struct
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import msgpack

KEY_BYTES = 16
_LEN = struct.Struct("<I")
# Pipelined requests per round trip; small enough that neither side's socket
# buffer fills while the other is still writing.
_PIPELINE_DEPTH = 256
# Most host pool segments the daemon sends (`hostpool::MAX_SEGMENTS`).
_MAX_POOL_FDS = 64


class KvPoolError(RuntimeError):
    """The daemon rejected a request or the connection broke."""


class KvPoolDisconnected(KvPoolError):
    """The connection to the daemon is gone (the daemon exited or restarted)."""


@dataclass(frozen=True)
class PoolInfo:
    """What the daemon reports in its hello reply."""

    session: int
    slot_bytes: int
    nslots: int
    # Slots per memfd segment; the pool is the segments mapped back to back.
    segment_slots: int
    data_len: int
    header_bytes: int
    fingerprint: int


def _frame(msg: dict) -> bytes:
    body = msgpack.packb(msg, use_bin_type=True)
    return _LEN.pack(len(body)) + body


class KvPoolClient:
    """One daemon session. Calls are serialized by an internal lock, so a
    client may be shared between threads."""

    def __init__(
        self,
        socket_path: str,
        name: str = "kvpool_vllm",
        timeout: float | None = 60.0,
        populate: bool = False,
    ):
        """With `populate`, the daemon allocates the whole host pool before it
        answers (the caller is about to pin it), so the hello has no timeout."""
        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.settimeout(None if populate else timeout)
        self._pool_fds: list[int] | None = None
        try:
            self._sock.connect(socket_path)
            self.info, self._pool_fds = self._hello(name, populate)
            self._sock.settimeout(timeout)
        except BaseException:
            self.close()
            raise

    # --- connection ---------------------------------------------------------

    def _hello(self, name: str, populate: bool) -> tuple[PoolInfo, list[int]]:
        self._sock.sendall(_frame({"op": "hello", "client": name, "populate": populate}))
        # The segment memfds ride on the first byte of the reply.
        fds = array.array("i")
        head, ancdata, flags, _ = self._sock.recvmsg(_LEN.size, socket.CMSG_SPACE(_MAX_POOL_FDS * fds.itemsize))
        for level, kind, data in ancdata:
            if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                fds.frombytes(data[: len(data) - len(data) % fds.itemsize])
        try:
            if not head:
                raise KvPoolError("daemon closed the connection during hello")
            if flags & socket.MSG_CTRUNC:
                raise KvPoolError("hello reply carried more host pool fds than expected")
            if len(head) < _LEN.size:
                head += self._recv_exact(_LEN.size - len(head))
            reply = self._decode(self._recv_exact(_LEN.unpack(head)[0]))
            if reply.get("kind") != "hello":
                raise KvPoolError(f"unexpected hello reply: {reply!r}")
            info = PoolInfo(
                session=reply["session"],
                slot_bytes=reply["slot_bytes"],
                nslots=reply["nslots"],
                segment_slots=reply["segment_slots"],
                data_len=reply["data_len"],
                header_bytes=reply["header_bytes"],
                fingerprint=reply["fingerprint"],
            )
            if info.segment_slots <= 0 or len(fds) != -(-info.nslots // info.segment_slots):
                raise KvPoolError(f"hello reply carried {len(fds)} host pool fds for {info}")
        except BaseException:
            for fd in fds:
                os.close(fd)
            raise
        return info, list(fds)

    def take_pool_fds(self) -> list[int]:
        """Hands the host pool's segment memfds (in mapping order) to the
        caller, who must close them."""
        if self._pool_fds is None:
            raise KvPoolError("host pool fds were already taken")
        fds, self._pool_fds = self._pool_fds, None
        return fds

    def close(self) -> None:
        if self._pool_fds is not None:
            for fd in self._pool_fds:
                os.close(fd)
            self._pool_fds = None
        self._sock.close()

    def __enter__(self) -> KvPoolClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- framing ------------------------------------------------------------

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            r = self._sock.recv_into(view[got:])
            if r == 0:
                raise KvPoolDisconnected("daemon closed the connection")
            got += r
        return bytes(buf)

    def _read_reply(self) -> dict:
        (n,) = _LEN.unpack(self._recv_exact(_LEN.size))
        return self._decode(self._recv_exact(n))

    @staticmethod
    def _decode(body: bytes) -> dict:
        reply = msgpack.unpackb(body, raw=False)
        if reply.get("kind") == "error":
            raise KvPoolError(reply.get("message", "unknown daemon error"))
        return reply

    def _call(self, msg: dict, kind: str) -> dict:
        with self._lock:
            try:
                self._sock.sendall(_frame(msg))
                reply = self._read_reply()
            except OSError as e:
                raise KvPoolDisconnected(f"daemon connection lost: {e}") from e
        if reply.get("kind") != kind:
            raise KvPoolError(f"expected a {kind!r} reply to {msg['op']!r}, got {reply!r}")
        return reply

    # --- operations ---------------------------------------------------------

    def lookup(self, keys: bytes) -> tuple[int, int]:
        """Leading blocks present anywhere on the node, and leading blocks
        already in the host pool."""
        r = self._call({"op": "lookup", "keys": keys}, "lookup")
        return r["hits"], r["host_hits"]

    def lookup_each(self, keys: bytes) -> list[tuple[bool, bool]]:
        """(present, in host pool) of every key, by pipelining one-key lookups."""
        singles = [keys[i : i + KEY_BYTES] for i in range(0, len(keys), KEY_BYTES)]
        out: list[tuple[bool, bool]] = []
        with self._lock:
            try:
                for start in range(0, len(singles), _PIPELINE_DEPTH):
                    batch = singles[start : start + _PIPELINE_DEPTH]
                    self._sock.sendall(b"".join(_frame({"op": "lookup", "keys": k}) for k in batch))
                    for _ in batch:
                        r = self._read_reply()
                        out.append((r["hits"] > 0, r["host_hits"] > 0))
            except OSError as e:
                raise KvPoolDisconnected(f"daemon connection lost: {e}") from e
        return out

    def acquire(self, keys: bytes, wait_ms: int = 0) -> tuple[list[int], int]:
        """Pins the blocks for this session and starts promoting disk-only
        ones. Returns each block's host slot (-1 while filling, -2 when gone,
        -3 when admission is busy and acquire must be retried) and the
        count of leading ready blocks."""
        r = self._call({"op": "acquire", "keys": keys, "wait_ms": wait_ms}, "slots")
        return r["slots"], r["ready_prefix"]

    def poll(self, keys: bytes) -> tuple[list[int], int]:
        """Host slots of blocks that are ready now, without pinning."""
        r = self._call({"op": "poll", "keys": keys}, "slots")
        return r["slots"], r["ready_prefix"]

    def release(self, keys: bytes) -> None:
        self._call({"op": "release", "keys": keys}, "ok")

    def store(self, keys: bytes, parents: bytes) -> tuple[list[int], int]:
        """Reserves host slots for new blocks; -1 for blocks already on the
        node or when no slot can be freed."""
        r = self._call({"op": "store", "keys": keys, "parents": parents}, "slots")
        return r["slots"], r["ready_prefix"]

    def commit(self, keys: bytes, ok: bool = True) -> None:
        """Publishes (or abandons) blocks reserved by `store`."""
        self._call({"op": "commit", "keys": keys, "ok": ok}, "ok")

    def touch(self, keys: bytes) -> None:
        self._call({"op": "touch", "keys": keys}, "ok")

    def stats(self) -> dict:
        r = self._call({"op": "stats"}, "stats")
        r.pop("kind")
        return r

    def take_events(self) -> list[dict]:
        return self._call({"op": "take_events"}, "events")["events"]

    # --- replicas and routing -------------------------------------------------

    def register_replica(
        self, engine_id: str, instance_id: int, dp_rank: int, endpoint: str, gpu_kv_tokens: int
    ) -> None:
        """Registers a replica this node serves, for as long as this session
        stays open; routers subscribed to the daemon see it."""
        self._call(
            {
                "op": "register_replica",
                "engine_id": engine_id,
                "instance_id": instance_id,
                "dp_rank": dp_rank,
                "endpoint": endpoint,
                "gpu_kv_tokens": gpu_kv_tokens,
            },
            "ok",
        )

    def report_load(
        self,
        engine_id: str,
        seq: int,
        waiting: list[tuple[str, int, int]],
        prefilling: list[tuple[str, int, int]],
        decoding: int,
        decoding_kv_tokens: int,
        kv_usage: float,
        step_tokens: int,
        step_ms: float,
    ) -> None:
        """Reports one scheduler step's load. Request entries are
        (req_id, prompt_tokens, computed_tokens)."""
        self._call(
            {
                "op": "report_load",
                "engine_id": engine_id,
                "seq": seq,
                "waiting": waiting,
                "prefilling": prefilling,
                "decoding": decoding,
                "decoding_kv_tokens": decoding_kv_tokens,
                "kv_usage": float(kv_usage),
                "step_tokens": step_tokens,
                "step_ms": float(step_ms),
            },
            "ok",
        )

    def gather(self, keys: bytes, parents: bytes, sources: Iterable[tuple[str, int, int]] = ()) -> tuple[int, int]:
        """Starts promoting the blocks held here only on disk, and pulling
        `keys[from:to]` from each (peer, from, to) source for blocks absent
        here, without pinning anything. Returns (promoting, pulling)."""
        r = self._call({"op": "gather", "keys": keys, "parents": parents, "sources": [list(s) for s in sources]}, "gathered")
        return r["promoting"], r["pulling"]

    def wait_closed(self) -> None:
        """Blocks until the daemon ends this session or `interrupt` is
        called. For sessions that only hold registrations: the daemon sends
        nothing unrequested, so the read returns only at disconnect."""
        with self._lock:
            self._sock.settimeout(None)
            try:
                while self._sock.recv(4096):
                    pass
            except OSError:
                pass

    def interrupt(self) -> None:
        """Wakes a `wait_closed` in another thread by shutting the socket down."""
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def subscribe(self, node: str, telemetry: bool = False) -> Iterator[dict]:
        """Turns this session into the daemon's presence stream (and, with
        `telemetry`, replica and node telemetry) and yields its frames. The
        session serves nothing else afterwards."""
        with self._lock:
            self._sock.sendall(_frame({"op": "subscribe", "node": node, "telemetry": telemetry}))
        while True:
            with self._lock:
                frame = self._read_reply()
            yield frame
