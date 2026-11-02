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
from dataclasses import dataclass

import msgpack

KEY_BYTES = 16
_LEN = struct.Struct("<I")
# Pipelined requests per round trip; small enough that neither side's socket
# buffer fills while the other is still writing.
_PIPELINE_DEPTH = 256


class KvPoolError(RuntimeError):
    """The daemon rejected a request or the connection broke."""


@dataclass(frozen=True)
class PoolInfo:
    """What the daemon reports in its hello reply."""

    session: int
    slot_bytes: int
    nslots: int
    data_len: int
    header_bytes: int
    fingerprint: int


def _frame(msg: dict) -> bytes:
    body = msgpack.packb(msg, use_bin_type=True)
    return _LEN.pack(len(body)) + body


class KvPoolClient:
    """One daemon session. Calls are serialized by an internal lock, so a
    client may be shared between threads."""

    def __init__(self, socket_path: str, name: str = "kvpool_vllm", timeout: float | None = 60.0):
        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.settimeout(timeout)
        self._pool_fd: int | None = None
        try:
            self._sock.connect(socket_path)
            self.info, self._pool_fd = self._hello(name)
        except BaseException:
            self.close()
            raise

    # --- connection ---------------------------------------------------------

    def _hello(self, name: str) -> tuple[PoolInfo, int]:
        self._sock.sendall(_frame({"op": "hello", "client": name}))
        # The memfd rides on the first byte of the reply.
        fds = array.array("i")
        head, ancdata, _, _ = self._sock.recvmsg(_LEN.size, socket.CMSG_SPACE(fds.itemsize))
        if not head:
            raise KvPoolError("daemon closed the connection during hello")
        for level, kind, data in ancdata:
            if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                fds.frombytes(data[: len(data) - len(data) % fds.itemsize])
        if len(head) < _LEN.size:
            head += self._recv_exact(_LEN.size - len(head))
        reply = self._decode(self._recv_exact(_LEN.unpack(head)[0]))
        if not fds:
            raise KvPoolError("hello reply carried no host pool fd")
        for extra in fds[1:]:
            os.close(extra)
        if reply.get("kind") != "hello":
            os.close(fds[0])
            raise KvPoolError(f"unexpected hello reply: {reply!r}")
        info = PoolInfo(
            session=reply["session"],
            slot_bytes=reply["slot_bytes"],
            nslots=reply["nslots"],
            data_len=reply["data_len"],
            header_bytes=reply["header_bytes"],
            fingerprint=reply["fingerprint"],
        )
        return info, fds[0]

    def take_pool_fd(self) -> int:
        """Hands the host pool memfd to the caller, who must close it."""
        if self._pool_fd is None:
            raise KvPoolError("host pool fd was already taken")
        fd, self._pool_fd = self._pool_fd, None
        return fd

    def close(self) -> None:
        if self._pool_fd is not None:
            os.close(self._pool_fd)
            self._pool_fd = None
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
                raise KvPoolError("daemon closed the connection")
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
            self._sock.sendall(_frame(msg))
            reply = self._read_reply()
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
            for start in range(0, len(singles), _PIPELINE_DEPTH):
                batch = singles[start : start + _PIPELINE_DEPTH]
                self._sock.sendall(b"".join(_frame({"op": "lookup", "keys": k}) for k in batch))
                for _ in batch:
                    r = self._read_reply()
                    out.append((r["hits"] > 0, r["host_hits"] > 0))
        return out

    def acquire(self, keys: bytes, wait_ms: int = 0) -> tuple[list[int], int]:
        """Pins the blocks for this session and starts promoting disk-only
        ones. Returns each block's host slot (-1 when not ready yet) and the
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
