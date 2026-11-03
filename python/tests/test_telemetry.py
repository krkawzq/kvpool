"""Replica registration, load reports, telemetry subscriptions and gather
against a real daemon, over the peer TCP port a router uses."""

from __future__ import annotations

import socket
import struct
import time

import msgpack

from conftest import keys_of, map_pool, pattern, read_slot, wait_written_back, write_slot
from kvpool_vllm.client import KvPoolClient
from kvpool_vllm.replica import Replica, ReplicaRegistration

_LEN = struct.Struct("<I")


class PeerConnection:
    """A router's TCP connection to a daemon's peer port."""

    def __init__(self, addr: str, timeout: float = 5.0):
        host, port = addr.rsplit(":", 1)
        self.sock = socket.create_connection((host, int(port)), timeout=timeout)

    def send(self, msg: dict) -> None:
        body = msgpack.packb(msg, use_bin_type=True)
        self.sock.sendall(_LEN.pack(len(body)) + body)

    def _exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            assert chunk, "daemon closed the connection"
            buf += chunk
        return bytes(buf)

    def recv(self) -> dict:
        (n,) = _LEN.unpack(self._exact(_LEN.size))
        return msgpack.unpackb(self._exact(n), raw=False)

    def call(self, msg: dict) -> dict:
        self.send(msg)
        return self.recv()

    def recv_until(self, pred, timeout: float = 5.0) -> tuple[dict, list[dict]]:
        """The first frame matching `pred`, and the frames skipped before it."""
        deadline = time.monotonic() + timeout
        skipped = []
        while time.monotonic() < deadline:
            frame = self.recv()
            if pred(frame):
                return frame, skipped
            skipped.append(frame)
        raise TimeoutError(f"no matching frame; skipped {skipped}")

    def close(self) -> None:
        self.sock.close()


def _replica(engine_id: str, instance_id: int) -> dict:
    return dict(engine_id=engine_id, instance_id=instance_id, dp_rank=0, endpoint="dyn://ns.backend.generate", gpu_kv_tokens=1 << 20)


def _report(client: KvPoolClient, engine_id: str, seq: int) -> None:
    client.report_load(
        engine_id,
        seq,
        waiting=[("req-a", 8192, 0), ("req-b", 100, 64)],
        prefilling=[("req-c", 4096, 2048)],
        decoding=5,
        decoding_kv_tokens=40000,
        kv_usage=0.5,
        step_tokens=2053,
        step_ms=31.5,
    )


def test_router_sees_replicas_their_latest_load_and_node_counters(start_daemon):
    d = start_daemon(listen=True)
    worker = d.client("worker")
    scheduler = d.client("scheduler")
    worker.register_replica(**_replica("engine-0", 0x1234))
    _report(scheduler, "engine-0", 1)

    router = PeerConnection(d.peer_addr)
    router.send({"op": "subscribe", "node": "router", "telemetry": True})
    first = router.recv()
    assert first["kind"] == "replicas"
    assert first["replicas"] == [_replica("engine-0", 0x1234)]
    snapshot = router.recv()
    assert snapshot["kind"] == "dir_delta" and snapshot["snapshot_done"]

    load, _ = router.recv_until(lambda f: f["kind"] == "replica_load")
    assert load["engine_id"] == "engine-0" and load["seq"] == 1
    assert [tuple(w) for w in load["waiting"]] == [("req-a", 8192, 0), ("req-b", 100, 64)]
    assert [tuple(p) for p in load["prefilling"]] == [("req-c", 4096, 2048)]
    assert (load["decoding"], load["decoding_kv_tokens"], load["step_tokens"]) == (5, 40000, 2053)
    assert abs(load["kv_usage"] - 0.5) < 1e-6 and abs(load["step_ms"] - 31.5) < 1e-4
    assert abs(load["at_ms"] / 1e3 - time.time()) < 60

    stats, _ = router.recv_until(lambda f: f["kind"] == "node_stats")
    assert stats["host_slots"] == d.host_slots and stats["host_free"] == d.host_slots
    assert stats["rdma_rx_bytes"] == stats["rdma_tx_bytes"] == stats["promoted_bytes"] == 0

    # Reports every step arrive coalesced, ending with the latest one.
    for seq in range(2, 200):
        _report(scheduler, "engine-0", seq)
    _, skipped = router.recv_until(lambda f: f["kind"] == "replica_load" and f["seq"] == 199)
    assert sum(f["kind"] == "replica_load" for f in skipped) < 50

    # The worker's session ends: the replica is gone.
    worker.close()
    gone, _ = router.recv_until(lambda f: f["kind"] == "replicas")
    assert gone["replicas"] == []
    router.close()
    scheduler.close()


def test_peers_subscribing_without_telemetry_get_directory_frames_only(start_daemon):
    d = start_daemon(listen=True)
    peer = PeerConnection(d.peer_addr)
    peer.send({"op": "subscribe", "node": "peer"})
    assert peer.recv()["snapshot_done"]
    with d.client("worker") as worker, d.client("scheduler") as scheduler:
        worker.register_replica(**_replica("engine-0", 1))
        _report(scheduler, "engine-0", 1)
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            assert peer.recv()["kind"] == "dir_delta"
    peer.close()


def test_registration_follows_the_session_and_rejects_peers(start_daemon):
    d = start_daemon(listen=True)
    router = PeerConnection(d.peer_addr)
    refused = router.call({"op": "register_replica", **_replica("engine-x", 9)})
    assert refused["kind"] == "error"
    router.send({"op": "subscribe", "node": "router", "telemetry": True})
    assert router.recv()["replicas"] == []

    reg = ReplicaRegistration(d.socket, [Replica(**_replica("engine-1", 77))])
    assert reg.start()
    shown, _ = router.recv_until(lambda f: f["kind"] == "replicas")
    assert [r["instance_id"] for r in shown["replicas"]] == [77]
    reg.close()
    gone, _ = router.recv_until(lambda f: f["kind"] == "replicas")
    assert gone["replicas"] == []
    router.close()


def test_gather_brings_disk_blocks_in_for_the_replicas_lookup(start_daemon):
    d = start_daemon(host_slots=4, disk_slots=64, listen=True)
    keys = keys_of(8, "gather")
    parents = bytes(16) + b"".join(keys[:-1])
    with d.client("writer") as w:
        pool = map_pool(w)
        for k, p in zip(keys, [bytes(16)] + keys[:-1]):
            # One at a time: the 4-slot pool evicts written-back blocks.
            (slot,), _ = w.store(k, p)
            assert slot >= 0
            write_slot(pool, slot, pattern(k))
            w.commit(k)
            wait_written_back(w, keys.index(k) + 1)
        pool.close()
    with d.client("replica") as r:
        hits, host_hits = r.lookup(keys[0])
        assert (hits, host_hits) == (1, 0), "the oldest block is on disk only"

        router = PeerConnection(d.peer_addr)
        # The four disk-only blocks are promoted; the router asks only for them.
        reply = router.call({"op": "gather", "keys": b"".join(keys[:4]), "parents": parents[: 4 * 16], "sources": []})
        assert reply == {"kind": "gathered", "promoting": 4, "pulling": 0}
        again = router.call({"op": "gather", "keys": b"".join(keys[:4]), "parents": parents[: 4 * 16], "sources": []})
        assert again["kind"] == "gathered" and again["promoting"] == 0, "in-flight or finished promotions are not repeated"
        assert r.lookup(b"".join(keys[:4]))[0] == 4

        pool = map_pool(r)
        slots, ready = r.acquire(b"".join(keys[:4]), wait_ms=5000)
        assert ready == 4
        assert all(read_slot(pool, s) == pattern(k) for k, s in zip(keys, slots))
        r.release(b"".join(keys[:4]))
        pool.close()

        bad = router.call({"op": "gather", "keys": keys[0], "parents": bytes(16), "sources": [["127.0.0.1:1", 0, 1]]})
        assert bad["kind"] == "error", "only configured peers are pulled from"
        router.send({"op": "subscribe", "node": "router", "telemetry": True})
        router.recv_until(lambda f: f["kind"] == "node_stats" and f["promoted_bytes"] >= 4 * r.info.slot_bytes)
        router.close()
