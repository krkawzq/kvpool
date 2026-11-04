"""Fixtures that run a real kvpool-node daemon with a tiny host pool and a
slot file, so tests exercise the daemon's actual pinning, eviction and
promotion. Paths can be overridden with KVPOOL_NODE and KVPOOL_TEST_DISK_ROOT.
"""

from __future__ import annotations

import hashlib
import mmap
import os
import shutil
import socket
import subprocess
import time
import uuid
from dataclasses import dataclass

import pytest

from kvpool_vllm.client import KvPoolClient

KVPOOL_NODE = os.environ.get("KVPOOL_NODE", "/nvme/wzq-research-1102/kvpool-target/release/kvpool-node")
DISK_ROOT = os.environ.get("KVPOOL_TEST_DISK_ROOT", "/nvme/wzq-research-1102")
FINGERPRINT = 0xD5F41A64
# DeepSeek V4.1 fp8 packed block, single copy across TP ranks.
DATA_BYTES = 116928
SLOT_BYTES = 118784


@dataclass
class Daemon:
    socket: str
    fingerprint: int
    host_slots: int
    log_path: str
    # `host:port` of the peer listener, when started with one.
    peer_addr: str | None = None
    process: subprocess.Popen | None = None

    def client(self, name: str = "test") -> KvPoolClient:
        return KvPoolClient(self.socket, name=name)


def _gib(slots: int) -> str:
    # The daemon floors GiB * 2^30 / slot_bytes; half a slot of slack keeps
    # float rounding from losing one.
    return repr((slots + 0.5) * SLOT_BYTES / (1 << 30))


def _wait_for_socket(path: str, proc: subprocess.Popen, log_path: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"kvpool-node exited with {proc.returncode}: {open(log_path).read()}")
        if os.path.exists(path):
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(path)
                return
            except OSError:
                pass
            finally:
                s.close()
        time.sleep(0.02)
    raise TimeoutError(f"kvpool-node did not listen on {path}")


@pytest.fixture
def start_daemon():
    """Factory: start_daemon(host_slots, disk_slots, listen) -> Daemon. With
    `listen`, the daemon also serves the peer protocol on a loopback port.
    Every daemon is stopped by its PID and its files removed after the test."""
    started: list[tuple[subprocess.Popen, str, str]] = []

    def start(host_slots: int = 16, disk_slots: int = 64, listen: bool = False) -> Daemon:
        tag = f"kvpool-test-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        sock = f"/tmp/{tag}.sock"
        disk_dir = os.path.join(DISK_ROOT, tag)
        os.makedirs(disk_dir)
        log_path = os.path.join(disk_dir, "daemon.log")
        cmd = [
            KVPOOL_NODE,
            "--socket", sock,
            "--fingerprint", f"{FINGERPRINT:x}",
            "--data-bytes", str(DATA_BYTES),
            "--host-gib", _gib(host_slots),
            "--evict-batch", "4",
            "--rings", "1",
            "--queue-depth", "8",
        ]
        if disk_slots:
            cmd += ["--disk", f"{disk_dir}/slots.bin:{_gib(disk_slots)}:1"]
        peer_addr = None
        if listen:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", 0))
                peer_addr = f"127.0.0.1:{probe.getsockname()[1]}"
            cmd += ["--listen", peer_addr]
        log = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "KVPOOL_LOG": "info"})
        log.close()
        started.append((proc, sock, disk_dir))
        _wait_for_socket(sock, proc, log_path)
        return Daemon(socket=sock, fingerprint=FINGERPRINT, host_slots=host_slots, log_path=log_path, peer_addr=peer_addr, process=proc)

    yield start

    for proc, sock, disk_dir in started:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if os.path.exists(sock):
            os.unlink(sock)
        shutil.rmtree(disk_dir, ignore_errors=True)


def pattern(key: bytes, n: int = DATA_BYTES) -> bytes:
    """Block contents derived from the key, so a misplaced block is caught."""
    return hashlib.shake_128(key).digest(n)


def map_pool(client: KvPoolClient) -> mmap.mmap:
    # Test pools are far below the daemon's 1 GiB segment size.
    (fd,) = client.take_pool_fds()
    try:
        return mmap.mmap(fd, client.info.nslots * client.info.slot_bytes, flags=mmap.MAP_SHARED)
    finally:
        os.close(fd)


def write_slot(pool: mmap.mmap, slot: int, data: bytes) -> None:
    pool[slot * SLOT_BYTES : slot * SLOT_BYTES + len(data)] = data


def read_slot(pool: mmap.mmap, slot: int, n: int = DATA_BYTES) -> bytes:
    return pool[slot * SLOT_BYTES : slot * SLOT_BYTES + n]


def wait_written_back(client: KvPoolClient, blocks: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        st = client.stats()
        if st["writeback_queue"] == 0 and st["written_back_blocks"] >= blocks:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(f"write-back did not finish: {st}")
        time.sleep(0.01)


def keys_of(n: int, seed: str) -> list[bytes]:
    return [hashlib.blake2b(f"{seed}/{i}".encode(), digest_size=16).digest() for i in range(n)]
