"""Process fixtures for the end-to-end tests (package I).

Every component runs as its own process from a release build: `kvpool-node`
daemons (with the `nixl` feature, peered over the `ucx` rail, which UCX runs
over TCP or shared memory on hosts without RDMA NICs) and `kvpool-router`
processes (primary and standby). The tests drive them only through the
`kvpool` Python package, as engine adapters do, and read their state from
the Prometheus endpoints. Binaries come from `KVPOOL_NODE_BIN` /
`KVPOOL_ROUTER_BIN` (see `env.sh`); missing ones are built with cargo.

Slot files need O_DIRECT, so scratch directories live under
`KVPOOL_E2E_SCRATCH` (on /nvme, not the pod's tmpfs).
"""

from __future__ import annotations

import importlib.abc
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

BACKENDS = ("vllm", "dynamo", "sglang", "torch")


class _BackendBlocker(importlib.abc.MetaPathFinder):
    """Fails any import of an inference backend: the core and the mock
    engine must work without them (design §4.3)."""

    def find_spec(self, name: str, path: object = None, target: object = None) -> None:
        if name.split(".")[0] in BACKENDS:
            raise ImportError(f"backend {name!r} imported in a backend-free test")
        return None


sys.meta_path.insert(0, _BackendBlocker())


import kvpool  # noqa: E402  (after the blocker: kvpool must import without a backend)

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = Path(os.environ.get("KVPOOL_E2E_SCRATCH", "/nvme/wangzhongqi/kvpool-v2-scratch/e2e"))

# Schema shared by daemons, routers and engines: one full-attention group of
# 8 KiB slots (7680 data bytes plus the 512-byte header).
GROUP = 0
BLOCK_TOKENS = 16
DATA_BYTES = 8192 - 512
SLOT_BYTES = 8192
FINGERPRINT = 0xE2E0_2000


def backend_modules() -> list[str]:
    return sorted(m for m in sys.modules if m.split(".")[0] in BACKENDS)


def make_schema(min_useful_hit_tokens: int = 0, fingerprint: int = FINGERPRINT) -> kvpool.Schema:
    return kvpool.Schema(
        "e2e",
        fingerprint,
        BLOCK_TOKENS,
        min_useful_hit_tokens,
        [kvpool.GroupSpec(GROUP, "full", DATA_BYTES, "replicated", 1)],
    )


def wait_until(cond: Callable[[], object], timeout: float, what: str, interval: float = 0.02) -> None:
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise AssertionError(f"timed out after {timeout}s waiting for {what}")
        time.sleep(interval)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---- metrics ------------------------------------------------------------------

_SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)")
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def scrape(addr: str, common: Sequence[str] = ()) -> dict[str, float]:
    """`/metrics` keyed like the stats RPC: `name{a="..",b=".."}` with the
    labels sorted by name and the `common` labels (a daemon's `node`) dropped."""
    with urllib.request.urlopen(f"http://{addr}/metrics", timeout=10) as r:
        text = r.read().decode()
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = _SAMPLE.match(line)
        if not m or line.startswith("#"):
            continue
        name, labels, value = m.groups()
        pairs = sorted((k, v) for k, v in _LABEL.findall(labels or "") if k not in common)
        key = name + ("{" + ",".join(f'{k}="{v}"' for k, v in pairs) + "}" if pairs else "")
        out[key] = out.get(key, 0.0) + float(value)
    return out


def metric(m: dict[str, float], name: str, **labels: str) -> float:
    """Sum of the series of `name` whose labels include `labels`."""
    total = 0.0
    for key, v in m.items():
        base, _, rest = key.partition("{")
        if base != name:
            continue
        have = dict(_LABEL.findall(rest))
        if all(have.get(k) == str(v2) for k, v2 in labels.items()):
            total += v
    return total


# ---- processes ----------------------------------------------------------------


def _binary(env: str, name: str, cargo_args: list[str]) -> str:
    path = os.environ.get(env) or str(Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "release" / name)
    if not os.access(path, os.X_OK):
        if shutil.which("cargo") is None:
            pytest.skip(f"{name} is not built and cargo is missing ({env})")
        subprocess.run(["cargo", "build", "--release", *cargo_args], cwd=ROOT, check=True)
    return path


@pytest.fixture(scope="session")
def binaries() -> tuple[str, str]:
    node = _binary("KVPOOL_NODE_BIN", "kvpool-node", ["-p", "kvpool-node", "--features", "nixl", "--bin", "kvpool-node"])
    router = _binary("KVPOOL_ROUTER_BIN", "kvpool-router", ["-p", "kvpool-router", "--bin", "kvpool-router"])
    return node, router


class Proc:
    """A child process logging to a file; killed when the test ends."""

    def __init__(self, args: Sequence[str], log: Path) -> None:
        self.args = list(args)
        self.log = log
        self.popen: subprocess.Popen[bytes] | None = None

    def spawn(self) -> None:
        env = dict(os.environ, KVPOOL_LOG=os.environ.get("KVPOOL_E2E_LOG", "info"), NO_COLOR="1")
        out = open(self.log, "ab")
        self.popen = subprocess.Popen(self.args, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env)
        out.close()

    @property
    def running(self) -> bool:
        return self.popen is not None and self.popen.poll() is None

    def log_text(self) -> str:
        try:
            return self.log.read_text(errors="replace")
        except OSError:
            return ""

    def assert_running(self) -> None:
        if not self.running:
            code = None if self.popen is None else self.popen.returncode
            raise AssertionError(f"{self.args[0]} exited with {code}:\n{self.log_text()[-4000:]}")

    def kill(self) -> None:
        """SIGKILL: a crash."""
        if self.popen is not None and self.popen.poll() is None:
            self.popen.kill()
            self.popen.wait(30)
        self.popen = None

    def stop(self, timeout: float = 30.0) -> int:
        """SIGTERM and the exit code."""
        p = self.popen
        assert p is not None, "not running"
        p.send_signal(signal.SIGTERM)
        try:
            code = p.wait(timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(30)
            raise AssertionError(f"{self.args[0]} ignored SIGTERM:\n{self.log_text()[-4000:]}")
        self.popen = None
        return code


class _Started:
    proc: Proc

    def start(self) -> None:
        raise NotImplementedError

    def _start_or_kill(self) -> None:
        """Starts the process; one that fails to come up is not left running."""
        try:
            self.start()
        except BaseException:
            self.proc.kill()
            raise


@dataclass
class NodeSpec:
    name: str
    dir: Path
    peer_port: int = field(default_factory=free_port)
    metrics_port: int = field(default_factory=free_port)
    host_gib: float = 0.0625
    # (directory name, GiB) per disk device
    disks: list[tuple[str, float]] = field(default_factory=lambda: [("d0", 0.125)])
    rails: list[str] = field(default_factory=lambda: ["ucx"])
    peers: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)

    @property
    def peer_addr(self) -> str:
        return f"127.0.0.1:{self.peer_port}"

    @property
    def metrics_addr(self) -> str:
        return f"127.0.0.1:{self.metrics_port}"

    @property
    def socket(self) -> str:
        return str(self.dir / "node.sock")


class Daemon(_Started):
    def __init__(self, binary: str, spec: NodeSpec, schema: kvpool.Schema) -> None:
        self.spec = spec
        self.schema = schema
        spec.dir.mkdir(parents=True, exist_ok=True)
        schema_file = spec.dir / "schema.json"
        schema_file.write_text(schema.to_json())
        args = [
            binary,
            "--socket", spec.socket,
            "--schema", str(schema_file),
            "--node-name", spec.name,
            "--host-gib", str(spec.host_gib),
            "--numa", "0", "--no-mbind", "--hugetlb", "off",
            "--io-rings", "1", "--server-threads", "2",
            "--writeback-min-chain-blocks", "1",
            "--promote-free-watermark", "1.0",
            "--shutdown-timeout-ms", "5000",
            "--trace-sample", os.environ.get("KVPOOL_E2E_TRACE", "0"),
            "--peer-listen", spec.peer_addr,
            "--metrics-listen", spec.metrics_addr,
        ]  # fmt: skip
        for d, gib in spec.disks:
            args += ["--disk", f"{spec.dir / d}:{gib}"]
        if spec.rails:
            args += ["--rails", ",".join(spec.rails)]
        if spec.peers:
            args += ["--peers", ",".join(spec.peers)]
        args += spec.extra
        self.proc = Proc(args, spec.dir / "node.log")
        self._start_or_kill()

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def socket(self) -> str:
        return self.spec.socket

    def start(self) -> None:
        self.proc.spawn()
        end = time.monotonic() + 60
        while not (_unix_up(self.socket) and _tcp_up(self.spec.peer_addr) and _tcp_up(self.spec.metrics_addr)):
            self.proc.assert_running()
            if time.monotonic() > end:
                raise AssertionError(f"daemon {self.name} did not come up:\n{self.proc.log_text()[-4000:]}")
            time.sleep(0.02)

    def kill(self) -> None:
        self.proc.kill()

    def stop(self) -> None:
        code = self.proc.stop()
        assert code == 0, f"daemon {self.name} exited with {code}:\n{self.proc.log_text()[-4000:]}"

    def metrics(self) -> dict[str, float]:
        return scrape(self.spec.metrics_addr, common=("node",))

    def stat(self, name: str, **labels: str) -> float:
        return metric(self.metrics(), name, **labels)

    def slot_file(self, disk: int = 0, cls: int = 0) -> Path:
        return self.spec.dir / self.spec.disks[disk][0] / f"slots-c{cls}.bin"


class Router(_Started):
    def __init__(self, binary: str, root: Path, name: str, daemons: Sequence[Daemon], schema: kvpool.Schema, *, standby: bool, extra: Sequence[str] = ()) -> None:
        self.name = name
        self.addr = f"127.0.0.1:{free_port()}"
        self.metrics_addr = f"127.0.0.1:{free_port()}"
        schema_file = root / f"{name}-schema.json"
        schema_file.write_text(schema.to_json())
        args = [
            binary,
            "--socket", "",
            "--tcp", self.addr,
            "--metrics", self.metrics_addr,
            "--name", name,
            "--schema", str(schema_file),
            "--daemons", ",".join(d.spec.peer_addr for d in daemons),
            "--trace-sample", os.environ.get("KVPOOL_E2E_TRACE", "0"),
            *extra,
        ]  # fmt: skip
        if standby:
            args.append("--standby")
        self.daemons = list(daemons)
        self.proc = Proc(args, root / f"{name}.log")
        self._start_or_kill()

    def start(self) -> None:
        self.proc.spawn()
        end = time.monotonic() + 30
        while not (_tcp_up(self.addr) and _tcp_up(self.metrics_addr)):
            self.proc.assert_running()
            if time.monotonic() > end:
                raise AssertionError(f"router {self.name} did not come up:\n{self.proc.log_text()[-4000:]}")
            time.sleep(0.02)
        for d in self.daemons:
            self.wait_stat("kvpool_router_daemon_connected", lambda v: v == 1.0, node=d.name)

    def kill(self) -> None:
        self.proc.kill()

    def metrics(self) -> dict[str, float]:
        return scrape(self.metrics_addr)

    def stat(self, name: str, **labels: str) -> float:
        return metric(self.metrics(), name, **labels)

    def wait_stat(self, name: str, cond: Callable[[float], bool], timeout: float = 20.0, **labels: str) -> float:
        end = time.monotonic() + timeout
        while True:
            v = self.stat(name, **labels)
            if cond(v):
                return v
            if time.monotonic() > end:
                raise AssertionError(f"router {self.name}: {name}{labels} stayed {v}:\n{self.proc.log_text()[-3000:]}")
            time.sleep(0.05)


def _unix_up(path: str) -> bool:
    try:
        with socket.socket(socket.AF_UNIX) as s:
            s.connect(path)
        return True
    except OSError:
        return False


def _tcp_up(addr: str) -> bool:
    host, port = addr.rsplit(":", 1)
    try:
        with socket.create_connection((host, int(port)), timeout=1):
            return True
    except OSError:
        return False


class Cluster:
    """Daemons peered with each other and routers subscribed to all of them."""

    def __init__(self, binaries: tuple[str, str], root: Path, schema: kvpool.Schema) -> None:
        self.node_bin, self.router_bin = binaries
        self.root = root
        self.schema = schema
        self.daemons: list[Daemon] = []
        self.routers: list[Router] = []

    def nodes(self, names: Sequence[str], **kw: object) -> list[Daemon]:
        """Starts one daemon per name, each peered with all the others."""
        specs = [NodeSpec(n, self.root / n, **kw) for n in names]  # type: ignore[arg-type]
        for s in specs:
            s.peers = [o.peer_addr for o in specs if o is not s]
        ds = [Daemon(self.node_bin, s, self.schema) for s in specs]
        self.daemons += ds
        return ds

    def router(self, name: str, *, standby: bool = False, daemons: Sequence[Daemon] | None = None, extra: Sequence[str] = ()) -> Router:
        r = Router(self.router_bin, self.root, name, daemons or self.daemons, self.schema, standby=standby, extra=extra)
        self.routers.append(r)
        return r

    def logs(self) -> str:
        parts = []
        for p in sorted(self.root.rglob("*.log")):
            parts.append(f"==== {p.relative_to(self.root)}\n{p.read_text(errors='replace')[-6000:]}")
        return "\n".join(parts)

    def close(self) -> None:
        for r in self.routers:
            r.kill()
        for d in self.daemons:
            d.kill()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Iterator[None]:
    outcome = yield
    rep = outcome.get_result()  # type: ignore[attr-defined]
    setattr(item, "rep_" + rep.when, rep)


@pytest.fixture
def cluster(request: pytest.FixtureRequest, binaries: tuple[str, str]) -> Iterator[Cluster]:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    root = Path(
        subprocess.check_output(["mktemp", "-d", str(SCRATCH / "run-XXXXXX")], text=True).strip()
    )
    c = Cluster(binaries, root, make_schema())
    try:
        yield c
    finally:
        c.close()
        rep = getattr(request.node, "rep_call", None)
        if rep is not None and rep.failed:
            keep = SCRATCH / "failed" / request.node.name
            shutil.rmtree(keep, ignore_errors=True)
            keep.mkdir(parents=True)
            for p in root.rglob("*.log"):
                dst = keep / p.relative_to(root)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(p, dst)
        shutil.rmtree(root, ignore_errors=True)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: long soak runs (run with -m slow)")
