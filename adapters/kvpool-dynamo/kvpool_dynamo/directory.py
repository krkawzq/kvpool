"""Which Dynamo instance serves which kvpool replica.

A replica is known to kvpool by its stable name (``n0/r1``); the frontend
reaches it through a Dynamo instance id (and, with data parallelism, a DP
rank). The worker registers its replica with the node daemon carrying
``replica_attrs(...)``; the router hands those attributes back unchanged in
every decision, so the frontend learns ``name -> (instance, rank)`` from the
router itself and needs no extra discovery channel.

Route candidates must be replica names. ``LearnedDirectory.candidates``
returns exact names only while every reachable instance is fully known;
otherwise it returns ``None`` and the request goes out with no candidates
(any replica), which lets the router introduce replicas this frontend has not
seen yet. The placer then checks the router's choice against the reachable
instances.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from threading import Lock
from typing import Protocol, runtime_checkable

ATTR_INSTANCE_ID = "dynamo.instance_id"
"""Dynamo instance id (``Endpoint.connection_id()``), decimal or ``0x`` hex."""
ATTR_DP_RANK = "dynamo.dp_rank"
"""Data-parallel rank the replica is, if the instance serves several."""
ATTR_DP_SIZE = "dynamo.dp_size"
"""Number of replicas (DP ranks) the instance registers; default 1."""
ATTR_NAMESPACE = "dynamo.namespace"
ATTR_COMPONENT = "dynamo.component"
ATTR_ENDPOINT = "dynamo.endpoint"
"""The Dynamo namespace, component and endpoint name the instance serves;
together they form the path ``namespace.component.endpoint``."""


def endpoint_path(attrs: Mapping[str, str]) -> str | None:
    """``namespace.component.endpoint`` of replica attributes, if given."""
    namespace, component = attrs.get(ATTR_NAMESPACE), attrs.get(ATTR_COMPONENT)
    endpoint = attrs.get(ATTR_ENDPOINT)
    if endpoint is None:
        return None
    if namespace is None or component is None:
        return endpoint
    return f"{namespace}.{component}.{endpoint}"


def replica_attrs(
    instance_id: int,
    endpoint: str,
    *,
    dp_rank: int | None = None,
    dp_size: int = 1,
) -> dict[str, str]:
    """The ``ReplicaSpec.attrs`` a Dynamo worker registers for one replica of
    the endpoint ``namespace.component.endpoint``."""
    namespace, component, name = endpoint.rsplit(".", 2)
    attrs = {
        ATTR_INSTANCE_ID: str(int(instance_id)),
        ATTR_NAMESPACE: namespace,
        ATTR_COMPONENT: component,
        ATTR_ENDPOINT: name,
        ATTR_DP_SIZE: str(int(dp_size)),
    }
    if dp_rank is not None:
        attrs[ATTR_DP_RANK] = str(int(dp_rank))
    return attrs


@dataclass(frozen=True)
class Target:
    """Where a replica's requests go on the Dynamo request plane."""

    instance_id: int
    dp_rank: int | None = None


def _int(value: str) -> int:
    value = value.strip()
    if value.lower().startswith("0x"):
        return int(value, 16)
    return int(value, 10)


def parse_attrs(
    attrs: Mapping[str, str], endpoint: str | None = None
) -> tuple[Target, int] | None:
    """``(target, dp_size)`` from replica attributes, or ``None`` when they do
    not name a Dynamo instance of ``endpoint``."""
    raw = attrs.get(ATTR_INSTANCE_ID)
    if raw is None:
        return None
    served = endpoint_path(attrs)
    if endpoint is not None and served is not None and served != endpoint:
        return None
    try:
        instance = _int(raw)
        rank_raw = attrs.get(ATTR_DP_RANK)
        rank = None if rank_raw in (None, "") else _int(rank_raw)
        size = _int(attrs.get(ATTR_DP_SIZE) or "1")
    except ValueError:
        return None
    if instance < 0 or (rank is not None and rank < 0) or size < 1:
        return None
    return Target(instance, rank), size


@runtime_checkable
class ReplicaDirectory(Protocol):
    """Maps replica names to Dynamo targets. Called on the event loop only."""

    def candidates(self, instances: Sequence[int]) -> list[str] | None:
        """Replica names served by ``instances``; ``None`` when some instance
        is not (fully) known, so the router may choose among all replicas."""
        ...

    def learn(self, replica: str, attrs: Mapping[str, str]) -> Target | None:
        """Record the router's view of ``replica``; its target if it is one of
        this frontend's endpoint."""
        ...

    def lookup(self, replica: str) -> Target | None:
        """The known target of ``replica``."""
        ...

    def retain(self, instances: Iterable[int]) -> None:
        """Forget instances that are no longer registered."""
        ...


@dataclass
class _Instance:
    dp_size: int = 1
    names: set[str] = field(default_factory=set)


class LearnedDirectory:
    """A directory filled from router decisions (and optional seeding).

    ``endpoint`` restricts it to replicas registered for that Dynamo
    endpoint; replicas without an endpoint attribute are accepted.
    """

    def __init__(self, endpoint: str | None = None) -> None:
        self.endpoint = endpoint
        self._by_name: dict[str, Target] = {}
        self._by_target: dict[Target, str] = {}
        self._instances: dict[int, _Instance] = {}
        self._lock = Lock()

    def __len__(self) -> int:
        return len(self._by_name)

    def candidates(self, instances: Sequence[int]) -> list[str] | None:
        names: list[str] = []
        complete = True
        with self._lock:
            for instance in instances:
                entry = self._instances.get(instance)
                if entry is None or len(entry.names) < entry.dp_size:
                    complete = False
                if entry is not None:
                    names.extend(sorted(entry.names))
        return names if complete else None

    def learn(self, replica: str, attrs: Mapping[str, str]) -> Target | None:
        parsed = parse_attrs(attrs, self.endpoint)
        if parsed is None:
            return None
        target, dp_size = parsed
        with self._lock:
            self._drop_name(replica)
            # A target re-registered under another name is that name now.
            previous = self._by_target.get(target)
            if previous is not None:
                self._drop_name(previous)
            self._by_name[replica] = target
            self._by_target[target] = replica
            entry = self._instances.setdefault(target.instance_id, _Instance())
            entry.dp_size = dp_size
            entry.names.add(replica)
        return target

    publish = learn
    """Seed the directory from another source of worker metadata."""

    def lookup(self, replica: str) -> Target | None:
        with self._lock:
            return self._by_name.get(replica)

    def retain(self, instances: Iterable[int]) -> None:
        keep = set(instances)
        with self._lock:
            for instance in [i for i in self._instances if i not in keep]:
                for name in list(self._instances[instance].names):
                    self._drop_name(name)
                self._instances.pop(instance, None)

    def _drop_name(self, replica: str) -> None:
        target = self._by_name.pop(replica, None)
        if target is None:
            return
        if self._by_target.get(target) == replica:
            del self._by_target[target]
        entry = self._instances.get(target.instance_id)
        if entry is not None:
            entry.names.discard(replica)
            if not entry.names:
                del self._instances[target.instance_id]


__all__ = [
    "ATTR_DP_RANK",
    "ATTR_COMPONENT",
    "ATTR_DP_SIZE",
    "ATTR_ENDPOINT",
    "ATTR_INSTANCE_ID",
    "ATTR_NAMESPACE",
    "LearnedDirectory",
    "ReplicaDirectory",
    "Target",
    "endpoint_path",
    "parse_attrs",
    "replica_attrs",
]
