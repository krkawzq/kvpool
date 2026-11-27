from __future__ import annotations

from conftest import ENDPOINT

from kvpool_dynamo import (
    ATTR_INSTANCE_ID,
    LearnedDirectory,
    Target,
    parse_attrs,
    replica_attrs,
)


def test_attrs_round_trip() -> None:
    attrs = replica_attrs(0xABC, ENDPOINT, dp_rank=2, dp_size=4)
    assert parse_attrs(attrs, ENDPOINT) == (Target(0xABC, 2), 4)
    assert parse_attrs({ATTR_INSTANCE_ID: "0x10"}) == (Target(16, None), 1)


def test_attrs_of_other_endpoints_or_malformed_are_ignored() -> None:
    assert parse_attrs(replica_attrs(1, "other.backend.generate"), ENDPOINT) is None
    assert parse_attrs({ATTR_INSTANCE_ID: "n0/r0-id"}) is None
    assert parse_attrs({"dp_rank": "0"}) is None


def test_candidates_need_every_instance_fully_known() -> None:
    d = LearnedDirectory(ENDPOINT)
    assert d.candidates([1]) is None
    d.learn("n0/r0", replica_attrs(1, ENDPOINT, dp_rank=0, dp_size=2))
    assert d.candidates([1]) is None
    d.learn("n0/r1", replica_attrs(1, ENDPOINT, dp_rank=1, dp_size=2))
    d.learn("n1/r0", replica_attrs(2, ENDPOINT))
    assert d.candidates([1, 2]) == ["n0/r0", "n0/r1", "n1/r0"]
    assert d.candidates([2]) == ["n1/r0"]
    assert d.candidates([2, 3]) is None


def test_reregistration_replaces_stale_mappings() -> None:
    d = LearnedDirectory(ENDPOINT)
    d.learn("n0/r0", replica_attrs(1, ENDPOINT))
    # The worker restarted: same replica name, new instance.
    d.learn("n0/r0", replica_attrs(5, ENDPOINT))
    assert d.lookup("n0/r0") == Target(5)
    assert d.candidates([1]) is None
    # Another name now claims instance 5.
    d.learn("n0/r9", replica_attrs(5, ENDPOINT))
    assert d.lookup("n0/r0") is None and d.candidates([5]) == ["n0/r9"]


def test_retain_forgets_departed_instances() -> None:
    d = LearnedDirectory()
    d.learn("a", replica_attrs(1, ENDPOINT))
    d.learn("b", replica_attrs(2, ENDPOINT))
    d.retain([2])
    assert d.lookup("a") is None and d.lookup("b") == Target(2) and len(d) == 1


def test_deployment_attrs_with_the_workers_instance_id() -> None:
    # As the deployment writes them, plus what the Dynamo worker adds.
    attrs = {
        "deployment.name": "dsv41",
        "deployment.rank": "0",
        "deployment.slot": "1",
        "dynamo.namespace": "dynamo",
        "dynamo.component": "backend",
        "dynamo.endpoint": "generate",
        ATTR_INSTANCE_ID: "7",
    }
    assert parse_attrs(attrs, ENDPOINT) == (Target(7, None), 1)
    assert parse_attrs({**attrs, "dynamo.namespace": "other"}, ENDPOINT) is None
    assert replica_attrs(7, ENDPOINT).items() >= {
        k: v for k, v in attrs.items() if k.startswith("dynamo.")
    }.items()
