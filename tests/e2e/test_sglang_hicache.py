"""Consistency of the SGLang HiCache L3 mapping (docs/integrations/sglang.md):
a `HiCacheStorage`-shaped backend over the public `kvpool` API, driven the
way SGLang's cache controller drives it."""

from __future__ import annotations

import hashlib

from conftest import BLOCK_TOKENS, DATA_BYTES, GROUP, Cluster, wait_until
from hicache_kvpool import HostPool, KvpoolHiCacheStorage, StorageConfig, chain_hashes, prefetch
from mock_engine import conversation_tokens


def page_data(h: str, rank: int = 0) -> bytes:
    return hashlib.shake_128(f"{h}/{rank}".encode()).digest(DATA_BYTES)


def hashes(seed: int, pages: int) -> list[str]:
    return chain_hashes(conversation_tokens(seed, pages * BLOCK_TOKENS), BLOCK_TOKENS)


def test_exists_get_set_and_their_batch_forms(cluster: Cluster) -> None:
    (na,) = cluster.nodes(["na"])
    st = KvpoolHiCacheStorage(na.socket, cluster.schema, GROUP, StorageConfig())
    hs = hashes(1, 10)
    assert not st.exists(hs[0]) and st.get(hs[0]) is None
    assert st.set(hs[0], page_data(hs[0]))
    assert st.exists(hs[0]) and st.get(hs[0]) == page_data(hs[0])
    target = bytearray(DATA_BYTES)
    assert st.get(hs[0], target) == page_data(hs[0]) and bytes(target) == page_data(hs[0])

    # Longest-prefix semantics: a missing page ends the hit.
    assert st.batch_set(hs[1:6], [page_data(h) for h in hs[1:6]], prefix_keys=hs[:1])
    assert st.batch_set(hs[7:], [page_data(h) for h in hs[7:]], prefix_keys=hs[:7])
    assert st.batch_exists(hs) == 6
    got = st.batch_get(hs)
    assert got[:6] == [page_data(h) for h in hs[:6]] and got[6:] == [None] * 4
    # Setting a present page succeeds without writing it again.
    sets = st.get_stats()["sets"]
    assert st.batch_set(hs[:3], [page_data(h) for h in hs[:3]])
    assert st.get_stats()["sets"] == sets and st.get_stats()["set_present"] == 3

    # Zero-copy forms: pages move between kvpool slots and the host pool.
    src, dst = HostPool(16, BLOCK_TOKENS, DATA_BYTES), HostPool(16, BLOCK_TOKENS, DATA_BYTES)
    st.register_mem_pool_host(src)
    more = hashes(2, 8)
    for i, h in enumerate(more):
        src.buf[i * DATA_BYTES : (i + 1) * DATA_BYTES] = page_data(h)
    idx = list(range(8 * BLOCK_TOKENS))
    assert st.batch_set_v1(more, idx) == [True] * 8
    st.register_mem_pool_host(dst)
    assert st.batch_exists(more) == 8
    assert st.batch_get_v1(more, [t + 4 * BLOCK_TOKENS for t in idx]) == [True] * 8
    assert [dst.page(4 + i) for i in range(8)] == [page_data(h) for h in more]
    st.close()


def test_tp_ranks_agree_on_the_minimum_hit(cluster: Cluster) -> None:
    (na,) = cluster.nodes(["na"])
    hs = hashes(3, 6)
    # MLA: pages are replicated; only rank 0 writes, every rank reads them.
    mla = [KvpoolHiCacheStorage(na.socket, cluster.schema, GROUP, StorageConfig(r, 2, True)) for r in range(2)]
    for r in mla:
        r.batch_set(hs, [page_data(h) for h in hs])
    assert mla[0].get_stats()["sets"] == 6 and mla[1].get_stats()["sets"] == 0
    hosts = [HostPool(8, BLOCK_TOKENS, DATA_BYTES) for _ in mla]
    for r, hp in zip(mla, hosts):
        r.register_mem_pool_host(hp)
    assert prefetch(mla, hs, hosts) == 6
    assert all(hp.page(i) == page_data(h) for hp in hosts for i, h in enumerate(hs))

    # Head-sharded (non-MLA): every rank stores its own shard under its own
    # keys; a rank that stored less bounds the prefix of all.
    tp = [KvpoolHiCacheStorage(na.socket, cluster.schema, GROUP, StorageConfig(r, 2, False)) for r in range(2)]
    tp[0].batch_set(hs, [page_data(h, 0) for h in hs])
    tp[1].batch_set(hs[:4], [page_data(h, 1) for h in hs[:4]])
    assert [r.batch_exists(hs) for r in tp] == [6, 4]
    hosts = [HostPool(8, BLOCK_TOKENS, DATA_BYTES) for _ in tp]
    for r, hp in zip(tp, hosts):
        r.register_mem_pool_host(hp)
    assert prefetch(tp, hs, hosts) == 4
    for rank, hp in enumerate(hosts):
        assert [hp.page(i) for i in range(4)] == [page_data(h, rank) for h in hs[:4]]
    for r in mla + tp:
        r.close()


def test_prefetch_policies_over_a_remote_node(cluster: Cluster) -> None:
    na, nb = cluster.nodes(["na", "nb"])
    writer = KvpoolHiCacheStorage(na.socket, cluster.schema, GROUP, StorageConfig())
    a, b = hashes(4, 12), hashes(5, 12)
    assert writer.batch_set(a, [page_data(h) for h in a]) and writer.batch_set(b, [page_data(h) for h in b])
    wait_until(lambda: nb.stat("kvpool_daemon_directory_entries") >= 24, 20, "directory on nb")

    # best_effort: exists counts the admitted pull, the read takes what is
    # there now; the pull completes in the background for the next try.
    eager = KvpoolHiCacheStorage(nb.socket, cluster.schema, GROUP, StorageConfig(), prefetch_policy="best_effort")
    assert eager.batch_exists(a) == 12
    first = eager.batch_get(a)
    hit = sum(x is not None for x in first)
    assert first[:hit] == [page_data(h) for h in a[:hit]]
    wait_until(lambda: eager.sess.query(GROUP, eager._keys(a), prefetch=False).ready == 12, 10, "pull of a")
    assert eager.batch_get(a) == [page_data(h) for h in a]

    # wait_complete: the read waits for the pull and gets every page.
    patient = KvpoolHiCacheStorage(nb.socket, cluster.schema, GROUP, StorageConfig(), prefetch_policy="wait_complete")
    assert patient.batch_exists(b) == 12
    assert patient.batch_get(b) == [page_data(h) for h in b]
    assert nb.stat("kvpool_daemon_fills_total", origin="query", result="ok") == 24
    for s in (writer, eager, patient):
        s.close()


def test_an_unreachable_daemon_is_a_miss_not_an_error(cluster: Cluster) -> None:
    (na,) = cluster.nodes(["na"])
    st = KvpoolHiCacheStorage(na.socket, cluster.schema, GROUP, StorageConfig())
    hs = hashes(6, 4)
    assert st.batch_set(hs, [page_data(h) for h in hs])
    na.kill()
    wait_until(lambda: st.sess.state == "detached", 10, "detached")
    assert st.batch_exists(hs) == 0
    assert st.batch_get(hs) == [None] * 4
    assert not st.set(hashes(7, 1)[0], page_data("x"))
    st.close()
