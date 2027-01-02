"""The compiled index must be the same index as the readable one, only faster."""

import threading

import numpy as np
import pytest

pytest.importorskip("numba")
from vector.index import FlatIndex, HNSWIndex  # noqa: E402
from vector.index.hnsw_jit import JitHNSWIndex  # noqa: E402


def vectors(n, dim, seed):
    return np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)


def pair(n=1500, dim=16, **params):
    data = vectors(n, dim, 0)
    plain, jit = HNSWIndex(dim, **params), JitHNSWIndex(dim, **params)
    for index in (plain, jit):
        index.add(data[: n // 3])
        index.add(data[n // 3 :])
    return plain, jit


def test_builds_the_same_graph_and_does_the_same_work():
    plain, jit = pair(M=8, ef_construction=50, ef_search=40, seed=3)
    assert jit.to_python()._layers == plain._layers and jit._entry == plain._entry
    for q in vectors(50, 16, 1):
        (a, sa), (b, sb) = plain.search(q, 10), jit.search(q, 10)
        assert a.tolist() == b.tolist() and np.allclose(sa, sb, atol=1e-5)
        assert plain.scored_last_search == jit.scored_last_search


def test_saved_files_work_in_both_versions(tmp_path):
    plain, jit = pair(n=600, M=4, ef_construction=30)
    jit.save(tmp_path / "jit.npz")
    plain.save(tmp_path / "plain.npz")
    a, b = HNSWIndex.load(tmp_path / "jit.npz"), JitHNSWIndex.load(tmp_path / "plain.npz")
    more = vectors(200, 16, 5)  # inserts after loading continue identically
    a.add(more)
    b.add(more)
    assert a._layers == b.to_python()._layers and len(b) == 800


def test_empty_small_and_bad_input(tmp_path):
    index = JitHNSWIndex(4)
    assert len(index.search(np.ones(4), 5)[0]) == 0
    index.save(tmp_path / "empty.npz")
    index = JitHNSWIndex.load(tmp_path / "empty.npz")
    index.add(np.empty((0, 4)))
    index.add(np.eye(4))
    ids, _ = index.search(np.array([0, 1, 0, 0]), 10)
    assert sorted(ids.tolist()) == [0, 1, 2, 3] and ids[0] == 1
    with pytest.raises(ValueError):
        index.add(np.ones((2, 3)))


def test_parallel_searches_do_not_share_state():
    data, queries = vectors(3000, 16, 7), vectors(40, 16, 8)
    index, exact = JitHNSWIndex(16, ef_search=100), FlatIndex(16)
    index.add(data)
    exact.add(data)
    expected = [index.search(q, 10)[0].tolist() for q in queries]
    assert np.mean([len(set(e) & set(exact.search(q, 10)[0].tolist())) for e, q in zip(expected, queries)]) > 9.5
    wrong = []

    def work():
        for _ in range(20):
            for q, e in zip(queries, expected):
                if index.search(q, 10)[0].tolist() != e:
                    wrong.append(1)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not wrong
