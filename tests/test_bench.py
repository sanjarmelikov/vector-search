import numpy as np

from vector.eval.bench import benchmark, exact_top_k
from vector.index import FlatIndex


def test_exact_top_k_matches_flat_index_across_batches():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(500, 16)).astype(np.float32)
    queries = rng.normal(size=(7, 16)).astype(np.float32)
    flat = FlatIndex(16)
    flat.add(base)
    truth = exact_top_k(base, queries, k=5, batch=3)  # batch smaller than #queries
    for q, ids in zip(queries, truth):
        assert ids.tolist() == flat.search(q, 5)[0].tolist()


def test_benchmark_exact_index_has_perfect_recall():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(300, 8)).astype(np.float32)
    queries = rng.normal(size=(20, 8)).astype(np.float32)
    flat = FlatIndex(8)
    flat.add(base)
    row = benchmark(flat, queries, exact_top_k(base, queries, k=10), k=10)
    assert row["recall@10"] == 1.0 and row["qps"] > 0 and row["scored_mean"] is None


def test_repeated_benchmark_uses_each_specs_own_ef_search():
    from vector.eval.bench import benchmark_repeated, exact_top_k, synthetic
    from vector.eval.run import build_index

    base, queries = synthetic(800, 20, dim=16, latent=8)
    built: dict = {}
    specs = ["flat", "hnsw-4-20-10", "hnsw-4-20-100"]  # the two HNSWs share one graph
    ready = {s: (lambda s=s: build_index(s, base, built)[0]) for s in specs}
    out = benchmark_repeated(ready, queries, exact_top_k(base, queries, 10), 10, repeat=2)
    assert out["flat"]["recall@10"] == 1.0
    assert out["hnsw-4-20-10"]["scored_mean"] < out["hnsw-4-20-100"]["scored_mean"]
