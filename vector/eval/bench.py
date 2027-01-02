"""Speed benchmark on SIFT1M: exact search vs our HNSW vs FAISS HNSW, at growing sizes.

    python -m vector.eval.bench --n 10000 100000 \\
        --index flat hnsw-16-100-32 hnsw-16-100-64 faiss-hnsw-16-100-32 faiss-hnsw-16-100-64

For each base size n: exact search over the first n SIFT vectors is the
answer key; every index is built (graphs reused across ef_search), then each
query is timed. One JSON row per (n, index) goes to --out.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import time
from pathlib import Path

import numpy as np

from vector.data.sift import load_sift
from vector.eval.run import REPO_ROOT, build_index, git_info, parse_index
from vector.index.base import normalize

DEFAULT_OUT = REPO_ROOT / "results" / "phase4.jsonl"
log = logging.getLogger(__name__)


def synthetic(n: int, n_queries: int, dim: int = 128, latent: int = 16, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Offline stand-in for SIFT: clustered points on a `latent`-dimensional surface inside `dim` dimensions.

    Real descriptors and embeddings are clustered and have far fewer degrees of freedom than
    dimensions; uniform random vectors have neither, which makes them unrealistically hard.
    """
    rng = np.random.default_rng(seed)
    centers, lift = rng.normal(size=(1000, latent)), rng.normal(size=(latent, dim))
    queries_then_base = []
    for count in (n_queries, n):  # queries first, so they don't depend on n
        points = centers[rng.integers(0, len(centers), count)] + 0.5 * rng.normal(size=(count, latent))
        queries_then_base.append((points @ lift + 0.1 * rng.normal(size=(count, dim))).astype(np.float32))
    return queries_then_base[1], queries_then_base[0]


def scifact_vectors(n: int, n_queries: int) -> tuple[np.ndarray, np.ndarray]:
    """SciFact's documents (first n) and test claims, embedded with bge-small."""
    from vector.data.beir import load_scifact
    from vector.eval.run import MODELS, WholeDocumentChunker, prepare

    prepared = prepare(load_scifact(), WholeDocumentChunker(), MODELS["bge-small"]())
    return prepared.chunk_vectors[:n], prepared.query_vectors[:n_queries]


DATA = {"sift1m": load_sift, "synthetic": synthetic, "scifact": scifact_vectors}


def single_thread() -> None:
    """Give every index one core: NumPy's BLAS and FAISS otherwise use as many as they find."""
    from threadpoolctl import threadpool_limits

    try:
        import faiss  # noqa: F401 - must be loaded before the limit, or it isn't covered
    except ImportError:
        pass
    threadpool_limits(1)


def exact_top_k(base: np.ndarray, queries: np.ndarray, k: int, batch: int = 256) -> np.ndarray:
    """True top-k ids by cosine, in batches so the score matrix stays small (256 × n floats)."""
    base, queries = normalize(base), normalize(queries)
    out = np.empty((len(queries), k), dtype=np.int64)
    for start in range(0, len(queries), batch):
        scores = queries[start : start + batch] @ base.T
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
        out[start : start + batch] = np.take_along_axis(top, order, axis=1)
    return out


def benchmark(index, queries: np.ndarray, truth: np.ndarray, k: int) -> dict:
    index.search(queries[0], k)  # untimed warm-up
    latencies, hits, scored = [], 0, []
    for q, true_ids in zip(queries, truth):
        start = time.perf_counter()
        ids, _ = index.search(q, k)
        latencies.append(time.perf_counter() - start)
        hits += len(set(ids.tolist()) & set(true_ids.tolist()))
        scored.append(getattr(index, "scored_last_search", None))
    ms = np.array(latencies) * 1000
    return {
        f"recall@{k}": round(hits / truth.size, 4),
        "search_p50_ms": round(float(np.percentile(ms, 50)), 4),
        "search_p99_ms": round(float(np.percentile(ms, 99)), 4),
        "qps": round(len(queries) / float(np.sum(latencies)), 1),  # one query at a time
        "scored_mean": None if scored[0] is None else round(float(np.mean(scored)), 1),
    }


def benchmark_repeated(indexes: dict, queries: np.ndarray, truth: np.ndarray, k: int, repeat: int) -> dict:
    """Time every index in turn, `repeat` times over, and take the median of each timing.

    Interleaving means a slow moment on a shared machine hits every index, not just one.
    `indexes` maps spec -> a function returning the index ready to search.
    """
    runs: dict[str, list[dict]] = {spec: [] for spec in indexes}
    for _ in range(repeat):
        for spec, get in indexes.items():
            runs[spec].append(benchmark(get(), queries, truth, k))
    return {
        spec: {**rows[0], **{t: round(float(np.median([r[t] for r in rows])), 4)
                             for t in ("search_p50_ms", "search_p99_ms", "qps")}}
        for spec, rows in runs.items()
    }


HEADER = f"{'n':>9} {'index':<22} {'recall':>7} {'p50ms':>8} {'p99ms':>8} {'QPS':>9} {'scored':>8} {'build s':>8}"


def format_row(row: dict, k: int) -> str:
    scored = "-" if row["scored_mean"] is None else f"{row['scored_mean']:.0f}"
    return (
        f"{row['n']:>9,} {row['index']:<22} {row[f'recall@{k}']:>7.3f} {row['search_p50_ms']:>8.3f} "
        f"{row['search_p99_ms']:>8.3f} {row['qps']:>9,.0f} {scored:>8} {row['build_seconds']:>8.1f}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, nargs="+", default=[10_000], help="base sizes, e.g. 10000 100000")
    parser.add_argument("--data", choices=sorted(DATA), default="sift1m")
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--index", nargs="+", default=["flat", "hnsw-16-100-64", "faiss-hnsw-16-100-64"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=1, help="time every index this many times, interleaved; report medians")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for spec in args.index:
        parse_index(spec, dim=1)  # fail fast on typos
    if any(spec.startswith("hnsw-jit") for spec in args.index):  # compile now, not inside a timed build
        warm = parse_index("hnsw-jit-4-10-10", dim=8)
        warm.add(np.random.default_rng(0).normal(size=(100, 8)))
        warm.search(np.ones(8), 5)
    single_thread()
    info = {**git_info(), "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores", "threads": 1}

    print(HEADER, flush=True)
    for n in args.n:
        base, queries = DATA[args.data](n, args.queries)
        truth = exact_top_k(base, queries, args.k)
        built: dict = {}
        build_times = {}
        for spec in args.index:
            log.info("n=%d %s: building", n, spec)
            _, build_times[spec] = build_index(spec, base, built)
        # build_index returns the shared graph again, set to this spec's ef_search.
        ready = {spec: (lambda spec=spec: build_index(spec, base, built)[0]) for spec in args.index}
        measured = benchmark_repeated(ready, queries, truth, args.k, args.repeat)
        for spec in args.index:
            row = {
                "dataset": args.data, "n": len(base), "dim": base.shape[1], "n_queries": len(queries),
                "k": args.k, "index": spec, "build_seconds": round(build_times[spec], 3),
                "repeat": args.repeat, **measured[spec],
                **info, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            print(format_row(row, args.k), flush=True)
            if not args.no_save:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with open(args.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
    if info["dirty"]:
        print("\nwarning: uncommitted changes; commit before recording numbers you plan to publish")


if __name__ == "__main__":
    main()
