"""The same HNSW as hnsw.py, with the hot loops compiled to machine code by Numba.

hnsw.py is written to be read: dicts of lists, heapq, one Python step per hop.
Profiling shows where its time goes: not the arithmetic, but the interpreter
running hundreds of small steps per query. Here the algorithm is unchanged
(same layers, same neighbor rule, same random levels) and only the data layout
and the execution differ:

    links       one flat integer table (a row per node) instead of dicts of lists
    visited     an array of "last search that saw this node" stamps instead of a set
    the beam    one sorted array instead of two heaps. A candidate that falls off
                the end of the beam is worse than everything kept, and the heap
                version would stop on reaching it anyway, so nothing is lost.

Compiled code also releases the GIL, so searches on several threads really overlap.
Saved files are interchangeable with HNSWIndex.
"""

from __future__ import annotations

import threading

import numpy as np
from numba import njit

from vector.index.base import normalize
from vector.index.hnsw import HNSWIndex


@njit(fastmath=True, nogil=True, cache=True)
def _dot(a, b):
    total = np.float32(0.0)
    for i in range(a.shape[0]):
        total += a[i] * b[i]
    return total


@njit(nogil=True, cache=True)
def _insert_sorted(ids, scores, expanded, size, ef, node, score):
    """Put (node, score) in its place in the best-first beam; returns the new size."""
    if size == ef:
        if score <= scores[size - 1]:
            return size
        pos = size - 1  # the worst entry is overwritten
    else:
        pos = size
        size += 1
    while pos > 0 and scores[pos - 1] < score:
        ids[pos], scores[pos], expanded[pos] = ids[pos - 1], scores[pos - 1], expanded[pos - 1]
        pos -= 1
    ids[pos], scores[pos], expanded[pos] = node, score, False
    return size


@njit(nogil=True, cache=True)
def _beam_search(vectors, links, counts, slots, layer, query, entry, ef, visited, stamp):
    """HNSWIndex._search_layer, compiled. Returns (ids, scores, vectors scored), best first.

    Layer 0 keeps node i's links in row i; upper layers keep them in row slots[i] + layer - 1.
    """
    ids = np.empty(ef, dtype=np.int32)
    scores = np.empty(ef, dtype=np.float32)
    expanded = np.empty(ef, dtype=np.bool_)
    size = scored = 0
    for node in entry:
        visited[node] = stamp
        size = _insert_sorted(ids, scores, expanded, size, ef, node, _dot(vectors[node], query))
        scored += 1
    i = 0
    while i < size:  # everything before i has been expanded
        if expanded[i]:
            i += 1
            continue
        expanded[i] = True
        node = ids[i]
        row = node if layer == 0 else slots[node] + layer - 1
        first_change = size
        for j in range(counts[row]):
            n = links[row, j]
            if visited[n] == stamp:
                continue
            visited[n] = stamp
            score = _dot(vectors[n], query)
            scored += 1
            if size < ef or score > scores[size - 1]:
                size = _insert_sorted(ids, scores, expanded, size, ef, n, score)
                first_change = 0  # something may now sit ahead of i: rescan from the front
        if first_change == 0:
            i = 0
    return ids[:size], scores[:size], scored


@njit(nogil=True, cache=True)
def _select(vectors, ids, scores, m):
    """HNSWIndex._select_neighbors, compiled (the paper's Algorithm 4)."""
    chosen = np.empty(m, dtype=np.int32)
    size = 0
    for i in range(len(ids)):
        if size == m:
            break
        keep = True
        for j in range(size):
            if _dot(vectors[chosen[j]], vectors[ids[i]]) >= scores[i]:
                keep = False
                break
        if keep:
            chosen[size] = ids[i]
            size += 1
    return chosen[:size]


@njit(nogil=True, cache=True)
def _link_back(vectors, links, counts, row, node, new, max_links):
    """Add `new` to node's links; if that is one too many, re-choose which to keep."""
    size = counts[row]
    if size < max_links:
        links[row, size] = new
        counts[row] = size + 1
        return
    ids = np.empty(size + 1, dtype=np.int32)
    ids[:size] = links[row, :size]
    ids[size] = new
    scores = np.empty(size + 1, dtype=np.float32)
    for i in range(size + 1):
        scores[i] = _dot(vectors[ids[i]], vectors[node])
    order = np.argsort(-scores)
    kept = _select(vectors, ids[order], scores[order], max_links)
    links[row, : len(kept)] = kept
    counts[row] = len(kept)


@njit(nogil=True, cache=True)
def _descend(vectors, links, counts, slots, query, entry, top, bottom, visited, stamp):
    """Greedy walk (ef=1) from layer `top` down to just above `bottom`."""
    scored = 0
    for layer in range(top, bottom, -1):
        stamp += 1
        ids, _, n = _beam_search(vectors, links, counts, slots, layer, query, entry, 1, visited, stamp)
        entry = ids
        scored += n
    return entry, stamp, scored


@njit(nogil=True, cache=True)
def _build(vectors, links0, counts0, links_up, counts_up, slots, levels, start, end, entry_node, M, ef, visited, stamp):
    """HNSWIndex._insert for nodes start..end-1. Returns the entry node and the last stamp used."""
    for node in range(start, end):
        level = levels[node]
        if entry_node < 0:
            entry_node = node
            continue
        query = vectors[node]
        top = levels[entry_node]
        entry = np.array([entry_node], dtype=np.int32)
        entry, stamp, _ = _descend(vectors, links_up, counts_up, slots, query, entry, top, level, visited, stamp)
        for layer in range(min(level, top), -1, -1):
            links, counts = (links0, counts0) if layer == 0 else (links_up, counts_up)
            stamp += 1
            ids, scores, _ = _beam_search(vectors, links, counts, slots, layer, query, entry, ef, visited, stamp)
            neighbors = _select(vectors, ids, scores, M)
            row = node if layer == 0 else slots[node] + layer - 1
            links[row, : len(neighbors)] = neighbors
            counts[row] = len(neighbors)
            for n in neighbors:
                n_row = n if layer == 0 else slots[n] + layer - 1
                _link_back(vectors, links, counts, n_row, n, node, 2 * M if layer == 0 else M)
            entry = ids
        if level > top:
            entry_node = node
    return entry_node, stamp


@njit(nogil=True, cache=True)
def _search(vectors, links0, counts0, links_up, counts_up, slots, top, entry_node, query, ef, visited, stamp):
    entry = np.array([entry_node], dtype=np.int32)
    entry, stamp, above = _descend(vectors, links_up, counts_up, slots, query, entry, top, 0, visited, stamp)
    stamp += 1
    ids, scores, scored = _beam_search(vectors, links0, counts0, slots, 0, query, entry, ef, visited, stamp)
    return ids, scores, above + scored, stamp


def _grown(array: np.ndarray, rows: int) -> np.ndarray:
    """`array` with room for at least `rows` rows (capacity doubles, so appends stay cheap)."""
    if rows <= len(array):
        return array
    out = np.zeros((max(rows, 2 * len(array)), *array.shape[1:]), dtype=array.dtype)
    out[: len(array)] = array
    return out


class JitHNSWIndex:
    def __init__(self, dim: int, M: int = 16, ef_construction: int = 200, ef_search: int = 50, seed: int = 0):
        # An empty readable index supplies the parameter checks and the random level generator.
        self._levels_from = HNSWIndex(dim, M, ef_construction, ef_search, seed)
        self.dim, self.M, self.M0 = dim, M, 2 * M
        self.ef_construction, self.ef_search = ef_construction, ef_search
        self._n = self._n_up = 0  # nodes, and rows used in the upper-layer table
        self._vectors = np.zeros((16, dim), dtype=np.float32)
        self._levels = np.zeros(16, dtype=np.int32)
        self._slots = np.zeros(16, dtype=np.int64)
        self._links0 = np.zeros((16, self.M0), dtype=np.int32)
        self._counts0 = np.zeros(16, dtype=np.int32)
        self._links_up = np.zeros((16, M), dtype=np.int32)
        self._counts_up = np.zeros(16, dtype=np.int32)
        self._entry = -1
        self._local = threading.local()  # each thread searches with its own visited array
        self.scored_last_search = 0

    def _reserve(self, n: int, n_up: int) -> None:
        for name in ("_vectors", "_levels", "_slots", "_links0", "_counts0"):
            setattr(self, name, _grown(getattr(self, name), n))
        for name in ("_links_up", "_counts_up"):
            setattr(self, name, _grown(getattr(self, name), n_up))

    def _visited(self) -> tuple[np.ndarray, int]:
        visited = getattr(self._local, "visited", None)
        # Stamps are 64-bit, so they never wrap around; a grown index needs a longer array.
        if visited is None or len(visited) < len(self._vectors):
            self._local.visited = visited = np.zeros(len(self._vectors), dtype=np.int64)
            self._local.stamp = 0
        return visited, self._local.stamp

    def add(self, vectors: np.ndarray) -> None:
        vectors = normalize(vectors)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected shape (n, {self.dim}), got {vectors.shape}")
        if not len(vectors):
            return
        start, end = self._n, self._n + len(vectors)
        levels = np.array([self._levels_from._random_level() for _ in range(len(vectors))], dtype=np.int32)
        n_up = self._n_up + int(levels.sum())
        self._reserve(end, n_up)
        self._vectors[start:end] = vectors
        self._levels[start:end] = levels
        self._slots[start:end] = self._n_up + np.cumsum(levels) - levels
        visited, stamp = self._visited()
        self._entry, self._local.stamp = _build(
            self._vectors, self._links0, self._counts0, self._links_up, self._counts_up, self._slots,
            self._levels, start, end, self._entry, self.M, self.ef_construction, visited, stamp,
        )
        self._n, self._n_up = end, n_up

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self._n == 0 or k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        visited, stamp = self._visited()
        ids, scores, self.scored_last_search, self._local.stamp = _search(
            self._vectors, self._links0, self._counts0, self._links_up, self._counts_up, self._slots,
            self._levels[self._entry], self._entry, normalize(query), max(self.ef_search, k), visited, stamp,
        )
        return ids[:k].astype(np.int64), scores[:k]

    def __len__(self) -> int:
        return self._n

    # ---- conversion and persistence: one file format for both versions ----

    def to_python(self) -> HNSWIndex:
        out = HNSWIndex(self.dim, self.M, self.ef_construction, self.ef_search)
        out._vectors, out._n = self._vectors[: self._n].copy(), self._n
        out._levels = self._levels[: self._n].tolist()
        out._entry = None if self._entry < 0 else int(self._entry)
        out._rng.bit_generator.state = self._levels_from._rng.bit_generator.state
        if self._n:
            out._layers.append({i: self._links0[i, : self._counts0[i]].tolist() for i in range(self._n)})
            for layer in range(1, max(out._levels) + 1):
                graph = {}
                for i in np.flatnonzero(self._levels[: self._n] >= layer).tolist():
                    row = self._slots[i] + layer - 1
                    graph[i] = self._links_up[row, : self._counts_up[row]].tolist()
                out._layers.append(graph)
        return out

    @classmethod
    def from_python(cls, index: HNSWIndex) -> JitHNSWIndex:
        out = cls(index.dim, index.M, index.ef_construction, index.ef_search)
        out._levels_from._rng.bit_generator.state = index._rng.bit_generator.state
        n, levels = index._n, np.array(index._levels, dtype=np.int32)
        out._reserve(n, int(levels.sum()))
        out._n, out._n_up = n, int(levels.sum())
        out._vectors[:n], out._levels[:n] = index._vectors[:n], levels
        out._slots[:n] = np.cumsum(levels) - levels
        out._entry = -1 if index._entry is None else index._entry
        for layer, graph in enumerate(index._layers):
            links, counts = (out._links0, out._counts0) if layer == 0 else (out._links_up, out._counts_up)
            for node, neighbors in graph.items():
                row = node if layer == 0 else out._slots[node] + layer - 1
                links[row, : len(neighbors)] = neighbors
                counts[row] = len(neighbors)
        return out

    def save(self, path) -> None:
        self.to_python().save(path)

    @classmethod
    def load(cls, path) -> JitHNSWIndex:
        return cls.from_python(HNSWIndex.load(path))
