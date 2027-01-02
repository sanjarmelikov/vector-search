"""The searchable state behind the API: documents, chunks, and the vector index.

Concurrency: many queries can search at once, but adding documents changes the
HNSW graph, so a write must wait for in-flight searches and block new ones
(a readers-writer lock). Python's GIL means two threads never run Python code
at the same instant, but a search can be paused mid-walk while another thread
runs, so without the lock a query could see a half-linked node.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from vector.chunking import Chunk, Chunker, chunk_documents
from vector.data.beir import Document
from vector.embed.base import Embedder
from vector.eval.metrics import dedupe_docs
from vector.index.base import VectorIndex
from vector.index.hnsw import HNSWIndex
from vector.rerank import Reranker, rerank
from vector.service.batching import EmbeddingBatcher


log = logging.getLogger(__name__)


class RWLock:
    """Many readers or one writer. Writers get priority, so a stream of queries can't starve an add."""

    def __init__(self):
        self._cond = threading.Condition()
        self._readers = 0
        self._writer = False
        self._writers_waiting = 0

    @contextmanager
    def read(self):
        with self._cond:
            while self._writer or self._writers_waiting:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def write(self):
        with self._cond:
            self._writers_waiting += 1
            while self._writer or self._readers:
                self._cond.wait()
            self._writers_waiting -= 1
            self._writer = True
        try:
            yield
        finally:
            with self._cond:
                self._writer = False
                self._cond.notify_all()


@dataclass
class Hit:
    doc_id: str
    title: str
    score: float
    text: str  # the document's best-matching chunk


class SearchStore:
    def __init__(
        self,
        embedder: Embedder,
        chunker: Chunker,
        index: VectorIndex | None = None,
        reranker: Reranker | None = None,
        k_chunks: int = 100,
        rerank_depth: int = 50,
        batch_queries: bool = True,
    ):
        self.embedder = embedder
        self.chunker = chunker
        self.index = index or HNSWIndex(embedder.dim)
        self.reranker = reranker
        self.k_chunks = k_chunks
        self.rerank_depth = rerank_depth
        self.chunks: list[Chunk] = []
        self.titles: dict[str, str] = {}
        # False while the initial index is still being built in the background; the API
        # answers 503 "building" until then (alive, but not ready).
        self.ready = True
        self.build_progress: tuple[int, int] | None = None  # (documents done, total) while building
        self.build_failed = False  # the initial build died: stay "not ready" instead of serving part of the data
        self._lock = RWLock()
        # One save at a time: two saves would overwrite each other's temporary files.
        self._save_lock = threading.RLock()
        self._version = 0  # goes up with every change; compared with what's on disk
        self._saved: tuple[Path, int] | None = None  # (directory, version) of the last complete save
        # Model inference isn't guaranteed thread-safe (especially on Apple's GPU), so one at a time.
        self._model_lock = threading.Lock()
        # One add at a time, so two requests can't both add the same new document.
        self._add_lock = threading.Lock()
        # Concurrent queries get embedded together in one model call (see batching.py).
        self._batcher = (
            EmbeddingBatcher(embedder.embed, lock=self._model_lock) if batch_queries else None
        )

    # ---- writes ----

    def add_documents(self, docs: list[Document]) -> int:
        """Chunk, embed and index new documents (ids already present are skipped). Returns chunks added."""
        with self._add_lock:
            new = list({d.doc_id: d for d in docs if d.doc_id not in self.titles}.values())
            chunks = chunk_documents(new, self.chunker)
            if not chunks:
                return 0
            with self._model_lock:  # embedding happens outside the write lock: queries keep running
                vectors = self.embedder.embed([c.text for c in chunks])
            with self._lock.write():
                self.index.add(vectors)  # ids continue from len(index) = positions in self.chunks
                self.chunks.extend(chunks)
                for d in new:
                    self.titles[d.doc_id] = d.title
                self._version += 1
            return len(chunks)

    # ---- reads ----

    def query(self, text: str, k: int = 10, use_rerank: bool = False) -> tuple[list[Hit], dict[str, float]]:
        timings: dict[str, float] = {}
        start = time.perf_counter()
        if self._batcher is not None:
            vector = self._batcher.embed(self.embedder.query_prefix + text)
        else:
            with self._model_lock:
                vector = self.embedder.embed([self.embedder.query_prefix + text])[0]
        timings["embed_ms"] = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        with self._lock.read():
            ids, scores = self.index.search(vector, self.k_chunks)
            hits = [(self.chunks[i], float(s)) for i, s in zip(ids.tolist(), scores.tolist())]
        timings["search_ms"] = (time.perf_counter() - start) * 1000

        if use_rerank and self.reranker is not None and hits:
            start = time.perf_counter()
            depth = min(self.rerank_depth, len(hits))
            with self._model_lock:
                rr_scores = self.reranker.score(text, [c.text for c, _ in hits[:depth]])
            order = rerank(list(range(len(hits))), rr_scores, depth)
            hits = [(hits[i][0], float(rr_scores[i]) if i < depth else hits[i][1]) for i in order]
            timings["rerank_ms"] = (time.perf_counter() - start) * 1000

        best: dict[str, tuple[Chunk, float]] = {}
        for chunk, score in hits:
            best.setdefault(chunk.doc_id, (chunk, score))  # first = best rank for that doc
        doc_ids = dedupe_docs(chunk.doc_id for chunk, _ in hits)[:k]
        results = [
            Hit(d, self.titles.get(d, ""), round(best[d][1], 4), best[d][0].text) for d in doc_ids
        ]
        return results, {name: round(ms, 2) for name, ms in timings.items()}

    def build(self, docs: list[Document], save_dir: Path | None = None, batch: int = 256) -> None:
        """Index `docs` in batches (progress visible via stats), save, then mark ready."""
        self.ready = False
        try:
            for start in range(0, len(docs), batch):
                self.build_progress = (start, len(docs))
                self.add_documents(docs[start : start + batch])
            if save_dir is not None:
                self.save(save_dir)
        except Exception:
            self.build_failed = True
            log.exception("index build failed; restart the server to try again")
            raise
        finally:
            self.build_progress = None
        self.ready = True

    def count_truncated(self, docs: list[Document]) -> int:
        """How many chunks of `docs` are longer than the model reads (their tails can't be found by search)."""
        texts = [c.text for c in chunk_documents(docs, self.chunker)]
        with self._model_lock:  # the tokenizer belongs to the model
            return sum(n > self.embedder.max_tokens for n in self.embedder.count_tokens(texts)) if texts else 0

    def stats(self) -> dict:
        with self._lock.read():
            out = {"documents": len(self.titles), "chunks": len(self.chunks)}
        if self.build_progress is not None:
            out["building"] = {"done": self.build_progress[0], "total": self.build_progress[1]}
        if self._batcher is not None and self._batcher.batches:
            out["mean_query_batch"] = round(self._batcher.texts / self._batcher.batches, 2)
        return out

    # ---- persistence ----

    def persist(self, directory: Path) -> None:
        """Make sure everything added so far is on disk before returning.

        Compares versions instead of asking "did this request add something?", so a retry
        after a failed save writes the data the first attempt couldn't. When many adds wait
        here together, the first save covers them all and the rest return at once.
        """
        needed = self._version
        with self._save_lock:
            if self._saved is None or self._saved[0] != Path(directory) or self._saved[1] < needed:
                self.save(directory)

    def save(self, directory: Path) -> None:
        """Write the index and chunk table to `directory`, replacing any previous save atomically.

        Steps: write everything to `<dir>.tmp` (meta.json last, so its presence means
        "complete"), move the live save to `<dir>.old`, move tmp into place, delete old.
        A crash at any point leaves a complete save in one of the three places, and
        `recover()` (run by load) finishes or rolls back the swap.
        """
        with self._save_lock:
            self._save(Path(directory))

    def _save(self, directory: Path) -> None:
        tmp, old = _sibling(directory, ".tmp"), _sibling(directory, ".old")
        recover(directory)  # finish any swap a previous crash interrupted
        shutil.rmtree(tmp, ignore_errors=True)  # never mix in a half-written earlier attempt
        tmp.mkdir(parents=True)
        with self._lock.read():
            version = self._version
            self.index.save(tmp / "index.npz")
            meta = {
                "embedder": self.embedder.name,
                "chunker": self.chunker.name,
                "chunks": [asdict(c) for c in self.chunks],
                "titles": self.titles,
            }
        # fsync: a rename can reach the disk before the file contents do, so without it a
        # power cut could leave the new name pointing at empty files.
        _fsync(tmp / "index.npz")
        (tmp / "meta.json").write_text(json.dumps(meta))
        _fsync(tmp / "meta.json")
        _fsync(tmp)
        if directory.exists():
            directory.rename(old)
        tmp.rename(directory)  # readers see the old save or the new one, never a mix
        _fsync(directory.parent)
        self._saved = (directory, version)
        shutil.rmtree(old, ignore_errors=True)

    @classmethod
    def load(
        cls, directory: Path, embedder: Embedder, chunker: Chunker, index_type=HNSWIndex, **kwargs
    ) -> SearchStore:
        directory = Path(directory)
        recover(directory)
        try:
            meta = json.loads((directory / "meta.json").read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"saved index metadata in {directory} is corrupt: {exc}") from exc
        if meta["embedder"] != embedder.name or meta["chunker"] != chunker.name:
            raise ValueError(
                f"saved index was built with {meta['embedder']} / {meta['chunker']}, "
                f"not {embedder.name} / {chunker.name}; rebuild it"
            )
        store = cls(embedder, chunker, index=index_type.load(directory / "index.npz"), **kwargs)
        store.chunks = [Chunk(**c) for c in meta["chunks"]]
        store.titles = meta["titles"]
        if len(store.chunks) != len(store.index):
            raise ValueError("saved chunk table and index disagree; rebuild it")
        store._saved = (directory, store._version)
        return store


def _fsync(path: Path) -> None:
    """Wait until a file (or a directory's list of names) is physically on disk."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sibling(directory: Path, suffix: str) -> Path:
    return directory.with_name(directory.name + suffix)


def recover_possible(directory: Path) -> bool:
    """True if a crashed save left a complete index behind that load() can recover."""
    directory = Path(directory)
    return any((_sibling(directory, sfx) / "meta.json").exists() for sfx in (".tmp", ".old"))


def recover(directory: Path) -> None:
    """Repair a save that crashed between its two renames (see SearchStore.save)."""
    directory = Path(directory)
    if directory.exists():
        return
    tmp, old = _sibling(directory, ".tmp"), _sibling(directory, ".old")
    if (tmp / "meta.json").exists():  # the new save was complete: finish the swap
        tmp.rename(directory)
        shutil.rmtree(old, ignore_errors=True)
    elif (old / "meta.json").exists():  # new save incomplete: roll back to the previous one
        old.rename(directory)


def documents_from_payload(items: list[dict]) -> list[Document]:
    return [Document(str(i["id"]), i.get("title", ""), i["text"]) for i in items]


def as_dicts(hits: list[Hit]) -> list[dict]:
    return [asdict(h) for h in hits]

