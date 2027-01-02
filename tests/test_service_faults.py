"""Regression tests: each of these returned a 500, lost data, or hid a failure before."""

import threading

import pytest
from fastapi.testclient import TestClient

from vector.chunking import WholeDocumentChunker
from vector.data.beir import Document
from vector.service.__main__ import main
from vector.service.app import create_app
from vector.service.ratelimit import TokenBucketLimiter
from vector.service.store import SearchStore


@pytest.fixture
def store(bow):
    return SearchStore(bow, WholeDocumentChunker())


def doc(i, text="apple banana"):
    return {"documents": [{"id": str(i), "text": text}]}


def reload(store, path):
    return SearchStore.load(path, store.embedder, store.chunker)


def test_concurrent_adds_are_all_saved(store, tmp_path):
    client, codes = TestClient(create_app(store, save_dir=tmp_path / "idx"), raise_server_exceptions=False), []
    threads = [
        threading.Thread(target=lambda i=i: codes.append(client.post("/documents", json=doc(i)).status_code))
        for i in range(16)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert codes == [201] * 16
    assert reload(store, tmp_path / "idx").stats()["documents"] == 16


def test_retry_after_a_failed_save_saves(store, tmp_path, monkeypatch):
    client = TestClient(create_app(store, save_dir=tmp_path / "idx"), raise_server_exceptions=False)

    def disk_full(path):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(store.index, "save", disk_full)
        assert client.post("/documents", json=doc(1)).status_code == 500
    # The document is already in memory, so nothing is added, but it must reach the disk.
    assert client.post("/documents", json=doc(1)).status_code == 201
    assert reload(store, tmp_path / "idx").stats()["documents"] == 1


def test_nothing_new_means_no_rewrite(store, tmp_path, monkeypatch):
    client = TestClient(create_app(store, save_dir=tmp_path / "idx"))
    client.post("/documents", json=doc(1))
    monkeypatch.setattr(store, "save", lambda path: pytest.fail("saved again"))
    assert client.post("/documents", json=doc(1)).status_code == 201


def test_failed_build_is_not_served_as_ready(store, monkeypatch):
    embed, calls = store.embedder.embed, []

    def dies_on_second_batch(texts):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("model died")
        return embed(texts)

    monkeypatch.setattr(store.embedder, "embed", dies_on_second_batch)
    with pytest.raises(RuntimeError):
        store.build([Document(str(i), "", "apple") for i in range(20)], batch=5)
    client = TestClient(create_app(store))
    health = client.get("/health")
    assert health.status_code == 503 and health.json()["status"] == "failed"
    assert client.post("/query", json={"query": "apple"}).status_code == 503


def test_non_ascii_api_key_is_401_not_500(store):
    client = TestClient(create_app(store, api_keys={"k"}), raise_server_exceptions=False)
    assert client.post("/query", json={"query": "a"}, headers={"x-api-key": b"\xe9"}).status_code == 401


def test_body_limit_counts_bytes_without_content_length(store):
    client = TestClient(create_app(store, max_body_bytes=1000))

    def chunks(n):
        yield b'{"query": "apple"'
        for _ in range(n):
            yield b" " * 100
        yield b"}"

    headers = {"content-type": "application/json"}
    assert client.post("/query", content=chunks(50), headers=headers).status_code == 413
    assert client.post("/query", content=chunks(2), headers=headers).status_code == 200


def test_request_that_can_never_be_afforded(store):
    client = TestClient(create_app(store, TokenBucketLimiter(rate=1, capacity=2)), raise_server_exceptions=False)
    r = client.post("/documents", json=doc(1))  # costs 10
    assert r.status_code == 429 and "retry-after" not in r.headers


def test_burst_too_small_is_refused_at_startup():
    with pytest.raises(SystemExit):
        main(["--rate", "5", "--burst", "9"])


def test_rate_limiter_forgets_idle_clients():
    now = [0.0]
    limiter = TokenBucketLimiter(rate=1, capacity=10, clock=lambda: now[0])
    for i in range(1000):
        limiter.allow(f"ip{i}")
    now[0] = 9.0
    assert limiter.allow("busy", 10).allowed
    now[0] = 11.0
    assert not limiter.allow("busy", 10).allowed  # still remembered: only 2 tokens back
    assert len(limiter._buckets) == 1


def test_truncated_documents_are_reported(store):
    # The fake model reads 3 words.
    r = TestClient(create_app(store)).post("/documents", json=doc(1, "apple banana cherry date"))
    assert r.json()["truncated_chunks"] == 1
