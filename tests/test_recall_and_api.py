"""Regression tests for index quality, deletion and the HTTP API."""

import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import app as server  # noqa: E402
from vectordb import (  # noqa: E402
    BruteForce, HNSW, KDTree, VectorDB, VectorItem, cosine, euclidean, get_dist_fn,
)


def clustered(n, dims=8, centres=30, seed=3):
    rng = random.Random(seed)
    cs = [[rng.gauss(0, 1) for _ in range(dims)] for _ in range(centres)]
    return [[x + rng.gauss(0, 0.25) for x in rng.choice(cs)] for _ in range(n)]


def build(vectors, dist=cosine):
    brute, hnsw = BruteForce(), HNSW(m=16, ef_build=100)
    for i, v in enumerate(vectors, 1):
        item = VectorItem(i, "", "", v)
        brute.insert(item)
        hnsw.insert(item, dist)
    return brute, hnsw


def recall(brute, hnsw, queries, dist=cosine, k=10):
    hits = 0
    for q in queries:
        want = {i for _, i in brute.knn(q, k, dist)}
        hits += len(want & {i for _, i in hnsw.knn(q, k, 50, dist)})
    return hits / (k * len(queries))


def test_recall_on_clustered_data():
    """Fails if neighbor selection goes back to 'nearest M only', which
    splits clustered data into unreachable islands."""
    data = clustered(3000)
    brute, hnsw = build(data[:-50])
    assert recall(brute, hnsw, data[-50:]) >= 0.95


def test_recall_survives_deleting_a_third_of_the_index():
    data = clustered(1500)
    brute, hnsw = build(data[:-40])
    for item_id in random.Random(1).sample(range(1, len(data) - 39), 500):
        brute.remove(item_id)
        hnsw.remove(item_id, cosine)
    assert len(hnsw) == len(brute.items)
    assert recall(brute, hnsw, data[-40:]) >= 0.95


def test_removing_everything_leaves_a_usable_index():
    _, hnsw = build(clustered(50))
    for item_id in range(1, 51):
        hnsw.remove(item_id, cosine)
    assert hnsw.knn([0.0] * 8, 5, 50, cosine) == []
    hnsw.insert(VectorItem(99, "", "", [1.0] * 8), cosine)
    assert hnsw.knn([1.0] * 8, 1, 50, cosine)[0][1] == 99


@pytest.mark.parametrize("dist", [cosine, euclidean])
def test_kdtree_is_exact(dist):
    rng = random.Random(11)
    data = [[rng.uniform(-5, 5) for _ in range(6)] for _ in range(400)] + [[0.0] * 6]
    brute, tree = BruteForce(), KDTree(6)
    for i, v in enumerate(data, 1):
        brute.insert(VectorItem(i, "", "", v))
        tree.insert(VectorItem(i, "", "", v))
    for _ in range(40):
        q = [rng.uniform(-5, 5) for _ in range(6)]
        want = [d for d, _ in brute.knn(q, 7, dist)]
        got = [d for d, _ in tree.knn(q, 7, dist)]
        assert got == pytest.approx(want, abs=1e-9)


def test_wrong_dimensions_are_rejected():
    db = VectorDB(dims=4)
    with pytest.raises(ValueError):
        db.insert("short", "cat", [1, 2], get_dist_fn("cosine"))
    with pytest.raises(ValueError):
        db.search([1, 2], k=1, metric="cosine", algo="hnsw")


@pytest.fixture
def client():
    return server.app.test_client()


def test_api_search_insert_delete(client):
    vec = [0.5] * 16
    new_id = client.post("/insert", json={"metadata": "m", "category": "cs", "embedding": vec}).get_json()["id"]
    res = client.get("/search?v=" + ",".join(map(str, vec)) + "&k=1&algo=bruteforce").get_json()
    assert res["results"][0]["id"] == new_id
    assert client.delete(f"/delete/{new_id}").get_json() == {"ok": True}


def test_api_rejects_bad_input(client):
    assert "error" in client.get("/search?v=1,2,3").get_json()
    bad = {"metadata": "m", "embedding": ["x"] * 16}
    assert "error" in client.post("/insert", json=bad).get_json()
    assert client.get("/benchmark?v=" + ",".join(["1"] * 16) + "&k=abc").status_code == 200


def test_rag_pipeline_with_stubbed_model(client, monkeypatch):
    """Runs chunk -> embed -> retrieve -> prompt without needing Ollama."""
    seen = {}
    monkeypatch.setattr(server.ollama, "embed", lambda text: [1.0, 0.0] if "cat" in text else [0.0, 1.0])

    def generate(prompt):
        seen["prompt"] = prompt
        return "stub answer"

    monkeypatch.setattr(server.ollama, "generate", generate)
    client.post("/doc/insert", json={"title": "Cats", "text": "a cat sleeps"})
    client.post("/doc/insert", json={"title": "Rockets", "text": "a rocket flies"})
    body = client.post("/doc/ask", json={"question": "what does a cat do", "k": 2}).get_json()
    assert body["answer"] == "stub answer"
    assert [c["title"] for c in body["contexts"]] == ["Cats"]
    assert "a cat sleeps" in seen["prompt"]
