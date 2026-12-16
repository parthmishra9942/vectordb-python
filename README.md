# VectorDB in Python

[![tests](https://github.com/parthmishra9942/vectordb-python/actions/workflows/ci.yml/badge.svg)](https://github.com/parthmishra9942/vectordb-python/actions/workflows/ci.yml)

An in-memory vector database with three search indexes written from scratch
(HNSW, KD-tree, brute force), a small REST API, a web page to explore it, and a
retrieval-augmented question answering flow over a local model through Ollama.
No NumPy and no vector search library: the only dependencies are Flask and
requests.

![The web page running a search](media/demo.gif)

## Results

At 20,000 clustered vectors, HNSW went from finding **57% of the true top 10 to
100%**, while queries and index builds got about twice as fast.

| 20,000 vectors, 16 dims | Before | After |
|---|---:|---:|
| Recall@10 | 0.570 | 1.000 |
| HNSW query (median) | 1.16 ms | 0.54 ms |
| Brute force query (median) | 59.2 ms | 16.1 ms |
| Index build | 85 s | 41 s |

**Why recall was low.** Each new node was linked only to its nearest
neighbours. In clustered data those are all in the same cluster, so the graph
split into islands and whole regions could not be reached. Raising `ef` did not
help. The fix is the neighbour-selection heuristic from the HNSW paper
(Algorithm 4), which keeps a link only if it points somewhere the already chosen
links do not. **Why it got faster:** the distance functions now use `math.dist`,
`math.hypot` and `math.sumprod`, which run in C.

Other fixes, each with a test:

- The KD-tree returned wrong neighbours for cosine distance, because its pruning
  rule only holds for Euclidean and Manhattan. It now searches unit vectors.
- Deleting a vector now re-links its neighbours, so recall holds after deletes.
- Wrong-sized vectors are rejected instead of being silently truncated.
- The server listens on localhost only by default, since it has no authentication.

## Benchmarks

Recall is measured against exact brute force over 100 queries, `k=10`, `ef=50`,
cosine distance, `M=16`, `ef_construction=200`. Single thread, CPython 3.12 on
Windows, on a laptop. Data is synthetic and seeded, so your timings will differ
but recall should not.

| Data | Vectors | Dims | Build | Brute force | HNSW | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| clustered | 1,000 | 16 | 1.5 s | 0.69 ms | 0.27 ms | 1.000 |
| clustered | 5,000 | 16 | 9.3 s | 3.73 ms | 0.25 ms | 1.000 |
| clustered | 20,000 | 16 | 41 s | 16.1 ms | 0.54 ms | 1.000 |
| clustered | 50,000 | 16 | 126 s | 43.6 ms | 0.91 ms | 1.000 |
| uniform | 20,000 | 16 | 77 s | 18.1 ms | 1.30 ms | 0.997 |
| clustered | 5,000 | 128 | 38 s | 15.7 ms | 0.91 ms | 1.000 |
| clustered | 2,000 | 768 | 66 s | 33.0 ms | 5.11 ms | 1.000 |

```bash
python benchmarks/benchmark.py
```

## Run it

```bash
git clone https://github.com/parthmishra9942/vectordb-python.git
cd vectordb-python
pip install -r requirements.txt
python app.py            # http://localhost:8080
```

The question answering tab needs [Ollama](https://ollama.com) with
`nomic-embed-text` and `llama3.2` pulled. Everything else works without it.

## Use it from Python

```python
from vectordb import VectorDB, get_dist_fn

db = VectorDB(dims=4)
db.insert("binary search tree", "cs", [0.9, 0.1, 0.0, 0.0], get_dist_fn("cosine"))
db.insert("wood-fired pizza", "food", [0.0, 0.0, 0.9, 0.1], get_dist_fn("cosine"))

result = db.search([0.8, 0.2, 0.0, 0.0], k=1, metric="cosine", algo="hnsw")
print(result.hits[0].metadata, result.hits[0].distance)
```

## API

| Method and path | Purpose |
|---|---|
| `GET /search?v=…&k=&metric=&algo=` | Nearest neighbours (`hnsw`, `kdtree`, `bruteforce`) |
| `GET /benchmark?v=…` | Time all three indexes on one query |
| `POST /insert`, `DELETE /delete/<id>` | Add or remove a demo vector |
| `GET /items`, `/stats`, `/status`, `/hnsw-info` | Inspect the store and graph |
| `POST /doc/insert` | Chunk a document, embed it, index it |
| `POST /doc/search`, `/doc/ask` | Retrieve chunks, or answer from them |

## Limits

- Everything lives in memory; nothing is saved to disk.
- Pure Python: building a large or high-dimensional index is slow.
- The demo HNSW graph is built with cosine distance, so searching it with another
  metric is more approximate.

## Credits

This began as a Python port of a C++ vector database tutorial project by
PadhoWithPratyush, including its demo data and web page. The fixes, benchmarks
and most of the tests above were added afterwards.

Parth Mishra · [GitHub](https://github.com/parthmishra9942) ·
[Portfolio](https://parthh.runs-on.dev) ·
[LinkedIn](https://linkedin.com/in/parth-mishra-cse) · MIT licence
