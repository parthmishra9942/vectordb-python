"""Measure build time, query latency and recall@10 against exact brute force.

    python benchmarks/benchmark.py                    # default matrix
    python benchmarks/benchmark.py --sizes 1000 --dims 16

Data is synthetic and seeded. "clustered" draws points around 50 random
centres (closer to how real embeddings group); "uniform" has no structure
and is the harder case for any index.
"""

import argparse
import json
import os
import platform
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vectordb import BruteForce, HNSW, VectorItem, cosine  # noqa: E402


def make_data(kind, n, dims, n_queries, seed=7):
    rng = random.Random(seed)
    centres = [[rng.gauss(0, 1) for _ in range(dims)] for _ in range(50)]

    def point():
        if kind == "uniform":
            return [rng.uniform(-1, 1) for _ in range(dims)]
        return [x + rng.gauss(0, 0.25) for x in rng.choice(centres)]

    return [point() for _ in range(n)], [point() for _ in range(n_queries)]


def run(kind, n, dims, n_queries=100, k=10, efs=(50, 200)):
    data, queries = make_data(kind, n, dims, n_queries)
    brute, hnsw = BruteForce(), HNSW(m=16, ef_build=200)
    items = [VectorItem(i + 1, "", "", v) for i, v in enumerate(data)]
    for it in items:
        brute.insert(it)
    t0 = time.perf_counter()
    for it in items:
        hnsw.insert(it, cosine)
    build = time.perf_counter() - t0

    truth, bf_ms = [], []
    for q in queries:
        t = time.perf_counter()
        res = brute.knn(q, k, cosine)
        bf_ms.append((time.perf_counter() - t) * 1000)
        truth.append({i for _, i in res})

    rows = []
    for ef in efs:
        ms, hit = [], 0
        for q, want in zip(queries, truth):
            t = time.perf_counter()
            res = hnsw.knn(q, k, ef, cosine)
            ms.append((time.perf_counter() - t) * 1000)
            hit += len(want & {i for _, i in res})
        rows.append({
            "data": kind, "n": n, "dims": dims, "ef": ef,
            "build_s": round(build, 1),
            "brute_ms": round(statistics.median(bf_ms), 2),
            "hnsw_ms": round(statistics.median(ms), 2),
            "recall_at_10": round(hit / (k * len(queries)), 4),
        })
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+")
    p.add_argument("--dims", type=int, default=16)
    p.add_argument("--kinds", nargs="+", default=["clustered", "uniform"])
    p.add_argument("--out", help="write results as JSON")
    a = p.parse_args()

    matrix = ([(kind, n, a.dims) for kind in a.kinds for n in a.sizes] if a.sizes else
              [("clustered", 1000, 16), ("clustered", 5000, 16), ("clustered", 20000, 16),
               ("uniform", 5000, 16), ("clustered", 5000, 128), ("clustered", 2000, 768)])
    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    print("data       n      dims  ef   build_s  brute_ms  hnsw_ms  recall@10")
    results = []
    for kind, n, dims in matrix:
        for r in run(kind, n, dims):
            results.append(r)
            print(f"{r['data']:<10} {r['n']:<6} {r['dims']:<5} {r['ef']:<4} {r['build_s']:<8} "
                  f"{r['brute_ms']:<9} {r['hnsw_ms']:<8} {r['recall_at_10']:.3f}", flush=True)
            if a.out:
                with open(a.out, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
