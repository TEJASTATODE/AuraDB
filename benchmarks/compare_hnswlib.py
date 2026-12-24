"""Runs hnswlib (the reference HNSW library) on the same data, with the same
settings and the same measurements as tools/eval_hnsw, so the two tables can
be compared row by row on the same machine.

Usage:
    python3 benchmarks/compare_hnswlib.py <base.fvecs> <query.fvecs> <groundtruth.ivecs>
"""
import os
import sys
import time

import hnswlib
import numpy as np

M = 16
EF_CONSTRUCTION = 200
K = 10
NUM_QUERIES = 1000
EF_VALUES = [10, 16, 32, 64, 128, 256, 512]


def read_vecs(path, dtype, max_rows=None):
    """Reads .fvecs / .ivecs: each record = int32 dim, then dim values."""
    raw = np.fromfile(path, dtype=np.int32)
    dim = raw[0]
    rows = raw.reshape(-1, dim + 1)[:, 1:]
    if max_rows is not None:
        rows = rows[:max_rows]
    return np.ascontiguousarray(rows.view(dtype) if dtype == np.float32 else rows)


def recall_at_k(found, truth, k):
    hits = sum(len(set(f[:k]) & set(t[:k])) for f, t in zip(found, truth))
    return hits / (len(found) * k)


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    base = read_vecs(sys.argv[1], np.float32)
    queries = read_vecs(sys.argv[2], np.float32, NUM_QUERIES)
    truth = read_vecs(sys.argv[3], np.int32, NUM_QUERIES)
    n, dim = base.shape
    threads = os.cpu_count()
    print(f"Data: {n} base vectors (dim {dim}), {len(queries)} queries, hnswlib {hnswlib.__version__ if hasattr(hnswlib, '__version__') else ''}")

    index = hnswlib.Index(space="l2", dim=dim)
    index.init_index(max_elements=n, M=M, ef_construction=EF_CONSTRUCTION, random_seed=42)
    print(f"Building hnswlib (M={M}, ef_construction={EF_CONSTRUCTION}) with {threads} threads...")
    t0 = time.perf_counter()
    index.add_items(base, np.arange(n), num_threads=threads)
    build_s = time.perf_counter() - t0
    print(f"Built in {build_s:.1f} s ({n / build_s:.0f} vectors/s)\n")

    # Warm-up, like eval_hnsw.
    index.set_ef(64)
    index.knn_query(queries, k=K, num_threads=threads)

    print(f"{'ef':>6}  {'recall@10':>10}  {'QPS 1 thr':>12}  {'QPS all thr':>12}")
    for ef in EF_VALUES:
        index.set_ef(max(ef, K))
        # 1 thread: the whole batch on one thread (the loop runs in C++,
        # so Python overhead is negligible).
        t0 = time.perf_counter()
        labels, _ = index.knn_query(queries, k=K, num_threads=1)
        qps1 = len(queries) / (time.perf_counter() - t0)
        recall = recall_at_k(labels, truth, K)

        # All threads: repeat for at least 0.5 s, like eval_hnsw.
        done, t0 = 0, time.perf_counter()
        while True:
            index.knn_query(queries, k=K, num_threads=threads)
            done += len(queries)
            if time.perf_counter() - t0 >= 0.5:
                break
        qps_all = done / (time.perf_counter() - t0)
        print(f"{ef:>6}  {recall:>10.4f}  {qps1:>12.0f}  {qps_all:>12.0f}")
    print(f"\n(QPS all thr uses {threads} threads)")


if __name__ == "__main__":
    main()