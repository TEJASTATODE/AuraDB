# AuraDB benchmarks

All numbers below were measured on one laptop. They show where AuraDB stands;
they are not a universal ranking. Run the commands below on your own hardware.

**Machine:** Intel Core i5-13450HX (10 cores / 16 threads, AVX2 + FMA, no
AVX-512), 16 GB RAM, Windows 11 + WSL2 (Ubuntu 24.04), GCC, Release build,
**no** `-march=native` (AVX2 is chosen at runtime).

**Dataset:** [SIFT1M](http://corpus-texmex.irisa.fr/): 1,000,000 base vectors
× 128 dimensions, 10,000 queries, exact ground truth. Recall is recall@10.

## Exact search (FlatIndex), 1M vectors

| Kernel | Time per query | Speed-up |
|---|---|---|
| Scalar | 59.4 ms | 1.0× |
| AVX2 + FMA (4 accumulators) | 31.4 ms | **1.9×** |
| AVX2, 16 threads (batch) | 177.9 queries/s | |

## HNSW (M = 16, ef_construction = 200)

| Metric | Result |
|---|---|
| Build, 1M vectors, 16 threads | about 46–53 s |
| Recall@10 at ef = 128 | **0.9875** |
| Latency at ef = 128 (1 thread) | about **0.20 ms** |
| Throughput at ef = 128 (16 threads) | about **27,000 queries/s** |

### Compared with hnswlib

[hnswlib](https://github.com/nmslib/hnswlib) is the reference HNSW library
used inside many vector databases. It was built natively on the same machine
with the same parameters and dataset (`benchmarks/compare_hnswlib.py`).

| | Recall@10 | Throughput |
|---|---|---|
| hnswlib | baseline | baseline |
| AuraDB | within 0.2% | **about 15–20% higher** |

Where the difference comes from: a contiguous, 64-byte-aligned vector layout;
a flat layer-0 link array; AVX2 kernels with runtime dispatch; prefetching the
next neighbour's vector; and an epoch-based visited list.

## Persistence (1M-vector index)

| Operation | Time |
|---|---|
| Save (format v2, crash-safe) | 4.13 s |
| Load, format v1 (stream, copies everything) | 2.24 s |
| **Open, format v2/v3 (memory-mapped, structure checks)** | **0.207 s** |
| Open, memory-mapped + full CRC verification | 1.64 s |
| Memory after open | 198 MiB heap + 627 MiB mapped from the file |

## SQ8 compression

| | Vector bytes per 1M × 128 |
|---|---|
| float32 | 488 MiB |
| SQ8 codes | **122 MiB (4× less)** |

Recall cost with exact re-ranking: about 0.1–0.2 points (unit tests, clustered
data). To measure it on SIFT1M:

```bash
./build/eval_hnsw data/sift_base.fvecs data/sift_query.fvecs data/sift_groundtruth.ivecs \
    all 1000 16 200 0 sift_sq8.aidx 1
```

## Self-tuning search

Test: 6,000 clustered vectors in 3 segments, with queries deliberately unlike
the stored data (from other clusters), at `target_recall = 0.95`:

| | Measured recall |
|---|---|
| Before learning (curves from the data's own vectors) | 0.884 |
| After 32 real queries (curves re-measured on them) | **0.969** |

## Reproduce

```bash
# data: download SIFT1M into data/ (sift_base.fvecs, sift_query.fvecs, sift_groundtruth.ivecs)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build

./build/eval_sift data/sift_base.fvecs data/sift_query.fvecs data/sift_groundtruth.ivecs      # exact search
./build/eval_hnsw data/sift_base.fvecs data/sift_query.fvecs data/sift_groundtruth.ivecs \
    all 1000 16 200 0 sift.aidx                                                              # HNSW build + save
./build/eval_hnsw data/sift_base.fvecs data/sift_query.fvecs data/sift_groundtruth.ivecs \
    all 1000 16 200 0 sift.aidx                                                              # 2nd run: open from file
python benchmarks/compare_hnswlib.py                                                         # versus hnswlib
```

Honest caveats: one machine, one dataset, WSL2 rather than bare Linux. A
standard [ann-benchmarks](https://github.com/erikbern/ann-benchmarks) run is
the right next step before any broad claim.
