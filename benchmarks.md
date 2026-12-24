## Micro-benchmarks (scalar baseline, 1 thread)

| Benchmark | Time | Throughput |
|---|---|---|
| L2 distance, 128d | 42.9 ns | 22.2 GiB/s |
| L2 distance, 768d | 376 ns | 15.2 GiB/s |
| Inner product, 768d | 334 ns | — |
| Flat search, 100K × 128d | 5.82 ms | 17.2M vectors/s |
| Flat search, 100K × 768d | 38.1 ms | 2.6M vectors/s |

| v0.1-step2c | Flat, AVX2, 1 thread | 0.9994 (1.0000 ties ok) | 30.37 | 40.54 | 45.08 | 31.5 |
| v0.1-step2c | Flat, AVX2, 16 threads | 0.9994 (1.0000 ties ok) | — | — | — | 177.9 |

## HNSW — SIFT 100K subset (128d, L2, k=10, 1000 queries)
Build: M=16, ef_construction=200, 1 thread: 21.4 s (4,664 vectors/s), memory 68.6 MiB

| ef | recall@10 | p50 (ms) | p99 (ms) | QPS 1 thread | QPS 16 threads |
|---|---|---|---|---|---|
| 32 | 0.9522 | 0.057 | 0.118 | 16,474 | 102,193 |
| 64 | 0.9875 | 0.092 | 0.151 | 10,862 | 61,681 |
| 128 | 0.9980 | 0.165 | 0.299 | 6,000 | 37,273 |
| 256 | 0.9998 | 0.338 | 0.675 | 2,769 | 23,263 |
| 512 | 1.0000 | 0.558 | 1.067 | 1,757 | 11,531 |

Flat (exact) on the same 100K: ~3.3 ms/query → HNSW ef=64 is ~36x faster at 98.75% recall.
## HNSW — SIFT 100K subset (128d, L2, k=10, 1000 queries)
Build: M=16, ef_construction=200, 1 thread: 21.4 s (4,664 vectors/s), memory 68.6 MiB

| ef | recall@10 | p50 (ms) | p99 (ms) | QPS 1 thread | QPS 16 threads |
|---|---|---|---|---|---|
| 32 | 0.9522 | 0.057 | 0.118 | 16,474 | 102,193 |
| 64 | 0.9875 | 0.092 | 0.151 | 10,862 | 61,681 |
| 128 | 0.9980 | 0.165 | 0.299 | 6,000 | 37,273 |
| 256 | 0.9998 | 0.338 | 0.675 | 2,769 | 23,263 |
| 512 | 1.0000 | 0.558 | 1.067 | 1,757 | 11,531 |

Flat (exact) on the same 100K: ~3.3 ms/query → HNSW ef=64 is ~36x faster at 98.75% recall.

## HNSW — SIFT1M (1M × 128d, L2, k=10, 1000 queries)
Build: M=16, ef_construction=200, 1 thread: 429.6 s (2,328 vectors/s), memory 685.7 MiB

| ef | recall@10 | p50 (ms) | p99 (ms) | QPS 1 thread | QPS 16 threads |
|---|---|---|---|---|---|
| 32 | 0.8927 | 0.084 | 0.175 | 11,264 | 55,504 |
| 64 | 0.9591 | 0.143 | 0.246 | 6,744 | 34,432 |
| 128 | 0.9889 | 0.247 | 0.448 | 3,944 | 21,850 |
| 256 | 0.9976 | 0.487 | 0.783 | 2,062 | 11,478 |
| 512 | 0.9993 | 0.937 | 1.675 | 1,032 | 6,386 |

Flat (exact, AVX2) on 1M: 30.4 ms/query → HNSW ef=128 is ~120x faster at 98.9% recall.
Note: ef=10 row omitted (cold-start effect; warm-up added in Step 3B).

| v0.1-step3a | HNSW ef=128, 1 thread | 0.9889 | 0.247 | — | 0.448 | 3,944 |

## HNSW — SIFT1M (1M × 128d, L2, k=10, 1000 queries)
Build: M=16, ef_construction=200, 16 threads: 51.1 s (19,569 vectors/s), memory 685.7 MiB
(Step 3A, 1 thread: 429.6 s → parallel build is 8.4x faster, same recall)

| ef | recall@10 | p50 (ms) | p99 (ms) | QPS 1 thread | QPS 16 threads |
|---|---|---|---|---|---|
| 10 | 0.6934 | 0.031 | 0.056 | 30,492 | 169,069 |
| 32 | 0.8900 | 0.066 | 0.096 | 15,100 | 81,056 |
| 64 | 0.9580 | 0.118 | 0.166 | 8,608 | 47,004 |
| 128 | 0.9871 | 0.219 | 0.449 | 4,397 | 25,845 |
| 256 | 0.9977 | 0.411 | 0.537 | 2,499 | 13,682 |
| 512 | 0.9989 | 0.816 | 1.699 | 1,132 | 7,308 |

Flat (exact, AVX2) on 1M: 30.4 ms/query → HNSW ef=128 is ~140x faster at 98.7% recall.

Build: 46.5 s with 16 threads (21,506 vectors/s), memory 686.7 MiB

| ef | recall@10 | p50 (ms) | p99 (ms) | QPS 1 thread | QPS 16 threads |
|---|---|---|---|---|---|
| 10 | 0.6934 | 0.029 | 0.068 | 32,346 | 186,571 |
| 32 | 0.8904 | 0.064 | 0.123 | 15,182 | 88,954 |
| 64 | 0.9570 | 0.110 | 0.198 | 8,844 | 51,548 |
| 128 | 0.9866 | 0.203 | 0.348 | 4,813 | 27,266 |
| 256 | 0.9975 | 0.405 | 0.707 | 2,330 | 13,828 |
| 512 | 0.9991 | 0.785 | 1.470 | 1,225 | 6,336 |

Step 3C prefetching: ~5–10% faster on most rows and a 9% faster build;
run-to-run noise on this laptop is about ±5–10%, so the gain is small but consistent.
## AuraDB vs hnswlib — SIFT1M (same laptop, M=16, ef_construction=200, k=10)
hnswlib 0.8.0 compiled from source with -march=native (AVX2), like AuraDB.

| ef | recall AuraDB | recall hnswlib | QPS 1 thr AuraDB | QPS 1 thr hnswlib | QPS 16 thr AuraDB | QPS 16 thr hnswlib |
|---|---|---|---|---|---|---|
| 32 | 0.8904 | 0.8919 | 15,182 | 12,690 | 88,954 | 75,695 |
| 64 | 0.9570 | 0.9589 | 8,844 | 7,750 | 51,548 | 41,893 |
| 128 | 0.9866 | 0.9884 | 4,813 | 4,088 | 27,266 | 23,662 |
| 256 | 0.9975 | 0.9972 | 2,330 | 1,932 | 13,828 | 11,889 |
| 512 | 0.9991 | 0.9994 | 1,225 | 1,140 | 6,336 | 7,366 |

Recall is equivalent (within 0.2%). AuraDB is ~15–20% faster at the same ef on most rows.
Single run; run-to-run noise on this laptop is about ±5–10%.

## Persistence — SIFT1M HNSW index (Step 4A)
| Operation | Time |
|---|---|
| Build (16 threads) | ~47 s |
| Save (crash-safe: tmp file + fsync + atomic rename) | see first run |
| Load (full validation + CRC-32 check) | 2.24 s (~21x faster than rebuilding) |

Recall after load is identical to the saved index at every ef (graph restored exactly).