# AuraDB

**A self-tuning vector database: you set the accuracy you want, not index parameters.**
Fast and light enough for a laptop, durable enough to trust. Written from scratch in modern C++.

[![CI](https://github.com/TEJASTATODE/AuraDB/actions/workflows/ci.yml/badge.svg)](https://github.com/TEJASTATODE/AuraDB/actions/workflows/ci.yml)

```python
import auradb

db = auradb.Database("./products", dim=384, metric="cosine")
db.add(1, embedding, {"category": "shoes", "price": 49})

db.search(query, k=10)                                   # tunes itself to 95% recall
db.search(query, k=10, target_recall=0.99)               # ask for more accuracy
db.search(query, k=10, filter={"price": {"$lt": 100}})   # with metadata filters
```

## Why AuraDB

- **Self-tuning accuracy.** Most vector databases ask you to tune graph
  parameters (`ef`) that trade speed for accuracy. AuraDB measures each part of
  its index against exact search, **learns from your real queries**, and picks
  the cheapest setting that meets your `target_recall`.
- **Fast.** Hand-written AVX2 kernels and a cache-friendly HNSW graph: recall
  0.9875 at about 0.2 ms per query on 1M SIFT vectors, about 15–20% more queries
  per second than hnswlib on the same laptop ([benchmarks](BENCHMARKS.md)).
- **Light.** SQ8 compression stores vectors in 4× less memory, with exact
  re-ranking. Index files are memory-mapped: a 1M-vector index opens in 0.2 s.
- **Durable.** A write-ahead log is fsynced before every acknowledged write.
  It survives `kill -9` at any moment (tested), and files are checksummed.
- **Searches never wait.** Immutable segments mean searches run lock-free
  while you write, and background compaction cleans up deleted vectors.
- **Smart filters.** It decides by itself between checking matches exactly and
  a filtered graph search, so selective filters never miss results.
- **Three ways to use it:** a Python package, a REST server, or Docker.

## Quick start

### Python

```bash
pip install aura-tej
```

```python
import numpy as np
import auradb

db = auradb.Database("./mydb", dim=384)
db.add(1, np.random.rand(384).astype("float32"), {"source": "handbook"})
print(db.search(np.random.rand(384).astype("float32"), k=5))  # target_recall 0.95 by default
```

The package is `aura-tej` on PyPI; the module you import is `auradb`. Ready-made wheels: Linux x86_64 and arm64, Python 3.9 to 3.13. Elsewhere (macOS) pip builds from source, which needs a C++20 compiler and CMake. On Windows, use WSL.

From a clone:

```bash
git clone https://github.com/TEJASTATODE/AuraDB && cd AuraDB
python3 -m venv .venv && source .venv/bin/activate
pip install .
python examples/quickstart.py
```

### HTTP server

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
./build/aura_server --port 8080 --data-dir ./data
```

```bash
curl -X PUT  localhost:8080/collections/docs -d '{"dim": 3, "metric": "cosine"}'
curl -X POST localhost:8080/collections/docs/vectors \
     -d '{"vectors": [{"id": 1, "values": [1, 0, 0], "metadata": {"lang": "en"}}]}'
curl -X POST localhost:8080/collections/docs/search \
     -d '{"vector": [1, 0.1, 0], "k": 5, "target_recall": 0.95, "filter": {"lang": "en"}}'
```

### Docker

```bash
docker build -t auradb .
docker run -d -p 8080:8080 -v auradb-data:/data --name auradb auradb
curl localhost:8080/health
```

## Demo: semantic search over your documents (RAG)

```bash
pip install fastembed                                   # small CPU embedding model
python examples/rag/rag.py ingest README.md ARCHITECTURE.md BENCHMARKS.md
python examples/rag/rag.py ask "how does AuraDB survive a crash?"
python examples/rag/rag.py serve                        # web page on http://localhost:8000
```

It finds the passages an LLM needs to answer a question (`--prompt` prints a
ready-to-send prompt). No model download possible? Add `--embedder hash` for an
offline toy embedder.

## API at a glance

| Python | HTTP | What it does |
|---|---|---|
| `Database(path, dim, metric)` | `PUT /collections/{name}` | open or create (`l2`, `ip`, `cosine`) |
| `add(id, vector, metadata)` | `POST /collections/{name}/vectors` | add vectors (batched: one fsync) |
| `add_batch(ids, vectors, metadata)` | same | many vectors at once |
| `search(q, k, target_recall / ef, filter)` | `POST /collections/{name}/search` | nearest neighbours |
| `remove(id)` | `DELETE /collections/{name}/vectors/{id}` | delete |
| `get_metadata(id)` | `GET /collections/{name}/vectors/{id}` | read metadata |
| `tuning_report(target)` | `GET /collections/{name}/tuning` | what self-tuning chose |
| `checkpoint()`, `compact()` | `POST .../checkpoint`, `.../compact` | maintenance (also automatic) |

**Filters** use the MongoDB style: `{"category": "shoes"}`,
`{"price": {"$gte": 10, "$lt": 50}}`, `{"color": {"$in": ["red", "blue"]}}`,
`{"$or": [...]}`, `{"$not": {...}}`, `{"field": {"$exists": true}}`.

## How it works

```
add() → WAL (fsync) → active segment (HNSW in RAM)
                         │ full → compress (SQ8) → seg_N.aidx (mmap) → MANIFEST
search() → every segment in parallel (sealed ones lock-free) → merge top-k
background: compaction merges segments, drops deleted vectors
open(): MANIFEST → map segments → delete leftovers → replay WAL
```

Read [ARCHITECTURE.md](ARCHITECTURE.md) for the full design: file formats,
crash safety, concurrency, compression, filters and self-tuning.

## Build and test

Requirements: Linux, a C++20 compiler (GCC 12+ or Clang 15+), CMake 3.20+,
Ninja, GoogleTest and Google Benchmark (`sudo apt install build-essential cmake
ninja-build libgtest-dev libbenchmark-dev`).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
ctest --test-dir build                                  # 135 C++ tests
pip install . pytest && pytest tests/python             # Python tests

cmake -S . -B build-asan -G Ninja -DAURA_SANITIZE=ON && cmake --build build-asan
./build-asan/aura_tests                                 # AddressSanitizer + UBSan
cmake -S . -B build-tsan -G Ninja -DAURA_TSAN=ON && cmake --build build-tsan
./build-tsan/aura_tests                                 # ThreadSanitizer
```

## Project layout

```
include/aura/   public headers           src/        engine (C++20)
server/         HTTP server              python/     Python bindings (pybind11)
tests/          C++ + Python tests       tools/      SIFT evaluation tools
examples/       quickstart + RAG demo    benchmarks/ micro-benchmarks, hnswlib comparison
```

## Status and roadmap

v0.1: single node, fully working and tested. Next:

- [ ] ann-benchmarks submission
- [x] PyPI wheels (`pip install aura-tej`)
- [ ] API keys and TLS for the server
- [ ] snapshots and backups
- [ ] 4-bit quantization and a self-tuning memory budget
- [ ] replication

## License

MIT. See [LICENSE](LICENSE).
