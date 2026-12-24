# AuraDB architecture

This document explains how AuraDB works and **why** it is built this way.
Read it top to bottom: each layer builds on the one before.

- [1. The big picture](#1-the-big-picture)
- [2. Engine core](#2-engine-core)
- [3. The HNSW index](#3-the-hnsw-index)
- [4. Files on disk](#4-files-on-disk)
- [5. Durability: the write-ahead log](#5-durability-the-write-ahead-log)
- [6. Segments, sealing and compaction](#6-segments-sealing-and-compaction)
- [7. Compression (SQ8)](#7-compression-sq8)
- [8. Metadata filters](#8-metadata-filters)
- [9. Self-tuning search](#9-self-tuning-search)
- [10. Concurrency](#10-concurrency)
- [11. Interfaces: C++, Python, HTTP](#11-interfaces-c-python-http)
- [12. Guarantees and limits](#12-guarantees-and-limits)
- [13. Testing](#13-testing)

---

## 1. The big picture

```mermaid
flowchart TB
    Client["C++ / Python / HTTP client"] --> API["Database API<br/>add, remove, search, checkpoint, compact"]
    API -->|"1. log first"| WAL["WAL (wal.log)<br/>fsync before acknowledging"]
    API -->|"2. then apply"| Active["Active segment<br/>small HNSW in RAM"]
    API -->|search| Fan["Search fan-out<br/>all segments, merge top-k"]
    Fan --> Active
    Fan --> Sealed["Sealed segments seg_N.aidx<br/>read-only, SQ8, memory-mapped"]
    Active -->|"seal when full"| Sealed
    Sealed --> Manifest["MANIFEST<br/>which files count + deleted ids"]
    Compact["Background compaction"] -->|"merge, drop deleted"| Sealed
```

A collection is one directory:

| File | What it holds |
|---|---|
| `MANIFEST` | The list of segment files that are part of the database, and the deleted ids. Written atomically. |
| `seg_N.aidx` | A sealed segment: an HNSW index with its vectors and SQ8 codes (file format v3). |
| `seg_N.meta` | The metadata of that segment's vectors. |
| `wal.log` | Every add and remove since the last seal. |

Two ideas carry the whole design:

1. **Log first, apply second.** A write is safe once it is in the fsynced WAL,
   so a crash at any moment loses nothing that was acknowledged.
2. **Immutable segments.** Data that is sealed never changes. Readers need no
   locks for it, files can be memory-mapped, and compaction can rebuild them
   on the side and swap them in atomically.

These are the same ideas used by LSM-tree databases (LevelDB, RocksDB) and by
production vector databases. AuraDB applies them to an approximate nearest
neighbour (ANN) index.

## 2. Engine core

**VectorStore** (`vector_store.hpp`) keeps all vectors in **one contiguous,
64-byte-aligned block**: row *i* starts at `base + i * padded_dim`. Each row
is padded to a multiple of 16 floats with zeros, so SIMD loops never need a
tail case and every row starts on a cache-line boundary. Ids are mapped to
dense internal indices (`InternalId`, 32-bit), and graph links use those, not
the 64-bit user ids, to halve their memory.

**Distances** (`distance.hpp`) follow one convention: **smaller = closer**.

| Metric | Computed as |
|---|---|
| L2 | squared Euclidean distance (no square root: same order, less work) |
| Inner product | `-dot(a, b)` |
| Cosine | `1 - dot(a, b)` on vectors normalized when stored |

**SIMD with runtime dispatch.** `distance_avx2.cpp` holds AVX2+FMA kernels
with four independent accumulators (to hide FMA latency). The binary is *not*
compiled with `-march=native`. At startup AuraDB checks the CPU and picks the
AVX2 or the scalar kernels, so one binary or Docker image runs on any x86-64
machine. Measured: 59.4 → 31.4 ms per exact 1M-vector query.

**TopK** is a bounded max-heap, and **ThreadPool** gives `parallel_for` for
batch search and index builds.

## 3. The HNSW index

HNSW (Hierarchical Navigable Small World, Malkov and Yashunin) is a graph:
each vector is linked to nearby vectors. A few vectors also exist on higher,
sparser layers that act like highways:

```
layer 2:  A ─────────────── B                  few nodes, long jumps
layer 1:  A ──── C ──── B ──── D
layer 0:  A─E─C─F─G─B─H─D─I ...                every node, short precise steps
```

A search starts at the top, greedily walks toward the query, drops a layer and
repeats. On layer 0 it keeps the `ef` best candidates it has seen. It visits a
tiny fraction of the nodes, so it is fast and **approximate**: a larger `ef`
gives higher recall but a slower search.

Implementation choices (`hnsw_index.hpp/.cpp`):

- **Layer 0 is one flat array** of fixed-size blocks `[count, link0..link(2M-1)]`,
  so walking the graph touches predictable memory. Upper layers (on about 1/M
  of nodes) are stored separately.
- **Neighbour selection heuristic.** A new node keeps a candidate only if it
  is closer to the node than to every neighbour already chosen. Links then
  point in different directions, and the graph can reach other clusters.
- **VisitedList with epochs.** It doesn't clear a "visited" array per search;
  it increments a number. It is thread-local and reused.
- **Prefetching.** While computing one distance, it asks the CPU to start
  loading the next neighbour's vector.
- **Parallel build.** Phase 1 stores every vector single-threaded (no array
  grows afterwards). Phase 2 links nodes on all cores, with one mutex per node,
  so threads only wait when they touch the same node. A global mutex guards
  only the entry point. A race found here (a node linking to itself) was fixed
  by filtering the node out of its own candidates.
- **Tombstones.** `remove()` marks a node deleted. Searches still walk through
  it, so the graph stays connected, but never return it.

Measured on SIFT1M (1M × 128, i5-13450HX): recall@10 0.9875 at about
0.2 ms/query, about 27K queries/s on 16 threads, 15–20% more QPS than hnswlib
at the same recall. See [BENCHMARKS.md](BENCHMARKS.md).

## 4. Files on disk

`HnswIndex::save` writes **format v3**:

```
HEADER   magic "AURAHNSW", version, metric, dim, sizes, entry point,
         and the offset of every section below
IDS      count × u64                     ┐
VECTORS  count × padded_dim × f32        │ each section starts on a
LEVELS, DELETED flags                    │ 64-byte boundary, so it can
LEVEL 0  count × (2M+1) × u32            │ be used in place from mmap
UPPER    links of upper layers           │
SQ8      min, scale, codes (if compressed) ┘
TRAILER  CRC-32 of everything | "AURAEND"
```

- **Crash-safe save:** write `path.tmp`, fsync, atomic `rename`, then fsync
  the directory. A crash leaves either the old file or the new one, never half.
- **Zero-copy open:** vectors, layer-0 links and SQ8 codes are used directly
  from the memory-mapped file (`MAP_PRIVATE`). Opening a 1M index takes about
  0.2 s, and pages load lazily on first use.
- **Validation:** every offset is recomputed and compared, every layer-0 link
  is range-checked, and (optionally) the CRC is verified. A damaged file is
  rejected with an error and never read out of bounds.
- Formats v1 (stream) and v2 (no SQ8) still load.

## 5. Durability: the write-ahead log

Every write is first appended to `wal.log` as a record:

```
[u32 size][u32 crc32][payload: op | id | dim | floats | (metadata)]
```

Then it is fsynced (`fdatasync`) **before** `add()` returns. Only then is the
vector inserted into memory. With `sync_every_write = false` you trade this
for speed and call `sync()` yourself. Batches (`add_batch`, HTTP requests)
use one fsync for the whole batch.

**Recovery on open** reads records until the first bad size or CRC: that is a
*torn tail*, a record cut off by the crash, which was never acknowledged. It
is truncated, and everything before it is replayed. Replay is **idempotent**
(an id already present is skipped), which matters when a crash happens
between "segment committed" and "WAL emptied".

Verified by a test that `fork()`s a writer, `kill -9`s it at a random moment,
reopens, and checks that every acknowledged id is present.

## 6. Segments, sealing and compaction

One giant mutable index would make writes block searches, and every change
would rewrite one huge file. So data is split into segments:

- **Active segment:** a small HNSW in RAM that receives new vectors.
- **Sealing:** when the active segment reaches `seal_threshold` (100,000 by
  default), or on `checkpoint()`, it is compressed (SQ8), saved as
  `seg_N.aidx` plus `seg_N.meta`, and loaded back memory-mapped. Then the
  **MANIFEST** is rewritten (atomically) to include it, and only then is the
  WAL emptied.
- **The MANIFEST is the source of truth.** On open, any file it doesn't list
  is a leftover of an interrupted seal or compaction and is deleted. That makes
  every multi-file operation atomic: it "happens" at the instant the MANIFEST
  rename completes.

```mermaid
sequenceDiagram
    participant W as Writer
    participant A as Active segment
    participant D as Disk
    W->>D: append to WAL, fsync
    W->>A: insert
    Note over A: full?
    A->>D: save seg_N.aidx + seg_N.meta (tmp, fsync, rename)
    A->>D: write MANIFEST listing seg_N (atomic)
    Note over D: commit point
    A->>D: empty WAL
```

**Deletes** are kept in one set of deleted ids (persisted in the MANIFEST),
and searches filter them out.

**Compaction** merges sealed segments into one and **physically drops deleted
vectors**. The slow part (collecting live vectors, building a new HNSW on all
cores) runs without blocking anyone. Only the final swap takes the write lock:
save the new file, write the MANIFEST, replace the segment list pointer, and
delete the old files. A background thread compacts when there are more than
`max_segments` segments.

## 7. Compression (SQ8)

Scalar quantization stores each float as **one byte**:

```
code = round((x - min[d]) / scale[d])     scale[d] = (max[d] - min[d]) / 255
```

`min` and `scale` are learned per dimension from the segment's own data.

- **Asymmetric distance:** the query stays float and only the stored side is
  quantized. AVX2 kernels decode 16 codes per iteration with fused
  multiply-adds.
- **Re-ranking:** the graph walk uses codes (4× less memory to read). The final
  candidates are re-scored with the exact floats, so the returned distances
  are exact and most of the ordering error is repaired. Measured cost: about
  0.1–0.2% recall.
- **Memory effect:** after sealing, the floats are only touched for re-ranking,
  so they can stay cold on disk (memory-mapped). The hot working set is the
  codes plus the graph.

## 8. Metadata filters

Each vector can carry fields: `{"category": "shoes", "price": 49.9}` (bool,
int, float or string). Metadata is stored in the WAL (record type 3) and in
`seg_N.meta`, and kept in a RAM map.

Filters form a small expression tree (`eq ne lt le gt ge in exists and or
not`). The search **chooses its own plan**:

```mermaid
flowchart LR
    Q["search with filter"] --> S["scan metadata,<br/>stop once matches > limit"]
    S -->|"few matches"| E["exact distance<br/>to each match<br/>(never misses)"]
    S -->|"many matches"| G["graph search that skips<br/>non-matching nodes,<br/>ef widened by 1 / match fraction"]
```

Why both: with a very selective filter, the allowed nodes are scattered and a
graph walk can miss them. Checking them one by one is both faster and exact.
With a broad filter, the graph is far faster.

## 9. Self-tuning search

The user asks for a **recall** ("find at least 95% of the true nearest
neighbours"), not an `ef`.

1. **Measure.** The first time a segment is searched this way, it takes about
   50 of its own vectors as test queries, finds their true neighbours by exact
   search (excluding the query vector itself), and records recall for
   ef = 10, 16, 24, … until recall reaches 0.999.
2. **Choose.** A search for target *t* uses the smallest ef whose measured
   recall is at least *t*, per segment, since bigger or harder segments need
   more. The small active segment (≤ 20,000 vectors) is searched exactly.
3. **Learn from real queries.** AuraDB keeps the last 64 queries. Once it has
   seen 32, each segment re-measures its curve with them. Real queries often
   don't look like stored vectors (a question's embedding is not a document's),
   and a curve measured on stored vectors over-promises. In tests with such
   queries, recall at target 0.95 went from 0.884 before learning to 0.969
   after.

Sealed segments are immutable, so a curve is measured once and kept until the
segment is compacted away. `tuning_report()` (and `GET /collections/{name}/tuning`)
shows, per segment, the ef chosen, the recall measured, and whether the curve
was learned from real queries.

Limits: recall is measured at k = 10 (larger k scales ef by a rule of thumb),
the first search of a segment pays the measuring cost once, and a learned
curve is not re-learned if your queries change later.

## 10. Concurrency

| Lock | Guards | Held by |
|---|---|---|
| `write_mutex_` | the WAL, all-ids set, seals, compaction swap | writers |
| `active_mutex_` (shared) | the active segment | searches (shared), inserts (briefly exclusive) |
| `sealed_mutex_` | the pointer to the immutable segment list | everyone, for a moment |
| `deleted_mutex_` (shared) | deleted ids and metadata | searches (shared), add/remove (briefly exclusive) |
| `tuning_mutex_` | recall curves and remembered queries | self-tuning searches, briefly |

- Sealed segments are **immutable**: a search copies the `shared_ptr` to the
  segment list and then reads every sealed segment with **no lock at all**. A
  concurrent seal or compaction replaces the list; it never changes it.
- A search takes the sealed list *while holding* the active segment's shared
  lock, so a seal can't move vectors between the two mid-search (no result is
  seen twice or missed).
- Files removed by compaction stay readable to searches that still map them:
  Linux frees the space when the last mapping closes.
- Locks are always taken in one order (write → deleted → active → sealed →
  tuning), which rules out deadlocks.
- Verified with ThreadSanitizer: searches, writes, seals, background compaction,
  self-tuning and many HTTP clients all at once, with 0 warnings.

## 11. Interfaces: C++, Python, HTTP

```mermaid
flowchart LR
    Py["Python: import auradb<br/>(pybind11, NumPy)"] --> DB["aura::Database"]
    HTTP["aura_server: REST + JSON<br/>(cpp-httplib, nlohmann/json)"] --> CM["CollectionManager<br/>name to Database"] --> DB
    Cpp["C++ library"] --> DB
```

- **Python** (`python/auradb.cpp`): a thin pybind11 layer. It converts NumPy
  arrays and dicts, maps MongoDB-style filter dicts to `Filter`, and releases
  the GIL during searches and builds. It is built by `pip install .` through
  scikit-build-core.
- **HTTP** (`server/`): one directory per collection. `collection.json` sits
  next to `db/` because `Database::open` deletes files its MANIFEST doesn't
  list, and because it records the metric. Errors map to 400, 404, 409 or 500.
  On SIGTERM (`docker stop`) the server stops accepting requests and
  checkpoints every collection.
- **Docker:** a multi-stage build; the final image has only the binary, runs
  as non-root, and keeps data in `/data`.

## 12. Guarantees and limits

**Guaranteed**

- An acknowledged write survives a crash (with `sync_every_write = true`, the
  default).
- Multi-file changes (seal, compaction) are atomic through the MANIFEST.
- Damaged files are detected (CRC-32 and structural checks), never read out of
  bounds.
- Searches are safe at any time, concurrently with writes and compaction.

**Not (yet) provided**

- One machine only: no replication or sharding.
- No authentication or TLS on the server: put it behind a reverse proxy.
- Search is approximate by design. `target_recall` makes the accuracy explicit
  but not exact (use `target_recall=1.0` for exact search on small sets).
- Metadata lives in RAM, and filters scan it (fine for millions of vectors,
  not billions).
- No snapshots or backups beyond copying a checkpointed directory.

## 13. Testing

- **135 C++ tests** (GoogleTest): kernels against scalar references, HNSW
  recall against exact search, every file-format corruption case, WAL torn
  tails, `kill -9` recovery, segments, compaction, SQ8, filters, self-tuning,
  and the HTTP API through a real server.
- **Python tests** (pytest) for the package and the RAG demo.
- **Sanitizers:** AddressSanitizer plus UndefinedBehaviorSanitizer on the full
  suite, and ThreadSanitizer on every concurrent test.
- **CI** runs all of it on every push (`.github/workflows/ci.yml`).
