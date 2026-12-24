#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "aura/common.hpp"
#include "aura/hnsw_index.hpp"
#include "aura/metadata.hpp"
#include "aura/tuner.hpp"
#include "aura/thread_pool.hpp"
#include "aura/wal.hpp"

namespace aura {

struct DatabaseOptions {
    std::size_t dim = 0;           // required for a new database
    Metric metric = Metric::L2;
    HnswParams hnsw{};
    // true: every add()/remove() is fsynced before it returns (safest, slower).
    // false: writes are durable only after sync()/checkpoint() (faster).
    bool sync_every_write = true;
    // The active segment is sealed (saved, made read-only) at this size.
    std::size_t seal_threshold = 100'000;
    // Background compaction merges segments when there are more than this.
    std::size_t max_segments = 4;
    std::size_t threads = 0;  // for compaction builds; 0 = all cores
    // SQ8 (Step 6): sealed segments keep 1-byte codes for searching (4x smaller
    // than floats) and re-rank results with the exact floats, which stay on disk.
    bool compress_segments = true;
    // Filtered search (Step 7A): if a filter matches at most this many vectors,
    // they are checked one by one (exact, always finds them); otherwise the
    // graph is searched with the filter and a wider ef.
    std::size_t exact_search_limit = 2048;
    // Accuracy-target search (Step 8A): the active segment is searched exactly
    // (perfect recall) while it holds at most this many vectors.
    std::size_t active_exact_limit = 20'000;
};

// A durable vector database (one collection) stored in one directory:
//
//   <dir>/MANIFEST         which segment files exist + the deleted ids
//   <dir>/seg_<n>.aidx     SEALED segments: read-only HNSW indexes (mmap)
//   <dir>/seg_<n>.meta     metadata of that segment's vectors (Step 7A)
//   <dir>/wal.log          every add/remove since the last seal
//
//               ┌────────────── search ──────────────┐
//               ▼                                     ▼
//   ACTIVE segment (small, in memory)   SEALED segments (immutable)
//        ▲ add() goes here                    ▲ seal: active -> sealed
//        │                                    │ compact: merge sealed
//   WAL (durability)                     MANIFEST (which files count)
//
// WRITE: append to the WAL -> fsync -> apply to the active segment -> return.
// SEAL (at seal_threshold, or checkpoint()): compress (SQ8) + save the active segment as a new
//   file -> write the MANIFEST (atomic) -> empty the WAL.
// COMPACT: merge sealed segments into one, dropping deleted vectors; runs
//   WHILE searches and writes continue, and swaps in at the end.
// OPEN: read the MANIFEST -> map its segments -> replay the WAL.
//
// Concurrency: searches never wait for sealed data or compaction. They only
// briefly share the small active segment with writers.
class Database {
public:
    static std::unique_ptr<Database> open(const std::string& dir, DatabaseOptions options);
    ~Database();
    Database(const Database&) = delete;
    Database& operator=(const Database&) = delete;

    void add(VectorId id, std::span<const float> vec, const Metadata& metadata = {});
    // Adds many vectors with ONE fsync: much faster than add() in a loop.
    // vectors = ids.size() vectors back to back; metadata = empty or one per id.
    // Everything is validated first: on error, nothing is added.
    void add_batch(std::span<const VectorId> ids, std::span<const float> vectors,
                   std::span<const Metadata> metadata = {});
    bool remove(VectorId id);

    // filter (optional): only vectors whose metadata matches are returned.
    // Vectors added without metadata never match a filter.
    std::vector<SearchResult> search(std::span<const float> query, std::size_t k,
                                     std::size_t ef = 64, const Filter* filter = nullptr) const;
    std::optional<Metadata> get_metadata(VectorId id) const;  // nullopt: none, or deleted

    // ---- Accuracy-target search (Step 8A) ----
    // Like search(), but instead of ef you give the recall you want (0..1],
    // e.g. 0.95 = "find at least 95% of the true nearest neighbours".
    // Each segment measures its own ef -> recall curve the first time (a
    // short one-off cost) and then uses the smallest ef that reaches the
    // target. Recall is measured at k = 10; larger k scales ef up.
    // It LEARNS FROM YOUR QUERIES: it keeps the last 64, and once it has 32,
    // each segment re-measures its curve with them (real queries often look
    // unlike the stored vectors, and the curve should match what you ask).
    std::vector<SearchResult> search_target(std::span<const float> query, std::size_t k,
                                            double target_recall = 0.95,
                                            const Filter* filter = nullptr) const;

    struct SegmentTuning {
        std::uint64_t segment;  // sealed segment id; UINT64_MAX = the active segment
        std::size_t size;       // vectors in the segment
        std::size_t ef;         // 0 = searched exactly (small active segment)
        double recall;          // measured recall at that ef (1.0 when exact)
        bool from_real_queries; // curve measured with your queries (vs the data's own vectors)
    };
    // What search_target(target_recall) does per segment (measures if needed).
    std::vector<SegmentTuning> tuning_report(double target_recall = 0.95) const;

    void sync();        // make all writes so far durable (when sync_every_write = false)
    void checkpoint();  // seal the active segment: everything durable in segment files
    bool compact();     // merge all sealed segments into one; false if nothing to do

    // Runs compact() in a background thread whenever there are more than
    // max_segments sealed segments. Stopped automatically by the destructor.
    void start_background_compaction(std::chrono::milliseconds check_every);
    void stop_background_compaction();

    std::size_t size() const;  // live vectors (excludes deleted)
    std::size_t segment_count() const;
    std::size_t wal_bytes() const;
    std::size_t replayed_on_open() const noexcept { return replayed_; }
    const std::string& dir() const noexcept { return dir_; }
    std::size_t dim() const noexcept { return options_.dim; }
    Metric metric() const noexcept { return options_.metric; }

private:
    struct Segment {
        std::uint64_t id;
        std::shared_ptr<const HnswIndex> index;
    };
    using SegmentList = std::vector<Segment>;

    Database(std::string dir, DatabaseOptions options);
    void apply(const WalRecord& r);  // replay; idempotent
    void seal_locked();              // caller holds write_mutex_
    void insert_locked(VectorId id, std::span<const float> vec, const Metadata& metadata);
    void save_segment_metadata(std::uint64_t id, std::span<const VectorId> ids);
    std::string meta_path(std::uint64_t id) const;

    // Search with a per-segment ef: ef_of(index, sealed segment or nullptr for
    // the active one) returns the ef to use, or 0 for an exact scan.
    using EfPolicy = std::function<std::size_t(const HnswIndex&, const Segment*)>;
    std::vector<SearchResult> search_impl(std::span<const float> query, std::size_t k,
                                          const Filter* filter, const EfPolicy& ef_of) const;
    // The measured curve of a sealed segment, or of the active segment.
    RecallCurve curve_for(const HnswIndex& index, const Segment* segment) const;
    void check_target(double target_recall) const;
    void write_manifest_locked(const SegmentList& segments);
    std::shared_ptr<const SegmentList> sealed() const;
    std::string segment_path(std::uint64_t id) const;

    std::string dir_;
    DatabaseOptions options_;
    std::size_t replayed_ = 0;

    // Serializes writers: add, remove, seal, and the final swap of a compaction.
    mutable std::mutex write_mutex_;
    std::unique_ptr<WalWriter> wal_;
    std::unordered_set<VectorId> all_ids_;  // every stored id (live or deleted)
    std::uint64_t next_segment_id_ = 0;

    // The small mutable segment: searches share it, add() briefly owns it.
    mutable std::shared_mutex active_mutex_;
    std::unique_ptr<HnswIndex> active_;

    // Immutable list of sealed segments. Replaced (never modified) on seal and
    // compaction; a search keeps its own copy of the pointer, so it is never
    // disturbed by a swap.
    mutable std::mutex sealed_mutex_;
    std::shared_ptr<const SegmentList> sealed_;

    // Deleted ids and every vector's metadata. Searches hold a shared lock
    // while they run; add/remove take it exclusively for a moment.
    mutable std::shared_mutex deleted_mutex_;
    std::unordered_set<VectorId> deleted_;
    std::unordered_map<VectorId, Metadata> metadata_;

    std::mutex compaction_mutex_;  // one compaction at a time

    // Measured recall curves (Step 8A). Sealed segments never change, so their
    // curve is kept until the segment is compacted away.
    mutable std::mutex tuning_mutex_;
    mutable std::map<std::uint64_t, RecallCurve> sealed_curves_;
    mutable RecallCurve active_curve_;
    mutable const HnswIndex* active_curve_index_ = nullptr;
    mutable std::size_t active_curve_size_ = 0;
    // The last kQueryMemory queries of search_target(), back to back (ring buffer).
    static constexpr std::size_t kQueryMemory = 64;
    static constexpr std::size_t kQueriesToLearn = 32;
    mutable std::vector<float> recent_queries_;
    mutable std::size_t queries_seen_ = 0;
    std::unique_ptr<ThreadPool> pool_;

    std::thread background_;
    std::mutex background_mutex_;
    std::condition_variable background_cv_;
    bool background_stop_ = false;
};

}  // namespace aura
