#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "aura/common.hpp"
#include "aura/mapped_file.hpp"
#include "aura/sq8.hpp"
#include "aura/thread_pool.hpp"
#include "aura/vector_store.hpp"

namespace aura {

// Decides which ids a search may RETURN (true = allowed). Not-allowed nodes are
// still walked through, so the graph stays connected. Used for deletes that
// live outside the index (Step 5) and metadata filters (Step 7).
using IdFilter = std::function<bool(VectorId)>;

struct LoadOptions {
    // true  = read the whole file once and verify its CRC-32 checksum (safest).
    // false = check only the structure (header, offsets, every graph link);
    //         vector pages are loaded lazily, on first use (fastest open).
    bool verify_checksum = true;
};

struct HnswParams {
    // Links per node on upper layers (layer 0 gets 2 * M).
    // More links = better recall, more memory, slower build. 16 is a strong default.
    std::size_t M = 16;
    // Candidate list size while BUILDING. Higher = better graph, slower build.
    std::size_t ef_construction = 200;
    // Seed for the random layer assignment: same seed = same graph (reproducible).
    std::uint64_t seed = 42;
};

// Hierarchical Navigable Small World graph (Malkov & Yashunin).
//
// Every vector is a node linked to its nearby nodes. A few nodes also live on
// higher, sparser layers that act like highways:
//
//   layer 2:  A ─────────────── B                 (few nodes, long jumps)
//   layer 1:  A ──── C ──── B ──── D
//   layer 0:  A─E─C─F─G─B─H─D─I ... (every node)  (short, precise steps)
//
// A search starts at the top, greedily walks toward the query, drops a layer,
// and repeats. On layer 0 it explores the `ef` best candidates it has seen.
// It visits a tiny fraction of the nodes, so it is APPROXIMATE: raise `ef`
// for higher recall at the cost of speed.
//
// Thread safety:
//   - many search() calls at the same time: safe
//   - add_batch() uses many threads internally: safe
//   - add()/add_batch()/remove()/compress() at the same time as search(): NOT
//     safe (the Database class handles that with segments)
class HnswIndex {
public:
    HnswIndex(std::size_t dim, Metric metric, HnswParams params = {});

    void add(VectorId id, std::span<const float> vec);
    void reserve(std::size_t n);

    // Adds many vectors using all of the pool's threads: much faster than
    // calling add() in a loop. `vectors` holds ids.size() vectors back to back.
    // Everything is validated first: on error, nothing is added.
    // Threads insert in a different order on every run, so the graph is not
    // bit-identical between runs, but it is just as accurate.
    void add_batch(std::span<const VectorId> ids, std::span<const float> vectors,
                   ThreadPool& pool);

    // Marks a vector as deleted. Searches skip it in their RESULTS but still walk
    // through it, so the graph stays connected. Returns false if the id is
    // unknown or already deleted. (Memory is reclaimed later by compaction.)
    bool remove(VectorId id);
    bool is_deleted(VectorId id) const;
    // True if the id was ever added (deleted or not).
    bool contains(VectorId id) const { return store_.find(id).has_value(); }
    std::size_t deleted_count() const noexcept { return deleted_count_; }

    // ---- Compression (Step 6) ----
    // Learns an SQ8 quantizer from the stored vectors and keeps a 1-byte code
    // per float (4x smaller). From then on searches walk the graph using the
    // codes and re-rank only the final candidates with the exact floats, so
    // after a save + load the float vectors stay cold on disk (mmap) and the
    // memory searches really use is the codes + the graph.
    // Vectors added later are encoded too. Not safe while searches run.
    void compress();
    bool is_compressed() const noexcept { return sq8_ != nullptr; }
    // Bytes of SQ8 codes (0 if not compressed). Compare with size() * dim() * 4.
    std::size_t code_bytes() const noexcept { return codes_.size(); }

    // ---- Persistence (Steps 4A, 4B, 6) ----
    // Saves everything (vectors, ids, graph, deletes, SQ8 codes) to one binary file.
    // Crash-safe: writes "<path>.tmp", syncs it to disk, then atomically renames.
    // Format 3 (default) = format 2 + an optional SQ8 section; both have
    // 64-byte-aligned sections so they can be memory-mapped. Formats 1 and 2
    // are kept so old files stay readable (they can't hold a compressed index).
    void save(const std::string& path, std::uint32_t format_version = 3) const;
    // Loads a file written by save(), any supported format version. Format 2 is
    // memory-mapped: vectors and layer-0 links are used in place, not copied.
    // Throws std::runtime_error on any corruption.
    static std::unique_ptr<HnswIndex> load(const std::string& path, LoadOptions options = {});

    // Bytes of a memory-mapped index file in use (0 if nothing is mapped).
    std::size_t mapped_bytes() const noexcept { return mapping_ ? mapping_->size() : 0; }

    // ef = how many candidates to explore on layer 0 (at least k is used).
    std::vector<SearchResult> search(std::span<const float> query, std::size_t k,
                                     std::size_t ef = 64) const;
    // Same, but only ids for which (*filter)(id) is true are returned.
    std::vector<SearchResult> search(std::span<const float> query, std::size_t k,
                                     std::size_t ef, const IdFilter* filter) const;

    // Exact distances to just these ids (unknown or deleted ids are skipped),
    // best k returned. Used when a filter matches so few vectors that checking
    // each one is faster and more accurate than walking the graph.
    std::vector<SearchResult> search_exact(std::span<const float> query, std::size_t k,
                                           std::span<const VectorId> ids) const;

    // Exact search over EVERY stored vector (no graph): the answer key that
    // accuracy is measured against (Step 8A). filter as in search().
    std::vector<SearchResult> search_brute(std::span<const float> query, std::size_t k,
                                           const IdFilter* filter = nullptr) const;

    // Calls fn(id, vector) for every vector that is not deleted.
    void for_each_live(const std::function<void(VectorId, std::span<const float>)>& fn) const;

    std::vector<std::vector<SearchResult>> search_batch(std::span<const float> queries,
                                                        std::size_t num_queries, std::size_t k,
                                                        std::size_t ef, ThreadPool& pool) const;

    // Number of stored vectors, INCLUDING deleted ones (live = size - deleted_count).
    std::size_t size() const noexcept { return store_.size(); }
    std::size_t dim() const noexcept { return store_.dim(); }
    int max_level() const noexcept { return max_level_; }
    const HnswParams& params() const noexcept { return params_; }
    std::size_t memory_bytes() const noexcept;

    // Links of `node` on `level` (for tests and debugging tools).
    std::span<const InternalId> neighbors(InternalId node, int level) const;

private:
    using Candidate = std::pair<float, InternalId>;  // (distance, node)

    float distance(const float* query, InternalId node) const noexcept;
    float distance_between(InternalId a, InternalId b) const noexcept;
    int random_level();

    // Phase 1 of an insert (single-threaded): store the vector, pick its level.
    InternalId store_node(VectorId id, std::span<const float> vec);
    // Phase 2 of an insert: connect the node into the graph. Thread-safe.
    void link(InternalId node);
    void ensure_locks(std::size_t n);

    // How search_layer measures "query to node": exact floats, or SQ8 codes.
    // Both also say which memory to prefetch (the float row, or the code row).
    struct FloatDistance;
    struct Sq8Distance;

    // Greedy beam search on one layer. Returns up to ef candidates, unsorted.
    // kLocked = true while building: other threads may be changing link lists,
    // so each list is copied under its node's lock before it is read.
    // kSkipDeleted = true for the final query layer: deleted (or filtered-out)
    // nodes are explored but never returned.
    template <bool kLocked, bool kSkipDeleted = false, typename Dist>
    std::vector<Candidate> search_layer(const Dist& dist, const std::vector<Candidate>& entry,
                                        std::size_t ef, int level,
                                        const IdFilter* filter = nullptr) const;
    // Walks the layers down to layer 0 and returns up to ef candidates.
    template <typename Dist>
    std::vector<Candidate> search_graph(const Dist& dist, std::size_t ef,
                                        const IdFilter* filter) const;
    // Asks the CPU to start loading some memory into cache now, so it is
    // (hopefully) there by the time we compute the distance.
    static void prefetch(const void* p) noexcept;
    const std::uint8_t* code(InternalId node) const noexcept {
        return codes_.data() + std::size_t{node} * store_.padded_dim();
    }
    // Picks up to m diverse neighbors from candidates (the HNSW heuristic).
    std::vector<InternalId> select_neighbors(std::vector<Candidate> candidates,
                                             std::size_t m) const;
    void connect(InternalId node, InternalId neighbor, int level);
    void set_links(InternalId node, int level, const std::vector<InternalId>& links);
    std::size_t max_links(int level) const noexcept { return level == 0 ? m0_ : params_.M; }

    void save_v1(const std::string& path) const;
    void save_mapped(const std::string& path, std::uint32_t version) const;  // formats 2 and 3
    static std::unique_ptr<HnswIndex> load_v1(const std::string& path);
    static std::unique_ptr<HnswIndex> load_mapped(std::shared_ptr<MappedFile> file,
                                                  std::uint32_t version, LoadOptions options);
    // Checks levels, delete flags and every layer-0 link after loading.
    void validate_loaded_nodes(const std::string& path, int max_level,
                               std::uint64_t deleted_count) const;

    VectorStore store_;
    HnswParams params_;
    std::size_t m0_;        // max links on layer 0 (2 * M)
    double level_mult_;     // 1 / ln(M): controls how fast layers thin out
    std::mt19937_64 rng_;

    // Layer 0: one fixed-size block per node: [count, link_0, ..., link_{m0-1}]
    // Contiguous, so walking the graph touches predictable memory.
    // After a format-2 load it points straight into the mapped file.
    MappedOrOwned<InternalId> level0_;
    // Layers >= 1: only ~1/M of nodes have them, so they live separately.
    // upper_[node][level - 1] = links on that level.
    std::vector<std::vector<std::vector<InternalId>>> upper_;
    std::vector<std::uint8_t> levels_;  // top level of each node
    std::vector<std::uint8_t> deleted_; // 1 = deleted (tombstone)
    std::size_t deleted_count_ = 0;

    // SQ8 (Step 6): null = not compressed. codes_ holds padded_dim() bytes
    // per node; after a format-3 load it points into the mapped file.
    std::unique_ptr<Sq8Quantizer> sq8_;
    MappedOrOwned<std::uint8_t> codes_;

    InternalId entry_point_ = 0;
    int max_level_ = -1;  // -1 = empty graph

    // One lock per node: guards that node's link lists during parallel build.
    // Two threads only wait for each other when they touch the SAME node.
    std::unique_ptr<std::mutex[]> node_locks_;
    std::size_t lock_count_ = 0;
    // Guards entry_point_ and max_level_ while building.
    std::mutex global_mutex_;

    // Keeps a memory-mapped index file alive while store_/level0_ point into it.
    std::shared_ptr<MappedFile> mapping_;
};

}  // namespace aura
