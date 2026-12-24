#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "aura/common.hpp"
#include "aura/thread_pool.hpp"
#include "aura/vector_store.hpp"

namespace aura {

// Exact nearest-neighbor search: compares the query with EVERY stored vector.
//
// Always 100% correct, so it is:
//   1. the ground truth every approximate index (HNSW, ...) is tested against
//   2. the best choice for small collections (no index to build or maintain)
//
// Cost per query: O(n * dim) distance work + O(n log k) for the top-k heap.
class FlatIndex {
public:
    FlatIndex(std::size_t dim, Metric metric);

    void add(VectorId id, std::span<const float> vec);
    void reserve(std::size_t n) { store_.reserve(n); }

    // Returns up to k results, best first. Throws on wrong query dimension.
    std::vector<SearchResult> search(std::span<const float> query, std::size_t k) const;

    // Searches many queries at once, spread across the pool's threads.
    // `queries` holds num_queries vectors back to back (num_queries * dim floats).
    // Result i is exactly what search(query i, k) would return.
    //
    // Thread safety: any number of searches may run at the same time, as long as
    // no add() runs concurrently. (Safe concurrent writes arrive in Step 5.)
    std::vector<std::vector<SearchResult>> search_batch(std::span<const float> queries,
                                                        std::size_t num_queries, std::size_t k,
                                                        ThreadPool& pool) const;

    std::size_t size() const noexcept { return store_.size(); }
    std::size_t dim() const noexcept { return store_.dim(); }
    Metric metric() const noexcept { return store_.metric(); }
    std::size_t memory_bytes() const noexcept { return store_.memory_bytes(); }

private:
    VectorStore store_;
};

}  // namespace aura