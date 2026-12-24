#pragma once

#include <cstddef>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "aura/common.hpp"

namespace aura {

// Owns all vectors of one collection in ONE contiguous, 64-byte-aligned block:
//
//   [ row 0 | pad ][ row 1 | pad ][ row 2 | pad ] ...
//
// Row i starts at data() + i * padded_dim(). Padding floats are always zero.
// For Metric::Cosine, rows are normalized on insert.
//
// Not thread-safe: concurrent access arrives in Step 5 (segments + snapshots).
class VectorStore {
public:
    VectorStore(std::size_t dim, Metric metric);

    VectorStore(const VectorStore&) = delete;             // copying GBs by accident = bug
    VectorStore& operator=(const VectorStore&) = delete;
    VectorStore(VectorStore&&) noexcept = default;
    VectorStore& operator=(VectorStore&&) noexcept = default;
    ~VectorStore() = default;

    // Adds a vector. Throws std::invalid_argument on wrong size or duplicate id.
    // Strong guarantee: if it throws, the store is unchanged.
    InternalId add(VectorId id, std::span<const float> vec);

    // Pre-allocates room for n vectors (avoids repeated growth).
    void reserve(std::size_t n);

    std::optional<InternalId> find(VectorId id) const;

    // Zero-copy load (Step 4B): use `rows` (ids.size() rows of padded_dim()
    // floats, 64-byte aligned, owned by someone else, e.g. a memory-mapped
    // file) instead of copying them. The store must be empty. The caller must
    // keep `rows` alive. The first add() afterwards copies everything into
    // owned memory, then continues as usual.
    void attach_external(const float* rows, std::span<const VectorId> ids);
    bool is_external() const noexcept { return external_ != nullptr; }

    const float* row(InternalId i) const noexcept { return base() + std::size_t{i} * pdim_; }
    VectorId id_at(InternalId i) const noexcept { return ids_[i]; }

    std::size_t size() const noexcept { return size_; }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t dim() const noexcept { return dim_; }
    std::size_t padded_dim() const noexcept { return pdim_; }
    Metric metric() const noexcept { return metric_; }

    // Approximate HEAP bytes used (vectors + ids + id map). Rows that live in
    // a mapped file are not counted: they belong to the OS page cache.
    std::size_t memory_bytes() const noexcept;

private:
    struct AlignedDelete {
        void operator()(float* p) const noexcept {
            ::operator delete[](p, std::align_val_t{kAlignment});
        }
    };
    using Buffer = std::unique_ptr<float[], AlignedDelete>;

    static Buffer allocate(std::size_t floats);
    const float* base() const noexcept { return external_ != nullptr ? external_ : data_.get(); }
    void grow_to(std::size_t new_capacity);

    std::size_t dim_;
    std::size_t pdim_;
    Metric metric_;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
    Buffer data_;
    const float* external_ = nullptr;  // set by attach_external()
    std::vector<VectorId> ids_;                              // internal -> user id
    std::unordered_map<VectorId, InternalId> id_to_internal_; // user id -> internal
};

}  // namespace aura