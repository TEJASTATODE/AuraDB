#include "aura/vector_store.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "aura/distance.hpp"

namespace aura {

namespace {
constexpr std::size_t kMinCapacity = 1024;
constexpr std::size_t kMaxVectors = std::numeric_limits<InternalId>::max();
}  // namespace

VectorStore::VectorStore(std::size_t dim, Metric metric)
    : dim_(dim), pdim_(aura::padded_dim(dim)), metric_(metric) {
    if (dim == 0) {
        throw std::invalid_argument("VectorStore: dimension must be > 0");
    }
}

VectorStore::Buffer VectorStore::allocate(std::size_t floats) {
    void* p = ::operator new[](floats * sizeof(float), std::align_val_t{kAlignment});
    return Buffer(static_cast<float*>(p));
}

void VectorStore::grow_to(std::size_t new_capacity) {
    if (new_capacity <= capacity_) {
        return;
    }
    // Allocate everything first; only then modify state (strong guarantee).
    Buffer fresh = allocate(new_capacity * pdim_);
    ids_.reserve(new_capacity);
    id_to_internal_.reserve(new_capacity);
    if (size_ > 0) {
        // base() = owned buffer or mapped rows: either way, copy them over.
        std::memcpy(fresh.get(), base(), size_ * pdim_ * sizeof(float));
    }
    data_ = std::move(fresh);
    external_ = nullptr;  // from now on we own every row
    capacity_ = new_capacity;
}

void VectorStore::reserve(std::size_t n) {
    if (n > kMaxVectors) {
        throw std::length_error("VectorStore: too many vectors");
    }
    grow_to(n);
}

InternalId VectorStore::add(VectorId id, std::span<const float> vec) {
    if (vec.size() != dim_) {
        throw std::invalid_argument("VectorStore: expected dimension " + std::to_string(dim_) +
                                    ", got " + std::to_string(vec.size()));
    }
    if (id_to_internal_.contains(id)) {
        throw std::invalid_argument("VectorStore: duplicate id " + std::to_string(id));
    }
    if (size_ >= kMaxVectors) {
        throw std::length_error("VectorStore: too many vectors");
    }
    if (size_ == capacity_) {
        // Double the capacity: amortized O(1) per insert.
        grow_to(std::min(kMaxVectors, std::max(kMinCapacity, capacity_ * 2)));
    }

    const auto internal = static_cast<InternalId>(size_);
    id_to_internal_.emplace(id, internal);  // may throw; nothing else changed yet
    ids_.push_back(id);                     // cannot reallocate: grow_to() reserved room

    float* dst = data_.get() + size_ * pdim_;
    std::copy(vec.begin(), vec.end(), dst);
    std::fill(dst + dim_, dst + pdim_, 0.0f);
    if (metric_ == Metric::Cosine) {
        normalize(dst, dim_);
    }
    ++size_;
    return internal;
}

void VectorStore::attach_external(const float* rows, std::span<const VectorId> ids) {
    if (size_ != 0) {
        throw std::logic_error("VectorStore: attach_external needs an empty store");
    }
    if (ids.size() > kMaxVectors) {
        throw std::length_error("VectorStore: too many vectors");
    }
    std::unordered_map<VectorId, InternalId> map;
    map.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (!map.emplace(ids[i], static_cast<InternalId>(i)).second) {
            throw std::invalid_argument("VectorStore: duplicate id " + std::to_string(ids[i]));
        }
    }
    // Nothing above changed the store; now commit everything at once.
    id_to_internal_ = std::move(map);
    ids_.assign(ids.begin(), ids.end());
    external_ = rows;
    size_ = ids.size();
    capacity_ = ids.size();  // full: the next add() copies into owned memory
}

std::optional<InternalId> VectorStore::find(VectorId id) const {
    const auto it = id_to_internal_.find(id);
    if (it == id_to_internal_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::size_t VectorStore::memory_bytes() const noexcept {
    // Hash map cost is an estimate: one node (key, value, next pointer) per
    // entry plus one bucket pointer per bucket.
    const std::size_t map_bytes =
        id_to_internal_.size() * (sizeof(VectorId) + sizeof(InternalId) + sizeof(void*) * 2) +
        id_to_internal_.bucket_count() * sizeof(void*);
    const std::size_t row_bytes = external_ != nullptr ? 0 : capacity_ * pdim_ * sizeof(float);
    return row_bytes + ids_.capacity() * sizeof(VectorId) + map_bytes;
}

}  // namespace aura