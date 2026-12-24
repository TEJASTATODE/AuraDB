#pragma once

#include <cstddef>
#include <cstdint>

namespace aura {

// The id the user gives a vector (e.g. a document id).
using VectorId = std::uint64_t;

// The vector's position inside our storage (0, 1, 2, ...).
// 32 bits = up to ~4 billion vectors per store, and half the memory of 64 bits.
using InternalId = std::uint32_t;

enum class Metric : std::uint8_t {
    L2,            // squared Euclidean distance
    InnerProduct,  // dot product (bigger = more similar)
    Cosine         // angle between vectors (we normalize, then use dot product)
};

// One search hit. For every metric, a SMALLER distance means MORE similar:
//   L2           -> squared L2 distance
//   InnerProduct -> -dot(q, v)
//   Cosine       -> 1 - cos(q, v)
struct SearchResult {
    VectorId id;
    float distance;
};

// Every vector row starts on a 64-byte boundary (one CPU cache line).
inline constexpr std::size_t kAlignment = 64;

// Rows are padded with zeros to a multiple of 16 floats (64 bytes).
// Zeros don't change L2 or dot product, but SIMD code (Step 2) can then
// process whole 8- or 16-float chunks with no leftover loop.
inline constexpr std::size_t kDimPadding = 16;

constexpr std::size_t padded_dim(std::size_t dim) noexcept {
    return (dim + kDimPadding - 1) / kDimPadding * kDimPadding;
}

}  // namespace aura