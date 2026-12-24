#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "aura/common.hpp"

namespace aura {

// A block of vectors loaded from a file, stored row after row.
template <typename T>
struct Matrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<T> data;

    std::span<const T> row(std::size_t i) const {
        return {data.data() + i * cols, cols};
    }
};

// Readers for the standard ANN benchmark formats (SIFT1M, GIST1M, ...).
// Each record is: int32 dimension, then `dimension` values.
//   .fvecs -> float32 values (vectors)
//   .ivecs -> int32 values   (ground-truth neighbor ids)
// Throws std::runtime_error on a missing or malformed file.
Matrix<float> load_fvecs(const std::string& path,
                         std::size_t max_rows = std::numeric_limits<std::size_t>::max());
Matrix<std::int32_t> load_ivecs(const std::string& path,
                                std::size_t max_rows = std::numeric_limits<std::size_t>::max());

// Writer, used by tests and tools.
void save_fvecs(const std::string& path, const Matrix<float>& m);

// Recall@k: fraction of the true k nearest neighbors that `got` contains.
// 1.0 = perfect. `truth` must hold at least k ids, best first.
double recall_at_k(std::span<const SearchResult> got, std::span<const std::int32_t> truth,
                   std::size_t k);
// Tie-aware recall@k: a result counts as correct if it is at least as close
// as the TRUE k-th nearest neighbor. When several vectors are exactly as far
// away as the k-th neighbor, any of them is an equally correct answer, but
// plain recall_at_k() would count it as a miss.
double recall_at_k_with_ties(std::span<const SearchResult> got, float true_kth_distance,
                             std::size_t k);
}  // namespace aura