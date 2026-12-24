#include "aura/dataset.hpp"
#include <algorithm>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace aura {

namespace {

template <typename T>
Matrix<T> load_vecs(const std::string& path, std::size_t max_rows) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }

    Matrix<T> m;
    std::int32_t dim = 0;
    while (m.rows < max_rows && in.read(reinterpret_cast<char*>(&dim), sizeof(dim))) {
        if (dim <= 0) {
            throw std::runtime_error(path + ": invalid dimension in record " + std::to_string(m.rows));
        }
        const auto d = static_cast<std::size_t>(dim);
        if (m.rows == 0) {
            m.cols = d;
        } else if (d != m.cols) {
            throw std::runtime_error(path + ": record " + std::to_string(m.rows) +
                                     " has dimension " + std::to_string(d) + ", expected " +
                                     std::to_string(m.cols));
        }
        const std::size_t old_size = m.data.size();
        m.data.resize(old_size + d);
        if (!in.read(reinterpret_cast<char*>(m.data.data() + old_size),
                     static_cast<std::streamsize>(d * sizeof(T)))) {
            throw std::runtime_error(path + ": truncated record " + std::to_string(m.rows));
        }
        ++m.rows;
    }
    return m;
}

}  // namespace

Matrix<float> load_fvecs(const std::string& path, std::size_t max_rows) {
    return load_vecs<float>(path, max_rows);
}

Matrix<std::int32_t> load_ivecs(const std::string& path, std::size_t max_rows) {
    return load_vecs<std::int32_t>(path, max_rows);
}

void save_fvecs(const std::string& path, const Matrix<float>& m) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("cannot write " + path);
    }
    const auto dim = static_cast<std::int32_t>(m.cols);
    for (std::size_t r = 0; r < m.rows; ++r) {
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        out.write(reinterpret_cast<const char*>(m.data.data() + r * m.cols),
                  static_cast<std::streamsize>(m.cols * sizeof(float)));
    }
}

double recall_at_k(std::span<const SearchResult> got, std::span<const std::int32_t> truth,
                   std::size_t k) {
    if (k == 0 || truth.size() < k) {
        throw std::invalid_argument("recall_at_k: need k > 0 and at least k ground-truth ids");
    }
    const auto true_top = truth.first(k);
    std::size_t hits = 0;
    for (std::size_t i = 0; i < std::min(k, got.size()); ++i) {
        const auto id = static_cast<std::int32_t>(got[i].id);
        if (std::find(true_top.begin(), true_top.end(), id) != true_top.end()) {
            ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(k);
}
double recall_at_k_with_ties(std::span<const SearchResult> got, float true_kth_distance,
                             std::size_t k) {
    if (k == 0) {
        throw std::invalid_argument("recall_at_k_with_ties: need k > 0");
    }
    // Different kernels (scalar vs SIMD) can round the last digit differently,
    // so "equal" means equal within 1 part in 100,000.
    const float limit = true_kth_distance + 1e-5f * std::max(1.0f, std::fabs(true_kth_distance));
    std::size_t hits = 0;
    for (std::size_t i = 0; i < std::min(k, got.size()); ++i) {
        if (got[i].distance <= limit) {
            ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(k);
}
}  // namespace aura