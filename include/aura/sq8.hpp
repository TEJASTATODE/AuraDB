#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "aura/common.hpp"

namespace aura {

// SQ8 = Scalar Quantization to 8 bits (Step 6).
//
// Every float of a vector becomes ONE byte, so vectors take 4x less memory:
//
//   x  ──►  code = round((x - min[d]) / scale[d])     (0..255, per dimension d)
//   code ──► x' = min[d] + code * scale[d]             (close to x, error <= scale/2)
//
// min[d] and scale[d] are learned once per index from its own vectors
// ("training"): scale[d] = (max[d] - min[d]) / 255.
//
// Searching compares the FLOAT query with the BYTE codes directly (asymmetric
// distance): only the stored side is approximate, so results stay accurate.
// HnswIndex then re-ranks the final candidates with the exact float vectors.
using Sq8DotFn = float (*)(const float*, const std::uint8_t*, std::size_t) noexcept;
using Sq8L2Fn = float (*)(const float*, const float*, const std::uint8_t*, std::size_t) noexcept;

// A query, prepared once per search so each distance costs one tight loop.
struct Sq8Query {
    std::vector<float> a;        // L2: q - min.  Dot/cosine: q * scale.
    const float* scale = nullptr;
    float bias = 0.0f;           // dot/cosine: dot(q, min)
    Metric metric = Metric::L2;
    std::size_t pdim = 0;
    Sq8L2Fn l2 = nullptr;
    Sq8DotFn dot = nullptr;

    // Approximate distance between the query and one code row (smaller = closer).
    float distance(const std::uint8_t* code) const noexcept {
        switch (metric) {
            case Metric::L2:
                return l2(a.data(), scale, code, pdim);
            case Metric::InnerProduct:
                return -(bias + dot(a.data(), code, pdim));
            case Metric::Cosine:
                return 1.0f - (bias + dot(a.data(), code, pdim));
        }
        return 0.0f;
    }
};

class Sq8Quantizer {
public:
    Sq8Quantizer() = default;
    // pdim values each. Padding dimensions must have min = scale = 0.
    Sq8Quantizer(std::vector<float> min, std::vector<float> scale);

    // Learns min/scale from n rows. Row i starts at rows + i * stride floats;
    // only the first dim floats of each row are real (the rest is padding).
    static Sq8Quantizer train(const float* rows, std::size_t n, std::size_t stride,
                              std::size_t dim, std::size_t pdim);

    // row: pdim floats -> code: pdim bytes. Values outside the trained range
    // are clamped (vectors added after training still work, a bit less precisely).
    void encode(const float* row, std::uint8_t* code) const noexcept;
    void decode(const std::uint8_t* code, float* row) const noexcept;

    // query: pdim floats (padded, and normalized for cosine).
    Sq8Query prepare(const float* query, Metric metric) const;

    std::size_t padded_dim() const noexcept { return min_.size(); }
    const std::vector<float>& min() const noexcept { return min_; }
    const std::vector<float>& scale() const noexcept { return scale_; }

private:
    std::vector<float> min_;
    std::vector<float> scale_;
};

// ---- Kernels (exposed for tests and benchmarks) ----
namespace sq8 {
namespace scalar {
// sum over i of (qm[i] - code[i] * scale[i])^2     (qm = q - min)
float l2(const float* qm, const float* scale, const std::uint8_t* code, std::size_t n) noexcept;
// sum over i of qs[i] * code[i]                    (qs = q * scale)
float dot(const float* qs, const std::uint8_t* code, std::size_t n) noexcept;
}  // namespace scalar
namespace avx2 {
// Only call when aura::avx2::supported() is true.
float l2(const float* qm, const float* scale, const std::uint8_t* code, std::size_t n) noexcept;
float dot(const float* qs, const std::uint8_t* code, std::size_t n) noexcept;
}  // namespace avx2
}  // namespace sq8

}  // namespace aura
