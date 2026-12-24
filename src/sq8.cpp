#include "aura/sq8.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "aura/distance.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define AURA_SQ8_X86 1
#else
#define AURA_SQ8_X86 0
#endif

namespace aura {

// ============================== Kernels ==============================

namespace sq8::scalar {

float l2(const float* qm, const float* scale, const std::uint8_t* code, std::size_t n) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float d = qm[i] - static_cast<float>(code[i]) * scale[i];
        sum += d * d;
    }
    return sum;
}

float dot(const float* qs, const std::uint8_t* code, std::size_t n) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) sum += qs[i] * static_cast<float>(code[i]);
    return sum;
}

}  // namespace sq8::scalar

namespace sq8::avx2 {

#if AURA_SQ8_X86
#define AURA_AVX2 __attribute__((target("avx2,fma")))

namespace {
AURA_AVX2 inline float hsum(__m256 v) noexcept {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}
// 8 bytes -> 8 floats (zero-extend to int32, then convert).
AURA_AVX2 inline __m256 bytes_to_floats(__m128i bytes) noexcept {
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
}
}  // namespace

// 16 codes per iteration (one 16-byte load), two independent accumulators.
AURA_AVX2 float l2(const float* qm, const float* scale, const std::uint8_t* code,
                   std::size_t n) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code + i));
        const __m256 c0 = bytes_to_floats(c);
        const __m256 c1 = bytes_to_floats(_mm_srli_si128(c, 8));
        // d = qm - c * scale   (one fused instruction)
        const __m256 d0 = _mm256_fnmadd_ps(c0, _mm256_loadu_ps(scale + i), _mm256_loadu_ps(qm + i));
        const __m256 d1 =
            _mm256_fnmadd_ps(c1, _mm256_loadu_ps(scale + i + 8), _mm256_loadu_ps(qm + i + 8));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
    }
    float sum = hsum(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) {  // none when n is padded to 16
        const float d = qm[i] - static_cast<float>(code[i]) * scale[i];
        sum += d * d;
    }
    return sum;
}

AURA_AVX2 float dot(const float* qs, const std::uint8_t* code, std::size_t n) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code + i));
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(qs + i), bytes_to_floats(c), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(qs + i + 8), bytes_to_floats(_mm_srli_si128(c, 8)),
                             s1);
    }
    float sum = hsum(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) sum += qs[i] * static_cast<float>(code[i]);
    return sum;
}

#else
float l2(const float* qm, const float* scale, const std::uint8_t* code, std::size_t n) noexcept {
    return scalar::l2(qm, scale, code, n);
}
float dot(const float* qs, const std::uint8_t* code, std::size_t n) noexcept {
    return scalar::dot(qs, code, n);
}
#endif

}  // namespace sq8::avx2

// ============================== Quantizer ==============================

Sq8Quantizer::Sq8Quantizer(std::vector<float> min, std::vector<float> scale)
    : min_(std::move(min)), scale_(std::move(scale)) {
    if (min_.size() != scale_.size() || min_.size() % kDimPadding != 0) {
        throw std::invalid_argument("Sq8Quantizer: bad min/scale sizes");
    }
}

Sq8Quantizer Sq8Quantizer::train(const float* rows, std::size_t n, std::size_t stride,
                                 std::size_t dim, std::size_t pdim) {
    std::vector<float> lo(pdim, 0.0f);
    std::vector<float> scale(pdim, 0.0f);  // padding dims: min = scale = 0 -> decode to 0
    if (n == 0) return Sq8Quantizer(std::move(lo), std::move(scale));
    std::vector<float> hi(dim, -std::numeric_limits<float>::infinity());
    std::fill_n(lo.begin(), dim, std::numeric_limits<float>::infinity());
    for (std::size_t i = 0; i < n; ++i) {
        const float* row = rows + i * stride;
        for (std::size_t d = 0; d < dim; ++d) {
            lo[d] = std::min(lo[d], row[d]);
            hi[d] = std::max(hi[d], row[d]);
        }
    }
    for (std::size_t d = 0; d < dim; ++d) scale[d] = (hi[d] - lo[d]) / 255.0f;
    return Sq8Quantizer(std::move(lo), std::move(scale));
}

void Sq8Quantizer::encode(const float* row, std::uint8_t* code) const noexcept {
    for (std::size_t d = 0; d < min_.size(); ++d) {
        if (scale_[d] <= 0.0f) {  // constant dimension (or padding)
            code[d] = 0;
            continue;
        }
        const float c = std::nearbyint((row[d] - min_[d]) / scale_[d]);
        code[d] = static_cast<std::uint8_t>(std::clamp(c, 0.0f, 255.0f));
    }
}

void Sq8Quantizer::decode(const std::uint8_t* code, float* row) const noexcept {
    for (std::size_t d = 0; d < min_.size(); ++d) {
        row[d] = min_[d] + static_cast<float>(code[d]) * scale_[d];
    }
}

Sq8Query Sq8Quantizer::prepare(const float* query, Metric metric) const {
    const std::size_t pdim = min_.size();
    Sq8Query q;
    q.metric = metric;
    q.pdim = pdim;
    q.scale = scale_.data();
    q.a.resize(pdim);
    if (metric == Metric::L2) {
        for (std::size_t d = 0; d < pdim; ++d) q.a[d] = query[d] - min_[d];
    } else {
        // dot(q, min + c*scale) = dot(q, min) + sum(q*scale * c)
        for (std::size_t d = 0; d < pdim; ++d) {
            q.a[d] = query[d] * scale_[d];
            q.bias += query[d] * min_[d];
        }
    }
    const bool fast = avx2::supported();  // same runtime check as the float kernels
    q.l2 = fast ? &sq8::avx2::l2 : &sq8::scalar::l2;
    q.dot = fast ? &sq8::avx2::dot : &sq8::scalar::dot;
    return q;
}

}  // namespace aura
