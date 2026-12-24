// AVX2 + FMA distance kernels.
//
// Each function is compiled for AVX2 with a target attribute, so the rest of
// the program stays portable: a CPU without AVX2 never calls these
// (distance_kernels() checks at runtime) and falls back to scalar.

#include "aura/distance.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define AURA_HAS_X86 1
#else
#define AURA_HAS_X86 0
#endif

namespace aura::avx2 {

#if AURA_HAS_X86

#define AURA_AVX2 __attribute__((target("avx2,fma")))

namespace {

// Adds the 8 floats of an AVX register into one float.
AURA_AVX2 inline float horizontal_sum(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);                 // 4 floats
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);      // 2 useful floats
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);           // 1 float
    return _mm_cvtss_f32(sums);
}

}  // namespace

bool supported() noexcept {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

// Four independent accumulators (s0..s3): each FMA only waits for its own
// accumulator, so the CPU keeps several in flight at once instead of waiting
// for one long chain. 32 floats per loop iteration.
AURA_AVX2 float l2_squared(const float* a, const float* b, std::size_t dim) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
        s2 = _mm256_fmadd_ps(d2, d2, s2);
        s3 = _mm256_fmadd_ps(d3, d3, s3);
    }
    for (; i + 8 <= dim; i += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        s0 = _mm256_fmadd_ps(d, d, s0);
    }
    float sum = horizontal_sum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < dim; ++i) {  // leftover 0..7 floats (none when dim is padded)
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

AURA_AVX2 float inner_product(const float* a, const float* b, std::size_t dim) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= dim; i += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    }
    float sum = horizontal_sum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

#else  // not x86: AVX2 never available

bool supported() noexcept { return false; }
float l2_squared(const float* a, const float* b, std::size_t dim) noexcept {
    return scalar::l2_squared(a, b, dim);
}
float inner_product(const float* a, const float* b, std::size_t dim) noexcept {
    return scalar::inner_product(a, b, dim);
}

#endif

}  // namespace aura::avx2