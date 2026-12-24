#include "aura/distance.hpp"

#include <cmath>

namespace aura {

// ---------- Scalar reference versions ----------
namespace scalar {

float l2_squared(const float* a, const float* b, std::size_t dim) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

float inner_product(const float* a, const float* b, std::size_t dim) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

}  // namespace scalar

// ---------- Runtime dispatch ----------
namespace {

DistanceKernels pick_kernels() noexcept {
    if (avx2::supported()) {
        return {avx2::l2_squared, avx2::inner_product, "avx2"};
    }
    return {scalar::l2_squared, scalar::inner_product, "scalar"};
}

}  // namespace

const DistanceKernels& distance_kernels() noexcept {
    // Initialized once, thread-safely, on first call.
    static const DistanceKernels kernels = pick_kernels();
    return kernels;
}

float l2_squared(const float* a, const float* b, std::size_t dim) noexcept {
    return distance_kernels().l2_squared(a, b, dim);
}

float inner_product(const float* a, const float* b, std::size_t dim) noexcept {
    return distance_kernels().inner_product(a, b, dim);
}

void normalize(float* v, std::size_t dim) noexcept {
    const float norm = std::sqrt(inner_product(v, v, dim));
    if (norm == 0.0f) {
        return;
    }
    const float inv = 1.0f / norm;
    for (std::size_t i = 0; i < dim; ++i) {
        v[i] *= inv;
    }
}

}  // namespace aura