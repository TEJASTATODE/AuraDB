#pragma once

#include <cstddef>

namespace aura {

// ---- Public API: picks the fastest version this CPU supports ----

// sum over i of (a[i] - b[i])^2
float l2_squared(const float* a, const float* b, std::size_t dim) noexcept;

// sum over i of a[i] * b[i]
float inner_product(const float* a, const float* b, std::size_t dim) noexcept;

// Scales v to length 1, in place. A zero vector is left unchanged.
void normalize(float* v, std::size_t dim) noexcept;

// ---- Kernel table: for hot loops ----
// Hot loops (search) fetch the function pointers ONCE, then call them
// millions of times with no per-call selection cost.
using DistanceFn = float (*)(const float*, const float*, std::size_t) noexcept;

struct DistanceKernels {
    DistanceFn l2_squared;
    DistanceFn inner_product;
    const char* name;  // "avx2" or "scalar": printed by tools and benchmarks
};

// Chosen once, on first use, by checking the CPU at runtime.
const DistanceKernels& distance_kernels() noexcept;

// ---- Individual implementations (used by tests and benchmarks) ----
namespace scalar {
float l2_squared(const float* a, const float* b, std::size_t dim) noexcept;
float inner_product(const float* a, const float* b, std::size_t dim) noexcept;
}  // namespace scalar

namespace avx2 {
// True if this CPU can run the AVX2 + FMA versions.
bool supported() noexcept;
// Only call these when supported() is true.
float l2_squared(const float* a, const float* b, std::size_t dim) noexcept;
float inner_product(const float* a, const float* b, std::size_t dim) noexcept;
}  // namespace avx2

}  // namespace aura