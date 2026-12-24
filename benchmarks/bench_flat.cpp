// Micro-benchmarks: how fast are the building blocks?
// Every optimization in Step 2 is measured against these numbers.

#include <benchmark/benchmark.h>

#include <random>
#include <vector>

#include "aura/distance.hpp"
#include "aura/flat_index.hpp"

namespace {

std::vector<float> random_floats(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

// One distance computation: scalar reference vs AVX2 kernel.
template <aura::DistanceFn Fn>
void BM_Distance(benchmark::State& state) {
    const auto dim = static_cast<std::size_t>(state.range(0));
    const auto a = random_floats(dim, 1);
    const auto b = random_floats(dim, 2);
    for (auto _ : state) {
        benchmark::DoNotOptimize(Fn(a.data(), b.data(), dim));
    }
    state.SetItemsProcessed(state.iterations());
    state.SetBytesProcessed(state.iterations() * static_cast<int64_t>(2 * dim * sizeof(float)));
}
BENCHMARK(BM_Distance<aura::scalar::l2_squared>)->Name("L2/scalar")->Arg(128)->Arg(768)->Arg(1536);
BENCHMARK(BM_Distance<aura::avx2::l2_squared>)->Name("L2/avx2")->Arg(128)->Arg(768)->Arg(1536);
BENCHMARK(BM_Distance<aura::scalar::inner_product>)->Name("IP/scalar")->Arg(128)->Arg(768);
BENCHMARK(BM_Distance<aura::avx2::inner_product>)->Name("IP/avx2")->Arg(128)->Arg(768);

// One full exact search: n vectors, dim dimensions, top-10.
void BM_FlatSearch(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto dim = static_cast<std::size_t>(state.range(1));
    const auto data = random_floats(n * dim, 3);
    aura::FlatIndex index(dim, aura::Metric::L2);
    index.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        index.add(i, std::span<const float>(data.data() + i * dim, dim));
    }
    const auto query = random_floats(dim, 4);
    for (auto _ : state) {
        benchmark::DoNotOptimize(index.search(query, 10));
    }
    state.counters["vectors/s"] = benchmark::Counter(
        static_cast<double>(n) * static_cast<double>(state.iterations()), benchmark::Counter::kIsRate);
}
BENCHMARK(BM_FlatSearch)
    ->Args({10'000, 128})
    ->Args({100'000, 128})
    ->Args({10'000, 768})
    ->Args({100'000, 768})
    ->Unit(benchmark::kMillisecond);

}  // namespace

BENCHMARK_MAIN();