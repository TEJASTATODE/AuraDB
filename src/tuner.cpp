#include "aura/tuner.hpp"

#include <algorithm>
#include <optional>
#include <random>

namespace aura {

std::size_t RecallCurve::ef_for(double target) const {
    for (const auto& [ef, recall] : points) {
        if (recall >= target) return ef;
    }
    return points.empty() ? 64 : points.back().first;
}

double RecallCurve::recall_for(double target) const {
    const std::size_t ef = ef_for(target);
    for (const auto& [e, recall] : points) {
        if (e == ef) return recall;
    }
    return 0.0;
}

namespace {

constexpr std::size_t kEfSteps[] = {10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024};

// Scores each ef step against exact answers. self[i] = the id to drop from
// query i's answers (its own vector), or nullopt for a real query.
RecallCurve score(const HnswIndex& index, const std::vector<std::span<const float>>& queries,
                  const std::vector<std::optional<VectorId>>& self, std::size_t k) {
    RecallCurve curve;
    auto trim = [k](std::vector<SearchResult> r, std::optional<VectorId> drop) {
        if (drop) std::erase_if(r, [&](const SearchResult& x) { return x.id == *drop; });
        if (r.size() > k) r.resize(k);
        return r;
    };
    std::vector<std::vector<SearchResult>> truth;
    std::size_t expected = 0;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        truth.push_back(trim(index.search_brute(queries[i], k + 1), self[i]));
        expected += truth.back().size();
    }
    if (expected == 0) return curve;
    for (std::size_t ef : kEfSteps) {
        std::size_t hits = 0;
        for (std::size_t i = 0; i < queries.size(); ++i) {
            for (const auto& f : trim(index.search(queries[i], k + 1, std::max(ef, k + 1)), self[i])) {
                for (const auto& t : truth[i]) hits += f.id == t.id;
            }
        }
        const double recall = static_cast<double>(hits) / static_cast<double>(expected);
        curve.points.emplace_back(ef, recall);
        if (recall >= 0.999) break;  // flat from here on
    }
    return curve;
}

}  // namespace

RecallCurve measure_recall_curve(const HnswIndex& index, std::size_t k, std::size_t samples,
                                 std::uint64_t seed) {
    // Pick sample vectors spread over the whole segment; each is a query whose
    // own vector is dropped from its answers (otherwise the test is too easy).
    std::size_t live = 0;
    index.for_each_live([&](VectorId, std::span<const float>) { ++live; });
    if (live < 2) return {};
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> pick(0, live - 1);
    std::vector<std::size_t> wanted(std::min(samples, live));
    for (auto& w : wanted) w = pick(rng);
    std::sort(wanted.begin(), wanted.end());
    wanted.erase(std::unique(wanted.begin(), wanted.end()), wanted.end());

    std::vector<std::vector<float>> vectors;
    std::vector<std::optional<VectorId>> self;
    std::size_t row = 0, next = 0;
    index.for_each_live([&](VectorId id, std::span<const float> v) {
        if (next < wanted.size() && row == wanted[next]) {
            vectors.emplace_back(v.begin(), v.end());
            self.emplace_back(id);
            ++next;
        }
        ++row;
    });
    std::vector<std::span<const float>> queries(vectors.begin(), vectors.end());
    return score(index, queries, self, k);
}

RecallCurve measure_recall_curve_with(const HnswIndex& index, std::span<const float> queries,
                                      std::size_t count, std::size_t k) {
    const std::size_t dim = index.dim();
    std::vector<std::span<const float>> q;
    for (std::size_t i = 0; i < count; ++i) q.push_back(queries.subspan(i * dim, dim));
    RecallCurve curve = score(index, q, std::vector<std::optional<VectorId>>(count), k);
    curve.from_real_queries = true;
    return curve;
}

}  // namespace aura
