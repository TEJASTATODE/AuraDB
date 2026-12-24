#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "aura/hnsw_index.hpp"

namespace aura {

// Accuracy-target search (Step 8A): the user asks for a RECALL ("find at least
// 95% of the true nearest neighbours"), and AuraDB picks the search effort.
//
// HNSW's effort knob is ef: bigger = more accurate but slower. The right ef
// depends on the data, the dimension and the index size, so instead of asking
// the user, every segment MEASURES its own curve once:
//
//   1. take ~50 of its own vectors as test queries
//   2. find their true neighbours with exact search (the answer key)
//   3. search again with ef = 10, 16, 24, ... and score each against the key
//
//      ef:      10    16    24    32    48    64    96   ...
//      recall: 0.81  0.88  0.92  0.95  0.97  0.98  0.99  ...
//
// Then a search for "0.95" uses the smallest ef that reached 0.95 (here 32).
// Sealed segments never change, so each curve is measured once and reused.
// A query vector is excluded from its own answers, so the test is not too easy.
struct RecallCurve {
    std::vector<std::pair<std::size_t, double>> points;  // (ef, measured recall), ef increasing
    bool from_real_queries = false;  // false = measured with the segment's own vectors

    // Smallest measured ef whose recall reaches target; the largest ef if none does.
    std::size_t ef_for(double target) const;
    // Measured recall at the ef that ef_for(target) picks (0 if empty).
    double recall_for(double target) const;
};

// Measures index's curve with recall@k. Cost: `samples` exact searches, plus
// samples x (number of ef steps) graph searches. Stops early once recall >= 0.999.
RecallCurve measure_recall_curve(const HnswIndex& index, std::size_t k = 10,
                                 std::size_t samples = 50, std::uint64_t seed = 7);

// Same, but with REAL user queries (Step 8A, "learn from the workload"):
// queries are often not like the stored vectors (a question's embedding is
// not a document's), and a curve measured with them predicts recall better.
// queries = count vectors of index.dim() floats, back to back.
RecallCurve measure_recall_curve_with(const HnswIndex& index, std::span<const float> queries,
                                      std::size_t count, std::size_t k = 10);

}  // namespace aura
