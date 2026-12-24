#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include "aura/common.hpp"

namespace aura {

// Metadata (Step 7A): a few named fields attached to a vector, e.g.
//   {"category": "shoes", "price": 49.9, "stock": 3, "on_sale": true}
using Value = std::variant<bool, std::int64_t, double, std::string>;
using Metadata = std::map<std::string, Value>;

// A condition on metadata, built from small pieces:
//
//   Filter f = Filter::eq("category", "shoes") && Filter::lt("price", 100.0);
//
// Rules: a field that is missing never matches (except inside not_()).
// Numbers compare across types (3 == 3.0). Strings compare by text order.
// Comparing different kinds (string < number) simply doesn't match.
class Filter {
public:
    enum class Op : std::uint8_t { Eq, Ne, Lt, Le, Gt, Ge, In, Exists, And, Or, Not };

    static Filter eq(std::string field, Value v);
    static Filter ne(std::string field, Value v);
    static Filter lt(std::string field, Value v);
    static Filter le(std::string field, Value v);
    static Filter gt(std::string field, Value v);
    static Filter ge(std::string field, Value v);
    static Filter in(std::string field, std::vector<Value> values);
    static Filter exists(std::string field);
    static Filter and_(std::vector<Filter> parts);
    static Filter or_(std::vector<Filter> parts);
    static Filter not_(Filter inner);

    friend Filter operator&&(Filter a, Filter b) { return and_({std::move(a), std::move(b)}); }
    friend Filter operator||(Filter a, Filter b) { return or_({std::move(a), std::move(b)}); }
    friend Filter operator!(Filter a) { return not_(std::move(a)); }

    bool matches(const Metadata& m) const;

private:
    struct Node {
        Op op;
        std::string field;
        std::vector<Value> values;     // 1 value for comparisons, many for In
        std::vector<Filter> children;  // And, Or, Not
    };
    explicit Filter(std::shared_ptr<const Node> node) : node_(std::move(node)) {}
    static Filter compare(Op op, std::string field, Value v);
    std::shared_ptr<const Node> node_;  // immutable: cheap to copy and share between threads
};

// Compact binary form, used by the WAL and the segment metadata files.
std::string encode_metadata(const Metadata& m);
Metadata decode_metadata(std::string_view bytes);  // throws std::runtime_error if damaged

// Metadata of many vectors in one crash-safe file ("seg_<n>.meta", next to its segment).
void save_metadata_file(const std::string& path,
                        const std::vector<std::pair<VectorId, const Metadata*>>& entries);
std::unordered_map<VectorId, Metadata> load_metadata_file(const std::string& path);

}  // namespace aura
