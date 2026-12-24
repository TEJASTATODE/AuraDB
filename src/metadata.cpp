#include "aura/metadata.hpp"

#include <array>
#include <cstring>
#include <optional>
#include <stdexcept>

#include "aura/io.hpp"

namespace aura {

// ============================== Filter ==============================

Filter Filter::compare(Op op, std::string field, Value v) {
    return Filter(std::make_shared<const Node>(Node{op, std::move(field), {std::move(v)}, {}}));
}
Filter Filter::eq(std::string f, Value v) { return compare(Op::Eq, std::move(f), std::move(v)); }
Filter Filter::ne(std::string f, Value v) { return compare(Op::Ne, std::move(f), std::move(v)); }
Filter Filter::lt(std::string f, Value v) { return compare(Op::Lt, std::move(f), std::move(v)); }
Filter Filter::le(std::string f, Value v) { return compare(Op::Le, std::move(f), std::move(v)); }
Filter Filter::gt(std::string f, Value v) { return compare(Op::Gt, std::move(f), std::move(v)); }
Filter Filter::ge(std::string f, Value v) { return compare(Op::Ge, std::move(f), std::move(v)); }

Filter Filter::in(std::string field, std::vector<Value> values) {
    return Filter(std::make_shared<const Node>(Node{Op::In, std::move(field), std::move(values), {}}));
}
Filter Filter::exists(std::string field) {
    return Filter(std::make_shared<const Node>(Node{Op::Exists, std::move(field), {}, {}}));
}
Filter Filter::and_(std::vector<Filter> parts) {
    return Filter(std::make_shared<const Node>(Node{Op::And, {}, {}, std::move(parts)}));
}
Filter Filter::or_(std::vector<Filter> parts) {
    return Filter(std::make_shared<const Node>(Node{Op::Or, {}, {}, std::move(parts)}));
}
Filter Filter::not_(Filter inner) {
    return Filter(std::make_shared<const Node>(Node{Op::Not, {}, {}, {std::move(inner)}}));
}

namespace {

// <0, 0, >0 like strcmp; nullopt if the two values can't be compared.
std::optional<int> three_way(const Value& a, const Value& b) {
    auto as_number = [](const Value& v) -> std::optional<double> {
        if (const auto* i = std::get_if<std::int64_t>(&v)) return static_cast<double>(*i);
        if (const auto* d = std::get_if<double>(&v)) return *d;
        return std::nullopt;
    };
    if (const auto* x = std::get_if<std::int64_t>(&a)) {  // exact for big integers
        if (const auto* y = std::get_if<std::int64_t>(&b)) return (*x > *y) - (*x < *y);
    }
    const auto na = as_number(a), nb = as_number(b);
    if (na && nb) return (*na > *nb) - (*na < *nb);
    if (const auto* x = std::get_if<std::string>(&a)) {
        if (const auto* y = std::get_if<std::string>(&b)) return x->compare(*y) < 0 ? -1 : (*x == *y ? 0 : 1);
    }
    if (const auto* x = std::get_if<bool>(&a)) {
        if (const auto* y = std::get_if<bool>(&b)) return int{*x} - int{*y};
    }
    return std::nullopt;
}

}  // namespace

bool Filter::matches(const Metadata& m) const {
    const Node& n = *node_;
    switch (n.op) {
        case Op::And:
            for (const Filter& c : n.children)
                if (!c.matches(m)) return false;
            return true;
        case Op::Or:
            for (const Filter& c : n.children)
                if (c.matches(m)) return true;
            return false;
        case Op::Not:
            return !n.children[0].matches(m);
        default:
            break;
    }
    const auto it = m.find(n.field);
    if (it == m.end()) return false;
    if (n.op == Op::Exists) return true;
    if (n.op == Op::In) {
        for (const Value& v : n.values)
            if (three_way(it->second, v) == 0) return true;
        return false;
    }
    const auto c = three_way(it->second, n.values[0]);
    if (!c) return false;
    switch (n.op) {
        case Op::Eq: return *c == 0;
        case Op::Ne: return *c != 0;
        case Op::Lt: return *c < 0;
        case Op::Le: return *c <= 0;
        case Op::Gt: return *c > 0;
        case Op::Ge: return *c >= 0;
        default: return false;
    }
}

// ============================== Encoding ==============================
//
//   u32 field_count, then per field:
//   u32 name_len | name | u8 type (0 bool, 1 int, 2 double, 3 string) | value
//   value: bool = u8, int = i64, double = f64, string = u32 len | bytes

namespace {

template <typename T>
void put(std::string& out, const T& v) {
    out.append(reinterpret_cast<const char*>(&v), sizeof(T));
}

class Cursor {
public:
    explicit Cursor(std::string_view b) : b_(b) {}
    template <typename T>
    T get() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, b_.data() + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string text() {
        const auto len = get<std::uint32_t>();
        need(len);
        std::string s(b_.substr(pos_, len));
        pos_ += len;
        return s;
    }
    bool done() const { return pos_ == b_.size(); }

private:
    void need(std::size_t n) const {
        if (b_.size() - pos_ < n) throw std::runtime_error("metadata: damaged (too short)");
    }
    std::string_view b_;
    std::size_t pos_ = 0;
};

}  // namespace

std::string encode_metadata(const Metadata& m) {
    std::string out;
    put(out, static_cast<std::uint32_t>(m.size()));
    for (const auto& [name, value] : m) {
        put(out, static_cast<std::uint32_t>(name.size()));
        out += name;
        put(out, static_cast<std::uint8_t>(value.index()));
        std::visit(
            [&](const auto& v) {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, bool>) {
                    put(out, static_cast<std::uint8_t>(v));
                } else if constexpr (std::is_same_v<T, std::string>) {
                    put(out, static_cast<std::uint32_t>(v.size()));
                    out += v;
                } else {
                    put(out, v);
                }
            },
            value);
    }
    return out;
}

Metadata decode_metadata(std::string_view bytes) {
    Cursor c(bytes);
    Metadata m;
    const auto n = c.get<std::uint32_t>();
    for (std::uint32_t i = 0; i < n; ++i) {
        std::string name = c.text();
        switch (c.get<std::uint8_t>()) {
            case 0: {
                const auto b = c.get<std::uint8_t>();
                if (b > 1) throw std::runtime_error("metadata: damaged (bad bool)");
                m[std::move(name)] = b == 1;
                break;
            }
            case 1: m[std::move(name)] = c.get<std::int64_t>(); break;
            case 2: m[std::move(name)] = c.get<double>(); break;
            case 3: m[std::move(name)] = c.text(); break;
            default: throw std::runtime_error("metadata: damaged (bad type)");
        }
    }
    if (!c.done()) throw std::runtime_error("metadata: damaged (extra bytes)");
    return m;
}

// ============================== Files ==============================
//   magic "AURAMETA" | u32 version=1 | u64 count | count x (u64 id | u32 len | encoded) | u32 crc

namespace {
constexpr std::array<char, 8> kMetaMagic{'A', 'U', 'R', 'A', 'M', 'E', 'T', 'A'};
}

void save_metadata_file(const std::string& path,
                        const std::vector<std::pair<VectorId, const Metadata*>>& entries) {
    FileWriter out(path);
    out.write(kMetaMagic);
    out.write(std::uint32_t{1});
    out.write(static_cast<std::uint64_t>(entries.size()));
    for (const auto& [id, meta] : entries) {
        const std::string blob = encode_metadata(*meta);
        out.write(id);
        out.write(static_cast<std::uint32_t>(blob.size()));
        out.write_bytes(blob.data(), blob.size());
    }
    const std::uint32_t crc = out.crc();
    out.write(crc);
    out.commit();
}

std::unordered_map<VectorId, Metadata> load_metadata_file(const std::string& path) {
    FileReader in(path);
    if (in.read<std::array<char, 8>>() != kMetaMagic || in.read<std::uint32_t>() != 1) {
        throw std::runtime_error("'" + path + "' is not an AuraDB metadata file");
    }
    const auto count = in.read<std::uint64_t>();
    if (count > in.remaining() / 12) throw std::runtime_error("'" + path + "' is damaged");
    std::unordered_map<VectorId, Metadata> result;
    result.reserve(count);
    std::string blob;
    for (std::uint64_t i = 0; i < count; ++i) {
        const auto id = in.read<VectorId>();
        const auto len = in.read<std::uint32_t>();
        if (len > in.remaining()) throw std::runtime_error("'" + path + "' is damaged");
        blob.resize(len);
        in.read_bytes(blob.data(), len);
        result[id] = decode_metadata(blob);
    }
    const std::uint32_t computed = in.crc();
    if (in.read<std::uint32_t>() != computed || in.remaining() != 0) {
        throw std::runtime_error("'" + path + "' checksum mismatch (the file is damaged)");
    }
    return result;
}

}  // namespace aura
