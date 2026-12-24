// Saving and loading an HnswIndex.
//
// FORMAT 1 (Step 4A, still readable): a plain stream, read with fread()
//   HEADER  magic "AURAHNSW" | version=1 | metric | dim | count | M |
//           ef_construction | seed | max_level | entry_point | deleted_count
//   BODY    ids | vectors (unpadded) | levels | deleted | layer-0 links | upper links
//   TRAILER CRC-32 of header + body | magic "AURAEND\0"
//
// FORMAT 2 (Step 4B, the default): built to be memory-mapped
//   HEADER  (192 bytes) the same fields + padded_dim + the OFFSET of every section
//   SECTIONS, each starting on a 64-byte boundary:
//           ids | vectors (PADDED rows, exactly as VectorStore lays them out) |
//           levels | deleted | layer-0 links | upper links
//   TRAILER CRC-32 of everything before it | magic "AURAEND\0"
//
// FORMAT 3 (Step 6, the default): format 2 + two more header fields (offset and
//   size of the SQ8 section) + the SQ8 section before the trailer:
//           min (padded_dim floats) | scale (padded_dim floats) | codes (count * padded_dim bytes)
//   An uncompressed index has an empty SQ8 section (size 0).
//
// Because the vector rows and layer-0 links are stored exactly as they sit in
// memory, a loaded index uses them IN PLACE: no copying, no reading up front.
//
// Every loader checks every field before trusting it: a corrupted file must
// never crash AuraDB or produce a graph pointing at nodes that don't exist.

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "aura/hnsw_index.hpp"
#include "aura/io.hpp"

namespace aura {

namespace {

constexpr std::array<char, 8> kMagic{'A', 'U', 'R', 'A', 'H', 'N', 'S', 'W'};
constexpr std::array<char, 8> kEndMagic{'A', 'U', 'R', 'A', 'E', 'N', 'D', '\0'};
constexpr std::size_t kHeaderV2Size = 192;
constexpr std::size_t kTrailerSize = sizeof(std::uint32_t) + sizeof(kEndMagic);

[[noreturn]] void corrupt(const std::string& path, const std::string& why) {
    throw std::runtime_error("HnswIndex::load: '" + path + "' is not a valid index file: " + why);
}

constexpr std::uint64_t align64(std::uint64_t x) { return (x + 63) / 64 * 64; }

// Where each section of a format-2/3 file starts. Everything is computed from
// a few numbers, so the loader can recompute it and compare: any mismatch
// means the header is damaged. (Format 2 has no SQ8 section: sq8_bytes = 0.)
struct Layout {
    std::uint64_t ids, vectors, levels, deleted, level0, upper, upper_bytes, sq8, sq8_bytes,
        trailer;
};

std::uint64_t sq8_section_bytes(std::uint64_t n, std::uint64_t pdim) {
    return 2 * pdim * sizeof(float) + n * pdim;  // min + scale + codes
}

Layout layout(std::uint64_t n, std::uint64_t pdim, std::uint64_t m0, std::uint64_t upper_bytes,
              std::uint64_t sq8_bytes) {
    Layout l{};
    l.ids = kHeaderV2Size;
    l.vectors = align64(l.ids + n * sizeof(std::uint64_t));
    l.levels = align64(l.vectors + n * pdim * sizeof(float));
    l.deleted = align64(l.levels + n);
    l.level0 = align64(l.deleted + n);
    l.upper = align64(l.level0 + n * (m0 + 1) * sizeof(InternalId));
    l.upper_bytes = upper_bytes;
    l.sq8 = align64(l.upper + upper_bytes);
    l.sq8_bytes = sq8_bytes;
    l.trailer = align64(l.sq8 + sq8_bytes);
    return l;
}

// Reads a T at `offset` of a mapped file, refusing to read past its end.
template <typename T>
T read_at(const MappedFile& f, std::uint64_t offset) {
    if (offset > f.size() || f.size() - offset < sizeof(T)) {
        corrupt(f.path(), "a field points past the end of the file");
    }
    T value;
    std::memcpy(&value, f.data() + offset, sizeof(T));
    return value;
}

void pad_to(FileWriter& out, std::uint64_t offset) {
    static constexpr std::array<char, 64> zeros{};
    while (out.bytes_written() < offset) {
        const auto gap = std::min<std::uint64_t>(offset - out.bytes_written(), zeros.size());
        out.write_bytes(zeros.data(), static_cast<std::size_t>(gap));
    }
}

}  // namespace

// ============================== SAVE ==============================

void HnswIndex::save(const std::string& path, std::uint32_t format_version) const {
    switch (format_version) {
        case 1:
        case 2:
            if (is_compressed()) {
                throw std::invalid_argument("HnswIndex::save: format " +
                                            std::to_string(format_version) +
                                            " can't store a compressed index (use format 3)");
            }
            format_version == 1 ? save_v1(path) : save_mapped(path, 2);
            return;
        case 3:
            save_mapped(path, 3);
            return;
        default:
            throw std::invalid_argument("HnswIndex::save: unknown format version " +
                                        std::to_string(format_version));
    }
}

void HnswIndex::save_v1(const std::string& path) const {
    const std::size_t n = store_.size();
    const std::size_t dim = store_.dim();
    FileWriter out(path);

    out.write(kMagic);
    out.write(std::uint32_t{1});
    out.write(static_cast<std::uint32_t>(store_.metric()));
    out.write(static_cast<std::uint64_t>(dim));
    out.write(static_cast<std::uint64_t>(n));
    out.write(static_cast<std::uint64_t>(params_.M));
    out.write(static_cast<std::uint64_t>(params_.ef_construction));
    out.write(static_cast<std::uint64_t>(params_.seed));
    out.write(static_cast<std::int32_t>(max_level_));
    out.write(static_cast<std::uint32_t>(entry_point_));
    out.write(static_cast<std::uint64_t>(deleted_count_));

    for (std::size_t i = 0; i < n; ++i) {
        out.write(static_cast<std::uint64_t>(store_.id_at(static_cast<InternalId>(i))));
    }
    for (std::size_t i = 0; i < n; ++i) {
        out.write_span(std::span<const float>(store_.row(static_cast<InternalId>(i)), dim));
    }
    out.write_span(std::span<const std::uint8_t>(levels_));
    out.write_span(std::span<const std::uint8_t>(deleted_));
    out.write_span(std::span<const InternalId>(level0_.data(), n * (m0_ + 1)));
    for (std::size_t i = 0; i < n; ++i) {
        for (const auto& links : upper_[i]) {
            out.write(static_cast<std::uint32_t>(links.size()));
            out.write_span(std::span<const InternalId>(links));
        }
    }

    const std::uint32_t crc = out.crc();
    out.write(crc);
    out.write(kEndMagic);
    out.commit();
}

void HnswIndex::save_mapped(const std::string& path, std::uint32_t version) const {
    const std::size_t n = store_.size();
    const std::size_t pdim = store_.padded_dim();

    std::uint64_t upper_bytes = 0;
    for (std::size_t i = 0; i < n; ++i) {
        for (const auto& links : upper_[i]) {
            upper_bytes += sizeof(std::uint32_t) + links.size() * sizeof(InternalId);
        }
    }
    const std::uint64_t sq8_bytes = is_compressed() ? sq8_section_bytes(n, pdim) : 0;
    const Layout l = layout(n, pdim, m0_, upper_bytes, sq8_bytes);
    FileWriter out(path);

    // ---- Header ----
    out.write(kMagic);
    out.write(version);
    out.write(static_cast<std::uint32_t>(store_.metric()));
    out.write(static_cast<std::uint64_t>(store_.dim()));
    out.write(static_cast<std::uint64_t>(pdim));
    out.write(static_cast<std::uint64_t>(n));
    out.write(static_cast<std::uint64_t>(params_.M));
    out.write(static_cast<std::uint64_t>(params_.ef_construction));
    out.write(static_cast<std::uint64_t>(params_.seed));
    out.write(static_cast<std::int32_t>(max_level_));
    out.write(static_cast<std::uint32_t>(entry_point_));
    out.write(static_cast<std::uint64_t>(deleted_count_));
    for (std::uint64_t off : {l.ids, l.vectors, l.levels, l.deleted, l.level0, l.upper,
                              l.upper_bytes}) {
        out.write(off);
    }
    if (version >= 3) {
        out.write(l.sq8);
        out.write(l.sq8_bytes);
    }
    out.write(l.trailer);

    // ---- Sections, each padded to its 64-byte-aligned offset ----
    pad_to(out, l.ids);
    for (std::size_t i = 0; i < n; ++i) {
        out.write(static_cast<std::uint64_t>(store_.id_at(static_cast<InternalId>(i))));
    }
    pad_to(out, l.vectors);
    for (std::size_t i = 0; i < n; ++i) {  // padded rows, exactly as in memory
        out.write_span(std::span<const float>(store_.row(static_cast<InternalId>(i)), pdim));
    }
    pad_to(out, l.levels);
    out.write_span(std::span<const std::uint8_t>(levels_));
    pad_to(out, l.deleted);
    out.write_span(std::span<const std::uint8_t>(deleted_));
    pad_to(out, l.level0);
    out.write_span(std::span<const InternalId>(level0_.data(), n * (m0_ + 1)));
    pad_to(out, l.upper);
    for (std::size_t i = 0; i < n; ++i) {
        for (const auto& links : upper_[i]) {
            out.write(static_cast<std::uint32_t>(links.size()));
            out.write_span(std::span<const InternalId>(links));
        }
    }
    if (sq8_bytes > 0) {
        pad_to(out, l.sq8);
        out.write_span(std::span<const float>(sq8_->min()));
        out.write_span(std::span<const float>(sq8_->scale()));
        out.write_span(std::span<const std::uint8_t>(codes_.data(), n * pdim));
    }
    pad_to(out, l.trailer);

    // ---- Trailer ----
    const std::uint32_t crc = out.crc();
    out.write(crc);
    out.write(kEndMagic);
    out.commit();
}

// ============================== LOAD ==============================

std::unique_ptr<HnswIndex> HnswIndex::load(const std::string& path, LoadOptions options) {
    auto file = MappedFile::open(path);
    if (file->size() < sizeof(kMagic) + sizeof(std::uint32_t) ||
        read_at<std::array<char, 8>>(*file, 0) != kMagic) {
        corrupt(path, "wrong magic bytes (not an AuraDB HNSW file)");
    }
    // The version field decides which reader understands this file.
    const auto version = read_at<std::uint32_t>(*file, sizeof(kMagic));
    switch (version) {
        case 1:
            file.reset();
            return load_v1(path);  // old stream format: always fully read + verified
        case 2:
        case 3:
            return load_mapped(std::move(file), version, options);
        default:
            corrupt(path, "unsupported format version " + std::to_string(version));
    }
}

void HnswIndex::validate_loaded_nodes(const std::string& path, int max_level,
                                      std::uint64_t deleted_count) const {
    const std::size_t n = store_.size();
    std::uint64_t counted_deleted = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (levels_[i] > max_level) corrupt(path, "node level above max level");
        if (deleted_[i] > 1) corrupt(path, "bad delete flag");
        counted_deleted += deleted_[i];
        const InternalId* block = level0_.data() + i * (m0_ + 1);
        if (block[0] > m0_) corrupt(path, "too many layer-0 links");
        for (std::size_t j = 1; j <= block[0]; ++j) {
            if (block[j] >= n) corrupt(path, "layer-0 link to a node that doesn't exist");
        }
    }
    if (counted_deleted != deleted_count) corrupt(path, "delete count mismatch");
}

std::unique_ptr<HnswIndex> HnswIndex::load_v1(const std::string& path) {
    FileReader in(path);
    (void)in.read<std::array<char, 8>>();  // magic, already checked
    (void)in.read<std::uint32_t>();        // version, already checked
    const auto metric = in.read<std::uint32_t>();
    const auto dim = in.read<std::uint64_t>();
    const auto n = in.read<std::uint64_t>();
    HnswParams params;
    params.M = in.read<std::uint64_t>();
    params.ef_construction = in.read<std::uint64_t>();
    params.seed = in.read<std::uint64_t>();
    const auto max_level = in.read<std::int32_t>();
    const auto entry_point = in.read<std::uint32_t>();
    const auto deleted_count = in.read<std::uint64_t>();

    if (metric > static_cast<std::uint32_t>(Metric::Cosine)) corrupt(path, "bad metric");
    if (dim == 0 || dim > 65536) corrupt(path, "bad dimension");
    if (params.M < 2 || params.M > 1024 || params.ef_construction < params.M) {
        corrupt(path, "bad HNSW parameters");
    }
    if (n > std::numeric_limits<InternalId>::max()) corrupt(path, "too many vectors");
    if (max_level < -1 || max_level > 30) corrupt(path, "bad max level");
    if ((n == 0) != (max_level == -1)) corrupt(path, "count and max level disagree");
    if (n > 0 && entry_point >= n) corrupt(path, "entry point out of range");
    if (n * dim * sizeof(float) > in.remaining()) corrupt(path, "file too short for its vectors");

    auto index = std::make_unique<HnswIndex>(dim, static_cast<Metric>(metric), params);
    HnswIndex& h = *index;
    h.reserve(n);

    std::vector<std::uint64_t> ids(n);
    in.read_into(std::span<std::uint64_t>(ids));
    std::vector<float> row(dim);
    for (std::size_t i = 0; i < n; ++i) {
        in.read_into(std::span<float>(row));
        h.store_.add(ids[i], row);
    }
    h.levels_.resize(n);
    in.read_into(std::span<std::uint8_t>(h.levels_));
    h.deleted_.resize(n);
    in.read_into(std::span<std::uint8_t>(h.deleted_));
    h.level0_.resize(n * (h.m0_ + 1), 0);
    in.read_into(std::span<InternalId>(h.level0_.data(), h.level0_.size()));
    h.validate_loaded_nodes(path, max_level, deleted_count);

    h.upper_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        h.upper_[i].resize(h.levels_[i]);
        for (auto& links : h.upper_[i]) {
            const auto count = in.read<std::uint32_t>();
            if (count > params.M) corrupt(path, "too many upper-layer links");
            links.resize(count);
            in.read_into(std::span<InternalId>(links));
            for (InternalId nb : links) {
                if (nb >= n) corrupt(path, "upper-layer link to a node that doesn't exist");
            }
        }
    }

    const std::uint32_t computed = in.crc();
    if (in.read<std::uint32_t>() != computed) corrupt(path, "checksum mismatch (the file is damaged)");
    if (in.read<std::array<char, 8>>() != kEndMagic) corrupt(path, "missing end marker");
    if (in.remaining() != 0) corrupt(path, "unexpected bytes after the end marker");

    h.max_level_ = max_level;
    h.entry_point_ = entry_point;
    h.deleted_count_ = deleted_count;
    h.ensure_locks(n);
    h.rng_.seed(params.seed + n);
    return index;
}

std::unique_ptr<HnswIndex> HnswIndex::load_mapped(std::shared_ptr<MappedFile> file,
                                                  std::uint32_t version, LoadOptions options) {
    const MappedFile& f = *file;
    const std::string& path = f.path();
    if (f.size() < kHeaderV2Size + kTrailerSize) corrupt(path, "file too short");

    // ---- Header ----
    std::uint64_t pos = sizeof(kMagic) + sizeof(std::uint32_t);
    auto next = [&](auto tag) {
        using T = decltype(tag);
        const T v = read_at<T>(f, pos);
        pos += sizeof(T);
        return v;
    };
    const auto metric = next(std::uint32_t{});
    const auto dim = next(std::uint64_t{});
    const auto pdim = next(std::uint64_t{});
    const auto n = next(std::uint64_t{});
    HnswParams params;
    params.M = next(std::uint64_t{});
    params.ef_construction = next(std::uint64_t{});
    params.seed = next(std::uint64_t{});
    const auto max_level = next(std::int32_t{});
    const auto entry_point = next(std::uint32_t{});
    const auto deleted_count = next(std::uint64_t{});
    Layout stored{};
    for (std::uint64_t* field : {&stored.ids, &stored.vectors, &stored.levels, &stored.deleted,
                                 &stored.level0, &stored.upper, &stored.upper_bytes}) {
        *field = next(std::uint64_t{});
    }
    if (version >= 3) {
        stored.sq8 = next(std::uint64_t{});
        stored.sq8_bytes = next(std::uint64_t{});
    } else {  // format 2: no SQ8 section, it would sit right where the trailer is
        stored.sq8 = align64(stored.upper + stored.upper_bytes);
        stored.sq8_bytes = 0;
    }
    stored.trailer = next(std::uint64_t{});

    if (metric > static_cast<std::uint32_t>(Metric::Cosine)) corrupt(path, "bad metric");
    if (dim == 0 || dim > 65536) corrupt(path, "bad dimension");
    if (pdim != padded_dim(dim)) corrupt(path, "padded dimension doesn't match dimension");
    if (params.M < 2 || params.M > 1024 || params.ef_construction < params.M) {
        corrupt(path, "bad HNSW parameters");
    }
    if (n > std::numeric_limits<InternalId>::max()) corrupt(path, "too many vectors");
    if (max_level < -1 || max_level > 30) corrupt(path, "bad max level");
    if ((n == 0) != (max_level == -1)) corrupt(path, "count and max level disagree");
    if (n > 0 && entry_point >= n) corrupt(path, "entry point out of range");
    if (stored.upper_bytes > f.size()) corrupt(path, "bad upper-layer size");
    const bool compressed = stored.sq8_bytes != 0;
    if (compressed && stored.sq8_bytes != sq8_section_bytes(n, pdim)) {
        corrupt(path, "bad SQ8 section size");
    }

    // Recompute where every section MUST be, and compare with the header.
    const std::uint64_t m0 = 2 * params.M;
    const Layout expected = layout(n, pdim, m0, stored.upper_bytes, stored.sq8_bytes);
    if (std::memcmp(&expected, &stored, sizeof(Layout)) != 0) {
        corrupt(path, "section offsets don't match the header");
    }
    if (expected.trailer + kTrailerSize != f.size()) {
        corrupt(path, "file size doesn't match its header (truncated or extended)");
    }
    if (read_at<std::array<char, 8>>(f, expected.trailer + sizeof(std::uint32_t)) != kEndMagic) {
        corrupt(path, "missing end marker");
    }

    // ---- Optional: full checksum (reads every byte once) ----
    if (options.verify_checksum) {
        f.advise_sequential();
        const std::uint32_t computed = crc32_update(0, f.data(), expected.trailer);
        if (read_at<std::uint32_t>(f, expected.trailer) != computed) {
            corrupt(path, "checksum mismatch (the file is damaged)");
        }
    }
    // Searches jump around the graph: tell the OS not to read ahead.
    f.advise_random();

    auto index = std::make_unique<HnswIndex>(dim, static_cast<Metric>(metric), params);
    HnswIndex& h = *index;
    std::byte* base = file->mutable_data();

    // ---- Small sections: copy (a few MB) ----
    std::vector<VectorId> ids(n);
    if (n > 0) {  // memcpy must never get a null pointer, even for 0 bytes
        std::memcpy(ids.data(), base + expected.ids, n * sizeof(std::uint64_t));
    }
    h.levels_.assign(reinterpret_cast<const std::uint8_t*>(base + expected.levels),
                     reinterpret_cast<const std::uint8_t*>(base + expected.levels) + n);
    h.deleted_.assign(reinterpret_cast<const std::uint8_t*>(base + expected.deleted),
                      reinterpret_cast<const std::uint8_t*>(base + expected.deleted) + n);

    // ---- Big sections: use IN PLACE (zero-copy) ----
    // The mapping starts on a page boundary and each section on a 64-byte
    // boundary, so rows keep the cache-line alignment SIMD expects.
    h.store_.attach_external(reinterpret_cast<const float*>(base + expected.vectors), ids);
    h.level0_.attach(reinterpret_cast<InternalId*>(base + expected.level0), n * (m0 + 1));

    h.validate_loaded_nodes(path, max_level, deleted_count);

    // ---- Upper layers: parse (only ~6% of nodes have any) ----
    h.upper_.resize(n);
    std::uint64_t cursor = expected.upper;
    const std::uint64_t upper_end = expected.upper + stored.upper_bytes;
    for (std::size_t i = 0; i < n; ++i) {
        h.upper_[i].resize(h.levels_[i]);
        for (auto& links : h.upper_[i]) {
            if (cursor + sizeof(std::uint32_t) > upper_end) corrupt(path, "upper layers cut short");
            const auto count = read_at<std::uint32_t>(f, cursor);
            cursor += sizeof(std::uint32_t);
            if (count > params.M) corrupt(path, "too many upper-layer links");
            if (cursor + count * sizeof(InternalId) > upper_end) {
                corrupt(path, "upper layers cut short");
            }
            links.resize(count);
            if (count > 0) {  // memcpy must never get a null pointer, even for 0 bytes
                std::memcpy(links.data(), base + cursor, count * sizeof(InternalId));
            }
            cursor += count * sizeof(InternalId);
            for (InternalId nb : links) {
                if (nb >= n) corrupt(path, "upper-layer link to a node that doesn't exist");
            }
        }
    }
    if (cursor != upper_end) corrupt(path, "upper-layer size mismatch");

    // ---- SQ8 (format 3): small min/scale copied, codes used in place ----
    if (compressed) {
        std::vector<float> lo(pdim);
        std::vector<float> scale(pdim);
        std::memcpy(lo.data(), base + expected.sq8, pdim * sizeof(float));
        std::memcpy(scale.data(), base + expected.sq8 + pdim * sizeof(float), pdim * sizeof(float));
        for (std::size_t d = 0; d < pdim; ++d) {
            if (!std::isfinite(lo[d]) || !std::isfinite(scale[d]) || scale[d] < 0.0f) {
                corrupt(path, "bad SQ8 parameters");
            }
            if (d >= dim && (lo[d] != 0.0f || scale[d] != 0.0f)) {
                corrupt(path, "bad SQ8 padding");
            }
        }
        h.sq8_ = std::make_unique<Sq8Quantizer>(std::move(lo), std::move(scale));
        h.codes_.attach(reinterpret_cast<std::uint8_t*>(base + expected.sq8 + 2 * pdim * sizeof(float)),
                        n * pdim);
    }

    h.max_level_ = max_level;
    h.entry_point_ = entry_point;
    h.deleted_count_ = deleted_count;
    h.ensure_locks(n);
    h.rng_.seed(params.seed + n);
    h.mapping_ = std::move(file);  // keep the mapping alive as long as the index
    return index;
}

}  // namespace aura
