#include "aura/database.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <stdexcept>

#include "aura/io.hpp"
#include "aura/topk.hpp"

namespace aura {

namespace fs = std::filesystem;

namespace {

constexpr std::array<char, 8> kManifestMagic{'A', 'U', 'R', 'A', 'M', 'A', 'N', 'I'};
constexpr std::uint32_t kManifestVersion = 1;

struct Manifest {
    std::uint64_t next_segment_id = 0;
    std::vector<std::uint64_t> segments;
    std::vector<VectorId> deleted;
};

Manifest read_manifest(const std::string& path) {
    FileReader in(path);
    if (in.read<std::array<char, 8>>() != kManifestMagic) {
        throw std::runtime_error("'" + path + "' is not an AuraDB manifest");
    }
    if (in.read<std::uint32_t>() != kManifestVersion) {
        throw std::runtime_error("'" + path + "' has an unsupported manifest version");
    }
    Manifest m;
    m.next_segment_id = in.read<std::uint64_t>();
    const auto n_segments = in.read<std::uint64_t>();
    if (n_segments * 8 > in.remaining()) throw std::runtime_error("'" + path + "' is damaged");
    m.segments.resize(n_segments);
    in.read_into(std::span<std::uint64_t>(m.segments));
    const auto n_deleted = in.read<std::uint64_t>();
    if (n_deleted * 8 > in.remaining()) throw std::runtime_error("'" + path + "' is damaged");
    m.deleted.resize(n_deleted);
    in.read_into(std::span<VectorId>(m.deleted));
    const std::uint32_t computed = in.crc();
    if (in.read<std::uint32_t>() != computed) {
        throw std::runtime_error("'" + path + "' checksum mismatch (the file is damaged)");
    }
    return m;
}

}  // namespace

Database::Database(std::string dir, DatabaseOptions options)
    : dir_(std::move(dir)),
      options_(options),
      sealed_(std::make_shared<const SegmentList>()),
      pool_(std::make_unique<ThreadPool>(options.threads)) {}

Database::~Database() { stop_background_compaction(); }

std::string Database::segment_path(std::uint64_t id) const {
    return dir_ + "/seg_" + std::to_string(id) + ".aidx";
}

std::string Database::meta_path(std::uint64_t id) const {
    return dir_ + "/seg_" + std::to_string(id) + ".meta";
}

void Database::save_segment_metadata(std::uint64_t id, std::span<const VectorId> ids) {
    std::vector<std::pair<VectorId, const Metadata*>> entries;
    std::shared_lock del(deleted_mutex_);  // keeps the pointers valid while writing
    for (VectorId v : ids) {
        const auto it = metadata_.find(v);
        if (it != metadata_.end()) entries.emplace_back(v, &it->second);
    }
    save_metadata_file(meta_path(id), entries);
}

std::shared_ptr<const Database::SegmentList> Database::sealed() const {
    std::lock_guard lock(sealed_mutex_);
    return sealed_;
}

std::unique_ptr<Database> Database::open(const std::string& dir, DatabaseOptions options) {
    fs::create_directories(dir);
    auto db = std::unique_ptr<Database>(new Database(dir, options));
    const std::string manifest_path = dir + "/MANIFEST";

    // 1. MANIFEST: which segment files are part of the database.
    auto segments = std::make_shared<SegmentList>();
    std::unordered_set<std::string> live_files{"MANIFEST", "wal.log"};
    if (fs::exists(manifest_path)) {
        const Manifest m = read_manifest(manifest_path);
        db->next_segment_id_ = m.next_segment_id;
        for (std::uint64_t id : m.segments) {
            std::shared_ptr<const HnswIndex> index = HnswIndex::load(db->segment_path(id));
            if (options.dim != 0 && options.dim != index->dim()) {
                throw std::invalid_argument("Database: '" + dir + "' has dimension " +
                                            std::to_string(index->dim()) + ", not " +
                                            std::to_string(options.dim));
            }
            db->options_.dim = index->dim();
            index->for_each_live(
                [&](VectorId vid, std::span<const float>) { db->all_ids_.insert(vid); });
            segments->push_back({id, std::move(index)});
            live_files.insert("seg_" + std::to_string(id) + ".aidx");
            live_files.insert("seg_" + std::to_string(id) + ".meta");
            if (fs::exists(db->meta_path(id))) {  // absent in databases made before Step 7A
                for (auto& [vid, meta] : load_metadata_file(db->meta_path(id))) {
                    db->metadata_[vid] = std::move(meta);
                }
            }
        }
        db->deleted_.insert(m.deleted.begin(), m.deleted.end());
    }
    if (db->options_.dim == 0) {
        throw std::invalid_argument("Database: a new database needs options.dim");
    }
    // 2. Files not in the manifest are leftovers of an interrupted seal or
    //    compaction (or temp files): they never became part of the database.
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!live_files.contains(entry.path().filename().string())) {
            fs::remove(entry.path());
        }
    }
    db->sealed_ = std::move(segments);
    db->active_ = std::make_unique<HnswIndex>(db->options_.dim, db->options_.metric,
                                              db->options_.hnsw);

    // 3. WAL: replay every change made after the last seal.
    const std::string wal_path = dir + "/wal.log";
    WalReadResult log = read_wal(wal_path);
    for (const WalRecord& r : log.records) db->apply(r);
    db->replayed_ = log.records.size();
    if (log.torn_tail) truncate_wal(wal_path, log.valid_bytes);
    db->wal_ = std::make_unique<WalWriter>(wal_path);
    return db;
}

void Database::apply(const WalRecord& r) {
    // Idempotent: a crash between "manifest written" and "WAL emptied" replays
    // records that are already in a sealed segment; skipping them is correct.
    if (r.op == WalOp::Add) {
        if (r.vector.size() != options_.dim) {
            throw std::runtime_error("Database: WAL record has the wrong dimension");
        }
        if (all_ids_.insert(r.id).second) {
            if (!r.metadata.empty()) metadata_[r.id] = decode_metadata(r.metadata);
            active_->add(r.id, r.vector);
        }
    } else if (all_ids_.contains(r.id)) {
        deleted_.insert(r.id);
    }
}

void Database::add(VectorId id, std::span<const float> vec, const Metadata& metadata) {
    add_batch(std::span<const VectorId>(&id, 1), vec,
              metadata.empty() ? std::span<const Metadata>() : std::span<const Metadata>(&metadata, 1));
}

void Database::add_batch(std::span<const VectorId> ids, std::span<const float> vectors,
                         std::span<const Metadata> metadata) {
    std::lock_guard write(write_mutex_);
    const std::size_t dim = options_.dim;
    if (vectors.size() != ids.size() * dim) {
        throw std::invalid_argument("Database: expected dimension " + std::to_string(dim) + ", got " +
                                    std::to_string(ids.empty() ? vectors.size() : vectors.size() / ids.size()));
    }
    if (!metadata.empty() && metadata.size() != ids.size()) {
        throw std::invalid_argument("Database: metadata must be empty or one per id");
    }
    std::unordered_set<VectorId> batch;
    for (VectorId id : ids) {
        if (all_ids_.contains(id) || !batch.insert(id).second) {
            throw std::invalid_argument("Database: duplicate id " + std::to_string(id));
        }
    }
    static const Metadata kNone;
    auto meta_of = [&](std::size_t i) -> const Metadata& { return metadata.empty() ? kNone : metadata[i]; };

    // Work in chunks that end exactly where the active segment gets sealed:
    // sealing empties the WAL, so it must never hold records of vectors that
    // are not inside a segment yet.
    for (std::size_t start = 0; start < ids.size();) {
        const std::size_t room = options_.seal_threshold > active_->size()
                                     ? options_.seal_threshold - active_->size()
                                     : 1;
        const std::size_t end = std::min(ids.size(), start + room);
        // Log FIRST, then apply: if we crash in between, replay redoes the apply.
        for (std::size_t i = start; i < end; ++i) {
            const auto vec = vectors.subspan(i * dim, dim);
            const Metadata& m = meta_of(i);
            wal_->append(WalRecord{WalOp::Add, ids[i], std::vector<float>(vec.begin(), vec.end()),
                                   m.empty() ? std::string() : encode_metadata(m)});
        }
        if (options_.sync_every_write) wal_->sync();  // one fsync per chunk
        for (std::size_t i = start; i < end; ++i) {
            insert_locked(ids[i], vectors.subspan(i * dim, dim), meta_of(i));
        }
        if (active_->size() >= options_.seal_threshold) seal_locked();
        start = end;
    }
}

void Database::insert_locked(VectorId id, std::span<const float> vec, const Metadata& metadata) {
    if (!metadata.empty()) {  // metadata first: a search never sees the vector without it
        std::unique_lock del(deleted_mutex_);
        metadata_[id] = metadata;
    }
    {
        std::unique_lock active(active_mutex_);  // brief: only the small segment
        active_->add(id, vec);
    }
    all_ids_.insert(id);
}

std::optional<Metadata> Database::get_metadata(VectorId id) const {
    std::shared_lock del(deleted_mutex_);
    const auto it = metadata_.find(id);
    if (it == metadata_.end() || deleted_.contains(id)) return std::nullopt;
    return it->second;
}

bool Database::remove(VectorId id) {
    std::lock_guard write(write_mutex_);
    {
        std::shared_lock read(deleted_mutex_);
        if (!all_ids_.contains(id) || deleted_.contains(id)) return false;
    }
    wal_->append(WalRecord{WalOp::Remove, id, {}, {}});
    if (options_.sync_every_write) wal_->sync();
    std::unique_lock del(deleted_mutex_);
    deleted_.insert(id);
    return true;
}

std::vector<SearchResult> Database::search(std::span<const float> query, std::size_t k,
                                           std::size_t ef, const Filter* filter) const {
    return search_impl(query, k, filter, [ef](const HnswIndex&, const Segment*) { return ef; });
}

std::vector<SearchResult> Database::search_impl(std::span<const float> query, std::size_t k,
                                                const Filter* filter, const EfPolicy& ef_of) const {
    if (query.size() != options_.dim) {
        throw std::invalid_argument("Database: expected query dimension " +
                                    std::to_string(options_.dim));
    }
    // Deleted ids and metadata may not change while this search runs.
    std::shared_lock del(deleted_mutex_);

    // ---- Self-tuning plan for a filter (Step 7A) ----
    // Scan the metadata (in RAM) for matches, stopping once there are "many".
    //  - few matches  -> EXACT: compute the distance to each of them. Fast, and
    //                    it never misses one (a graph walk could, when the
    //                    allowed nodes are scattered few and far between).
    //  - many matches -> GRAPH search that skips non-matching nodes, with ef
    //                    widened by how rare matches are (rarer = look further).
    std::vector<VectorId> matching;
    bool exact = false;
    double widen = 1.0;
    if (filter != nullptr) {
        std::size_t scanned = 0;
        for (const auto& [id, meta] : metadata_) {
            ++scanned;
            if (!deleted_.contains(id) && filter->matches(meta)) {
                matching.push_back(id);
                if (matching.size() > options_.exact_search_limit) break;
            }
        }
        exact = matching.size() <= options_.exact_search_limit;
        if (!exact) {
            const double fraction = static_cast<double>(matching.size()) / static_cast<double>(scanned);
            widen = 1.0 / std::max(fraction, 1e-3);
        }
    }
    const IdFilter allowed = [this, filter](VectorId id) {
        if (deleted_.contains(id)) return false;
        if (filter == nullptr) return true;
        const auto it = metadata_.find(id);
        return it != metadata_.end() && filter->matches(it->second);
    };
    const IdFilter* graph_filter = (filter != nullptr || !deleted_.empty()) ? &allowed : nullptr;
    auto search_one = [&](const HnswIndex& index, const Segment* segment) {
        if (exact) return index.search_exact(query, k, matching);
        std::size_t ef = ef_of(index, segment);
        if (ef == 0) return index.search_brute(query, k, graph_filter);  // exact scan
        if (widen > 1.0) {
            const double widened = static_cast<double>(ef) * widen;
            ef = static_cast<std::size_t>(
                std::min(widened, static_cast<double>(std::max<std::size_t>(ef, 1024))));
        }
        return index.search(query, k, ef, graph_filter);
    };

    TopK top(k);
    std::shared_ptr<const SegmentList> segments;
    {
        // Take the sealed list WHILE holding the active segment, so a seal can't
        // move vectors between the two in the middle of this search.
        std::shared_lock active(active_mutex_);
        segments = sealed();
        for (const auto& r : search_one(*active_, nullptr)) top.push(r.id, r.distance);
    }
    // Sealed segments are immutable: no locks needed at all.
    for (const Segment& s : *segments) {
        for (const auto& r : search_one(*s.index, &s)) top.push(r.id, r.distance);
    }
    return top.take_sorted();
}

// ============================== Step 8A ==============================

void Database::check_target(double target_recall) const {
    if (!(target_recall > 0.0 && target_recall <= 1.0)) {
        throw std::invalid_argument("Database: target_recall must be in (0, 1]");
    }
}

RecallCurve Database::curve_for(const HnswIndex& index, const Segment* segment) const {
    std::vector<float> learned;  // a copy of the remembered queries, if there are enough
    std::size_t learned_count = 0;
    {
        std::lock_guard lock(tuning_mutex_);
        const bool can_learn = queries_seen_ >= kQueriesToLearn;
        const RecallCurve* cached = nullptr;
        if (segment != nullptr) {
            if (const auto it = sealed_curves_.find(segment->id); it != sealed_curves_.end()) {
                cached = &it->second;
            }
        } else if (active_curve_index_ == &index && index.size() < 2 * active_curve_size_) {
            cached = &active_curve_;  // still fresh: re-measured when the segment doubles
        }
        // Keep a cached curve, unless it can now be upgraded to one measured
        // with real queries.
        if (cached != nullptr && (cached->from_real_queries || !can_learn)) return *cached;
        if (can_learn) {
            learned = recent_queries_;
            learned_count = learned.size() / options_.dim;
        }
    }
    // Measure WITHOUT holding the lock (it takes a moment); two searches may
    // both measure the same segment once, which is harmless.
    RecallCurve curve = learned_count > 0 ? measure_recall_curve_with(index, learned, learned_count)
                                          : measure_recall_curve(index);
    std::lock_guard lock(tuning_mutex_);
    if (segment != nullptr) {
        sealed_curves_[segment->id] = curve;
    } else {
        active_curve_ = curve;
        active_curve_index_ = &index;
        active_curve_size_ = index.size();
    }
    return curve;
}

std::vector<SearchResult> Database::search_target(std::span<const float> query, std::size_t k,
                                                  double target_recall, const Filter* filter) const {
    check_target(target_recall);
    if (query.size() == options_.dim) {  // remember it, to learn what real queries look like
        std::lock_guard lock(tuning_mutex_);
        const std::size_t slot = queries_seen_ % kQueryMemory;
        if (recent_queries_.size() < (slot + 1) * options_.dim) recent_queries_.resize((slot + 1) * options_.dim);
        std::copy(query.begin(), query.end(), recent_queries_.begin() + static_cast<long>(slot * options_.dim));
        ++queries_seen_;
    }
    const std::size_t k_scale = std::max<std::size_t>(1, (k + 9) / 10);  // curves are for k = 10
    return search_impl(query, k, filter, [&](const HnswIndex& index, const Segment* segment) -> std::size_t {
        if (segment == nullptr && index.size() <= options_.active_exact_limit) return 0;
        const std::size_t ef = curve_for(index, segment).ef_for(target_recall) * k_scale;
        return std::max(ef, k);
    });
}

std::vector<Database::SegmentTuning> Database::tuning_report(double target_recall) const {
    check_target(target_recall);
    std::vector<SegmentTuning> report;
    std::shared_ptr<const SegmentList> segments;
    {
        std::shared_lock active(active_mutex_);
        segments = sealed();
        const std::size_t n = active_->size();
        if (n <= options_.active_exact_limit) {
            report.push_back({UINT64_MAX, n, 0, 1.0, false});
        } else {
            const RecallCurve c = curve_for(*active_, nullptr);
            report.push_back({UINT64_MAX, n, c.ef_for(target_recall), c.recall_for(target_recall),
                              c.from_real_queries});
        }
    }
    for (const Segment& s : *segments) {
        const RecallCurve c = curve_for(*s.index, &s);
        report.push_back({s.id, s.index->size(), c.ef_for(target_recall), c.recall_for(target_recall),
                          c.from_real_queries});
    }
    return report;
}

void Database::write_manifest_locked(const SegmentList& segments) {
    FileWriter out(dir_ + "/MANIFEST");
    out.write(kManifestMagic);
    out.write(kManifestVersion);
    out.write(next_segment_id_);
    out.write(static_cast<std::uint64_t>(segments.size()));
    for (const Segment& s : segments) out.write(s.id);
    std::vector<VectorId> deleted;
    {
        std::shared_lock del(deleted_mutex_);
        deleted.assign(deleted_.begin(), deleted_.end());
    }
    out.write(static_cast<std::uint64_t>(deleted.size()));
    out.write_span(std::span<const VectorId>(deleted));
    const std::uint32_t crc = out.crc();
    out.write(crc);
    out.commit();  // atomic: the old MANIFEST stays valid until this rename
}

void Database::seal_locked() {
    // 1. Save the active segment as a new file (crash-safe save from Step 4A).
    const std::uint64_t id = next_segment_id_++;
    if (options_.compress_segments) {
        // compress() changes the index, so searches must wait (a few ms).
        std::unique_lock active(active_mutex_);
        active_->compress();
    }
    active_->save(segment_path(id));
    {
        std::vector<VectorId> ids;
        active_->for_each_live([&](VectorId v, std::span<const float>) { ids.push_back(v); });
        save_segment_metadata(id, ids);  // before the MANIFEST names the segment
    }
    std::shared_ptr<const HnswIndex> frozen = HnswIndex::load(segment_path(id));

    // 2. Publish: new sealed list + empty active segment, atomically for searches.
    auto list = std::make_shared<SegmentList>(*sealed());
    list->push_back({id, std::move(frozen)});
    // 3. The MANIFEST makes the new file part of the database. Until this
    //    rename completes, a crash simply ignores the new file.
    write_manifest_locked(*list);
    {
        std::unique_lock active(active_mutex_);
        std::lock_guard s(sealed_mutex_);
        sealed_ = std::move(list);
        active_ = std::make_unique<HnswIndex>(options_.dim, options_.metric, options_.hnsw);
    }
    {
        std::lock_guard lock(tuning_mutex_);  // the old active segment is gone
        active_curve_index_ = nullptr;
    }
    // 4. Everything in the WAL is now inside segment files.
    wal_->reset();
}

void Database::checkpoint() {
    std::lock_guard write(write_mutex_);
    if (active_->size() > 0) {
        seal_locked();
    } else {
        write_manifest_locked(*sealed());  // persists deletes made since the last seal
        wal_->reset();
    }
}

bool Database::compact() {
    std::lock_guard one_at_a_time(compaction_mutex_);
    const std::shared_ptr<const SegmentList> before = sealed();
    if (before->size() < 2) return false;

    // 1. Collect the live vectors of every segment, WITHOUT blocking writers.
    std::unordered_set<VectorId> deleted_snapshot;
    {
        std::shared_lock del(deleted_mutex_);
        deleted_snapshot = deleted_;
    }
    std::vector<VectorId> ids;
    std::vector<VectorId> dropped;
    std::vector<float> data;
    for (const Segment& s : *before) {
        s.index->for_each_live([&](VectorId id, std::span<const float> v) {
            if (deleted_snapshot.contains(id)) {
                dropped.push_back(id);
            } else {
                ids.push_back(id);
                data.insert(data.end(), v.begin(), v.end());
            }
        });
    }
    // 2. Build the merged segment (the slow part) with all cores.
    auto merged = std::make_unique<HnswIndex>(options_.dim, options_.metric, options_.hnsw);
    merged->add_batch(ids, data, *pool_);
    if (options_.compress_segments) merged->compress();  // private: no locks needed

    // 3. Swap it in. Only this short part blocks writers.
    std::vector<std::uint64_t> old_files;
    {
        std::lock_guard write(write_mutex_);
        const std::uint64_t id = next_segment_id_++;
        merged->save(segment_path(id));
        save_segment_metadata(id, ids);
        std::shared_ptr<const HnswIndex> frozen = HnswIndex::load(segment_path(id));

        // Segments sealed WHILE we were building stay; the merged ones are replaced.
        auto list = std::make_shared<SegmentList>();
        const auto now = sealed();
        for (const Segment& s : *now) {
            bool was_merged = false;
            for (const Segment& b : *before) was_merged |= (b.id == s.id);
            if (was_merged) old_files.push_back(s.id);
            else list->push_back(s);
        }
        list->insert(list->begin(), Segment{id, std::move(frozen)});
        {
            // Deleted vectors that were physically dropped are gone for good.
            std::unique_lock del(deleted_mutex_);
            for (VectorId d : dropped) {
                deleted_.erase(d);
                all_ids_.erase(d);
                metadata_.erase(d);
            }
        }
        write_manifest_locked(*list);
        std::lock_guard s(sealed_mutex_);
        sealed_ = std::move(list);
    }
    // 4. Old files are no longer in the MANIFEST. Searches still using them keep
    //    their mapping alive; Linux frees the space when the last one finishes.
    {
        std::lock_guard lock(tuning_mutex_);
        for (std::uint64_t id : old_files) sealed_curves_.erase(id);
    }
    for (std::uint64_t id : old_files) {
        fs::remove(segment_path(id));
        fs::remove(meta_path(id));
    }
    return true;
}

void Database::start_background_compaction(std::chrono::milliseconds check_every) {
    stop_background_compaction();
    background_stop_ = false;
    background_ = std::thread([this, check_every] {
        std::unique_lock lock(background_mutex_);
        while (!background_cv_.wait_for(lock, check_every, [this] { return background_stop_; })) {
            lock.unlock();
            if (segment_count() > options_.max_segments) compact();
            lock.lock();
        }
    });
}

void Database::stop_background_compaction() {
    {
        std::lock_guard lock(background_mutex_);
        background_stop_ = true;
    }
    background_cv_.notify_all();
    if (background_.joinable()) background_.join();
}

void Database::sync() {
    std::lock_guard write(write_mutex_);
    wal_->sync();
}

std::size_t Database::size() const {
    std::lock_guard write(write_mutex_);
    std::shared_lock del(deleted_mutex_);
    return all_ids_.size() - deleted_.size();
}

std::size_t Database::segment_count() const { return sealed()->size(); }

std::size_t Database::wal_bytes() const {
    std::lock_guard write(write_mutex_);
    return wal_->size_bytes();
}

}  // namespace aura
