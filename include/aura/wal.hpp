#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "aura/common.hpp"

namespace aura {

// One change to the database, as written in the write-ahead log.
enum class WalOp : std::uint8_t { Add = 1, Remove = 2 };

struct WalRecord {
    WalOp op;
    VectorId id;
    std::vector<float> vector;  // empty for Remove
    std::string metadata;       // encoded metadata (Step 7A); empty = none
};

// Appends records to the write-ahead log (WAL).
//
// Record layout on disk:  [u32 payload_size][u32 crc32(payload)][payload]
//                         payload = u8 op | u64 id | u32 dim | dim x f32
//                         op 3 (= Add with metadata) adds: u32 len | len bytes
// Logs written before Step 7A have no op 3 and still read the same way.
//
// append() + sync() is the durability promise: once sync() returns, the record
// survives a crash or power loss, because fsync forced it onto the disk.
class WalWriter {
public:
    explicit WalWriter(const std::string& path);  // creates the file or appends to it
    ~WalWriter();
    WalWriter(const WalWriter&) = delete;
    WalWriter& operator=(const WalWriter&) = delete;

    void append(const WalRecord& record);
    void sync();   // fdatasync: everything appended so far is now durable
    void reset();  // empties the log (after a checkpoint saved everything)
    std::uint64_t size_bytes() const noexcept { return size_; }

private:
    std::string path_;
    int fd_ = -1;
    std::uint64_t size_ = 0;
};

struct WalReadResult {
    std::vector<WalRecord> records;  // every complete, valid record, in order
    std::uint64_t valid_bytes = 0;   // length of the valid prefix
    bool torn_tail = false;          // garbage after the valid prefix (crash mid-write)
};

// Reads a WAL. A crash can leave a half-written LAST record; reading stops at
// the first record that is incomplete or fails its checksum. A missing file
// counts as an empty log.
WalReadResult read_wal(const std::string& path);

// Cuts the file to `bytes` (drops a torn tail) and makes that durable.
void truncate_wal(const std::string& path, std::uint64_t bytes);

}  // namespace aura
