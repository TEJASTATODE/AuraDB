#include "aura/wal.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "aura/io.hpp"

namespace {
// fdatasync() flushes the data without the file's timestamps: cheaper than fsync().
// macOS has no fdatasync() in its headers, so there fsync() does the same job.
int data_sync(int fd) {
#if defined(__APPLE__)
    return ::fsync(fd);
#else
    return ::fdatasync(fd);
#endif
}
}  // namespace

namespace aura {

namespace {

[[noreturn]] void fail(const std::string& what, const std::string& path) {
    throw std::runtime_error(what + " '" + path + "': " + std::strerror(errno));
}

void write_all(int fd, const void* data, std::size_t n, const std::string& path) {
    const auto* p = static_cast<const char*>(data);
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            fail("WAL write failed", path);
        }
        p += w;
        n -= static_cast<std::size_t>(w);
    }
}

constexpr std::size_t kRecordHeader = 2 * sizeof(std::uint32_t);
constexpr std::size_t kPayloadFixed = sizeof(std::uint8_t) + sizeof(std::uint64_t) + sizeof(std::uint32_t);
constexpr std::uint8_t kOpAddWithMeta = 3;  // on disk only; read back as WalOp::Add

}  // namespace

WalWriter::WalWriter(const std::string& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd_ < 0) fail("cannot open WAL", path);
    struct stat st {};
    if (::fstat(fd_, &st) != 0) fail("cannot stat WAL", path);
    size_ = static_cast<std::uint64_t>(st.st_size);
}

WalWriter::~WalWriter() {
    if (fd_ >= 0) ::close(fd_);
}

void WalWriter::append(const WalRecord& r) {
    // Build the whole record in memory, then write it with as few calls as possible.
    const auto dim = static_cast<std::uint32_t>(r.vector.size());
    const bool with_meta = r.op == WalOp::Add && !r.metadata.empty();
    const std::size_t meta_bytes = with_meta ? 4 + r.metadata.size() : 0;
    std::vector<char> buf(kRecordHeader + kPayloadFixed + dim * sizeof(float) + meta_bytes);
    char* payload = buf.data() + kRecordHeader;
    const auto op = static_cast<std::uint8_t>(with_meta ? kOpAddWithMeta : static_cast<std::uint8_t>(r.op));
    std::memcpy(payload, &op, 1);
    std::memcpy(payload + 1, &r.id, 8);
    std::memcpy(payload + 9, &dim, 4);
    if (dim > 0) std::memcpy(payload + 13, r.vector.data(), dim * sizeof(float));
    if (with_meta) {
        const auto len = static_cast<std::uint32_t>(r.metadata.size());
        char* meta = payload + 13 + dim * sizeof(float);
        std::memcpy(meta, &len, 4);
        std::memcpy(meta + 4, r.metadata.data(), len);
    }

    const auto payload_size = static_cast<std::uint32_t>(buf.size() - kRecordHeader);
    const std::uint32_t crc = crc32_update(0, payload, payload_size);
    std::memcpy(buf.data(), &payload_size, 4);
    std::memcpy(buf.data() + 4, &crc, 4);

    write_all(fd_, buf.data(), buf.size(), path_);
    size_ += buf.size();
}

void WalWriter::sync() {
    if (data_sync(fd_) != 0) fail("WAL fsync failed", path_);
}

void WalWriter::reset() {
    if (::ftruncate(fd_, 0) != 0) fail("WAL truncate failed", path_);
    sync();
    size_ = 0;
}

WalReadResult read_wal(const std::string& path) {
    WalReadResult result;
    if (!std::filesystem::exists(path)) return result;

    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot open WAL", path);
    const auto file_size = std::filesystem::file_size(path);

    std::uint64_t pos = 0;
    std::vector<char> payload;
    while (pos + kRecordHeader <= file_size) {
        std::uint32_t size = 0, crc = 0;
        in.read(reinterpret_cast<char*>(&size), 4);
        in.read(reinterpret_cast<char*>(&crc), 4);
        // A payload must at least hold op+id+dim, and must fit in the file.
        if (!in || size < kPayloadFixed || pos + kRecordHeader + size > file_size) break;
        payload.resize(size);
        in.read(payload.data(), size);
        if (!in || crc32_update(0, payload.data(), size) != crc) break;

        WalRecord r{};
        std::uint8_t op = 0;
        std::uint32_t dim = 0;
        std::memcpy(&op, payload.data(), 1);
        std::memcpy(&r.id, payload.data() + 1, 8);
        std::memcpy(&dim, payload.data() + 9, 4);
        if (op < 1 || op > 3) break;
        const std::uint64_t vec_end = kPayloadFixed + std::uint64_t{dim} * sizeof(float);
        if (op == kOpAddWithMeta) {
            std::uint32_t len = 0;
            if (vec_end + 4 > size) break;
            std::memcpy(&len, payload.data() + vec_end, 4);
            if (vec_end + 4 + len != size) break;
            r.metadata.assign(payload.data() + vec_end + 4, len);
        } else if (vec_end != size) {
            break;
        }
        r.op = op == kOpAddWithMeta ? WalOp::Add : static_cast<WalOp>(op);
        r.vector.resize(dim);
        if (dim > 0) std::memcpy(r.vector.data(), payload.data() + 13, dim * sizeof(float));

        result.records.push_back(std::move(r));
        pos += kRecordHeader + size;
    }
    result.valid_bytes = pos;
    result.torn_tail = pos != file_size;
    return result;
}

void truncate_wal(const std::string& path, std::uint64_t bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CLOEXEC);
    if (fd < 0) fail("cannot open WAL", path);
    const bool ok = ::ftruncate(fd, static_cast<off_t>(bytes)) == 0 && data_sync(fd) == 0;
    const int err = errno;
    ::close(fd);
    errno = err;
    if (!ok) fail("cannot truncate WAL", path);
}

}  // namespace aura
