#include "aura/io.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace aura {

namespace {

// 256-entry lookup table for CRC-32, built once at compile time.
constexpr std::array<std::uint32_t, 256> make_crc_table() {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t c = i;
        for (int bit = 0; bit < 8; ++bit) {
            c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        }
        table[i] = c;
    }
    return table;
}
constexpr auto kCrcTable = make_crc_table();

[[noreturn]] void fail(const std::string& what, const std::string& path) {
    throw std::runtime_error(what + " '" + path + "': " + std::strerror(errno));
}

std::string parent_dir(const std::string& path) {
    const auto slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

}  // namespace

std::uint32_t crc32_update(std::uint32_t crc, const void* data, std::size_t n) noexcept {
    const auto* p = static_cast<const unsigned char*>(data);
    std::uint32_t c = crc ^ 0xFFFFFFFFu;
    for (std::size_t i = 0; i < n; ++i) {
        c = kCrcTable[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

// ---------------- FileWriter ----------------

FileWriter::FileWriter(std::string path) : path_(std::move(path)), tmp_path_(path_ + ".tmp") {
    file_ = std::fopen(tmp_path_.c_str(), "wb");
    if (file_ == nullptr) {
        fail("cannot create", tmp_path_);
    }
    std::setvbuf(file_, nullptr, _IOFBF, 1 << 20);  // 1 MiB buffer: fewer system calls
}

FileWriter::~FileWriter() {
    if (!committed_) {
        if (file_ != nullptr) std::fclose(file_);
        std::remove(tmp_path_.c_str());  // never leave a half-written file behind
    }
}

void FileWriter::write_bytes(const void* data, std::size_t n) {
    if (n == 0) return;
    if (std::fwrite(data, 1, n, file_) != n) {
        fail("write failed", tmp_path_);
    }
    crc_ = crc32_update(crc_, data, n);
    written_ += n;
}

void FileWriter::commit() {
    // 1. Push our buffer to the OS, then force the OS to put it on the disk.
    if (std::fflush(file_) != 0) fail("flush failed", tmp_path_);
    if (::fsync(::fileno(file_)) != 0) fail("fsync failed", tmp_path_);
    if (std::fclose(file_) != 0) {
        file_ = nullptr;
        fail("close failed", tmp_path_);
    }
    file_ = nullptr;
    // 2. Atomically replace the old file.
    if (std::rename(tmp_path_.c_str(), path_.c_str()) != 0) fail("rename failed", path_);
    committed_ = true;
    // 3. Make the rename itself durable (it lives in the directory).
    const std::string dir = parent_dir(path_);
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd >= 0) {
        ::fsync(fd);
        ::close(fd);
    }
}

// ---------------- FileReader ----------------

FileReader::FileReader(const std::string& path) : path_(path) {
    file_ = std::fopen(path.c_str(), "rb");
    if (file_ == nullptr) {
        fail("cannot open", path);
    }
    std::setvbuf(file_, nullptr, _IOFBF, 1 << 20);
    if (std::fseek(file_, 0, SEEK_END) != 0) fail("seek failed", path);
    const long size = std::ftell(file_);
    if (size < 0) fail("cannot get size of", path);
    size_ = static_cast<std::uint64_t>(size);
    std::rewind(file_);
}

FileReader::~FileReader() {
    if (file_ != nullptr) std::fclose(file_);
}

void FileReader::read_bytes(void* out, std::size_t n) {
    if (n == 0) return;
    if (n > remaining() || std::fread(out, 1, n, file_) != n) {
        throw std::runtime_error("'" + path_ + "' is truncated or unreadable (needed " +
                                 std::to_string(n) + " more bytes at offset " +
                                 std::to_string(position_) + ")");
    }
    crc_ = crc32_update(crc_, out, n);
    position_ += n;
}

}  // namespace aura