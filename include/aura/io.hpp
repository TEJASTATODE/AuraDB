#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <type_traits>

namespace aura {

// AuraDB files store numbers in little-endian order, the native order of
// x86 and ARM. On a big-endian machine this refuses to compile instead of
// silently reading garbage.
static_assert(std::endian::native == std::endian::little, "AuraDB files are little-endian");

// CRC-32 checksum (the same one zip and PNG use). Chainable:
//   crc = crc32_update(0, a, n); crc = crc32_update(crc, b, m);
// One flipped bit anywhere changes the result, so it detects corruption.
std::uint32_t crc32_update(std::uint32_t crc, const void* data, std::size_t n) noexcept;

// Writes a file SAFELY:
//   1. everything goes to "<path>.tmp"
//   2. commit() flushes it to the disk (fsync) and renames it to <path>
// A rename is atomic: readers see either the complete old file or the
// complete new one, never half a file, even if power fails mid-save.
// If commit() is never called (an error, an exception), the temp file is
// deleted and the old <path> is untouched.
class FileWriter {
public:
    explicit FileWriter(std::string path);
    ~FileWriter();
    FileWriter(const FileWriter&) = delete;
    FileWriter& operator=(const FileWriter&) = delete;

    void write_bytes(const void* data, std::size_t n);

    template <typename T>
    void write(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        write_bytes(&value, sizeof(T));
    }
    template <typename T>
    void write_span(std::span<const T> values) {
        static_assert(std::is_trivially_copyable_v<T>);
        write_bytes(values.data(), values.size_bytes());
    }

    std::uint32_t crc() const noexcept { return crc_; }  // of everything written so far
    std::uint64_t bytes_written() const noexcept { return written_; }
    void commit();

private:
    std::string path_;
    std::string tmp_path_;
    std::FILE* file_ = nullptr;
    std::uint32_t crc_ = 0;
    std::uint64_t written_ = 0;
    bool committed_ = false;
};

// Reads a file written by FileWriter. Every read is checked: a file that
// ends too early throws instead of returning garbage.
class FileReader {
public:
    explicit FileReader(const std::string& path);
    ~FileReader();
    FileReader(const FileReader&) = delete;
    FileReader& operator=(const FileReader&) = delete;

    void read_bytes(void* out, std::size_t n);

    template <typename T>
    T read() {
        static_assert(std::is_trivially_copyable_v<T>);
        T value;
        read_bytes(&value, sizeof(T));
        return value;
    }
    template <typename T>
    void read_into(std::span<T> out) {
        static_assert(std::is_trivially_copyable_v<T>);
        read_bytes(out.data(), out.size_bytes());
    }

    std::uint32_t crc() const noexcept { return crc_; }  // of everything read so far
    std::uint64_t remaining() const noexcept { return size_ - position_; }
    const std::string& path() const noexcept { return path_; }

private:
    std::string path_;
    std::FILE* file_ = nullptr;
    std::uint64_t size_ = 0;
    std::uint64_t position_ = 0;
    std::uint32_t crc_ = 0;
};

}  // namespace aura