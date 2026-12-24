#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace aura {

// A whole file mapped into memory with mmap().
//
// The file's bytes appear at data() as if they were already in RAM, but
// nothing is actually read yet: the operating system loads each 4 KiB page
// the first time we touch it (a "page fault"), and can drop unused pages
// again under memory pressure, because it can always re-read them.
//
// The mapping is PRIVATE (copy-on-write): writing to mutable_data() changes
// only this process's copy of that page. The file on disk never changes.
class MappedFile {
public:
    static std::shared_ptr<MappedFile> open(const std::string& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const std::byte* data() const noexcept { return static_cast<const std::byte*>(addr_); }
    std::byte* mutable_data() noexcept { return static_cast<std::byte*>(addr_); }
    std::size_t size() const noexcept { return size_; }
    const std::string& path() const noexcept { return path_; }

    // Tells the OS how we will access the pages (a hint, never required):
    // random = don't read ahead (graph walks jump around), sequential = read ahead.
    void advise_random() const noexcept;
    void advise_sequential() const noexcept;

private:
    MappedFile(std::string path, void* addr, std::size_t size);
    std::string path_;
    void* addr_;
    std::size_t size_;
};

// An array that is EITHER a view into a mapped file (zero-copy, after load)
// OR an ordinary std::vector it owns (after the first growth).
//
// Reading and writing existing elements works in both modes. Growing the
// array (resize/reserve) first copies the mapped data into owned memory,
// once; from then on it behaves exactly like a std::vector.
template <typename T>
class MappedOrOwned {
public:
    void attach(T* external, std::size_t n) {
        owned_ = std::vector<T>();
        external_ = external;
        size_ = n;
    }
    T* data() noexcept { return external_ != nullptr ? external_ : owned_.data(); }
    const T* data() const noexcept { return external_ != nullptr ? external_ : owned_.data(); }
    std::size_t size() const noexcept { return size_; }
    std::size_t capacity() const noexcept {
        return external_ != nullptr ? size_ : owned_.capacity();
    }
    bool is_mapped() const noexcept { return external_ != nullptr; }

    void resize(std::size_t n, const T& fill) {
        materialize();
        owned_.resize(n, fill);
        size_ = n;
    }
    void reserve(std::size_t n) {
        materialize();
        owned_.reserve(n);
    }

private:
    void materialize() {
        if (external_ != nullptr) {
            owned_.assign(external_, external_ + size_);
            external_ = nullptr;
        }
    }
    std::vector<T> owned_;
    T* external_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace aura