#include "aura/mapped_file.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace aura {

std::shared_ptr<MappedFile> MappedFile::open(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("cannot open '" + path + "': " + std::strerror(errno));
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error("cannot stat '" + path + "': " + std::strerror(err));
    }
    const auto size = static_cast<std::size_t>(st.st_size);
    if (size == 0) {
        ::close(fd);
        throw std::runtime_error("'" + path + "' is empty");
    }
    // PROT_WRITE + MAP_PRIVATE = copy-on-write: allowed on a read-only file,
    // because our writes never go back to it.
    void* addr = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    const int err = errno;
    ::close(fd);  // the mapping stays valid after the file descriptor is closed
    if (addr == MAP_FAILED) {
        throw std::runtime_error("cannot mmap '" + path + "': " + std::strerror(err));
    }
    return std::shared_ptr<MappedFile>(new MappedFile(path, addr, size));
}

MappedFile::MappedFile(std::string path, void* addr, std::size_t size)
    : path_(std::move(path)), addr_(addr), size_(size) {}

MappedFile::~MappedFile() { ::munmap(addr_, size_); }

void MappedFile::advise_random() const noexcept { ::madvise(addr_, size_, MADV_RANDOM); }
void MappedFile::advise_sequential() const noexcept { ::madvise(addr_, size_, MADV_SEQUENTIAL); }

}  // namespace aura