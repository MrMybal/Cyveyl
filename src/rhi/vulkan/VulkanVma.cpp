#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#define VMA_IMPLEMENTATION

// Cyngine: VMA's bookkeeping goes through operator new instead of the C runtime's aligned
// malloc, so the host's memory accounting sees it. VMA frees without the alignment: each block
// keeps it just in front of what VMA receives.
#include <cstddef>
#include <cstring>
#include <new>

namespace {

void* cyveylVmaAllocate(std::size_t size, std::size_t alignment) noexcept {
    const std::size_t header = alignment > alignof(std::max_align_t) ? alignment : alignof(std::max_align_t);
    void* const base = ::operator new(size + header, std::align_val_t(header), std::nothrow);
    if (base == nullptr) {
        return nullptr;
    }
    void* const user = static_cast<unsigned char*>(base) + header;
    std::memcpy(static_cast<unsigned char*>(user) - sizeof(std::size_t), &header, sizeof(std::size_t));
    return user;
}

void cyveylVmaFree(void* user) noexcept {
    if (user == nullptr) {
        return;
    }
    std::size_t header = 0;
    std::memcpy(&header, static_cast<unsigned char*>(user) - sizeof(std::size_t), sizeof(std::size_t));
    ::operator delete(static_cast<unsigned char*>(user) - header, std::align_val_t(header));
}

} // namespace

#define VMA_SYSTEM_ALIGNED_MALLOC(size, alignment) cyveylVmaAllocate((size), (alignment))
#define VMA_SYSTEM_ALIGNED_FREE(pointer) cyveylVmaFree(pointer)

#include <volk.h>
#include <vk_mem_alloc.h>
