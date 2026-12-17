#pragma once

// Internal: GPU uploads that the host starts between frames (TextureManager host mips,
// VirtualTextureManager tiles and page entries).

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Device.h"

#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace cyveyl::scene::detail {

// A graphics-queue command list that runs after every frame already submitted: its first barrier
// waits for the graphics work submitted before it, its submission waits for the async compute
// work submitted so far. So it may rewrite a texture or a buffer that frames in flight still
// read, and the frames submitted after it see the result (same queue, closing barrier). Recording
// it never waits for the GPU.
class OrderedUpload {
public:
    explicit OrderedUpload(rhi::Device& device) : device_(device) {}
    ~OrderedUpload();

    OrderedUpload(const OrderedUpload&) = delete;
    OrderedUpload& operator=(const OrderedUpload&) = delete;

    [[nodiscard]] Status begin();
    [[nodiscard]] rhi::CommandList& cmd() noexcept {
        return *cmd_;
    }

    // A CPU-visible buffer of `sizeBytes` bytes the commands copy from (retired after submit()).
    [[nodiscard]] Result<rhi::BufferHandle> createStaging(u64 sizeBytes, std::string_view name);
    // A GPU buffer the commands copy through (retired after submit()).
    [[nodiscard]] Result<rhi::BufferHandle> createScratch(u64 sizeBytes, std::string_view name);

    // Submits the commands; returns the graphics timeline value that completes them. Buffers
    // made by createStaging() / createScratch() are retired (freed once the commands completed).
    [[nodiscard]] Result<u64> submit();

private:
    rhi::Device& device_;
    std::unique_ptr<rhi::CommandList> cmd_;
    std::vector<rhi::BufferHandle> buffers_;
};

// Copies the mip `srcMip` of `src` (in TransferSrc) into the mip `dstMip` of `dst` (in
// TransferDst) through `scratch` (at least the bytes of that mip). Both textures have `format`
// and the mip is `width` x `height`.
void copyTextureMipThroughBuffer(rhi::CommandList& cmd, rhi::TextureHandle src, u32 srcMip,
                                 rhi::TextureHandle dst, u32 dstMip, rhi::BufferHandle scratch,
                                 u32 width, u32 height);

// Barrier that moves every mip of `texture` from `oldLayout` to `newLayout`.
[[nodiscard]] rhi::TextureBarrierDesc wholeTextureBarrier(rhi::TextureHandle texture, u32 mipCount,
                                                          rhi::TextureLayout oldLayout,
                                                          rhi::TextureLayout newLayout);

} // namespace cyveyl::scene::detail
