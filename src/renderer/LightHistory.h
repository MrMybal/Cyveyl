#pragma once

// The lights ReSTIR keeps in its reservoirs, from one frame to the next. Private to the library.
// The GPU side and the reasons are in shaders/cyveyl/pathtracing/LightHistory.slang.

#include "cyveyl/core/Status.h"
#include "cyveyl/rhi/Device.h"
#include "cyveyl/scene/GpuScene.h"

#include <array>
#include <span>
#include <utility>
#include <vector>

namespace cyveyl::renderer {

// Mirrors GpuLightHistory (LightHistory.slang)
struct LightHistoryGpu {
    u64 previousLightsAddr = 0ull;
    u64 toCurrentAddr = 0ull;
    u64 toPreviousAddr = 0ull;
    u64 changesAddr = 0ull;
    u32 previousCount = 0u;
    u32 changeCount = 0u;
};
static_assert(sizeof(LightHistoryGpu) == 40u, "GpuLightHistory (LightHistory.slang)");

// CPU half, without a device: which light became which
struct LightChanges {
    static constexpr u32 kGone = 0xFFFFFFFFu;
    static constexpr u32 kChangedBit = 0x80000000u;

    std::vector<u32> toCurrent;
    std::vector<u32> toPrevious;
    std::vector<std::array<u32, 2>> changes; // (previous index, index), kGone where it is not

    [[nodiscard]] bool any() const noexcept {
        return any_;
    }
    // `keys`: GpuScene::lightKeys(). A light whose type changed is another light.
    void compare(std::span<const scene::LightDesc> previous, std::span<const u64> previousKeys,
                 std::span<const scene::LightDesc> current, std::span<const u64> currentKeys);

  private:
    std::vector<std::pair<u64, u32>> byKey_; // previous lights, sorted
    bool any_ = false;
};

class LightHistory {
  public:
    // Compares the scene's lights with those of the last committed frame. The address of the
    // GPU record, valid until the frame slot is used again; 0 when no light changed.
    [[nodiscard]] Result<u64> prepare(rhi::Device& device, const scene::GpuScene& scene,
                                      const scene::Camera& camera, u32 frameSlot);
    // The frame was submitted: its reservoirs hold the lights given to prepare().
    void commit();
    void destroy(rhi::Device& device);

  private:
    struct Lights {
        std::vector<scene::LightDesc> descs;
        std::vector<u64> keys;
        u64 version = 0ull; // GpuScene::lightsVersion()
    };
    bool hasCommitted_ = false;
    Lights committed_;
    Lights pending_;
    LightChanges changes_;
    std::vector<std::byte> bytes_;
    std::array<rhi::BufferHandle, scene::GpuScene::kMaxFrameSlots> buffers_{};
    std::array<u64, scene::GpuScene::kMaxFrameSlots> bufferBytes_{};
};

} // namespace cyveyl::renderer
