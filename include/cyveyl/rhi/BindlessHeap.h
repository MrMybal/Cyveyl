#pragma once

#include "cyveyl/core/Types.h"

namespace cyveyl::rhi {

// Fixed global bindless descriptor bindings shared across C++ RHI and Slang shaders.
// Set 0 is bound globally for both Graphics and Compute pipelines.
inline constexpr u32 kBindlessDescriptorSetIndex = 0u;
inline constexpr u32 kBindlessStorageBuffersBinding = 0u;
inline constexpr u32 kBindlessSampledTexturesBinding = 1u;
inline constexpr u32 kBindlessStorageTexturesBinding = 2u;
inline constexpr u32 kBindlessSamplersBinding = 3u;
inline constexpr u32 kBindlessAccelerationStructuresBinding = 4u;
inline constexpr u32 kMaxPushConstantBytes = 128u;

struct BindlessHeapConfig {
    u32 maxStorageBuffers = 16384u;
    u32 maxSampledTextures = 16384u;
    u32 maxStorageTextures = 8192u;
    u32 maxSamplers = 512u;
    u32 maxAccelerationStructures = 64u;
};

struct BindlessHeapStats {
    u32 allocatedStorageBuffers = 0u;
    u32 capacityStorageBuffers = 0u;
    u32 allocatedSampledTextures = 0u;
    u32 capacitySampledTextures = 0u;
    u32 allocatedStorageTextures = 0u;
    u32 capacityStorageTextures = 0u;
    u32 allocatedSamplers = 0u;
    u32 capacitySamplers = 0u;
    u32 allocatedAccelerationStructures = 0u;
    u32 capacityAccelerationStructures = 0u;
    bool usesDescriptorBuffer = false;
};

class BindlessHeap {
public:
    virtual ~BindlessHeap() = default;

    [[nodiscard]] virtual BindlessHeapStats stats() const noexcept = 0;
};

} // namespace cyveyl::rhi
