#pragma once

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef VK_USE_PLATFORM_WIN32_KHR
#        define VK_USE_PLATFORM_WIN32_KHR
#    endif
#elif defined(__ANDROID__)
#    ifndef VK_USE_PLATFORM_ANDROID_KHR
#        define VK_USE_PLATFORM_ANDROID_KHR
#    endif
#endif

#include <volk.h>
#include <vk_mem_alloc.h>

// Windows SDK wingdi.h defines a macro named DeviceCapabilities -> DeviceCapabilitiesA.
#ifdef DeviceCapabilities
#    undef DeviceCapabilities
#endif

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/Resources.h"

#include <deque>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyveyl::rhi::vk {

// Handle -> value pool. Storage is a std::deque so that element addresses stay stable when new
// slots are appended: a pointer returned by get() stays valid until that handle is removed, even if
// other threads insert concurrently (callers must still serialize insert/remove/get with a lock).
template <typename Tag, typename Value>
class SlotPool {
public:
    using HandleType = Handle<Tag>;

    HandleType insert(Value value) {
        u32 idx = 0u;
        if (!freeList_.empty()) {
            idx = freeList_.back();
            freeList_.pop_back();
            slots_[idx].value = std::move(value);
            slots_[idx].alive = true;
        } else {
            idx = static_cast<u32>(slots_.size());
            slots_.push_back(Slot{std::move(value), 1u, true});
        }
        return HandleType{idx, slots_[idx].generation};
    }

    Value* get(HandleType handle) noexcept {
        if (!handle.valid() || handle.index >= slots_.size()) {
            return nullptr;
        }
        auto& slot = slots_[handle.index];
        if (!slot.alive || slot.generation != handle.generation) {
            return nullptr;
        }
        return &slot.value;
    }

    const Value* get(HandleType handle) const noexcept {
        if (!handle.valid() || handle.index >= slots_.size()) {
            return nullptr;
        }
        const auto& slot = slots_[handle.index];
        if (!slot.alive || slot.generation != handle.generation) {
            return nullptr;
        }
        return &slot.value;
    }

    bool remove(HandleType handle, Value* outRemoved = nullptr) {
        if (!handle.valid() || handle.index >= slots_.size()) {
            return false;
        }
        auto& slot = slots_[handle.index];
        if (!slot.alive || slot.generation != handle.generation) {
            return false;
        }
        if (outRemoved != nullptr) {
            *outRemoved = std::move(slot.value);
        } else {
            slot.value = Value{};
        }
        slot.alive = false;
        slot.generation = (slot.generation == ~0u) ? 1u : (slot.generation + 1u);
        freeList_.push_back(handle.index);
        return true;
    }

    template <typename Fn>
    void forEachAlive(Fn&& fn) {
        for (u32 i = 0u; i < static_cast<u32>(slots_.size()); ++i) {
            if (slots_[i].alive) {
                fn(HandleType{i, slots_[i].generation}, slots_[i].value);
            }
        }
    }

    void clear() {
        slots_.clear();
        freeList_.clear();
    }

private:
    struct Slot {
        Value value{};
        u32 generation = 1u;
        bool alive = false;
    };

    std::deque<Slot> slots_;
    std::vector<u32> freeList_;
};

[[nodiscard]] inline const char* vkResultName(VkResult res) noexcept {
    switch (res) {
    case VK_SUCCESS:
        return "VK_SUCCESS";
    case VK_NOT_READY:
        return "VK_NOT_READY";
    case VK_TIMEOUT:
        return "VK_TIMEOUT";
    case VK_SUBOPTIMAL_KHR:
        return "VK_SUBOPTIMAL_KHR";
    case VK_ERROR_OUT_OF_HOST_MEMORY:
        return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:
        return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED:
        return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST:
        return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_LAYER_NOT_PRESENT:
        return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT:
        return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT:
        return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER:
        return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_OUT_OF_DATE_KHR:
        return "VK_ERROR_OUT_OF_DATE_KHR";
    case VK_ERROR_SURFACE_LOST_KHR:
        return "VK_ERROR_SURFACE_LOST_KHR";
    default:
        return "VK_ERROR_UNKNOWN";
    }
}

[[nodiscard]] inline Status vkErrorStatus(StatusCode fallback, VkResult res,
                                          std::string_view context) {
    StatusCode code = fallback;
    if (res == VK_ERROR_OUT_OF_DEVICE_MEMORY || res == VK_ERROR_OUT_OF_HOST_MEMORY) {
        code = StatusCode::OutOfDeviceMemory;
    } else if (res == VK_ERROR_DEVICE_LOST) {
        code = StatusCode::DeviceLost;
    } else if (res == VK_ERROR_OUT_OF_DATE_KHR) {
        code = StatusCode::SwapchainOutOfDate;
    }
    return Status::error(code, std::string(context) + ": " + vkResultName(res) + " (" +
                                   std::to_string(static_cast<int>(res)) + ")");
}

[[nodiscard]] inline VkFormat toVkFormat(Format fmt) noexcept {
    switch (fmt) {
    case Format::Undefined:
        return VK_FORMAT_UNDEFINED;
    case Format::R8_UNORM:
        return VK_FORMAT_R8_UNORM;
    case Format::RG8_UNORM:
        return VK_FORMAT_R8G8_UNORM;
    case Format::RGBA8_UNORM:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case Format::RGBA8_SRGB:
        return VK_FORMAT_R8G8B8A8_SRGB;
    case Format::BGRA8_UNORM:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case Format::BGRA8_SRGB:
        return VK_FORMAT_B8G8R8A8_SRGB;
    case Format::R16_FLOAT:
        return VK_FORMAT_R16_SFLOAT;
    case Format::RG16_FLOAT:
        return VK_FORMAT_R16G16_SFLOAT;
    case Format::RGBA16_FLOAT:
        return VK_FORMAT_R16G16B16A16_SFLOAT;
    case Format::R32_FLOAT:
        return VK_FORMAT_R32_SFLOAT;
    case Format::RG32_FLOAT:
        return VK_FORMAT_R32G32_SFLOAT;
    case Format::RGBA32_FLOAT:
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    case Format::R32_UINT:
        return VK_FORMAT_R32_UINT;
    case Format::RG32_UINT:
        return VK_FORMAT_R32G32_UINT;
    case Format::RGBA32_UINT:
        return VK_FORMAT_R32G32B32A32_UINT;
    case Format::R16_UINT:
        return VK_FORMAT_R16_UINT;
    case Format::A2B10G10R10_UNORM:
        return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case Format::B10G11R11_UFLOAT:
        return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case Format::BC5_UNORM:
        return VK_FORMAT_BC5_UNORM_BLOCK;
    case Format::BC7_UNORM:
        return VK_FORMAT_BC7_UNORM_BLOCK;
    case Format::BC7_SRGB:
        return VK_FORMAT_BC7_SRGB_BLOCK;
    case Format::ASTC_4x4_UNORM:
        return VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
    case Format::ASTC_4x4_SRGB:
        return VK_FORMAT_ASTC_4x4_SRGB_BLOCK;
    case Format::D32_FLOAT:
        return VK_FORMAT_D32_SFLOAT;
    case Format::D32_FLOAT_S8_UINT:
        return VK_FORMAT_D32_SFLOAT_S8_UINT;
    case Format::BC1_UNORM:
        return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case Format::BC1_SRGB:
        return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    case Format::BC2_UNORM:
        return VK_FORMAT_BC2_UNORM_BLOCK;
    case Format::BC2_SRGB:
        return VK_FORMAT_BC2_SRGB_BLOCK;
    case Format::BC3_UNORM:
        return VK_FORMAT_BC3_UNORM_BLOCK;
    case Format::BC3_SRGB:
        return VK_FORMAT_BC3_SRGB_BLOCK;
    case Format::BC4_UNORM:
        return VK_FORMAT_BC4_UNORM_BLOCK;
    case Format::BC4_SNORM:
        return VK_FORMAT_BC4_SNORM_BLOCK;
    case Format::BC5_SNORM:
        return VK_FORMAT_BC5_SNORM_BLOCK;
    case Format::BC6H_UFLOAT:
        return VK_FORMAT_BC6H_UFLOAT_BLOCK;
    case Format::BC6H_SFLOAT:
        return VK_FORMAT_BC6H_SFLOAT_BLOCK;
    case Format::ASTC_6x6_UNORM:
        return VK_FORMAT_ASTC_6x6_UNORM_BLOCK;
    case Format::ASTC_6x6_SRGB:
        return VK_FORMAT_ASTC_6x6_SRGB_BLOCK;
    case Format::ASTC_8x8_UNORM:
        return VK_FORMAT_ASTC_8x8_UNORM_BLOCK;
    case Format::ASTC_8x8_SRGB:
        return VK_FORMAT_ASTC_8x8_SRGB_BLOCK;
    }
    return VK_FORMAT_UNDEFINED;
}

[[nodiscard]] inline Format fromVkFormat(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_R8_UNORM:
        return Format::R8_UNORM;
    case VK_FORMAT_R8G8_UNORM:
        return Format::RG8_UNORM;
    case VK_FORMAT_R8G8B8A8_UNORM:
        return Format::RGBA8_UNORM;
    case VK_FORMAT_R8G8B8A8_SRGB:
        return Format::RGBA8_SRGB;
    case VK_FORMAT_B8G8R8A8_UNORM:
        return Format::BGRA8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB:
        return Format::BGRA8_SRGB;
    case VK_FORMAT_R16_SFLOAT:
        return Format::R16_FLOAT;
    case VK_FORMAT_R16G16_SFLOAT:
        return Format::RG16_FLOAT;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return Format::RGBA16_FLOAT;
    case VK_FORMAT_R32_SFLOAT:
        return Format::R32_FLOAT;
    case VK_FORMAT_R32G32_SFLOAT:
        return Format::RG32_FLOAT;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return Format::RGBA32_FLOAT;
    case VK_FORMAT_BC5_UNORM_BLOCK:
        return Format::BC5_UNORM;
    case VK_FORMAT_BC7_UNORM_BLOCK:
        return Format::BC7_UNORM;
    case VK_FORMAT_BC7_SRGB_BLOCK:
        return Format::BC7_SRGB;
    case VK_FORMAT_ASTC_4x4_UNORM_BLOCK:
        return Format::ASTC_4x4_UNORM;
    case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:
        return Format::ASTC_4x4_SRGB;
    case VK_FORMAT_R32_UINT:
        return Format::R32_UINT;
    case VK_FORMAT_R32G32_UINT:
        return Format::RG32_UINT;
    case VK_FORMAT_R32G32B32A32_UINT:
        return Format::RGBA32_UINT;
    case VK_FORMAT_R16_UINT:
        return Format::R16_UINT;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        return Format::A2B10G10R10_UNORM;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        return Format::B10G11R11_UFLOAT;
    case VK_FORMAT_D32_SFLOAT:
        return Format::D32_FLOAT;
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return Format::D32_FLOAT_S8_UINT;
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        return Format::BC1_UNORM;
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        return Format::BC1_SRGB;
    case VK_FORMAT_BC2_UNORM_BLOCK:
        return Format::BC2_UNORM;
    case VK_FORMAT_BC2_SRGB_BLOCK:
        return Format::BC2_SRGB;
    case VK_FORMAT_BC3_UNORM_BLOCK:
        return Format::BC3_UNORM;
    case VK_FORMAT_BC3_SRGB_BLOCK:
        return Format::BC3_SRGB;
    case VK_FORMAT_BC4_UNORM_BLOCK:
        return Format::BC4_UNORM;
    case VK_FORMAT_BC4_SNORM_BLOCK:
        return Format::BC4_SNORM;
    case VK_FORMAT_BC5_SNORM_BLOCK:
        return Format::BC5_SNORM;
    case VK_FORMAT_BC6H_UFLOAT_BLOCK:
        return Format::BC6H_UFLOAT;
    case VK_FORMAT_BC6H_SFLOAT_BLOCK:
        return Format::BC6H_SFLOAT;
    case VK_FORMAT_ASTC_6x6_UNORM_BLOCK:
        return Format::ASTC_6x6_UNORM;
    case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:
        return Format::ASTC_6x6_SRGB;
    case VK_FORMAT_ASTC_8x8_UNORM_BLOCK:
        return Format::ASTC_8x8_UNORM;
    case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:
        return Format::ASTC_8x8_SRGB;
    default:
        return Format::Undefined;
    }
}

[[nodiscard]] inline VkImageAspectFlags toVkAspectMask(Format fmt, bool includeStencil) noexcept {
    if (!isDepthFormat(fmt)) {
        return VK_IMAGE_ASPECT_COLOR_BIT;
    }
    VkImageAspectFlags flags = VK_IMAGE_ASPECT_DEPTH_BIT;
    if (includeStencil && hasStencilFormat(fmt)) {
        flags |= VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    return flags;
}

[[nodiscard]] inline VkImageLayout toVkImageLayout(TextureLayout layout) noexcept {
    switch (layout) {
    case TextureLayout::Undefined:
        return VK_IMAGE_LAYOUT_UNDEFINED;
    case TextureLayout::General:
        return VK_IMAGE_LAYOUT_GENERAL;
    case TextureLayout::ColorAttachment:
        return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    case TextureLayout::DepthStencilAttachment:
        return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    case TextureLayout::DepthStencilReadOnly:
        return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    case TextureLayout::ShaderReadOnly:
        return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    case TextureLayout::TransferSrc:
        return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    case TextureLayout::TransferDst:
        return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    case TextureLayout::PresentSrc:
        return VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    }
    return VK_IMAGE_LAYOUT_UNDEFINED;
}

[[nodiscard]] inline VkPipelineStageFlags2 toVkStage2(PipelineStage stage) noexcept {
    VkPipelineStageFlags2 flags = VK_PIPELINE_STAGE_2_NONE;
    if (hasAnyFlag(stage, PipelineStage::TopOfPipe)) {
        flags |= VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::DrawIndirect)) {
        flags |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::VertexInput)) {
        flags |= VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::VertexShader)) {
        flags |= VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::FragmentShader)) {
        flags |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::EarlyFragmentTests)) {
        flags |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::LateFragmentTests)) {
        flags |= VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::ColorAttachmentOutput)) {
        flags |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::ComputeShader)) {
        flags |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::Transfer)) {
        flags |= VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::BottomOfPipe)) {
        flags |= VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::AllGraphics)) {
        flags |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::AllCommands)) {
        flags |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }
    if (hasAnyFlag(stage, PipelineStage::AccelerationStructureBuild)) {
        flags |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    }
    if (hasAnyFlag(stage, PipelineStage::RayTracingShader)) {
        flags |= VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    }
    if (hasAnyFlag(stage, PipelineStage::TaskShader)) {
        flags |= VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT;
    }
    if (hasAnyFlag(stage, PipelineStage::MeshShader)) {
        flags |= VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
    }
    if (hasAnyFlag(stage, PipelineStage::Host)) {
        flags |= VK_PIPELINE_STAGE_2_HOST_BIT;
    }
    return flags;
}

[[nodiscard]] inline VkAccessFlags2 toVkAccess2(AccessFlags access) noexcept {
    VkAccessFlags2 flags = VK_ACCESS_2_NONE;
    if (hasAnyFlag(access, AccessFlags::IndirectCommandRead)) {
        flags |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::IndexRead)) {
        flags |= VK_ACCESS_2_INDEX_READ_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::VertexAttributeRead)) {
        flags |= VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::UniformRead)) {
        flags |= VK_ACCESS_2_UNIFORM_READ_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::ShaderRead)) {
        flags |= VK_ACCESS_2_SHADER_READ_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::ShaderWrite)) {
        flags |= VK_ACCESS_2_SHADER_WRITE_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::ColorAttachmentRead)) {
        flags |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::ColorAttachmentWrite)) {
        flags |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::DepthStencilRead)) {
        flags |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::DepthStencilWrite)) {
        flags |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::TransferRead)) {
        flags |= VK_ACCESS_2_TRANSFER_READ_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::TransferWrite)) {
        flags |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::HostRead)) {
        flags |= VK_ACCESS_2_HOST_READ_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::HostWrite)) {
        flags |= VK_ACCESS_2_HOST_WRITE_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::MemoryRead)) {
        flags |= VK_ACCESS_2_MEMORY_READ_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::MemoryWrite)) {
        flags |= VK_ACCESS_2_MEMORY_WRITE_BIT;
    }
    if (hasAnyFlag(access, AccessFlags::AccelerationStructureRead)) {
        flags |= VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    }
    if (hasAnyFlag(access, AccessFlags::AccelerationStructureWrite)) {
        flags |= VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    }
    return flags;
}

[[nodiscard]] inline VkBufferUsageFlags toVkBufferUsage(BufferUsage usage) noexcept {
    VkBufferUsageFlags flags = 0u;
    if (hasAnyFlag(usage, BufferUsage::TransferSrc)) {
        flags |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    }
    if (hasAnyFlag(usage, BufferUsage::TransferDst)) {
        flags |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    }
    if (hasAnyFlag(usage, BufferUsage::Uniform)) {
        flags |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    }
    if (hasAnyFlag(usage, BufferUsage::Storage)) {
        flags |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    }
    if (hasAnyFlag(usage, BufferUsage::Index)) {
        flags |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    }
    if (hasAnyFlag(usage, BufferUsage::Vertex)) {
        flags |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    }
    if (hasAnyFlag(usage, BufferUsage::Indirect)) {
        flags |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    }
    if (hasAnyFlag(usage, BufferUsage::ShaderDeviceAddress)) {
        flags |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    if (hasAnyFlag(usage, BufferUsage::AccelerationStructureBuildInput)) {
        flags |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    }
    if (hasAnyFlag(usage, BufferUsage::AccelerationStructureStorage)) {
        flags |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    }
    if (hasAnyFlag(usage, BufferUsage::MicromapBuildInput)) {
        flags |= VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT;
    }
    if (hasAnyFlag(usage, BufferUsage::MicromapStorage)) {
        flags |= VK_BUFFER_USAGE_MICROMAP_STORAGE_BIT_EXT;
    }
    if (hasAnyFlag(usage, BufferUsage::ShaderBindingTable)) {
        flags |= VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR;
    }
    return flags;
}

[[nodiscard]] inline VkSampleCountFlagBits toVkSampleCount(u32 samples) noexcept {
    switch (samples) {
    case 2u: return VK_SAMPLE_COUNT_2_BIT;
    case 4u: return VK_SAMPLE_COUNT_4_BIT;
    case 8u: return VK_SAMPLE_COUNT_8_BIT;
    default: return VK_SAMPLE_COUNT_1_BIT;
    }
}

[[nodiscard]] inline VkImageUsageFlags toVkImageUsage(TextureUsage usage) noexcept {
    VkImageUsageFlags flags = 0u;
    if (hasAnyFlag(usage, TextureUsage::TransferSrc)) {
        flags |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }
    if (hasAnyFlag(usage, TextureUsage::TransferDst)) {
        flags |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }
    if (hasAnyFlag(usage, TextureUsage::Sampled)) {
        flags |= VK_IMAGE_USAGE_SAMPLED_BIT;
    }
    if (hasAnyFlag(usage, TextureUsage::Storage)) {
        flags |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    if (hasAnyFlag(usage, TextureUsage::ColorAttachment)) {
        flags |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    if (hasAnyFlag(usage, TextureUsage::DepthStencilAttachment)) {
        flags |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    }
    return flags;
}

[[nodiscard]] inline VkShaderStageFlagBits toVkShaderStage(ShaderStage stage) noexcept {
    switch (stage) {
    case ShaderStage::Vertex:
        return VK_SHADER_STAGE_VERTEX_BIT;
    case ShaderStage::Fragment:
        return VK_SHADER_STAGE_FRAGMENT_BIT;
    case ShaderStage::Compute:
        return VK_SHADER_STAGE_COMPUTE_BIT;
    case ShaderStage::Task:
        return VK_SHADER_STAGE_TASK_BIT_EXT;
    case ShaderStage::Mesh:
        return VK_SHADER_STAGE_MESH_BIT_EXT;
    case ShaderStage::RayGen:
        return VK_SHADER_STAGE_RAYGEN_BIT_KHR;
    case ShaderStage::AnyHit:
        return VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
    case ShaderStage::ClosestHit:
        return VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
    case ShaderStage::Miss:
        return VK_SHADER_STAGE_MISS_BIT_KHR;
    case ShaderStage::None:
        return VK_SHADER_STAGE_COMPUTE_BIT;
    }
    return VK_SHADER_STAGE_COMPUTE_BIT;
}

[[nodiscard]] inline VkAttachmentLoadOp toVkLoadOp(LoadOp op) noexcept {
    switch (op) {
    case LoadOp::Load:
        return VK_ATTACHMENT_LOAD_OP_LOAD;
    case LoadOp::Clear:
        return VK_ATTACHMENT_LOAD_OP_CLEAR;
    case LoadOp::DontCare:
        return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    }
    return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
}

[[nodiscard]] inline VkAttachmentStoreOp toVkStoreOp(StoreOp op) noexcept {
    switch (op) {
    case StoreOp::Store:
        return VK_ATTACHMENT_STORE_OP_STORE;
    case StoreOp::DontCare:
        return VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }
    return VK_ATTACHMENT_STORE_OP_DONT_CARE;
}

[[nodiscard]] inline VkCompareOp toVkCompareOp(CompareOp op) noexcept {
    switch (op) {
    case CompareOp::Never:
        return VK_COMPARE_OP_NEVER;
    case CompareOp::Less:
        return VK_COMPARE_OP_LESS;
    case CompareOp::Equal:
        return VK_COMPARE_OP_EQUAL;
    case CompareOp::LessOrEqual:
        return VK_COMPARE_OP_LESS_OR_EQUAL;
    case CompareOp::Greater:
        return VK_COMPARE_OP_GREATER;
    case CompareOp::NotEqual:
        return VK_COMPARE_OP_NOT_EQUAL;
    case CompareOp::GreaterOrEqual:
        return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case CompareOp::Always:
        return VK_COMPARE_OP_ALWAYS;
    }
    return VK_COMPARE_OP_ALWAYS;
}

[[nodiscard]] inline VkFilter toVkFilter(FilterMode mode) noexcept {
    return (mode == FilterMode::Nearest) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
}

[[nodiscard]] inline VkSamplerMipmapMode toVkMipmapMode(FilterMode mode) noexcept {
    return (mode == FilterMode::Nearest) ? VK_SAMPLER_MIPMAP_MODE_NEAREST
                                         : VK_SAMPLER_MIPMAP_MODE_LINEAR;
}

[[nodiscard]] inline VkSamplerAddressMode toVkAddressMode(SamplerAddressMode mode) noexcept {
    switch (mode) {
    case SamplerAddressMode::Repeat:
        return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case SamplerAddressMode::MirroredRepeat:
        return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case SamplerAddressMode::ClampToEdge:
        return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
    return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
}

inline void setVkObjectName(VkDevice device, VkObjectType objectType, u64 objectHandle,
                            std::string_view name) noexcept {
    if (name.empty() || vkSetDebugUtilsObjectNameEXT == nullptr || device == VK_NULL_HANDLE ||
        objectHandle == 0ull) {
        return;
    }
    std::string terminated(name);
    VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
    info.objectType = objectType;
    info.objectHandle = objectHandle;
    info.pObjectName = terminated.c_str();
    vkSetDebugUtilsObjectNameEXT(device, &info);
}

} // namespace cyveyl::rhi::vk
