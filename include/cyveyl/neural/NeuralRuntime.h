#pragma once

// Cyveyl Neural — GPU inference runtime (Jalon N0: tensors, weights and per-op kernels).
//
// Three kernel variants, chosen from the device capabilities (forceable for tests):
//   CoopMatF16  Conv2d as an implicit GEMM on VK_KHR_cooperative_matrix (16x16x16,
//               f16 x f16 -> f32, subgroup scope, subgroup size forced to 32), f16 tensors.
//   ScalarF16   one thread per output value, f16 storage, f32 accumulation.
//   ScalarF32   one thread per output value, f32 storage (needs no optional feature).
// Element-wise / resampling ops have no matrix form: CoopMatF16 uses the ScalarF16 kernels.
// Only the cross-vendor Khronos extension is used; vendor matrix extensions are never enabled.
//
// SPIR-V modules are loaded from NeuralRuntimeDesc::spirvDir (the build tree's shaders/ dir, or
// the installed share/Cyveyl/spv): NnConv2d{F32,F16,CoopMatF16}.cs.spv and
// NnEltwise<Op>{F32,F16}.cs.spv.
//
// Recording functions only record commands; the caller submits. Between dependent ops, call
// recordComputeBarrier(). Tensors are GPU-only buffers addressed through BDA.

#include "cyveyl/core/Status.h"
#include "cyveyl/neural/Ops.h"
#include "cyveyl/neural/ReferenceExecutor.h"
#include "cyveyl/neural/Tensor.h"
#include "cyveyl/rhi/CommandList.h"
#include "cyveyl/rhi/Device.h"

#include <array>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cyveyl::neural {

enum class KernelVariant : u8 {
    CoopMatF16 = 0,
    ScalarF16,
    ScalarF32,
};

inline constexpr u32 kKernelVariantCount = 3u;

[[nodiscard]] constexpr const char* kernelVariantName(KernelVariant v) noexcept {
    switch (v) {
    case KernelVariant::CoopMatF16: return "CoopMatF16";
    case KernelVariant::ScalarF16: return "ScalarF16";
    case KernelVariant::ScalarF32: return "ScalarF32";
    }
    return "?";
}

[[nodiscard]] constexpr TensorType tensorTypeFor(KernelVariant v) noexcept {
    return v == KernelVariant::ScalarF32 ? TensorType::F32 : TensorType::F16;
}

[[nodiscard]] constexpr ReferencePrecision referencePrecisionFor(KernelVariant v) noexcept {
    return v == KernelVariant::ScalarF32 ? ReferencePrecision::F32 : ReferencePrecision::F16;
}

// Tile and subgroup required by the CoopMatF16 kernels.
inline constexpr u32 kCoopMatTile = 16u;
inline constexpr u32 kCoopMatSubgroupSize = 32u;

struct VariantSupport {
    bool supported = false;
    std::string reason; // why the variant is unavailable (empty when supported)
};

// Pure capability check (no device needed; tests use synthetic capabilities).
[[nodiscard]] VariantSupport queryVariantSupport(const rhi::DeviceCapabilities& caps,
                                                 KernelVariant variant);
// Fastest supported variant: CoopMatF16, then ScalarF16, then ScalarF32.
[[nodiscard]] KernelVariant selectVariant(const rhi::DeviceCapabilities& caps);

struct GpuTensor {
    rhi::BufferHandle buffer{};
    u64 address = 0ull;
    TensorShape shape{};
    TensorType type = TensorType::F16;
    u64 sizeBytes = 0ull;

    [[nodiscard]] bool valid() const noexcept {
        return buffer.valid() && address != 0ull;
    }
};

// Convolution weights packed for one kernel variant.
//   Scalar variants: OHWI [cout][k][k][cin] in the variant's element type.
//   CoopMatF16: [kPad][coutPad] f16 (row k = (ky * k + kx) * cin + ci, column = output channel),
//   zero padded to multiples of 16.
struct ConvWeights {
    rhi::BufferHandle weights{};
    rhi::BufferHandle bias{};
    u64 weightsAddress = 0ull;
    u64 biasAddress = 0ull;
    Conv2dDesc desc{};
    KernelVariant variant = KernelVariant::ScalarF32;
    u32 kPad = 0u;
    u32 coutPad = 0u;

    [[nodiscard]] bool valid() const noexcept {
        return weights.valid() && weightsAddress != 0ull;
    }
};

struct NeuralRuntimeDesc {
    std::filesystem::path spirvDir;
    // When set, only this variant is loaded and it becomes the default (error if unsupported).
    std::optional<KernelVariant> forcedVariant;
};

class NeuralRuntime {
public:
    NeuralRuntime() = default;
    ~NeuralRuntime();
    NeuralRuntime(const NeuralRuntime&) = delete;
    NeuralRuntime& operator=(const NeuralRuntime&) = delete;

    // Loads the kernels of every supported variant (or only the forced one). A variant whose
    // pipelines cannot be created is reported unavailable (initialize fails only if none load,
    // or if the forced variant fails).
    [[nodiscard]] Status initialize(rhi::Device& device, const NeuralRuntimeDesc& desc);
    // Waits for the device to be idle, then destroys pipelines and shaders. Tensors and weights
    // are owned by the caller (destroyTensor / destroyConvWeights).
    void shutdown();

    [[nodiscard]] bool isInitialized() const noexcept {
        return device_ != nullptr;
    }
    [[nodiscard]] KernelVariant defaultVariant() const noexcept {
        return defaultVariant_;
    }
    [[nodiscard]] bool hasVariant(KernelVariant variant) const noexcept;
    [[nodiscard]] const std::string& variantUnavailableReason(KernelVariant variant) const noexcept;

    // Tensors (GPU-only, BDA). destroyTensor retires the buffer GPU-safely.
    [[nodiscard]] Result<GpuTensor> createTensor(const TensorShape& shape, TensorType type,
                                                 std::string_view debugName = {});
    void destroyTensor(GpuTensor& tensor);
    // Host values are rounded to binary16 for f16 tensors. Blocking (staging + submitAndWait).
    [[nodiscard]] Status upload(const GpuTensor& tensor, std::span<const f32> values);
    // Blocking readback (copy to a host-visible buffer + submitAndWait); returns f32 values.
    [[nodiscard]] Result<std::vector<f32>> download(const GpuTensor& tensor);

    // Packs host weights (OHWI) and bias for a variant. Blocking upload.
    [[nodiscard]] Result<ConvWeights> createConvWeights(const Conv2dDesc& desc,
                                                        std::span<const f32> weightsOhwi,
                                                        std::span<const f32> bias,
                                                        KernelVariant variant);
    void destroyConvWeights(ConvWeights& weights);

    // in: [H, W, cin], out: conv2dOutputShape(in, desc); tensor types must match the variant.
    [[nodiscard]] Status recordConv2d(rhi::CommandList& cmd, const ConvWeights& weights,
                                      const GpuTensor& input, const GpuTensor& output) const;
    // b is required for Add / Mul / Concat. `variant` selects the kernel precision.
    [[nodiscard]] Status recordEltwise(rhi::CommandList& cmd, EltwiseOp op, KernelVariant variant,
                                       const GpuTensor& a, const GpuTensor* b,
                                       const GpuTensor& output,
                                       const EltwiseParams& params = {}) const;

    // Compute -> compute (and transfer) dependency between two recorded ops.
    static void recordComputeBarrier(rhi::CommandList& cmd);

private:
    struct Kernel {
        rhi::ShaderHandle shader{};
        rhi::PipelineHandle pipeline{};
    };

    [[nodiscard]] Status loadVariant(KernelVariant variant);
    [[nodiscard]] Result<Kernel> loadKernel(const std::string& fileName, const std::string& entry,
                                            u32 requiredSubgroupSize);
    void destroyKernel(Kernel& kernel);
    [[nodiscard]] Result<rhi::BufferHandle> createDeviceBuffer(u64 sizeBytes,
                                                               std::string_view debugName);
    [[nodiscard]] Status uploadRaw(rhi::BufferHandle buffer, std::span<const f32> values,
                                   TensorType type);
    [[nodiscard]] Status checkDispatch(u32 x, u32 y, u32 z) const;

    rhi::Device* device_ = nullptr;
    std::filesystem::path spirvDir_;
    KernelVariant defaultVariant_ = KernelVariant::ScalarF32;
    std::array<bool, kKernelVariantCount> loaded_{};
    std::array<std::string, kKernelVariantCount> unavailableReason_{};
    std::array<Kernel, kKernelVariantCount> convKernels_{};
    // [0] = F16 storage, [1] = F32 storage
    std::array<std::array<Kernel, kEltwiseOpCount>, 2> eltwiseKernels_{};
    std::array<bool, 2> eltwiseLoaded_{};
};

} // namespace cyveyl::neural
