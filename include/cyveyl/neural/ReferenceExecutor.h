#pragma once

// Cyveyl Neural — CPU FP32 reference executor (the ground truth for GPU parity tests).
//
// Every operation computes in double precision internally. With ReferencePrecision::F16 the
// executor emulates the f16 GPU variants exactly where they round: inputs, weights and bias are
// rounded to binary16 before use and every output value is rounded to binary16 after the
// activation (accumulation itself stays wide, like the f32 accumulators of the GPU kernels).

#include "cyveyl/core/Status.h"
#include "cyveyl/neural/Ops.h"
#include "cyveyl/neural/Tensor.h"

#include <span>

namespace cyveyl::neural {

enum class ReferencePrecision : u8 {
    F32 = 0, // plain f32 storage (matches the ScalarF32 kernels)
    F16,     // f16 storage emulation (matches ScalarF16 / CoopMatF16)
};

class ReferenceExecutor {
public:
    explicit ReferenceExecutor(ReferencePrecision precision = ReferencePrecision::F32) noexcept
        : precision_(precision) {}

    [[nodiscard]] ReferencePrecision precision() const noexcept {
        return precision_;
    }

    // weightsOhwi: [cout][kernel][kernel][cin]; bias: [cout] (ignored when !desc.hasBias).
    [[nodiscard]] Result<HostTensor> conv2d(const HostTensor& input, const Conv2dDesc& desc,
                                            std::span<const f32> weightsOhwi,
                                            std::span<const f32> bias) const;

    // b is only read by binary ops (Add, Mul, Concat).
    [[nodiscard]] Result<HostTensor> eltwise(EltwiseOp op, const HostTensor& a,
                                             const HostTensor* b = nullptr,
                                             const EltwiseParams& params = {}) const;

    // Applies the activation used by the GPU kernels (computed in f32).
    [[nodiscard]] static f32 activate(f32 value, Activation activation, f32 leakySlope) noexcept;

    // Value as stored by this precision (identity for F32, binary16 rounding for F16).
    [[nodiscard]] f32 store(f64 value) const noexcept;

private:
    [[nodiscard]] f32 load(f32 value) const noexcept;

    ReferencePrecision precision_;
};

} // namespace cyveyl::neural
