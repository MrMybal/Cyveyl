#include "debug/Trace.h"
#include "cyveyl/neural/ReferenceExecutor.h"

#include <cyskalyr/extra/Half.h>

#include <algorithm>
#include <cmath>

namespace cyveyl::neural {

f32 ReferenceExecutor::activate(f32 value, Activation activation, f32 leakySlope) noexcept {
    switch (activation) {
    case Activation::ReLU:
        return std::max(value, 0.0f);
    case Activation::LeakyReLU:
        return value >= 0.0f ? value : value * leakySlope;
    case Activation::Sigmoid:
        return 1.0f / (1.0f + cyskalyr::exp(-value));
    case Activation::Tanh:
        return cyskalyr::tanh(value);
    case Activation::None:
        break;
    }
    return value;
}

f32 ReferenceExecutor::store(f64 value) const noexcept {
    const f32 v = static_cast<f32>(value);
    return precision_ == ReferencePrecision::F16 ? cyskalyr::halfBitsToFloat(cyskalyr::floatToHalfBits(v)) : v;
}

f32 ReferenceExecutor::load(f32 value) const noexcept {
    return precision_ == ReferencePrecision::F16 ? cyskalyr::halfBitsToFloat(cyskalyr::floatToHalfBits(value)) : value;
}

Result<HostTensor> ReferenceExecutor::conv2d(const HostTensor& input, const Conv2dDesc& desc,
                                             std::span<const f32> weightsOhwi,
                                             std::span<const f32> bias) const {
    CYVEYL_TRACE_SCOPE("Cyveyl.ReferenceExecutor.conv2d");
    if (Status st = validateConv2d(desc); !st) {
        return st;
    }
    if (Status st = validateShape(input.shape); !st) {
        return st;
    }
    if (input.shape.c != desc.cin) {
        return Result<HostTensor>::error(StatusCode::InvalidArgument,
                                         "Conv2d: input channels " + std::to_string(input.shape.c) +
                                             " != cin " + std::to_string(desc.cin));
    }
    if (weightsOhwi.size() != desc.weightCount()) {
        return Result<HostTensor>::error(StatusCode::InvalidArgument,
                                         "Conv2d: weight count does not match cout*k*k*cin");
    }
    if (desc.hasBias && bias.size() != desc.cout) {
        return Result<HostTensor>::error(StatusCode::InvalidArgument,
                                         "Conv2d: bias count does not match cout");
    }

    const TensorShape outShape = conv2dOutputShape(input.shape, desc);
    HostTensor out(outShape);
    const i32 pad = static_cast<i32>(desc.pad());
    const u32 k = desc.kernelSize;
    const u32 kTotal = desc.kTotal();

    for (u32 oy = 0u; oy < outShape.h; ++oy) {
        for (u32 ox = 0u; ox < outShape.w; ++ox) {
            for (u32 oc = 0u; oc < desc.cout; ++oc) {
                f64 acc = desc.hasBias ? static_cast<f64>(load(bias[oc])) : 0.0;
                for (u32 ky = 0u; ky < k; ++ky) {
                    const i32 iy = static_cast<i32>(oy * desc.stride) - pad + static_cast<i32>(ky);
                    if (iy < 0 || iy >= static_cast<i32>(input.shape.h)) {
                        continue;
                    }
                    for (u32 kx = 0u; kx < k; ++kx) {
                        const i32 ix =
                            static_cast<i32>(ox * desc.stride) - pad + static_cast<i32>(kx);
                        if (ix < 0 || ix >= static_cast<i32>(input.shape.w)) {
                            continue;
                        }
                        const usize wBase =
                            static_cast<usize>(oc) * kTotal + (ky * k + kx) * desc.cin;
                        for (u32 ci = 0u; ci < desc.cin; ++ci) {
                            acc += static_cast<f64>(load(
                                       input.at(static_cast<u32>(iy), static_cast<u32>(ix), ci))) *
                                   static_cast<f64>(load(weightsOhwi[wBase + ci]));
                        }
                    }
                }
                out.at(oy, ox, oc) = store(static_cast<f64>(
                    activate(static_cast<f32>(acc), desc.activation, desc.leakySlope)));
            }
        }
    }
    return out;
}

Result<HostTensor> ReferenceExecutor::eltwise(EltwiseOp op, const HostTensor& a,
                                              const HostTensor* b,
                                              const EltwiseParams& params) const {
    CYVEYL_TRACE_SCOPE("Cyveyl.ReferenceExecutor.eltwise");
    if (eltwiseOpIsBinary(op) && b == nullptr) {
        return Result<HostTensor>::error(StatusCode::InvalidArgument,
                                         std::string(eltwiseOpName(op)) +
                                             ": second operand missing");
    }
    auto shapeRes = eltwiseOutputShape(op, a.shape, b != nullptr ? b->shape : TensorShape{});
    if (!shapeRes) {
        return shapeRes.status();
    }
    const TensorShape os = shapeRes.value();
    HostTensor out(os);

    for (u32 y = 0u; y < os.h; ++y) {
        for (u32 x = 0u; x < os.w; ++x) {
            for (u32 c = 0u; c < os.c; ++c) {
                f64 v = 0.0;
                switch (op) {
                case EltwiseOp::Add:
                    v = static_cast<f64>(load(a.at(y, x, c))) + load(b->at(y, x, c));
                    break;
                case EltwiseOp::Mul:
                    v = static_cast<f64>(load(a.at(y, x, c))) * load(b->at(y, x, c));
                    break;
                case EltwiseOp::Clamp:
                    v = std::clamp(load(a.at(y, x, c)), params.clampMin, params.clampMax);
                    break;
                case EltwiseOp::Concat:
                    v = c < a.shape.c ? load(a.at(y, x, c)) : load(b->at(y, x, c - a.shape.c));
                    break;
                case EltwiseOp::PixelShuffle:
                    v = load(a.at(y / 2u, x / 2u, c * 4u + (y & 1u) * 2u + (x & 1u)));
                    break;
                case EltwiseOp::PixelUnshuffle:
                    v = load(a.at(y * 2u + ((c >> 1u) & 1u), x * 2u + (c & 1u), c >> 2u));
                    break;
                case EltwiseOp::UpsampleBilinear2x: {
                    // Same arithmetic as the shader (f32), half-pixel centers, edge clamp.
                    const f32 sx = std::max((static_cast<f32>(x) + 0.5f) * 0.5f - 0.5f, 0.0f);
                    const f32 sy = std::max((static_cast<f32>(y) + 0.5f) * 0.5f - 0.5f, 0.0f);
                    const u32 x0 = std::min(static_cast<u32>(sx), a.shape.w - 1u);
                    const u32 y0 = std::min(static_cast<u32>(sy), a.shape.h - 1u);
                    const u32 x1 = std::min(x0 + 1u, a.shape.w - 1u);
                    const u32 y1 = std::min(y0 + 1u, a.shape.h - 1u);
                    const f64 fx = static_cast<f64>(sx) - x0;
                    const f64 fy = static_cast<f64>(sy) - y0;
                    const f64 v00 = load(a.at(y0, x0, c));
                    const f64 v01 = load(a.at(y0, x1, c));
                    const f64 v10 = load(a.at(y1, x0, c));
                    const f64 v11 = load(a.at(y1, x1, c));
                    const f64 top = v00 + (v01 - v00) * fx;
                    const f64 bottom = v10 + (v11 - v10) * fx;
                    v = top + (bottom - top) * fy;
                    break;
                }
                case EltwiseOp::AvgPool2x2:
                    v = (static_cast<f64>(load(a.at(y * 2u, x * 2u, c))) +
                         load(a.at(y * 2u, x * 2u + 1u, c)) + load(a.at(y * 2u + 1u, x * 2u, c)) +
                         load(a.at(y * 2u + 1u, x * 2u + 1u, c))) *
                        0.25;
                    break;
                case EltwiseOp::MaxPool2x2:
                    v = std::max(std::max(load(a.at(y * 2u, x * 2u, c)),
                                          load(a.at(y * 2u, x * 2u + 1u, c))),
                                 std::max(load(a.at(y * 2u + 1u, x * 2u, c)),
                                          load(a.at(y * 2u + 1u, x * 2u + 1u, c))));
                    break;
                }
                out.at(y, x, c) = store(v);
            }
        }
    }
    return out;
}

} // namespace cyveyl::neural
