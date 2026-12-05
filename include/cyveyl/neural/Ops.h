#pragma once

// Cyveyl Neural — operation set of Jalon N0 (descriptions shared by the CPU reference executor
// and the GPU runtime).
//
//   Conv2d          kernel 1x1 / 3x3, stride 1 / 2, "same" padding (pad = kernel / 2, zeros),
//                   optional bias, fused activation. Weights are OHWI: [cout][ky][kx][cin].
//                   Output [ceil(H / stride), ceil(W / stride), cout]. Dense = Conv2d 1x1.
//   Add, Mul        element-wise, identical shapes.
//   Clamp           element-wise clamp(x, min, max).
//   Concat          along channels: [H, W, Ca] ++ [H, W, Cb] -> [H, W, Ca + Cb].
//   PixelShuffle    r = 2: [H, W, 4C] -> [2H, 2W, C]; input channel = c * 4 + i * 2 + j for the
//                   output pixel (2y + i, 2x + j) (same order as PyTorch pixel_shuffle).
//   PixelUnshuffle  r = 2: inverse of PixelShuffle, [H, W, C] -> [H/2, W/2, 4C] (H, W even).
//   UpsampleBilinear2x  [H, W, C] -> [2H, 2W, C], half-pixel centers (align_corners = false),
//                   edge clamp.
//   AvgPool2x2, MaxPool2x2  [H, W, C] -> [floor(H/2), floor(W/2), C].

#include "cyveyl/core/Status.h"
#include "cyveyl/neural/Tensor.h"

namespace cyveyl::neural {

// Values match the shader constants in shaders/cyveyl/neural/NnCommon.slang.
enum class Activation : u32 {
    None = 0u,
    ReLU = 1u,
    LeakyReLU = 2u,
    Sigmoid = 3u,
    Tanh = 4u,
};

[[nodiscard]] constexpr const char* activationName(Activation a) noexcept {
    switch (a) {
    case Activation::None: return "None";
    case Activation::ReLU: return "ReLU";
    case Activation::LeakyReLU: return "LeakyReLU";
    case Activation::Sigmoid: return "Sigmoid";
    case Activation::Tanh: return "Tanh";
    }
    return "?";
}

struct Conv2dDesc {
    u32 kernelSize = 3u; // 1 or 3
    u32 stride = 1u;     // 1 or 2
    u32 cin = 0u;
    u32 cout = 0u;
    bool hasBias = true;
    Activation activation = Activation::None;
    f32 leakySlope = 0.01f;

    [[nodiscard]] constexpr u32 pad() const noexcept {
        return kernelSize / 2u;
    }
    // Weights per output channel, without the 32-bit wrap of kTotal().
    [[nodiscard]] constexpr u64 kTotal64() const noexcept {
        return static_cast<u64>(kernelSize) * kernelSize * cin;
    }
    // 32-bit value given to the shaders: exact for a description accepted by validateConv2d().
    [[nodiscard]] constexpr u32 kTotal() const noexcept {
        return static_cast<u32>(kTotal64());
    }
    [[nodiscard]] constexpr u64 weightCount() const noexcept {
        return static_cast<u64>(cout) * kTotal64();
    }
};

[[nodiscard]] inline Status validateConv2d(const Conv2dDesc& d) {
    if (d.kernelSize != 1u && d.kernelSize != 3u) {
        return Status::error(StatusCode::UnsupportedFeature, "Conv2d: kernelSize must be 1 or 3");
    }
    if (d.stride != 1u && d.stride != 2u) {
        return Status::error(StatusCode::UnsupportedFeature, "Conv2d: stride must be 1 or 2");
    }
    if (d.cin == 0u || d.cout == 0u) {
        return Status::error(StatusCode::InvalidArgument, "Conv2d: cin and cout must be > 0");
    }
    if (static_cast<u32>(d.activation) > static_cast<u32>(Activation::Tanh)) {
        return Status::error(StatusCode::InvalidArgument, "Conv2d: unknown activation");
    }
    // The shaders index the weights with 32-bit integers (kTotal, oc * kTotal + k): a product
    // that wraps would pass a weight array far smaller than the one they read.
    if (d.kTotal64() > 0xFFFFFFFFull) {
        return Status::error(StatusCode::InvalidArgument,
                             "Conv2d: kernelSize * kernelSize * cin exceeds 2^32-1");
    }
    if (d.weightCount() > kMaxTensorElements) {
        return Status::error(StatusCode::InvalidArgument,
                             "Conv2d: more than 2^32-1 weights");
    }
    return Status::ok();
}

[[nodiscard]] constexpr TensorShape conv2dOutputShape(const TensorShape& in,
                                                      const Conv2dDesc& d) noexcept {
    return TensorShape{(in.h + d.stride - 1u) / d.stride, (in.w + d.stride - 1u) / d.stride,
                       d.cout};
}

enum class EltwiseOp : u8 {
    Add = 0,
    Mul,
    Clamp,
    Concat,
    PixelShuffle,
    PixelUnshuffle,
    UpsampleBilinear2x,
    AvgPool2x2,
    MaxPool2x2,
};

inline constexpr u32 kEltwiseOpCount = 9u;

[[nodiscard]] constexpr const char* eltwiseOpName(EltwiseOp op) noexcept {
    switch (op) {
    case EltwiseOp::Add: return "Add";
    case EltwiseOp::Mul: return "Mul";
    case EltwiseOp::Clamp: return "Clamp";
    case EltwiseOp::Concat: return "Concat";
    case EltwiseOp::PixelShuffle: return "PixelShuffle";
    case EltwiseOp::PixelUnshuffle: return "PixelUnshuffle";
    case EltwiseOp::UpsampleBilinear2x: return "UpsampleBilinear2x";
    case EltwiseOp::AvgPool2x2: return "AvgPool2x2";
    case EltwiseOp::MaxPool2x2: return "MaxPool2x2";
    }
    return "?";
}

[[nodiscard]] constexpr bool eltwiseOpIsBinary(EltwiseOp op) noexcept {
    return op == EltwiseOp::Add || op == EltwiseOp::Mul || op == EltwiseOp::Concat;
}

// Output shape of an element-wise / resampling op (b is ignored for unary ops). Returns an
// error for incompatible shapes.
[[nodiscard]] inline Result<TensorShape> eltwiseOutputShape(EltwiseOp op, const TensorShape& a,
                                                            const TensorShape& b = {}) {
    if (Status st = validateShape(a); !st) {
        return st;
    }
    // Output dimensions are computed in 64 bits and validated: h * 2, c * 4 or ca + cb of two
    // valid shapes can exceed 32 bits (and wrap to a small, plausible shape).
    const auto checked = [op](u64 h, u64 w, u64 c) -> Result<TensorShape> {
        if (h > 0xFFFFFFFFull || w > 0xFFFFFFFFull || c > 0xFFFFFFFFull) {
            return Result<TensorShape>::error(StatusCode::InvalidArgument,
                                              std::string(eltwiseOpName(op)) +
                                                  ": output dimension exceeds 2^32-1");
        }
        const TensorShape out{static_cast<u32>(h), static_cast<u32>(w), static_cast<u32>(c)};
        if (Status st = validateShape(out); !st) {
            return st;
        }
        return out;
    };
    switch (op) {
    case EltwiseOp::Add:
    case EltwiseOp::Mul:
        if (!(a == b)) {
            return Result<TensorShape>::error(StatusCode::InvalidArgument,
                                              std::string(eltwiseOpName(op)) +
                                                  ": operand shapes differ " + toString(a) +
                                                  " vs " + toString(b));
        }
        return a;
    case EltwiseOp::Clamp:
        return a;
    case EltwiseOp::Concat:
        if (a.h != b.h || a.w != b.w || b.c == 0u) {
            return Result<TensorShape>::error(StatusCode::InvalidArgument,
                                              "Concat: spatial shapes differ " + toString(a) +
                                                  " vs " + toString(b));
        }
        return checked(a.h, a.w, static_cast<u64>(a.c) + b.c);
    case EltwiseOp::PixelShuffle:
        if (a.c % 4u != 0u) {
            return Result<TensorShape>::error(StatusCode::InvalidArgument,
                                              "PixelShuffle: channels must be a multiple of 4");
        }
        return checked(static_cast<u64>(a.h) * 2u, static_cast<u64>(a.w) * 2u, a.c / 4u);
    case EltwiseOp::PixelUnshuffle:
        if (a.h % 2u != 0u || a.w % 2u != 0u) {
            return Result<TensorShape>::error(StatusCode::InvalidArgument,
                                              "PixelUnshuffle: height and width must be even");
        }
        return checked(a.h / 2u, a.w / 2u, static_cast<u64>(a.c) * 4u);
    case EltwiseOp::UpsampleBilinear2x:
        return checked(static_cast<u64>(a.h) * 2u, static_cast<u64>(a.w) * 2u, a.c);
    case EltwiseOp::AvgPool2x2:
    case EltwiseOp::MaxPool2x2:
        if (a.h < 2u || a.w < 2u) {
            return Result<TensorShape>::error(StatusCode::InvalidArgument,
                                              "Pool2x2: height and width must be >= 2");
        }
        return checked(a.h / 2u, a.w / 2u, a.c);
    }
    return Result<TensorShape>::error(StatusCode::InvalidArgument, "Unknown element-wise op");
}

struct EltwiseParams {
    f32 clampMin = 0.0f;
    f32 clampMax = 1.0f;
};

} // namespace cyveyl::neural
