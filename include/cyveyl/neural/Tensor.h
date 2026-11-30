#pragma once

// Cyveyl Neural — tensor shapes, element types and host tensors.
//
// Layout: NHWC with batch 1. Element (y, x, c) of an [H, W, C] tensor lives at index
// (y * W + x) * C + c. A Dense layer is expressed as a 1x1 convolution on an [H, W, Cin] tensor
// (H = W = 1 for a single feature vector).

#include "cyveyl/core/Status.h"
#include "cyveyl/core/Types.h"

#include <string>
#include <vector>

namespace cyveyl::neural {

enum class TensorType : u8 {
    F16 = 0,
    F32,
};

[[nodiscard]] constexpr u32 tensorElementBytes(TensorType type) noexcept {
    return type == TensorType::F16 ? 2u : 4u;
}

[[nodiscard]] constexpr const char* tensorTypeName(TensorType type) noexcept {
    return type == TensorType::F16 ? "f16" : "f32";
}

struct TensorShape {
    u32 h = 0u;
    u32 w = 0u;
    u32 c = 0u;

    [[nodiscard]] constexpr u64 elementCount() const noexcept {
        return static_cast<u64>(h) * static_cast<u64>(w) * static_cast<u64>(c);
    }
    [[nodiscard]] constexpr bool empty() const noexcept {
        return h == 0u || w == 0u || c == 0u;
    }
    [[nodiscard]] constexpr u64 index(u32 y, u32 x, u32 channel) const noexcept {
        return (static_cast<u64>(y) * w + x) * c + channel;
    }
    friend constexpr bool operator==(const TensorShape&, const TensorShape&) = default;
};

[[nodiscard]] inline std::string toString(const TensorShape& s) {
    return "[" + std::to_string(s.h) + "," + std::to_string(s.w) + "," + std::to_string(s.c) + "]";
}

// Largest tensor accepted by the runtime: element indices are 32-bit in the shaders.
inline constexpr u64 kMaxTensorElements = 0xFFFFFFFFull;

[[nodiscard]] inline Status validateShape(const TensorShape& s) {
    if (s.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Neural tensor shape has a zero dimension");
    }
    if (s.elementCount() > kMaxTensorElements) {
        return Status::error(StatusCode::InvalidArgument,
                             "Neural tensor has more than 2^32-1 elements " + toString(s));
    }
    return Status::ok();
}

// Host tensor (reference executor, uploads/downloads). Always stores f32 values; f16 tensors
// hold values already rounded to binary16.
struct HostTensor {
    TensorShape shape{};
    std::vector<f32> data;

    HostTensor() = default;
    explicit HostTensor(TensorShape s, f32 fill = 0.0f)
        : shape(s), data(static_cast<usize>(s.elementCount()), fill) {}

    [[nodiscard]] f32& at(u32 y, u32 x, u32 channel) noexcept {
        return data[static_cast<usize>(shape.index(y, x, channel))];
    }
    [[nodiscard]] f32 at(u32 y, u32 x, u32 channel) const noexcept {
        return data[static_cast<usize>(shape.index(y, x, channel))];
    }
};

} // namespace cyveyl::neural
