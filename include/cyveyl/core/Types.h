#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cyveyl {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;
using usize = std::size_t;

inline constexpr u32 kInvalidIndex = std::numeric_limits<u32>::max();
inline constexpr u32 kInvalidBindlessIndex = std::numeric_limits<u32>::max();
inline constexpr u64 kInvalidDeviceAddress = 0ull;

template <typename Tag>
struct Handle {
    u32 index = kInvalidIndex;
    u32 generation = 0u;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return index != kInvalidIndex && generation != 0u;
    }

    [[nodiscard]] constexpr explicit operator bool() const noexcept {
        return valid();
    }

    [[nodiscard]] constexpr bool operator==(const Handle&) const noexcept = default;
    [[nodiscard]] constexpr auto operator<=>(const Handle&) const noexcept = default;
};

struct Extent2D {
    u32 width = 0u;
    u32 height = 0u;

    [[nodiscard]] constexpr bool operator==(const Extent2D&) const noexcept = default;
};

struct Extent3D {
    u32 width = 1u;
    u32 height = 1u;
    u32 depth = 1u;

    [[nodiscard]] constexpr bool operator==(const Extent3D&) const noexcept = default;
};

struct Offset2D {
    i32 x = 0;
    i32 y = 0;

    [[nodiscard]] constexpr bool operator==(const Offset2D&) const noexcept = default;
};

struct Offset3D {
    i32 x = 0;
    i32 y = 0;
    i32 z = 0;

    [[nodiscard]] constexpr bool operator==(const Offset3D&) const noexcept = default;
};

struct Rect2D {
    Offset2D offset{};
    Extent2D extent{};

    [[nodiscard]] constexpr bool operator==(const Rect2D&) const noexcept = default;
};

struct Viewport {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 width = 0.0f;
    f32 height = 0.0f;
    f32 minDepth = 0.0f;
    f32 maxDepth = 1.0f;
};

[[nodiscard]] constexpr bool isPowerOfTwo(u64 value) noexcept {
    return value != 0ull && (value & (value - 1ull)) == 0ull;
}

[[nodiscard]] constexpr u64 alignUp(u64 value, u64 alignment) noexcept {
    if (alignment <= 1ull) {
        return value;
    }
    return ((value + alignment - 1ull) / alignment) * alignment;
}

template <typename Enum>
struct EnableBitmaskOperators : std::false_type {};

template <typename Enum>
inline constexpr bool kEnableBitmaskOperators = EnableBitmaskOperators<Enum>::value;

#define CYVEYL_DEFINE_BITMASK_OPS(EnumType)                                                        \
    [[nodiscard]] constexpr EnumType operator|(EnumType lhs, EnumType rhs) noexcept {              \
        using U = std::underlying_type_t<EnumType>;                                                \
        return static_cast<EnumType>(static_cast<U>(lhs) | static_cast<U>(rhs));                   \
    }                                                                                              \
    [[nodiscard]] constexpr EnumType operator&(EnumType lhs, EnumType rhs) noexcept {              \
        using U = std::underlying_type_t<EnumType>;                                                \
        return static_cast<EnumType>(static_cast<U>(lhs) & static_cast<U>(rhs));                   \
    }                                                                                              \
    [[nodiscard]] constexpr EnumType operator^(EnumType lhs, EnumType rhs) noexcept {              \
        using U = std::underlying_type_t<EnumType>;                                                \
        return static_cast<EnumType>(static_cast<U>(lhs) ^ static_cast<U>(rhs));                   \
    }                                                                                              \
    [[nodiscard]] constexpr EnumType operator~(EnumType value) noexcept {                          \
        using U = std::underlying_type_t<EnumType>;                                                \
        return static_cast<EnumType>(~static_cast<U>(value));                                      \
    }                                                                                              \
    constexpr EnumType& operator|=(EnumType& lhs, EnumType rhs) noexcept {                         \
        lhs = lhs | rhs;                                                                           \
        return lhs;                                                                                \
    }                                                                                              \
    constexpr EnumType& operator&=(EnumType& lhs, EnumType rhs) noexcept {                         \
        lhs = lhs & rhs;                                                                           \
        return lhs;                                                                                \
    }

template <typename Enum>
requires kEnableBitmaskOperators<Enum>
[[nodiscard]] constexpr bool hasAnyFlag(Enum value, Enum flags) noexcept {
    using Underlying = std::underlying_type_t<Enum>;
    return (static_cast<Underlying>(value) & static_cast<Underlying>(flags)) != 0;
}

template <typename Enum>
requires kEnableBitmaskOperators<Enum>
[[nodiscard]] constexpr bool hasAllFlags(Enum value, Enum flags) noexcept {
    using Underlying = std::underlying_type_t<Enum>;
    return (static_cast<Underlying>(value) & static_cast<Underlying>(flags)) ==
           static_cast<Underlying>(flags);
}

} // namespace cyveyl
