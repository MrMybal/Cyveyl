#pragma once

// Cyveyl Neural — exact IEEE 754 binary16 <-> binary32 conversion (host side).
//
// floatToHalf rounds to nearest, ties to even (the rounding used by GPUs for f32 -> f16 stores),
// handles subnormals, overflow to infinity, infinities and NaN (quiet, sign preserved).
// halfToFloat is exact (every binary16 value is representable in binary32).

#include "cyveyl/core/Types.h"

#include <bit>
#include <cmath>

namespace cyveyl::neural {

[[nodiscard]] constexpr u16 floatToHalf(f32 value) noexcept {
    const u32 bits = std::bit_cast<u32>(value);
    const u32 sign = (bits >> 16u) & 0x8000u;
    const u32 exponent = (bits >> 23u) & 0xFFu;
    u32 mantissa = bits & 0x007FFFFFu;

    if (exponent == 0xFFu) { // Inf / NaN
        if (mantissa == 0u) {
            return static_cast<u16>(sign | 0x7C00u);
        }
        return static_cast<u16>(sign | 0x7E00u | (mantissa >> 13u)); // quiet NaN
    }

    const i32 halfExponent = static_cast<i32>(exponent) - 127 + 15;
    if (halfExponent >= 0x1F) { // overflow -> Inf
        return static_cast<u16>(sign | 0x7C00u);
    }

    if (halfExponent <= 0) { // subnormal half or zero
        if (halfExponent < -10) {
            return static_cast<u16>(sign); // underflows to signed zero (even after rounding)
        }
        mantissa |= 0x00800000u; // implicit leading one
        const u32 shift = static_cast<u32>(14 - halfExponent);
        u32 halfMantissa = mantissa >> shift;
        const u32 remainder = mantissa & ((1u << shift) - 1u);
        const u32 halfway = 1u << (shift - 1u);
        if (remainder > halfway || (remainder == halfway && (halfMantissa & 1u) != 0u)) {
            ++halfMantissa; // may carry into the smallest normal: still a valid encoding
        }
        return static_cast<u16>(sign | halfMantissa);
    }

    u32 halfBits = (static_cast<u32>(halfExponent) << 10u) | (mantissa >> 13u);
    const u32 remainder = mantissa & 0x1FFFu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (halfBits & 1u) != 0u)) {
        ++halfBits; // carry may round up to the next exponent, or to Inf (0x7C00): both correct
    }
    return static_cast<u16>(sign | halfBits);
}

[[nodiscard]] constexpr f32 halfToFloat(u16 half) noexcept {
    const u32 sign = (static_cast<u32>(half) & 0x8000u) << 16u;
    const u32 exponent = (static_cast<u32>(half) >> 10u) & 0x1Fu;
    u32 mantissa = static_cast<u32>(half) & 0x03FFu;

    if (exponent == 0x1Fu) { // Inf / NaN
        return std::bit_cast<f32>(sign | 0x7F800000u | (mantissa << 13u));
    }
    if (exponent == 0u) {
        if (mantissa == 0u) {
            return std::bit_cast<f32>(sign);
        }
        // Subnormal: normalize
        u32 e = 127u - 15u + 1u;
        while ((mantissa & 0x0400u) == 0u) {
            mantissa <<= 1u;
            --e;
        }
        mantissa &= 0x03FFu;
        return std::bit_cast<f32>(sign | (e << 23u) | (mantissa << 13u));
    }
    return std::bit_cast<f32>(sign | ((exponent + 127u - 15u) << 23u) | (mantissa << 13u));
}

// Rounds a float to the nearest representable binary16 value (returned as f32).
[[nodiscard]] constexpr f32 roundToHalf(f32 value) noexcept {
    return halfToFloat(floatToHalf(value));
}

// Distance between |value| (rounded to binary16) and the next representable binary16 value.
// Used to express f16 tolerances in units in the last place (ULP).
[[nodiscard]] inline f32 halfUlp(f32 value) noexcept {
    const f32 a = std::fabs(roundToHalf(value));
    if (!std::isfinite(a)) {
        return INFINITY;
    }
    const u16 h = floatToHalf(a);
    if (h >= 0x7BFFu) { // largest finite half: use the previous step
        return halfToFloat(0x7BFFu) - halfToFloat(0x7BFEu);
    }
    return halfToFloat(static_cast<u16>(h + 1u)) - a;
}

} // namespace cyveyl::neural
