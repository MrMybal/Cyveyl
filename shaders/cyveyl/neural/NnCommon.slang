// Cyveyl Neural — shared definitions for the inference kernels (Jalon N0).
//
// Included (textually, so the -D defines apply) by every neural kernel:
//   CYV_NN_F16 defined -> tensors, weights and bias are stored as f16 (packed in 32-bit words)
//   otherwise          -> tensors, weights and bias are stored as f32
// Arithmetic always accumulates in f32; the f16 variants round only when storing a value.
//
// Tensor layout: NHWC with batch 1, i.e. element (y, x, c) of an [H, W, C] tensor lives at
// index (y * W + x) * C + c. All buffers are accessed through buffer device addresses.
// Clean-room implementation (design references: the Khronos VK_KHR_cooperative_matrix spec and
// the Slang linalg documentation); no third-party code is reproduced.

#pragma once

import glsl; // packHalf2x16 / unpackHalf2x16 (GLSL.std.450, 32-bit operands only)

// f16 storage uses 32-bit words only: element i lives in word i / 2, bits (i & 1) * 16
// (little-endian, i.e. the exact bytes of a plain f16 array). No 16-bit load / store / type is
// emitted: 16-bit accesses through PhysicalStorageBuffer pointers (half or uint16_t) lost the
// device on the AMD Windows driver tested for N0 (25.10), while 32-bit accesses are portable.
// Conversions use UnpackHalf2x16 / PackHalf2x16 (exact for loads, round-to-nearest for stores).
#ifdef CYV_NN_F16
typealias NnElem = uint; // pointer to packed f16 pairs
#else
typealias NnElem = float;
#endif

// Activation ids (must match cyveyl::neural::Activation)
static const uint kNnActNone = 0u;
static const uint kNnActReLU = 1u;
static const uint kNnActLeakyReLU = 2u;
static const uint kNnActSigmoid = 3u;
static const uint kNnActTanh = 4u;

float nnLoad(NnElem* p, uint index) {
#ifdef CYV_NN_F16
    const uint word = p[index >> 1u];
    return unpackHalf2x16(word >> ((index & 1u) * 16u)).x;
#else
    return p[index];
#endif
}

// Stores one element. f16: the other half of the 32-bit word may be written concurrently by
// another invocation, so the update is two atomic bit operations (clear own half, set own half).
void nnStore(NnElem* p, uint index, float v) {
#ifdef CYV_NN_F16
    const uint shift = (index & 1u) * 16u;
    const uint bits = (packHalf2x16(float2(v, 0.0)) & 0xFFFFu) << shift;
    uint old;
    InterlockedAnd(p[index >> 1u], ~(0xFFFFu << shift), old);
    InterlockedOr(p[index >> 1u], bits, old);
#else
    p[index] = v;
#endif
}

// Stores elements (index, index + 1) when the caller owns both. f16 with an even index is a
// single plain 32-bit store; otherwise it falls back to two element stores.
void nnStorePair(NnElem* p, uint index, float v0, float v1) {
#ifdef CYV_NN_F16
    if ((index & 1u) == 0u) {
        p[index >> 1u] = packHalf2x16(float2(v0, v1));
        return;
    }
#endif
    nnStore(p, index, v0);
    nnStore(p, index + 1u, v1);
}

#ifdef CYV_NN_F16
half nnLoadHalf(NnElem* p, uint index) {
    return half(nnLoad(p, index)); // exact: the value is already a binary16 value
}
#endif

float nnActivate(float v, uint act, float leakySlope) {
    switch (act) {
    case kNnActReLU:
        return max(v, 0.0);
    case kNnActLeakyReLU:
        return v >= 0.0 ? v : v * leakySlope;
    case kNnActSigmoid:
        return 1.0 / (1.0 + exp(-v));
    case kNnActTanh:
        return tanh(v);
    default:
        return v;
    }
}

// Convolution parameters (push constants, scalar layout; mirrors NnConvPushGpu in
// src/neural/NeuralRuntime.cpp — 96 bytes).
struct NnConvPush {
    NnElem* input;      // [inH, inW, cin]
    NnElem* output;     // [outH, outW, cout]
    NnElem* weights;    // scalar kernels: OHWI [cout][k][k][cin]; CoopMat: [kPad][coutPad]
    NnElem* bias;       // [cout] (null when the convolution has no bias)
    uint inH;
    uint inW;
    uint cin;
    uint outH;
    uint outW;
    uint cout;
    uint kernelSize;    // 1 or 3
    uint stride;        // 1 or 2
    uint pad;           // kernelSize / 2 ("same" padding)
    uint activation;
    float leakySlope;
    uint kTotal;        // kernelSize * kernelSize * cin
    uint coutPad;       // cout rounded up to 16 (CoopMat weight row pitch)
    uint hasBias;
    uint pad0;
    uint pad1;
};

// Element-wise / resampling parameters (push constants; mirrors NnEltwisePushGpu — 64 bytes).
struct NnEltwisePush {
    NnElem* a;
    NnElem* b;       // second operand (Add, Mul, Concat), null otherwise
    NnElem* output;
    uint aH;
    uint aW;
    uint aC;
    uint bC;         // channels of b (Concat); equal to aC for Add / Mul
    uint outH;
    uint outW;
    uint outC;
    uint pad0;
    float param0;    // Clamp: min
    float param1;    // Clamp: max
};
