// Cyveyl Neural — CPU contracts (Jalon N0, label cpu):
//  1. binary16 conversion the runtime relies on (cyskalyr/extra/Half.h): exact special values,
//     ties-to-even, subnormals, exhaustive round trip, nearest-value property on random floats.
//  2. Shapes: Conv2d output shapes, element-wise shape rules and rejections.
//  3. Reference executor: hand-computed Conv2d / activations / element-wise results, f16
//     storage emulation.
//  4. Kernel variant selection from synthetic DeviceCapabilities.

#include "cyveyl/neural/NeuralRuntime.h"
#include "cyveyl/neural/Ops.h"
#include "cyveyl/neural/ReferenceExecutor.h"
#include "cyveyl/neural/Tensor.h"

#include <cyskalyr/core/Math.h>
#include <cyskalyr/extra/Half.h>
#include <cyskalyr/random/Distributions.h>
#include <cysokl/types/Random.h>

#include <cmath>
#include <cstdio>
#include <vector>

using namespace cyveyl;
using namespace cyveyl::neural;

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] NeuralContracts.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

// Nearest binary16 value, as an f32.
f32 toHalfPrecision(f32 v) {
    return cyskalyr::halfBitsToFloat(cyskalyr::floatToHalfBits(v));
}

bool near(f32 a, f32 b, f32 eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

// ---------------------------------------------------------------------------------------------
void testHalf() {
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(0.0f) == 0x0000u);
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(-0.0f) == 0x8000u);
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(1.0f) == 0x3C00u);
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(-2.0f) == 0xC000u);
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(65504.0f) == 0x7BFFu);              // largest finite
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(65519.0f) == 0x7BFFu);              // below the halfway point
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(65520.0f) == 0x7C00u);              // halfway -> even -> Inf
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(INFINITY) == 0x7C00u);
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(-INFINITY) == 0xFC00u);
    CYVEYL_CHECK(std::isnan(cyskalyr::halfBitsToFloat(cyskalyr::floatToHalfBits(NAN))));
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(cyskalyr::ldexp(1.0f, -14)) == 0x0400u); // smallest normal
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(cyskalyr::ldexp(1.0f, -24)) == 0x0001u); // smallest subnormal
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(cyskalyr::ldexp(1.0f, -25)) == 0x0000u); // tie -> even (zero)
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(cyskalyr::ldexp(3.0f, -26)) == 0x0001u); // above the tie
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(cyskalyr::ldexp(3.0f, -25)) == 0x0002u); // 1.5 ulp tie -> even (2)
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(1.0f + cyskalyr::ldexp(1.0f, -11)) == 0x3C00u);         // tie -> even
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(1.0f + 3.0f * cyskalyr::ldexp(1.0f, -11)) == 0x3C02u);  // tie -> even
    CYVEYL_CHECK(cyskalyr::floatToHalfBits(cyskalyr::ldexp(1023.5f, -24)) == 0x0400u); // subnormal carry -> normal
    CYVEYL_CHECK(cyskalyr::halfBitsToFloat(0x0001u) == cyskalyr::ldexp(1.0f, -24));
    CYVEYL_CHECK(cyskalyr::halfBitsToFloat(0x03FFu) == cyskalyr::ldexp(1023.0f, -24));
    CYVEYL_CHECK(cyskalyr::halfBitsToFloat(0x7BFFu) == 65504.0f);
    CYVEYL_CHECK(near(cyskalyr::halfUlp(1.0f), cyskalyr::ldexp(1.0f, -10), 0.0f));

    // Exhaustive round trip of every non-NaN binary16 value
    u32 roundTripErrors = 0u;
    for (u32 h = 0u; h < 0x10000u; ++h) {
        const u16 half = static_cast<u16>(h);
        const f32 f = cyskalyr::halfBitsToFloat(half);
        if (std::isnan(f)) {
            continue;
        }
        if (cyskalyr::floatToHalfBits(f) != half) {
            ++roundTripErrors;
        }
    }
    CYVEYL_CHECK(roundTripErrors == 0u);

    // Nearest-value property on random finite floats inside the half range
    cysokl::Pcg32 rng(1234u);
    u32 nearestErrors = 0u;
    for (u32 i = 0u; i < 200000u; ++i) {
        const f32 mantissa = cyskalyr::uniform(rng, 1.0f, 2.0f);
        const f32 exponent = cyskalyr::uniform(rng, -26.0f, 15.9f);
        const f32 f = cyskalyr::ldexp(mantissa, static_cast<int>(cyskalyr::floor(exponent))) *
                      ((i & 1u) != 0u ? -1.0f : 1.0f);
        if (std::fabs(f) >= 65504.0f) {
            continue;
        }
        const u16 h = cyskalyr::floatToHalfBits(f);
        const f64 r = cyskalyr::halfBitsToFloat(h);
        const f64 err = std::fabs(static_cast<f64>(f) - r);
        // Neighbours (same sign, magnitude +/- one step) must not be strictly closer.
        const u16 mag = static_cast<u16>(h & 0x7FFFu);
        const u16 sign = static_cast<u16>(h & 0x8000u);
        if (mag < 0x7BFFu) {
            const f64 up = cyskalyr::halfBitsToFloat(static_cast<u16>(sign | (mag + 1u)));
            if (std::fabs(static_cast<f64>(f) - up) < err) {
                ++nearestErrors;
            }
        }
        if (mag > 0u) {
            const f64 down = cyskalyr::halfBitsToFloat(static_cast<u16>(sign | (mag - 1u)));
            if (std::fabs(static_cast<f64>(f) - down) < err) {
                ++nearestErrors;
            }
        }
    }
    CYVEYL_CHECK(nearestErrors == 0u);
}

// ---------------------------------------------------------------------------------------------
void testShapes() {
    Conv2dDesc d{};
    d.kernelSize = 3u;
    d.stride = 2u;
    d.cin = 8u;
    d.cout = 24u;
    CYVEYL_CHECK(validateConv2d(d).isOk());
    CYVEYL_CHECK((conv2dOutputShape({13u, 17u, 8u}, d) == TensorShape{7u, 9u, 24u}));
    d.stride = 1u;
    CYVEYL_CHECK((conv2dOutputShape({13u, 17u, 8u}, d) == TensorShape{13u, 17u, 24u}));
    CYVEYL_CHECK(d.kTotal() == 72u);
    CYVEYL_CHECK(d.weightCount() == 24u * 72u);

    Conv2dDesc bad = d;
    bad.kernelSize = 5u;
    CYVEYL_CHECK(validateConv2d(bad).code == StatusCode::UnsupportedFeature);
    bad = d;
    bad.stride = 3u;
    CYVEYL_CHECK(!validateConv2d(bad).isOk());
    bad = d;
    bad.cout = 0u;
    CYVEYL_CHECK(!validateConv2d(bad).isOk());
    // 3 * 3 * 477218589 = 2^32 + 5: in 32 bits kTotal() was 5 and the description was accepted.
    bad = d;
    bad.cin = 477218589u;
    CYVEYL_CHECK(bad.kTotal64() == 4294967301ull);
    CYVEYL_CHECK(bad.weightCount() == 24ull * 4294967301ull);
    CYVEYL_CHECK(validateConv2d(bad).code == StatusCode::InvalidArgument);
    // kTotal fits in 32 bits, the weight count does not.
    bad = d;
    bad.cin = 65536u;
    bad.cout = 65536u;
    CYVEYL_CHECK(!validateConv2d(bad).isOk());
    bad.kernelSize = 1u;
    bad.cout = 65535u; // 65536 * 65535 weights: the largest accepted sizes still pass
    CYVEYL_CHECK(validateConv2d(bad).isOk());

    const TensorShape a{4u, 6u, 8u};
    CYVEYL_CHECK((eltwiseOutputShape(EltwiseOp::Add, a, a).value() == a));
    CYVEYL_CHECK(!eltwiseOutputShape(EltwiseOp::Mul, a, TensorShape{4u, 6u, 4u}));
    CYVEYL_CHECK((eltwiseOutputShape(EltwiseOp::Concat, a, TensorShape{4u, 6u, 3u}).value() ==
                  TensorShape{4u, 6u, 11u}));
    CYVEYL_CHECK(!eltwiseOutputShape(EltwiseOp::Concat, a, TensorShape{4u, 5u, 3u}));
    CYVEYL_CHECK((eltwiseOutputShape(EltwiseOp::PixelShuffle, a).value() ==
                  TensorShape{8u, 12u, 2u}));
    CYVEYL_CHECK(!eltwiseOutputShape(EltwiseOp::PixelShuffle, TensorShape{4u, 6u, 6u}));
    CYVEYL_CHECK((eltwiseOutputShape(EltwiseOp::PixelUnshuffle, a).value() ==
                  TensorShape{2u, 3u, 32u}));
    CYVEYL_CHECK(!eltwiseOutputShape(EltwiseOp::PixelUnshuffle, TensorShape{5u, 6u, 2u}));
    CYVEYL_CHECK((eltwiseOutputShape(EltwiseOp::UpsampleBilinear2x, a).value() ==
                  TensorShape{8u, 12u, 8u}));
    CYVEYL_CHECK((eltwiseOutputShape(EltwiseOp::AvgPool2x2, TensorShape{5u, 7u, 3u}).value() ==
                  TensorShape{2u, 3u, 3u}));
    CYVEYL_CHECK(!eltwiseOutputShape(EltwiseOp::MaxPool2x2, TensorShape{1u, 7u, 3u}));
    // Valid inputs whose output dimension or element count leaves 32 bits: 2 * (2^31 + 1) wrapped
    // to 2 and 2^31 + 2^31 to 0.
    CYVEYL_CHECK(!eltwiseOutputShape(EltwiseOp::UpsampleBilinear2x, TensorShape{0x80000001u, 1u, 1u}));
    CYVEYL_CHECK(!eltwiseOutputShape(EltwiseOp::Concat, TensorShape{1u, 1u, 0x80000000u},
                                     TensorShape{1u, 1u, 0x80000000u}));
    // 65536 x 32768 x 1 is valid, twice as many rows and columns is not.
    CYVEYL_CHECK(!eltwiseOutputShape(EltwiseOp::UpsampleBilinear2x, TensorShape{65536u, 32768u, 1u}));
    CYVEYL_CHECK((eltwiseOutputShape(EltwiseOp::UpsampleBilinear2x, TensorShape{32768u, 16384u, 1u})
                      .value() == TensorShape{65536u, 32768u, 1u}));
    CYVEYL_CHECK(!validateShape(TensorShape{0u, 4u, 4u}));
    CYVEYL_CHECK(!validateShape(TensorShape{65536u, 65536u, 2u}));
    CYVEYL_CHECK((TensorShape{2u, 3u, 4u}.index(1u, 2u, 3u) == 23u));
    CYVEYL_CHECK(tensorElementBytes(TensorType::F16) == 2u);
    CYVEYL_CHECK(tensorTypeFor(KernelVariant::CoopMatF16) == TensorType::F16);
    CYVEYL_CHECK(tensorTypeFor(KernelVariant::ScalarF32) == TensorType::F32);
}

// ---------------------------------------------------------------------------------------------
void testReference() {
    const ReferenceExecutor ref32(ReferencePrecision::F32);

    // 3x3 all-ones kernel on a 3x3 all-ones single-channel image: corner 4, edge 6, center 9.
    HostTensor img({3u, 3u, 1u}, 1.0f);
    Conv2dDesc box{};
    box.kernelSize = 3u;
    box.cin = 1u;
    box.cout = 1u;
    box.hasBias = true;
    std::vector<f32> ones(9u, 1.0f);
    std::vector<f32> bias = {0.5f};
    auto boxOut = ref32.conv2d(img, box, ones, bias);
    CYVEYL_CHECK(boxOut.hasValue());
    if (boxOut) {
        CYVEYL_CHECK(near(boxOut.value().at(0u, 0u, 0u), 4.5f));
        CYVEYL_CHECK(near(boxOut.value().at(0u, 1u, 0u), 6.5f));
        CYVEYL_CHECK(near(boxOut.value().at(1u, 1u, 0u), 9.5f));
    }

    // 1x1 conv = per-pixel matrix: out = W * in (cout 2, cin 3), OHWI = [2][1][1][3]
    HostTensor px({1u, 2u, 3u});
    px.data = {1.0f, 2.0f, 3.0f, -1.0f, 0.0f, 4.0f};
    Conv2dDesc dense{};
    dense.kernelSize = 1u;
    dense.cin = 3u;
    dense.cout = 2u;
    dense.hasBias = false;
    dense.activation = Activation::ReLU;
    const std::vector<f32> w = {1.0f, 0.0f, -1.0f, 0.5f, 0.5f, 0.5f};
    auto denseOut = ref32.conv2d(px, dense, w, {});
    CYVEYL_CHECK(denseOut.hasValue());
    if (denseOut) {
        CYVEYL_CHECK(near(denseOut.value().at(0u, 0u, 0u), 0.0f));  // relu(1 - 3)
        CYVEYL_CHECK(near(denseOut.value().at(0u, 0u, 1u), 3.0f));  // 0.5 * 6
        CYVEYL_CHECK(near(denseOut.value().at(0u, 1u, 0u), 0.0f));  // relu(-1 - 4)
        CYVEYL_CHECK(near(denseOut.value().at(0u, 1u, 1u), 1.5f));
    }
    CYVEYL_CHECK(!ref32.conv2d(px, dense, std::vector<f32>(5u, 0.0f), {}));  // wrong count

    // Stride 2 on a 4x4 image samples (0,0),(0,2),(2,0),(2,2) with a 1x1 identity kernel
    HostTensor ramp({4u, 4u, 1u});
    for (u32 i = 0u; i < 16u; ++i) {
        ramp.data[i] = static_cast<f32>(i);
    }
    Conv2dDesc pick{};
    pick.kernelSize = 1u;
    pick.stride = 2u;
    pick.cin = 1u;
    pick.cout = 1u;
    pick.hasBias = false;
    const std::vector<f32> one = {1.0f};
    auto picked = ref32.conv2d(ramp, pick, one, {});
    CYVEYL_CHECK(picked.hasValue());
    if (picked) {
        CYVEYL_CHECK((picked.value().shape == TensorShape{2u, 2u, 1u}));
        CYVEYL_CHECK(near(picked.value().at(1u, 1u, 0u), 10.0f));
    }

    // Activations
    CYVEYL_CHECK(near(ReferenceExecutor::activate(-2.0f, Activation::LeakyReLU, 0.1f), -0.2f));
    CYVEYL_CHECK(near(ReferenceExecutor::activate(0.0f, Activation::Sigmoid, 0.0f), 0.5f));
    CYVEYL_CHECK(near(ReferenceExecutor::activate(100.0f, Activation::Tanh, 0.0f), 1.0f));

    // PixelUnshuffle followed by PixelShuffle is the identity
    HostTensor src({4u, 6u, 3u});
    for (usize i = 0u; i < src.data.size(); ++i) {
        src.data[i] = static_cast<f32>(i) * 0.25f;
    }
    auto un = ref32.eltwise(EltwiseOp::PixelUnshuffle, src);
    CYVEYL_CHECK(un.hasValue());
    if (un) {
        auto back = ref32.eltwise(EltwiseOp::PixelShuffle, un.value());
        CYVEYL_CHECK(back.hasValue() && back.value().data == src.data);
    }

    // Bilinear upsample of a constant image is constant; edge pixel uses clamp
    HostTensor flat({3u, 3u, 2u}, 0.75f);
    auto upFlat = ref32.eltwise(EltwiseOp::UpsampleBilinear2x, flat);
    CYVEYL_CHECK(upFlat.hasValue());
    if (upFlat) {
        bool constant = true;
        for (f32 v : upFlat.value().data) {
            constant = constant && near(v, 0.75f);
        }
        CYVEYL_CHECK(constant);
    }
    HostTensor line({1u, 2u, 1u});
    line.data = {0.0f, 1.0f};
    auto upLine = ref32.eltwise(EltwiseOp::UpsampleBilinear2x, line);
    CYVEYL_CHECK(upLine.hasValue());
    if (upLine) { // x' = 0..3 -> src -0.25(clamped 0), 0.25, 0.75, 1.25(clamped 1)
        CYVEYL_CHECK(near(upLine.value().at(0u, 0u, 0u), 0.0f));
        CYVEYL_CHECK(near(upLine.value().at(0u, 1u, 0u), 0.25f));
        CYVEYL_CHECK(near(upLine.value().at(0u, 2u, 0u), 0.75f));
        CYVEYL_CHECK(near(upLine.value().at(0u, 3u, 0u), 1.0f));
    }

    // Pools, concat, clamp
    HostTensor quad({2u, 2u, 1u});
    quad.data = {1.0f, 2.0f, 3.0f, 6.0f};
    CYVEYL_CHECK(near(ref32.eltwise(EltwiseOp::AvgPool2x2, quad).value().data[0], 3.0f));
    CYVEYL_CHECK(near(ref32.eltwise(EltwiseOp::MaxPool2x2, quad).value().data[0], 6.0f));
    HostTensor b2({2u, 2u, 2u}, -1.0f);
    auto cat = ref32.eltwise(EltwiseOp::Concat, quad, &b2);
    CYVEYL_CHECK(cat.hasValue() && cat.value().shape.c == 3u &&
                 near(cat.value().at(1u, 1u, 0u), 6.0f) && near(cat.value().at(1u, 1u, 2u), -1.0f));
    EltwiseParams cp{};
    cp.clampMin = 1.5f;
    cp.clampMax = 2.5f;
    auto cl = ref32.eltwise(EltwiseOp::Clamp, quad, nullptr, cp);
    CYVEYL_CHECK(cl.hasValue() && near(cl.value().data[0], 1.5f) && near(cl.value().data[3], 2.5f));
    CYVEYL_CHECK(!ref32.eltwise(EltwiseOp::Add, quad, nullptr)); // missing operand

    // f16 storage emulation rounds inputs and outputs to binary16
    const ReferenceExecutor ref16(ReferencePrecision::F16);
    HostTensor tenth({1u, 1u, 1u}, 0.1f);
    auto sum = ref16.eltwise(EltwiseOp::Add, tenth, &tenth);
    CYVEYL_CHECK(sum.hasValue() &&
                 sum.value().data[0] == toHalfPrecision(toHalfPrecision(0.1f) + toHalfPrecision(0.1f)));
    CYVEYL_CHECK(sum.hasValue() && sum.value().data[0] != 0.2f);
}

// ---------------------------------------------------------------------------------------------
rhi::DeviceCapabilities fullCaps() {
    rhi::DeviceCapabilities c{};
    c.hasBufferDeviceAddress = true;
    c.hasShaderFloat16 = true;
    c.hasStorage16Bit = true;
    c.hasVulkanMemoryModel = true;
    c.hasSubgroupSizeControl = true;
    c.subgroupSize = 32u;
    c.minSubgroupSize = 32u;
    c.maxSubgroupSize = 64u;
    c.hasCooperativeMatrixKhr = true;
    rhi::CooperativeMatrixShape s{};
    s.m = 16u;
    s.n = 16u;
    s.k = 16u;
    s.aType = rhi::NumericType::F16;
    s.bType = rhi::NumericType::F16;
    s.cType = rhi::NumericType::F32;
    s.resultType = rhi::NumericType::F32;
    c.cooperativeMatrixShapes.push_back(s);
    return c;
}

void testVariantSelection() {
    const rhi::DeviceCapabilities full = fullCaps();
    CYVEYL_CHECK(selectVariant(full) == KernelVariant::CoopMatF16);
    CYVEYL_CHECK(queryVariantSupport(full, KernelVariant::CoopMatF16).supported);
    CYVEYL_CHECK(queryVariantSupport(full, KernelVariant::CoopMatF16).reason.empty());

    auto noCoop = full;
    noCoop.hasCooperativeMatrixKhr = false;
    CYVEYL_CHECK(selectVariant(noCoop) == KernelVariant::ScalarF16);
    CYVEYL_CHECK(!queryVariantSupport(noCoop, KernelVariant::CoopMatF16).reason.empty());

    auto wrongShape = full;
    wrongShape.cooperativeMatrixShapes[0].cType = rhi::NumericType::F16;
    wrongShape.cooperativeMatrixShapes[0].resultType = rhi::NumericType::F16;
    CYVEYL_CHECK(selectVariant(wrongShape) == KernelVariant::ScalarF16);

    auto bigTile = full;
    bigTile.cooperativeMatrixShapes[0].m = 32u;
    CYVEYL_CHECK(selectVariant(bigTile) == KernelVariant::ScalarF16);

    auto wave64 = full;
    wave64.minSubgroupSize = 64u;
    wave64.maxSubgroupSize = 64u;
    CYVEYL_CHECK(selectVariant(wave64) == KernelVariant::ScalarF16);

    auto noSizeControl = full;
    noSizeControl.hasSubgroupSizeControl = false;
    CYVEYL_CHECK(selectVariant(noSizeControl) == KernelVariant::ScalarF16);

    auto noMemoryModel = full;
    noMemoryModel.hasVulkanMemoryModel = false;
    CYVEYL_CHECK(selectVariant(noMemoryModel) == KernelVariant::ScalarF16);

    auto noFp16 = full;
    noFp16.hasShaderFloat16 = false;
    CYVEYL_CHECK(selectVariant(noFp16) == KernelVariant::ScalarF32);
    CYVEYL_CHECK(!queryVariantSupport(noFp16, KernelVariant::ScalarF16).supported);
    CYVEYL_CHECK(!queryVariantSupport(noFp16, KernelVariant::CoopMatF16).supported);

    auto noStorage16 = full;
    noStorage16.hasStorage16Bit = false;
    CYVEYL_CHECK(selectVariant(noStorage16) == KernelVariant::ScalarF32);

    rhi::DeviceCapabilities minimal{};
    minimal.hasBufferDeviceAddress = true;
    CYVEYL_CHECK(selectVariant(minimal) == KernelVariant::ScalarF32);
    CYVEYL_CHECK(queryVariantSupport(minimal, KernelVariant::ScalarF32).supported);
}

} // namespace

int main() {
    testHalf();
    testShapes();
    testReference();
    testVariantSelection();
    if (gFailures != 0) {
        std::fprintf(stderr, "[FAIL] NeuralContracts: %d failure(s)\n", gFailures);
        return 1;
    }
    std::printf("[PASS] NeuralContracts\n");
    return 0;
}
