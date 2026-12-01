// Cyveyl Neural — GPU op parity (Jalon N0, label gpu):
//  * every op x every loaded kernel variant vs the CPU ReferenceExecutor, reproducible random
//    inputs (cysokl::Pcg32), documented tolerances:
//      ScalarF32               |gpu - ref| <= 1e-4 + 1e-4 * |ref|
//                              (f32 accumulation order, GPU exp/tanh precision)
//      ScalarF16, CoopMatF16   |gpu - ref| <= 1 ulp_f16(ref) + 1e-6
//                              (reference emulates f16 storage; both sides round once, a value
//                              sitting on a rounding boundary may land on either neighbour)
//      CoopMatF16 vs ScalarF16 |a - b|     <= 2 ulp_f16 (each is within 1 ulp of the reference)
//  * a variant the capabilities declare supported must load (no silent fallback);
//  * 0 Vulkan validation errors;
//  * timing (GPU timestamps) of a Conv2d 3x3, 32 -> 32 channels, 1920x1080, per variant.
//
// Environment: CYVEYL_TEST_DEVICE_INDEX=<n> selects a physical device (e.g. an iGPU);
// CYVEYL_NEURAL_SKIP_PERF=1 skips the 1080p timing; CYVEYL_NEURAL_FORCE_VARIANT=CoopMatF16 |
// ScalarF16 | ScalarF32 loads and tests only that variant.

#include "cyveyl/Cyveyl.h"
#include "cyveyl/neural/NeuralRuntime.h"
#include "cyveyl/neural/ReferenceExecutor.h"
#include "TestSupport.h"

#include <cyskalyr/extra/Half.h>
#include <cyskalyr/random/Distributions.h>
#include <cysokl/types/Random.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

using namespace cyveyl;
using namespace cyveyl::neural;

namespace {

int gFailures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] NeuralOpParityRegression.cpp:%d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CYVEYL_CHECK(expr) check((expr), #expr, __LINE__)

std::string envString(const char* name) {
#ifdef _MSC_VER
    char* buf = nullptr;
    size_t len = 0u;
    std::string value;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        value = buf;
    }
    std::free(buf);
    return value;
#else
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string();
#endif
}

constexpr KernelVariant kVariants[] = {KernelVariant::CoopMatF16, KernelVariant::ScalarF16,
                                       KernelVariant::ScalarF32};

std::vector<f32> randomValues(usize count, u32 seed, f32 lo, f32 hi) {
    cysokl::Pcg32 rng(seed);
    std::vector<f32> v(count);
    for (auto& x : v) {
        x = cyskalyr::uniform(rng, lo, hi);
    }
    return v;
}

struct CompareStats {
    f64 maxAbs = 0.0;
    f64 maxUlp = 0.0; // f16 variants only
    u64 violations = 0u;
};

CompareStats compare(const std::vector<f32>& gpu, const std::vector<f32>& ref, TensorType type,
                     f64 ulpBudget = 1.0) {
    CompareStats s{};
    if (gpu.size() != ref.size()) {
        s.violations = 1u;
        return s;
    }
    for (usize i = 0u; i < gpu.size(); ++i) {
        const f64 g = gpu[i];
        const f64 r = ref[i];
        const f64 d = std::fabs(g - r);
        if (!std::isfinite(g)) {
            ++s.violations;
            continue;
        }
        s.maxAbs = std::max(s.maxAbs, d);
        if (type == TensorType::F32) {
            if (d > 1e-4 + 1e-4 * std::fabs(r)) {
                ++s.violations;
            }
        } else {
            const f64 ulp = cyskalyr::halfUlp(ref[i]);
            s.maxUlp = std::max(s.maxUlp, d / ulp);
            if (d > ulpBudget * ulp + 1e-6) {
                ++s.violations;
            }
        }
    }
    return s;
}

class Harness {
public:
    Harness(rhi::Device& device, NeuralRuntime& runtime) : device_(device), runtime_(runtime) {}

    // Runs one recorded op synchronously.
    template <typename RecordFn>
    Status run(RecordFn&& record) {
        auto cmdRes = device_.beginCommandList(rhi::QueueType::Graphics);
        if (!cmdRes) {
            return cmdRes.status();
        }
        auto cmd = cmdRes.takeValue();
        NeuralRuntime::recordComputeBarrier(*cmd); // uploads (separate submissions) -> compute
        if (Status st = record(*cmd); !st) {
            return st;
        }
        NeuralRuntime::recordComputeBarrier(*cmd);
        return device_.submitAndWait(std::move(cmd));
    }

    Result<GpuTensor> tensor(const TensorShape& shape, TensorType type,
                             const std::vector<f32>* values) {
        auto t = runtime_.createTensor(shape, type, "NeuralTest.Tensor");
        if (!t) {
            return t;
        }
        if (values != nullptr) {
            if (Status st = runtime_.upload(t.value(), *values); !st) {
                runtime_.destroyTensor(t.value());
                return st;
            }
        }
        return t;
    }

private:
    rhi::Device& device_;
    NeuralRuntime& runtime_;
};

struct ConvCase {
    TensorShape in;
    u32 cout;
    u32 kernel;
    u32 stride;
    Activation act;
    bool bias;
};

const std::vector<ConvCase>& convCases() {
    static const std::vector<ConvCase> cases = {
        {{13u, 17u, 8u}, 16u, 3u, 1u, Activation::ReLU, true},
        {{13u, 17u, 20u}, 24u, 3u, 2u, Activation::LeakyReLU, true},
        {{9u, 11u, 5u}, 7u, 1u, 1u, Activation::Sigmoid, false},
        {{16u, 16u, 32u}, 32u, 3u, 1u, Activation::Tanh, true},
        {{7u, 33u, 3u}, 40u, 1u, 2u, Activation::None, true},
        {{1u, 1u, 48u}, 10u, 1u, 1u, Activation::None, true}, // Dense
        {{20u, 23u, 16u}, 16u, 3u, 2u, Activation::None, false},
        {{9u, 70u, 12u}, 80u, 3u, 1u, Activation::ReLU, true}, // > 64 channels, > 32 px wide
    };
    return cases;
}

// Returns the GPU output for (variant, case) so CoopMat can also be compared to ScalarF16.
std::optional<std::vector<f32>> runConvCase(Harness& h, NeuralRuntime& runtime, KernelVariant v,
                                            const ConvCase& cc, u32 caseIndex) {
    Conv2dDesc d{};
    d.kernelSize = cc.kernel;
    d.stride = cc.stride;
    d.cin = cc.in.c;
    d.cout = cc.cout;
    d.hasBias = cc.bias;
    d.activation = cc.act;
    d.leakySlope = 0.1f;

    const f32 wScale = 1.5f / cyskalyr::sqrt(static_cast<f32>(d.kTotal()));
    const auto input = randomValues(static_cast<usize>(cc.in.elementCount()), 100u + caseIndex,
                                    -1.0f, 1.0f);
    const auto weights =
        randomValues(static_cast<usize>(d.weightCount()), 200u + caseIndex, -wScale, wScale);
    const auto bias = cc.bias ? randomValues(cc.cout, 300u + caseIndex, -0.5f, 0.5f)
                              : std::vector<f32>{};

    const ReferenceExecutor ref(referencePrecisionFor(v));
    HostTensor hin(cc.in);
    hin.data = input;
    auto expected = ref.conv2d(hin, d, weights, bias);
    CYVEYL_CHECK(expected.hasValue());
    if (!expected) {
        return std::nullopt;
    }

    const TensorType type = tensorTypeFor(v);
    auto tin = h.tensor(cc.in, type, &input);
    auto tout = h.tensor(conv2dOutputShape(cc.in, d), type, nullptr);
    auto w = runtime.createConvWeights(d, weights, bias, v);
    CYVEYL_CHECK(tin.hasValue() && tout.hasValue() && w.hasValue());
    if (!tin || !tout || !w) {
        return std::nullopt;
    }
    const Status st = h.run([&](rhi::CommandList& cmd) {
        return runtime.recordConv2d(cmd, w.value(), tin.value(), tout.value());
    });
    CYVEYL_CHECK(st.isOk());
    std::optional<std::vector<f32>> result;
    if (st) {
        auto out = runtime.download(tout.value());
        CYVEYL_CHECK(out.hasValue());
        if (out) {
            const CompareStats s = compare(out.value(), expected.value().data, type);
            std::printf("[INFO] %-10s Conv2d k%u s%u %s->%u %-9s bias=%d : maxAbs=%.3g maxUlp=%.2f "
                        "violations=%llu\n",
                        kernelVariantName(v), cc.kernel, cc.stride, toString(cc.in).c_str(),
                        cc.cout, activationName(cc.act), cc.bias ? 1 : 0, s.maxAbs, s.maxUlp,
                        static_cast<unsigned long long>(s.violations));
            CYVEYL_CHECK(s.violations == 0u);
            result = out.takeValue();
        }
    }
    runtime.destroyTensor(tin.value());
    runtime.destroyTensor(tout.value());
    runtime.destroyConvWeights(w.value());
    return result;
}

void runEltwiseCase(Harness& h, NeuralRuntime& runtime, KernelVariant v, EltwiseOp op) {
    TensorShape aShape{11u, 13u, 6u};
    TensorShape bShape = aShape;
    if (op == EltwiseOp::PixelShuffle) {
        aShape = {11u, 13u, 8u};
    } else if (op == EltwiseOp::PixelUnshuffle) {
        aShape = {10u, 14u, 6u};
    } else if (op == EltwiseOp::Concat) {
        bShape = {11u, 13u, 5u};
    } else if (op == EltwiseOp::AvgPool2x2 || op == EltwiseOp::MaxPool2x2) {
        aShape = {11u, 13u, 6u}; // odd sizes: floor
    }
    const bool binary = eltwiseOpIsBinary(op);
    const u32 seed = 500u + static_cast<u32>(op) * 7u;
    const auto aVals = randomValues(static_cast<usize>(aShape.elementCount()), seed, -2.0f, 2.0f);
    const auto bVals = binary ? randomValues(static_cast<usize>(bShape.elementCount()), seed + 1u,
                                             -2.0f, 2.0f)
                              : std::vector<f32>{};
    EltwiseParams params{};
    params.clampMin = -0.3f;
    params.clampMax = 0.4f;

    const ReferenceExecutor ref(referencePrecisionFor(v));
    HostTensor ha(aShape);
    ha.data = aVals;
    HostTensor hb(bShape);
    hb.data = bVals;
    auto expected = ref.eltwise(op, ha, binary ? &hb : nullptr, params);
    CYVEYL_CHECK(expected.hasValue());
    if (!expected) {
        return;
    }

    const TensorType type = tensorTypeFor(v);
    auto ta = h.tensor(aShape, type, &aVals);
    auto tb = binary ? h.tensor(bShape, type, &bVals) : Result<GpuTensor>(GpuTensor{});
    auto tout = h.tensor(expected.value().shape, type, nullptr);
    CYVEYL_CHECK(ta.hasValue() && tb.hasValue() && tout.hasValue());
    if (!ta || !tb || !tout) {
        return;
    }
    const Status st = h.run([&](rhi::CommandList& cmd) {
        return runtime.recordEltwise(cmd, op, v, ta.value(), binary ? &tb.value() : nullptr,
                                     tout.value(), params);
    });
    CYVEYL_CHECK(st.isOk());
    if (st) {
        auto out = runtime.download(tout.value());
        CYVEYL_CHECK(out.hasValue());
        if (out) {
            const CompareStats s = compare(out.value(), expected.value().data, type);
            std::printf("[INFO] %-10s %-18s %s -> %s : maxAbs=%.3g maxUlp=%.2f violations=%llu\n",
                        kernelVariantName(v), eltwiseOpName(op), toString(aShape).c_str(),
                        toString(expected.value().shape).c_str(), s.maxAbs, s.maxUlp,
                        static_cast<unsigned long long>(s.violations));
            CYVEYL_CHECK(s.violations == 0u);
        }
    }
    runtime.destroyTensor(ta.value());
    if (binary) {
        runtime.destroyTensor(tb.value());
    }
    runtime.destroyTensor(tout.value());
}

void testRejections(Harness& h, NeuralRuntime& runtime) {
    const KernelVariant v = runtime.defaultVariant();
    const TensorType type = tensorTypeFor(v);
    const TensorType other = type == TensorType::F16 ? TensorType::F32 : TensorType::F16;
    Conv2dDesc d{};
    d.kernelSize = 3u;
    d.cin = 4u;
    d.cout = 4u;
    const std::vector<f32> w(static_cast<usize>(d.weightCount()), 0.1f);
    const std::vector<f32> b(4u, 0.0f);
    auto weights = runtime.createConvWeights(d, w, b, v);
    auto in = h.tensor({8u, 8u, 4u}, type, nullptr);
    auto wrongType = h.tensor({8u, 8u, 4u}, other, nullptr);
    auto wrongShape = h.tensor({4u, 4u, 4u}, type, nullptr);
    CYVEYL_CHECK(weights.hasValue() && in.hasValue() && wrongType.hasValue() &&
                 wrongShape.hasValue());
    if (weights && in && wrongType && wrongShape) {
        auto cmdRes = h.run([&](rhi::CommandList& cmd) {
            CYVEYL_CHECK(!runtime.recordConv2d(cmd, weights.value(), in.value(), wrongShape.value()));
            CYVEYL_CHECK(!runtime.recordConv2d(cmd, weights.value(), wrongType.value(), in.value()));
            CYVEYL_CHECK(!runtime.recordEltwise(cmd, EltwiseOp::Add, v, in.value(), nullptr,
                                                in.value()));
            CYVEYL_CHECK(!runtime.recordEltwise(cmd, EltwiseOp::Add, v, in.value(),
                                                &wrongShape.value(), in.value()));
            return Status::ok();
        });
        CYVEYL_CHECK(cmdRes.isOk());
        CYVEYL_CHECK(!runtime.createConvWeights(d, std::vector<f32>(3u, 0.0f), b, v));
        CYVEYL_CHECK(!runtime.upload(in.value(), std::vector<f32>(5u, 0.0f)));
    }
    if (weights) {
        runtime.destroyConvWeights(weights.value());
    }
    for (auto* t : {&in, &wrongType, &wrongShape}) {
        if (*t) {
            runtime.destroyTensor(t->value());
        }
    }
}

// Conv2d 3x3, 32 -> 32, 1920x1080 (stride 1, bias, no activation): median GPU time.
// Every timed dispatch is its own submission (a slow scalar dispatch must never accumulate into
// a single long command buffer and trip the OS GPU watchdog); the iteration count adapts to
// the first measurement.
void measureConv1080p(rhi::Device& device, NeuralRuntime& runtime, KernelVariant v) {
    constexpr u32 kW = 1920u;
    constexpr u32 kH = 1080u;
    constexpr u32 kC = 32u;
    Conv2dDesc d{};
    d.kernelSize = 3u;
    d.cin = kC;
    d.cout = kC;
    d.activation = Activation::None;
    const auto weights = randomValues(static_cast<usize>(d.weightCount()), 900u, -0.06f, 0.06f);
    const auto bias = randomValues(kC, 901u, -0.1f, 0.1f);
    const TensorType type = tensorTypeFor(v);

    auto tin = runtime.createTensor({kH, kW, kC}, type, "NeuralPerf.Input");
    auto tout = runtime.createTensor({kH, kW, kC}, type, "NeuralPerf.Output");
    auto w = runtime.createConvWeights(d, weights, bias, v);
    auto pool = device.createTimestampQueryPool(2u);
    CYVEYL_CHECK(tin.hasValue() && tout.hasValue() && w.hasValue() && pool.hasValue());
    if (!tin || !tout || !w || !pool) {
        return;
    }

    // Input = 1.0 everywhere (f16 pairs 0x3C00 / f32 0x3F800000)
    {
        auto cmdRes = device.beginCommandList(rhi::QueueType::Graphics);
        CYVEYL_CHECK(cmdRes.hasValue());
        if (!cmdRes) {
            return;
        }
        auto cmd = cmdRes.takeValue();
        cmd->fillBuffer(tin.value().buffer, 0ull, tin.value().sizeBytes,
                        type == TensorType::F16 ? 0x3C003C00u : 0x3F800000u);
        CYVEYL_CHECK(device.submitAndWait(std::move(cmd)).isOk());
    }

    auto timeOnce = [&]() -> f64 {
        auto cmdRes = device.beginCommandList(rhi::QueueType::Graphics);
        if (!cmdRes) {
            return -1.0;
        }
        auto cmd = cmdRes.takeValue();
        NeuralRuntime::recordComputeBarrier(*cmd);
        cmd->resetQueryPool(pool.value(), 0u, 2u);
        cmd->writeTimestamp(pool.value(), rhi::PipelineStage::TopOfPipe, 0u);
        const bool ok = runtime.recordConv2d(*cmd, w.value(), tin.value(), tout.value()).isOk();
        cmd->writeTimestamp(pool.value(), rhi::PipelineStage::BottomOfPipe, 1u);
        NeuralRuntime::recordComputeBarrier(*cmd);
        if (!ok || !device.submitAndWait(std::move(cmd)).isOk()) {
            return -1.0;
        }
        auto ticks = device.resolveTimestampQueries(pool.value(), 0u, 2u);
        if (!ticks || ticks.value().size() != 2u) {
            return -1.0;
        }
        return static_cast<f64>(ticks.value()[1] - ticks.value()[0]) *
               static_cast<f64>(device.capabilities().timestampPeriodNs) / 1.0e6;
    };

    const f64 first = timeOnce(); // also the warm-up
    CYVEYL_CHECK(first > 0.0);
    if (first > 0.0) {
        const u32 iterations =
            std::clamp(static_cast<u32>(400.0 / std::max(first, 0.01)), 3u, 30u);
        std::vector<f64> samples;
        for (u32 i = 0u; i < iterations; ++i) {
            const f64 ms = timeOnce();
            CYVEYL_CHECK(ms > 0.0);
            if (ms <= 0.0) {
                break;
            }
            samples.push_back(ms);
        }
        if (!samples.empty()) {
            std::sort(samples.begin(), samples.end());
            const f64 ms = samples[samples.size() / 2u];
            const f64 flops = 2.0 * kW * kH * kC * kC * 9.0;
            const f64 bytes = 2.0 * static_cast<f64>(tin.value().sizeBytes);
            std::printf("[PERF] %-10s Conv2d 3x3 32->32 1920x1080 %s : median %.3f ms over %zu "
                        "runs (min %.3f)  %.2f TFLOP/s, %.1f GB/s compulsory traffic\n",
                        kernelVariantName(v), tensorTypeName(type), ms, samples.size(),
                        samples.front(), flops / (ms * 1.0e-3) / 1.0e12,
                        bytes / (ms * 1.0e-3) / 1.0e9);
        }
    }

    // Sanity on the timed output: with an all-ones input, an interior value of output
    // channel c is bias[c] + sum of the OHWI row c weights.
    auto out = runtime.download(tout.value());
    CYVEYL_CHECK(out.hasValue());
    if (out) {
        const ReferenceExecutor ref(referencePrecisionFor(v));
        u32 mismatches = 0u;
        for (u32 c = 0u; c < kC; ++c) {
            f64 acc = ref.store(bias[c]);
            for (u32 k = 0u; k < d.kTotal(); ++k) {
                acc += ref.store(weights[static_cast<usize>(c) * d.kTotal() + k]);
            }
            const f32 expected = ref.store(acc);
            const f32 got = out.value()[static_cast<usize>(
                TensorShape{kH, kW, kC}.index(500u, 900u, c))];
            const f32 tol = type == TensorType::F16 ? cyskalyr::halfUlp(expected) + 1e-6f : 1e-4f;
            if (std::fabs(got - expected) > tol) {
                ++mismatches;
            }
        }
        CYVEYL_CHECK(mismatches == 0u);
    }
    device.destroyQueryPool(pool.value());
    runtime.destroyTensor(tin.value());
    runtime.destroyTensor(tout.value());
    runtime.destroyConvWeights(w.value());
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    rhi::DeviceDesc devDesc{};
    devDesc.applicationName = "CyveylNeuralOpParityRegression";
    devDesc.enableValidation = true;
    devDesc.headless = true;
    if (const std::string idx = envString("CYVEYL_TEST_DEVICE_INDEX"); !idx.empty()) {
        devDesc.preferredDeviceIndex = std::atoi(idx.c_str());
    }
    cyveyl::test::applyValidationPolicy(devDesc);
    auto devRes = rhi::createVulkanDevice(devDesc);
    if (cyveyl::test::isMissingMandatoryValidation(devRes)) {
        return cyveyl::test::kSkipExitCode;
    }
    CYVEYL_CHECK(devRes.hasValue());
    if (!devRes) {
        return 1;
    }
    auto device = devRes.takeValue();
    const auto& caps = device->capabilities();
    std::printf("[INFO] GPU: %s | fp16=%d storage16=%d memoryModel=%d subgroup=%u [%u, %u] "
                "sizeControl=%d coopMatKHR=%d shapes=%zu\n",
                caps.deviceName.c_str(), caps.hasShaderFloat16 ? 1 : 0,
                caps.hasStorage16Bit ? 1 : 0, caps.hasVulkanMemoryModel ? 1 : 0,
                caps.subgroupSize, caps.minSubgroupSize, caps.maxSubgroupSize,
                caps.hasSubgroupSizeControl ? 1 : 0, caps.hasCooperativeMatrixKhr ? 1 : 0,
                caps.cooperativeMatrixShapes.size());

    NeuralRuntime runtime;
    NeuralRuntimeDesc rtDesc{};
    rtDesc.spirvDir = std::filesystem::path(CYVEYL_SHADER_BINARY_DIR);
    const std::string forced = envString("CYVEYL_NEURAL_FORCE_VARIANT");
    for (KernelVariant v : kVariants) {
        if (forced == kernelVariantName(v)) {
            rtDesc.forcedVariant = v;
        }
    }
    if (!forced.empty() && !rtDesc.forcedVariant) {
        std::fprintf(stderr, "[FAIL] Unknown CYVEYL_NEURAL_FORCE_VARIANT '%s'\n", forced.c_str());
        return 1;
    }
    const Status initSt = runtime.initialize(*device, rtDesc);
    CYVEYL_CHECK(initSt.isOk());
    if (!initSt) {
        std::fprintf(stderr, "[FAIL] NeuralRuntime::initialize: %s\n", initSt.message.c_str());
        return 1;
    }
    for (KernelVariant v : kVariants) {
        const VariantSupport support = queryVariantSupport(caps, v);
        std::printf("[INFO] Variant %-10s capability=%d loaded=%d %s\n", kernelVariantName(v),
                    support.supported ? 1 : 0, runtime.hasVariant(v) ? 1 : 0,
                    runtime.hasVariant(v) ? "" : runtime.variantUnavailableReason(v).c_str());
        // A variant the device supports must actually load (no silent fallback).
        if (!rtDesc.forcedVariant || *rtDesc.forcedVariant == v) {
            CYVEYL_CHECK(support.supported == runtime.hasVariant(v));
        }
    }
    CYVEYL_CHECK(runtime.defaultVariant() ==
                 (rtDesc.forcedVariant ? *rtDesc.forcedVariant : selectVariant(caps)));
    std::printf("[INFO] Default variant: %s\n", kernelVariantName(runtime.defaultVariant()));

    Harness harness(*device, runtime);

    // Conv2d parity (and CoopMat vs ScalarF16)
    for (u32 ci = 0u; ci < convCases().size(); ++ci) {
        std::optional<std::vector<f32>> scalarF16;
        std::optional<std::vector<f32>> coopF16;
        for (KernelVariant v : kVariants) {
            if (!runtime.hasVariant(v)) {
                continue;
            }
            auto out = runConvCase(harness, runtime, v, convCases()[ci], ci);
            if (v == KernelVariant::ScalarF16) {
                scalarF16 = std::move(out);
            } else if (v == KernelVariant::CoopMatF16) {
                coopF16 = std::move(out);
            }
        }
        if (scalarF16 && coopF16) {
            const CompareStats s = compare(*coopF16, *scalarF16, TensorType::F16, 2.0);
            std::printf("[INFO] CoopMatF16 vs ScalarF16 case %u : maxUlp=%.2f violations=%llu\n",
                        ci, s.maxUlp, static_cast<unsigned long long>(s.violations));
            CYVEYL_CHECK(s.violations == 0u);
        }
    }

    // Element-wise / resampling parity
    for (KernelVariant v : kVariants) {
        if (!runtime.hasVariant(v)) {
            continue;
        }
        for (u32 op = 0u; op < kEltwiseOpCount; ++op) {
            runEltwiseCase(harness, runtime, v, static_cast<EltwiseOp>(op));
        }
    }

    testRejections(harness, runtime);

    if (envString("CYVEYL_NEURAL_SKIP_PERF") != "1") {
        for (KernelVariant v : kVariants) {
            if (runtime.hasVariant(v)) {
                measureConv1080p(*device, runtime, v);
            }
        }
    }

    runtime.shutdown();
    CYVEYL_CHECK(device->waitIdle().isOk());
    device->collectGarbage();
    const u64 valErr = device->validationErrorCount();
    std::printf("[INFO] Vulkan Validation summary: enabled=%d errors=%llu warnings=%llu\n",
                static_cast<int>(device->validationEnabled()),
                static_cast<unsigned long long>(valErr),
                static_cast<unsigned long long>(device->validationWarningCount()));
    CYVEYL_CHECK(valErr == 0ull);

    if (gFailures != 0) {
        std::fprintf(stderr, "[FAIL] NeuralOpParityRegression: %d failure(s)\n", gFailures);
        return 1;
    }
    std::printf("[PASS] NeuralOpParityRegression\n");
    return 0;
}
