#include "debug/Trace.h"
#include "cyveyl/neural/NeuralRuntime.h"

#include <cyskalyr/extra/Half.h>
#include "cyveyl/shader/ShaderSystem.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

namespace cyveyl::neural {

namespace {

// Mirrors NnConvPush in shaders/cyveyl/neural/NnCommon.slang (scalar layout).
struct NnConvPushGpu {
    u64 input = 0ull;
    u64 output = 0ull;
    u64 weights = 0ull;
    u64 bias = 0ull;
    u32 inH = 0u;
    u32 inW = 0u;
    u32 cin = 0u;
    u32 outH = 0u;
    u32 outW = 0u;
    u32 cout = 0u;
    u32 kernelSize = 0u;
    u32 stride = 0u;
    u32 pad = 0u;
    u32 activation = 0u;
    f32 leakySlope = 0.0f;
    u32 kTotal = 0u;
    u32 coutPad = 0u;
    u32 hasBias = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};
static_assert(sizeof(NnConvPushGpu) == 96u);
static_assert(offsetof(NnConvPushGpu, inH) == 32u);
static_assert(offsetof(NnConvPushGpu, leakySlope) == 72u);
static_assert(offsetof(NnConvPushGpu, hasBias) == 84u);
static_assert(sizeof(NnConvPushGpu) <= rhi::kMaxPushConstantBytes);

// Mirrors NnEltwisePush in shaders/cyveyl/neural/NnCommon.slang (scalar layout).
struct NnEltwisePushGpu {
    u64 a = 0ull;
    u64 b = 0ull;
    u64 output = 0ull;
    u32 aH = 0u;
    u32 aW = 0u;
    u32 aC = 0u;
    u32 bC = 0u;
    u32 outH = 0u;
    u32 outW = 0u;
    u32 outC = 0u;
    u32 pad0 = 0u;
    f32 param0 = 0.0f;
    f32 param1 = 0.0f;
};
static_assert(sizeof(NnEltwisePushGpu) == 64u);
static_assert(offsetof(NnEltwisePushGpu, aH) == 24u);
static_assert(offsetof(NnEltwisePushGpu, param0) == 56u);

// Output channels computed per thread by NnConvScalar.slang (kNnOcPerThread).
constexpr u32 kScalarConvChannelsPerThread = 8u;

constexpr u32 alignUp(u32 v, u32 a) noexcept {
    return (v + a - 1u) / a * a;
}

constexpr u32 divUp(u32 v, u32 d) noexcept {
    return (v + d - 1u) / d;
}

// SPIR-V file suffix of each element-wise op (must match CMakeLists.txt).
constexpr std::array<const char*, kEltwiseOpCount> kEltwiseEntry = {
    "csNnAdd",          "csNnMul",           "csNnClamp",
    "csNnConcat",       "csNnPixelShuffle",  "csNnPixelUnshuffle",
    "csNnUpsampleBilinear2x", "csNnAvgPool2x2", "csNnMaxPool2x2",
};
constexpr std::array<const char*, kEltwiseOpCount> kEltwiseFile = {
    "Add",          "Mul",           "Clamp",
    "Concat",       "PixelShuffle",  "PixelUnshuffle",
    "UpsampleBilinear2x", "AvgPool2x2", "MaxPool2x2",
};

constexpr u32 variantIndex(KernelVariant v) noexcept {
    return static_cast<u32>(v);
}

constexpr u32 storageIndex(TensorType t) noexcept {
    return t == TensorType::F16 ? 0u : 1u;
}

bool hasCoopMatShape(const rhi::DeviceCapabilities& caps) {
    return std::any_of(caps.cooperativeMatrixShapes.begin(), caps.cooperativeMatrixShapes.end(),
                       [](const rhi::CooperativeMatrixShape& s) {
                           return s.m == kCoopMatTile && s.n == kCoopMatTile &&
                                  s.k == kCoopMatTile && s.aType == rhi::NumericType::F16 &&
                                  s.bType == rhi::NumericType::F16 &&
                                  s.cType == rhi::NumericType::F32 &&
                                  s.resultType == rhi::NumericType::F32 && s.subgroupScope &&
                                  !s.saturatingAccumulation;
                       });
}

} // namespace

VariantSupport queryVariantSupport(const rhi::DeviceCapabilities& caps, KernelVariant variant) {
    VariantSupport s{};
    auto fail = [&](std::string reason) {
        s.supported = false;
        s.reason = std::move(reason);
        return s;
    };
    if (!caps.hasBufferDeviceAddress) {
        return fail("bufferDeviceAddress is not supported");
    }
    switch (variant) {
    case KernelVariant::ScalarF32:
        break;
    case KernelVariant::ScalarF16:
        if (!caps.hasShaderFloat16) {
            return fail("shaderFloat16 is not supported");
        }
        if (!caps.hasStorage16Bit) {
            return fail("storageBuffer16BitAccess is not supported");
        }
        break;
    case KernelVariant::CoopMatF16:
        if (!caps.hasCooperativeMatrixKhr) {
            return fail("VK_KHR_cooperative_matrix is not supported");
        }
        if (!hasCoopMatShape(caps)) {
            return fail("no 16x16x16 f16*f16+f32->f32 subgroup cooperative matrix shape");
        }
        if (!caps.hasVulkanMemoryModel) {
            return fail("vulkanMemoryModel / vulkanMemoryModelDeviceScope are not supported");
        }
        if (!caps.hasShaderFloat16 || !caps.hasStorage16Bit) {
            return fail("shaderFloat16 / storageBuffer16BitAccess are not supported");
        }
        if (!caps.hasSubgroupSizeControl) {
            return fail("subgroupSizeControl / computeFullSubgroups are not supported");
        }
        if (kCoopMatSubgroupSize < caps.minSubgroupSize ||
            kCoopMatSubgroupSize > caps.maxSubgroupSize) {
            return fail("subgroup size 32 is outside [" + std::to_string(caps.minSubgroupSize) +
                        ", " + std::to_string(caps.maxSubgroupSize) + "]");
        }
        break;
    }
    s.supported = true;
    return s;
}

KernelVariant selectVariant(const rhi::DeviceCapabilities& caps) {
    for (KernelVariant v :
         {KernelVariant::CoopMatF16, KernelVariant::ScalarF16, KernelVariant::ScalarF32}) {
        if (queryVariantSupport(caps, v).supported) {
            return v;
        }
    }
    return KernelVariant::ScalarF32;
}

NeuralRuntime::~NeuralRuntime() {
    shutdown();
}

bool NeuralRuntime::hasVariant(KernelVariant variant) const noexcept {
    return loaded_[variantIndex(variant)];
}

const std::string& NeuralRuntime::variantUnavailableReason(KernelVariant variant) const noexcept {
    return unavailableReason_[variantIndex(variant)];
}

Status NeuralRuntime::initialize(rhi::Device& device, const NeuralRuntimeDesc& desc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.NeuralRuntime.initialize");
    shutdown();
    device_ = &device;
    spirvDir_ = desc.spirvDir;

    std::vector<KernelVariant> toLoad;
    if (desc.forcedVariant) {
        toLoad.push_back(*desc.forcedVariant);
    } else {
        toLoad = {KernelVariant::CoopMatF16, KernelVariant::ScalarF16, KernelVariant::ScalarF32};
    }

    for (KernelVariant v : toLoad) {
        const VariantSupport support = queryVariantSupport(device.capabilities(), v);
        if (!support.supported) {
            unavailableReason_[variantIndex(v)] = support.reason;
            continue;
        }
        if (Status st = loadVariant(v); !st) {
            unavailableReason_[variantIndex(v)] = st.message;
        }
    }

    if (desc.forcedVariant) {
        const KernelVariant v = *desc.forcedVariant;
        if (!loaded_[variantIndex(v)]) {
            std::string reason = unavailableReason_[variantIndex(v)];
            shutdown();
            return Status::error(StatusCode::UnsupportedFeature,
                                 std::string("Neural variant ") + kernelVariantName(v) +
                                     " unavailable: " + reason);
        }
        defaultVariant_ = v;
        return Status::ok();
    }

    for (KernelVariant v :
         {KernelVariant::CoopMatF16, KernelVariant::ScalarF16, KernelVariant::ScalarF32}) {
        if (loaded_[variantIndex(v)]) {
            defaultVariant_ = v;
            return Status::ok();
        }
    }
    std::string reason = unavailableReason_[variantIndex(KernelVariant::ScalarF32)];
    shutdown();
    return Status::error(StatusCode::UnsupportedFeature,
                         "No neural kernel variant could be loaded: " + reason);
}

void NeuralRuntime::shutdown() {
    if (device_ == nullptr) {
        return;
    }
    (void)device_->waitIdle();
    for (auto& k : convKernels_) {
        destroyKernel(k);
    }
    for (auto& set : eltwiseKernels_) {
        for (auto& k : set) {
            destroyKernel(k);
        }
    }
    loaded_.fill(false);
    eltwiseLoaded_.fill(false);
    for (auto& r : unavailableReason_) {
        r.clear();
    }
    defaultVariant_ = KernelVariant::ScalarF32;
    device_ = nullptr;
}

void NeuralRuntime::destroyKernel(Kernel& kernel) {
    if (kernel.pipeline.valid()) {
        device_->destroyPipeline(kernel.pipeline);
    }
    if (kernel.shader.valid()) {
        device_->destroyShader(kernel.shader);
    }
    kernel = {};
}

Result<NeuralRuntime::Kernel> NeuralRuntime::loadKernel(const std::string& fileName,
                                                        const std::string& entry,
                                                        u32 requiredSubgroupSize) {
    auto spv = shader::ShaderSystem::loadSpirvFile(spirvDir_ / fileName);
    if (!spv) {
        return Result<Kernel>::error(spv.code(), "Neural kernel " + fileName + ": " +
                                                     spv.status().message);
    }
    rhi::ShaderDesc sd{};
    sd.stage = rhi::ShaderStage::Compute;
    sd.spirv = spv.value().spirv;
    sd.entryPoint = entry;
    sd.debugName = "Cyveyl.Neural." + entry;
    auto sh = device_->createShader(sd);
    if (!sh) {
        return sh.status();
    }
    rhi::ComputePipelineDesc pd{};
    pd.computeShader = sh.value();
    pd.debugName = "Cyveyl.Neural." + fileName;
    pd.requiredSubgroupSize = requiredSubgroupSize;
    pd.requireFullSubgroups = requiredSubgroupSize != 0u;
    auto pipe = device_->createComputePipeline(pd);
    if (!pipe) {
        device_->destroyShader(sh.value());
        return pipe.status();
    }
    return Kernel{sh.value(), pipe.value()};
}

Status NeuralRuntime::loadVariant(KernelVariant variant) {
    const TensorType type = tensorTypeFor(variant);
    const u32 si = storageIndex(type);
    const char* suffix = type == TensorType::F16 ? "F16" : "F32";

    // Element-wise kernels are shared by every variant of the same storage type.
    if (!eltwiseLoaded_[si]) {
        std::array<Kernel, kEltwiseOpCount> kernels{};
        for (u32 i = 0u; i < kEltwiseOpCount; ++i) {
            auto k = loadKernel(std::string("NnEltwise") + kEltwiseFile[i] + suffix + ".cs.spv",
                                kEltwiseEntry[i], 0u);
            if (!k) {
                for (auto& done : kernels) {
                    destroyKernel(done);
                }
                return k.status();
            }
            kernels[i] = k.value();
        }
        eltwiseKernels_[si] = kernels;
        eltwiseLoaded_[si] = true;
    }

    Result<Kernel> conv = Status::error(StatusCode::InternalError);
    switch (variant) {
    case KernelVariant::CoopMatF16:
        conv = loadKernel("NnConv2dCoopMatF16.cs.spv", "csNnConv2dCoopMat", kCoopMatSubgroupSize);
        break;
    case KernelVariant::ScalarF16:
        conv = loadKernel("NnConv2dF16.cs.spv", "csNnConv2d", 0u);
        break;
    case KernelVariant::ScalarF32:
        conv = loadKernel("NnConv2dF32.cs.spv", "csNnConv2d", 0u);
        break;
    }
    if (!conv) {
        return conv.status();
    }
    convKernels_[variantIndex(variant)] = conv.value();
    loaded_[variantIndex(variant)] = true;
    unavailableReason_[variantIndex(variant)].clear();
    return Status::ok();
}

Result<rhi::BufferHandle> NeuralRuntime::createDeviceBuffer(u64 sizeBytes,
                                                            std::string_view debugName) {
    rhi::BufferDesc bd{};
    // Rounded up to whole 32-bit words: f16 tensors are accessed as packed pairs, so the last
    // word of an odd-length tensor must stay inside the buffer.
    bd.size = std::max<u64>((sizeBytes + 3ull) & ~3ull, 4ull);
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
               rhi::BufferUsage::TransferSrc | rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::GpuOnly;
    bd.registerBindless = false;
    bd.debugName = debugName.empty() ? std::string("Cyveyl.Neural.Buffer") : std::string(debugName);
    return device_->createBuffer(bd);
}

Result<GpuTensor> NeuralRuntime::createTensor(const TensorShape& shape, TensorType type,
                                              std::string_view debugName) {
    CYVEYL_TRACE_SCOPE("Cyveyl.NeuralRuntime.createTensor");
    if (device_ == nullptr) {
        return Result<GpuTensor>::error(StatusCode::GraphInvalidState,
                                        "NeuralRuntime is not initialized");
    }
    if (Status st = validateShape(shape); !st) {
        return st;
    }
    const u64 bytes = shape.elementCount() * tensorElementBytes(type);
    auto buf = createDeviceBuffer(bytes, debugName.empty() ? "Cyveyl.Neural.Tensor" : debugName);
    if (!buf) {
        return buf.status();
    }
    GpuTensor t{};
    t.buffer = buf.value();
    t.address = device_->getBufferDeviceAddress(t.buffer);
    t.shape = shape;
    t.type = type;
    t.sizeBytes = bytes;
    return t;
}

void NeuralRuntime::destroyTensor(GpuTensor& tensor) {
    if (device_ != nullptr && tensor.buffer.valid()) {
        device_->retireBuffer(tensor.buffer);
    }
    tensor = {};
}

Status NeuralRuntime::uploadRaw(rhi::BufferHandle buffer, std::span<const f32> values,
                                TensorType type) {
    if (type == TensorType::F32) {
        return device_->uploadBuffer(buffer, values.data(), values.size_bytes());
    }
    std::vector<u16> halves(values.size());
    for (usize i = 0u; i < values.size(); ++i) {
        halves[i] = cyskalyr::floatToHalfBits(values[i]);
    }
    return device_->uploadBuffer(buffer, halves.data(), halves.size() * sizeof(u16));
}

Status NeuralRuntime::upload(const GpuTensor& tensor, std::span<const f32> values) {
    CYVEYL_TRACE_SCOPE("Cyveyl.NeuralRuntime.upload");
    if (device_ == nullptr || !tensor.valid()) {
        return Status::error(StatusCode::InvalidArgument, "upload: invalid runtime or tensor");
    }
    if (values.size() != tensor.shape.elementCount()) {
        return Status::error(StatusCode::InvalidArgument,
                             "upload: value count does not match tensor shape " +
                                 toString(tensor.shape));
    }
    return uploadRaw(tensor.buffer, values, tensor.type);
}

Result<std::vector<f32>> NeuralRuntime::download(const GpuTensor& tensor) {
    CYVEYL_TRACE_SCOPE("Cyveyl.NeuralRuntime.download");
    if (device_ == nullptr || !tensor.valid()) {
        return Result<std::vector<f32>>::error(StatusCode::InvalidArgument,
                                               "download: invalid runtime or tensor");
    }
    rhi::BufferDesc rd{};
    rd.size = tensor.sizeBytes;
    rd.usage = rhi::BufferUsage::TransferDst;
    rd.memory = rhi::MemoryUsage::GpuToCpu;
    rd.registerBindless = false;
    rd.debugName = "Cyveyl.Neural.Readback";
    auto rb = device_->createBuffer(rd);
    if (!rb) {
        return rb.status();
    }
    auto cmdRes = device_->beginCommandList(rhi::QueueType::Graphics);
    if (!cmdRes) {
        device_->destroyBuffer(rb.value());
        return cmdRes.status();
    }
    auto cmd = cmdRes.takeValue();
    rhi::BarrierBatch bb{};
    bb.memoryBarriers.push_back(rhi::MemoryBarrierDesc{
        rhi::PipelineStage::AllCommands, rhi::AccessFlags::MemoryWrite,
        rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferRead});
    cmd->pipelineBarrier(bb);
    cmd->copyBuffer(tensor.buffer, rb.value(), tensor.sizeBytes);
    if (Status st = device_->submitAndWait(std::move(cmd)); !st) {
        device_->destroyBuffer(rb.value());
        return st;
    }

    const usize count = static_cast<usize>(tensor.shape.elementCount());
    std::vector<f32> out(count);
    Status rst;
    if (tensor.type == TensorType::F32) {
        rst = device_->readBuffer(rb.value(), out.data(), count * sizeof(f32));
    } else {
        std::vector<u16> halves(count);
        rst = device_->readBuffer(rb.value(), halves.data(), count * sizeof(u16));
        for (usize i = 0u; i < count; ++i) {
            out[i] = cyskalyr::halfBitsToFloat(halves[i]);
        }
    }
    device_->destroyBuffer(rb.value());
    if (!rst) {
        return rst;
    }
    return out;
}

Result<ConvWeights> NeuralRuntime::createConvWeights(const Conv2dDesc& desc,
                                                     std::span<const f32> weightsOhwi,
                                                     std::span<const f32> bias,
                                                     KernelVariant variant) {
    if (device_ == nullptr) {
        return Result<ConvWeights>::error(StatusCode::GraphInvalidState,
                                          "NeuralRuntime is not initialized");
    }
    if (Status st = validateConv2d(desc); !st) {
        return st;
    }
    if (weightsOhwi.size() != desc.weightCount()) {
        return Result<ConvWeights>::error(StatusCode::InvalidArgument,
                                          "createConvWeights: weight count != cout*k*k*cin");
    }
    if (desc.hasBias && bias.size() != desc.cout) {
        return Result<ConvWeights>::error(StatusCode::InvalidArgument,
                                          "createConvWeights: bias count != cout");
    }

    ConvWeights w{};
    w.desc = desc;
    w.variant = variant;
    const TensorType type = tensorTypeFor(variant);
    const u32 kTotal = desc.kTotal();

    std::vector<f32> packed;
    if (variant == KernelVariant::CoopMatF16) {
        // The padded matrix is indexed with 32-bit integers as well (k * coutPad + n).
        const u64 kPad64 = cyveyl::alignUp(static_cast<u64>(kTotal), kCoopMatTile);
        const u64 coutPad64 = cyveyl::alignUp(static_cast<u64>(desc.cout), kCoopMatTile);
        if (kPad64 * coutPad64 > kMaxTensorElements) {
            return Result<ConvWeights>::error(StatusCode::InvalidArgument,
                                              "createConvWeights: padded weight matrix exceeds "
                                              "2^32-1 elements");
        }
        w.kPad = alignUp(kTotal, kCoopMatTile);
        w.coutPad = alignUp(desc.cout, kCoopMatTile);
        packed.assign(static_cast<usize>(w.kPad) * w.coutPad, 0.0f);
        for (u32 n = 0u; n < desc.cout; ++n) {
            for (u32 k = 0u; k < kTotal; ++k) {
                packed[static_cast<usize>(k) * w.coutPad + n] =
                    weightsOhwi[static_cast<usize>(n) * kTotal + k];
            }
        }
    } else {
        w.kPad = kTotal;
        w.coutPad = desc.cout;
        packed.assign(weightsOhwi.begin(), weightsOhwi.end());
    }

    auto wb = createDeviceBuffer(packed.size() * tensorElementBytes(type),
                                 "Cyveyl.Neural.ConvWeights");
    if (!wb) {
        return wb.status();
    }
    w.weights = wb.value();
    w.weightsAddress = device_->getBufferDeviceAddress(w.weights);
    if (Status st = uploadRaw(w.weights, packed, type); !st) {
        destroyConvWeights(w);
        return st;
    }
    if (desc.hasBias) {
        auto bb = createDeviceBuffer(static_cast<u64>(desc.cout) * tensorElementBytes(type),
                                     "Cyveyl.Neural.ConvBias");
        if (!bb) {
            destroyConvWeights(w);
            return bb.status();
        }
        w.bias = bb.value();
        w.biasAddress = device_->getBufferDeviceAddress(w.bias);
        if (Status st = uploadRaw(w.bias, bias, type); !st) {
            destroyConvWeights(w);
            return st;
        }
    }
    return w;
}

void NeuralRuntime::destroyConvWeights(ConvWeights& weights) {
    if (device_ != nullptr) {
        if (weights.weights.valid()) {
            device_->retireBuffer(weights.weights);
        }
        if (weights.bias.valid()) {
            device_->retireBuffer(weights.bias);
        }
    }
    weights = {};
}

Status NeuralRuntime::checkDispatch(u32 x, u32 y, u32 z) const {
    const auto& lim = device_->capabilities().maxComputeWorkGroupCount;
    if (x == 0u || y == 0u || z == 0u || x > lim[0] || y > lim[1] || z > lim[2]) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "Neural dispatch (" + std::to_string(x) + ", " + std::to_string(y) +
                                 ", " + std::to_string(z) + ") exceeds maxComputeWorkGroupCount");
    }
    return Status::ok();
}

Status NeuralRuntime::recordConv2d(rhi::CommandList& cmd, const ConvWeights& weights,
                                   const GpuTensor& input, const GpuTensor& output) const {
    CYVEYL_TRACE_SCOPE("Cyveyl.NeuralRuntime.recordConv2d");
    if (device_ == nullptr) {
        return Status::error(StatusCode::GraphInvalidState, "NeuralRuntime is not initialized");
    }
    const KernelVariant v = weights.variant;
    if (!loaded_[variantIndex(v)]) {
        return Status::error(StatusCode::UnsupportedFeature,
                             std::string("recordConv2d: variant ") + kernelVariantName(v) +
                                 " is not loaded");
    }
    if (!weights.valid() || !input.valid() || !output.valid()) {
        return Status::error(StatusCode::InvalidArgument, "recordConv2d: invalid operand");
    }
    const TensorType type = tensorTypeFor(v);
    if (input.type != type || output.type != type) {
        return Status::error(StatusCode::InvalidArgument,
                             std::string("recordConv2d: tensors must be ") + tensorTypeName(type) +
                                 " for variant " + kernelVariantName(v));
    }
    const Conv2dDesc& d = weights.desc;
    if (input.shape.c != d.cin) {
        return Status::error(StatusCode::InvalidArgument,
                             "recordConv2d: input channels != cin " + toString(input.shape));
    }
    const TensorShape expected = conv2dOutputShape(input.shape, d);
    if (!(output.shape == expected)) {
        return Status::error(StatusCode::InvalidArgument,
                             "recordConv2d: output shape " + toString(output.shape) +
                                 " != expected " + toString(expected));
    }

    NnConvPushGpu pc{};
    pc.input = input.address;
    pc.output = output.address;
    pc.weights = weights.weightsAddress;
    pc.bias = weights.biasAddress;
    pc.inH = input.shape.h;
    pc.inW = input.shape.w;
    pc.cin = d.cin;
    pc.outH = expected.h;
    pc.outW = expected.w;
    pc.cout = d.cout;
    pc.kernelSize = d.kernelSize;
    pc.stride = d.stride;
    pc.pad = d.pad();
    pc.activation = static_cast<u32>(d.activation);
    pc.leakySlope = d.leakySlope;
    pc.kTotal = d.kTotal();
    pc.coutPad = weights.coutPad;
    pc.hasBias = d.hasBias ? 1u : 0u;

    u32 gx = 0u;
    u32 gy = 0u;
    u32 gz = 0u;
    if (v == KernelVariant::CoopMatF16) {
        // NnConvCoopMat.slang: 32 pixels (2 tiles) x 64 channels (4 tiles) per workgroup
        gx = divUp(expected.w, 2u * kCoopMatTile);
        gy = expected.h;
        gz = divUp(weights.coutPad, 4u * kCoopMatTile);
    } else {
        gx = divUp(expected.w, 8u);
        gy = divUp(expected.h, 8u);
        gz = divUp(d.cout, kScalarConvChannelsPerThread);
    }
    if (Status st = checkDispatch(gx, gy, gz); !st) {
        return st;
    }
    cmd.bindComputePipeline(convKernels_[variantIndex(v)].pipeline);
    cmd.pushConstants(pc);
    cmd.dispatch(gx, gy, gz);
    return Status::ok();
}

Status NeuralRuntime::recordEltwise(rhi::CommandList& cmd, EltwiseOp op, KernelVariant variant,
                                    const GpuTensor& a, const GpuTensor* b,
                                    const GpuTensor& output, const EltwiseParams& params) const {
    CYVEYL_TRACE_SCOPE("Cyveyl.NeuralRuntime.recordEltwise");
    if (device_ == nullptr) {
        return Status::error(StatusCode::GraphInvalidState, "NeuralRuntime is not initialized");
    }
    if (!loaded_[variantIndex(variant)]) {
        return Status::error(StatusCode::UnsupportedFeature,
                             std::string("recordEltwise: variant ") + kernelVariantName(variant) +
                                 " is not loaded");
    }
    const TensorType type = tensorTypeFor(variant);
    const bool binary = eltwiseOpIsBinary(op);
    if (!a.valid() || !output.valid() || (binary && (b == nullptr || !b->valid()))) {
        return Status::error(StatusCode::InvalidArgument,
                             std::string("recordEltwise(") + eltwiseOpName(op) +
                                 "): invalid operand");
    }
    if (a.type != type || output.type != type || (binary && b->type != type)) {
        return Status::error(StatusCode::InvalidArgument,
                             std::string("recordEltwise: tensors must be ") +
                                 tensorTypeName(type) + " for variant " +
                                 kernelVariantName(variant));
    }
    auto shapeRes = eltwiseOutputShape(op, a.shape, binary ? b->shape : TensorShape{});
    if (!shapeRes) {
        return shapeRes.status();
    }
    if (!(output.shape == shapeRes.value())) {
        return Status::error(StatusCode::InvalidArgument,
                             std::string("recordEltwise(") + eltwiseOpName(op) +
                                 "): output shape " + toString(output.shape) + " != expected " +
                                 toString(shapeRes.value()));
    }

    NnEltwisePushGpu pc{};
    pc.a = a.address;
    pc.b = binary ? b->address : 0ull;
    pc.output = output.address;
    pc.aH = a.shape.h;
    pc.aW = a.shape.w;
    pc.aC = a.shape.c;
    pc.bC = binary ? b->shape.c : 0u;
    pc.outH = output.shape.h;
    pc.outW = output.shape.w;
    pc.outC = output.shape.c;
    pc.param0 = params.clampMin;
    pc.param1 = params.clampMax;

    const u32 gx = divUp(output.shape.w, 8u);
    const u32 gy = divUp(output.shape.h, 8u);
    const u32 gz = output.shape.c;
    if (Status st = checkDispatch(gx, gy, gz); !st) {
        return st;
    }
    cmd.bindComputePipeline(eltwiseKernels_[storageIndex(type)][static_cast<u32>(op)].pipeline);
    cmd.pushConstants(pc);
    cmd.dispatch(gx, gy, gz);
    return Status::ok();
}

void NeuralRuntime::recordComputeBarrier(rhi::CommandList& cmd) {
    rhi::BarrierBatch bb{};
    bb.memoryBarriers.push_back(rhi::MemoryBarrierDesc{
        rhi::PipelineStage::ComputeShader | rhi::PipelineStage::Transfer,
        rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::TransferWrite,
        rhi::PipelineStage::ComputeShader | rhi::PipelineStage::Transfer,
        rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite |
            rhi::AccessFlags::TransferRead});
    cmd.pipelineBarrier(bb);
}

} // namespace cyveyl::neural
