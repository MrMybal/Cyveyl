#include "cyveyl/renderer/VisibilityBufferPipeline.h"

#include "cyveyl/core/Log.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace cyveyl::renderer {

namespace {

struct ClusterCullPushConstants {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 tasksAddr = 0ull;
    u64 outVisibleClustersAddr = 0ull;
    u64 outDrawArgsAddr = 0ull;
    u64 outMeshArgsAddr = 0ull;
    u64 outVisibleCountAddr = 0ull;
    u32 taskCount = 0u;
    u32 hizSampledIndex = kInvalidBindlessIndex;
    u32 hizSamplerIndex = kInvalidBindlessIndex;
    u32 cullFlags = 0u;
    u32 taskStride = 64u;
    u32 maxClusters = 0u;
    u32 meshGridWidth = 1u;
    u32 pad0 = 0u;
};
static_assert(sizeof(ClusterCullPushConstants) == 96, "ClusterCullPushConstants (ClusterCull.slang)");

struct MassiveCullPushConstants {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 batchAddr = 0ull;
    u64 outInstancesAddr = 0ull;
    u64 outVisibleClustersAddr = 0ull;
    u64 outDrawArgsAddr = 0ull;
    u64 outMeshArgsAddr = 0ull;
    u64 outVisibleClusterCountAddr = 0ull;
    u64 outMassiveStatsAddr = 0ull;
    u32 baseInstanceOffset = 0u;
    u32 maxMassiveVisibleInstances = 0u;
    u32 maxVisibleClusters = 0u;
    u32 hizSampledIndex = kInvalidBindlessIndex;
    u32 hizSamplerIndex = kInvalidBindlessIndex;
    u32 cullFlags = 0u;
    u32 firstInstance = 0u;
    u32 meshGridWidth = 1u;
    u64 hiddenAddr = 0ull;
    u32 batchIndex = 0xFFFFFFFFu; // 0xFFFFFFFF: the hidden instances are not listed
    u32 retestMaxGroups = 0u;
};
static_assert(sizeof(MassiveCullPushConstants) == 120, "MassiveCullPushConstants (MassiveInstancing.slang)");

struct MassiveRetestPushConstants {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 batchesAddr = 0ull;
    u64 hiddenAddr = 0ull;
    u64 outInstancesAddr = 0ull;
    u64 outVisibleClustersAddr = 0ull;
    u64 outDrawArgsAddr = 0ull;
    u64 outAllDrawArgsAddr = 0ull;
    u64 outMeshArgsAddr = 0ull;
    u64 outVisibleClusterCountAddr = 0ull;
    u64 outMassiveStatsAddr = 0ull;
    u64 pass2StatsAddr = 0ull;
    u32 baseInstanceOffset = 0u;
    u32 maxMassiveVisibleInstances = 0u;
    u32 maxVisibleClusters = 0u;
    u32 hizSampledIndex = kInvalidBindlessIndex;
    u32 hizSamplerIndex = kInvalidBindlessIndex;
    u32 cullFlags = 0u;
    u32 retestMaxGroups = 0u;
    u32 meshGridWidth = 1u;
};
static_assert(sizeof(MassiveRetestPushConstants) == 128, "MassiveRetestPush (MassiveInstancing.slang)");

struct HizDownsamplePushConstants {
    u32 srcSampledIndex = 0u;
    u32 dstStorageIndex = 0u;
    u32 srcWidth = 0u;
    u32 srcHeight = 0u;
    u32 dstWidth = 0u;
    u32 dstHeight = 0u;
    u32 srcMip = 0u;
    u32 pad0 = 0u;
};
static_assert(sizeof(HizDownsamplePushConstants) == 32, "HizDownsamplePushConstants (ClusterCull.slang)");

struct TwoPassCullParamsGpu {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 tasksAddr = 0ull;
    u64 outVisibleClustersAddr = 0ull;
    u64 outDrawArgsAddr = 0ull;
    u64 outMeshArgsAddr = 0ull;
    u64 outVisibleCountAddr = 0ull;
    u64 occludedTaskIndicesAddr = 0ull;
    u64 occludedCountAddr = 0ull;
    u64 pass2StatsAddr = 0ull;
    u64 outAllDrawArgsAddr = 0ull; // Pass 2: global per-visible-cluster indirect draw array
    u32 taskCount = 0u;
    u32 maxClusters = 0u;
    u32 hizSampledIndex = kInvalidBindlessIndex;
    u32 hizSamplerIndex = kInvalidBindlessIndex;
    u32 cullFlags = 0u;
    u32 taskStride = 64u;
    u32 maxOccludedTasks = 0u;
    u32 meshGridWidth = 1u;
    u32 retestMaxGroups = 1u;
    u32 pad0 = 0u;
};
// Must match ClusterCull.slang::TwoPassCullParams (scalar layout: 12 pointers + 10 u32 = 136 B)
static_assert(offsetof(TwoPassCullParamsGpu, taskCount) == 96, "TwoPassCullParams layout");
static_assert(sizeof(TwoPassCullParamsGpu) == 136, "TwoPassCullParams size");

struct TwoPassCullPushGpu {
    u64 paramsAddr = 0ull;
};

// VisibilityBuffer.slang: what the pixels of a visible cluster cost
constexpr u32 kDrawAll = 0u;
constexpr u32 kDrawPlain = 1u;
constexpr u32 kDrawTested = 2u;
constexpr u32 kDrawTranslucent = 3u;

struct ClassDrawsPushConstants {
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 drawsAddr = 0ull;
    u64 visibleCountAddr = 0ull;
    u64 outDrawsAddr = 0ull;
    u64 outCountsAddr = 0ull;
    u32 passMode = 0u;
    u32 capacity = 0u;
    u32 first = 0u;
    u32 class0 = 0u;
    u32 class1 = 0u;
    u32 meshGridWidth = 0u;
};
struct ClassDrawCountsGpu {
    u32 draws[2]{};
    u32 pad[2]{};
    u32 meshArgs[2][3]{};
};
static_assert(sizeof(ClassDrawsPushConstants) == 80, "ClassDrawsPushConstants (VisibilityBuffer.slang)");

struct alignas(16) GpuPickResultData {
    f32 posCamRelAndDepth[4]{0.0f, 0.0f, 0.0f, 0.0f};
    u32 hit = 0u;
    u32 instanceIndex = 0xFFFFFFFFu;
    u32 meshIndex = 0xFFFFFFFFu;
    u32 meshletIndex = 0xFFFFFFFFu;
    u32 triangleIndex = 0xFFFFFFFFu;
    u32 materialIndex = 0xFFFFFFFFu;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};
static_assert(sizeof(GpuPickResultData) == 48, "GpuPickResultData must be 48 bytes");

struct PickPushConstants {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 outResultAddr = 0ull;
    u32 visBufferSampledIndex = 0u;
    u32 pixelX = 0u;
    u32 pixelY = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 pad0 = 0u;
};

struct DebugVisPushConstants {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u32 visBufferSampledIndex = 0u;
    u32 depthSampledIndex = 0u;
    u32 outColorStorageIndex = 0u;
    u32 debugMode = 1u;
    u32 width = 0u;
    u32 height = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};

u32 computeMipCount(Extent2D ext) noexcept {
    u32 m = std::max(ext.width, ext.height);
    u32 levels = 1u;
    while (m > 1u) {
        m >>= 1u;
        ++levels;
    }
    return levels;
}

// 64-thread dispatch over `count` items bounded by the device limit. `stride` is its thread
// count: the kernels reach the items beyond it with a grid-stride loop.
struct StridedDispatch {
    u32 groups = 0u;
    u32 stride = 64u;
};

StridedDispatch stridedDispatch(u32 count, u32 maxGroups) noexcept {
    const u32 limit = std::clamp(maxGroups, 1u, 0x03FFFFFFu); // groups * 64 fits in 32 bits
    StridedDispatch d{};
    d.groups = std::min(count / 64u + ((count % 64u) != 0u ? 1u : 0u), limit);
    d.stride = std::max(d.groups, 1u) * 64u;
    return d;
}

} // namespace

struct VisibilityBufferPipeline::VisBufferPushConstants {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 materialsAddr = 0ull;
    u32 passMode = 0u;
    // Translucent pass (passMode 2): bindless index of the opaque depth, tested in the fragment
    // shader so that the pass can keep the NEAREST translucent fragment in its own depth buffer.
    u32 opaqueDepthSampledIndex = 0u;
    // Mesh-shader path: visible-cluster counter and width of the mesh-task dispatch grid
    u64 visibleCountAddr = 0ull;
    u64 classDrawsAddr = 0ull; // 0: every visible cluster
    u32 meshGridWidth = 1u;
    u32 pad0 = 0u;
};

VisibilityBufferPipeline::~VisibilityBufferPipeline() {
    static_assert(sizeof(VisBufferPushConstants) == 72, "VisBufferPushConstants (VisibilityBuffer.slang)");
    shutdown();
}

Status VisibilityBufferPipeline::initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                                            const std::filesystem::path& shaderSourceRoot,
                                            const std::filesystem::path& precompiledSpvDir,
                                            const VisibilityBufferSettings& settings) {
    shutdown();
    if (settings.maxClusters > kMaxClusterCapacity) {
        return Status::error(StatusCode::InvalidArgument,
                             "VisibilityBufferSettings::maxClusters exceeds 16777215: the "
                             "visibility id only holds a 24-bit cluster index");
    }
    device_ = &device;
    maxClusters_ = std::max(1024u, settings.maxClusters);
    occludedCapacity_ = maxClusters_;
    overflowLogged_ = false;
    massiveOverflowLogged_ = false;

    const rhi::DeviceCapabilities& caps = device_->capabilities();
    maxCullGroups_ = caps.maxComputeWorkGroupCount[0] > 0u ? caps.maxComputeWorkGroupCount[0]
                                                           : 65535u;
    if (settings.maxCullDispatchGroups > 0u) {
        maxCullGroups_ = std::min(maxCullGroups_, settings.maxCullDispatchGroups);
    }
    // Mesh-task dispatch grid: one row while the cluster capacity fits in one dimension. The
    // specification only guarantees 65535 groups per dimension and 2^22 in total.
    meshGridWidth_ = maxClusters_;
    bool meshGridFits = true;
    if (caps.hasMeshShaders) {
        u32 limitX = caps.maxMeshWorkGroupCount[0] > 0u ? caps.maxMeshWorkGroupCount[0] : 65535u;
        if (settings.maxMeshTaskGroupsX > 0u) {
            limitX = std::min(limitX, settings.maxMeshTaskGroupsX);
        }
        const u32 limitY = caps.maxMeshWorkGroupCount[1] > 0u ? caps.maxMeshWorkGroupCount[1]
                                                              : 65535u;
        const u32 limitTotal =
            caps.maxMeshWorkGroupTotalCount > 0u ? caps.maxMeshWorkGroupTotalCount : (1u << 22u);
        meshGroupsX_ = limitX;
        meshGroupsY_ = limitY;
        meshGroupsTotal_ = limitTotal;
        meshGridWidth_ = std::min(maxClusters_, limitX);
        const u64 rows = (static_cast<u64>(maxClusters_) + meshGridWidth_ - 1ull) / meshGridWidth_;
        meshGridFits = rows <= limitY && rows * meshGridWidth_ <= limitTotal;
        if (!meshGridFits) {
            cyveyl::detail::log(LogLevel::Warning,
                                "VisibilityBufferPipeline: maxClusters = %u exceeds the mesh-task "
                                "dispatch limits of this device (%u x %u, %u in total), the "
                                "indirect path is used instead of mesh shaders",
                                maxClusters_, limitX, limitY, limitTotal);
        }
    }

    auto loadStage = [&](std::string key, std::string relSlang, std::string entry,
                         rhi::ShaderStage stage, std::string spvName) -> Result<rhi::ShaderHandle> {
        shader::ShaderCompileRequest req{};
        req.sourcePath = shaderSourceRoot / relSlang;
        req.entryPoint = std::move(entry);
        req.stage = stage;
        req.precompiledSpirvPath = precompiledSpvDir / spvName;
        return shaderSys.registerShader(std::move(key), req);
    };

    auto csCull = loadStage("Cyveyl.ClusterCull", "cyveyl/geometry/ClusterCull.slang",
                            "csClusterCull", rhi::ShaderStage::Compute, "ClusterCull.cs.spv");
    if (!csCull) {
        shutdown();
        return csCull.status();
    }
    auto csHiz = loadStage("Cyveyl.HizDownsample", "cyveyl/geometry/ClusterCull.slang",
                           "csHizDownsample", rhi::ShaderStage::Compute, "HizDownsample.cs.spv");
    if (!csHiz) {
        shutdown();
        return csHiz.status();
    }
    auto vsVis = loadStage("Cyveyl.VisBufferVS", "cyveyl/geometry/VisibilityBuffer.slang",
                           "vsVisBuffer", rhi::ShaderStage::Vertex, "VisibilityBuffer.vs.spv");
    if (!vsVis) {
        shutdown();
        return vsVis.status();
    }
    auto fsVis = loadStage("Cyveyl.VisBufferFS", "cyveyl/geometry/VisibilityBuffer.slang",
                           "fsVisBuffer", rhi::ShaderStage::Fragment, "VisibilityBuffer.fs.spv");
    if (!fsVis) {
        shutdown();
        return fsVis.status();
    }
    auto csDbg =
        loadStage("Cyveyl.DebugVisualize", "cyveyl/geometry/VisibilityBuffer.slang",
                  "csDebugVisualize", rhi::ShaderStage::Compute, "DebugVisualize.cs.spv");
    if (!csDbg) {
        shutdown();
        return csDbg.status();
    }
    auto csPick =
        loadStage("Cyveyl.PickPixel", "cyveyl/geometry/VisibilityBuffer.slang",
                  "csPickPixel", rhi::ShaderStage::Compute, "PickPixel.cs.spv");
    if (!csPick) {
        shutdown();
        return csPick.status();
    }

    auto cpCull = device_->createComputePipeline({csCull.value(), "Cyveyl.Pipeline.ClusterCull"});
    if (!cpCull) {
        shutdown();
        return cpCull.status();
    }
    cullPipeline_ = cpCull.value();

    // csMassiveInstanceCull aggregates its atomics per wave (subgroup arithmetic and ballot)
    if (!caps.hasComputeSubgroupOps) {
        cyveyl::detail::log(LogLevel::Warning,
                            "VisibilityBufferPipeline: subgroup arithmetic/ballot operations are "
                            "not available in compute shaders on this device, massive instancing "
                            "batches are not drawn");
    } else if (auto csMassive = loadStage("Cyveyl.MassiveInstanceCull",
                                          "cyveyl/geometry/MassiveInstancing.slang",
                                          "csMassiveInstanceCull", rhi::ShaderStage::Compute,
                                          "MassiveInstanceCull.cs.spv")) {
        if (auto cpMassive = device_->createComputePipeline(
                {csMassive.value(), "Cyveyl.Pipeline.MassiveInstanceCull"})) {
            massiveCullPipeline_ = cpMassive.value();
        }
        if (auto csRetest = loadStage("Cyveyl.MassiveInstanceRetest",
                                      "cyveyl/geometry/MassiveInstancing.slang",
                                      "csMassiveInstanceRetest", rhi::ShaderStage::Compute,
                                      "MassiveInstanceRetest.cs.spv")) {
            if (auto cpRetest = device_->createComputePipeline(
                    {csRetest.value(), "Cyveyl.Pipeline.MassiveInstanceRetest"})) {
                massiveRetestPipeline_ = cpRetest.value();
            }
        }
    }
    if (auto csP1 = loadStage("Cyveyl.ClusterCullPass1", "cyveyl/geometry/ClusterCull.slang",
                              "csClusterCullPass1", rhi::ShaderStage::Compute,
                              "ClusterCullPass1.cs.spv")) {
        if (auto cp1 = device_->createComputePipeline(
                {csP1.value(), "Cyveyl.Pipeline.ClusterCullPass1"})) {
            cullPass1Pipeline_ = cp1.value();
        }
    }
    if (auto csP2 = loadStage("Cyveyl.ClusterCullPass2", "cyveyl/geometry/ClusterCull.slang",
                              "csClusterCullPass2Retest", rhi::ShaderStage::Compute,
                              "ClusterCullPass2.cs.spv")) {
        if (auto cp2 = device_->createComputePipeline(
                {csP2.value(), "Cyveyl.Pipeline.ClusterCullPass2"})) {
            cullPass2Pipeline_ = cp2.value();
        }
    }

    auto cpHiz = device_->createComputePipeline({csHiz.value(), "Cyveyl.Pipeline.HizDownsample"});
    if (!cpHiz) {
        shutdown();
        return cpHiz.status();
    }
    hizPipeline_ = cpHiz.value();

    auto cpDbg = device_->createComputePipeline({csDbg.value(), "Cyveyl.Pipeline.DebugVisualize"});
    if (!cpDbg) {
        shutdown();
        return cpDbg.status();
    }
    debugVisPipeline_ = cpDbg.value();

    auto cpPick = device_->createComputePipeline({csPick.value(), "Cyveyl.Pipeline.PickPixel"});
    if (!cpPick) {
        shutdown();
        return cpPick.status();
    }
    pickPipeline_ = cpPick.value();

    rhi::GraphicsPipelineDesc gfxDesc{};
    gfxDesc.vertexShader = vsVis.value();
    gfxDesc.fragmentShader = fsVis.value();
    gfxDesc.colorFormats = {rhi::Format::R32_UINT};
    gfxDesc.depthFormat = rhi::Format::D32_FLOAT;
    gfxDesc.cullMode = rhi::CullMode::None;
    gfxDesc.depthTestEnable = true;
    gfxDesc.depthWriteEnable = true;
    gfxDesc.depthCompareOp = rhi::CompareOp::GreaterOrEqual; // Reversed-Z!
    gfxDesc.debugName = "Cyveyl.Pipeline.VisBufferIndirect";

    auto gpInd = device_->createGraphicsPipeline(gfxDesc);
    if (!gpInd) {
        shutdown();
        return gpInd.status();
    }
    indirectVisPipeline_ = gpInd.value();

    // Optional: without these, every cluster goes through the pipelines with the alpha test.
    auto vsPlain = loadStage("Cyveyl.VisBufferPlainVS", "cyveyl/geometry/VisibilityBuffer.slang",
                             "vsVisBufferPlain", rhi::ShaderStage::Vertex,
                             "VisibilityBufferPlain.vs.spv");
    auto fsPlain = loadStage("Cyveyl.VisBufferPlainFS", "cyveyl/geometry/VisibilityBuffer.slang",
                             "fsVisBufferPlain", rhi::ShaderStage::Fragment,
                             "VisibilityBufferPlain.fs.spv");
    if (vsPlain && fsPlain) {
        rhi::GraphicsPipelineDesc plainDesc = gfxDesc;
        plainDesc.vertexShader = vsPlain.value();
        plainDesc.fragmentShader = fsPlain.value();
        plainDesc.debugName = "Cyveyl.Pipeline.VisBufferPlainIndirect";
        if (auto gpPlain = device_->createGraphicsPipeline(plainDesc)) {
            plainIndirectVisPipeline_ = gpPlain.value();
        }
    }
    if (auto csClass = loadStage("Cyveyl.VisBufferClassDraws",
                                 "cyveyl/geometry/VisibilityBuffer.slang", "csClassDraws",
                                 rhi::ShaderStage::Compute, "VisibilityClassDraws.cs.spv")) {
        if (auto cpClass = device_->createComputePipeline(
                {csClass.value(), "Cyveyl.Pipeline.VisBufferClassDraws"})) {
            classDrawsPipeline_ = cpClass.value();
        }
    }

    // Translucent pipelines write their own depth buffer: the nearest translucent fragment wins,
    // whatever the drawing order (the opaque depth is tested in the fragment shader).
    rhi::GraphicsPipelineDesc transDesc = gfxDesc;
    transDesc.depthWriteEnable = true;
    transDesc.debugName = "Cyveyl.Pipeline.VisBufferTranslucentIndirect";
    auto gpTransInd = device_->createGraphicsPipeline(transDesc);
    if (!gpTransInd) {
        shutdown();
        return gpTransInd.status();
    }
    translucentIndirectVisPipeline_ = gpTransInd.value();

    // Optional VK_EXT_mesh_shader pipeline when supported by GPU
    if (caps.hasMeshShaders && meshGridFits) {
        auto msVis = loadStage("Cyveyl.VisBufferMS", "cyveyl/geometry/VisibilityBuffer.slang",
                               "msVisBuffer", rhi::ShaderStage::Mesh, "VisibilityBuffer.ms.spv");
        auto fsMesh =
            loadStage("Cyveyl.VisBufferMeshFS", "cyveyl/geometry/VisibilityBuffer.slang",
                      "fsVisBufferMesh", rhi::ShaderStage::Fragment, "VisibilityBufferMesh.fs.spv");
        if (msVis && fsMesh) {
            rhi::GraphicsPipelineDesc meshDesc = gfxDesc;
            meshDesc.vertexShader = {};
            meshDesc.meshShader = msVis.value();
            meshDesc.fragmentShader = fsMesh.value();
            meshDesc.debugName = "Cyveyl.Pipeline.VisBufferMesh";
            auto gpMesh = device_->createGraphicsPipeline(meshDesc);
            if (gpMesh) {
                meshVisPipeline_ = gpMesh.value();
                meshPipeline_ = meshVisPipeline_;
            }
            auto msPlain = loadStage("Cyveyl.VisBufferPlainMS",
                                     "cyveyl/geometry/VisibilityBuffer.slang", "msVisBufferPlain",
                                     rhi::ShaderStage::Mesh, "VisibilityBufferPlain.ms.spv");
            auto fsPlainMesh = loadStage(
                "Cyveyl.VisBufferPlainMeshFS", "cyveyl/geometry/VisibilityBuffer.slang",
                "fsVisBufferPlainMesh", rhi::ShaderStage::Fragment,
                "VisibilityBufferPlainMesh.fs.spv");
            if (msPlain && fsPlainMesh) {
                rhi::GraphicsPipelineDesc plainMeshDesc = meshDesc;
                plainMeshDesc.meshShader = msPlain.value();
                plainMeshDesc.fragmentShader = fsPlainMesh.value();
                plainMeshDesc.debugName = "Cyveyl.Pipeline.VisBufferPlainMesh";
                if (auto gpPlainMesh = device_->createGraphicsPipeline(plainMeshDesc)) {
                    plainMeshVisPipeline_ = gpPlainMesh.value();
                }
            }
            rhi::GraphicsPipelineDesc transMeshDesc = meshDesc;
            transMeshDesc.depthWriteEnable = true;
            transMeshDesc.debugName = "Cyveyl.Pipeline.VisBufferTranslucentMesh";
            if (auto gpTransMesh = device_->createGraphicsPipeline(transMeshDesc)) {
                translucentMeshVisPipeline_ = gpTransMesh.value();
            }
        }
    }

    rhi::SamplerDesc sampDesc{};
    sampDesc.minFilter = rhi::FilterMode::Nearest;
    sampDesc.magFilter = rhi::FilterMode::Nearest;
    sampDesc.mipFilter = rhi::FilterMode::Nearest;
    sampDesc.addressU = rhi::SamplerAddressMode::ClampToEdge;
    sampDesc.addressV = rhi::SamplerAddressMode::ClampToEdge;
    sampDesc.debugName = "Cyveyl.HizSampler";
    auto sampRes = device_->createSampler(sampDesc);
    if (!sampRes) {
        shutdown();
        return sampRes.status();
    }
    hizSampler_ = sampRes.value();

    // Allocate GPU-driven indirect culling & draw buffers
    auto makeBuf = [&](u64 bytes, rhi::BufferUsage usage, rhi::MemoryUsage mem,
                       const char* name) -> Result<rhi::BufferHandle> {
        rhi::BufferDesc bd{};
        bd.size = bytes;
        bd.usage = usage;
        bd.memory = mem;
        bd.debugName = name;
        return device_->createBuffer(bd);
    };

    auto bVis = makeBuf(static_cast<u64>(maxClusters_) * sizeof(scene::GpuVisibleCluster),
                        rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                            rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc,
                        rhi::MemoryUsage::GpuOnly, "Cyveyl.VisibleClusters");
    auto bDraw = makeBuf(static_cast<u64>(maxClusters_) * 16ull,
                         rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
                             rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::TransferDst,
                         rhi::MemoryUsage::GpuOnly, "Cyveyl.IndirectDrawArgs");
    auto bMesh = makeBuf(64ull,
                         rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
                             rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::TransferDst,
                         rhi::MemoryUsage::GpuOnly, "Cyveyl.IndirectMeshArgs");
    auto bCnt = makeBuf(64ull,
                        rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
                            rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::TransferDst |
                            rhi::BufferUsage::TransferSrc,
                        rhi::MemoryUsage::GpuOnly, "Cyveyl.VisibleCount");
    auto bOne = makeBuf(16ull,
                        rhi::BufferUsage::Indirect | rhi::BufferUsage::TransferDst,
                        rhi::MemoryUsage::CpuToGpu, "Cyveyl.MeshDispatchCountOne");
    auto bPick = makeBuf(sizeof(GpuPickResultData),
                         rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                             rhi::BufferUsage::TransferSrc,
                         rhi::MemoryUsage::GpuToCpu, "Cyveyl.PickResult");
    // GPU-local atomics targets (copied to per-slot host readback buffers at the end of a frame)
    auto bMassiveStats = makeBuf(32ull,
                                 rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                                     rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc,
                                 rhi::MemoryUsage::GpuOnly, "Cyveyl.MassiveInstancingStats");
    auto bOccTasks = makeBuf(static_cast<u64>(maxClusters_) * 4ull,
                             rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                                 rhi::BufferUsage::TransferDst,
                             rhi::MemoryUsage::GpuOnly, "Cyveyl.TwoPassOccludedTasks");
    // [0] = candidate count, [1..3] = VkDispatchIndirectCommand of the pass-2 re-test
    auto bOccCount = makeBuf(16ull,
                             rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
                                 rhi::BufferUsage::ShaderDeviceAddress |
                                 rhi::BufferUsage::TransferDst,
                             rhi::MemoryUsage::GpuOnly, "Cyveyl.TwoPassOccludedCount");
    auto bPass2Draw = makeBuf(static_cast<u64>(maxClusters_) * 16ull,
                              rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
                                  rhi::BufferUsage::ShaderDeviceAddress |
                                  rhi::BufferUsage::TransferDst,
                              rhi::MemoryUsage::GpuOnly, "Cyveyl.TwoPassDrawArgs");
    auto bPass2Stats = makeBuf(16ull,
                               rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
                                   rhi::BufferUsage::ShaderDeviceAddress |
                                   rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc,
                               rhi::MemoryUsage::GpuOnly, "Cyveyl.TwoPassCullStats");

    // Adopt every successfully created buffer first so shutdown() releases them on failure
    if (bVis) visibleClustersBuf_ = bVis.value();
    if (bDraw) indirectDrawArgsBuf_ = bDraw.value();
    if (bMesh) indirectMeshArgsBuf_ = bMesh.value();
    if (bCnt) visibleCountBuf_ = bCnt.value();
    if (bOne) meshCountOneBuf_ = bOne.value();
    if (bPick) pickResultBuf_ = bPick.value();
    if (bMassiveStats) massiveStatsBuf_ = bMassiveStats.value();
    if (bOccTasks) occludedTasksBuf_ = bOccTasks.value();
    if (bOccCount) occludedCountBuf_ = bOccCount.value();
    if (bPass2Draw) pass2DrawArgsBuf_ = bPass2Draw.value();
    if (bPass2Stats) pass2StatsBuf_ = bPass2Stats.value();
    if (!bVis || !bDraw || !bMesh || !bCnt || !bOne || !bPick || !bMassiveStats || !bOccTasks ||
        !bOccCount || !bPass2Draw || !bPass2Stats) {
        shutdown();
        return Status::error(StatusCode::AllocationFailed,
                             "Failed to allocate VisibilityBuffer indirect buffers");
    }
    for (u32 slot = 0u; slot < kMaxFrameSlots; ++slot) {
        auto bTpP1 = makeBuf(alignUp(sizeof(TwoPassCullParamsGpu), 64ull),
                             rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress,
                             rhi::MemoryUsage::CpuToGpu, "Cyveyl.TwoPassParamsP1");
        auto bTpP2 = makeBuf(alignUp(sizeof(TwoPassCullParamsGpu), 64ull),
                             rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress,
                             rhi::MemoryUsage::CpuToGpu, "Cyveyl.TwoPassParamsP2");
        auto bRb = makeBuf(64ull, rhi::BufferUsage::TransferDst, rhi::MemoryUsage::GpuToCpu,
                           "Cyveyl.VisTelemetryReadback");
        if (bTpP1) twoPassParamsPass1Buf_[slot] = bTpP1.value();
        if (bTpP2) twoPassParamsPass2Buf_[slot] = bTpP2.value();
        if (bRb) telemetryReadbackBuf_[slot] = bRb.value();
        if (!bTpP1 || !bTpP2 || !bRb) {
            shutdown();
            return Status::error(StatusCode::AllocationFailed,
                                 "Failed to allocate VisibilityBuffer per-slot buffers");
        }
        const u32 zeros[16]{};
        const Status zeroSt =
            device_->uploadBuffer(telemetryReadbackBuf_[slot], zeros, sizeof(zeros));
        if (!zeroSt.isOk()) {
            shutdown();
            return zeroSt;
        }
    }

    // Draw count of drawMeshTasksIndirectCount: without it no mesh-shader draw is issued
    const u32 one = 1u;
    const Status oneSt = device_->uploadBuffer(meshCountOneBuf_, &one, sizeof(one));
    if (!oneSt.isOk()) {
        shutdown();
        return oneSt;
    }

    return Status::ok();
}

void VisibilityBufferPipeline::shutdown() {
    if (device_ == nullptr) {
        return;
    }
    // Frames still in flight may use these objects.
    device_->retirePipeline(cullPipeline_);
    device_->retirePipeline(cullPass1Pipeline_);
    device_->retirePipeline(cullPass2Pipeline_);
    device_->retirePipeline(massiveCullPipeline_);
    device_->retirePipeline(massiveRetestPipeline_);
    device_->retirePipeline(hizPipeline_);
    device_->retirePipeline(indirectVisPipeline_);
    device_->retirePipeline(meshVisPipeline_);
    device_->retirePipeline(plainIndirectVisPipeline_);
    device_->retirePipeline(plainMeshVisPipeline_);
    device_->retirePipeline(classDrawsPipeline_);
    device_->retirePipeline(translucentIndirectVisPipeline_);
    device_->retirePipeline(translucentMeshVisPipeline_);
    device_->retirePipeline(debugVisPipeline_);
    device_->retirePipeline(pickPipeline_);
    device_->retireSampler(hizSampler_);
    device_->retireBuffer(visibleClustersBuf_);
    device_->retireBuffer(indirectDrawArgsBuf_);
    device_->retireBuffer(indirectMeshArgsBuf_);
    device_->retireBuffer(visibleCountBuf_);
    device_->retireBuffer(meshCountOneBuf_);
    device_->retireBuffer(pickResultBuf_);
    device_->retireBuffer(massiveStatsBuf_);
    device_->retireBuffer(occludedTasksBuf_);
    device_->retireBuffer(occludedCountBuf_);
    device_->retireBuffer(hiddenMassiveBuf_);
    device_->retireBuffer(pass2DrawArgsBuf_);
    device_->retireBuffer(pass2StatsBuf_);
    for (u32 slot = 0u; slot < kMaxFrameSlots; ++slot) {
        device_->retireBuffer(twoPassParamsPass1Buf_[slot]);
        device_->retireBuffer(twoPassParamsPass2Buf_[slot]);
        device_->retireBuffer(telemetryReadbackBuf_[slot]);
        twoPassParamsPass1Buf_[slot] = {};
        twoPassParamsPass2Buf_[slot] = {};
        telemetryReadbackBuf_[slot] = {};
    }
    lastReadbackSlot_ = 0u;
    massiveBatchCounts_.clear();
    device_->retireTexture(hizTex_);

    cullPipeline_ = {};
    cullPass1Pipeline_ = {};
    cullPass2Pipeline_ = {};
    massiveCullPipeline_ = {};
    massiveRetestPipeline_ = {};
    occludedTasksBuf_ = {};
    occludedCountBuf_ = {};
    hiddenMassiveBuf_ = {};
    hiddenMassiveCapacity_ = 0u;
    pass2DrawArgsBuf_ = {};
    pass2StatsBuf_ = {};
    hizPipeline_ = {};
    indirectVisPipeline_ = {};
    meshVisPipeline_ = {};
    plainIndirectVisPipeline_ = {};
    plainMeshVisPipeline_ = {};
    classDrawsPipeline_ = {};
    translucentIndirectVisPipeline_ = {};
    translucentMeshVisPipeline_ = {};
    meshPipeline_ = {};
    debugVisPipeline_ = {};
    pickPipeline_ = {};
    hizSampler_ = {};
    visibleClustersBuf_ = {};
    indirectDrawArgsBuf_ = {};
    indirectMeshArgsBuf_ = {};
    visibleCountBuf_ = {};
    meshCountOneBuf_ = {};
    pickResultBuf_ = {};
    massiveStatsBuf_ = {};
    hizTex_ = {};
    hizExtent_ = {0u, 0u};
    hizMipCount_ = 1u;
    hizHistoryValid_ = false;
    hizPendingValid_ = false;
    occludedCapacity_ = maxClusters_;
    overflowLogged_ = false;
    massiveOverflowLogged_ = false;
    device_ = nullptr;
}

Status VisibilityBufferPipeline::reserveClusters(u32 clusters) {
    u32 wanted = std::min(clusters, kGrownClusterCapacity);
    if (device_ != nullptr && meshPipeline_.valid()) {
        const u64 rows = std::min<u64>(meshGroupsY_, meshGroupsTotal_ / meshGroupsX_);
        wanted = static_cast<u32>(std::min<u64>(wanted, rows * meshGroupsX_));
    }
    if (device_ == nullptr || wanted <= maxClusters_) {
        return Status::ok();
    }
    rhi::BufferDesc bd{};
    bd.memory = rhi::MemoryUsage::GpuOnly;
    bd.size = u64{wanted} * sizeof(scene::GpuVisibleCluster);
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
               rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc;
    bd.debugName = "Cyveyl.VisibleClusters";
    auto visible = device_->createBuffer(bd);
    bd.size = u64{wanted} * 16ull;
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
               rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::TransferDst;
    bd.debugName = "Cyveyl.IndirectDrawArgs";
    auto draws = device_->createBuffer(bd);
    bd.debugName = "Cyveyl.TwoPassDrawArgs";
    auto pass2Draws = device_->createBuffer(bd);
    if (!visible || !draws || !pass2Draws) {
        for (auto* made : {&visible, &draws, &pass2Draws}) {
            if (*made) {
                device_->destroyBuffer(made->value());
            }
        }
        return Status::error(StatusCode::AllocationFailed, "no memory for more visible clusters");
    }
    // Frames in flight may still use the old ones.
    device_->retireBuffer(visibleClustersBuf_);
    device_->retireBuffer(indirectDrawArgsBuf_);
    device_->retireBuffer(pass2DrawArgsBuf_);
    visibleClustersBuf_ = visible.value();
    indirectDrawArgsBuf_ = draws.value();
    pass2DrawArgsBuf_ = pass2Draws.value();
    maxClusters_ = wanted;
    meshGridWidth_ = device_->capabilities().hasMeshShaders ? std::min(wanted, meshGroupsX_) : wanted;
    return Status::ok();
}

Status VisibilityBufferPipeline::ensureOccludedCapacity(u32 taskCount) {
    if (taskCount <= occludedCapacity_) {
        return Status::ok();
    }
    // Every cluster task can be a Hi-Z candidate of pass 1: the list is sized on the task count,
    // not on the visible-cluster capacity, so no candidate is dropped before its re-test.
    const u64 capacity = alignUp(static_cast<u64>(taskCount), 65536ull);
    rhi::BufferDesc bd{};
    bd.size = capacity * 4ull;
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
               rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::GpuOnly;
    bd.debugName = "Cyveyl.TwoPassOccludedTasks";
    auto res = device_->createBuffer(bd);
    if (!res) {
        return res.status();
    }
    device_->retireBuffer(occludedTasksBuf_); // in-flight frames may still use the old list
    occludedTasksBuf_ = res.value();
    occludedCapacity_ = static_cast<u32>(std::min<u64>(capacity, 0xFFFFFFFFull));
    return Status::ok();
}

Status VisibilityBufferPipeline::ensureHiddenMassiveCapacity(u32 instanceCount) {
    if (hiddenMassiveBuf_.valid() && instanceCount <= hiddenMassiveCapacity_) {
        return Status::ok();
    }
    // Every instance can be hidden by the pyramid of the previous frame
    const u64 capacity = alignUp(static_cast<u64>(std::max(instanceCount, 1u)), 4096ull);
    rhi::BufferDesc bd{};
    bd.size = 16ull + capacity * 8ull;
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
               rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::GpuOnly;
    bd.debugName = "Cyveyl.TwoPassHiddenMassive";
    auto res = device_->createBuffer(bd);
    if (!res) {
        return res.status();
    }
    if (hiddenMassiveBuf_.valid()) {
        device_->retireBuffer(hiddenMassiveBuf_); // frames in flight may read it
    }
    hiddenMassiveBuf_ = res.value();
    hiddenMassiveCapacity_ = static_cast<u32>(std::min<u64>(capacity, 0xFFFFFFFFull));
    return Status::ok();
}

Status VisibilityBufferPipeline::ensureHizTexture(Extent2D viewport) {
    if (hizTex_.valid() && hizExtent_ == viewport) {
        return Status::ok();
    }
    if (hizTex_.valid()) {
        // GPU-safe deferred destruction: in-flight frames may still sample the old pyramid
        device_->retireTexture(hizTex_);
        hizTex_ = {};
    }

    hizExtent_ = viewport;
    hizMipCount_ = computeMipCount(viewport);
    hizHistoryValid_ = false;
    hizPendingValid_ = false;

    rhi::TextureDesc td{};
    td.extent = {viewport.width, viewport.height, 1u};
    td.mipLevels = hizMipCount_;
    td.format = rhi::Format::R32_FLOAT;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage |
               rhi::TextureUsage::TransferDst;
    td.debugName = "Cyveyl.HiZPyramid";

    auto res = device_->createTexture(td);
    if (!res) {
        return res.status();
    }
    hizTex_ = res.value();
    return Status::ok();
}

Result<graph::RgTextureHandle> VisibilityBufferPipeline::prepareHizForGraph(
    graph::RenderGraph& rg, Extent2D viewport) {
    if (device_ == nullptr) {
        return Result<graph::RgTextureHandle>::error(StatusCode::InvalidArgument,
                                                     "VisibilityBufferPipeline is not initialized");
    }
    Status st = ensureHizTexture(viewport);
    if (!st.isOk()) {
        return Result<graph::RgTextureHandle>::error(st.code, st.message);
    }
    rhi::TextureDesc hizDesc{};
    hizDesc.extent = {viewport.width, viewport.height, 1u};
    hizDesc.mipLevels = hizMipCount_;
    hizDesc.format = rhi::Format::R32_FLOAT;
    hizDesc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    return rg.importTexture(
        "HiZPyramid", hizTex_, hizDesc,
        hizHistoryValid_ ? rhi::TextureLayout::ShaderReadOnly : rhi::TextureLayout::Undefined,
        rhi::TextureLayout::ShaderReadOnly);
}

Status VisibilityBufferPipeline::addPasses(graph::RenderGraph& rg, const scene::GpuScene& scene,
                                           Extent2D viewport,
                                           const VisibilityBufferSettings& settings,
                                           VisibilityPassOutputs& out) {
    Status st = addCullAndRasterPasses(rg, scene, viewport, settings, out);
    if (!st.isOk()) {
        return st;
    }
    return addHizBuildPasses(rg, scene, viewport, settings, out);
}

Status VisibilityBufferPipeline::addCullAndRasterPasses(graph::RenderGraph& rg,
                                                        const scene::GpuScene& scene,
                                                        Extent2D viewport,
                                                        const VisibilityBufferSettings& settings,
                                                        VisibilityPassOutputs& out) {
    if (device_ == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "VisibilityBufferPipeline is not initialized");
    }
    if (scene.gpuBuffers().lodChunkCount > 0u && !settings.clusterTasks.valid()) {
        return Status::error(StatusCode::InvalidArgument,
                             "the levels of detail of this scene are chosen by a pass of the Renderer "
                             "(GpuScene::setMeshDetailPixels)");
    }
    Status st = ensureHizTexture(viewport);
    if (!st.isOk()) {
        return st;
    }

    const u32 slot = std::min(settings.frameSlot, kMaxFrameSlots - 1u);
    const bool useMesh = settings.preferMeshShaders && meshVisPipeline_.valid();
    out.usedMeshShaders = useMesh;

    rhi::TextureDesc visDesc{};
    visDesc.extent = {viewport.width, viewport.height, 1u};
    visDesc.format = rhi::Format::R32_UINT;
    visDesc.usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Sampled |
                    rhi::TextureUsage::TransferSrc;
    out.visBuffer = rg.createTexture("VisibilityBuffer", visDesc);

    rhi::TextureDesc depthDesc{};
    depthDesc.extent = {viewport.width, viewport.height, 1u};
    depthDesc.format = rhi::Format::D32_FLOAT;
    depthDesc.usage = rhi::TextureUsage::DepthStencilAttachment | rhi::TextureUsage::Sampled |
                      rhi::TextureUsage::TransferSrc;
    out.depthBuffer = rg.createTexture("DepthReversedZ", depthDesc);

    if (settings.preImportedHiz.valid()) {
        out.hizPyramid = settings.preImportedHiz;
    } else {
        rhi::TextureDesc hizDesc{};
        hizDesc.extent = {viewport.width, viewport.height, 1u};
        hizDesc.mipLevels = hizMipCount_;
        hizDesc.format = rhi::Format::R32_FLOAT;
        hizDesc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
        out.hizPyramid = rg.importTexture(
            "HiZPyramid", hizTex_, hizDesc,
            hizHistoryValid_ ? rhi::TextureLayout::ShaderReadOnly : rhi::TextureLayout::Undefined,
            rhi::TextureLayout::ShaderReadOnly);
    }

    rhi::BufferDesc dummyDesc{};
    out.visibleClusters = rg.importBuffer("VisibleClusters", visibleClustersBuf_, dummyDesc);
    out.visibleCount = rg.importBuffer("VisibleCount", visibleCountBuf_, dummyDesc);
    const auto rgDrawArgs = rg.importBuffer("IndirectDrawArgs", indirectDrawArgsBuf_, dummyDesc);
    out.indirectDrawArgs = rgDrawArgs;
    const auto rgMeshArgs = rg.importBuffer("IndirectMeshArgs", indirectMeshArgsBuf_, dummyDesc);
    out.meshArgs = rgMeshArgs;
    const auto rgMassiveStats =
        rg.importBuffer("MassiveInstancingStats", massiveStatsBuf_, dummyDesc);
    out.massiveStats = rgMassiveStats;
    const bool hasMassiveInstancing =
        (scene.massiveBatchCount() > 0u) && massiveCullPipeline_.valid() &&
        scene.instancesBuffer().valid();
    graph::RgBufferHandle rgInstances{};
    if (hasMassiveInstancing) {
        rgInstances = rg.importBuffer("SceneInstances", scene.instancesBuffer(), dummyDesc);
    }
    out.instances = rgInstances;

    const auto sceneBufs = scene.gpuBuffers();
    const bool useHizThisFrame = settings.enableHizOcclusionCull && hizHistoryValid_;
    bool retestMassive = hasMassiveInstancing && massiveRetestPipeline_.valid();
    const bool useTwoPass = settings.enableTwoPassHizCulling && useHizThisFrame &&
                            cullPass1Pipeline_.valid() && cullPass2Pipeline_.valid() &&
                            (sceneBufs.totalClusterTasks > 0u || retestMassive);
    retestMassive = retestMassive && useTwoPass;
    out.usedHizThisFrame = useHizThisFrame;
    out.usedTwoPass = useTwoPass;
    if (useTwoPass) {
        st = ensureOccludedCapacity(sceneBufs.totalClusterTasks);
        if (!st.isOk()) {
            return st;
        }
    }
    out.hiddenMassive = {};
    if (retestMassive) {
        st = ensureHiddenMassiveCapacity(sceneBufs.massiveTotalInstances);
        if (!st.isOk()) {
            return st;
        }
        out.hiddenMassive = rg.importBuffer("TwoPassHiddenMassive", hiddenMassiveBuf_, dummyDesc);
    }
    const auto rgHiddenMassive = out.hiddenMassive;
    out.occludedTasks = rg.importBuffer("TwoPassOccludedTasks", occludedTasksBuf_, dummyDesc);
    out.occludedCount = rg.importBuffer("TwoPassOccludedCount", occludedCountBuf_, dummyDesc);
    out.pass2DrawArgs = rg.importBuffer("TwoPassDrawArgs", pass2DrawArgsBuf_, dummyDesc);
    out.pass2Stats = rg.importBuffer("TwoPassCullStats", pass2StatsBuf_, dummyDesc);
    const auto rgOccludedTasks = out.occludedTasks;
    const auto rgOccludedCount = out.occludedCount;
    const auto rgPass2Stats = out.pass2Stats;

    // Pass 1: Clear indirect counters (two-pass stats always cleared so telemetry never goes stale)
    rg.addPass(
        "ClearClusterCounters", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.writeBuffer(out.visibleCount, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
            b.writeBuffer(rgMeshArgs, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
            b.writeBuffer(rgMassiveStats, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
            b.writeBuffer(rgPass2Stats, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
            if (useTwoPass) {
                b.writeBuffer(rgOccludedCount, rhi::PipelineStage::Transfer,
                              rhi::AccessFlags::TransferWrite);
            }
            if (rgHiddenMassive.valid()) {
                b.writeBuffer(rgHiddenMassive, rhi::PipelineStage::Transfer,
                              rhi::AccessFlags::TransferWrite);
            }
        },
        [visCnt = out.visibleCount, rgMeshArgs, rgMassiveStats, useTwoPass, rgOccludedCount,
         rgHiddenMassive, rgPass2Stats](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            cmd.fillBuffer(ctx.buffer(visCnt), 0ull, 16ull, 0u);
            cmd.fillBuffer(ctx.buffer(rgMeshArgs), 0ull, 16ull, 0u);
            cmd.fillBuffer(ctx.buffer(rgMassiveStats), 0ull, 32ull, 0u);
            cmd.fillBuffer(ctx.buffer(rgPass2Stats), 0ull, 16ull, 0u);
            if (useTwoPass) {
                // Candidate count and group count X = 0, group counts Y = Z = 1
                cmd.fillBuffer(ctx.buffer(rgOccludedCount), 0ull, 8ull, 0u);
                cmd.fillBuffer(ctx.buffer(rgOccludedCount), 8ull, 8ull, 1u);
            }
            if (rgHiddenMassive.valid()) {
                cmd.fillBuffer(ctx.buffer(rgHiddenMassive), 0ull, 8ull, 0u);
                cmd.fillBuffer(ctx.buffer(rgHiddenMassive), 8ull, 8ull, 1u);
            }
        });

    // Pass 2: GPU Cluster Culling (Frustum + Normal Cone + optional Hi-Z / Two-Pass Pass 1)
    rg.addPass(
        useTwoPass ? "ClusterCull_Pass1" : "ClusterCull", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            if (settings.clusterTasks.valid()) {
                b.readBuffer(settings.clusterTasks, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
            }
            if (useHizThisFrame) {
                b.readSampledTexture(out.hizPyramid, rhi::PipelineStage::ComputeShader);
            }
            b.writeBuffer(out.visibleClusters, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
            b.writeBuffer(out.visibleCount, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            b.writeBuffer(rgDrawArgs, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
            b.writeBuffer(rgMeshArgs, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            if (useTwoPass) {
                b.writeBuffer(rgOccludedTasks, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgOccludedCount, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgPass2Stats, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            }
        },
        [this, sceneBufs, settings, useHizThisFrame, useTwoPass,
         slot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
            if (sceneBufs.totalClusterTasks == 0u) {
                return;
            }
            u32 flags = 0u;
            if (settings.enableFrustumCull) {
                flags |= 1u;
            }
            if (settings.enableNormalConeCull) {
                flags |= 2u;
            }
            if (useHizThisFrame) {
                flags |= 4u;
            }

            if (useTwoPass) {
                TwoPassCullParamsGpu tp{};
                tp.cameraAddr = sceneBufs.cameraAddr;
                tp.meshesAddr = sceneBufs.meshesAddr;
                tp.instancesAddr = sceneBufs.instancesAddr;
                tp.tasksAddr = sceneBufs.clusterTasksAddr;
                tp.outVisibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
                tp.outDrawArgsAddr = device_->getBufferDeviceAddress(indirectDrawArgsBuf_);
                tp.outMeshArgsAddr = device_->getBufferDeviceAddress(indirectMeshArgsBuf_);
                tp.outVisibleCountAddr = device_->getBufferDeviceAddress(visibleCountBuf_);
                tp.occludedTaskIndicesAddr = device_->getBufferDeviceAddress(occludedTasksBuf_);
                tp.occludedCountAddr = device_->getBufferDeviceAddress(occludedCountBuf_);
                tp.pass2StatsAddr = device_->getBufferDeviceAddress(pass2StatsBuf_);
                tp.outAllDrawArgsAddr = 0ull;
                // Every task is tested: only the visible-cluster OUTPUT is bounded by maxClusters_
                const StridedDispatch disp =
                    stridedDispatch(sceneBufs.totalClusterTasks, maxCullGroups_);
                tp.taskCount = sceneBufs.totalClusterTasks;
                tp.maxClusters = maxClusters_;
                tp.hizSampledIndex = device_->textureInfo(hizTex_).value().bindlessSampledIndex;
                tp.hizSamplerIndex = device_->getSamplerBindlessIndex(hizSampler_);
                tp.cullFlags = flags;
                tp.taskStride = disp.stride;
                tp.maxOccludedTasks = occludedCapacity_;
                tp.meshGridWidth = meshGridWidth_;
                tp.retestMaxGroups = stridedDispatch(0xFFFFFFFFu, maxCullGroups_).groups;
                const Status upSt =
                    device_->uploadBuffer(twoPassParamsPass1Buf_[slot], &tp, sizeof(tp));
                if (!upSt.isOk()) {
                    cyveyl::detail::log(LogLevel::Error,
                                        "VisibilityBufferPipeline: two-pass culling parameters "
                                        "upload failed (%s), cluster culling skipped this frame",
                                        upSt.message.c_str());
                    return;
                }
                TwoPassCullPushGpu push{
                    device_->getBufferDeviceAddress(twoPassParamsPass1Buf_[slot])};
                cmd.bindComputePipeline(cullPass1Pipeline_);
                cmd.pushConstants(push);
                cmd.dispatch(disp.groups, 1u, 1u);
                return;
            }

            ClusterCullPushConstants pc{};
            pc.cameraAddr = sceneBufs.cameraAddr;
            pc.meshesAddr = sceneBufs.meshesAddr;
            pc.instancesAddr = sceneBufs.instancesAddr;
            pc.tasksAddr = sceneBufs.clusterTasksAddr;
            pc.outVisibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
            pc.outDrawArgsAddr = device_->getBufferDeviceAddress(indirectDrawArgsBuf_);
            pc.outMeshArgsAddr = device_->getBufferDeviceAddress(indirectMeshArgsBuf_);
            pc.outVisibleCountAddr = device_->getBufferDeviceAddress(visibleCountBuf_);
            // Every task is tested: only the visible-cluster OUTPUT is bounded by maxClusters_
            const StridedDispatch disp =
                stridedDispatch(sceneBufs.totalClusterTasks, maxCullGroups_);
            pc.taskCount = sceneBufs.totalClusterTasks;
            pc.hizSampledIndex =
                useHizThisFrame ? device_->textureInfo(hizTex_).value().bindlessSampledIndex
                                : kInvalidBindlessIndex;
            pc.hizSamplerIndex = device_->getSamplerBindlessIndex(hizSampler_);
            pc.cullFlags = flags;
            pc.taskStride = disp.stride;
            pc.maxClusters = maxClusters_;
            pc.meshGridWidth = meshGridWidth_;

            cmd.bindComputePipeline(cullPipeline_);
            cmd.pushConstants(pc);
            cmd.dispatch(disp.groups, 1u, 1u);
        });

    // Pass 2b: Massive GPU Indirect Instance Culling (100k+ instances culled 100% on GPU!)
    if (hasMassiveInstancing) {
        // Reused member storage (no per-frame heap allocation once warmed up). Read by the
        // execute callback during this frame's executeMultiQueue(), before the next addPasses().
        massiveBatchCounts_.clear();
        for (u32 bi = 0u; bi < scene.massiveBatchCount(); ++bi) {
            massiveBatchCounts_.push_back(scene.massiveBatchInstanceCount(bi));
        }

        rg.addPass(
            "MassiveInstanceCull_Gpu", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                if (useHizThisFrame) {
                    b.readSampledTexture(out.hizPyramid, rhi::PipelineStage::ComputeShader);
                }
                b.writeBuffer(rgInstances, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(out.visibleClusters, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(out.visibleCount, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgDrawArgs, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgMeshArgs, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgMassiveStats, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                if (rgHiddenMassive.valid()) {
                    b.writeBuffer(rgHiddenMassive, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                }
            },
            [this, sceneBufs, settings, useHizThisFrame,
             retestMassive](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                u32 flags = 0u;
                if (settings.enableFrustumCull) flags |= 1u;
                if (settings.enableNormalConeCull) flags |= 2u;
                if (useHizThisFrame) flags |= 4u;

                cmd.bindComputePipeline(massiveCullPipeline_);
                for (u32 bi = 0u; bi < static_cast<u32>(massiveBatchCounts_.size()); ++bi) {
                    const u32 instCount = massiveBatchCounts_[bi];
                    if (instCount == 0u) {
                        continue;
                    }
                    MassiveCullPushConstants mpc{};
                    mpc.cameraAddr = sceneBufs.cameraAddr;
                    mpc.meshesAddr = sceneBufs.meshesAddr;
                    mpc.batchAddr = sceneBufs.massiveBatchesAddr +
                                    static_cast<u64>(bi) * sizeof(scene::GpuMassiveBatchHeader);
                    mpc.outInstancesAddr = sceneBufs.instancesAddr;
                    mpc.outVisibleClustersAddr =
                        device_->getBufferDeviceAddress(visibleClustersBuf_);
                    mpc.outDrawArgsAddr = device_->getBufferDeviceAddress(indirectDrawArgsBuf_);
                    mpc.outMeshArgsAddr = device_->getBufferDeviceAddress(indirectMeshArgsBuf_);
                    mpc.outVisibleClusterCountAddr =
                        device_->getBufferDeviceAddress(visibleCountBuf_);
                    mpc.outMassiveStatsAddr = device_->getBufferDeviceAddress(massiveStatsBuf_);
                    mpc.baseInstanceOffset = sceneBufs.massiveBaseInstanceOffset;
                    mpc.maxMassiveVisibleInstances = sceneBufs.maxMassiveVisibleInstances;
                    mpc.maxVisibleClusters = maxClusters_;
                    mpc.hizSampledIndex =
                        useHizThisFrame ? device_->textureInfo(hizTex_).value().bindlessSampledIndex
                                        : kInvalidBindlessIndex;
                    mpc.hizSamplerIndex = device_->getSamplerBindlessIndex(hizSampler_);
                    mpc.cullFlags = flags;
                    mpc.meshGridWidth = meshGridWidth_;
                    if (retestMassive) {
                        mpc.hiddenAddr = device_->getBufferDeviceAddress(hiddenMassiveBuf_);
                        mpc.batchIndex = bi;
                        mpc.retestMaxGroups = stridedDispatch(0xFFFFFFFFu, maxCullGroups_).groups;
                    }
                    // One dispatch per maxComputeWorkGroupCount slice of the batch
                    const u32 maxThreads = stridedDispatch(0xFFFFFFFFu, maxCullGroups_).stride;
                    for (u32 first = 0u; first < instCount;) {
                        const u32 count = std::min(instCount - first, maxThreads);
                        mpc.firstInstance = first;
                        cmd.pushConstants(mpc);
                        cmd.dispatch(stridedDispatch(count, maxCullGroups_).groups, 1u, 1u);
                        first += count;
                    }
                }
            });
    }

    // Pass 3: Visibility Buffer Rasterization (VK_EXT_mesh_shader or Compute/Indirect fallback)
    // The clusters without alpha test first, with a fragment shader that reads nothing and never
    // discards; then the tested ones, hidden by them.
    const rhi::PipelineHandle testedPipeline = useMesh ? meshVisPipeline_ : indirectVisPipeline_;
    const rhi::PipelineHandle plainPipeline =
        useMesh ? plainMeshVisPipeline_ : plainIndirectVisPipeline_;
    const bool anyTested = scene.hasAlphaTestedMaterials();
    const bool byClass =
        anyTested || (settings.passMode == 1u && scene.hasTranslucentMaterials());
    ClusterDraws classDraws{};
    if (byClass && plainPipeline.valid()) {
        classDraws = addClassDrawsPass(rg, scene, out, settings.passMode, kDrawPlain,
                                       anyTested ? kDrawTested : kDrawAll);
    }
    const bool plainFirst = plainPipeline.valid() && (!byClass || classDraws.draws.valid());
    rg.addPass(
        useMesh ? "VisibilityBuffer_MeshShader" : "VisibilityBuffer_Indirect",
        rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            const auto shaderStage =
                useMesh ? rhi::PipelineStage::MeshShader : rhi::PipelineStage::VertexShader;
            if (hasMassiveInstancing) {
                b.readBuffer(rgInstances, shaderStage, rhi::AccessFlags::ShaderRead);
            }
            b.readBuffer(out.visibleClusters, shaderStage, rhi::AccessFlags::ShaderRead);
            b.readBuffer(out.visibleCount, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            if (useMesh) {
                // The mesh shader reads the count to skip the padding groups of its grid
                b.readBuffer(out.visibleCount, shaderStage, rhi::AccessFlags::ShaderRead);
            }
            b.readBuffer(rgDrawArgs, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            b.readBuffer(rgMeshArgs, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            if (classDraws.draws.valid()) {
                b.readBuffer(classDraws.draws, rhi::PipelineStage::DrawIndirect,
                             rhi::AccessFlags::IndirectCommandRead);
                b.readBuffer(classDraws.counts, rhi::PipelineStage::DrawIndirect,
                             rhi::AccessFlags::IndirectCommandRead);
                if (useMesh) {
                    b.readBuffer(classDraws.draws, shaderStage, rhi::AccessFlags::ShaderRead);
                    b.readBuffer(classDraws.counts, shaderStage, rhi::AccessFlags::ShaderRead);
                }
            }
            b.writeColorAttachment(out.visBuffer);
            b.writeDepthAttachment(out.depthBuffer);
        },
        [this, sceneBufs, viewport, useMesh, passMode = settings.passMode, testedPipeline,
         plainPipeline, plainFirst, anyTested, classDraws, visHandle = out.visBuffer,
         depthHandle = out.depthBuffer](const graph::RenderGraphContext& ctx,
                                        rhi::CommandList& cmd) {
            rhi::RenderingAttachment colorAtt{};
            colorAtt.texture = ctx.texture(visHandle);
            colorAtt.layout = rhi::TextureLayout::ColorAttachment;
            colorAtt.loadOp = rhi::LoadOp::Clear;
            colorAtt.storeOp = rhi::StoreOp::Store;
            colorAtt.clearColor = {{0.0f, 0.0f, 0.0f, 0.0f}};

            rhi::RenderingAttachment depthAtt{};
            depthAtt.texture = ctx.texture(depthHandle);
            depthAtt.layout = rhi::TextureLayout::DepthStencilAttachment;
            depthAtt.loadOp = rhi::LoadOp::Clear;
            depthAtt.storeOp = rhi::StoreOp::Store;
            depthAtt.clearDepthStencil = {0.0f, 0u}; // Reversed-Z far = 0.0

            rhi::RenderingInfo ri{};
            ri.renderArea = {{0, 0}, viewport};
            ri.colorAttachments = {colorAtt};
            ri.hasDepthAttachment = true;
            ri.depthAttachment = depthAtt;

            cmd.beginRendering(ri);
            cmd.setViewport(Viewport{0.0f, 0.0f, static_cast<f32>(viewport.width),
                                     static_cast<f32>(viewport.height), 0.0f, 1.0f});
            cmd.setScissor(Rect2D{{0, 0}, viewport});

            VisBufferPushConstants pc{};
            pc.cameraAddr = sceneBufs.cameraAddr;
            pc.meshesAddr = sceneBufs.meshesAddr;
            pc.instancesAddr = sceneBufs.instancesAddr;
            pc.visibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
            pc.materialsAddr = sceneBufs.materialsAddr;
            pc.passMode = passMode;
            pc.visibleCountAddr = device_->getBufferDeviceAddress(visibleCountBuf_);
            pc.meshGridWidth = meshGridWidth_;

            cmd.bindGraphicsPipeline(plainFirst ? plainPipeline : testedPipeline);
            drawClusters(ctx, cmd, pc, classDraws, 0u, useMesh);
            if (plainFirst && anyTested) {
                cmd.bindGraphicsPipeline(testedPipeline);
                drawClusters(ctx, cmd, pc, classDraws, 1u, useMesh);
            }

            cmd.endRendering();
        });

    out.rasterRecorded = true;
    return Status::ok();
}

Status VisibilityBufferPipeline::addHizBuildPasses(graph::RenderGraph& rg,
                                                   const scene::GpuScene& scene,
                                                   Extent2D viewport,
                                                   const VisibilityBufferSettings& settings,
                                                   VisibilityPassOutputs& out) {
    if (device_ == nullptr || !out.rasterRecorded) {
        return Status::error(StatusCode::InvalidArgument,
                             "addHizBuildPasses requires a prior addCullAndRasterPasses");
    }
    const u32 slot = std::min(settings.frameSlot, kMaxFrameSlots - 1u);
    const auto sceneBufs = scene.gpuBuffers();
    const bool useTwoPass = out.usedTwoPass;
    const auto rgDrawArgs = out.indirectDrawArgs;
    const auto rgMeshArgs = out.meshArgs;
    const auto rgOccludedTasks = out.occludedTasks;
    const auto rgOccludedCount = out.occludedCount;
    const auto rgPass2DrawArgs = out.pass2DrawArgs;
    const auto rgPass2Stats = out.pass2Stats;

    // Pass 4: Build Hi-Z Pyramid from Reversed-Z Depth Buffer (feeds next frame / 2-pass Hi-Z)
    // Runs on dedicated AsyncCompute queue when multi-queue execution is enabled.
    const rhi::QueueType hizQueue =
        (!useTwoPass && settings.enableAsyncComputeHiz &&
         device_->capabilities().hasDedicatedComputeQueue)
            ? rhi::QueueType::AsyncCompute
            : rhi::QueueType::Graphics;
    rg.addPass(
        "BuildHiZPyramid", hizQueue,
        [&](graph::PassBuilder& b) {
            b.readTexture(out.depthBuffer, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderRead, rhi::TextureLayout::DepthStencilReadOnly);
            b.writeStorageTexture(out.hizPyramid, rhi::PipelineStage::ComputeShader);
        },
        [this, viewport, depthHandle = out.depthBuffer,
         hizHandle = out.hizPyramid](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            const auto depthInfo = device_->textureInfo(ctx.texture(depthHandle)).value();
            const auto hizInfo = device_->textureInfo(ctx.texture(hizHandle)).value();

            cmd.bindComputePipeline(hizPipeline_);

            // Mip 0: copy Reversed-Z depth -> Hi-Z mip 0
            HizDownsamplePushConstants pc0{};
            pc0.srcSampledIndex = depthInfo.bindlessSampledIndex;
            pc0.dstStorageIndex = hizInfo.bindlessMipStorageIndices[0];
            pc0.srcWidth = viewport.width;
            pc0.srcHeight = viewport.height;
            pc0.dstWidth = viewport.width;
            pc0.dstHeight = viewport.height;
            pc0.srcMip = 0u;
            cmd.pushConstants(pc0);
            cmd.dispatch((viewport.width + 7u) / 8u, (viewport.height + 7u) / 8u, 1u);

            // Downsample mip i-1 -> mip i with per-mip Sync2 layout barriers. Odd source
            // dimensions use a conservative 3-texel footprint in the shader (no dropped edge).
            u32 srcW = viewport.width;
            u32 srcH = viewport.height;
            for (u32 mip = 1u; mip < hizMipCount_; ++mip) {
                const u32 dstW = std::max(1u, srcW >> 1u);
                const u32 dstH = std::max(1u, srcH >> 1u);

                // Transition previous mip (mip - 1) from General -> ShaderReadOnly for sampling
                rhi::BarrierBatch b{};
                rhi::TextureBarrierDesc tb{};
                tb.texture = ctx.texture(hizHandle);
                tb.srcStage = rhi::PipelineStage::ComputeShader;
                tb.srcAccess = rhi::AccessFlags::ShaderWrite;
                tb.dstStage = rhi::PipelineStage::ComputeShader;
                tb.dstAccess = rhi::AccessFlags::ShaderRead;
                tb.oldLayout = rhi::TextureLayout::General;
                tb.newLayout = rhi::TextureLayout::ShaderReadOnly;
                tb.baseMipLevel = mip - 1u;
                tb.mipLevelCount = 1u;
                b.textureBarriers.push_back(tb);
                cmd.pipelineBarrier(b);

                HizDownsamplePushConstants pc{};
                pc.srcSampledIndex = hizInfo.bindlessSampledIndex;
                pc.dstStorageIndex = hizInfo.bindlessMipStorageIndices[mip];
                pc.srcWidth = srcW;
                pc.srcHeight = srcH;
                pc.dstWidth = dstW;
                pc.dstHeight = dstH;
                pc.srcMip = mip - 1u;
                cmd.pushConstants(pc);
                cmd.dispatch((dstW + 7u) / 8u, (dstH + 7u) / 8u, 1u);

                srcW = dstW;
                srcH = dstH;
            }

            // Bring all lower mips [0 .. hizMipCount_ - 2] back to General so the RenderGraph's
            // uniform per-resource state tracking (General -> ShaderReadOnly epilogue) matches 100%!
            if (hizMipCount_ > 1u) {
                rhi::BarrierBatch b{};
                rhi::TextureBarrierDesc tb{};
                tb.texture = ctx.texture(hizHandle);
                tb.srcStage = rhi::PipelineStage::ComputeShader;
                tb.srcAccess = rhi::AccessFlags::ShaderRead;
                tb.dstStage = rhi::PipelineStage::ComputeShader;
                tb.dstAccess = rhi::AccessFlags::ShaderWrite;
                tb.oldLayout = rhi::TextureLayout::ShaderReadOnly;
                tb.newLayout = rhi::TextureLayout::General;
                tb.baseMipLevel = 0u;
                tb.mipLevelCount = hizMipCount_ - 1u;
                b.textureBarriers.push_back(tb);
                cmd.pipelineBarrier(b);
            }
        });

    if (useTwoPass) {
        // Pass 5: Exact Intra-Frame Two-Pass Hi-Z Re-Test (rescues false negatives from Hi-Z N-1!)
        // Rescued clusters are appended to visibleClusters/visibleCount AND their draw command is
        // written both to the compact Pass-2 list and to the global IndirectDrawArgs array, so
        // later drawIndirectCount(indirectDrawArgs, visibleCount) consumers (WBOIT, translucent
        // VisibilityBuffer) see every visible cluster with up-to-date arguments.
        rg.addPass(
            "ClusterCull_Pass2_Retest", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(out.hizPyramid, rhi::PipelineStage::ComputeShader);
                b.readBuffer(rgOccludedTasks, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.readBuffer(rgOccludedCount, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.readBuffer(rgOccludedCount, rhi::PipelineStage::DrawIndirect,
                             rhi::AccessFlags::IndirectCommandRead);
                b.writeBuffer(out.visibleClusters, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                b.writeBuffer(out.visibleCount, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgPass2DrawArgs, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgDrawArgs, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgMeshArgs, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgPass2Stats, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                if (settings.clusterTasks.valid()) {
                    b.readBuffer(settings.clusterTasks, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                }
                if (out.hiddenMassive.valid()) {
                    b.readBuffer(out.hiddenMassive, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.readBuffer(out.hiddenMassive, rhi::PipelineStage::DrawIndirect,
                                 rhi::AccessFlags::IndirectCommandRead);
                    b.writeBuffer(out.instances, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                    b.writeBuffer(out.massiveStats, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                }
            },
            [this, sceneBufs, slot, retestMassive = out.hiddenMassive.valid(),
             coneCull = settings.enableNormalConeCull](const graph::RenderGraphContext&,
                                                       rhi::CommandList& cmd) {
                // The two re-tests share counters only through atomics: no barrier between them
                if (retestMassive) {
                    MassiveRetestPushConstants mpc{};
                    mpc.cameraAddr = sceneBufs.cameraAddr;
                    mpc.meshesAddr = sceneBufs.meshesAddr;
                    mpc.batchesAddr = sceneBufs.massiveBatchesAddr;
                    mpc.hiddenAddr = device_->getBufferDeviceAddress(hiddenMassiveBuf_);
                    mpc.outInstancesAddr = sceneBufs.instancesAddr;
                    mpc.outVisibleClustersAddr =
                        device_->getBufferDeviceAddress(visibleClustersBuf_);
                    mpc.outDrawArgsAddr = device_->getBufferDeviceAddress(pass2DrawArgsBuf_);
                    mpc.outAllDrawArgsAddr = device_->getBufferDeviceAddress(indirectDrawArgsBuf_);
                    mpc.outMeshArgsAddr = device_->getBufferDeviceAddress(indirectMeshArgsBuf_);
                    mpc.outVisibleClusterCountAddr =
                        device_->getBufferDeviceAddress(visibleCountBuf_);
                    mpc.outMassiveStatsAddr = device_->getBufferDeviceAddress(massiveStatsBuf_);
                    mpc.pass2StatsAddr = device_->getBufferDeviceAddress(pass2StatsBuf_);
                    mpc.baseInstanceOffset = sceneBufs.massiveBaseInstanceOffset;
                    mpc.maxMassiveVisibleInstances = sceneBufs.maxMassiveVisibleInstances;
                    mpc.maxVisibleClusters = maxClusters_;
                    mpc.hizSampledIndex =
                        device_->textureInfo(hizTex_).value().bindlessSampledIndex;
                    mpc.hizSamplerIndex = device_->getSamplerBindlessIndex(hizSampler_);
                    mpc.cullFlags = coneCull ? 2u : 0u;
                    mpc.retestMaxGroups = stridedDispatch(0xFFFFFFFFu, maxCullGroups_).groups;
                    mpc.meshGridWidth = meshGridWidth_;
                    cmd.bindComputePipeline(massiveRetestPipeline_);
                    cmd.pushConstants(mpc);
                    cmd.dispatchIndirect(hiddenMassiveBuf_, 4ull);
                }
                if (sceneBufs.totalClusterTasks == 0u) {
                    return;
                }
                TwoPassCullParamsGpu tp{};
                tp.cameraAddr = sceneBufs.cameraAddr;
                tp.meshesAddr = sceneBufs.meshesAddr;
                tp.instancesAddr = sceneBufs.instancesAddr;
                tp.tasksAddr = sceneBufs.clusterTasksAddr;
                tp.outVisibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
                tp.outDrawArgsAddr = device_->getBufferDeviceAddress(pass2DrawArgsBuf_);
                tp.outMeshArgsAddr = device_->getBufferDeviceAddress(indirectMeshArgsBuf_);
                tp.outVisibleCountAddr = device_->getBufferDeviceAddress(visibleCountBuf_);
                tp.occludedTaskIndicesAddr = device_->getBufferDeviceAddress(occludedTasksBuf_);
                tp.occludedCountAddr = device_->getBufferDeviceAddress(occludedCountBuf_);
                tp.pass2StatsAddr = device_->getBufferDeviceAddress(pass2StatsBuf_);
                tp.outAllDrawArgsAddr = device_->getBufferDeviceAddress(indirectDrawArgsBuf_);
                tp.taskCount = sceneBufs.totalClusterTasks;
                tp.maxClusters = maxClusters_;
                tp.hizSampledIndex = device_->textureInfo(hizTex_).value().bindlessSampledIndex;
                tp.hizSamplerIndex = device_->getSamplerBindlessIndex(hizSampler_);
                tp.cullFlags = 7u;
                // The group count comes from pass 1 (never above retestMaxGroups): the kernel
                // strides over the candidates beyond that many threads.
                const StridedDispatch maxDisp = stridedDispatch(0xFFFFFFFFu, maxCullGroups_);
                tp.taskStride = maxDisp.stride;
                tp.maxOccludedTasks = occludedCapacity_;
                tp.meshGridWidth = meshGridWidth_;
                tp.retestMaxGroups = maxDisp.groups;
                const Status upSt =
                    device_->uploadBuffer(twoPassParamsPass2Buf_[slot], &tp, sizeof(tp));
                if (!upSt.isOk()) {
                    cyveyl::detail::log(LogLevel::Error,
                                        "VisibilityBufferPipeline: two-pass re-test parameters "
                                        "upload failed (%s), re-test skipped this frame",
                                        upSt.message.c_str());
                    return;
                }
                TwoPassCullPushGpu push{
                    device_->getBufferDeviceAddress(twoPassParamsPass2Buf_[slot])};
                cmd.bindComputePipeline(cullPass2Pipeline_);
                cmd.pushConstants(push);
                // Only the Hi-Z candidates of pass 1 are dispatched
                cmd.dispatchIndirect(occludedCountBuf_, 4ull);
            });

        // Pass 6: Rasterize Pass-2 Rescued Clusters into the same VisibilityBuffer (LoadOp::Load!)
        rg.addPass(
            "VisibilityBuffer_Pass2_Rescued", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                if (out.hiddenMassive.valid()) {
                    b.readBuffer(out.instances, rhi::PipelineStage::VertexShader,
                                 rhi::AccessFlags::ShaderRead);
                }
                b.readBuffer(out.visibleClusters, rhi::PipelineStage::VertexShader,
                             rhi::AccessFlags::ShaderRead);
                b.readBuffer(rgPass2DrawArgs, rhi::PipelineStage::DrawIndirect,
                             rhi::AccessFlags::IndirectCommandRead);
                b.readBuffer(rgPass2Stats, rhi::PipelineStage::DrawIndirect,
                             rhi::AccessFlags::IndirectCommandRead);
                b.readWriteColorAttachment(out.visBuffer);
                b.writeDepthAttachment(out.depthBuffer);
            },
            [this, sceneBufs, viewport, passMode = settings.passMode,
             // Few clusters: not sorted
             pipeline = (plainIndirectVisPipeline_.valid() && !scene.hasAlphaTestedMaterials() &&
                         !(settings.passMode == 1u && scene.hasTranslucentMaterials()))
                            ? plainIndirectVisPipeline_
                            : indirectVisPipeline_,
             visHandle = out.visBuffer,
             depthHandle = out.depthBuffer](const graph::RenderGraphContext& ctx,
                                            rhi::CommandList& cmd) {
                rhi::RenderingAttachment colorAtt{};
                colorAtt.texture = ctx.texture(visHandle);
                colorAtt.layout = rhi::TextureLayout::ColorAttachment;
                colorAtt.loadOp = rhi::LoadOp::Load;
                colorAtt.storeOp = rhi::StoreOp::Store;

                rhi::RenderingAttachment depthAtt{};
                depthAtt.texture = ctx.texture(depthHandle);
                depthAtt.layout = rhi::TextureLayout::DepthStencilAttachment;
                depthAtt.loadOp = rhi::LoadOp::Load;
                depthAtt.storeOp = rhi::StoreOp::Store;

                rhi::RenderingInfo ri{};
                ri.renderArea = {{0, 0}, viewport};
                ri.colorAttachments = {colorAtt};
                ri.hasDepthAttachment = true;
                ri.depthAttachment = depthAtt;

                cmd.beginRendering(ri);
                cmd.setViewport(Viewport{0.0f, 0.0f, static_cast<f32>(viewport.width),
                                         static_cast<f32>(viewport.height), 0.0f, 1.0f});
                cmd.setScissor(Rect2D{{0, 0}, viewport});

                VisBufferPushConstants pc{};
                pc.cameraAddr = sceneBufs.cameraAddr;
                pc.meshesAddr = sceneBufs.meshesAddr;
                pc.instancesAddr = sceneBufs.instancesAddr;
                pc.visibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
                pc.materialsAddr = sceneBufs.materialsAddr;
                pc.passMode = passMode;

                cmd.bindGraphicsPipeline(pipeline);
                cmd.pushConstants(pc);
                // pass2StatsBuf_[2] at byte offset 8 holds exact rescued draw count!
                cmd.drawIndirectCount(pass2DrawArgsBuf_, 0ull, pass2StatsBuf_, 8ull, maxClusters_,
                                      16u);
                cmd.endRendering();
            });
    }

    if (settings.deferHistoryCommit) {
        hizPendingValid_ = true;
    } else {
        hizHistoryValid_ = true;
    }
    return Status::ok();
}

void VisibilityBufferPipeline::addTelemetryReadbackPass(graph::RenderGraph& rg,
                                                        const VisibilityPassOutputs& out,
                                                        u32 frameSlot) {
    if (device_ == nullptr || !out.massiveStats.valid() || !out.pass2Stats.valid()) {
        return;
    }
    const u32 slot = std::min(frameSlot, kMaxFrameSlots - 1u);
    // The slot still holds the counters of the last frame recorded with it, which has completed
    // (frame-slot contract): report a visible-cluster overflow once.
    if (!overflowLogged_) {
        const ClusterCullStats last = readClusterCullStats(slot);
        // Not when the capacity has been raised since to what that frame wanted.
        if (last.droppedClusters > 0u && last.visibleClusters + last.droppedClusters > maxClusters_) {
            overflowLogged_ = true;
            cyveyl::detail::log(LogLevel::Warning,
                                "VisibilityBufferPipeline: %u visible clusters dropped, the "
                                "capacity is VisibilityBufferSettings::maxClusters = %u (geometry "
                                "is missing from the main view); reported once",
                                last.droppedClusters, maxClusters_);
        }
    }
    if (!massiveOverflowLogged_) {
        const MassiveInstancingStats last = readMassiveInstancingStats(slot);
        if (last.droppedInstances > 0u || last.droppedShadowInstances > 0u) {
            massiveOverflowLogged_ = true;
            cyveyl::detail::log(LogLevel::Warning,
                                "VisibilityBufferPipeline: %u visible massive instances dropped "
                                "(%u in the shadow maps), not the same ones every frame: raise "
                                "GpuScene::setMaxVisibleMassiveInstances(), and maxClusters if the "
                                "clusters are too many; reported once",
                                last.droppedInstances, last.droppedShadowInstances);
        }
    }
    rhi::BufferDesc dummy{};
    const auto rgReadback =
        rg.importBuffer("VisTelemetryReadback", telemetryReadbackBuf_[slot], dummy);
    rg.addPass(
        "VisTelemetry_Readback", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readBuffer(out.massiveStats, rhi::PipelineStage::Transfer,
                         rhi::AccessFlags::TransferRead);
            b.readBuffer(out.pass2Stats, rhi::PipelineStage::Transfer,
                         rhi::AccessFlags::TransferRead);
            b.readBuffer(out.visibleCount, rhi::PipelineStage::Transfer,
                         rhi::AccessFlags::TransferRead);
            b.writeBuffer(rgReadback, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
            b.setSideEffect();
        },
        [this, rgReadback](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            cmd.copyBuffer(massiveStatsBuf_, ctx.buffer(rgReadback), 16ull, 0ull, 0ull);
            cmd.copyBuffer(massiveStatsBuf_, ctx.buffer(rgReadback), 16ull, 16ull, 48ull);
            cmd.copyBuffer(pass2StatsBuf_, ctx.buffer(rgReadback), 16ull, 0ull, 16ull);
            cmd.copyBuffer(visibleCountBuf_, ctx.buffer(rgReadback), 8ull, 0ull, 32ull);
        });
    lastReadbackSlot_ = slot;
}

void VisibilityBufferPipeline::addDebugViewPass(graph::RenderGraph& rg,
                                                const scene::GpuScene& scene,
                                                const VisibilityPassOutputs& visOut,
                                                graph::RgTextureHandle outColor, Extent2D viewport,
                                                debug::DebugViewMode mode) {
    const auto sceneBufs = scene.gpuBuffers();
    rg.addPass(
        std::string("DebugView_") + debug::debugViewName(mode), rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(visOut.visBuffer, rhi::PipelineStage::ComputeShader);
            b.readTexture(visOut.depthBuffer, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderRead, rhi::TextureLayout::DepthStencilReadOnly);
            b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            b.writeStorageTexture(outColor, rhi::PipelineStage::ComputeShader);
        },
        [this, sceneBufs, viewport, mode, visHandle = visOut.visBuffer,
         depthHandle = visOut.depthBuffer,
         outHandle = outColor](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            const auto visInfo = device_->textureInfo(ctx.texture(visHandle)).value();
            const auto depthInfo = device_->textureInfo(ctx.texture(depthHandle)).value();
            const auto outInfo = device_->textureInfo(ctx.texture(outHandle)).value();

            DebugVisPushConstants pc{};
            pc.cameraAddr = sceneBufs.cameraAddr;
            pc.meshesAddr = sceneBufs.meshesAddr;
            pc.instancesAddr = sceneBufs.instancesAddr;
            pc.visibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
            pc.visBufferSampledIndex = visInfo.bindlessSampledIndex;
            pc.depthSampledIndex = depthInfo.bindlessSampledIndex;
            pc.outColorStorageIndex = outInfo.bindlessStorageIndex;
            pc.debugMode = static_cast<u32>(mode);
            pc.width = viewport.width;
            pc.height = viewport.height;

            cmd.bindComputePipeline(debugVisPipeline_);
            cmd.pushConstants(pc);
            cmd.dispatch((viewport.width + 7u) / 8u, (viewport.height + 7u) / 8u, 1u);
        });
}

void VisibilityBufferPipeline::addPickPass(graph::RenderGraph& rg, const scene::GpuScene& scene,
                                           const VisibilityPassOutputs& visOut, Extent2D viewport,
                                           u32 pixelX, u32 pixelY) {
    const auto sceneBufs = scene.gpuBuffers();
    rhi::BufferDesc dummy{};
    const auto rgPick = rg.importBuffer("GpuPickResult", pickResultBuf_, dummy);
    rg.addPass(
        "VisibilityBuffer_GpuPick", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(visOut.visBuffer, rhi::PipelineStage::ComputeShader);
            b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            b.writeBuffer(rgPick, rhi::PipelineStage::ComputeShader, rhi::AccessFlags::ShaderWrite);
            b.setSideEffect();
        },
        [this, sceneBufs, viewport, pixelX, pixelY,
         visHandle = visOut.visBuffer](const graph::RenderGraphContext& ctx,
                                       rhi::CommandList& cmd) {
            const auto visInfo = device_->textureInfo(ctx.texture(visHandle)).value();
            PickPushConstants pc{};
            pc.cameraAddr = sceneBufs.cameraAddr;
            pc.meshesAddr = sceneBufs.meshesAddr;
            pc.instancesAddr = sceneBufs.instancesAddr;
            pc.visibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
            pc.outResultAddr = device_->getBufferDeviceAddress(pickResultBuf_);
            pc.visBufferSampledIndex = visInfo.bindlessSampledIndex;
            pc.pixelX = pixelX;
            pc.pixelY = pixelY;
            pc.width = viewport.width;
            pc.height = viewport.height;

            cmd.bindComputePipeline(pickPipeline_);
            cmd.pushConstants(pc);
            cmd.dispatch(1u, 1u, 1u);
        });
}

PickResult VisibilityBufferPipeline::readPickResult(
    const cyskalyr::DVec3& cameraWorldPos) const {
    PickResult out{};
    if (device_ == nullptr || !pickResultBuf_.valid()) {
        return out;
    }
    GpuPickResultData raw{};
    if (!device_->readBuffer(pickResultBuf_, &raw, sizeof(raw)).isOk()) {
        return out;
    }
    out.hit = (raw.hit != 0u);
    out.instanceIndex = raw.instanceIndex;
    out.meshIndex = raw.meshIndex;
    out.meshletIndex = raw.meshletIndex;
    out.triangleIndex = raw.triangleIndex;
    out.materialIndex = raw.materialIndex;
    out.posCamRel = {raw.posCamRelAndDepth[0], raw.posCamRelAndDepth[1], raw.posCamRelAndDepth[2]};
    out.linearDepth = raw.posCamRelAndDepth[3];
    if (out.hit) {
        out.worldPos = {
            cameraWorldPos.x + static_cast<f64>(out.posCamRel.x),
            cameraWorldPos.y + static_cast<f64>(out.posCamRel.y),
            cameraWorldPos.z + static_cast<f64>(out.posCamRel.z),
        };
    }
    return out;
}

void VisibilityBufferPipeline::addTranslucentPass(graph::RenderGraph& rg,
                                                  const scene::GpuScene& scene,
                                                  const VisibilityPassOutputs& opaqueVisOut,
                                                  Extent2D viewport,
                                                  graph::RgTextureHandle& outTranslucentVisBuffer) {
    rhi::TextureDesc visDesc{};
    visDesc.extent = {viewport.width, viewport.height, 1u};
    visDesc.format = rhi::Format::R32_UINT;
    visDesc.usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Sampled |
                    rhi::TextureUsage::TransferSrc;
    outTranslucentVisBuffer = rg.createTexture("TranslucentVisibilityBuffer", visDesc);
    rhi::TextureDesc transDepthDesc{};
    transDepthDesc.extent = {viewport.width, viewport.height, 1u};
    transDepthDesc.format = rhi::Format::D32_FLOAT;
    transDepthDesc.usage = rhi::TextureUsage::DepthStencilAttachment;
    const auto rgTransDepth = rg.createTexture("TranslucentDepthReversedZ", transDepthDesc);

    // Reuse the handles imported by addCullAndRasterPasses(): importing the same buffers again
    // under another name would hide the two-pass re-test writes from the dependency tracker.
    rhi::BufferDesc dummyDesc{};
    const auto rgDrawArgs =
        opaqueVisOut.indirectDrawArgs.valid()
            ? opaqueVisOut.indirectDrawArgs
            : rg.importBuffer("TransIndirectDrawArgs", indirectDrawArgsBuf_, dummyDesc);
    const auto rgMeshArgs =
        opaqueVisOut.meshArgs.valid()
            ? opaqueVisOut.meshArgs
            : rg.importBuffer("TransIndirectMeshArgs", indirectMeshArgsBuf_, dummyDesc);
    const auto sceneBufs = scene.gpuBuffers();
    const bool useMesh = opaqueVisOut.usedMeshShaders && translucentMeshVisPipeline_.valid();
    const ClusterDraws draws =
        addClassDrawsPass(rg, scene, opaqueVisOut, 2u, kDrawTranslucent, kDrawAll);

    rg.addPass(
        "VisibilityBuffer_Translucent", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            const auto shaderStage =
                useMesh ? rhi::PipelineStage::MeshShader : rhi::PipelineStage::VertexShader;
            b.readBuffer(opaqueVisOut.visibleClusters, shaderStage, rhi::AccessFlags::ShaderRead);
            b.readBuffer(opaqueVisOut.visibleCount, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            if (useMesh) {
                // The mesh shader reads the count to skip the padding groups of its grid
                b.readBuffer(opaqueVisOut.visibleCount, shaderStage, rhi::AccessFlags::ShaderRead);
            }
            b.readBuffer(rgDrawArgs, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            b.readBuffer(rgMeshArgs, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            if (draws.draws.valid()) {
                b.readBuffer(draws.draws, rhi::PipelineStage::DrawIndirect,
                             rhi::AccessFlags::IndirectCommandRead);
                b.readBuffer(draws.counts, rhi::PipelineStage::DrawIndirect,
                             rhi::AccessFlags::IndirectCommandRead);
                if (useMesh) {
                    b.readBuffer(draws.draws, shaderStage, rhi::AccessFlags::ShaderRead);
                    b.readBuffer(draws.counts, shaderStage, rhi::AccessFlags::ShaderRead);
                }
            }
            // D32 depth is registered in the bindless heap with the depth read-only layout
            b.readTexture(opaqueVisOut.depthBuffer, rhi::PipelineStage::FragmentShader,
                          rhi::AccessFlags::ShaderRead, rhi::TextureLayout::DepthStencilReadOnly);
            b.writeDepthAttachment(rgTransDepth);
            b.writeColorAttachment(outTranslucentVisBuffer);
        },
        [this, sceneBufs, viewport, useMesh, draws, transVisHandle = outTranslucentVisBuffer,
         opaqueDepthHandle = opaqueVisOut.depthBuffer,
         depthHandle = rgTransDepth](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            rhi::RenderingAttachment colorAtt{};
            colorAtt.texture = ctx.texture(transVisHandle);
            colorAtt.layout = rhi::TextureLayout::ColorAttachment;
            colorAtt.loadOp = rhi::LoadOp::Clear;
            colorAtt.storeOp = rhi::StoreOp::Store;
            colorAtt.clearColor = {{0.0f, 0.0f, 0.0f, 0.0f}};

            rhi::RenderingAttachment depthAtt{};
            depthAtt.texture = ctx.texture(depthHandle);
            depthAtt.layout = rhi::TextureLayout::DepthStencilAttachment;
            depthAtt.loadOp = rhi::LoadOp::Clear;
            depthAtt.storeOp = rhi::StoreOp::DontCare;
            depthAtt.clearDepthStencil = {0.0f, 0u}; // reversed Z: far

            rhi::RenderingInfo ri{};
            ri.renderArea = {{0, 0}, viewport};
            ri.colorAttachments = {colorAtt};
            ri.hasDepthAttachment = true;
            ri.depthAttachment = depthAtt;

            cmd.beginRendering(ri);
            cmd.setViewport(Viewport{0.0f, 0.0f, static_cast<f32>(viewport.width),
                                     static_cast<f32>(viewport.height), 0.0f, 1.0f});
            cmd.setScissor(Rect2D{{0, 0}, viewport});

            VisBufferPushConstants pc{};
            pc.cameraAddr = sceneBufs.cameraAddr;
            pc.meshesAddr = sceneBufs.meshesAddr;
            pc.instancesAddr = sceneBufs.instancesAddr;
            pc.visibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
            pc.materialsAddr = sceneBufs.materialsAddr;
            pc.passMode = 2u; // translucent/transmissive only
            pc.opaqueDepthSampledIndex =
                device_->textureInfo(ctx.texture(opaqueDepthHandle)).value().bindlessSampledIndex;
            pc.visibleCountAddr = device_->getBufferDeviceAddress(visibleCountBuf_);
            pc.meshGridWidth = meshGridWidth_;

            cmd.bindGraphicsPipeline(useMesh ? translucentMeshVisPipeline_
                                             : translucentIndirectVisPipeline_);
            drawClusters(ctx, cmd, pc, draws, 0u, useMesh);
            cmd.endRendering();
        });
}

void VisibilityBufferPipeline::drawClusters(const graph::RenderGraphContext& ctx,
                                            rhi::CommandList& cmd, VisBufferPushConstants& pc,
                                            const ClusterDraws& classDraws, u32 list,
                                            bool useMesh) const {
    const bool all = !classDraws.draws.valid();
    const rhi::BufferHandle draws = all ? indirectDrawArgsBuf_ : ctx.buffer(classDraws.draws);
    const rhi::BufferHandle counts = all ? visibleCountBuf_ : ctx.buffer(classDraws.counts);
    const u64 firstDraw = static_cast<u64>(list) * maxClusters_ * 16ull;
    const u64 countOffset = list * sizeof(u32);
    pc.classDrawsAddr = all ? 0ull : device_->getBufferDeviceAddress(draws) + firstDraw;
    pc.visibleCountAddr = device_->getBufferDeviceAddress(counts) + countOffset;
    cmd.pushConstants(pc);
    if (!useMesh) {
        cmd.drawIndirectCount(draws, firstDraw, counts, countOffset, maxClusters_, 16u);
    } else if (all) {
        cmd.drawMeshTasksIndirectCount(indirectMeshArgsBuf_, 0ull, meshCountOneBuf_, 0ull, 1u, 12u);
    } else {
        cmd.drawMeshTasksIndirectCount(
            counts, offsetof(ClassDrawCountsGpu, meshArgs) + list * 12ull, meshCountOneBuf_, 0ull,
            1u, 12u);
    }
}

VisibilityBufferPipeline::ClusterDraws VisibilityBufferPipeline::addTranslucentDraws(
    graph::RenderGraph& rg, const scene::GpuScene& scene, const VisibilityPassOutputs& visOut) {
    const ClusterDraws sorted =
        addClassDrawsPass(rg, scene, visOut, 2u, kDrawTranslucent, kDrawAll);
    return sorted.draws.valid() ? sorted
                                : ClusterDraws{visOut.indirectDrawArgs, visOut.visibleCount};
}

VisibilityBufferPipeline::ClusterDraws VisibilityBufferPipeline::addClassDrawsPass(
    graph::RenderGraph& rg, const scene::GpuScene& scene, const VisibilityPassOutputs& visOut,
    u32 passMode, u32 class0, u32 class1) {
    if (!classDrawsPipeline_.valid()) {
        return {};
    }
    rhi::BufferDesc desc{};
    desc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
                 rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::TransferDst;
    desc.memory = rhi::MemoryUsage::GpuOnly;
    desc.size = static_cast<u64>(maxClusters_) * 16ull * (class1 == kDrawAll ? 1ull : 2ull);
    ClusterDraws out{};
    out.draws = rg.createBuffer("ClassDraws", desc);
    desc.size = sizeof(ClassDrawCountsGpu);
    out.counts = rg.createBuffer("ClassDrawCounts", desc);

    rg.addPass(
        "VisibilityBuffer_ClassDraws", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            for (const auto handle : {visOut.visibleClusters, visOut.visibleCount,
                                      visOut.indirectDrawArgs, visOut.instances}) {
                if (handle.valid()) {
                    b.readBuffer(handle, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                }
            }
            b.writeBuffer(out.draws, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
            b.writeBuffer(out.counts,
                          rhi::PipelineStage::Transfer | rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::TransferWrite | rhi::AccessFlags::ShaderRead |
                              rhi::AccessFlags::ShaderWrite);
        },
        [this, sceneBufs = scene.gpuBuffers(), out, passMode, class0,
         class1](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            cmd.fillBuffer(ctx.buffer(out.counts), 0ull, sizeof(ClassDrawCountsGpu), 0u);
            rhi::BarrierBatch cleared{};
            cleared.memoryBarriers.push_back(rhi::MemoryBarrierDesc{
                rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
                rhi::PipelineStage::ComputeShader,
                rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite});
            cmd.pipelineBarrier(cleared);
            ClassDrawsPushConstants pc{};
            pc.instancesAddr = sceneBufs.instancesAddr;
            pc.visibleClustersAddr = device_->getBufferDeviceAddress(visibleClustersBuf_);
            pc.materialsAddr = sceneBufs.materialsAddr;
            pc.drawsAddr = device_->getBufferDeviceAddress(indirectDrawArgsBuf_);
            pc.visibleCountAddr = device_->getBufferDeviceAddress(visibleCountBuf_);
            pc.outDrawsAddr = device_->getBufferDeviceAddress(ctx.buffer(out.draws));
            pc.outCountsAddr = device_->getBufferDeviceAddress(ctx.buffer(out.counts));
            pc.passMode = passMode;
            pc.capacity = maxClusters_;
            pc.class0 = class0;
            pc.class1 = class1 == kDrawAll ? 0xFFFFFFFFu : class1;
            pc.meshGridWidth = meshGridWidth_;
            cmd.bindComputePipeline(classDrawsPipeline_);
            // Sized on the capacity: only the GPU knows the count (a group past it returns at once)
            const u32 maxThreads = stridedDispatch(0xFFFFFFFFu, maxCullGroups_).stride;
            for (u32 first = 0u; first < maxClusters_;) {
                const u32 count = std::min(maxClusters_ - first, maxThreads);
                pc.first = first;
                cmd.pushConstants(pc);
                cmd.dispatch(stridedDispatch(count, maxCullGroups_).groups, 1u, 1u);
                first += count;
            }
        });
    return out;
}

MassiveInstancingStats VisibilityBufferPipeline::readMassiveInstancingStats(u32 frameSlot) const {
    MassiveInstancingStats stats{};
    const u32 slot = std::min(frameSlot, kMaxFrameSlots - 1u);
    if (device_ == nullptr || !telemetryReadbackBuf_[slot].valid()) {
        return stats;
    }
    u32 raw[4]{0u, 0u, 0u, 0u};
    if (device_->readBuffer(telemetryReadbackBuf_[slot], raw, sizeof(raw), 0ull).isOk()) {
        stats.processedInstances = raw[0];
        stats.visibleInstances = raw[1];
        stats.frustumOrDistanceCulled = raw[2];
        stats.hizCulled = raw[3];
    }
    if (device_->readBuffer(telemetryReadbackBuf_[slot], raw, sizeof(raw), 48ull).isOk()) {
        stats.droppedInstances = raw[0];
        stats.shadowInstances = raw[1];
        stats.droppedShadowInstances = raw[2];
    }
    return stats;
}

ClusterCullStats VisibilityBufferPipeline::readClusterCullStats(u32 frameSlot) const {
    ClusterCullStats stats{};
    const u32 slot = std::min(frameSlot, kMaxFrameSlots - 1u);
    if (device_ == nullptr || !telemetryReadbackBuf_[slot].valid()) {
        return stats;
    }
    u32 raw[2]{0u, 0u};
    if (device_->readBuffer(telemetryReadbackBuf_[slot], raw, sizeof(raw), 32ull).isOk()) {
        stats.visibleClusters = raw[0];
        stats.droppedClusters = raw[1];
    }
    return stats;
}

TwoPassCullStats VisibilityBufferPipeline::readTwoPassCullStats(u32 frameSlot) const {
    TwoPassCullStats stats{};
    const u32 slot = std::min(frameSlot, kMaxFrameSlots - 1u);
    if (device_ == nullptr || !telemetryReadbackBuf_[slot].valid()) {
        return stats;
    }
    u32 raw[4]{0u, 0u, 0u, 0u};
    if (device_->readBuffer(telemetryReadbackBuf_[slot], raw, sizeof(raw), 16ull).isOk()) {
        stats.pass1Visible = raw[0];
        stats.pass1OccludedCandidates = raw[1];
        stats.pass2Rescued = raw[2];
        stats.pass2TrueOccluded = raw[3];
    }
    return stats;
}

} // namespace cyveyl::renderer
