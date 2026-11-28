#include "cyveyl/renderer/Renderer.h"

#include <algorithm>
#include <cmath>

namespace cyveyl::renderer {

namespace {

struct ShadowPushConstants {
    cyprisme::Mat4 lightViewProj{};
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 tasksAddr = 0ull;
    u32 taskCount = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
    u32 pad2 = 0u;
};

struct GtaoPushConstants {
    u64 cameraAddr = 0ull;
    u32 depthSampledIndex = 0u;
    u32 outAoStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    f32 radiusWorld = 1.2f;
    f32 bias = 0.08f;
};

struct ResolveScenePointers {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 skyAddr = 0ull;
    cyprisme::Mat4 shadowViewProj{};
    u32 lightCount = 0u;
    u32 visBufferSampledIndex = 0u;
    u32 depthSampledIndex = 0u;
    u32 shadowMapSampledIndex = kInvalidBindlessIndex;
    u32 shadowSamplerIndex = kInvalidBindlessIndex;
    u32 gtaoSampledIndex = kInvalidBindlessIndex;
    u32 outHdrStorageIndex = 0u;
    u32 outMotionStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 flags = 0u;
    u32 debugViewMode = 0u;
};

struct ResolvePushConstants {
    u64 paramsAddr = 0ull;
};

struct HybridParamsGpu {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 rtMeshesAddr = 0ull;
    u64 rtInstancesAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 skyAddr = 0ull;
    u32 lightCount = 0u;
    u32 tlasIndex = kInvalidBindlessIndex;
    u32 visBufferSampledIndex = 0u;
    u32 outHdrStorageIndex = 0u;
    u32 outMotionStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 flags = 0u;
    u32 pad0 = 0u;
};

struct PathTraceParamsGpu {
    u64 cameraAddr = 0ull;
    u64 rtMeshesAddr = 0ull;
    u64 rtInstancesAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 skyAddr = 0ull;
    u32 lightCount = 0u;
    u32 tlasIndex = kInvalidBindlessIndex;
    u32 accumStorageIndex = 0u;
    u32 outHdrStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 maxBounces = 4u;
    u32 sampleIndex = 0u;
    u32 flags = 0u;
    u32 pad0 = 0u;
};

struct WavefrontPrimaryParamsGpu {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 skyAddr = 0ull;
    u64 outSurfacesAddr = 0ull;
    u64 outRayQueueAddr = 0ull;
    u64 outQueueCounterAddr = 0ull;
    u64 outBucketCountsAddr = 0ull;
    u32 visBufferSampledIndex = 0u;
    u32 outAlbedoStorageIndex = 0u;
    u32 outNormalRoughStorageIndex = 0u;
    u32 outDepthStorageIndex = 0u;
    u32 outMotionStorageIndex = 0u;
    u32 outEmissionStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 flags = 0u;
    u32 pad0 = 0u;
};

struct WavefrontSortParamsGpu {
    u64 inRaysAddr = 0ull;
    u64 outSortedRaysAddr = 0ull;
    u64 queueCounterAddr = 0ull;
    u64 bucketCountsAddr = 0ull;
    u64 bucketOffsetsAddr = 0ull;
    u32 maxRays = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};

struct RestirDiParamsGpu {
    u64 cameraAddr = 0ull;
    u64 surfacesAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 rtMeshesAddr = 0ull;
    u64 rtInstancesAddr = 0ull;
    u64 prevReservoirsAddr = 0ull;
    u64 curReservoirsAddr = 0ull;
    u64 outReservoirsAddr = 0ull;
    u32 lightCount = 0u;
    u32 tlasIndex = kInvalidBindlessIndex;
    u32 motionSampledIndex = 0u;
    u32 prevNormalDepthSampledIndex = 0u;
    u32 outDirectStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 historyValid = 0u;
    u32 enableRestir = 1u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};

struct WavefrontTraceParamsGpu {
    u64 cameraAddr = 0ull;
    u64 sortedRayQueueAddr = 0ull;
    u64 queueCounterAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 skyAddr = 0ull;
    u64 rtMeshesAddr = 0ull;
    u64 rtInstancesAddr = 0ull;
    u64 outGiReservoirsAddr = 0ull;
    u32 lightCount = 0u;
    u32 tlasIndex = kInvalidBindlessIndex;
    u32 maxRays = 0u;
    u32 maxBounces = 3u;
    u32 flags = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
    u32 pad2 = 0u;
};

struct RestirGiParamsGpu {
    u64 cameraAddr = 0ull;
    u64 surfacesAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 rtMeshesAddr = 0ull;
    u64 rtInstancesAddr = 0ull;
    u64 prevGiReservoirsAddr = 0ull;
    u64 curGiReservoirsAddr = 0ull;
    u64 outGiReservoirsAddr = 0ull;
    u32 tlasIndex = kInvalidBindlessIndex;
    u32 directSampledIndex = 0u;
    u32 motionSampledIndex = 0u;
    u32 prevNormalDepthSampledIndex = 0u;
    u32 outNoisyHdrStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 historyValid = 0u;
    u32 enableRestirGi = 1u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
    u32 pad2 = 0u;
};

struct SvgfTemporalPushGpu {
    u32 noisyHdrSampledIndex = 0u;
    u32 albedoSampledIndex = 0u;
    u32 normalRoughSampledIndex = 0u;
    u32 depthSampledIndex = 0u;
    u32 motionSampledIndex = 0u;
    u32 emissionSampledIndex = 0u;
    u32 prevColorSampledIndex = 0u;
    u32 prevMomentsSampledIndex = 0u;
    u32 prevNormalDepthSampledIndex = 0u;
    u32 samplerIndex = 0u;
    u32 outColorStorageIndex = 0u;
    u32 outMomentsStorageIndex = 0u;
    u32 outNormalDepthStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 historyValid = 0u;
};

struct SvgfAtrousPushGpu {
    u32 srcColorVarSampledIndex = 0u;
    u32 albedoSampledIndex = 0u;
    u32 normalRoughSampledIndex = 0u;
    u32 depthSampledIndex = 0u;
    u32 emissionSampledIndex = 0u;
    u32 outColorVarStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 stepSize = 1u;
    u32 isFinalPass = 0u;
    u32 debugVariance = 0u;
    u32 pad0 = 0u;
};

struct TaaPushConstants {
    u32 currentHdrSampledIndex = 0u;
    u32 historyHdrSampledIndex = 0u;
    u32 motionSampledIndex = 0u;
    u32 samplerIndex = 0u;
    u32 outHdrStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 historyValid = 0u;
};

struct AutoExposurePushConstants {
    u64 exposureBufferAddr = 0ull;
    u32 hdrSampledIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    f32 adaptSpeed = 0.2f;
    f32 exposureBias = 0.0f;
};

struct BloomPushConstants {
    u32 srcSampledIndex = 0u;
    u32 dstStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    f32 threshold = 1.2f;
    f32 intensity = 0.15f;
    u32 passMode = 0u;
    u32 bloomSampledIndex = 0u;
};

struct ToneMapPushConstants {
    u64 exposureBufferAddr = 0ull;
    u32 hdrSampledIndex = 0u;
    u32 outLdrStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 toneMapOp = 0u;
    f32 manualExposure = 1.0f;
    u32 useAutoExposure = 1u;
};

cyprisme::Mat4 makeOrthoReversedZ(f32 halfExtent, f32 zNear, f32 zFar) noexcept {
    cyprisme::Mat4 p{};
    for (int i = 0; i < 16; ++i) {
        p.m[i] = 0.0f;
    }
    const f32 invExtent = 1.0f / std::max(halfExtent, 0.1f);
    const f32 invDepth = 1.0f / std::max(zFar - zNear, 0.1f);
    // Maps x,y in [-halfExtent, halfExtent] -> [-1, 1] (Vulkan Y down),
    // and view z in [-zNear, -zFar] -> Reversed-Z [1, 0].
    p.at(0, 0) = invExtent;
    p.at(1, 1) = -invExtent;
    p.at(2, 2) = invDepth;
    p.at(3, 2) = zFar * invDepth;
    p.at(3, 3) = 1.0f;
    return p;
}

cyprisme::Mat4 makeLookAtView(const cyprisme::Vec3& eye, const cyprisme::Vec3& target) noexcept {
    const cyprisme::Vec3 fwd = cyprisme::normalizeSafe(target - eye, {0.0f, -1.0f, 0.0f});
    cyprisme::Vec3 upRef = (std::abs(fwd.y) < 0.95f) ? cyprisme::Vec3{0.0f, 1.0f, 0.0f}
                                                     : cyprisme::Vec3{1.0f, 0.0f, 0.0f};
    const cyprisme::Vec3 right = cyprisme::normalizeSafe(cyprisme::cross(fwd, upRef));
    const cyprisme::Vec3 up = cyprisme::normalizeSafe(cyprisme::cross(right, fwd));

    cyprisme::Mat4 v{};
    v.at(0, 0) = right.x;
    v.at(1, 0) = right.y;
    v.at(2, 0) = right.z;
    v.at(3, 0) = -cyprisme::dot(right, eye);

    v.at(0, 1) = up.x;
    v.at(1, 1) = up.y;
    v.at(2, 1) = up.z;
    v.at(3, 1) = -cyprisme::dot(up, eye);

    v.at(0, 2) = -fwd.x;
    v.at(1, 2) = -fwd.y;
    v.at(2, 2) = -fwd.z;
    v.at(3, 2) = cyprisme::dot(fwd, eye);

    v.at(0, 3) = 0.0f;
    v.at(1, 3) = 0.0f;
    v.at(2, 3) = 0.0f;
    v.at(3, 3) = 1.0f;
    return v;
}

} // namespace

Renderer::~Renderer() {
    shutdown();
}

Status Renderer::initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                            const RendererDesc& desc) {
    shutdown();
    device_ = &device;
    shadowMapResolution_ = std::max(256u, desc.shadowMapResolution);

    Status st = visPipeline_.initialize(device, shaderSys, desc.shaderSourceRoot,
                                        desc.precompiledSpvDir);
    if (!st.isOk()) {
        return st;
    }

    auto loadStage = [&](std::string key, std::string rel, std::string entry,
                         rhi::ShaderStage stage, std::string spv) -> Result<rhi::ShaderHandle> {
        shader::ShaderCompileRequest req{};
        req.sourcePath = desc.shaderSourceRoot / rel;
        req.entryPoint = std::move(entry);
        req.stage = stage;
        req.precompiledSpirvPath = desc.precompiledSpvDir / spv;
        return shaderSys.registerShader(std::move(key), req);
    };

    auto vsShadow = loadStage("Cyveyl.ShadowVS", "cyveyl/raster/Shadows.slang", "vsShadowDepth",
                              rhi::ShaderStage::Vertex, "Shadows.vs.spv");
    auto fsShadow = loadStage("Cyveyl.ShadowFS", "cyveyl/raster/Shadows.slang", "fsShadowDepth",
                              rhi::ShaderStage::Fragment, "Shadows.fs.spv");
    auto csGtao = loadStage("Cyveyl.GtaoCS", "cyveyl/raster/Gtao.slang", "csGtao",
                            rhi::ShaderStage::Compute, "Gtao.cs.spv");
    auto csResolve =
        loadStage("Cyveyl.VisResolveCS", "cyveyl/raster/VisibilityResolve.slang",
                  "csVisibilityResolve", rhi::ShaderStage::Compute, "VisibilityResolve.cs.spv");
    auto csTaa = loadStage("Cyveyl.TaaCS", "cyveyl/postprocess/Taa.slang", "csTaa",
                           rhi::ShaderStage::Compute, "Taa.cs.spv");
    auto csExp = loadStage("Cyveyl.AutoExpCS", "cyveyl/postprocess/AutoExposure.slang",
                           "csAutoExposure", rhi::ShaderStage::Compute, "AutoExposure.cs.spv");
    auto csBloom = loadStage("Cyveyl.BloomCS", "cyveyl/postprocess/Bloom.slang", "csBloom",
                             rhi::ShaderStage::Compute, "Bloom.cs.spv");
    auto csTone = loadStage("Cyveyl.ToneMapCS", "cyveyl/postprocess/ToneMapAgX.slang",
                            "csToneMapAgX", rhi::ShaderStage::Compute, "ToneMapAgX.cs.spv");

    if (!vsShadow || !fsShadow || !csGtao || !csResolve || !csTaa || !csExp || !csBloom ||
        !csTone) {
        shutdown();
        return Status::error(StatusCode::ShaderCompileFailed,
                             "Failed to register one or more Pure Raster shaders");
    }

    rhi::GraphicsPipelineDesc shDesc{};
    shDesc.vertexShader = vsShadow.value();
    shDesc.fragmentShader = fsShadow.value();
    shDesc.depthFormat = rhi::Format::D32_FLOAT;
    shDesc.depthTestEnable = true;
    shDesc.depthWriteEnable = true;
    shDesc.depthCompareOp = rhi::CompareOp::GreaterOrEqual; // Reversed-Z shadow map
    shDesc.debugName = "Cyveyl.Pipeline.ShadowMap";
    auto pShadow = device_->createGraphicsPipeline(shDesc);

    auto pGtao = device_->createComputePipeline({csGtao.value(), "Cyveyl.Pipeline.GTAO"});
    auto pResolve =
        device_->createComputePipeline({csResolve.value(), "Cyveyl.Pipeline.VisResolve"});
    auto pTaa = device_->createComputePipeline({csTaa.value(), "Cyveyl.Pipeline.TAA"});
    auto pExp = device_->createComputePipeline({csExp.value(), "Cyveyl.Pipeline.AutoExposure"});
    auto pBloom = device_->createComputePipeline({csBloom.value(), "Cyveyl.Pipeline.Bloom"});
    auto pTone = device_->createComputePipeline({csTone.value(), "Cyveyl.Pipeline.ToneMapAgX"});

    if (!pShadow || !pGtao || !pResolve || !pTaa || !pExp || !pBloom || !pTone) {
        shutdown();
        return Status::error(StatusCode::PipelineCreationFailed,
                             "Failed to create one or more Pure Raster pipelines");
    }

    shadowPipeline_ = pShadow.value();
    gtaoPipeline_ = pGtao.value();
    resolvePipeline_ = pResolve.value();
    taaPipeline_ = pTaa.value();
    autoExposurePipeline_ = pExp.value();
    bloomPipeline_ = pBloom.value();
    toneMapPipeline_ = pTone.value();

    rhi::SamplerDesc sampDesc{};
    sampDesc.minFilter = rhi::FilterMode::Linear;
    sampDesc.magFilter = rhi::FilterMode::Linear;
    sampDesc.mipFilter = rhi::FilterMode::Linear;
    sampDesc.debugName = "Cyveyl.LinearClampSampler";
    auto sampRes = device_->createSampler(sampDesc);
    if (!sampRes) {
        shutdown();
        return sampRes.status();
    }
    linearSampler_ = sampRes.value();

    rhi::BufferDesc paramBufDesc{};
    paramBufDesc.size = sizeof(ResolveScenePointers);
    paramBufDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                         rhi::BufferUsage::TransferDst;
    paramBufDesc.memory = rhi::MemoryUsage::CpuToGpu;
    paramBufDesc.debugName = "Cyveyl.ResolveParams";
    auto rpRes = device_->createBuffer(paramBufDesc);
    if (!rpRes) {
        shutdown();
        return rpRes.status();
    }
    resolveParamsBuf_ = rpRes.value();

    rhi::BufferDesc expBufDesc{};
    expBufDesc.size = 16ull;
    expBufDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                       rhi::BufferUsage::TransferDst;
    expBufDesc.memory = rhi::MemoryUsage::CpuToGpu;
    expBufDesc.debugName = "Cyveyl.AutoExposureState";
    auto expRes = device_->createBuffer(expBufDesc);
    if (!expRes) {
        shutdown();
        return expRes.status();
    }
    exposureBuf_ = expRes.value();
    const f32 initExp[4] = {1.0f, 0.18f, 0.0f, 0.0f};
    (void)device_->uploadBuffer(exposureBuf_, initExp, sizeof(initExp));

    // Optional VK_KHR_ray_query pipelines (Hybrid + Offline Ground-Truth Path Tracer)
    if (device_->capabilities().hasRayQuery) {
        rtScene_ = std::make_unique<scene::RtScene>(*device_);

        auto csHybrid =
            loadStage("Cyveyl.HybridLightingCS", "cyveyl/raster/HybridLighting.slang",
                      "csHybridLighting", rhi::ShaderStage::Compute, "HybridLighting.cs.spv");
        auto csOfflinePt =
            loadStage("Cyveyl.OfflinePathTracerCS", "cyveyl/pathtracing/OfflinePathTracer.slang",
                      "csOfflinePathTrace", rhi::ShaderStage::Compute, "OfflinePathTracer.cs.spv");

        if (csHybrid) {
            auto pHyb =
                device_->createComputePipeline({csHybrid.value(), "Cyveyl.Pipeline.HybridLighting"});
            if (pHyb) {
                hybridPipeline_ = pHyb.value();
            }
        }
        if (csOfflinePt) {
            auto pPt = device_->createComputePipeline(
                {csOfflinePt.value(), "Cyveyl.Pipeline.OfflinePathTracer"});
            if (pPt) {
                offlinePtPipeline_ = pPt.value();
            }
        }

        rhi::BufferDesc hybDesc{};
        hybDesc.size = sizeof(HybridParamsGpu);
        hybDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                        rhi::BufferUsage::TransferDst;
        hybDesc.memory = rhi::MemoryUsage::CpuToGpu;
        hybDesc.debugName = "Cyveyl.HybridParams";
        if (auto r = device_->createBuffer(hybDesc)) {
            hybridParamsBuf_ = r.value();
        }

        rhi::BufferDesc ptDesc{};
        ptDesc.size = sizeof(PathTraceParamsGpu);
        ptDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                       rhi::BufferUsage::TransferDst;
        ptDesc.memory = rhi::MemoryUsage::CpuToGpu;
        ptDesc.debugName = "Cyveyl.PathTraceParams";
        if (auto r = device_->createBuffer(ptDesc)) {
            ptParamsBuf_ = r.value();
        }

        // Jalon 4 — Real-Time Wavefront Path Tracing + ReSTIR DI/GI + SVGF Denoiser pipelines
        auto createOptionalCompute = [&](const char* key, const char* rel, const char* entry,
                                         const char* spv, const char* pipeName,
                                         rhi::PipelineHandle& dst) {
            auto sh = loadStage(key, rel, entry, rhi::ShaderStage::Compute, spv);
            if (sh) {
                auto p = device_->createComputePipeline({sh.value(), pipeName});
                if (p) {
                    dst = p.value();
                }
            }
        };

        createOptionalCompute("Cyveyl.WfPrimaryCS", "cyveyl/pathtracing/WavefrontPrimary.slang",
                              "csWavefrontPrimary", "WavefrontPrimary.cs.spv",
                              "Cyveyl.Pipeline.WfPrimary", wfPrimaryPipeline_);
        createOptionalCompute("Cyveyl.WfPrefixCS", "cyveyl/pathtracing/WavefrontPrimary.slang",
                              "csWavefrontBucketPrefix", "WavefrontBucketPrefix.cs.spv",
                              "Cyveyl.Pipeline.WfBucketPrefix", wfBucketPrefixPipeline_);
        createOptionalCompute("Cyveyl.WfScatterCS", "cyveyl/pathtracing/WavefrontPrimary.slang",
                              "csWavefrontBucketScatter", "WavefrontBucketScatter.cs.spv",
                              "Cyveyl.Pipeline.WfBucketScatter", wfBucketScatterPipeline_);
        createOptionalCompute("Cyveyl.RestirDiInitCS", "cyveyl/pathtracing/RestirDi.slang",
                              "csRestirDiInitial", "RestirDiInitial.cs.spv",
                              "Cyveyl.Pipeline.RestirDiInit", restirDiInitialPipeline_);
        createOptionalCompute("Cyveyl.RestirDiReuseCS", "cyveyl/pathtracing/RestirDi.slang",
                              "csRestirDiSpatioTemporal", "RestirDiReuse.cs.spv",
                              "Cyveyl.Pipeline.RestirDiReuse", restirDiReusePipeline_);
        createOptionalCompute("Cyveyl.WfTraceCS", "cyveyl/pathtracing/WavefrontTrace.slang",
                              "csWavefrontTrace", "WavefrontTrace.cs.spv",
                              "Cyveyl.Pipeline.WfTrace", wfTracePipeline_);
        createOptionalCompute("Cyveyl.RestirGiReuseCS", "cyveyl/pathtracing/RestirGi.slang",
                              "csRestirGiReuse", "RestirGiReuse.cs.spv",
                              "Cyveyl.Pipeline.RestirGiReuse", restirGiReusePipeline_);
        createOptionalCompute("Cyveyl.SvgfTemporalCS", "cyveyl/denoise/Svfg.slang",
                              "csSvgfTemporal", "SvgfTemporal.cs.spv",
                              "Cyveyl.Pipeline.SvgfTemporal", svgfTemporalPipeline_);
        createOptionalCompute("Cyveyl.SvgfAtrousCS", "cyveyl/denoise/Svfg.slang", "csSvgfAtrous",
                              "SvgfAtrous.cs.spv", "Cyveyl.Pipeline.SvgfAtrous",
                              svgfAtrousPipeline_);

        auto createParamBuf = [&](u64 sz, const char* name, rhi::BufferHandle& dst) {
            rhi::BufferDesc bd{};
            bd.size = alignUp(sz, 16ull);
            bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                       rhi::BufferUsage::TransferDst;
            bd.memory = rhi::MemoryUsage::CpuToGpu;
            bd.debugName = name;
            if (auto r = device_->createBuffer(bd)) {
                dst = r.value();
            }
        };
        createParamBuf(sizeof(WavefrontPrimaryParamsGpu), "Cyveyl.WfPrimaryParams",
                       wfPrimaryParamsBuf_);
        createParamBuf(sizeof(WavefrontSortParamsGpu), "Cyveyl.WfSortParams", wfSortParamsBuf_);
        createParamBuf(sizeof(RestirDiParamsGpu), "Cyveyl.RestirDiParams", restirDiParamsBuf_);
        createParamBuf(sizeof(WavefrontTraceParamsGpu), "Cyveyl.WfTraceParams", wfTraceParamsBuf_);
        createParamBuf(sizeof(RestirGiParamsGpu), "Cyveyl.RestirGiParams", restirGiParamsBuf_);
    }

    return Status::ok();
}

void Renderer::shutdown() {
    if (device_ == nullptr) {
        return;
    }
    visPipeline_.shutdown();
    if (rtScene_) {
        rtScene_->clear();
        rtScene_.reset();
    }
    device_->destroyPipeline(shadowPipeline_);
    device_->destroyPipeline(gtaoPipeline_);
    device_->destroyPipeline(resolvePipeline_);
    device_->destroyPipeline(hybridPipeline_);
    device_->destroyPipeline(offlinePtPipeline_);
    device_->destroyPipeline(wfPrimaryPipeline_);
    device_->destroyPipeline(wfBucketPrefixPipeline_);
    device_->destroyPipeline(wfBucketScatterPipeline_);
    device_->destroyPipeline(restirDiInitialPipeline_);
    device_->destroyPipeline(restirDiReusePipeline_);
    device_->destroyPipeline(wfTracePipeline_);
    device_->destroyPipeline(restirGiReusePipeline_);
    device_->destroyPipeline(svgfTemporalPipeline_);
    device_->destroyPipeline(svgfAtrousPipeline_);
    device_->destroyPipeline(taaPipeline_);
    device_->destroyPipeline(autoExposurePipeline_);
    device_->destroyPipeline(bloomPipeline_);
    device_->destroyPipeline(toneMapPipeline_);
    device_->destroySampler(linearSampler_);
    device_->destroyBuffer(resolveParamsBuf_);
    device_->destroyBuffer(hybridParamsBuf_);
    device_->destroyBuffer(ptParamsBuf_);
    device_->destroyBuffer(wfPrimaryParamsBuf_);
    device_->destroyBuffer(wfSortParamsBuf_);
    device_->destroyBuffer(restirDiParamsBuf_);
    device_->destroyBuffer(wfTraceParamsBuf_);
    device_->destroyBuffer(restirGiParamsBuf_);
    device_->destroyBuffer(exposureBuf_);

    device_->destroyBuffer(wfSurfacesBuf_);
    device_->destroyBuffer(wfRayQueueBuf_);
    device_->destroyBuffer(wfSortedRayQueueBuf_);
    device_->destroyBuffer(wfQueueCounterBuf_);
    device_->destroyBuffer(wfBucketCountsBuf_);
    device_->destroyBuffer(wfBucketOffsetsBuf_);
    device_->destroyBuffer(restirDiCurBuf_);
    device_->destroyBuffer(restirDiHistoryBuf_[0]);
    device_->destroyBuffer(restirDiHistoryBuf_[1]);
    device_->destroyBuffer(restirGiCurBuf_);
    device_->destroyBuffer(restirGiHistoryBuf_[0]);
    device_->destroyBuffer(restirGiHistoryBuf_[1]);
    device_->destroyTexture(svgfColorHistory_[0]);
    device_->destroyTexture(svgfColorHistory_[1]);
    device_->destroyTexture(svgfMomentsHistory_[0]);
    device_->destroyTexture(svgfMomentsHistory_[1]);
    device_->destroyTexture(svgfNormalDepthHistory_[0]);
    device_->destroyTexture(svgfNormalDepthHistory_[1]);

    device_->destroyTexture(taaHistoryTex_);
    device_->destroyTexture(ptAccumTex_);

    shadowPipeline_ = {};
    gtaoPipeline_ = {};
    resolvePipeline_ = {};
    hybridPipeline_ = {};
    offlinePtPipeline_ = {};
    wfPrimaryPipeline_ = {};
    wfBucketPrefixPipeline_ = {};
    wfBucketScatterPipeline_ = {};
    restirDiInitialPipeline_ = {};
    restirDiReusePipeline_ = {};
    wfTracePipeline_ = {};
    restirGiReusePipeline_ = {};
    svgfTemporalPipeline_ = {};
    svgfAtrousPipeline_ = {};
    taaPipeline_ = {};
    autoExposurePipeline_ = {};
    bloomPipeline_ = {};
    toneMapPipeline_ = {};
    linearSampler_ = {};
    resolveParamsBuf_ = {};
    hybridParamsBuf_ = {};
    ptParamsBuf_ = {};
    wfPrimaryParamsBuf_ = {};
    wfSortParamsBuf_ = {};
    restirDiParamsBuf_ = {};
    wfTraceParamsBuf_ = {};
    restirGiParamsBuf_ = {};
    exposureBuf_ = {};
    wfSurfacesBuf_ = {};
    wfRayQueueBuf_ = {};
    wfSortedRayQueueBuf_ = {};
    wfQueueCounterBuf_ = {};
    wfBucketCountsBuf_ = {};
    wfBucketOffsetsBuf_ = {};
    restirDiCurBuf_ = {};
    restirDiHistoryBuf_[0] = {};
    restirDiHistoryBuf_[1] = {};
    restirGiCurBuf_ = {};
    restirGiHistoryBuf_[0] = {};
    restirGiHistoryBuf_[1] = {};
    svgfColorHistory_[0] = {};
    svgfColorHistory_[1] = {};
    svgfMomentsHistory_[0] = {};
    svgfMomentsHistory_[1] = {};
    svgfNormalDepthHistory_[0] = {};
    svgfNormalDepthHistory_[1] = {};
    rtPtExtent_ = {0u, 0u};
    rtPtHistoryValid_ = false;
    rtPtPingPong_ = 0u;
    taaHistoryTex_ = {};
    ptAccumTex_ = {};
    historyExtent_ = {0u, 0u};
    taaHistoryValid_ = false;
    ptAccumSampleCount_ = 0u;
    device_ = nullptr;
}

Status Renderer::ensureRealtimePtResources(Extent2D viewport) {
    if (wfSurfacesBuf_.valid() && svgfColorHistory_[0].valid() && rtPtExtent_ == viewport) {
        return Status::ok();
    }
    if (wfSurfacesBuf_.valid() || svgfColorHistory_[0].valid()) {
        (void)device_->waitIdle();
        device_->destroyBuffer(wfSurfacesBuf_);
        device_->destroyBuffer(wfRayQueueBuf_);
        device_->destroyBuffer(wfSortedRayQueueBuf_);
        device_->destroyBuffer(wfQueueCounterBuf_);
        device_->destroyBuffer(wfBucketCountsBuf_);
        device_->destroyBuffer(wfBucketOffsetsBuf_);
        device_->destroyBuffer(restirDiCurBuf_);
        device_->destroyBuffer(restirDiHistoryBuf_[0]);
        device_->destroyBuffer(restirDiHistoryBuf_[1]);
        device_->destroyBuffer(restirGiCurBuf_);
        device_->destroyBuffer(restirGiHistoryBuf_[0]);
        device_->destroyBuffer(restirGiHistoryBuf_[1]);
        device_->destroyTexture(svgfColorHistory_[0]);
        device_->destroyTexture(svgfColorHistory_[1]);
        device_->destroyTexture(svgfMomentsHistory_[0]);
        device_->destroyTexture(svgfMomentsHistory_[1]);
        device_->destroyTexture(svgfNormalDepthHistory_[0]);
        device_->destroyTexture(svgfNormalDepthHistory_[1]);
        wfSurfacesBuf_ = {};
        wfRayQueueBuf_ = {};
        wfSortedRayQueueBuf_ = {};
        wfQueueCounterBuf_ = {};
        wfBucketCountsBuf_ = {};
        wfBucketOffsetsBuf_ = {};
        restirDiCurBuf_ = {};
        restirDiHistoryBuf_[0] = {};
        restirDiHistoryBuf_[1] = {};
        restirGiCurBuf_ = {};
        restirGiHistoryBuf_[0] = {};
        restirGiHistoryBuf_[1] = {};
        svgfColorHistory_[0] = {};
        svgfColorHistory_[1] = {};
        svgfMomentsHistory_[0] = {};
        svgfMomentsHistory_[1] = {};
        svgfNormalDepthHistory_[0] = {};
        svgfNormalDepthHistory_[1] = {};
    }

    rtPtExtent_ = viewport;
    rtPtHistoryValid_ = false;
    rtPtPingPong_ = 0u;

    const u64 pixelCount = std::max<u64>(1ull, static_cast<u64>(viewport.width) * viewport.height);
    auto makeGpuBuf = [&](u64 bytes, const char* name, rhi::BufferHandle& dst) -> Status {
        rhi::BufferDesc bd{};
        bd.size = alignUp(std::max<u64>(64ull, bytes), 64ull);
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                   rhi::BufferUsage::TransferDst;
        bd.memory = rhi::MemoryUsage::GpuOnly;
        bd.debugName = name;
        auto res = device_->createBuffer(bd);
        if (!res) {
            return res.status();
        }
        dst = res.value();
        return Status::ok();
    };

    Status st = makeGpuBuf(pixelCount * 64ull, "Cyveyl.WfSurfaces", wfSurfacesBuf_);
    if (!st.isOk()) return st;
    st = makeGpuBuf(pixelCount * 64ull, "Cyveyl.WfRayQueue", wfRayQueueBuf_);
    if (!st.isOk()) return st;
    st = makeGpuBuf(pixelCount * 64ull, "Cyveyl.WfSortedRayQueue", wfSortedRayQueueBuf_);
    if (!st.isOk()) return st;
    st = makeGpuBuf(64ull, "Cyveyl.WfQueueCounter", wfQueueCounterBuf_);
    if (!st.isOk()) return st;
    st = makeGpuBuf(32ull * sizeof(u32), "Cyveyl.WfBucketCounts", wfBucketCountsBuf_);
    if (!st.isOk()) return st;
    st = makeGpuBuf(32ull * sizeof(u32), "Cyveyl.WfBucketOffsets", wfBucketOffsetsBuf_);
    if (!st.isOk()) return st;
    st = makeGpuBuf(pixelCount * 32ull, "Cyveyl.RestirDiCur", restirDiCurBuf_);
    if (!st.isOk()) return st;
    st = makeGpuBuf(pixelCount * 32ull, "Cyveyl.RestirDiHist0", restirDiHistoryBuf_[0]);
    if (!st.isOk()) return st;
    st = makeGpuBuf(pixelCount * 32ull, "Cyveyl.RestirDiHist1", restirDiHistoryBuf_[1]);
    if (!st.isOk()) return st;
    st = makeGpuBuf(pixelCount * 48ull, "Cyveyl.RestirGiCur", restirGiCurBuf_);
    if (!st.isOk()) return st;
    st = makeGpuBuf(pixelCount * 48ull, "Cyveyl.RestirGiHist0", restirGiHistoryBuf_[0]);
    if (!st.isOk()) return st;
    st = makeGpuBuf(pixelCount * 48ull, "Cyveyl.RestirGiHist1", restirGiHistoryBuf_[1]);
    if (!st.isOk()) return st;

    auto makeHistTex = [&](rhi::Format fmt, const char* name, rhi::TextureHandle& dst) -> Status {
        rhi::TextureDesc td{};
        td.extent = {viewport.width, viewport.height, 1u};
        td.format = fmt;
        td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
        td.debugName = name;
        auto res = device_->createTexture(td);
        if (!res) {
            return res.status();
        }
        dst = res.value();
        return Status::ok();
    };

    for (int i = 0; i < 2; ++i) {
        st = makeHistTex(rhi::Format::RGBA16_FLOAT,
                         i == 0 ? "Cyveyl.SvgfColorHist0" : "Cyveyl.SvgfColorHist1",
                         svgfColorHistory_[i]);
        if (!st.isOk()) return st;
        st = makeHistTex(rhi::Format::RGBA32_FLOAT,
                         i == 0 ? "Cyveyl.SvgfMomentsHist0" : "Cyveyl.SvgfMomentsHist1",
                         svgfMomentsHistory_[i]);
        if (!st.isOk()) return st;
        st = makeHistTex(rhi::Format::RGBA32_FLOAT,
                         i == 0 ? "Cyveyl.SvgfNormDepthHist0" : "Cyveyl.SvgfNormDepthHist1",
                         svgfNormalDepthHistory_[i]);
        if (!st.isOk()) return st;
    }

    return Status::ok();
}

Status Renderer::ensureHistoryResources(Extent2D viewport) {
    if (taaHistoryTex_.valid() && ptAccumTex_.valid() && historyExtent_ == viewport) {
        return Status::ok();
    }
    if (taaHistoryTex_.valid() || ptAccumTex_.valid()) {
        (void)device_->waitIdle();
        device_->destroyTexture(taaHistoryTex_);
        device_->destroyTexture(ptAccumTex_);
        taaHistoryTex_ = {};
        ptAccumTex_ = {};
    }
    historyExtent_ = viewport;
    taaHistoryValid_ = false;
    ptAccumSampleCount_ = 0u;

    rhi::TextureDesc td{};
    td.extent = {viewport.width, viewport.height, 1u};
    td.format = rhi::Format::RGBA16_FLOAT;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    td.debugName = "Cyveyl.TaaHistory";
    auto res = device_->createTexture(td);
    if (!res) {
        return res.status();
    }
    taaHistoryTex_ = res.value();

    rhi::TextureDesc accDesc{};
    accDesc.extent = {viewport.width, viewport.height, 1u};
    accDesc.format = rhi::Format::RGBA32_FLOAT;
    accDesc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    accDesc.debugName = "Cyveyl.PathTraceAccum";
    auto accRes = device_->createTexture(accDesc);
    if (!accRes) {
        return accRes.status();
    }
    ptAccumTex_ = accRes.value();
    return Status::ok();
}

cyprisme::Mat4 Renderer::computeDirectionalShadowViewProj(
    const scene::GpuScene& scene) const noexcept {
    cyprisme::Vec3 sunDir = {0.4f, 0.85f, 0.35f};
    for (const auto& l : scene.lights()) {
        if (l.type == scene::LightType::Directional) {
            sunDir = cyprisme::normalizeSafe(l.direction, sunDir);
            break;
        }
    }
    const cyprisme::Vec3 lightEye = sunDir * 25.0f;
    const cyprisme::Mat4 view = makeLookAtView(lightEye, {0.0f, 0.0f, 0.0f});
    const cyprisme::Mat4 proj = makeOrthoReversedZ(16.0f, 0.5f, 60.0f);
    return cyprisme::multiply(proj, view);
}

Status Renderer::renderFrame(scene::GpuScene& scene, scene::Camera& camera,
                             const RenderTargetDesc& target, const RenderSettings& settings,
                             graph::GpuProfiler* profiler) {
    if (device_ == nullptr || !target.colorTarget.valid()) {
        return Status::error(StatusCode::InvalidArgument,
                             "Renderer not initialized or invalid render target");
    }

    Status st = ensureHistoryResources(target.extent);
    if (!st.isOk()) {
        return st;
    }

    if (settings.resetAccumulation) {
        ptAccumSampleCount_ = 0u;
        taaHistoryValid_ = false;
        rtPtHistoryValid_ = false;
        rtPtPingPong_ = 0u;
    }

    // Resolve effective render mode with graceful portability fallback if GPU lacks RayQuery
    RenderMode effectiveMode = settings.mode;
    if (effectiveMode != RenderMode::RasterPure &&
        (!device_->capabilities().hasRayQuery || !rtScene_)) {
        effectiveMode = RenderMode::RasterPure;
    }

    if (effectiveMode == RenderMode::PathTraceRealtime) {
        st = ensureRealtimePtResources(target.extent);
        if (!st.isOk()) {
            return st;
        }
    }

    camera.setJitterEnabled(settings.enableTaa &&
                            (effectiveMode == RenderMode::RasterPure ||
                             effectiveMode == RenderMode::Hybrid));
    camera.beginFrame(frameCounter_++);
    st = scene.syncToGpu(camera, visPipeline_.hizMipCount());
    if (!st.isOk()) {
        return st;
    }

    if (effectiveMode != RenderMode::RasterPure && rtScene_) {
        st = rtScene_->syncFromScene(scene, camera);
        if (!st.isOk()) {
            return st;
        }
    }

    const auto sceneBufs = scene.gpuBuffers();
    const Extent2D vp = target.extent;
    const cyprisme::Mat4 shadowVP = computeDirectionalShadowViewProj(scene);

    graph::RenderGraph rg;

    rhi::TextureDesc outDesc{};
    outDesc.extent = {vp.width, vp.height, 1u};
    outDesc.format = target.format;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    const auto rgOutLdr = rg.importTexture("FinalLdrOutput", target.colorTarget, outDesc,
                                           target.initialLayout, target.finalLayout);

    rhi::TextureDesc hdrDesc{};
    hdrDesc.extent = {vp.width, vp.height, 1u};
    hdrDesc.format = rhi::Format::RGBA16_FLOAT;
    hdrDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                    rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;

    // -------------------------------------------------------------------------
    // MODE 3 (Offline Ground-Truth Path Tracer via VK_KHR_ray_query)
    // -------------------------------------------------------------------------
    if (effectiveMode == RenderMode::PathTraceOffline && offlinePtPipeline_.valid() &&
        rtScene_->isReady()) {
        rhi::TextureDesc accDesc{};
        accDesc.extent = {vp.width, vp.height, 1u};
        accDesc.format = rhi::Format::RGBA32_FLOAT;
        accDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;

        const u32 curSample = ptAccumSampleCount_;
        const auto rgAccum = rg.importTexture(
            "PtAccum", ptAccumTex_, accDesc,
            curSample > 0u ? rhi::TextureLayout::General : rhi::TextureLayout::Undefined,
            rhi::TextureLayout::General);
        const auto rgHdrRaw = rg.createTexture("PtHdrOut", hdrDesc);

        rg.addPass(
            "OfflinePathTracer_OpenPBR", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.writeStorageTexture(rgAccum);
                b.writeStorageTexture(rgHdrRaw);
            },
            [this, sceneBufs, vp, settings, curSample, rgAccum,
             rgHdrRaw](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                PathTraceParamsGpu pp{};
                pp.cameraAddr = sceneBufs.cameraAddr;
                pp.rtMeshesAddr = rtScene_->rtMeshesAddr();
                pp.rtInstancesAddr = rtScene_->rtInstancesAddr();
                pp.materialsAddr = sceneBufs.materialsAddr;
                pp.lightsAddr = sceneBufs.lightsAddr;
                pp.skyAddr = sceneBufs.skyAddr;
                pp.lightCount = sceneBufs.lightCount;
                pp.tlasIndex = rtScene_->tlasBindlessIndex();
                pp.accumStorageIndex =
                    device_->textureInfo(ctx.texture(rgAccum)).value().bindlessStorageIndex;
                pp.outHdrStorageIndex =
                    device_->textureInfo(ctx.texture(rgHdrRaw)).value().bindlessStorageIndex;
                pp.width = vp.width;
                pp.height = vp.height;
                pp.maxBounces = settings.maxBounces;
                pp.sampleIndex = curSample;
                pp.flags = settings.enableMultiScaleAtmosphere ? 1u : 0u;

                (void)device_->uploadBuffer(ptParamsBuf_, &pp, sizeof(pp));
                ResolvePushConstants push{device_->getBufferDeviceAddress(ptParamsBuf_)};
                cmd.bindComputePipeline(offlinePtPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });

        // ToneMapAgX directly from unbiased accumulated HDR
        rg.addPass(
            "ToneMapAgX_PT", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgHdrRaw, rhi::PipelineStage::ComputeShader);
                b.writeStorageTexture(rgOutLdr);
            },
            [this, vp, settings, rgHdrRaw, rgOutLdr](const graph::RenderGraphContext& ctx,
                                                     rhi::CommandList& cmd) {
                ToneMapPushConstants tpc{};
                tpc.exposureBufferAddr = device_->getBufferDeviceAddress(exposureBuf_);
                tpc.hdrSampledIndex =
                    device_->textureInfo(ctx.texture(rgHdrRaw)).value().bindlessSampledIndex;
                tpc.outLdrStorageIndex =
                    device_->textureInfo(ctx.texture(rgOutLdr)).value().bindlessStorageIndex;
                tpc.width = vp.width;
                tpc.height = vp.height;
                tpc.toneMapOp = static_cast<u32>(settings.toneMapper);
                tpc.manualExposure = std::exp2(settings.exposureBias);
                tpc.useAutoExposure = 0u;
                cmd.bindComputePipeline(toneMapPipeline_);
                cmd.pushConstants(tpc);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });

        st = rg.compile(device_);
        if (!st.isOk()) {
            return st;
        }
        auto cmdRes = device_->beginCommandList(rhi::QueueType::Graphics);
        if (!cmdRes) {
            return cmdRes.status();
        }
        auto allocsRes = rg.execute(*device_, *cmdRes.value(), profiler);
        if (!allocsRes) {
            return allocsRes.status();
        }
        st = device_->submitAndWait(cmdRes.takeValue());
        allocsRes.value().release(*device_);
        if (st.isOk()) {
            ++ptAccumSampleCount_;
        }
        return st;
    }

    // -------------------------------------------------------------------------
    // MODE 1 (Pure Raster) & MODE 2 (Hybrid: VisibilityBuffer + RayQuery)
    // -------------------------------------------------------------------------
    VisibilityBufferSettings visSettings{};
    visSettings.enableFrustumCull = settings.enableFrustumCull;
    visSettings.enableNormalConeCull = settings.enableNormalConeCull;
    visSettings.enableHizOcclusionCull = settings.enableHizOcclusionCull;
    visSettings.preferMeshShaders = settings.preferMeshShaders;

    VisibilityPassOutputs visOut{};
    st = visPipeline_.addPasses(rg, scene, vp, visSettings, visOut);
    if (!st.isOk()) {
        return st;
    }

    if (settings.enablePick) {
        visPipeline_.addPickPass(rg, scene, visOut, vp, settings.pickPixelX, settings.pickPixelY);
    }

    // Direct Visibility Debug Views (MeshletId, DagLodLevel, NormalCone, DepthLinear)
    if (settings.debugView == debug::DebugViewMode::MeshletId ||
        settings.debugView == debug::DebugViewMode::DagLodLevel ||
        settings.debugView == debug::DebugViewMode::NormalCone ||
        settings.debugView == debug::DebugViewMode::DepthLinear) {
        visPipeline_.addDebugViewPass(rg, scene, visOut, rgOutLdr, vp, settings.debugView);
    } else {
        const auto rgHdrRaw = rg.createTexture("HdrLitRaw", hdrDesc);

        rhi::TextureDesc mvDesc{};
        mvDesc.extent = {vp.width, vp.height, 1u};
        mvDesc.format = rhi::Format::RG16_FLOAT;
        mvDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
        const auto rgMotion = rg.createTexture("MotionVectors", mvDesc);

        graph::RgTextureHandle rgDenoisedOverride{};
        graph::RgTextureHandle rgLinearDepthForHooks{};

        if (effectiveMode == RenderMode::PathTraceRealtime && wfPrimaryPipeline_.valid() &&
            restirDiInitialPipeline_.valid() && restirDiReusePipeline_.valid() &&
            wfTracePipeline_.valid() && restirGiReusePipeline_.valid() &&
            svgfTemporalPipeline_.valid() && svgfAtrousPipeline_.valid() && rtScene_->isReady()) {
            const u32 curSlot = rtPtPingPong_;
            const u32 prevSlot = rtPtPingPong_ ^ 1u;
            const bool rtHistValid = rtPtHistoryValid_;
            const u32 maxRays = vp.width * vp.height;

            rhi::TextureDesc guideDesc = hdrDesc;
            rhi::TextureDesc depthGuideDesc{};
            depthGuideDesc.extent = {vp.width, vp.height, 1u};
            depthGuideDesc.format = rhi::Format::R32_FLOAT;
            depthGuideDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;

            const auto rgAlbedo = rg.createTexture("PtAlbedoGuide", guideDesc);
            const auto rgNormRough = rg.createTexture("PtNormalRoughGuide", guideDesc);
            const auto rgLinDepth = rg.createTexture("PtLinearDepthGuide", depthGuideDesc);
            const auto rgEmission = rg.createTexture("PtEmissionGuide", guideDesc);
            const auto rgDirect = rg.createTexture("PtDirectRestirDi", hdrDesc);
            rgLinearDepthForHooks = rgLinDepth;

            rhi::BufferDesc dummyBuf{};
            const auto rgSurfaces = rg.importBuffer("WfSurfaces", wfSurfacesBuf_, dummyBuf);
            const auto rgRayQueue = rg.importBuffer("WfRayQueue", wfRayQueueBuf_, dummyBuf);
            const auto rgSortedQueue =
                rg.importBuffer("WfSortedRayQueue", wfSortedRayQueueBuf_, dummyBuf);
            const auto rgQueueCnt = rg.importBuffer("WfQueueCounter", wfQueueCounterBuf_, dummyBuf);
            const auto rgBucketCnt =
                rg.importBuffer("WfBucketCounts", wfBucketCountsBuf_, dummyBuf);
            const auto rgBucketOff =
                rg.importBuffer("WfBucketOffsets", wfBucketOffsetsBuf_, dummyBuf);
            const auto rgDiCur = rg.importBuffer("RestirDiCur", restirDiCurBuf_, dummyBuf);
            const auto rgDiOut =
                rg.importBuffer("RestirDiOut", restirDiHistoryBuf_[curSlot], dummyBuf);
            const auto rgGiCur = rg.importBuffer("RestirGiCur", restirGiCurBuf_, dummyBuf);
            const auto rgGiOut =
                rg.importBuffer("RestirGiOut", restirGiHistoryBuf_[curSlot], dummyBuf);

            rhi::TextureDesc momDesc{};
            momDesc.extent = {vp.width, vp.height, 1u};
            momDesc.format = rhi::Format::RGBA32_FLOAT;
            momDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;

            const auto rgSvgfColCur =
                rg.importTexture("SvgfColorCur", svgfColorHistory_[curSlot], hdrDesc,
                                 rhi::TextureLayout::Undefined, rhi::TextureLayout::ShaderReadOnly);
            const auto rgSvgfMomCur =
                rg.importTexture("SvgfMomentsCur", svgfMomentsHistory_[curSlot], momDesc,
                                 rhi::TextureLayout::Undefined, rhi::TextureLayout::ShaderReadOnly);
            const auto rgSvgfNdCur =
                rg.importTexture("SvgfNormDepthCur", svgfNormalDepthHistory_[curSlot], momDesc,
                                 rhi::TextureLayout::Undefined, rhi::TextureLayout::ShaderReadOnly);

            graph::RgTextureHandle rgSvgfColPrev{};
            graph::RgTextureHandle rgSvgfMomPrev{};
            graph::RgTextureHandle rgSvgfNdPrev{};
            if (rtHistValid) {
                rgSvgfColPrev = rg.importTexture(
                    "SvgfColorPrev", svgfColorHistory_[prevSlot], hdrDesc,
                    rhi::TextureLayout::ShaderReadOnly, rhi::TextureLayout::ShaderReadOnly);
                rgSvgfMomPrev = rg.importTexture(
                    "SvgfMomentsPrev", svgfMomentsHistory_[prevSlot], momDesc,
                    rhi::TextureLayout::ShaderReadOnly, rhi::TextureLayout::ShaderReadOnly);
                rgSvgfNdPrev = rg.importTexture(
                    "SvgfNormDepthPrev", svgfNormalDepthHistory_[prevSlot], momDesc,
                    rhi::TextureLayout::ShaderReadOnly, rhi::TextureLayout::ShaderReadOnly);
            }

            // 1. Clear Wavefront counters & initial GI reservoir buffer
            rg.addPass(
                "WavefrontClearQueues", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.writeBuffer(rgQueueCnt, rhi::PipelineStage::Transfer,
                                  rhi::AccessFlags::TransferWrite);
                    b.writeBuffer(rgBucketCnt, rhi::PipelineStage::Transfer,
                                  rhi::AccessFlags::TransferWrite);
                    b.writeBuffer(rgGiCur, rhi::PipelineStage::Transfer,
                                  rhi::AccessFlags::TransferWrite);
                },
                [this, maxRays](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                    cmd.fillBuffer(wfQueueCounterBuf_, 0ull, 16ull, 0u);
                    cmd.fillBuffer(wfBucketCountsBuf_, 0ull, 32ull * sizeof(u32), 0u);
                    cmd.fillBuffer(restirGiCurBuf_, 0ull,
                                   static_cast<u64>(maxRays) * 48ull, 0u);
                });

            // 2. WavefrontPrimary: Visibility Buffer -> G-Buffer guides + compacted ray queue
            rg.addPass(
                "WavefrontPrimary", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readSampledTexture(visOut.visBuffer, rhi::PipelineStage::ComputeShader);
                    b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.writeBuffer(rgSurfaces, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                    b.writeBuffer(rgRayQueue, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                    b.writeBuffer(rgQueueCnt, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite);
                    b.writeBuffer(rgBucketCnt, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite);
                    b.writeStorageTexture(rgAlbedo);
                    b.writeStorageTexture(rgNormRough);
                    b.writeStorageTexture(rgLinDepth);
                    b.writeStorageTexture(rgMotion);
                    b.writeStorageTexture(rgEmission);
                },
                [this, sceneBufs, vp, settings, visH = visOut.visBuffer, rgAlbedo, rgNormRough,
                 rgLinDepth, rgMotion, rgEmission](const graph::RenderGraphContext& ctx,
                                                   rhi::CommandList& cmd) {
                    WavefrontPrimaryParamsGpu wp{};
                    wp.cameraAddr = sceneBufs.cameraAddr;
                    wp.meshesAddr = sceneBufs.meshesAddr;
                    wp.instancesAddr = sceneBufs.instancesAddr;
                    wp.visibleClustersAddr =
                        device_->getBufferDeviceAddress(visPipeline_.visibleClustersBuffer());
                    wp.materialsAddr = sceneBufs.materialsAddr;
                    wp.skyAddr = sceneBufs.skyAddr;
                    wp.outSurfacesAddr = device_->getBufferDeviceAddress(wfSurfacesBuf_);
                    wp.outRayQueueAddr = device_->getBufferDeviceAddress(wfRayQueueBuf_);
                    wp.outQueueCounterAddr = device_->getBufferDeviceAddress(wfQueueCounterBuf_);
                    wp.outBucketCountsAddr = device_->getBufferDeviceAddress(wfBucketCountsBuf_);
                    wp.visBufferSampledIndex =
                        device_->textureInfo(ctx.texture(visH)).value().bindlessSampledIndex;
                    wp.outAlbedoStorageIndex =
                        device_->textureInfo(ctx.texture(rgAlbedo)).value().bindlessStorageIndex;
                    wp.outNormalRoughStorageIndex =
                        device_->textureInfo(ctx.texture(rgNormRough))
                            .value()
                            .bindlessStorageIndex;
                    wp.outDepthStorageIndex =
                        device_->textureInfo(ctx.texture(rgLinDepth)).value().bindlessStorageIndex;
                    wp.outMotionStorageIndex =
                        device_->textureInfo(ctx.texture(rgMotion)).value().bindlessStorageIndex;
                    wp.outEmissionStorageIndex =
                        device_->textureInfo(ctx.texture(rgEmission)).value().bindlessStorageIndex;
                    wp.width = vp.width;
                    wp.height = vp.height;
                    wp.flags = (settings.enableMultiScaleAtmosphere ? 1u : 0u) |
                               (device_->capabilities().hasShaderExecutionReordering ? 2u : 0u);

                    (void)device_->uploadBuffer(wfPrimaryParamsBuf_, &wp, sizeof(wp));
                    ResolvePushConstants push{device_->getBufferDeviceAddress(wfPrimaryParamsBuf_)};
                    cmd.bindComputePipeline(wfPrimaryPipeline_);
                    cmd.pushConstants(push);
                    cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                });

            // 3. Wavefront Material Bucket Sort (prefix sum + coherent scatter, SER companion)
            rg.addPass(
                "WavefrontMaterialSort_Prefix", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readBuffer(rgBucketCnt, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.writeBuffer(rgBucketOff, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                },
                [this, maxRays](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                    WavefrontSortParamsGpu sp{};
                    sp.inRaysAddr = device_->getBufferDeviceAddress(wfRayQueueBuf_);
                    sp.outSortedRaysAddr = device_->getBufferDeviceAddress(wfSortedRayQueueBuf_);
                    sp.queueCounterAddr = device_->getBufferDeviceAddress(wfQueueCounterBuf_);
                    sp.bucketCountsAddr = device_->getBufferDeviceAddress(wfBucketCountsBuf_);
                    sp.bucketOffsetsAddr = device_->getBufferDeviceAddress(wfBucketOffsetsBuf_);
                    sp.maxRays = maxRays;
                    (void)device_->uploadBuffer(wfSortParamsBuf_, &sp, sizeof(sp));
                    ResolvePushConstants push{device_->getBufferDeviceAddress(wfSortParamsBuf_)};
                    cmd.bindComputePipeline(wfBucketPrefixPipeline_);
                    cmd.pushConstants(push);
                    cmd.dispatch(1u, 1u, 1u);
                });

            rg.addPass(
                "WavefrontMaterialSort_Scatter", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readBuffer(rgRayQueue, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.readBuffer(rgQueueCnt, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.writeBuffer(rgBucketOff, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite);
                    b.writeBuffer(rgSortedQueue, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                },
                [this, maxRays](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                    ResolvePushConstants push{device_->getBufferDeviceAddress(wfSortParamsBuf_)};
                    cmd.bindComputePipeline(wfBucketScatterPipeline_);
                    cmd.pushConstants(push);
                    cmd.dispatch((maxRays + 63u) / 64u, 1u, 1u);
                });

            // 4. ReSTIR DI (Initial RIS + Spatio-Temporal Reuse)
            rg.addPass(
                "RestirDi_Initial", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readBuffer(rgSurfaces, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.writeBuffer(rgDiCur, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                },
                [this, sceneBufs, vp, settings, curSlot, prevSlot, rtHistValid, rgMotion,
                 rgDirect](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                    RestirDiParamsGpu dp{};
                    dp.cameraAddr = sceneBufs.cameraAddr;
                    dp.surfacesAddr = device_->getBufferDeviceAddress(wfSurfacesBuf_);
                    dp.materialsAddr = sceneBufs.materialsAddr;
                    dp.lightsAddr = sceneBufs.lightsAddr;
                    dp.rtMeshesAddr = rtScene_->rtMeshesAddr();
                    dp.rtInstancesAddr = rtScene_->rtInstancesAddr();
                    dp.prevReservoirsAddr =
                        device_->getBufferDeviceAddress(restirDiHistoryBuf_[prevSlot]);
                    dp.curReservoirsAddr = device_->getBufferDeviceAddress(restirDiCurBuf_);
                    dp.outReservoirsAddr =
                        device_->getBufferDeviceAddress(restirDiHistoryBuf_[curSlot]);
                    dp.lightCount = sceneBufs.lightCount;
                    dp.tlasIndex = rtScene_->tlasBindlessIndex();
                    dp.motionSampledIndex =
                        device_->textureInfo(ctx.texture(rgMotion)).value().bindlessSampledIndex;
                    dp.prevNormalDepthSampledIndex =
                        device_->textureInfo(svgfNormalDepthHistory_[prevSlot])
                            .value()
                            .bindlessSampledIndex;
                    dp.outDirectStorageIndex =
                        device_->textureInfo(ctx.texture(rgDirect)).value().bindlessStorageIndex;
                    dp.width = vp.width;
                    dp.height = vp.height;
                    dp.historyValid = rtHistValid ? 1u : 0u;
                    dp.enableRestir = settings.enableRestirDi ? 1u : 0u;

                    (void)device_->uploadBuffer(restirDiParamsBuf_, &dp, sizeof(dp));
                    ResolvePushConstants push{device_->getBufferDeviceAddress(restirDiParamsBuf_)};
                    cmd.bindComputePipeline(restirDiInitialPipeline_);
                    cmd.pushConstants(push);
                    cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                });

            rg.addPass(
                "RestirDi_SpatioTemporal", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readBuffer(rgSurfaces, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.readBuffer(rgDiCur, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.readSampledTexture(rgMotion, rhi::PipelineStage::ComputeShader);
                    if (rtHistValid) {
                        b.readSampledTexture(rgSvgfNdPrev, rhi::PipelineStage::ComputeShader);
                    }
                    b.writeBuffer(rgDiOut, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                    b.writeStorageTexture(rgDirect);
                },
                [this, vp](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                    ResolvePushConstants push{device_->getBufferDeviceAddress(restirDiParamsBuf_)};
                    cmd.bindComputePipeline(restirDiReusePipeline_);
                    cmd.pushConstants(push);
                    cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                });

            // 5. WavefrontTrace (compacted multi-bounce traversal -> initial ReSTIR GI reservoirs)
            rg.addPass(
                "WavefrontTrace_OpenPBR", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readBuffer(rgSortedQueue, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.readBuffer(rgQueueCnt, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.writeBuffer(rgGiCur, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                },
                [this, sceneBufs, settings, maxRays](const graph::RenderGraphContext&,
                                                     rhi::CommandList& cmd) {
                    WavefrontTraceParamsGpu tp{};
                    tp.cameraAddr = sceneBufs.cameraAddr;
                    tp.sortedRayQueueAddr = device_->getBufferDeviceAddress(wfSortedRayQueueBuf_);
                    tp.queueCounterAddr = device_->getBufferDeviceAddress(wfQueueCounterBuf_);
                    tp.materialsAddr = sceneBufs.materialsAddr;
                    tp.lightsAddr = sceneBufs.lightsAddr;
                    tp.skyAddr = sceneBufs.skyAddr;
                    tp.rtMeshesAddr = rtScene_->rtMeshesAddr();
                    tp.rtInstancesAddr = rtScene_->rtInstancesAddr();
                    tp.outGiReservoirsAddr = device_->getBufferDeviceAddress(restirGiCurBuf_);
                    tp.lightCount = sceneBufs.lightCount;
                    tp.tlasIndex = rtScene_->tlasBindlessIndex();
                    tp.maxRays = maxRays;
                    tp.maxBounces = std::max(1u, settings.maxBounces);
                    tp.flags = settings.enableMultiScaleAtmosphere ? 1u : 0u;

                    (void)device_->uploadBuffer(wfTraceParamsBuf_, &tp, sizeof(tp));
                    ResolvePushConstants push{device_->getBufferDeviceAddress(wfTraceParamsBuf_)};
                    cmd.bindComputePipeline(wfTracePipeline_);
                    cmd.pushConstants(push);
                    cmd.dispatch((maxRays + 63u) / 64u, 1u, 1u);
                });

            // 6. ReSTIR GI Spatio-Temporal Reuse + Final Radiance Combine
            rg.addPass(
                "RestirGi_SpatioTemporal", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readBuffer(rgSurfaces, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.readBuffer(rgGiCur, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.readSampledTexture(rgDirect, rhi::PipelineStage::ComputeShader);
                    b.readSampledTexture(rgMotion, rhi::PipelineStage::ComputeShader);
                    if (rtHistValid) {
                        b.readSampledTexture(rgSvgfNdPrev, rhi::PipelineStage::ComputeShader);
                    }
                    b.writeBuffer(rgGiOut, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                    b.writeStorageTexture(rgHdrRaw);
                },
                [this, sceneBufs, vp, settings, curSlot, prevSlot, rtHistValid, rgDirect, rgMotion,
                 rgHdrRaw](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                    RestirGiParamsGpu gp{};
                    gp.cameraAddr = sceneBufs.cameraAddr;
                    gp.surfacesAddr = device_->getBufferDeviceAddress(wfSurfacesBuf_);
                    gp.materialsAddr = sceneBufs.materialsAddr;
                    gp.rtMeshesAddr = rtScene_->rtMeshesAddr();
                    gp.rtInstancesAddr = rtScene_->rtInstancesAddr();
                    gp.prevGiReservoirsAddr =
                        device_->getBufferDeviceAddress(restirGiHistoryBuf_[prevSlot]);
                    gp.curGiReservoirsAddr = device_->getBufferDeviceAddress(restirGiCurBuf_);
                    gp.outGiReservoirsAddr =
                        device_->getBufferDeviceAddress(restirGiHistoryBuf_[curSlot]);
                    gp.tlasIndex = rtScene_->tlasBindlessIndex();
                    gp.directSampledIndex =
                        device_->textureInfo(ctx.texture(rgDirect)).value().bindlessSampledIndex;
                    gp.motionSampledIndex =
                        device_->textureInfo(ctx.texture(rgMotion)).value().bindlessSampledIndex;
                    gp.prevNormalDepthSampledIndex =
                        device_->textureInfo(svgfNormalDepthHistory_[prevSlot])
                            .value()
                            .bindlessSampledIndex;
                    gp.outNoisyHdrStorageIndex =
                        device_->textureInfo(ctx.texture(rgHdrRaw)).value().bindlessStorageIndex;
                    gp.width = vp.width;
                    gp.height = vp.height;
                    gp.historyValid = rtHistValid ? 1u : 0u;
                    gp.enableRestirGi = settings.enableRestirGi ? 1u : 0u;

                    (void)device_->uploadBuffer(restirGiParamsBuf_, &gp, sizeof(gp));
                    ResolvePushConstants push{device_->getBufferDeviceAddress(restirGiParamsBuf_)};
                    cmd.bindComputePipeline(restirGiReusePipeline_);
                    cmd.pushConstants(push);
                    cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                });

            // 7. Denoiser Stage: Custom DenoiserHook (NRD/OIDN) OR Native SVGF (Temporal + 3x À-Trous)
            if (denoiserHook_ != nullptr && settings.enableSvgf) {
                const auto rgHookOut = rg.createTexture("DenoiserHookOut", hdrDesc);
                DenoiserInputs dIn{};
                dIn.noisyHdr = rgHdrRaw;
                dIn.albedo = rgAlbedo;
                dIn.normalRoughness = rgNormRough;
                dIn.linearDepth = rgLinDepth;
                dIn.motionVectors = rgMotion;
                dIn.emission = rgEmission;
                dIn.outDenoisedHdr = rgHookOut;
                dIn.extent = vp;
                dIn.frameIndex = camera.frameIndex();
                dIn.resetHistory = !rtHistValid;
                st = denoiserHook_->addDenoisePasses(rg, dIn);
                if (!st.isOk()) {
                    return st;
                }
                rgDenoisedOverride = rgHookOut;
            } else if (settings.enableSvgf) {
                const auto rgAtrousA = rg.createTexture("SvgfAtrousA", hdrDesc);
                const auto rgAtrousB = rg.createTexture("SvgfAtrousB", hdrDesc);
                const auto rgSvgfOut = rg.createTexture("SvgfDenoisedHdr", hdrDesc);

                rg.addPass(
                    "SVGF_TemporalMoments", rhi::QueueType::Graphics,
                    [&](graph::PassBuilder& b) {
                        b.readSampledTexture(rgHdrRaw, rhi::PipelineStage::ComputeShader);
                        b.readSampledTexture(rgAlbedo, rhi::PipelineStage::ComputeShader);
                        b.readSampledTexture(rgNormRough, rhi::PipelineStage::ComputeShader);
                        b.readSampledTexture(rgLinDepth, rhi::PipelineStage::ComputeShader);
                        b.readSampledTexture(rgMotion, rhi::PipelineStage::ComputeShader);
                        b.readSampledTexture(rgEmission, rhi::PipelineStage::ComputeShader);
                        if (rtHistValid) {
                            b.readSampledTexture(rgSvgfColPrev, rhi::PipelineStage::ComputeShader);
                            b.readSampledTexture(rgSvgfMomPrev, rhi::PipelineStage::ComputeShader);
                            b.readSampledTexture(rgSvgfNdPrev, rhi::PipelineStage::ComputeShader);
                        }
                        b.writeStorageTexture(rgSvgfColCur);
                        b.writeStorageTexture(rgSvgfMomCur);
                        b.writeStorageTexture(rgSvgfNdCur);
                    },
                    [this, vp, prevSlot, rtHistValid, rgHdrRaw, rgAlbedo, rgNormRough, rgLinDepth,
                     rgMotion, rgEmission, rgSvgfColCur, rgSvgfMomCur,
                     rgSvgfNdCur](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                        SvgfTemporalPushGpu sp{};
                        sp.noisyHdrSampledIndex =
                            device_->textureInfo(ctx.texture(rgHdrRaw)).value().bindlessSampledIndex;
                        sp.albedoSampledIndex =
                            device_->textureInfo(ctx.texture(rgAlbedo)).value().bindlessSampledIndex;
                        sp.normalRoughSampledIndex =
                            device_->textureInfo(ctx.texture(rgNormRough))
                                .value()
                                .bindlessSampledIndex;
                        sp.depthSampledIndex =
                            device_->textureInfo(ctx.texture(rgLinDepth))
                                .value()
                                .bindlessSampledIndex;
                        sp.motionSampledIndex =
                            device_->textureInfo(ctx.texture(rgMotion)).value().bindlessSampledIndex;
                        sp.emissionSampledIndex =
                            device_->textureInfo(ctx.texture(rgEmission))
                                .value()
                                .bindlessSampledIndex;
                        sp.prevColorSampledIndex =
                            device_->textureInfo(svgfColorHistory_[prevSlot])
                                .value()
                                .bindlessSampledIndex;
                        sp.prevMomentsSampledIndex =
                            device_->textureInfo(svgfMomentsHistory_[prevSlot])
                                .value()
                                .bindlessSampledIndex;
                        sp.prevNormalDepthSampledIndex =
                            device_->textureInfo(svgfNormalDepthHistory_[prevSlot])
                                .value()
                                .bindlessSampledIndex;
                        sp.samplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
                        sp.outColorStorageIndex =
                            device_->textureInfo(ctx.texture(rgSvgfColCur))
                                .value()
                                .bindlessStorageIndex;
                        sp.outMomentsStorageIndex =
                            device_->textureInfo(ctx.texture(rgSvgfMomCur))
                                .value()
                                .bindlessStorageIndex;
                        sp.outNormalDepthStorageIndex =
                            device_->textureInfo(ctx.texture(rgSvgfNdCur))
                                .value()
                                .bindlessStorageIndex;
                        sp.width = vp.width;
                        sp.height = vp.height;
                        sp.historyValid = rtHistValid ? 1u : 0u;
                        cmd.bindComputePipeline(svgfTemporalPipeline_);
                        cmd.pushConstants(sp);
                        cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                    });

                auto addAtrousStep = [&](const char* passName, graph::RgTextureHandle srcH,
                                         graph::RgTextureHandle dstH, u32 stepSize, bool isFinal) {
                    const bool dbgVar =
                        (settings.debugView == debug::DebugViewMode::Variance);
                    rg.addPass(
                        passName, rhi::QueueType::Graphics,
                        [&](graph::PassBuilder& b) {
                            b.readSampledTexture(srcH, rhi::PipelineStage::ComputeShader);
                            b.readSampledTexture(rgAlbedo, rhi::PipelineStage::ComputeShader);
                            b.readSampledTexture(rgNormRough, rhi::PipelineStage::ComputeShader);
                            b.readSampledTexture(rgLinDepth, rhi::PipelineStage::ComputeShader);
                            b.readSampledTexture(rgEmission, rhi::PipelineStage::ComputeShader);
                            b.writeStorageTexture(dstH);
                        },
                        [this, vp, srcH, dstH, rgAlbedo, rgNormRough, rgLinDepth, rgEmission,
                         stepSize, isFinal,
                         dbgVar](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                            SvgfAtrousPushGpu ap{};
                            ap.srcColorVarSampledIndex =
                                device_->textureInfo(ctx.texture(srcH))
                                    .value()
                                    .bindlessSampledIndex;
                            ap.albedoSampledIndex =
                                device_->textureInfo(ctx.texture(rgAlbedo))
                                    .value()
                                    .bindlessSampledIndex;
                            ap.normalRoughSampledIndex =
                                device_->textureInfo(ctx.texture(rgNormRough))
                                    .value()
                                    .bindlessSampledIndex;
                            ap.depthSampledIndex =
                                device_->textureInfo(ctx.texture(rgLinDepth))
                                    .value()
                                    .bindlessSampledIndex;
                            ap.emissionSampledIndex =
                                device_->textureInfo(ctx.texture(rgEmission))
                                    .value()
                                    .bindlessSampledIndex;
                            ap.outColorVarStorageIndex =
                                device_->textureInfo(ctx.texture(dstH))
                                    .value()
                                    .bindlessStorageIndex;
                            ap.width = vp.width;
                            ap.height = vp.height;
                            ap.stepSize = stepSize;
                            ap.isFinalPass = isFinal ? 1u : 0u;
                            ap.debugVariance = dbgVar ? 1u : 0u;
                            cmd.bindComputePipeline(svgfAtrousPipeline_);
                            cmd.pushConstants(ap);
                            cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                        });
                };

                addAtrousStep("SVGF_Atrous_Step1", rgSvgfColCur, rgAtrousA, 1u, false);
                addAtrousStep("SVGF_Atrous_Step2", rgAtrousA, rgAtrousB, 2u, false);
                addAtrousStep("SVGF_Atrous_Step4_Remod", rgAtrousB, rgSvgfOut, 4u, true);
                rgDenoisedOverride = rgSvgfOut;
            }
        } else if (effectiveMode == RenderMode::Hybrid && hybridPipeline_.valid() &&
                   rtScene_->isReady()) {
            // Mode 2 — Hybrid: Visibility Buffer primary + VK_KHR_ray_query soft shadows & reflections/GI
            rg.addPass(
                "HybridLighting_RayQuery_OpenPBR", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readSampledTexture(visOut.visBuffer, rhi::PipelineStage::ComputeShader);
                    b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.writeStorageTexture(rgHdrRaw);
                    b.writeStorageTexture(rgMotion);
                },
                [this, sceneBufs, vp, settings, visH = visOut.visBuffer, rgHdrRaw,
                 rgMotion](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                    HybridParamsGpu hp{};
                    hp.cameraAddr = sceneBufs.cameraAddr;
                    hp.meshesAddr = sceneBufs.meshesAddr;
                    hp.instancesAddr = sceneBufs.instancesAddr;
                    hp.visibleClustersAddr =
                        device_->getBufferDeviceAddress(visPipeline_.visibleClustersBuffer());
                    hp.rtMeshesAddr = rtScene_->rtMeshesAddr();
                    hp.rtInstancesAddr = rtScene_->rtInstancesAddr();
                    hp.materialsAddr = sceneBufs.materialsAddr;
                    hp.lightsAddr = sceneBufs.lightsAddr;
                    hp.skyAddr = sceneBufs.skyAddr;
                    hp.lightCount = sceneBufs.lightCount;
                    hp.tlasIndex = rtScene_->tlasBindlessIndex();
                    hp.visBufferSampledIndex =
                        device_->textureInfo(ctx.texture(visH)).value().bindlessSampledIndex;
                    hp.outHdrStorageIndex =
                        device_->textureInfo(ctx.texture(rgHdrRaw)).value().bindlessStorageIndex;
                    hp.outMotionStorageIndex =
                        device_->textureInfo(ctx.texture(rgMotion)).value().bindlessStorageIndex;
                    hp.width = vp.width;
                    hp.height = vp.height;
                    hp.flags = settings.enableMultiScaleAtmosphere ? 1u : 0u;

                    (void)device_->uploadBuffer(hybridParamsBuf_, &hp, sizeof(hp));
                    ResolvePushConstants push{device_->getBufferDeviceAddress(hybridParamsBuf_)};
                    cmd.bindComputePipeline(hybridPipeline_);
                    cmd.pushConstants(push);
                    cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                });
        } else {
            // Mode 1 — Pure Raster: Shadow Map + GTAO + VisibilityResolve (OpenPBR)
            graph::RgTextureHandle rgShadowMap{};
            if (settings.enableShadows) {
                rhi::TextureDesc smDesc{};
                smDesc.extent = {shadowMapResolution_, shadowMapResolution_, 1u};
                smDesc.format = rhi::Format::D32_FLOAT;
                smDesc.usage =
                    rhi::TextureUsage::DepthStencilAttachment | rhi::TextureUsage::Sampled;
                rgShadowMap = rg.createTexture("DirectionalShadowMap", smDesc);

                rg.addPass(
                    "DirectionalShadowMap", rhi::QueueType::Graphics,
                    [&](graph::PassBuilder& b) { b.writeDepthAttachment(rgShadowMap); },
                    [this, sceneBufs, shadowVP, rgShadowMap](const graph::RenderGraphContext& ctx,
                                                             rhi::CommandList& cmd) {
                        rhi::RenderingAttachment depthAtt{};
                        depthAtt.texture = ctx.texture(rgShadowMap);
                        depthAtt.layout = rhi::TextureLayout::DepthStencilAttachment;
                        depthAtt.loadOp = rhi::LoadOp::Clear;
                        depthAtt.storeOp = rhi::StoreOp::Store;
                        depthAtt.clearDepthStencil = {0.0f, 0u};

                        rhi::RenderingInfo ri{};
                        ri.renderArea = {{0, 0}, {shadowMapResolution_, shadowMapResolution_}};
                        ri.hasDepthAttachment = true;
                        ri.depthAttachment = depthAtt;

                        cmd.beginRendering(ri);
                        cmd.setViewport(Viewport{0.0f, 0.0f, static_cast<f32>(shadowMapResolution_),
                                                 static_cast<f32>(shadowMapResolution_), 0.0f,
                                                 1.0f});
                        cmd.setScissor(Rect2D{{0, 0}, {shadowMapResolution_, shadowMapResolution_}});
                        cmd.bindGraphicsPipeline(shadowPipeline_);

                        ShadowPushConstants spc{};
                        spc.lightViewProj = shadowVP;
                        spc.meshesAddr = sceneBufs.meshesAddr;
                        spc.instancesAddr = sceneBufs.instancesAddr;
                        spc.tasksAddr = sceneBufs.clusterTasksAddr;
                        spc.taskCount = sceneBufs.totalClusterTasks;
                        cmd.pushConstants(spc);

                        for (u32 t = 0u; t < sceneBufs.totalClusterTasks; ++t) {
                            cmd.draw(124u * 3u, 1u, 0u, t);
                        }
                        cmd.endRendering();
                    });
            }

            graph::RgTextureHandle rgGtao{};
            if (settings.enableGtao) {
                rhi::TextureDesc aoDesc{};
                aoDesc.extent = {vp.width, vp.height, 1u};
                aoDesc.format = rhi::Format::R16_FLOAT;
                aoDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
                rgGtao = rg.createTexture("GTAO", aoDesc);

                rg.addPass(
                    "GTAO", rhi::QueueType::Graphics,
                    [&](graph::PassBuilder& b) {
                        b.readTexture(visOut.depthBuffer, rhi::PipelineStage::ComputeShader,
                                      rhi::AccessFlags::ShaderRead,
                                      rhi::TextureLayout::DepthStencilReadOnly);
                        b.writeStorageTexture(rgGtao);
                    },
                    [this, sceneBufs, vp, depthH = visOut.depthBuffer,
                     rgGtao](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                        GtaoPushConstants gpc{};
                        gpc.cameraAddr = sceneBufs.cameraAddr;
                        gpc.depthSampledIndex =
                            device_->textureInfo(ctx.texture(depthH)).value().bindlessSampledIndex;
                        gpc.outAoStorageIndex =
                            device_->textureInfo(ctx.texture(rgGtao)).value().bindlessStorageIndex;
                        gpc.width = vp.width;
                        gpc.height = vp.height;
                        cmd.bindComputePipeline(gtaoPipeline_);
                        cmd.pushConstants(gpc);
                        cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                    });
            }

            rg.addPass(
                "VisibilityResolve_OpenPBR", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readSampledTexture(visOut.visBuffer, rhi::PipelineStage::ComputeShader);
                    b.readTexture(visOut.depthBuffer, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderRead,
                                  rhi::TextureLayout::DepthStencilReadOnly);
                    b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    if (settings.enableShadows && rgShadowMap.valid()) {
                        b.readTexture(rgShadowMap, rhi::PipelineStage::ComputeShader,
                                      rhi::AccessFlags::ShaderRead,
                                      rhi::TextureLayout::DepthStencilReadOnly);
                    }
                    if (settings.enableGtao && rgGtao.valid()) {
                        b.readSampledTexture(rgGtao, rhi::PipelineStage::ComputeShader);
                    }
                    b.writeStorageTexture(rgHdrRaw);
                    b.writeStorageTexture(rgMotion);
                },
                [this, sceneBufs, shadowVP, vp, settings, visH = visOut.visBuffer,
                 depthH = visOut.depthBuffer, rgShadowMap, rgGtao, rgHdrRaw,
                 rgMotion](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                    ResolveScenePointers rp{};
                    rp.cameraAddr = sceneBufs.cameraAddr;
                    rp.meshesAddr = sceneBufs.meshesAddr;
                    rp.instancesAddr = sceneBufs.instancesAddr;
                    rp.visibleClustersAddr =
                        device_->getBufferDeviceAddress(visPipeline_.visibleClustersBuffer());
                    rp.materialsAddr = sceneBufs.materialsAddr;
                    rp.lightsAddr = sceneBufs.lightsAddr;
                    rp.skyAddr = sceneBufs.skyAddr;
                    rp.shadowViewProj = shadowVP;
                    rp.lightCount = sceneBufs.lightCount;
                    rp.visBufferSampledIndex =
                        device_->textureInfo(ctx.texture(visH)).value().bindlessSampledIndex;
                    rp.depthSampledIndex =
                        device_->textureInfo(ctx.texture(depthH)).value().bindlessSampledIndex;
                    rp.shadowMapSampledIndex =
                        (settings.enableShadows && rgShadowMap.valid())
                            ? device_->textureInfo(ctx.texture(rgShadowMap))
                                  .value()
                                  .bindlessSampledIndex
                            : kInvalidBindlessIndex;
                    rp.shadowSamplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
                    rp.gtaoSampledIndex =
                        (settings.enableGtao && rgGtao.valid())
                            ? device_->textureInfo(ctx.texture(rgGtao)).value().bindlessSampledIndex
                            : kInvalidBindlessIndex;
                    rp.outHdrStorageIndex =
                        device_->textureInfo(ctx.texture(rgHdrRaw)).value().bindlessStorageIndex;
                    rp.outMotionStorageIndex =
                        device_->textureInfo(ctx.texture(rgMotion)).value().bindlessStorageIndex;
                    rp.width = vp.width;
                    rp.height = vp.height;
                    rp.flags = (settings.enableShadows ? 1u : 0u) |
                               (settings.enableGtao ? 2u : 0u) |
                               (settings.enableMultiScaleAtmosphere ? 4u : 0u);
                    rp.debugViewMode = static_cast<u32>(settings.debugView);

                    (void)device_->uploadBuffer(resolveParamsBuf_, &rp, sizeof(rp));

                    ResolvePushConstants rpc{device_->getBufferDeviceAddress(resolveParamsBuf_)};
                    cmd.bindComputePipeline(resolvePipeline_);
                    cmd.pushConstants(rpc);
                    cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                });
        }

        // 5. UpscalerHook (DLSS-RR/FSR/XeSS) OR Native TAA Pass
        graph::RgTextureHandle rgHdrCurrent =
            rgDenoisedOverride.valid() ? rgDenoisedOverride : rgHdrRaw;
        if (upscalerHook_ != nullptr) {
            const auto rgUpscaled = rg.createTexture("UpscalerHookOut", hdrDesc);
            UpscalerInputs uIn{};
            uIn.inputHdr = rgHdrCurrent;
            uIn.motionVectors = rgMotion;
            uIn.linearDepth = rgLinearDepthForHooks.valid() ? rgLinearDepthForHooks : visOut.depthBuffer;
            uIn.outUpscaledHdr = rgUpscaled;
            uIn.renderExtent = vp;
            uIn.displayExtent = vp;
            uIn.jitterNdcX = camera.currentJitterNdc().x;
            uIn.jitterNdcY = camera.currentJitterNdc().y;
            uIn.frameIndex = camera.frameIndex();
            uIn.resetHistory = !taaHistoryValid_;
            st = upscalerHook_->addUpscalePasses(rg, uIn);
            if (!st.isOk()) {
                return st;
            }
            rgHdrCurrent = rgUpscaled;
        } else if (settings.enableTaa) {
            const auto rgTaaHistory = rg.importTexture(
                "TaaHistory", taaHistoryTex_, hdrDesc,
                taaHistoryValid_ ? rhi::TextureLayout::ShaderReadOnly
                                 : rhi::TextureLayout::Undefined,
                rhi::TextureLayout::ShaderReadOnly);
            const auto rgHdrTaa = rg.createTexture("HdrTaaResolved", hdrDesc);

            const bool histValid = taaHistoryValid_;
            rg.addPass(
                "TAA", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readSampledTexture(rgHdrCurrent, rhi::PipelineStage::ComputeShader);
                    b.readSampledTexture(rgMotion, rhi::PipelineStage::ComputeShader);
                    if (histValid) {
                        b.readSampledTexture(rgTaaHistory, rhi::PipelineStage::ComputeShader);
                    }
                    b.writeStorageTexture(rgHdrTaa);
                },
                [this, vp, histValid, rgHdrCurrent, rgTaaHistory, rgMotion,
                 rgHdrTaa](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                    TaaPushConstants tpc{};
                    tpc.currentHdrSampledIndex =
                        device_->textureInfo(ctx.texture(rgHdrCurrent))
                            .value()
                            .bindlessSampledIndex;
                    tpc.historyHdrSampledIndex =
                        device_->textureInfo(ctx.texture(rgTaaHistory))
                            .value()
                            .bindlessSampledIndex;
                    tpc.motionSampledIndex =
                        device_->textureInfo(ctx.texture(rgMotion)).value().bindlessSampledIndex;
                    tpc.samplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
                    tpc.outHdrStorageIndex =
                        device_->textureInfo(ctx.texture(rgHdrTaa)).value().bindlessStorageIndex;
                    tpc.width = vp.width;
                    tpc.height = vp.height;
                    tpc.historyValid = histValid ? 1u : 0u;
                    cmd.bindComputePipeline(taaPipeline_);
                    cmd.pushConstants(tpc);
                    cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                });

            // Copy resolved HDR into persistent history for next frame
            rg.addPass(
                "UpdateTaaHistory", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readSampledTexture(rgHdrTaa, rhi::PipelineStage::ComputeShader);
                    b.writeStorageTexture(rgTaaHistory);
                },
                [this, vp, rgHdrTaa, rgTaaHistory](const graph::RenderGraphContext& ctx,
                                                   rhi::CommandList& cmd) {
                    // Reuse TAA shader with historyValid=0 as a fast HDR copy into history
                    TaaPushConstants copyPc{};
                    copyPc.currentHdrSampledIndex =
                        device_->textureInfo(ctx.texture(rgHdrTaa)).value().bindlessSampledIndex;
                    copyPc.historyHdrSampledIndex = copyPc.currentHdrSampledIndex;
                    copyPc.motionSampledIndex = copyPc.currentHdrSampledIndex;
                    copyPc.samplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
                    copyPc.outHdrStorageIndex =
                        device_->textureInfo(ctx.texture(rgTaaHistory))
                            .value()
                            .bindlessStorageIndex;
                    copyPc.width = vp.width;
                    copyPc.height = vp.height;
                    copyPc.historyValid = 0u;
                    cmd.bindComputePipeline(taaPipeline_);
                    cmd.pushConstants(copyPc);
                    cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                });

            rgHdrCurrent = rgHdrTaa;
            taaHistoryValid_ = true;
        }

        // 6. Auto-Exposure Pass
        rhi::BufferDesc expDummy{};
        const auto rgExpBuf = rg.importBuffer("AutoExposureBuffer", exposureBuf_, expDummy);
        if (settings.enableAutoExposure) {
            rg.addPass(
                "AutoExposure", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readSampledTexture(rgHdrCurrent, rhi::PipelineStage::ComputeShader);
                    b.writeBuffer(rgExpBuf, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                },
                [this, vp, settings, rgHdrCurrent](const graph::RenderGraphContext& ctx,
                                                   rhi::CommandList& cmd) {
                    AutoExposurePushConstants epc{};
                    epc.exposureBufferAddr = device_->getBufferDeviceAddress(exposureBuf_);
                    epc.hdrSampledIndex =
                        device_->textureInfo(ctx.texture(rgHdrCurrent))
                            .value()
                            .bindlessSampledIndex;
                    epc.width = vp.width;
                    epc.height = vp.height;
                    epc.adaptSpeed = 0.25f;
                    epc.exposureBias = settings.exposureBias;
                    cmd.bindComputePipeline(autoExposurePipeline_);
                    cmd.pushConstants(epc);
                    cmd.dispatch(1u, 1u, 1u);
                });
        }

        // 7. Bloom Pass (optional)
        if (settings.enableBloom) {
            const auto rgBloomTemp = rg.createTexture("BloomExtractBlur", hdrDesc);
            const auto rgHdrBloomed = rg.createTexture("HdrBloomed", hdrDesc);

            rg.addPass(
                "BloomExtractBlur", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readSampledTexture(rgHdrCurrent, rhi::PipelineStage::ComputeShader);
                    b.writeStorageTexture(rgBloomTemp);
                },
                [this, vp, settings, rgHdrCurrent,
                 rgBloomTemp](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                    BloomPushConstants bpc{};
                    bpc.srcSampledIndex =
                        device_->textureInfo(ctx.texture(rgHdrCurrent))
                            .value()
                            .bindlessSampledIndex;
                    bpc.dstStorageIndex =
                        device_->textureInfo(ctx.texture(rgBloomTemp))
                            .value()
                            .bindlessStorageIndex;
                    bpc.width = vp.width;
                    bpc.height = vp.height;
                    bpc.threshold = settings.bloomThreshold;
                    bpc.intensity = settings.bloomIntensity;
                    bpc.passMode = 0u;
                    cmd.bindComputePipeline(bloomPipeline_);
                    cmd.pushConstants(bpc);
                    cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                });

            rg.addPass(
                "BloomComposite", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readSampledTexture(rgHdrCurrent, rhi::PipelineStage::ComputeShader);
                    b.readSampledTexture(rgBloomTemp, rhi::PipelineStage::ComputeShader);
                    b.writeStorageTexture(rgHdrBloomed);
                },
                [this, vp, settings, rgHdrCurrent, rgBloomTemp,
                 rgHdrBloomed](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                    BloomPushConstants bpc{};
                    bpc.srcSampledIndex =
                        device_->textureInfo(ctx.texture(rgHdrCurrent))
                            .value()
                            .bindlessSampledIndex;
                    bpc.dstStorageIndex =
                        device_->textureInfo(ctx.texture(rgHdrBloomed))
                            .value()
                            .bindlessStorageIndex;
                    bpc.bloomSampledIndex =
                        device_->textureInfo(ctx.texture(rgBloomTemp))
                            .value()
                            .bindlessSampledIndex;
                    bpc.width = vp.width;
                    bpc.height = vp.height;
                    bpc.threshold = settings.bloomThreshold;
                    bpc.intensity = settings.bloomIntensity;
                    bpc.passMode = 1u;
                    cmd.bindComputePipeline(bloomPipeline_);
                    cmd.pushConstants(bpc);
                    cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                });

            rgHdrCurrent = rgHdrBloomed;
        }

        // 8. AgX / ACES Tone Mapping + sRGB OETF
        rg.addPass(
            "ToneMapAgX", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgHdrCurrent, rhi::PipelineStage::ComputeShader);
                if (settings.enableAutoExposure) {
                    b.readBuffer(rgExpBuf, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                }
                b.writeStorageTexture(rgOutLdr);
            },
            [this, vp, settings, rgHdrCurrent,
             rgOutLdr](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                ToneMapPushConstants tpc{};
                tpc.exposureBufferAddr = device_->getBufferDeviceAddress(exposureBuf_);
                tpc.hdrSampledIndex =
                    device_->textureInfo(ctx.texture(rgHdrCurrent)).value().bindlessSampledIndex;
                tpc.outLdrStorageIndex =
                    device_->textureInfo(ctx.texture(rgOutLdr)).value().bindlessStorageIndex;
                tpc.width = vp.width;
                tpc.height = vp.height;
                tpc.toneMapOp = static_cast<u32>(settings.toneMapper);
                tpc.manualExposure = std::exp2(settings.exposureBias);
                tpc.useAutoExposure = settings.enableAutoExposure ? 1u : 0u;
                cmd.bindComputePipeline(toneMapPipeline_);
                cmd.pushConstants(tpc);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });
    }

    st = rg.compile(device_);
    if (!st.isOk()) {
        return st;
    }

    auto cmdRes = device_->beginCommandList(rhi::QueueType::Graphics);
    if (!cmdRes) {
        return cmdRes.status();
    }
    auto allocsRes = rg.execute(*device_, *cmdRes.value(), profiler);
    if (!allocsRes) {
        return allocsRes.status();
    }
    st = device_->submitAndWait(cmdRes.takeValue());
    allocsRes.value().release(*device_);
    if (st.isOk() && settings.enablePick) {
        lastPickResult_ = visPipeline_.readPickResult(camera.worldPosition());
    }
    if (st.isOk() && effectiveMode == RenderMode::PathTraceRealtime && wfPrimaryPipeline_.valid() &&
        rtScene_ && rtScene_->isReady()) {
        rtPtHistoryValid_ = true;
        rtPtPingPong_ ^= 1u;
    }
    return st;
}

} // namespace cyveyl::renderer
