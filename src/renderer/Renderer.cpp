#include "LightHistory.h"
#include "debug/Trace.h"
namespace {
CYVEYL_TRACE_VALUE_DEFINE(kTraceFrameMode, "Cyveyl.Frame.requestedMode", "mode", UInt64);
CYVEYL_TRACE_VALUE_DEFINE(kTraceFrameWidth, "Cyveyl.Frame.width", "pixels", UInt64);
CYVEYL_TRACE_VALUE_DEFINE(kTraceFrameHeight, "Cyveyl.Frame.height", "pixels", UInt64);
}
#include "cyveyl/renderer/Renderer.h"
#include "cyveyl/core/Path.h"

#include "cyveyl/core/Log.h"
#include "cyveyl/scene/TextureManager.h"

#include <cyskalyr/conventions/Projection.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <mutex>
#include <span>
#include <vector>

namespace cyveyl::renderer {

namespace {

struct GpuShadowInstance { // SceneData.slang
    cyskalyr::Mat4 modelMatrix{};
    u32 meshIndex = 0u;
    u32 materialIndex = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};
constexpr u32 kMaxShadowViews = 8u; // 4 cascades, then 4 local lights
constexpr u32 kFirstLocalShadowView = 4u;
constexpr u32 kShadowVerticesPerCluster = 124u * 3u;
struct ShadowCasterParamsGpu { // ShadowCasters.slang
    cyskalyr::Mat4 views[kMaxShadowViews]{};
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 tasksAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 massiveInstancesAddr = 0ull;
    u64 massiveTasksAddr = 0ull;
    u64 listAddr = 0ull;
    u64 drawsAddr = 0ull;
    u32 taskCount = 0u;
    u32 taskStride = 0u;
    u32 listStride = 0u;
    u32 drawnViews = 0u;
    u32 massiveViews = 0u;
    u32 testCutouts = 0u;
};
struct ShadowDrawPushGpu { // Shadows.slang
    cyskalyr::Mat4 lightViewProj{};
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 tasksAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 massiveInstancesAddr = 0ull;
    u64 massiveTasksAddr = 0ull;
    u64 listAddr = 0ull;
    u32 first = 0u;
    u32 casters = 0u; // kShadowCasters...
};
constexpr u32 kShadowCastersWhole = 0u;
constexpr u32 kShadowCastersTested = 1u;
constexpr u32 kShadowCastersAll = 2u;
struct MassiveShadowParamsGpu { // MassiveInstancing.slang
    u64 castersAddr = 0ull;
    u64 batchesAddr = 0ull;
    u64 outCountsAddr = 0ull;
    u64 outStatsAddr = 0ull;
    u32 maxInstances = 0u;
    u32 maxTasks = 0u;
};
struct MassiveShadowPushGpu {
    u64 paramsAddr = 0ull;
    u32 batchIndex = 0u;
    u32 firstInstance = 0u;
};
struct ShadowUploadGpu {
    ShadowCasterParamsGpu casters{};
    MassiveShadowParamsGpu massive{};
};

struct GtaoPushConstants {
    u64 cameraAddr = 0ull;
    u32 depthSampledIndex = 0u;
    u32 outAoStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    f32 radiusWorld = 120.0f; // cm
    f32 bias = 0.08f;
};

struct GpuDdgiVolume {
    cyskalyr::Vec4 originCamRelAndSpacing{0.0f, 0.0f, 0.0f, 200.0f}; // cm
    u32 gridDimX = 8u;
    u32 gridDimY = 8u; // = kDdgiGridX / kDdgiGridY / kDdgiGridZ
    u32 gridDimZ = 4u;
    u32 raysPerProbe = 64u;
    cyskalyr::Vec4 biasAndStrength{18.0f, 12.0f, 1.0f, 0.88f}; // biases in cm
    u32 irradianceSampledIndex = kInvalidBindlessIndex;
    u32 visibilitySampledIndex = kInvalidBindlessIndex;
    u32 samplerIndex = kInvalidBindlessIndex;
    u32 flags = 0u; // bit0=enabled, bit1=historyValid
};
static_assert(sizeof(GpuDdgiVolume) == 64, "GpuDdgiVolume must be 64 bytes");

struct ResolveScenePointers {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 skyAddr = 0ull;
    u64 decalsAddr = 0ull;
    u64 clusterGridAddr = 0ull;
    u64 clusterLightIndicesAddr = 0ull;
    u64 vsmPageTableAddr = 0ull;
    u64 padVsmPtr = 0ull;
    cyskalyr::Mat4 cascadeViewProj[4]{};
    cyskalyr::Mat4 localShadowViewProj[4]{};
    cyskalyr::Vec4 cascadeSplits{800.0f, 2400.0f, 7200.0f, 22000.0f}; // cm
    cyskalyr::Vec4 clusterDepthParams{10.0f, 20000.0f, 16.0f, 9.0f}; // cm
    GpuDdgiVolume ddgiVolume{};
    u32 lightCount = 0u;
    u32 decalCount = 0u;
    u32 clusterGridZ = 24u;
    u32 useClusteredLights = 0u;
    u32 visBufferSampledIndex = 0u;
    u32 depthSampledIndex = 0u;
    u32 shadowMapSampledIndex = kInvalidBindlessIndex;
    u32 localShadowMapSampledIndex = kInvalidBindlessIndex;
    u32 vsmPhysicalPoolSampledIndex = kInvalidBindlessIndex;
    u32 shadowSamplerIndex = kInvalidBindlessIndex;
    u32 gtaoSampledIndex = kInvalidBindlessIndex;
    u32 outHdrStorageIndex = 0u;
    u32 outMotionStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 flags = 0u;
    u32 debugViewMode = 0u;
    f32 cloudCoverage = 0.0f;
    f32 shadowAtlasRes = 2048.0f;
    f32 localShadowAtlasRes = 1024.0f;
};

struct VsmParamsGpu {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 tasksAddr = 0ull;
    u64 pageRequestsAddr = 0ull;
    u64 pageTableAddr = 0ull;
    u64 activePagesAddr = 0ull;
    u64 drawItemsAddr = 0ull;
    u64 drawArgsAddr = 0ull;
    u64 drawCountAddr = 0ull;
    u64 vsmStatsAddr = 0ull;
    u64 materialsAddr = 0ull;
    cyskalyr::Mat4 clipmapViewProj[4]{};
    cyskalyr::Vec4 clipmapSplits{1000.0f, 2800.0f, 7500.0f, 22000.0f}; // cm
    u32 depthSampledIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 taskCount = 0u;
    u32 maxDraws = 0u;
    u32 taskStride = 0u; // csVsmBuildDraws grid-stride (= dispatchX * 64)
    u32 massiveClipmaps = 0u;
    u32 pad2 = 0u;
    u64 massiveInstancesAddr = 0ull;
    u64 massiveTasksAddr = 0ull;
    u64 massiveCountsAddr = 0ull;
    u64 padPtr = 0ull;
};
struct VsmPushGpu {
    u64 paramsAddr = 0ull;
    u32 massive = 0u;
    u32 pad = 0u;
};

struct DdgiUpdateParamsGpu {
    GpuDdgiVolume volume{};
    u64 rtMeshesAddr = 0ull;
    u64 rtInstancesAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 skyAddr = 0ull;
    u64 rayBufferAddr = 0ull;
    u32 lightCount = 0u;
    u32 tlasIndex = kInvalidBindlessIndex;
    u32 irrStorageIndex = 0u;
    u32 visStorageIndex = 0u;
    u32 frameIndex = 0u;
    u32 flags = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};

struct IblPrefilterPushGpu {
    u32 srcEnvSampledIndex = 0u;
    u32 samplerIndex = 0u;
    u32 dstStorageIndex = 0u;
    u32 dstWidth = 0u;
    u32 dstHeight = 0u;
    f32 roughness = 0.0f;
    u32 sampleCount = 64u;
    u32 pad0 = 0u;
};

struct ClusterLightCullParamsGpu {
    u64 cameraAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 clusterGridAddr = 0ull;
    u64 clusterLightIndicesAddr = 0ull;
    u32 lightCount = 0u;
    u32 gridX = 16u;
    u32 gridY = 9u;
    u32 gridZ = 24u;
    u32 maxLightsPerCluster = 64u;
    f32 nearZ = 10.0f;    // cm
    f32 farZ = 20000.0f;  // cm
    u32 pad0 = 0u;
};

struct MotionBlurPushGpu {
    u32 hdrInSampledIndex = 0u;
    u32 motionSampledIndex = 0u;
    u32 linearSamplerIndex = 0u;
    u32 hdrOutStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    f32 strength = 1.0f;
    f32 maxVelocityPixels = 24.0f;
};

struct WboitAccumParamsGpu {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 skyAddr = 0ull;
    u64 shadingAddr = 0ull; // ResolveScenePointers (raster modes), 0 in Hybrid
    u32 lightCount = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 flags = 0u;
    f32 depthWeightScale = 1.0f;
    f32 cloudCoverage = 0.0f;
};

// Parameters of a translucent pass, then those of the opaque shading it shares
struct WboitUploadGpu {
    WboitAccumParamsGpu params;
    ResolveScenePointers shading;
};

struct WboitCompositePushGpu {
    u32 opaqueHdrSampledIndex = 0u;
    u32 accumSampledIndex = 0u;
    u32 revealageSampledIndex = 0u;
    u32 outHdrStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};

struct HizSsrParamsGpu {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 skyAddr = 0ull; // GpuSkyParams* (0 = legacy additive reflection without sky/IBL fallback)
    u32 visBufferSampledIndex = 0u;
    u32 depthSampledIndex = 0u;
    u32 hizSampledIndex = 0u;
    u32 hdrInSampledIndex = 0u;
    u32 linearSamplerIndex = 0u;
    u32 hdrOutStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    f32 intensity = 0.85f;
    f32 maxRoughness = 0.45f;
    f32 maxDistance = 2400.0f; // cm
    f32 thickness = 35.0f;     // cm
    u64 resolveAddr = 0ull;    // ResolveScenePointers* of the opaque shading that produced hdrIn
};

struct MipFeedbackParamsGpu {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 outMinMipAddr = 0ull;
    u32 visBufferSampledIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 maxTrackedSlots = 2048u;
    u32 stridePixels = 4u;
    u32 pad0 = 0u;
};

struct StereoMultiviewParamsGpu {
    u64 eyeCamerasAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 tasksAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 skyAddr = 0ull;
    u64 padPtrAlign = 0ull;
    cyskalyr::Vec4 eyeOffsetFromRef[2]{};
    u32 taskCount = 0u;
    u32 lightCount = 0u;
    u32 eyeWidth = 0u;
    u32 eyeHeight = 0u;
    u32 flags = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
    u32 pad2 = 0u;
};

struct StereoToneMapPushGpu {
    u64 eyeCamerasAddr = 0ull;
    u64 skyAddr = 0ull;
    u32 hdrArraySampledIndex = 0u;
    u32 depthArraySampledIndex = 0u;
    u32 outLdrArrayStorageIndex = 0u;
    u32 eyeWidth = 0u;
    u32 eyeHeight = 0u;
    f32 exposure = 1.0f;
    u32 flags = 0u;
    u32 pad0 = 0u;
};

struct HistogramExposurePushGpu {
    u64 histogramBufferAddr = 0ull;
    u64 exposureBufferAddr = 0ull;
    u32 hdrSampledIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    f32 minLogLum = -8.0f;
    f32 invLogLumRange = 1.0f / 14.0f;
    f32 adaptSpeed = 0.25f;
    f32 exposureBias = 0.0f;
    f32 minExposure = 0.1f;
    f32 maxExposure = 16.0f;
    f32 minLuminance = 1e-4f;
};

struct LightShaftsPushGpu {
    u32 hdrInSampledIndex = 0u;
    u32 depthSampledIndex = 0u;
    u32 linearSamplerIndex = 0u;
    u32 hdrOutStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    f32 sunUvX = 0.5f;
    f32 sunUvY = 0.2f;
    f32 intensity = 0.45f;
    f32 decay = 0.94f;
    f32 density = 0.85f;
    f32 sunVisibility = 1.0f;
};

struct FxaaLensPushGpu {
    u32 ldrInSampledIndex = 0u;
    u32 linearSamplerIndex = 0u;
    u32 ldrOutStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 flags = 0u;
    f32 chromaticAberration = 0.0f;
    f32 vignetteIntensity = 0.0f;
    f32 filmGrainIntensity = 0.0f;
    u32 frameIndex = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};

// Mirrors VirtualTextureFeedbackParams (raster/VirtualTextureFeedback.slang).
struct VirtualTextureFeedbackParamsGpu {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 outAddr = 0ull;
    u32 visBufferSampledIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 stride = 0u;
    u32 offsetX = 0u;
    u32 offsetY = 0u;
    u32 capacity = 0u;
    u32 hashSize = 0u;
};
static_assert(sizeof(VirtualTextureFeedbackParamsGpu) == 80u);
// Words a frame of virtual texture feedback keeps (beyond, the next frames give the rest: the
// sampled pixels rotate) and the size of the set that removes duplicates.
constexpr u32 kVtFeedbackCapacity = 4096u;
constexpr u32 kVtFeedbackHashSize = 8192u;
constexpr u32 kVtFeedbackStride = 4u;
constexpr u64 kVtFeedbackOutBytes =
    (1ull + kVtFeedbackCapacity + kVtFeedbackHashSize) * sizeof(u32);
constexpr u64 kVtFeedbackReadbackBytes = (1ull + kVtFeedbackCapacity) * sizeof(u32);

// Entries of the mip feedback: one per sampled-texture slot of the bindless heap, since a
// streamable texture takes whichever slot was free when it was created (a fixed 2048 left the
// textures of the slots above without streaming).
u32 mipFeedbackSlotCount(const rhi::Device& device) noexcept {
    return std::max(1u, device.bindlessHeap().stats().capacitySampledTextures);
}

struct DepthOfFieldParamsGpu {
    u64 cameraAddr = 0ull;
    u32 hdrInSampledIndex = 0u;
    u32 depthSampledIndex = 0u;
    u32 linearSamplerIndex = 0u;
    u32 hdrOutStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    f32 focusDistance = 400.0f; // cm
    f32 apertureFStop = 2.8f;
    f32 focalLengthMm = 50.0f;
    f32 maxBlurPixels = 12.0f;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
};

struct ScreenSpaceRefractionParamsGpu {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 skyAddr = 0ull;
    u64 shadingAddr = 0ull; // ResolveScenePointers
    u32 lightCount = 0u;
    u32 opaqueHdrSampledIndex = 0u;
    u32 translucentVisSampledIndex = 0u;
    u32 linearSamplerIndex = 0u;
    u32 outHdrStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 flags = 0u;
};

struct ScreenSpaceRefractionUploadGpu {
    ScreenSpaceRefractionParamsGpu params;
    ResolveScenePointers shading;
};

// Members from the most aligned to the least: Mat4 / Vec4 (16) first, so that the C++ layout and
// Slang's scalar layout agree without padding.
struct VolumetricFogParamsGpu {
    cyskalyr::Mat4 cascadeViewProj[4]{};
    cyskalyr::Vec4 cascadeSplits{800.0f, 2400.0f, 7200.0f, 22000.0f}; // cm
    cyskalyr::Vec4 fogParams{0.025f, 0.15f, 0.65f, -1.0f};
    cyskalyr::Vec4 rangeParams{25.0f, 12000.0f, 2048.0f, 0.0f}; // near, far in cm
    u64 cameraAddr = 0ull;
    u64 skyAddr = 0ull;
    u64 rtMeshesAddr = 0ull;
    u64 rtInstancesAddr = 0ull;
    u64 materialsAddr = 0ull;
    u32 froxelW = 64u;
    u32 froxelH = 36u;
    u32 froxelSlices = 32u;
    u32 tlasIndex = kInvalidBindlessIndex;
    u32 shadowMapSampledIndex = kInvalidBindlessIndex;
    u32 shadowSamplerIndex = kInvalidBindlessIndex;
    u32 scatterStorageIndex = 0u;
    u32 scatterSampledIndex = 0u;
    u32 accumStorageIndex = 0u;
    u32 accumSampledIndex = 0u;
    u32 depthSampledIndex = 0u;
    u32 hdrInSampledIndex = 0u;
    u32 hdrOutStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 flags = 0u; // bit0 = shadows, bit1 = VSM (vsmPageTableAddr) instead of CSM
    u64 vsmPageTableAddr = 0ull;
    u32 vsmPhysicalPoolSampledIndex = kInvalidBindlessIndex;
    f32 noiseOrigin[3] = {0.0f, 0.0f, 0.0f}; // camera world position in fog noise space, wrapped
};

struct ResolvePushConstants {
    u64 paramsAddr = 0ull;
};

// Mirrors ForwardPlusParams (raster/ForwardPlus.slang)
struct ForwardPlusParamsGpu {
    u64 resolveAddr = 0ull;
    u64 sortedLightsAddr = 0ull;
    u64 sortedBoundsAddr = 0ull;
    u64 zBinsAddr = 0ull;
    u64 tileMasksAddr = 0ull;
    u64 stereoTasksAddr = 0ull; // stereo: cluster tasks drawn by the multiview pass
    u64 eyeCamerasAddr = 0ull;  // stereo: GpuCameraData[2]
    u64 padPtr = 0ull;
    cyskalyr::Vec4 eyeOffset[2]{}; // stereo: reference camera position - eye position
    u32 lightCount = 0u;
    u32 directionalCount = 0u;
    u32 localCount = 0u;
    u32 wordCount = 0u;
    u32 tilesX = 0u;
    u32 tilesY = 0u;
    u32 tileSize = 16u;
    u32 binCount = 0u;
    f32 binNear = 5.0f;
    f32 binScale = 1.0f;
    u32 flags = 0u;
    u32 taskCount = 0u;
};

// The Forward+ parameter buffer carries a zeroed tail: the address given to the shaders for a
// light list the frame does not build (no light, no local light), never null. A driver may run
// a uniform load of a loop it skips (llvmpipe does), so the address must stay readable.
constexpr u32 kForwardEmptyListWords = 64u;
struct ForwardPlusUploadGpu {
    ForwardPlusParamsGpu params{};
    u32 emptyList[kForwardEmptyListWords]{};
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
    u64 padDdgiAlign = 0ull;
    GpuDdgiVolume ddgiVolume{};
    u32 lightCount = 0u;
    u32 tlasIndex = kInvalidBindlessIndex;
    u32 visBufferSampledIndex = 0u;
    u32 outHdrStorageIndex = 0u;
    u32 outMotionStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 flags = 0u;
    f32 cloudCoverage = 0.0f;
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
    f32 cloudCoverage = 0.0f;
    u64 pathHookData = 0ull; // read only by the CYVEYL_PATH_HOOKS programs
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
    u32 flags = 0u; // bit0 multi-scale sky, bit1 SER, bit2 ReSTIR PT (vertices, no ray queue)
    u32 lightCount = 0u; // 0 without any area light: only those are seen by the camera
    u64 outPtVerticesAddr = 0ull;
    u64 lightsAddr = 0ull;
};

struct WavefrontSortParamsGpu {
    u64 inRaysAddr = 0ull;
    u64 outSortedRaysAddr = 0ull;
    u64 queueCounterAddr = 0ull;
    u64 bucketCountsAddr = 0ull;
    u64 bucketOffsetsAddr = 0ull;
    u32 maxRays = 0u;
    u32 dispatchStride = 0u; // rays per dispatch row (= X groups * 64)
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
    u64 spatialNeighboursAddr = 0ull; // uint4 per pixel (csRestirSelectNeighbours)
    u64 lightHistoryAddr = 0ull;      // LightHistoryGpu, 0: no light changed
    u32 lightCount = 0u;
    u32 tlasIndex = kInvalidBindlessIndex;
    u32 motionSampledIndex = 0u;
    u32 prevNormalDepthSampledIndex = 0u;
    u32 outDirectStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 historyValid = 0u;
    u32 enableRestir = 1u;
    u32 outDirectDiffuseStorageIndex = kInvalidBindlessIndex; // frame data diffuse share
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
    u32 flags = 0u; // bit0 multi-scale sky, bit1 a directional light is in the light list
    u32 dispatchStride = 0u; // rays per dispatch row (= X groups * 64)
    u64 pathHookData = 0ull; // read only by the CYVEYL_PATH_HOOKS programs
};

// Mirrors RestirPtParams (RestirPt.slang). flags: bit0 multi-scale sky, bit1 history valid,
// bit2 temporal reuse, bit3 spatial reuse. pairingTex: 3 x (size, first texel, transform flags,
// offset x | offset y << 16).
struct RestirPtParamsGpu {
    u64 cameraAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 skyAddr = 0ull;
    u64 rtMeshesAddr = 0ull;
    u64 rtInstancesAddr = 0ull;
    u64 curVerticesAddr = 0ull;
    u64 prevVerticesAddr = 0ull;
    u64 surfacesAddr = 0ull;
    u64 historyAddr = 0ull;
    u64 temporalAddr = 0ull;
    u64 shiftedAddr = 0ull;
    u64 pairingAddr = 0ull;
    u64 sampleHashesAddr = 0ull;
    u64 duplicationScoresAddr = 0ull;
    u64 lightHistoryAddr = 0ull; // LightHistoryGpu, 0: no light changed
    u32 lightCount = 0u;
    u32 tlasIndex = kInvalidBindlessIndex;
    u32 width = 0u;
    u32 height = 0u;
    u32 maxBounces = 4u;
    u32 flags = 0u;
    u32 rtInstanceCount = 0u;
    u32 frameIndex = 0u;
    u32 risNeeCandidates = 16u;
    u32 outHdrStorageIndex = 0u;
    u32 pairingTex[12]{};
    f32 fireflyClamp = 64.0f;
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
    u64 sampleHashesAddr = 0ull;      // u32 per pixel: identity of the stored GI sample (0 = none)
    u64 duplicationScoresAddr = 0ull; // f32 per pixel: duplication score of the previous frame
    u64 spatialNeighboursAddr = 0ull; // uint4 per pixel (csRestirSelectNeighbours)
    u64 lightHistoryAddr = 0ull;      // LightHistoryGpu, 0: no light changed
    u64 lightsAddr = 0ull;
    u32 lightCount = 0u;
    u32 tlasIndex = kInvalidBindlessIndex;
    u32 directSampledIndex = 0u;
    u32 motionSampledIndex = 0u;
    u32 prevNormalDepthSampledIndex = 0u;
    u32 outNoisyHdrStorageIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 historyValid = 0u;
    u32 enableRestirGi = 1u;
    // Frame data diffuse / specular split (kInvalidBindlessIndex = off; all three or none)
    u32 directDiffuseSampledIndex = kInvalidBindlessIndex;
    u32 outDiffuseStorageIndex = kInvalidBindlessIndex;
    u32 outSpecularStorageIndex = kInvalidBindlessIndex;
    u32 pad0 = 0u;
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

// Matches FrameGuidesPush in shaders/cyveyl/common/FrameGuides.slang
struct FrameGuidesPushGpu {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 visibleClustersAddr = 0ull;
    u64 materialsAddr = 0ull;
    u32 visBufferSampledIndex = 0u;
    u32 outDiffuseAlbedo = 0u;
    u32 outSpecularAlbedo = 0u;
    u32 outNormalRoughness = 0u;
    u32 outMaterial = 0u;
    u32 outWorldPosition = 0u;
    u32 outViewDepth = 0u;
    u32 outEmission = 0u;
    u32 width = 0u;
    u32 height = 0u;
    u32 ioDiffuseRadiance = kInvalidBindlessIndex;
    u32 ioSpecularRadiance = kInvalidBindlessIndex;
};

struct AutoExposurePushConstants {
    u64 exposureBufferAddr = 0ull;
    u32 hdrSampledIndex = 0u;
    u32 width = 0u;
    u32 height = 0u;
    f32 adaptSpeed = 0.2f;
    f32 exposureBias = 0.0f;
    f32 minExposure = 0.1f;
    f32 maxExposure = 16.0f;
    f32 minLuminance = 1e-4f;
    u32 pad0 = 0u;
};

// Auto-exposure blend towards the metered target for a frame of `deltaTime` seconds:
// 1 - exp(-rate * dt), so the adaptation speed does not depend on the frame rate. The rate
// (-60 ln 0.75 per second) keeps the former fixed blend of 0.25 per frame at 60 fps.
constexpr f32 kAutoExposureRatePerSecond = 17.260924f;

f32 autoExposureBlend(f32 deltaTime) noexcept {
    return 1.0f - std::exp(-kAutoExposureRatePerSecond * std::max(deltaTime, 0.0f));
}
// What the auto-exposure measures and gives, from RenderSettings::autoExposureMin / Max.
struct AutoExposureRange {
    f32 minExposure, maxExposure;
    f32 minLogLum, maxLogLum; // of the histogram
    f32 minLuminance;         // below: black
};
AutoExposureRange autoExposureRange(const RenderSettings& settings) noexcept {
    AutoExposureRange r{};
    // Also the values of a NaN
    r.minExposure = settings.autoExposureMin > 1e-8f ? std::min(settings.autoExposureMin, 1e8f) : 1e-8f;
    r.maxExposure = settings.autoExposureMax > r.minExposure ? std::min(settings.autoExposureMax, 1e8f)
                                                             : r.minExposure;
    // 14 stops around the default range; more when the bounds are farther apart
    r.minLogLum = std::max(std::min(-8.0f, cyskalyr::log2(0.18f / r.maxExposure) - 1.0f), -32.0f);
    r.maxLogLum = std::clamp(cyskalyr::log2(0.18f / r.minExposure) + 2.0f, 6.0f, 16.0f);
    r.minLuminance = std::min(1e-4f, cyskalyr::exp2(r.minLogLum) * 0.5f);
    return r;
}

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
    u32 lutSampledIndex = kInvalidBindlessIndex;
    u32 lutSamplerIndex = kInvalidBindlessIndex;
    u32 lutSize = 16u;
    f32 lutStrength = 1.0f;
};

// The former normalizeSafe() fell back below a squared length of 1e-20.
constexpr f32 kMinNormalizeLength = 1e-10f;

// Draws of the virtual shadow map: room at first, and at most (32 bytes each)
constexpr u32 kVsmFirstDraws = 65536u;
constexpr u32 kVsmMostDraws = 1u << 20u;

// DDGI probe grid: 8 (X forward) x 8 (Y right) x 4 (Z up) probes.
constexpr u32 kDdgiGridX = 8u;
constexpr u32 kDdgiGridY = 8u;
constexpr u32 kDdgiGridZ = 4u;

cyskalyr::Vec3 normalizedOr(const cyskalyr::Vec3& v, const cyskalyr::Vec3& fallback) noexcept {
    return cyskalyr::normalizeOr(v, fallback, kMinNormalizeLength);
}

// Direction towards the sun, the light that has the cascades (scene::ShadowMapLights)
cyskalyr::Vec3 sunDirection(const scene::GpuScene& scene) noexcept {
    constexpr cyskalyr::Vec3 kDefault{-0.35f, 0.4f, 0.85f};
    const u32 sun = scene::selectShadowMapLights(scene.lights()).sun;
    return sun == scene::kNoShadowMap ? kDefault
                                      : normalizedOr(scene.lights()[sun].direction, kDefault);
}

// Light views: Cyngine view space (+X forward, +Z up); clip space is Vulkan's native one.
cyskalyr::Mat4 lightView(const cyskalyr::Vec3& eye, const cyskalyr::Vec3& target) noexcept {
    return cyskalyr::lookAt(eye, target, cyskalyr::Vec3::up());
}


// --- Host <-> Slang layout guards -----------------------------------------------------------
// All parameter blocks below are read through buffer device addresses / push constants with
// `-fvk-use-scalar-layout`: the Slang struct size is the end offset of the last member.
#define CYVEYL_ASSERT_GPU_LAYOUT(T, lastMember, bytes)                                           \
    static_assert(offsetof(T, lastMember) + sizeof(T::lastMember) == (bytes),                     \
                  #T " must match its Slang declaration (scalar layout)")

CYVEYL_ASSERT_GPU_LAYOUT(ShadowCasterParamsGpu, testCutouts, 600);
CYVEYL_ASSERT_GPU_LAYOUT(ShadowDrawPushGpu, casters, 128);
CYVEYL_ASSERT_GPU_LAYOUT(GtaoPushConstants, bias, 32);
CYVEYL_ASSERT_GPU_LAYOUT(GpuDdgiVolume, flags, 64);
CYVEYL_ASSERT_GPU_LAYOUT(ResolveScenePointers, localShadowAtlasRes, 784);
CYVEYL_ASSERT_GPU_LAYOUT(ForwardPlusParamsGpu, taskCount, 144);
CYVEYL_ASSERT_GPU_LAYOUT(VsmParamsGpu, padPtr, 432);
CYVEYL_ASSERT_GPU_LAYOUT(GpuShadowInstance, pad1, 80);
CYVEYL_ASSERT_GPU_LAYOUT(MassiveShadowParamsGpu, maxTasks, 40);
CYVEYL_ASSERT_GPU_LAYOUT(DdgiUpdateParamsGpu, pad1, 144);
CYVEYL_ASSERT_GPU_LAYOUT(IblPrefilterPushGpu, pad0, 32);
CYVEYL_ASSERT_GPU_LAYOUT(ClusterLightCullParamsGpu, pad0, 64);
CYVEYL_ASSERT_GPU_LAYOUT(MotionBlurPushGpu, maxVelocityPixels, 32);
CYVEYL_ASSERT_GPU_LAYOUT(WboitAccumParamsGpu, cloudCoverage, 88);
CYVEYL_ASSERT_GPU_LAYOUT(WboitCompositePushGpu, pad1, 32);
CYVEYL_ASSERT_GPU_LAYOUT(HizSsrParamsGpu, resolveAddr, 104);
CYVEYL_ASSERT_GPU_LAYOUT(MipFeedbackParamsGpu, pad0, 72);
CYVEYL_ASSERT_GPU_LAYOUT(StereoMultiviewParamsGpu, pad2, 128);
CYVEYL_ASSERT_GPU_LAYOUT(StereoToneMapPushGpu, pad0, 48);
CYVEYL_ASSERT_GPU_LAYOUT(HistogramExposurePushGpu, minLuminance, 56);
CYVEYL_ASSERT_GPU_LAYOUT(LightShaftsPushGpu, sunVisibility, 48);
CYVEYL_ASSERT_GPU_LAYOUT(FxaaLensPushGpu, pad1, 48);
CYVEYL_ASSERT_GPU_LAYOUT(DepthOfFieldParamsGpu, pad1, 56);
CYVEYL_ASSERT_GPU_LAYOUT(ScreenSpaceRefractionParamsGpu, flags, 96);
CYVEYL_ASSERT_GPU_LAYOUT(VolumetricFogParamsGpu, noiseOrigin, 432);
static_assert(offsetof(VolumetricFogParamsGpu, fogParams) == 272, "VolumetricFogParams::fogParams");
static_assert(offsetof(VolumetricFogParamsGpu, cameraAddr) == 304, "VolumetricFogParams::camera");
static_assert(offsetof(VolumetricFogParamsGpu, froxelW) == 344, "VolumetricFogParams::froxelW");
static_assert(offsetof(VolumetricFogParamsGpu, vsmPageTableAddr) == 408,
              "VolumetricFogParams::vsmPageTableAddr");
static_assert(offsetof(VolumetricFogParamsGpu, vsmPhysicalPoolSampledIndex) == 416,
              "VolumetricFogParams::vsmPhysicalPoolSampledIndex");
static_assert(offsetof(VolumetricFogParamsGpu, noiseOrigin) == 420,
              "VolumetricFogParams::noiseOrigin");
CYVEYL_ASSERT_GPU_LAYOUT(ResolvePushConstants, paramsAddr, 8);
CYVEYL_ASSERT_GPU_LAYOUT(HybridParamsGpu, cloudCoverage, 180);
CYVEYL_ASSERT_GPU_LAYOUT(PathTraceParamsGpu, pathHookData, 96);
CYVEYL_ASSERT_GPU_LAYOUT(WavefrontPrimaryParamsGpu, lightsAddr, 136);
CYVEYL_ASSERT_GPU_LAYOUT(RestirPtParamsGpu, fireflyClamp, 220);
CYVEYL_ASSERT_GPU_LAYOUT(WavefrontSortParamsGpu, pad1, 52);
CYVEYL_ASSERT_GPU_LAYOUT(RestirDiParamsGpu, pad1, 132);
CYVEYL_ASSERT_GPU_LAYOUT(WavefrontTraceParamsGpu, pathHookData, 104);
CYVEYL_ASSERT_GPU_LAYOUT(RestirGiParamsGpu, pad0, 160);
CYVEYL_ASSERT_GPU_LAYOUT(SvgfTemporalPushGpu, historyValid, 64);
CYVEYL_ASSERT_GPU_LAYOUT(SvgfAtrousPushGpu, pad0, 48);
CYVEYL_ASSERT_GPU_LAYOUT(TaaPushConstants, historyValid, 32);
CYVEYL_ASSERT_GPU_LAYOUT(FrameGuidesPushGpu, ioSpecularRadiance, 88);
static_assert(sizeof(FrameGuidesPushGpu) <= rhi::kMaxPushConstantBytes);
CYVEYL_ASSERT_GPU_LAYOUT(AutoExposurePushConstants, pad0, 44);
CYVEYL_ASSERT_GPU_LAYOUT(BloomPushConstants, bloomSampledIndex, 32);
CYVEYL_ASSERT_GPU_LAYOUT(ToneMapPushConstants, lutStrength, 52);
#undef CYVEYL_ASSERT_GPU_LAYOUT


} // namespace

Renderer::Renderer() = default;

Renderer::~Renderer() {
    shutdown();
}

Result<rhi::ShaderHandle> Renderer::loadStage(std::string key, std::string rel, std::string entry,
                                             rhi::ShaderStage stage, std::string spv,
                                             std::vector<std::string> capabilities,
                                             std::vector<std::string> defines,
                                             std::vector<std::filesystem::path> includeDirs,
                                             const std::filesystem::path& spvDir,
                                             const std::filesystem::path& sourceRoot) {
    shader::ShaderCompileRequest req{};
    req.sourcePath = (sourceRoot.empty() ? shaderSourceRoot_ : sourceRoot) / rel;
    req.entryPoint = std::move(entry);
    req.stage = stage;
    req.includeDirs = std::move(includeDirs);
    req.defines = std::move(defines);
    req.capabilities = std::move(capabilities);
    req.precompiledSpirvPath = (spvDir.empty() ? precompiledSpvDir_ : spvDir) / spv;
    return shaderSys_->registerShader(std::move(key), req);
}

    // Path tracers that call the host's shader hooks (handoff B1 / B8): a build with
    // CYVEYL_PATH_HOOKS_COOPVEC also ships <name>.coopvec.spv (VK_NV_cooperative_vector). That
    // variant is loaded only when the device enabled the extension; otherwise <name>.spv.
    // setPathTracerSpvDir(): the host's own builds of these programs, from its directory, under
    // shader keys of their own (".Host") so that a renderer with Cyveyl's programs can share the
    // ShaderSystem. They are loaded from SPIR-V only: their sources are given as missing, so no
    // runtime recompile can build them without the host's hooks module.
Result<rhi::ShaderHandle> Renderer::loadPathTracerStage(std::string key, std::string rel,
                                                       std::string entry, rhi::ShaderStage stage,
                                                       std::string spv,
                                                       std::vector<std::string> capabilities,
                                                       std::vector<std::string> defines) {
    const bool hostPathTracers = !pathTracerSpvDir_.empty();
    const std::filesystem::path pathTracerSpvDir =
        hostPathTracers ? pathTracerSpvDir_ : precompiledSpvDir_;
    const std::filesystem::path pathTracerSourceRoot =
        hostPathTracers ? pathTracerSpvDir_ / "no-sources" : shaderSourceRoot_;
    // A runtime recompile (SPIR-V older than a source, hot-reload) must build what CMake
    // built: with the host's hooks directory before Cyveyl's shaders, and with the hook call
    // sites when the build has them (CYVEYL_HOST_SHADER_HOOKS_DIR / CYVEYL_PATH_HOOKS).
    std::vector<std::filesystem::path> hookIncludes;
#if defined(CYVEYL_BUILD_HOST_SHADER_HOOKS_DIR)
    hookIncludes.emplace_back(CYVEYL_BUILD_HOST_SHADER_HOOKS_DIR);
#endif
#if defined(CYVEYL_BUILD_HOST_SHADER_HOOKS_MODULE)
    if (!hostPathTracers) {
        defines.emplace_back(std::string("CYVEYL_PATH_HOOKS_MODULE=") +
                             CYVEYL_BUILD_HOST_SHADER_HOOKS_MODULE);
    }
#endif
    if (hostPathTracers) {
        key += ".Host";
        if (!pathTracerHooksModule_.empty()) {
            defines.emplace_back("CYVEYL_PATH_HOOKS_MODULE=" + pathTracerHooksModule_);
        }
    }
    if (device_->capabilities().hasCooperativeVectorNv) {
        std::string coopSpv = spv;
        coopSpv.insert(coopSpv.size() - 4u, ".coopvec"); // X.cs.spv -> X.cs.coopvec.spv
        std::error_code ec;
        if (std::filesystem::exists(pathTracerSpvDir / coopSpv, ec)) {
            std::vector<std::string> caps = capabilities;
            if (caps.empty()) {
                caps.emplace_back("spvCooperativeVectorNV");
            } else {
                caps.front() += "+spvCooperativeVectorNV";
            }
            std::vector<std::string> defs = defines;
            defs.emplace_back("CYVEYL_PATH_HOOKS=1");
            defs.emplace_back("CYVEYL_COOPVEC=1");
            auto sh = loadStage(key + ".CoopVec", rel, entry, stage, std::move(coopSpv),
                                std::move(caps), std::move(defs), hookIncludes,
                                pathTracerSpvDir, pathTracerSourceRoot);
            if (sh) {
                pathTracerCoopVec_ = true;
                return sh;
            }
        }
    }
#if defined(CYVEYL_BUILD_PATH_HOOKS)
    defines.emplace_back("CYVEYL_PATH_HOOKS=1");
#else
    if (hostPathTracers) {
        defines.emplace_back("CYVEYL_PATH_HOOKS=1");
    }
#endif
    return loadStage(std::move(key), std::move(rel), std::move(entry), stage, std::move(spv),
                     std::move(capabilities), std::move(defines), std::move(hookIncludes),
                     pathTracerSpvDir, pathTracerSourceRoot);
}

void Renderer::destroyRing(SlotBuffers& ring) {
    for (auto& b : ring) {
        if (b.valid()) {
            device_->destroyBuffer(b);
        }
        b = {};
    }
}

// Creates one host-visible parameter buffer per frame slot; all-or-nothing.
Status Renderer::createRingParamBuf(u64 sz, const char* name, SlotBuffers& ring) {
    rhi::BufferDesc bd{};
    bd.size = alignUp(sz, 16ull);
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
               rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::CpuToGpu;
    bd.debugName = name;
    for (u32 i = 0u; i < kMaxFramesInFlight; ++i) {
        auto r = device_->createBuffer(bd);
        if (!r) {
            destroyRing(ring);
            return r.status();
        }
        ring[i] = r.value();
    }
    return Status::ok();
}

// Optional feature whose per-frame resources failed to allocate: disable it (pipelines
// destroyed, so every `pipeline.valid()` gate turns the feature off) with a logged warning.
void Renderer::disableFeature(const char* feature, const Status& why,
                              std::initializer_list<rhi::PipelineHandle*> pipelines,
                              std::initializer_list<SlotBuffers*> rings) {
    cyveyl::detail::log(LogLevel::Warning, "%s disabled (resource allocation failed: %s)", feature,
                        why.message.c_str());
    for (rhi::PipelineHandle* p : pipelines) {
        if (p->valid()) {
            device_->destroyPipeline(*p);
        }
        *p = {};
    }
    for (SlotBuffers* r : rings) {
        destroyRing(*r);
    }
}

Status Renderer::prepareTechniques(RendererTechnique techniques) {
    if (device_ == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "prepareTechniques: renderer not initialized");
    }
    ensureTechniques(static_cast<u32>(techniques));
    return Status::ok();
}

RendererTechnique Renderer::preparedTechniques() const noexcept {
    u32 ready = 0u;
    if (hybridPipeline_.valid()) {
        ready |= static_cast<u32>(RendererTechnique::Hybrid);
    }
    if (offlinePtPipeline_.valid()) {
        ready |= static_cast<u32>(RendererTechnique::OfflinePathTracer);
    }
    if (hwRtPathTracePipeline_.valid()) {
        ready |= static_cast<u32>(RendererTechnique::HardwareRtPathTracer);
    }
    const bool base = wfPrimaryPipeline_.valid() && restirGiDuplicationPipeline_.valid() &&
                      svgfTemporalPipeline_.valid() && svgfAtrousPipeline_.valid();
    if (base && wfTracePipeline_.valid() && restirDiInitialPipeline_.valid() &&
        restirDiReusePipeline_.valid() && restirGiReusePipeline_.valid()) {
        ready |= static_cast<u32>(RendererTechnique::RealtimePathTracer);
    }
    if (base && restirPtInitialPipeline_.valid() && restirPtShiftPipeline_.valid() &&
        restirPtResamplePipeline_.valid()) {
        ready |= static_cast<u32>(RendererTechnique::RestirPt);
    }
    if (ddgiTracePipeline_.valid() && ddgiIrradianceTex_.valid()) {
        ready |= static_cast<u32>(RendererTechnique::Ddgi);
    }
    return static_cast<RendererTechnique>(ready);
}

// Creates the pipelines and resources of the requested ray-traced techniques that were not tried
// yet. A technique that fails stays without pipelines (its mode falls back like before) and is
// not tried again until the next initialize().
void Renderer::ensureTechniques(u32 wanted) {
    if (device_ == nullptr || !device_->capabilities().hasRayQuery || rtScene_ == nullptr) {
        return;
    }
    // ReSTIR PT and ReSTIR DI + GI share the wavefront primary pass, the GI duplication map and
    // the SVGF denoiser.
    constexpr u32 kRealtimeBase = 1u << 31u;
    if ((wanted & (static_cast<u32>(RendererTechnique::RealtimePathTracer) |
                   static_cast<u32>(RendererTechnique::RestirPt))) != 0u) {
        wanted |= kRealtimeBase;
    }
    const u32 todo = wanted & ~techniquesTried_;
    if (todo == 0u) {
        return;
    }
    techniquesTried_ |= todo;
    const auto has = [todo](u32 bit) { return (todo & bit) != 0u; };
    const auto has_ = [&](RendererTechnique t) { return has(static_cast<u32>(t)); };
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.ensureTechniques");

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

    if (has_(RendererTechnique::Hybrid)) {
        auto csHybrid =
            loadStage("Cyveyl.HybridLightingCS", "cyveyl/raster/HybridLighting.slang",
                      "csHybridLighting", rhi::ShaderStage::Compute, "HybridLighting.cs.spv");
        if (csHybrid) {
            auto pHyb =
                device_->createComputePipeline({csHybrid.value(), "Cyveyl.Pipeline.HybridLighting"});
            if (pHyb) {
                hybridPipeline_ = pHyb.value();
            }
        }
        if (hybridPipeline_.valid()) {
            Status s = createRingParamBuf(sizeof(HybridParamsGpu), "Cyveyl.HybridParams",
                                          hybridParamsBuf_);
            if (!s.isOk()) {
                disableFeature("Hybrid lighting", s, {&hybridPipeline_}, {&hybridParamsBuf_});
            }
        }
    }

    if (has_(RendererTechnique::OfflinePathTracer)) {
        auto csOfflinePt = loadPathTracerStage(
            "Cyveyl.OfflinePathTracerCS", "cyveyl/pathtracing/OfflinePathTracer.slang",
            "csOfflinePathTrace", rhi::ShaderStage::Compute, "OfflinePathTracer.cs.spv");
        if (csOfflinePt) {
            auto pPt = device_->createComputePipeline(
                {csOfflinePt.value(), "Cyveyl.Pipeline.OfflinePathTracer"});
            if (pPt) {
                offlinePtPipeline_ = pPt.value();
            }
        }
    }

    // Hardware Ray Tracing Pipeline (VK_KHR_ray_tracing_pipeline) + optional SER.
    // Two ray-gen binaries exist: plain TraceRay (portable) and SER (needs
    // VK_NV_ray_tracing_invocation_reorder). The SER variant is only used when supported.
    if (has_(RendererTechnique::HardwareRtPathTracer) &&
        device_->capabilities().hasRayTracingPipeline) {
        const bool ser = device_->capabilities().hasShaderExecutionReordering;
        const std::vector<std::string> rtCaps = {"spvRayTracingKHR"};
        auto rgSh =
            ser ? loadPathTracerStage("Cyveyl.HwRtRgenSer",
                                      "cyveyl/pathtracing/HardwareRtPathTracer.slang",
                                      "rgHardwareRtPathTrace", rhi::ShaderStage::RayGen,
                                      "HardwareRtPathTraceSer.rgen.spv",
                                      {"spvRayTracingKHR+spvShaderInvocationReorderNV"},
                                      {"CYVEYL_HW_SER=1"})
                : loadPathTracerStage("Cyveyl.HwRtRgen",
                                      "cyveyl/pathtracing/HardwareRtPathTracer.slang",
                                      "rgHardwareRtPathTrace", rhi::ShaderStage::RayGen,
                                      "HardwareRtPathTrace.rgen.spv", rtCaps);
        auto chSh = loadStage("Cyveyl.HwRtChit", "cyveyl/pathtracing/HardwareRtPathTracer.slang",
                              "chHardwareRtHit", rhi::ShaderStage::ClosestHit,
                              "HardwareRtHit.rchit.spv", rtCaps);
        auto msSh = loadStage("Cyveyl.HwRtMiss", "cyveyl/pathtracing/HardwareRtPathTracer.slang",
                              "msHardwareRtMiss", rhi::ShaderStage::Miss,
                              "HardwareRtMiss.rmiss.spv", rtCaps);
        auto shCh = loadStage("Cyveyl.HwRtShadowChit",
                              "cyveyl/pathtracing/HardwareRtPathTracer.slang",
                              "chHardwareRtShadow", rhi::ShaderStage::ClosestHit,
                              "HardwareRtShadow.rchit.spv", rtCaps);
        auto shMs = loadStage("Cyveyl.HwRtShadowMiss",
                              "cyveyl/pathtracing/HardwareRtPathTracer.slang",
                              "msHardwareRtShadowMiss", rhi::ShaderStage::Miss,
                              "HardwareRtShadowMiss.rmiss.spv", rtCaps);
        // Optional alpha-test any-hit shaders (missing binaries are non-fatal)
        auto ahSh = loadStage("Cyveyl.HwRtAlphaTestAhit",
                              "cyveyl/pathtracing/HardwareRtPathTracer.slang",
                              "ahHardwareRtAlphaTest", rhi::ShaderStage::AnyHit,
                              "HardwareRtAlphaTest.rahit.spv", rtCaps);
        auto ahShadowSh = loadStage("Cyveyl.HwRtShadowAlphaTestAhit",
                                    "cyveyl/pathtracing/HardwareRtPathTracer.slang",
                                    "ahHardwareRtShadowAlphaTest", rhi::ShaderStage::AnyHit,
                                    "HardwareRtShadowAlphaTest.rahit.spv", rtCaps);
        if (rgSh && chSh && msSh && shCh && shMs) {
            rhi::RayTracingPipelineDesc rtDesc{};
            rtDesc.rayGenShader = rgSh.value();
            rtDesc.missShaders = {msSh.value(), shMs.value()};
            rtDesc.hitGroups = {
                {chSh.value(), ahSh ? ahSh.value() : rhi::ShaderHandle{}},
                {shCh.value(), ahShadowSh ? ahShadowSh.value() : rhi::ShaderHandle{}}};
            rtDesc.maxRecursionDepth = 2u;
            rtDesc.debugName = ser ? "Cyveyl.Pipeline.HardwareRtSerPathTracer"
                                   : "Cyveyl.Pipeline.HardwareRtPathTracer";
            if (auto pRt = device_->createRayTracingPipeline(rtDesc)) {
                hwRtPathTracePipeline_ = pRt.value();
                hwRtPipelineUsesSer_ = ser;
            }
        }
    }

    if ((offlinePtPipeline_.valid() || hwRtPathTracePipeline_.valid()) && !ptParamsBuf_[0].valid()) {
        Status s = createRingParamBuf(
            sizeof(PathTraceParamsGpu) * static_cast<u64>(kMaxPathTraceSamplesPerFrame),
            "Cyveyl.PathTraceParams", ptParamsBuf_);
        if (!s.isOk()) {
            disableFeature("Offline path tracer", s,
                           {&offlinePtPipeline_, &hwRtPathTracePipeline_}, {&ptParamsBuf_});
            hwRtPipelineUsesSer_ = false;
        }
    }

    // Real-time wavefront path tracing: shared passes, then ReSTIR DI + GI and / or ReSTIR PT.
    if (has(kRealtimeBase)) {
        createOptionalCompute("Cyveyl.WfPrimaryCS", "cyveyl/pathtracing/WavefrontPrimary.slang",
                              "csWavefrontPrimary", "WavefrontPrimary.cs.spv",
                              "Cyveyl.Pipeline.WfPrimary", wfPrimaryPipeline_);
        createOptionalCompute("Cyveyl.WfPrefixCS", "cyveyl/pathtracing/WavefrontPrimary.slang",
                              "csWavefrontBucketPrefix", "WavefrontBucketPrefix.cs.spv",
                              "Cyveyl.Pipeline.WfBucketPrefix", wfBucketPrefixPipeline_);
        createOptionalCompute("Cyveyl.WfScatterCS", "cyveyl/pathtracing/WavefrontPrimary.slang",
                              "csWavefrontBucketScatter", "WavefrontBucketScatter.cs.spv",
                              "Cyveyl.Pipeline.WfBucketScatter", wfBucketScatterPipeline_);
        createOptionalCompute("Cyveyl.RestirSelectNeighboursCS", "cyveyl/pathtracing/RestirDi.slang",
                              "csRestirSelectNeighbours", "RestirSelectNeighbours.cs.spv",
                              "Cyveyl.Pipeline.RestirSelectNeighbours",
                              restirSelectNeighboursPipeline_);
        createOptionalCompute("Cyveyl.RestirGiDuplicationCS", "cyveyl/pathtracing/RestirGi.slang",
                              "csRestirGiDuplication", "RestirGiDuplication.cs.spv",
                              "Cyveyl.Pipeline.RestirGiDuplication",
                              restirGiDuplicationPipeline_);
        createOptionalCompute("Cyveyl.SvgfTemporalCS", "cyveyl/denoise/Svfg.slang",
                              "csSvgfTemporal", "SvgfTemporal.cs.spv",
                              "Cyveyl.Pipeline.SvgfTemporal", svgfTemporalPipeline_);
        createOptionalCompute("Cyveyl.SvgfAtrousCS", "cyveyl/denoise/Svfg.slang", "csSvgfAtrous",
                              "SvgfAtrous.cs.spv", "Cyveyl.Pipeline.SvgfAtrous",
                              svgfAtrousPipeline_);
    }
    if (has_(RendererTechnique::RealtimePathTracer)) {
        createOptionalCompute("Cyveyl.RestirDiInitCS", "cyveyl/pathtracing/RestirDi.slang",
                              "csRestirDiInitial", "RestirDiInitial.cs.spv",
                              "Cyveyl.Pipeline.RestirDiInit", restirDiInitialPipeline_);
        createOptionalCompute("Cyveyl.RestirDiReuseCS", "cyveyl/pathtracing/RestirDi.slang",
                              "csRestirDiSpatioTemporal", "RestirDiReuse.cs.spv",
                              "Cyveyl.Pipeline.RestirDiReuse", restirDiReusePipeline_);
        if (auto sh = loadPathTracerStage("Cyveyl.WfTraceCS",
                                          "cyveyl/pathtracing/WavefrontTrace.slang",
                                          "csWavefrontTrace", rhi::ShaderStage::Compute,
                                          "WavefrontTrace.cs.spv")) {
            auto p = device_->createComputePipeline({sh.value(), "Cyveyl.Pipeline.WfTrace"});
            if (p) {
                wfTracePipeline_ = p.value();
            }
        }
        createOptionalCompute("Cyveyl.RestirGiReuseCS", "cyveyl/pathtracing/RestirGi.slang",
                              "csRestirGiReuse", "RestirGiReuse.cs.spv",
                              "Cyveyl.Pipeline.RestirGiReuse", restirGiReusePipeline_);
    }
    if (has_(RendererTechnique::RestirPt)) {
        createOptionalCompute("Cyveyl.RestirPtInitialCS", "cyveyl/pathtracing/RestirPt.slang",
                              "csRestirPtInitialTemporal", "RestirPtInitialTemporal.cs.spv",
                              "Cyveyl.Pipeline.RestirPtInitialTemporal", restirPtInitialPipeline_);
        createOptionalCompute("Cyveyl.RestirPtShiftCS", "cyveyl/pathtracing/RestirPt.slang",
                              "csRestirPtSpatialShift", "RestirPtSpatialShift.cs.spv",
                              "Cyveyl.Pipeline.RestirPtSpatialShift", restirPtShiftPipeline_);
        createOptionalCompute("Cyveyl.RestirPtResampleCS", "cyveyl/pathtracing/RestirPt.slang",
                              "csRestirPtSpatialResample", "RestirPtSpatialResample.cs.spv",
                              "Cyveyl.Pipeline.RestirPtSpatialResample", restirPtResamplePipeline_);
    }
    if (has(kRealtimeBase)) {
        Status s = createRingParamBuf(sizeof(WavefrontPrimaryParamsGpu), "Cyveyl.WfPrimaryParams",
                                      wfPrimaryParamsBuf_);
        if (s.isOk()) {
            s = createRingParamBuf(sizeof(WavefrontSortParamsGpu), "Cyveyl.WfSortParams",
                                   wfSortParamsBuf_);
        }
        if (s.isOk()) {
            s = createRingParamBuf(sizeof(RestirDiParamsGpu), "Cyveyl.RestirDiParams",
                                   restirDiParamsBuf_);
        }
        if (s.isOk()) {
            s = createRingParamBuf(sizeof(WavefrontTraceParamsGpu), "Cyveyl.WfTraceParams",
                                   wfTraceParamsBuf_);
        }
        if (s.isOk()) {
            s = createRingParamBuf(sizeof(RestirGiParamsGpu), "Cyveyl.RestirGiParams",
                                   restirGiParamsBuf_);
        }
        if (s.isOk()) {
            s = createRingParamBuf(sizeof(RestirPtParamsGpu), "Cyveyl.RestirPtParams",
                                   restirPtParamsBuf_);
        }
        if (!s.isOk()) {
            disableFeature("Real-time wavefront path tracing", s,
                           {&wfPrimaryPipeline_, &wfBucketPrefixPipeline_,
                            &wfBucketScatterPipeline_, &restirDiInitialPipeline_,
                            &restirSelectNeighboursPipeline_, &restirDiReusePipeline_,
                            &wfTracePipeline_, &restirGiReusePipeline_,
                            &restirGiDuplicationPipeline_, &restirPtInitialPipeline_,
                            &restirPtShiftPipeline_, &restirPtResamplePipeline_,
                            &svgfTemporalPipeline_, &svgfAtrousPipeline_},
                           {&wfPrimaryParamsBuf_, &wfSortParamsBuf_, &restirDiParamsBuf_,
                            &wfTraceParamsBuf_, &restirGiParamsBuf_, &restirPtParamsBuf_});
            // The base failed: neither ReSTIR technique can run, whichever is asked for later.
            techniquesTried_ |= static_cast<u32>(RendererTechnique::RealtimePathTracer) |
                                static_cast<u32>(RendererTechnique::RestirPt);
        }
    }

    if (has_(RendererTechnique::Ddgi)) {
            // v0.6 — DDGI Ray-Traced Irradiance & Chebyshev Visibility Probes (8x8x4 = 256 probes)
            createOptionalCompute("Cyveyl.DdgiTraceCS", "cyveyl/lighting/Ddgi.slang",
                                  "csDdgiTraceProbes", "DdgiTraceProbes.cs.spv",
                                  "Cyveyl.Pipeline.DdgiTrace", ddgiTracePipeline_);
            createOptionalCompute("Cyveyl.DdgiIrrCS", "cyveyl/lighting/Ddgi.slang",
                                  "csDdgiUpdateIrradiance", "DdgiUpdateIrradiance.cs.spv",
                                  "Cyveyl.Pipeline.DdgiIrradiance", ddgiIrrPipeline_);
            createOptionalCompute("Cyveyl.DdgiVisCS", "cyveyl/lighting/Ddgi.slang",
                                  "csDdgiUpdateVisibility", "DdgiUpdateVisibility.cs.spv",
                                  "Cyveyl.Pipeline.DdgiVisibility", ddgiVisPipeline_);
            if (ddgiTracePipeline_.valid() && ddgiIrrPipeline_.valid() && ddgiVisPipeline_.valid()) {
                Status s = createRingParamBuf(sizeof(DdgiUpdateParamsGpu), "Cyveyl.DdgiParams",
                                              ddgiParamsBuf_);
                constexpr u32 kDdgiProbes = kDdgiGridX * kDdgiGridY * kDdgiGridZ;
                constexpr u32 kDdgiRaysPerProbe = 64u;
                if (s.isOk()) {
                    rhi::BufferDesc rayBd{};
                    rayBd.size = static_cast<u64>(kDdgiProbes) * kDdgiRaysPerProbe * 16ull;
                    rayBd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress;
                    rayBd.memory = rhi::MemoryUsage::GpuOnly;
                    rayBd.debugName = "Cyveyl.DdgiRayBuffer";
                    auto r = device_->createBuffer(rayBd);
                    if (r) {
                        ddgiRayBuf_ = r.value();
                    } else {
                        s = r.status();
                    }
                }
                if (s.isOk()) {
                    rhi::TextureDesc irrTd{};
                    // Atlas: (X * Z) columns x Y rows of 8x8 octahedral tiles (DdgiCommon.slang).
                    irrTd.extent = {kDdgiGridX * kDdgiGridZ * 8u, kDdgiGridY * 8u, 1u};
                    irrTd.format = rhi::Format::RGBA16_FLOAT;
                    irrTd.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
                    irrTd.debugName = "Cyveyl.DdgiIrradianceAtlas";
                    auto t = device_->createTexture(irrTd);
                    if (t) {
                        ddgiIrradianceTex_ = t.value();
                    } else {
                        s = t.status();
                    }
                }
                if (s.isOk()) {
                    rhi::TextureDesc visTd{};
                    visTd.extent = {kDdgiGridX * kDdgiGridZ * 16u, kDdgiGridY * 16u, 1u}; // 16x16 tiles
                    visTd.format = rhi::Format::RG16_FLOAT;
                    visTd.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
                    visTd.debugName = "Cyveyl.DdgiVisibilityAtlas";
                    auto t = device_->createTexture(visTd);
                    if (t) {
                        ddgiVisibilityTex_ = t.value();
                    } else {
                        s = t.status();
                    }
                }
                if (!s.isOk()) {
                    disableFeature("DDGI", s,
                                   {&ddgiTracePipeline_, &ddgiIrrPipeline_, &ddgiVisPipeline_},
                                   {&ddgiParamsBuf_});
                    device_->destroyBuffer(ddgiRayBuf_);
                    device_->destroyTexture(ddgiIrradianceTex_);
                    device_->destroyTexture(ddgiVisibilityTex_);
                    ddgiRayBuf_ = {};
                    ddgiIrradianceTex_ = {};
                    ddgiVisibilityTex_ = {};
                }
                ddgiHistoryValid_ = false;
            }
    }
}

Status Renderer::initialize(rhi::Device& device, shader::ShaderSystem& shaderSys,
                            const RendererDesc& desc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.initialize");
    // Releases the previous device's resources. Registered extensions receive onUnregister() but
    // stay registered: they are re-registered against the new device at the end of initialize().
    shutdown();
    device_ = &device;
    shaderSys_ = &shaderSys;
    shaderSourceRoot_ = desc.shaderSourceRoot;
    precompiledSpvDir_ = desc.precompiledSpvDir;
    shadowMapResolution_ = std::max(256u, desc.shadowMapResolution);
    maxWavefrontDispatchGroupsX_ = desc.maxWavefrontDispatchGroupsX;
    transientPool_ = std::make_unique<graph::TransientResourcePool>(device, 8u);

    // Every error path releases everything created so far and leaves the Renderer uninitialized.
    auto fail = [this](Status st) -> Status {
        shutdown();
        return st;
    };

    Status st = visPipeline_.initialize(device, shaderSys, desc.shaderSourceRoot,
                                        desc.precompiledSpvDir);
    if (!st.isOk()) {
        return fail(st);
    }

    pathTracerCoopVec_ = false;
    auto vsShadow = loadStage("Cyveyl.ShadowVS", "cyveyl/raster/Shadows.slang", "vsShadowDepth",
                              rhi::ShaderStage::Vertex, "Shadows.vs.spv");
    auto fsShadow = loadStage("Cyveyl.ShadowFS", "cyveyl/raster/Shadows.slang", "fsShadowDepth",
                              rhi::ShaderStage::Fragment, "Shadows.fs.spv");
    // Optional: without them cutouts cast a full shadow
    auto vsShadowTested =
        loadStage("Cyveyl.ShadowTestedVS", "cyveyl/raster/Shadows.slang", "vsShadowDepthTested",
                  rhi::ShaderStage::Vertex, "ShadowsTested.vs.spv");
    auto fsShadowTested =
        loadStage("Cyveyl.ShadowTestedFS", "cyveyl/raster/Shadows.slang", "fsShadowDepthTested",
                  rhi::ShaderStage::Fragment, "ShadowsTested.fs.spv");
    // Optional: without it every shadow map draws every cluster of the scene
    auto csShadowCull =
        loadStage("Cyveyl.ShadowCull", "cyveyl/raster/ShadowCull.slang", "csShadowCull",
                  rhi::ShaderStage::Compute, "ShadowCull.cs.spv");
    // Required, a scene may count on it (GpuScene::setMeshDetailPixels)
    auto csClusterLod = loadStage("Cyveyl.ClusterLod", "cyveyl/geometry/ClusterLod.slang",
                                  "csClusterLod", rhi::ShaderStage::Compute, "ClusterLod.cs.spv");
    if (!csClusterLod) {
        return fail(csClusterLod.status());
    }
    auto cpClusterLod =
        device_->createComputePipeline({csClusterLod.value(), "Cyveyl.Pipeline.ClusterLod"});
    if (!cpClusterLod) {
        return fail(cpClusterLod.status());
    }
    clusterLodPipeline_ = cpClusterLod.value();
    // Optional: without one or the other the massive batches cast no shadow
    auto csMassiveShadow =
        loadStage("Cyveyl.MassiveShadowCull", "cyveyl/geometry/MassiveInstancing.slang",
                  "csMassiveShadowCull", rhi::ShaderStage::Compute, "MassiveShadowCull.cs.spv");
    auto csGtao = loadStage("Cyveyl.GtaoCS", "cyveyl/raster/Gtao.slang", "csGtao",
                            rhi::ShaderStage::Compute, "Gtao.cs.spv");
    auto csResolve =
        loadStage("Cyveyl.VisResolveCS", "cyveyl/raster/VisibilityResolve.slang",
                  "csVisibilityResolve", rhi::ShaderStage::Compute, "VisibilityResolve.cs.spv");
    auto csSsRefract = loadStage("Cyveyl.ScreenSpaceRefractCS",
                                 "cyveyl/raster/ScreenSpaceRefraction.slang",
                                 "csScreenSpaceRefraction", rhi::ShaderStage::Compute,
                                 "ScreenSpaceRefraction.cs.spv");
    auto csVolInj = loadStage("Cyveyl.VolumetricInjectCS", "cyveyl/atmosphere/VolumetricFog.slang",
                              "csVolumetricInject", rhi::ShaderStage::Compute,
                              "VolumetricInject.cs.spv");
    auto csVolAcc =
        loadStage("Cyveyl.VolumetricAccumCS", "cyveyl/atmosphere/VolumetricFog.slang",
                  "csVolumetricAccumulate", rhi::ShaderStage::Compute, "VolumetricAccumulate.cs.spv");
    auto csVolComp =
        loadStage("Cyveyl.VolumetricCompCS", "cyveyl/atmosphere/VolumetricFog.slang",
                  "csVolumetricComposite", rhi::ShaderStage::Compute, "VolumetricComposite.cs.spv");
    auto csTaa = loadStage("Cyveyl.TaaCS", "cyveyl/postprocess/Taa.slang", "csTaa",
                           rhi::ShaderStage::Compute, "Taa.cs.spv");
    auto csExp = loadStage("Cyveyl.AutoExpCS", "cyveyl/postprocess/AutoExposure.slang",
                           "csAutoExposure", rhi::ShaderStage::Compute, "AutoExposure.cs.spv");
    auto csBloom = loadStage("Cyveyl.BloomCS", "cyveyl/postprocess/Bloom.slang", "csBloom",
                             rhi::ShaderStage::Compute, "Bloom.cs.spv");
    auto csTone = loadStage("Cyveyl.ToneMapCS", "cyveyl/postprocess/ToneMapAgX.slang",
                            "csToneMapAgX", rhi::ShaderStage::Compute, "ToneMapAgX.cs.spv");
    auto csIblIrr = loadStage("Cyveyl.IblIrrCS", "cyveyl/atmosphere/IblPrefilter.slang",
                              "csPrefilterIrradiance", rhi::ShaderStage::Compute,
                              "IblPrefilterIrradiance.cs.spv");
    auto csIblSpec = loadStage("Cyveyl.IblSpecCS", "cyveyl/atmosphere/IblPrefilter.slang",
                               "csPrefilterSpecular", rhi::ShaderStage::Compute,
                               "IblPrefilterSpecular.cs.spv");
    auto csClusterLights = loadStage("Cyveyl.ClusterLightsCS", "cyveyl/raster/ClusteredLights.slang",
                                     "csClusterLightCull", rhi::ShaderStage::Compute,
                                     "ClusteredLights.cs.spv");
    auto csMotionBlur = loadStage("Cyveyl.MotionBlurCS", "cyveyl/postprocess/MotionBlur.slang",
                                  "csMotionBlur", rhi::ShaderStage::Compute, "MotionBlur.cs.spv");
    auto csDof = loadStage("Cyveyl.DepthOfFieldCS", "cyveyl/postprocess/DepthOfField.slang",
                           "csDepthOfField", rhi::ShaderStage::Compute, "DepthOfField.cs.spv");

    if (!vsShadow || !fsShadow || !csGtao || !csResolve || !csSsRefract || !csVolInj ||
        !csVolAcc || !csVolComp || !csTaa || !csExp || !csBloom || !csTone || !csIblIrr ||
        !csIblSpec || !csClusterLights || !csMotionBlur || !csDof) {
        return fail(Status::error(StatusCode::ShaderCompileFailed,
                                  "Failed to register one or more Pure Raster / v0.5 shaders"));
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
    auto pSsRefract = device_->createComputePipeline(
        {csSsRefract.value(), "Cyveyl.Pipeline.ScreenSpaceRefraction"});
    auto pVolInj =
        device_->createComputePipeline({csVolInj.value(), "Cyveyl.Pipeline.VolumetricInject"});
    auto pVolAcc =
        device_->createComputePipeline({csVolAcc.value(), "Cyveyl.Pipeline.VolumetricAccum"});
    auto pVolComp =
        device_->createComputePipeline({csVolComp.value(), "Cyveyl.Pipeline.VolumetricComposite"});
    auto pIblIrr =
        device_->createComputePipeline({csIblIrr.value(), "Cyveyl.Pipeline.IblIrradiance"});
    auto pIblSpec =
        device_->createComputePipeline({csIblSpec.value(), "Cyveyl.Pipeline.IblSpecular"});
    auto pClusterLights =
        device_->createComputePipeline({csClusterLights.value(), "Cyveyl.Pipeline.ClusterLights"});
    auto pMotionBlur =
        device_->createComputePipeline({csMotionBlur.value(), "Cyveyl.Pipeline.MotionBlur"});
    auto pDof = device_->createComputePipeline({csDof.value(), "Cyveyl.Pipeline.DepthOfField"});
    auto pTaa = device_->createComputePipeline({csTaa.value(), "Cyveyl.Pipeline.TAA"});
    auto pExp = device_->createComputePipeline({csExp.value(), "Cyveyl.Pipeline.AutoExposure"});
    auto pBloom = device_->createComputePipeline({csBloom.value(), "Cyveyl.Pipeline.Bloom"});
    auto pTone = device_->createComputePipeline({csTone.value(), "Cyveyl.Pipeline.ToneMapAgX"});

    // Adopt every created pipeline first so that fail() destroys them
    if (pShadow) shadowPipeline_ = pShadow.value();
    if (vsShadowTested && fsShadowTested) {
        shDesc.vertexShader = vsShadowTested.value();
        shDesc.fragmentShader = fsShadowTested.value();
        shDesc.debugName = "Cyveyl.Pipeline.ShadowMapTested";
        if (auto p = device_->createGraphicsPipeline(shDesc)) {
            shadowTestedPipeline_ = p.value();
        }
    }
    if (csShadowCull) {
        if (auto p = device_->createComputePipeline(
                {csShadowCull.value(), "Cyveyl.Pipeline.ShadowCull"})) {
            shadowCullPipeline_ = p.value();
        }
    }
    if (csMassiveShadow) {
        if (auto p = device_->createComputePipeline(
                {csMassiveShadow.value(), "Cyveyl.Pipeline.MassiveShadowCull"})) {
            massiveShadowPipeline_ = p.value();
        }
    }
    if (pGtao) gtaoPipeline_ = pGtao.value();
    if (pResolve) resolvePipeline_ = pResolve.value();
    if (pSsRefract) ssRefractionPipeline_ = pSsRefract.value();
    if (pVolInj) volumetricInjectPipeline_ = pVolInj.value();
    if (pVolAcc) volumetricAccumPipeline_ = pVolAcc.value();
    if (pVolComp) volumetricCompositePipeline_ = pVolComp.value();
    if (pIblIrr) iblIrradiancePipeline_ = pIblIrr.value();
    if (pIblSpec) iblSpecularPipeline_ = pIblSpec.value();
    if (pClusterLights) clusterLightCullPipeline_ = pClusterLights.value();
    if (pMotionBlur) motionBlurPipeline_ = pMotionBlur.value();
    if (pDof) dofPipeline_ = pDof.value();
    if (pTaa) taaPipeline_ = pTaa.value();
    if (pExp) autoExposurePipeline_ = pExp.value();
    if (pBloom) bloomPipeline_ = pBloom.value();
    if (pTone) toneMapPipeline_ = pTone.value();
    if (!pShadow || !pGtao || !pResolve || !pSsRefract || !pVolInj || !pVolAcc || !pVolComp ||
        !pIblIrr || !pIblSpec || !pClusterLights || !pMotionBlur || !pDof || !pTaa || !pExp ||
        !pBloom || !pTone) {
        return fail(Status::error(StatusCode::PipelineCreationFailed,
                                  "Failed to create one or more Pure Raster / v0.5 pipelines"));
    }

    rhi::SamplerDesc sampDesc{};
    sampDesc.minFilter = rhi::FilterMode::Linear;
    sampDesc.magFilter = rhi::FilterMode::Linear;
    sampDesc.mipFilter = rhi::FilterMode::Linear;
    sampDesc.debugName = "Cyveyl.LinearClampSampler";
    auto sampRes = device_->createSampler(sampDesc);
    if (!sampRes) {
        return fail(sampRes.status());
    }
    linearSampler_ = sampRes.value();


    {
        Status ringSt = createRingParamBuf(sizeof(ResolveScenePointers), "Cyveyl.ResolveParams",
                                           resolveParamsBuf_);
        if (ringSt.isOk()) {
            ringSt = createRingParamBuf(sizeof(ScreenSpaceRefractionUploadGpu),
                                        "Cyveyl.ScreenSpaceRefractionParams",
                                        ssRefractionParamsBuf_);
        }
        if (ringSt.isOk()) {
            ringSt = createRingParamBuf(sizeof(VolumetricFogParamsGpu),
                                        "Cyveyl.VolumetricFogParams", volumetricFogParamsBuf_);
        }
        if (ringSt.isOk()) {
            ringSt = createRingParamBuf(sizeof(ClusterLightCullParamsGpu),
                                        "Cyveyl.ClusterLightParams", clusterLightParamsBuf_);
        }
        if (ringSt.isOk()) {
            ringSt = createRingParamBuf(sizeof(DepthOfFieldParamsGpu), "Cyveyl.DofParams",
                                        dofParamsBuf_);
        }
        if (ringSt.isOk()) {
            ringSt = createRingParamBuf(sizeof(ShadowUploadGpu), "Cyveyl.ShadowParams",
                                        shadowParamsBuf_);
        }
        if (!ringSt.isOk()) {
            return fail(Status::error(StatusCode::AllocationFailed,
                                      "Failed to allocate per-frame parameter ring buffers"));
        }
    }

    // Clustered light grid buffers, one set per frame slot (written on AsyncCompute every frame)
    // (16 x 9 x 24 = 3456 clusters, up to 128 lights/cluster)
    {
        constexpr u64 kClusterCount = 16ull * 9ull * 24ull;
        constexpr u64 kMaxLightsPerCluster = 128ull;
        rhi::BufferDesc gridDesc{};
        gridDesc.size = kClusterCount * 8ull;
        gridDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                         rhi::BufferUsage::TransferDst;
        gridDesc.memory = rhi::MemoryUsage::GpuOnly;
        gridDesc.debugName = "Cyveyl.ClusterLightGrid";
        rhi::BufferDesc idxDesc = gridDesc;
        idxDesc.size = kClusterCount * kMaxLightsPerCluster * sizeof(u32);
        idxDesc.debugName = "Cyveyl.ClusterLightIndices";
        for (u32 slot = 0u; slot < kMaxFramesInFlight; ++slot) {
            auto gRes = device_->createBuffer(gridDesc);
            if (!gRes) {
                return fail(gRes.status());
            }
            clusterLightGridBuf_[slot] = gRes.value();
            auto iRes = device_->createBuffer(idxDesc);
            if (!iRes) {
                return fail(iRes.status());
            }
            clusterLightIndicesBuf_[slot] = iRes.value();
        }
    }

    rhi::BufferDesc expBufDesc{};
    expBufDesc.size = 16ull;
    expBufDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                       rhi::BufferUsage::TransferDst;
    expBufDesc.memory = rhi::MemoryUsage::CpuToGpu;
    expBufDesc.debugName = "Cyveyl.AutoExposureState";
    auto expRes = device_->createBuffer(expBufDesc);
    if (!expRes) {
        return fail(expRes.status());
    }
    exposureBuf_ = expRes.value();
    const f32 initExp[4] = {1.0f, 0.18f, 0.0f, 0.0f};
    // Mandatory: every tone map reads this buffer (an uninitialized exposure blacks out or
    // saturates the image)
    st = device_->uploadBuffer(exposureBuf_, initExp, sizeof(initExp));
    if (!st.isOk()) {
        return fail(st);
    }

    // Ray-traced techniques (Hybrid, path tracers, ReSTIR, DDGI): only the scene is created here,
    // their pipelines when a frame first asks for them (ensureTechniques) or prepareTechniques().
    if (device_->capabilities().hasRayQuery) {
        rtScene_ = std::make_unique<scene::RtScene>(*device_);
        lightHistory_ = std::make_unique<LightHistory>();
    }

    // v0.6 — Paged Virtual Shadow Maps (VSM: 4 clipmaps x 8x8 virtual pages -> 2048x2048 physical pool)
    {
        auto csVsmMark = loadStage("Cyveyl.VsmMarkCS", "cyveyl/raster/VirtualShadowMap.slang",
                                   "csVsmMarkPages", rhi::ShaderStage::Compute, "VsmMarkPages.cs.spv");
        auto csVsmAlloc = loadStage("Cyveyl.VsmAllocCS", "cyveyl/raster/VirtualShadowMap.slang",
                                    "csVsmAllocatePages", rhi::ShaderStage::Compute,
                                    "VsmAllocatePages.cs.spv");
        auto csVsmDraws = loadStage("Cyveyl.VsmDrawsCS", "cyveyl/raster/VirtualShadowMap.slang",
                                    "csVsmBuildDraws", rhi::ShaderStage::Compute,
                                    "VsmBuildDraws.cs.spv");
        auto vsVsm = loadStage("Cyveyl.VsmVS", "cyveyl/raster/VirtualShadowMap.slang",
                               "vsVsmShadowDepth", rhi::ShaderStage::Vertex,
                               "VsmShadowDepth.vs.spv");
        auto fsVsm = loadStage("Cyveyl.VsmFS", "cyveyl/raster/VirtualShadowMap.slang",
                               "fsVsmShadowDepth", rhi::ShaderStage::Fragment,
                               "VsmShadowDepth.fs.spv");
        if (csVsmMark && csVsmAlloc && csVsmDraws && vsVsm && fsVsm) {
            auto pm = device_->createComputePipeline({csVsmMark.value(), "Cyveyl.Pipeline.VsmMark"});
            auto pa =
                device_->createComputePipeline({csVsmAlloc.value(), "Cyveyl.Pipeline.VsmAlloc"});
            auto pd =
                device_->createComputePipeline({csVsmDraws.value(), "Cyveyl.Pipeline.VsmBuildDraws"});
            rhi::GraphicsPipelineDesc vsmGfx{};
            vsmGfx.vertexShader = vsVsm.value();
            vsmGfx.fragmentShader = fsVsm.value();
            vsmGfx.depthFormat = rhi::Format::D32_FLOAT;
            vsmGfx.depthTestEnable = true;
            vsmGfx.depthWriteEnable = true;
            vsmGfx.depthCompareOp = rhi::CompareOp::GreaterOrEqual;
            vsmGfx.debugName = "Cyveyl.Pipeline.VsmShadowDepth";
            auto pg = device_->createGraphicsPipeline(vsmGfx);
            if (pm) vsmMarkPipeline_ = pm.value();
            if (pa) vsmAllocPipeline_ = pa.value();
            if (pd) vsmBuildDrawsPipeline_ = pd.value();
            if (pg) vsmShadowGfxPipeline_ = pg.value();
            if (pm && pa && pd && pg) {
                Status s = createRingParamBuf(sizeof(VsmParamsGpu), "Cyveyl.VsmParams",
                                              vsmParamsBuf_);
                auto makeVsmBuf = [&](u64 sz, rhi::BufferUsage usage, rhi::MemoryUsage mem,
                                      const char* name, rhi::BufferHandle& dst) {
                    if (!s.isOk()) {
                        return;
                    }
                    rhi::BufferDesc bd{};
                    bd.size = alignUp(sz, 64ull);
                    bd.usage = usage;
                    bd.memory = mem;
                    bd.debugName = name;
                    if (auto r = device_->createBuffer(bd)) {
                        dst = r.value();
                    } else {
                        s = r.status();
                    }
                };
                const auto gpuRw = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                                   rhi::BufferUsage::TransferDst;
                makeVsmBuf(256ull * 4ull, gpuRw, rhi::MemoryUsage::GpuOnly, "Cyveyl.VsmPageReqs",
                           vsmPageRequestsBuf_);
                makeVsmBuf(256ull * 4ull, gpuRw, rhi::MemoryUsage::GpuOnly, "Cyveyl.VsmPageTable",
                           vsmPageTableBuf_);
                makeVsmBuf(64ull * 80ull, gpuRw, rhi::MemoryUsage::GpuOnly, "Cyveyl.VsmActivePages",
                           vsmActivePagesBuf_);
                if (s.isOk()) {
                    s = createVsmDrawBuffers(
                        std::min(kVsmFirstDraws, device_->capabilities().maxDrawIndirectCount));
                }
                makeVsmBuf(64ull, gpuRw | rhi::BufferUsage::Indirect, rhi::MemoryUsage::GpuOnly,
                           "Cyveyl.VsmDrawCount", vsmDrawCountBuf_);
                // GPU-local atomics target, copied to per-slot readback buffers each frame
                makeVsmBuf(64ull, gpuRw | rhi::BufferUsage::TransferSrc, rhi::MemoryUsage::GpuOnly,
                           "Cyveyl.VsmStats", vsmStatsBuf_);
                for (u32 slot = 0u; slot < kMaxFramesInFlight; ++slot) {
                    makeVsmBuf(64ull, rhi::BufferUsage::TransferDst, rhi::MemoryUsage::GpuToCpu,
                               "Cyveyl.VsmStatsReadback", vsmStatsReadbackBuf_[slot]);
                }
                if (s.isOk()) {
                    s = ensureVsmPool();
                }
                if (!s.isOk()) {
                    disableFeature("Virtual Shadow Maps", s,
                                   {&vsmMarkPipeline_, &vsmAllocPipeline_, &vsmBuildDrawsPipeline_,
                                    &vsmShadowGfxPipeline_},
                                   {&vsmParamsBuf_, &vsmStatsReadbackBuf_});
                    for (rhi::BufferHandle* b :
                         {&vsmPageRequestsBuf_, &vsmPageTableBuf_, &vsmActivePagesBuf_,
                          &vsmDrawItemsBuf_, &vsmDrawArgsBuf_, &vsmDrawCountBuf_, &vsmStatsBuf_}) {
                        device_->destroyBuffer(*b);
                        *b = {};
                    }
                    device_->destroyTexture(vsmPhysicalPoolTex_);
                    vsmPhysicalPoolTex_ = {};
                }
            } else {
                disableFeature("Virtual Shadow Maps", Status::error(StatusCode::PipelineCreationFailed,
                                                                    "pipeline creation failed"),
                               {&vsmMarkPipeline_, &vsmAllocPipeline_, &vsmBuildDrawsPipeline_,
                                &vsmShadowGfxPipeline_},
                               {});
            }
        }
    }

    // Order-Independent Transparency: McGuire & Bavoil (2013) WBOIT
    {
        auto vsWboit = loadStage("Cyveyl.WboitAccumVS", "cyveyl/raster/Wboit.slang", "vsWboitAccum",
                                 rhi::ShaderStage::Vertex, "WboitAccum.vs.spv");
        auto fsWboit = loadStage("Cyveyl.WboitAccumFS", "cyveyl/raster/Wboit.slang", "fsWboitAccum",
                                 rhi::ShaderStage::Fragment, "WboitAccum.fs.spv");
        auto csWboitComp =
            loadStage("Cyveyl.WboitCompositeCS", "cyveyl/raster/Wboit.slang", "csWboitComposite",
                      rhi::ShaderStage::Compute, "WboitComposite.cs.spv");
        if (vsWboit && fsWboit && csWboitComp) {
            rhi::GraphicsPipelineDesc wboitGfx{};
            wboitGfx.vertexShader = vsWboit.value();
            wboitGfx.fragmentShader = fsWboit.value();
            wboitGfx.colorFormats = {rhi::Format::RGBA32_FLOAT, rhi::Format::R16_FLOAT};
            wboitGfx.attachmentBlendModes = {rhi::BlendMode::Additive,
                                             rhi::BlendMode::WboitRevealage};
            wboitGfx.depthFormat = rhi::Format::D32_FLOAT;
            wboitGfx.cullMode = rhi::CullMode::None;
            wboitGfx.depthTestEnable = true;
            wboitGfx.depthWriteEnable = false;
            wboitGfx.depthCompareOp = rhi::CompareOp::GreaterOrEqual;
            wboitGfx.debugName = "Cyveyl.Pipeline.WboitAccumulate";
            auto pAcc = device_->createGraphicsPipeline(wboitGfx);
            auto pComp = device_->createComputePipeline(
                {csWboitComp.value(), "Cyveyl.Pipeline.WboitComposite"});
            if (pAcc) wboitAccumPipeline_ = pAcc.value();
            if (pComp) wboitCompositePipeline_ = pComp.value();
            Status s = (pAcc && pComp) ? createRingParamBuf(sizeof(WboitUploadGpu),
                                                            "Cyveyl.WboitParams", wboitParamsBuf_)
                                       : Status::error(StatusCode::PipelineCreationFailed,
                                                       "pipeline creation failed");
            if (!s.isOk()) {
                disableFeature("WBOIT", s, {&wboitAccumPipeline_, &wboitCompositePipeline_},
                               {&wboitParamsBuf_});
            }
        }
    }

    // v0.7 — Hi-Z Screen-Space Reflections (Mode 1 RasterPure)
    {
        if (auto csSsr = loadStage("Cyveyl.HizSsrCS", "cyveyl/raster/HizSsr.slang", "csHizSsr",
                                   rhi::ShaderStage::Compute, "HizSsr.cs.spv")) {
            if (auto pSsr = device_->createComputePipeline({csSsr.value(), "Cyveyl.Pipeline.HizSsr"})) {
                hizSsrPipeline_ = pSsr.value();
                Status s = createRingParamBuf(sizeof(HizSsrParamsGpu), "Cyveyl.SsrParams",
                                              ssrParamsBuf_);
                if (!s.isOk()) {
                    disableFeature("Hi-Z SSR", s, {&hizSsrPipeline_}, {&ssrParamsBuf_});
                }
            }
        }
    }

    // v0.7 — GPU Texture Streaming Mip-Feedback (GPU-local atomics + per-slot readback copies)
    {
        if (auto csFb = loadStage("Cyveyl.MipFeedbackCS", "cyveyl/scene/MipFeedback.slang",
                                  "csTextureMipFeedback", rhi::ShaderStage::Compute,
                                  "MipFeedback.cs.spv")) {
            if (auto pFb = device_->createComputePipeline(
                    {csFb.value(), "Cyveyl.Pipeline.TextureMipFeedback"})) {
                mipFeedbackPipeline_ = pFb.value();
                Status s = createRingParamBuf(sizeof(MipFeedbackParamsGpu),
                                              "Cyveyl.MipFeedbackParams", mipFeedbackParamsBuf_);
                const u64 fbBytes = static_cast<u64>(mipFeedbackSlotCount(*device_)) * sizeof(u32);
                if (s.isOk()) {
                    rhi::BufferDesc fbDesc{};
                    fbDesc.size = fbBytes;
                    fbDesc.usage = rhi::BufferUsage::Storage |
                                   rhi::BufferUsage::ShaderDeviceAddress |
                                   rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc;
                    fbDesc.memory = rhi::MemoryUsage::GpuOnly;
                    fbDesc.registerBindless = false;
                    fbDesc.debugName = "Cyveyl.MipFeedbackOut";
                    if (auto bFb = device_->createBuffer(fbDesc)) {
                        mipFeedbackOutBuf_ = bFb.value();
                    } else {
                        s = bFb.status();
                    }
                }
                for (u32 slot = 0u; slot < kMaxFramesInFlight && s.isOk(); ++slot) {
                    rhi::BufferDesc rbDesc{};
                    rbDesc.size = fbBytes;
                    rbDesc.usage = rhi::BufferUsage::TransferDst;
                    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
                    rbDesc.registerBindless = false;
                    rbDesc.debugName = "Cyveyl.MipFeedbackReadback";
                    if (auto bRb = device_->createBuffer(rbDesc)) {
                        mipFeedbackReadbackBuf_[slot] = bRb.value();
                    } else {
                        s = bRb.status();
                    }
                }
                if (!s.isOk()) {
                    disableFeature("Texture mip feedback", s, {&mipFeedbackPipeline_},
                                   {&mipFeedbackParamsBuf_, &mipFeedbackReadbackBuf_});
                    device_->destroyBuffer(mipFeedbackOutBuf_);
                    mipFeedbackOutBuf_ = {};
                }
            }
        }
    }

    // Forward+ (RasterForward): light sort, depth bins and tile bitmasks (compute), opaque and sky
    // graphics pipelines for every MSAA sample count the device supports
    {
        const bool waveOps = device_->capabilities().hasFragmentSubgroupOps;
        auto csSort = loadStage("Cyveyl.ForwardLightSortCS", "cyveyl/raster/ForwardPlus.slang",
                                "csForwardLightSort", rhi::ShaderStage::Compute,
                                "ForwardLightSort.cs.spv");
        auto csBins = loadStage("Cyveyl.ForwardDepthBinsCS", "cyveyl/raster/ForwardPlus.slang",
                                "csForwardDepthBins", rhi::ShaderStage::Compute,
                                "ForwardDepthBins.cs.spv");
        auto csTiles = loadStage("Cyveyl.ForwardTileCullCS", "cyveyl/raster/ForwardPlus.slang",
                                 "csForwardTileCull", rhi::ShaderStage::Compute,
                                 "ForwardTileCull.cs.spv");
        auto csMotion = loadStage("Cyveyl.VisMotionCS", "cyveyl/raster/VisibilityResolve.slang",
                                  "csVisibilityMotion", rhi::ShaderStage::Compute,
                                  "VisibilityMotion.cs.spv");
        auto vsFwd = loadStage("Cyveyl.ForwardPlusVS", "cyveyl/raster/ForwardPlus.slang",
                               "vsForwardPlus", rhi::ShaderStage::Vertex, "ForwardPlus.vs.spv");
        auto fsFwd = waveOps ? loadStage("Cyveyl.ForwardPlusWaveFS", "cyveyl/raster/ForwardPlus.slang",
                                         "fsForwardPlusWave", rhi::ShaderStage::Fragment,
                                         "ForwardPlusWave.fs.spv")
                             : loadStage("Cyveyl.ForwardPlusFS", "cyveyl/raster/ForwardPlus.slang",
                                         "fsForwardPlus", rhi::ShaderStage::Fragment,
                                         "ForwardPlus.fs.spv");
        auto vsSky = loadStage("Cyveyl.ForwardSkyVS", "cyveyl/raster/ForwardPlus.slang",
                               "vsForwardSky", rhi::ShaderStage::Vertex, "ForwardSky.vs.spv");
        auto fsSky = loadStage("Cyveyl.ForwardSkyFS", "cyveyl/raster/ForwardPlus.slang",
                               "fsForwardSky", rhi::ShaderStage::Fragment, "ForwardSky.fs.spv");
        Status s = Status::ok();
        if (csSort && csBins && csTiles && csMotion && vsFwd && fsFwd && vsSky && fsSky) {
            auto pSort = device_->createComputePipeline(
                {csSort.value(), "Cyveyl.Pipeline.ForwardLightSort"});
            auto pBins = device_->createComputePipeline(
                {csBins.value(), "Cyveyl.Pipeline.ForwardDepthBins"});
            auto pTiles = device_->createComputePipeline(
                {csTiles.value(), "Cyveyl.Pipeline.ForwardTileCull"});
            auto pMotion = device_->createComputePipeline(
                {csMotion.value(), "Cyveyl.Pipeline.VisibilityMotion"});
            if (pSort) forwardSortPipeline_ = pSort.value();
            if (pBins) forwardBinsPipeline_ = pBins.value();
            if (pTiles) forwardTilesPipeline_ = pTiles.value();
            if (pMotion) visMotionPipeline_ = pMotion.value();
            if (!pSort || !pBins || !pTiles || !pMotion) {
                s = Status::error(StatusCode::PipelineCreationFailed, "pipeline creation failed");
            }
            const u32 maxSamples = device_->capabilities().maxMsaaSamples;
            const u32 sampleCounts = device_->capabilities().msaaSampleCounts;
            for (u32 level = 0u; level < 4u && s.isOk(); ++level) {
                const u32 samples = 1u << level;
                if (samples > maxSamples) {
                    break;
                }
                if ((sampleCounts & samples) == 0u) {
                    continue; // no pipeline: forwardMsaaSamples() falls back to a lower count
                }
                rhi::GraphicsPipelineDesc g{};
                g.vertexShader = vsFwd.value();
                g.fragmentShader = fsFwd.value();
                g.colorFormats = {rhi::Format::RGBA16_FLOAT};
                g.cullMode = rhi::CullMode::None;
                g.sampleCount = samples;
                if (samples > 1u) {
                    // Own multisampled depth (reversed Z)
                    g.depthFormat = rhi::Format::D32_FLOAT;
                    g.depthTestEnable = true;
                    g.depthWriteEnable = true;
                    g.depthCompareOp = rhi::CompareOp::GreaterOrEqual;
                }
                g.debugName = "Cyveyl.Pipeline.ForwardPlus";
                auto pOpaque = device_->createGraphicsPipeline(g);
                rhi::GraphicsPipelineDesc k = g;
                k.vertexShader = vsSky.value();
                k.fragmentShader = fsSky.value();
                k.depthWriteEnable = false; // MSAA: keeps the samples still at the far plane
                k.debugName = "Cyveyl.Pipeline.ForwardSky";
                auto pSky = device_->createGraphicsPipeline(k);
                if (pOpaque) forwardOpaquePipelines_[level] = pOpaque.value();
                if (pSky) forwardSkyPipelines_[level] = pSky.value();
                if (!pOpaque || !pSky) {
                    s = Status::error(StatusCode::PipelineCreationFailed,
                                      "pipeline creation failed");
                }
            }
            if (s.isOk()) {
                s = createRingParamBuf(sizeof(ForwardPlusUploadGpu), "Cyveyl.ForwardPlusParams",
                                       forwardParamsBuf_);
            }
        } else {
            s = Status::error(StatusCode::ShaderCompileFailed, "shader unavailable");
        }
        if (!s.isOk()) {
            disableFeature("Forward+", s,
                           {&forwardSortPipeline_, &forwardBinsPipeline_, &forwardTilesPipeline_,
                            &visMotionPipeline_, &forwardOpaquePipelines_[0],
                            &forwardOpaquePipelines_[1], &forwardOpaquePipelines_[2],
                            &forwardOpaquePipelines_[3], &forwardSkyPipelines_[0],
                            &forwardSkyPipelines_[1], &forwardSkyPipelines_[2],
                            &forwardSkyPipelines_[3]},
                           {&forwardParamsBuf_});
        }
    }

    // v0.7 — Stereo VR Multiview (VK_KHR_multiview + optional VK_KHR_fragment_shading_rate VRS)
    if (device_->capabilities().hasMultiview && device_->capabilities().maxMultiviewViewCount >= 2u) {
        auto vsSt = loadStage("Cyveyl.StereoVS", "cyveyl/raster/StereoMultiview.slang",
                              "vsStereoMultiview", rhi::ShaderStage::Vertex,
                              "StereoMultiview.vs.spv");
        auto fsSt = loadStage("Cyveyl.StereoFS", "cyveyl/raster/StereoMultiview.slang",
                              "fsStereoMultiview", rhi::ShaderStage::Fragment,
                              "StereoMultiview.fs.spv");
        auto csStTm = loadStage("Cyveyl.StereoToneMapCS", "cyveyl/raster/StereoMultiview.slang",
                                "csStereoToneMap", rhi::ShaderStage::Compute,
                                "StereoToneMap.cs.spv");
        if (vsSt && fsSt && csStTm) {
            rhi::GraphicsPipelineDesc stGfx{};
            stGfx.vertexShader = vsSt.value();
            stGfx.fragmentShader = fsSt.value();
            stGfx.colorFormats = {rhi::Format::RGBA16_FLOAT};
            stGfx.depthFormat = rhi::Format::D32_FLOAT;
            stGfx.cullMode = rhi::CullMode::None;
            stGfx.depthTestEnable = true;
            stGfx.depthWriteEnable = true;
            stGfx.depthCompareOp = rhi::CompareOp::GreaterOrEqual;
            stGfx.viewMask = 0x3u; // Render Left (bit 0) + Right (bit 1) eyes in a single pass!
            stGfx.enableFragmentShadingRate = true;
            stGfx.debugName = "Cyveyl.Pipeline.StereoMultiview";
            auto pSt = device_->createGraphicsPipeline(stGfx);
            auto pStTm = device_->createComputePipeline(
                {csStTm.value(), "Cyveyl.Pipeline.StereoToneMap"});
            if (pSt) stereoMultiviewPipeline_ = pSt.value();
            if (pStTm) stereoToneMapPipeline_ = pStTm.value();
            Status s = (pSt && pStTm)
                           ? createRingParamBuf(sizeof(StereoMultiviewParamsGpu),
                                                "Cyveyl.StereoParams", stereoParamsBuf_)
                           : Status::error(StatusCode::PipelineCreationFailed,
                                           "pipeline creation failed");
            if (s.isOk()) {
                s = createRingParamBuf(sizeof(scene::GpuCameraData) * 2ull,
                                       "Cyveyl.StereoCameras", stereoCamerasBuf_);
            }
            if (!s.isOk()) {
                disableFeature("Stereo multiview", s,
                               {&stereoMultiviewPipeline_, &stereoToneMapPipeline_},
                               {&stereoParamsBuf_, &stereoCamerasBuf_});
            }
        }
    }

    // Stereo Forward+ (renderStereoFrame with RasterForward): multiview opaque / sky pipelines
    // with their own depth (no prepass) and per-eye tile culling. Needs the mono Forward+ passes
    // (light sort, depth bins, parameter ring) and the stereo cameras.
    if (stereoMultiviewPipeline_.valid() && forwardOpaquePipelines_[0].valid()) {
        const bool waveOps = device_->capabilities().hasFragmentSubgroupOps;
        auto csTiles = loadStage("Cyveyl.ForwardTileCullStereoCS", "cyveyl/raster/ForwardPlus.slang",
                                 "csForwardTileCullStereo", rhi::ShaderStage::Compute,
                                 "ForwardTileCullStereo.cs.spv");
        auto vsFwd = loadStage("Cyveyl.ForwardPlusStereoVS", "cyveyl/raster/ForwardPlus.slang",
                               "vsForwardPlusStereo", rhi::ShaderStage::Vertex,
                               "ForwardPlusStereo.vs.spv");
        auto fsFwd = waveOps
                         ? loadStage("Cyveyl.ForwardPlusStereoWaveFS",
                                     "cyveyl/raster/ForwardPlus.slang", "fsForwardPlusStereoWave",
                                     rhi::ShaderStage::Fragment, "ForwardPlusStereoWave.fs.spv")
                         : loadStage("Cyveyl.ForwardPlusStereoFS", "cyveyl/raster/ForwardPlus.slang",
                                     "fsForwardPlusStereo", rhi::ShaderStage::Fragment,
                                     "ForwardPlusStereo.fs.spv");
        auto vsSky = loadStage("Cyveyl.ForwardSkyVS", "cyveyl/raster/ForwardPlus.slang",
                               "vsForwardSky", rhi::ShaderStage::Vertex, "ForwardSky.vs.spv");
        auto fsSky = loadStage("Cyveyl.ForwardSkyStereoFS", "cyveyl/raster/ForwardPlus.slang",
                               "fsForwardSkyStereo", rhi::ShaderStage::Fragment,
                               "ForwardSkyStereo.fs.spv");
        Status s = Status::ok();
        if (csTiles && vsFwd && fsFwd && vsSky && fsSky) {
            auto pTiles = device_->createComputePipeline(
                {csTiles.value(), "Cyveyl.Pipeline.ForwardTileCullStereo"});
            if (pTiles) {
                forwardStereoTilesPipeline_ = pTiles.value();
            } else {
                s = Status::error(StatusCode::PipelineCreationFailed, "pipeline creation failed");
            }
            const u32 maxSamples = device_->capabilities().maxMsaaSamples;
            const u32 sampleCounts = device_->capabilities().msaaSampleCounts;
            for (u32 level = 0u; level < 4u && s.isOk(); ++level) {
                const u32 samples = 1u << level;
                if (samples > maxSamples) {
                    break;
                }
                if ((sampleCounts & samples) == 0u) {
                    continue; // no pipeline: forwardMsaaSamples() falls back to a lower count
                }
                rhi::GraphicsPipelineDesc g{};
                g.vertexShader = vsFwd.value();
                g.fragmentShader = fsFwd.value();
                g.colorFormats = {rhi::Format::RGBA16_FLOAT};
                g.depthFormat = rhi::Format::D32_FLOAT;
                g.cullMode = rhi::CullMode::None;
                g.depthTestEnable = true;
                g.depthWriteEnable = true;
                g.depthCompareOp = rhi::CompareOp::GreaterOrEqual; // reversed Z
                g.viewMask = 0x3u;
                g.enableFragmentShadingRate = true;
                g.sampleCount = samples;
                g.debugName = "Cyveyl.Pipeline.ForwardPlusStereo";
                auto pOpaque = device_->createGraphicsPipeline(g);
                rhi::GraphicsPipelineDesc k = g;
                k.vertexShader = vsSky.value();
                k.fragmentShader = fsSky.value();
                k.depthWriteEnable = false; // only where the depth is still at the far plane
                k.debugName = "Cyveyl.Pipeline.ForwardSkyStereo";
                auto pSky = device_->createGraphicsPipeline(k);
                if (pOpaque) forwardStereoOpaquePipelines_[level] = pOpaque.value();
                if (pSky) forwardStereoSkyPipelines_[level] = pSky.value();
                if (!pOpaque || !pSky) {
                    s = Status::error(StatusCode::PipelineCreationFailed,
                                      "pipeline creation failed");
                }
            }
        } else {
            s = Status::error(StatusCode::ShaderCompileFailed, "shader unavailable");
        }
        if (!s.isOk()) {
            disableFeature("Stereo Forward+", s,
                           {&forwardStereoTilesPipeline_, &forwardStereoOpaquePipelines_[0],
                            &forwardStereoOpaquePipelines_[1], &forwardStereoOpaquePipelines_[2],
                            &forwardStereoOpaquePipelines_[3], &forwardStereoSkyPipelines_[0],
                            &forwardStereoSkyPipelines_[1], &forwardStereoSkyPipelines_[2],
                            &forwardStereoSkyPipelines_[3]},
                           {});
        }
    }

    // v0.7 — 256-Bin Log-Luminance Histogram Auto-Exposure + Light Shafts + FXAA/LensFX
    {
        auto csAeH = loadStage("Cyveyl.AutoExpHistCS", "cyveyl/postprocess/AutoExposure.slang",
                               "csAutoExposureHistogram", rhi::ShaderStage::Compute,
                               "AutoExposureHistogram.cs.spv");
        auto csAeR = loadStage("Cyveyl.AutoExpRedCS", "cyveyl/postprocess/AutoExposure.slang",
                               "csAutoExposureReduce", rhi::ShaderStage::Compute,
                               "AutoExposureReduce.cs.spv");
        if (csAeH && csAeR) {
            auto pH = device_->createComputePipeline({csAeH.value(), "Cyveyl.Pipeline.AutoExpHist"});
            auto pR = device_->createComputePipeline({csAeR.value(), "Cyveyl.Pipeline.AutoExpRed"});
            rhi::BufferDesc hbDesc{};
            hbDesc.size = 256ull * sizeof(u32);
            hbDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                           rhi::BufferUsage::TransferDst;
            hbDesc.memory = rhi::MemoryUsage::GpuOnly;
            hbDesc.registerBindless = false;
            hbDesc.debugName = "Cyveyl.AutoExposureHistogram";
            auto bH = device_->createBuffer(hbDesc);
            if (pH) autoExposureHistPipeline_ = pH.value();
            if (pR) autoExposureReducePipeline_ = pR.value();
            if (bH) autoExposureHistBuf_ = bH.value();
            Status histSt = Status::ok();
            if (pH && pR && bH) {
                // Zero-initialize histogram buffer once
                auto initCmd = device_->beginCommandList(rhi::QueueType::Graphics);
                if (initCmd) {
                    initCmd.value()->fillBuffer(autoExposureHistBuf_, 0ull, 256ull * sizeof(u32), 0u);
                    histSt = device_->submitAndWait(initCmd.takeValue());
                } else {
                    histSt = initCmd.status();
                }
            } else {
                histSt = Status::error(StatusCode::AllocationFailed,
                                       "pipeline or histogram buffer creation failed");
            }
            if (!histSt.isOk()) {
                // Never keep the feature with a histogram that was not zero-initialized
                disableFeature("Histogram auto-exposure", histSt,
                               {&autoExposureHistPipeline_, &autoExposureReducePipeline_}, {});
                device_->destroyBuffer(autoExposureHistBuf_);
                autoExposureHistBuf_ = {};
            }
        }

        if (auto csLs = loadStage("Cyveyl.LightShaftsCS", "cyveyl/postprocess/CinematicPostFx.slang",
                                  "csLightShafts", rhi::ShaderStage::Compute, "LightShafts.cs.spv")) {
            if (auto pLs = device_->createComputePipeline(
                    {csLs.value(), "Cyveyl.Pipeline.LightShafts"})) {
                lightShaftsPipeline_ = pLs.value();
            }
        }
        if (auto csFx = loadStage("Cyveyl.FxaaLensCS", "cyveyl/postprocess/CinematicPostFx.slang",
                                  "csFxaaAndLensFx", rhi::ShaderStage::Compute,
                                  "FxaaLensFx.cs.spv")) {
            if (auto pFx = device_->createComputePipeline(
                    {csFx.value(), "Cyveyl.Pipeline.FxaaLensFx"})) {
                fxaaLensPipeline_ = pFx.value();
            }
        }
        // Frame data guides (FrameData.h): optional, the frame data is then never produced
        if (auto csFg = loadStage("Cyveyl.FrameGuidesCS", "cyveyl/common/FrameGuides.slang",
                                  "csFrameGuides", rhi::ShaderStage::Compute,
                                  "FrameGuides.cs.spv")) {
            if (auto pFg = device_->createComputePipeline(
                    {csFg.value(), "Cyveyl.Pipeline.FrameGuides"})) {
                frameGuidesPipeline_ = pFg.value();
            }
        }
        // FrameDataMask::FinalWithoutUi copy: optional, that frame data is then never produced
        if (auto csCp = loadStage("Cyveyl.CopyTextureCS", "cyveyl/postprocess/CopyTexture.slang",
                                  "csCopyTexture", rhi::ShaderStage::Compute,
                                  "CopyTexture.cs.spv")) {
            if (auto pCp = device_->createComputePipeline(
                    {csCp.value(), "Cyveyl.Pipeline.CopyTexture"})) {
                copyTexturePipeline_ = pCp.value();
            }
        }
        // Sky + motion pass of enableOpaqueLighting = false: optional, that setting is then ignored
        if (auto csSm = loadStage("Cyveyl.VisSkyMotionCS", "cyveyl/raster/VisibilityResolve.slang",
                                  "csVisibilitySkyMotion", rhi::ShaderStage::Compute,
                                  "VisibilitySkyMotion.cs.spv")) {
            if (auto pSm = device_->createComputePipeline(
                    {csSm.value(), "Cyveyl.Pipeline.VisibilitySkyMotion"})) {
                skyMotionPipeline_ = pSm.value();
            }
        }
    }

    // (Re-)register extensions registered before initialize() or across a re-initialization
    {
        std::lock_guard<std::recursive_mutex> lock(extensionsMutex_);
        const ExtensionContext extCtx = makeExtensionContext();
        // onRegister() may itself (un)register extensions and so reallocate or reorder
        // extensions_: no reference is kept across the callback and the search restarts.
        for (;;) {
            const auto it = std::find_if(extensions_.begin(), extensions_.end(),
                                         [](const RegisteredExtension& e) {
                                             return !e.registeredWithContext &&
                                                    e.extension != nullptr;
                                         });
            if (it == extensions_.end()) {
                break;
            }
            IRenderExtension* const ext = it->extension;
            it->registeredWithContext = true; // before the callback: never visited twice
            ExtensionContext ctxCopy = extCtx;
            Status extSt = ext->onRegister(ctxCopy);
            if (!extSt.isOk()) {
                // Still marked as registered: the shutdown() of fail() calls its onUnregister(),
                // which releases what it made before it failed
                return fail(extSt);
            }
        }
    }

    return Status::ok();
}

// ============================================================================
// Extensions
// ============================================================================

ExtensionContext Renderer::makeExtensionContext() const {
    return ExtensionContext{
        *device_,
        device_->bindlessHeap(),
        *shaderSys_,
        shaderSourceRoot_,
        precompiledSpvDir_,
        kMaxFramesInFlight,
    };
}

usize Renderer::extensionCount() const noexcept {
    std::lock_guard<std::recursive_mutex> lock(extensionsMutex_);
    return extensions_.size();
}

Status Renderer::registerExtension(IRenderExtension* extension, i32 priority) {
    return registerExtension(extension, ExtensionStagePriorities(priority));
}

Status Renderer::registerExtension(IRenderExtension* extension,
                                   const ExtensionStagePriorities& stagePriorities) {
    RegisteredExtension entry{};
    entry.extension = extension;
    entry.stagePriorities = stagePriorities;
    return registerExtensionImpl(std::move(entry));
}

Status Renderer::registerExtension(std::shared_ptr<IRenderExtension> extension, i32 priority) {
    return registerExtension(std::move(extension), ExtensionStagePriorities(priority));
}

Status Renderer::registerExtension(std::shared_ptr<IRenderExtension> extension,
                                   const ExtensionStagePriorities& stagePriorities) {
    RegisteredExtension entry{};
    entry.extension = extension.get();
    entry.owner = std::move(extension);
    entry.stagePriorities = stagePriorities;
    return registerExtensionImpl(std::move(entry));
}

Status Renderer::registerExtensionImpl(RegisteredExtension entry) {
    if (entry.extension == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Cannot register null IRenderExtension");
    }
    std::lock_guard<std::recursive_mutex> lock(extensionsMutex_);
    const auto isPendingRegister = [&](const IRenderExtension* ext) {
        bool registered = false;
        for (const auto& op : pendingExtensionOps_) {
            if (op.entry.extension == ext) {
                registered = op.isRegister;
            }
        }
        return registered;
    };
    for (const auto& e : extensions_) {
        if (e.extension == entry.extension) {
            return Status::error(StatusCode::InvalidArgument,
                                 "IRenderExtension is already registered");
        }
    }
    if (isPendingRegister(entry.extension)) {
        return Status::error(StatusCode::InvalidArgument, "IRenderExtension is already registered");
    }
    entry.registrationOrder = nextExtensionOrder_++;
    if (frameInProgress_) {
        // Deferred: never mutate extensions_ while a frame (and dispatchExtensions) is running
        PendingExtensionOp op{};
        op.isRegister = true;
        op.entry = std::move(entry);
        pendingExtensionOps_.push_back(std::move(op));
        return Status::ok();
    }
    return addExtensionLocked(std::move(entry));
}

Status Renderer::addExtensionLocked(RegisteredExtension entry) {
    if (device_ != nullptr && shaderSys_ != nullptr) {
        ExtensionContext extCtx = makeExtensionContext();
        Status st = entry.extension->onRegister(extCtx);
        if (!st.isOk()) {
            entry.extension->onUnregister(); // releases what it made before it failed
            return st;
        }
        entry.registeredWithContext = true;
    }
    extensions_.push_back(std::move(entry));
    rebuildExtensionStageOrder();
    return Status::ok();
}

bool Renderer::unregisterExtension(IRenderExtension* extension) {
    if (extension == nullptr) {
        return false;
    }
    std::lock_guard<std::recursive_mutex> lock(extensionsMutex_);
    if (frameInProgress_) {
        bool known = false;
        for (const auto& e : extensions_) {
            known = known || (e.extension == extension);
        }
        for (const auto& op : pendingExtensionOps_) {
            if (op.entry.extension == extension) {
                known = op.isRegister;
            }
        }
        if (!known) {
            return false;
        }
        PendingExtensionOp op{};
        op.isRegister = false;
        op.entry.extension = extension;
        pendingExtensionOps_.push_back(std::move(op));
        return true;
    }
    return removeExtensionLocked(extension);
}

bool Renderer::removeExtensionLocked(IRenderExtension* extension) {
    const auto findEntry = [this, extension]() {
        return std::find_if(
            extensions_.begin(), extensions_.end(),
            [extension](const RegisteredExtension& e) { return e.extension == extension; });
    };
    auto it = findEntry();
    if (it == extensions_.end()) {
        return false;
    }
    if (it->registeredWithContext) {
        // A shared_ptr registration must survive its own onUnregister(), even if that callback
        // unregisters it again
        const std::shared_ptr<IRenderExtension> keepAlive = it->owner;
        it->registeredWithContext = false; // a nested unregister must not notify twice
        if (device_ != nullptr) {
            // The extension's GPU resources may still be referenced by in-flight frames
            (void)flushInFlightFrames();
        }
        extension->onUnregister();
        // onUnregister() may (un)register other extensions: the iterator is stale
        it = findEntry();
    }
    if (it != extensions_.end()) {
        extensions_.erase(it);
        rebuildExtensionStageOrder();
    }
    return true;
}

Status Renderer::applyPendingExtensionOps() {
    std::lock_guard<std::recursive_mutex> lock(extensionsMutex_);
    Status firstErr = Status::ok();
    // Swap first: onRegister()/onUnregister() may themselves (re-)register extensions
    std::vector<PendingExtensionOp> ops;
    ops.swap(pendingExtensionOps_);
    for (auto& op : ops) {
        if (op.isRegister) {
            Status st = addExtensionLocked(std::move(op.entry));
            if (!st.isOk() && firstErr.isOk()) {
                firstErr = st;
            }
        } else {
            (void)removeExtensionLocked(op.entry.extension);
        }
    }
    return firstErr;
}

// End of renderFrame() / renderStereoFrame(), on every exit path: extension operations queued
// during the frame (from recordPasses() or from another thread) are applied now.
void Renderer::endFrameInProgress() {
    std::lock_guard<std::recursive_mutex> lock(extensionsMutex_);
    frameInProgress_ = false;
    Status extSt = applyPendingExtensionOps();
    if (!extSt.isOk() && deferredExtensionError_.isOk()) {
        deferredExtensionError_ = extSt;
    }
}

void Renderer::rebuildExtensionStageOrder() {
    // Pre-sorted per stage at (un)registration time: dispatchExtensions() never allocates/sorts
    for (usize stageIdx = 0u; stageIdx < extensionStageOrder_.size(); ++stageIdx) {
        auto& order = extensionStageOrder_[stageIdx];
        order.clear();
        const RenderStage stage = static_cast<RenderStage>(stageIdx);
        for (u32 i = 0u; i < static_cast<u32>(extensions_.size()); ++i) {
            const auto& e = extensions_[i];
            if (e.extension != nullptr && hasStage(e.extension->getSupportedStages(), stage)) {
                order.push_back(i);
            }
        }
        std::stable_sort(order.begin(), order.end(), [&](u32 a, u32 b) {
            const i32 pa = extensions_[a].stagePriorities.priorities[stageIdx];
            const i32 pb = extensions_[b].stagePriorities.priorities[stageIdx];
            if (pa != pb) {
                return pa < pb;
            }
            return extensions_[a].registrationOrder < extensions_[b].registrationOrder;
        });
    }
}

Status Renderer::dispatchExtensions(RenderStage stage, graph::RenderGraph& rg,
                                    const FrameBlackboard& blackboard, u32& invocationCounter) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.dispatchExtensions");
    std::lock_guard<std::recursive_mutex> lock(extensionsMutex_);
    const auto& order = extensionStageOrder_[static_cast<usize>(stage)];
    // Indices stay valid: extensions_ is never mutated while frameInProgress_ (ops are queued)
    for (const u32 idx : order) {
        RegisteredExtension& entry = extensions_[idx];
        Status st = entry.extension->recordPasses(stage, rg, blackboard);
        entry.recordedThisFrame = true;
        if (!st.isOk()) {
            return st;
        }
        ++invocationCounter;
    }
    return Status::ok();
}

void Renderer::notifyExtensionsFrameEnd(u32 frameSlot, bool committed) noexcept {
    std::lock_guard<std::recursive_mutex> lock(extensionsMutex_);
    for (auto& entry : extensions_) {
        if (entry.recordedThisFrame && entry.extension != nullptr) {
            if (committed) {
                entry.extension->onFrameCommitted(frameSlot);
            } else {
                entry.extension->onFrameDiscarded(frameSlot);
            }
        }
        entry.recordedThisFrame = false;
    }
}

// ============================================================================
// Hooks
// ============================================================================

// A frame in flight may still execute the previous hook's passes (its pipelines and history
// textures): changing a hook waits for them, like unregisterExtension() does.
void Renderer::setDenoiserHook(DenoiserHook* hook) noexcept {
    if (hook != denoiserHook_) {
        (void)flushInFlightFrames();
    }
    denoiserHook_ = hook;
}

void Renderer::setUpscalerHook(UpscalerHook* hook) noexcept {
    if (hook != upscalerHook_) {
        (void)flushInFlightFrames();
    }
    upscalerHook_ = hook;
}

void Renderer::setReconstructionHook(ReconstructionHook* hook) noexcept {
    if (hook != reconstructionHook_) {
        (void)flushInFlightFrames();
    }
    reconstructionHook_ = hook;
}

// ============================================================================
// Frame slots, in-flight tracking & telemetry readbacks
// ============================================================================

Status Renderer::flushInFlightFrames() {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.flushInFlightFrames");
    if (device_ == nullptr) {
        return Status::ok();
    }
    Status lastErr = Status::ok();
    for (auto& s : inFlightSlots_) {
        if (s.active) {
            if (!device_->isDeviceLost()) {
                Status st = s.receipt.waitAll(*device_);
                if (!st.isOk()) {
                    lastErr = st;
                }
            }
            s.receipt.transients.release(*device_);
            s.receipt = {};
            s.active = false;
        }
    }
    return lastErr;
}

Status Renderer::reclaimFrameSlot(u32 slot) {
    InFlightSlot& s = inFlightSlots_[slot];
    if (!s.active) {
        return Status::ok();
    }
    Status waitSt = device_->isDeviceLost() ? Status::ok() : s.receipt.waitAll(*device_);
    s.receipt.transients.release(*device_);
    s.receipt = {};
    s.active = false;
    return waitSt;
}

Status Renderer::reclaimSlotsForFrame(u32 configuredFif, u32 slot) {
    // Slots beyond the configured ring (framesInFlight lowered at runtime) are drained too, so
    // their transients and per-slot buffers are never left behind.
    for (u32 i = configuredFif; i < kMaxFramesInFlight; ++i) {
        Status st = reclaimFrameSlot(i);
        if (!st.isOk()) {
            return st;
        }
    }
    return reclaimFrameSlot(slot);
}

void Renderer::buildCrossFrameWaits() {
    // Every persistent resource (history textures, ReSTIR reservoirs, wavefront queues, VSM/DDGI
    // state, extension buffers...) is imported without inter-frame state. The previous frame's
    // graphics AND compute timelines are therefore waited on by the first batch of BOTH queues of
    // the new frame: frame N+1 can neither overwrite (WAR) nor read before completion (RAW) what
    // frame N touches, on either queue. CPU recording of frame N+1 still overlaps frame N's GPU.
    crossFrameWaits_.clear();
    if (lastSubmittedGraphicsTimeline_ > 0ull) {
        rhi::TimelineWait w{};
        w.queue = rhi::QueueType::Graphics;
        w.value = lastSubmittedGraphicsTimeline_;
        w.stage = rhi::PipelineStage::AllCommands;
        crossFrameWaits_.push_back(w);
    }
    if (lastSubmittedComputeTimeline_ > 0ull) {
        rhi::TimelineWait w{};
        w.queue = rhi::QueueType::AsyncCompute;
        w.value = lastSubmittedComputeTimeline_;
        w.stage = rhi::PipelineStage::AllCommands;
        crossFrameWaits_.push_back(w);
    }
}

u32 Renderer::inFlightFrameCount() const noexcept {
    if (device_ == nullptr) {
        return 0u;
    }
    u32 count = 0u;
    for (const auto& s : inFlightSlots_) {
        if (!s.active) continue;
        const bool gfxDone =
            device_->isTimelineComplete(rhi::QueueType::Graphics, s.receipt.graphicsTimelineValue);
        const bool cmpDone =
            device_->isTimelineComplete(rhi::QueueType::AsyncCompute, s.receipt.computeTimelineValue);
        if (!gfxDone || !cmpDone) {
            ++count;
        }
    }
    return count;
}

i32 Renderer::latestCompletedReadbackSlot(ReadbackKind kind) const noexcept {
    if (device_ == nullptr) {
        return -1;
    }
    i32 best = -1;
    u64 bestSerial = 0ull;
    for (u32 i = 0u; i < kMaxFramesInFlight; ++i) {
        const FrameReadbackState& r = readbackState_[i];
        const bool has = (kind == ReadbackKind::Vsm)            ? r.vsm
                         : (kind == ReadbackKind::MipFeedback)  ? r.mipFeedback
                         : (kind == ReadbackKind::VisTelemetry) ? r.visTelemetry
                                                                : r.virtualTextureFeedback;
        if (!has || r.frameSerial <= bestSerial) {
            continue;
        }
        const bool gfxDone = r.graphicsTimeline == 0ull ||
                             device_->isTimelineComplete(rhi::QueueType::Graphics,
                                                         r.graphicsTimeline);
        const bool cmpDone = r.computeTimeline == 0ull ||
                             device_->isTimelineComplete(rhi::QueueType::AsyncCompute,
                                                         r.computeTimeline);
        if (gfxDone && cmpDone) {
            best = static_cast<i32>(i);
            bestSerial = r.frameSerial;
        }
    }
    return best;
}

VsmStats Renderer::readVsmStats() const {
    VsmStats stats{};
    const i32 slot = latestCompletedReadbackSlot(ReadbackKind::Vsm);
    if (slot < 0 || !vsmStatsReadbackBuf_[static_cast<u32>(slot)].valid()) {
        return stats;
    }
    u32 raw[4]{0u, 0u, 0u, 0u};
    if (device_->readBuffer(vsmStatsReadbackBuf_[static_cast<u32>(slot)], raw, sizeof(raw))
            .isOk()) {
        stats.requestedPages = raw[0];
        stats.allocatedPhysicalPages = raw[1];
        stats.emittedDraws = raw[2];
        stats.droppedDraws = raw[3];
    }
    return stats;
}

MassiveInstancingStats Renderer::readMassiveInstancingStats() const {
    const i32 slot = latestCompletedReadbackSlot(ReadbackKind::VisTelemetry);
    if (slot < 0) {
        return {};
    }
    return visPipeline_.readMassiveInstancingStats(static_cast<u32>(slot));
}

ClusterCullStats Renderer::readClusterCullStats() const {
    const i32 slot = latestCompletedReadbackSlot(ReadbackKind::VisTelemetry);
    return slot < 0 ? ClusterCullStats{} : visPipeline_.readClusterCullStats(static_cast<u32>(slot));
}

TwoPassCullStats Renderer::readTwoPassCullStats() const {
    const i32 slot = latestCompletedReadbackSlot(ReadbackKind::VisTelemetry);
    if (slot < 0) {
        return {};
    }
    return visPipeline_.readTwoPassCullStats(static_cast<u32>(slot));
}

Status Renderer::processTextureStreaming() {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.processTextureStreaming");
    if (textureManager_ == nullptr) {
        return Status::ok();
    }
    // Feed the latest COMPLETED frame's mip-feedback readback exactly once; frames without new
    // feedback still run the streaming update (empty span).
    std::span<const u32> feedback{};
    const i32 slot = latestCompletedReadbackSlot(ReadbackKind::MipFeedback);
    if (slot >= 0 && mipFeedbackReadbackBuf_[static_cast<u32>(slot)].valid() &&
        readbackState_[static_cast<u32>(slot)].frameSerial > lastConsumedMipFeedbackSerial_) {
        mipFeedbackScratch_.resize(mipFeedbackSlotCount(*device_));
        Status rd = device_->readBuffer(mipFeedbackReadbackBuf_[static_cast<u32>(slot)],
                                        mipFeedbackScratch_.data(),
                                        mipFeedbackScratch_.size() * sizeof(u32));
        if (rd.isOk()) {
            feedback = mipFeedbackScratch_;
            lastConsumedMipFeedbackSerial_ = readbackState_[static_cast<u32>(slot)].frameSerial;
        }
    }
    auto res = textureManager_->processMipFeedbackFrame(feedback, frameSerial_ + 1ull);
    if (!res) {
        return res.status();
    }
    return Status::ok();
}

std::vector<u32> Renderer::readVirtualTextureFeedback() const {
    std::vector<u32> out;
    const i32 slot = latestCompletedReadbackSlot(ReadbackKind::VirtualTextureFeedback);
    if (slot < 0 || !vtFeedbackReadbackBuf_[static_cast<u32>(slot)].valid()) {
        return out;
    }
    std::vector<u32> raw(1u + kVtFeedbackCapacity, 0u);
    if (!device_->readBuffer(vtFeedbackReadbackBuf_[static_cast<u32>(slot)], raw.data(),
                             kVtFeedbackReadbackBytes)
             .isOk()) {
        return out;
    }
    const u32 count = std::min(raw[0], kVtFeedbackCapacity);
    out.assign(raw.begin() + 1, raw.begin() + 1 + count);
    std::sort(out.begin(), out.end()); // the GPU appends in no fixed order
    return out;
}

std::vector<u32> Renderer::readTextureMipFeedback() const {
    std::vector<u32> out;
    const i32 slot = latestCompletedReadbackSlot(ReadbackKind::MipFeedback);
    if (slot < 0 || !mipFeedbackReadbackBuf_[static_cast<u32>(slot)].valid()) {
        return out;
    }
    out.resize(mipFeedbackSlotCount(*device_), 0xFFFFFFFFu);
    (void)device_->readBuffer(mipFeedbackReadbackBuf_[static_cast<u32>(slot)], out.data(),
                              out.size() * sizeof(u32));
    return out;
}

Status Renderer::captureLdrTexture(rhi::TextureHandle texture, Extent2D extent,
                                   rhi::TextureLayout currentLayout, std::vector<u8>& outRgba,
                                   rhi::TextureLayout restoreLayout) {
    if (device_ == nullptr || !texture.valid() || extent.width == 0u || extent.height == 0u) {
        return Status::error(StatusCode::InvalidArgument,
                             "Invalid texture or extent for LDR frame capture");
    }
    Status flushSt = flushInFlightFrames();
    if (!flushSt.isOk()) {
        return flushSt;
    }

    auto texInfoRes = device_->textureInfo(texture);
    if (!texInfoRes) {
        return texInfoRes.status();
    }
    const rhi::TextureInfo& info = texInfoRes.value();
    const bool isBgra =
        info.format == rhi::Format::BGRA8_UNORM || info.format == rhi::Format::BGRA8_SRGB;
    if (!isBgra && info.format != rhi::Format::RGBA8_UNORM &&
        info.format != rhi::Format::RGBA8_SRGB) {
        return Status::error(StatusCode::InvalidArgument,
                             "captureLdrTexture: the texture is neither RGBA8 nor BGRA8");
    }
    if (extent.width > info.extent.width || extent.height > info.extent.height) {
        return Status::error(StatusCode::InvalidArgument,
                             "captureLdrTexture: the extent is larger than the texture");
    }

    const u64 bytes = static_cast<u64>(extent.width) * extent.height * 4ull;
    rhi::BufferDesc rbDesc{};
    rbDesc.size = bytes;
    rbDesc.usage = rhi::BufferUsage::TransferDst;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.registerBindless = false;
    rbDesc.debugName = "Cyveyl.CaptureLdrReadback";
    auto rbRes = device_->createBuffer(rbDesc);
    if (!rbRes) {
        return rbRes.status();
    }
    const rhi::BufferHandle rb = rbRes.value();

    auto cmdRes = device_->beginCommandList(rhi::QueueType::Graphics);
    if (!cmdRes) {
        device_->destroyBuffer(rb);
        return cmdRes.status();
    }
    auto cmd = cmdRes.takeValue();

    if (currentLayout != rhi::TextureLayout::TransferSrc) {
        rhi::BarrierBatch b{};
        rhi::TextureBarrierDesc tb{};
        tb.texture = texture;
        tb.srcStage = rhi::PipelineStage::AllCommands;
        tb.srcAccess = rhi::AccessFlags::MemoryWrite | rhi::AccessFlags::MemoryRead;
        tb.dstStage = rhi::PipelineStage::Transfer;
        tb.dstAccess = rhi::AccessFlags::TransferRead;
        tb.oldLayout = currentLayout;
        tb.newLayout = rhi::TextureLayout::TransferSrc;
        b.textureBarriers.push_back(tb);
        cmd->pipelineBarrier(b);
    }

    rhi::BufferTextureCopyRegion reg{};
    reg.textureExtent = {extent.width, extent.height, 1u};
    cmd->copyTextureToBuffer(texture, rhi::TextureLayout::TransferSrc, rb, reg);

    const rhi::TextureLayout targetRestore =
        (restoreLayout == rhi::TextureLayout::Undefined) ? currentLayout : restoreLayout;
    if (targetRestore != rhi::TextureLayout::TransferSrc &&
        targetRestore != rhi::TextureLayout::Undefined) {
        rhi::BarrierBatch b{};
        rhi::TextureBarrierDesc tb{};
        tb.texture = texture;
        tb.srcStage = rhi::PipelineStage::Transfer;
        tb.srcAccess = rhi::AccessFlags::TransferRead;
        tb.dstStage = rhi::PipelineStage::AllCommands;
        tb.dstAccess = rhi::AccessFlags::MemoryRead | rhi::AccessFlags::MemoryWrite;
        tb.oldLayout = rhi::TextureLayout::TransferSrc;
        tb.newLayout = targetRestore;
        b.textureBarriers.push_back(tb);
        cmd->pipelineBarrier(b);
    }

    Status subSt = device_->submitAndWait(std::move(cmd));
    if (!subSt.isOk()) {
        device_->destroyBuffer(rb);
        return subSt;
    }

    outRgba.resize(static_cast<usize>(bytes));
    Status readSt = device_->readBuffer(rb, outRgba.data(), bytes);
    device_->destroyBuffer(rb);
    if (!readSt.isOk()) {
        return readSt;
    }
    if (isBgra) {
        for (usize i = 0u; i + 3u < outRgba.size(); i += 4u) {
            std::swap(outRgba[i], outRgba[i + 2u]);
        }
    }
    return Status::ok();
}

Status Renderer::captureLdrTextureToFile(rhi::TextureHandle texture, Extent2D extent,
                                         rhi::TextureLayout currentLayout,
                                         const std::filesystem::path& outputPath,
                                         rhi::TextureLayout restoreLayout) {
    std::vector<u8> pixels;
    const Status captured = captureLdrTexture(texture, extent, currentLayout, pixels, restoreLayout);
    if (!captured.isOk()) {
        return captured;
    }
    const bool isBgra = false; // captureLdrTexture gives RGBA

    if (outputPath.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(outputPath.parent_path(), ec);
    }
    std::ofstream ofs(outputPath, std::ios::binary);
    if (!ofs) {
        return Status::error(StatusCode::IoError,
                             "Failed to open output capture file: " + pathToUtf8(outputPath));
    }

    std::string ext = pathToUtf8(outputPath.extension());
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (ext == ".ppm") {
        const std::string header =
            "P6\n" + std::to_string(extent.width) + " " + std::to_string(extent.height) + "\n255\n";
        ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
        std::vector<u8> row(static_cast<usize>(extent.width) * 3u);
        for (u32 y = 0u; y < extent.height; ++y) {
            for (u32 x = 0u; x < extent.width; ++x) {
                const usize s = (static_cast<usize>(y) * extent.width + x) * 4u;
                row[x * 3u + 0u] = isBgra ? pixels[s + 2u] : pixels[s + 0u];
                row[x * 3u + 1u] = pixels[s + 1u];
                row[x * 3u + 2u] = isBgra ? pixels[s + 0u] : pixels[s + 2u];
            }
            ofs.write(reinterpret_cast<const char*>(row.data()),
                      static_cast<std::streamsize>(row.size()));
        }
    } else {
        // Default: uncompressed 24-bit BMP (universally viewable on Windows/Linux/macOS)
        const u32 rowBytes = ((extent.width * 3u + 3u) / 4u) * 4u;
        const u32 pixelBytes = rowBytes * extent.height;
        const u32 fileBytes = 54u + pixelBytes;
        u8 hdr[54]{};
        hdr[0] = 'B';
        hdr[1] = 'M';
        std::memcpy(&hdr[2], &fileBytes, 4u);
        const u32 dataOff = 54u;
        std::memcpy(&hdr[10], &dataOff, 4u);
        const u32 dibSize = 40u;
        std::memcpy(&hdr[14], &dibSize, 4u);
        const i32 bmpW = static_cast<i32>(extent.width);
        const i32 bmpH = static_cast<i32>(extent.height);
        std::memcpy(&hdr[18], &bmpW, 4u);
        std::memcpy(&hdr[22], &bmpH, 4u);
        const u16 planes = 1u;
        const u16 bpp = 24u;
        std::memcpy(&hdr[26], &planes, 2u);
        std::memcpy(&hdr[28], &bpp, 2u);
        std::memcpy(&hdr[34], &pixelBytes, 4u);
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));

        std::vector<u8> row(rowBytes, 0u);
        for (u32 y = 0u; y < extent.height; ++y) {
            const u32 srcY = extent.height - 1u - y; // Bottom-up BMP scanline order
            for (u32 x = 0u; x < extent.width; ++x) {
                const usize s = (static_cast<usize>(srcY) * extent.width + x) * 4u;
                const u8 r = isBgra ? pixels[s + 2u] : pixels[s + 0u];
                const u8 g = pixels[s + 1u];
                const u8 b = isBgra ? pixels[s + 0u] : pixels[s + 2u];
                row[x * 3u + 0u] = b;
                row[x * 3u + 1u] = g;
                row[x * 3u + 2u] = r;
            }
            ofs.write(reinterpret_cast<const char*>(row.data()),
                      static_cast<std::streamsize>(row.size()));
        }
    }

    return ofs.good()
               ? Status::ok()
               : Status::error(StatusCode::IoError, "Write failed for " + pathToUtf8(outputPath));
}

Status Renderer::capturePathTraceHdrToFile(const std::filesystem::path& outputPath) {
    if (device_ == nullptr || !ptAccumTex_.valid() || ptAccumSampleCount_ == 0u ||
        ptAccumExtent_.width == 0u || ptAccumExtent_.height == 0u) {
        return Status::error(StatusCode::InvalidArgument,
                             "No PathTraceOffline HDR accumulation available to capture");
    }
    Status flushSt = flushInFlightFrames();
    if (!flushSt.isOk()) {
        return flushSt;
    }

    const u32 w = ptAccumExtent_.width;
    const u32 h = ptAccumExtent_.height;
    const u64 bytes = static_cast<u64>(w) * h * 4ull * sizeof(f32);
    rhi::BufferDesc rbDesc{};
    rbDesc.size = bytes;
    rbDesc.usage = rhi::BufferUsage::TransferDst;
    rbDesc.memory = rhi::MemoryUsage::GpuToCpu;
    rbDesc.registerBindless = false;
    rbDesc.debugName = "Cyveyl.CaptureHdrReadback";
    auto rbRes = device_->createBuffer(rbDesc);
    if (!rbRes) {
        return rbRes.status();
    }
    const rhi::BufferHandle rb = rbRes.value();

    auto cmdRes = device_->beginCommandList(rhi::QueueType::Graphics);
    if (!cmdRes) {
        device_->destroyBuffer(rb);
        return cmdRes.status();
    }
    auto cmd = cmdRes.takeValue();

    rhi::BarrierBatch toSrc{};
    rhi::TextureBarrierDesc tb0{};
    tb0.texture = ptAccumTex_;
    tb0.srcStage = rhi::PipelineStage::AllCommands;
    tb0.srcAccess = rhi::AccessFlags::ShaderWrite;
    tb0.dstStage = rhi::PipelineStage::Transfer;
    tb0.dstAccess = rhi::AccessFlags::TransferRead;
    tb0.oldLayout = rhi::TextureLayout::General;
    tb0.newLayout = rhi::TextureLayout::TransferSrc;
    toSrc.textureBarriers.push_back(tb0);
    cmd->pipelineBarrier(toSrc);

    rhi::BufferTextureCopyRegion reg{};
    reg.textureExtent = {w, h, 1u};
    cmd->copyTextureToBuffer(ptAccumTex_, rhi::TextureLayout::TransferSrc, rb, reg);

    rhi::BarrierBatch toGen{};
    rhi::TextureBarrierDesc tb1{};
    tb1.texture = ptAccumTex_;
    tb1.srcStage = rhi::PipelineStage::Transfer;
    tb1.srcAccess = rhi::AccessFlags::TransferRead;
    tb1.dstStage = rhi::PipelineStage::AllCommands;
    tb1.dstAccess = rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite;
    tb1.oldLayout = rhi::TextureLayout::TransferSrc;
    tb1.newLayout = rhi::TextureLayout::General;
    toGen.textureBarriers.push_back(tb1);
    cmd->pipelineBarrier(toGen);

    Status subSt = device_->submitAndWait(std::move(cmd));
    if (!subSt.isOk()) {
        device_->destroyBuffer(rb);
        return subSt;
    }

    scene::HdrImageData img{};
    img.width = w;
    img.height = h;
    img.rgba32f.resize(static_cast<usize>(w) * h * 4u);
    Status readSt = device_->readBuffer(rb, img.rgba32f.data(), bytes);
    device_->destroyBuffer(rb);
    if (!readSt.isOk()) {
        return readSt;
    }

    // `ptAccumTex_` already stores running average radiance in rgb; sanitize non-finite values
    for (f32& v : img.rgba32f) {
        if (!std::isfinite(v) || v < 0.0f) {
            v = 0.0f;
        }
    }

    auto hdrBytes = scene::TextureManager::writeRadianceHdrToMemory(img);
    if (!hdrBytes) {
        return hdrBytes.status();
    }
    if (outputPath.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(outputPath.parent_path(), ec);
    }
    std::ofstream ofs(outputPath, std::ios::binary);
    if (!ofs) {
        return Status::error(StatusCode::IoError,
                             "Failed to open HDR capture file: " + pathToUtf8(outputPath));
    }
    ofs.write(reinterpret_cast<const char*>(hdrBytes.value().data()),
              static_cast<std::streamsize>(hdrBytes.value().size()));
    return ofs.good()
               ? Status::ok()
               : Status::error(StatusCode::IoError, "Write failed for " + pathToUtf8(outputPath));
}

Result<IblEnvironmentSet> Renderer::buildAndBindIblEnvironment(scene::GpuScene& scene,
                                                               u32 envSampledIndex,
                                                               u32 samplerIndex, f32 intensity,
                                                               f32 rotationRad) {
    if (device_ == nullptr || !iblIrradiancePipeline_.valid() || !iblSpecularPipeline_.valid()) {
        return Result<IblEnvironmentSet>::error(StatusCode::InvalidArgument,
                                                "Renderer not initialized for IBL prefiltering");
    }
    if (envSampledIndex == kInvalidBindlessIndex || samplerIndex == kInvalidBindlessIndex) {
        return Result<IblEnvironmentSet>::error(StatusCode::InvalidArgument,
                                                "Invalid environment texture or sampler index");
    }

    constexpr u32 kIrrW = 128u;
    constexpr u32 kIrrH = 64u;
    constexpr u32 kSpecW = 256u;
    constexpr u32 kSpecH = 128u;
    constexpr u32 kSpecMips = 5u;

    rhi::TextureDesc irrDesc{};
    irrDesc.extent = {kIrrW, kIrrH, 1u};
    irrDesc.mipLevels = 1u;
    irrDesc.format = rhi::Format::RGBA16_FLOAT;
    // TransferSrc: lets tools and tests read the prefiltered maps back
    irrDesc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage |
                    rhi::TextureUsage::TransferSrc;
    irrDesc.debugName = "Cyveyl.IblIrradiance";
    auto irrRes = device_->createTexture(irrDesc);
    if (!irrRes) {
        return irrRes.status();
    }

    rhi::TextureDesc specDesc{};
    specDesc.extent = {kSpecW, kSpecH, 1u};
    specDesc.mipLevels = kSpecMips;
    specDesc.format = rhi::Format::RGBA16_FLOAT;
    specDesc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage |
                     rhi::TextureUsage::TransferSrc;
    specDesc.debugName = "Cyveyl.IblSpecularPrefiltered";
    auto specRes = device_->createTexture(specDesc);
    if (!specRes) {
        device_->destroyTexture(irrRes.value());
        return specRes.status();
    }

    const auto irrInfo = device_->textureInfo(irrRes.value()).value();
    const auto specInfo = device_->textureInfo(specRes.value()).value();

    auto cmdRes = device_->beginCommandList(rhi::QueueType::Graphics);
    if (!cmdRes) {
        device_->destroyTexture(irrRes.value());
        device_->destroyTexture(specRes.value());
        return cmdRes.status();
    }
    auto cmd = cmdRes.takeValue();

    // Transition Undefined -> General
    {
        rhi::BarrierBatch b{};
        rhi::TextureBarrierDesc tbIrr{};
        tbIrr.texture = irrRes.value();
        tbIrr.srcStage = rhi::PipelineStage::TopOfPipe;
        tbIrr.dstStage = rhi::PipelineStage::ComputeShader;
        tbIrr.dstAccess = rhi::AccessFlags::ShaderWrite;
        tbIrr.oldLayout = rhi::TextureLayout::Undefined;
        tbIrr.newLayout = rhi::TextureLayout::General;
        tbIrr.mipLevelCount = 1u;
        b.textureBarriers.push_back(tbIrr);

        rhi::TextureBarrierDesc tbSpec = tbIrr;
        tbSpec.texture = specRes.value();
        tbSpec.mipLevelCount = kSpecMips;
        b.textureBarriers.push_back(tbSpec);
        cmd->pipelineBarrier(b);
    }

    // 1. Diffuse Irradiance convolution
    {
        IblPrefilterPushGpu p{};
        p.srcEnvSampledIndex = envSampledIndex;
        p.samplerIndex = samplerIndex;
        p.dstStorageIndex = irrInfo.bindlessStorageIndex;
        p.dstWidth = kIrrW;
        p.dstHeight = kIrrH;
        p.roughness = 1.0f;
        p.sampleCount = 0u; // unused: the irradiance is a quadrature over a coarse mip
        cmd->bindComputePipeline(iblIrradiancePipeline_);
        cmd->pushConstants(p);
        cmd->dispatch((kIrrW + 7u) / 8u, (kIrrH + 7u) / 8u, 1u);
    }

    // 2. Specular GGX Prefiltered Mip Chain (roughness 0.0 -> 1.0)
    cmd->bindComputePipeline(iblSpecularPipeline_);
    for (u32 mip = 0u; mip < kSpecMips; ++mip) {
        const u32 mw = std::max(1u, kSpecW >> mip);
        const u32 mh = std::max(1u, kSpecH >> mip);
        IblPrefilterPushGpu p{};
        p.srcEnvSampledIndex = envSampledIndex;
        p.samplerIndex = samplerIndex;
        p.dstStorageIndex = specInfo.bindlessMipStorageIndices[mip];
        p.dstWidth = mw;
        p.dstHeight = mh;
        p.roughness = static_cast<f32>(mip) / static_cast<f32>(kSpecMips - 1u);
        // Narrow lobes only (roughness < 0.5; mip 0 is a plain copy and the wide lobes are a
        // quadrature). Each sample reads the mip matching its solid angle: the more samples,
        // the less a bright sun is smeared around. One-off cost.
        p.sampleCount = 512u;
        cmd->pushConstants(p);
        cmd->dispatch((mw + 7u) / 8u, (mh + 7u) / 8u, 1u);
    }

    // Transition General -> ShaderReadOnly
    {
        rhi::BarrierBatch b{};
        rhi::TextureBarrierDesc tbIrr{};
        tbIrr.texture = irrRes.value();
        tbIrr.srcStage = rhi::PipelineStage::ComputeShader;
        tbIrr.srcAccess = rhi::AccessFlags::ShaderWrite;
        tbIrr.dstStage = rhi::PipelineStage::AllCommands;
        tbIrr.dstAccess = rhi::AccessFlags::ShaderRead;
        tbIrr.oldLayout = rhi::TextureLayout::General;
        tbIrr.newLayout = rhi::TextureLayout::ShaderReadOnly;
        tbIrr.mipLevelCount = 1u;
        b.textureBarriers.push_back(tbIrr);

        rhi::TextureBarrierDesc tbSpec = tbIrr;
        tbSpec.texture = specRes.value();
        tbSpec.mipLevelCount = kSpecMips;
        b.textureBarriers.push_back(tbSpec);
        cmd->pipelineBarrier(b);
    }

    Status subSt = device_->submitAndWait(std::move(cmd));
    if (!subSt.isOk()) {
        device_->destroyTexture(irrRes.value());
        device_->destroyTexture(specRes.value());
        return subSt;
    }

    IblEnvironmentSet out{};
    out.irradianceTex = irrRes.value();
    out.specularTex = specRes.value();
    out.envSampledIndex = envSampledIndex;
    out.irradianceSampledIndex = irrInfo.bindlessSampledIndex;
    out.specularSampledIndex = specInfo.bindlessSampledIndex;
    out.samplerIndex = samplerIndex;
    out.specularMipCount = kSpecMips;
    out.intensity = intensity;

    scene.setIblEnvironment(envSampledIndex, out.irradianceSampledIndex, out.specularSampledIndex,
                            samplerIndex, intensity, static_cast<f32>(kSpecMips - 1u), rotationRad);
    return out;
}

void Renderer::destroyIblEnvironment(IblEnvironmentSet& ibl) {
    if (device_ == nullptr) {
        return;
    }
    (void)flushInFlightFrames();
    device_->destroyTexture(ibl.irradianceTex);
    device_->destroyTexture(ibl.specularTex);
    ibl = {};
}

void Renderer::shutdown() {
    if (device_ == nullptr) {
        return;
    }
    (void)flushInFlightFrames();
    {
        // Extensions stay registered (re-registered by the next initialize()); their GPU objects
        // belong to this device and must be released now.
        std::lock_guard<std::recursive_mutex> lock(extensionsMutex_);
        (void)applyPendingExtensionOps();
        // onUnregister() may itself (un)register extensions and so reallocate or reorder
        // extensions_: no reference is kept across the callback and the search restarts.
        for (;;) {
            const auto it = std::find_if(extensions_.begin(), extensions_.end(),
                                         [](const RegisteredExtension& e) {
                                             return e.registeredWithContext &&
                                                    e.extension != nullptr;
                                         });
            if (it == extensions_.end()) {
                break;
            }
            IRenderExtension* const ext = it->extension;
            it->registeredWithContext = false; // before the callback: never notified twice
            ext->onUnregister();
        }
        for (auto& entry : extensions_) {
            entry.recordedThisFrame = false;
        }
        deferredExtensionError_ = Status::ok();
        frameInProgress_ = false;
    }
    visPipeline_.shutdown();
    if (rtScene_) {
        rtScene_->clear();
        rtScene_.reset();
        lightHistory_->destroy(*device_);
        lightHistory_.reset();
    }
    for (rhi::PipelineHandle* p :
         {&shadowPipeline_, &shadowTestedPipeline_, &shadowCullPipeline_, &massiveShadowPipeline_,
          &clusterLodPipeline_,
          &gtaoPipeline_,
          &resolvePipeline_, &ssRefractionPipeline_, &wboitAccumPipeline_,
          &wboitCompositePipeline_, &hizSsrPipeline_, &mipFeedbackPipeline_,
          &vtFeedbackPipeline_,
          &stereoMultiviewPipeline_, &stereoToneMapPipeline_, &autoExposureHistPipeline_,
          &autoExposureReducePipeline_, &lightShaftsPipeline_, &fxaaLensPipeline_,
          &volumetricInjectPipeline_, &volumetricAccumPipeline_, &volumetricCompositePipeline_,
          &iblIrradiancePipeline_, &iblSpecularPipeline_, &clusterLightCullPipeline_, &dofPipeline_,
          &motionBlurPipeline_, &hybridPipeline_, &offlinePtPipeline_, &hwRtPathTracePipeline_,
          &vsmMarkPipeline_, &vsmAllocPipeline_, &vsmBuildDrawsPipeline_, &vsmShadowGfxPipeline_,
          &ddgiTracePipeline_, &ddgiIrrPipeline_, &ddgiVisPipeline_, &wfPrimaryPipeline_,
          &wfBucketPrefixPipeline_, &wfBucketScatterPipeline_, &restirDiInitialPipeline_,
          &restirSelectNeighboursPipeline_, &restirDiReusePipeline_, &wfTracePipeline_, &restirGiReusePipeline_,
          &restirGiDuplicationPipeline_, &restirPtInitialPipeline_, &restirPtShiftPipeline_,
          &restirPtResamplePipeline_, &svgfTemporalPipeline_, &svgfAtrousPipeline_,
          &taaPipeline_, &frameGuidesPipeline_, &copyTexturePipeline_, &skyMotionPipeline_,
          &autoExposurePipeline_,
          &bloomPipeline_, &toneMapPipeline_, &forwardSortPipeline_, &forwardBinsPipeline_,
          &forwardTilesPipeline_, &visMotionPipeline_, &forwardOpaquePipelines_[0],
          &forwardOpaquePipelines_[1], &forwardOpaquePipelines_[2], &forwardOpaquePipelines_[3],
          &forwardSkyPipelines_[0], &forwardSkyPipelines_[1], &forwardSkyPipelines_[2],
          &forwardSkyPipelines_[3], &forwardStereoTilesPipeline_,
          &forwardStereoOpaquePipelines_[0], &forwardStereoOpaquePipelines_[1],
          &forwardStereoOpaquePipelines_[2], &forwardStereoOpaquePipelines_[3],
          &forwardStereoSkyPipelines_[0], &forwardStereoSkyPipelines_[1],
          &forwardStereoSkyPipelines_[2], &forwardStereoSkyPipelines_[3]}) {
        device_->destroyPipeline(*p);
        *p = {};
    }
    hwRtPipelineUsesSer_ = false;
    techniquesTried_ = 0u;
    device_->destroySampler(linearSampler_);
    linearSampler_ = {};

    for (SlotBuffers* ring :
         {&resolveParamsBuf_, &ssRefractionParamsBuf_, &wboitParamsBuf_, &ssrParamsBuf_,
          &mipFeedbackParamsBuf_, &stereoParamsBuf_, &stereoCamerasBuf_, &volumetricFogParamsBuf_,
          &clusterLightParamsBuf_, &forwardParamsBuf_, &dofParamsBuf_, &hybridParamsBuf_, &ptParamsBuf_,
          &wfPrimaryParamsBuf_, &wfSortParamsBuf_, &restirDiParamsBuf_, &wfTraceParamsBuf_,
          &restirGiParamsBuf_, &restirPtParamsBuf_, &vsmParamsBuf_,
          &shadowParamsBuf_, &ddgiParamsBuf_,
          &clusterLightGridBuf_,
          &clusterLightIndicesBuf_, &mipFeedbackReadbackBuf_, &vsmStatsReadbackBuf_,
          &vtFeedbackParamsBuf_, &vtFeedbackReadbackBuf_}) {
        for (auto& b : *ring) {
            device_->destroyBuffer(b);
            b = {};
        }
    }
    for (rhi::BufferHandle* b :
         {&mipFeedbackOutBuf_, &vtFeedbackOutBuf_, &vsmStatsBuf_, &autoExposureHistBuf_, &vsmPageRequestsBuf_,
          &vsmPageTableBuf_, &vsmActivePagesBuf_, &vsmDrawItemsBuf_, &vsmDrawArgsBuf_,
          &vsmDrawCountBuf_, &ddgiRayBuf_, &exposureBuf_, &taskDrawArgsBuf_, &ptPairingBuf_}) {
        device_->destroyBuffer(*b);
        *b = {};
    }
    taskDrawArgsCapacity_ = 0u;
    ptPairingSize_ = {};
    ptPairingBase_ = {};
    for (rhi::TextureHandle* t :
         {&vsmPhysicalPoolTex_, &ddgiIrradianceTex_, &ddgiVisibilityTex_, &taaHistoryTex_,
          &ptAccumTex_, &finalNoUiTex_[0], &finalNoUiTex_[1]}) {
        device_->destroyTexture(*t);
        *t = {};
    }
    finalNoUiExtent_ = {0u, 0u};
    finalNoUiFormat_ = rhi::Format::Undefined;
    finalNoUiCur_ = 0u;
    finalNoUiPrevValid_ = false;
    releaseRealtimePtResources(true);
    for (auto& r : readbackState_) {
        r = {};
    }
    frameSerial_ = 0ull;
    lastConsumedMipFeedbackSerial_ = 0ull;
    vtFeedbackUnavailable_ = false;
    lastSubmittedGraphicsTimeline_ = 0ull;
    lastSubmittedComputeTimeline_ = 0ull;
    crossFrameWaits_.clear();

    ddgiHistoryValid_ = false;
    taaHistoryExtent_ = {0u, 0u};
    taaHistoryValid_ = false;
    upscalerHistoryValid_ = false;
    upscalerHistoryHook_ = nullptr;
    denoiserHistoryHook_ = nullptr;
    tlasSyncedLastFrame_ = false;
    reconHistoryValid_ = false;
    reconHistoryHook_ = nullptr;
    ptAccumExtent_ = {0u, 0u};
    ptAccumSampleCount_ = 0u;
    ptAccumKey_ = {};
    transientPool_.reset(); // all frames drained above: every pooled transient is idle
    shaderSys_ = nullptr;
    device_ = nullptr;
}

void Renderer::releaseRealtimePtResources(bool immediate) noexcept {
    if (device_ == nullptr) {
        return;
    }
    // GPU-safe deferred destruction: frames in flight may still use the previous allocation
    for (rhi::BufferHandle* b :
         {&wfSurfacesBuf_, &wfRayQueueBuf_, &wfSortedRayQueueBuf_, &wfQueueCounterBuf_,
          &wfBucketCountsBuf_, &wfBucketOffsetsBuf_, &restirDiCurBuf_, &restirDiHistoryBuf_[0],
          &restirDiHistoryBuf_[1], &restirGiCurBuf_, &restirGiHistoryBuf_[0],
          &restirGiHistoryBuf_[1], &restirGiSampleHashBuf_, &restirGiDuplicationBuf_,
          &restirSpatialNeighboursBuf_, &ptVertexBuf_[0], &ptVertexBuf_[1], &ptTemporalBuf_,
          &ptHistoryBuf_, &ptShiftBuf_}) {
        if (b->valid()) {
            if (immediate) {
                device_->destroyBuffer(*b);
            } else {
                device_->retireBuffer(*b);
            }
        }
        *b = {};
    }
    for (rhi::TextureHandle* t :
         {&svgfColorHistory_[0], &svgfColorHistory_[1], &svgfMomentsHistory_[0],
          &svgfMomentsHistory_[1], &svgfNormalDepthHistory_[0], &svgfNormalDepthHistory_[1]}) {
        if (t->valid()) {
            if (immediate) {
                device_->destroyTexture(*t);
            } else {
                device_->retireTexture(*t);
            }
        }
        *t = {};
    }
    rtPtExtent_ = {0u, 0u};
    rtPtHistoryValid_ = false;
    svgfHistoryValid_ = false;
    rtPtPingPong_ = 0u;
}

Status Renderer::ensureRealtimePtResources(Extent2D viewport, bool restirPt) {
    if (wfSurfacesBuf_.valid() && svgfColorHistory_[0].valid() && rtPtExtent_ == viewport &&
        rtPtUsesRestirPt_ == restirPt) {
        return Status::ok();
    }
    // Resize (e.g. renderScale change) or technique change: retire (no waitIdle / no frame
    // drain) and reallocate; the temporal history restarts.
    releaseRealtimePtResources(false);

    rtPtExtent_ = viewport;
    rtPtUsesRestirPt_ = restirPt;
    rtPtHistoryValid_ = false;
    svgfHistoryValid_ = false;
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

    Status st = Status::ok();
    auto chain = [&](u64 bytes, const char* name, rhi::BufferHandle& dst) {
        if (st.isOk()) {
            st = makeGpuBuf(bytes, name, dst);
        }
    };
    chain(pixelCount * 64ull, "Cyveyl.WfSurfaces", wfSurfacesBuf_);
    if (!restirPt) {
        chain(pixelCount * 64ull, "Cyveyl.WfRayQueue", wfRayQueueBuf_);
        chain(pixelCount * 64ull, "Cyveyl.WfSortedRayQueue", wfSortedRayQueueBuf_);
        chain(64ull, "Cyveyl.WfQueueCounter", wfQueueCounterBuf_);
        chain(32ull * sizeof(u32), "Cyveyl.WfBucketCounts", wfBucketCountsBuf_);
        chain(32ull * sizeof(u32), "Cyveyl.WfBucketOffsets", wfBucketOffsetsBuf_);
        chain(pixelCount * 32ull, "Cyveyl.RestirDiCur", restirDiCurBuf_);
        chain(pixelCount * 32ull, "Cyveyl.RestirDiHist0", restirDiHistoryBuf_[0]);
        chain(pixelCount * 32ull, "Cyveyl.RestirDiHist1", restirDiHistoryBuf_[1]);
        chain(pixelCount * 48ull, "Cyveyl.RestirGiCur", restirGiCurBuf_);
        chain(pixelCount * 48ull, "Cyveyl.RestirGiHist0", restirGiHistoryBuf_[0]);
        chain(pixelCount * 48ull, "Cyveyl.RestirGiHist1", restirGiHistoryBuf_[1]);
        chain(pixelCount * 16ull, "Cyveyl.RestirSpatialNeighbours", restirSpatialNeighboursBuf_);
    } else {
        // 48 B primary vertex x 2, 64 B reservoirs x 2, 3 x 16 B shifted contributions
        chain(pixelCount * 48ull, "Cyveyl.RestirPtVertices0", ptVertexBuf_[0]);
        chain(pixelCount * 48ull, "Cyveyl.RestirPtVertices1", ptVertexBuf_[1]);
        chain(pixelCount * 64ull, "Cyveyl.RestirPtTemporal", ptTemporalBuf_);
        chain(pixelCount * 64ull, "Cyveyl.RestirPtHistory", ptHistoryBuf_);
        chain(pixelCount * 48ull, "Cyveyl.RestirPtShifted", ptShiftBuf_);
    }
    // Sample identities + duplication map: ReSTIR GI paths or ReSTIR PT paths
    chain(pixelCount * 4ull, "Cyveyl.RestirGiSampleHash", restirGiSampleHashBuf_);
    chain(pixelCount * 4ull, "Cyveyl.RestirGiDuplication", restirGiDuplicationBuf_);

    auto makeHistTex = [&](rhi::Format fmt, const char* name, rhi::TextureHandle& dst) {
        if (!st.isOk()) {
            return;
        }
        rhi::TextureDesc td{};
        td.extent = {viewport.width, viewport.height, 1u};
        td.format = fmt;
        td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
        td.debugName = name;
        auto res = device_->createTexture(td);
        if (!res) {
            st = res.status();
            return;
        }
        dst = res.value();
    };
    for (int i = 0; i < 2; ++i) {
        makeHistTex(rhi::Format::RGBA16_FLOAT,
                    i == 0 ? "Cyveyl.SvgfColorHist0" : "Cyveyl.SvgfColorHist1",
                    svgfColorHistory_[i]);
        makeHistTex(rhi::Format::RGBA32_FLOAT,
                    i == 0 ? "Cyveyl.SvgfMomentsHist0" : "Cyveyl.SvgfMomentsHist1",
                    svgfMomentsHistory_[i]);
        makeHistTex(rhi::Format::RGBA32_FLOAT,
                    i == 0 ? "Cyveyl.SvgfNormDepthHist0" : "Cyveyl.SvgfNormDepthHist1",
                    svgfNormalDepthHistory_[i]);
    }
    if (!st.isOk()) {
        releaseRealtimePtResources(false);
    }
    return st;
}

Status Renderer::ensureTaaHistory(Extent2D viewport) {
    if (taaHistoryTex_.valid() && taaHistoryExtent_ == viewport) {
        return Status::ok();
    }
    if (taaHistoryTex_.valid()) {
        device_->retireTexture(taaHistoryTex_); // GPU-safe, no waitIdle / frame drain
        taaHistoryTex_ = {};
    }
    taaHistoryExtent_ = viewport;
    taaHistoryValid_ = false;

    rhi::TextureDesc td{};
    td.extent = {viewport.width, viewport.height, 1u};
    td.format = rhi::Format::RGBA16_FLOAT;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    td.debugName = "Cyveyl.TaaHistory";
    auto res = device_->createTexture(td);
    if (!res) {
        taaHistoryExtent_ = {0u, 0u};
        return res.status();
    }
    taaHistoryTex_ = res.value();
    return Status::ok();
}

Status Renderer::ensureFinalNoUi(Extent2D extent, rhi::Format format) {
    if (finalNoUiTex_[0].valid() && finalNoUiExtent_ == extent && finalNoUiFormat_ == format) {
        return Status::ok();
    }
    releaseFinalNoUi();
    rhi::TextureDesc td{};
    td.extent = {extent.width, extent.height, 1u};
    td.format = format;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage |
               rhi::TextureUsage::TransferSrc;
    for (u32 i = 0u; i < 2u; ++i) {
        td.debugName = i == 0u ? "Cyveyl.FinalWithoutUi0" : "Cyveyl.FinalWithoutUi1";
        auto res = device_->createTexture(td);
        if (!res) {
            releaseFinalNoUi();
            return res.status();
        }
        finalNoUiTex_[i] = res.value();
    }
    finalNoUiExtent_ = extent;
    finalNoUiFormat_ = format;
    return Status::ok();
}

void Renderer::releaseFinalNoUi() noexcept {
    for (rhi::TextureHandle& t : finalNoUiTex_) {
        if (t.valid()) {
            device_->retireTexture(t); // GPU-safe, no frame drain
            t = {};
        }
    }
    finalNoUiExtent_ = {0u, 0u};
    finalNoUiFormat_ = rhi::Format::Undefined;
    finalNoUiCur_ = 0u;
    finalNoUiPrevValid_ = false;
}

Status Renderer::ensurePtAccumResources(Extent2D viewport) {
    // Lazily allocated: the RGBA32F accumulation (~133 MB at 4K) only exists in PathTraceOffline
    if (ptAccumTex_.valid() && ptAccumExtent_ == viewport) {
        return Status::ok();
    }
    if (ptAccumTex_.valid()) {
        device_->retireTexture(ptAccumTex_);
        ptAccumTex_ = {};
    }
    ptAccumExtent_ = viewport;
    ptAccumSampleCount_ = 0u;

    rhi::TextureDesc accDesc{};
    accDesc.extent = {viewport.width, viewport.height, 1u};
    accDesc.format = rhi::Format::RGBA32_FLOAT;
    accDesc.usage =
        rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    accDesc.debugName = "Cyveyl.PathTraceAccum";
    auto accRes = device_->createTexture(accDesc);
    if (!accRes) {
        ptAccumExtent_ = {0u, 0u};
        return accRes.status();
    }
    ptAccumTex_ = accRes.value();
    return Status::ok();
}

namespace {

// Pairing texture of the paired spatial reuse (ReSTIR PT Enhanced, Section 3.1). Every texel of a
// size x size (even) tileable texture is linked to exactly one other texel, and the link is
// symmetric. Start: horizontally adjacent texels share a link index. Repeated 2 x 2 block shuffles
// (every other one offset diagonally by one, wrapping at the edges) random-walk both members of
// each link, so the coordinate delta becomes normally distributed; the shuffles stop once its
// per-axis standard deviation reaches `sigma`. Deltas longer than half the size wrap (tiling).
// Texel = int8 dx | int8 dy << 8.
std::vector<u32> buildRestirPtPairingTexture(u32 size, f32 sigma, u64 seed) {
    const u32 n = size;
    const u32 count = n * n;
    std::vector<u32> link(count);
    for (u32 i = 0u; i < count; ++i) {
        link[i] = i / 2u;
    }
    u64 state = seed | 1ull;
    auto nextRandom = [&state]() {
        state ^= state >> 12u;
        state ^= state << 25u;
        state ^= state >> 27u;
        return static_cast<u32>((state * 0x2545F4914F6CDD1Dull) >> 32u);
    };
    std::vector<i32> first(count / 2u);
    auto wrapDelta = [n](i32 d) {
        const i32 half = static_cast<i32>(n / 2u);
        if (d > half) {
            d -= static_cast<i32>(n);
        } else if (d < -half) {
            d += static_cast<i32>(n);
        }
        return d;
    };
    // Pairs every texel with the other texel of its link; returns the per-axis delta deviation.
    auto measure = [&](std::vector<u32>* texels) {
        std::fill(first.begin(), first.end(), -1);
        f64 sum2 = 0.0;
        for (u32 i = 0u; i < count; ++i) {
            const u32 l = link[i];
            if (first[l] < 0) {
                first[l] = static_cast<i32>(i);
                continue;
            }
            const u32 a = static_cast<u32>(first[l]);
            const i32 dx = wrapDelta(static_cast<i32>(i % n) - static_cast<i32>(a % n));
            const i32 dy = wrapDelta(static_cast<i32>(i / n) - static_cast<i32>(a / n));
            sum2 += static_cast<f64>(dx * dx + dy * dy);
            if (texels != nullptr) {
                (*texels)[a] = (static_cast<u32>(dx) & 0xFFu) | ((static_cast<u32>(dy) & 0xFFu) << 8u);
                (*texels)[i] = (static_cast<u32>(-dx) & 0xFFu) | ((static_cast<u32>(-dy) & 0xFFu) << 8u);
            }
        }
        return std::sqrt(sum2 / static_cast<f64>(count)); // count/2 pairs x 2 axes
    };
    const f64 target = static_cast<f64>(sigma);
    for (u32 iter = 0u; iter < 1000000u; ++iter) {
        const u32 off = iter & 1u;
        for (u32 by = 0u; by < n / 2u; ++by) {
            const u32 y0 = (2u * by + off) % n;
            const u32 y1 = (y0 + 1u) % n;
            for (u32 bx = 0u; bx < n / 2u; ++bx) {
                const u32 x0 = (2u * bx + off) % n;
                const u32 x1 = (x0 + 1u) % n;
                const u32 cells[4] = {y0 * n + x0, y0 * n + x1, y1 * n + x0, y1 * n + x1};
                for (u32 k = 3u; k > 0u; --k) { // Fisher-Yates
                    const u32 j = nextRandom() % (k + 1u);
                    std::swap(link[cells[k]], link[cells[j]]);
                }
            }
        }
        if (((iter + 1u) % 8u == 0u || iter == 0u) && measure(nullptr) >= target) {
            break;
        }
    }
    std::vector<u32> texels(count, 0u);
    (void)measure(&texels);
    return texels;
}

} // namespace

Status Renderer::ensureRestirPtPairing() {
    if (ptPairingBuf_.valid()) {
        return Status::ok();
    }
    // Three textures of different sizes (no common repeat), sigma = 2R / (3 sqrt(pi / 2)) = 16
    // for the usual R = 30 px disk (same mean neighbour distance, Section 7).
    constexpr std::array<u32, 3> kSizes{254u, 230u, 210u};
    constexpr f32 kSigma = 16.0f;
    std::vector<u32> all;
    for (u32 t = 0u; t < 3u; ++t) {
        ptPairingBase_[t] = static_cast<u32>(all.size());
        ptPairingSize_[t] = kSizes[t];
        const std::vector<u32> tex =
            buildRestirPtPairingTexture(kSizes[t], kSigma, 0x5EEDC0DEull + 977ull * t);
        all.insert(all.end(), tex.begin(), tex.end());
    }
    rhi::BufferDesc bd{};
    bd.size = alignUp(static_cast<u64>(all.size()) * sizeof(u32), 64ull);
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
               rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::CpuToGpu;
    bd.debugName = "Cyveyl.RestirPtPairing";
    auto res = device_->createBuffer(bd);
    if (!res) {
        return res.status();
    }
    Status st = device_->uploadBuffer(res.value(), all.data(), all.size() * sizeof(u32));
    if (!st.isOk()) {
        device_->destroyBuffer(res.value());
        return st;
    }
    ptPairingBuf_ = res.value();
    return Status::ok();
}

Status Renderer::ensureTaskDrawArgs(u32 taskCount) {
    if (taskCount <= taskDrawArgsCapacity_ && taskDrawArgsBuf_.valid()) {
        return Status::ok();
    }
    // Immutable content (draw i = {124*3, 1, 0, i}): growing only replaces the buffer, so frames in
    // flight keep reading the retired one untouched.
    const u32 capacity = std::max(1024u, std::max(taskCount, taskDrawArgsCapacity_ * 2u));
    rhi::BufferDesc bd{};
    bd.size = static_cast<u64>(capacity) * 16ull;
    bd.usage = rhi::BufferUsage::Indirect | rhi::BufferUsage::TransferDst;
    bd.memory = rhi::MemoryUsage::CpuToGpu;
    bd.registerBindless = false;
    bd.debugName = "Cyveyl.SequentialClusterDrawArgs";
    auto res = device_->createBuffer(bd);
    if (!res) {
        return res.status();
    }
    std::vector<u32> args(static_cast<usize>(capacity) * 4u);
    for (u32 i = 0u; i < capacity; ++i) {
        args[i * 4u + 0u] = 124u * 3u;
        args[i * 4u + 1u] = 1u;
        args[i * 4u + 2u] = 0u;
        args[i * 4u + 3u] = i;
    }
    Status st = device_->uploadBuffer(res.value(), args.data(), args.size() * sizeof(u32));
    if (!st.isOk()) {
        device_->destroyBuffer(res.value());
        return st;
    }
    if (taskDrawArgsBuf_.valid()) {
        device_->retireBuffer(taskDrawArgsBuf_);
    }
    taskDrawArgsBuf_ = res.value();
    taskDrawArgsCapacity_ = capacity;
    return Status::ok();
}

// The list of the draws of the virtual shadow map and their arguments, 16 bytes each
Status Renderer::createVsmDrawBuffers(u32 maxDraws) {
    rhi::BufferDesc bd{};
    bd.size = static_cast<u64>(maxDraws) * 16ull;
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress;
    bd.memory = rhi::MemoryUsage::GpuOnly;
    bd.debugName = "Cyveyl.VsmDrawItems";
    auto items = device_->createBuffer(bd);
    if (!items) {
        return items.status();
    }
    bd.usage = bd.usage | rhi::BufferUsage::Indirect;
    bd.debugName = "Cyveyl.VsmDrawArgs";
    auto args = device_->createBuffer(bd);
    if (!args) {
        device_->destroyBuffer(items.value());
        return args.status();
    }
    // Frames in flight may still draw from the previous ones
    device_->retireBuffer(vsmDrawItemsBuf_);
    device_->retireBuffer(vsmDrawArgsBuf_);
    vsmDrawItemsBuf_ = items.value();
    vsmDrawArgsBuf_ = args.value();
    vsmMaxDraws_ = maxDraws;
    return Status::ok();
}

// Room for every draw the last known frame asked for
void Renderer::growVsmDrawBuffers() {
    const VsmStats last = readVsmStats();
    const u64 wanted = static_cast<u64>(last.emittedDraws) + last.droppedDraws;
    if (last.droppedDraws == 0u || wanted <= vsmMaxDraws_) {
        return;
    }
    const u32 most = std::min(kVsmMostDraws, device_->capabilities().maxDrawIndirectCount);
    const u32 capacity =
        static_cast<u32>(std::min<u64>(std::bit_ceil(wanted + wanted / 8ull), most));
    if (capacity > vsmMaxDraws_) {
        const Status st = createVsmDrawBuffers(capacity);
        if (st.isOk()) {
            cyveyl::detail::log(LogLevel::Info,
                                "Virtual shadow map: room for %u draws, a frame asked for %llu",
                                capacity, static_cast<unsigned long long>(wanted));
        }
    }
    if (wanted > vsmMaxDraws_ && !vsmOverflowLogged_) {
        vsmOverflowLogged_ = true;
        cyveyl::detail::log(LogLevel::Warning,
                            "Virtual shadow map: %llu draws asked for, room for %u: shadows are "
                            "missing; reported once",
                            static_cast<unsigned long long>(wanted), vsmMaxDraws_);
    }
}

Status Renderer::ensureVsmPool() {
    if (vsmPhysicalPoolTex_.valid()) {
        return Status::ok();
    }
    rhi::TextureDesc poolDesc{};
    poolDesc.extent = {2048u, 2048u, 1u};
    poolDesc.format = rhi::Format::D32_FLOAT;
    poolDesc.usage = rhi::TextureUsage::DepthStencilAttachment | rhi::TextureUsage::Sampled;
    poolDesc.debugName = "Cyveyl.VsmPhysicalPagePool";
    auto res = device_->createTexture(poolDesc);
    if (!res) {
        return res.status();
    }
    vsmPhysicalPoolTex_ = res.value();
    return Status::ok();
}

void Renderer::computeCsmCascades(const scene::GpuScene& scene, const scene::Camera& camera,
                                  u32 tileResolution,
                                  std::array<cyskalyr::Mat4, 4>& outViewProj,
                                  cyskalyr::Vec4& outSplits) const noexcept {
    const cyskalyr::Vec3 sunDir = sunDirection(scene);
    // Camera-centred boxes: lateral half extents and depth covered away from the sun (cm)
    static constexpr f32 kHalfExtents[4] = {900.0f, 2400.0f, 6500.0f, 18000.0f};
    static constexpr f32 kReceiverDepths[4] = {3300.0f, 6600.0f, 13200.0f, 26400.0f};
    // Every cascade sees the occluders up to 1 km towards the sun at their own depth; farther
    // ones are flattened onto the near plane by the shadow vertex shaders (Shadows.slang). A
    // near plane close to the camera (it was 27 m for cascade 0) drops the far occluders, and
    // the clusters crossing it lose the part in front of it. A linear D32 depth keeps a
    // precision better than 0.1 mm over this range.
    constexpr f32 kCasterDistance = 100000.0f;
    constexpr f32 kLightNear = 50.0f;
    // Radius around the camera each cascade covers. Informative: the shaders select the
    // cascade by box containment (raster/ShadowCommon.slang), not by these distances.
    outSplits = {kHalfExtents[0], kHalfExtents[1], kHalfExtents[2], kHalfExtents[3]};

    const cyskalyr::Mat4 baseView = lightView(sunDir * kCasterDistance, cyskalyr::Vec3::zero());
    const cyskalyr::Vec3 lightRight = baseView.row(1).xyz();
    const cyskalyr::Vec3 lightUp = baseView.row(2).xyz();
    const cyskalyr::DVec3& camWorld = camera.worldPosition();
    const f64 camU = camWorld.x * lightRight.x + camWorld.y * lightRight.y + camWorld.z * lightRight.z;
    const f64 camV = camWorld.x * lightUp.x + camWorld.y * lightUp.y + camWorld.z * lightUp.z;

    for (u32 c = 0u; c < 4u; ++c) {
        // Snap the box to its own texel grid in WORLD space: when the camera translates, the
        // shadow texels stay on the same world positions and the shadow edges do not shimmer.
        const f64 texel = 2.0 * static_cast<f64>(kHalfExtents[c]) /
                          static_cast<f64>(std::max(tileResolution, 1u));
        const cyskalyr::Vec3 centre = lightRight * static_cast<f32>(-std::fmod(camU, texel)) +
                                      lightUp * static_cast<f32>(-std::fmod(camV, texel));
        const cyskalyr::Mat4 view = lightView(centre + sunDir * kCasterDistance, centre);
        const cyskalyr::Mat4 proj = cyskalyr::orthographicReversedZ(
            2.0f * kHalfExtents[c], 2.0f * kHalfExtents[c], kLightNear,
            kCasterDistance + kReceiverDepths[c], cyskalyr::ClipSpaceY::Down);
        outViewProj[c] = proj * view;
    }
}

u32 Renderer::computeLocalShadowMatrices(const scene::GpuScene& scene, const scene::Camera& camera,
                                         std::array<cyskalyr::Mat4, 4>& outViewProj) const noexcept {
    const scene::ShadowMapLights shadowMaps = scene::selectShadowMapLights(scene.lights());
    for (u32 tile = 0u; tile < shadowMaps.localCount; ++tile) {
        const scene::LightDesc& l = scene.lights()[shadowMaps.local[tile]];
        const cyskalyr::Vec3 eye = cyskalyr::toCameraRelative(l.worldPos, camera.worldPosition());
        const cyskalyr::Vec3 dir = normalizedOr(l.direction, -cyskalyr::Vec3::up());
        const f32 fovY = (l.type == scene::LightType::Spot)
                             ? std::clamp(l.spotOuterConeRad * 2.2f, 0.45f, 2.35f)
                             : 1.75f;
        const f32 zFar = std::max(l.range, 400.0f);
        const cyskalyr::Mat4 view = lightView(eye, eye + dir);
        const cyskalyr::Mat4 proj =
            cyskalyr::perspectiveReversedZ(fovY, 1.0f, 15.0f, zFar, cyskalyr::ClipSpaceY::Down);
        outViewProj[tile] = proj * view;
    }
    return shadowMaps.localCount;
}


// ============================================================================
// Frame recording
// ============================================================================

// Per-frame recording state. Lives on renderFrame()'s stack until the graph has been executed,
// so pass callbacks may capture pointers into it (e.g. `&fc.settings`, a snapshot of the caller's
// RenderSettings) instead of copying large structures into every std::function.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324) // padded: GpuCameraData is alignas(16)
#endif
struct Renderer::FrameContext {
    scene::GpuScene* scene = nullptr;
    scene::Camera* camera = nullptr;
    const RenderTargetDesc* target = nullptr;
    graph::GpuProfiler* profiler = nullptr;
    RenderSettings settings{};

    u32 frameSlot = 0u;
    u32 configuredFif = 1u;
    bool immediateWait = true;
    RenderMode effectiveMode = RenderMode::RasterPure;
    bool useRestirPt = false; // PathTraceRealtime technique (RealtimePathTracer::RestirPt)
    Extent2D displayVp{0u, 0u};
    Extent2D vp{0u, 0u};
    scene::GpuSceneBuffers sceneBufs{};
    scene::GpuCameraData camGpu{};
    std::array<cyskalyr::Mat4, 4> csmViewProj{};
    cyskalyr::Vec4 csmSplits{1000.0f, 2800.0f, 7500.0f, 22000.0f};
    std::array<cyskalyr::Mat4, 4> localShadowViewProj{};
    u32 localShadowCount = 0u;

    graph::RenderGraph rg;
    FrameBlackboard blackboard{};
    u32 extensionInvocations = 0u;
    rhi::TextureDesc hdrDesc{};
    graph::RgTextureHandle rgOutLdr{};
    bool useAsyncCompute = false;
    rhi::QueueType asyncQueue = rhi::QueueType::Graphics;

    VisibilityPassOutputs visOut{};
    bool visibilityRecorded = false;
    graph::RgTextureHandle rgHdrRaw{};
    graph::RgTextureHandle rgMotion{};
    graph::RgTextureHandle rgHdrCurrent{};
    graph::RgTextureHandle rgDenoisedOverride{};
    graph::RgTextureHandle rgLinearDepthForHooks{};
    graph::RgTextureHandle rgCsmAtlasForFog{};
    graph::RgTextureHandle rgGtao{}; // read again by the SSR (same AO as the opaque shading)
    graph::RgTextureHandle rgVsmPool{};
    graph::RgBufferHandle rgVsmPageTable{};
    graph::RgBufferHandle rgExpBuf{};
    Extent2D postVp{0u, 0u};
    rhi::TextureDesc postHdrDesc{};

    // Feature decisions taken once while recording (also used for telemetry)
    bool lightOpaque = true; // RenderSettings::enableOpaqueLighting, raster modes and Hybrid
    bool sunShadows = true;  // something reads the sun's shadow maps (with enableShadows)
    bool useDdgi = false;
    bool activeDdgi = false;
    bool useWboit = false;
    bool useRasterRefraction = false;
    // Raster modes: parameters of the opaque shading and the graph resources it reads at a stage,
    // for the passes that light other surfaces the same way (empty in the other modes)
    std::function<ResolveScenePointers(const graph::RenderGraphContext&)> shadingParams;
    std::function<void(graph::PassBuilder&, rhi::PipelineStage)> readShadingInputs;
    bool useVsm = false;
    // The clusters of the shadow maps (recordShadowCasters)
    u32 shadowDrawnViews = 0u; // bit per view: cascades of the atlas, local lights from bit 4
    u32 massiveCascades = 0u;  // the first of them, or clipmaps, that have the massive batches
    bool testCutouts = false;
    ShadowUploadGpu shadowUpload{};
    graph::RgBufferHandle rgClusterTasks{}; // valid: a pass writes the scene's cluster tasks
    graph::RgBufferHandle rgShadowList{}; // valid: the maps draw from the lists
    graph::RgBufferHandle rgShadowDraws{};
    graph::RgBufferHandle rgMassiveShadowInstances{}; // valid: some massive batch can shadow
    graph::RgBufferHandle rgMassiveShadowTasks{};
    graph::RgBufferHandle rgMassiveShadowCounts{};
    bool useSsr = false;
    bool useClusteredLights = false;
    u32 forwardSamples = 0u;
    u32 forwardWords = 0u;
    bool useMipFeedback = false;
    bool useHistAutoExp = false;
    bool useLightShafts = false;
    bool useFxaaLens = false;
    bool useHwRt = false;
    bool useHwSer = false;
    bool usedTwoPassHiz = false;
    GpuDdgiVolume ddgiVol{};
    std::array<f32, 4> ddgiVolumeKey{}; // world origin xyz + probe spacing of this frame's volume
    graph::RgTextureHandle rgDdgiIrr{};
    graph::RgTextureHandle rgDdgiVis{};

    // Temporal state to commit once the graph executed successfully
    bool taaWritten = false;
    bool upscalerWritten = false;
    bool ddgiWritten = false;
    bool rtPtWritten = false;
    bool svgfWritten = false;
    bool ptOfflineFrame = false;
    u32 ptSamplesAdded = 0u;
    bool usedDenoiserHook = false;
    bool usedUpscalerHook = false;
    bool usedReconstructionHook = false;
    // The hooks that recorded this frame's passes (the Renderer's pointers may change meanwhile)
    DenoiserHook* denoiserHook = nullptr;
    UpscalerHook* upscalerHook = nullptr;
    ReconstructionHook* reconstructionHook = nullptr;
    bool reconWritten = false;
    // Frame data (FrameData.h) produced this frame, and the diffuse share of the ReSTIR DI output
    FrameDataMask frameDataMask = FrameDataMask::None;
    graph::RgTextureHandle rgDirectDiffuse{};
    // FrameDataMask::FinalWithoutUi: this frame's and the previous frame's images
    graph::RgTextureHandle rgFinalNoUi{};
    graph::RgTextureHandle rgPrevFinalNoUi{};
    bool finalNoUiWritten = false;
    rhi::Format outFormat = rhi::Format::Undefined; // the target's format
    bool vsmReadback = false;
    bool mipFeedbackReadback = false;
    bool visTelemetryReadback = false;
    bool vtFeedbackReadback = false;
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace {

// RasterForward shares every RasterPure decision except the lighting passes
[[nodiscard]] bool isRasterMode(RenderMode m) noexcept {
    return m == RenderMode::RasterPure || m == RenderMode::RasterForward;
}

[[nodiscard]] bool isRayTracedMode(RenderMode m) noexcept {
    return !isRasterMode(m);
}

// Forward+ depth bins and tiles
constexpr u32 kForwardTileSize = 16u;
constexpr u32 kForwardBinCount = 1024u;
constexpr f32 kForwardBinFar = 1.0e6f; // cm: the last bin extends to infinity
constexpr u32 kForwardMaxLocalLights = 0xFFFFu; // 16-bit depth-bin indices

[[nodiscard]] bool sameMatrix(const cyskalyr::Mat4& a, const cyskalyr::Mat4& b) noexcept {
    return std::memcmp(&a, &b, sizeof(cyskalyr::Mat4)) == 0;
}

// Mip count of the Hi-Z pyramid VisibilityBufferPipeline keeps for `viewport` (full chain down
// to 1x1). Known before the pyramid is (re)created, so the camera data of the first frame and
// of a resize frame already carries the right count.
[[nodiscard]] u32 hizMipCountForExtent(Extent2D viewport) noexcept {
    u32 m = std::max(viewport.width, viewport.height);
    u32 levels = 1u;
    while (m > 1u) {
        m >>= 1u;
        ++levels;
    }
    return levels;
}

// True when the light list holds a directional light NEE can pick (any index, non-zero radiance):
// same predicate as lightsIncludeSun (common/Lights.slang), evaluated once per frame on the CPU.
[[nodiscard]] bool hasDirectionalLight(const scene::GpuScene& scene) noexcept {
    for (const auto& l : scene.lights()) {
        if (l.type == scene::LightType::Directional && l.intensity > 0.0f &&
            (l.color.x > 0.0f || l.color.y > 0.0f || l.color.z > 0.0f)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] Extent2D computeRenderExtent(Extent2D display, f32 renderScale,
                                           bool scaled) noexcept {
    if (!scaled || renderScale >= 0.999f) {
        return display;
    }
    const f32 rScale = std::clamp(renderScale, 0.35f, 1.0f);
    return {std::max(16u, static_cast<u32>(cyskalyr::roundToInt(static_cast<f32>(display.width) * rScale))),
            std::max(16u, static_cast<u32>(cyskalyr::roundToInt(static_cast<f32>(display.height) * rScale)))};
}

} // namespace

Status Renderer::renderFrame(scene::GpuScene& scene, scene::Camera& camera,
                             const RenderTargetDesc& target, const RenderSettings& settings,
                             graph::GpuProfiler* profiler) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.renderFrame");
    CYVEYL_TRACE_VALUE(kTraceFrameMode, static_cast<unsigned>(settings.mode));
    CYVEYL_TRACE_VALUE(kTraceFrameWidth, target.extent.width);
    CYVEYL_TRACE_VALUE(kTraceFrameHeight, target.extent.height);
    if (device_ == nullptr || !target.colorTarget.valid()) {
        return Status::error(StatusCode::InvalidArgument,
                             "Renderer not initialized or invalid render target");
    }
    if (target.extent.width == 0u || target.extent.height == 0u) {
        // Minimized window: returned before any side effect (scene sync, extension stages,
        // BLAS/TLAS builds, frame counter) instead of failing later on a texture creation
        return Status::error(StatusCode::InvalidArgument,
                             "Cannot renderFrame: the render target extent is zero");
    }
    if (device_->isDeviceLost()) {
        return Status::error(StatusCode::DeviceLost, "Cannot renderFrame: Vulkan device is lost");
    }
    {
        std::lock_guard<std::recursive_mutex> lock(extensionsMutex_);
        if (!deferredExtensionError_.isOk()) {
            Status err = deferredExtensionError_;
            deferredExtensionError_ = Status::ok();
            return err;
        }
        // Set before the frame slots are touched: an unregisterExtension() from another thread
        // is queued from here on instead of flushing the in-flight frames under this frame
        frameInProgress_ = true;
    }
    struct InProgressScope {
        Renderer& self;
        ~InProgressScope() {
            self.endFrameInProgress();
        }
    } inProgress{*this};
    device_->collectGarbage();
    lastFrameGraphStats_ = {};

    FrameContext fc{};
    fc.scene = &scene;
    fc.camera = &camera;
    fc.target = &target;
    fc.profiler = profiler;
    fc.settings = settings;
    fc.configuredFif = std::clamp(settings.framesInFlight, 1u, kMaxFramesInFlight);
    fc.immediateWait = (fc.configuredFif <= 1u) || settings.enablePick || (profiler != nullptr);
    // framesInFlight = N uses exactly N slots (frameCounter_ % N), never more
    fc.frameSlot = frameCounter_ % fc.configuredFif;
    fc.rg.setFrameSlot(fc.frameSlot);

    // Reclaim ONLY the oldest in-flight frame occupying `frameSlot` (never stalls current frame!)
    Status st = reclaimSlotsForFrame(fc.configuredFif, fc.frameSlot);
    if (!st.isOk()) {
        return st;
    }

    // The histories hold radiances in the unit of the frame that wrote them
    if (settings.resetAccumulation || scene.luminanceUnit() != historyLuminanceUnit_) {
        resetTemporalHistory(); // non-blocking: in-flight frames are not drained
        historyLuminanceUnit_ = scene.luminanceUnit();
    }

    st = processTextureStreaming();
    if (!st.isOk()) {
        return st;
    }

    // Resolve the render mode ONCE: capability + pipeline availability now, TLAS readiness after
    // RtScene::syncFromScene() below. Every later decision uses fc.effectiveMode only.
    // The pipelines of a ray-traced technique are created by the first frame that asks for it
    // (ensureTechniques); the other technique of a mode only when the one asked for cannot run.
    const bool rtCapable = device_->capabilities().hasRayQuery && rtScene_ != nullptr;
    RenderMode candidate = settings.mode;
    switch (candidate) {
    case RenderMode::Hybrid:
        if (rtCapable) ensureTechniques(static_cast<u32>(RendererTechnique::Hybrid));
        if (!rtCapable || !hybridPipeline_.valid()) candidate = RenderMode::RasterPure;
        break;
    case RenderMode::PathTraceRealtime: {
        const bool wantPt = settings.realtimePathTracer == RealtimePathTracer::RestirPt;
        if (rtCapable) {
            ensureTechniques(static_cast<u32>(wantPt ? RendererTechnique::RestirPt
                                                     : RendererTechnique::RealtimePathTracer));
            const auto ready = preparedTechniques();
            if ((ready & (RendererTechnique::RestirPt | RendererTechnique::RealtimePathTracer)) ==
                RendererTechnique::None) {
                ensureTechniques(static_cast<u32>(wantPt ? RendererTechnique::RealtimePathTracer
                                                         : RendererTechnique::RestirPt));
            }
        }
        const bool diGiReady =
            wfBucketPrefixPipeline_.valid() && wfBucketScatterPipeline_.valid() &&
            restirDiInitialPipeline_.valid() && restirSelectNeighboursPipeline_.valid() &&
            restirDiReusePipeline_.valid() && wfTracePipeline_.valid() &&
            restirGiReusePipeline_.valid();
        const bool ptReady = restirPtInitialPipeline_.valid() && restirPtShiftPipeline_.valid() &&
                             restirPtResamplePipeline_.valid();
        if (!rtCapable || !wfPrimaryPipeline_.valid() || !restirGiDuplicationPipeline_.valid() ||
            !svgfTemporalPipeline_.valid() || !svgfAtrousPipeline_.valid() ||
            (!diGiReady && !ptReady)) {
            candidate = RenderMode::RasterPure;
        } else {
            // ReSTIR PT when asked for (or when it is the only technique available)
            fc.useRestirPt =
                ptReady && (settings.realtimePathTracer == RealtimePathTracer::RestirPt || !diGiReady);
        }
        break;
    }
    case RenderMode::PathTraceOffline:
        if (rtCapable) {
            const RendererTechnique first = settings.preferHardwareRtPipeline
                                                ? RendererTechnique::HardwareRtPathTracer
                                                : RendererTechnique::OfflinePathTracer;
            ensureTechniques(static_cast<u32>(first));
            if (!offlinePtPipeline_.valid() && !hwRtPathTracePipeline_.valid()) {
                ensureTechniques(static_cast<u32>(RendererTechnique::OfflinePathTracer |
                                                  RendererTechnique::HardwareRtPathTracer));
            }
        }
        if (!rtCapable || (!offlinePtPipeline_.valid() && !hwRtPathTracePipeline_.valid())) {
            candidate = RenderMode::RasterPure;
        }
        break;
    case RenderMode::RasterForward:
        if (!forwardOpaquePipelines_[0].valid() ||
            scene.lights().size() > static_cast<usize>(kForwardMaxLocalLights)) {
            candidate = RenderMode::RasterPure;
        }
        break;
    default:
        candidate = RenderMode::RasterPure;
        break;
    }

    fc.displayVp = target.extent;
    fc.vp = computeRenderExtent(fc.displayVp, settings.renderScale,
                                (upscalerHook_ != nullptr || reconstructionHook_ != nullptr) &&
                                    candidate != RenderMode::PathTraceOffline);
    if (settings.enableDdgi && rtCapable &&
        (isRasterMode(candidate) || candidate == RenderMode::Hybrid)) {
        ensureTechniques(static_cast<u32>(RendererTechnique::Ddgi));
    }
    fc.useDdgi = settings.enableDdgi && rtCapable && ddgiTracePipeline_.valid() &&
                 ddgiIrradianceTex_.valid() && ddgiVisibilityTex_.valid() &&
                 (isRasterMode(candidate) || candidate == RenderMode::Hybrid);

    // Camera state is rolled back if the frame fails (prev matrices / jitter / frame index)
    const scene::Camera cameraBackup = camera;
    const u32 savedCamW = camera.viewportWidth();
    const u32 savedCamH = camera.viewportHeight();
    const bool cameraResized = (fc.vp.width != savedCamW || fc.vp.height != savedCamH);
    if (cameraResized) {
        camera.setPerspective(camera.fovYRadians(), fc.vp.width, fc.vp.height, camera.nearPlane());
    }
    camera.setJitterEnabled((settings.enableTaa || upscalerHook_ != nullptr ||
                             reconstructionHook_ != nullptr) &&
                            (isRasterMode(candidate) || candidate == RenderMode::Hybrid));
    camera.setTextureGradientScale(static_cast<f32>(fc.vp.height) /
                                   static_cast<f32>(fc.displayVp.height));
    camera.beginFrame(frameCounter_);
    // Snapshot built with the RENDER viewport, exactly what the GPU camera buffer receives.
    // The pyramid itself is (re)created later (prepareHizForGraph): its current mip count would
    // be one frame late on the first frame and after a resize.
    const u32 hizMipCount = hizMipCountForExtent(fc.vp);
    fc.camGpu = camera.buildGpuData(hizMipCount);
    const cyskalyr::Frustum frustum = camera.extractFrustumPlanes();
    st = scene.syncToGpu(camera, hizMipCount, fc.frameSlot);
    if (cameraResized) {
        camera.setPerspective(camera.fovYRadians(), savedCamW, savedCamH, camera.nearPlane());
    }
    if (!st.isOk()) {
        camera = cameraBackup;
        return st;
    }

    // From here on every exit path either commits (submitFrame success) or discards the frame
    struct FrameScope {
        Renderer& self;
        FrameContext& frame;
        scene::Camera& cam;
        const scene::Camera& backup;
        bool committed = false;
        bool executionAttempted = false;
        ~FrameScope() {
            if (!committed) {
                self.discardFrame(frame, executionAttempted);
                cam = backup;
            }
        }
    } scope{*this, fc, camera, cameraBackup};

    graph::RenderGraph& rg = fc.rg;
    rg.setTransientResourcePool(transientPool_.get());
    fc.sceneBufs = scene.gpuBuffers();
    // Room for the clusters of the frame. At once for as many as a scene of ordinary size can
    // show, then for what a finished frame wanted and did not get.
    {
        constexpr u32 kReservedAhead = 1048576u; // 48 MB
        const ClusterCullStats last = visPipeline_.readClusterCullStats(fc.frameSlot);
        const u64 wanted = u64{last.visibleClusters} + last.droppedClusters;
        const u64 more = last.droppedClusters > 0u ? wanted + wanted / 4ull : 0ull;
        const u64 ahead = std::min(fc.sceneBufs.totalClusterTasks, kReservedAhead);
        // Without the memory the frame is drawn with the capacity there is, and the loss is said.
        (void)visPipeline_.reserveClusters(static_cast<u32>(std::min<u64>(std::max(more, ahead), 0xFFFFFFFFull)));
    }
    recordClusterLods(fc, isRayTracedMode(candidate));

    rhi::TextureDesc outDesc{};
    outDesc.extent = {fc.displayVp.width, fc.displayVp.height, 1u};
    outDesc.format = target.format;
    fc.outFormat = target.format;
    outDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    if (auto tInfo = device_->textureInfo(target.colorTarget); tInfo.isOk()) {
        outDesc.usage = tInfo.value().usage;
    }
    fc.rgOutLdr = rg.importTexture("FinalLdrOutput", target.colorTarget, outDesc,
                                   target.initialLayout, target.finalLayout);

    {
        rhi::BufferDesc expDummy{};
        fc.rgExpBuf = rg.importBuffer("AutoExposureBuffer", exposureBuf_, expDummy);
    }

    fc.hdrDesc.extent = {fc.vp.width, fc.vp.height, 1u};
    fc.hdrDesc.format = rhi::Format::RGBA16_FLOAT;
    fc.hdrDesc.usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Storage |
                       rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferSrc |
                       rhi::TextureUsage::TransferDst;

    // Shared FrameBlackboard for external render extensions (VFX, Terrain, HUD, Debug, CyFold)
    FrameBlackboard& bb = fc.blackboard;
    bb.ldrOutputTarget = fc.rgOutLdr;
    bb.cameraUniforms.worldPosition = camera.worldPosition();
    bb.cameraUniforms.prevWorldPosition = camera.prevWorldPosition();
    bb.cameraUniforms.view = fc.camGpu.view;
    bb.cameraUniforms.proj = fc.camGpu.proj;
    bb.cameraUniforms.viewProj = fc.camGpu.viewProj;
    bb.cameraUniforms.invViewProj = fc.camGpu.invViewProj;
    bb.cameraUniforms.prevViewProj = fc.camGpu.prevViewProj;
    bb.cameraUniforms.frustum = frustum;
    bb.cameraUniforms.jitterNdc = {fc.camGpu.jitterCurPrev.x, fc.camGpu.jitterCurPrev.y};
    bb.cameraUniforms.prevJitterNdc = {fc.camGpu.jitterCurPrev.z, fc.camGpu.jitterCurPrev.w};
    bb.cameraUniforms.nearPlane = camera.nearPlane();
    bb.cameraUniforms.fovYRadians = camera.fovYRadians();
    bb.cameraUniforms.deltaTime = settings.deltaTime;
    bb.cameraUniforms.frameIndex = camera.frameIndex();
    bb.cameraUniforms.gpuCameraBufferAddr = fc.sceneBufs.cameraAddr;
    bb.renderExtent = (candidate == RenderMode::PathTraceOffline) ? fc.displayVp : fc.vp;
    bb.displayExtent = fc.displayVp;
    bb.activeMode = candidate;
    bb.frameSlot = fc.frameSlot;
    bb.device = device_;
    bb.bindlessHeap = &device_->bindlessHeap();
    bb.shaderSystem = shaderSys_;
    bb.scene = &scene;
    bb.rtScene = rtScene_.get();
    bb.settings = &fc.settings;
    bb.maxVisibleClusters = visPipeline_.maxClusters();
    {
        FrameParameters& fp = bb.frameParams;
        fp.exposure = fc.rgExpBuf;
        fp.jitterNdc = bb.cameraUniforms.jitterNdc;
        fp.prevJitterNdc = bb.cameraUniforms.prevJitterNdc;
        fp.view = fc.camGpu.view;
        fp.projNoJitter = camera.projectionMatrix(false);
        fp.viewProjNoJitter = fc.camGpu.viewProjNoJitter;
        const auto invVp = cyskalyr::tryInverse(fc.camGpu.viewProjNoJitter);
        fp.invViewProjNoJitter = invVp ? invVp.value() : cyskalyr::Mat4::identity();
        fp.prevViewProjNoJitter = fc.camGpu.prevViewProj;
        fp.cameraWorldPosition = camera.worldPosition();
        fp.prevCameraWorldPosition = camera.prevWorldPosition();
        fp.nearPlane = camera.nearPlane();
        fp.fovYRadians = camera.fovYRadians();
        const cyskalyr::Aabb& bounds = scene.instanceBoundsCameraRelative();
        fp.sceneBoundsValid = !bounds.isEmpty();
        fp.sceneBoundsMin = fp.sceneBoundsValid ? bounds.lower : cyskalyr::Vec3{0.0f, 0.0f, 0.0f};
        fp.sceneBoundsMax = fp.sceneBoundsValid ? bounds.upper : cyskalyr::Vec3{0.0f, 0.0f, 0.0f};
        fp.displayExtent = fc.displayVp;
        fp.frameIndex = camera.frameIndex();
    }
    // PreRayTrace sees the previous frame's TLAS (the current one is built right after it),
    // only when that frame synchronized it: an older TLAS no longer matches the scene
    if (tlasSyncedLastFrame_ && rtScene_ != nullptr && rtScene_->isReady()) {
        bb.tlasHandle = rtScene_->tlasHandle();
        bb.tlasBindlessIndex = rtScene_->tlasBindlessIndex();
    }

    st = dispatchExtensions(RenderStage::FrameUpload, rg, bb, fc.extensionInvocations);
    if (!st.isOk()) {
        return st;
    }
    // PreRayTrace BEFORE the TLAS is frozen: CPU-side scene/BLAS mutations land in this frame
    st = dispatchExtensions(RenderStage::PreRayTrace, rg, bb, fc.extensionInvocations);
    if (!st.isOk()) {
        return st;
    }

    // RtScene is only synchronized for the ray-traced modes, DDGI and enableRayScene. Without it
    // the TLAS of an earlier frame may still exist but is stale: it is not exposed to the
    // extensions.
    const bool rtSynced = (isRayTracedMode(candidate) || fc.useDdgi ||
                           (settings.enableRayScene && rtCapable)) &&
                          rtScene_ != nullptr;
    tlasSyncedLastFrame_ = false;
    if (rtSynced) {
        st = rtScene_->syncFromScene(scene, camera);
        if (!st.isOk()) {
            return st;
        }
        tlasSyncedLastFrame_ = true;
    }
    const bool tlasReady = rtSynced && rtScene_->isReady();
    fc.effectiveMode = (isRayTracedMode(candidate) && !tlasReady) ? RenderMode::RasterPure
                                                                  : candidate;
    fc.useDdgi = fc.useDdgi && tlasReady;
    if (fc.effectiveMode != candidate) {
        // Raster fallback renders at the (possibly scaled) render size. A safeguard that no device
        // reaches: a TLAS without a bindless slot is refused by createTlas(), so the frame was
        // already refused by syncFromScene(). The camera jitter was decided for the requested mode.
        bb.renderExtent = fc.vp;
    }
    bb.activeMode = fc.effectiveMode;
    {
        // Frame data: visibility-buffer modes only; the diffuse / specular split only exists in
        // the ReSTIR DI/GI technique of PathTraceRealtime.
        FrameDataMask mask = settings.frameData;
        if (reconstructionHook_ != nullptr) {
            mask = mask | reconstructionHook_->requiredFrameData() | FrameDataMask::Guides;
        }
        if (hasAny(mask, FrameDataMask::DiffuseSpecular)) {
            mask = mask | FrameDataMask::Guides;
            if (fc.effectiveMode != RenderMode::PathTraceRealtime || fc.useRestirPt) {
                mask = static_cast<FrameDataMask>(static_cast<u32>(mask) &
                                                  ~static_cast<u32>(FrameDataMask::DiffuseSpecular));
            }
        }
        if (!frameGuidesPipeline_.valid()) {
            mask = mask & FrameDataMask::FinalWithoutUi;
        }
        if (!copyTexturePipeline_.valid() || settings.debugView != debug::DebugViewMode::None) {
            mask = static_cast<FrameDataMask>(static_cast<u32>(mask) &
                                              ~static_cast<u32>(FrameDataMask::FinalWithoutUi));
        }
        if (fc.effectiveMode == RenderMode::PathTraceOffline) {
            mask = FrameDataMask::None;
        }
        fc.frameDataMask = mask;
        if (!hasAny(mask, FrameDataMask::FinalWithoutUi) && finalNoUiTex_[0].valid()) {
            releaseFinalNoUi(); // nothing kept once the host stops asking
        }

        FrameParameters& fp = bb.frameParams;
        fp.renderExtent = bb.renderExtent;
        fp.jitterPixels = {fp.jitterNdc.x * 0.5f * static_cast<f32>(fp.renderExtent.width),
                           fp.jitterNdc.y * 0.5f * static_cast<f32>(fp.renderExtent.height)};
        fp.prevJitterPixels = {fp.prevJitterNdc.x * 0.5f * static_cast<f32>(fp.renderExtent.width),
                               fp.prevJitterNdc.y * 0.5f * static_cast<f32>(fp.renderExtent.height)};
        const bool keyMatches = reconHistoryHook_ == reconstructionHook_ &&
                                reconHistoryMode_ == fc.effectiveMode &&
                                reconHistoryRenderExtent_ == fp.renderExtent &&
                                reconHistoryDisplayExtent_ == fc.displayVp;
        fp.resetHistory = !(reconHistoryValid_ && keyMatches);
    }
    bb.tlasHandle = tlasReady ? rtScene_->tlasHandle() : rhi::AccelerationStructureHandle{};
    bb.tlasBindlessIndex = tlasReady ? rtScene_->tlasBindlessIndex() : kInvalidBindlessIndex;

    if (fc.effectiveMode == RenderMode::PathTraceRealtime) {
        st = ensureRealtimePtResources(fc.vp, fc.useRestirPt);
        if (st.isOk() && fc.useRestirPt) {
            st = ensureRestirPtPairing();
        }
        if (!st.isOk()) {
            return st;
        }
    }

    // The cascades are snapped to the texel grid of the maps that will be rendered
    const bool vsmCascades = settings.enableShadows && settings.enableVirtualShadowMaps &&
                             vsmMarkPipeline_.valid() && vsmShadowGfxPipeline_.valid();
    computeCsmCascades(scene, camera, vsmCascades ? 2048u : shadowMapResolution_, fc.csmViewProj,
                       fc.csmSplits);
    fc.localShadowCount = (settings.enableShadows && settings.enableLocalShadows)
                              ? computeLocalShadowMatrices(scene, camera, fc.localShadowViewProj)
                              : 0u;
    buildCrossFrameWaits();

    if (fc.effectiveMode == RenderMode::PathTraceOffline) {
        st = recordPathTraceOffline(fc);
    } else {
        st = recordVisibility(fc);
    }
    if (!st.isOk()) {
        return st;
    }
    recordTelemetryReadback(fc);

    scope.executionAttempted = true;
    st = submitFrame(fc);
    if (!st.isOk()) {
        return st;
    }
    commitFrame(fc);
    scope.committed = true;
    return Status::ok();
}

// ---------------------------------------------------------------------------------------------
// MODE 3 (Offline Ground-Truth Path Tracer: VK_KHR_ray_tracing_pipeline (+SER) OR VK_KHR_ray_query)
// ---------------------------------------------------------------------------------------------
Status Renderer::recordPathTraceOffline(FrameContext& fc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.recordPathTraceOffline");
    graph::RenderGraph& rg = fc.rg;
    FrameBlackboard& bb = fc.blackboard;
    const RenderSettings* cfg = &fc.settings;
    const Extent2D displayVp = fc.displayVp;
    fc.ptOfflineFrame = true;

    Status st = ensurePtAccumResources(displayVp);
    if (!st.isOk()) {
        return st;
    }

    st = dispatchExtensions(RenderStage::PreCullCompute, rg, bb, fc.extensionInvocations);
    if (!st.isOk()) return st;
    st = dispatchExtensions(RenderStage::GeometryOpaque, rg, bb, fc.extensionInvocations);
    if (!st.isOk()) return st;

    // The mode is accepted when either pipeline exists: fall back to the hardware pipeline when
    // the compute one is missing, whatever the preference
    fc.useHwRt = hwRtPathTracePipeline_.valid() &&
                 (cfg->preferHardwareRtPipeline || !offlinePtPipeline_.valid());
    // SER is a property of the loaded ray-gen binary (only loaded when the device supports it)
    fc.useHwSer = fc.useHwRt && cfg->enableHardwareSer && hwRtPipelineUsesSer_;

    // Automatic accumulation restart: camera, scene content, bounce count, HW-RT/compute path,
    // atmosphere flags, resolution or mode change (previous frame not PathTraceOffline).
    PtAccumKey key{};
    key.viewProj = fc.camGpu.viewProj;
    key.cameraPos = fc.camera->worldPosition();
    // GpuScene::contentVersion() covers instances/transforms/materials/lights/sky/decals/
    // animation/streaming/skinning; RtScene::contentVersion() covers BLAS builds/refits.
    key.sceneVersion = fc.scene->contentVersion();
    key.rtSceneVersion = rtScene_ ? rtScene_->contentVersion() : 0ull;
    key.maxBounces = cfg->maxBounces;
    key.flags = (cfg->enableMultiScaleAtmosphere ? 1u : 0u) |
                (cfg->enableVolumetricClouds ? 2u : 0u) | (fc.useHwSer ? 4u : 0u);
    key.cloudCoverage = cfg->cloudCoverage;
    key.extent = displayVp;
    key.useHwRt = fc.useHwRt;
    key.valid = true;
    const bool keyChanged =
        !ptAccumKey_.valid || !sameMatrix(key.viewProj, ptAccumKey_.viewProj) ||
        key.cameraPos.x != ptAccumKey_.cameraPos.x || key.cameraPos.y != ptAccumKey_.cameraPos.y ||
        key.cameraPos.z != ptAccumKey_.cameraPos.z ||
        key.sceneVersion != ptAccumKey_.sceneVersion ||
        key.rtSceneVersion != ptAccumKey_.rtSceneVersion ||
        key.maxBounces != ptAccumKey_.maxBounces || key.flags != ptAccumKey_.flags ||
        key.cloudCoverage != ptAccumKey_.cloudCoverage || key.extent != ptAccumKey_.extent ||
        key.useHwRt != ptAccumKey_.useHwRt;
    if (keyChanged) {
        ptAccumSampleCount_ = 0u;
    }
    ptAccumKey_ = key;

    const u32 spp = std::clamp(cfg->samplesPerPixel, 1u, kMaxPathTraceSamplesPerFrame);
    const u32 curSample = ptAccumSampleCount_;
    fc.ptSamplesAdded = spp;

    rhi::TextureDesc accDesc{};
    accDesc.extent = {displayVp.width, displayVp.height, 1u};
    accDesc.format = rhi::Format::RGBA32_FLOAT;
    accDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;

    rhi::TextureDesc ptHdrDesc = fc.hdrDesc;
    ptHdrDesc.extent = {displayVp.width, displayVp.height, 1u};

    const auto rgAccum = rg.importTexture(
        "PtAccum", ptAccumTex_, accDesc,
        curSample > 0u ? rhi::TextureLayout::General : rhi::TextureLayout::Undefined,
        rhi::TextureLayout::General);
    const auto rgHdrRaw = rg.createTexture("PtHdrOut", ptHdrDesc);
    const bool useHwRt = fc.useHwRt;
    const bool useHwSer = fc.useHwSer;
    const u32 frameSlot = fc.frameSlot;
    const auto sceneBufs = fc.sceneBufs;

    rg.addPass(
        useHwRt ? (useHwSer ? "OfflinePathTracer_HwRT_SER_OpenPBR" : "OfflinePathTracer_HwRT_OpenPBR")
                : "OfflinePathTracer_OpenPBR",
        rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            const auto stage = useHwRt ? rhi::PipelineStage::RayTracingShader
                                       : rhi::PipelineStage::ComputeShader;
            b.writeTexture(rgAccum, stage,
                           rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead,
                           rhi::TextureLayout::General);
            b.writeTexture(rgHdrRaw, stage, rhi::AccessFlags::ShaderWrite,
                           rhi::TextureLayout::General);
        },
        [this, cfg, sceneBufs, displayVp, curSample, spp, frameSlot, useHwRt, useHwSer, rgAccum,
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
            pp.width = displayVp.width;
            pp.height = displayVp.height;
            pp.maxBounces = cfg->maxBounces;
            pp.flags = (cfg->enableMultiScaleAtmosphere ? 1u : 0u) |
                       (cfg->enableVolumetricClouds ? 2u : 0u) | (useHwSer ? 4u : 0u);
            pp.cloudCoverage = cfg->cloudCoverage;
            pp.pathHookData = pathHookData_;

            const rhi::BufferHandle paramsBuf = ptParamsBuf_[frameSlot];
            const u64 baseAddr = device_->getBufferDeviceAddress(paramsBuf);
            const rhi::PipelineStage stage = useHwRt ? rhi::PipelineStage::RayTracingShader
                                                     : rhi::PipelineStage::ComputeShader;
            if (useHwRt) {
                cmd.bindRayTracingPipeline(hwRtPathTracePipeline_);
            } else {
                cmd.bindComputePipeline(offlinePtPipeline_);
            }
            // samplesPerPixel progressive samples per frame: one dispatch per sample, each reading
            // the running average written by the previous one (storage-image RAW/WAW barrier).
            for (u32 s = 0u; s < spp; ++s) {
                pp.sampleIndex = curSample + s;
                const u64 offset = static_cast<u64>(s) * sizeof(PathTraceParamsGpu);
                (void)device_->uploadBuffer(paramsBuf, &pp, sizeof(pp), offset);
                if (s > 0u) {
                    rhi::BarrierBatch b{};
                    for (const auto h : {rgAccum, rgHdrRaw}) {
                        rhi::TextureBarrierDesc tb{};
                        tb.texture = ctx.texture(h);
                        tb.srcStage = stage;
                        tb.srcAccess = rhi::AccessFlags::ShaderWrite;
                        tb.dstStage = stage;
                        tb.dstAccess = rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite;
                        tb.oldLayout = rhi::TextureLayout::General;
                        tb.newLayout = rhi::TextureLayout::General;
                        b.textureBarriers.push_back(tb);
                    }
                    cmd.pipelineBarrier(b);
                }
                ResolvePushConstants push{baseAddr + offset};
                cmd.pushConstants(push);
                if (useHwRt) {
                    cmd.traceRays(hwRtPathTracePipeline_, displayVp.width, displayVp.height, 1u);
                } else {
                    cmd.dispatch((displayVp.width + 7u) / 8u, (displayVp.height + 7u) / 8u, 1u);
                }
            }
        });

    bb.hdrColorTarget = rgHdrRaw;
    bb.renderExtent = displayVp;
    st = dispatchExtensions(RenderStage::TransparentAndVolumetric, rg, bb,
                            fc.extensionInvocations);
    if (!st.isOk()) return st;
    st = dispatchExtensions(RenderStage::PostReconstruction, rg, bb, fc.extensionInvocations);
    if (!st.isOk()) return st;
    st = dispatchExtensions(RenderStage::DebugOverlay, rg, bb, fc.extensionInvocations);
    if (!st.isOk()) return st;

    // ToneMapAgX directly from unbiased accumulated HDR (+ optional 3D Color Grading LUT)
    const auto rgOutLdr = fc.rgOutLdr;
    rg.addPass(
        "ToneMapAgX_PT", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(rgHdrRaw, rhi::PipelineStage::ComputeShader);
            b.writeStorageTexture(rgOutLdr);
        },
        [this, cfg, displayVp, rgHdrRaw, rgOutLdr](const graph::RenderGraphContext& ctx,
                                                   rhi::CommandList& cmd) {
            ToneMapPushConstants tpc{};
            tpc.exposureBufferAddr = device_->getBufferDeviceAddress(exposureBuf_);
            tpc.hdrSampledIndex =
                device_->textureInfo(ctx.texture(rgHdrRaw)).value().bindlessSampledIndex;
            tpc.outLdrStorageIndex =
                device_->textureInfo(ctx.texture(rgOutLdr)).value().bindlessStorageIndex;
            tpc.width = displayVp.width;
            tpc.height = displayVp.height;
            tpc.toneMapOp = static_cast<u32>(cfg->toneMapper);
            tpc.manualExposure = cyskalyr::exp2(cfg->exposureBias);
            tpc.useAutoExposure = 0u;
            tpc.lutSampledIndex = cfg->colorGradingLutIndex;
            tpc.lutSamplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
            tpc.lutSize = cfg->colorGradingLutSize;
            tpc.lutStrength = cfg->colorGradingLutStrength;
            cmd.bindComputePipeline(toneMapPipeline_);
            cmd.pushConstants(tpc);
            cmd.dispatch((displayVp.width + 7u) / 8u, (displayVp.height + 7u) / 8u, 1u);
        });

    return dispatchExtensions(RenderStage::UiOverlay, rg, bb, fc.extensionInvocations);
}

// ---------------------------------------------------------------------------------------------
// MODE 1 (Pure Raster), MODE 2 (Hybrid) & real-time PT: VisibilityBuffer primary visibility
// ---------------------------------------------------------------------------------------------
Status Renderer::recordVisibility(FrameContext& fc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.recordVisibility");
    graph::RenderGraph& rg = fc.rg;
    FrameBlackboard& bb = fc.blackboard;
    const RenderSettings& s = fc.settings;
    const scene::GpuScene& scene = *fc.scene;

    fc.useWboit =
        (isRasterMode(fc.effectiveMode) || fc.effectiveMode == RenderMode::Hybrid) &&
        s.enableWboit && wboitAccumPipeline_.valid() && wboitCompositePipeline_.valid() &&
        scene.hasTranslucentMaterials() && s.debugView == debug::DebugViewMode::None;
    fc.useRasterRefraction = !fc.useWboit && isRasterMode(fc.effectiveMode) &&
                             s.enableScreenSpaceRefraction && scene.hasTranslucentMaterials() &&
                             s.debugView == debug::DebugViewMode::None;
    fc.useAsyncCompute = s.enableAsyncCompute && device_->capabilities().hasDedicatedComputeQueue;
    fc.asyncQueue = fc.useAsyncCompute ? rhi::QueueType::AsyncCompute : rhi::QueueType::Graphics;

    auto preHizRes = visPipeline_.prepareHizForGraph(rg, fc.vp);
    if (!preHizRes) {
        return preHizRes.status();
    }
    bb.hiZPyramid = preHizRes.value();

    // PreCullCompute (GPU particle/fluid simulation, procedural terrain meshlet gen)
    Status st = dispatchExtensions(RenderStage::PreCullCompute, rg, bb, fc.extensionInvocations);
    if (!st.isOk()) {
        return st;
    }

    VisibilityBufferSettings visSettings{};
    visSettings.enableFrustumCull = s.enableFrustumCull;
    visSettings.enableNormalConeCull = s.enableNormalConeCull;
    visSettings.enableHizOcclusionCull = s.enableHizOcclusionCull;
    visSettings.preferMeshShaders = s.preferMeshShaders;
    visSettings.passMode = (fc.useWboit || fc.useRasterRefraction) ? 1u : 0u;
    visSettings.enableAsyncComputeHiz = fc.useAsyncCompute;
    visSettings.enableTwoPassHizCulling = s.enableTwoPassHizCulling;
    visSettings.preImportedHiz = preHizRes.value();
    visSettings.clusterTasks = fc.rgClusterTasks;
    visSettings.frameSlot = fc.frameSlot;
    visSettings.deferHistoryCommit = true;

    VisibilityPassOutputs& visOut = fc.visOut;
    st = visPipeline_.addCullAndRasterPasses(rg, scene, fc.vp, visSettings, visOut);
    if (!st.isOk()) {
        return st;
    }
    fc.visibilityRecorded = true;
    fc.usedTwoPassHiz = visOut.usedTwoPass;

    bb.visibilityBuffer = visOut.visBuffer;
    bb.depthBuffer = visOut.depthBuffer;
    bb.visibleClusters = visOut.visibleClusters;
    bb.visibleCount = visOut.visibleCount;
    bb.indirectDrawArgs = visOut.indirectDrawArgs;

    // GeometryOpaque: after the main VisibilityBuffer raster, before the Hi-Z build, so injected
    // opaque geometry is lit, occludes and participates in the Hi-Z pyramid.
    st = dispatchExtensions(RenderStage::GeometryOpaque, rg, bb, fc.extensionInvocations);
    if (!st.isOk()) {
        return st;
    }
    st = visPipeline_.addHizBuildPasses(rg, scene, fc.vp, visSettings, visOut);
    if (!st.isOk()) {
        return st;
    }
    bb.hiZPyramid = visOut.hizPyramid;

    if (s.enablePick) {
        visPipeline_.addPickPass(rg, scene, visOut, fc.vp, s.pickPixelX, s.pickPixelY);
    }
    recordMipFeedback(fc);
    recordVirtualTextureFeedback(fc);

    // Direct Visibility Debug Views (MeshletId, DagLodLevel, NormalCone, DepthLinear)
    if (s.debugView == debug::DebugViewMode::MeshletId ||
        s.debugView == debug::DebugViewMode::DagLodLevel ||
        s.debugView == debug::DebugViewMode::NormalCone ||
        s.debugView == debug::DebugViewMode::DepthLinear) {
        visPipeline_.addDebugViewPass(rg, scene, visOut, fc.rgOutLdr, fc.displayVp, s.debugView);
        st = dispatchExtensions(RenderStage::DebugOverlay, rg, bb, fc.extensionInvocations);
        if (!st.isOk()) return st;
        return dispatchExtensions(RenderStage::UiOverlay, rg, bb, fc.extensionInvocations);
    }

    fc.rgHdrRaw = rg.createTexture("HdrLitRaw", fc.hdrDesc);
    rhi::TextureDesc mvDesc{};
    mvDesc.extent = {fc.vp.width, fc.vp.height, 1u};
    mvDesc.format = rhi::Format::RG16_FLOAT;
    mvDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    fc.rgMotion = rg.createTexture("MotionVectors", mvDesc);
    bb.motionVectors = fc.rgMotion;
    bb.hdrColorTarget = fc.rgHdrRaw;
    createFrameDataImages(fc);

    recordDdgi(fc);

    if (fc.effectiveMode == RenderMode::PathTraceRealtime) {
        st = recordPathTraceRealtime(fc);
        if (!st.isOk()) {
            return st;
        }
    } else {
        fc.lightOpaque = s.enableOpaqueLighting || !skyMotionPipeline_.valid();
        if (fc.lightOpaque && !s.enableOpaqueLighting && !warnedNoSkyMotion_) {
            warnedNoSkyMotion_ = true;
            cyveyl::detail::log(LogLevel::Warning,
                                "enableOpaqueLighting = false ignored: VisibilitySkyMotion.cs.spv "
                                "is missing");
        }
        st = fc.effectiveMode == RenderMode::Hybrid ? recordHybridLighting(fc)
                                                    : recordRasterLighting(fc);
        if (!st.isOk()) {
            return st;
        }
    }
    recordFrameGuides(fc);

    recordScreenSpaceEffects(fc);

    // TransparentAndVolumetric (VFX sprites, ribbons, smoke/fire into HDR before post)
    bb.hdrColorTarget = fc.rgHdrCurrent;
    st = dispatchExtensions(RenderStage::TransparentAndVolumetric, rg, bb,
                            fc.extensionInvocations);
    if (!st.isOk()) {
        return st;
    }
    return recordTemporalAndPost(fc);
}

void Renderer::recordMipFeedback(FrameContext& fc) {
    fc.useMipFeedback = fc.settings.enableTextureMipFeedback && mipFeedbackPipeline_.valid() &&
                        mipFeedbackOutBuf_.valid();
    if (!fc.useMipFeedback) {
        return;
    }
    graph::RenderGraph& rg = fc.rg;
    const Extent2D vp = fc.vp;
    const u32 frameSlot = fc.frameSlot;
    const auto sceneBufs = fc.sceneBufs;
    const u32 fbSlotCount = mipFeedbackSlotCount(*device_);
    const u64 fbBytes = static_cast<u64>(fbSlotCount) * sizeof(u32);
    rhi::BufferDesc fbDummy{};
    const auto rgMipFb = rg.importBuffer("TextureMipFeedbackOut", mipFeedbackOutBuf_, fbDummy);
    rg.addPass(
        "TextureMipFeedback_Clear", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.writeBuffer(rgMipFb, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
        },
        [rgMipFb, fbBytes](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            cmd.fillBuffer(ctx.buffer(rgMipFb), 0ull, fbBytes, 0xFFFFFFFFu);
        });

    rg.addPass(
        "TextureMipFeedback_Collect", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(fc.visOut.visBuffer, rhi::PipelineStage::ComputeShader);
            b.readBuffer(fc.visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            b.writeBuffer(rgMipFb, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            b.setSideEffect();
        },
        [this, sceneBufs, vp, frameSlot, fbSlotCount,
         visH = fc.visOut.visBuffer](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            MipFeedbackParamsGpu fp{};
            fp.cameraAddr = sceneBufs.cameraAddr;
            fp.meshesAddr = sceneBufs.meshesAddr;
            fp.instancesAddr = sceneBufs.instancesAddr;
            fp.visibleClustersAddr =
                device_->getBufferDeviceAddress(visPipeline_.visibleClustersBuffer());
            fp.materialsAddr = sceneBufs.materialsAddr;
            fp.outMinMipAddr = device_->getBufferDeviceAddress(mipFeedbackOutBuf_);
            fp.visBufferSampledIndex =
                device_->textureInfo(ctx.texture(visH)).value().bindlessSampledIndex;
            fp.width = vp.width;
            fp.height = vp.height;
            fp.maxTrackedSlots = fbSlotCount;
            fp.stridePixels = 4u;
            (void)device_->uploadBuffer(mipFeedbackParamsBuf_[frameSlot], &fp, sizeof(fp));
            ResolvePushConstants push{
                device_->getBufferDeviceAddress(mipFeedbackParamsBuf_[frameSlot])};
            cmd.bindComputePipeline(mipFeedbackPipeline_);
            cmd.pushConstants(push);
            const u32 gx = ((vp.width + fp.stridePixels - 1u) / fp.stridePixels + 7u) / 8u;
            const u32 gy = ((vp.height + fp.stridePixels - 1u) / fp.stridePixels + 7u) / 8u;
            cmd.dispatch(std::max(1u, gx), std::max(1u, gy), 1u);
        });

    // Host copy for this slot (read back only once this frame's timeline has completed)
    rhi::BufferDesc rbDummy{};
    const auto rgReadback =
        rg.importBuffer("TextureMipFeedbackReadback", mipFeedbackReadbackBuf_[frameSlot], rbDummy);
    rg.addPass(
        "TextureMipFeedback_Readback", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readBuffer(rgMipFb, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferRead);
            b.writeBuffer(rgReadback, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
            b.setSideEffect();
        },
        [rgMipFb, rgReadback, fbBytes](const graph::RenderGraphContext& ctx,
                                       rhi::CommandList& cmd) {
            cmd.copyBuffer(ctx.buffer(rgMipFb), ctx.buffer(rgReadback), fbBytes);
        });
    fc.mipFeedbackReadback = true;
}

bool Renderer::ensureVirtualTextureFeedback() {
    if (vtFeedbackPipeline_.valid()) {
        return true;
    }
    if (vtFeedbackUnavailable_) {
        return false;
    }
    Status s = Status::ok();
    if (auto cs = loadStage("Cyveyl.VirtualTextureFeedbackCS",
                            "cyveyl/raster/VirtualTextureFeedback.slang",
                            "csVirtualTextureFeedback", rhi::ShaderStage::Compute,
                            "VirtualTextureFeedback.cs.spv")) {
        if (auto pl = device_->createComputePipeline(
                {cs.value(), "Cyveyl.Pipeline.VirtualTextureFeedback"})) {
            vtFeedbackPipeline_ = pl.value();
        } else {
            s = pl.status();
        }
    } else {
        s = cs.status();
    }
    if (s.isOk()) {
        s = createRingParamBuf(sizeof(VirtualTextureFeedbackParamsGpu),
                               "Cyveyl.VirtualTextureFeedbackParams", vtFeedbackParamsBuf_);
    }
    if (s.isOk()) {
        rhi::BufferDesc bd{};
        bd.size = kVtFeedbackOutBytes;
        bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                   rhi::BufferUsage::TransferDst | rhi::BufferUsage::TransferSrc;
        bd.memory = rhi::MemoryUsage::GpuOnly;
        bd.registerBindless = false;
        bd.debugName = "Cyveyl.VirtualTextureFeedbackOut";
        if (auto b = device_->createBuffer(bd)) {
            vtFeedbackOutBuf_ = b.value();
        } else {
            s = b.status();
        }
    }
    for (u32 slot = 0u; slot < kMaxFramesInFlight && s.isOk(); ++slot) {
        rhi::BufferDesc rb{};
        rb.size = kVtFeedbackReadbackBytes;
        rb.usage = rhi::BufferUsage::TransferDst;
        rb.memory = rhi::MemoryUsage::GpuToCpu;
        rb.registerBindless = false;
        rb.debugName = "Cyveyl.VirtualTextureFeedbackReadback";
        if (auto b = device_->createBuffer(rb)) {
            vtFeedbackReadbackBuf_[slot] = b.value();
        } else {
            s = b.status();
        }
    }
    if (!s.isOk()) {
        disableFeature("Virtual texture feedback", s, {&vtFeedbackPipeline_},
                       {&vtFeedbackParamsBuf_, &vtFeedbackReadbackBuf_});
        device_->destroyBuffer(vtFeedbackOutBuf_);
        vtFeedbackOutBuf_ = {};
        vtFeedbackUnavailable_ = true;
        return false;
    }
    return true;
}

void Renderer::recordVirtualTextureFeedback(FrameContext& fc) {
    if (!fc.settings.enableVirtualTextureFeedback || !ensureVirtualTextureFeedback()) {
        return;
    }
    graph::RenderGraph& rg = fc.rg;
    const Extent2D vp = fc.vp;
    const u32 frameSlot = fc.frameSlot;
    const auto sceneBufs = fc.sceneBufs;
    // The pixels sampled move by one each frame: stride^2 frames cover every pixel.
    const u32 phase = static_cast<u32>(frameSerial_ % (kVtFeedbackStride * kVtFeedbackStride));
    const u32 offsetX = phase % kVtFeedbackStride;
    const u32 offsetY = phase / kVtFeedbackStride;
    rhi::BufferDesc dummy{};
    const auto rgOut = rg.importBuffer("VirtualTextureFeedbackOut", vtFeedbackOutBuf_, dummy);
    rg.addPass(
        "VirtualTextureFeedback_Clear", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.writeBuffer(rgOut, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
        },
        [rgOut](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            cmd.fillBuffer(ctx.buffer(rgOut), 0ull, sizeof(u32), 0u);
            cmd.fillBuffer(ctx.buffer(rgOut), (1ull + kVtFeedbackCapacity) * sizeof(u32),
                           kVtFeedbackHashSize * sizeof(u32), 0xFFFFFFFFu);
        });
    rg.addPass(
        "VirtualTextureFeedback_Collect", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(fc.visOut.visBuffer, rhi::PipelineStage::ComputeShader);
            b.readBuffer(fc.visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            b.writeBuffer(rgOut, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            b.setSideEffect();
        },
        [this, sceneBufs, vp, frameSlot, offsetX, offsetY,
         visH = fc.visOut.visBuffer](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            VirtualTextureFeedbackParamsGpu fp{};
            fp.cameraAddr = sceneBufs.cameraAddr;
            fp.meshesAddr = sceneBufs.meshesAddr;
            fp.instancesAddr = sceneBufs.instancesAddr;
            fp.visibleClustersAddr =
                device_->getBufferDeviceAddress(visPipeline_.visibleClustersBuffer());
            fp.materialsAddr = sceneBufs.materialsAddr;
            fp.outAddr = device_->getBufferDeviceAddress(vtFeedbackOutBuf_);
            fp.visBufferSampledIndex =
                device_->textureInfo(ctx.texture(visH)).value().bindlessSampledIndex;
            fp.width = vp.width;
            fp.height = vp.height;
            fp.stride = kVtFeedbackStride;
            fp.offsetX = offsetX;
            fp.offsetY = offsetY;
            fp.capacity = kVtFeedbackCapacity;
            fp.hashSize = kVtFeedbackHashSize;
            (void)device_->uploadBuffer(vtFeedbackParamsBuf_[frameSlot], &fp, sizeof(fp));
            ResolvePushConstants push{
                device_->getBufferDeviceAddress(vtFeedbackParamsBuf_[frameSlot])};
            cmd.bindComputePipeline(vtFeedbackPipeline_);
            cmd.pushConstants(push);
            const u32 gx = ((vp.width + kVtFeedbackStride - 1u) / kVtFeedbackStride + 7u) / 8u;
            const u32 gy = ((vp.height + kVtFeedbackStride - 1u) / kVtFeedbackStride + 7u) / 8u;
            cmd.dispatch(std::max(1u, gx), std::max(1u, gy), 1u);
        });
    rhi::BufferDesc rbDummy{};
    const auto rgReadback = rg.importBuffer("VirtualTextureFeedbackReadback",
                                            vtFeedbackReadbackBuf_[frameSlot], rbDummy);
    rg.addPass(
        "VirtualTextureFeedback_Readback", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readBuffer(rgOut, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferRead);
            b.writeBuffer(rgReadback, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
            b.setSideEffect();
        },
        [rgOut, rgReadback](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            cmd.copyBuffer(ctx.buffer(rgOut), ctx.buffer(rgReadback), kVtFeedbackReadbackBytes);
        });
    fc.vtFeedbackReadback = true;
}

// Optional DDGI (Dynamic Diffuse Global Illumination) Ray-Traced Probe Update (v0.6)
void Renderer::recordDdgi(FrameContext& fc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.recordDdgi");
    fc.activeDdgi = fc.useDdgi;
    if (!fc.activeDdgi) {
        return;
    }
    graph::RenderGraph& rg = fc.rg;
    const RenderSettings* cfg = &fc.settings;
    constexpr u32 kDdgiX = kDdgiGridX;
    constexpr u32 kDdgiY = kDdgiGridY;
    constexpr u32 kDdgiZ = kDdgiGridZ;
    constexpr u32 kDdgiProbes = kDdgiX * kDdgiY * kDdgiZ;
    constexpr u32 kDdgiRays = 64u;

    GpuDdgiVolume& ddgiVol = fc.ddgiVol;
    const cyskalyr::Vec3 ddgiOriginCamRel = cyskalyr::toCameraRelative(
        cyskalyr::DVec3{cfg->ddgiOriginX, cfg->ddgiOriginY, cfg->ddgiOriginZ},
        fc.camera->worldPosition());
    ddgiVol.originCamRelAndSpacing = {ddgiOriginCamRel.x, ddgiOriginCamRel.y, ddgiOriginCamRel.z,
                                      std::max(25.0f, cfg->ddgiProbeSpacing)};
    ddgiVol.gridDimX = kDdgiX;
    ddgiVol.gridDimY = kDdgiY;
    ddgiVol.gridDimZ = kDdgiZ;
    ddgiVol.raysPerProbe = kDdgiRays;
    ddgiVol.biasAndStrength = {18.0f, 12.0f, std::max(0.0f, cfg->ddgiIntensity),
                               std::clamp(cfg->ddgiHysteresis, 0.0f, 0.97f)};
    ddgiVol.irradianceSampledIndex =
        device_->textureInfo(ddgiIrradianceTex_).value().bindlessSampledIndex;
    ddgiVol.visibilitySampledIndex =
        device_->textureInfo(ddgiVisibilityTex_).value().bindlessSampledIndex;
    ddgiVol.samplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
    // The atlases hold the probes of the volume they were last updated for: a moved or rescaled
    // volume restarts them (no hysteresis blend with probes of other world positions)
    fc.ddgiVolumeKey = {cfg->ddgiOriginX, cfg->ddgiOriginY, cfg->ddgiOriginZ,
                        ddgiVol.originCamRelAndSpacing.w};
    const bool histReady = ddgiHistoryValid_ && fc.ddgiVolumeKey == ddgiHistoryVolume_;
    ddgiVol.flags = 1u | (histReady ? 2u : 0u);

    rhi::TextureDesc irrTd{};
    irrTd.extent = {kDdgiX * kDdgiZ * 8u, kDdgiY * 8u, 1u};
    irrTd.format = rhi::Format::RGBA16_FLOAT;
    irrTd.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    rhi::TextureDesc visTd{};
    visTd.extent = {kDdgiX * kDdgiZ * 16u, kDdgiY * 16u, 1u};
    visTd.format = rhi::Format::RG16_FLOAT;
    visTd.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;

    fc.rgDdgiIrr = rg.importTexture(
        "DdgiIrradianceAtlas", ddgiIrradianceTex_, irrTd,
        histReady ? rhi::TextureLayout::ShaderReadOnly : rhi::TextureLayout::Undefined,
        rhi::TextureLayout::ShaderReadOnly);
    fc.rgDdgiVis = rg.importTexture(
        "DdgiVisibilityAtlas", ddgiVisibilityTex_, visTd,
        histReady ? rhi::TextureLayout::ShaderReadOnly : rhi::TextureLayout::Undefined,
        rhi::TextureLayout::ShaderReadOnly);
    const auto rgDdgiIrr = fc.rgDdgiIrr;
    const auto rgDdgiVis = fc.rgDdgiVis;

    rhi::BufferDesc rayDummy{};
    const auto rgDdgiRays = rg.importBuffer("DdgiRayBuffer", ddgiRayBuf_, rayDummy);
    const auto sceneBufs = fc.sceneBufs;
    const u32 frameSlot = fc.frameSlot;
    const u32 frameIdx = fc.camera->frameIndex();

    rg.addPass(
        "DDGI_TraceProbes", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            if (histReady) {
                b.readSampledTexture(rgDdgiIrr, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgDdgiVis, rhi::PipelineStage::ComputeShader);
            }
            b.writeBuffer(rgDdgiRays, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
        },
        [this, cfg, sceneBufs, ddgiVol, frameSlot, frameIdx](const graph::RenderGraphContext&,
                                                             rhi::CommandList& cmd) {
            DdgiUpdateParamsGpu dp{};
            dp.volume = ddgiVol;
            dp.rtMeshesAddr = rtScene_->rtMeshesAddr();
            dp.rtInstancesAddr = rtScene_->rtInstancesAddr();
            dp.materialsAddr = sceneBufs.materialsAddr;
            dp.lightsAddr = sceneBufs.lightsAddr;
            dp.skyAddr = sceneBufs.skyAddr;
            dp.rayBufferAddr = device_->getBufferDeviceAddress(ddgiRayBuf_);
            dp.lightCount = sceneBufs.lightCount;
            dp.tlasIndex = rtScene_->tlasBindlessIndex();
            dp.irrStorageIndex =
                device_->textureInfo(ddgiIrradianceTex_).value().bindlessStorageIndex;
            dp.visStorageIndex =
                device_->textureInfo(ddgiVisibilityTex_).value().bindlessStorageIndex;
            dp.frameIndex = frameIdx;
            dp.flags = cfg->enableMultiScaleAtmosphere ? 1u : 0u;

            (void)device_->uploadBuffer(ddgiParamsBuf_[frameSlot], &dp, sizeof(dp));
            ResolvePushConstants push{device_->getBufferDeviceAddress(ddgiParamsBuf_[frameSlot])};
            cmd.bindComputePipeline(ddgiTracePipeline_);
            cmd.pushConstants(push);
            cmd.dispatch((kDdgiProbes * kDdgiRays + 63u) / 64u, 1u, 1u);
        });

    rg.addPass(
        "DDGI_UpdateIrradiance", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readBuffer(rgDdgiRays, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            b.writeStorageTexture(rgDdgiIrr);
        },
        [this, frameSlot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
            ResolvePushConstants push{device_->getBufferDeviceAddress(ddgiParamsBuf_[frameSlot])};
            cmd.bindComputePipeline(ddgiIrrPipeline_);
            cmd.pushConstants(push);
            cmd.dispatch(kDdgiProbes, 1u, 1u);
        });

    rg.addPass(
        "DDGI_UpdateVisibility", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readBuffer(rgDdgiRays, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            b.writeStorageTexture(rgDdgiVis);
        },
        [this, frameSlot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
            ResolvePushConstants push{device_->getBufferDeviceAddress(ddgiParamsBuf_[frameSlot])};
            cmd.bindComputePipeline(ddgiVisPipeline_);
            cmd.pushConstants(push);
            cmd.dispatch(kDdgiProbes, 1u, 1u);
        });
    fc.ddgiWritten = true; // committed only if the frame executes
}

// ---------------------------------------------------------------------------------------------
// Real-Time Wavefront Path Tracing + ReSTIR DI/GI + SVGF / DenoiserHook
// ---------------------------------------------------------------------------------------------
Status Renderer::recordPathTraceRealtime(FrameContext& fc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.recordPathTraceRealtime");
    graph::RenderGraph& rg = fc.rg;
    const RenderSettings* cfg = &fc.settings;
    const Extent2D vp = fc.vp;
    const u32 frameSlot = fc.frameSlot;
    const auto sceneBufs = fc.sceneBufs;
    const rhi::TextureDesc& hdrDesc = fc.hdrDesc;
    const rhi::QueueType asyncQueue = fc.asyncQueue;
    const auto rgMotion = fc.rgMotion;
    const auto rgHdrRaw = fc.rgHdrRaw;
    const VisibilityPassOutputs& visOut = fc.visOut;

    // History ping-pong: the current frame writes slot `cur` and reads `prev` (written by the
    // previous frame). With frames in flight this is safe because every frame waits for the
    // previous frame's graphics + compute timelines before its first batch on both queues.
    const u32 curSlot = rtPtPingPong_;
    const u32 prevSlot = rtPtPingPong_ ^ 1u;
    // Lights that moved, came or left since the reservoirs were written
    auto lightHistory = lightHistory_->prepare(*device_, *fc.scene, *fc.camera, fc.frameSlot);
    // (no memory to describe them: this frame starts without history)
    const bool rtHistValid = rtPtHistoryValid_ && lightHistory.isOk();
    const u64 lightHistoryAddr = rtHistValid ? lightHistory.value() : 0ull;
    // A ReconstructionHook denoises itself: neither SVGF nor the DenoiserHook runs then
    const bool denoise = cfg->enableSvgf && reconstructionHook_ == nullptr;
    const bool useHookDenoiser = denoiserHook_ != nullptr && denoise;
    const bool useNativeSvgf = denoiserHook_ == nullptr && denoise;
    const bool svgfHistValid = rtHistValid && svgfHistoryValid_;
    const u32 maxRays = vp.width * vp.height;
    // 1D ray passes (bucket scatter, trace), 64 rays per group: one row would need maxRays / 64
    // groups along X (129 600 at 3840x2160) for a guaranteed maxComputeWorkGroupCount[0] of
    // 65 535. The dispatch is folded into rows: ray index = y * (wfGroupsX * 64) + x.
    u32 wfMaxGroupsX = device_->capabilities().maxComputeWorkGroupCount[0] > 0u
                           ? device_->capabilities().maxComputeWorkGroupCount[0]
                           : 65535u;
    if (maxWavefrontDispatchGroupsX_ > 0u) {
        wfMaxGroupsX = std::min(wfMaxGroupsX, maxWavefrontDispatchGroupsX_);
    }
    const u32 wfGroups = std::max(1u, (maxRays + 63u) / 64u);
    const u32 wfGroupsX = std::min(wfGroups, wfMaxGroupsX);
    const u32 wfGroupsY = (wfGroups + wfGroupsX - 1u) / wfGroupsX;
    // The sun is sampled by NEE when the light list holds a directional light (any index)
    const bool sunIsNeeLight = hasDirectionalLight(*fc.scene);

    rhi::TextureDesc guideDesc = hdrDesc;
    rhi::TextureDesc depthGuideDesc{};
    depthGuideDesc.extent = {vp.width, vp.height, 1u};
    depthGuideDesc.format = rhi::Format::R32_FLOAT;
    depthGuideDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;

    const auto rgAlbedo = rg.createTexture("PtAlbedoGuide", guideDesc);
    const auto rgNormRough = rg.createTexture("PtNormalRoughGuide", guideDesc);
    const auto rgLinDepth = rg.createTexture("PtLinearDepthGuide", depthGuideDesc);
    const auto rgEmission = rg.createTexture("PtEmissionGuide", guideDesc);
    const bool useRestirPt = fc.useRestirPt;
    graph::RgTextureHandle rgDirect{};
    if (!useRestirPt) {
        rgDirect = rg.createTexture("PtDirectRestirDi", hdrDesc);
    }
    // Frame data diffuse / specular split: diffuse share of the direct light, then the diffuse
    // and specular radiance written by ReSTIR GI (demodulated by the FrameGuides pass)
    const bool splitDiffSpec = hasAny(fc.frameDataMask, FrameDataMask::DiffuseSpecular);
    const auto rgDiffRad = fc.blackboard.frameData.diffuseRadiance;
    const auto rgSpecRad = fc.blackboard.frameData.specularRadiance;
    graph::RgTextureHandle rgDirectDiffuse{};
    if (splitDiffSpec) {
        rgDirectDiffuse = rg.createTexture("PtDirectDiffuseRestirDi", hdrDesc);
        fc.rgDirectDiffuse = rgDirectDiffuse;
    }
    fc.rgLinearDepthForHooks = rgLinDepth;
    fc.blackboard.gbufferNormals = rgNormRough;

    rhi::BufferDesc dummyBuf{};
    const auto rgSurfaces = rg.importBuffer("WfSurfaces", wfSurfacesBuf_, dummyBuf);
    const auto rgGiHash = rg.importBuffer("RestirGiSampleHash", restirGiSampleHashBuf_, dummyBuf);
    const auto rgGiDup = rg.importBuffer("RestirGiDuplication", restirGiDuplicationBuf_, dummyBuf);
    // Technique-specific buffers (only the selected technique's buffers are allocated)
    graph::RgBufferHandle rgRayQueue{};
    graph::RgBufferHandle rgSortedQueue{};
    graph::RgBufferHandle rgQueueCnt{};
    graph::RgBufferHandle rgBucketCnt{};
    graph::RgBufferHandle rgBucketOff{};
    graph::RgBufferHandle rgDiCur{};
    graph::RgBufferHandle rgDiOut{};
    graph::RgBufferHandle rgGiCur{};
    graph::RgBufferHandle rgGiOut{};
    graph::RgBufferHandle rgNeighbours{};
    graph::RgBufferHandle rgPtVertCur{};
    graph::RgBufferHandle rgPtVertPrev{};
    graph::RgBufferHandle rgPtTemporal{};
    graph::RgBufferHandle rgPtHistory{};
    graph::RgBufferHandle rgPtShift{};
    if (!useRestirPt) {
        rgRayQueue = rg.importBuffer("WfRayQueue", wfRayQueueBuf_, dummyBuf);
        rgSortedQueue = rg.importBuffer("WfSortedRayQueue", wfSortedRayQueueBuf_, dummyBuf);
        rgQueueCnt = rg.importBuffer("WfQueueCounter", wfQueueCounterBuf_, dummyBuf);
        rgBucketCnt = rg.importBuffer("WfBucketCounts", wfBucketCountsBuf_, dummyBuf);
        rgBucketOff = rg.importBuffer("WfBucketOffsets", wfBucketOffsetsBuf_, dummyBuf);
        rgDiCur = rg.importBuffer("RestirDiCur", restirDiCurBuf_, dummyBuf);
        rgDiOut = rg.importBuffer("RestirDiOut", restirDiHistoryBuf_[curSlot], dummyBuf);
        rgGiCur = rg.importBuffer("RestirGiCur", restirGiCurBuf_, dummyBuf);
        rgGiOut = rg.importBuffer("RestirGiOut", restirGiHistoryBuf_[curSlot], dummyBuf);
        rgNeighbours =
            rg.importBuffer("RestirSpatialNeighbours", restirSpatialNeighboursBuf_, dummyBuf);
    } else {
        rgPtVertCur = rg.importBuffer("RestirPtVerticesCur", ptVertexBuf_[curSlot], dummyBuf);
        rgPtVertPrev = rg.importBuffer("RestirPtVerticesPrev", ptVertexBuf_[prevSlot], dummyBuf);
        rgPtTemporal = rg.importBuffer("RestirPtTemporal", ptTemporalBuf_, dummyBuf);
        rgPtHistory = rg.importBuffer("RestirPtHistory", ptHistoryBuf_, dummyBuf);
        rgPtShift = rg.importBuffer("RestirPtShifted", ptShiftBuf_, dummyBuf);
    }

    rhi::TextureDesc momDesc{};
    momDesc.extent = {vp.width, vp.height, 1u};
    momDesc.format = rhi::Format::RGBA32_FLOAT;
    momDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;

    // Normal/depth history is written EVERY frame (by SVGF temporal or by the dedicated pass
    // below) because ReSTIR DI/GI temporal reuse needs it whatever the denoiser is.
    const auto rgSvgfNdCur =
        rg.importTexture("SvgfNormDepthCur", svgfNormalDepthHistory_[curSlot], momDesc,
                         rhi::TextureLayout::Undefined, rhi::TextureLayout::ShaderReadOnly);
    graph::RgTextureHandle rgSvgfNdPrev{};
    if (rtHistValid) {
        rgSvgfNdPrev = rg.importTexture(
            "SvgfNormDepthPrev", svgfNormalDepthHistory_[prevSlot], momDesc,
            rhi::TextureLayout::ShaderReadOnly, rhi::TextureLayout::ShaderReadOnly);
    }

    if (!useRestirPt) {
        // 1. Clear Wavefront counters & initial GI reservoir buffer
        rg.addPass(
            "WavefrontClearQueues", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.writeBuffer(rgQueueCnt, rhi::PipelineStage::Transfer,
                              rhi::AccessFlags::TransferWrite);
                b.writeBuffer(rgBucketCnt, rhi::PipelineStage::Transfer,
                              rhi::AccessFlags::TransferWrite);
            },
            [this](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                // No per-frame clear of the current GI reservoirs (~100 MB at 1080p): WavefrontPrimary
                // queues one item (real or null) per non-sky pixel and WavefrontTrace writes that
                // pixel's reservoir every frame; RestirGi never reads sky pixels' reservoirs.
                cmd.fillBuffer(wfQueueCounterBuf_, 0ull, 16ull, 0u);
                cmd.fillBuffer(wfBucketCountsBuf_, 0ull, 32ull * sizeof(u32), 0u);
            });
    }

    // 2. WavefrontPrimary: Visibility Buffer -> G-Buffer guides + compacted ray queue
    const auto& lights = fc.scene->lights();
    const bool hasAreaLights =
        std::any_of(lights.begin(), lights.end(), [](const scene::LightDesc& l) {
            return l.type == scene::LightType::AreaRect || l.type == scene::LightType::AreaSphere;
        });
    rg.addPass(
        "WavefrontPrimary", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(visOut.visBuffer, rhi::PipelineStage::ComputeShader);
            b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            b.writeBuffer(rgSurfaces, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
            if (!useRestirPt) {
                b.writeBuffer(rgRayQueue, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgQueueCnt, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgBucketCnt, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite);
            } else {
                b.writeBuffer(rgPtVertCur, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            }
            b.writeStorageTexture(rgAlbedo);
            b.writeStorageTexture(rgNormRough);
            b.writeStorageTexture(rgLinDepth);
            b.writeStorageTexture(rgMotion);
            b.writeStorageTexture(rgEmission);
        },
        [this, cfg, sceneBufs, vp, frameSlot, curSlot, useRestirPt, hasAreaLights,
         visH = visOut.visBuffer, rgAlbedo, rgNormRough, rgLinDepth, rgMotion,
         rgEmission](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            WavefrontPrimaryParamsGpu wp{};
            wp.cameraAddr = sceneBufs.cameraAddr;
            wp.meshesAddr = sceneBufs.meshesAddr;
            wp.instancesAddr = sceneBufs.instancesAddr;
            wp.visibleClustersAddr =
                device_->getBufferDeviceAddress(visPipeline_.visibleClustersBuffer());
            wp.materialsAddr = sceneBufs.materialsAddr;
            wp.skyAddr = sceneBufs.skyAddr;
            wp.lightsAddr = sceneBufs.lightsAddr;
            wp.lightCount = hasAreaLights ? sceneBufs.lightCount : 0u;
            wp.outSurfacesAddr = device_->getBufferDeviceAddress(wfSurfacesBuf_);
            if (!useRestirPt) {
                wp.outRayQueueAddr = device_->getBufferDeviceAddress(wfRayQueueBuf_);
                wp.outQueueCounterAddr = device_->getBufferDeviceAddress(wfQueueCounterBuf_);
                wp.outBucketCountsAddr = device_->getBufferDeviceAddress(wfBucketCountsBuf_);
            } else {
                wp.outPtVerticesAddr = device_->getBufferDeviceAddress(ptVertexBuf_[curSlot]);
            }
            wp.visBufferSampledIndex =
                device_->textureInfo(ctx.texture(visH)).value().bindlessSampledIndex;
            wp.outAlbedoStorageIndex =
                device_->textureInfo(ctx.texture(rgAlbedo)).value().bindlessStorageIndex;
            wp.outNormalRoughStorageIndex =
                device_->textureInfo(ctx.texture(rgNormRough)).value().bindlessStorageIndex;
            wp.outDepthStorageIndex =
                device_->textureInfo(ctx.texture(rgLinDepth)).value().bindlessStorageIndex;
            wp.outMotionStorageIndex =
                device_->textureInfo(ctx.texture(rgMotion)).value().bindlessStorageIndex;
            wp.outEmissionStorageIndex =
                device_->textureInfo(ctx.texture(rgEmission)).value().bindlessStorageIndex;
            wp.width = vp.width;
            wp.height = vp.height;
            wp.flags = (cfg->enableMultiScaleAtmosphere ? 1u : 0u) |
                       ((cfg->enableHardwareSer &&
                         device_->capabilities().hasShaderExecutionReordering)
                            ? 2u
                            : 0u) |
                       (useRestirPt ? 4u : 0u);

            (void)device_->uploadBuffer(wfPrimaryParamsBuf_[frameSlot], &wp, sizeof(wp));
            ResolvePushConstants push{
                device_->getBufferDeviceAddress(wfPrimaryParamsBuf_[frameSlot])};
            cmd.bindComputePipeline(wfPrimaryPipeline_);
            cmd.pushConstants(push);
            cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
        });

    if (!useRestirPt) {
        // 3. Wavefront Material Bucket Sort (prefix sum + coherent scatter, SER companion)
        // Scheduled on AsyncCompute to overlap with ReSTIR DI on Graphics!
        rg.addPass(
            "WavefrontMaterialSort_Prefix", asyncQueue,
            [&](graph::PassBuilder& b) {
                b.readBuffer(rgBucketCnt, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgBucketOff, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            },
            [this, maxRays, wfGroupsX, frameSlot](const graph::RenderGraphContext&,
                                                  rhi::CommandList& cmd) {
                WavefrontSortParamsGpu sp{};
                sp.inRaysAddr = device_->getBufferDeviceAddress(wfRayQueueBuf_);
                sp.outSortedRaysAddr = device_->getBufferDeviceAddress(wfSortedRayQueueBuf_);
                sp.queueCounterAddr = device_->getBufferDeviceAddress(wfQueueCounterBuf_);
                sp.bucketCountsAddr = device_->getBufferDeviceAddress(wfBucketCountsBuf_);
                sp.bucketOffsetsAddr = device_->getBufferDeviceAddress(wfBucketOffsetsBuf_);
                sp.maxRays = maxRays;
                sp.dispatchStride = wfGroupsX * 64u;
                (void)device_->uploadBuffer(wfSortParamsBuf_[frameSlot], &sp, sizeof(sp));
                ResolvePushConstants push{device_->getBufferDeviceAddress(wfSortParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(wfBucketPrefixPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch(1u, 1u, 1u);
            });

        rg.addPass(
            "WavefrontMaterialSort_Scatter", asyncQueue,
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
            [this, wfGroupsX, wfGroupsY, frameSlot](const graph::RenderGraphContext&,
                                                    rhi::CommandList& cmd) {
                ResolvePushConstants push{device_->getBufferDeviceAddress(wfSortParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(wfBucketScatterPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch(wfGroupsX, wfGroupsY, 1u);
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
            [this, cfg, sceneBufs, vp, curSlot, prevSlot, rtHistValid, lightHistoryAddr, frameSlot,
             rgMotion, rgDirect, rgDirectDiffuse](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                RestirDiParamsGpu dp{};
                dp.cameraAddr = sceneBufs.cameraAddr;
                dp.surfacesAddr = device_->getBufferDeviceAddress(wfSurfacesBuf_);
                dp.materialsAddr = sceneBufs.materialsAddr;
                dp.lightsAddr = sceneBufs.lightsAddr;
                dp.rtMeshesAddr = rtScene_->rtMeshesAddr();
                dp.rtInstancesAddr = rtScene_->rtInstancesAddr();
                dp.prevReservoirsAddr = device_->getBufferDeviceAddress(restirDiHistoryBuf_[prevSlot]);
                dp.curReservoirsAddr = device_->getBufferDeviceAddress(restirDiCurBuf_);
                dp.outReservoirsAddr = device_->getBufferDeviceAddress(restirDiHistoryBuf_[curSlot]);
                dp.spatialNeighboursAddr = device_->getBufferDeviceAddress(restirSpatialNeighboursBuf_);
                dp.lightHistoryAddr = lightHistoryAddr;
                dp.lightCount = sceneBufs.lightCount;
                dp.tlasIndex = rtScene_->tlasBindlessIndex();
                dp.motionSampledIndex =
                    device_->textureInfo(ctx.texture(rgMotion)).value().bindlessSampledIndex;
                dp.prevNormalDepthSampledIndex =
                    device_->textureInfo(svgfNormalDepthHistory_[prevSlot]).value().bindlessSampledIndex;
                dp.outDirectStorageIndex =
                    device_->textureInfo(ctx.texture(rgDirect)).value().bindlessStorageIndex;
                if (rgDirectDiffuse.valid()) {
                    dp.outDirectDiffuseStorageIndex =
                        device_->textureInfo(ctx.texture(rgDirectDiffuse)).value().bindlessStorageIndex;
                }
                dp.width = vp.width;
                dp.height = vp.height;
                dp.historyValid = rtHistValid ? 1u : 0u;
                dp.enableRestir = cfg->enableRestirDi ? 1u : 0u;

                (void)device_->uploadBuffer(restirDiParamsBuf_[frameSlot], &dp, sizeof(dp));
                ResolvePushConstants push{
                    device_->getBufferDeviceAddress(restirDiParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(restirDiInitialPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });

        // 4b. Compatibility-guided spatial neighbour selection (Junkins et al., HPG 2026), shared by
        // the DI and GI spatial reuse passes. Uses the DI parameters uploaded by RestirDi_Initial.
        rg.addPass(
            "Restir_SelectNeighbours", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readBuffer(rgSurfaces, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgNeighbours, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            },
            [this, vp, frameSlot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                ResolvePushConstants push{
                    device_->getBufferDeviceAddress(restirDiParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(restirSelectNeighboursPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });

        rg.addPass(
            "RestirDi_SpatioTemporal", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readBuffer(rgSurfaces, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.readBuffer(rgDiCur, rhi::PipelineStage::ComputeShader, rhi::AccessFlags::ShaderRead);
                b.readBuffer(rgNeighbours, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.readSampledTexture(rgMotion, rhi::PipelineStage::ComputeShader);
                if (rtHistValid) {
                    b.readSampledTexture(rgSvgfNdPrev, rhi::PipelineStage::ComputeShader);
                }
                b.writeBuffer(rgDiOut, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeStorageTexture(rgDirect);
                if (rgDirectDiffuse.valid()) {
                    b.writeStorageTexture(rgDirectDiffuse);
                }
            },
            [this, vp, frameSlot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                ResolvePushConstants push{
                    device_->getBufferDeviceAddress(restirDiParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(restirDiReusePipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });

        // 5. WavefrontTrace (compacted multi-bounce traversal -> initial ReSTIR GI reservoirs)
        // Runs on AsyncCompute concurrently with ReSTIR DI on Graphics!
        rg.addPass(
            "WavefrontTrace_OpenPBR", asyncQueue,
            [&](graph::PassBuilder& b) {
                b.readBuffer(rgSortedQueue, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.readBuffer(rgQueueCnt, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgGiCur, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            },
            [this, cfg, sceneBufs, maxRays, wfGroupsX, wfGroupsY, sunIsNeeLight,
             frameSlot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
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
                tp.maxBounces = std::max(1u, cfg->maxBounces);
                tp.flags = (cfg->enableMultiScaleAtmosphere ? 1u : 0u) |
                           (sunIsNeeLight ? 2u : 0u);
                tp.dispatchStride = wfGroupsX * 64u;
                tp.pathHookData = pathHookData_;

                (void)device_->uploadBuffer(wfTraceParamsBuf_[frameSlot], &tp, sizeof(tp));
                ResolvePushConstants push{device_->getBufferDeviceAddress(wfTraceParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(wfTracePipeline_);
                cmd.pushConstants(push);
                cmd.dispatch(wfGroupsX, wfGroupsY, 1u);
            });

        // 6. ReSTIR GI Spatio-Temporal Reuse + Final Radiance Combine
        rg.addPass(
            "RestirGi_SpatioTemporal", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readBuffer(rgSurfaces, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.readBuffer(rgGiCur, rhi::PipelineStage::ComputeShader, rhi::AccessFlags::ShaderRead);
                b.readBuffer(rgNeighbours, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.readSampledTexture(rgDirect, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgMotion, rhi::PipelineStage::ComputeShader);
                if (rtHistValid) {
                    b.readSampledTexture(rgSvgfNdPrev, rhi::PipelineStage::ComputeShader);
                    // Previous frame's duplication scores (overwritten by RestirGi_Duplication below)
                    b.readBuffer(rgGiDup, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                }
                b.writeBuffer(rgGiOut, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgGiHash, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeStorageTexture(rgHdrRaw);
                if (rgDirectDiffuse.valid()) {
                    b.readSampledTexture(rgDirectDiffuse, rhi::PipelineStage::ComputeShader);
                    b.writeStorageTexture(rgDiffRad);
                    b.writeStorageTexture(rgSpecRad);
                }
            },
            [this, cfg, sceneBufs, vp, curSlot, prevSlot, rtHistValid, lightHistoryAddr, frameSlot,
             rgDirect, rgMotion, rgHdrRaw, rgDirectDiffuse, rgDiffRad,
             rgSpecRad](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                RestirGiParamsGpu gp{};
                gp.cameraAddr = sceneBufs.cameraAddr;
                gp.surfacesAddr = device_->getBufferDeviceAddress(wfSurfacesBuf_);
                gp.materialsAddr = sceneBufs.materialsAddr;
                gp.rtMeshesAddr = rtScene_->rtMeshesAddr();
                gp.rtInstancesAddr = rtScene_->rtInstancesAddr();
                gp.prevGiReservoirsAddr =
                    device_->getBufferDeviceAddress(restirGiHistoryBuf_[prevSlot]);
                gp.curGiReservoirsAddr = device_->getBufferDeviceAddress(restirGiCurBuf_);
                gp.outGiReservoirsAddr = device_->getBufferDeviceAddress(restirGiHistoryBuf_[curSlot]);
                gp.sampleHashesAddr = device_->getBufferDeviceAddress(restirGiSampleHashBuf_);
                gp.duplicationScoresAddr = device_->getBufferDeviceAddress(restirGiDuplicationBuf_);
                gp.spatialNeighboursAddr = device_->getBufferDeviceAddress(restirSpatialNeighboursBuf_);
                gp.lightHistoryAddr = lightHistoryAddr;
                gp.lightsAddr = sceneBufs.lightsAddr;
                gp.lightCount = sceneBufs.lightCount;
                gp.tlasIndex = rtScene_->tlasBindlessIndex();
                gp.directSampledIndex =
                    device_->textureInfo(ctx.texture(rgDirect)).value().bindlessSampledIndex;
                gp.motionSampledIndex =
                    device_->textureInfo(ctx.texture(rgMotion)).value().bindlessSampledIndex;
                gp.prevNormalDepthSampledIndex =
                    device_->textureInfo(svgfNormalDepthHistory_[prevSlot]).value().bindlessSampledIndex;
                gp.outNoisyHdrStorageIndex =
                    device_->textureInfo(ctx.texture(rgHdrRaw)).value().bindlessStorageIndex;
                gp.width = vp.width;
                gp.height = vp.height;
                gp.historyValid = rtHistValid ? 1u : 0u;
                gp.enableRestirGi = cfg->enableRestirGi ? 1u : 0u;
                if (rgDirectDiffuse.valid()) {
                    gp.directDiffuseSampledIndex =
                        device_->textureInfo(ctx.texture(rgDirectDiffuse)).value().bindlessSampledIndex;
                    gp.outDiffuseStorageIndex =
                        device_->textureInfo(ctx.texture(rgDiffRad)).value().bindlessStorageIndex;
                    gp.outSpecularStorageIndex =
                        device_->textureInfo(ctx.texture(rgSpecRad)).value().bindlessStorageIndex;
                }

                (void)device_->uploadBuffer(restirGiParamsBuf_[frameSlot], &gp, sizeof(gp));
                ResolvePushConstants push{
                    device_->getBufferDeviceAddress(restirGiParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(restirGiReusePipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });

        // 6b. Duplication map (ReSTIR PT Enhanced, Lin et al. 2026, Section 5): per pixel, the share
        // of the 17x17 neighbourhood holding the same GI sample; the next frame's temporal reuse
        // lowers its confidence cap where samples are duplicated (correlation traded for some bias).
        rg.addPass(
            "RestirGi_Duplication", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readBuffer(rgGiHash, rhi::PipelineStage::ComputeShader, rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgGiDup, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            },
            [this, vp, frameSlot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                ResolvePushConstants push{
                    device_->getBufferDeviceAddress(restirGiParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(restirGiDuplicationPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 15u) / 16u, (vp.height + 15u) / 16u, 1u);
            });
    } else {
        // ReSTIR PT Enhanced (RestirPt.slang): initial path trees + temporal reuse, paired
        // spatial reuse (shift pre-pass, then resampling) and the duplication map of the stored
        // paths. One parameter block per frame slot, shared by the three passes.
        const bool ptTemporal = cfg->enableRestirPtTemporal;
        const bool ptSpatial = cfg->enableRestirPtSpatial;
        // The stored paths name their reconnection vertex by TLAS instance index. Once RtScene
        // re-numbered its instances (one removed, a mesh that lost or gained its BLAS), an index
        // of the previous frame names another instance: drop the reservoir history.
        const u64 rtIndexVersion = rtScene_->instanceIndexVersion();
        const bool ptHistValid = rtHistValid && rtIndexVersion == restirPtInstanceIndexVersion_;
        restirPtInstanceIndexVersion_ = rtIndexVersion;
        RestirPtParamsGpu pp{};
        pp.cameraAddr = sceneBufs.cameraAddr;
        pp.materialsAddr = sceneBufs.materialsAddr;
        pp.lightsAddr = sceneBufs.lightsAddr;
        pp.skyAddr = sceneBufs.skyAddr;
        pp.rtMeshesAddr = rtScene_->rtMeshesAddr();
        pp.rtInstancesAddr = rtScene_->rtInstancesAddr();
        pp.curVerticesAddr = device_->getBufferDeviceAddress(ptVertexBuf_[curSlot]);
        pp.prevVerticesAddr = device_->getBufferDeviceAddress(ptVertexBuf_[prevSlot]);
        pp.surfacesAddr = device_->getBufferDeviceAddress(wfSurfacesBuf_);
        pp.historyAddr = device_->getBufferDeviceAddress(ptHistoryBuf_);
        pp.temporalAddr = device_->getBufferDeviceAddress(ptTemporalBuf_);
        pp.shiftedAddr = device_->getBufferDeviceAddress(ptShiftBuf_);
        pp.pairingAddr = device_->getBufferDeviceAddress(ptPairingBuf_);
        pp.sampleHashesAddr = device_->getBufferDeviceAddress(restirGiSampleHashBuf_);
        pp.duplicationScoresAddr = device_->getBufferDeviceAddress(restirGiDuplicationBuf_);
        pp.lightHistoryAddr = lightHistoryAddr;
        pp.lightCount = sceneBufs.lightCount;
        pp.tlasIndex = rtScene_->tlasBindlessIndex();
        pp.width = vp.width;
        pp.height = vp.height;
        pp.maxBounces = std::max(1u, cfg->maxBounces);
        pp.flags = (cfg->enableMultiScaleAtmosphere ? 1u : 0u) | (ptHistValid ? 2u : 0u) |
                   (ptTemporal ? 4u : 0u) | (ptSpatial ? 8u : 0u) |
                   (cfg->restirPtDuplicationCap ? 16u : 0u);
        pp.rtInstanceCount = rtScene_->stats().instanceCount;
        pp.frameIndex = fc.camGpu.frameIndex;
        pp.risNeeCandidates = std::clamp(cfg->restirPtNeeCandidates, 1u, 64u);
        pp.fireflyClamp = cfg->restirPtFireflyClamp > 0.0f ? cfg->restirPtFireflyClamp : 3.0e38f;
        // Pairing textures: a new random flip / mirror / transpose / offset every frame (the
        // textures are self-inverse, so reusing one unchanged would pair the same pixels again)
        u64 pairingRng = (static_cast<u64>(fc.camGpu.frameIndex) + 1ull) * 0x9E3779B97F4A7C15ull;
        auto nextPairingRandom = [&pairingRng]() {
            pairingRng += 0x9E3779B97F4A7C15ull;
            u64 z = pairingRng;
            z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
            return static_cast<u32>((z ^ (z >> 31u)) >> 16u);
        };
        for (u32 t = 0u; t < 3u; ++t) {
            const u32 size = ptPairingSize_[t];
            const u32 ox = nextPairingRandom() % size;
            const u32 oy = nextPairingRandom() % size;
            pp.pairingTex[t * 4u + 0u] = size;
            pp.pairingTex[t * 4u + 1u] = ptPairingBase_[t];
            pp.pairingTex[t * 4u + 2u] = nextPairingRandom() & 7u;
            pp.pairingTex[t * 4u + 3u] = ox | (oy << 16u);
        }

        rg.addPass(
            "RestirPt_InitialTemporal", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readBuffer(rgPtVertCur, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                if (ptHistValid && ptTemporal) {
                    b.readBuffer(rgPtVertPrev, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.readBuffer(rgPtHistory, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    // Previous frame's duplication scores (overwritten by RestirPt_Duplication)
                    b.readBuffer(rgGiDup, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                }
                b.writeBuffer(rgPtTemporal, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            },
            [this, pp, vp, frameSlot, rgHdrRaw](const graph::RenderGraphContext& ctx,
                                               rhi::CommandList& cmd) mutable {
                pp.outHdrStorageIndex =
                    device_->textureInfo(ctx.texture(rgHdrRaw)).value().bindlessStorageIndex;
                (void)device_->uploadBuffer(restirPtParamsBuf_[frameSlot], &pp, sizeof(pp));
                ResolvePushConstants push{
                    device_->getBufferDeviceAddress(restirPtParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(restirPtInitialPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });

        if (ptSpatial) {
            rg.addPass(
                "RestirPt_SpatialShift", rhi::QueueType::Graphics,
                [&](graph::PassBuilder& b) {
                    b.readBuffer(rgPtVertCur, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.readBuffer(rgPtTemporal, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.writeBuffer(rgPtShift, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                },
                [this, vp, frameSlot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                    ResolvePushConstants push{
                        device_->getBufferDeviceAddress(restirPtParamsBuf_[frameSlot])};
                    cmd.bindComputePipeline(restirPtShiftPipeline_);
                    cmd.pushConstants(push);
                    cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
                });
        }

        rg.addPass(
            "RestirPt_SpatialResample", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readBuffer(rgSurfaces, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.readBuffer(rgPtVertCur, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.readBuffer(rgPtTemporal, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                if (ptSpatial) {
                    b.readBuffer(rgPtShift, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                }
                b.writeBuffer(rgPtHistory, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgGiHash, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeStorageTexture(rgHdrRaw);
            },
            [this, vp, frameSlot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                ResolvePushConstants push{
                    device_->getBufferDeviceAddress(restirPtParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(restirPtResamplePipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });

        // Duplication map of the stored paths (shared shader with ReSTIR GI, Section 5)
        rg.addPass(
            "RestirPt_Duplication", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readBuffer(rgGiHash, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgGiDup, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            },
            [this, vp, frameSlot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                RestirGiParamsGpu gp{};
                gp.sampleHashesAddr = device_->getBufferDeviceAddress(restirGiSampleHashBuf_);
                gp.duplicationScoresAddr = device_->getBufferDeviceAddress(restirGiDuplicationBuf_);
                gp.width = vp.width;
                gp.height = vp.height;
                (void)device_->uploadBuffer(restirGiParamsBuf_[frameSlot], &gp, sizeof(gp));
                ResolvePushConstants push{
                    device_->getBufferDeviceAddress(restirGiParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(restirGiDuplicationPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 15u) / 16u, (vp.height + 15u) / 16u, 1u);
            });
    }

    // SVGF temporal pass (native denoiser) or normal/depth-history-only variant (any other
    // denoiser configuration): same shader entry; with historyValid = 0 it only demodulates and
    // writes the normal/depth history (color/moments go to throw-away transients).
    auto addSvgfTemporal = [&](const char* passName, graph::RgTextureHandle outColor,
                               graph::RgTextureHandle outMoments, bool useHistory,
                               graph::RgTextureHandle prevColor,
                               graph::RgTextureHandle prevMoments) {
        rg.addPass(
            passName, asyncQueue,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgHdrRaw, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgAlbedo, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgNormRough, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgLinDepth, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgMotion, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgEmission, rhi::PipelineStage::ComputeShader);
                if (useHistory) {
                    b.readSampledTexture(prevColor, rhi::PipelineStage::ComputeShader);
                    b.readSampledTexture(prevMoments, rhi::PipelineStage::ComputeShader);
                    b.readSampledTexture(rgSvgfNdPrev, rhi::PipelineStage::ComputeShader);
                }
                b.writeStorageTexture(outColor);
                b.writeStorageTexture(outMoments);
                b.writeStorageTexture(rgSvgfNdCur);
            },
            [this, vp, prevSlot, useHistory, rgHdrRaw, rgAlbedo, rgNormRough, rgLinDepth,
             rgMotion, rgEmission, outColor, outMoments,
             rgSvgfNdCur](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                auto sampled = [&](graph::RgTextureHandle h) {
                    return device_->textureInfo(ctx.texture(h)).value().bindlessSampledIndex;
                };
                auto storage = [&](graph::RgTextureHandle h) {
                    return device_->textureInfo(ctx.texture(h)).value().bindlessStorageIndex;
                };
                SvgfTemporalPushGpu sp{};
                sp.noisyHdrSampledIndex = sampled(rgHdrRaw);
                sp.albedoSampledIndex = sampled(rgAlbedo);
                sp.normalRoughSampledIndex = sampled(rgNormRough);
                sp.depthSampledIndex = sampled(rgLinDepth);
                sp.motionSampledIndex = sampled(rgMotion);
                sp.emissionSampledIndex = sampled(rgEmission);
                sp.prevColorSampledIndex =
                    device_->textureInfo(svgfColorHistory_[prevSlot]).value().bindlessSampledIndex;
                sp.prevMomentsSampledIndex =
                    device_->textureInfo(svgfMomentsHistory_[prevSlot]).value().bindlessSampledIndex;
                sp.prevNormalDepthSampledIndex = device_->textureInfo(svgfNormalDepthHistory_[prevSlot])
                                                     .value()
                                                     .bindlessSampledIndex;
                sp.samplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
                sp.outColorStorageIndex = storage(outColor);
                sp.outMomentsStorageIndex = storage(outMoments);
                sp.outNormalDepthStorageIndex = storage(rgSvgfNdCur);
                sp.width = vp.width;
                sp.height = vp.height;
                sp.historyValid = useHistory ? 1u : 0u;
                cmd.bindComputePipeline(svgfTemporalPipeline_);
                cmd.pushConstants(sp);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });
    };

    // 7. Denoiser Stage: Custom DenoiserHook (NRD/OIDN) OR Native SVGF (Temporal + 3x À-Trous)
    if (useNativeSvgf) {
        const auto rgSvgfColCur =
            rg.importTexture("SvgfColorCur", svgfColorHistory_[curSlot], hdrDesc,
                             rhi::TextureLayout::Undefined, rhi::TextureLayout::ShaderReadOnly);
        const auto rgSvgfMomCur =
            rg.importTexture("SvgfMomentsCur", svgfMomentsHistory_[curSlot], momDesc,
                             rhi::TextureLayout::Undefined, rhi::TextureLayout::ShaderReadOnly);
        graph::RgTextureHandle rgSvgfColPrev{};
        graph::RgTextureHandle rgSvgfMomPrev{};
        if (svgfHistValid) {
            rgSvgfColPrev = rg.importTexture(
                "SvgfColorPrev", svgfColorHistory_[prevSlot], hdrDesc,
                rhi::TextureLayout::ShaderReadOnly, rhi::TextureLayout::ShaderReadOnly);
            rgSvgfMomPrev = rg.importTexture(
                "SvgfMomentsPrev", svgfMomentsHistory_[prevSlot], momDesc,
                rhi::TextureLayout::ShaderReadOnly, rhi::TextureLayout::ShaderReadOnly);
        }
        const auto rgAtrousA = rg.createTexture("SvgfAtrousA", hdrDesc);
        const auto rgAtrousB = rg.createTexture("SvgfAtrousB", hdrDesc);
        const auto rgSvgfOut = rg.createTexture("SvgfDenoisedHdr", hdrDesc);

        addSvgfTemporal("SVGF_TemporalMoments", rgSvgfColCur, rgSvgfMomCur, svgfHistValid,
                        rgSvgfColPrev, rgSvgfMomPrev);

        const bool dbgVar = (cfg->debugView == debug::DebugViewMode::Variance);
        auto addAtrousStep = [&](const char* passName, graph::RgTextureHandle srcH,
                                 graph::RgTextureHandle dstH, u32 stepSize, bool isFinal) {
            rg.addPass(
                passName, asyncQueue,
                [&](graph::PassBuilder& b) {
                    b.readSampledTexture(srcH, rhi::PipelineStage::ComputeShader);
                    b.readSampledTexture(rgAlbedo, rhi::PipelineStage::ComputeShader);
                    b.readSampledTexture(rgNormRough, rhi::PipelineStage::ComputeShader);
                    b.readSampledTexture(rgLinDepth, rhi::PipelineStage::ComputeShader);
                    b.readSampledTexture(rgEmission, rhi::PipelineStage::ComputeShader);
                    b.writeStorageTexture(dstH);
                },
                [this, vp, srcH, dstH, rgAlbedo, rgNormRough, rgLinDepth, rgEmission, stepSize,
                 isFinal, dbgVar](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                    auto sampled = [&](graph::RgTextureHandle h) {
                        return device_->textureInfo(ctx.texture(h)).value().bindlessSampledIndex;
                    };
                    SvgfAtrousPushGpu ap{};
                    ap.srcColorVarSampledIndex = sampled(srcH);
                    ap.albedoSampledIndex = sampled(rgAlbedo);
                    ap.normalRoughSampledIndex = sampled(rgNormRough);
                    ap.depthSampledIndex = sampled(rgLinDepth);
                    ap.emissionSampledIndex = sampled(rgEmission);
                    ap.outColorVarStorageIndex =
                        device_->textureInfo(ctx.texture(dstH)).value().bindlessStorageIndex;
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
        fc.rgDenoisedOverride = rgSvgfOut;
        fc.svgfWritten = true;
    } else {
        // DenoiserHook or no denoiser: still produce this frame's normal/depth history
        const auto rgScratchColor = rg.createTexture("RtPtNdHistScratchColor", hdrDesc);
        const auto rgScratchMoments = rg.createTexture("RtPtNdHistScratchMoments", momDesc);
        addSvgfTemporal("RtPt_NormalDepthHistory", rgScratchColor, rgScratchMoments, false, {},
                        {});
        if (useHookDenoiser) {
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
            dIn.frameIndex = fc.camera->frameIndex();
            // The hook's own history is only continuous when this same hook ran in the previous
            // frame (not after SVGF / no denoiser / a reconstruction hook / another hook)
            dIn.resetHistory = !rtHistValid || denoiserHistoryHook_ != denoiserHook_;
            fc.usedDenoiserHook = true;
            fc.denoiserHook = denoiserHook_;
            Status st = denoiserHook_->addDenoisePasses(rg, dIn);
            if (!st.isOk()) {
                return st;
            }
            fc.rgDenoisedOverride = rgHookOut;
        }
    }
    fc.rtPtWritten = true;
    return Status::ok();
}

// ---------------------------------------------------------------------------------------------
// MODE 2 — Hybrid: VisibilityBuffer primary + RayQuery soft shadows & reflections/GI (+DDGI/WBOIT)
// ---------------------------------------------------------------------------------------------
Status Renderer::recordHybridLighting(FrameContext& fc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.recordHybridLighting");
    const auto rgOpaqueHdr =
        fc.useWboit ? fc.rg.createTexture("HdrOpaqueBeforeWboit", fc.hdrDesc) : fc.rgHdrRaw;
    if (fc.lightOpaque) {
        addHybridLightingPass(fc, rgOpaqueHdr);
    } else {
        addSkyMotionPass(fc, rgOpaqueHdr);
    }
    Status st = dispatchOpaqueLighting(fc, rgOpaqueHdr);
    if (st.isOk() && fc.useWboit) {
        addWboitPasses(fc, rgOpaqueHdr, fc.rgHdrRaw, "WboitAccum_Hybrid", "WboitRevealage_Hybrid");
    }
    return st;
}

void Renderer::addSkyMotionPass(FrameContext& fc, graph::RgTextureHandle opaqueHdr) {
    fc.rg.addPass(
        "VisibilitySkyMotion", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(fc.visOut.visBuffer, rhi::PipelineStage::ComputeShader);
            b.readBuffer(fc.visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            b.writeStorageTexture(opaqueHdr);
            b.writeStorageTexture(fc.rgMotion);
        },
        [this, cfg = &fc.settings, sceneBufs = fc.sceneBufs, vp = fc.vp, frameSlot = fc.frameSlot,
         visH = fc.visOut.visBuffer, opaqueHdr,
         rgMotion = fc.rgMotion](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            ResolveScenePointers rp{};
            rp.cameraAddr = sceneBufs.cameraAddr;
            rp.meshesAddr = sceneBufs.meshesAddr;
            rp.instancesAddr = sceneBufs.instancesAddr;
            rp.visibleClustersAddr =
                device_->getBufferDeviceAddress(visPipeline_.visibleClustersBuffer());
            rp.skyAddr = sceneBufs.skyAddr;
            rp.visBufferSampledIndex =
                device_->textureInfo(ctx.texture(visH)).value().bindlessSampledIndex;
            rp.outHdrStorageIndex =
                device_->textureInfo(ctx.texture(opaqueHdr)).value().bindlessStorageIndex;
            rp.outMotionStorageIndex =
                device_->textureInfo(ctx.texture(rgMotion)).value().bindlessStorageIndex;
            rp.width = vp.width;
            rp.height = vp.height;
            rp.flags = (cfg->enableMultiScaleAtmosphere ? 4u : 0u) |
                       (cfg->enableVolumetricClouds ? 8u : 0u);
            rp.cloudCoverage = cfg->cloudCoverage;
            (void)device_->uploadBuffer(resolveParamsBuf_[frameSlot], &rp, sizeof(rp));
            const u64 paramsAddr = device_->getBufferDeviceAddress(resolveParamsBuf_[frameSlot]);
            ResolvePushConstants push{paramsAddr};
            cmd.bindComputePipeline(skyMotionPipeline_);
            cmd.pushConstants(push);
            cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
        });
}

Status Renderer::dispatchOpaqueLighting(FrameContext& fc, graph::RgTextureHandle opaqueHdr) {
    fc.blackboard.hdrColorTarget = opaqueHdr;
    Status st = dispatchExtensions(RenderStage::OpaqueLighting, fc.rg, fc.blackboard,
                                   fc.extensionInvocations);
    fc.blackboard.hdrColorTarget = fc.rgHdrRaw;
    return st;
}

void Renderer::addHybridLightingPass(FrameContext& fc, graph::RgTextureHandle rgHybridHdrOut) {
    graph::RenderGraph& rg = fc.rg;
    const RenderSettings* cfg = &fc.settings;
    const Extent2D vp = fc.vp;
    const u32 frameSlot = fc.frameSlot;
    const auto sceneBufs = fc.sceneBufs;
    const bool activeDdgi = fc.activeDdgi;
    const GpuDdgiVolume ddgiVol = fc.ddgiVol;
    const auto rgDdgiIrr = fc.rgDdgiIrr;
    const auto rgDdgiVis = fc.rgDdgiVis;
    const auto rgMotion = fc.rgMotion;

    rg.addPass(
        "HybridLighting_RayQuery_OpenPBR", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(fc.visOut.visBuffer, rhi::PipelineStage::ComputeShader);
            b.readBuffer(fc.visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            if (activeDdgi) {
                b.readSampledTexture(rgDdgiIrr, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgDdgiVis, rhi::PipelineStage::ComputeShader);
            }
            b.writeStorageTexture(rgHybridHdrOut);
            b.writeStorageTexture(rgMotion);
        },
        [this, cfg, sceneBufs, vp, frameSlot, activeDdgi, ddgiVol, visH = fc.visOut.visBuffer,
         rgHybridHdrOut, rgMotion, sunIsNeeLight = hasDirectionalLight(*fc.scene)](
            const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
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
            hp.ddgiVolume = activeDdgi ? ddgiVol : GpuDdgiVolume{};
            hp.lightCount = sceneBufs.lightCount;
            hp.tlasIndex = rtScene_->tlasBindlessIndex();
            hp.visBufferSampledIndex =
                device_->textureInfo(ctx.texture(visH)).value().bindlessSampledIndex;
            hp.outHdrStorageIndex =
                device_->textureInfo(ctx.texture(rgHybridHdrOut)).value().bindlessStorageIndex;
            hp.outMotionStorageIndex =
                device_->textureInfo(ctx.texture(rgMotion)).value().bindlessStorageIndex;
            hp.width = vp.width;
            hp.height = vp.height;
            hp.flags = (cfg->enableMultiScaleAtmosphere ? 1u : 0u) |
                       (cfg->enableVolumetricClouds ? 2u : 0u) | (sunIsNeeLight ? 4u : 0u);
            hp.cloudCoverage = cfg->cloudCoverage;

            (void)device_->uploadBuffer(hybridParamsBuf_[frameSlot], &hp, sizeof(hp));
            ResolvePushConstants push{device_->getBufferDeviceAddress(hybridParamsBuf_[frameSlot])};
            cmd.bindComputePipeline(hybridPipeline_);
            cmd.pushConstants(push);
            cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
        });
}

// McGuire & Bavoil (2013) WBOIT: accumulation over every visible cluster (translucent
// fragments only, opaque depth test) + composite onto `opaqueHdr` into `outHdr`.
void Renderer::addWboitPasses(FrameContext& fc, graph::RgTextureHandle opaqueHdr,
                              graph::RgTextureHandle outHdr, const char* accumName,
                              const char* revealName) {
    graph::RenderGraph& rg = fc.rg;
    const RenderSettings* cfg = &fc.settings;
    const Extent2D vp = fc.vp;
    const u32 frameSlot = fc.frameSlot;
    const auto sceneBufs = fc.sceneBufs;
    const VisibilityPassOutputs& visOut = fc.visOut;

    rhi::TextureDesc accumDesc{};
    accumDesc.extent = {vp.width, vp.height, 1u};
    accumDesc.format = rhi::Format::RGBA32_FLOAT;
    accumDesc.usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Sampled;
    const auto rgWboitAccum = rg.createTexture(accumName, accumDesc);

    rhi::TextureDesc revealDesc{};
    revealDesc.extent = {vp.width, vp.height, 1u};
    revealDesc.format = rhi::Format::R16_FLOAT;
    revealDesc.usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Sampled;
    const auto rgWboitReveal = rg.createTexture(revealName, revealDesc);

    // After the two-pass Hi-Z re-test, so with the clusters it rescued
    const auto draws = visPipeline_.addTranslucentDraws(rg, *fc.scene, visOut);

    rg.addPass(
        "WBOIT_Accumulate", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::VertexShader,
                         rhi::AccessFlags::ShaderRead);
            b.readBuffer(draws.counts, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            b.readBuffer(draws.draws, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            b.readTexture(visOut.depthBuffer,
                          rhi::PipelineStage::EarlyFragmentTests |
                              rhi::PipelineStage::LateFragmentTests,
                          rhi::AccessFlags::DepthStencilRead,
                          rhi::TextureLayout::DepthStencilReadOnly);
            if (fc.readShadingInputs) {
                fc.readShadingInputs(b, rhi::PipelineStage::FragmentShader);
            }
            b.writeColorAttachment(rgWboitAccum);
            b.writeColorAttachment(rgWboitReveal);
        },
        [this, cfg, sceneBufs, vp, frameSlot, draws, depthH = visOut.depthBuffer, rgWboitAccum,
         rgWboitReveal, shadingParams = fc.shadingParams](const graph::RenderGraphContext& ctx,
                                                          rhi::CommandList& cmd) {
            const u64 paramsAddr = device_->getBufferDeviceAddress(wboitParamsBuf_[frameSlot]);
            WboitUploadGpu upload{};
            WboitAccumParamsGpu& wp = upload.params;
            if (shadingParams) {
                upload.shading = shadingParams(ctx);
                wp.shadingAddr = paramsAddr + offsetof(WboitUploadGpu, shading);
            }
            wp.cameraAddr = sceneBufs.cameraAddr;
            wp.meshesAddr = sceneBufs.meshesAddr;
            wp.instancesAddr = sceneBufs.instancesAddr;
            wp.visibleClustersAddr =
                device_->getBufferDeviceAddress(visPipeline_.visibleClustersBuffer());
            wp.materialsAddr = sceneBufs.materialsAddr;
            wp.lightsAddr = sceneBufs.lightsAddr;
            wp.skyAddr = sceneBufs.skyAddr;
            wp.lightCount = sceneBufs.lightCount;
            wp.width = vp.width;
            wp.height = vp.height;
            wp.flags = (cfg->enableMultiScaleAtmosphere ? 1u : 0u) |
                       (cfg->enableVolumetricClouds ? 2u : 0u);
            wp.depthWeightScale = cfg->wboitDepthWeightScale;
            wp.cloudCoverage = cfg->cloudCoverage;
            (void)device_->uploadBuffer(wboitParamsBuf_[frameSlot], &upload, sizeof(upload));

            rhi::RenderingAttachment attAccum{};
            attAccum.texture = ctx.texture(rgWboitAccum);
            attAccum.layout = rhi::TextureLayout::ColorAttachment;
            attAccum.loadOp = rhi::LoadOp::Clear;
            attAccum.storeOp = rhi::StoreOp::Store;
            attAccum.clearColor = {{0.0f, 0.0f, 0.0f, 0.0f}};

            rhi::RenderingAttachment attReveal{};
            attReveal.texture = ctx.texture(rgWboitReveal);
            attReveal.layout = rhi::TextureLayout::ColorAttachment;
            attReveal.loadOp = rhi::LoadOp::Clear;
            attReveal.storeOp = rhi::StoreOp::Store;
            attReveal.clearColor = {{1.0f, 1.0f, 1.0f, 1.0f}};

            rhi::RenderingAttachment depthAtt{};
            depthAtt.texture = ctx.texture(depthH);
            depthAtt.layout = rhi::TextureLayout::DepthStencilReadOnly;
            depthAtt.loadOp = rhi::LoadOp::Load;
            depthAtt.storeOp = rhi::StoreOp::Store;

            rhi::RenderingInfo ri{};
            ri.renderArea = {{0, 0}, vp};
            ri.colorAttachments = {attAccum, attReveal};
            ri.hasDepthAttachment = true;
            ri.depthAttachment = depthAtt;

            cmd.beginRendering(ri);
            cmd.setViewport(Viewport{0.0f, 0.0f, static_cast<f32>(vp.width),
                                     static_cast<f32>(vp.height), 0.0f, 1.0f});
            cmd.setScissor(Rect2D{{0, 0}, vp});
            cmd.bindGraphicsPipeline(wboitAccumPipeline_);
            ResolvePushConstants push{paramsAddr};
            cmd.pushConstants(push);
            cmd.drawIndirectCount(ctx.buffer(draws.draws), 0ull, ctx.buffer(draws.counts), 0ull,
                                  visPipeline_.maxClusters(), 16u);
            cmd.endRendering();
        });

    rg.addPass(
        "WBOIT_Composite", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(opaqueHdr, rhi::PipelineStage::ComputeShader);
            b.readSampledTexture(rgWboitAccum, rhi::PipelineStage::ComputeShader);
            b.readSampledTexture(rgWboitReveal, rhi::PipelineStage::ComputeShader);
            b.writeStorageTexture(outHdr);
        },
        [this, vp, opaqueHdr, rgWboitAccum, rgWboitReveal,
         outHdr](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            WboitCompositePushGpu cp{};
            cp.opaqueHdrSampledIndex =
                device_->textureInfo(ctx.texture(opaqueHdr)).value().bindlessSampledIndex;
            cp.accumSampledIndex =
                device_->textureInfo(ctx.texture(rgWboitAccum)).value().bindlessSampledIndex;
            cp.revealageSampledIndex =
                device_->textureInfo(ctx.texture(rgWboitReveal)).value().bindlessSampledIndex;
            cp.outHdrStorageIndex =
                device_->textureInfo(ctx.texture(outHdr)).value().bindlessStorageIndex;
            cp.width = vp.width;
            cp.height = vp.height;
            cmd.bindComputePipeline(wboitCompositePipeline_);
            cmd.pushConstants(cp);
            cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
        });
}

// ---------------------------------------------------------------------------------------------
// MODE 1 — Pure Raster: VSM OR 4-Cascade CSM + local shadows + GTAO + clustered lights + resolve
// ---------------------------------------------------------------------------------------------
// Compute passes that list the clusters of each shadow map of the frame (ShadowCasters.slang):
// those of the scene, then those of the massive batches, which the virtual shadow map reads too.
void Renderer::recordClusterLods(FrameContext& fc, bool finestLevel) {
    const scene::GpuSceneBuffers& sb = fc.sceneBufs;
    if (sb.lodChunkCount == 0u) {
        return; // the list is the CPU's
    }
    // ClusterLodPush (ClusterLod.slang)
    struct Push {
        u64 meshesAddr;
        u64 instancesAddr;
        u64 chunksAddr;
        u64 cpuTasksAddr;
        u64 outTasksAddr;
        u32 chunkCount;
        u32 groupStride;
        u32 capacity;
        f32 errorScale;
    };
    static_assert(sizeof(Push) == 56u);
    const u32 limit = device_->capabilities().maxComputeWorkGroupCount[0];
    const u32 groups = std::min(sb.lodChunkCount, limit > 0u ? limit : 65535u);
    // Rays meet the finest level: starting from a coarser surface, they would hit it from inside. No
    // error is small enough then, which leaves the finest level.
    const f32 errorScale = finestLevel ? 1.0e30f : sb.lodErrorScale;
    const Push push{sb.meshesAddr,  sb.instancesAddr,    sb.lodChunksAddr, sb.lodCpuTasksAddr,
                    sb.clusterTasksAddr, sb.lodChunkCount, groups, sb.totalClusterTasks,
                    errorScale};
    rhi::BufferDesc dummy{};
    fc.rgClusterTasks = fc.rg.importBuffer("ClusterLodTasks", fc.scene->clusterTasksBuffer(), dummy);
    fc.rg.addPass(
        "ClusterLod", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.writeBuffer(fc.rgClusterTasks,
                          rhi::PipelineStage::Transfer | rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::TransferWrite | rhi::AccessFlags::ShaderRead |
                              rhi::AccessFlags::ShaderWrite);
        },
        [this, push, groups, rgTasks = fc.rgClusterTasks](const graph::RenderGraphContext& ctx,
                                                          rhi::CommandList& cmd) {
            cmd.fillBuffer(ctx.buffer(rgTasks), 0ull, 16ull, 0u); // the count
            rhi::BarrierBatch cleared{};
            cleared.memoryBarriers.push_back(rhi::MemoryBarrierDesc{
                rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
                rhi::PipelineStage::ComputeShader,
                rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite});
            cmd.pipelineBarrier(cleared);
            cmd.bindComputePipeline(clusterLodPipeline_);
            cmd.pushConstants(push);
            cmd.dispatch(groups, 1u, 1u);
        });
}

void Renderer::recordShadowCasters(FrameContext& fc) {
    const auto sceneBufs = fc.sceneBufs;
    const bool sun = fc.settings.enableShadows && fc.sunShadows;
    fc.shadowDrawnViews = (sun && !fc.useVsm ? 0xFu : 0u) |
                          (((1u << fc.localShadowCount) - 1u) << kFirstLocalShadowView);
    fc.testCutouts = shadowTestedPipeline_.valid() && fc.scene->hasTexturedCutouts();
    const bool massive = fc.settings.massiveShadowCascades > 0u &&
                         sceneBufs.maxMassiveVisibleInstances > 0u && fc.visibilityRecorded &&
                         visPipeline_.drawsMassiveInstances() && shadowCullPipeline_.valid() &&
                         massiveShadowPipeline_.valid() && (sun || fc.localShadowCount > 0u);
    fc.massiveCascades = massive && sun ? std::min(fc.settings.massiveShadowCascades, 4u) : 0u;
    if (fc.shadowDrawnViews == 0u && !massive) {
        return;
    }

    graph::RenderGraph& rg = fc.rg;
    auto gpuBuffer = [&rg](const char* name, u64 size, rhi::BufferUsage more) {
        rhi::BufferDesc d{};
        d.size = std::max<u64>(16ull, size);
        d.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress | more;
        d.memory = rhi::MemoryUsage::GpuOnly;
        d.registerBindless = false;
        d.debugName = name;
        return rg.createBuffer(name, d);
    };
    const u32 taskCount = sceneBufs.totalClusterTasks;
    const u32 maxMassiveTasks = massive ? visPipeline_.maxClusters() : 0u;
    const u32 listStride = taskCount + maxMassiveTasks;
    const bool lists = shadowCullPipeline_.valid() && fc.shadowDrawnViews != 0u && listStride > 0u;
    if (lists) {
        const u32 regions = static_cast<u32>(std::popcount(fc.shadowDrawnViews));
        fc.rgShadowList = gpuBuffer("ShadowCasterLists", u64{listStride} * regions * 4ull, {});
        fc.rgShadowDraws =
            gpuBuffer("ShadowCasterDraws", 2ull * kMaxShadowViews * 16ull,
                      rhi::BufferUsage::Indirect | rhi::BufferUsage::TransferDst);
    }
    if (massive) {
        fc.rgMassiveShadowInstances = gpuBuffer(
            "MassiveShadowInstances",
            u64{sceneBufs.maxMassiveVisibleInstances} * sizeof(GpuShadowInstance), {});
        fc.rgMassiveShadowTasks = gpuBuffer(
            "MassiveShadowTasks", u64{maxMassiveTasks} * sizeof(scene::GpuClusterTask), {});
        fc.rgMassiveShadowCounts =
            gpuBuffer("MassiveShadowCounts", 16ull, rhi::BufferUsage::TransferDst);
    }
    const u32 limit = device_->capabilities().maxComputeWorkGroupCount[0];
    const u32 maxGroups = std::min(limit > 0u ? limit : 65535u, 0x03FFFFFFu);
    const u32 groups = std::min((taskCount + 63u) / 64u, maxGroups);

    ShadowUploadGpu* const params = &fc.shadowUpload;
    ShadowCasterParamsGpu& cp = params->casters;
    std::copy(fc.csmViewProj.begin(), fc.csmViewProj.end(), cp.views);
    std::copy(fc.localShadowViewProj.begin(), fc.localShadowViewProj.end(),
              cp.views + kFirstLocalShadowView);
    cp.meshesAddr = sceneBufs.meshesAddr;
    cp.instancesAddr = sceneBufs.instancesAddr;
    cp.tasksAddr = sceneBufs.clusterTasksAddr;
    cp.materialsAddr = sceneBufs.materialsAddr;
    cp.taskCount = taskCount;
    cp.taskStride = std::max(groups, 1u) * 64u;
    cp.listStride = listStride;
    cp.drawnViews = fc.shadowDrawnViews;
    cp.massiveViews = ((1u << fc.massiveCascades) - 1u) |
                      (((1u << fc.localShadowCount) - 1u) << kFirstLocalShadowView);
    cp.testCutouts = fc.testCutouts ? 1u : 0u;
    params->massive.batchesAddr = sceneBufs.massiveBatchesAddr;
    params->massive.maxInstances = sceneBufs.maxMassiveVisibleInstances;
    params->massive.maxTasks = maxMassiveTasks;
    const rhi::BufferHandle paramsBuf = shadowParamsBuf_[fc.frameSlot];
    const auto rgStats = fc.visOut.massiveStats;

    // Zero counters, and the parameters of every pass: the graph gave the buffers their addresses
    rg.addPass(
        "Shadow_ClearLists", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            for (const auto buffer : {fc.rgShadowDraws, fc.rgMassiveShadowCounts}) {
                if (buffer.valid()) {
                    b.writeBuffer(buffer, rhi::PipelineStage::Transfer,
                                  rhi::AccessFlags::TransferWrite);
                }
            }
            b.setSideEffect();
        },
        [this, params, paramsBuf, rgStats, rgList = fc.rgShadowList, rgDraws = fc.rgShadowDraws,
         rgInstances = fc.rgMassiveShadowInstances, rgTasks = fc.rgMassiveShadowTasks,
         rgCounts = fc.rgMassiveShadowCounts](const graph::RenderGraphContext& ctx,
                                              rhi::CommandList& cmd) {
            const auto address = [&](graph::RgBufferHandle h) {
                return h.valid() ? device_->getBufferDeviceAddress(ctx.buffer(h)) : 0ull;
            };
            params->casters.listAddr = address(rgList);
            params->casters.drawsAddr = address(rgDraws);
            params->casters.massiveInstancesAddr = address(rgInstances);
            params->casters.massiveTasksAddr = address(rgTasks);
            params->massive.castersAddr = device_->getBufferDeviceAddress(paramsBuf);
            params->massive.outCountsAddr = address(rgCounts);
            params->massive.outStatsAddr = address(rgStats);
            (void)device_->uploadBuffer(paramsBuf, params, sizeof(ShadowUploadGpu));
            if (rgDraws.valid()) {
                for (u64 d = 0ull; d < 2ull * kMaxShadowViews; ++d) {
                    cmd.fillBuffer(ctx.buffer(rgDraws), d * 16ull, 4ull, kShadowVerticesPerCluster);
                    cmd.fillBuffer(ctx.buffer(rgDraws), d * 16ull + 4ull, 12ull, 0u);
                }
            }
            if (rgCounts.valid()) {
                cmd.fillBuffer(ctx.buffer(rgCounts), 0ull, 16ull, 0u);
            }
        });
    if (lists && taskCount > 0u) {
        rg.addPass(
            "Shadow_CullClusters", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                if (fc.rgClusterTasks.valid()) {
                    b.readBuffer(fc.rgClusterTasks, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                }
                b.writeBuffer(fc.rgShadowList, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(fc.rgShadowDraws, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            },
            [this, paramsBuf, groups](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                cmd.bindComputePipeline(shadowCullPipeline_);
                cmd.pushConstants(ResolvePushConstants{device_->getBufferDeviceAddress(paramsBuf)});
                cmd.dispatch(groups, 1u, 1u);
            });
    }
    if (!massive) {
        return;
    }
    rg.addPass(
        "Shadow_CullMassive", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.writeBuffer(fc.rgMassiveShadowInstances, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
            b.writeBuffer(fc.rgMassiveShadowTasks, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
            for (const auto buffer : {fc.rgMassiveShadowCounts, rgStats}) {
                b.writeBuffer(buffer, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            }
            if (lists) {
                b.writeBuffer(fc.rgShadowList, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(fc.rgShadowDraws, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            }
        },
        [this, paramsBuf, maxGroups, gpuScene = fc.scene](const graph::RenderGraphContext&,
                                                          rhi::CommandList& cmd) {
            cmd.bindComputePipeline(massiveShadowPipeline_);
            MassiveShadowPushGpu push{};
            push.paramsAddr =
                device_->getBufferDeviceAddress(paramsBuf) + offsetof(ShadowUploadGpu, massive);
            for (u32 bi = 0u; bi < gpuScene->massiveBatchCount(); ++bi) {
                push.batchIndex = bi;
                const u32 count = gpuScene->massiveBatchInstanceCount(bi);
                for (u32 first = 0u; first < count;) {
                    const u32 n = std::min((count - first - 1u) / 64u + 1u, maxGroups);
                    push.firstInstance = first;
                    cmd.pushConstants(push);
                    cmd.dispatch(n, 1u, 1u);
                    first += std::min(count - first, n * 64u);
                }
            }
        });
}

void Renderer::recordVirtualShadowMaps(FrameContext& fc, graph::RgTextureHandle& outPool,
                                       graph::RgBufferHandle& outPageTable) {
    graph::RenderGraph& rg = fc.rg;
    const Extent2D vp = fc.vp;
    const u32 frameSlot = fc.frameSlot;
    const auto sceneBufs = fc.sceneBufs;
    const auto csmViewProj = fc.csmViewProj;
    const auto csmSplits = fc.csmSplits;
    const auto depthH = fc.visOut.depthBuffer;
    constexpr u32 kVsmPoolRes = 2048u;
    constexpr u32 kVsmMaxPhysicalPages = 64u;
    growVsmDrawBuffers();
    const u32 maxDraws = vsmMaxDraws_;

    // Persistent physical page pool (no per-frame allocation). Pages are re-allocated and
    // re-rendered every frame: there is no cross-frame page cache yet, so the pool is cleared.
    rhi::TextureDesc vsmPoolDesc{};
    vsmPoolDesc.extent = {kVsmPoolRes, kVsmPoolRes, 1u};
    vsmPoolDesc.format = rhi::Format::D32_FLOAT;
    vsmPoolDesc.usage = rhi::TextureUsage::DepthStencilAttachment | rhi::TextureUsage::Sampled;
    const auto rgVsmPool =
        rg.importTexture("VsmPhysicalPagePool_2048", vsmPhysicalPoolTex_, vsmPoolDesc,
                         rhi::TextureLayout::Undefined, rhi::TextureLayout::DepthStencilReadOnly);
    outPool = rgVsmPool;

    rhi::BufferDesc dBuf{};
    const auto rgVsmReqs = rg.importBuffer("VsmPageReqs", vsmPageRequestsBuf_, dBuf);
    const auto rgVsmPageTable = rg.importBuffer("VsmPageTable", vsmPageTableBuf_, dBuf);
    outPageTable = rgVsmPageTable;
    const auto rgVsmActive = rg.importBuffer("VsmActivePages", vsmActivePagesBuf_, dBuf);
    const auto rgVsmItems = rg.importBuffer("VsmDrawItems", vsmDrawItemsBuf_, dBuf);
    const auto rgVsmArgs = rg.importBuffer("VsmDrawArgs", vsmDrawArgsBuf_, dBuf);
    const auto rgVsmCnt = rg.importBuffer("VsmDrawCount", vsmDrawCountBuf_, dBuf);
    const auto rgVsmStats = rg.importBuffer("VsmStats", vsmStatsBuf_, dBuf);

    // csVsmBuildDraws: Y = physical page slot, X = cluster tasks with a grid-stride loop, so the
    // X group count is bounded by maxComputeWorkGroupCount[0] whatever the task count.
    const u32 maxGroupsX = device_->capabilities().maxComputeWorkGroupCount[0] > 0u
                               ? device_->capabilities().maxComputeWorkGroupCount[0]
                               : 65535u;
    const bool massive = fc.massiveCascades > 0u;
    // The number of massive clusters is only known by the GPU
    const u32 buildTasks =
        std::max(sceneBufs.totalClusterTasks,
                 massive ? std::min(sceneBufs.maxMassiveVisibleInstances, 65536u) : 0u);
    const u32 buildGroupsX = std::max(1u, std::min((buildTasks + 63u) / 64u, maxGroupsX));

    rg.addPass(
        "VSM_ClearCounters", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.writeBuffer(rgVsmReqs, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
            b.writeBuffer(rgVsmCnt, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite);
            b.writeBuffer(rgVsmStats, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
        },
        [rgVsmReqs, rgVsmCnt, rgVsmStats](const graph::RenderGraphContext& ctx,
                                          rhi::CommandList& cmd) {
            // The page table is fully rewritten by csVsmAllocatePages (all 256 entries)
            cmd.fillBuffer(ctx.buffer(rgVsmReqs), 0ull, 256ull * 4ull, 0u);
            cmd.fillBuffer(ctx.buffer(rgVsmCnt), 0ull, 16ull, 0u);
            cmd.fillBuffer(ctx.buffer(rgVsmStats), 0ull, 16ull, 0u);
        });

    rg.addPass(
        "VSM_MarkPages", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readTexture(depthH, rhi::PipelineStage::ComputeShader, rhi::AccessFlags::ShaderRead,
                          rhi::TextureLayout::DepthStencilReadOnly);
            b.writeBuffer(rgVsmReqs, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
        },
        [this, sceneBufs, csmViewProj, csmSplits, vp, frameSlot, depthH, buildGroupsX, maxDraws,
         massiveClipmaps = fc.massiveCascades, rgMassiveInstances = fc.rgMassiveShadowInstances,
         rgMassiveTasks = fc.rgMassiveShadowTasks,
         rgMassiveCounts = fc.rgMassiveShadowCounts](
            const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            VsmParamsGpu vpm{};
            if (massiveClipmaps > 0u) {
                vpm.massiveClipmaps = massiveClipmaps;
                vpm.massiveInstancesAddr =
                    device_->getBufferDeviceAddress(ctx.buffer(rgMassiveInstances));
                vpm.massiveTasksAddr = device_->getBufferDeviceAddress(ctx.buffer(rgMassiveTasks));
                vpm.massiveCountsAddr =
                    device_->getBufferDeviceAddress(ctx.buffer(rgMassiveCounts));
            }
            vpm.cameraAddr = sceneBufs.cameraAddr;
            vpm.meshesAddr = sceneBufs.meshesAddr;
            vpm.instancesAddr = sceneBufs.instancesAddr;
            vpm.materialsAddr = sceneBufs.materialsAddr;
            vpm.tasksAddr = sceneBufs.clusterTasksAddr;
            vpm.pageRequestsAddr = device_->getBufferDeviceAddress(vsmPageRequestsBuf_);
            vpm.pageTableAddr = device_->getBufferDeviceAddress(vsmPageTableBuf_);
            vpm.activePagesAddr = device_->getBufferDeviceAddress(vsmActivePagesBuf_);
            vpm.drawItemsAddr = device_->getBufferDeviceAddress(vsmDrawItemsBuf_);
            vpm.drawArgsAddr = device_->getBufferDeviceAddress(vsmDrawArgsBuf_);
            vpm.drawCountAddr = device_->getBufferDeviceAddress(vsmDrawCountBuf_);
            vpm.vsmStatsAddr = device_->getBufferDeviceAddress(vsmStatsBuf_);
            for (u32 c = 0u; c < 4u; ++c) {
                vpm.clipmapViewProj[c] = csmViewProj[c];
            }
            vpm.clipmapSplits = csmSplits;
            vpm.depthSampledIndex =
                device_->textureInfo(ctx.texture(depthH)).value().bindlessSampledIndex;
            vpm.width = vp.width;
            vpm.height = vp.height;
            vpm.taskCount = sceneBufs.totalClusterTasks;
            vpm.maxDraws = maxDraws;
            vpm.taskStride = buildGroupsX * 64u;

            (void)device_->uploadBuffer(vsmParamsBuf_[frameSlot], &vpm, sizeof(vpm));
            ResolvePushConstants push{device_->getBufferDeviceAddress(vsmParamsBuf_[frameSlot])};
            cmd.bindComputePipeline(vsmMarkPipeline_);
            cmd.pushConstants(push);
            cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
        });

    rg.addPass(
        "VSM_AllocatePages", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readBuffer(rgVsmReqs, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            b.writeBuffer(rgVsmPageTable, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
            b.writeBuffer(rgVsmActive, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite);
            b.writeBuffer(rgVsmStats, rhi::PipelineStage::ComputeShader,
                          rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
        },
        [this, frameSlot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
            ResolvePushConstants push{device_->getBufferDeviceAddress(vsmParamsBuf_[frameSlot])};
            cmd.bindComputePipeline(vsmAllocPipeline_);
            cmd.pushConstants(push);
            // One invocation maps the 256 virtual pages: a deterministic allocation
            cmd.dispatch(1u, 1u, 1u);
        });

    // The clusters of the massive batches come second: they are the first to miss a place
    for (const bool massivePass : {false, true}) {
        if (massivePass ? !massive : sceneBufs.totalClusterTasks == 0u) {
            continue;
        }
        rg.addPass(
            massivePass ? "VSM_BuildMassiveDraws" : "VSM_BuildDraws", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                if (massivePass) {
                    for (const auto buf : {fc.rgMassiveShadowInstances, fc.rgMassiveShadowTasks,
                                           fc.rgMassiveShadowCounts}) {
                        b.readBuffer(buf, rhi::PipelineStage::ComputeShader,
                                     rhi::AccessFlags::ShaderRead);
                    }
                }
                if (fc.rgClusterTasks.valid()) {
                    b.readBuffer(fc.rgClusterTasks, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                }
                b.readBuffer(rgVsmActive, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgVsmItems, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgVsmArgs, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgVsmCnt, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgVsmStats, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            },
            [this, massivePass, frameSlot, buildGroupsX](const graph::RenderGraphContext&,
                                                         rhi::CommandList& cmd) {
                VsmPushGpu push{};
                push.paramsAddr = device_->getBufferDeviceAddress(vsmParamsBuf_[frameSlot]);
                push.massive = massivePass ? 1u : 0u;
                cmd.bindComputePipeline(vsmBuildDrawsPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch(buildGroupsX, kVsmMaxPhysicalPages, 1u);
            });
    }

    rg.addPass(
        "VSM_RenderPhysicalPages", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            if (fc.rgClusterTasks.valid()) {
                b.readBuffer(fc.rgClusterTasks, rhi::PipelineStage::VertexShader,
                             rhi::AccessFlags::ShaderRead);
            }
            b.readBuffer(rgVsmActive, rhi::PipelineStage::VertexShader,
                         rhi::AccessFlags::ShaderRead);
            b.readBuffer(rgVsmItems, rhi::PipelineStage::VertexShader,
                         rhi::AccessFlags::ShaderRead);
            if (massive) {
                b.readBuffer(fc.rgMassiveShadowInstances, rhi::PipelineStage::VertexShader,
                             rhi::AccessFlags::ShaderRead);
                b.readBuffer(fc.rgMassiveShadowTasks, rhi::PipelineStage::VertexShader,
                             rhi::AccessFlags::ShaderRead);
            }
            b.readBuffer(rgVsmArgs, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            b.readBuffer(rgVsmCnt, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
            b.writeDepthAttachment(rgVsmPool);
        },
        [this, frameSlot, maxDraws, rgVsmPool](const graph::RenderGraphContext& ctx,
                                               rhi::CommandList& cmd) {
            rhi::RenderingAttachment depthAtt{};
            depthAtt.texture = ctx.texture(rgVsmPool);
            depthAtt.layout = rhi::TextureLayout::DepthStencilAttachment;
            depthAtt.loadOp = rhi::LoadOp::Clear;
            depthAtt.storeOp = rhi::StoreOp::Store;
            depthAtt.clearDepthStencil = {0.0f, 0u};

            rhi::RenderingInfo ri{};
            ri.renderArea = {{0, 0}, {kVsmPoolRes, kVsmPoolRes}};
            ri.hasDepthAttachment = true;
            ri.depthAttachment = depthAtt;

            cmd.beginRendering(ri);
            cmd.setViewport(Viewport{0.0f, 0.0f, static_cast<f32>(kVsmPoolRes),
                                     static_cast<f32>(kVsmPoolRes), 0.0f, 1.0f});
            cmd.setScissor(Rect2D{{0, 0}, {kVsmPoolRes, kVsmPoolRes}});
            cmd.bindGraphicsPipeline(vsmShadowGfxPipeline_);
            ResolvePushConstants push{device_->getBufferDeviceAddress(vsmParamsBuf_[frameSlot])};
            cmd.pushConstants(push);
            cmd.drawIndirectCount(vsmDrawArgsBuf_, 0ull, vsmDrawCountBuf_, 0ull, maxDraws, 16u);
            cmd.endRendering();
        });

    // Host copy of this frame's VSM stats (read once the frame's timeline completed)
    rhi::BufferDesc rbDummy{};
    const auto rgVsmReadback =
        rg.importBuffer("VsmStatsReadback", vsmStatsReadbackBuf_[frameSlot], rbDummy);
    rg.addPass(
        "VSM_StatsReadback", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readBuffer(rgVsmStats, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferRead);
            b.writeBuffer(rgVsmReadback, rhi::PipelineStage::Transfer,
                          rhi::AccessFlags::TransferWrite);
            b.setSideEffect();
        },
        [rgVsmStats, rgVsmReadback](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            cmd.copyBuffer(ctx.buffer(rgVsmStats), ctx.buffer(rgVsmReadback), 16ull);
        });
    fc.vsmReadback = true;
}

void Renderer::recordShadowAtlases(FrameContext& fc, graph::RgTextureHandle& outCsm,
                                   graph::RgTextureHandle& outLocal) {
    graph::RenderGraph& rg = fc.rg;
    const u32 smRes = shadowMapResolution_;
    const u32 csmAtlasRes = smRes * 2u;

    const auto rgList = fc.rgShadowList;
    const auto rgDraws = fc.rgShadowDraws;
    auto readCasters = [&](graph::PassBuilder& b) {
        if (fc.rgClusterTasks.valid()) {
            b.readBuffer(fc.rgClusterTasks, rhi::PipelineStage::VertexShader,
                         rhi::AccessFlags::ShaderRead);
        }
        if (rgList.valid()) {
            b.readBuffer(rgList, rhi::PipelineStage::VertexShader, rhi::AccessFlags::ShaderRead);
            b.readBuffer(rgDraws, rhi::PipelineStage::DrawIndirect,
                         rhi::AccessFlags::IndirectCommandRead);
        }
        if (fc.rgMassiveShadowInstances.valid()) {
            b.readBuffer(fc.rgMassiveShadowInstances, rhi::PipelineStage::VertexShader,
                         rhi::AccessFlags::ShaderRead);
            b.readBuffer(fc.rgMassiveShadowTasks, rhi::PipelineStage::VertexShader,
                         rhi::AccessFlags::ShaderRead);
        }
    };
    auto drawCasters = [this, rgDraws, rgList, params = &fc.shadowUpload.casters,
                        rgInstances = fc.rgMassiveShadowInstances,
                        rgTasks = fc.rgMassiveShadowTasks](
                           const graph::RenderGraphContext& ctx, rhi::CommandList& cmd, u32 view) {
        const auto address = [&](graph::RgBufferHandle h) {
            return h.valid() ? device_->getBufferDeviceAddress(ctx.buffer(h)) : 0ull;
        };
        const u32 taskCount = params->taskCount;
        const bool testCutouts = params->testCutouts != 0u;
        ShadowDrawPushGpu push{};
        push.lightViewProj = params->views[view];
        push.meshesAddr = params->meshesAddr;
        push.instancesAddr = params->instancesAddr;
        push.tasksAddr = params->tasksAddr;
        push.materialsAddr = params->materialsAddr;
        push.massiveInstancesAddr = address(rgInstances);
        push.massiveTasksAddr = address(rgTasks);
        if (rgList.valid()) {
            const u32 region = static_cast<u32>(
                std::popcount(params->drawnViews & ((1u << view) - 1u)));
            push.listAddr = address(rgList) + u64{region} * params->listStride * 4ull;
        }
        for (u32 tested = 0u; tested < (testCutouts ? 2u : 1u); ++tested) {
            push.first = tested != 0u ? params->listStride - 1u : 0u;
            push.casters = tested != 0u  ? kShadowCastersTested
                           : testCutouts ? kShadowCastersWhole
                                         : kShadowCastersAll;
            cmd.bindGraphicsPipeline(tested != 0u ? shadowTestedPipeline_ : shadowPipeline_);
            cmd.pushConstants(push);
            if (rgDraws.valid()) {
                cmd.drawIndirect(ctx.buffer(rgDraws), (2ull * view + tested) * 16ull, 1u, 16u);
            } else if (taskCount > 0u) {
                cmd.draw(kShadowVerticesPerCluster, taskCount, 0u, 0u);
            }
        }
    };

    // One INSTANCED draw per cascade / local light, or two with cutouts (Shadows.slang)
    if (fc.settings.enableShadows && fc.sunShadows && !fc.useVsm) {
        rhi::TextureDesc smDesc{};
        smDesc.extent = {csmAtlasRes, csmAtlasRes, 1u};
        smDesc.format = rhi::Format::D32_FLOAT;
        smDesc.usage = rhi::TextureUsage::DepthStencilAttachment | rhi::TextureUsage::Sampled;
        const auto rgShadowMap = rg.createTexture("Csm4CascadeShadowAtlas", smDesc);
        outCsm = rgShadowMap;
        fc.rgCsmAtlasForFog = rgShadowMap;

        rg.addPass(
            "DirectionalShadowMap_CSM4", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                readCasters(b);
                b.writeDepthAttachment(rgShadowMap);
            },
            [drawCasters, csmAtlasRes, smRes,
             rgShadowMap](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                rhi::RenderingAttachment depthAtt{};
                depthAtt.texture = ctx.texture(rgShadowMap);
                depthAtt.layout = rhi::TextureLayout::DepthStencilAttachment;
                depthAtt.loadOp = rhi::LoadOp::Clear;
                depthAtt.storeOp = rhi::StoreOp::Store;
                depthAtt.clearDepthStencil = {0.0f, 0u};

                rhi::RenderingInfo ri{};
                ri.renderArea = {{0, 0}, {csmAtlasRes, csmAtlasRes}};
                ri.hasDepthAttachment = true;
                ri.depthAttachment = depthAtt;

                cmd.beginRendering(ri);
                for (u32 c = 0u; c < 4u; ++c) {
                    const u32 tileX = (c & 1u) * smRes;
                    const u32 tileY = (c >> 1u) * smRes;
                    cmd.setViewport(Viewport{static_cast<f32>(tileX), static_cast<f32>(tileY),
                                             static_cast<f32>(smRes), static_cast<f32>(smRes),
                                             0.0f, 1.0f});
                    cmd.setScissor(Rect2D{{static_cast<i32>(tileX), static_cast<i32>(tileY)},
                                          {smRes, smRes}});
                    drawCasters(ctx, cmd, c);
                }
                cmd.endRendering();
            });
    }

    // Local Light 2x2 Shadow Atlas (up to 4 shadow-casting Spot/Point lights)
    if (fc.localShadowCount > 0u) {
        constexpr u32 kLocalTileRes = 512u;
        constexpr u32 kLocalAtlasRes = kLocalTileRes * 2u;
        rhi::TextureDesc lsmDesc{};
        lsmDesc.extent = {kLocalAtlasRes, kLocalAtlasRes, 1u};
        lsmDesc.format = rhi::Format::D32_FLOAT;
        lsmDesc.usage = rhi::TextureUsage::DepthStencilAttachment | rhi::TextureUsage::Sampled;
        const auto rgLocalShadowMap = rg.createTexture("LocalShadowAtlas_2x2", lsmDesc);
        outLocal = rgLocalShadowMap;
        const u32 localShadowCount = fc.localShadowCount;

        rg.addPass(
            "LocalLightShadowAtlas", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                readCasters(b);
                b.writeDepthAttachment(rgLocalShadowMap);
            },
            [drawCasters, localShadowCount,
             rgLocalShadowMap](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                rhi::RenderingAttachment depthAtt{};
                depthAtt.texture = ctx.texture(rgLocalShadowMap);
                depthAtt.layout = rhi::TextureLayout::DepthStencilAttachment;
                depthAtt.loadOp = rhi::LoadOp::Clear;
                depthAtt.storeOp = rhi::StoreOp::Store;
                depthAtt.clearDepthStencil = {0.0f, 0u};

                rhi::RenderingInfo ri{};
                ri.renderArea = {{0, 0}, {kLocalAtlasRes, kLocalAtlasRes}};
                ri.hasDepthAttachment = true;
                ri.depthAttachment = depthAtt;

                cmd.beginRendering(ri);
                for (u32 sIdx = 0u; sIdx < localShadowCount; ++sIdx) {
                    const u32 tx = (sIdx & 1u) * kLocalTileRes;
                    const u32 ty = (sIdx >> 1u) * kLocalTileRes;
                    cmd.setViewport(Viewport{static_cast<f32>(tx), static_cast<f32>(ty),
                                             static_cast<f32>(kLocalTileRes),
                                             static_cast<f32>(kLocalTileRes), 0.0f, 1.0f});
                    cmd.setScissor(Rect2D{{static_cast<i32>(tx), static_cast<i32>(ty)},
                                          {kLocalTileRes, kLocalTileRes}});
                    drawCasters(ctx, cmd, kFirstLocalShadowView + sIdx);
                }
                cmd.endRendering();
            });
    }
}

struct Renderer::ForwardLightLists {
    u32 lightCount = 0u;
    u32 directionalCount = 0u;
    u32 localCount = 0u;
    u32 wordCount = 0u;
    u32 tilesX = 0u;
    u32 tilesY = 0u;
    f32 binNear = 5.0f;
    f32 binScale = 1.0f;
    graph::RgBufferHandle sorted{};
    graph::RgBufferHandle bounds{};
    graph::RgBufferHandle bins{};
    graph::RgBufferHandle tiles{}; // [viewCount * tilesX * tilesY * wordCount], filled by the caller
};

// Forward+ light sort (directional first, then local lights by view depth) and depth bins, on
// the async queue. The passes read the parameter block `forwardParams`, uploaded by the forward
// opaque pass record callback (every record completes before the submission).
Renderer::ForwardLightLists Renderer::recordForwardLightLists(FrameContext& fc, Extent2D viewExtent,
                                                              u32 viewCount, f32 nearPlane,
                                                              rhi::BufferHandle forwardParams) {
    graph::RenderGraph& rg = fc.rg;
    ForwardLightLists ll{};
    ll.lightCount = fc.sceneBufs.lightCount;
    for (const scene::LightDesc& l : fc.scene->lights()) {
        ll.directionalCount += (l.type == scene::LightType::Directional) ? 1u : 0u;
    }
    ll.localCount = ll.lightCount - std::min(ll.directionalCount, ll.lightCount);
    ll.wordCount = (ll.localCount + 31u) / 32u;
    ll.tilesX = (viewExtent.width + kForwardTileSize - 1u) / kForwardTileSize;
    ll.tilesY = (viewExtent.height + kForwardTileSize - 1u) / kForwardTileSize;
    ll.binNear = std::max(5.0f, nearPlane);
    ll.binScale = static_cast<f32>(kForwardBinCount) / std::log2(kForwardBinFar / ll.binNear);

    auto gpuBuffer = [](u64 size, const char* name) {
        rhi::BufferDesc d{};
        d.size = std::max<u64>(16ull, size);
        d.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress;
        d.memory = rhi::MemoryUsage::GpuOnly;
        d.registerBindless = false;
        d.debugName = name;
        return d;
    };
    if (ll.lightCount > 0u) {
        ll.sorted = rg.createBuffer("ForwardSortedLights",
                                    gpuBuffer(u64{4u} * ll.lightCount, "ForwardSortedLights"));
        ll.bounds = rg.createBuffer("ForwardLightBounds",
                                    gpuBuffer(u64{16u} * ll.lightCount, "ForwardLightBounds"));
    }
    if (ll.localCount > 0u) {
        ll.bins = rg.createBuffer("ForwardDepthBins",
                                  gpuBuffer(u64{4u} * kForwardBinCount, "ForwardDepthBins"));
        ll.tiles = rg.createBuffer("ForwardTileMasks",
                                   gpuBuffer(u64{4u} * viewCount * ll.tilesX * ll.tilesY *
                                                 ll.wordCount,
                                             "ForwardTileMasks"));
    }

    auto pushForwardParams = [this, forwardParams](rhi::CommandList& cmd) {
        ResolvePushConstants push{device_->getBufferDeviceAddress(forwardParams)};
        cmd.pushConstants(push);
    };
    const u32 lightCount = ll.lightCount;
    if (lightCount > 0u) {
        rg.addPass(
            "ForwardPlus_LightSort", fc.asyncQueue,
            [&](graph::PassBuilder& b) {
                b.writeBuffer(ll.sorted, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(ll.bounds, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            },
            [this, lightCount, pushForwardParams](const graph::RenderGraphContext&,
                                                  rhi::CommandList& cmd) {
                cmd.bindComputePipeline(forwardSortPipeline_);
                pushForwardParams(cmd);
                cmd.dispatch((lightCount + 63u) / 64u, 1u, 1u);
            });
    }
    if (ll.localCount > 0u) {
        rg.addPass(
            "ForwardPlus_DepthBins", fc.asyncQueue,
            [&](graph::PassBuilder& b) {
                b.readBuffer(ll.bounds, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.writeBuffer(ll.bins, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            },
            [this, pushForwardParams](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                cmd.bindComputePipeline(forwardBinsPipeline_);
                pushForwardParams(cmd);
                cmd.dispatch((kForwardBinCount + 63u) / 64u, 1u, 1u);
            });
    }
    return ll;
}

u32 Renderer::forwardMsaaSamples(const RenderSettings& settings) const noexcept {
    return forwardMsaaSamples(settings, forwardOpaquePipelines_);
}

u32 Renderer::forwardMsaaSamples(const RenderSettings& settings,
                                 const std::array<rhi::PipelineHandle, 4>& pipelines) const noexcept {
    u32 samples = 1u;
    while (samples < 8u && samples * 2u <= settings.forwardMsaaSamples) {
        samples *= 2u;
    }
    const u32 maxSamples = device_ != nullptr ? device_->capabilities().maxMsaaSamples : 1u;
    while (samples > 1u) {
        const u32 level = samples >= 8u ? 3u : (samples >= 4u ? 2u : 1u);
        if (samples <= maxSamples && pipelines[level].valid()) {
            break;
        }
        samples /= 2u;
    }
    return samples;
}

Status Renderer::recordRasterLighting(FrameContext& fc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.recordRasterLighting");
    if (!fc.lightOpaque) {
        // Only the opaque lighting reads the ambient occlusion, the light lists and the local
        // shadows. The volumetric fog reads the sun's shadows too.
        fc.sunShadows = usesVolumetricFog(fc.settings);
        fc.localShadowCount = 0u;
    }
    graph::RenderGraph& rg = fc.rg;
    const RenderSettings* cfg = &fc.settings;
    const Extent2D vp = fc.vp;
    const u32 frameSlot = fc.frameSlot;
    const auto sceneBufs = fc.sceneBufs;
    const VisibilityPassOutputs& visOut = fc.visOut;
    constexpr u32 kLocalAtlasRes = 1024u;

    fc.useVsm = cfg->enableShadows && fc.sunShadows && cfg->enableVirtualShadowMaps &&
                vsmMarkPipeline_.valid() && vsmShadowGfxPipeline_.valid() &&
                vsmPhysicalPoolTex_.valid();

    graph::RgTextureHandle rgShadowMap{};
    graph::RgTextureHandle rgVsmPool{};
    graph::RgBufferHandle rgVsmPageTable{};
    graph::RgTextureHandle rgLocalShadowMap{};
    recordShadowCasters(fc);
    if (fc.useVsm) {
        recordVirtualShadowMaps(fc, rgVsmPool, rgVsmPageTable);
        fc.rgVsmPool = rgVsmPool;
        fc.rgVsmPageTable = rgVsmPageTable;
    }
    recordShadowAtlases(fc, rgShadowMap, rgLocalShadowMap);
    const u32 csmAtlasRes = shadowMapResolution_ * 2u;

    graph::RgTextureHandle rgGtao{};
    if (cfg->enableGtao && fc.lightOpaque) {
        rhi::TextureDesc aoDesc{};
        aoDesc.extent = {vp.width, vp.height, 1u};
        aoDesc.format = rhi::Format::R16_FLOAT;
        aoDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
        rgGtao = rg.createTexture("GTAO", aoDesc);
        rg.addPass(
            "GTAO", fc.asyncQueue,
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
        fc.rgGtao = rgGtao;
    }

    // Clustered 3D Frustum Light Culling (16x9x24 grid on AsyncCompute, per-slot buffers)
    fc.useClusteredLights = fc.lightOpaque && fc.effectiveMode != RenderMode::RasterForward &&
                            cfg->enableClusteredLights && clusterLightCullPipeline_.valid() &&
                            sceneBufs.lightCount > 0u;
    const bool useClusteredLights = fc.useClusteredLights;
    graph::RgBufferHandle rgClusterGrid{};
    graph::RgBufferHandle rgClusterIndices{};
    const f32 clusterNearZ = std::max(5.0f, fc.camera->nearPlane());
    const f32 clusterFarZ = 20000.0f; // the last depth slice stays open beyond it
    const rhi::BufferHandle clusterGridBuf = clusterLightGridBuf_[frameSlot];
    const rhi::BufferHandle clusterIndicesBuf = clusterLightIndicesBuf_[frameSlot];
    if (useClusteredLights) {
        rhi::BufferDesc dummyBuf{};
        rgClusterGrid = rg.importBuffer("ClusterLightGrid", clusterGridBuf, dummyBuf);
        rgClusterIndices = rg.importBuffer("ClusterLightIndices", clusterIndicesBuf, dummyBuf);
        rg.addPass(
            "ClusteredLightCull_3D", fc.asyncQueue,
            [&](graph::PassBuilder& b) {
                b.writeBuffer(rgClusterGrid, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
                b.writeBuffer(rgClusterIndices, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            },
            [this, sceneBufs, clusterNearZ, clusterFarZ, frameSlot, clusterGridBuf,
             clusterIndicesBuf](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                ClusterLightCullParamsGpu cp{};
                cp.cameraAddr = sceneBufs.cameraAddr;
                cp.lightsAddr = sceneBufs.lightsAddr;
                cp.clusterGridAddr = device_->getBufferDeviceAddress(clusterGridBuf);
                cp.clusterLightIndicesAddr = device_->getBufferDeviceAddress(clusterIndicesBuf);
                cp.lightCount = sceneBufs.lightCount;
                cp.gridX = 16u;
                cp.gridY = 9u;
                cp.gridZ = 24u;
                cp.maxLightsPerCluster = 128u;
                cp.nearZ = clusterNearZ;
                cp.farZ = clusterFarZ;
                (void)device_->uploadBuffer(clusterLightParamsBuf_[frameSlot], &cp, sizeof(cp));
                ResolvePushConstants push{
                    device_->getBufferDeviceAddress(clusterLightParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(clusterLightCullPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch(16u / 4u, (9u + 3u) / 4u, 24u / 4u);
            });
    }

    const auto rgOpaqueHdr = (fc.useWboit || fc.useRasterRefraction)
                                 ? rg.createTexture("HdrOpaqueBeforeTranslucent", fc.hdrDesc)
                                 : fc.rgHdrRaw;
    const bool useVsm = fc.useVsm;
    const bool activeDdgi = fc.activeDdgi;
    const GpuDdgiVolume ddgiVol = fc.ddgiVol;
    const auto rgDdgiIrr = fc.rgDdgiIrr;
    const auto rgDdgiVis = fc.rgDdgiVis;
    const auto rgMotion = fc.rgMotion;
    const auto csmViewProj = fc.csmViewProj;
    const auto localShadowViewProj = fc.localShadowViewProj;
    const auto csmSplits = fc.csmSplits;

    // Scene pointers, shadow / GTAO / DDGI inputs and outputs of the opaque shading, shared by
    // the visibility resolve (RasterPure) and the Forward+ pass (RasterForward)
    auto makeResolveParams =
        [this, cfg, sceneBufs, csmViewProj, localShadowViewProj, csmSplits, csmAtlasRes,
         clusterNearZ, clusterFarZ, useClusteredLights, clusterGridBuf, clusterIndicesBuf, useVsm,
         activeDdgi, ddgiVol, vp, visH = visOut.visBuffer, depthH = visOut.depthBuffer,
         rgShadowMap, rgVsmPool, rgLocalShadowMap, rgGtao, rgOpaqueHdr,
         rgMotion](const graph::RenderGraphContext& ctx) -> ResolveScenePointers {
        auto sampled = [&](graph::RgTextureHandle h) {
            return device_->textureInfo(ctx.texture(h)).value().bindlessSampledIndex;
        };
        ResolveScenePointers rp{};
        rp.cameraAddr = sceneBufs.cameraAddr;
        rp.meshesAddr = sceneBufs.meshesAddr;
        rp.instancesAddr = sceneBufs.instancesAddr;
        rp.visibleClustersAddr =
            device_->getBufferDeviceAddress(visPipeline_.visibleClustersBuffer());
        rp.materialsAddr = sceneBufs.materialsAddr;
        rp.lightsAddr = sceneBufs.lightsAddr;
        rp.skyAddr = sceneBufs.skyAddr;
        rp.decalsAddr = sceneBufs.decalsAddr;
        rp.clusterGridAddr =
            useClusteredLights ? device_->getBufferDeviceAddress(clusterGridBuf) : 0ull;
        rp.clusterLightIndicesAddr =
            useClusteredLights ? device_->getBufferDeviceAddress(clusterIndicesBuf) : 0ull;
        rp.vsmPageTableAddr = useVsm ? device_->getBufferDeviceAddress(vsmPageTableBuf_) : 0ull;
        for (u32 c = 0u; c < 4u; ++c) {
            rp.cascadeViewProj[c] = csmViewProj[c];
            rp.localShadowViewProj[c] = localShadowViewProj[c];
        }
        rp.cascadeSplits = csmSplits;
        rp.clusterDepthParams = {clusterNearZ, clusterFarZ, 16.0f, 9.0f};
        rp.ddgiVolume = activeDdgi ? ddgiVol : GpuDdgiVolume{};
        rp.lightCount = sceneBufs.lightCount;
        rp.decalCount = sceneBufs.decalCount;
        rp.clusterGridZ = 24u;
        rp.useClusteredLights = useClusteredLights ? 1u : 0u;
        rp.visBufferSampledIndex = sampled(visH);
        rp.depthSampledIndex = sampled(depthH);
        rp.shadowMapSampledIndex =
            rgShadowMap.valid() ? sampled(rgShadowMap) : kInvalidBindlessIndex;
        rp.localShadowMapSampledIndex =
            rgLocalShadowMap.valid() ? sampled(rgLocalShadowMap) : kInvalidBindlessIndex;
        rp.vsmPhysicalPoolSampledIndex = useVsm ? sampled(rgVsmPool) : kInvalidBindlessIndex;
        rp.shadowSamplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
        rp.gtaoSampledIndex = rgGtao.valid() ? sampled(rgGtao) : kInvalidBindlessIndex;
        // A pass may read these parameters without declaring every output (Forward+: the motion
        // pass is culled when nothing reads the motion vectors)
        auto storage = [&](graph::RgTextureHandle h) {
            const rhi::TextureHandle t = ctx.texture(h);
            return t.valid() ? device_->textureInfo(t).value().bindlessStorageIndex
                             : kInvalidBindlessIndex;
        };
        rp.outHdrStorageIndex = storage(rgOpaqueHdr);
        rp.outMotionStorageIndex = storage(rgMotion);
        rp.width = vp.width;
        rp.height = vp.height;
        rp.flags = (cfg->enableShadows ? 1u : 0u) | (cfg->enableGtao ? 2u : 0u) |
                   (cfg->enableMultiScaleAtmosphere ? 4u : 0u) |
                   (cfg->enableVolumetricClouds ? 8u : 0u) | (useVsm ? 16u : 0u);
        rp.debugViewMode = static_cast<u32>(cfg->debugView);
        rp.cloudCoverage = cfg->cloudCoverage;
        rp.shadowAtlasRes = static_cast<f32>(csmAtlasRes);
        rp.localShadowAtlasRes = static_cast<f32>(kLocalAtlasRes);
        return rp;
    };

    // Shading inputs read by the resolve or the forward pass at `stage`
    auto readShadingInputs = [=](graph::PassBuilder& b, rhi::PipelineStage stage) {
        if (rgShadowMap.valid()) {
            b.readTexture(rgShadowMap, stage, rhi::AccessFlags::ShaderRead,
                          rhi::TextureLayout::DepthStencilReadOnly);
        }
        if (useVsm) {
            b.readTexture(rgVsmPool, stage, rhi::AccessFlags::ShaderRead,
                          rhi::TextureLayout::DepthStencilReadOnly);
            b.readBuffer(rgVsmPageTable, stage, rhi::AccessFlags::ShaderRead);
        }
        if (activeDdgi) {
            b.readSampledTexture(rgDdgiIrr, stage);
            b.readSampledTexture(rgDdgiVis, stage);
        }
        if (rgLocalShadowMap.valid()) {
            b.readTexture(rgLocalShadowMap, stage, rhi::AccessFlags::ShaderRead,
                          rhi::TextureLayout::DepthStencilReadOnly);
        }
        if (rgGtao.valid()) {
            b.readSampledTexture(rgGtao, stage);
        }
    };

    fc.shadingParams = makeResolveParams;
    fc.readShadingInputs = readShadingInputs;

    if (!fc.lightOpaque) {
        addSkyMotionPass(fc, rgOpaqueHdr);
    } else if (fc.effectiveMode == RenderMode::RasterForward) {
        // -----------------------------------------------------------------------------------
        // Forward+: light sort -> depth bins + tile bitmasks (async compute) -> forward opaque
        // pass (+ sky) -> motion vectors from the prepass visibility buffer
        // -----------------------------------------------------------------------------------
        const u32 samples = forwardMsaaSamples(*cfg);
        const u32 level = samples >= 8u ? 3u : (samples >= 4u ? 2u : (samples >= 2u ? 1u : 0u));
        const rhi::BufferHandle fwdParamsBuf = forwardParamsBuf_[frameSlot];
        const rhi::BufferHandle resolveParamsBuf = resolveParamsBuf_[frameSlot];
        const ForwardLightLists lists =
            recordForwardLightLists(fc, vp, 1u, fc.camera->nearPlane(), fwdParamsBuf);
        const u32 lightCount = lists.lightCount;
        const u32 directionalCount = lists.directionalCount;
        const u32 localCount = lists.localCount;
        const u32 wordCount = lists.wordCount;
        const u32 tilesX = lists.tilesX;
        const u32 tilesY = lists.tilesY;
        const f32 binNear = lists.binNear;
        const f32 binScale = lists.binScale;
        const graph::RgBufferHandle rgSorted = lists.sorted;
        const graph::RgBufferHandle rgBounds = lists.bounds;
        const graph::RgBufferHandle rgBins = lists.bins;
        const graph::RgBufferHandle rgTiles = lists.tiles;
        const bool opaqueOnly = fc.useWboit || fc.useRasterRefraction;
        fc.forwardSamples = samples;
        fc.forwardWords = wordCount;
        auto pushForwardParams = [this, fwdParamsBuf](rhi::CommandList& cmd) {
            ResolvePushConstants push{device_->getBufferDeviceAddress(fwdParamsBuf)};
            cmd.pushConstants(push);
        };

        if (localCount > 0u) {
            rg.addPass(
                "ForwardPlus_TileCull", fc.asyncQueue,
                [&](graph::PassBuilder& b) {
                    b.readBuffer(rgBounds, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.readTexture(visOut.depthBuffer, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderRead,
                                  rhi::TextureLayout::DepthStencilReadOnly);
                    b.writeBuffer(rgTiles, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderWrite);
                },
                [this, tilesX, tilesY, pushForwardParams](const graph::RenderGraphContext&,
                                                          rhi::CommandList& cmd) {
                    cmd.bindComputePipeline(forwardTilesPipeline_);
                    pushForwardParams(cmd);
                    cmd.dispatch(tilesX, tilesY, 1u);
                });
        }

        graph::RgTextureHandle rgMsaaColor{};
        graph::RgTextureHandle rgMsaaDepth{};
        if (samples > 1u) {
            rhi::TextureDesc cd{};
            cd.extent = {vp.width, vp.height, 1u};
            cd.format = rhi::Format::RGBA16_FLOAT;
            cd.usage = rhi::TextureUsage::ColorAttachment;
            cd.sampleCount = samples;
            cd.registerBindless = false;
            rgMsaaColor = rg.createTexture("ForwardHdrMsaa", cd);
            rhi::TextureDesc dd = cd;
            dd.format = rhi::Format::D32_FLOAT;
            dd.usage = rhi::TextureUsage::DepthStencilAttachment;
            rgMsaaDepth = rg.createTexture("ForwardDepthMsaa", dd);
        }

        rg.addPass(
            "ForwardPlus_Opaque", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::VertexShader,
                             rhi::AccessFlags::ShaderRead);
                b.readBuffer(visOut.visibleCount, rhi::PipelineStage::DrawIndirect,
                             rhi::AccessFlags::IndirectCommandRead);
                b.readBuffer(visOut.indirectDrawArgs, rhi::PipelineStage::DrawIndirect,
                             rhi::AccessFlags::IndirectCommandRead);
                b.readSampledTexture(visOut.visBuffer, rhi::PipelineStage::FragmentShader);
                readShadingInputs(b, rhi::PipelineStage::FragmentShader);
                for (const graph::RgBufferHandle h : {rgSorted, rgBounds, rgBins, rgTiles}) {
                    if (h.valid()) {
                        b.readBuffer(h, rhi::PipelineStage::FragmentShader,
                                     rhi::AccessFlags::ShaderRead);
                    }
                }
                if (samples > 1u) {
                    b.writeColorAttachment(rgMsaaColor);
                    b.writeDepthAttachment(rgMsaaDepth);
                }
                b.writeColorAttachment(rgOpaqueHdr);
            },
            [this, vp, samples, level, lightCount, directionalCount, localCount, wordCount, tilesX,
             tilesY, binNear, binScale, opaqueOnly, fwdParamsBuf, resolveParamsBuf, rgSorted,
             rgBounds, rgBins, rgTiles, rgMsaaColor, rgMsaaDepth, rgOpaqueHdr, makeResolveParams,
             pushForwardParams](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                const ResolveScenePointers rp = makeResolveParams(ctx);
                (void)device_->uploadBuffer(resolveParamsBuf, &rp, sizeof(rp));
                const u64 emptyListAddr = device_->getBufferDeviceAddress(fwdParamsBuf) +
                                          offsetof(ForwardPlusUploadGpu, emptyList);
                auto addr = [&](graph::RgBufferHandle h) {
                    return h.valid() ? device_->getBufferDeviceAddress(ctx.buffer(h))
                                     : emptyListAddr;
                };
                ForwardPlusUploadGpu upload{};
                ForwardPlusParamsGpu& fp = upload.params;
                fp.resolveAddr = device_->getBufferDeviceAddress(resolveParamsBuf);
                fp.sortedLightsAddr = addr(rgSorted);
                fp.sortedBoundsAddr = addr(rgBounds);
                fp.zBinsAddr = addr(rgBins);
                fp.tileMasksAddr = addr(rgTiles);
                fp.lightCount = lightCount;
                fp.directionalCount = directionalCount;
                fp.localCount = localCount;
                fp.wordCount = wordCount;
                fp.tilesX = tilesX;
                fp.tilesY = tilesY;
                fp.tileSize = kForwardTileSize;
                fp.binCount = kForwardBinCount;
                fp.binNear = binNear;
                fp.binScale = binScale;
                // 1x: prepass visibility test and depth-bounded tiles. MSAA: own depth, so the
                // prepass depth range does not bound the samples of a tile.
                fp.flags = samples == 1u ? (1u | 2u) : (opaqueOnly ? 4u : 0u);
                (void)device_->uploadBuffer(fwdParamsBuf, &upload, sizeof(upload));

                rhi::RenderingAttachment color{};
                color.layout = rhi::TextureLayout::ColorAttachment;
                color.loadOp = rhi::LoadOp::Clear;
                color.storeOp = rhi::StoreOp::Store;
                color.clearColor = {{0.0f, 0.0f, 0.0f, 1.0f}};
                rhi::RenderingInfo ri{};
                ri.renderArea = {{0, 0}, vp};
                if (samples > 1u) {
                    color.texture = ctx.texture(rgMsaaColor);
                    color.storeOp = rhi::StoreOp::DontCare;
                    color.resolveTexture = ctx.texture(rgOpaqueHdr);
                    rhi::RenderingAttachment depth{};
                    depth.texture = ctx.texture(rgMsaaDepth);
                    depth.layout = rhi::TextureLayout::DepthStencilAttachment;
                    depth.loadOp = rhi::LoadOp::Clear;
                    depth.storeOp = rhi::StoreOp::DontCare;
                    depth.clearDepthStencil = {0.0f, 0u}; // reversed Z: far
                    ri.hasDepthAttachment = true;
                    ri.depthAttachment = depth;
                } else {
                    color.texture = ctx.texture(rgOpaqueHdr);
                }
                ri.colorAttachments = {color};

                cmd.beginRendering(ri);
                cmd.setViewport(Viewport{0.0f, 0.0f, static_cast<f32>(vp.width),
                                         static_cast<f32>(vp.height), 0.0f, 1.0f});
                cmd.setScissor(Rect2D{{0, 0}, vp});
                cmd.bindGraphicsPipeline(forwardOpaquePipelines_[level]);
                pushForwardParams(cmd);
                // Two-pass Hi-Z re-test also writes rescued clusters into IndirectDrawArgs
                cmd.drawIndirectCount(visPipeline_.indirectDrawArgsBuffer(), 0ull,
                                      visPipeline_.visibleCountBuffer(), 0ull,
                                      visPipeline_.maxClusters(), 16u);
                cmd.bindGraphicsPipeline(forwardSkyPipelines_[level]);
                pushForwardParams(cmd);
                cmd.draw(3u, 1u, 0u, 0u);
                cmd.endRendering();
            });

        rg.addPass(
            "VisibilityMotion", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(visOut.visBuffer, rhi::PipelineStage::ComputeShader);
                b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.writeStorageTexture(rgMotion);
            },
            [this, vp, resolveParamsBuf](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                ResolvePushConstants push{device_->getBufferDeviceAddress(resolveParamsBuf)};
                cmd.bindComputePipeline(visMotionPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });
    } else {
        rg.addPass(
            "VisibilityResolve_OpenPBR", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(visOut.visBuffer, rhi::PipelineStage::ComputeShader);
                b.readTexture(visOut.depthBuffer, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderRead,
                              rhi::TextureLayout::DepthStencilReadOnly);
                b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                readShadingInputs(b, rhi::PipelineStage::ComputeShader);
                if (useClusteredLights) {
                    b.readBuffer(rgClusterGrid, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                    b.readBuffer(rgClusterIndices, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                }
                b.writeStorageTexture(rgOpaqueHdr);
                b.writeStorageTexture(rgMotion);
            },
            [this, vp, frameSlot,
             makeResolveParams](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                const ResolveScenePointers rp = makeResolveParams(ctx);
                (void)device_->uploadBuffer(resolveParamsBuf_[frameSlot], &rp, sizeof(rp));
                ResolvePushConstants rpc{
                    device_->getBufferDeviceAddress(resolveParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(resolvePipeline_);
                cmd.pushConstants(rpc);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });
    }

    if (Status st = dispatchOpaqueLighting(fc, rgOpaqueHdr); !st.isOk()) {
        return st;
    }

    if (fc.useWboit) {
        addWboitPasses(fc, rgOpaqueHdr, fc.rgHdrRaw, "WboitAccum", "WboitRevealage");
    } else if (fc.useRasterRefraction) {
        graph::RgTextureHandle rgTransVis{};
        visPipeline_.addTranslucentPass(rg, *fc.scene, visOut, vp, rgTransVis);
        const auto rgHdrRaw = fc.rgHdrRaw;
        rg.addPass(
            "ScreenSpaceRefraction_BeerLambert", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgOpaqueHdr, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgTransVis, rhi::PipelineStage::ComputeShader);
                b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                readShadingInputs(b, rhi::PipelineStage::ComputeShader);
                b.writeStorageTexture(rgHdrRaw);
            },
            [this, cfg, sceneBufs, vp, frameSlot, rgOpaqueHdr, rgTransVis, rgHdrRaw,
             makeResolveParams](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                const u64 paramsAddr =
                    device_->getBufferDeviceAddress(ssRefractionParamsBuf_[frameSlot]);
                ScreenSpaceRefractionUploadGpu upload{};
                upload.shading = makeResolveParams(ctx);
                ScreenSpaceRefractionParamsGpu& sp = upload.params;
                sp.shadingAddr = paramsAddr + offsetof(ScreenSpaceRefractionUploadGpu, shading);
                sp.cameraAddr = sceneBufs.cameraAddr;
                sp.meshesAddr = sceneBufs.meshesAddr;
                sp.instancesAddr = sceneBufs.instancesAddr;
                sp.visibleClustersAddr =
                    device_->getBufferDeviceAddress(visPipeline_.visibleClustersBuffer());
                sp.materialsAddr = sceneBufs.materialsAddr;
                sp.lightsAddr = sceneBufs.lightsAddr;
                sp.skyAddr = sceneBufs.skyAddr;
                sp.lightCount = sceneBufs.lightCount;
                sp.opaqueHdrSampledIndex =
                    device_->textureInfo(ctx.texture(rgOpaqueHdr)).value().bindlessSampledIndex;
                sp.translucentVisSampledIndex =
                    device_->textureInfo(ctx.texture(rgTransVis)).value().bindlessSampledIndex;
                sp.linearSamplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
                sp.outHdrStorageIndex =
                    device_->textureInfo(ctx.texture(rgHdrRaw)).value().bindlessStorageIndex;
                sp.width = vp.width;
                sp.height = vp.height;
                sp.flags = (cfg->enableMultiScaleAtmosphere ? 1u : 0u) |
                           (cfg->enableVolumetricClouds ? 2u : 0u);
                (void)device_->uploadBuffer(ssRefractionParamsBuf_[frameSlot], &upload,
                                            sizeof(upload));
                ResolvePushConstants push{paramsAddr};
                cmd.bindComputePipeline(ssRefractionPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });
    }
    return Status::ok();
}

bool Renderer::usesVolumetricFog(const RenderSettings& settings) const noexcept {
    return settings.enableVolumetricFog && volumetricInjectPipeline_.valid() &&
           volumetricAccumPipeline_.valid() && volumetricCompositePipeline_.valid();
}

// ---------------------------------------------------------------------------------------------
// Render-resolution screen-space effects: Hi-Z SSR, froxel volumetric fog, light shafts
// ---------------------------------------------------------------------------------------------
void Renderer::recordScreenSpaceEffects(FrameContext& fc) {
    graph::RenderGraph& rg = fc.rg;
    const RenderSettings* cfg = &fc.settings;
    const Extent2D vp = fc.vp;
    const u32 frameSlot = fc.frameSlot;
    const auto sceneBufs = fc.sceneBufs;
    const VisibilityPassOutputs& visOut = fc.visOut;

    fc.rgHdrCurrent = fc.rgDenoisedOverride.valid() ? fc.rgDenoisedOverride : fc.rgHdrRaw;

    // Optional Mode 1 Hierarchical Hi-Z Screen-Space Reflections (SSR)
    fc.useSsr = isRasterMode(fc.effectiveMode) && cfg->enableSsr &&
                hizSsrPipeline_.valid() && !fc.rgDenoisedOverride.valid();
    if (fc.useSsr) {
        const auto rgHdrIn = fc.rgHdrCurrent;
        const auto rgHdrSsr = rg.createTexture("HdrWithHizSsr", fc.hdrDesc);
        rg.addPass(
            "HiZ_SSR_RayMarch", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(visOut.visBuffer, rhi::PipelineStage::ComputeShader);
                b.readTexture(visOut.depthBuffer, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderRead,
                              rhi::TextureLayout::DepthStencilReadOnly);
                b.readSampledTexture(visOut.hizPyramid, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgHdrIn, rhi::PipelineStage::ComputeShader);
                if (fc.rgGtao.valid()) {
                    b.readSampledTexture(fc.rgGtao, rhi::PipelineStage::ComputeShader);
                }
                b.readBuffer(visOut.visibleClusters, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.writeStorageTexture(rgHdrSsr);
            },
            [this, cfg, sceneBufs, vp, frameSlot, lightOpaque = fc.lightOpaque,
             visH = visOut.visBuffer, depthH = visOut.depthBuffer, hizH = visOut.hizPyramid,
             rgHdrIn, rgHdrSsr](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                auto sampled = [&](graph::RgTextureHandle h) {
                    return device_->textureInfo(ctx.texture(h)).value().bindlessSampledIndex;
                };
                HizSsrParamsGpu sp{};
                sp.cameraAddr = sceneBufs.cameraAddr;
                sp.meshesAddr = sceneBufs.meshesAddr;
                sp.instancesAddr = sceneBufs.instancesAddr;
                sp.visibleClustersAddr =
                    device_->getBufferDeviceAddress(visPipeline_.visibleClustersBuffer());
                sp.materialsAddr = sceneBufs.materialsAddr;
                sp.skyAddr = sceneBufs.skyAddr;
                sp.visBufferSampledIndex = sampled(visH);
                sp.depthSampledIndex = sampled(depthH);
                sp.hizSampledIndex = sampled(hizH);
                sp.hdrInSampledIndex = sampled(rgHdrIn);
                sp.linearSamplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
                sp.hdrOutStorageIndex =
                    device_->textureInfo(ctx.texture(rgHdrSsr)).value().bindlessStorageIndex;
                sp.width = vp.width;
                sp.height = vp.height;
                sp.intensity = cfg->ssrIntensity;
                sp.maxRoughness = cfg->ssrMaxRoughness;
                sp.maxDistance = cfg->ssrMaxDistance;
                sp.thickness = cfg->ssrThickness;
                // Uploaded by the visibility resolve / Forward+ pass recorded before this one.
                // Without the opaque lighting there is no IBL reflection to replace: SSR only adds.
                sp.resolveAddr =
                    lightOpaque ? device_->getBufferDeviceAddress(resolveParamsBuf_[frameSlot])
                                : 0ull;
                (void)device_->uploadBuffer(ssrParamsBuf_[frameSlot], &sp, sizeof(sp));
                ResolvePushConstants push{device_->getBufferDeviceAddress(ssrParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(hizSsrPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });
        fc.rgHdrCurrent = rgHdrSsr;
    }

    // Optional Froxel Volumetric Fog (3-pass: Inject -> Accumulate -> Composite)
    // Shadowing: RT (TLAS) in Hybrid/PT, VSM page table + physical pool or CSM atlas in raster.
    if (usesVolumetricFog(*cfg)) {
        constexpr u32 kFroxelW = 64u;
        constexpr u32 kFroxelH = 36u;
        constexpr u32 kFroxelSlices = 32u;

        rhi::TextureDesc froxelDesc{};
        froxelDesc.extent = {kFroxelW, kFroxelH * kFroxelSlices, 1u};
        froxelDesc.format = rhi::Format::RGBA16_FLOAT;
        froxelDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
        const auto rgFroxelScatter = rg.createTexture("VolumetricFroxelScatter", froxelDesc);
        const auto rgFroxelAccum = rg.createTexture("VolumetricFroxelAccum", froxelDesc);
        const auto rgHdrFogged = rg.createTexture("HdrVolumetricFogged", fc.hdrDesc);
        const auto rgHdrIn = fc.rgHdrCurrent;
        const auto rgCsmAtlas = fc.rgCsmAtlasForFog;

        const bool useRtFogShadows = !isRasterMode(fc.effectiveMode) &&
                                     rtScene_ != nullptr && rtScene_->isReady();
        const auto rgVsmPool = fc.rgVsmPool;
        const auto rgVsmPageTable = fc.rgVsmPageTable;
        const bool useVsmFogShadows =
            !useRtFogShadows && fc.useVsm && rgVsmPool.valid() && rgVsmPageTable.valid();
        const bool useCsmFogShadows = !useRtFogShadows && !useVsmFogShadows && rgCsmAtlas.valid();
        // Fog base height is camera-relative in the shader (worldBaseHeight - cameraWorldZ)
        const f32 fogBaseRel = static_cast<f32>(static_cast<f64>(cfg->fogBaseHeight) -
                                                fc.camera->worldPosition().z);
        const auto csmViewProj = fc.csmViewProj;
        const auto csmSplits = fc.csmSplits;
        const u32 smAtlasRes = shadowMapResolution_ * 2u;
        // Density noise anchored to the world (VolumetricFog.slang, fogNoiseCoord): camera world
        // position in noise space (0.12 per metre, Y-up axes), wrapped in double precision so
        // that the float coordinates keep their precision far from the origin.
        const auto fogNoiseOrigin = [&]() {
            constexpr f64 kNoisePerUnit = 0.12 * 0.01;
            constexpr f64 kNoiseWrap = 4096.0;
            const cyskalyr::DVec3& w = fc.camera->worldPosition();
            return std::array<f32, 3>{
                static_cast<f32>(std::fmod(w.y * kNoisePerUnit, kNoiseWrap)),
                static_cast<f32>(std::fmod(w.z * kNoisePerUnit, kNoiseWrap)),
                static_cast<f32>(std::fmod(-w.x * kNoisePerUnit, kNoiseWrap))};
        }();

        rg.addPass(
            "VolumetricFog_Inject", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                if (useCsmFogShadows) {
                    b.readTexture(rgCsmAtlas, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderRead,
                                  rhi::TextureLayout::DepthStencilReadOnly);
                }
                if (useVsmFogShadows) {
                    b.readTexture(rgVsmPool, rhi::PipelineStage::ComputeShader,
                                  rhi::AccessFlags::ShaderRead,
                                  rhi::TextureLayout::DepthStencilReadOnly);
                    b.readBuffer(rgVsmPageTable, rhi::PipelineStage::ComputeShader,
                                 rhi::AccessFlags::ShaderRead);
                }
                b.writeStorageTexture(rgFroxelScatter);
            },
            [this, cfg, sceneBufs, csmViewProj, csmSplits, vp, frameSlot, smAtlasRes,
             fogNoiseOrigin, useRtFogShadows, useCsmFogShadows, useVsmFogShadows, fogBaseRel,
             rgCsmAtlas,
             rgVsmPool, rgFroxelScatter, rgFroxelAccum,
             depthH = visOut.depthBuffer, rgHdrIn,
             rgHdrFogged](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                auto info = [&](graph::RgTextureHandle h) {
                    return device_->textureInfo(ctx.texture(h)).value();
                };
                VolumetricFogParamsGpu fp{};
                fp.cameraAddr = sceneBufs.cameraAddr;
                fp.skyAddr = sceneBufs.skyAddr;
                fp.rtMeshesAddr = useRtFogShadows ? rtScene_->rtMeshesAddr() : 0ull;
                fp.rtInstancesAddr = useRtFogShadows ? rtScene_->rtInstancesAddr() : 0ull;
                fp.materialsAddr = sceneBufs.materialsAddr;
                for (u32 c = 0u; c < 4u; ++c) {
                    fp.cascadeViewProj[c] = csmViewProj[c];
                }
                fp.cascadeSplits = csmSplits;
                fp.fogParams = {cfg->fogDensity, cfg->fogHeightFalloff, cfg->fogAnisotropy,
                                fogBaseRel};
                // Froxel range: 25 cm .. 120 m. Beyond it the composite pass continues the
                // height fog analytically (VolumetricFog.slang, heightFogOpticalDepth).
                fp.rangeParams = {25.0f, 12000.0f, static_cast<f32>(smAtlasRes), 0.0f};
                fp.froxelW = kFroxelW;
                fp.froxelH = kFroxelH;
                fp.froxelSlices = kFroxelSlices;
                fp.tlasIndex =
                    useRtFogShadows ? rtScene_->tlasBindlessIndex() : kInvalidBindlessIndex;
                fp.shadowMapSampledIndex =
                    useCsmFogShadows ? info(rgCsmAtlas).bindlessSampledIndex : kInvalidBindlessIndex;
                fp.shadowSamplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
                fp.scatterStorageIndex = info(rgFroxelScatter).bindlessStorageIndex;
                fp.scatterSampledIndex = info(rgFroxelScatter).bindlessSampledIndex;
                fp.accumStorageIndex = info(rgFroxelAccum).bindlessStorageIndex;
                fp.accumSampledIndex = info(rgFroxelAccum).bindlessSampledIndex;
                fp.depthSampledIndex = info(depthH).bindlessSampledIndex;
                fp.hdrInSampledIndex = info(rgHdrIn).bindlessSampledIndex;
                fp.hdrOutStorageIndex = info(rgHdrFogged).bindlessStorageIndex;
                fp.width = vp.width;
                fp.height = vp.height;
                fp.flags = ((useRtFogShadows || useCsmFogShadows || useVsmFogShadows) ? 1u : 0u) |
                           (useVsmFogShadows ? 2u : 0u);
                fp.vsmPageTableAddr =
                    useVsmFogShadows ? device_->getBufferDeviceAddress(vsmPageTableBuf_) : 0ull;
                fp.vsmPhysicalPoolSampledIndex =
                    useVsmFogShadows ? info(rgVsmPool).bindlessSampledIndex : kInvalidBindlessIndex;
                fp.noiseOrigin[0] = fogNoiseOrigin[0];
                fp.noiseOrigin[1] = fogNoiseOrigin[1];
                fp.noiseOrigin[2] = fogNoiseOrigin[2];

                (void)device_->uploadBuffer(volumetricFogParamsBuf_[frameSlot], &fp, sizeof(fp));
                ResolvePushConstants push{
                    device_->getBufferDeviceAddress(volumetricFogParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(volumetricInjectPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((kFroxelW + 7u) / 8u, (kFroxelH + 3u) / 4u, (kFroxelSlices + 3u) / 4u);
            });

        rg.addPass(
            "VolumetricFog_Accumulate", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgFroxelScatter, rhi::PipelineStage::ComputeShader);
                b.writeStorageTexture(rgFroxelAccum);
            },
            [this, frameSlot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                ResolvePushConstants push{
                    device_->getBufferDeviceAddress(volumetricFogParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(volumetricAccumPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((kFroxelW + 7u) / 8u, (kFroxelH + 7u) / 8u, 1u);
            });

        rg.addPass(
            "VolumetricFog_Composite", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgFroxelAccum, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgHdrIn, rhi::PipelineStage::ComputeShader);
                b.readTexture(visOut.depthBuffer, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderRead,
                              rhi::TextureLayout::DepthStencilReadOnly);
                b.writeStorageTexture(rgHdrFogged);
            },
            [this, vp, frameSlot](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                ResolvePushConstants push{
                    device_->getBufferDeviceAddress(volumetricFogParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(volumetricCompositePipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });
        fc.rgHdrCurrent = rgHdrFogged;
    }

    // Optional Volumetric Screen-Space Light Shafts / God Rays
    fc.useLightShafts = cfg->enableLightShafts && lightShaftsPipeline_.valid();
    if (fc.useLightShafts) {
        const cyskalyr::Vec3 sunDir = sunDirection(*fc.scene);
        const cyskalyr::Vec4 sunFar = {sunDir.x * 1000.0f, sunDir.y * 1000.0f, sunDir.z * 1000.0f,
                                       1.0f};
        const cyskalyr::Vec4 sunClip = fc.camGpu.viewProj * sunFar;
        const f32 sunVis = (sunClip.w > 1e-4f) ? 1.0f : 0.0f;
        const f32 sunUvX = (sunClip.w > 1e-4f) ? ((sunClip.x / sunClip.w) * 0.5f + 0.5f) : 0.5f;
        const f32 sunUvY = (sunClip.w > 1e-4f) ? ((sunClip.y / sunClip.w) * 0.5f + 0.5f) : 0.5f;

        const auto rgHdrIn = fc.rgHdrCurrent;
        const auto rgHdrShafts = rg.createTexture("HdrLightShafts", fc.hdrDesc);
        rg.addPass(
            "LightShafts_GodRays", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgHdrIn, rhi::PipelineStage::ComputeShader);
                b.readTexture(visOut.depthBuffer, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderRead,
                              rhi::TextureLayout::DepthStencilReadOnly);
                b.writeStorageTexture(rgHdrShafts);
            },
            [this, cfg, vp, sunUvX, sunUvY, sunVis, rgHdrIn, depthH = visOut.depthBuffer,
             rgHdrShafts](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                LightShaftsPushGpu lsp{};
                lsp.hdrInSampledIndex =
                    device_->textureInfo(ctx.texture(rgHdrIn)).value().bindlessSampledIndex;
                lsp.depthSampledIndex =
                    device_->textureInfo(ctx.texture(depthH)).value().bindlessSampledIndex;
                lsp.linearSamplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
                lsp.hdrOutStorageIndex =
                    device_->textureInfo(ctx.texture(rgHdrShafts)).value().bindlessStorageIndex;
                lsp.width = vp.width;
                lsp.height = vp.height;
                lsp.sunUvX = sunUvX;
                lsp.sunUvY = sunUvY;
                lsp.intensity = cfg->lightShaftIntensity;
                lsp.decay = cfg->lightShaftDecay;
                lsp.density = cfg->lightShaftDensity;
                lsp.sunVisibility = sunVis;
                cmd.bindComputePipeline(lightShaftsPipeline_);
                cmd.pushConstants(lsp);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });
        fc.rgHdrCurrent = rgHdrShafts;
    }
}

// Depth of Field + Motion Blur at `extent` (render resolution: they need the render-resolution
// depth and motion vectors). With an upscaler they run BEFORE the upscale, otherwise after bloom.
void Renderer::recordDepthOfFieldAndMotionBlur(FrameContext& fc, Extent2D extent) {
    graph::RenderGraph& rg = fc.rg;
    const RenderSettings* cfg = &fc.settings;
    const u32 frameSlot = fc.frameSlot;
    const auto sceneBufs = fc.sceneBufs;
    rhi::TextureDesc desc = fc.hdrDesc;
    desc.extent = {extent.width, extent.height, 1u};
    const auto depthH = fc.visOut.depthBuffer;

    // 7b. Physical Depth of Field (Thin-lens CoC + 16-tap Vogel bokeh gather)
    if (cfg->enableDepthOfField && dofPipeline_.valid() && depthH.valid()) {
        const auto rgHdrIn = fc.rgHdrCurrent;
        const auto rgHdrDof = rg.createTexture("HdrDepthOfField", desc);
        rg.addPass(
            "DepthOfField_Bokeh", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgHdrIn, rhi::PipelineStage::ComputeShader);
                b.readTexture(depthH, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderRead,
                              rhi::TextureLayout::DepthStencilReadOnly);
                b.writeStorageTexture(rgHdrDof);
            },
            [this, cfg, sceneBufs, extent, frameSlot, rgHdrIn, depthH,
             rgHdrDof](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                DepthOfFieldParamsGpu dp{};
                dp.cameraAddr = sceneBufs.cameraAddr;
                dp.hdrInSampledIndex =
                    device_->textureInfo(ctx.texture(rgHdrIn)).value().bindlessSampledIndex;
                dp.depthSampledIndex =
                    device_->textureInfo(ctx.texture(depthH)).value().bindlessSampledIndex;
                dp.linearSamplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
                dp.hdrOutStorageIndex =
                    device_->textureInfo(ctx.texture(rgHdrDof)).value().bindlessStorageIndex;
                dp.width = extent.width;
                dp.height = extent.height;
                dp.focusDistance = cfg->dofFocusDistance;
                dp.apertureFStop = cfg->dofApertureFStop;
                dp.focalLengthMm = cfg->dofFocalLengthMm;
                dp.maxBlurPixels = cfg->dofMaxBlurPixels;
#if defined(CYVEYL_ENABLE_CYNDOF)
                if(cfg->cyndofWeights && !(cfg->cyndofWeights & 7u) && dp.focusDistance > .1f*dp.focalLengthMm &&
                   dp.focalLengthMm>0 && dp.apertureFStop>0 && dp.maxBlurPixels>0 && dp.maxBlurPixels<=24){
                    dp.pad0=static_cast<u32>(cfg->cyndofWeights);
                    dp.pad1=static_cast<u32>(cfg->cyndofWeights>>32);
                }
#endif
                (void)device_->uploadBuffer(dofParamsBuf_[frameSlot], &dp, sizeof(dp));
                ResolvePushConstants push{device_->getBufferDeviceAddress(dofParamsBuf_[frameSlot])};
                cmd.bindComputePipeline(dofPipeline_);
                cmd.pushConstants(push);
                cmd.dispatch((extent.width + 7u) / 8u, (extent.height + 7u) / 8u, 1u);
            });
        fc.rgHdrCurrent = rgHdrDof;
    }

    // 7c. Camera & Per-Object Velocity Motion Blur
    if (cfg->enableMotionBlur && motionBlurPipeline_.valid() && fc.rgMotion.valid()) {
        const auto rgHdrIn = fc.rgHdrCurrent;
        const auto rgMotion = fc.rgMotion;
        const auto rgHdrMb = rg.createTexture("HdrMotionBlur", desc);
        rg.addPass(
            "MotionBlur_Velocity", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgHdrIn, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgMotion, rhi::PipelineStage::ComputeShader);
                b.writeStorageTexture(rgHdrMb);
            },
            [this, cfg, extent, rgHdrIn, rgMotion, rgHdrMb](const graph::RenderGraphContext& ctx,
                                                            rhi::CommandList& cmd) {
                MotionBlurPushGpu mb{};
                mb.hdrInSampledIndex =
                    device_->textureInfo(ctx.texture(rgHdrIn)).value().bindlessSampledIndex;
                mb.motionSampledIndex =
                    device_->textureInfo(ctx.texture(rgMotion)).value().bindlessSampledIndex;
                mb.linearSamplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
                mb.hdrOutStorageIndex =
                    device_->textureInfo(ctx.texture(rgHdrMb)).value().bindlessStorageIndex;
                mb.width = extent.width;
                mb.height = extent.height;
                mb.strength = cfg->motionBlurStrength;
                mb.maxVelocityPixels = cfg->motionBlurMaxPixels;
                cmd.bindComputePipeline(motionBlurPipeline_);
                cmd.pushConstants(mb);
                cmd.dispatch((extent.width + 7u) / 8u, (extent.height + 7u) / 8u, 1u);
            });
        fc.rgHdrCurrent = rgHdrMb;
    }
}

// ---------------------------------------------------------------------------------------------
// Frame data (cyveyl/renderer/FrameData.h): images of the requested FrameDataMask
// ---------------------------------------------------------------------------------------------
void Renderer::createFrameDataImages(FrameContext& fc) {
    FrameDataImages& fd = fc.blackboard.frameData;
    fd = {};
    const FrameDataMask mask = fc.frameDataMask;
    if (mask == FrameDataMask::None) {
        return;
    }
    graph::RenderGraph& rg = fc.rg;
    const Extent2D vp = fc.vp;
    auto make = [&](const char* name, rhi::Format format) {
        rhi::TextureDesc d{};
        d.extent = {vp.width, vp.height, 1u};
        d.format = format;
        d.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                  rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
        return rg.createTexture(name, d);
    };
    if (hasAny(mask, FrameDataMask::Guides)) {
        fd.diffuseAlbedo = make("FrameDataDiffuseAlbedo", rhi::Format::RGBA16_FLOAT);
        fd.specularAlbedo = make("FrameDataSpecularAlbedo", rhi::Format::RGBA16_FLOAT);
        fd.normalRoughness = make("FrameDataNormalRoughness", rhi::Format::RGBA16_FLOAT);
        fd.material = make("FrameDataMaterial", rhi::Format::RGBA16_FLOAT);
        fd.worldPosition = make("FrameDataWorldPosition", rhi::Format::RGBA32_FLOAT);
        fd.viewDepth = make("FrameDataViewDepth", rhi::Format::R32_FLOAT);
        fd.emission = make("FrameDataEmission", rhi::Format::RGBA16_FLOAT);
    }
    if (hasAny(mask, FrameDataMask::DiffuseSpecular)) {
        fd.diffuseRadiance = make("FrameDataDiffuseRadiance", rhi::Format::RGBA16_FLOAT);
        fd.specularRadiance = make("FrameDataSpecularRadiance", rhi::Format::RGBA16_FLOAT);
    }
    if (hasAny(mask, FrameDataMask::ReactiveMask)) {
        fd.reactiveMask = make("FrameDataReactiveMask", rhi::Format::RGBA16_FLOAT);
        const auto rgMask = fd.reactiveMask;
        rg.addPass(
            "FrameDataClearReactiveMask", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.writeTexture(rgMask, rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferWrite,
                               rhi::TextureLayout::TransferDst);
            },
            [rgMask](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                rhi::ClearColorValue zero{};
                zero.rgba = {0.0f, 0.0f, 0.0f, 0.0f};
                cmd.clearColorTexture(ctx.texture(rgMask), rhi::TextureLayout::TransferDst, zero);
            });
    }
}

// Guides from the visibility buffer, after the lighting passes (it demodulates in place the
// diffuse / specular radiance written by ReSTIR GI), before TransparentAndVolumetric.
void Renderer::recordFrameGuides(FrameContext& fc) {
    FrameDataImages& fd = fc.blackboard.frameData;
    if (!hasAny(fc.frameDataMask, FrameDataMask::Guides) || !fc.visOut.visBuffer.valid()) {
        return;
    }
    const bool demodulate = fd.diffuseRadiance.valid() && fc.rgDirectDiffuse.valid();
    if (!demodulate) {
        // Requested but not written this frame (technique without the split): not exposed
        fd.diffuseRadiance = {};
        fd.specularRadiance = {};
    }
    graph::RenderGraph& rg = fc.rg;
    const Extent2D vp = fc.vp;
    const auto sceneBufs = fc.sceneBufs;
    const auto visH = fc.visOut.visBuffer;
    const auto visClusters = fc.visOut.visibleClusters;
    const FrameDataImages images = fd;
    rg.addPass(
        "FrameDataGuides", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(visH, rhi::PipelineStage::ComputeShader);
            b.readBuffer(visClusters, rhi::PipelineStage::ComputeShader,
                         rhi::AccessFlags::ShaderRead);
            for (graph::RgTextureHandle h :
                 {images.diffuseAlbedo, images.specularAlbedo, images.normalRoughness,
                  images.material, images.worldPosition, images.viewDepth, images.emission}) {
                b.writeStorageTexture(h);
            }
            if (demodulate) {
                for (graph::RgTextureHandle h : {images.diffuseRadiance, images.specularRadiance}) {
                    b.writeTexture(h, rhi::PipelineStage::ComputeShader,
                                   rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite,
                                   rhi::TextureLayout::General);
                }
            }
        },
        [this, vp, sceneBufs, visH, images, demodulate](const graph::RenderGraphContext& ctx,
                                                        rhi::CommandList& cmd) {
            auto storage = [&](graph::RgTextureHandle h) {
                return device_->textureInfo(ctx.texture(h)).value().bindlessStorageIndex;
            };
            FrameGuidesPushGpu pc{};
            pc.cameraAddr = sceneBufs.cameraAddr;
            pc.meshesAddr = sceneBufs.meshesAddr;
            pc.instancesAddr = sceneBufs.instancesAddr;
            pc.visibleClustersAddr =
                device_->getBufferDeviceAddress(visPipeline_.visibleClustersBuffer());
            pc.materialsAddr = sceneBufs.materialsAddr;
            pc.visBufferSampledIndex =
                device_->textureInfo(ctx.texture(visH)).value().bindlessSampledIndex;
            pc.outDiffuseAlbedo = storage(images.diffuseAlbedo);
            pc.outSpecularAlbedo = storage(images.specularAlbedo);
            pc.outNormalRoughness = storage(images.normalRoughness);
            pc.outMaterial = storage(images.material);
            pc.outWorldPosition = storage(images.worldPosition);
            pc.outViewDepth = storage(images.viewDepth);
            pc.outEmission = storage(images.emission);
            pc.width = vp.width;
            pc.height = vp.height;
            if (demodulate) {
                pc.ioDiffuseRadiance = storage(images.diffuseRadiance);
                pc.ioSpecularRadiance = storage(images.specularRadiance);
            }
            cmd.bindComputePipeline(frameGuidesPipeline_);
            cmd.pushConstants(pc);
            cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
        });
}

// ---------------------------------------------------------------------------------------------
// Temporal reconstruction (UpscalerHook OR native TAA) + auto-exposure + bloom + DoF/MB + overlays
// ---------------------------------------------------------------------------------------------
Status Renderer::recordTemporalAndPost(FrameContext& fc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.recordTemporalAndPost");
    graph::RenderGraph& rg = fc.rg;
    FrameBlackboard& bb = fc.blackboard;
    const RenderSettings* cfg = &fc.settings;
    const Extent2D vp = fc.vp;
    const Extent2D displayVp = fc.displayVp;
    const rhi::TextureDesc& hdrDesc = fc.hdrDesc;
    const auto rgMotion = fc.rgMotion;

    fc.postVp = vp;
    fc.postHdrDesc = hdrDesc;
    if (reconstructionHook_ != nullptr) {
        // DoF and motion blur need render-resolution depth/motion: run them before the hook
        recordDepthOfFieldAndMotionBlur(fc, vp);

        fc.postVp = displayVp;
        fc.postHdrDesc.extent = {displayVp.width, displayVp.height, 1u};
        const auto rgReconOut = rg.createTexture("ReconstructionHookOut", fc.postHdrDesc);
        ReconstructionInputs rIn{};
        rIn.colorHdr = fc.rgHdrCurrent;
        rIn.motionVectors = rgMotion;
        rIn.depth = fc.visOut.depthBuffer;
        rIn.frameData = bb.frameData;
        rIn.params = bb.frameParams;
        rIn.outputHdr = rgReconOut;
        rIn.renderExtent = vp;
        rIn.displayExtent = displayVp;
        rIn.mode = fc.effectiveMode;
        rIn.frameIndex = fc.camera->frameIndex();
        rIn.frameSlot = fc.frameSlot;
        rIn.resetHistory = bb.frameParams.resetHistory;
        fc.usedReconstructionHook = true;
        fc.reconstructionHook = reconstructionHook_;
        Status st = reconstructionHook_->addReconstructionPasses(rg, rIn);
        if (!st.isOk()) {
            return st;
        }
        fc.rgHdrCurrent = rgReconOut;
        fc.reconWritten = true;
    } else if (upscalerHook_ != nullptr) {
        // DoF and motion blur need render-resolution depth/motion: run them before the upscale
        recordDepthOfFieldAndMotionBlur(fc, vp);

        // Upscaler history: own validity flag, reset on hook / mode / extent change or when the
        // previous frame did not run the upscaler.
        const bool keyMatches = upscalerHistoryHook_ == upscalerHook_ &&
                                upscalerHistoryMode_ == fc.effectiveMode &&
                                upscalerHistoryRenderExtent_ == vp &&
                                upscalerHistoryDisplayExtent_ == displayVp;
        fc.postVp = displayVp;
        fc.postHdrDesc.extent = {displayVp.width, displayVp.height, 1u};
        const auto rgUpscaled = rg.createTexture("UpscalerHookOut", fc.postHdrDesc);
        UpscalerInputs uIn{};
        uIn.inputHdr = fc.rgHdrCurrent;
        uIn.motionVectors = rgMotion;
        uIn.linearDepth =
            fc.rgLinearDepthForHooks.valid() ? fc.rgLinearDepthForHooks : fc.visOut.depthBuffer;
        uIn.outUpscaledHdr = rgUpscaled;
        uIn.renderExtent = vp;
        uIn.displayExtent = displayVp;
        uIn.jitterNdcX = fc.camera->currentJitterNdc().x;
        uIn.jitterNdcY = fc.camera->currentJitterNdc().y;
        uIn.frameIndex = fc.camera->frameIndex();
        uIn.resetHistory = !(upscalerHistoryValid_ && keyMatches);
        uIn.depthIsReversedZAttachment = !fc.rgLinearDepthForHooks.valid();
        fc.usedUpscalerHook = true;
        fc.upscalerHook = upscalerHook_;
        Status st = upscalerHook_->addUpscalePasses(rg, uIn);
        if (!st.isOk()) {
            return st;
        }
        fc.rgHdrCurrent = rgUpscaled;
        fc.upscalerWritten = true;
    } else if (cfg->enableTaa) {
        Status st = ensureTaaHistory(vp);
        if (!st.isOk()) {
            return st;
        }
        const bool histValid = taaHistoryValid_ && taaHistoryMode_ == fc.effectiveMode;
        const auto rgTaaHistory = rg.importTexture(
            "TaaHistory", taaHistoryTex_, hdrDesc,
            histValid ? rhi::TextureLayout::ShaderReadOnly : rhi::TextureLayout::Undefined,
            rhi::TextureLayout::ShaderReadOnly);
        const auto rgHdrTaa = rg.createTexture("HdrTaaResolved", hdrDesc);
        const auto rgHdrIn = fc.rgHdrCurrent;

        rg.addPass(
            "TAA", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgHdrIn, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgMotion, rhi::PipelineStage::ComputeShader);
                if (histValid) {
                    b.readSampledTexture(rgTaaHistory, rhi::PipelineStage::ComputeShader);
                }
                b.writeStorageTexture(rgHdrTaa);
            },
            [this, vp, histValid, rgHdrIn, rgTaaHistory, rgMotion,
             rgHdrTaa](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                TaaPushConstants tpc{};
                tpc.currentHdrSampledIndex =
                    device_->textureInfo(ctx.texture(rgHdrIn)).value().bindlessSampledIndex;
                tpc.historyHdrSampledIndex =
                    device_->textureInfo(ctx.texture(rgTaaHistory)).value().bindlessSampledIndex;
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
                    device_->textureInfo(ctx.texture(rgTaaHistory)).value().bindlessStorageIndex;
                copyPc.width = vp.width;
                copyPc.height = vp.height;
                copyPc.historyValid = 0u;
                cmd.bindComputePipeline(taaPipeline_);
                cmd.pushConstants(copyPc);
                cmd.dispatch((vp.width + 7u) / 8u, (vp.height + 7u) / 8u, 1u);
            });
        fc.rgHdrCurrent = rgHdrTaa;
        fc.taaWritten = true;
    }

    const Extent2D postVp = fc.postVp;

    // PostReconstruction (image enhancement at display resolution, before auto-exposure)
    bb.hdrColorTarget = fc.rgHdrCurrent;
    bb.renderExtent = postVp;
    if (postVp != vp) {
        bb.depthBuffer = {};
    }
    {
        Status st = dispatchExtensions(RenderStage::PostReconstruction, rg, bb,
                                       fc.extensionInvocations);
        if (!st.isOk()) {
            return st;
        }
    }

    // 6. Auto-Exposure Pass (256-bin Log-Luminance Trimmed Histogram OR Legacy 8x8 fallback)
    rhi::BufferDesc expDummy{};
    const auto rgExpBuf = fc.rgExpBuf;
    fc.useHistAutoExp = cfg->enableAutoExposure && cfg->enableHistogramAutoExposure &&
                        autoExposureHistPipeline_.valid() && autoExposureReducePipeline_.valid() &&
                        autoExposureHistBuf_.valid();
    if (fc.useHistAutoExp) {
        const auto rgHistBuf =
            rg.importBuffer("AutoExposureHistogram", autoExposureHistBuf_, expDummy);
        const auto rgHdrIn = fc.rgHdrCurrent;
        auto makeHistPush = [this, cfg, postVp,
                             range = autoExposureRange(*cfg)](u32 hdrSampledIndex) {
            HistogramExposurePushGpu hp{};
            hp.histogramBufferAddr = device_->getBufferDeviceAddress(autoExposureHistBuf_);
            hp.exposureBufferAddr = device_->getBufferDeviceAddress(exposureBuf_);
            hp.hdrSampledIndex = hdrSampledIndex;
            hp.width = postVp.width;
            hp.height = postVp.height;
            hp.minLogLum = range.minLogLum;
            hp.invLogLumRange = 1.0f / (range.maxLogLum - range.minLogLum);
            hp.adaptSpeed = autoExposureBlend(cfg->deltaTime);
            hp.exposureBias = cfg->exposureBias;
            hp.minExposure = range.minExposure;
            hp.maxExposure = range.maxExposure;
            hp.minLuminance = range.minLuminance;
            return hp;
        };
        rg.addPass(
            "AutoExposure_Histogram256", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgHdrIn, rhi::PipelineStage::ComputeShader);
                b.writeBuffer(rgHistBuf, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            },
            [this, postVp, makeHistPush, rgHdrIn](const graph::RenderGraphContext& ctx,
                                                  rhi::CommandList& cmd) {
                const auto hp = makeHistPush(
                    device_->textureInfo(ctx.texture(rgHdrIn)).value().bindlessSampledIndex);
                cmd.bindComputePipeline(autoExposureHistPipeline_);
                cmd.pushConstants(hp);
                cmd.dispatch((postVp.width + 15u) / 16u, (postVp.height + 15u) / 16u, 1u);
            });
        rg.addPass(
            "AutoExposure_Reduce256", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.writeBuffer(rgHistBuf, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
                b.writeBuffer(rgExpBuf, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            },
            [this, makeHistPush, rgHdrIn](const graph::RenderGraphContext& ctx,
                                          rhi::CommandList& cmd) {
                const auto hp = makeHistPush(
                    device_->textureInfo(ctx.texture(rgHdrIn)).value().bindlessSampledIndex);
                cmd.bindComputePipeline(autoExposureReducePipeline_);
                cmd.pushConstants(hp);
                cmd.dispatch(1u, 1u, 1u);
            });
    } else if (cfg->enableAutoExposure) {
        const auto rgHdrIn = fc.rgHdrCurrent;
        rg.addPass(
            "AutoExposure", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgHdrIn, rhi::PipelineStage::ComputeShader);
                b.writeBuffer(rgExpBuf, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::ShaderRead);
            },
            [this, cfg, postVp, rgHdrIn](const graph::RenderGraphContext& ctx,
                                         rhi::CommandList& cmd) {
                AutoExposurePushConstants epc{};
                epc.exposureBufferAddr = device_->getBufferDeviceAddress(exposureBuf_);
                epc.hdrSampledIndex =
                    device_->textureInfo(ctx.texture(rgHdrIn)).value().bindlessSampledIndex;
                epc.width = postVp.width;
                epc.height = postVp.height;
                epc.adaptSpeed = autoExposureBlend(cfg->deltaTime);
                epc.exposureBias = cfg->exposureBias;
                const AutoExposureRange range = autoExposureRange(*cfg);
                epc.minExposure = range.minExposure;
                epc.maxExposure = range.maxExposure;
                epc.minLuminance = range.minLuminance;
                cmd.bindComputePipeline(autoExposurePipeline_);
                cmd.pushConstants(epc);
                cmd.dispatch(1u, 1u, 1u);
            });
    }

    // 7. Bloom Pass (optional)
    if (cfg->enableBloom) {
        const auto rgHdrIn = fc.rgHdrCurrent;
        const auto rgBloomTemp = rg.createTexture("BloomExtractBlur", fc.postHdrDesc);
        const auto rgHdrBloomed = rg.createTexture("HdrBloomed", fc.postHdrDesc);
        rg.addPass(
            "BloomExtractBlur", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgHdrIn, rhi::PipelineStage::ComputeShader);
                b.writeStorageTexture(rgBloomTemp);
            },
            [this, cfg, postVp, rgHdrIn, rgBloomTemp](const graph::RenderGraphContext& ctx,
                                                      rhi::CommandList& cmd) {
                BloomPushConstants bpc{};
                bpc.srcSampledIndex =
                    device_->textureInfo(ctx.texture(rgHdrIn)).value().bindlessSampledIndex;
                bpc.dstStorageIndex =
                    device_->textureInfo(ctx.texture(rgBloomTemp)).value().bindlessStorageIndex;
                bpc.width = postVp.width;
                bpc.height = postVp.height;
                bpc.threshold = cfg->bloomThreshold;
                bpc.intensity = cfg->bloomIntensity;
                bpc.passMode = 0u;
                cmd.bindComputePipeline(bloomPipeline_);
                cmd.pushConstants(bpc);
                cmd.dispatch((postVp.width + 7u) / 8u, (postVp.height + 7u) / 8u, 1u);
            });
        rg.addPass(
            "BloomComposite", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgHdrIn, rhi::PipelineStage::ComputeShader);
                b.readSampledTexture(rgBloomTemp, rhi::PipelineStage::ComputeShader);
                b.writeStorageTexture(rgHdrBloomed);
            },
            [this, cfg, postVp, rgHdrIn, rgBloomTemp,
             rgHdrBloomed](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                BloomPushConstants bpc{};
                bpc.srcSampledIndex =
                    device_->textureInfo(ctx.texture(rgHdrIn)).value().bindlessSampledIndex;
                bpc.dstStorageIndex =
                    device_->textureInfo(ctx.texture(rgHdrBloomed)).value().bindlessStorageIndex;
                bpc.bloomSampledIndex =
                    device_->textureInfo(ctx.texture(rgBloomTemp)).value().bindlessSampledIndex;
                bpc.width = postVp.width;
                bpc.height = postVp.height;
                bpc.threshold = cfg->bloomThreshold;
                bpc.intensity = cfg->bloomIntensity;
                bpc.passMode = 1u;
                cmd.bindComputePipeline(bloomPipeline_);
                cmd.pushConstants(bpc);
                cmd.dispatch((postVp.width + 7u) / 8u, (postVp.height + 7u) / 8u, 1u);
            });
        fc.rgHdrCurrent = rgHdrBloomed;
    }

    // Without upscaler: DoF + motion blur after bloom (historical order, render == post res)
    if (upscalerHook_ == nullptr && reconstructionHook_ == nullptr) {
        recordDepthOfFieldAndMotionBlur(fc, vp);
    }

    // DebugOverlay (Cyphys/CyPhonyr debug shapes & lines before ToneMap AgX)
    bb.hdrColorTarget = fc.rgHdrCurrent;
    bb.renderExtent = postVp;
    if (postVp != vp) {
        bb.depthBuffer = {};
    }
    Status st = dispatchExtensions(RenderStage::DebugOverlay, rg, bb, fc.extensionInvocations);
    if (!st.isOk()) {
        return st;
    }

    recordToneMapAndLens(fc);

    // UiOverlay (In-game HUD & CyUI/ImGui viewport overlay after ToneMap AgX)
    return dispatchExtensions(RenderStage::UiOverlay, rg, bb, fc.extensionInvocations);
}

// AgX / ACES Tone Mapping + sRGB OETF + Optional 3D Color Grading LUT (+ FXAA / lens FX)
void Renderer::recordToneMapAndLens(FrameContext& fc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.recordToneMapAndLens");
    graph::RenderGraph& rg = fc.rg;
    const RenderSettings* cfg = &fc.settings;
    const Extent2D postVp = fc.postVp;
    const auto rgOutLdr = fc.rgOutLdr;
    const auto rgHdrIn = fc.rgHdrCurrent;
    const auto rgExpBuf = fc.rgExpBuf;

    fc.useFxaaLens = fxaaLensPipeline_.valid() &&
                     (cfg->enableFxaa || cfg->chromaticAberration > 1e-5f ||
                      cfg->vignetteIntensity > 1e-5f || cfg->filmGrainIntensity > 1e-5f);

    // FrameDataMask::FinalWithoutUi: the final image goes to a persistent image, then is copied
    // texel for texel to the target (whose UiOverlay passes draw the interface).
    graph::RgTextureHandle rgFinal = rgOutLdr;
    if (hasAny(fc.frameDataMask, FrameDataMask::FinalWithoutUi)) {
        const rhi::Format outFormat = fc.outFormat;
        Status st = ensureFinalNoUi(postVp, outFormat);
        if (st.isOk()) {
            const bool prevValid = finalNoUiPrevValid_ && !fc.blackboard.frameParams.resetHistory;
            rhi::TextureDesc fd{};
            fd.extent = {postVp.width, postVp.height, 1u};
            fd.format = outFormat;
            fd.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage |
                       rhi::TextureUsage::TransferSrc;
            fc.rgFinalNoUi = rg.importTexture("FinalWithoutUi", finalNoUiTex_[finalNoUiCur_], fd,
                                              rhi::TextureLayout::Undefined,
                                              rhi::TextureLayout::ShaderReadOnly);
            if (prevValid) {
                fc.rgPrevFinalNoUi = rg.importTexture(
                    "PrevFinalWithoutUi", finalNoUiTex_[finalNoUiCur_ ^ 1u], fd,
                    rhi::TextureLayout::ShaderReadOnly, rhi::TextureLayout::ShaderReadOnly);
            }
            rgFinal = fc.rgFinalNoUi;
        } else {
            fc.frameDataMask = static_cast<FrameDataMask>(
                static_cast<u32>(fc.frameDataMask) &
                ~static_cast<u32>(FrameDataMask::FinalWithoutUi));
        }
    }
    graph::RgTextureHandle rgToneMapOut = rgFinal;
    if (fc.useFxaaLens) {
        rhi::TextureDesc ldrMidDesc{};
        ldrMidDesc.extent = {postVp.width, postVp.height, 1u};
        ldrMidDesc.format = rhi::Format::RGBA8_UNORM;
        ldrMidDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
        rgToneMapOut = rg.createTexture("LdrPreFxaaLens", ldrMidDesc);
    }

    rg.addPass(
        "ToneMapAgX", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(rgHdrIn, rhi::PipelineStage::ComputeShader);
            if (cfg->enableAutoExposure) {
                b.readBuffer(rgExpBuf, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
            }
            b.writeStorageTexture(rgToneMapOut);
        },
        [this, cfg, postVp, rgHdrIn, rgToneMapOut](const graph::RenderGraphContext& ctx,
                                                   rhi::CommandList& cmd) {
            ToneMapPushConstants tpc{};
            tpc.exposureBufferAddr = device_->getBufferDeviceAddress(exposureBuf_);
            tpc.hdrSampledIndex =
                device_->textureInfo(ctx.texture(rgHdrIn)).value().bindlessSampledIndex;
            tpc.outLdrStorageIndex =
                device_->textureInfo(ctx.texture(rgToneMapOut)).value().bindlessStorageIndex;
            tpc.width = postVp.width;
            tpc.height = postVp.height;
            tpc.toneMapOp = static_cast<u32>(cfg->toneMapper);
            tpc.manualExposure = cyskalyr::exp2(cfg->exposureBias);
            tpc.useAutoExposure = cfg->enableAutoExposure ? 1u : 0u;
            tpc.lutSampledIndex = cfg->colorGradingLutIndex;
            tpc.lutSamplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
            tpc.lutSize = cfg->colorGradingLutSize;
            tpc.lutStrength = cfg->colorGradingLutStrength;
            cmd.bindComputePipeline(toneMapPipeline_);
            cmd.pushConstants(tpc);
            cmd.dispatch((postVp.width + 7u) / 8u, (postVp.height + 7u) / 8u, 1u);
        });

    if (fc.useFxaaLens) {
        const u32 frameIdx = fc.camera->frameIndex();
        rg.addPass(
            "FXAA_And_LensFX", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgToneMapOut, rhi::PipelineStage::ComputeShader);
                b.writeStorageTexture(rgFinal);
            },
            [this, cfg, postVp, frameIdx, rgToneMapOut,
             rgOutLdr = rgFinal](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                FxaaLensPushGpu fx{};
                fx.ldrInSampledIndex =
                    device_->textureInfo(ctx.texture(rgToneMapOut)).value().bindlessSampledIndex;
                fx.linearSamplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
                fx.ldrOutStorageIndex =
                    device_->textureInfo(ctx.texture(rgOutLdr)).value().bindlessStorageIndex;
                fx.width = postVp.width;
                fx.height = postVp.height;
                fx.flags = (cfg->enableFxaa ? 1u : 0u) |
                           (cfg->chromaticAberration > 1e-5f ? 2u : 0u) |
                           (cfg->vignetteIntensity > 1e-5f ? 4u : 0u) |
                           (cfg->filmGrainIntensity > 1e-5f ? 8u : 0u);
                fx.chromaticAberration = cfg->chromaticAberration;
                fx.vignetteIntensity = cfg->vignetteIntensity;
                fx.filmGrainIntensity = cfg->filmGrainIntensity;
                fx.frameIndex = frameIdx;
                cmd.bindComputePipeline(fxaaLensPipeline_);
                cmd.pushConstants(fx);
                cmd.dispatch((postVp.width + 7u) / 8u, (postVp.height + 7u) / 8u, 1u);
            });
    }

    if (fc.rgFinalNoUi.valid()) {
        struct CopyTexturePushGpu {
            u32 srcSampledIndex;
            u32 dstStorageIndex;
            u32 width;
            u32 height;
        };
        const auto rgSrc = fc.rgFinalNoUi;
        rg.addPass(
            "FinalWithoutUiToTarget", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                b.readSampledTexture(rgSrc, rhi::PipelineStage::ComputeShader);
                b.writeStorageTexture(rgOutLdr);
            },
            [this, postVp, rgSrc, rgOutLdr](const graph::RenderGraphContext& ctx,
                                            rhi::CommandList& cmd) {
                CopyTexturePushGpu cp{};
                cp.srcSampledIndex =
                    device_->textureInfo(ctx.texture(rgSrc)).value().bindlessSampledIndex;
                cp.dstStorageIndex =
                    device_->textureInfo(ctx.texture(rgOutLdr)).value().bindlessStorageIndex;
                cp.width = postVp.width;
                cp.height = postVp.height;
                cmd.bindComputePipeline(copyTexturePipeline_);
                cmd.pushConstants(cp);
                cmd.dispatch((postVp.width + 7u) / 8u, (postVp.height + 7u) / 8u, 1u);
            });
        fc.finalNoUiWritten = true;
        fc.blackboard.frameData.finalWithoutUi = fc.rgFinalNoUi;
        fc.blackboard.frameData.prevFinalWithoutUi = fc.rgPrevFinalNoUi;
    }
}

void Renderer::recordTelemetryReadback(FrameContext& fc) {
    if (fc.visibilityRecorded) {
        visPipeline_.addTelemetryReadbackPass(fc.rg, fc.visOut, fc.frameSlot);
        fc.visTelemetryReadback = true;
    }
}

// ---------------------------------------------------------------------------------------------
// Submission, commit & rollback
// ---------------------------------------------------------------------------------------------
Status Renderer::submitFrame(FrameContext& fc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.submitFrame");
    graph::RenderGraph& rg = fc.rg;
    rg.setTransientResourcePool(transientPool_.get());
    Status st = rg.compile(device_);
    if (!st.isOk()) {
        return st;
    }
    auto execRes = rg.executeMultiQueue(*device_, fc.profiler, crossFrameWaits_,
                                        fc.settings.enableParallelCommandRecording);
    if (!execRes) {
        return execRes.status();
    }
    graph::ExecutionReceipt& receipt = execRes.value();
    if (receipt.graphicsTimelineValue > 0ull) {
        lastSubmittedGraphicsTimeline_ = receipt.graphicsTimelineValue;
    }
    if (receipt.computeTimelineValue > 0ull) {
        lastSubmittedComputeTimeline_ = receipt.computeTimelineValue;
    }

    // Telemetry derived from the decisions actually taken while recording
    FrameGraphStats& stats = lastFrameGraphStats_;
    stats.totalPasses = static_cast<u32>(rg.report().executionOrder.size());
    stats.asyncComputePasses = rg.report().asyncComputePassCount;
    stats.submissionCount = receipt.submissionCount;
    stats.crossQueueSyncCount = receipt.crossQueueSyncCount;
    stats.hasAsyncComputeOverlap = rg.report().hasAsyncComputeOverlap;
    stats.framesInFlightConfigured = fc.configuredFif;
    stats.effectiveMode = fc.effectiveMode;
    stats.localShadowCasters =
        isRasterMode(fc.effectiveMode) ? fc.localShadowCount : 0u;
    stats.usedClusteredLights = fc.useClusteredLights;
    stats.forwardMsaaSamples = fc.forwardSamples;
    stats.forwardLightWords = fc.forwardWords;
    stats.usedVirtualShadowMaps = fc.useVsm;
    stats.usedDdgi = fc.ddgiWritten;
    stats.usedRestirPt = fc.effectiveMode == RenderMode::PathTraceRealtime && fc.useRestirPt;
    stats.usedHardwareRtPipeline = fc.useHwRt;
    stats.usedHardwareSer = fc.useHwSer;
    stats.usedWboit = fc.useWboit;
    stats.usedTwoPassHiz = fc.usedTwoPassHiz;
    stats.usedSsr = fc.useSsr;
    stats.usedMipFeedback = fc.useMipFeedback;
    stats.usedHistogramAutoExposure = fc.useHistAutoExp;
    stats.usedLightShafts = fc.useLightShafts;
    stats.usedFxaaLensFx = fc.useFxaaLens;
    stats.parallelRecordedBatches = receipt.parallelRecordedBatches;
    stats.extensionStageInvocations = fc.extensionInvocations;
    stats.massiveInstancedSubmitted = fc.sceneBufs.massiveTotalInstances;

    FrameReadbackState& rb = readbackState_[fc.frameSlot];
    rb.frameSerial = ++frameSerial_;
    rb.graphicsTimeline = receipt.graphicsTimelineValue;
    rb.computeTimeline = receipt.computeTimelineValue;
    rb.vsm = fc.vsmReadback;
    rb.mipFeedback = fc.mipFeedbackReadback;
    rb.visTelemetry = fc.visTelemetryReadback;
    rb.virtualTextureFeedback = fc.vtFeedbackReadback;

    if (fc.immediateWait) {
        st = receipt.waitAll(*device_);
        receipt.transients.release(*device_);
        stats.framesInFlightActive = 0u;
    } else {
        inFlightSlots_[fc.frameSlot] = {std::move(receipt), true};
        stats.framesInFlightActive = inFlightFrameCount();
        st = Status::ok();
    }
    stats.lastGpuBreadcrumb = device_->readLastGpuBreadcrumb(rhi::QueueType::Graphics);
    stats.lastGpuBreadcrumbAsyncCompute =
        device_->readLastGpuBreadcrumb(rhi::QueueType::AsyncCompute);
    if (st.isOk() && fc.settings.enablePick && fc.visibilityRecorded) {
        lastPickResult_ = visPipeline_.readPickResult(fc.camera->worldPosition());
    }
    return st;
}

void Renderer::commitFrame(FrameContext& fc) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.commitFrame");
    // Histories not written this frame become stale (feature toggled off / other path taken)
    taaHistoryValid_ = fc.taaWritten;
    taaHistoryMode_ = fc.effectiveMode;
    upscalerHistoryValid_ = fc.upscalerWritten;
    upscalerHistoryHook_ = fc.upscalerHook; // the hook that wrote it (nullptr: none ran)
    denoiserHistoryHook_ = fc.denoiserHook;
    upscalerHistoryMode_ = fc.effectiveMode;
    upscalerHistoryRenderExtent_ = fc.vp;
    upscalerHistoryDisplayExtent_ = fc.displayVp;
    // Frame data / reconstruction history (FrameParameters::resetHistory of the next frame)
    reconHistoryValid_ = fc.visibilityRecorded && fc.rgHdrRaw.valid() &&
                         (reconstructionHook_ == nullptr || fc.reconWritten);
    reconHistoryHook_ = fc.usedReconstructionHook ? fc.reconstructionHook : reconstructionHook_;
    reconHistoryMode_ = fc.effectiveMode;
    reconHistoryRenderExtent_ = fc.blackboard.frameParams.renderExtent;
    reconHistoryDisplayExtent_ = fc.displayVp;
    if (fc.ddgiWritten) {
        ddgiHistoryValid_ = true;
        ddgiHistoryVolume_ = fc.ddgiVolumeKey;
    }
    if (fc.rtPtWritten) {
        rtPtHistoryValid_ = true;
        lightHistory_->commit();
        svgfHistoryValid_ = fc.svgfWritten;
        rtPtPingPong_ ^= 1u;
    } else {
        rtPtHistoryValid_ = false;
        svgfHistoryValid_ = false;
    }
    // FrameDataMask::FinalWithoutUi: this frame's image becomes the next frame's previous one
    if (fc.finalNoUiWritten) {
        finalNoUiPrevValid_ = true;
        finalNoUiCur_ ^= 1u;
    } else {
        finalNoUiPrevValid_ = false;
    }
    if (fc.ptOfflineFrame) {
        ptAccumSampleCount_ += fc.ptSamplesAdded;
    } else {
        ptAccumKey_.valid = false; // leaving PathTraceOffline restarts accumulation on return
    }
    if (fc.visibilityRecorded) {
        visPipeline_.commitFrame();
    } else {
        visPipeline_.invalidateHizHistory(); // pyramid not refreshed: stale for culling
    }
    // Only the hook that recorded the passes is notified, and only while it is still set (a
    // hook replaced during the frame may already be gone)
    if (fc.usedDenoiserHook && denoiserHook_ != nullptr && denoiserHook_ == fc.denoiserHook) {
        denoiserHook_->onFrameCommitted();
    }
    if (fc.usedUpscalerHook && upscalerHook_ != nullptr && upscalerHook_ == fc.upscalerHook) {
        upscalerHook_->onFrameCommitted();
    }
    if (fc.usedReconstructionHook && reconstructionHook_ != nullptr &&
        reconstructionHook_ == fc.reconstructionHook) {
        reconstructionHook_->onFrameCommitted();
    }
    notifyExtensionsFrameEnd(fc.frameSlot, true);
    ++frameCounter_;
}

void Renderer::discardFrame(FrameContext& fc, bool executionAttempted) {
    visPipeline_.discardFrame();
    if (fc.usedDenoiserHook && denoiserHook_ != nullptr && denoiserHook_ == fc.denoiserHook) {
        denoiserHook_->onFrameDiscarded();
    }
    if (fc.usedUpscalerHook && upscalerHook_ != nullptr && upscalerHook_ == fc.upscalerHook) {
        upscalerHook_->onFrameDiscarded();
    }
    if (fc.usedReconstructionHook && reconstructionHook_ != nullptr &&
        reconstructionHook_ == fc.reconstructionHook) {
        reconstructionHook_->onFrameDiscarded();
    }
    notifyExtensionsFrameEnd(fc.frameSlot, false);
    if (executionAttempted) {
        // Work may have been (partially) submitted: persistent histories can be half written
        taaHistoryValid_ = false;
        upscalerHistoryValid_ = false;
        denoiserHistoryHook_ = nullptr;
        reconHistoryValid_ = false;
        rtPtHistoryValid_ = false;
        svgfHistoryValid_ = false;
        ddgiHistoryValid_ = false;
        finalNoUiPrevValid_ = false;
        ptAccumSampleCount_ = 0u;
        ptAccumKey_.valid = false;
        visPipeline_.invalidateHizHistory();
    }
}

// ============================================================================
// Stereo Forward+ (renderStereoFrame with RenderMode::RasterForward)
// ============================================================================
// Shadows of the reference (left) eye, light sort + depth bins along its view depth, per-eye
// tile bitmasks, then ONE multiview pass draws every cluster task for both eyes with its own
// depth (+ MSAA resolved into the 1x arrays, sample 0 for the depth) and the sky.
void Renderer::recordStereoForward(FrameContext& fc, Extent2D eyeExtent, bool foveated,
                                   u32 vrsWidth, u32 vrsHeight, const cyskalyr::Vec3& rightShift,
                                   graph::RgTextureHandle hdrArray,
                                   graph::RgTextureHandle depthArray) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.recordStereoForward");
    graph::RenderGraph& rg = fc.rg;
    const RenderSettings* cfg = &fc.settings;
    const Extent2D vp = eyeExtent;
    const u32 frameSlot = fc.frameSlot;
    const auto sceneBufs = fc.sceneBufs;
    constexpr u32 kLocalAtlasRes = 1024u;

    // Cascades and local shadow matrices are camera-relative to the reference eye, the frame
    // of every shaded position
    fc.useVsm = false;
    computeCsmCascades(*fc.scene, *fc.camera, shadowMapResolution_, fc.csmViewProj,
                       fc.csmSplits);
    fc.localShadowCount = (cfg->enableShadows && cfg->enableLocalShadows)
                              ? computeLocalShadowMatrices(*fc.scene, *fc.camera,
                                                           fc.localShadowViewProj)
                              : 0u;
    graph::RgTextureHandle rgShadowMap{};
    graph::RgTextureHandle rgLocalShadowMap{};
    recordShadowCasters(fc);
    recordShadowAtlases(fc, rgShadowMap, rgLocalShadowMap);
    const u32 csmAtlasRes = shadowMapResolution_ * 2u;

    const u32 samples = forwardMsaaSamples(*cfg, forwardStereoOpaquePipelines_);
    const u32 level = samples >= 8u ? 3u : (samples >= 4u ? 2u : (samples >= 2u ? 1u : 0u));
    const rhi::BufferHandle fwdParamsBuf = forwardParamsBuf_[frameSlot];
    const rhi::BufferHandle resolveParamsBuf = resolveParamsBuf_[frameSlot];
    const rhi::BufferHandle eyeCamsBuf = stereoCamerasBuf_[frameSlot];
    const ForwardLightLists ll =
        recordForwardLightLists(fc, vp, 2u, fc.camera->nearPlane(), fwdParamsBuf);
    fc.forwardSamples = samples;
    fc.forwardWords = ll.wordCount;
    auto pushForwardParams = [this, fwdParamsBuf](rhi::CommandList& cmd) {
        ResolvePushConstants push{device_->getBufferDeviceAddress(fwdParamsBuf)};
        cmd.pushConstants(push);
    };

    if (ll.localCount > 0u) {
        rg.addPass(
            "ForwardPlus_TileCullStereo", fc.asyncQueue,
            [&](graph::PassBuilder& b) {
                b.readBuffer(ll.sorted, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.readBuffer(ll.bounds, rhi::PipelineStage::ComputeShader,
                             rhi::AccessFlags::ShaderRead);
                b.writeBuffer(ll.tiles, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderWrite);
            },
            [this, tilesX = ll.tilesX, tilesY = ll.tilesY,
             pushForwardParams](const graph::RenderGraphContext&, rhi::CommandList& cmd) {
                cmd.bindComputePipeline(forwardStereoTilesPipeline_);
                pushForwardParams(cmd);
                cmd.dispatch(tilesX, tilesY, 2u);
            });
    }

    graph::RgTextureHandle rgMsaaColor{};
    graph::RgTextureHandle rgMsaaDepth{};
    if (samples > 1u) {
        rhi::TextureDesc cd{};
        cd.extent = {vp.width, vp.height, 1u};
        cd.arrayLayers = 2u;
        cd.dimension = rhi::TextureDimension::Tex2D;
        cd.format = rhi::Format::RGBA16_FLOAT;
        cd.usage = rhi::TextureUsage::ColorAttachment;
        cd.sampleCount = samples;
        cd.registerBindless = false;
        rgMsaaColor = rg.createTexture("StereoForwardHdrMsaa", cd);
        rhi::TextureDesc dd = cd;
        dd.format = rhi::Format::D32_FLOAT;
        dd.usage = rhi::TextureUsage::DepthStencilAttachment;
        rgMsaaDepth = rg.createTexture("StereoForwardDepthMsaa", dd);
    }

    const rhi::BufferHandle taskArgs = taskDrawArgsBuf_;
    rg.addPass(
        "ForwardPlus_StereoOpaque", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            if (rgShadowMap.valid()) {
                b.readTexture(rgShadowMap, rhi::PipelineStage::FragmentShader,
                              rhi::AccessFlags::ShaderRead,
                              rhi::TextureLayout::DepthStencilReadOnly);
            }
            if (rgLocalShadowMap.valid()) {
                b.readTexture(rgLocalShadowMap, rhi::PipelineStage::FragmentShader,
                              rhi::AccessFlags::ShaderRead,
                              rhi::TextureLayout::DepthStencilReadOnly);
            }
            for (const graph::RgBufferHandle h : {ll.sorted, ll.bounds, ll.bins, ll.tiles}) {
                if (h.valid()) {
                    b.readBuffer(h, rhi::PipelineStage::FragmentShader,
                                 rhi::AccessFlags::ShaderRead);
                }
            }
            if (fc.rgClusterTasks.valid()) {
                b.readBuffer(fc.rgClusterTasks, rhi::PipelineStage::VertexShader,
                             rhi::AccessFlags::ShaderRead);
            }
            if (samples > 1u) {
                b.writeColorAttachment(rgMsaaColor);
                b.writeDepthAttachment(rgMsaaDepth);
                b.writeColorAttachment(hdrArray); // average resolve
                // Depth resolve (sample 0): Vulkan runs it in the color attachment output stage
                b.writeTexture(depthArray, rhi::PipelineStage::ColorAttachmentOutput,
                               rhi::AccessFlags::ColorAttachmentWrite,
                               rhi::TextureLayout::DepthStencilAttachment);
            } else {
                b.writeColorAttachment(hdrArray);
                b.writeDepthAttachment(depthArray);
            }
        },
        [this, cfg, sceneBufs, vp, samples, level, ll, rightShift, foveated, vrsWidth, vrsHeight,
         taskArgs, fwdParamsBuf, resolveParamsBuf, eyeCamsBuf, csmAtlasRes,
         csmViewProj = fc.csmViewProj, csmSplits = fc.csmSplits,
         localShadowViewProj = fc.localShadowViewProj, rgShadowMap, rgLocalShadowMap,
         rgMsaaColor, rgMsaaDepth, hdrArray, depthArray,
         pushForwardParams](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            auto sampled = [&](graph::RgTextureHandle h) {
                return device_->textureInfo(ctx.texture(h)).value().bindlessSampledIndex;
            };
            ResolveScenePointers rp{};
            rp.cameraAddr = device_->getBufferDeviceAddress(eyeCamsBuf); // [0] = reference eye
            rp.meshesAddr = sceneBufs.meshesAddr;
            rp.instancesAddr = sceneBufs.instancesAddr;
            rp.materialsAddr = sceneBufs.materialsAddr;
            rp.lightsAddr = sceneBufs.lightsAddr;
            rp.skyAddr = sceneBufs.skyAddr;
            rp.decalsAddr = sceneBufs.decalsAddr;
            for (u32 c = 0u; c < 4u; ++c) {
                rp.cascadeViewProj[c] = csmViewProj[c];
                rp.localShadowViewProj[c] = localShadowViewProj[c];
            }
            rp.cascadeSplits = csmSplits;
            rp.clusterDepthParams = {5.0f, 20000.0f, 16.0f, 9.0f};
            rp.lightCount = sceneBufs.lightCount;
            rp.decalCount = sceneBufs.decalCount;
            rp.visBufferSampledIndex = kInvalidBindlessIndex;
            rp.depthSampledIndex = kInvalidBindlessIndex;
            rp.shadowMapSampledIndex =
                rgShadowMap.valid() ? sampled(rgShadowMap) : kInvalidBindlessIndex;
            rp.localShadowMapSampledIndex =
                rgLocalShadowMap.valid() ? sampled(rgLocalShadowMap) : kInvalidBindlessIndex;
            rp.vsmPhysicalPoolSampledIndex = kInvalidBindlessIndex;
            rp.shadowSamplerIndex = device_->getSamplerBindlessIndex(linearSampler_);
            rp.gtaoSampledIndex = kInvalidBindlessIndex;
            rp.outHdrStorageIndex = kInvalidBindlessIndex;
            rp.outMotionStorageIndex = kInvalidBindlessIndex;
            rp.width = vp.width;
            rp.height = vp.height;
            rp.flags = (cfg->enableShadows ? 1u : 0u) |
                       (cfg->enableMultiScaleAtmosphere ? 4u : 0u) |
                       (cfg->enableVolumetricClouds ? 8u : 0u);
            rp.debugViewMode = static_cast<u32>(cfg->debugView);
            rp.cloudCoverage = cfg->cloudCoverage;
            rp.shadowAtlasRes = static_cast<f32>(csmAtlasRes);
            rp.localShadowAtlasRes = static_cast<f32>(kLocalAtlasRes);
            (void)device_->uploadBuffer(resolveParamsBuf, &rp, sizeof(rp));

            const u64 emptyListAddr = device_->getBufferDeviceAddress(fwdParamsBuf) +
                                      offsetof(ForwardPlusUploadGpu, emptyList);
            auto addr = [&](graph::RgBufferHandle h) {
                return h.valid() ? device_->getBufferDeviceAddress(ctx.buffer(h)) : emptyListAddr;
            };
            ForwardPlusUploadGpu upload{};
            ForwardPlusParamsGpu& fp = upload.params;
            fp.resolveAddr = device_->getBufferDeviceAddress(resolveParamsBuf);
            fp.sortedLightsAddr = addr(ll.sorted);
            fp.sortedBoundsAddr = addr(ll.bounds);
            fp.zBinsAddr = addr(ll.bins);
            fp.tileMasksAddr = addr(ll.tiles);
            fp.stereoTasksAddr = sceneBufs.clusterTasksAddr;
            fp.eyeCamerasAddr = device_->getBufferDeviceAddress(eyeCamsBuf);
            fp.eyeOffset[0] = {0.0f, 0.0f, 0.0f, 0.0f};
            fp.eyeOffset[1] = {rightShift.x, rightShift.y, rightShift.z, 0.0f};
            fp.lightCount = ll.lightCount;
            fp.directionalCount = ll.directionalCount;
            fp.localCount = ll.localCount;
            fp.wordCount = ll.wordCount;
            fp.tilesX = ll.tilesX;
            fp.tilesY = ll.tilesY;
            fp.tileSize = kForwardTileSize;
            fp.binCount = kForwardBinCount;
            fp.binNear = ll.binNear;
            fp.binScale = ll.binScale;
            fp.flags = 0u; // own depth, no translucent pass after it: every material is shaded
            fp.taskCount = sceneBufs.totalClusterTasks;
            (void)device_->uploadBuffer(fwdParamsBuf, &upload, sizeof(upload));

            rhi::RenderingAttachment color{};
            color.layout = rhi::TextureLayout::ColorAttachment;
            color.loadOp = rhi::LoadOp::Clear;
            color.storeOp = rhi::StoreOp::Store;
            color.clearColor = {{0.0f, 0.0f, 0.0f, 1.0f}};
            rhi::RenderingAttachment depth{};
            depth.layout = rhi::TextureLayout::DepthStencilAttachment;
            depth.loadOp = rhi::LoadOp::Clear;
            depth.storeOp = rhi::StoreOp::Store;
            depth.clearDepthStencil = {0.0f, 0u}; // reversed Z: far
            if (samples > 1u) {
                color.texture = ctx.texture(rgMsaaColor);
                color.storeOp = rhi::StoreOp::DontCare;
                color.resolveTexture = ctx.texture(hdrArray);
                depth.texture = ctx.texture(rgMsaaDepth);
                depth.storeOp = rhi::StoreOp::DontCare;
                depth.resolveTexture = ctx.texture(depthArray);
            } else {
                color.texture = ctx.texture(hdrArray);
                depth.texture = ctx.texture(depthArray);
            }
            rhi::RenderingInfo ri{};
            ri.renderArea = {{0, 0}, vp};
            ri.colorAttachments = {color};
            ri.hasDepthAttachment = true;
            ri.depthAttachment = depth;
            ri.viewMask = 0x3u; // both eyes in one pass

            cmd.beginRendering(ri);
            cmd.setViewport(Viewport{0.0f, 0.0f, static_cast<f32>(vp.width),
                                     static_cast<f32>(vp.height), 0.0f, 1.0f});
            cmd.setScissor(Rect2D{{0, 0}, vp});
            cmd.bindGraphicsPipeline(forwardStereoOpaquePipelines_[level]);
            if (foveated) {
                cmd.setFragmentShadingRate(vrsWidth, vrsHeight);
            } else {
                cmd.setFragmentShadingRate(1u, 1u);
            }
            pushForwardParams(cmd);
            if (sceneBufs.totalClusterTasks > 0u) {
                cmd.drawIndirect(taskArgs, 0ull, sceneBufs.totalClusterTasks, 16u);
            }
            cmd.bindGraphicsPipeline(forwardStereoSkyPipelines_[level]);
            pushForwardParams(cmd);
            cmd.draw(3u, 1u, 0u, 0u);
            cmd.endRendering();
        });
}

// ============================================================================
// Stereo VR (VK_KHR_multiview)
// ============================================================================

Status Renderer::renderStereoFrame(scene::GpuScene& scene, scene::Camera& leftEye,
                                   scene::Camera& rightEye, const StereoRenderTargetDesc& target,
                                   const RenderSettings& settings, graph::GpuProfiler* profiler) {
    CYVEYL_TRACE_SCOPE("Cyveyl.Renderer.renderStereoFrame");
    if (device_ == nullptr || !target.colorTargetArray.valid()) {
        return Status::error(StatusCode::InvalidArgument,
                             "Renderer not initialized or invalid stereo target");
    }
    if (!stereoMultiviewPipeline_.valid() || !stereoToneMapPipeline_.valid()) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "VK_KHR_multiview stereo pipeline is unavailable on this GPU");
    }
    if (target.eyeExtent.width == 0u || target.eyeExtent.height == 0u) {
        // Same early exit as renderFrame(): nothing is synchronized or recorded
        return Status::error(StatusCode::InvalidArgument,
                             "Cannot renderStereoFrame: the eye extent is zero");
    }
    if (device_->isDeviceLost()) {
        return Status::error(StatusCode::DeviceLost, "Cannot render: Vulkan device is lost");
    }
    {
        std::lock_guard<std::recursive_mutex> lock(extensionsMutex_);
        // Error of an extension registration deferred by the previous frame (mono or stereo)
        if (!deferredExtensionError_.isOk()) {
            Status err = deferredExtensionError_;
            deferredExtensionError_ = Status::ok();
            return err;
        }
        // Set before the frame slots are touched (see renderFrame())
        frameInProgress_ = true;
    }
    struct InProgressScope {
        Renderer& self;
        ~InProgressScope() {
            self.endFrameInProgress();
        }
    } inProgress{*this};
    device_->collectGarbage();
    lastFrameGraphStats_ = {};

    FrameContext fc{};
    fc.scene = &scene;
    fc.camera = &leftEye;
    fc.profiler = profiler;
    fc.settings = settings;
    fc.configuredFif = std::clamp(settings.framesInFlight, 1u, kMaxFramesInFlight);
    fc.frameSlot = frameCounter_ % fc.configuredFif;
    fc.rg.setFrameSlot(fc.frameSlot);
    fc.immediateWait = true; // stereo frames are synchronous
    // RasterForward: Forward+ multiview pass (shadows, culled lights, MSAA). Any other mode:
    // the single-pass multiview OpenPBR forward (all lights, no shadows).
    const bool useForward = settings.mode == RenderMode::RasterForward &&
                            forwardStereoOpaquePipelines_[0].valid() &&
                            scene.lights().size() <= static_cast<usize>(kForwardMaxLocalLights);
    fc.effectiveMode = useForward ? RenderMode::RasterForward : RenderMode::RasterPure;
    const u32 frameSlot = fc.frameSlot;

    // The slot's per-slot buffers (scene sync, stereo params/cameras) may still be in use
    Status st = reclaimSlotsForFrame(fc.configuredFif, frameSlot);
    if (!st.isOk()) {
        return st;
    }

    const scene::Camera leftBackup = leftEye;
    const scene::Camera rightBackup = rightEye;
    leftEye.setJitterEnabled(false);
    rightEye.setJitterEnabled(false);
    leftEye.setTextureGradientScale(1.0f);
    rightEye.setTextureGradientScale(1.0f);
    leftEye.beginFrame(frameCounter_);
    rightEye.beginFrame(frameCounter_);

    st = scene.syncToGpu(leftEye, 1u, frameSlot);
    if (st.isOk()) {
        st = ensureTaskDrawArgs(scene.gpuBuffers().totalClusterTasks);
    }
    if (!st.isOk()) {
        leftEye = leftBackup;
        rightEye = rightBackup;
        return st;
    }
    // The scene (previous transforms) and the frame counter advance without any of the mono
    // histories being written: they no longer describe the previous frame. The world-space
    // DDGI probes and the offline accumulation (own key) are not concerned.
    taaHistoryValid_ = false;
    upscalerHistoryValid_ = false;
    denoiserHistoryHook_ = nullptr;
    reconHistoryValid_ = false;
    rtPtHistoryValid_ = false;
    svgfHistoryValid_ = false;
    finalNoUiPrevValid_ = false; // a stereo frame has no FinalWithoutUi image
    ptAccumKey_.valid = false;   // like any frame that is not PathTraceOffline
    visPipeline_.invalidateHizHistory();
    tlasSyncedLastFrame_ = false; // RtScene is never synchronized by a stereo frame
    fc.sceneBufs = scene.gpuBuffers();
    const auto sceneBufs = fc.sceneBufs;

    struct StereoScope {
        Renderer& self;
        FrameContext& frame;
        scene::Camera& left;
        scene::Camera& right;
        const scene::Camera& leftB;
        const scene::Camera& rightB;
        bool committed = false;
        bool executionAttempted = false;
        ~StereoScope() {
            if (!committed) {
                self.notifyExtensionsFrameEnd(frame.frameSlot, false);
                left = leftB;
                right = rightB;
            }
        }
    } scope{*this, fc, leftEye, rightEye, leftBackup, rightBackup};

    // Upload both eyes' GpuCameraData into stereoCamerasBuf_[frameSlot]
    std::array<scene::GpuCameraData, 2> eyeCams = {
        leftEye.buildGpuData(1u),
        rightEye.buildGpuData(1u),
    };
    st = device_->uploadBuffer(stereoCamerasBuf_[frameSlot], eyeCams.data(), sizeof(eyeCams));
    if (!st.isOk()) {
        return st; // every pass of the frame reads these cameras
    }

    // Exact LWC double-precision offset from reference (left) eye to each eye
    const cyskalyr::Vec3 rightShift =
        cyskalyr::toCameraRelative(leftEye.worldPosition(), rightEye.worldPosition());

    const Extent2D eyeVp = target.eyeExtent;
    graph::RenderGraph& rg = fc.rg;
    rg.setTransientResourcePool(transientPool_.get());
    recordClusterLods(fc, false); // for the left eye, the reference of the scene

    rhi::TextureDesc outArrDesc{};
    outArrDesc.extent = {eyeVp.width, eyeVp.height, 1u};
    outArrDesc.arrayLayers = 2u;
    outArrDesc.dimension = rhi::TextureDimension::Tex2D;
    outArrDesc.format = target.format;
    outArrDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::TransferSrc;
    const auto rgOutArray = rg.importTexture("StereoLdrOutArray", target.colorTargetArray,
                                             outArrDesc, target.initialLayout, target.finalLayout);

    rhi::TextureDesc hdrArrDesc{};
    hdrArrDesc.extent = {eyeVp.width, eyeVp.height, 1u};
    hdrArrDesc.arrayLayers = 2u;
    hdrArrDesc.dimension = rhi::TextureDimension::Tex2D;
    hdrArrDesc.format = rhi::Format::RGBA16_FLOAT;
    hdrArrDesc.usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Sampled;
    const auto rgStereoHdr = rg.createTexture("StereoHdrMultiview", hdrArrDesc);

    rhi::TextureDesc depthArrDesc{};
    depthArrDesc.extent = {eyeVp.width, eyeVp.height, 1u};
    depthArrDesc.arrayLayers = 2u;
    depthArrDesc.dimension = rhi::TextureDimension::Tex2D;
    depthArrDesc.format = rhi::Format::D32_FLOAT;
    depthArrDesc.usage = rhi::TextureUsage::DepthStencilAttachment | rhi::TextureUsage::Sampled;
    const auto rgStereoDepth = rg.createTexture("StereoDepthMultiview", depthArrDesc);

    // Blackboard: 2-layer array targets (layer = eye), left eye as reference camera
    FrameBlackboard& bb = fc.blackboard;
    const auto leftGpu = eyeCams[0];
    bb.isStereo = true;
    bb.viewCount = 2u;
    bb.ldrOutputTarget = rgOutArray;
    bb.cameraUniforms.worldPosition = leftEye.worldPosition();
    bb.cameraUniforms.prevWorldPosition = leftEye.prevWorldPosition();
    bb.cameraUniforms.view = leftGpu.view;
    bb.cameraUniforms.proj = leftGpu.proj;
    bb.cameraUniforms.viewProj = leftGpu.viewProj;
    bb.cameraUniforms.invViewProj = leftGpu.invViewProj;
    bb.cameraUniforms.prevViewProj = leftGpu.prevViewProj;
    bb.cameraUniforms.frustum = leftEye.extractFrustumPlanes();
    bb.cameraUniforms.nearPlane = leftEye.nearPlane();
    bb.cameraUniforms.fovYRadians = leftEye.fovYRadians();
    bb.cameraUniforms.deltaTime = settings.deltaTime;
    bb.cameraUniforms.frameIndex = leftEye.frameIndex();
    bb.cameraUniforms.gpuCameraBufferAddr =
        device_->getBufferDeviceAddress(stereoCamerasBuf_[frameSlot]);
    bb.renderExtent = eyeVp;
    bb.displayExtent = eyeVp;
    bb.activeMode = fc.effectiveMode;
    bb.frameSlot = frameSlot;
    bb.device = device_;
    bb.bindlessHeap = &device_->bindlessHeap();
    bb.shaderSystem = shaderSys_;
    bb.scene = &scene;
    bb.rtScene = rtScene_.get();
    bb.settings = &fc.settings;
    // No TLAS: stereo frames do not synchronize RtScene, a TLAS left by an earlier renderFrame()
    // would not match this frame's scene

    for (RenderStage stage :
         {RenderStage::FrameUpload, RenderStage::PreRayTrace, RenderStage::PreCullCompute}) {
        st = dispatchExtensions(stage, rg, bb, fc.extensionInvocations);
        if (!st.isOk()) {
            return st;
        }
    }

    // Single-pass VK_KHR_multiview rendering of Left + Right eyes (+ optional VRS foveation).
    // All cluster tasks drawn with ONE multi-draw-indirect call over an immutable argument array
    // (draw i = {372, 1, 0, i}: the instance index selects the task in StereoMultiview.slang).
    const RenderSettings* cfg = &fc.settings;
    if (useForward) {
        recordStereoForward(fc, eyeVp, target.enableFoveatedVrs, target.vrsFragmentWidth,
                            target.vrsFragmentHeight, rightShift, rgStereoHdr, rgStereoDepth);
    } else {
        const rhi::BufferHandle taskArgs = taskDrawArgsBuf_;
        rg.addPass(
            "StereoMultiview_OpenPBR", rhi::QueueType::Graphics,
            [&](graph::PassBuilder& b) {
                if (fc.rgClusterTasks.valid()) {
                    b.readBuffer(fc.rgClusterTasks, rhi::PipelineStage::VertexShader,
                                 rhi::AccessFlags::ShaderRead);
                }
                b.writeColorAttachment(rgStereoHdr);
                b.writeDepthAttachment(rgStereoDepth);
            },
            [this, cfg, sceneBufs, eyeVp, rightShift, frameSlot, taskArgs,
             foveated = target.enableFoveatedVrs, vrsW = target.vrsFragmentWidth,
             vrsH = target.vrsFragmentHeight, rgStereoHdr,
             rgStereoDepth](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
                StereoMultiviewParamsGpu sp{};
                sp.eyeCamerasAddr = device_->getBufferDeviceAddress(stereoCamerasBuf_[frameSlot]);
                sp.meshesAddr = sceneBufs.meshesAddr;
                sp.instancesAddr = sceneBufs.instancesAddr;
                sp.tasksAddr = sceneBufs.clusterTasksAddr;
                sp.materialsAddr = sceneBufs.materialsAddr;
                sp.lightsAddr = sceneBufs.lightsAddr;
                sp.skyAddr = sceneBufs.skyAddr;
                sp.eyeOffsetFromRef[0] = {0.0f, 0.0f, 0.0f, 0.0f};
                sp.eyeOffsetFromRef[1] = {rightShift.x, rightShift.y, rightShift.z, 0.0f};
                sp.taskCount = sceneBufs.totalClusterTasks;
                sp.lightCount = sceneBufs.lightCount;
                sp.eyeWidth = eyeVp.width;
                sp.eyeHeight = eyeVp.height;
                sp.flags = cfg->enableMultiScaleAtmosphere ? 1u : 0u;
                (void)device_->uploadBuffer(stereoParamsBuf_[frameSlot], &sp, sizeof(sp));

                rhi::RenderingAttachment colAtt{};
                colAtt.texture = ctx.texture(rgStereoHdr);
                colAtt.layout = rhi::TextureLayout::ColorAttachment;
                colAtt.loadOp = rhi::LoadOp::Clear;
                colAtt.storeOp = rhi::StoreOp::Store;
                colAtt.clearColor = {{0.0f, 0.0f, 0.0f, 1.0f}};

                rhi::RenderingAttachment depAtt{};
                depAtt.texture = ctx.texture(rgStereoDepth);
                depAtt.layout = rhi::TextureLayout::DepthStencilAttachment;
                depAtt.loadOp = rhi::LoadOp::Clear;
                depAtt.storeOp = rhi::StoreOp::Store;
                depAtt.clearDepthStencil = {0.0f, 0u};

                rhi::RenderingInfo ri{};
                ri.renderArea = {{0, 0}, eyeVp};
                ri.colorAttachments = {colAtt};
                ri.hasDepthAttachment = true;
                ri.depthAttachment = depAtt;
                ri.viewMask = 0x3u; // Multiview: renders eye 0 & eye 1 simultaneously!

                cmd.beginRendering(ri);
                cmd.setViewport(Viewport{0.0f, 0.0f, static_cast<f32>(eyeVp.width),
                                         static_cast<f32>(eyeVp.height), 0.0f, 1.0f});
                cmd.setScissor(Rect2D{{0, 0}, eyeVp});
                if (foveated) {
                    cmd.setFragmentShadingRate(vrsW, vrsH);
                } else {
                    cmd.setFragmentShadingRate(1u, 1u);
                }
                cmd.bindGraphicsPipeline(stereoMultiviewPipeline_);
                ResolvePushConstants push{device_->getBufferDeviceAddress(stereoParamsBuf_[frameSlot])};
                cmd.pushConstants(push);
                if (sceneBufs.totalClusterTasks > 0u) {
                    cmd.drawIndirect(taskArgs, 0ull, sceneBufs.totalClusterTasks, 16u);
                }
                cmd.endRendering();
            });
    }

    bb.hdrColorTarget = rgStereoHdr;
    bb.depthBuffer = rgStereoDepth;
    for (RenderStage stage : {RenderStage::GeometryOpaque, RenderStage::OpaqueLighting,
                              RenderStage::TransparentAndVolumetric,
                              RenderStage::PostReconstruction, RenderStage::DebugOverlay}) {
        st = dispatchExtensions(stage, rg, bb, fc.extensionInvocations);
        if (!st.isOk()) {
            return st;
        }
    }

    // Stereo Sky Fill + tone map (Texture2DArray -> RWTexture2DArray for both eyes). Manual
    // exposure (exposureBias) is honored; flags bits 8..9 carry the requested ToneMapOperator.
    rg.addPass(
        "StereoToneMapAgX", rhi::QueueType::Graphics,
        [&](graph::PassBuilder& b) {
            b.readSampledTexture(rgStereoHdr, rhi::PipelineStage::ComputeShader);
            if (!useForward) { // Forward+ draws the sky itself
                b.readTexture(rgStereoDepth, rhi::PipelineStage::ComputeShader,
                              rhi::AccessFlags::ShaderRead,
                              rhi::TextureLayout::DepthStencilReadOnly);
            }
            b.writeStorageTexture(rgOutArray);
        },
        [this, cfg, sceneBufs, eyeVp, frameSlot, useForward, rgStereoHdr, rgStereoDepth,
         rgOutArray](const graph::RenderGraphContext& ctx, rhi::CommandList& cmd) {
            StereoToneMapPushGpu tm{};
            tm.eyeCamerasAddr = device_->getBufferDeviceAddress(stereoCamerasBuf_[frameSlot]);
            tm.skyAddr = sceneBufs.skyAddr;
            tm.hdrArraySampledIndex =
                device_->textureInfo(ctx.texture(rgStereoHdr)).value().bindlessSampledIndex;
            tm.depthArraySampledIndex =
                useForward ? 0u
                           : device_->textureInfo(ctx.texture(rgStereoDepth))
                                 .value()
                                 .bindlessSampledIndex;
            tm.outLdrArrayStorageIndex =
                device_->textureInfo(ctx.texture(rgOutArray)).value().bindlessStorageIndex;
            tm.eyeWidth = eyeVp.width;
            tm.eyeHeight = eyeVp.height;
            tm.exposure = cyskalyr::exp2(cfg->exposureBias);
            tm.flags = (cfg->enableMultiScaleAtmosphere ? 1u : 0u) | (useForward ? 2u : 0u) |
                       ((static_cast<u32>(cfg->toneMapper) & 0x3u) << 8u);
            cmd.bindComputePipeline(stereoToneMapPipeline_);
            cmd.pushConstants(tm);
            cmd.dispatch((eyeVp.width + 7u) / 8u, (eyeVp.height + 7u) / 8u, 2u);
        });

    st = dispatchExtensions(RenderStage::UiOverlay, rg, bb, fc.extensionInvocations);
    if (!st.isOk()) {
        return st;
    }

    st = rg.compile(device_);
    if (!st.isOk()) {
        return st;
    }
    buildCrossFrameWaits();
    scope.executionAttempted = true;
    auto execRes = rg.executeMultiQueue(*device_, profiler, crossFrameWaits_);
    if (!execRes) {
        return execRes.status();
    }
    if (execRes.value().graphicsTimelineValue > 0ull) {
        lastSubmittedGraphicsTimeline_ = execRes.value().graphicsTimelineValue;
    }
    if (execRes.value().computeTimelineValue > 0ull) {
        lastSubmittedComputeTimeline_ = execRes.value().computeTimelineValue;
    }
    st = execRes.value().waitAll(*device_);
    execRes.value().transients.release(*device_);
    lastFrameGraphStats_ = {};
    lastFrameGraphStats_.totalPasses = static_cast<u32>(rg.report().executionOrder.size());
    lastFrameGraphStats_.framesInFlightConfigured = fc.configuredFif;
    lastFrameGraphStats_.effectiveMode = fc.effectiveMode;
    lastFrameGraphStats_.forwardMsaaSamples = useForward ? fc.forwardSamples : 0u;
    lastFrameGraphStats_.forwardLightWords = useForward ? fc.forwardWords : 0u;
    lastFrameGraphStats_.extensionStageInvocations = fc.extensionInvocations;
    lastFrameGraphStats_.lastGpuBreadcrumb =
        device_->readLastGpuBreadcrumb(rhi::QueueType::Graphics);
    if (!st.isOk()) {
        return st;
    }
    notifyExtensionsFrameEnd(frameSlot, true);
    scope.committed = true;
    ++frameCounter_;
    return Status::ok();
}

} // namespace cyveyl::renderer
