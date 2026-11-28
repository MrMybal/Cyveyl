import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
import cyveyl.atmosphere.SkyAndMultiScale;
import cyveyl.pathtracing.WavefrontCommon;
#include "cyveyl/material/MaterialEval.slang"

struct WavefrontPrimaryParams {
    GpuCameraData* camera;
    GpuMeshHeader* meshes;
    GpuInstanceData* instances;
    GpuVisibleCluster* visibleClusters;
    GpuMaterial* materials;
    GpuSkyParams* sky;
    GpuPrimarySurface* outSurfaces;
    GpuRayQueueItem* outRayQueue;
    uint* outQueueCounter;
    uint* outBucketCounts; // 32 buckets for wavefront material coherence sorting
    uint visBufferSampledIndex;
    uint outAlbedoStorageIndex;
    uint outNormalRoughStorageIndex;
    uint outDepthStorageIndex;
    uint outMotionStorageIndex;
    uint outEmissionStorageIndex;
    uint width;
    uint height;
    uint flags; // bit0=multiScaleAtmosphere, bit1=hasHardwareSer
    uint pad0;
};

struct WavefrontPrimaryPush {
    WavefrontPrimaryParams* params;
};

[[vk::push_constant]]
ConstantBuffer<WavefrontPrimaryPush> pc;

// Stage 1: Visibility Buffer -> G-Buffer guides + compacted Wavefront primary bounce ray queue
[shader("compute")]
[numthreads(8, 8, 1)]
void csWavefrontPrimary(uint3 tid : SV_DispatchThreadID) {
    WavefrontPrimaryParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    uint pixelIdx = tid.y * p.width + tid.x;
    GpuCameraData cam = p.camera[0];
    GpuSkyParams sky = p.sky[0];
    float2 uv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;

    Texture2D<uint> visTex = gSampledTexturesUint[NonUniformResourceIndex(p.visBufferSampledIndex)];
    RWTexture2D<float4> outAlbedo = gStorageTextures[NonUniformResourceIndex(p.outAlbedoStorageIndex)];
    RWTexture2D<float4> outNormRough =
        gStorageTextures[NonUniformResourceIndex(p.outNormalRoughStorageIndex)];
    RWTexture2D<float4> outDepth = gStorageTextures[NonUniformResourceIndex(p.outDepthStorageIndex)];
    RWTexture2D<float4> outMotion = gStorageTextures[NonUniformResourceIndex(p.outMotionStorageIndex)];
    RWTexture2D<float4> outEmission =
        gStorageTextures[NonUniformResourceIndex(p.outEmissionStorageIndex)];

    uint rawVis = visTex.Load(int3(int(tid.x), int(tid.y), 0));
    if (rawVis == 0u) {
        float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
        float3 skyRad = evaluatePhysicalSky(normalize(farPt), sky, (p.flags & 1u) != 0u);

        GpuPrimarySurface surf;
        surf.posAndDepth = float4(0.0, 0.0, 0.0, 0.0);
        surf.normalAndMatId = float4(0.0, 1.0, 0.0, asfloat(0xFFFFFFFFu));
        surf.albedoAndRough = float4(1.0, 1.0, 1.0, 1.0);
        surf.emissionAndMeta = float4(skyRad, 0.0);
        p.outSurfaces[pixelIdx] = surf;

        outAlbedo[tid.xy] = float4(1.0, 1.0, 1.0, 1.0);
        outNormRough[tid.xy] = float4(0.0, 1.0, 0.0, 1.0);
        outDepth[tid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        outMotion[tid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        outEmission[tid.xy] = float4(skyRad, 1.0);
        return;
    }

    SurfaceHit hit =
        decodeVisibilitySurface(rawVis, uv, cam, p.meshes, p.instances, p.visibleClusters);
    GpuMaterial rawMat = p.materials[hit.materialIndex];

    float3 V = normalize(-hit.posCamRel);
    float3 N = hit.normal;
    if (dot(N, V) < 0.0) {
        N = -N;
        buildOrthonormalBasis(N, hit.tangent, hit.bitangent);
    }

    ResolvedSurfaceMaterial rm =
        resolveMaterialTextures(rawMat, hit.uv, N, hit.tangent, hit.bitangent, 0.0);
    GpuMaterial mat = rm.mat;
    N = rm.normal;
    hit.tangent = rm.tangent;
    hit.bitangent = rm.bitangent;
    OpenPbrSlab bsdf;
    bsdf.mat = mat;

    float linearDepth = length(hit.posCamRel);
    float3 albedo = clamp(mat.baseColorWeight.rgb * mat.baseColorWeight.w, float3(0.0), float3(1.0));
    float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
    float roughness = clamp(mat.baseParams.y, 0.04, 1.0);
    float3 emissive = bsdf.emission();
    float2 mv = computeMotionVector(hit.posCamRel, hit.prevPosCamRel, cam);

    GpuPrimarySurface surf;
    surf.posAndDepth = float4(hit.posCamRel, linearDepth);
    surf.normalAndMatId = float4(N, asfloat(hit.materialIndex));
    surf.albedoAndRough = float4(albedo, roughness);
    surf.emissionAndMeta = float4(emissive, metallic);
    p.outSurfaces[pixelIdx] = surf;

    // Guide buffers for SVGF denoiser (albedo demodulation + edge-stopping normals/depth)
    outAlbedo[tid.xy] = float4(max(albedo, float3(0.04)), 1.0);
    outNormRough[tid.xy] = float4(N, roughness);
    outDepth[tid.xy] = float4(linearDepth, 0.0, 0.0, 0.0);
    outMotion[tid.xy] = float4(mv, 0.0, 0.0);
    outEmission[tid.xy] = float4(emissive, 1.0);

    // Importance-sample primary bounce direction via unified OpenPBR BSDF & emit into Wavefront queue
    RngState rng = RngState(tid.xy, cam.frameIndex, 4242u);
    BsdfSample smp = bsdf.sample(V, N, hit.tangent, hit.bitangent, rng.nextFloat2(), rng.nextFloat());
    if (smp.pdf > 1e-6 && any(smp.weight > float3(1e-5))) {
        uint bucket = computeMaterialSortBucket(hit.materialIndex, roughness, metallic);
        uint qIdx = 0u;
        InterlockedAdd(p.outQueueCounter[0], 1u, qIdx);
        uint dummyBucketCount = 0u;
        InterlockedAdd(p.outBucketCounts[bucket], 1u, dummyBucketCount);

        GpuRayQueueItem item;
        item.originAndTMin = float4(hit.posCamRel + N * 3e-3, 1e-3);
        item.dirAndPixel = float4(smp.wi, asfloat(pixelIdx));
        item.throughputAndKey = float4(clamp(smp.weight, float3(0.0), float3(8.0)), asfloat(bucket));
        item.metaAndRng = float4(smp.pdf, roughness, metallic, asfloat(rng.nextUint()));
        p.outRayQueue[qIdx] = item;
    }
}

// Stage 1b: Prefix-sum 32 material coherence buckets & scatter rays into sorted Wavefront queue
struct WavefrontSortParams {
    GpuRayQueueItem* inRays;
    GpuRayQueueItem* outSortedRays;
    uint* queueCounter;
    uint* bucketCounts;
    uint* bucketOffsets;
    uint maxRays;
    uint pad0;
    uint pad1;
};

struct WavefrontSortPush {
    WavefrontSortParams* params;
};

[[vk::push_constant]]
ConstantBuffer<WavefrontSortPush> sortPc;

[shader("compute")]
[numthreads(32, 1, 1)]
void csWavefrontBucketPrefix(uint3 tid : SV_DispatchThreadID) {
    if (tid.x != 0u) {
        return;
    }
    WavefrontSortParams p = sortPc.params[0];
    uint running = 0u;
    for (uint b = 0u; b < 32u; ++b) {
        p.bucketOffsets[b] = running;
        running += p.bucketCounts[b];
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csWavefrontBucketScatter(uint3 tid : SV_DispatchThreadID) {
    WavefrontSortParams p = sortPc.params[0];
    uint rayCount = min(p.queueCounter[0], p.maxRays);
    if (tid.x >= rayCount) {
        return;
    }
    GpuRayQueueItem item = p.inRays[tid.x];
    uint bucket = asuint(item.throughputAndKey.w) & 31u;
    uint dstIdx = 0u;
    InterlockedAdd(p.bucketOffsets[bucket], 1u, dstIdx);
    if (dstIdx < p.maxRays) {
        p.outSortedRays[dstIdx] = item;
    }
}
