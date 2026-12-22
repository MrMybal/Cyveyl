import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.common.Lights;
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
    uint flags; // bit0=multiScaleAtmosphere, bit1=hardware SER enabled (reserved: not read
                // here), bit2=ReSTIR PT (write outPtVertices, no ray queue)
    uint lightCount; // 0: the scene has no area light
    GpuPtPrimaryVertex* outPtVertices; // ReSTIR PT only
    GpuLight* lights;
};

struct WavefrontPrimaryPush {
    WavefrontPrimaryParams* params;
};

[[vk::push_constant]]
ConstantBuffer<WavefrontPrimaryPush> pc;

// Wave-aggregated queue append: one global atomic per wave for the queue counter and one per
// distinct bucket present in the wave (instead of two atomics per thread).
uint appendRayWaveAggregated(uint* queueCounter, uint* bucketCounts, bool emit, uint bucket) {
    uint emitCount = WaveActiveCountBits(emit);
    uint laneOffset = WavePrefixCountBits(emit);
    uint base = 0u;
    if (emitCount > 0u && WaveIsFirstLane()) {
        InterlockedAdd(queueCounter[0], emitCount, base);
    }
    base = WaveReadLaneFirst(base);

    bool pending = emit;
    while (WaveActiveAnyTrue(pending)) {
        uint b = WaveActiveMin(pending ? bucket : 0xFFFFFFFFu);
        bool mine = pending && (bucket == b);
        uint cnt = WaveActiveCountBits(mine);
        if (WaveIsFirstLane()) {
            uint dummy = 0u;
            InterlockedAdd(bucketCounts[b], cnt, dummy);
        }
        pending = pending && !mine;
    }
    return base + laneOffset;
}

// Analytic area lights (sphere, rectangle) between the camera and the surface at `tMax` along
// `dir`: they have no geometry, and no light sampling reaches them from the camera. Part of the
// emission of the pixel, in its record and in the emission guide, so that no denoiser blurs them.
float3 cameraAreaLightRadiance(GpuLight* lights, uint lightCount, float3 dir, float tMax) {
    float3 radiance = float3(0.0);
    for (uint i = 0u; i < lightCount; ++i) {
        GpuLight l = lights[i];
        if (!lightIsArea(l)) {
            continue;
        }
        float tHit;
        float3 Le;
        float pdf;
        if (intersectAreaLight(l, float3(0.0), dir, tMax, tHit, Le, pdf)) {
            radiance += Le;
        }
    }
    return radiance;
}

// Stage 1: Visibility Buffer -> G-Buffer guides + compacted Wavefront primary bounce ray queue.
// EVERY non-sky pixel appends exactly one queue item: a real BSDF ray, or a "null" item
// (kRayFlagNull) when sampling failed, so WavefrontTrace writes the pixel's CURRENT GI reservoir
// every frame (empty for null items) and no stale reservoir from a previous frame survives.
// Sky pixels are never read from the current reservoir buffer (RestirGi early-outs on sky).
[shader("compute")]
[numthreads(8, 8, 1)]
void csWavefrontPrimary(uint3 tid : SV_DispatchThreadID) {
    WavefrontPrimaryParams p = pc.params[0];
    bool inside = (tid.x < p.width && tid.y < p.height);

    bool emit = false;
    uint bucket = 0u;
    GpuRayQueueItem item;
    item.originAndTMin = float4(0.0);
    item.dirAndPixel = float4(0.0);
    item.throughputAndKey = float4(0.0);
    item.metaAndRng = float4(0.0);

    if (inside) {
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
            float3 skyDir = normalize(farPt);
            float3 skyRad = evaluatePhysicalSky(skyDir, sky, (p.flags & 1u) != 0u) +
                            cameraAreaLightRadiance(p.lights, p.lightCount, skyDir, 1e30);

            GpuPrimarySurface surf;
            surf.posAndDepth = float4(0.0, 0.0, 0.0, 0.0);
            surf.normalAndMatId = float4(kWorldUp, asfloat(0xFFFFFFFFu));
            surf.albedoAndRough = float4(1.0, 1.0, 1.0, 1.0);
            surf.emissionAndMeta = float4(skyRad, 0.0);
            p.outSurfaces[pixelIdx] = surf;

            outAlbedo[tid.xy] = float4(1.0, 1.0, 1.0, 1.0);
            outNormRough[tid.xy] = float4(kWorldUp, 1.0);
            outDepth[tid.xy] = float4(0.0, 0.0, 0.0, 0.0);
            // The sky is at infinity: it moves on screen with the camera rotation only (same
            // convention as the raster resolve), so the TAA / upscaler reproject it.
            outMotion[tid.xy] = float4(computeMotionVector(farPt, farPt, cam), 0.0, 0.0);
            outEmission[tid.xy] = float4(toImageRadiance(skyRad), 1.0);
            if ((p.flags & 4u) != 0u) {
                GpuPtPrimaryVertex pv;
                pv.posAndMat = float4(0.0, 0.0, 0.0, asfloat(kPtNoMaterial));
                pv.frame = uint4(0u);
                pv.uvMvFlags = float4(0.0);
                p.outPtVertices[pixelIdx] = pv;
            }
        } else {
            SurfaceHit hit =
                decodeVisibilitySurface(rawVis, uv, cam, p.meshes, p.instances, p.visibleClusters);
            GpuMaterial rawMat = p.materials[hit.materialIndex];

            float3 V = normalize(-hit.posCamRel);
            float3 N = hit.normal;
            if (dot(N, V) < 0.0) {
                flipShadingFrame(N, hit.tangent, hit.bitangent);
            }
            // Geometric normal facing the camera: robust ray-origin offset
            float3 Ng = hit.frontFace ? hit.geomNormal : -hit.geomNormal;
            float2 mv = computeMotionVector(hit.posCamRel, hit.prevPosCamRel, cam);
            bool restirPt = (p.flags & 4u) != 0u;
            if (restirPt) {
                GpuPtPrimaryVertex pv;
                pv.posAndMat = float4(hit.posCamRel, asfloat(hit.materialIndex));
                pv.frame = uint4(ptEncodeOct(N), ptEncodeOct(hit.tangent), ptEncodeOct(hit.bitangent),
                                 ptEncodeOct(Ng));
                pv.uvMvFlags = float4(hit.uv, asfloat(f32tof16(mv.x) | (f32tof16(mv.y) << 16u)),
                                      asfloat(hit.frontFace ? 1u : 0u));
                p.outPtVertices[pixelIdx] = pv;
            }

            ResolvedSurfaceMaterial rm = resolveMaterialTexturesForViewGrad(
                rawMat, hit.uv, hit.uvDx, hit.uvDy, N, hit.tangent, hit.bitangent, 0.0, V);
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
            float3 emissive = bsdf.emission() + cameraAreaLightRadiance(p.lights, p.lightCount, -V,
                                                                        linearDepth);

            GpuPrimarySurface surf;
            surf.posAndDepth = float4(hit.posCamRel, linearDepth);
            surf.normalAndMatId = float4(N, asfloat(hit.materialIndex));
            surf.albedoAndRough = float4(albedo, hit.frontFace ? roughness : -roughness);
            surf.emissionAndMeta = float4(emissive, metallic);
            p.outSurfaces[pixelIdx] = surf;

            // Guide buffers for SVGF denoiser (albedo demodulation + edge-stopping normals/depth)
            outAlbedo[tid.xy] = float4(max(albedo, float3(0.04)), 1.0);
            outNormRough[tid.xy] = float4(N, roughness);
            outDepth[tid.xy] = float4(linearDepth, 0.0, 0.0, 0.0);
            outMotion[tid.xy] = float4(mv, 0.0, 0.0);
            outEmission[tid.xy] = float4(toImageRadiance(emissive), 1.0);

            // Importance-sample the primary bounce via the unified OpenPBR BSDF (real frontFace:
            // the IOR side matters for refraction) and emit it into the Wavefront queue.
            if (restirPt) {
                // ReSTIR PT traces its own path trees (RestirPt.slang): no wavefront queue item
                return;
            }
            RngState rng = RngState(tid.xy, cam.frameIndex, 4242u);
            BsdfSample smp = bsdf.sampleWithSide(V, N, hit.tangent, hit.bitangent, rng.nextFloat2(),
                                                 rng.nextFloat(), hit.frontFace);
            emit = true;
            uint flags = 0u;
            if (smp.pdf > 0.0 && any(smp.weight > float3(0.0))) {
                bucket = computeMaterialSortBucket(hit.materialIndex, roughness, metallic,
                                                   smp.isTransmission);
                // Offset along the camera-facing geometric normal, on the side of the new ray
                // (1 mm + a depth-relative term)
                float side = (dot(smp.wi, Ng) >= 0.0) ? 1.0 : -1.0;
                float3 qOrigin =
                    hit.posCamRel + Ng * (side * (1e-3 * kUnitsPerMetre + 1e-5 * linearDepth));
                bool entersMedium = smp.isTransmission && hit.frontFace;
                flags |= smp.isDelta ? kRayFlagDelta : 0u;
                flags |= entersMedium ? kRayFlagInMedium : 0u;
                item.originAndTMin = float4(qOrigin, (entersMedium ? -1.0e-4 : 1.0e-4) * kUnitsPerMetre);
                item.dirAndPixel = float4(smp.wi, asfloat(pixelIdx));
                item.throughputAndKey = float4(smp.weight, asfloat(bucket));
                item.metaAndRng = float4(smp.pdf, asfloat(flags), asfloat(hit.materialIndex),
                                         asfloat(rng.nextUint()));
            } else {
                bucket = 31u;
                item.originAndTMin = float4(hit.posCamRel, 1.0e-4 * kUnitsPerMetre);
                item.dirAndPixel = float4(0.0, 0.0, 0.0, asfloat(pixelIdx));
                item.throughputAndKey = float4(0.0, 0.0, 0.0, asfloat(bucket));
                item.metaAndRng = float4(0.0, asfloat(kRayFlagNull), asfloat(hit.materialIndex), 0.0);
            }
        }
    }

    // Wave-uniform control flow from here (all lanes, including out-of-range ones, participate)
    uint qIdx = appendRayWaveAggregated(p.outQueueCounter, p.outBucketCounts, emit, bucket);
    if (emit) {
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
    uint dispatchStride; // csWavefrontBucketScatter: rays per dispatch row (= X groups * 64)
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
    // 2D dispatch: the X group count stays below maxComputeWorkGroupCount[0] at any resolution
    uint rayIdx = tid.y * p.dispatchStride + tid.x;
    if (rayIdx >= rayCount) {
        return;
    }
    GpuRayQueueItem item = p.inRays[rayIdx];
    uint bucket = asuint(item.throughputAndKey.w) & 31u;
    uint dstIdx = 0u;
    InterlockedAdd(p.bucketOffsets[bucket], 1u, dstIdx);
    if (dstIdx < p.maxRays) {
        p.outSortedRays[dstIdx] = item;
    }
}
