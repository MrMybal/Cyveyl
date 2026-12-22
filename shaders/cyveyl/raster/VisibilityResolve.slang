#include "cyveyl/raster/OpaqueShading.slang"

struct ResolvePushConstants {
    ResolveScenePointers* params;
};

[[vk::push_constant]]
ConstantBuffer<ResolvePushConstants> pc;

// Motion vector of a sky pixel. The sky is at infinity: it moves on screen with the camera
// rotation only. farPt (the pixel's point at reversed-Z depth 1e-4) is far enough to stand for it:
// positions are camera-relative and both projections are infinite, so the same point projected
// by the current and the previous jitter-free matrices gives exactly that motion. A zero vector
// made the TAA and the upscaler smear the sky when the camera turns.
float2 skyMotionVector(float3 farPt, GpuCameraData cam) {
    return computeMotionVector(farPt, farPt, cam);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csVisibilityResolve(uint3 tid : SV_DispatchThreadID) {
    ResolveScenePointers p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    Texture2D<uint> visTex = gSampledTexturesUint[NonUniformResourceIndex(p.visBufferSampledIndex)];
    RWTexture2D<float4> outHdr = gStorageTextures[NonUniformResourceIndex(p.outHdrStorageIndex)];
    RWTexture2D<float4> outMotion =
        gStorageTextures[NonUniformResourceIndex(p.outMotionStorageIndex)];

    GpuCameraData cam = p.camera[0];
    GpuSkyParams sky = p.sky[0];
    float2 uv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
    uint rawVis = visTex.Load(int3(int(tid.x), int(tid.y), 0));

    // Sky / background pixel (physical sky+clouds OR bound HDRI environment)
    float cloudCov = ((p.flags & 8u) != 0u) ? p.cloudCoverage : 0.0;
    if (rawVis == 0u) {
        float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
        float3 rayDir = normalize(farPt);
        float3 skyRad = evaluatePhysicalSkyWithClouds(rayDir, sky, (p.flags & 4u) != 0u, cloudCov);
        outHdr[tid.xy] = float4(skyRad, 1.0);
        outMotion[tid.xy] = float4(skyMotionVector(farPt, cam), 0.0, 0.0);
        return;
    }

    SurfaceHit hit = decodeVisibilitySurface(rawVis, uv, cam, p.meshes, p.instances,
                                             p.visibleClusters);
    GpuMaterial rawMat = p.materials[hit.materialIndex];

    float3 V = normalize(-hit.posCamRel);
    float3 N = hit.normal;
    if (dot(N, V) < 0.0) {
        flipShadingFrame(N, hit.tangent, hit.bitangent);
    }

    ResolvedSurfaceMaterial rm =
        resolveMaterialTexturesForViewGrad(rawMat, hit.uv, hit.uvDx, hit.uvDy, N, hit.tangent,
                                           hit.bitangent, 0.0, V);
    GpuMaterial mat = rm.mat;
    N = rm.normal;
    hit.tangent = rm.tangent;
    hit.bitangent = rm.bitangent;

    // Apply projected deferred/visibility decals inside OBB volume
    applyProjectedDecals(hit.posCamRel, p, mat);

    OpenPbrSlab bsdf;
    bsdf.mat = mat;

    float ao = rm.ao;
    if ((p.flags & 2u) != 0u && p.gtaoSampledIndex != 0xFFFFFFFFu) {
        ao *= gSampledTextures[NonUniformResourceIndex(p.gtaoSampledIndex)]
                  .Load(int3(int(tid.x), int(tid.y), 0))
                  .x;
    }

    float3 radiance = bsdf.emission();
    float linearDepth = length(hit.posCamRel);

    // Direct lighting evaluated via Clustered Light Grid (when enabled) or full loop
    if (p.useClusteredLights != 0u && p.clusterGrid != nullptr &&
        p.clusterLightIndices != nullptr && p.clusterGridZ > 0u) {
        uint gx = uint(p.clusterDepthParams.z + 0.5);
        uint gy = uint(p.clusterDepthParams.w + 0.5);
        uint cx = min(uint(uv.x * float(gx)), gx - 1u);
        uint cy = min(uint(uv.y * float(gy)), gy - 1u);
        float viewZ = mulMat4(cam.view, float4(hit.posCamRel, 1.0)).x; // view +X = depth
        float nearZ = max(p.clusterDepthParams.x, 0.01 * kUnitsPerMetre);
        float farZ = max(p.clusterDepthParams.y, nearZ + 1.0 * kUnitsPerMetre);
        float zNorm = log2(max(viewZ, nearZ) / nearZ) / max(log2(farZ / nearZ), 1e-4);
        uint cz = min(uint(clamp(zNorm, 0.0, 0.9999) * float(p.clusterGridZ)), p.clusterGridZ - 1u);
        uint clusterIdx = (cz * gy + cy) * gx + cx;
        ClusterLightGridHeader hdr = p.clusterGrid[clusterIdx];
        for (uint ci = 0u; ci < hdr.count; ++ci) {
            uint li = p.clusterLightIndices[hdr.offset + ci];
            if (li < p.lightCount) {
                evaluateDirectLight(p.lights[li], li, hit.posCamRel, V, N, hit.tangent,
                                    hit.bitangent, linearDepth, bsdf, p, radiance);
            }
        }
    } else {
        for (uint li = 0u; li < p.lightCount; ++li) {
            evaluateDirectLight(p.lights[li], li, hit.posCamRel, V, N, hit.tangent, hit.bitangent,
                                linearDepth, bsdf, p, radiance);
        }
    }

    radiance = evaluateOpaqueAmbient(mat, N, V, hit.posCamRel, ao, sky, p, cloudCov, radiance);

    float2 mv = computeMotionVector(hit.posCamRel, hit.prevPosCamRel, cam);
    outHdr[tid.xy] = float4(max(float3(0.0), radiance), 1.0);
    outMotion[tid.xy] = float4(mv, 0.0, 0.0);
}

// Sky and motion vectors, surfaces left black (RenderSettings::enableOpaqueLighting = false): the
// opaque image an extension lights at RenderStage::OpaqueLighting. Same sky and same motion
// vectors as csVisibilityResolve; every pixel is written.
[shader("compute")]
[numthreads(8, 8, 1)]
void csVisibilitySkyMotion(uint3 tid : SV_DispatchThreadID) {
    ResolveScenePointers p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }
    Texture2D<uint> visTex = gSampledTexturesUint[NonUniformResourceIndex(p.visBufferSampledIndex)];
    RWTexture2D<float4> outHdr = gStorageTextures[NonUniformResourceIndex(p.outHdrStorageIndex)];
    RWTexture2D<float4> outMotion =
        gStorageTextures[NonUniformResourceIndex(p.outMotionStorageIndex)];
    uint rawVis = visTex.Load(int3(int(tid.x), int(tid.y), 0));
    GpuCameraData cam = p.camera[0];
    float2 uv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
    if (rawVis == 0u) {
        float cloudCov = ((p.flags & 8u) != 0u) ? p.cloudCoverage : 0.0;
        float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
        float3 skyRad = evaluatePhysicalSkyWithClouds(normalize(farPt), p.sky[0],
                                                      (p.flags & 4u) != 0u, cloudCov);
        outHdr[tid.xy] = float4(skyRad, 1.0);
        outMotion[tid.xy] = float4(skyMotionVector(farPt, cam), 0.0, 0.0);
        return;
    }
    SurfaceHit hit = decodeVisibilitySurface(rawVis, uv, cam, p.meshes, p.instances,
                                             p.visibleClusters);
    float2 mv = computeMotionVector(hit.posCamRel, hit.prevPosCamRel, cam);
    outHdr[tid.xy] = float4(0.0, 0.0, 0.0, 1.0);
    outMotion[tid.xy] = float4(mv, 0.0, 0.0);
}

// Motion vectors only (RasterForward: the forward pass shades, this pass writes the same motion
// vectors as csVisibilityResolve from the prepass visibility buffer)
[shader("compute")]
[numthreads(8, 8, 1)]
void csVisibilityMotion(uint3 tid : SV_DispatchThreadID) {
    ResolveScenePointers p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }
    Texture2D<uint> visTex = gSampledTexturesUint[NonUniformResourceIndex(p.visBufferSampledIndex)];
    RWTexture2D<float4> outMotion =
        gStorageTextures[NonUniformResourceIndex(p.outMotionStorageIndex)];
    uint rawVis = visTex.Load(int3(int(tid.x), int(tid.y), 0));
    GpuCameraData cam = p.camera[0];
    float2 uv = (float2(tid.xy) + 0.5) * cam.viewportAndInv.zw;
    if (rawVis == 0u) {
        float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
        outMotion[tid.xy] = float4(skyMotionVector(farPt, cam), 0.0, 0.0);
        return;
    }
    SurfaceHit hit = decodeVisibilitySurface(rawVis, uv, cam, p.meshes, p.instances,
                                             p.visibleClusters);
    float2 mv = computeMotionVector(hit.posCamRel, hit.prevPosCamRel, cam);
    outMotion[tid.xy] = float4(mv, 0.0, 0.0);
}
