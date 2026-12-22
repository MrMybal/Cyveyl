import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;
import cyveyl.common.Lights;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
import cyveyl.atmosphere.SkyAndMultiScale;
import cyveyl.pathtracing.RayQueryCommon;
#if defined(CYVEYL_PATH_HOOKS)
import cyveyl.common.FrameData;
import cyveyl.material.BsdfAdapter;
#if defined(CYVEYL_PATH_HOOKS_MODULE)
// The host's hooks module, chosen by name (-DCYVEYL_PATH_HOOKS_MODULE=MyPathHooks) rather than by
// include order: a host that puts Cyveyl's shader folder first still gets its own module.
import CYVEYL_PATH_HOOKS_MODULE;
#else
import cyveyl.hooks.PathHooks;
#endif
#endif

// Hardware Ray Tracing Pipeline (VK_KHR_ray_tracing_pipeline).
// The ray-gen is compiled twice from this file (CMakeLists.txt):
//   HardwareRtPathTrace.rgen.spv    : spvRayTracingKHR only, classic TraceRay (portable)
//   HardwareRtPathTraceSer.rgen.spv : -D CYVEYL_HW_SER=1, HitObject + ReorderThread
//                                     (VK_NV_ray_tracing_invocation_reorder)
// Any-hit alpha test: ahHardwareRtAlphaTest (primary hit group) and ahHardwareRtShadowAlphaTest
// (shadow hit group) -> HardwareRtAlphaTest.rahit.spv / HardwareRtShadowAlphaTest.rahit.spv,
// using the same alpha function as RayQuery traversal (rtAlphaTestPasses).
// Shares the EXACT same OpenPbrSlab BSDF, light model and GpuRtMeshData as OfflinePathTracer.

#ifdef CYVEYL_HW_SER
#if CYVEYL_HW_SER
#define CYVEYL_HW_SER_ENABLED 1
#endif
#endif
#ifndef CYVEYL_HW_SER_ENABLED
#define CYVEYL_HW_SER_ENABLED 0
#endif

struct HwRtPathTraceParams {
    GpuCameraData* camera;
    GpuRtMeshData* rtMeshes;
    GpuRtInstanceData* rtInstances;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuSkyParams* sky;
    uint lightCount;
    uint tlasIndex;
    uint accumStorageIndex;
    uint outHdrStorageIndex;
    uint width;
    uint height;
    uint maxBounces;
    uint sampleIndex;
    uint flags; // bit0=multiScaleAtmosphere, bit1=volumetricClouds, bit2=enableHardwareSer
    float cloudCoverage;
#if defined(CYVEYL_PATH_HOOKS)
    uint64_t pathHookData; // Renderer::setPathHookData()
#endif
};

struct HwRtPushConstants {
    HwRtPathTraceParams* params;
};

[[vk::push_constant]]
ConstantBuffer<HwRtPushConstants> pc;

struct PrimaryHitPayload {
    uint hit;
    uint instanceIdx;
    uint geomIdx;
    uint primIdx;
    float t;
    float2 bary;
    uint frontFace;
};

struct ShadowPayload {
    uint occluded;
};

[shader("closesthit")]
void chHardwareRtHit(inout PrimaryHitPayload payload, BuiltInTriangleIntersectionAttributes attribs) {
    payload.hit = 1u;
    payload.instanceIdx = InstanceID();
    payload.geomIdx = GeometryIndex();
    payload.primIdx = PrimitiveIndex();
    payload.t = RayTCurrent();
    payload.bary = attribs.barycentrics;
    payload.frontFace = (HitKind() == HIT_KIND_TRIANGLE_FRONT_FACE) ? 1u : 0u;
}

[shader("miss")]
void msHardwareRtMiss(inout PrimaryHitPayload payload) {
    payload.hit = 0u;
}

[shader("closesthit")]
void chHardwareRtShadow(inout ShadowPayload payload, BuiltInTriangleIntersectionAttributes attribs) {
    payload.occluded = 1u;
}

[shader("miss")]
void msHardwareRtShadowMiss(inout ShadowPayload payload) {
    payload.occluded = 0u;
}

// Any-hit alpha test (runs only for non-opaque geometry). InstanceID() is the
// instanceCustomIndex = index into rtInstances, exactly like RayQuery CandidateInstanceID().
bool hwAnyHitAlphaPasses(float2 bary) {
    HwRtPathTraceParams p = pc.params[0];
    GpuRtInstanceData inst = p.rtInstances[InstanceID()];
    return rtAlphaTestPasses(inst, p.rtMeshes, p.materials, GeometryIndex(), PrimitiveIndex(), bary);
}

[shader("anyhit")]
void ahHardwareRtAlphaTest(inout PrimaryHitPayload payload, BuiltInTriangleIntersectionAttributes attribs) {
    if (!hwAnyHitAlphaPasses(attribs.barycentrics)) {
        IgnoreHit();
    }
}

[shader("anyhit")]
void ahHardwareRtShadowAlphaTest(inout ShadowPayload payload, BuiltInTriangleIntersectionAttributes attribs) {
    if (!hwAnyHitAlphaPasses(attribs.barycentrics)) {
        IgnoreHit();
    }
}

RtSurfaceHit decodeRtPayloadHit(PrimaryHitPayload pl, float3 rayDir, GpuRtMeshData* rtMeshes,
                                GpuRtInstanceData* rtInstances) {
    GpuRtInstanceData inst = rtInstances[pl.instanceIdx];
    GpuRtMeshData mesh = rtMeshes[inst.rtMeshIndex];
    return buildRtSurfaceHit(inst, mesh, pl.instanceIdx, pl.geomIdx, pl.primIdx, pl.bary, pl.t,
                             rayDir);
}

bool traceHardwareShadowRay(RaytracingAccelerationStructure tlas, float3 origin, float3 dir,
                            float tMin, float tMax) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;
    ShadowPayload sp;
    sp.occluded = 1u;
    // The shadow hit group any-hit (alpha test) still runs on non-opaque candidates.
    TraceRay(tlas,
             RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER,
             0xFFu, 1u, 0u, 1u, ray, sp);
    return (sp.occluded != 0u);
}

void tracePrimaryRay(RaytracingAccelerationStructure tlas, RayDesc ray, HwRtPathTraceParams p,
                     bool useSer, inout PrimaryHitPayload pl) {
#if CYVEYL_HW_SER_ENABLED
    // Hardware SER: trace into a HitObject, build a coherence hint (hit/miss + material id +
    // roughness bucket) and reorder threads BEFORE the BSDF/NEE work.
    HitObject hitObj = HitObject::TraceRay(tlas, RAY_FLAG_NONE, 0xFFu, 0u, 0u, 0u, ray, pl);
    if (useSer) {
        uint hint = 0u;
        if (hitObj.IsHit()) {
            uint instId = hitObj.GetInstanceID();
            GpuRtInstanceData inst = p.rtInstances[instId];
            GpuMaterial hm = p.materials[inst.materialIndex];
            uint roughBucket = min(uint(saturate(hm.baseParams.y) * 4.0), 3u);
            hint = 0x80u | ((inst.materialIndex & 0x1Fu) << 2u) | roughBucket;
        }
        ReorderThread(hitObj, hint, 8u);
    }
    HitObject::Invoke(tlas, hitObj, pl);
#else
    // Portable path: plain TraceRay (valid on every VK_KHR_ray_tracing_pipeline device)
    TraceRay(tlas, RAY_FLAG_NONE, 0xFFu, 0u, 0u, 0u, ray, pl);
#endif
}

[shader("raygeneration")]
void rgHardwareRtPathTrace() {
    uint3 launchIdx = DispatchRaysIndex();
    HwRtPathTraceParams p = pc.params[0];
    if (launchIdx.x >= p.width || launchIdx.y >= p.height) {
        return;
    }

    GpuCameraData cam = p.camera[0];
    GpuSkyParams sky = p.sky[0];
    RaytracingAccelerationStructure tlas =
        gAccelerationStructures[NonUniformResourceIndex(p.tlasIndex)];

    RngState rng = RngState(launchIdx.xy, p.sampleIndex, 1337u);
    float2 jitter = rng.nextFloat2();
    float2 uv = (float2(launchIdx.xy) + jitter) * cam.viewportAndInv.zw;
    float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);

    float3 rayOrigin = float3(0.0, 0.0, 0.0);
    float3 rayDir = normalize(farPt);
    float3 throughput = float3(1.0, 1.0, 1.0);
    float3 radiance = float3(0.0, 0.0, 0.0);
    bool inMedium = false;
    float3 mediumSigmaA = float3(0.0);
    float cloudCov = ((p.flags & 2u) != 0u) ? p.cloudCoverage : 0.0;
    bool useSer = ((p.flags & 4u) != 0u);
    bool multiScale = (p.flags & 1u) != 0u;

    // Previous scattering vertex (MIS of BSDF-sampled area-light hits, sun-disk exclusion)
    bool prevSpecular = true;
    float prevBsdfPdf = 0.0;
    float3 prevPos = float3(0.0);
    float prevLightTotal = -1.0;

    // Same path length, ray extent and sky as the RayQuery reference (OfflinePathTracer.slang):
    // the two reference tracers must converge to the same image.
    uint bounces = max(1u, min(p.maxBounces, 16u));
    float rayTMax = 1e6 * kUnitsPerMetre;

#if defined(CYVEYL_PATH_HOOKS)
    PathHookContext hctx;
    hctx.hostData = p.pathHookData;
    hctx.pixel = launchIdx.xy;
    hctx.pixelIndex = launchIdx.y * p.width + launchIdx.x;
    hctx.width = p.width;
    hctx.frameIndex = cam.frameIndex;
    hctx.sampleIndex = p.sampleIndex;
    hctx.seed = 0u;
    hctx.program = kPathHookOfflineRtPipe;
    uint hookRecorded = 0u;
#endif

    for (uint bounce = 0u; bounce < bounces; ++bounce) {
        RayDesc ray;
        ray.Origin = rayOrigin;
        ray.Direction = rayDir;
        ray.TMin = 1e-4 * kUnitsPerMetre;
        ray.TMax = rayTMax;

        PrimaryHitPayload pl;
        pl.hit = 0u;
        pl.instanceIdx = 0u;
        pl.geomIdx = 0u;
        pl.primIdx = 0u;
        pl.t = rayTMax;
        pl.bary = float2(0.0, 0.0);
        pl.frontFace = 1u;
        tracePrimaryRay(tlas, ray, p, useSer, pl);

        float tGeom = (pl.hit != 0u) ? pl.t : 1e30;
        if (p.lightCount > 0u && !inMedium) {
            for (uint li = 0u; li < p.lightCount; ++li) {
                GpuLight l = p.lights[li];
                if (!lightIsArea(l)) {
                    continue;
                }
                float tl;
                float3 Le;
                float pdfL;
                if (intersectAreaLight(l, rayOrigin, rayDir, tGeom, tl, Le, pdfL)) {
                    float w = 1.0;
                    if (!prevSpecular) {
                        float pmf = lightSelectionPmf(p.lights, p.lightCount, prevPos, li, prevLightTotal);
                        w = powerHeuristic(prevBsdfPdf, pmf * pdfL);
                    }
                    radiance += throughput * Le * w;
                }
            }
        }

        if (pl.hit == 0u) {
            bool includeSun = prevSpecular || !lightsIncludeSun(p.lights, p.lightCount);
            // Clouds on every bounce, like the RayQuery reference (they were only on camera rays)
            float3 skyCol = evaluatePhysicalSkyWithCloudsEx(rayDir, sky, multiScale, cloudCov,
                                                            includeSun);
            radiance += throughput * skyCol;
            break;
        }

        if (inMedium) {
            throughput *= exp(-mediumSigmaA * pl.t);
        }

        RtSurfaceHit hit = decodeRtPayloadHit(pl, rayDir, p.rtMeshes, p.rtInstances);
        ResolvedSurfaceMaterial rm = resolveMaterialTexturesForView(
            p.materials[hit.materialIndex], hit.uv, hit.normal, hit.tangent, hit.bitangent,
            (bounce == 0u) ? 0.0 : 1.0, -rayDir);
        GpuMaterial mat = rm.mat;
        float3 N = rm.normal;
        float3 T = rm.tangent;
        float3 B = rm.bitangent;
        float3 V = -rayDir;
        float3 P = hit.posCamRel;
#if defined(CYVEYL_PATH_HOOKS)
        hctx.seed = pcgHash(hctx.pixelIndex * 9781u + p.sampleIndex * 6271u + bounce * 26699u + 1u);
        uint hostMat = hostMaterialFromFlags(mat.surfaceFlags);
        if (hostMat != 0u) {
            pathHookResolveMaterial(hctx, hostMat, hit.uv, N, T, B, V, mat);
        }
#endif

        OpenPbrSlab bsdf;
        bsdf.mat = mat;
        radiance += throughput * bsdf.emission();

#if defined(CYVEYL_PATH_HOOKS)
        PathVertex hv;
        hv.position = P;
        hv.normal = N;
        hv.tangent = T;
        hv.bitangent = B;
        hv.geomNormal = dot(hit.geomNormal, V) >= 0.0 ? hit.geomNormal : -hit.geomNormal;
        hv.wo = V;
        hv.roughness = clamp(mat.baseParams.y, 0.0, 1.0);
        FrameDataAlbedos hAlb = frameDataAlbedos(mat, max(abs(dot(N, V)), 1e-4));
        hv.diffuseAlbedo = hAlb.diffuse;
        hv.specularAlbedo = hAlb.specular;
        hv.throughput = throughput;
        hv.radiance = radiance; // see PathVertex::radiance
        hv.materialIndex = hit.materialIndex;
        hv.hostMaterialId = hostMat;
        hv.bounce = bounce;
        hv.frontFace = hit.frontFace;
        CyveylBsdf hBsdf = CyveylBsdf(bsdf, N, T, B, hit.frontFace);
        float3 cachedRadiance;
        if (pathHookTerminate(hctx, hv, cachedRadiance)) {
            radiance += throughput * cachedRadiance;
            break;
        }
#endif

        // Next-Event Estimation: ONE light per vertex chosen by the shared power/distance
        // selection (instead of one shadow ray per light), shared light model, MIS.
        bool didNee = false;
        float lightTotal = -1.0;
        if (!inMedium && p.lightCount > 0u) {
            didNee = true;
            float pmf;
            uint li = selectLight(p.lights, p.lightCount, P, rng.nextFloat(), pmf, lightTotal);
            float2 uL = rng.nextFloat2();
            if (li != 0xFFFFFFFFu && pmf > 0.0) {
                LightSample ls = sampleLight(p.lights[li], P, uL);
                float cosL = dot(N, ls.wi);
                if (ls.valid && abs(cosL) > 1e-5) {
                    BsdfEval e = bsdf.evalWithSide(V, ls.wi, N, T, B, hit.frontFace);
                    if (any(e.f > float3(0.0))) {
                        float3 so = offsetRayOrigin(P, hit.geomNormal, ls.wi);
                        float maxDist = (ls.dist >= kLightInfiniteDistance) ? kLightInfiniteDistance
                                                                            : ls.dist * (1.0 - 1e-4);
                        if (!traceHardwareShadowRay(tlas, so, ls.wi, 1e-4 * kUnitsPerMetre, maxDist)) {
                            // No BSDF ray leaves the last vertex: nothing shares the light with
                            // this sample there
                            bool soleSample = ls.isDelta || bounce + 1u == bounces;
#if defined(CYVEYL_PATH_HOOKS)
                            float w = soleSample ? 1.0
                                                 : powerHeuristic(pmf * ls.pdf,
                                                                  pathHookDirectionPdf(hctx, hv, hBsdf,
                                                                                       ls.wi, e.pdf));
#else
                            float w = soleSample ? 1.0 : powerHeuristic(pmf * ls.pdf, e.pdf);
#endif
                            radiance += throughput * e.f * ls.Li * (abs(cosL) * w / (pmf * ls.pdf));
                        }
                    }
                }
            }
        }

#if defined(CYVEYL_PATH_HOOKS)
        float2 hu = rng.nextFloat2();
        float huLobe = rng.nextFloat();
        BsdfSample smp;
        if (!pathHookSampleDirection(hctx, hv, hBsdf, hu, huLobe, smp)) {
            smp = bsdf.sampleWithSide(V, N, T, B, hu, huLobe, hit.frontFace);
        }
#else
        BsdfSample smp = bsdf.sampleWithSide(V, N, T, B, rng.nextFloat2(), rng.nextFloat(), hit.frontFace);
#endif
        if (smp.pdf <= 0.0 || all(smp.weight <= float3(0.0))) {
            break;
        }
#if defined(CYVEYL_PATH_HOOKS)
        pathHookRecordVertex(hctx, hv, smp, radiance);
        ++hookRecorded;
#endif
        throughput *= smp.weight;
        prevSpecular = smp.isDelta || !didNee;
        prevBsdfPdf = smp.pdf;
        prevPos = P;
        prevLightTotal = lightTotal;

        if (smp.isTransmission) {
            inMedium = hit.frontFace;
            mediumSigmaA = inMedium ? computeBeerLambertSigmaA(mat) : float3(0.0);
        }
        rayOrigin = offsetRayOrigin(P, hit.geomNormal, smp.wi);
        rayDir = smp.wi;

        if (bounce >= 2u) {
            float pCont = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
            if (rng.nextFloat() > pCont) {
                break;
            }
            throughput /= pCont;
        }
    }
#if defined(CYVEYL_PATH_HOOKS)
    pathHookEndPath(hctx, radiance, hookRecorded);
#endif

    if (any(isnan(radiance)) || any(isinf(radiance))) {
        radiance = float3(0.0);
    }
    radiance = max(radiance, float3(0.0));

    RWTexture2D<float4> accumTex = gStorageTextures[NonUniformResourceIndex(p.accumStorageIndex)];
    RWTexture2D<float4> outHdr = gStorageTextures[NonUniformResourceIndex(p.outHdrStorageIndex)];

    float3 avg;
    if (p.sampleIndex == 0u) {
        avg = radiance;
    } else {
        float3 prev = accumTex[launchIdx.xy].rgb;
        float invN = 1.0 / float(p.sampleIndex + 1u);
        avg = lerp(prev, radiance, invN);
    }
    accumTex[launchIdx.xy] = float4(avg, 1.0);
    outHdr[launchIdx.xy] = float4(avg, 1.0);
}
