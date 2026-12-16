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
import cyveyl.pathtracing.WavefrontCommon;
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

struct WavefrontTraceParams {
    GpuCameraData* camera;
    GpuRayQueueItem* sortedRayQueue;
    uint* queueCounter;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuSkyParams* sky;
    GpuRtMeshData* rtMeshes;
    GpuRtInstanceData* rtInstances;
    GpuReservoirGi* outGiReservoirs;
    uint lightCount;
    uint tlasIndex;
    uint maxRays;
    uint maxBounces;
    uint flags; // bit0=multiScaleAtmosphere, bit1=the light list holds a directional light (the
                // sun is sampled by NEE: BSDF rays must not add the sky's sun disk again)
    uint dispatchStride; // rays per dispatch row (= X groups * 64): rayIndex = y * stride + x
#if defined(CYVEYL_PATH_HOOKS)
    uint64_t pathHookData; // Renderer::setPathHookData()
#else
    uint pad1;
    uint pad2;
#endif
};

struct WavefrontTracePush {
    WavefrontTraceParams* params;
};

[[vk::push_constant]]
ConstantBuffer<WavefrontTracePush> pc;

// Stage 2: Compacted & material-sorted wavefront bounce tracer -> INITIAL ReSTIR GI reservoirs.
//
// Radiance semantics (identical for sky misses and surface hits): the reservoir stores the
// outgoing radiance Lo at the first secondary vertex x_s toward the visible point x_v, WITHOUT
// the primary BSDF weight. ReSTIR GI (RestirGi.slang) applies f(x_v)·|cos|·W at resolve time.
// Initial reservoir (Ouyang et al. 2021): M = 1, W = 1 / p_source(w) with p_source the solid
// angle pdf of the primary BSDF sample (stored in the queue item). Delta primary samples
// (smooth mirror/glass) cannot be re-evaluated: they are stored as non-reusable (W < 0) with
// their final contribution primaryWeight·Lo.
[shader("compute")]
[numthreads(64, 1, 1)]
void csWavefrontTrace(uint3 tid : SV_DispatchThreadID) {
    WavefrontTraceParams p = pc.params[0];
    uint rayCount = min(p.queueCounter[0], p.maxRays);
    // 2D dispatch: the X group count stays below maxComputeWorkGroupCount[0] at any resolution
    uint rayIdx = tid.y * p.dispatchStride + tid.x;
    if (rayIdx >= rayCount) {
        return;
    }

    GpuRayQueueItem item = p.sortedRayQueue[rayIdx];
    uint pixelIdx = asuint(item.dirAndPixel.w);
    uint rayFlags = asuint(item.metaAndRng.y);
    if ((rayFlags & kRayFlagNull) != 0u) {
        p.outGiReservoirs[pixelIdx] = emptyReservoirGi();
        return;
    }

    GpuSkyParams sky = p.sky[0];
    RngState rng = RngState(asuint(item.metaAndRng.w));
    bool multiScale = (p.flags & 1u) != 0u;
    bool sunIsNeeLight = (p.flags & 2u) != 0u; // any directional light, whatever its index

    float3 rayOrigin = item.originAndTMin.xyz;
    bool inMedium = (rayFlags & kRayFlagInMedium) != 0u;
    float3 rayDir = item.dirAndPixel.xyz;
    float3 primaryWeight = item.throughputAndKey.rgb;
    float primaryPdf = item.metaAndRng.x;
    bool primaryDelta = (rayFlags & kRayFlagDelta) != 0u;
    uint primaryMaterial = asuint(item.metaAndRng.z);
    float3 mediumSigmaA = inMedium ? computeBeerLambertSigmaA(p.materials[primaryMaterial]) : float3(0.0);

    // First bounce hit forms the ReSTIR GI sample point
    RtSurfaceHit firstHit = traceClosestHit(p.tlasIndex, rayOrigin, rayDir, 1e-4 * kUnitsPerMetre,
                                            1e5 * kUnitsPerMetre, p.rtMeshes, p.rtInstances,
                                            p.materials);
    GpuReservoirGi gi = emptyReservoirGi();
    if (!firstHit.hit) {
        // The primary vertex already received the sun through ReSTIR DI unless the lobe was delta
        float3 skyRad = evaluatePhysicalSkyWithCloudsEx(rayDir, sky, multiScale, 0.0,
                                                        primaryDelta || !sunIsNeeLight);
        if (inMedium) {
            skyRad = float3(0.0); // a ray inside a closed medium cannot escape without a hit
        }
        if (primaryDelta) {
            gi.sampleNormalAndW = float4(0.0, 0.0, 0.0, -1.0);
            gi.sampleRadianceAndSum = float4(primaryWeight * skyRad, 0.0);
        } else {
            gi.samplePosAndM = float4(rayDir, 1.0);
            gi.sampleNormalAndW = float4(0.0, 0.0, 0.0, 1.0 / max(primaryPdf, 1e-8));
            gi.sampleRadianceAndSum = float4(skyRad, 0.0);
        }
        p.outGiReservoirs[pixelIdx] = gi;
        return;
    }

    // Segment transmittance x_v -> x_s (inside the primary object's medium) is folded into Lo
    float3 segmentT = inMedium ? exp(-mediumSigmaA * firstHit.t) : float3(1.0);

    // Multi-bounce path continuation from the first secondary hit (unified OpenPBR BSDF)
    float3 Lo = float3(0.0);
    float3 subThroughput = float3(1.0);
    RtSurfaceHit hit = firstHit;
    float3 curDir = rayDir;
    uint bounces = max(1u, min(p.maxBounces, 5u));
    bool prevSpecular = primaryDelta; // vertex that emitted curDir had no NEE for that lobe

#if defined(CYVEYL_PATH_HOOKS)
    GpuCameraData hookCam = p.camera[0];
    uint hookWidth = max(uint(hookCam.viewportAndInv.x), 1u);
    PathHookContext hctx;
    hctx.hostData = p.pathHookData;
    hctx.pixel = uint2(pixelIdx % hookWidth, pixelIdx / hookWidth);
    hctx.pixelIndex = pixelIdx;
    hctx.width = hookWidth;
    hctx.frameIndex = hookCam.frameIndex;
    hctx.sampleIndex = 0u;
    hctx.seed = 0u;
    hctx.program = kPathHookWavefront;
    uint hookRecorded = 0u;
#endif

    for (uint b = 0u; b < bounces; ++b) {
        ResolvedSurfaceMaterial rm = resolveMaterialTexturesForView(
            p.materials[hit.materialIndex], hit.uv, hit.normal, hit.tangent, hit.bitangent, 1.0,
            -curDir);
        GpuMaterial mat = rm.mat;
#if defined(CYVEYL_PATH_HOOKS)
        hctx.seed = pcgHash(pixelIdx * 9781u + hctx.frameIndex * 6271u + b * 26699u + 7u);
        uint hostMat = hostMaterialFromFlags(mat.surfaceFlags);
        if (hostMat != 0u) {
            pathHookResolveMaterial(hctx, hostMat, hit.uv, rm.normal, rm.tangent, rm.bitangent,
                                    -curDir, mat);
        }
#endif
        OpenPbrSlab bsdf;
        bsdf.mat = mat;

        Lo += subThroughput * bsdf.emission();

        float3 V = -curDir;
        float3 N = rm.normal;
        float3 T = rm.tangent;
        float3 B = rm.bitangent;
        float3 P = hit.posCamRel;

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
        hv.throughput = subThroughput;
        hv.radiance = Lo; // see PathVertex::radiance
        hv.materialIndex = hit.materialIndex;
        hv.hostMaterialId = hostMat;
        hv.bounce = b + 1u;
        hv.frontFace = hit.frontFace;
        CyveylBsdf hBsdf = CyveylBsdf(bsdf, N, T, B, hit.frontFace);
        float3 cachedRadiance;
        if (pathHookTerminate(hctx, hv, cachedRadiance)) {
            Lo += subThroughput * cachedRadiance;
            break;
        }
#endif

        // NEE at the bounce vertex (shared light model & selection; BSDF rays below never
        // count analytic lights except after a delta lobe -> NEE weight is exactly 1)
        bool didNee = false;
        if (p.lightCount > 0u && !inMedium) {
            didNee = true;
            float pmf;
            float total;
            uint li = selectLight(p.lights, p.lightCount, P, rng.nextFloat(), pmf, total);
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
                        if (!traceShadowRay(p.tlasIndex, so, ls.wi, 1e-4 * kUnitsPerMetre, maxDist, p.rtMeshes,
                                            p.rtInstances, p.materials)) {
                            Lo += subThroughput * e.f * ls.Li * (abs(cosL) / (pmf * ls.pdf));
                        }
                    }
                }
            }
        }

        if (b + 1u >= bounces) {
            break;
        }

#if defined(CYVEYL_PATH_HOOKS)
        float2 hu = rng.nextFloat2();
        float huLobe = rng.nextFloat();
        BsdfSample smp;
        if (!pathHookSampleDirection(hctx, hv, hBsdf, hu, huLobe, smp)) {
            smp = bsdf.sampleWithSide(V, N, T, B, hu, huLobe, hit.frontFace);
        }
#else
        BsdfSample smp = bsdf.sampleWithSide(V, N, T, B, rng.nextFloat2(), rng.nextFloat(),
                                             hit.frontFace);
#endif
        if (smp.pdf <= 0.0 || all(smp.weight <= float3(0.0))) {
            break;
        }
#if defined(CYVEYL_PATH_HOOKS)
        pathHookRecordVertex(hctx, hv, smp, Lo);
        ++hookRecorded;
#endif
        subThroughput *= smp.weight;
        prevSpecular = smp.isDelta || !didNee;
        if (b >= 1u) {
            float survive = clamp(max(subThroughput.r, max(subThroughput.g, subThroughput.b)), 0.1, 0.95);
            if (rng.nextFloat() > survive) {
                break;
            }
            subThroughput /= survive;
        }

        if (smp.isTransmission) {
            inMedium = hit.frontFace;
            mediumSigmaA = inMedium ? computeBeerLambertSigmaA(mat) : float3(0.0);
        }
        float3 nextOrigin = offsetRayOrigin(P, hit.geomNormal, smp.wi);
        curDir = smp.wi;
        RtSurfaceHit nextHit = traceClosestHit(p.tlasIndex, nextOrigin, curDir, 1e-4 * kUnitsPerMetre,
                                               1e5 * kUnitsPerMetre, p.rtMeshes, p.rtInstances,
                                               p.materials);
        float tGeom = nextHit.hit ? nextHit.t : 1e30;
        if (prevSpecular && !inMedium) {
            // Analytic area lights are only reachable here after a delta lobe (no NEE for it)
            for (uint li = 0u; li < p.lightCount; ++li) {
                GpuLight l = p.lights[li];
                if (!lightIsArea(l)) {
                    continue;
                }
                float tl;
                float3 Le;
                float pdfL;
                if (intersectAreaLight(l, nextOrigin, curDir, tGeom, tl, Le, pdfL)) {
                    Lo += subThroughput * Le;
                }
            }
        }
        if (!nextHit.hit) {
            if (!inMedium) {
                Lo += subThroughput * evaluatePhysicalSkyWithCloudsEx(curDir, sky, multiScale, 0.0,
                                                                      prevSpecular || !sunIsNeeLight);
            }
            break;
        }
        if (inMedium) {
            subThroughput *= exp(-mediumSigmaA * nextHit.t);
        }
        hit = nextHit;
    }

#if defined(CYVEYL_PATH_HOOKS)
    pathHookEndPath(hctx, Lo, hookRecorded);
#endif
    Lo *= segmentT;
    if (any(isnan(Lo)) || any(isinf(Lo))) {
        Lo = float3(0.0);
    }
    Lo = max(Lo, float3(0.0));

    if (primaryDelta) {
        gi.sampleNormalAndW = float4(0.0, 0.0, 0.0, -1.0);
        gi.sampleRadianceAndSum = float4(primaryWeight * Lo, 0.0);
    } else {
        gi.samplePosAndM = float4(firstHit.posCamRel, 1.0);
        gi.sampleNormalAndW = float4(firstHit.normal, 1.0 / max(primaryPdf, 1e-8));
        gi.sampleRadianceAndSum = float4(Lo, 0.0);
    }
    p.outGiReservoirs[pixelIdx] = gi;
}
