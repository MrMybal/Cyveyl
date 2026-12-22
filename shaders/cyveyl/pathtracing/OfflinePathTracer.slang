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

struct PathTraceParams {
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
    uint sampleIndex; // 0 = reset accumulation, N = progressive blend 1/(N+1)
    uint flags;       // bit0=multiScaleAtmosphere, bit1=volumetricClouds
    float cloudCoverage;
#if defined(CYVEYL_PATH_HOOKS)
    uint64_t pathHookData; // Renderer::setPathHookData()
#endif
};

struct PathTracePushConstants {
    PathTraceParams* params;
};

[[vk::push_constant]]
ConstantBuffer<PathTracePushConstants> pc;

// Progressive UNBIASED Monte Carlo ground-truth path tracer (VK_KHR_ray_query + OpenPBR).
//  * NEE: one light per vertex picked by the shared light selection (common/Lights.slang),
//    sampled with the shared light model (cone for spheres, area for rects, delta for
//    directional/point/spot), MIS (power heuristic) against BSDF sampling for area lights.
//  * BSDF-sampled rays hit area lights analytically and are MIS-weighted with the NEE density
//    of the previous vertex; delta BSDF lobes (smooth glass) count light hits with weight 1.
//  * The sky's decorative sun disk is only added to camera rays and rays leaving a delta lobe
//    (or a vertex without NEE) when NEE samples a directional light (the sun, at any index of
//    the light list): otherwise it would double count the directional light.
//  * No throughput/radiance clamp, no +0.01 in 1/d^2 (both biased the reference).
[shader("compute")]
[numthreads(8, 8, 1)]
void csOfflinePathTrace(uint3 tid : SV_DispatchThreadID) {
    PathTraceParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    GpuCameraData cam = p.camera[0];
    GpuSkyParams sky = p.sky[0];
    RngState rng = RngState(tid.xy, p.sampleIndex, 31337u);

    // Subpixel jitter for antialiasing
    float2 jitter = rng.nextFloat2();
    float2 uv = (float2(tid.xy) + jitter) * cam.viewportAndInv.zw;
    float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
    float3 rayOrigin = float3(0.0, 0.0, 0.0);
    float3 rayDir = normalize(farPt);

    float3 throughput = float3(1.0, 1.0, 1.0);
    float3 radiance = float3(0.0, 0.0, 0.0);
    bool inMedium = false;
    float3 mediumSigmaA = float3(0.0, 0.0, 0.0);
    bool multiScale = (p.flags & 1u) != 0u;
    float cloudCov = ((p.flags & 2u) != 0u) ? p.cloudCoverage : 0.0;

    // State of the previous scattering vertex (for MIS of BSDF-sampled light hits)
    bool prevSpecular = true; // camera ray / delta lobe / vertex without NEE
    float prevBsdfPdf = 0.0;
    float3 prevPos = float3(0.0);
    float prevLightTotal = -1.0;

    uint bounces = max(1u, min(p.maxBounces, 16u));

#if defined(CYVEYL_PATH_HOOKS)
    PathHookContext hctx;
    hctx.hostData = p.pathHookData;
    hctx.pixel = tid.xy;
    hctx.pixelIndex = tid.y * p.width + tid.x;
    hctx.width = p.width;
    hctx.frameIndex = cam.frameIndex;
    hctx.sampleIndex = p.sampleIndex;
    hctx.seed = 0u;
    hctx.program = kPathHookOfflineQuery;
    uint hookRecorded = 0u;
#endif

    for (uint bounce = 0u; bounce < bounces; ++bounce) {
        RtSurfaceHit hit = traceClosestHit(p.tlasIndex, rayOrigin, rayDir, 1e-4 * kUnitsPerMetre,
                                           1e6 * kUnitsPerMetre, p.rtMeshes, p.rtInstances,
                                           p.materials);
        float tGeom = hit.hit ? hit.t : 1e30;

        // Analytic area lights hit by the BSDF-sampled ray (closer than the geometry)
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

        if (!hit.hit) {
            bool includeSun = prevSpecular || !lightsIncludeSun(p.lights, p.lightCount);
            float3 skyRad = evaluatePhysicalSkyWithCloudsEx(rayDir, sky, multiScale, cloudCov, includeSun);
            radiance += throughput * skyRad;
            break;
        }

        // Exact Beer-Lambert volumetric absorption while travelling inside a dielectric
        if (inMedium) {
            throughput *= exp(-mediumSigmaA * hit.t);
        }

        ResolvedSurfaceMaterial rm = resolveMaterialTexturesForView(
            p.materials[hit.materialIndex], hit.uv, hit.normal, hit.tangent, hit.bitangent,
            bounce == 0u ? 0.0 : 1.0, -rayDir);
        GpuMaterial mat = rm.mat;
#if defined(CYVEYL_PATH_HOOKS)
        hctx.seed = pcgHash(hctx.pixelIndex * 9781u + p.sampleIndex * 6271u + bounce * 26699u + 1u);
        uint hostMat = hostMaterialFromFlags(mat.surfaceFlags);
        if (hostMat != 0u) {
            pathHookResolveMaterial(hctx, hostMat, hit.uv, rm.normal, rm.tangent, rm.bitangent,
                                    -rayDir, mat);
        }
#endif
        OpenPbrSlab bsdf;
        bsdf.mat = mat;

        // Emissive surfaces are not light-sampled: BSDF hits always count fully
        radiance += throughput * bsdf.emission();

        float3 V = -rayDir;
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

        // Next Event Estimation with MIS
        bool didNee = false;
        float lightTotal = -1.0;
        if (p.lightCount > 0u && !inMedium) {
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
                        float maxDist = ls.isDelta && ls.dist >= kLightInfiniteDistance
                                            ? kLightInfiniteDistance
                                            : ls.dist * (1.0 - 1e-4);
                        if (!traceShadowRay(p.tlasIndex, so, ls.wi, 1e-4 * kUnitsPerMetre, maxDist, p.rtMeshes,
                                            p.rtInstances, p.materials)) {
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

        // Importance-sample the unified OpenPBR BSDF (Snell refraction + TIR)
        float2 u = rng.nextFloat2();
        float uLobe = rng.nextFloat();
#if defined(CYVEYL_PATH_HOOKS)
        BsdfSample smp;
        if (!pathHookSampleDirection(hctx, hv, hBsdf, u, uLobe, smp)) {
            smp = bsdf.sampleWithSide(V, N, T, B, u, uLobe, hit.frontFace);
        }
#else
        BsdfSample smp = bsdf.sampleWithSide(V, N, T, B, u, uLobe, hit.frontFace);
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

        // Russian roulette after bounce 2 (unbiased: survivors are re-weighted)
        if (bounce >= 2u) {
            float survive = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.95);
            if (rng.nextFloat() > survive) {
                break;
            }
            throughput /= survive;
        }

        if (smp.isTransmission) {
            if (hit.frontFace) {
                inMedium = true;
                mediumSigmaA = computeBeerLambertSigmaA(mat);
            } else {
                inMedium = false;
                mediumSigmaA = float3(0.0);
            }
        }
        rayOrigin = offsetRayOrigin(P, hit.geomNormal, smp.wi);
        rayDir = smp.wi;
    }

#if defined(CYVEYL_PATH_HOOKS)
    pathHookEndPath(hctx, radiance, hookRecorded);
#endif

    // NaN/Inf guard only (no firefly clamp: this is the unbiased reference)
    if (any(isnan(radiance)) || any(isinf(radiance))) {
        radiance = float3(0.0);
    }
    radiance = max(radiance, float3(0.0));

    RWTexture2D<float4> accumTex =
        gStorageTextures[NonUniformResourceIndex(p.accumStorageIndex)];
    RWTexture2D<float4> outHdr =
        gStorageTextures[NonUniformResourceIndex(p.outHdrStorageIndex)];

    float3 accumulated = radiance;
    if (p.sampleIndex > 0u) {
        float3 prev = accumTex[tid.xy].rgb;
        float w = 1.0 / float(p.sampleIndex + 1u);
        accumulated = lerp(prev, radiance, w);
    }

    accumTex[tid.xy] = float4(accumulated, 1.0);
    outHdr[tid.xy] = float4(accumulated, 1.0);
}
