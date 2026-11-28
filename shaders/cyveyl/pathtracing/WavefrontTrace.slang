import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
import cyveyl.atmosphere.SkyAndMultiScale;
import cyveyl.pathtracing.RayQueryCommon;
import cyveyl.pathtracing.WavefrontCommon;

struct WavefrontTraceParams {
    GpuCameraData* camera;
    GpuRayQueueItem* sortedRayQueue;
    uint* queueCounter;
    GpuMaterial* materials;
    GpuRtLight* lights;
    GpuSkyParams* sky;
    GpuRtMeshData* rtMeshes;
    GpuRtInstanceData* rtInstances;
    GpuReservoirGi* outGiReservoirs;
    uint lightCount;
    uint tlasIndex;
    uint maxRays;
    uint maxBounces;
    uint flags; // bit0=multiScaleAtmosphere
    uint pad0;
    uint pad1;
    uint pad2;
};

struct WavefrontTracePush {
    WavefrontTraceParams* params;
};

[[vk::push_constant]]
ConstantBuffer<WavefrontTracePush> pc;

// Stage 2: Compacted & Material-Sorted Wavefront Bounce Tracer -> populates initial ReSTIR GI reservoirs
[shader("compute")]
[numthreads(64, 1, 1)]
void csWavefrontTrace(uint3 tid : SV_DispatchThreadID) {
    WavefrontTraceParams p = pc.params[0];
    uint rayCount = min(p.queueCounter[0], p.maxRays);
    if (tid.x >= rayCount) {
        return;
    }

    GpuRayQueueItem item = p.sortedRayQueue[tid.x];
    uint pixelIdx = asuint(item.dirAndPixel.w);
    GpuSkyParams sky = p.sky[0];
    RngState rng = RngState(asuint(item.metaAndRng.w));

    float3 rayOrigin = item.originAndTMin.xyz;
    float3 rayDir = item.dirAndPixel.xyz;
    float3 primaryWeight = item.throughputAndKey.rgb;

    // First bounce hit forms the ReSTIR GI sample point
    RtSurfaceHit firstHit = traceClosestHit(p.tlasIndex, rayOrigin, rayDir, 1e-3, 1e5, p.rtMeshes,
                                            p.rtInstances, p.materials);
    if (!firstHit.hit) {
        float3 skyRad = evaluatePhysicalSky(rayDir, sky, (p.flags & 1u) != 0u);
        GpuReservoirGi gi;
        gi.samplePosAndM = float4(rayOrigin + rayDir * 1000.0, 1.0);
        gi.sampleNormalAndW = float4(-rayDir, 1.0);
        gi.sampleRadianceAndSum = float4(min(skyRad * primaryWeight, float3(32.0)),
                                         luminanceRec709(skyRad * primaryWeight));
        p.outGiReservoirs[pixelIdx] = gi;
        return;
    }

    // Multi-bounce path continuation from the first secondary hit (using unified OpenPBR BSDF)
    float3 incomingAtFirstHit = float3(0.0);
    float3 subThroughput = float3(1.0);
    RtSurfaceHit hit = firstHit;
    float3 curDir = rayDir;
    uint bounces = max(1u, min(p.maxBounces, 5u));

    for (uint b = 0u; b < bounces; ++b) {
        ResolvedSurfaceMaterial rm = resolveMaterialTextures(
            p.materials[hit.materialIndex], hit.uv, hit.normal, hit.tangent, hit.bitangent, 1.0);
        GpuMaterial mat = rm.mat;
        OpenPbrSlab bsdf;
        bsdf.mat = mat;

        incomingAtFirstHit += subThroughput * bsdf.emission();

        float3 V = -curDir;
        float3 N = rm.normal;
        float3 T = rm.tangent;
        float3 B = rm.bitangent;
        float3 offsetOrigin = hit.posCamRel + hit.geomNormal * 3e-3;

        // NEE at bounce vertex
        if (p.lightCount > 0u) {
            uint li = min(uint(rng.nextFloat() * float(p.lightCount)), p.lightCount - 1u);
            float selectPdf = 1.0 / float(p.lightCount);
            GpuRtLight l = p.lights[li];
            uint lType = uint(l.posOrDirAndType.w + 0.5);
            float3 L;
            float maxDist = 1e5;
            float3 lRad = l.colorAndIntensity.rgb * l.colorAndIntensity.w;
            if (lType == 0u) {
                L = normalize(l.posOrDirAndType.xyz);
            } else {
                float3 toL = l.posOrDirAndType.xyz - offsetOrigin;
                float d2 = max(dot(toL, toL), 1e-4);
                float d = sqrt(d2);
                L = toL / d;
                maxDist = max(d - 3e-3, 1e-3);
                float rf = saturate(1.0 - pow(d / max(l.radiusAndRange.y, 0.1), 4.0));
                lRad *= (rf * rf) / (d2 + 0.01);
            }
            float NdotL = max(dot(N, L), 0.0);
            if (NdotL > 1e-4 &&
                !traceShadowRay(p.tlasIndex, offsetOrigin, L, 1e-3, maxDist, p.rtMeshes,
                                p.rtInstances, p.materials)) {
                BsdfEval e = bsdf.eval(V, L, N, T, B);
                incomingAtFirstHit += subThroughput * e.f * lRad * (NdotL / selectPdf);
            }
        }

        if (b + 1u >= bounces) {
            break;
        }

        BsdfSample smp = bsdf.sample(V, N, T, B, rng.nextFloat2(), rng.nextFloat());
        if (smp.pdf <= 1e-6 || all(smp.weight <= float3(1e-5))) {
            break;
        }
        subThroughput *= clamp(smp.weight, float3(0.0), float3(6.0));
        if (b >= 1u) {
            float survive = clamp(max(subThroughput.r, max(subThroughput.g, subThroughput.b)), 0.1, 0.9);
            if (rng.nextFloat() > survive) {
                break;
            }
            subThroughput /= survive;
        }

        curDir = smp.wi;
        hit = traceClosestHit(p.tlasIndex, offsetOrigin, curDir, 1e-3, 1e5, p.rtMeshes,
                              p.rtInstances, p.materials);
        if (!hit.hit) {
            float3 skyRad = evaluatePhysicalSky(curDir, sky, (p.flags & 1u) != 0u);
            incomingAtFirstHit += subThroughput * skyRad;
            break;
        }
    }

    float3 clampedBounceRad = min(max(incomingAtFirstHit, float3(0.0)), float3(32.0));
    float3 indirectContrib = clampedBounceRad * primaryWeight;

    GpuReservoirGi gi;
    gi.samplePosAndM = float4(firstHit.posCamRel, 1.0);
    gi.sampleNormalAndW = float4(firstHit.normal, 1.0);
    // Store outgoing radiance at first secondary hit (for ReSTIR GI reuse, BSDF is re-evaluated)
    // and weightSum initialized from luminance(indirectContrib).
    gi.sampleRadianceAndSum =
        float4(clampedBounceRad, max(luminanceRec709(indirectContrib), 1e-6));
    p.outGiReservoirs[pixelIdx] = gi;
}
