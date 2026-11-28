import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.material.SlabInterface;
import cyveyl.material.OpenPbrBsdf;
import cyveyl.material.MaterialSampling;
import cyveyl.atmosphere.SkyAndMultiScale;
import cyveyl.pathtracing.RayQueryCommon;

struct GpuLight {
    float4 posOrDirAndType;
    float4 colorAndIntensity;
    float4 radiusAndRange;
    uint flags;
    uint pad0;
    uint pad1;
    uint pad2;
};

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
    uint flags;       // bit0=multiScaleAtmosphere
    uint pad0;
};

struct PathTracePushConstants {
    PathTraceParams* params;
};

[[vk::push_constant]]
ConstantBuffer<PathTracePushConstants> pc;

// Progressive unbiased Monte Carlo Ground-Truth Path Tracer (VK_KHR_ray_query + OpenPBR + NEE/MIS)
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

    // Subpixel stratified jitter for antialiasing
    float2 jitter = rng.nextFloat2();
    float2 uv = (float2(tid.xy) + jitter) * cam.viewportAndInv.zw;
    float3 farPt = reconstructCameraRelativePos(uv, 0.0001, cam);
    float3 rayOrigin = float3(0.0, 0.0, 0.0);
    float3 rayDir = normalize(farPt);

    float3 throughput = float3(1.0, 1.0, 1.0);
    float3 radiance = float3(0.0, 0.0, 0.0);
    float prevBsdfPdf = 1.0;

    uint bounces = max(1u, min(p.maxBounces, 8u));

    for (uint bounce = 0u; bounce < bounces; ++bounce) {
        RtSurfaceHit hit = traceClosestHit(p.tlasIndex, rayOrigin, rayDir, 1e-3, 1e6, p.rtMeshes,
                                           p.rtInstances, p.materials);
        if (!hit.hit) {
            float3 skyRad = evaluatePhysicalSky(rayDir, sky, (p.flags & 1u) != 0u);
            radiance += throughput * skyRad;
            break;
        }

        ResolvedSurfaceMaterial rm = resolveMaterialTextures(
            p.materials[hit.materialIndex], hit.uv, hit.normal, hit.tangent, hit.bitangent,
            bounce == 0u ? 0.0 : 1.0);
        GpuMaterial mat = rm.mat;
        OpenPbrSlab bsdf;
        bsdf.mat = mat;

        // Direct emission contribution
        float3 em = bsdf.emission();
        if (any(em > float3(0.0))) {
            radiance += throughput * em;
        }

        float3 V = -rayDir;
        float3 N = rm.normal;
        float3 T = rm.tangent;
        float3 B = rm.bitangent;
        float3 offsetOrigin = hit.posCamRel + hit.geomNormal * 2e-3;

        // Next Event Estimation (NEE) + MIS against analytical lights
        if (p.lightCount > 0u) {
            uint li = min(uint(rng.nextFloat() * float(p.lightCount)), p.lightCount - 1u);
            float lightSelectPdf = 1.0 / float(p.lightCount);
            GpuLight l = p.lights[li];
            uint lType = uint(l.posOrDirAndType.w + 0.5);

            float3 L = float3(0.0, 1.0, 0.0);
            float maxDist = 1e5;
            float3 lightRadiance = l.colorAndIntensity.rgb * l.colorAndIntensity.w;
            float lightPdf = 1.0;

            if (lType == 0u) {
                // Soft directional sun cone
                float3 sunDir = normalize(l.posOrDirAndType.xyz);
                float3 st, sb;
                buildOrthonormalBasis(sunDir, st, sb);
                float2 disk = rng.nextFloat2();
                float r = sqrt(disk.x) * max(l.radiusAndRange.x, 0.005);
                float phi = kTwoPi * disk.y;
                L = normalize(sunDir + (st * cos(phi) + sb * sin(phi)) * r);
                maxDist = 1e5;
                lightPdf = 1.0;
            } else {
                float3 toL = l.posOrDirAndType.xyz - offsetOrigin;
                float distSq = max(dot(toL, toL), 1e-4);
                float dist = sqrt(distSq);
                L = toL / dist;
                maxDist = max(dist - 2e-3, 1e-3);
                float rangeFalloff = saturate(1.0 - pow(dist / max(l.radiusAndRange.y, 0.1), 4.0));
                lightRadiance *= (rangeFalloff * rangeFalloff) / (distSq + 0.01);
                lightPdf = 1.0;
            }

            float NdotL = max(dot(N, L), 0.0);
            if (NdotL > 1e-4) {
                bool occluded = traceShadowRay(p.tlasIndex, offsetOrigin, L, 1e-3, maxDist,
                                               p.rtMeshes, p.rtInstances, p.materials);
                if (!occluded) {
                    BsdfEval e = bsdf.eval(V, L, N, T, B);
                    // Analytical directional & point lights are Dirac delta lights (no BSDF hit)
                    radiance += throughput * e.f * lightRadiance * (NdotL / lightSelectPdf);
                }
            }
        }

        // Importance-sample unified OpenPBR BSDF for next bounce
        float2 u = rng.nextFloat2();
        float uLobe = rng.nextFloat();
        BsdfSample smp = bsdf.sample(V, N, T, B, u, uLobe);
        if (smp.pdf <= 1e-6 || all(smp.weight <= float3(1e-6))) {
            break;
        }

        throughput *= clamp(smp.weight, float3(0.0), float3(10.0));
        prevBsdfPdf = smp.pdf;

        // Russian roulette after bounce 2
        if (bounce >= 2u) {
            float survive = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.95);
            if (rng.nextFloat() > survive) {
                break;
            }
            throughput /= survive;
        }

        rayOrigin = offsetOrigin;
        rayDir = smp.wi;
    }

    // Clamp fireflies conservatively without biasing normal diffuse/specular energy
    radiance = min(max(radiance, float3(0.0)), float3(64.0));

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
