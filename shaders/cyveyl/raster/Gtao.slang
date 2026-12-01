import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;

struct GtaoPushConstants {
    GpuCameraData* camera;
    uint depthSampledIndex;
    uint outAoStorageIndex;
    uint width;
    uint height;
    float radiusWorld; // cm
    float bias;        // unitless (sine of the horizon angle)
};

[[vk::push_constant]]
ConstantBuffer<GtaoPushConstants> pc;

// Screen-space Ground-Truth Ambient Occlusion (horizon-based over Reversed-Z depth)
[shader("compute")]
[numthreads(8, 8, 1)]
void csGtao(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }

    Texture2D<float4> depthTex = gSampledTextures[NonUniformResourceIndex(pc.depthSampledIndex)];
    RWTexture2D<float4> outAo = gStorageTextures[NonUniformResourceIndex(pc.outAoStorageIndex)];

    float centerDepth = depthTex.Load(int3(int(tid.x), int(tid.y), 0)).x;
    if (centerDepth <= 1e-6) {
        outAo[tid.xy] = float4(1.0, 1.0, 1.0, 1.0);
        return;
    }

    GpuCameraData cam = pc.camera[0];
    float2 invSize = cam.viewportAndInv.zw;
    float2 uv = (float2(tid.xy) + 0.5) * invSize;
    float3 centerPos = reconstructCameraRelativePos(uv, centerDepth, cam);

    // Estimate view-space normal from neighboring depth samples
    int2 maxCoord = int2(int(pc.width) - 1, int(pc.height) - 1);
    float dR = depthTex.Load(int3(min(int2(tid.xy) + int2(1, 0), maxCoord), 0)).x;
    float dU = depthTex.Load(int3(min(int2(tid.xy) + int2(0, 1), maxCoord), 0)).x;
    float3 pR = reconstructCameraRelativePos(uv + float2(invSize.x, 0.0), max(dR, 1e-6), cam);
    float3 pU = reconstructCameraRelativePos(uv + float2(0.0, invSize.y), max(dU, 1e-6), cam);
    float3 nEst = normalize(cross(pR - centerPos, pU - centerPos));
    if (dot(nEst, -centerPos) < 0.0) {
        nEst = -nEst;
    }

    RngState rng = RngState(tid.xy, cam.frameIndex, 17u);
    float rotAngle = rng.nextFloat() * kTwoPi;

    float occlusion = 0.0;
    const uint kDirs = 4u;
    const uint kSteps = 3u;
    float linZ = linearizeReversedZ(centerDepth, cam.cameraDeltaAndNear.w);
    float radiusPx =
        clamp((pc.radiusWorld / max(linZ, 0.25 * kUnitsPerMetre)) * float(pc.height) * 0.4, 2.0, 24.0);

    for (uint d = 0u; d < kDirs; ++d) {
        float ang = rotAngle + (float(d) / float(kDirs)) * kTwoPi;
        float2 dir2 = float2(cos(ang), sin(ang));
        float maxSinH = 0.0;
        for (uint s = 1u; s <= kSteps; ++s) {
            float frac = float(s) / float(kSteps);
            int2 sp = clamp(int2(round(float2(tid.xy) + dir2 * radiusPx * frac)), int2(0, 0),
                            maxCoord);
            float sd = depthTex.Load(int3(sp, 0)).x;
            if (sd <= 1e-6) {
                continue;
            }
            float3 sPos = reconstructCameraRelativePos((float2(sp) + 0.5) * invSize, sd, cam);
            float3 diff = sPos - centerPos;
            float dist = length(diff);
            if (dist > 1e-4 * kUnitsPerMetre && dist < pc.radiusWorld) {
                float sinH = dot(diff / dist, nEst) - pc.bias;
                float falloff = 1.0 - (dist / pc.radiusWorld);
                maxSinH = max(maxSinH, max(0.0, sinH) * falloff);
            }
        }
        occlusion += maxSinH;
    }

    float ao = clamp(1.0 - (occlusion / float(kDirs)) * 0.85, 0.15, 1.0);
    outAo[tid.xy] = float4(ao, ao, ao, 1.0);
}
