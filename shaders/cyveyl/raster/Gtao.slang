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

    // Estimate the normal from neighboring depth samples. On each axis the neighbour whose depth
    // is closest to the centre is used (forward or backward difference): a difference taken
    // across a silhouette gives a normal that belongs to no surface.
    int2 maxCoord = int2(int(pc.width) - 1, int(pc.height) - 1);
    int2 pix = int2(tid.xy);
    float dR = depthTex.Load(int3(min(pix + int2(1, 0), maxCoord), 0)).x;
    float dL = depthTex.Load(int3(max(pix - int2(1, 0), int2(0, 0)), 0)).x;
    float dU = depthTex.Load(int3(min(pix + int2(0, 1), maxCoord), 0)).x;
    float dD = depthTex.Load(int3(max(pix - int2(0, 1), int2(0, 0)), 0)).x;
    // At a screen border the clamped neighbour is the centre itself: keep the other side
    bool useR = pix.x < maxCoord.x &&
                (pix.x == 0 || abs(dR - centerDepth) <= abs(dL - centerDepth));
    bool useU = pix.y < maxCoord.y &&
                (pix.y == 0 || abs(dU - centerDepth) <= abs(dD - centerDepth));
    float2 uvX = uv + float2(useR ? invSize.x : -invSize.x, 0.0);
    float2 uvY = uv + float2(0.0, useU ? invSize.y : -invSize.y);
    float3 pX = reconstructCameraRelativePos(uvX, max(useR ? dR : dL, 1e-6), cam);
    float3 pY = reconstructCameraRelativePos(uvY, max(useU ? dU : dD, 1e-6), cam);
    // Oriented towards the camera just below, so the sign of each difference does not matter
    float3 nEst = normalize(cross(pX - centerPos, pY - centerPos));
    if (dot(nEst, -centerPos) < 0.0) {
        nEst = -nEst;
    }

    RngState rng = RngState(tid.xy, cam.frameIndex, 17u);
    float rotAngle = rng.nextFloat() * kTwoPi;

    float occlusion = 0.0;
    const uint kDirs = 4u;
    const uint kSteps = 3u;
    float linZ = linearizeReversedZ(centerDepth, cam.cameraDeltaAndNear.w);
    // World radius -> pixels: height / (2 tan(fovY / 2)) pixels per unit of tangent. The vertical
    // scale 1 / tan(fovY / 2) of the projection is its clip.y <- view.Z (up) term.
    float pixelsPerTan = 0.5 * float(pc.height) * abs(cam.proj.c2.y);
    float radiusPx =
        clamp((pc.radiusWorld / max(linZ, 0.25 * kUnitsPerMetre)) * pixelsPerTan, 2.0, 24.0);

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
