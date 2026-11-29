import cyveyl.common.Bindless;

struct MotionBlurPush {
    uint hdrInSampledIndex;
    uint motionSampledIndex;
    uint linearSamplerIndex;
    uint hdrOutStorageIndex;
    uint width;
    uint height;
    float strength;
    float maxVelocityPixels;
};

[[vk::push_constant]]
ConstantBuffer<MotionBlurPush> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csMotionBlur(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }

    Texture2D<float4> hdrTex = gSampledTextures[NonUniformResourceIndex(pc.hdrInSampledIndex)];
    Texture2D<float4> mvTex = gSampledTextures[NonUniformResourceIndex(pc.motionSampledIndex)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(pc.linearSamplerIndex)];
    RWTexture2D<float4> outTex = gStorageTextures[NonUniformResourceIndex(pc.hdrOutStorageIndex)];

    float2 invRes = 1.0 / float2(float(pc.width), float(pc.height));
    float2 uv = (float2(tid.xy) + 0.5) * invRes;
    float3 centerCol = hdrTex.Load(int3(int(tid.x), int(tid.y), 0)).rgb;
    float2 vel = mvTex.Load(int3(int(tid.x), int(tid.y), 0)).xy * pc.strength;

    float2 velPx = vel * float2(float(pc.width), float(pc.height));
    float speedPx = length(velPx);
    if (speedPx < 0.35 || pc.strength <= 1e-4) {
        outTex[tid.xy] = float4(centerCol, 1.0);
        return;
    }

    float clampedSpeed = min(speedPx, max(pc.maxVelocityPixels, 4.0));
    float2 clampedVel = vel * (clampedSpeed / max(speedPx, 1e-5));

    // 9-tap centered directional velocity gather
    const int kHalfTaps = 4;
    float3 accum = centerCol * 1.5;
    float weightSum = 1.5;
    for (int i = -kHalfTaps; i <= kHalfTaps; ++i) {
        if (i == 0) continue;
        float t = float(i) / float(kHalfTaps);
        float w = 1.0 - 0.35 * abs(t);
        float2 sampleUv = clamp(uv + clampedVel * (t * 0.5), float2(0.001), float2(0.999));
        accum += hdrTex.SampleLevel(samp, sampleUv, 0.0).rgb * w;
        weightSum += w;
    }

    outTex[tid.xy] = float4(max(float3(0.0), accum / weightSum), 1.0);
}
