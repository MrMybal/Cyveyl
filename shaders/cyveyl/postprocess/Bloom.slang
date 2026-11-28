import cyveyl.common.Bindless;

struct BloomPushConstants {
    uint srcSampledIndex;
    uint dstStorageIndex;
    uint width;
    uint height;
    float threshold;
    float intensity;
    uint passMode; // 0 = bright extract + 5x5 blur, 1 = additive blend onto HDR
    uint bloomSampledIndex;
};

[[vk::push_constant]]
ConstantBuffer<BloomPushConstants> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csBloom(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }

    Texture2D<float4> srcTex = gSampledTextures[NonUniformResourceIndex(pc.srcSampledIndex)];
    RWTexture2D<float4> dstTex = gStorageTextures[NonUniformResourceIndex(pc.dstStorageIndex)];
    int2 maxCoord = int2(int(pc.width) - 1, int(pc.height) - 1);

    if (pc.passMode == 0u) {
        // Soft-knee bright extract + 5x5 Gaussian kernel
        static const float kW[5] = {0.06136, 0.24477, 0.38774, 0.24477, 0.06136};
        float3 sum = float3(0.0);
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                int2 p = clamp(int2(tid.xy) + int2(dx, dy) * 2, int2(0, 0), maxCoord);
                float3 c = srcTex.Load(int3(p, 0)).rgb;
                float lum = dot(c, float3(0.2126, 0.7152, 0.0722));
                float contrib = max(0.0, lum - pc.threshold) / max(lum, 1e-4);
                sum += c * contrib * (kW[dx + 2] * kW[dy + 2]);
            }
        }
        dstTex[tid.xy] = float4(sum, 1.0);
    } else {
        float3 baseCol = srcTex.Load(int3(int(tid.x), int(tid.y), 0)).rgb;
        float3 bloomCol = gSampledTextures[NonUniformResourceIndex(pc.bloomSampledIndex)]
                              .Load(int3(int(tid.x), int(tid.y), 0))
                              .rgb;
        dstTex[tid.xy] = float4(baseCol + bloomCol * pc.intensity, 1.0);
    }
}
