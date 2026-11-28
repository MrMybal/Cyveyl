import cyveyl.common.Bindless;

struct AutoExposurePushConstants {
    float* exposureBuffer; // [0] = adapted exposure multiplier, [1] = avg luminance
    uint hdrSampledIndex;
    uint width;
    uint height;
    float adaptSpeed;
    float exposureBias;
};

[[vk::push_constant]]
ConstantBuffer<AutoExposurePushConstants> pc;

groupshared float gsLogLum[64];

[shader("compute")]
[numthreads(8, 8, 1)]
void csAutoExposure(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {
    Texture2D<float4> hdrTex = gSampledTextures[NonUniformResourceIndex(pc.hdrSampledIndex)];

    // Stratified 8x8 grid sample across full frame for single-workgroup log-luminance reduction
    uint sx = min(pc.width - 1u, (gtid.x * pc.width) / 8u + pc.width / 16u);
    uint sy = min(pc.height - 1u, (gtid.y * pc.height) / 8u + pc.height / 16u);
    float3 col = hdrTex.Load(int3(int(sx), int(sy), 0)).rgb;
    float lum = dot(col, float3(0.2126, 0.7152, 0.0722));
    gsLogLum[gidx] = log2(clamp(lum, 1e-4, 65504.0));
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (gidx < stride) {
            gsLogLum[gidx] += gsLogLum[gidx + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gidx == 0u) {
        float avgLogLum = gsLogLum[0] / 64.0;
        float avgLum = exp2(avgLogLum);
        // Key value 0.18 middle gray
        float targetExp = clamp(0.18 / max(avgLum, 0.01), 0.1, 16.0) * exp2(pc.exposureBias);
        float prevExp = pc.exposureBuffer[0];
        if (prevExp <= 1e-4) {
            prevExp = targetExp;
        }
        pc.exposureBuffer[0] = lerp(prevExp, targetExp, clamp(pc.adaptSpeed, 0.05, 1.0));
        pc.exposureBuffer[1] = avgLum;
    }
}
