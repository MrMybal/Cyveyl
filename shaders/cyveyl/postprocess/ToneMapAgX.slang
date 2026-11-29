import cyveyl.common.Bindless;
import cyveyl.common.ToneMapping;

struct ToneMapPushConstants {
    float* exposureBuffer;
    uint hdrSampledIndex;
    uint outLdrStorageIndex;
    uint width;
    uint height;
    uint toneMapOp; // 0 = AgX, 1 = ACES, 2 = None (linear clamp)
    float manualExposure;
    uint useAutoExposure;
    uint lutSampledIndex; // 0xFFFFFFFF = disabled; 2D strip (N*N x N) representing N^3 3D LUT
    uint lutSamplerIndex;
    uint lutSize;
    float lutStrength;
};

[[vk::push_constant]]
ConstantBuffer<ToneMapPushConstants> pc;

float3 apply3dColorGradingLut(float3 srgb, uint lutIdx, uint sampIdx, uint lutSize,
                              float strength) {
    if (lutIdx == 0xFFFFFFFFu || sampIdx == 0xFFFFFFFFu || lutSize < 2u || strength <= 1e-4) {
        return srgb;
    }
    Texture2D<float4> lutTex = gSampledTextures[NonUniformResourceIndex(lutIdx)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(sampIdx)];
    float N = float(lutSize);
    float3 c = clamp(srgb, float3(0.0), float3(1.0)) * (N - 1.0);
    float b0 = floor(c.b);
    float b1 = min(b0 + 1.0, N - 1.0);
    float bf = c.b - b0;

    float invW = 1.0 / (N * N);
    float invH = 1.0 / N;
    float u0 = (b0 * N + c.r + 0.5) * invW;
    float u1 = (b1 * N + c.r + 0.5) * invW;
    float v = (c.g + 0.5) * invH;

    float3 col0 = lutTex.SampleLevel(samp, float2(u0, v), 0.0).rgb;
    float3 col1 = lutTex.SampleLevel(samp, float2(u1, v), 0.0).rgb;
    float3 graded = lerp(col0, col1, bf);
    return lerp(srgb, graded, clamp(strength, 0.0, 1.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csToneMapAgX(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }

    float3 hdr = gSampledTextures[NonUniformResourceIndex(pc.hdrSampledIndex)]
                     .Load(int3(int(tid.x), int(tid.y), 0))
                     .rgb;
    float exposure = (pc.useAutoExposure != 0u && pc.exposureBuffer != nullptr)
                         ? pc.exposureBuffer[0]
                         : pc.manualExposure;
    float3 exposed = max(float3(0.0), hdr * max(exposure, 1e-4));

    float3 mapped = applyToneMapOperator(exposed, pc.toneMapOp);

    float3 srgb = linearToSrgb(mapped);
    srgb = apply3dColorGradingLut(srgb, pc.lutSampledIndex, pc.lutSamplerIndex, pc.lutSize,
                                  pc.lutStrength);
    gStorageTextures[NonUniformResourceIndex(pc.outLdrStorageIndex)][tid.xy] = float4(srgb, 1.0);
}
