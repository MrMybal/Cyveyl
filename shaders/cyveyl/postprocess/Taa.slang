import cyveyl.common.Bindless;

struct TaaPushConstants {
    uint currentHdrSampledIndex;
    uint historyHdrSampledIndex;
    uint motionSampledIndex;
    uint samplerIndex;
    uint outHdrStorageIndex;
    uint width;
    uint height;
    uint historyValid;
};

[[vk::push_constant]]
ConstantBuffer<TaaPushConstants> pc;

float3 rgbToYCoCg(float3 c) {
    return float3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b,
                  -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

float3 yCoCgToRgb(float3 c) {
    float tmp = c.x - c.z;
    return max(float3(0.0), float3(tmp + c.y, c.x + c.z, tmp - c.y));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csTaa(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }

    Texture2D<float4> curTex = gSampledTextures[NonUniformResourceIndex(pc.currentHdrSampledIndex)];
    Texture2D<float4> histTex =
        gSampledTextures[NonUniformResourceIndex(pc.historyHdrSampledIndex)];
    Texture2D<float4> mvTex = gSampledTextures[NonUniformResourceIndex(pc.motionSampledIndex)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(pc.samplerIndex)];
    RWTexture2D<float4> outTex = gStorageTextures[NonUniformResourceIndex(pc.outHdrStorageIndex)];

    float3 cur = curTex.Load(int3(int(tid.x), int(tid.y), 0)).rgb;
    if (pc.historyValid == 0u) {
        outTex[tid.xy] = float4(cur, 1.0);
        return;
    }

    float2 invSize = float2(1.0 / float(pc.width), 1.0 / float(pc.height));
    float2 uv = (float2(tid.xy) + 0.5) * invSize;
    float2 mv = mvTex.Load(int3(int(tid.x), int(tid.y), 0)).xy;
    float2 prevUv = uv + mv;

    if (prevUv.x < 0.0 || prevUv.x > 1.0 || prevUv.y < 0.0 || prevUv.y > 1.0) {
        outTex[tid.xy] = float4(cur, 1.0);
        return;
    }

    // 3x3 YCoCg neighborhood variance clamp
    int2 maxCoord = int2(int(pc.width) - 1, int(pc.height) - 1);
    float3 m1 = float3(0.0);
    float3 m2 = float3(0.0);
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = clamp(int2(tid.xy) + int2(dx, dy), int2(0, 0), maxCoord);
            float3 yc = rgbToYCoCg(curTex.Load(int3(p, 0)).rgb);
            m1 += yc;
            m2 += yc * yc;
        }
    }
    float3 mean = m1 / 9.0;
    float3 sigma = sqrt(max(float3(0.0), m2 / 9.0 - mean * mean));
    float3 minC = mean - sigma * 1.25;
    float3 maxC = mean + sigma * 1.25;

    float3 hist = histTex.SampleLevel(samp, prevUv, 0.0).rgb;
    float3 histClamped = yCoCgToRgb(clamp(rgbToYCoCg(hist), minC, maxC));

    float3 resolved = lerp(histClamped, cur, 0.12);
    outTex[tid.xy] = float4(resolved, 1.0);
}
