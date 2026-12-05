import cyveyl.common.Bindless;

// Production Spatial-Temporal Super-Resolution Upscaler (FSR 2/3-inspired Catmull-Rom TAAU + RCAS)
// Plugs cleanly into Cyveyl::renderer::UpscalerHook for sub-native renderScale (0.5x..1.0x).

struct TemporalUpscalePush {
    uint inputHdrSampledIndex;
    uint historyHdrSampledIndex;
    uint motionSampledIndex;
    uint depthSampledIndex;
    uint samplerIndex;
    uint outUpscaledStorageIndex;
    uint renderW;
    uint renderH;
    uint displayW;
    uint displayH;
    float jitterNdcX;
    float jitterNdcY;
    uint historyValid;
    float sharpness;
    uint depthIsLinear; // 0 = reversed-Z depth (larger = closer), 1 = linear distance (0 = sky)
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<TemporalUpscalePush> pc;

float3 rgbToYCoCg(float3 c) {
    float co = c.r - c.b;
    float t = c.b + co * 0.5;
    float cg = c.g - t;
    float y = t + cg * 0.5;
    return float3(y, co, cg);
}

float3 yCoCgToRgb(float3 ycc) {
    float t = ycc.x - ycc.z * 0.5;
    float g = ycc.z + t;
    float b = t - ycc.y * 0.5;
    float r = b + ycc.y;
    return max(float3(r, g, b), float3(0.0));
}

// 5-tap optimized Catmull-Rom bicubic history sampling (avoids bilinear temporal blur!)
float3 sampleCatmullRom(Texture2D<float4> tex, SamplerState samp, float2 uv, float2 texSize) {
    float2 samplePos = uv * texSize;
    float2 tc1 = floor(samplePos - 0.5) + 0.5;
    float2 f = samplePos - tc1;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5 * (f3 + f);
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w3 = 0.5 * (f3 - f2);
    float2 w2 = 1.0 - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 tc0 = (tc1 - 1.0) / texSize;
    float2 tc3 = (tc1 + 2.0) / texSize;
    float2 tc12 = (tc1 + w2 / max(w12, float2(1e-5))) / texSize;

    float3 result = float3(0.0);
    result += tex.SampleLevel(samp, float2(tc12.x, tc0.y), 0.0).rgb * (w12.x * w0.y);
    result += tex.SampleLevel(samp, float2(tc0.x, tc12.y), 0.0).rgb * (w0.x * w12.y);
    result += tex.SampleLevel(samp, float2(tc12.x, tc12.y), 0.0).rgb * (w12.x * w12.y);
    result += tex.SampleLevel(samp, float2(tc3.x, tc12.y), 0.0).rgb * (w3.x * w12.y);
    result += tex.SampleLevel(samp, float2(tc12.x, tc3.y), 0.0).rgb * (w12.x * w3.y);
    float normW = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) +
                  (w12.x * w3.y);
    return max(result / max(normW, 1e-4), float3(0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csTemporalSuperRes(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.displayW || tid.y >= pc.displayH) {
        return;
    }

    Texture2D<float4> curTex = gSampledTextures[NonUniformResourceIndex(pc.inputHdrSampledIndex)];
    Texture2D<float4> histTex =
        gSampledTextures[NonUniformResourceIndex(pc.historyHdrSampledIndex)];
    Texture2D<float4> mvTex = gSampledTextures[NonUniformResourceIndex(pc.motionSampledIndex)];
    Texture2D<float4> depthTex = gSampledTextures[NonUniformResourceIndex(pc.depthSampledIndex)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(pc.samplerIndex)];
    RWTexture2D<float4> outTex =
        gStorageTextures[NonUniformResourceIndex(pc.outUpscaledStorageIndex)];

    float2 dispUv = (float2(tid.xy) + 0.5) / float2(float(pc.displayW), float(pc.displayH));
    float2 renderSize = float2(float(pc.renderW), float(pc.renderH));
    float2 displaySize = float2(float(pc.displayW), float(pc.displayH));

    // Unjittered render-resolution sample via Catmull-Rom reconstruction
    float2 unjitteredUv = clamp(dispUv - float2(pc.jitterNdcX, pc.jitterNdcY) * 0.5, float2(0.0),
                                float2(1.0));
    float3 curRgb = sampleCatmullRom(curTex, samp, unjitteredUv, renderSize);

    // 3x3 render-space neighborhood stats (YCoCg variance clipping + closest-depth MV dilation)
    int2 rCenter = clamp(int2(dispUv * renderSize), int2(0), int2(int(pc.renderW) - 1, int(pc.renderH) - 1));
    float3 m1 = float3(0.0);
    float3 m2 = float3(0.0);
    bool linearDepth = pc.depthIsLinear != 0u;
    float bestDepth = linearDepth ? 3.0e38 : -1.0;
    int2 bestOffset = int2(0, 0);

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 rc = clamp(rCenter + int2(dx, dy), int2(0),
                            int2(int(pc.renderW) - 1, int(pc.renderH) - 1));
            float3 ycc = rgbToYCoCg(curTex.Load(int3(rc, 0)).rgb);
            m1 += ycc;
            m2 += ycc * ycc;
            float d = depthTex.Load(int3(rc, 0)).x;
            // Closest foreground edge. Reversed-Z: larger = closer (sky = 0 never wins).
            // Linear distance: smaller = closer, and 0 marks the sky (ignored).
            bool closer = linearDepth ? (d > 0.0 && d < bestDepth) : (d > bestDepth);
            if (closer) {
                bestDepth = d;
                bestOffset = int2(dx, dy);
            }
        }
    }

    float3 mean = m1 / 9.0;
    float3 sigma = sqrt(max(m2 / 9.0 - mean * mean, float3(0.0)));
    float3 boxMin = mean - 1.25 * sigma;
    float3 boxMax = mean + 1.25 * sigma;

    int2 mvCoord = clamp(rCenter + bestOffset, int2(0),
                         int2(int(pc.renderW) - 1, int(pc.renderH) - 1));
    float2 mv = mvTex.Load(int3(mvCoord, 0)).xy;
    // Camera.slang convention: mv = prevUv - curUv  ->  history lives at uv + mv (same as TAA).
    float2 prevUv = dispUv + mv;

    float3 finalRgb = curRgb;
    if (pc.historyValid != 0u && all(prevUv >= float2(0.0)) && all(prevUv <= float2(1.0))) {
        float3 histRgb = sampleCatmullRom(histTex, samp, prevUv, displaySize);
        float3 histYcc = clamp(rgbToYCoCg(histRgb), boxMin, boxMax);
        float3 clampedHist = yCoCgToRgb(histYcc);
        float motionMag = length(mv * displaySize);
        float blend = lerp(0.10, 0.25, saturate(motionMag / 8.0));
        finalRgb = lerp(clampedHist, curRgb, blend);
    }

    outTex[tid.xy] = float4(max(finalRgb, float3(0.0)), 1.0);
}

// Pass 2: Robust Contrast-Adaptive Sharpening (RCAS)
[shader("compute")]
[numthreads(8, 8, 1)]
void csRcasSharpen(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.displayW || tid.y >= pc.displayH) {
        return;
    }

    Texture2D<float4> srcTex = gSampledTextures[NonUniformResourceIndex(pc.inputHdrSampledIndex)];
    RWTexture2D<float4> dstTex =
        gStorageTextures[NonUniformResourceIndex(pc.outUpscaledStorageIndex)];

    int2 maxC = int2(int(pc.displayW) - 1, int(pc.displayH) - 1);
    int2 p = int2(tid.xy);
    float3 e = srcTex.Load(int3(p, 0)).rgb;
    float3 b = srcTex.Load(int3(clamp(p + int2(0, -1), int2(0), maxC), 0)).rgb;
    float3 d = srcTex.Load(int3(clamp(p + int2(-1, 0), int2(0), maxC), 0)).rgb;
    float3 f = srcTex.Load(int3(clamp(p + int2(1, 0), int2(0), maxC), 0)).rgb;
    float3 h = srcTex.Load(int3(clamp(p + int2(0, 1), int2(0), maxC), 0)).rgb;

    float3 minRgb = min(e, min(min(b, d), min(f, h)));
    float3 maxRgb = max(e, max(max(b, d), max(f, h)));

    float sharp = clamp(pc.sharpness, 0.0, 1.0) * 0.22;
    float3 lap = (b + d + f + h) * 0.25 - e;
    float3 sharpened = clamp(e - lap * sharp * 4.0, minRgb * 0.85, maxRgb * 1.15);
    dstTex[tid.xy] = float4(max(sharpened, float3(0.0)), 1.0);
}
