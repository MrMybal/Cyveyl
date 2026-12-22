import cyveyl.common.Bindless;

struct AutoExposurePushConstants {
    float* exposureBuffer; // [0] = adapted exposure multiplier, [1] = avg luminance
    uint hdrSampledIndex;
    uint width;
    uint height;
    float adaptSpeed; // blend towards the target this frame: 1 - exp(-deltaTime * rate), in [0, 1]
    float exposureBias;
    float minExposure; // bounds of the exposure before the bias
    float maxExposure;
    float minLuminance; // what a darker pixel counts for
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<AutoExposurePushConstants> pc;

// Bit test: a NaN fails every ordered comparison, so `x <= eps` alone lets it through.
bool isFiniteFloat(float x) {
    return (asuint(x) & 0x7F800000u) != 0x7F800000u;
}

// Exposure adapted towards targetExp. `blend` is the frame's exponential blend factor (computed
// from the frame time by the renderer, so the adaptation speed does not depend on the frame
// rate). An unset or non-finite history restarts from the target; a non-finite target (NaN/Inf
// pixels in the frame) keeps the history instead of poisoning it for good.
float adaptExposure(float prevExp, float targetExp, float blend, float exposureBias) {
    bool prevValid = isFiniteFloat(prevExp) && prevExp > 0.0;
    if (!isFiniteFloat(targetExp)) {
        targetExp = prevValid ? prevExp : exp2(exposureBias);
    }
    if (!prevValid) {
        prevExp = targetExp;
    }
    return lerp(prevExp, targetExp, clamp(blend, 0.0, 1.0));
}

// Exposure that brings the mean luminance to a middle grey of 0.18
float meteredExposure(float avgLum, float minExposure, float maxExposure) {
    return clamp(0.18 / max(avgLum, 1e-12), minExposure, maxExposure);
}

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
    gsLogLum[gidx] = log2(clamp(lum, pc.minLuminance, 65504.0));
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
        float targetExp = meteredExposure(avgLum, pc.minExposure, pc.maxExposure) * exp2(pc.exposureBias);
        pc.exposureBuffer[0] =
            adaptExposure(pc.exposureBuffer[0], targetExp, pc.adaptSpeed, pc.exposureBias);
        pc.exposureBuffer[1] = avgLum;
    }
}

// ---------------------------------------------------------------------------
// 256-Bin Log-Luminance Histogram Auto-Exposure (Trimmed 5%-95% Robust Metering)
// ---------------------------------------------------------------------------
struct HistogramExposurePush {
    uint* histogramBuffer; // 256 u32 bins
    float* exposureBuffer; // [0] = adapted exposure multiplier, [1] = trimmed avg luminance
    uint hdrSampledIndex;
    uint width;
    uint height;
    float minLogLum;
    float invLogLumRange;
    float adaptSpeed; // blend towards the target this frame (see AutoExposurePushConstants)
    float exposureBias;
    float minExposure;
    float maxExposure;
    float minLuminance; // a darker pixel is black: not counted
};

[[vk::push_constant]]
ConstantBuffer<HistogramExposurePush> histPc;

groupshared uint gsLocalHist[256];

[shader("compute")]
[numthreads(16, 16, 1)]
void csAutoExposureHistogram(uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
    gsLocalHist[gidx] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (tid.x < histPc.width && tid.y < histPc.height) {
        Texture2D<float4> hdrTex = gSampledTextures[NonUniformResourceIndex(histPc.hdrSampledIndex)];
        float3 col = hdrTex.Load(int3(int(tid.x), int(tid.y), 0)).rgb;
        float lum = dot(col, float3(0.2126, 0.7152, 0.0722));
        uint bin = 0u;
        if (lum > histPc.minLuminance) {
            float norm = saturate((log2(lum) - histPc.minLogLum) * histPc.invLogLumRange);
            bin = clamp(uint(norm * 254.0 + 1.0), 1u, 255u);
        }
        InterlockedAdd(gsLocalHist[bin], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    uint localCount = gsLocalHist[gidx];
    if (localCount > 0u) {
        InterlockedAdd(histPc.histogramBuffer[gidx], localCount);
    }
}

groupshared uint gsCounts[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void csAutoExposureReduce(uint gidx : SV_GroupIndex) {
    gsCounts[gidx] = histPc.histogramBuffer[gidx];
    // Reset histogram bin for next frame
    histPc.histogramBuffer[gidx] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (gidx == 0u) {
        uint totalNonBlack = 0u;
        for (uint i = 1u; i < 256u; ++i) {
            totalNonBlack += gsCounts[i];
        }
        if (totalNonBlack == 0u) {
            float fallbackExp = exp2(histPc.exposureBias);
            histPc.exposureBuffer[0] = fallbackExp;
            histPc.exposureBuffer[1] = 0.18;
            return;
        }

        // Trim bottom 5% shadows and top 5% specular highlights for stable indoor/outdoor metering
        uint lowCut = uint(float(totalNonBlack) * 0.05);
        uint highCut = uint(float(totalNonBlack) * 0.95);
        uint accumCount = 0u;
        float weightedLogSum = 0.0;
        uint usedPixels = 0u;
        float logRange = 1.0 / max(histPc.invLogLumRange, 1e-5);

        for (uint i = 1u; i < 256u; ++i) {
            uint c = gsCounts[i];
            if (c == 0u) {
                continue;
            }
            uint startIdx = accumCount;
            uint endIdx = accumCount + c;
            accumCount = endIdx;

            uint lo = max(startIdx, lowCut);
            uint hi = min(endIdx, highCut);
            if (hi > lo) {
                uint take = hi - lo;
                float binLogLum = histPc.minLogLum + (float(i - 1u) / 254.0) * logRange;
                weightedLogSum += binLogLum * float(take);
                usedPixels += take;
            }
        }

        float avgLogLum = (usedPixels > 0u) ? (weightedLogSum / float(usedPixels)) : -2.5;
        float avgLum = exp2(avgLogLum);
        float targetExp = meteredExposure(avgLum, histPc.minExposure, histPc.maxExposure) *
                          exp2(histPc.exposureBias);
        histPc.exposureBuffer[0] = adaptExposure(histPc.exposureBuffer[0], targetExp,
                                                 histPc.adaptSpeed, histPc.exposureBias);
        histPc.exposureBuffer[1] = avgLum;
    }
}
