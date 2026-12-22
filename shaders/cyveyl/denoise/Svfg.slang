import cyveyl.common.Bindless;
import cyveyl.common.Units;

struct SvgfTemporalPush {
    uint noisyHdrSampledIndex;
    uint albedoSampledIndex;
    uint normalRoughSampledIndex;
    uint depthSampledIndex;
    uint motionSampledIndex;
    uint emissionSampledIndex;
    uint prevColorSampledIndex;
    uint prevMomentsSampledIndex;
    uint prevNormalDepthSampledIndex;
    uint samplerIndex;
    uint outColorStorageIndex;
    uint outMomentsStorageIndex;
    uint outNormalDepthStorageIndex;
    uint width;
    uint height;
    uint historyValid;
};

[[vk::push_constant]]
ConstantBuffer<SvgfTemporalPush> tpc;

float luma709(float3 c) {
    return max(0.0, dot(c, float3(0.2126, 0.7152, 0.0722)));
}

// SVGF Pass 1: Albedo Demodulation + Temporal Reprojection + Moments/Variance Estimation
[shader("compute")]
[numthreads(8, 8, 1)]
void csSvgfTemporal(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= tpc.width || tid.y >= tpc.height) {
        return;
    }

    int3 p3 = int3(int(tid.x), int(tid.y), 0);
    float3 rawHdr = gSampledTextures[NonUniformResourceIndex(tpc.noisyHdrSampledIndex)].Load(p3).rgb;
    float3 albedo =
        max(gSampledTextures[NonUniformResourceIndex(tpc.albedoSampledIndex)].Load(p3).rgb,
            float3(0.04));
    float4 normRough =
        gSampledTextures[NonUniformResourceIndex(tpc.normalRoughSampledIndex)].Load(p3);
    float depth = gSampledTextures[NonUniformResourceIndex(tpc.depthSampledIndex)].Load(p3).x;
    float2 mv = gSampledTextures[NonUniformResourceIndex(tpc.motionSampledIndex)].Load(p3).xy;
    float3 emission =
        gSampledTextures[NonUniformResourceIndex(tpc.emissionSampledIndex)].Load(p3).rgb;

    RWTexture2D<float4> outColor =
        gStorageTextures[NonUniformResourceIndex(tpc.outColorStorageIndex)];
    RWTexture2D<float4> outMoments =
        gStorageTextures[NonUniformResourceIndex(tpc.outMomentsStorageIndex)];
    RWTexture2D<float4> outND =
        gStorageTextures[NonUniformResourceIndex(tpc.outNormalDepthStorageIndex)];

    outND[tid.xy] = float4(normRough.xyz, depth);

    // Sky / background pixel passes through untouched with zero variance
    if (depth <= 0.0) {
        outColor[tid.xy] = float4(rawHdr, 0.0);
        outMoments[tid.xy] = float4(luma709(rawHdr), luma709(rawHdr) * luma709(rawHdr), 1.0, 0.0);
        return;
    }

    // Demodulate surface albedo (subtract direct emission first so emissive lights don't blow up)
    float3 demod = max(rawHdr - emission, float3(0.0)) / albedo;
    float lum = luma709(demod);
    float2 curMoments = float2(lum, lum * lum);

    float3 blendedColor = demod;
    float2 blendedMoments = curMoments;
    float historyLen = 1.0;

    if (tpc.historyValid != 0u) {
        float2 invDim = float2(1.0 / float(tpc.width), 1.0 / float(tpc.height));
        float2 prevUv = (float2(tid.xy) + 0.5) * invDim + mv;
        // floor, not a truncation toward zero: a position up to one pixel left of / above the
        // image must not land on column / row 0
        int2 prevPx = int2(floor(prevUv * float2(tpc.width, tpc.height)));
        if (prevPx.x >= 0 && prevPx.x < int(tpc.width) && prevPx.y >= 0 &&
            prevPx.y < int(tpc.height)) {
            float4 prevND = gSampledTextures[NonUniformResourceIndex(tpc.prevNormalDepthSampledIndex)]
                                .Load(int3(prevPx, 0));
            float depthErr = abs(prevND.w - depth) / max(depth, 0.1 * kUnitsPerMetre);
            float normDot = dot(prevND.xyz, normRough.xyz);
            if (prevND.w > 0.0 && depthErr < 0.08 && normDot > 0.90) {
                float3 prevCol =
                    gSampledTextures[NonUniformResourceIndex(tpc.prevColorSampledIndex)]
                        .Load(int3(prevPx, 0))
                        .rgb;
                float4 prevMom =
                    gSampledTextures[NonUniformResourceIndex(tpc.prevMomentsSampledIndex)]
                        .Load(int3(prevPx, 0));
                historyLen = min(prevMom.z + 1.0, 32.0);
                float alpha = max(1.0 / historyLen, 0.08);
                float alphaMom = max(1.0 / historyLen, 0.15);
                blendedColor = lerp(prevCol, demod, alpha);
                blendedMoments = lerp(prevMom.xy, curMoments, alphaMom);
            }
        }
    }

    float variance = max(0.0, blendedMoments.y - blendedMoments.x * blendedMoments.x);
    // Boost variance estimate on freshly disoccluded pixels so À-Trous filters them cleanly
    if (historyLen < 4.0) {
        variance = max(variance, 0.25 * (4.0 - historyLen));
    }

    outColor[tid.xy] = float4(blendedColor, variance);
    outMoments[tid.xy] = float4(blendedMoments, historyLen, variance);
}

// SVGF Pass 2: Edge-Stopping À-Trous Wavelet Filter (3 iterations: step = 1, 2, 4)
struct SvgfAtrousPush {
    uint srcColorVarSampledIndex;
    uint albedoSampledIndex;
    uint normalRoughSampledIndex;
    uint depthSampledIndex;
    uint emissionSampledIndex;
    uint outColorVarStorageIndex;
    uint width;
    uint height;
    uint stepSize;
    uint isFinalPass; // 1 = remodulate albedo + add emission (or output variance heatmap if debugVariance=1)
    uint debugVariance;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<SvgfAtrousPush> apc;

// Groupshared tile for the 5x5 a-trous taps (radius 2*step) + 3x3 variance prefilter.
// Steps 1, 2, 4 (the SVGF schedule) are tiled; larger steps fall back to direct loads.
static const int kSvgfGroup = 8;
static const int kSvgfMaxTiledStep = 4;
static const int kSvgfTileMax = 24; // kSvgfGroup + 4 * kSvgfMaxTiledStep
groupshared float4 gsSvgfColVar[kSvgfTileMax * kSvgfTileMax];   // rgb = color, a = variance
groupshared float4 gsSvgfNrmDepth[kSvgfTileMax * kSvgfTileMax]; // xyz = normal, w = depth (<0 = outside)

[shader("compute")]
[numthreads(8, 8, 1)]
void csSvgfAtrous(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID,
                  uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    int3 p3 = int3(int(tid.x), int(tid.y), 0);
    Texture2D<float4> srcTex = gSampledTextures[NonUniformResourceIndex(apc.srcColorVarSampledIndex)];
    Texture2D<float4> nrTex = gSampledTextures[NonUniformResourceIndex(apc.normalRoughSampledIndex)];
    Texture2D<float4> depthTex = gSampledTextures[NonUniformResourceIndex(apc.depthSampledIndex)];
    RWTexture2D<float4> dstTex =
        gStorageTextures[NonUniformResourceIndex(apc.outColorVarStorageIndex)];

    int2 maxC = int2(int(apc.width) - 1, int(apc.height) - 1);
    int step = int(max(apc.stepSize, 1u));
    bool tiled = (step <= kSvgfMaxTiledStep); // uniform (push constant)
    int tileDim = kSvgfGroup + 4 * step;
    int2 tileOrigin = int2(gid.xy) * kSvgfGroup - int2(2 * step, 2 * step);
    if (tiled) {
        for (int i = int(gi); i < tileDim * tileDim; i += kSvgfGroup * kSvgfGroup) {
            int2 q = tileOrigin + int2(i % tileDim, i / tileDim);
            bool inside = all(q >= int2(0)) && all(q <= maxC);
            int2 qc = clamp(q, int2(0), maxC);
            // Colour/variance are stored clamped (the variance prefilter clamps to the border),
            // depth is flagged negative outside the image so the a-trous taps skip it.
            gsSvgfColVar[i] = srcTex.Load(int3(qc, 0));
            gsSvgfNrmDepth[i] = float4(nrTex.Load(int3(qc, 0)).xyz,
                                       inside ? depthTex.Load(int3(qc, 0)).x : -1.0);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= apc.width || tid.y >= apc.height) {
        return;
    }

    int2 cLocal = int2(gtid.xy) + int2(2 * step, 2 * step);
    float4 center;
    float centerDepth;
    float3 centerN;
    if (tiled) {
        int ci = cLocal.y * tileDim + cLocal.x;
        center = gsSvgfColVar[ci];
        centerDepth = gsSvgfNrmDepth[ci].w;
        centerN = gsSvgfNrmDepth[ci].xyz;
    } else {
        center = srcTex.Load(p3);
        centerDepth = depthTex.Load(p3).x;
        centerN = nrTex.Load(p3).xyz;
    }
    if (centerDepth <= 0.0) {
        dstTex[tid.xy] = float4(center.rgb, 0.0);
        return;
    }

    float centerLum = luma709(center.rgb);
    float centerVar = max(center.a, 1e-4);

    // 3x3 smoothed variance guidance (standard SVGF variance pre-filter)
    float varSum = centerVar * 4.0;
    float varW = 4.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float k = (dx == 0 || dy == 0) ? 2.0 : 1.0;
            float v;
            if (tiled) {
                // radius 1 <= 2*step: always inside the tile; border texels were stored clamped
                int2 l = cLocal + int2(dx, dy);
                v = gsSvgfColVar[l.y * tileDim + l.x].a;
            } else {
                int2 q = clamp(int2(tid.xy) + int2(dx, dy), int2(0, 0), maxC);
                v = srcTex.Load(int3(q, 0)).a;
            }
            varSum += max(v, 0.0) * k;
            varW += k;
        }
    }
    float sigmaL = 4.0 * sqrt(max(varSum / varW, 1e-4)) + 1e-3;

    static const float kKernel[3] = {1.0, 2.0 / 3.0, 1.0 / 6.0};

    float3 colorAccum = center.rgb;
    float varAccum = centerVar;
    float weightSum = 1.0;

    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float qDepth;
            float3 qN;
            float4 qColVar;
            if (tiled) {
                int2 l = cLocal + int2(dx, dy) * step;
                int li = l.y * tileDim + l.x;
                qDepth = gsSvgfNrmDepth[li].w;
                qN = gsSvgfNrmDepth[li].xyz;
                qColVar = gsSvgfColVar[li];
            } else {
                int2 q = int2(tid.xy) + int2(dx, dy) * step;
                if (q.x < 0 || q.x >= int(apc.width) || q.y < 0 || q.y >= int(apc.height)) {
                    continue;
                }
                qDepth = depthTex.Load(int3(q, 0)).x;
                qN = nrTex.Load(int3(q, 0)).xyz;
                qColVar = srcTex.Load(int3(q, 0));
            }
            if (qDepth <= 0.0) {
                continue; // sky or outside the image
            }

            float wZ = exp(-abs(centerDepth - qDepth) /
                           max(centerDepth * 0.08 * float(step), 0.02 * kUnitsPerMetre));
            float wN = pow(max(0.0, dot(centerN, qN)), 32.0);
            float wL = exp(-abs(centerLum - luma709(qColVar.rgb)) / sigmaL);
            float k = kKernel[abs(dx)] * kKernel[abs(dy)];
            float w = k * wZ * wN * wL;

            colorAccum += qColVar.rgb * w;
            varAccum += qColVar.a * (w * w);
            weightSum += w;
        }
    }

    float3 filteredColor = colorAccum / max(weightSum, 1e-5);
    float filteredVar = varAccum / max(weightSum * weightSum, 1e-5);

    if (apc.isFinalPass != 0u) {
        if (apc.debugVariance != 0u) {
            float v = saturate(sqrt(filteredVar) * 2.0);
            dstTex[tid.xy] = float4(v, v * (1.0 - v) * 2.0, 1.0 - v, 1.0);
        } else {
            float3 albedo =
                max(gSampledTextures[NonUniformResourceIndex(apc.albedoSampledIndex)].Load(p3).rgb,
                    float3(0.04));
            float3 emission =
                gSampledTextures[NonUniformResourceIndex(apc.emissionSampledIndex)].Load(p3).rgb;
            // The cap bounds the filtered (noisy) lighting only: the emission guide is exact and
            // was clipped with it (an emitter brighter than 64 came out darker than undenoised)
            float3 lit = min(max(filteredColor * albedo, float3(0.0)), float3(kFireflyGuard));
            dstTex[tid.xy] = float4(toImageRadiance(lit + max(emission, float3(0.0))), 1.0);
        }
    } else {
        dstTex[tid.xy] = float4(filteredColor, filteredVar);
    }
}
