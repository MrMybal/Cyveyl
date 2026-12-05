import cyveyl.common.Bindless;
import cyveyl.common.Units;

// Production Albedo-Demodulated Spatio-Temporal Joint Bilateral Denoiser (OIDN/NRD-style)
// Plugs cleanly into Cyveyl::renderer::DenoiserHook.

struct JointBilateralPush {
    uint noisyHdrSampledIndex;
    uint albedoSampledIndex;
    uint normalRoughSampledIndex;
    uint depthSampledIndex;
    uint motionSampledIndex;
    uint emissionSampledIndex;
    uint prevDemodSampledIndex;
    uint samplerIndex;
    uint outStorageIndex;
    uint width;
    uint height;
    uint historyValid;
    uint stepSize;
    uint isFinalPass;
    float temporalAlpha;
    float pad0; // temporal pass: >= 0.5 when depthSampledIndex/normalRoughSampledIndex are bound
};

[[vk::push_constant]]
ConstantBuffer<JointBilateralPush> pc;

// Firefly cap, as a luminance of the non-emissive radiance (what the final pass gives back once
// remodulated by the albedo). The former per-channel min(direct / albedo, 16) capped the
// DEMODULATED value: a dark surface (albedo 0.03) was limited to a radiance of 0.48, 33 times
// lower than a white one, and a saturated albedo had its channels clipped separately (hue shift).
static const float kJbMaxLuminance = 16.0;

float3 safeDemodulate(float3 rad, float3 albedo, float3 emission) {
    float3 direct = max(rad - emission, float3(0.0));
    float lum = dot(direct, float3(0.2126, 0.7152, 0.0722));
    if (lum > kJbMaxLuminance) {
        direct *= kJbMaxLuminance / lum;
    }
    float3 safeAlb = max(albedo, float3(0.03));
    return direct / safeAlb;
}

// Pass 1: Albedo-demodulated temporal accumulation with motion/depth-aware history rejection.
// Motion vector convention (Camera.slang): mv = prevUv - curUv  ->  prevUv = uv + mv.
// Disocclusion test: when the guides are bound, the temporal output stores the current linear
// depth in .w, so the next frame compares the reprojected (nearest) history depth with its own
// depth (10 % relative tolerance) and drops history on pixels without a valid normal guide.
// Guides are only read when the hook binds them (pc.pad0 >= 0.5, see BuiltInHooks.cpp);
// otherwise only the off-screen and firefly clamps apply.
[shader("compute")]
[numthreads(8, 8, 1)]
void csJointBilateralTemporal(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }

    Texture2D<float4> noisyTex = gSampledTextures[NonUniformResourceIndex(pc.noisyHdrSampledIndex)];
    Texture2D<float4> albedoTex = gSampledTextures[NonUniformResourceIndex(pc.albedoSampledIndex)];
    Texture2D<float4> mvTex = gSampledTextures[NonUniformResourceIndex(pc.motionSampledIndex)];
    Texture2D<float4> emTex = gSampledTextures[NonUniformResourceIndex(pc.emissionSampledIndex)];
    Texture2D<float4> prevTex = gSampledTextures[NonUniformResourceIndex(pc.prevDemodSampledIndex)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(pc.samplerIndex)];
    RWTexture2D<float4> outTex = gStorageTextures[NonUniformResourceIndex(pc.outStorageIndex)];

    int2 p = int2(tid.xy);
    float3 noisy = noisyTex.Load(int3(p, 0)).rgb;
    float3 albedo = albedoTex.Load(int3(p, 0)).rgb;
    float3 emission = emTex.Load(int3(p, 0)).rgb;
    float3 demod = safeDemodulate(noisy, albedo, emission);

    bool hasGuides = (pc.pad0 >= 0.5);
    float curDepth = 0.0;
    if (hasGuides) {
        curDepth = gSampledTextures[NonUniformResourceIndex(pc.depthSampledIndex)].Load(int3(p, 0)).x;
    }

    float2 uv = (float2(tid.xy) + 0.5) / float2(float(pc.width), float(pc.height));
    float2 mv = mvTex.Load(int3(p, 0)).xy;
    float2 prevUv = uv + mv;

    float3 accum = demod;
    if (pc.historyValid != 0u && all(prevUv >= float2(0.0)) && all(prevUv <= float2(1.0))) {
        bool historyOk = true;
        if (hasGuides) {
            // Nearest history depth: bilinear depth across a silhouette is meaningless.
            int2 prevPx = clamp(int2(prevUv * float2(float(pc.width), float(pc.height))), int2(0),
                                int2(int(pc.width) - 1, int(pc.height) - 1));
            float prevDepth = prevTex.Load(int3(prevPx, 0)).w;
            if (curDepth <= 1e-4) {
                historyOk = false; // sky / background: nothing to accumulate
            } else {
                float relErr = abs(prevDepth - curDepth) / max(curDepth, 1e-3);
                historyOk = (prevDepth > 1e-4) && (relErr < 0.10);
            }
            // Reject history on surfaces seen edge-on (normal guide vs view): reprojection there
            // is unreliable and is the classic source of smearing.
            float3 n = gSampledTextures[NonUniformResourceIndex(pc.normalRoughSampledIndex)]
                           .Load(int3(p, 0)).xyz;
            if (dot(n, n) < 1e-6) {
                historyOk = false;
            }
        }
        if (historyOk) {
            float3 prev = prevTex.SampleLevel(samp, prevUv, 0.0).rgb;
            // Firefly-resistant neighborhood clamp
            float3 clamped = clamp(demod, prev * 0.25 - float3(0.05), prev * 4.0 + float3(0.25));
            accum = lerp(prev, clamped, clamp(pc.temporalAlpha, 0.05, 1.0));
        }
    }

    outTex[tid.xy] = float4(max(accum, float3(0.0)), hasGuides ? curDepth : 1.0);
}

// Pass 2/3: Edge-stopping 5x5 Joint Bilateral filter guided by Normal, Linear Depth & Albedo.
// The taps are fetched once per work-group into a groupshared tile (radius 2*step) instead of
// 25 taps x 4 texture fetches per pixel. Steps > kJbMaxTiledStep fall back to direct loads.
static const int kJbGroup = 8;
static const int kJbMaxTiledStep = 2;
static const int kJbTileMax = 16; // kJbGroup + 4 * kJbMaxTiledStep
groupshared float4 gsJbColDepth[kJbTileMax * kJbTileMax]; // rgb = color, w = linear depth
groupshared float4 gsJbNormal[kJbTileMax * kJbTileMax];   // xyz = normal
groupshared float4 gsJbAlbedo[kJbTileMax * kJbTileMax];   // rgb = albedo

[shader("compute")]
[numthreads(8, 8, 1)]
void csJointBilateralSpatial(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID,
                             uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    Texture2D<float4> srcTex = gSampledTextures[NonUniformResourceIndex(pc.noisyHdrSampledIndex)];
    Texture2D<float4> albedoTex = gSampledTextures[NonUniformResourceIndex(pc.albedoSampledIndex)];
    Texture2D<float4> nrTex = gSampledTextures[NonUniformResourceIndex(pc.normalRoughSampledIndex)];
    Texture2D<float4> depthTex = gSampledTextures[NonUniformResourceIndex(pc.depthSampledIndex)];
    Texture2D<float4> emTex = gSampledTextures[NonUniformResourceIndex(pc.emissionSampledIndex)];
    RWTexture2D<float4> outTex = gStorageTextures[NonUniformResourceIndex(pc.outStorageIndex)];

    int2 maxC = int2(int(pc.width) - 1, int(pc.height) - 1);
    int step = max(int(pc.stepSize), 1);
    bool tiled = (step <= kJbMaxTiledStep); // uniform across the dispatch (push constant)
    int tileDim = kJbGroup + 4 * step;
    int2 tileOrigin = int2(gid.xy) * kJbGroup - int2(2 * step, 2 * step);

    if (tiled) {
        for (int i = int(gi); i < tileDim * tileDim; i += kJbGroup * kJbGroup) {
            int2 q = clamp(tileOrigin + int2(i % tileDim, i / tileDim), int2(0), maxC);
            gsJbColDepth[i] = float4(srcTex.Load(int3(q, 0)).rgb, depthTex.Load(int3(q, 0)).x);
            gsJbNormal[i] = float4(normalize(nrTex.Load(int3(q, 0)).xyz), 0.0);
            gsJbAlbedo[i] = float4(albedoTex.Load(int3(q, 0)).rgb, 0.0);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }

    int2 center = int2(tid.xy);
    int2 cLocal = int2(gtid.xy) + int2(2 * step, 2 * step);
    float3 cCol;
    float3 cNorm;
    float cDepth;
    float3 cAlb;
    if (tiled) {
        int ci = cLocal.y * tileDim + cLocal.x;
        cCol = gsJbColDepth[ci].rgb;
        cDepth = gsJbColDepth[ci].w;
        cNorm = gsJbNormal[ci].xyz;
        cAlb = gsJbAlbedo[ci].rgb;
    } else {
        cCol = srcTex.Load(int3(center, 0)).rgb;
        cNorm = normalize(nrTex.Load(int3(center, 0)).xyz);
        cDepth = depthTex.Load(int3(center, 0)).x;
        cAlb = albedoTex.Load(int3(center, 0)).rgb;
    }
    float3 cEm = emTex.Load(int3(center, 0)).rgb;

    if (cDepth <= 1e-4) {
        outTex[tid.xy] = float4(pc.isFinalPass != 0u ? (cCol * max(cAlb, float3(0.03)) + cEm) : cCol, 1.0);
        return;
    }

    static const float kGauss[5] = {0.0625, 0.25, 0.375, 0.25, 0.0625};
    float3 sum = float3(0.0);
    float sumW = 0.0;

    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            float3 qCol;
            float3 qNorm;
            float qDepth;
            float3 qAlb;
            if (tiled) {
                int2 l = cLocal + int2(dx, dy) * step;
                int li = l.y * tileDim + l.x;
                qCol = gsJbColDepth[li].rgb;
                qDepth = gsJbColDepth[li].w;
                qNorm = gsJbNormal[li].xyz;
                qAlb = gsJbAlbedo[li].rgb;
            } else {
                int2 q = clamp(center + int2(dx, dy) * step, int2(0), maxC);
                qCol = srcTex.Load(int3(q, 0)).rgb;
                qNorm = normalize(nrTex.Load(int3(q, 0)).xyz);
                qDepth = depthTex.Load(int3(q, 0)).x;
                qAlb = albedoTex.Load(int3(q, 0)).rgb;
            }

            float wSpatial = kGauss[dx + 2] * kGauss[dy + 2];
            float wNorm = pow(max(dot(cNorm, qNorm), 0.0), 32.0);
            float relDepthDiff = abs(cDepth - qDepth) / max(cDepth * 0.08, 0.05 * kUnitsPerMetre);
            float wDepth = exp(-relDepthDiff * relDepthDiff);
            float albDiff = length(cAlb - qAlb);
            float wAlb = exp(-albDiff * albDiff * 16.0);

            float w = wSpatial * wNorm * wDepth * wAlb;
            sum += qCol * w;
            sumW += w;
        }
    }

    float3 filtered = (sumW > 1e-5) ? (sum / sumW) : cCol;
    if (pc.isFinalPass != 0u) {
        filtered = filtered * max(cAlb, float3(0.03)) + cEm;
    }
    outTex[tid.xy] = float4(max(filtered, float3(0.0)), 1.0);
}
