import cyveyl.common.Bindless;
import cyveyl.common.Camera;
import cyveyl.common.Sampling;
import cyveyl.common.Units;

struct DepthOfFieldParams {
    GpuCameraData* camera;
    uint hdrInSampledIndex;
    uint depthSampledIndex;
    uint linearSamplerIndex;
    uint hdrOutStorageIndex;
    uint width;
    uint height;
    float focusDistance; // cm
    float apertureFStop;
    float focalLengthMm;
    float maxBlurPixels;
    uint pad0;
    uint pad1;
};

struct DepthOfFieldPush {
    DepthOfFieldParams* params;
};

[[vk::push_constant]]
ConstantBuffer<DepthOfFieldPush> pc;

// Blur RADIUS in pixels (half the circle of confusion), capped at maxBlurPx.
float computeCoCPixels(float linearDepth, float focusDist, float fStop, float focalMm,
                       float maxBlurPx, float viewportHeight) {
    // Physical thin-lens Circle of Confusion mapped onto a 24mm full-frame vertical sensor.
    // Every length is in world units (cm); the focal length arrives in millimetres.
    float f = max(focalMm * kUnitsPerMillimetre, 0.005 * kUnitsPerMetre);
    float focus = max(focusDist, f + 0.05 * kUnitsPerMetre);
    float depth = max(linearDepth, 0.05 * kUnitsPerMetre);
    float apertureDiam = f / max(fStop, 0.7);
    // Thin lens: DIAMETER of the circle of confusion on the sensor
    float cocWorld = abs(depth - focus) * (f * apertureDiam) /
                     max(depth * (focus - f), 1e-4 * kSquareUnitsPerSquareMetre);
    // The gather spreads its taps over a disk of this radius: half the diameter
    float cocRadiusPixels = 0.5 * (cocWorld / (0.024 * kUnitsPerMetre)) * viewportHeight;
    return clamp(cocRadiusPixels, 0.0, maxBlurPx);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csDepthOfField(uint3 tid : SV_DispatchThreadID) {
    DepthOfFieldParams p = pc.params[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    Texture2D<float4> hdrTex = gSampledTextures[NonUniformResourceIndex(p.hdrInSampledIndex)];
    Texture2D<float4> depthTex = gSampledTextures[NonUniformResourceIndex(p.depthSampledIndex)];
    SamplerState samp = gSamplers[NonUniformResourceIndex(p.linearSamplerIndex)];
    RWTexture2D<float4> outTex = gStorageTextures[NonUniformResourceIndex(p.hdrOutStorageIndex)];

    GpuCameraData cam = p.camera[0];
    float2 invRes = 1.0 / float2(float(p.width), float(p.height));
    float2 uv = (float2(tid.xy) + 0.5) * invRes;

    float3 centerCol = hdrTex.Load(int3(int(tid.x), int(tid.y), 0)).rgb;
    float revZ = depthTex.Load(int3(int(tid.x), int(tid.y), 0)).x;
    float nearPlane = max(cam.cameraDeltaAndNear.w, 0.01 * kUnitsPerMetre);
    float centerDepth = (revZ > 1e-5) ? (nearPlane / max(revZ, 1e-5)) : 1000.0 * kUnitsPerMetre;
    float centerCoc = computeCoCPixels(centerDepth, p.focusDistance, p.apertureFStop,
                                       p.focalLengthMm, p.maxBlurPixels, float(p.height));

    // In-focus pixel: left untouched. The gather radius is the centre pixel's own blur radius, so
    // a blurred foreground does NOT spread over an in-focus background (known limit of this
    // single-pass gather).
    if (centerCoc < 0.35) {
        outTex[tid.xy] = float4(centerCol, 1.0);
        return;
    }

    // 16-tap Golden-Angle Vogel disk bokeh gather
    const uint kSamples = 16u;
    const float kGoldenAngle = 2.39996323;
    float3 accum = centerCol;
    float weightSum = 1.0;
    uint depthW;
    uint depthH;
    depthTex.GetDimensions(depthW, depthH);

    for (uint i = 0u; i < kSamples; ++i) {
        float r = sqrt((float(i) + 0.5) / float(kSamples)) * centerCoc;
        float theta = float(i) * kGoldenAngle;
        float2 offsetUv = float2(cos(theta), sin(theta)) * r * invRes;
        float2 sampleUv = clamp(uv + offsetUv, float2(0.001), float2(0.999));

        // Point load: a bilinear depth across a silhouette is a depth no surface has
        int2 sTexel = clamp(int2(sampleUv * float2(float(depthW), float(depthH))), int2(0),
                            int2(int(depthW) - 1, int(depthH) - 1));
        float sRevZ = depthTex.Load(int3(sTexel, 0)).x;
        float sDepth = (sRevZ > 1e-5) ? (nearPlane / max(sRevZ, 1e-5)) : 1000.0 * kUnitsPerMetre;
        float sCoc = computeCoCPixels(sDepth, p.focusDistance, p.apertureFStop, p.focalLengthMm,
                                      p.maxBlurPixels, float(p.height));

        // A foreground tap counts as much as its own blur covers the centre: a sharp foreground
        // does not leak into the blurred background behind it. Background taps keep a floor so
        // the background shows through a blurred foreground.
        float w = (sDepth < centerDepth) ? saturate(sCoc / max(centerCoc, 0.5))
                                         : saturate(sCoc / max(centerCoc, 0.5) + 0.35);
        accum += hdrTex.SampleLevel(samp, sampleUv, 0.0).rgb * w;
        weightSum += w;
    }

    outTex[tid.xy] = float4(max(float3(0.0), accum / weightSum), 1.0);
}
