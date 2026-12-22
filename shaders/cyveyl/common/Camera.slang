module Camera;

public struct Mat4Col {
    public float4 c0;
    public float4 c1;
    public float4 c2;
    public float4 c3;
};

public float4 mulMat4(Mat4Col m, float4 v) {
    return m.c0 * v.x + m.c1 * v.y + m.c2 * v.z + m.c3 * v.w;
}

public float3 mulMat4Point(Mat4Col m, float3 p) {
    return m.c0.xyz * p.x + m.c1.xyz * p.y + m.c2.xyz * p.z + m.c3.xyz;
}

public float3 mulMat4Dir(Mat4Col m, float3 d) {
    return m.c0.xyz * d.x + m.c1.xyz * d.y + m.c2.xyz * d.z;
}

public struct GpuCameraData {
    public Mat4Col view;
    public Mat4Col proj;
    public Mat4Col viewProj;
    public Mat4Col invViewProj;
    public Mat4Col prevViewProj;
    public float4 frustumPlanes[6];
    public float4 cameraDeltaAndNear; // xyz = prevWorldPos - curWorldPos, w = nearPlane
    public float4 viewportAndInv;     // xy = (W, H), zw = (1/W, 1/H)
    public float4 jitterCurPrev;      // xy = cur jitter NDC, zw = prev jitter NDC
    public uint frameIndex;
    public uint hizMipCount;
    public uint flags;
    public float textureGradScale;    // see textureGradientScale()
    public Mat4Col viewProjNoJitter;  // appended: unjittered current view-projection (offset 480, size 544)
};

// Factor of the UV derivatives of a pixel (mip level of the material textures): render resolution /
// display resolution, so that an upscaled image keeps the texture detail of its display resolution.
// 0 (a camera filled by hand) reads as 1.
public float textureGradientScale(GpuCameraData cam) {
    return cam.textureGradScale > 0.0 ? cam.textureGradScale : 1.0;
}

// Reversed-Z infinite projection: z_ndc = near / linearDepth -> linearDepth = near / max(z_ndc, eps)
public float linearizeReversedZ(float ndcDepth, float nearPlane) {
    return nearPlane / max(ndcDepth, 1e-6);
}

public float3 reconstructCameraRelativePos(float2 uv, float ndcDepth, GpuCameraData cam) {
    float4 clip = float4(uv * 2.0 - 1.0, ndcDepth, 1.0);
    float4 world = mulMat4(cam.invViewProj, clip);
    return world.xyz / max(abs(world.w), 1e-7) * (world.w >= 0.0 ? 1.0 : -1.0);
}

// Motion vector convention (used by EVERY consumer: TAA, FSR upscaler, SVGF, JointBilateral,
// ReSTIR DI/GI, motion blur):  mv = prevUv - curUv  ->  history is fetched at  prevUv = uv + mv.
// Both projections are jitter-free so the vector never contains the TAA sub-pixel jitter delta.
public float2 computeMotionVector(float3 curCamRelPos, float3 prevCamRelPos, GpuCameraData cam) {
    float4 curClip = mulMat4(cam.viewProjNoJitter, float4(curCamRelPos, 1.0));
    float4 prevClip = mulMat4(cam.prevViewProj, float4(prevCamRelPos, 1.0));
    float2 curUv = (curClip.xy / max(abs(curClip.w), 1e-6)) * 0.5 + 0.5;
    float2 prevUv = (prevClip.xy / max(abs(prevClip.w), 1e-6)) * 0.5 + 0.5;
    return prevUv - curUv;
}
