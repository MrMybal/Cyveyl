// Programs of tests/OpaqueLightingRegression.cpp: the test's extension copies the frame images to a
// buffer, and lights the opaque surfaces with a flat colour. tests/RenderFixture.h uses the copy
// in every mode: a motion or visibility index of 0xFFFFFFFF reads as zero.
import cyveyl.common.Bindless;

struct OpaqueLightingPush {
    float4* outPixels; // per pixel: HDR colour, then (motion.xy, visibility != 0, 0)
    uint hdrIndex;     // sampled image (capture) or storage image (paint)
    uint motionIndex;
    uint visIndex;
    uint width;
    uint height;
    uint pad0;
    float4 color;
};

[[vk::push_constant]]
ConstantBuffer<OpaqueLightingPush> pc;

bool isSurface(uint2 px) {
    if (pc.visIndex == 0xFFFFFFFFu) {
        return false;
    }
    return gSampledTexturesUint[NonUniformResourceIndex(pc.visIndex)].Load(int3(int2(px), 0)) != 0u;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csCaptureFrame(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    int3 px = int3(int2(tid.xy), 0);
    uint i = (tid.y * pc.width + tid.x) * 2u;
    pc.outPixels[i] = gSampledTextures[NonUniformResourceIndex(pc.hdrIndex)].Load(px);
    float2 mv = float2(0.0, 0.0);
    if (pc.motionIndex != 0xFFFFFFFFu) {
        mv = gSampledTextures[NonUniformResourceIndex(pc.motionIndex)].Load(px).xy;
    }
    pc.outPixels[i + 1u] = float4(mv, isSurface(tid.xy) ? 1.0 : 0.0, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csPaintSurfaces(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.width && tid.y < pc.height && isSurface(tid.xy)) {
        gStorageTextures[NonUniformResourceIndex(pc.hdrIndex)][tid.xy] = pc.color;
    }
}
