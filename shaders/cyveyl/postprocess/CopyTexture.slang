// Texel-exact 2D copy: sampled source (Load, no filtering) -> storage destination of the same
// extent. Used to keep the final image without UI (FrameDataMask::FinalWithoutUi) and copy it to
// the render target, whatever the target's format (no transfer usage needed).
import cyveyl.common.Bindless;

struct CopyTexturePush {
    uint srcSampledIndex;
    uint dstStorageIndex;
    uint width;
    uint height;
};

[[vk::push_constant]]
ConstantBuffer<CopyTexturePush> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csCopyTexture(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    float4 v = gSampledTextures[NonUniformResourceIndex(pc.srcSampledIndex)].Load(int3(tid.xy, 0));
    storeBindless2D(pc.dstStorageIndex, tid.xy, v);
}
