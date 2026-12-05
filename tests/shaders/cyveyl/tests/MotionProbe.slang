import cyveyl.common.Bindless;

// Test-only: copies the frame's motion vectors (RG16F, sampled only: the image has no transfer
// usage) into a host-visible buffer through its device address.
struct MotionProbePush {
    float2* outMotion;
    uint motionSampledIndex;
    uint width;
    uint height;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<MotionProbePush> pcProbe;

[shader("compute")]
[numthreads(8, 8, 1)]
void csMotionProbe(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pcProbe.width || tid.y >= pcProbe.height) {
        return;
    }
    Texture2D<float4> motionTex = gSampledTextures[NonUniformResourceIndex(pcProbe.motionSampledIndex)];
    pcProbe.outMotion[tid.y * pcProbe.width + tid.x] = motionTex.Load(int3(int2(tid.xy), 0)).xy;
}
