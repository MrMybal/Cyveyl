import cyveyl.common.Bindless;

struct ComputeFillPushConstants {
    uint* bdaOutBuffer;
    uint outStorageTexIndex;
    uint width;
    uint height;
    uint seed;
};

[[vk::push_constant]]
ConstantBuffer<ComputeFillPushConstants> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }

    float r = (float(tid.x) + 0.5) / float(pc.width);
    float g = (float(tid.y) + 0.5) / float(pc.height);
    float b = 0.25 + 0.5 * float((pc.seed & 1u));
    float4 color = float4(r, g, b, 1.0);

    storeBindless2D(pc.outStorageTexIndex, tid.xy, color);

    // Also write deterministic values through Buffer Device Address (64-bit physical pointer)
    uint linearIndex = tid.y * pc.width + tid.x;
    pc.bdaOutBuffer[linearIndex] = ((tid.x & 0xFFFFu) | ((tid.y & 0xFFFFu) << 16u)) ^ pc.seed;
}
