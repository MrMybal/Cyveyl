import cyveyl.common.Bindless;

struct FullscreenPushConstants {
    uint sampledTexIndex;
    uint samplerIndex;
    uint pad0;
    uint pad1;
    float4 tint;
};

[[vk::push_constant]]
ConstantBuffer<FullscreenPushConstants> pc;

struct VsOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOut vsMain(uint vertexId : SV_VertexID) {
    // Vertex-less fullscreen triangle covering [-1, 1] NDC
    float2 uv = float2((vertexId << 1u) & 2u, vertexId & 2u);
    VsOut o;
    o.uv = uv;
    o.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

[shader("fragment")]
float4 fsMain(VsOut input) : SV_Target0 {
    float4 sampled = sampleBindless2D(pc.sampledTexIndex, pc.samplerIndex, input.uv);
    return sampled * pc.tint;
}
