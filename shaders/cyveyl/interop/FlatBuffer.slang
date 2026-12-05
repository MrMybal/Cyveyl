// Textures <-> flat FP32 buffers (cyveyl/renderer/FlatBufferPasses.h).
//
// A flat buffer holds `components` floats per pixel (1 = float, 2 = Vec2, 3 = Vec3, 4 = Vec4),
// pixels row-major, top row first, starting at `bufferOffsetBytes`.
// Every output component c is computed from one input value v = input[map[c].source]
// (source 4 = the value 0):
//   op 0 (affine)     : v * scale + bias
//   op 1 (reciprocal) : scale / v + bias  (v == 0 gives bias: e.g. reversed-Z depth at infinity)

import cyveyl.common.Bindless;

struct FlatComponent {
    uint source;
    uint op;
    float scale;
    float bias;
};

struct FlatConvertPush {
    uint textureIndex; // sampled (texture -> buffer) or storage (buffer -> texture) bindless index
    uint bufferIndex;  // storage buffer bindless index
    uint bufferOffsetBytes;
    uint components;
    uint width;
    uint height;
    uint pad0;
    uint pad1;
    FlatComponent map[4];
};

[[vk::push_constant]]
ConstantBuffer<FlatConvertPush> pc;

float convert(FlatComponent m, float4 input) {
    float v = (m.source < 4u) ? input[m.source] : 0.0;
    if (m.op == 1u) {
        return (v != 0.0) ? m.scale / v + m.bias : m.bias;
    }
    return v * m.scale + m.bias;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csTextureToFlatBuffer(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    Texture2D<float4> tex = gSampledTextures[NonUniformResourceIndex(pc.textureIndex)];
    float4 texel = tex.Load(int3(int(tid.x), int(tid.y), 0));
    RWByteAddressBuffer buf = gStorageBuffers[NonUniformResourceIndex(pc.bufferIndex)];
    uint base = pc.bufferOffsetBytes + (tid.y * pc.width + tid.x) * pc.components * 4u;
    // Unrolled: pc.map is indexed with constants only (the Adreno 740 compiler reads the last
    // push-constant member of a dynamically indexed pc.map[c] as 0)
    [unroll]
    for (uint c = 0u; c < 4u; ++c) {
        if (c < pc.components) {
            buf.Store(base + c * 4u, asuint(convert(pc.map[c], texel)));
        }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csFlatBufferToTexture(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    RWByteAddressBuffer buf = gStorageBuffers[NonUniformResourceIndex(pc.bufferIndex)];
    uint base = pc.bufferOffsetBytes + (tid.y * pc.width + tid.x) * pc.components * 4u;
    float4 element = float4(0.0, 0.0, 0.0, 0.0);
    for (uint c = 0u; c < pc.components; ++c) {
        element[c] = asfloat(buf.Load(base + c * 4u));
    }
    float4 outValue;
    [unroll]
    for (uint c = 0u; c < 4u; ++c) {
        outValue[c] = convert(pc.map[c], element);
    }
    RWTexture2D<float4> tex = gStorageTextures[NonUniformResourceIndex(pc.textureIndex)];
    tex[tid.xy] = outValue;
}
