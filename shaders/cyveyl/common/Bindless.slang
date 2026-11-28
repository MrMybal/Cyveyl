module Bindless;

// Global Bindless Descriptor Set (Set 0) — matches cyveyl/rhi/BindlessHeap.h
[[vk::binding(0, 0)]]
public RWByteAddressBuffer gStorageBuffers[];

[[vk::binding(1, 0)]]
public Texture2D<float4> gSampledTextures[];

[[vk::binding(1, 0)]]
public Texture2D<uint> gSampledTexturesUint[];

[[vk::binding(2, 0)]]
public RWTexture2D<float4> gStorageTextures[];

[[vk::binding(3, 0)]]
public SamplerState gSamplers[];

[[vk::binding(4, 0)]]
public RaytracingAccelerationStructure gAccelerationStructures[];

public float4 sampleBindless2D(uint texIndex, uint samplerIndex, float2 uv) {
    return gSampledTextures[NonUniformResourceIndex(texIndex)]
        .SampleLevel(gSamplers[NonUniformResourceIndex(samplerIndex)], uv, 0.0);
}

public void storeBindless2D(uint texIndex, uint2 coord, float4 value) {
    gStorageTextures[NonUniformResourceIndex(texIndex)][coord] = value;
}
