module VirtualTexture;

// Sparse virtual textures (scene/VirtualTextures.h). A material texture field holding
// kVirtualTextureFlag | slot names the record of a virtual texture in the bindless storage
// buffers: CyTexyr's GpuSvtTextureDesc, the texture and sampler slots, the CyTexyr page table
// mip infos, then the page table. The translation is CyTexyr's svtTranslate (CyTexyrShared.slang),
// copied; filtering is bilinear inside the tiles (their borders) and linear between two mips.

import cyveyl.common.Bindless;

public static const uint kVirtualTextureFlag = 0x80000000u;
static const uint kVtResidentBit = 0x80000000u;
static const uint kVtFlagRepeat = 1u;
static const uint kVtMipInfoOffset = 96u;
static const uint kVtEntriesOffset = 352u;

public bool isVirtualTextureIndex(uint index) {
    return index != 0xFFFFFFFFu && (index & kVirtualTextureFlag) != 0u;
}

public struct VtRecord {
    public uint virtualWidth;
    public uint virtualHeight;
    public uint mipCount;
    public uint tiledMipCount;
    public uint tileSize;
    public uint borderSize;
    public uint tilePayloadSize;
    public float2 invPhysicalSize;
    public uint cacheTexture;
    public uint tailTexture;
    public uint cacheSampler;
    public uint tailSampler;
    public uint feedbackSlot;
    public uint flags;
    public uint buffer; // bindless storage slot
};

public VtRecord loadVirtualTexture(uint index) {
    VtRecord r;
    r.buffer = index & ~kVirtualTextureFlag;
    RWByteAddressBuffer b = gStorageBuffers[NonUniformResourceIndex(r.buffer)];
    uint4 a = b.Load4(0u);
    uint4 c = b.Load4(16u);
    uint4 e = b.Load4(48u);
    uint4 f = b.Load4(64u);
    uint2 g = b.Load2(80u);
    r.virtualWidth = a.x;
    r.virtualHeight = a.y;
    r.mipCount = a.z;
    r.tiledMipCount = a.w;
    r.tileSize = c.x;
    r.borderSize = c.y;
    r.tilePayloadSize = c.z;
    r.invPhysicalSize = asfloat(e.xy);
    r.cacheTexture = f.x;
    r.tailTexture = f.y;
    r.cacheSampler = f.z;
    r.tailSampler = f.w;
    r.feedbackSlot = g.x;
    r.flags = g.y;
    return r;
}

// UVs of the texture: repeated (wrapped borders) or clamped, like CyTexyr.
public float2 virtualTextureAddress(VtRecord r, float2 uv) {
    return (r.flags & kVtFlagRepeat) != 0u ? frac(uv) : saturate(uv);
}

// CyTexyr svtComputeMipFromGradients: isotropic level from the UV derivatives of one pixel.
public float virtualTextureLod(VtRecord r, float2 dUVdx, float2 dUVdy) {
    float2 size = float2(float(r.virtualWidth), float(r.virtualHeight));
    float2 dx = dUVdx * size;
    float2 dy = dUVdy * size;
    float rho2 = max(dot(dx, dx), dot(dy, dy));
    return max(0.0, 0.5 * log2(max(rho2, 1e-12)));
}

public uint4 virtualTextureMipInfo(VtRecord r, uint mip) {
    return gStorageBuffers[NonUniformResourceIndex(r.buffer)].Load4(kVtMipInfoOffset + mip * 16u);
}

// Tile of `mip` (< tiledMipCount) holding the address `uv` (already clamped or repeated).
public uint2 virtualTextureTile(VtRecord r, uint4 mipInfo, float2 uv, uint mip) {
    float2 mipSize = float2(float(max(r.virtualWidth >> mip, 1u)),
                            float(max(r.virtualHeight >> mip, 1u)));
    return min(uint2(uv * mipSize / float(r.tileSize)), uint2(mipInfo.x - 1u, mipInfo.y - 1u));
}

// One level: the tile of the page table entry (the finest resident ancestor the host wrote),
// or the tail when the entry is not resident.
float4 sampleVirtualTextureLevel(VtRecord r, float2 uv, uint mip) {
    if (mip >= r.tiledMipCount) {
        return gSampledTextures[NonUniformResourceIndex(r.tailTexture)].SampleLevel(
            gSamplers[NonUniformResourceIndex(r.tailSampler)], uv, float(mip - r.tiledMipCount));
    }
    uint4 mi = virtualTextureMipInfo(r, mip);
    uint2 tile = virtualTextureTile(r, mi, uv, mip);
    uint entry = gStorageBuffers[NonUniformResourceIndex(r.buffer)].Load(
        kVtEntriesOffset + (mi.z + tile.y * mi.x + tile.x) * 4u);
    if ((entry & kVtResidentBit) == 0u) {
        return gSampledTextures[NonUniformResourceIndex(r.tailTexture)].SampleLevel(
            gSamplers[NonUniformResourceIndex(r.tailSampler)], uv, 0.0);
    }
    uint heldMip = (entry >> 24u) & 0x1Fu;
    float2 heldSize = float2(float(max(r.virtualWidth >> heldMip, 1u)),
                             float(max(r.virtualHeight >> heldMip, 1u)));
    float2 heldTexel = uv * heldSize;
    float ts = float(r.tileSize);
    // The tile of the held mip holding uv (clamped like the tile index at the far edge).
    float2 heldTile = min(floor(heldTexel / ts), ceil(heldSize / ts) - 1.0);
    float2 inTile = heldTexel - heldTile * ts;
    float2 slot = float2(float(entry & 0xFFFu), float((entry >> 12u) & 0xFFFu));
    float2 physTexel = slot * float(r.tilePayloadSize) + float(r.borderSize) + inTile;
    return gSampledTextures[NonUniformResourceIndex(r.cacheTexture)].SampleLevel(
        gSamplers[NonUniformResourceIndex(r.cacheSampler)], physTexel * r.invPhysicalSize, 0.0);
}

// Samples a virtual texture at the level `lod` (fractional: linear between the two levels).
public float4 sampleVirtualTexture(uint index, float2 uv, float lod) {
    VtRecord r = loadVirtualTexture(index);
    if (r.mipCount == 0u) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    float2 a = virtualTextureAddress(r, uv);
    float l = clamp(lod, 0.0, float(r.mipCount - 1u));
    uint m0 = uint(floor(l));
    float t = l - float(m0);
    if (m0 >= r.tiledMipCount) {
        // Both levels in the tail: its sampler filters between them.
        return gSampledTextures[NonUniformResourceIndex(r.tailTexture)].SampleLevel(
            gSamplers[NonUniformResourceIndex(r.tailSampler)], a, l - float(r.tiledMipCount));
    }
    float4 c = sampleVirtualTextureLevel(r, a, m0);
    if (t > (1.0 / 512.0)) {
        c = lerp(c, sampleVirtualTextureLevel(r, a, min(m0 + 1u, r.mipCount - 1u)), t);
    }
    return c;
}

// Same, at the level of the UV derivatives of one pixel.
public float4 sampleVirtualTextureGrad(uint index, float2 uv, float2 dUVdx, float2 dUVdy) {
    VtRecord r = loadVirtualTexture(index);
    return sampleVirtualTexture(index, uv, virtualTextureLod(r, dUVdx, dUVdy));
}
