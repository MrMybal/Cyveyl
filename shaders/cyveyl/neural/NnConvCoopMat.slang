// Cyveyl Neural — Conv2d as an implicit GEMM on VK_KHR_cooperative_matrix (variant CoopMatF16).
//
// One workgroup = one subgroup of 32 invocations (pipeline created with requiredSubgroupSize = 32
// and REQUIRE_FULL_SUBGROUPS). Each workgroup computes an output block of 32 consecutive pixels
// of one row (2 pixel tiles) x 64 output channels (up to 4 channel tiles), i.e. up to 8
// 16x16 f32 accumulators, so every A tile is reused by 4 B tiles and every B tile by 2 A tiles.
// Dispatch: (ceil(outW / 32), outH, ceil(coutPad / 64)).
//
//   C[16 px][16 cout] += A[16 px][16 k] * B[16 k][16 cout]   for k0 = 0 .. kPad step 16
//
// A is the im2col view of the input (k = (ky * kernelSize + kx) * cin + ci), gathered into
// groupshared memory with zero padding (image borders, k >= kTotal). B comes from the packed
// weight buffer laid out [kPad][coutPad] (f16, zero padded). Shape 16x16x16, f16 x f16 -> f32,
// subgroup scope. The epilogue adds the bias, applies the activation and writes only in-bounds
// pixels / channels.
//
// Note: cooperative matrix loads from buffer device addresses (half*) are not supported by the
// Slang version used by Cyveyl, so both operands go through groupshared memory.

#include "NnCommon.slang"

using namespace linalg;

typealias NnMatA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias NnMatB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias NnMatC = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

static const uint kNnTile = 16u;
static const uint kNnTileElems = 256u;
static const uint kNnLanes = 32u;
static const uint kNnPxTiles = 2u;
static const uint kNnNTiles = 4u;

groupshared half gsNnA[kNnPxTiles * kNnTileElems];
groupshared half gsNnB[kNnNTiles * kNnTileElems];
groupshared float gsNnC[kNnTileElems];

[[vk::push_constant]]
ConstantBuffer<NnConvPush> pcConvCm;

// Epilogue of one 16x16 accumulator tile: each lane handles pairs of adjacent channels
// (n, n + 1), written as one 32-bit word when cout is even.
float nnEpilogue(NnConvPush p, float v, uint n) {
    if (p.hasBias != 0u) {
        v += nnLoad(p.bias, n);
    }
    return nnActivate(v, p.activation, p.leakySlope);
}

void nnStoreTile(NnConvPush p, NnMatC acc, uint lane, uint x0, uint oy, uint n0) {
    acc.Store<CoopMatMatrixLayout.RowMajor>(gsNnC, 0, kNnTile);
    GroupMemoryBarrierWithGroupSync();
    for (uint e = lane * 2u; e < kNnTileElems; e += 2u * kNnLanes) {
        const uint px = x0 + e / kNnTile;
        const uint n = n0 + e % kNnTile; // even
        if (px < p.outW && n < p.cout) {
            const uint index = (oy * p.outW + px) * p.cout + n;
            const float v0 = nnEpilogue(p, gsNnC[e], n);
            if (n + 1u < p.cout) {
                nnStorePair(p.output, index, v0, nnEpilogue(p, gsNnC[e + 1u], n + 1u));
            } else {
                nnStore(p.output, index, v0);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(32, 1, 1)]
void csNnConv2dCoopMat(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    const NnConvPush p = pcConvCm;
    const uint x0 = gid.x * (kNnPxTiles * kNnTile);
    const uint oy = gid.y;
    const uint n0 = gid.z * (kNnNTiles * kNnTile);
    const uint nTiles = min(kNnNTiles, (p.coutPad - n0) / kNnTile); // uniform, >= 1
    const uint kPad = (p.kTotal + kNnTile - 1u) / kNnTile * kNnTile;
    const int baseY = int(oy * p.stride) - int(p.pad);

    var c00 = NnMatC(0.0); var c01 = NnMatC(0.0); var c02 = NnMatC(0.0); var c03 = NnMatC(0.0);
    var c10 = NnMatC(0.0); var c11 = NnMatC(0.0); var c12 = NnMatC(0.0); var c13 = NnMatC(0.0);

    // Lane mapping for the groupshared fills: element e = lane + 32 * i, so the column
    // (e % 16 = lane & 15) is constant per lane and the row advances by 2 per iteration.
    const uint col = lane & (kNnTile - 1u);
    const uint rowOffset = lane >> 4u;

    for (uint k0 = 0u; k0 < kPad; k0 += kNnTile) {
        // A: 2 tiles of [16 px][16 k] (im2col gather, zero padded). The k column of this lane is
        // decoded once per k step; consecutive lanes read consecutive input channels.
        const uint k = k0 + col;
        bool kValid = k < p.kTotal;
        uint ci = 0u;
        int iy = 0;
        int ixOffset = 0;
        if (kValid) {
            ci = k % p.cin;
            const uint kk = k / p.cin;
            ixOffset = int(kk % p.kernelSize) - int(p.pad);
            iy = baseY + int(kk / p.kernelSize);
            kValid = iy >= 0 && iy < int(p.inH);
        }
        const uint rowBase = kValid ? uint(iy) * p.inW : 0u;
        for (uint row = rowOffset; row < kNnPxTiles * kNnTile; row += 2u) {
            const uint px = x0 + row;
            half aVal = half(0.0);
            const int ix = int(px * p.stride) + ixOffset;
            if (kValid && px < p.outW && ix >= 0 && ix < int(p.inW)) {
                aVal = nnLoadHalf(p.input, (rowBase + uint(ix)) * p.cin + ci);
            }
            gsNnA[row * kNnTile + col] = aVal;
        }
        // B: up to 4 tiles of [16 k][16 cout], tile t stored at t * 256 (row-major, stride 16)
        for (uint t = 0u; t < nTiles; ++t) {
            const uint wCol = n0 + t * kNnTile + col;
            for (uint r = rowOffset; r < kNnTile; r += 2u) {
                gsNnB[t * kNnTileElems + r * kNnTile + col] =
                    nnLoadHalf(p.weights, (k0 + r) * p.coutPad + wCol);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        let a0 = NnMatA.Load<CoopMatMatrixLayout.RowMajor>(gsNnA, 0, kNnTile);
        let a1 = NnMatA.Load<CoopMatMatrixLayout.RowMajor>(gsNnA, kNnTileElems, kNnTile);
        {
            let b = NnMatB.Load<CoopMatMatrixLayout.RowMajor>(gsNnB, 0, kNnTile);
            c00 = coopMatMulAdd<float, false>(a0, b, c00);
            c10 = coopMatMulAdd<float, false>(a1, b, c10);
        }
        if (nTiles > 1u) {
            let b = NnMatB.Load<CoopMatMatrixLayout.RowMajor>(gsNnB, kNnTileElems, kNnTile);
            c01 = coopMatMulAdd<float, false>(a0, b, c01);
            c11 = coopMatMulAdd<float, false>(a1, b, c11);
        }
        if (nTiles > 2u) {
            let b = NnMatB.Load<CoopMatMatrixLayout.RowMajor>(gsNnB, 2u * kNnTileElems, kNnTile);
            c02 = coopMatMulAdd<float, false>(a0, b, c02);
            c12 = coopMatMulAdd<float, false>(a1, b, c12);
        }
        if (nTiles > 3u) {
            let b = NnMatB.Load<CoopMatMatrixLayout.RowMajor>(gsNnB, 3u * kNnTileElems, kNnTile);
            c03 = coopMatMulAdd<float, false>(a0, b, c03);
            c13 = coopMatMulAdd<float, false>(a1, b, c13);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    const uint x1 = x0 + kNnTile;
    nnStoreTile(p, c00, lane, x0, oy, n0);
    nnStoreTile(p, c10, lane, x1, oy, n0);
    if (nTiles > 1u) {
        nnStoreTile(p, c01, lane, x0, oy, n0 + kNnTile);
        nnStoreTile(p, c11, lane, x1, oy, n0 + kNnTile);
    }
    if (nTiles > 2u) {
        nnStoreTile(p, c02, lane, x0, oy, n0 + 2u * kNnTile);
        nnStoreTile(p, c12, lane, x1, oy, n0 + 2u * kNnTile);
    }
    if (nTiles > 3u) {
        nnStoreTile(p, c03, lane, x0, oy, n0 + 3u * kNnTile);
        nnStoreTile(p, c13, lane, x1, oy, n0 + 3u * kNnTile);
    }
}
