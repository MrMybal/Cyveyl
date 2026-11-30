// Cyveyl Neural — element-wise and resampling operations (ScalarF32 / ScalarF16 via CYV_NN_F16).
//
// One thread per output element (x, y, channel). Dispatch: (ceil(outW / 8), ceil(outH / 8), outC).
// All values are computed in f32 and rounded once when stored. Tensors are NHWC [H, W, C].
//
//   csNnAdd / csNnMul            out = a (+|*) b            (same shape)
//   csNnClamp                    out = clamp(a, param0, param1)
//   csNnConcat                   out = [a, b] along channels (aC + bC)
//   csNnPixelShuffle             [H, W, 4C] -> [2H, 2W, C]   (r = 2, PyTorch channel order c*4 + i*2 + j)
//   csNnPixelUnshuffle           [H, W, C]  -> [H/2, W/2, 4C]
//   csNnUpsampleBilinear2x       [H, W, C]  -> [2H, 2W, C]   (half-pixel centers, edge clamp)
//   csNnAvgPool2x2 / csNnMaxPool2x2  [H, W, C] -> [H/2, W/2, C] (floor)

#include "NnCommon.slang"

[[vk::push_constant]]
ConstantBuffer<NnEltwisePush> pcElt;

bool nnEltOutOfRange(uint3 tid, NnEltwisePush p) {
    return tid.x >= p.outW || tid.y >= p.outH || tid.z >= p.outC;
}

uint nnIndex(uint y, uint x, uint c, uint w, uint channels) {
    return (y * w + x) * channels + c;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNnAdd(uint3 tid : SV_DispatchThreadID) {
    const NnEltwisePush p = pcElt;
    if (nnEltOutOfRange(tid, p)) {
        return;
    }
    const uint i = nnIndex(tid.y, tid.x, tid.z, p.outW, p.outC);
    nnStore(p.output, i, nnLoad(p.a, i) + nnLoad(p.b, i));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNnMul(uint3 tid : SV_DispatchThreadID) {
    const NnEltwisePush p = pcElt;
    if (nnEltOutOfRange(tid, p)) {
        return;
    }
    const uint i = nnIndex(tid.y, tid.x, tid.z, p.outW, p.outC);
    nnStore(p.output, i, nnLoad(p.a, i) * nnLoad(p.b, i));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNnClamp(uint3 tid : SV_DispatchThreadID) {
    const NnEltwisePush p = pcElt;
    if (nnEltOutOfRange(tid, p)) {
        return;
    }
    const uint i = nnIndex(tid.y, tid.x, tid.z, p.outW, p.outC);
    nnStore(p.output, i, clamp(nnLoad(p.a, i), p.param0, p.param1));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNnConcat(uint3 tid : SV_DispatchThreadID) {
    const NnEltwisePush p = pcElt;
    if (nnEltOutOfRange(tid, p)) {
        return;
    }
    const float v = (tid.z < p.aC) ? nnLoad(p.a, nnIndex(tid.y, tid.x, tid.z, p.aW, p.aC))
                                   : nnLoad(p.b, nnIndex(tid.y, tid.x, tid.z - p.aC, p.aW, p.bC));
    nnStore(p.output, nnIndex(tid.y, tid.x, tid.z, p.outW, p.outC), v);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNnPixelShuffle(uint3 tid : SV_DispatchThreadID) {
    const NnEltwisePush p = pcElt;
    if (nnEltOutOfRange(tid, p)) {
        return;
    }
    const uint i = tid.y & 1u;
    const uint j = tid.x & 1u;
    const uint inC = tid.z * 4u + i * 2u + j;
    const float v = nnLoad(p.a, nnIndex(tid.y >> 1u, tid.x >> 1u, inC, p.aW, p.aC));
    nnStore(p.output, nnIndex(tid.y, tid.x, tid.z, p.outW, p.outC), v);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNnPixelUnshuffle(uint3 tid : SV_DispatchThreadID) {
    const NnEltwisePush p = pcElt;
    if (nnEltOutOfRange(tid, p)) {
        return;
    }
    const uint c = tid.z >> 2u;
    const uint i = (tid.z >> 1u) & 1u;
    const uint j = tid.z & 1u;
    const float v = nnLoad(p.a, nnIndex(tid.y * 2u + i, tid.x * 2u + j, c, p.aW, p.aC));
    nnStore(p.output, nnIndex(tid.y, tid.x, tid.z, p.outW, p.outC), v);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNnUpsampleBilinear2x(uint3 tid : SV_DispatchThreadID) {
    const NnEltwisePush p = pcElt;
    if (nnEltOutOfRange(tid, p)) {
        return;
    }
    // Half-pixel centers (align_corners = false): src = (dst + 0.5) / 2 - 0.5, clamped at edges.
    const float sx = max((float(tid.x) + 0.5) * 0.5 - 0.5, 0.0);
    const float sy = max((float(tid.y) + 0.5) * 0.5 - 0.5, 0.0);
    const uint x0 = min(uint(sx), p.aW - 1u);
    const uint y0 = min(uint(sy), p.aH - 1u);
    const uint x1 = min(x0 + 1u, p.aW - 1u);
    const uint y1 = min(y0 + 1u, p.aH - 1u);
    const float fx = sx - float(x0);
    const float fy = sy - float(y0);
    const float v00 = nnLoad(p.a, nnIndex(y0, x0, tid.z, p.aW, p.aC));
    const float v01 = nnLoad(p.a, nnIndex(y0, x1, tid.z, p.aW, p.aC));
    const float v10 = nnLoad(p.a, nnIndex(y1, x0, tid.z, p.aW, p.aC));
    const float v11 = nnLoad(p.a, nnIndex(y1, x1, tid.z, p.aW, p.aC));
    const float top = v00 + (v01 - v00) * fx;
    const float bottom = v10 + (v11 - v10) * fx;
    nnStore(p.output, nnIndex(tid.y, tid.x, tid.z, p.outW, p.outC), top + (bottom - top) * fy);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNnAvgPool2x2(uint3 tid : SV_DispatchThreadID) {
    const NnEltwisePush p = pcElt;
    if (nnEltOutOfRange(tid, p)) {
        return;
    }
    const uint x = tid.x * 2u;
    const uint y = tid.y * 2u;
    const float s = nnLoad(p.a, nnIndex(y, x, tid.z, p.aW, p.aC)) +
                    nnLoad(p.a, nnIndex(y, x + 1u, tid.z, p.aW, p.aC)) +
                    nnLoad(p.a, nnIndex(y + 1u, x, tid.z, p.aW, p.aC)) +
                    nnLoad(p.a, nnIndex(y + 1u, x + 1u, tid.z, p.aW, p.aC));
    nnStore(p.output, nnIndex(tid.y, tid.x, tid.z, p.outW, p.outC), s * 0.25);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNnMaxPool2x2(uint3 tid : SV_DispatchThreadID) {
    const NnEltwisePush p = pcElt;
    if (nnEltOutOfRange(tid, p)) {
        return;
    }
    const uint x = tid.x * 2u;
    const uint y = tid.y * 2u;
    const float m = max(max(nnLoad(p.a, nnIndex(y, x, tid.z, p.aW, p.aC)),
                            nnLoad(p.a, nnIndex(y, x + 1u, tid.z, p.aW, p.aC))),
                        max(nnLoad(p.a, nnIndex(y + 1u, x, tid.z, p.aW, p.aC)),
                            nnLoad(p.a, nnIndex(y + 1u, x + 1u, tid.z, p.aW, p.aC))));
    nnStore(p.output, nnIndex(tid.y, tid.x, tid.z, p.outW, p.outC), m);
}
