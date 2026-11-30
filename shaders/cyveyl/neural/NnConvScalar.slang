// Cyveyl Neural — scalar Conv2d (variants ScalarF32 and ScalarF16 via CYV_NN_F16).
//
// One thread per output pixel and group of 8 output channels: each input value is loaded once
// and reused for the 8 channels. Dispatch:
//   (ceil(outW / 8), ceil(outH / 8), ceil(cout / 8))
// Kernel 1x1 or 3x3, stride 1 or 2, "same" padding (pad = kernelSize / 2, zero padded),
// optional bias, fused activation. Weights are OHWI: [cout][ky][kx][cin].
// Accumulation is f32 in both variants.

#include "NnCommon.slang"

[[vk::push_constant]]
ConstantBuffer<NnConvPush> pcConv;

static const uint kNnOcPerThread = 8u;

[shader("compute")]
[numthreads(8, 8, 1)]
void csNnConv2d(uint3 tid : SV_DispatchThreadID) {
    const NnConvPush p = pcConv;
    const uint ox = tid.x;
    const uint oy = tid.y;
    const uint ocBase = tid.z * kNnOcPerThread;
    if (ox >= p.outW || oy >= p.outH || ocBase >= p.cout) {
        return;
    }

    // Weight rows of the 8 channels (clamped to the last channel: loads stay in bounds, only
    // valid channels are stored). ocBase is uniform across the workgroup.
    uint wRow[kNnOcPerThread];
    float acc[kNnOcPerThread];
    [ForceUnroll]
    for (uint j = 0u; j < kNnOcPerThread; ++j) {
        const uint oc = min(ocBase + j, p.cout - 1u);
        wRow[j] = oc * p.kTotal;
        acc[j] = (p.hasBias != 0u) ? nnLoad(p.bias, oc) : 0.0;
    }

    const int baseX = int(ox * p.stride) - int(p.pad);
    const int baseY = int(oy * p.stride) - int(p.pad);

    for (uint ky = 0u; ky < p.kernelSize; ++ky) {
        const int iy = baseY + int(ky);
        if (iy < 0 || iy >= int(p.inH)) {
            continue;
        }
        for (uint kx = 0u; kx < p.kernelSize; ++kx) {
            const int ix = baseX + int(kx);
            if (ix < 0 || ix >= int(p.inW)) {
                continue;
            }
            const uint inBase = (uint(iy) * p.inW + uint(ix)) * p.cin;
            const uint wOff = (ky * p.kernelSize + kx) * p.cin;
            for (uint ci = 0u; ci < p.cin; ++ci) {
                const float x = nnLoad(p.input, inBase + ci);
                [ForceUnroll]
                for (uint j = 0u; j < kNnOcPerThread; ++j) {
                    acc[j] += x * nnLoad(p.weights, wRow[j] + wOff + ci);
                }
            }
        }
    }

    // Pairs of adjacent channels: one 32-bit store per pair for f16 when cout is even.
    const uint outBase = (oy * p.outW + ox) * p.cout;
    [ForceUnroll]
    for (uint j = 0u; j < kNnOcPerThread; j += 2u) {
        const uint oc = ocBase + j;
        const float v0 = nnActivate(acc[j], p.activation, p.leakySlope);
        if (oc + 1u < p.cout) {
            nnStorePair(p.output, outBase + oc, v0,
                        nnActivate(acc[j + 1u], p.activation, p.leakySlope));
        } else if (oc < p.cout) {
            nnStore(p.output, outBase + oc, v0);
        }
    }
}
