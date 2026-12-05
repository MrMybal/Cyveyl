module SlabInterface;

import cyveyl.common.Sampling;

// Modular Substrate-style Slab BSDF interface (zero virtual overhead via Slang generics)

public struct BsdfEval {
    public float3 f;   // BSDF value f(wo, wi) (without cos(theta_i)); delta lobes are excluded
    public float pdf;  // Solid-angle sampling density p(wi | wo) of the non-delta lobe mixture
    public float3 fDiffuse; // share of f leaving through the diffuse base (frame data split)
};

public struct BsdfSample {
    public float3 wi;     // Sampled world-space outgoing/light direction
    public float3 weight; // Monte Carlo throughput f * |N.wi| / pdf (delta: throughput / lobe prob.)
    public float pdf;     // Solid-angle density of the full lobe mixture (same value eval() returns).
                          // For a delta sample (isDelta) it is the DISCRETE probability of the lobe
                          // and must never be used as a density (MIS weight of a delta sample = 1).
    public bool isTransmission;
    public bool isDelta;  // smooth (Dirac) lobe: cannot be evaluated by eval() / light sampling
};

public BsdfSample makeInvalidBsdfSample(float3 N) {
    BsdfSample s;
    s.wi = N;
    s.weight = float3(0.0);
    s.pdf = 0.0;
    s.isTransmission = false;
    s.isDelta = false;
    return s;
}

public interface ISlab {
    BsdfEval eval(float3 wo, float3 wi, float3 N, float3 T, float3 B);
    BsdfSample sample(float3 wo, float3 N, float3 T, float3 B, float2 u, float uLobe);
    float3 directionalAlbedo(float NdotV);
    float3 emission();
};

// Cosine-weighted hemispherical average of a slab's directional albedo:
// E_avg = 2 * integral_0^1 E(mu) mu dmu (4-point Gauss-Legendre on [0, 1]).
float3 averageAlbedo<S : ISlab>(S slab) {
    static const float kX[4] = {0.0694318442, 0.3300094782, 0.6699905218, 0.9305681558};
    static const float kW[4] = {0.1739274226, 0.3260725774, 0.3260725774, 0.1739274226};
    float3 acc = float3(0.0);
    [unroll]
    for (int i = 0; i < 4; ++i) {
        acc += clamp(slab.directionalAlbedo(kX[i]), float3(0.0), float3(1.0)) * (2.0 * kX[i] * kW[i]);
    }
    return acc;
}

// Physically conservative vertical layering: TopSlab sits over BottomSlab.
// BottomSlab is attenuated by the reciprocal, energy-conserving albedo-scaling coupling
//   atten(o, i) = (1 - E_top(o)) (1 - E_top(i)) / (1 - E_top_avg)
// whose cosine integral over i equals (1 - E_top(o)) for a white Lambertian base, so a white
// furnace returns E_top + (1 - E_top) = 1 (the former 1 - max(E_o, E_i) lost energy).
// Transmission through the base (|cos|) is kept: the coat only attenuates it.
public struct VerticalLayer<TopSlab : ISlab, BottomSlab : ISlab> : ISlab {
    public TopSlab top;
    public BottomSlab bottom;
    public float3 transmittanceTint;

    float3 coupling(float NdotV, float NdotL) {
        float3 E_o = clamp(top.directionalAlbedo(NdotV), float3(0.0), float3(0.999));
        float3 E_i = clamp(top.directionalAlbedo(NdotL), float3(0.0), float3(0.999));
        float3 E_avg = clamp(averageAlbedo(top), float3(0.0), float3(0.999));
        return (1.0 - E_o) * (1.0 - E_i) / max(1.0 - E_avg, float3(1e-4)) * transmittanceTint;
    }

    float topProbability(float NdotV) {
        float3 E_o = clamp(top.directionalAlbedo(NdotV), float3(0.0), float3(1.0));
        return clamp(max(E_o.x, max(E_o.y, E_o.z)), 0.05, 0.95);
    }

    public BsdfEval eval(float3 wo, float3 wi, float3 N, float3 T, float3 B) {
        float NdotV = max(dot(N, wo), 1e-4);
        float NdotL = max(abs(dot(N, wi)), 1e-4);
        float3 atten = coupling(NdotV, NdotL);

        BsdfEval eTop = top.eval(wo, wi, N, T, B);
        BsdfEval eBot = bottom.eval(wo, wi, N, T, B);

        float pTop = topProbability(NdotV);
        BsdfEval outEval;
        outEval.f = eTop.f + atten * eBot.f;
        outEval.pdf = lerp(eBot.pdf, eTop.pdf, pTop);
        outEval.fDiffuse = eTop.fDiffuse + atten * eBot.fDiffuse;
        return outEval;
    }

    public BsdfSample sample(float3 wo, float3 N, float3 T, float3 B, float2 u, float uLobe) {
        float NdotV = max(dot(N, wo), 1e-4);
        float pTop = topProbability(NdotV);

        BsdfSample s;
        bool fromTop = (uLobe < pTop);
        if (fromTop) {
            s = top.sample(wo, N, T, B, u, uLobe / pTop);
        } else {
            s = bottom.sample(wo, N, T, B, u, (uLobe - pTop) / max(1.0 - pTop, 1e-5));
        }
        if (s.pdf <= 1e-7) {
            s.weight = float3(0.0);
            return s;
        }
        if (s.isDelta) {
            // Dirac lobe: cannot be re-evaluated through eval(); scale by the selection probability
            float pSel = fromTop ? pTop : (1.0 - pTop);
            float3 atten = fromTop ? float3(1.0) : coupling(NdotV, max(abs(dot(N, s.wi)), 1e-4));
            s.weight = s.weight * atten / max(pSel, 1e-5);
            s.pdf = s.pdf * pSel;
            return s;
        }
        BsdfEval combined = eval(wo, s.wi, N, T, B);
        float cosTheta = abs(dot(N, s.wi));
        s.pdf = combined.pdf;
        s.weight = (combined.pdf > 1e-7) ? (combined.f * cosTheta / combined.pdf) : float3(0.0);
        return s;
    }

    public float3 directionalAlbedo(float NdotV) {
        float3 E_top = clamp(top.directionalAlbedo(NdotV), float3(0.0), float3(1.0));
        float3 E_bot = clamp(bottom.directionalAlbedo(NdotV), float3(0.0), float3(1.0));
        return E_top + (1.0 - E_top) * transmittanceTint * E_bot;
    }

    public float3 emission() {
        return top.emission() + bottom.emission();
    }
};

// Horizontal linear mixture of two slabs (e.g. material blending, mask transitions).
public struct HorizontalMix<SlabA : ISlab, SlabB : ISlab> : ISlab {
    public SlabA slabA;
    public SlabB slabB;
    public float mixFactor; // 0 = 100% A, 1 = 100% B

    public BsdfEval eval(float3 wo, float3 wi, float3 N, float3 T, float3 B) {
        float w = clamp(mixFactor, 0.0, 1.0);
        BsdfEval a = slabA.eval(wo, wi, N, T, B);
        BsdfEval b = slabB.eval(wo, wi, N, T, B);
        BsdfEval res;
        res.f = lerp(a.f, b.f, w);
        res.pdf = lerp(a.pdf, b.pdf, w);
        res.fDiffuse = lerp(a.fDiffuse, b.fDiffuse, w);
        return res;
    }

    public BsdfSample sample(float3 wo, float3 N, float3 T, float3 B, float2 u, float uLobe) {
        float w = clamp(mixFactor, 0.0, 1.0);
        BsdfSample s;
        bool fromA = (uLobe < (1.0 - w));
        if (fromA) {
            s = slabA.sample(wo, N, T, B, u, uLobe / max(1.0 - w, 1e-5));
        } else {
            s = slabB.sample(wo, N, T, B, u, (uLobe - (1.0 - w)) / max(w, 1e-5));
        }
        if (s.isDelta) {
            // weight_mix = (w_sel * f_delta) / (p_sel * p_lobe) with p_sel == w_sel
            s.pdf *= fromA ? (1.0 - w) : w;
            return s;
        }
        BsdfEval combined = eval(wo, s.wi, N, T, B);
        float cosTheta = abs(dot(N, s.wi));
        s.pdf = combined.pdf;
        s.weight = (combined.pdf > 1e-7) ? (combined.f * cosTheta / combined.pdf) : float3(0.0);
        return s;
    }

    public float3 directionalAlbedo(float NdotV) {
        return lerp(slabA.directionalAlbedo(NdotV), slabB.directionalAlbedo(NdotV),
                    clamp(mixFactor, 0.0, 1.0));
    }

    public float3 emission() {
        return lerp(slabA.emission(), slabB.emission(), clamp(mixFactor, 0.0, 1.0));
    }
};
