# Cyveyl Material System (`OpenPBR` + Slang Slabs)

Cyveyl enforces a **Single Source of Truth** for shading: Pure Raster (`VisibilityResolve.slang`), Hybrid (`HybridLighting.slang`), Real-Time Wavefront Path Tracing (`WavefrontPrimary.slang`, `RestirDi.slang`, `WavefrontTrace.slang`, `RestirGi.slang`), and Offline Ground-Truth Path Tracing (`OfflinePathTracer.slang`) all evaluate the exact same Slang `OpenPbrSlab` BSDF.

## 1. Composable Slab Interfaces (`SlabInterface.slang`)
- `ISlab` defines `eval(wo, wi, N, T, B)`, `sample(wo, N, T, B, u, uLobe)`, `directionalAlbedo(NdotV)`, and `emission()`.
- Zero-cost compile-time combinators:
  - `VerticalLayer<Top, Bottom>` for energy-conserving vertical coating/dielectric layering.
  - `HorizontalMix<A, B>` for metallic/dielectric blending or layered surface masks.

## 2. `OpenPbrSlab` (`OpenPbrBsdf.slang`)
- **GGX Microfacet & Anisotropy**: Heitz (2018) VNDF importance sampling + height-correlated Smith `G2`.
- **Exact Multi-Scatter Energy Conservation**: Precomputed 16×16 `kGgxE` + Schlick `kGgxE5` directional albedo LUTs with Kulla-Conty / Turquin reciprocal compensation.
- **EON Rough Diffuse**: Energy-Preserving Oren-Nayar polynomial albedo & multi-scatter diffuse lobe.
- **Conductor F82-Tint**: Physically-based grazing edge tint (`baseColor` + `specularColor`) with exact average Fresnel compensation.
- **Coat, Thin-Film Iridescence & Fuzz**: Reciprocal clearcoat attenuation (`coatWeight`, `coatRoughness`, `coatIor`), Airy thin-film interference (`thinFilmThicknessNm`, `thinFilmIor`), and Charlie/Ashikhmin sheen (`fuzzWeight`, `fuzzRoughness`).

## 3. White Furnace Verification (`MaterialBsdfRegression.cpp`)
Every build verifies hemispherical energy conservation under a uniform white furnace (`L_i = 1`):
- Dielectric (roughness `0.08`–`0.95`): **0.027% – 0.187%** error
- EON Rough Diffuse: **0.548%** error
- Conductor F82-Tint (roughness `0.08`–`0.95` + grazing `NdotV = 0.25`): **0.015% – 0.786%** error
- Coated Dielectric: **0.114%** error
All `OpenPbrSlab` material configurations conserve energy well within **`< 1%`** tolerance.
