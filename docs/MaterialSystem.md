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

## 4. Bindless PBR Texture Pipeline & Mip Streaming (`TextureManager`, `MaterialSampling.slang`)
- **Unified Texture Resolution**: `shaders/cyveyl/material/MaterialSampling.slang` (`resolveMaterialTextures`) samples bindless albedo (sRGB + alpha), tangent-space normal maps (Z reconstructed so RGBA8, BC7, and 2-channel BC5 work identically), packed ORM (`R = AO`, `G = Roughness`, `B = Metallic`, and with `MaterialBuilder::specularInOrmAlpha` `A = specular weight`), and emissive maps identically across **all 4 render modes** (`VisibilityResolve`, `HybridLighting`, `WavefrontPrimary`/`WavefrontTrace`/`RestirDi`/`RestirGi`, and `OfflinePathTracer`).
- **Alpha-Masked Cutout Parity**: `SurfaceFlags::AlphaMasked` evaluates bindless texture alpha against `GpuMaterial::alphaCutoff` during Visibility Buffer fragment shading (`fsVisBuffer`/`fsVisBufferMesh`), inline ray tracing (`RayQueryCommon.slang` `traceShadowRay`/`traceClosestHit`) and the raster shadow maps (`fsShadowDepthTested`, `fsVsmShadowDepth`).
- **GPU Formats & Native KTX2 v2.0**: `TextureManager` supports `RGBA8_UNORM`, `RGBA8_SRGB`, `BC5_UNORM`, `BC7_UNORM`, `BC7_SRGB`, `ASTC_4x4_UNORM`, and `ASTC_4x4_SRGB`, automatic box-filter mip generation, and zero-dependency KTX2 v2.0 container parsing/writing.
- **Strict-Budget LRU Mip Streaming**: Streamable textures pin their coarse tail mips (`pinnedTailMaxExtent`) permanently so bindless handles stay valid while high-resolution mips are dynamically promoted/evicted within `MipStreamingConfig::budgetBytes`.

## 5. Refractive Glass (Beer-Lambert), Subsurface Scattering & Hardware OMM (`v0.3`)
- **Refractive Dielectric & Beer-Lambert Absorption (`OpenPbrBsdf.slang`)**: Path Tracing (`OfflinePathTracer.slang`, `WavefrontPrimary.slang`, `WavefrontTrace.slang`, `HybridLighting.slang`) tracks interior medium state across transmissive bounces, samples Snell microfacet refraction with exact total internal reflection (TIR), and applies physical Beer-Lambert volume attenuation $\exp(-\sigma_a \cdot t)$ controlled by `MaterialBuilder::transmission(weight, ior, color, absorptionDistance)`.
- **Subsurface Scattering (SSS)**: `MaterialBuilder::subsurface(weight, radius, r, g, b)` adds physical diffuse subsurface wrap and chromatic scatter tint in `OpenPbrSlab::evalSubsurfaceDiffuse` across Raster, Hybrid, and Path Tracing.
- **Ordered Translucency & Screen-Space Refraction (`ScreenSpaceRefraction.slang`)**: In `RasterPure`, opaque geometry renders first into the Visibility Buffer, followed by `VisibilityBuffer_Translucent` (depth-tested against opaque depth without depth writes). `ScreenSpaceRefraction` then refracts the resolved opaque HDR buffer using Snell's law, roughness-scaled 5-tap blur, Beer-Lambert tinting, and Schlick Fresnel reflections.
- **Hardware Opacity Micromaps (`VK_EXT_opacity_micromap`)**: Alpha-tested foliage cooked with `cyprisme::buildOpacityMicromaps` (`cyprisme::OmmData`) builds native `VkMicromapEXT` acceleration structures via `cyprisme::buildOmmBuildDesc` and attaches them to BLAS triangles for hardware alpha-cutout ray traversal.
- **Opacity in the raster modes**: `MaterialBuilder::opacity(a)` mixes the surface, lit like an opaque one (shadows and ambient included), with what is behind it. In a shadow map a translucent surface shadows where `opacity * (1 - transmission)` is at least one half: glass casts no shadow.
