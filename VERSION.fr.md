# Historique des versions de Cyveyl

[English](VERSION.md)

## Distribution actuelle

La version **1.0.0** est distribuée sous forme de sources avec export CMake complet (`find_package(Cyveyl CONFIG REQUIRED)`), sandbox interactif/hors écran, exemples d'intégration (incluant le projet consommateur externe indépendant `examples/ExternalExtensionPlugin`) et **15 suites de tests CTest automatisées**. Le manuel local anglais/français est fourni dans `Documentation/Documentation.html` (généré avec CyDoc **0.2.0**).

### Périmètre & notes

- Le sandbox interactif utilise Win32 sous Windows x64 ; les compilations portables hors écran et Android ARM64 (bibliothèques) sont fournies via presets/toolchains. Aucun backend Metal ou DirectX n'est inclus (l'isolation RHI maintient `include/cyveyl/` strictement sans Vulkan).
- Les modes ray-tracés requièrent `VK_KHR_ray_query` et `VK_KHR_acceleration_structure` (repli automatique propre vers `RasterPure`) ; Mesh Shaders, RT Pipeline, CLAS, OMM, SER, VRS, `VK_EXT_descriptor_buffer` (capacité sondée, non activée) et `VK_NV_device_diagnostic_checkpoints` sont sondés dynamiquement.
- Les toolchains externes `Cyprisme` et `Slang` doivent être installées avant une compilation hors ligne (zéro téléchargement pendant le configure CMake).

Utilisez le [suivi des problèmes](https://github.com/MrMybal/Cyveyl/issues) pour les signalements.

## 1.0.0 — Cœur de Rendu Production Complet & Architecture d'Extensions Externes

- **Architecture d'extensions RenderGraph externes** : `IRenderExtension` (7 `RenderStage` ordonnés : `FrameUpload`, `PreCullCompute`, `GeometryOpaque`, `PreRayTrace`, `TransparentAndVolumetric`, `DebugOverlay`, `UiOverlay`), `FrameBlackboard` (handles RenderGraph Sync2 + caméra LWC + TLAS + accès contrôlé `Device`/`BindlessHeap`/`ShaderSystem`), export CMake `Cyveyl_SHADERS_DIR` et `Cyveyl_SLANG_INCLUDE_DIRS`, validé par `cyveyl_extension_hook_regression` et le consommateur CMake externe `examples/ExternalExtensionPlugin`.
- **VR Stéréo, Réflexions, Post-Process Cinématique & Performances Bas Niveau** :
  - Rendu Stéréo VR monopasse (`VK_KHR_multiview` + VRS dynamique `VK_KHR_fragment_shading_rate` via `Renderer::renderStereoFrame`).
  - **Hi-Z Screen-Space Reflections (SSR)** hiérarchiques et **GPU Texture Streaming Mip-Feedback** (`MipFeedback.slang` → `TextureManager::processMipFeedbackFrame`, branché via `Renderer::setTextureManager`).
  - **Auto-Exposure par histogramme 256 bins** (troncature 5 %–95 %), **Volumetric Light Shafts / God Rays**, **FXAA 3.11 + Chromatic Aberration + Vignette + Film Grain**, et **capture native LDR (`.bmp`/`.ppm`) & HDR linéaire (`.hdr`)**.
  - **Two-Pass Hi-Z Occlusion Culling exact intra-frame** (zéro popping), **enregistrement multi-thread des CommandLists par batch**, **GPU Crash Breadcrumbs / `VK_NV_device_diagnostic_checkpoints`**.
- **Order-Independent Transparency (WBOIT)** : transparence pondérée McGuire & Bavoil (2013) avec `independentBlend` par attachment (`BlendMode::WboitRevealage`) en Modes 1 & 2 (`cyveyl_wboit_regression`).
- **Next-Gen RT, Instancing & Hooks Intégrés (v0.6)** : GPU Indirect Instancing massif (100k+), Virtual Shadow Maps (VSM) paginées, Area Lights LTC analytiques, sondes DDGI ray-tracées, Hardware `VK_KHR_ray_tracing_pipeline` + Hardware SER, et hooks concrets `SpatialTemporalUpscalerHook` & `JointBilateralDenoiserHook`.
- **Pipelining, IBL, Clustered Lights & Effets Cinématiques (v0.5)** : 3 Frames-in-Flight CPU/GPU, HDRI `.hdr` + préfiltrage GPU IBL, Clustered Light Culling 3D (16×9×24) + atlas d'ombres spots 2×2, OBB Decals, DoF physique, Motion Blur et LUT 3D `.cube`.
- **Streaming Asynchrone, AsyncCompute & Robustesse (v0.4)** : streaming 100 % asynchrone sur file Transfer dédiée (zéro `waitIdle()`), chevauchement AsyncCompute via Timeline Semaphores, `VkPipelineCache` sur disque, redimensionnement swapchain & gestion `VK_ERROR_DEVICE_LOST`.
- **Matériaux Avancés, CLAS/OMM & Volumétrie (v0.3)** : Hardware CLAS & OMM, verre Beer-Lambert, SSS, Screen-Space Refraction, CSM 4 cascades, Froxel Volumetric Fog et nuages volumétriques.

## 0.1.0 — Socle Architectural & Pipeline 4 Modes Initial (Jalons 0 à 6)

- RHI Vulkan 1.3/1.4 isolée (`volk`, VMA, Vulkan-Headers vendored), RenderGraph déclaratif, Visibility Buffer `Cyprisme::Runtime`, OpenPBR + Slabs Slang (White Furnace Test `< 1 %`), modes Hybride & PT Offline, Wavefront RT-PT + ReSTIR DI/GI + SVGF, streaming DAG + skinning GPU/refit BLAS + LWC Multi-Échelle `10^8 km`, sandbox, exemples et chaîne Android ARM64.
