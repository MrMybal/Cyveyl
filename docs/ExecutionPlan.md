# Cyveyl — Plan d'Architecture & Spécification Complète

> **Document de référence & brief d'implémentation** destiné à guider le développement complet de **Cyveyl** dans son dépôt dédié, aligné sur les standards d'ingénierie de **`CyDSP`** et **`Cyprisme`**.
>
> **Note de séquencement** : `Cyveyl` consomme **`Cyprisme::Runtime`** comme source unique de géométrie (Meshlets, Cluster DAG, streams quantifiés, skeletal, descripteurs RT). Attendre que **`Cyprisme`** atteigne au minimum son **Jalon 2** (Meshlets + `.cyprisme` + structs partagées Slang) avant d'intégrer le pipeline géométrique — les Jalons 0 et 1 de `Cyveyl` (RHI Vulkan, Slang, Render Graph) peuvent toutefois être préparés indépendamment si souhaité.

---

## 1. Vision & Positionnement dans l'écosystème Cyngine

**Cyveyl** est un moteur de rendu **C++20 standalone (licence MIT)** basé sur **Vulkan 1.3 / 1.4** et **Slang**, combinant **Rasterisation moderne**, **Rendu Hybride** et **Path Tracing temps réel / offline** dans une architecture unifiée.

* **Dépendances strictes** :
  * Dépend de **`Cyprisme::Runtime`** (géométrie virtualisée, meshlets, LWC, descripteurs RT).
  * **Zéro dépendance** envers `Cyphys`, `Cyngine`, Unreal ou une librairie d'UI spécifique (supporte rendu vers Swapchain **ou** vers texture offscreen injectable dans `CyGameSDK`, `CyUI`, `Cy3DView`, `CyVR_UI` / OpenXR).
* **Architecture unifiée à 3 modes scalables** :
  1. **Raster Pur** *(Visibility Buffer / Deferred PBR)* : tourne sur tous les GPU Vulkan sans RT cores (vieux PC, laptops, Android milieu de gamme, macOS via MoltenVK, VR 90–120 Hz).
  2. **Hybride** *(Visibility Buffer Raster + `VK_KHR_ray_query`)* : ombres douces, réflexions et GI ray-tracées sélectives.
  3. **Path Tracing** *(Temps réel Wavefront + ReSTIR + SVGF/NRD, ou Progressif Offline qualité cinéma / Ground Truth)*.
* **Matériaux nouvelle génération** : modèle physique **OpenPBR Surface** conservatif en énergie + composition modulaire en **Slabs Slang** (façon *Unreal Substrate*), partagé à l'identique entre Raster, Hybride et Path Tracing.
* **Grands mondes (LWC — millions de km)** : *Camera-Relative Rendering* (`double` → `float` relatif caméra), **Reversed-Z** et rendu **Multi-Échelle** (couche proche 1:1 + couche planétaire/orbitale).

---

## 2. Standards d'ingénierie (alignés sur `CyDSP` & `Cyprisme`)

* **Langage & Build** : CMake **3.24+**, **C++20**, bibliothèques statiques portables exportées via `find_package(Cyveyl CONFIG REQUIRED)`.
* **Plateformes cibles** :
  * **Natif Full Vulkan 1.3/1.4** : Windows x64, Linux x64, Android ARM64.
  * **Isolation RHI** : tout le code Vulkan est strictement confiné dans `src/rhi/vulkan/` derrière une interface `rhi/` fine + un **Render Graph** déclaratif, afin d'ajouter ultérieurement un backend **Metal** (macOS/iOS) ou **DX12** (Xbox) sans réécrire ni les shaders Slang ni les passes de rendu.
* **Shaders 100 % Slang** :
  * Compilation offline via `slangc` → SPIR-V intégrée au build CMake.
  * Hot-reload optionnel au runtime via `libslang` + réflexion automatique des push constants / bindings.
  * Import direct de `shaders/cyprisme/CyprismeShared.slang` (aucune duplication des structs GPU de géométrie).
* **Dépendances tierces** :
  * Zéro téléchargement pendant le configure CMake (`third_party/` vendored + `third_party/manifest.json` + `third_party/licenses/` + `docs/Licensing.md`).
  * Dépendances cœur (MIT/Apache-2.0) : **`volk`** (loader dynamique Vulkan), **`VulkanMemoryAllocator (VMA)`**, **`Vulkan-Headers`**.
  * SDK externes détectés proprement (jamais requis pour compiler le cœur) : **Vulkan SDK / Slang**, hooks optionnels **NRD**, **DLSS / FSR / XeSS**, **Intel OIDN**.
* **Validation & Qualité** :
  * Validation Layers Vulkan activables (`CYVEYL_ENABLE_VALIDATION`) — **0 erreur / 0 warning** toléré.
  * Tests opt-in (`CYVEYL_BUILD_TESTS`, `CYVEYL_BUILD_MEASUREMENTS`) : tests `Contracts` (sans GPU), tests `Headless` GPU (rendu offscreen + vérification d'images de référence / métriques PSNR), benchmarks GPU timestamps.
* **Licence** : MIT, Copyright © 2026 MrMybal CyberAlien.

---

## 3. Contrat d'Interface avec `Cyprisme`

`Cyveyl` ne définit **aucun** format de maillage concurrent :
* Consomme `find_package(Cyprisme CONFIG REQUIRED)` → `Cyprisme::Runtime`.
* Consomme les headers partagés `cyprisme/shared/*.h` et `shaders/cyprisme/CyprismeShared.slang` (`GpuMeshlet`, `GpuClusterGroup`, `GpuDagNode`, `GpuPositionQuantized`, `GpuVertexAttribQuantized`, `GpuSkinWeights`, `GpuMeshletSkinInfo`).
* Consomme `cyprisme::PageStreamer` pour streamer les pages DAG compressées vers des pools VRAM bindless.
* Consomme `cyprisme::rt::BlasBuildDesc`, `ClusterGroupBlasDesc`, `ClusterAccelerationDesc` (CLAS) et `DynamicBlasRefitDesc` pour piloter la construction et le refit des structures d'accélération Vulkan.
* Utilise `cyskalyr::DVec3` / `SectorCoord` / `toCameraRelative` (CySkalyr) pour garantir la cohérence LWC entre géométrie, rendu et physique ; repère et unité de Cyngine (+X avant, +Y droite, +Z haut, main gauche, centimètres), voir `docs/CyngineFrameMigration.md`.

---

## 4. Architecture des Cibles CMake & Arborescence

### 4.1 Cibles exportées
| Cible CMake | Rôle | Dépendances |
| --- | --- | --- |
| `Cyveyl::Rhi` | Abstraction RHI + backend Vulkan 1.3/1.4 (`volk`, `VMA`, Bindless, BDA, Dynamic Rendering, RT/CLAS, Async Compute/Transfer). | `volk`, `VMA`, `Vulkan-Headers` |
| `Cyveyl::RenderGraph` | Frame Graph déclaratif (dépendances ressources, barrières auto Sync2, aliasing VRAM transitoire, GPU profiler timestamps). | `Cyveyl::Rhi` |
| `Cyveyl::Core` | Scène GPU-driven, streaming `Cyprisme`, matériaux OpenPBR/Slabs, passes Raster / Hybride / Path Tracing, SVGF, post-process AgX, LWC Multi-Scale. | `Cyveyl::RenderGraph`, `Cyprisme::Runtime` |
| `Cyveyl::Cyveyl` | Cible principale complète prête à l'emploi. | `Cyveyl::Core` |
| `cyveyl_sandbox` *(opt-in)* | Exécutable autonome minimal (fenêtre + caméra libre + switching instantané Raster / Hybride / Path Tracing / Debug Meshlets). | `Cyveyl::Cyveyl` |

### 4.2 Arborescence du dépôt
```text
Cyveyl/
├── CMakeLists.txt
├── CMakePresets.json
├── LICENSE
├── README.md
├── README.fr.md
├── VERSION.md
├── .clang-format
├── .gitignore
├── cmake/
│   ├── CyveylConfig.cmake.in
│   ├── SlangShaders.cmake             # Compilation .slang -> .spv + dépendances incrémentales
│   └── toolchains/
├── docs/
│   ├── Architecture.md
│   ├── RenderGraph.md
│   ├── MaterialSystem.md              # Spécification OpenPBR + Slabs (Substrate-style)
│   ├── PathTracingPipeline.md         # Wavefront PT, ReSTIR DI/GI, SVGF, CLAS
│   ├── LargeWorlds.md                 # LWC, Camera-Relative, Multi-Scale, Reversed-Z
│   ├── Licensing.md
│   └── Validation.md
├── include/
│   └── cyveyl/
│       ├── Cyveyl.h                   # Umbrella header
│       ├── core/
│       │   ├── Status.h
│       │   ├── Types.h
│       │   └── Version.h
│       ├── rhi/
│       │   ├── Device.h               # Capacités matérielles (RT, MeshShaders, SER, CLAS)
│       │   ├── CommandList.h
│       │   ├── Resources.h            # Buffer, Texture, Sampler, AccelerationStructure handles
│       │   ├── BindlessHeap.h         # Tableaux bindless + Buffer Device Address
│       │   └── Swapchain.h            # Optionnel (rendu offscreen headless supporté nativement)
│       ├── graph/
│       │   ├── RenderGraph.h          # Compilation graphe, barrières Sync2, aliasing VRAM
│       │   └── GpuProfiler.h          # Timestamps GPU (export compatible CyInsights/CyGPUInspector)
│       ├── shader/
│       │   └── ShaderSystem.h         # Chargement SPIR-V + Hot-Reload Slang optionnel
│       ├── scene/
│       │   ├── Camera.h               # Position LWC (DVec3), Reversed-Z, jitter TAA/PT, frustum
│       │   ├── GpuScene.h             # Instances, transforms camera-relative, streaming Cyprisme
│       │   ├── Lights.h               # Ponctuelles, directionnelles, émissifs, envmap/sky
│       │   └── Material.h             # OpenPBRParams + descripteurs Slabs / Layered materials
│       ├── renderer/
│       │   ├── RenderSettings.h       # Mode (Raster / Hybrid / PathTraceRealtime / PathTraceOffline)
│       │   ├── Renderer.h             # Façade principale renderFrame(scene, camera, target)
│       │   ├── DenoiserHook.h         # Interface débruiteur (SVGF natif, NRD, OIDN)
│       │   └── UpscalerHook.h         # Interface upscaler (TAA natif, DLSS-RR, FSR, XeSS)
│       └── debug/
│           └── DebugViews.h           # Vues Meshlets, niveaux DAG, normal cones, variance, albedos
├── shaders/
│   └── cyveyl/
│       ├── common/
│       │   ├── Bindless.slang
│       │   ├── Camera.slang           # Reversed-Z, camera-relative, motion vectors
│       │   ├── Sampling.slang         # PCG/Sobol/BlueNoise, MIS, VNDF GGX
│       │   └── SceneData.slang        # Importe CyprismeShared.slang
│       ├── geometry/
│       │   ├── ClusterCull.slang      # Frustum + Normal Cone + Hi-Z occlusion culling
│       │   ├── DagCutGpu.slang        # Sélection de coupe DAG sur GPU
│       │   ├── SkinningAndRefit.slang # Compute skinning + recalcul bounds meshlets
│       │   └── VisibilityBuffer.slang # Rasterisation Meshlets (Mesh Shader & Compute/Indirect)
│       ├── material/
│       │   ├── SlabInterface.slang    # interface ISlab, VerticalLayer<Top,Bottom>, HorizontalMix
│       │   ├── OpenPbrBsdf.slang      # Base (EON/F82/SSS/Glass), GGX multi-scatter, Coat, Fuzz
│       │   └── MaterialEval.slang     # Décodage Visibility Buffer / HitInfo -> BSDF
│       ├── raster/
│       │   ├── VisibilityResolve.slang
│       │   ├── Shadows.slang          # CSM / Virtual Shadow Maps
│       │   ├── Gtao.slang
│       │   └── LightingDeferred.slang
│       ├── pathtracing/
│       │   ├── RayQueryCommon.slang   # Helpers VK_KHR_ray_query + alpha-test transparent
│       │   ├── WavefrontPrimary.slang # Conversion Visibility Buffer -> rayons initiaux
│       │   ├── WavefrontTrace.slang   # Traversal + tri/compaction par matériau (+ SER optionnel)
│       │   ├── RestirDi.slang         # ReSTIR Direct Illumination (réservoirs spatio-temporels)
│       │   ├── RestirGi.slang         # ReSTIR Global Illumination / multi-rebonds
│       │   └── OfflinePathTracer.slang# Accumulation progressive sans biais (Ground Truth)
│       ├── denoise/
│       │   └── Svfg.slang             # Reprojection temporelle + moments/variance + À-Trous
│       ├── atmosphere/
│       │   └── SkyAndMultiScale.slang # Atmosphère physique + composition couche spatiale LWC
│       └── postprocess/
│           ├── AutoExposure.slang
│           ├── Bloom.slang
│           ├── Taa.slang
│           └── ToneMapAgX.slang       # AgX + ACES optionnel
├── src/
│   ├── rhi/vulkan/
│   ├── graph/
│   ├── shader/
│   ├── scene/
│   ├── renderer/
│   └── debug/
├── sandbox/
├── examples/
│   ├── HeadlessPathTrace.cpp
│   ├── CyGameSdkViewportIntegration.cpp
│   └── MultiScalePlanetScene.cpp
├── tests/
│   ├── Contracts.cpp                  # Structs, RenderGraph logique, ABI sans GPU requis
│   ├── RhiHeadlessRegression.cpp      # Vulkan headless, 0 validation errors, BDA/Bindless
│   ├── MaterialBsdfRegression.cpp     # Conservation d'énergie OpenPBR (furnace test white-room!)
│   ├── RasterVsPathTraceRegression.cpp# Comparaison visuelle Raster / Hybride / PathTrace
│   └── Measurements.cpp               # Benchmarks GPU timestamps (cull, trace, ReSTIR, SVGF)
├── scripts/
│   ├── build.py
│   ├── validate.py
│   └── build_android.py
└── third_party/
    ├── manifest.json
    ├── licenses/
    ├── volk/
    ├── vma/
    └── vulkan-headers/
```

---

## 5. Spécifications Techniques Clés

### 5.1 RHI Vulkan 1.3 / 1.4 Moderne & Capacités Optionnelles
* **Socle requis (Vulkan 1.3+)** : `Dynamic Rendering`, `Synchronization2`, `Timeline Semaphores`, `Buffer Device Address`, `Descriptor Indexing` (Bindless), `Scalar Block Layout`, `16-bit/8-bit Storage`.
* **Détection dynamique des capacités GPU (`DeviceCapabilities`)** :
  * `hasRayQuery` (`VK_KHR_ray_query` + `VK_KHR_acceleration_structure`) → active modes Hybride & Path Tracing.
  * `hasMeshShaders` (`VK_EXT_mesh_shader`) → chemin Mesh Shaders pour le Visibility Buffer (sinon fallback automatique Compute Culling + `vkCmdDrawIndexedIndirectCount` sur les mêmes meshlets !).
  * `hasClusterAccelerationStructure` (`VK_NV_cluster_acceleration_structure`) → chemin **CLAS / Mega Geometry** sur le DAG `Cyprisme` (sinon BLAS par LOD / par groupe de clusters).
  * `hasShaderExecutionReordering` (`VK_NV_ray_tracing_invocation_reorder`) → active SER pour réduire la divergence en Path Tracing.
  * `hasDescriptorBuffer` (`VK_EXT_descriptor_buffer`) → chemin bindless ultra-rapide si disponible.

### 5.2 Render Graph (Frame Graph)
* Chaque passe déclare ses lectures/écritures de ressources (buffers, textures, TLAS) et sa file (`Graphics`, `AsyncCompute`, `Transfer`).
* Le compilateur de graphe calcule automatiquement :
  * Le **culling des passes inutilisées** (ex. en mode Raster Pur, aucune passe RT/ReSTIR/SVGF n'est compilée ni exécutée).
  * Les **barrières Vulkan Sync2 minimales** et changements de layouts d'images.
  * L'**aliasing mémoire VRAM** des textures transitoires (G-Buffer, réservoirs, buffers temporaires de débruitage) via VMA.
  * Les **timestamps GPU** par passe (facilement consommables par `CyInsights` / `CyGPUInspector`).

### 5.3 Système de Matériaux : `OpenPBR` + Architecture en Slabs (style *Unreal Substrate*)
* **Un seul BSDF physique** évalué en Raster, Hybride et Path Tracing :
  * **Base** : Diffuse EON/Oren-Nayar, Métal avec profil **F82-tint**, Subsurface Scattering (SSS), Transmission/Verre diélectrique avec absorption Beer-Lambert.
  * **Specular** : GGX **multi-scattering** (conservation d'énergie validée par *White Furnace Test* dans `MaterialBsdfRegression.cpp`), Anisotropie, **Thin-Film / Iridescence**.
  * **Coat** : Vernis/eau/glace teinté avec rugosité, IOR et **normal map indépendante**.
  * **Fuzz** : Velours / tissus / poussière en surface.
  * **Émission** : Radiance physique alimentant directement les listes de lumières de ReSTIR DI.
* **Composition en Slabs Slang (Substrate-style)** :
  * `interface ISlab` + combinateurs génériques Slang `VerticalLayer<TopSlab, BottomSlab>` (atténuation physique par transmittance de Fresnel de la couche supérieure) et `HorizontalMix<SlabA, SlabB>`.
  * Spécialisation à la compilation par Slang → zéro surcharge virtuelle sur GPU, et prêt pour un futur éditeur nodal dans `CyGameSDK` / `CyUI`.

### 5.4 Pipeline des 3 Modes de Rendu

| Étape | Mode 1 : Raster Pur | Mode 2 : Hybride | Mode 3 : Path Tracing |
| --- | --- | --- | --- |
| **Géométrie primaire** | Visibility Buffer (`Cyprisme` Meshlets/DAG + Hi-Z/Cone Cull) | Visibility Buffer (`Cyprisme` Meshlets/DAG + Hi-Z/Cone Cull) | Visibility Buffer (temps réel) ou Rayons primaires RT (offline / SER) |
| **Structures RT** | Aucune (0 coût VRAM RT) | TLAS + BLAS (LOD / Cluster Groups / CLAS) | TLAS + BLAS (LOD / Cluster Groups / CLAS) |
| **Éclairage Direct** | Shadows (CSM/VSM) + OpenPBR analytique | Ray-traced soft shadows (`rayQuery`) ou ReSTIR DI | **ReSTIR DI** (NEE + MIS, millions d'émissifs) |
| **Éclairage Indirect (GI / Réflexions)** | GTAO + IBL/Probes + SSR | Réflexions & GI `rayQuery` sélectives | **Wavefront Path Tracing** + **ReSTIR GI** (multi-rebonds) |
| **Débruitage / Reconstruction** | TAA / Upscaler | SVGF léger (ombres/réflexions) + TAA | **SVGF / A-SVGF** natif (ou **NRD / DLSS-RR / OIDN**) |
| **Post-Process** | Auto-Exposure + Bloom + **AgX** | Auto-Exposure + Bloom + **AgX** | Auto-Exposure + Bloom + **AgX** |

### 5.5 Grands Mondes (LWC) & Rendu Multi-Échelle
* **Camera-Relative Rendering** : la caméra GPU est toujours à `(0, 0, 0)`. Toutes les matrices d'instances envoyées aux buffers GPU et au TLAS sont calculées sur CPU en `double` (position monde − position caméra, `cyskalyr::toCameraRelative`) puis converties en `float`.
* **Reversed-Z** (`near = 1.0`, `far = 0.0` avec projection infinie) sur toutes les passes raster et le Hi-Z.
* **Rendu Multi-Échelle** :
  1. **Couche Spatiale / Planétaire** *(50 km → millions de km)* : rendu des planètes, anneaux, étoiles et atmosphères volumétriques physiques (Hillaire sky-atmosphere) à échelle réduite (ex. `1:10 000`) ou analytique.
  2. **Couche Locale** *(0 m → ~50 km)* : rendu 1:1 complet (Raster / Hybride / Path Tracing) composé par-dessus avec transition sans couture de l'éclairage solaire/atmosphérique.

### 5.6 Points d'Extension Externes (`IRenderExtension` & `FrameBlackboard`)
Afin de conserver le cœur de **Cyveyl** strictement agnostique (aucun code VFX, Terrain, HUD, Debug Draw ou décompression spécifique dans `Cyveyl::Core`), Cyveyl expose un contrat d'extension RenderGraph dédié dans `include/cyveyl/renderer/RenderExtension.h` et `include/cyveyl/renderer/FrameBlackboard.h` :
* **Un seul `Device` Vulkan partagé** : les modules externes (`VFX / Particules / Fluides`, `Terrain procédural`, `HUD In-Game`, `Debug Draw Cyphys / CyPhonyr`, `décompression GPU CyFold`, `CyUI / ImGui`) s'enregistrent via `Renderer::registerExtension(...)` / `unregisterExtension(...)` avec priorité d'exécution par étape (`ExtensionStagePriorities`).
* **`RenderStage` ordonnés dans le RenderGraph** (s'y ajoutent `PostReconstruction` depuis 2.3 et `OpaqueLighting` depuis 2.6, voir `RenderExtension.h`) :
  1. `FrameUpload` : décompression GPU Compute (ex. `CyFold` → VRAM) et uploads asynchrones avant rendu.
  2. `PreCullCompute` : simulation particules/fluides GPU, génération Compute de meshlets terrain (avec accès au `hiZPyramid` N-1).
  3. `GeometryOpaque` : injection d'instances/meshlets opaques dans le Visibility Buffer et le depth buffer Reversed-Z.
  4. `PreRayTrace` : enregistrement/refit optionnel de géométries ou volumes dynamiques dans le TLAS avant les passes RT (pour que le Path Tracing éclaire et reflète les VFX).
  5. `TransparentAndVolumetric` : sprites, ribbons, fumée/feu volumétrique rendus sur `hdrColorTarget` (avec `depthBuffer` Reversed-Z, `hiZPyramid`, `motionVectors`, `tlasHandle`) avant le post-processing.
  6. `DebugOverlay` : lignes et primitives debug (`Cyphys` / `CyPhonyr`, avec ou sans depth test) rendues avant le Tone Mapping AgX.
  7. `UiOverlay` : HUD In-Game et viewport `CyUI`/ImGui rendus après le Tone Mapping AgX sur `ldrOutputTarget`.
* **`FrameBlackboard` & Barrières Sync2 automatiques** : expose les handles `RenderGraph` (`depthBuffer`, `hiZPyramid`, `visibilityBuffer`, `motionVectors`, `gbufferNormals`, `hdrColorTarget`, `ldrOutputTarget`), `tlasHandle` + `tlasBindlessIndex` (`VK_KHR_ray_query`), `cameraUniforms` (LWC `double`, matrices camera-relative, frustum, jitter, `deltaTime`, `frameIndex`, BDA `GpuCameraData*`), ainsi que l'accès contrôlé au `Device`, `BindlessHeap` et `ShaderSystem` partagés.
* **Shaders Slang réutilisables sans duplication** : `CyveylConfig.cmake` exporte `Cyveyl::Rhi`, `Cyveyl::RenderGraph`, `Cyveyl::Core`, `Cyveyl::Cyveyl`, `Cyveyl_SHADERS_DIR` et `Cyveyl_SLANG_INCLUDE_DIRS` afin que les modules externes puissent importer directement `Bindless`, `Camera` et `OpenPbrBsdf`.
* **Validation** : `tests/ExtensionHookRegression.cpp` (`cyveyl_extension_hook_regression`) vérifie le cycle de vie, les priorités par stage, la compilation automatique des barrières Sync2 entre `PreCullCompute` et `TransparentAndVolumetric` (`depthBuffer` + `hdrColorTarget`), l'exposition du TLAS en mode Hybride, avec **0 erreur Vulkan Validation Layers**.

---

## 6. Feuille de Route par Jalons (Exécution Séquentielle)

### Jalon 0 — Socle RHI Vulkan 1.3/1.4, Slang & Render Graph *(indépendant de `Cyprisme`)*
* [x] Initialiser le dépôt (`LICENSE` MIT, `CMakeLists.txt`, `CMakePresets.json`, `third_party/` : `volk`, `VMA`, `Vulkan-Headers` + notices).
* [x] Implémenter `rhi/vulkan/` (Instance, Device + détection capacités RT/MeshShaders/CLAS/SER, Queues Graphics/Compute/Transfer, VMA, BindlessHeap, BDA, Dynamic Rendering, Swapchain + mode Headless offscreen).
* [x] Implémenter `cmake/SlangShaders.cmake` + `shader/ShaderSystem.h` (compilation `slangc` + hot-reload `libslang` optionnel).
* [x] Implémenter `graph/RenderGraph.h` (barrières Sync2 auto, aliasing mémoire, `GpuProfiler` timestamps).
* **Validation** : `Contracts.cpp` + `RhiHeadlessRegression.cpp` (triangle/compute offscreen headless, **0 erreur Validation Layers**).

### Jalon 1 — Intégration `Cyprisme::Runtime` & Visibility Buffer (Mode Raster Base)
* *(Prérequis : `Cyprisme` Jalon 2+ disponible.)*
* [x] Brancher `find_package(Cyprisme CONFIG REQUIRED)` et `shaders/cyprisme/CyprismeShared.slang`.
* [x] Implémenter `scene/Camera.h` (position LWC + Reversed-Z + Motion Vectors) et `scene/GpuScene.h` (upload meshlets & pages `Cyprisme`, matrices camera-relative).
* [x] Implémenter le pipeline Visibility Buffer clusterisé : `ClusterCull.slang` (Frustum + Normal Cone + Hi-Z 2-pass occlusion culling) + `VisibilityBuffer.slang` (Mesh Shaders + fallback Compute/Indirect) + vues debug (couleurs Meshlets, niveaux DAG).
* **Validation** : rendu headless de scènes `Cyprisme` + vérification visuelle des meshlets et du culling (`VisibilityBufferRegression.cpp`).

### Jalon 2 — Matériaux `OpenPBR` + Slabs Slang & Mode Raster Complet
* [x] Implémenter `material/SlabInterface.slang` et `material/OpenPbrBsdf.slang` (Base EON/F82/SSS/Transmission, Multi-Scatter GGX, Anisotropie, Thin-Film, Coat, Fuzz, Émission).
* [x] Compléter le **Mode 1 — Raster Pur** : `VisibilityResolve.slang`, `Shadows.slang` (CSM/VSM), `Gtao.slang`, IBL/Sky atmosphérique, `AutoExposure`, `Bloom`, `Taa`, `ToneMapAgX`.
* **Validation** : `MaterialBsdfRegression.cpp` (**White Furnace Test** vérifiant la conservation d'énergie à `< 1 %` d'erreur : `0.015%–0.786%`) + rendu complet d'une scène PBR en Raster Pur.

### Jalon 3 — Structures d'Accélération RT & Path Tracer de Référence (Offline / Ground Truth)
* [x] Implémenter le gestionnaire BLAS / TLAS Vulkan alimenté par `cyprisme::rt::BlasBuildDesc` et `ClusterGroupBlasDesc` (+ chemin optionnel **CLAS** `VK_NV_cluster_acceleration_structure`).
* [x] Implémenter `OfflinePathTracer.slang` via `VK_KHR_ray_query` (NEE + MIS, alpha-tested via `SurfaceFlags`, évaluation du même `OpenPbrBsdf.slang`, accumulation progressive multi-frame).
* [x] Implémenter le mode **Hybride** (Visibility Buffer Raster + ombres douces & réflexions `rayQuery`).
* **Validation** : `RasterVsPathTraceRegression.cpp` (comparaison Cornell Box / scène PBR entre Raster, Hybride et Path Tracer progressif Ground Truth : `21.15 dB` Hybride vs `18.91 dB` Raster).

### Jalon 4 — Path Tracing Temps Réel (Wavefront, ReSTIR DI/GI & Débruiteur SVGF)
* [x] Implémenter le pipeline **Wavefront Compute Path Tracing** (`WavefrontPrimary`, `WavefrontTrace` avec compaction/tri par matériau + hook **SER** optionnel).
* [x] Implémenter **`RestirDi.slang`** (échantillonnage de milliers/millions de lumières dynamiques et triangles émissifs) puis **`RestirGi.slang`**.
* [x] Implémenter **`Svfg.slang`** (reprojection temporelle avec Motion Vectors + filtrage spatio-temporel À-Trous piloté par la variance) + interfaces `DenoiserHook.h` (**NRD / OIDN**) et `UpscalerHook.h` (**DLSS-RR / FSR / XeSS**).
* **Validation** : rendu Path Tracing temps réel à 1 spp propre et stable temporellement (`RealtimePathTraceRegression.cpp` : 20.17× moins de bruit, `57.09 dB` stabilité temporelle, `27.87 dB` vs Ground Truth), benchmarks GPU timestamps (`Measurements.cpp`).

### Jalon 5 — Géométrie Virtualisée Streaming, Skeletal/Dynamique & Grands Mondes Multi-Échelle
* [x] Connecter `cyprisme::PageStreamer` & `DagCutGpu.slang` pour le streaming dynamique des pages DAG en VRAM sous budget strict (Page 0 épinglée).
* [x] Implémenter `SkinningAndRefit.slang` (Compute Skinning GPU → recalcul GPU des bounds de meshlets → **BLAS Refit** rapide pour personnages et tissus dynamiques).
* [x] Implémenter `SkyAndMultiScale.slang` : atmosphère physique + composition **Multi-Échelle LWC** (scène locale 1:1 + planète/soleil à des millions de km sans jitter ni Z-fighting).
* **Validation** : `StreamingAndLwcRegression.cpp` — déplacement caméra à `10^8` km (`72.79 dB` PSNR), animation skeletal GPU (`0.000000` erreur vs CPU) + BLAS refit, streaming DAG sous budget, 0 erreur Validation Layers.

### Jalon 6 — Intégration Écosystème, Sandbox, Android & Documentation
* [x] Finaliser `cyveyl_sandbox` (switching live Raster / Hybride / Path Tracing / Ground Truth + vues debug Meshlets/DAG/Variance).
* [x] Écrire les exemples d'intégration offscreen (`CyGameSdkViewportIntegration.cpp`, `HeadlessPathTrace.cpp`, `MultiScalePlanetScene.cpp`).
* [x] Finaliser `scripts/build.py`, `scripts/validate.py`, `scripts/build_android.py` (validation Android ARM64 Vulkan + `rayQuery`) et la documentation complète dans `docs/`.

---

## 7. Consignes Opérationnelles pour l'Agent d'Implémentation

1. **Ne jamais dupliquer `Cyprisme`** : aucun parseur glTF, aucun générateur de meshlets, aucun format de mesh maison dans `Cyveyl`. Toute géométrie passe par `Cyprisme::Runtime` (sauf primitives de test unitaires minimales en mémoire pour le Jalon 0 avant branchement).
2. **Validation Layers obligatoires** : chaque jalon doit passer tous les tests GPU avec Vulkan Validation Layers activées et **0 erreur**.
3. **Un seul BSDF** : ne jamais coder deux modèles PBR divergents entre Raster et Path Tracing — les deux appellent `OpenPbrBsdf.slang` / `SlabInterface.slang`.
4. **Portabilité stricte** : toute extension avancée (`VK_EXT_mesh_shader`, `VK_NV_cluster_acceleration_structure`, `VK_NV_ray_tracing_invocation_reorder`, `VK_KHR_ray_query`) doit être testée dynamiquement via `DeviceCapabilities` avec un chemin de repli propre afin que le Mode Raster Pur tourne sur tout GPU Vulkan 1.3+.
5. **Avancer jalon par jalon** : compiler, valider et vérifier les tests du Jalon `N` avant d'ouvrir le Jalon `N+1`.
