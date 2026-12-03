# Historique des versions de Cyveyl

[English](VERSION.md)

## Distribution actuelle

La version **2.1.0** est distribuée sous forme de sources avec export CMake complet (`find_package(Cyveyl CONFIG REQUIRED)`), sandbox interactif/hors écran, exemples d'intégration (incluant le projet consommateur externe indépendant `examples/ExternalExtensionPlugin`) et **20 suites de tests CTest automatisées**. Le manuel local anglais/français est fourni dans `Documentation/Documentation.html` (généré avec CyDoc **0.2.0**).

### Périmètre & notes

- Le sandbox interactif utilise Win32 sous Windows x64 ; les compilations portables hors écran et Android ARM64 (bibliothèques) sont fournies via presets/toolchains. Aucun backend Metal ou DirectX n'est inclus (l'isolation RHI maintient `include/cyveyl/` strictement sans Vulkan).
- Les modes ray-tracés requièrent `VK_KHR_ray_query` et `VK_KHR_acceleration_structure` (repli automatique propre vers `RasterPure`) ; Mesh Shaders, RT Pipeline, CLAS, OMM, SER, VRS, `VK_EXT_descriptor_buffer` (capacité sondée, non activée) et `VK_NV_device_diagnostic_checkpoints` sont sondés dynamiquement.
- Les toolchains externes `Cyprisme` et `Slang` doivent être installées avant une compilation hors ligne (zéro téléchargement pendant le configure CMake).

Utilisez le [suivi des problèmes](https://github.com/MrMybal/Cyveyl/issues) pour les signalements.

## 2.1.0 — Sélection des voisins ReSTIR, carte de duplication et traçage facultatif

- **Recompilez tout consommateur : la disposition de `renderer::Renderer` change.** Elle gagne des
  membres privés (deux pipelines et trois tampons par pixel pour les passes ci-dessous) ; l'API
  publique ne change pas. `PathTraceRealtime` alloue 24 octets de plus par pixel (environ 50 Mo en
  1920×1080).
- `PathTraceRealtime` : la réutilisation spatiale de ReSTIR DI et GI choisit jusqu'à 4 voisins selon
  leur compatibilité dans le G-buffer (Junkins et al., HPG 2026) parmi 32 candidats dans un disque de
  8 pixels, dans une nouvelle passe, `Restir_SelectNeighbours`, partagée par les deux. Les décalages
  fixes et le test binaire profondeur/normale disparaissent.
- `PathTraceRealtime` : carte de duplication du GI (ReSTIR PT Enhanced, Lin et al. 2026) dans une
  nouvelle passe, `RestirGi_Duplication`. La réutilisation temporelle abaisse son plafond de confiance
  là où un échantillon est dupliqué autour d'un pixel : moins de corrélation, pour une petite perte
  d'énergie (environ 0,5 % de la luminance dans les scènes de test).
- Mesuré en 1920×1080 sur une RTX 3090 face à une référence hors ligne à 1024 spp, sans SVGF : MSE
  relative de la moyenne sur 48 images -7 % (pièce simple) et -17 % (pièce encombrée), corrélation
  temporelle au décalage 3 -18 % et -22 %. Les deux passes ajoutent 0,8 à 0,9 ms de temps GPU. Voir
  [`docs/PathTracingPipeline.md`](docs/PathTracingPipeline.md).
- **Traçage CyInsightLib facultatif** (`-DCYVEYL_TRACE=ON`, désactivé par défaut) : portées CPU,
  marqueurs d'image, journaux de validation et durées des passes GPU ; `--trace` et `--trace-live`
  dans le sandbox et les exemples. Voir [`docs/Tracing.md`](docs/Tracing.md). Nouveau test :
  `cyveyl_trace_disabled`.
- Meta Quest 3 : pas refait. Les deux nouveaux shaders compute (`RestirSelectNeighbours`,
  `RestirGiDuplication`) n'ont pas été essayés sur le casque.

## 2.0.1 — Tables par image, compilations propres et état du Quest 3

- **Recompilez tout consommateur : la disposition de `scene::GpuScene` et `scene::RtScene` change.**
  Elles gagnent trois membres privés (les tables d'instances par image ci-dessous) ; l'API publique ne
  change pas.
- `GpuScene::syncToGpu` et `RtScene::syncFromScene` gardent leurs tables d'instances d'une image à
  l'autre au lieu de les allouer (12 Mo pour 50 176 instances) : temps médian -35 % pour les deux ; les
  données écrites sont identiques au bit près.
- Plus aucun avertissement non plus avec GCC et le NDK Android (en-têtes tiers inclus comme en-têtes
  système ; initialisation des structures Vulkan ; sept conditions sur des drapeaux corrigées).
- Le manuel et `docs/` décrivent le repère, les unités et les dépendances de la 2.0.
- **Problème connu — Meta Quest 3 (Adreno 740)** : 13 tests sur 19 font planter le compilateur de
  shaders du pilote Adreno, comme en 1.0.0, et deux convolutions F16 du runtime neuronal dépassent leur
  tolérance. Voir [`tools/quest3-adreno/`](tools/quest3-adreno/README.md) pour les 16 shaders compute
  concernés.

## 2.0.0 — Socle Cyngine : maths CySkalyr, repère de Cyngine et centimètres

Version incompatible : Cyveyl utilise désormais les types, les maths, le repère et l'unité de toutes
les bibliothèques Cyngine. Les applications et les extensions de rendu écrites pour la 1.x doivent
être portées ; voir [`docs/CyngineFrameMigration.md`](docs/CyngineFrameMigration.md).

- **Dépendances** : CySokl **0.2**, CySkalyr **0.10** et Cyprisme **0.5** (`find_package(Cyveyl)` les
  trouve). CySkalyr et CySokl statiques ou partagés, la même variante pour les deux.
- **Types** : chaque type public est un type CySkalyr écrit en entier (`cyskalyr::Vec3`,
  `cyskalyr::DVec3`, `cyskalyr::Mat4`, `cyskalyr::Frustum`...). `cyprisme/math` et
  `cyveyl/neural/Half.h` disparaissent (demi-flottants : `cyskalyr/extra/Half.h`).
- **Repère et unités** : +X devant, +Y à droite, +Z en haut, main gauche ; 1 unité = 1 cm pour toutes
  les longueurs ; l'espace vue est le repère de la caméra (la profondeur est `view.x`) ; profondeur
  inversée infinie dans l'espace de découpe natif de Vulkan ; faces avant dans le sens horaire
  (`FrontFace::Clockwise` par défaut).
- **Photométrie** inchangée et documentée sur chaque champ d'intensité : candela (point, spot,
  sphère), lux (soleil), nits (lumières rectangulaires, émission).
- **API** : `LightDesc::angularRadius` (soleil) séparé de `radius` ; `PlanetaryBodyDesc::radius` et
  `atmosphereHeight` en cm ; `Camera::setSectorPosition(SectorCoord, Vec3, f64)` ; distances du
  brouillard, de la profondeur de champ, du SSR, du DDGI, de la diffusion sous-surfacique, de la
  transmission et de l'instancing massif en cm.
- **Formats** : les fichiers Cyprisme de format 1.x (mètres, +Y en haut) sont refusés par Cyprisme 0.5
  et par `GpuScene::uploadAsset` ; les caches de pipelines écrits par la 1.x sont ignorés (format de
  cache 2).
- **Corrections** : les niveaux de détail des meshlets viennent des nœuds du graphe de clusters (des
  meshlets plus grossiers étaient dessinés par-dessus le LOD 0) ; la passe de visibilité translucide
  garde le fragment translucide le plus proche, quel que soit l'ordre de dessin ; compilation Linux
  (GCC) et Android.
- **Expérimental** : runtime d'inférence `Cyveyl::Neural` (jalon N0).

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
