<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel (HTML local)</a><br>
      <a href="https://github.com/MrMybal/Cyveyl">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>Cyveyl</strong></td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>2.7.0</strong></a><br><strong>Distribution des sources</strong></p>
      <p><sub>C++20 · Vulkan 1.3+</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">Cyveyl</h1>

Un moteur de rendu C++20 modulaire pour les développeurs qui ont besoin d'une vue Vulkan, de rendu hors écran ou d'une couche de rendu pour leur moteur. Cyveyl associe un graphe de rendu déclaratif, la géométrie virtualisée Cyprisme et un modèle de matériau OpenPBR partagé entre cinq modes de rendu.

> **2.7.0 · Distribution des sources**
>
> Compilez les bibliothèques et le sandbox facultatif depuis les sources. Consultez les [notes de version et limites actuelles](VERSION.fr.md) et signalez les problèmes dans le [suivi](https://github.com/MrMybal/Cyveyl/issues).

> **Problème connu — Meta Quest 3 (Adreno 740).** Mesuré avec la 2.0.1, pas refait depuis : 13 tests sur 19 font planter le compilateur de shaders du pilote Adreno (`libllvm-qgl.so`) à la création de leurs pipelines, comme en 1.0.0, et `cyveyl_neural_op_parity_regression` dépasse sa tolérance sur deux convolutions F16. Les 16 shaders compute qui font planter le compilateur avec le SPIR-V de la 1.0.0 comme avec celui de la 2.0.x : `ClusterCull`, `ClusterCullPass1`, `ClusterCullPass2`, `ClusteredLights`, `DagCutGpu`, `DdgiTraceProbes`, `DdgiUpdateIrradiance`, `DdgiUpdateVisibility`, `DebugVisualize`, `DepthOfField`, `ExtHookSim`, `Gtao`, `HizSsr`, `HybridLighting`, `MassiveInstanceCull`, `MipFeedback`. Les passes GPU de Cyveyl ne tournent donc pas sur ce casque. Détails, sonde et résultats : [`tools/quest3-adreno/`](tools/quest3-adreno/README.md).

## Ce que vous pouvez faire

Intégrez Cyveyl à votre application, produisez une image dans une texture ou une swapchain et choisissez le raster, l'éclairage hybride, le path tracing temps réel ou le path tracing progressif hors ligne. Le sandbox Windows propose une scène de démonstration, des vues de débogage, des commandes de caméra et la sélection GPU. Un chargeur de scène glTF facultatif est disponible si Cyprisme fournit le support glTF.

Ouvrez [Documentation/Documentation.html](Documentation/Documentation.html#/fr/overview) depuis une copie téléchargée pour lire le manuel complet anglais/français. Conservez `DocData/` à côté. Le lecteur fonctionne depuis les fichiers locaux ; la vue des sources GitHub n'exécute pas le manuel HTML.

## Fonctionnalités

- **RHI publique :** en-têtes indépendants du backend (types Vulkan seulement dans l'en-tête d'interopération facultatif `cyveyl/interop/VulkanInterop.h`), implémentation Vulkan 1.3/1.4 isolée, détection des capacités, ressources bindless avec destruction différée sûre pour le GPU et slots de textures stables, blending indépendant par attachment, `VK_KHR_multiview` + `VK_KHR_fragment_shading_rate` (VR stéréo + VRS), breadcrumbs GPU & `VK_NV_device_diagnostic_checkpoints`, persistance `VkPipelineCache`, present non bloquant par sémaphores, redimensionnement swapchain & gestion `VK_ERROR_DEVICE_LOST`.
- **Graphe de rendu :** dépendances de ressources, suppression des passes inutiles, barrières synchronization2 automatiques, aliasing VRAM transitoire avec réutilisation entre frames, chevauchement AsyncCompute multi-files, enregistrement multi-thread des CommandLists et horodatages GPU exportables en Chrome Trace JSON.
- **Géométrie Cyprisme :** Visibility Buffer clusterisé (`VK_EXT_mesh_shader` + repli indirect), Two-Pass Hi-Z Occlusion Culling exact intra-frame, GPU Indirect Instancing massif (100k+), I/O et uploads asynchrones des pages DAG sur file Transfer (sélection de coupe sur CPU), skinning GPU et refit dynamique des BLAS.
- **Ombrage OpenPBR partagé & Transparence :** composition en slabs Slang (EON, F82, GGX multi-scattering, thin-film, coat, fuzz, SSS, verre Beer-Lambert), streaming de textures KTX2/BC/ASTC piloté par GPU Mip-Feedback (`Renderer::setTextureManager`), Screen-Space Refraction et **WBOIT** (transparence indépendante de l'ordre).
- **Cinq modes & Éclairage AAA :** `RasterPure`, `RasterForward` (Forward+ avec tranches de profondeur, masques de tuiles et MSAA, mono et stéréo), `Hybrid`, `PathTraceRealtime` (Wavefront + ReSTIR DI/GI + SVGF, ou ReSTIR PT Enhanced) et `PathTraceOffline` (`VK_KHR_ray_tracing_pipeline` + Hardware SER optionnel avec variante portable sans SER + CLAS + OMM) ; Virtual Shadow Maps (VSM) paginées & CSM 4 cascades, Clustered Lights 3D + ombres spots 2×2, Area Lights LTC analytiques, sondes DDGI ray-tracées, Hi-Z SSR, OBB Decals, Froxel Volumetric Fog & Clouds.
- **Post-processing cinématique & Capture :** Auto-Exposure par histogramme 256 bins, Light Shafts / God Rays, DoF, Motion Blur, Bloom, TAA / `SpatialTemporalUpscalerHook`, FXAA 3.11 + Chromatic Aberration + Vignette + Film Grain, LUT 3D `.cube` + AgX/ACES, et capture native `.bmp`/`.ppm`/`.hdr`.
- **Grands mondes & VR Stéréo :** positions LWC `double`, matrices GPU relatives caméra, Reversed-Z infini, atmosphère planétaire multi-échelle et rendu stéréo VR monopasse `renderStereoFrame(...)`.
- **Architecture d'extensions externes :** `IRenderExtension` (9 `RenderStage` ordonnés) + `FrameBlackboard` + export `Cyveyl_SHADERS_DIR` / `Cyveyl_SLANG_INCLUDE_DIRS` permettant aux modules VFX, Terrain, HUD, Debug Draw et `CyFold` de partager l'unique device Vulkan de Cyveyl (démontré dans `examples/ExternalExtensionPlugin`).
- **Intégration dans un moteur hôte & rendu neuronal par l'hôte :** l'hôte possède la fenêtre, les fils (exécuteurs d'enregistrement et de décodage des pages), le journal et les allocations CPU ; il peut ajouter des extensions au périphérique, des passes en Vulkan brut, des conversions vers des tampons plats, des données d'image (guides, radiance démodulée, image finale sans interface), un crochet de reconstruction, des crochets dans les shaders du traceur de chemins, ses propres textures et fournisseurs de mips, et rythmer lui-même la présentation ([`docs/NeuralHostIntegration.md`](docs/NeuralHostIntegration.md)).

---

## Installation

Ce dépôt fournit les sources, sans installateur précompilé. Le sandbox interactif utilise Win32 sous Windows x64. Des presets CMake portables/hors écran et une chaîne Android ARM64 sont fournis ; les autres cibles exigent leurs propres compilations et validations. Aucun backend Metal ou DirectX n'est fourni.

Le rendu raster exige Vulkan 1.3 avec indexation des descripteurs, adresses de buffers, rendu dynamique, synchronization2 et sémaphores timeline. Les modes ray tracés demandent aussi les requêtes de rayons et les structures d'accélération ; les demandes non prises en charge se replient sur le raster. Les mesh shaders sont facultatifs.

## Sources, compilation et bibliothèques nécessaires

Utilisez **CMake 3.24+**, un **compilateur C++20** et **Python 3**. Les presets Windows sélectionnent Visual Studio 2022 x64 ; les presets portables utilisent Ninja. Installez d'abord **Cyprisme 0.9** pour la même architecture et configuration : `Cyprisme::Runtime` est requis, et les exemples, le sandbox et les tests GPU utilisent aussi `Cyprisme::Cook`. Le chargeur facultatif demande `Cyprisme::Gltf`.

Installez **Slang** pour compiler les shaders de rendu et les **couches de validation Vulkan Khronos** pour les exécutions avec validation. Définissez `SLANG_DIR` vers la racine du SDK ou placez `slangc` dans PATH. Les en-têtes Vulkan, volk et VMA sont fournis ; CMake ne télécharge pas de dépendances. Une compilation hors ligne suppose que les dépendances et outils externes sont déjà installés.

```sh
git clone https://github.com/MrMybal/Cyveyl.git
cd Cyveyl
```

Dans PowerShell, adaptez ces exemples de chemins de SDK :

```powershell
$env:CYPRISME_PREFIX = 'C:/SDK/Cyprisme'
$env:SLANG_DIR = 'C:/SDK/slang'
python scripts/build.py --preset windows-x64-tests --examples --sandbox --measurements
./build/windows-x64-tests/Release/cyveyl_sandbox.exe
```

**1–4** sélectionnent le mode, **A/D** font tourner la caméra, **W/S** changent la distance d'orbite, **F1–F6** choisissent les vues de débogage et le bouton gauche demande une sélection GPU.

<details>
<summary>Exécution hors écran, installation du SDK et compilations portables</summary>

```sh
python scripts/validate.py --run-examples --run-sandbox-headless
cmake --install build/windows-x64-tests --config Release --prefix build/install
```

Les applications lient `Cyveyl::Cyveyl` avec `find_package(Cyveyl CONFIG REQUIRED)`. Le SDK installé contient les en-têtes, les bibliothèques statiques, les sources des shaders, les notices et le manuel complet. Déployez aussi les shaders compilés et les ressources d'exécution de votre application.

Avec Ninja et des préfixes Cyprisme, CySkalyr et CySokl locaux compatibles (tous statiques ou tous partagés) :

```sh
cmake --preset portable-tests -DCMAKE_PREFIX_PATH="/opt/cyprisme;/opt/cyskalyr;/opt/cysokl" -DCYVEYL_BUILD_EXAMPLES=ON -DCYVEYL_BUILD_SANDBOX=ON
cmake --build --preset portable-tests
```

Utilisez `cyveyl_sandbox --headless --frames 4` hors Windows. Le [manuel](Documentation/Documentation.html#/fr/quickstart/portable) décrit la compilation avec le NDK Android et ses limites.

</details>

---

## Licence

Cyveyl utilise la [licence MIT](LICENSE). Copyright © 2026 MrMybal CyberAlien.

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [Cyprisme 0.9](https://github.com/MrMybal/Cyprism) | [MIT](https://github.com/MrMybal/Cyprism/blob/main/LICENSE), et notices de son paquet | Runtime géométrique externe ; Cook pour les exemples/outils ; glTF facultatif |
| [volk](https://github.com/zeux/volk) | [MIT](third_party/licenses/volk.LICENSE.md) | Chargeur dynamique Vulkan fourni |
| [VulkanMemoryAllocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) | [MIT](third_party/licenses/vma.LICENSE.txt) | Allocateur GPU fourni |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 OR MIT](third_party/licenses/vulkan-headers.LICENSE.md) | En-têtes d'API fournis |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 avec exception LLVM et notices associées](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilateur de shaders externe ; bibliothèque d'exécution facultative |
| [Couches de validation Vulkan](https://github.com/KhronosGroup/Vulkan-ValidationLayers) | [Apache-2.0](https://github.com/KhronosGroup/Vulkan-ValidationLayers/blob/main/LICENSE.txt) | Diagnostics de développement facultatifs |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/cydoc.LICENSE.txt) | Lecteur et génération du manuel, distincts du moteur |

Conservez les notices complètes des composants redistribués. Consultez les [détails des licences](docs/Licensing.md) et le [manifeste des révisions fixées](third_party/manifest.json). Les SDK externes de débruitage et de mise à l'échelle conservent leurs propres conditions.

## Références et liens

- [Manuel français](Documentation/Documentation.html#/fr/overview) · [English manual](Documentation/Documentation.html#/en/overview)
- [Notes de version et limites](VERSION.fr.md)
- [Dépôt](https://github.com/MrMybal/Cyveyl) · [Problèmes](https://github.com/MrMybal/Cyveyl/issues)
- [Architecture](docs/Architecture.md) · [Intégration](docs/ConsumerHandoff.md)
- [Traces de débogage](Documentation/Documentation.html#/fr/tracing) · [CyInsightLib / CMake](docs/Tracing.md)
