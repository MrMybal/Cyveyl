# Rendu neuronal avec Cyveyl — Cyveyl fournit, l'hôte exécute

> **Statut (2.3.0, 05/12/2026)** : le rendu neuronal de Cyveyl passe par **l'hôte**. Cyveyl
> fournit les points d'entrée B1 à B9 de la fiche Cyngine (périphérique, objets Vulkan, passes
> natives, tampons plats, données d'image, crochets de reconstruction, images sans interface et
> rythme de présentation, crochets du traceur de chemins, textures neuronales) ; **l'hôte exécute
> les réseaux** (dans Cyngine : CyNNL et les bibliothèques CyNKP, CyNRC, CyNPG, CyNM, CyNTC, CyNFI,
> Cy3DGNE). Le mode d'emploi détaillé est dans
> [`NeuralHostIntegration.md`](NeuralHostIntegration.md).
>
> Ce document remplace le plan « Cyveyl Neural » (runtime d'inférence intégré à Cyveyl, jalons
> N0 à N7). Seul N0 avait été livré ; il est **gelé** (voir § 4).

---

## 1. Le partage des rôles

| | Cyveyl | L'hôte (Cyngine) |
| --- | --- | --- |
| Périphérique Vulkan | le crée, y fusionne les extensions et fonctionnalités demandées (B1) | dit ce qu'il lui faut (`DeviceDesc::hostDeviceRequest`) |
| Objets Vulkan | les rend accessibles (B2 : `interop::vulkanDeviceInfo`, `vulkanBuffer`, `vulkanTexture`, `vulkanCommandBuffer`, `withQueueLock`) | enregistre ses propres commandes |
| Graphe de rendu | ordonne et synchronise les passes, y compris celles de l'hôte (B3 : `RenderGraph::addNativePass`) | enregistre ses passes en Vulkan brut |
| Données | convertit textures ↔ tampons plats FP32 (B4 : `FlatBufferPasses`) ; produit les guides, la radiance diffuse / spéculaire, le masque réactif, les paramètres d'image (B5 : `FrameDataMask`) | lit et écrit ces tampons |
| Reconstruction | résolution de rendu, `ReconstructionHook`, `RenderStage::PostReconstruction` (B6) | débruite, suréchantillonne, améliore |
| Images intercalées | garde l'image finale sans interface et la précédente ; présente autant d'images que l'hôte veut, avec identifiants et attente de présentation (B7) | fabrique les images intercalées et décide du rythme |
| Traceur de chemins | appelle les crochets de `cyveyl/hooks/PathHooks.slang` à chaque sommet (B8) | fournit le module de crochets : cache de radiance, guidage, matériaux |
| Textures | formats BC / ASTC, image Vulkan de l'hôte dans le tas bindless, mips fournis par l'hôte (B9) | décode ses textures neuronales |
| Réseaux | — | entraîne et exécute |

Cyveyl ne charge, n'entraîne ni n'exécute aucun réseau dans son rendu.

## 2. Règles (B11)

1. **Aucun fil** créé par Cyveyl pour ces points d'entrée, **aucune compilation de shader à
   l'exécution** (`CYVEYL_RUNTIME_SLANGC=OFF` retire `slangc` ; les variantes avec crochets sont
   compilées à la construction), **rien de gardé à l'arrêt** (les fonctions d'allocation de l'hôte,
   `DeviceDesc::hostAllocation`, le vérifient : tout est rendu à la destruction du périphérique).
2. **Sans consommateur branché** : aucune ressource ni passe en plus, **les mêmes images**. Les
   crochets de shader ne sont compilés que sur demande (`CYVEYL_PATH_HOOKS`,
   `CYVEYL_HOST_SHADER_HOOKS_DIR`) ; sans eux, le SPIR-V est identique octet pour octet. Les images
   de `FrameDataMask` n'existent que si l'hôte les demande. L'empreinte d'image du moteur le
   vérifie.
3. **Un test sans fenêtre par point**, qui se saute proprement (code 77) quand l'extension ou la
   couche de validation manque, avec 0 erreur et 0 avertissement de validation :

| Point | Test |
| --- | --- |
| B1–B4 | `cyveyl_host_interop_regression` |
| B5–B6 | `cyveyl_reconstruction_hook_regression` |
| B7 | `cyveyl_frame_interpolation_regression` (partie présentation : fenêtre Win32 ou `VK_EXT_headless_surface`) |
| B8 | `cyveyl_path_hooks_regression` |
| B9 | `cyveyl_neural_texture_regression` |
| Intégration | `cyveyl_fake_neural_consumer_regression` : un faux consommateur (passe native qui lit les tampons de B4 / B5 par leurs `VkBuffer` et écrit une sortie connue), sans bibliothèque neuronale |
| A4 | `cyveyl_host_allocation_regression` |

4. **Extensions des fabricants** : Cyveyl n'en active aucune de lui-même. `VK_NV_cooperative_vector`
   n'est activée que si l'hôte la demande (et jamais avec `DeviceDesc::disableCooperativeVector`) ;
   les variantes `.coopvec.spv` des traceurs ne sont chargées que si elle l'a été.

## 3. Ce que devient l'ancienne feuille de route

| Ancien jalon | Où il se fait maintenant |
| --- | --- |
| N1 — charger et exécuter des modèles | l'hôte (CyNNL), dans une passe native (B3) sur des tampons plats (B4) |
| N2 — upscaler neuronal | `ReconstructionHook` (B6) avec les données d'image (B5) |
| N3 — reconstruction pour `PathTraceRealtime` | `ReconstructionHook` (B6) avec la radiance diffuse / spéculaire démodulée (B5) |
| N4 — génération d'images | `FrameDataMask::FinalWithoutUi` et la présentation de `rhi::Swapchain` (B7) |
| N5 — cache de radiance neuronal | crochets `pathHookTerminate` / `pathHookRecordVertex` / `pathHookEndPath` (B8) |
| N6 — matériaux neuronaux | `pathHookResolveMaterial` et identifiant de matériau hôte (B8), textures neuronales (B9) |
| N7 — intégration et documentation | [`NeuralHostIntegration.md`](NeuralHostIntegration.md), [`ConsumerHandoff.md`](ConsumerHandoff.md) |

Non fait : `VK_EXT_present_timing` (B7) n'est pas encore utilisé ; le rythme passe par
`VK_KHR_present_id` / `VK_KHR_present_wait`.

## 4. La bibliothèque `Cyveyl::Neural` (N0), gelée

Le socle d'inférence livré en N0 (`include/cyveyl/neural`, `src/neural`, `shaders/cyveyl/neural`)
reste dans le dépôt comme **bibliothèque à part**, construite seulement avec
`CYVEYL_ENABLE_NEURAL=ON` (OFF par défaut) :

* aucune cible de Cyveyl ne la lie, aucun en-tête de Cyveyl ne l'inclut (`cyveyl/Cyveyl.h` non
  plus), aucune passe du rendu ne s'en sert ; Cyngine ne la copie pas ;
* elle n'évolue plus ; ses deux tests (`cyveyl_neural_contracts`,
  `cyveyl_neural_op_parity_regression`) restent pour qui la construit.

Ce qu'elle contient : tenseurs NHWC F16 / F32, convolutions 1×1 / 3×3 et opérations élément par
élément en Slang (variantes `VK_KHR_cooperative_matrix` F16, scalaire F16, scalaire F32), référence
CPU et test de parité. Mesures de N0 (Conv 3×3 32→32 en 1080p) : 5,97 ms en `CoopMatF16` sur
RTX 3090, 381 ms sur un iGPU AMD.

Constats de N0 encore utiles à un hôte :

* Slang 2026.19 ne sait pas charger une matrice coopérative depuis un pointeur BDA (passage par la
  mémoire partagée).
* Les accès 16 bits par pointeur BDA ont fait perdre le périphérique sur l'iGPU AMD testé
  (pilote 25.10), et Slang n'émet pas la capability `StorageBuffer16BitAccess` pour eux : lire et
  écrire les données f16 par mots de 32 bits est portable.
