# Cyveyl Neural — Plan d'exploration du rendu neuronal temps réel

> **Statut : expérimental, optionnel ; jalon N0 (socle d'inférence) terminé le 30/11/2026, N1 non commencé.** Priorité actuelle : **donner à Cyveyl
> tout ce qu'il faut pour charger et exécuter des modèles** (réseaux de neurones) dans son Render
> Graph. L'entraînement des modèles est **hors périmètre pour le moment** : aucun outil
> d'entraînement (Colab, PyTorch ou autre) n'est requis, ni maintenant ni plus tard pour utiliser le
> moteur. Ce document suit le format de [`ExecutionPlan.md`](ExecutionPlan.md) : on avance jalon par
> jalon, un jalon n'est ouvert que lorsque le précédent compile sans avertissement, passe ses tests
> avec **0 erreur Validation Layers** et a été mesuré.

---

## 1. Vision & périmètre

Doter Cyveyl d'un **runtime d'inférence neuronale intégré**, écrit en Slang, exécuté dans le Render
Graph sur le même `Device` que le rendu, avec les mêmes ressources (G-Buffer, vecteurs de mouvement,
historique, HDR). Une fois ce socle en place, les techniques neuronales (upscaling, reconstruction,
génération d'images…) deviennent de simples **modèles + passes** branchés sur les hooks existants.

| Brique | Besoin | Jalon |
| --- | --- | --- |
| **Socle d'inférence** : capacités GPU, opérations Slang, format de modèle, référence CPU, parité | — | N0 |
| **Exécution de modèles** : graphe d'opérations, API Render Graph, adaptateurs texture ↔ tenseur, import ONNX / safetensors | — | N1 |
| Upscaler neuronal | un modèle compatible | N2 |
| Reconstruction (débruitage + upscaling) pour `PathTraceRealtime` | un modèle compatible | N3 |
| Génération d'images (interpolation ×2) | un modèle compatible | N4 |
| Cache de radiance neuronal | entraînement **en ligne dans le moteur** (aucun outil externe) | N5 |
| Matériaux neuronaux | un modèle compatible | N6 (exploration) |

**Hors périmètre** :
* l'entraînement hors ligne des modèles (voir l'annexe A, « plus tard, optionnel ») ;
* les modèles de diffusion G-Buffer → image (DiffusionRenderer, FrameDiffuser, NeuralSRender :
  de l'ordre de la seconde par image) ;
* les SDK fabricants (RTXNS, DLSS, NRD…) et les moteurs d'inférence externes (ONNX Runtime, ncnn,
  IREE, ZML) : références de lecture uniquement.

---

## 2. Contraintes non négociables

1. **Licence** : Cyveyl reste MIT. Aucun code tiers sous licence restrictive (notamment la licence
   « NVIDIA RTX SDKs » de RTXNS). Les dépôts permissifs (`shader-slang/neural-shading-s26`
   Apache-2.0 + LLVM exception, `julcst/tsnn` BSD-3) sont **lus**, jamais copiés : implémentation propre.
2. **Aucune dépendance fabricant** : interdits `VK_NV_cooperative_vector`, `VK_NV_cooperative_matrix(2)`,
   CUDA, TensorRT.
3. **Accélération matérielle uniquement via `VK_KHR_cooperative_matrix`** (standard Khronos,
   multi-constructeurs), détectée à l'exécution, avec **repli FP16 scalaire** (et FP32 si
   `shaderFloat16` est absent). Tous les chemins passent le même test de parité.
4. **Aucune bibliothèque externe pour lire les modèles** : le format `.cyvnn` est le nôtre ; les
   importeurs ONNX et safetensors sont écrits dans le dépôt (décodeur protobuf minimal compris).
5. **Optionnel de bout en bout** : option CMake `CYVEYL_ENABLE_NEURAL` (OFF par défaut) + réglages
   à l'exécution. Sans modèle chargé ou sur GPU inadapté, Cyveyl garde exactement son comportement
   actuel (TAA, SVGF, DDGI).
6. **Licence des modèles** : chaque modèle chargé ou livré a une **fiche** (origine, licence, version
   d'architecture). Un modèle tiers dont la licence est incompatible n'est jamais livré avec Cyveyl.
7. **Zéro téléchargement au configure CMake**, comme le reste du dépôt.

---

## 3. Architecture

### 3.1 Cibles & arborescence prévues

| Cible | Rôle | Dépendances |
| --- | --- | --- |
| `Cyveyl::Neural` *(opt-in)* | Runtime d'inférence, chargement des modèles, hooks neuronaux | `Cyveyl::Core` |
| `cyveyl_nn_import` *(outil)* | Conversion ONNX / safetensors → `.cyvnn` | `Cyveyl::Neural` |

```text
include/cyveyl/neural/
    Tensor.h                 # formes, types (f16/f32), dispositions (NHWC), descripteurs
    NeuralModel.h            # format .cyvnn : chargement, validation, fiche
    NeuralRuntime.h          # sélection des variantes (CoopMat / FP16 / FP32), pipelines par op
    NeuralNetwork.h          # graphe d'opérations instancié, planification mémoire
    NeuralPass.h             # ajout d'une inférence au Render Graph + adaptateurs texture <-> tenseur
    ReferenceExecutor.h      # exécution CPU FP32 de référence (tests, parité, débogage)
    NeuralUpscalerHook.h     # implémente renderer::UpscalerHook          (N2)
    NeuralDenoiserHook.h     # implémente renderer::DenoiserHook          (N3)
    FrameGenerator.h         # génération d'images + présentation         (N4)
    NeuralRadianceCache.h    # cache de radiance entraîné en ligne        (N5)
src/neural/
    import/                  # décodeur protobuf minimal, ONNX, safetensors
shaders/cyveyl/neural/
    ops/                     # Conv3x3, Conv1x1, Dense, activations, PixelShuffle, UpBilinear...
    gemm/                    # tuiles VK_KHR_cooperative_matrix + repli scalaire
    adapters/                # texture -> tenseur (normalisation, encodages), tenseur -> texture
tools/cyveyl_nn_import/      # outil en ligne de commande
models/                      # modèles livrés (.cyvnn + fiche .json), le cas échéant
tests/Neural*.cpp
```

### 3.2 Changements nécessaires dans le cœur (rétro-compatibles)

* **`rhi::DeviceCapabilities`** : ajouter `hasShaderFloat16`, `hasCooperativeMatrixKhr`, la liste des
  propriétés de tuiles (`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` : tailles M/N/K, types
  A/B/C, portée), la taille des subgroups et `subgroupSizeControl` ; activer ces fonctionnalités à la
  création du device quand elles sont présentes.
* **`renderer::UpscalerInputs`** : poignées optionnelles (invalides par défaut) `albedo`,
  `normalRoughness`, `exposure`, `reactiveMask` — les hooks existants ne changent pas. *(N2)*
* **Génération d'images** : un point d'insertion entre le tonemapping et `RenderStage::UiOverlay`, et
  un contrat de présentation (image générée présentée entre deux images réelles, UI recomposée sur
  chaque image présentée). Seule brique qui touche `Renderer` / `Swapchain`. *(N4)*

### 3.3 Format de modèle `.cyvnn`

* En-tête : magie, version du format, **identifiant d'architecture** (nom + version), description des
  entrées / sorties (nom, forme, type, plage attendue), précision des poids (`f16` au départ).
* Graphe : liste ordonnée de nœuds (op, attributs, tenseurs d'entrée / sortie) — un DAG, pas seulement
  une chaîne, pour couvrir les U-Net (concaténations, connexions résiduelles).
* Poids : tenseurs en **ordre hôte portable** ; conversion vers une disposition optimisée pour le GPU
  au chargement.
* Section optionnelle de **vecteurs de test** (entrées + sorties attendues) vérifiés au chargement en
  mode validation.
* Fiche `.json` à côté : origine, licence, métriques, version.
* Le moteur **refuse** explicitement (`Status`) un modèle illisible, d'une version inconnue ou utilisant
  une opération non supportée, et retombe sur le chemin classique.

### 3.4 Jeu d'opérations supporté

`Conv2d` (1×1, 3×3, avec stride / padding / dilatation simples), `Dense`, `ReLU`, `LeakyReLU`,
`Sigmoid`, `Tanh`, `PixelShuffle`, `PixelUnshuffle`, `UpsampleBilinear`, `AvgPool2x2`, `MaxPool2x2`,
`Concat`, `Add`, `Mul`, `Clamp`, et pour les MLP : encodages fréquentiels et hash grid. Le jeu est
**étendu au besoin**, chaque nouvelle opération arrivant avec sa référence CPU et son test de parité.
Les importeurs traduisent le sous-ensemble ONNX correspondant et rejettent le reste avec un message
indiquant l'opération manquante.

### 3.5 Runtime d'inférence

* **Exécution** : le `NeuralNetwork` planifie les tenseurs intermédiaires comme ressources
  transitoires du Render Graph (aliasing mémoire, barrières Sync2 automatiques), exécutables sur la
  file AsyncCompute quand c'est possible.
* **Calcul** : convolutions en GEMM implicite ; MLP « fully fused » (les pixels d'un groupe forment
  les lignes d'une matrice, les poids sont partagés) — schéma adapté aux tuiles des matrices
  coopératives. **Trois variantes** par opération : `CoopMatF16` (tuile choisie parmi les propriétés
  du GPU), `ScalarF16`, `ScalarF32` ; sélection au démarrage, forçable pour les tests.
* **Adaptateurs** : texture du Render Graph → tenseur (sélection de canaux, normalisation, exposition,
  encodage) et tenseur → texture, pour brancher directement G-Buffer, HDR, vecteurs de mouvement et
  historique.
* **API publique** (esquisse) :
  ```cpp
  auto model   = neural::NeuralModel::loadFromFile("models/upscaler_x2.cyvnn");  // Status explicite
  auto network = runtime.createNetwork(*model);                                 // choisit la variante
  neural::addInferencePass(rg, *network, {
      .inputs  = {{"color", blackboard.hdrColorTarget}, {"motion", blackboard.motionVectors}},
      .outputs = {{"weights", blendWeightsTexture}}});
  ```
  Utilisable par les hooks de Cyveyl **et par toute `IRenderExtension` externe** : n'importe quel module
  de l'écosystème peut exécuter un modèle dans le rendu.
* **Référence CPU FP32** (`ReferenceExecutor`) : exécute le même `.cyvnn` sur CPU ; sert de vérité pour
  la parité, sans aucun outil externe. Le déterminisme est garanti par GPU et par variante, pas entre
  fabricants.

---

## 4. Spécifications des briques neuronales

### 4.1 Upscaler neuronal (N2)

* Entrées : couleur HDR basse résolution avec jitter, profondeur, vecteurs de mouvement, exposition,
  **G-Buffer** (albedo, normale, rugosité), historique haute résolution reprojeté.
* **Le modèle prédit des poids, pas des pixels** : poids de mélange avec l'historique, rejet
  d'historique, petit noyau de reconstruction ; l'accumulation temporelle classique produit l'image.
* Modes ×1,5 / ×2 / ×3, implémenté comme `UpscalerHook` (`NeuralUpscalerHook`).
* Tant qu'aucun modèle entraîné n'est disponible, la plomberie est validée avec des **modèles
  d'amorçage** construits à la main (poids reproduisant un mélange TAA connu) : le hook doit alors
  égaler `SpatialTemporalUpscalerHook` à la tolérance près.

### 4.2 Reconstruction pour le path tracing (N3)

* Débruitage + upscaling fusionnés pour `PathTraceRealtime` : radiance **démodulée** (divisée par
  l'albedo) + guides `DenoiserInputs` ; re-modulation en sortie. Implémenté comme `DenoiserHook`.

### 4.3 Génération d'images (N4)

* **Interpolation ×2 d'abord** (+1 image de latence) ; extrapolation plus tard.
* Le modèle affine le flux à partir des vecteurs de mouvement et prédit des masques d'occlusion / de
  mélange. Côté moteur : UI recomposée sur chaque image présentée, cadence régulière, réduction de
  latence maison, désactivation sur coupure de caméra.

### 4.4 Cache de radiance neuronal (N5)

* Hash grid multi-résolution + MLP, en espace monde camera-relative (cohérent avec le LWC).
* **Seule brique entraînée, et en ligne dans le moteur** : rétropropagation et optimiseur en Slang
  (mêmes opérations, variantes « backward »), sur de courts chemins tracés (`VK_KHR_ray_query`) ; requêtes
  aux points du G-Buffer pour la lumière indirecte. Comparé à DDGI (`Hybrid`) et ReSTIR GI
  (`PathTraceRealtime`).

### 4.5 Matériaux neuronaux (N6, exploration)

* Texture latente + petit décodeur MLP par matériau, approximation dérivée de `OpenPbrBsdf.slang` (jamais
  un second modèle PBR divergent), mesurée contre l'évaluation analytique (White Furnace inclus).

---

## 5. Budgets & métriques cibles

Valeurs **cibles à confirmer par la mesure** (GPU de référence disponibles : RTX 3090 et iGPU AMD, qui
exposent tous deux `VK_KHR_cooperative_matrix`) :

| Mesure | Cible |
| --- | --- |
| Surcoût du runtime (lancement d'un réseau vide, adaptateurs) | < 0,1 ms |
| Conv 3×3, 32→32 canaux, 1920×1080, FP16 | mesuré en N0 (voir le jalon N0) : RTX 3090 5,97 ms CoopMat / 15,6 ms scalaire ; à optimiser avant N2 |
| Upscaler ×2, sortie 4K | ≤ 1,5 ms (CoopMat) / ≤ 4 ms (scalaire) |
| Reconstruction 1 spp, sortie 1440p | ≤ 3 ms |
| Génération d'images ×2, 1440p | ≤ 2 ms par image générée |
| Cache de radiance (entraînement + requêtes) | ≤ 2 ms |

---

## 6. Feuille de route par jalons

### Jalon N0 — Socle d'inférence *(terminé le 30/11/2026)*
* [x] `CYVEYL_ENABLE_NEURAL`, cible `Cyveyl::Neural`, extension de `DeviceCapabilities` (FP16,
  `VK_KHR_cooperative_matrix`, propriétés de tuiles, subgroups) et activation au niveau du device.
* [x] `Tensor.h`, opérations Slang en trois variantes (`CoopMatF16`, `ScalarF16`, `ScalarF32`).
* [x] `ReferenceExecutor` CPU FP32 pour chaque opération.
* **Validation** : `NeuralContracts.cpp` (types, formes, sélection des variantes selon les capacités),
  `NeuralOpParityRegression.cpp` (chaque op : CoopMat = ScalarF16 = ScalarF32 = référence CPU à la
  tolérance documentée, entrées aléatoires reproductibles), 0 erreur Validation Layers, mesures par op.

**Livré** :
* `include/cyveyl/neural/` : `Half.h` (f32 ↔ f16 exact, arrondi au pair), `Tensor.h` (NHWC, batch 1,
  F16/F32), `Ops.h` (Conv2d 1×1/3×3, stride 1/2, padding « same », biais, activation fusionnée
  None/ReLU/LeakyReLU/Sigmoid/Tanh ; Add, Mul, Clamp, Concat, PixelShuffle/Unshuffle r=2,
  UpsampleBilinear2x, Avg/MaxPool2x2), `ReferenceExecutor.h` (CPU, calcul en double, émulation du
  stockage f16), `NeuralRuntime.h` (sélection de variante, `GpuTensor` BDA, poids empaquetés par
  variante, fonctions `record*`, barrière compute).
* `shaders/cyveyl/neural/` : `NnCommon.slang`, `NnConvScalar.slang` (8 canaux de sortie par thread),
  `NnConvCoopMat.slang` (GEMM implicite, bloc 32 pixels × 64 canaux par subgroup de 32, 8
  accumulateurs 16×16 f32), `NnEltwise.slang` ; 21 SPIR-V compilés par CMake et installés.
* Variante `CoopMatF16` retenue seulement si le GPU expose la forme 16×16×16 f16·f16+f32→f32 en portée
  subgroup, le modèle mémoire Vulkan, FP16 + stockage 16 bits et un subgroup de 32 imposable.

**Mesures** (`cyveyl_neural_op_parity_regression`, médiane, Conv 3×3 32→32, 1920×1080, biais, sans
activation ; un submit par dispatch) :

| GPU | CoopMatF16 | ScalarF16 | ScalarF32 |
| --- | --- | --- | --- |
| RTX 3090 (pilote 610.47) | 5,97 ms (6,4 TFLOP/s) | 15,6 ms | 25,7 ms |
| iGPU AMD Radeon (pilote 25.10) | 381 ms | 885 ms | 1 957 ms |

Parité (toutes variantes, 8 convolutions dont 1×1/3×3, stride 2, Dense, > 64 canaux, et les 9 ops
élément par élément) : ScalarF32 ≤ 1e-6 d'écart absolu ; ScalarF16 et CoopMatF16 ≤ 1 ulp f16 de la
référence (écart CoopMat ↔ ScalarF16 ≤ 2 ulp) ; 0 erreur Validation Layers sur les deux GPU.
Seule la Conv2d est chronométrée en N0 ; le chronométrage des autres ops viendra avec le réseau complet
(N1).

**Constats de N0** (à garder en tête pour la suite) :
* Le noyau CoopMat est encore loin du pic de la 3090 (~6 TFLOP/s) : chargement A/B via la mémoire
  partagée, un seul subgroup par workgroup. Les cibles de N2 (upscaler 4K ≤ 1,5 ms) demanderont des
  tuiles plus grandes, plusieurs subgroups et des chargements vectorisés.
* Slang 2026.19 ne sait pas charger une matrice coopérative depuis un pointeur BDA : A et B passent par
  la mémoire partagée.
* Les accès 16 bits via pointeurs BDA (`half` comme `uint16_t`) font perdre le device sur l'iGPU AMD
  (pilote 25.10), et Slang n'émet pas la capability `StorageBuffer16BitAccess` pour eux. Les tenseurs
  f16 sont donc lus et écrits en mots de 32 bits (paires f16, `packHalf2x16` / `unpackHalf2x16`,
  écritures isolées par deux opérations atomiques), ce qui est portable.
* Piège corrigé dans le RHI : `CommandList::pushConstants(&pc, sizeof(pc))` choisissait la surcharge
  template et poussait la valeur du pointeur ; la surcharge template exclut désormais les pointeurs.

### Jalon N1 — Charger et exécuter des modèles
* [ ] Format `.cyvnn` (lecture, écriture, vecteurs de test, refus explicites) et fiche `.json`.
* [ ] `NeuralNetwork` (DAG, planification mémoire en ressources transitoires) + `addInferencePass`
  + adaptateurs texture ↔ tenseur ; accès depuis `IRenderExtension`.
* [ ] Importeurs ONNX (sous-ensemble) et safetensors + outil `cyveyl_nn_import`.
* [ ] Exemple `examples/NeuralInference` : un modèle image → image exécuté sur `hdrColorTarget`.
* **Validation** : `NeuralModelRegression.cpp` (aller-retour `.cyvnn`, rejet d'opérations inconnues,
  vecteurs de test), `NeuralNetworkRegression.cpp` (petit U-Net : GPU = référence CPU, aliasing,
  exécution AsyncCompute), import d'un modèle ONNX de test généré dans le dépôt, mesures.

### Jalon N2 — Upscaler neuronal
* [ ] Extension rétro-compatible de `UpscalerInputs`, `NeuralUpscalerHook`, modes ×1,5/×2/×3.
* **Validation** : `NeuralUpscalerRegression.cpp` (modèle d'amorçage = `SpatialTemporalUpscalerHook` à
  la tolérance près, repli automatique sans modèle ou sans capacité), mesures 1080p/1440p/4K.

### Jalon N3 — Reconstruction path tracing
* [ ] `NeuralDenoiserHook` (démodulation, guides, historique) + chaînage avec l'upscaler.
* **Validation** : `NeuralReconstructionRegression.cpp` (plomberie, repli, mesures).

### Jalon N4 — Génération d'images
* [ ] Point d'insertion avant `UiOverlay`, contrat de présentation, `FrameGenerator` (interpolation ×2).
* **Validation** : `FrameGenerationRegression.cpp` (cadence, UI, désactivation sur coupure), mesure de latence.

### Jalon N5 — Cache de radiance neuronal
* [ ] Opérations « backward » + optimiseur en Slang, `NeuralRadianceCache` intégré à `Hybrid` et
  `PathTraceRealtime`.
* **Validation** : `NeuralRadianceCacheRegression.cpp` (gradients vs différences finies sur CPU, erreur
  GI vs Ground Truth et vs DDGI, stabilité), mesures.

### Jalon N6 — Matériaux neuronaux (exploration)
* [ ] Prototype latent + décodeur sur 2–3 matériaux OpenPBR multicouches ; décision go / no-go.

### Jalon N7 — Intégration & documentation
* [ ] Sandbox (bascule live classique / neuronal, vues debug des tenseurs), `scripts/validate.py --neural`,
  documentation bilingue, `docs/Licensing.md` à jour.

---

## 7. Risques & questions ouvertes

* **Support de `VK_KHR_cooperative_matrix` dans Slang** : *vérifié en N0* (Slang 2026.19, `linalg.CoopMat`,
  SPIR-V `CooperativeMatrixKHR`) ; limite : pas de chargement direct depuis un pointeur BDA.
* **Gain réel par GPU** : *mesuré en N0* — CoopMat ×2,6 sur RTX 3090 et ×2,3 sur l'iGPU AMD par rapport au
  scalaire F16. Sur l'iGPU, aucune variante n'est viable pour une convolution 32 canaux en 1080p
  (≥ 380 ms) : les modèles visés devront y être beaucoup plus petits, ou rester désactivés.
* **Accès 16 bits via BDA** : instables sur le pilote AMD testé (perte du device) ; contournés en N0 par
  des accès 32 bits. À revérifier à chaque nouvelle version de pilote ou de Slang.
* **Disponibilité de modèles** : N2 à N4 et N6 n'apportent de qualité qu'avec des modèles entraînés ; le
  socle et les hooks sont validés sans eux (référence CPU, modèles d'amorçage).
* **Couverture ONNX** : on n'importe qu'un sous-ensemble ; les opérations manquantes sont ajoutées au cas
  par cas.
* **Génération d'images** : latence, UI, vecteurs de mouvement absents pour ombres / reflets / transparences.

---

## 8. Consignes opérationnelles

1. Aucune ligne de code tierce restrictive ; chaque source consultée est citée dans les commentaires de
   conception, jamais recopiée.
2. Toute opération arrive avec sa référence CPU et son test de parité ; tout modèle chargé a une fiche.
3. Le chemin classique reste le défaut et le repli ; aucune régression des tests existants.
4. Chaque jalon : 0 avertissement, 0 erreur Validation Layers, mesures publiées dans `docs/Validation.md`.

---

## Annexe A — Entraînement (plus tard, optionnel)

Non requis pour utiliser Cyveyl Neural. Quand on s'y intéressera, n'importe quel outil fera l'affaire
(machine locale, Colab ou autre), à condition de produire un `.cyvnn` (directement ou via ONNX /
safetensors et `cyveyl_nn_import`) limité au jeu d'opérations supporté. Cyveyl pourra alors fournir ses
propres données : vérité terrain `PathTraceOffline` ou accumulée, entrées `PathTraceRealtime` 1 spp ou
basse résolution avec jitter, rendu à double fréquence pour la génération d'images.
