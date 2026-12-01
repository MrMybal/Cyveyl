# Portage de Cyveyl sur CySokl / CySkalyr / Cyprism — Phase 5 : nettoyage, documentation, Quest 3

Date : 2026-12-01. Branche `port/cyngine-base`, après la phase 4. Commité en deux commits : « Silence
vendored headers and fix the Vulkan flag conditionals », puis « Update the documentation for 2.0.0
(migration phase 5) ». La version 2.0.1 et les préfixes réinstallés suivent (décisions 1 et 2,
approuvées). Les données sont dans `build/migration-baseline/phase5/` et
`build/migration-baseline/phase4/quest3/`.

## 1. Ce qui est fait

### Restes du portage dans le code

Aucun : pas de commentaire « jusqu'à la phase 2b », de réglage provisoire ni de conversion de repère
hors de ceux documentés dans `docs/CyngineFrameMigration.md`. Les deux réglages temporaires de la 2a
avaient été retirés en 2b.

### Documentation

| Fichier | Changement |
|---|---|
| `docs/LargeWorlds.md` | Repère et unité de Cyngine ; types CySkalyr (`DVec3`, `SectorCoord`, `toCameraRelative`) au lieu de `cyprisme::WorldPos` ; LWC à `1e13` cm avec les PSNR actuels (raster 71,37 dB, hybride 35,13 dB) ; kilomètres de l'atmosphère via `kKilometresPerUnit` |
| `docs/Architecture.md`, `docs/ExecutionPlan.md` | Les types de grands mondes viennent de CySkalyr ; repère et centimètres |
| `docs/Validation.md` | Chiffres LWC actuels |
| Manuel `.CyDocBuild/manual/{en,fr}` | `overview` : version **2.0.0** (le manuel annonçait encore 0.1.0) et dépendances ; `large-worlds` : repère, centimètres, espace de vue, faces avant, types CySkalyr ; `integration` : les quatre préfixes à fournir, de la même variante. Révisions 1 → 2, anglais et français ensemble |
| `.CyDocBuild/DocAI.md`, `cydoc.config.json` | Version 2.0.0, repère |
| `Documentation/` | **Régénéré avec CyDoc 0.2.0** (`<CyDoc-checkout>`) : 22 pages, 2 langues ; `build.mjs check` passe |

### Avertissements GCC et NDK

Ils étaient tous antérieurs au portage.

| Source | Avant | Correction |
|---|---|---|
| `third_party/vma/include/vk_mem_alloc.h` : `_Nonnull` (NDK) | 1192 | volk, VMA et les en-têtes Vulkan deviennent des répertoires d'inclusion **système** de `CyveylRhi` |
| RHI Vulkan, `VkXxx info{VK_STRUCTURE_TYPE_XXX}` (GCC et NDK) | 1135 + 158 | `-Wno-missing-field-initializers` pour le seul `CyveylRhi`, hors MSVC : cet idiome laisse volontairement les autres membres à zéro |
| `?:` mélangeant un enum Vulkan et `0u` (GCC, `-Wextra`) | 7 | Conversion de l'enum vers son type de drapeaux (`VkGeometryFlagsKHR`...) : mêmes valeurs |

Résultat : **0 avertissement** sous Windows (MSVC `/W4`), Linux (GCC) et Android (Clang du NDK).

### Test instable

`cyveyl_rhi_headless_regression` attendait 30 ms et comptait sur un changement de date du fichier. Il
a échoué 1 fois sur 61 sous Linux. Il avance maintenant explicitement la date du fichier de 2 s
(`std::filesystem::last_write_time`).

## 2. Ce qui est vérifié (phases 4 et 5 ensemble)

| Variante | Construction | Tests |
|---|---|---|
| Windows Release | 0 avertissement | 19/19 ; test RHI 5/5 |
| Windows Debug | 0 avertissement | 19/19 |
| Windows ASan | 0 avertissement | 19/19 |
| Linux statique (WSL, llvmpipe, sans validation) | **0 avertissement** (1142 avant) | 19/19 ; exemple externe construit et lancé |
| Android arm64-v8a | **0 avertissement** (1350 avant) | voir la section 3 |

- **Empreintes : les 131 sont identiques à la phase 3**, après la phase 4 et après la phase 5.

Debug et ASan sont construits sur les dépendances reconstruites depuis leur dernier commit
(CySkalyr `a5263db`, Cyprism `ebaf5b0`, CySokl `6893421`), avec la validation Vulkan.

## 3. Tests GPU sur le Quest 3

### Méthode

- Les tests GPU lisent leurs shaders à des chemins Windows compilés en dur (`<build-host-path>`). Sous
  Android, ce sont des chemins relatifs : je les ai recréés sous `/data/local/tmp/cyveyl-q3`, sans
  modifier le dépôt.
- Le build Android est construit **sans validation** (`CYVEYL_ENABLE_VALIDATION=OFF`) : il n'y a de
  couche Khronos ni dans le NDK ni sur le casque.

### Résultats : 5 tests sur 19 passent

| Test | Résultat |
|---|---|
| `contracts`, `cyskalyr_link_contracts`, `neural_contracts`, `upload_formats`, `rhi_headless` | passent |
| 13 tests GPU (visibilité, BSDF, raster/PT, PT temps réel, streaming, picking, matériaux avancés, async, cinématique, nouvelle génération, WBOIT, extensions, fonctions AAA) | **plantage (SIGSEGV)** |
| `neural_op_parity` | échoue : 2 convolutions F16 |

### Le plantage existait avant le portage

- La pile d'appels pointe dans `/vendor/lib64/libllvm-qgl.so`, **le compilateur de shaders du pilote
  Adreno**, pendant la création d'un pipeline (déréférencement d'un pointeur nul).
- J'ai écrit une sonde Android, hors du dépôt (`phase4/quest3/probe/`). Elle crée un pipeline compute
  par fichier `.spv`, un processus par fichier.
- **Les mêmes 16 shaders compute font planter le compilateur avec le SPIR-V de la phase 0 (1.0.0) et
  avec celui de la 2.0.0** : `ClusterCull`, `ClusterCullPass1`, `ClusterCullPass2`,
  `ClusteredLights`, `DagCutGpu`, `DdgiTraceProbes`, `DdgiUpdateIrradiance`, `DdgiUpdateVisibility`,
  `DebugVisualize`, `DepthOfField`, `ExtHookSim`, `Gtao`, `HizSsr`, `HybridLighting`,
  `MassiveInstanceCull`, `MipFeedback`. Les 15 autres shaders compute de cette partie de la liste
  passent.
- Deux fois de suite, le casque a redémarré pendant la sonde. Correction après relecture des
  résultats : `MotionBlur.cs.spv` **passe** ; la coupure survient sur le fichier suivant,
  `NnConv2dCoopMatF16.cs.spv`, un shader à matrices coopératives que l'Adreno 740 ne gère pas (le
  runtime neuronal ne le charge jamais sur ce casque). Je n'ai pas sondé la suite pour ne pas le
  relancer en boucle.
- La sonde, la procédure et les résultats sont rangés dans `tools/quest3-adreno/`.

Ce n'est donc pas une régression du portage. **Cyveyl ne tourne pas sur le pilote du Quest 3**, et
c'était déjà le cas en 1.0.0. Je n'ai pas cherché le motif commun aux shaders fautifs : c'est un
chantier de portabilité à part.

### `neural_op_parity`

Sur l'Adreno 740, il n'y a pas de matrices coopératives, donc la variante par défaut est la variante
scalaire F16. Deux convolutions F16 sur une vingtaine dépassent la tolérance :
- `k1 s2 [7,33,3]→40` : 1 valeur, jusqu'à 597 ulp ;
- `k3 s1 [9,70,12]→80 ReLU` : 3 valeurs, jusqu'à 720 ulp.

Toutes les variantes F32 passent. Le runtime N0 est expérimental, et le portage ne l'a pas touché
au-delà de `Half.h`, identique sur ses 2^32 entrées. Je n'ai pas cherché la cause : elle tient
probablement à la précision F16 du pilote.

## 4. Ce qui n'est pas vérifié

- Les tests GPU avec validation sous Linux et sur le Quest 3 : aucune des deux plateformes n'a la
  couche Khronos.
- Les shaders compute du Quest 3 après `MotionBlur`, et les shaders graphiques.
- Les préfixes installés ne sont pas refaits (décision 1).

## 5. Ce qui change pour CyVekyr et CyNebyr

- Rien dans l'API ni dans les résultats.
- La documentation installée (`share/Cyveyl/Documentation`) décrira la 2.0.0 à la prochaine
  installation.
- **Sur Quest 3, les passes GPU de Cyveyl ne se créent pas.** Ce n'est pas nouveau, mais CyNebyr et
  CyVekyr doivent le savoir s'ils visent ce casque.

## 6. Ce qui manque dans les bibliothèques

Rien.

## 7. Décisions qui te reviennent

1. **Préfixes installés.** Les en-têtes de `GpuScene` et `RtScene` ont changé depuis la 2.0.0
   installée (membres privés, taille des classes), et les drapeaux de compilation aussi.
   *Recommandation* : version **2.0.1**, puis les trois préfixes réinstallés de la même façon qu'en
   phase 3.
2. **Commits.** *Recommandation* : trois commits.
   - « Keep the per-frame instance tables between frames (migration phase 4) » : `GpuScene`,
     `RtScene`, `MIGRATION-phase4.md`.
   - « Silence vendored headers and fix the Vulkan flag conditionals » : `CMakeLists.txt` et les
     trois fichiers du RHI.
   - « Update the documentation for 2.0.0 (migration phase 5) » : docs, manuel régénéré, test RHI,
     `MIGRATION-phase5.md`.
3. **Le Quest 3.** *Recommandation* : en faire un chantier à part, après le portage. D'abord trouver
   ce qui fait planter `libllvm-qgl.so` dans ces 16 shaders, par exemple en réduisant `Gtao` ou
   `MipFeedback` jusqu'à l'instruction fautive, puis voir s'il faut contourner le motif dans Slang ou
   le signaler à Meta.
4. **Validation sous Linux** (rappel de la phase 3) : installer `vulkan-validationlayers` dans WSL.
