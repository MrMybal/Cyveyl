# Portage de Cyveyl sur CySokl / CySkalyr / Cyprism — Phase 0 : état de départ

Date : 2026-11-30. Aucun fichier suivi par git n'a été modifié, rien n'a été commité.
Rien n'a été écrit dans les dépôts CySokl, CySkalyr ou Cyprism : leurs sources ont été lues par
`git archive` (lecture seule) et construites dans `Cyveyl/build/deps/`.

## 1. Ce qui est fait

### Référence construite depuis des commits

| Élément | Version |
|---|---|
| Cyveyl | `4052eff` (HEAD de `feature/neural-n0`, N0 compris), arbre de travail propre hormis les rapports non suivis |
| Cyprism | 0.3.0, commit `a83ec5f` : dernier commit avant son portage. Le préfixe installé est passé en 0.4 et n'a plus `cyprisme/math/*.h` : Cyveyl actuel ne se construit plus contre lui. 0.3.0 a donc été reconstruit dans `build/deps/cyprism-a83ec5f/` (Release, Debug, ASan, Android) |
| Compilateur | MSVC 19.44.35219 (VS 2022), CMake 3.31.6 |
| GPU | NVIDIA GeForce RTX 3090, pilote 610.47, Vulkan 1.4.341 |
| Validation | `VK_LAYER_KHRONOS_validation` (`<validation-layer-directory>`), obligatoire dans les tests |

Dossiers : `build/phase0` (Release et Debug), `build/phase0-asan`, `build/phase0-install` (préfixe
de référence), `build/phase0-android`, et `~/cyveyl-migration/phase0` dans WSL.

### Programme d'empreintes, hors du dépôt

`build/migration-baseline/fingerprints/` (`main.cpp`, `CMakeLists.txt`) ; résultats dans
`build/migration-baseline/phase0/`.

- Il se construit contre le **préfixe installé** de Cyveyl. Il mesure donc l'API publique, celle que
  voit un client.
- Les scènes sont écrites une seule fois dans le repère d'avant le portage (mètres, +Y haut, −Z
  avant, main droite, c'est-à-dire `kOpenXrFrame`). Tout ce qui dépend de la version est regroupé
  dans un seul bloc, `namespace va`. En phase 2b, ce bloc convertira les entrées par
  `pointFromFrame` / `directionFromFrame`, et les images devront rester identiques au pixel près, au
  bruit flottant près.
- Les entrées (sphères, rotations) sont calculées avec `cyskalyr::sin` / `cos`, identiques dans
  toutes les phases.

| Empreintes | Contenu |
|---|---|
| 23 images | 4 scènes (Cornell, extérieure, extérieure à 1e7 m, extérieure avec verre) dans les 4 modes : Raster, Hybrid avec TAA sur 8 images, PT temps réel, PT offline 32 spp. Vues de débogage : normales, profondeur, albédo, vecteurs de mouvement. Brouillard volumétrique, VSM, SSR, rayons crépusculaires, FXAA, profondeur de champ, bloom et exposition automatique, WBOIT, réfraction. Images PPM et RGBA brutes, et planche-contact `phase0/run1/contact-sheet.png` |
| CPU | `GpuCameraData` de 6 caméras sur 4 images avec jitter (dont caméras verticales et à 1e7 m) ; matrices de vue, de projection et plans du frustum en flottants hexadécimaux dans `details.txt` ; Halton sur 64 images ; demi-flottants (65 536 motifs, plus un balayage f32) ; empreinte des maillages cuits ; données d'instances écrites par le CPU (5, 7 et 50 176 instances) ; tampon caméra |
| Comparaison | `cyveyl_fingerprints --compare <ref> <new>` : PSNR, écart maximal, nombre de pixels qui diffèrent de plus de 2 et de plus de 16 |

## 2. Ce qui est vérifié, et comment

| Plateforme / configuration | Résultat |
|---|---|
| Windows MSVC Release, validation obligatoire | **18/18** (21,3 s puis 19,9 s), 0 warning de compilation ; un test relancé à part affiche `enabled=1 errors=0 warnings=0` |
| Windows MSVC Debug | **18/18** (40,8 s), 0 warning |
| Windows MSVC ASan (Debug, `/fsanitize=address`, Cyprism 0.3 aussi sous ASan) | **18/18** (96,3 s), 0 warning |
| Empreintes | **3 passes identiques au bit près, images GPU comprises** : 2 avec validation, 1 sans. 0 erreur et 0 avertissement de validation. Le rendu est déterministe sur cette machine : tout écart dans une phase suivante est donc réel |
| Linux GCC 13.3 (WSL Ubuntu 24.04), Release | **Ne compile pas** (voir section 6). Avec une correction d'une ligne, appliquée seulement à la copie extraite dans WSL : tout compile ; 2/18 tests passent (les deux tests CPU), 16/18 sont sautés (code 77) |
| Android arm64-v8a, NDK r27, API 33, Release (construction seulement) | **Ne compile pas**, même ligne. Avec la même correction sur la copie extraite : les 5 bibliothèques se construisent, 0 erreur |

Les 16 tests GPU sont sautés sous Linux parce que WSL n'a ni la couche de validation ni de vrai GPU
(seulement llvmpipe), et qu'aucun `slangc` Linux n'est disponible.

Le recensement de l'agent Cyprism est confirmé à l'identique : 13 inclusions de `cyprisme/math`,
`Vec3` 84, `Mat4` 82, `Vec4` 69, `WorldPos` 43, `Quat` 30, `toCameraRelative` 17, `normalizeSafe` 13,
`Vec3d` 11, `multiply` 8, `mat4FromTrs` 6, `FrustumPlanes` 5. On compte aussi 87 appels `.at(a, b)`
à relire un par un, et 153 fonctions élémentaires `std::` (58 `sin`, 44 `cos`, 16 `sqrt`,
11 `log10`, 8 `pow`…). `<random>` n'apparaît que dans les deux tests neuronaux.

## 3. Empreintes et temps de référence

### Empreintes (extrait de `phase0/run1/fingerprints.txt`)

```
cpu.camera.all                 6759ad74baf1cb21
cpu.haltonJitter.64            9ba086aefed5582b
cpu.half.toFloat.all           9135ce51f868e623
cpu.half.fromFloat.sweep       1d618a8d5168dbf3
cpu.cookedAssets.contentHash   171bb79dc8e18503
cpu.outdoor.instanceData       fa94acf0e1e2d6f0   (identique à outdoorFar : le relatif caméra est exact)
cpu.many.instanceData          942f83f6a95b6454   (50 176 instances)
image.cornell.raster           09d83596cfdc3b28
image.cornell.ptOffline        24312701dad83f67
image.outdoor.raster           edc7efcbec29b6bb
image.outdoor.hybrid           27d487c727f9504d
```

### Temps

GPU, `cyveyl_measurements` à 1280×720, meilleure de 3 passes, sans validation
(`phase0/measurements-best.txt`) :

| Mode | Image GPU |
|---|---|
| Raster | 1,235 ms |
| Hybrid | 2,800 ms |
| PT temps réel | 3,899 ms |
| PT offline (1 spp) | 2,472 ms |

CPU, programme d'empreintes, meilleure de 3 passes de 21 appels, sans validation
(`phase0/timings-best.txt`) :

| Mesure | Meilleur | Meilleure médiane |
|---|---|---|
| `GpuScene::syncToGpu`, 50 176 instances : boucle chaude par instance, candidate de la phase 4 | 8,02 ms | 9,61 ms |
| Image complète à 192×144, Raster | 0,43 ms | 0,50 ms |
| Image complète à 192×144, PT offline | 1,13 ms | 1,21 ms |

Toutes les lignes sont dans `timings-best.txt`. À 192×144, une image complète prend 0,3 à 0,9 ms :
ce chiffre mesure surtout le coût CPU d'enregistrement et de soumission.

**À savoir pour lire les passes chronométrées.** Elles rendent des images de plus et décalent le
compteur d'images du renderer (jitter, graines de bruit). Leurs images ne servent donc pas de
référence, et l'en-tête du fichier le signale. Ce décalage donne d'ailleurs l'ordre de grandeur du
bruit dû au seul numéro d'image : environ 60 dB et un écart maximal de 6 en Raster, environ 39 dB en
Hybrid et 24 dB en Hybrid Cornell.

## 4. Ce qui n'est pas vérifié

- Aucun test GPU hors de Windows ; les images de référence viennent d'un seul GPU et d'un seul
  pilote.
- Linux et Android n'ont été vérifiés qu'avec la correction locale d'une ligne : la base telle
  qu'elle est commitée ne compile pas sur ces deux cibles. Android : construction seulement, aucune
  exécution sur un appareil.
- Pas de variante partagée de Cyveyl : il n'en a pas aujourd'hui, ses cibles sont statiques. Phase 1
  vérifiera la liaison de Cyveyl avec CySkalyr et CySokl statiques puis partagés.
- Les temps ont été pris sur une machine chargée par d'autres agents (meilleure de plusieurs passes).

## 5. Ce qui change pour ceux qui dépendent de moi (CyVekyr, CyNebyr)

Rien en phase 0.

## 6. Ce qui manque ailleurs, ou qui est cassé chez moi

- **Cyveyl (défaut préexistant, non corrigé)** : `src/rhi/vulkan/VulkanDevice.cpp:2765` appelle
  `std::max(needed, 1024ull * 1024ull)` avec `needed` de type `u64`. Sous Linux et Android, `u64`
  est `unsigned long`, et non `unsigned long long` : le compilateur ne trouve aucune surcharge.
  C'est la seule erreur sur les deux cibles. Correction : `std::max<u64>(…)`.
- **Cyveyl (défaut préexistant)** : `cmake/toolchains/android-arm64.cmake` exige la variable
  d'environnement `ANDROID_NDK_HOME`. `-DANDROID_NDK` n'est pas transmis aux `try_compile` (il
  manque `CMAKE_TRY_COMPILE_PLATFORM_VARIABLES`), alors que `scripts/build_android.py` passe
  justement `-DANDROID_NDK`.
- **Warnings hors Windows** : 2 039 `-Wmissing-field-initializers` sous GCC ; 1 490
  `-Wnullability-extension` et 280 `-Wmissing-field-initializers` sous Clang Android.
- **Cyprism (documentation)** : à `HEAD` (`5020511`), `docs/Conventions.md` décrit encore les
  mètres, Y en haut, la main droite et les faces avant anti-horaires ; `docs/ConsumerHandoff.md`
  annonce « v0.3.0 » et documente `cyprisme/math/Lwc.h` ; `VERSION.md` n'a pas d'entrée 0.4.0. Je
  me fierai aux en-têtes installés de 0.4. Ce n'est pas bloquant.
- **CySkalyr** : rien ne manque. 0.7.0 (`f8c373b`) est installé à la place de 0.6.0. Phase 1
  l'utilisera, et les variantes Debug et ASan seront reconstruites depuis `f8c373b`.

## 7. Décisions qui te reviennent

1. **Branche du portage.** N0 n'est que sur `feature/neural-n0`, pas sur `main`.
   *Recommandation* : créer `port/cyngine-base` depuis `feature/neural-n0`, pour que le runtime
   neuronal soit porté avec le reste.
2. **Les deux défauts Linux et Android.** *Recommandation* : les corriger en tête de phase 1, dans
   un commit à part, puis relever les empreintes CPU sous Linux. La phase 3 pourra alors installer
   les préfixes Linux et Android, et la comparaison partira d'une base qui compile partout. Aucun
   résultat Windows ne change.
3. **Tests GPU sous Linux.** WSL n'a ni la couche de validation ni de vrai GPU. *Recommandation* :
   l'accepter, et limiter Linux à la construction et aux tests CPU. L'autre choix est d'installer le
   paquet `vulkan-validationlayers` dans WSL (modification du système, avec ton accord) pour faire
   tourner les tests GPU sur llvmpipe, sans `slangc` Linux : ce n'est pas certain que ça marche.
4. **Tolérance de comparaison des images en phase 2b.** Le changement de repère fera passer les
   images par d'autres calculs flottants. *Recommandation* : identiques au bit près attendues pour
   la phase 2a, hors fonctions élémentaires ; pour la phase 2b, PSNR ≥ 50 dB et écart maximal ≤ 8
   sur les images sans accumulation temporelle, chaque écart plus grand étant expliqué. Les vues des
   normales du monde changent par construction, puisque leurs couleurs encodent les axes.
