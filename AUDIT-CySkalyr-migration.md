# Migration de Cyveyl vers CySkalyr — étape 1 : audit (30/11/2026)

Audit en lecture seule : aucun fichier de Cyveyl, CySkalyr, CySokl ou Cyprisme n'a été modifié. Les chemins sont relatifs à la racine des sources de Cyveyl sauf mention contraire.

---

## 0. Trois décisions à prendre avant tout code

| # | Question | Pourquoi | Options |
|---|---|---|---|
| D1 | **Quelle version de CySkalyr ?** | La demande vise 0.2.0, et c'est la version de HEAD (`0b1c23a`). Mais l'arbre de travail de CySkalyr contient des modifications non commitées (27 fichiers, ~1 600 lignes) qui le passent en **0.3.0**. Les quatre préfixes installés (`build/install*`, du 29/11) sont en **0.3.0**, et sa doc décrit le contrat 0.3.0. CySokl est bien en 0.2.0. | (a) cibler 0.3 (`find_package(CySkalyr 0.3)`), en sachant que ce qui est installé n'est pas commité ; (b) revenir à 0.2.0 : il faudrait que tu commites ou ranges l'état 0.3 de CySkalyr, puis reconstruire les préfixes. Je ne peux pas le faire sans toucher son arbre suivi. |
| D2 | **Et Cyprisme ?** | Cyveyl n'a **aucun** type mathématique à elle : elle utilise ceux de Cyprisme (`cyprisme/math/Vectors.h`, `Bounds.h`, `Lwc.h`). Cyprisme ne dépend pas de CySkalyr. Ses types traversent toute la frontière : `RawMesh` (32 générateurs de tests, sandbox, exemples), assets (bornes, os en `Mat4`), import glTF (`Mat4d`), `WorldPos`/`SectorCoord`, structures GPU partagées. | (a) **migrer Cyprisme d'abord**, puis Cyveyl sans couche de conversion ; (b) migrer Cyveyl seule, avec des conversions explicites à la frontière Cyprisme (un seul endroit par flux), à supprimer quand Cyprisme migrera. |
| D3 | **Quelles conventions ?** | Elles diffèrent toutes, sauf le stockage des matrices et l'espace clip (§3). | Voir §3.1 : (A) adopter CySkalyr en interne et convertir aux entrées externes ; (B) types CySkalyr, conventions Cyveyl conservées ; (C) variante de (A) en deux temps. |

Mes recommandations :
- **D1** : (a) si l'état 0.3 de CySkalyr est voulu, sinon (b).
- **D2** : (a), parce que Cyprisme détient les données (maillages, assets, glTF) et leur repère.
- **D3** : (A), en coordination avec Cyprisme.

---

## 1. Inventaire des maths utilisées par Cyveyl

### 1.1 Types et fonctions de Cyprisme

Les appels sont toujours qualifiés `cyprisme::` : il n'y a ni `using`, ni alias. « Pub » désigne `include/cyveyl/**`.

| Symbole Cyprisme | Utilisations (Pub / src / tests / sandbox-exemples) | Équivalent CySkalyr (vérifié dans l'en-tête) | Différence |
|---|---|---|---|
| `Vec2` | 15 (6 / 6 / 2 / 1) | `Vec2` | — |
| `Vec3` | 84 (17 / 49 / 14 / 4) | `Vec3` (12 o) | constantes `forward/right/up` en Z haut |
| `Vec3d` | 11 (0 / 11 / 0 / 0) | `DVec3` | — |
| `Vec4` | 69 (32 / 35 / 2 / 0) | `Vec4` | **alignas(16)** au lieu de 4 |
| `Quat` | 30 (7 / 10 / 13 / 0) | `Quat` | **alignas(16)** ; même ordre (x, y, z, w) |
| `Mat4` | 82 (28 / 52 / 2 / 0) | `Mat4` | **alignas(16)** ; `at(row, col)` au lieu de `at(col, row)` ; pas de membre `m[]` |
| `Mat4d` | 3 (glTF) | `DMat4` | idem |
| `WorldPos` | 43 (26 / 13 / 2 / 2) | `DVec3` | — |
| `SectorCoord`, `kDefaultSectorSizeMeters`, `sectorToWorldPos` | 2 / 1 / 1 | **aucun** | voir §5 |
| `BoundingSphere` | 1 (Pub) | `Sphere` | — |
| `FrustumPlanes` | 5 | `Frustum` (6 × `Plane`) | même ordre L, R, B, T, Near, Far |
| `toCameraRelative(WorldPos, WorldPos)` | 16 | `toCameraRelative(const DVec3&, const DVec3&)` (`lwc/WorldCoords.h:62`) ; noyau `worldToCameraRelative` | même arrondi unique |
| `dot`, `cross`, `length` | 5, 6, 4 | `dot`, `cross`, `length` | ordre d'évaluation fixé `(x+y)+z` |
| `normalizeSafe` | 13 | `normalizeOr(v, fallback)` | seuil `minPositive` au lieu de `lenSq <= 1e-20` ; repli obligatoire (2 appels sans repli : `Renderer.cpp:646-647`) |
| `normalizeQuat` | 4 | `normalizeOr(q)` | seuil |
| `mat4FromTrs` | 6 | `Mat4::fromTRS(t, q, s)` / `Mat3x4::fromTRS` | **ne normalise pas q** : normaliser avant |
| `multiply` | 8 | `operator*` ; noyau `multiply` | même ordre (B appliqué d'abord) |
| `transformPoint` | 2 | `transformPoint(Mat4, Vec3)` ; f64 : `transformPoint(DMat4, DVec3)` | il n'existe pas de version mixte f64 × f32 |
| `Mat4::identity/translation/scale`, `Quat::identity` | 3 / 2 / 2 / 15 | `identity`, `fromTranslation`, `fromScale`, `Quat::identity` | renommages |
| `.at(c, r)` | 59 lignes (Renderer 31, Camera 24, RtScene 4) | `at(r, c)` | **arguments inversés**, à réécrire une à une |
| `.m[i]` | 8 lignes, dont un `memcmp(a.m, …)` | colonnes `c0..c3` / `operator[]` | — |

### 1.2 Code mathématique propre à Cyveyl (C++)

| Où | Quoi | Appels | Équivalent CySkalyr |
|---|---|---|---|
| `Camera.cpp:10, 143` | Halton (2,3), jitter TAA | 2 / 1 | **aucun** |
| `Camera.cpp:22` | `invertMat4` (identité si singulière) | 1 | `inverse` / `tryInverse` → `cysokl::Result` (pas de repli identité) |
| `Camera.cpp:74, 201` | `normalizePlane`, `extractFrustumPlanes` (Gribb-Hartmann, Z inversé) | 6 / 3 | `Frustum::fromViewProjection` |
| `Camera.cpp:101, 150` | base caméra, `viewMatrix` (main droite, −Z) | 1 / 3 | `lookRotation`, `viewMatrix(Vec3::zero(), q)` (repère +X) |
| `Camera.cpp:175` | perspective infinie en Z inversé, Y inversé, jitter | 3 | `perspectiveReversedZ(fov, aspect, near, ClipSpaceY::Down)` + jitter |
| `Camera.cpp:139` | `projectionScale` | 3 (streaming) | composition de `tan` |
| `GpuScene.cpp:19`, `RtScene.cpp:23` | inverse rigide avec échelle (1/s → 1 si \|s\| < 1e-8) | 2 + 1 | `inverseAffine` ; pas de repli échelle nulle |
| `GpuScene.cpp:35, 50` | `floatToHalfBits` par **troncature**, `packHalf2x16` | 1 / 2 | `floatToHalfBits` arrondit au plus proche (**bits différents**) ; `HalfVec2` |
| `GpuScene.cpp:936-947` | sphère transformée | 1 | `transformed(Transform, Sphere)` |
| `RtScene.cpp:14` | Mat4 → 3×4 lignes (`VkTransformMatrixKHR`) | 1 | `Mat3x4` (même disposition) |
| `Renderer.cpp:609, 625, 642` | perspective finie, ortho, look-at (ombres) | 1 / 1 / 2 | `perspectiveReversedZ(…, far, Down)`, `orthographicReversedZ` (prend des **largeurs totales**), `lookAt` |
| `Renderer.cpp:2849` | `sameMatrix` par `memcmp` | 1 | `operator==` (−0 et NaN se comportent autrement) |
| `GltfSceneLoader.cpp:23, 395, 557` | décomposition TRS (miroir sur **Z**), AABB f64, centre et rayon | 1 / 2 / 1 | `decompose(DMat4)` (miroir sur **X**), `DAabb` |
| `TextureManager.cpp:848, 863, 874, 97, 107` | f32 → f16 tronqué et saturé, RGBE, nombre de mips, réduction en boîte | 4 / 1 / 1 / 3 / 1 | f16 : `floatToHalfBits` (bits différents) ; le reste : **aucun** (code métier) |
| `TextureManager.cpp:780, 1103, 1162` | normal map, environnement HDR, LUT procéduraux (sin, cos, pow, luminance Rec.709) | 1 / 1 / 1 | `sinCos`, `pow`, `luminance(Color)`, `smoothstep` |
| `include/cyveyl/neural/Half.h` | `floatToHalf`, `halfToFloat`, `roundToHalf`, `halfUlp` (ajoutés au jalon N0) | 1 + 31 tests | les trois premiers : `floatToHalfBits`, `halfBitsToFloat`, `Half` (même arrondi) ; `halfUlp` : **aucun** |
| `src/neural/ReferenceExecutor.cpp:17, 19` | sigmoïde (`std::exp`), `std::tanh` | 1 / 1 | `exp` ; **tanh : aucun** |
| tests (11 fichiers) | PSNR, écart-type, luminance moyenne, bruit | — | **aucun** (`log10` absent) |
| sandbox, exemples, tests | 32 générateurs de maillages ; π écrit en littéral 17 fois | — | `sinCos`, `Constants<f32>::pi` |

`<cmath>` : 209 appels `std::` dans 31 fichiers (TextureManager 20, Renderer 8, GpuScene 8, Camera 6, glTF 6, sandbox 12, tests ~150).

`<random>` : uniquement dans les tests neural (`mt19937` + `uniform_real_distribution`). À remplacer par `cyskalyr::uniform` sur `cysokl::Pcg32`. Les séquences d'entrée changeront, sans effet sur les résultats puisque la référence est recalculée à l'exécution.

---

## 2. Où ces types apparaissent

- **API publique** :
  - `Camera.h` (positions, `lookAt`, matrices, `FrustumPlanes`, jitter) ;
  - `GpuScene.h` (`InstanceDesc`, `updateInstanceTransform`, `localSphere`) ;
  - `Lights.h` (`LightDesc`, `DecalDesc`) ;
  - `GltfSceneLoader.h`, `StreamingManager.h`, `SkeletalRefitPipeline.h` (palettes `Mat4`, readback `Vec4`) ;
  - `VisibilityBufferPipeline.h`, `Renderer.h` ;
  - `FrameBlackboard.h` (`CameraUniformsSnapshot`, visible des extensions externes).
- **Tampons GPU et shaders** : 19 structures (§4). Les shaders Slang n'utilisent pas `float4x4` : ils passent par `Mat4Col` (4 colonnes `float4`) et `mulMat4` (M·v), en layout scalaire.
- **Formats de fichiers et sérialisation** : Cyveyl ne sérialise **aucun** type mathématique.
  - KTX2, `.cube`, `.hdr`, captures `.bmp`/`.ppm` et cache de pipeline ne contiennent que des octets ou des floats bruts.
  - Les assets Cyprisme et l'import glTF passent par Cyprisme.
- **Réseau** : aucun.
- **Tests, sandbox, exemples** : comptes au §1.1 ; `RawMesh` est construit dans 32 générateurs.

---

## 3. Conventions : Cyveyl (et Cyprisme) face à CySkalyr

| Sujet | Cyveyl / Cyprisme (preuve) | CySkalyr | Écart |
|---|---|---|---|
| Repère | **main droite, +Y haut, −Z avant, +X droite** (`Camera.cpp:150-173`, doc Cyprisme « right-handed Y-up ») | main gauche, +X avant, +Y droite, +Z haut | **différent** |
| Unité de longueur | **mètre** (planète 6 371 000, secteur 1e6 m, near 0,05, LWC 1e11 m) | 1 unité = 1 cm | **différent (×100)** |
| Matrices | vecteurs colonnes, stockage par colonnes, `at(col,row)`, translation dans les floats 12-14, `multiply(a,b)` applique b d'abord | idem, mais `at(row,col)` | identique en mémoire ; seul l'accès diffère |
| Quaternions | (x, y, z, w), w = 1 ; **aucun produit de quaternions** dans le code | (x, y, z, w), Hamilton, `a*b` applique b d'abord | compatible |
| Sens de rotation | règle de la main droite (repère main droite) | règle de la main gauche | suit le repère |
| Angles | radians partout (`fovYRadians`, cônes, roulis, lacet) | radians (`Rotator` en degrés) | identique |
| Espace vue | main droite, **−Z avant** ; les shaders lisent la profondeur en `-view.z` | repère caméra, **X avant** | **différent** |
| Espace clip | Z inversé [0,1], far infini, **Y inversé dans la projection** (Vulkan), comparaison `>=`, clear 0 | Z inversé [0,1], far infini, `ClipSpaceY` explicite | identique avec `ClipSpaceY::Down` |
| Précision du monde | `WorldPos` f64 (= `DVec3`) ; GPU en f32 relatif à la caméra (caméra en 0,0,0) | f64 monde, f32 relatif caméra | identique |
| glTF | importé **sans conversion** (même repère que Cyveyl) | `kGltfFrame` : main droite, Y haut, mètres → conversion nécessaire | à convertir |

### 3.1 Options pour les conventions (D3)

| Option | Principe | Coût | Risque |
|---|---|---|---|
| **A. Adopter CySkalyr en interne** (recommandée) | Tout Cyveyl passe en Z haut, X avant, main gauche, cm. Conversion à l'entrée seulement : glTF via `conventions/CoordinateSystems.h` (`kGltfFrame`), et assets Cyprisme tant que Cyprisme n'a pas migré. | Gros chantier, au-delà des types. **Shaders** : ciel, nuages et atmosphère (`dir.y`), brouillard en hauteur, replis `float3(0,1,0)`, matrice d'instance massive `Ry`, profondeur de vue `-view.z` → `view.x` (7 fichiers). **C++** : caméra, vues d'ombres, extraction de frustum. **Unités** : toutes les valeurs par défaut en mètres (GTAO, SSR, clusters, splits CSM, DDGI, brouillard, near, rayons de lumière, planète, LWC). Sandbox, exemples, scènes de test. | Moyen. Tous les tests comparent à l'exécution (§6), donc une erreur de repère se voit en PSNR ou en image, sans référence figée à régénérer. |
| B. Types CySkalyr, conventions Cyveyl | Changer seulement les types. | Faible. | Contraire au but (« mêmes conventions »). Les fonctions de CySkalyr (`viewMatrix`, `perspectiveReversedZ`, `Frustum`, `lookRotation`, `Vec3::up()`) supposent leur repère : il faudrait garder des versions maison, ce qui est interdit. |
| C. A en deux temps | D'abord les types (conventions inchangées, fonctions maison de caméra conservées provisoirement), puis la bascule de repère en un seul lot. | A + une étape intermédiaire. | Garde temporairement deux vocabulaires dans le code caméra. |

---

## 4. Disposition mémoire (Vec4, Quat, Mat4 alignés sur 16 dans CySkalyr, sur 4 dans Cyprisme)

| Structure | Effet |
|---|---|
| `GpuCameraData`, `GpuMeshHeader`, `GpuInstanceData`, `CompactInstanceData`, `GpuMassiveBatchHeader`, `GpuLight`, `GpuDecal`, `GpuSkyParams`, `GpuMaterial`, `GpuRtInstanceData`, `GpuPickResultData`, `ResolveScenePointers`, `VsmParamsGpu`, `DdgiUpdateParamsGpu`, `StereoMultiviewParamsGpu`, `DagCutParamsGpu`, palettes d'os et flux RT | **Inchangé** : chaque `Vec4`/`Mat4` est déjà à un offset multiple de 16. |
| **`VolumetricFogParamsGpu`** (`Renderer.cpp:352`) | **Casse.** 5 × u64 (40 o) suivis de `Mat4 cascadeViewProj[4]` : les matrices passent de l'offset 40 à 48 et la taille de 424 à 432, alors que Slang (layout scalaire) les attend à 40. Les `static_assert` (`Renderer.cpp:700-705`) l'arrêtent à la compilation. Correctif : un `u64` de bourrage explicite, des deux côtés (C++ et `VolumetricFog.slang`). |
| `ShadowPushConstants` (104 → 112 o), `HybridParamsGpu` (184 → 192 o) | Offsets inchangés, seul le bourrage de fin grandit : bénin (≤ 128 o pour les push constants). |
| `GpuDdgiVolume` | alignof 4 → 16, offsets inchangés. |
| `CameraUniformsSnapshot` (`FrameBlackboard.h`, ABI des extensions) | 504 → 512 o : **changement d'ABI publique**. |
| `DagCutParamsGpu` | aucun `static_assert` aujourd'hui : à ajouter. |

Avertissement MSVC C4324 (bourrage dû à `alignas`) attendu sur 4 structures. Il est déjà désactivé pour `FrameContext`.

Les octets des matrices ne changent pas : les deux bibliothèques stockent par colonnes, translation dans les floats 12-14. `Mat4Col` et `mulMat4` côté Slang restent valides. `mat4ToRowMajor3x4` produit exactement la disposition de `Mat3x4`.

---

## 5. Manques constatés dans CySkalyr

Conformément aux règles, rien n'est réimplémenté localement. Le tableau distingue les vrais manques mathématiques du code métier de Cyveyl, qui reste dans Cyveyl.

| Manque | Signature souhaitée | Cas d'usage | Où dans Cyveyl |
|---|---|---|---|
| `tanh` | `constexpr f32 tanh(f32)`, `constexpr f64 tanh(f64)` (déterministe, comme `exp`) | activation Tanh de la référence CPU du runtime neuronal | `src/neural/ReferenceExecutor.cpp:19` |
| `exp2` | `constexpr f32 exp2(f32)` / `f64` | exposition `exp2(exposureBias)` | `Renderer.cpp:3290, 5578, 6038` |
| `log2`, `log10` | `constexpr f32 log2(f32)`, `log10(f32)` (+ f64) | courbe AgX de référence ; métriques PSNR des tests | `tests/UploadAndFormatsRegression.cpp:178`, `computePsnr` (11 tests) |
| `ldexp`, `frexp` | `constexpr f32 ldexp(f32, i32)`, `constexpr f32 frexp(f32, i32*)` (+ f64) | encodage RGBE `.hdr` ; tests half | `TextureManager.cpp:863-886`, `tests/NeuralContracts.cpp` |
| Séquence à faible discrépance | `constexpr f32 halton(u32 index, u32 base)` et/ou `Vec2 halton23(u32 index)` (`random/` ou `extra/`) | jitter TAA sous-pixel | `Camera.cpp:10, 143` |
| Coordonnées de secteur pour les grands mondes | `struct SectorCoord { i64 x, y, z; DVec3 local; }`, `DVec3 toWorld(SectorCoord, f64 sectorSize)` | API publique `Camera::setSectorPosition` (aujourd'hui fournie par Cyprisme) | `Camera.h:50-51`, `Camera.cpp:91` |
| Empaquetage half par paire | `constexpr u32 packHalf2x16(Vec2)` / `Vec2 unpackHalf2x16(u32)` (équivalents de GLSL) | direction de spot compressée dans `GpuLight` | `GpuScene.cpp:50` |
| `halfUlp` | `constexpr f32 ulp(Half)` ou `f32 halfUlp(f32)` | tolérances des tests de parité f16 | `tests/Neural*.cpp` |
| `linearToSrgb` en f64 | `constexpr f64 linearToSrgb(f64)` | référence AgX des tests | `tests/UploadAndFormatsRegression.cpp:185` |
| Inverse avec repli | (au choix) `Mat4 inverseOr(const Mat4&, const Mat4& fallback)` | `invViewProj` toujours défini | `Camera.cpp:22` (sinon : `tryInverse` + gestion locale) |

**Code métier qui reste dans Cyveyl**, écrit avec les types de CySkalyr :
- encodage RGBE ;
- nombre de mips et réduction en boîte ;
- métriques d'image des tests (PSNR, etc.) ;
- générateurs de maillages ;
- `projectionScale` ;
- inverse rigide avec repli sur échelle nulle.

L'encodage octaédrique des normales reste chez Cyprisme.

---

## 6. Déterminisme

- **Aucune empreinte, aucun fichier de référence, aucun rejeu, aucune valeur attendue figée.** Tous les tests comparent à l'exécution : deux rendus GPU entre eux (PSNR), ou un rendu GPU à une référence CPU recalculée dans le même processus, avec des tolérances. La marge la plus serrée est de 0,5 dB (`RasterVsPathTrace`) ou de 1 ulp f16 (neural). **Aucune référence n'est à régénérer.** Un changement de bits de la maths CPU ne doit faire échouer aucun test ; s'il en fait échouer un, c'est le signe d'une erreur de convention.
- Bits CPU qui **changeront** avec la migration (aucun n'est figé dans un test) :
  - `floatToHalfBits` arrondit au plus proche au lieu de tronquer (`GpuScene.cpp:35`, `TextureManager.cpp:848`) : différence d'au plus 1 ulp f16 sur les spots et les exports RGBA16F ;
  - `tan`, `sqrt`, `sin`, `cos`, `pow` déterministes au lieu de la bibliothèque C : matrices de projection, plans de frustum, textures procédurales, LUT ;
  - décisions de streaming : `selectDagCut` compare une erreur en pixels issue de `tan` à un seuil, donc les pages chargées peuvent changer en limite de seuil ;
  - seuils de `normalizeOr`, décomposition glTF (miroir sur X au lieu de Z).
- **Options de compilation** :
  - aucun fast-math, `/fp:fast`, `-Ofast`, `-march=native` ni `/arch` ;
  - MSVC est en `/fp:precise` ;
  - **aucun `-ffp-contract=off`** aujourd'hui : le build Android (Clang NDK, contraction activée par défaut) n'est donc pas identique au bit près au x64. CySkalyr propagera l'option.
- Aléatoire CPU : Halton et graines entières, déterministes ; `mt19937` uniquement dans les tests neural.

---

## 7. Référence des tests avant toute modification

État de départ : `main` + `feature/neural-n0` (`4052eff`), arbre propre, VS 2022, RTX 3090, couches de validation Khronos (`VK_LAYER_PATH`).

| Configuration | Résultat |
|---|---|
| `windows-x64-tests` Release (`CYVEYL_ENABLE_NEURAL=ON`) | **18/18**, 0 erreur de validation, 0 warning |
| `windows-x64-tests` Debug (`CYVEYL_ENABLE_NEURAL=ON`) | **18/18**, 0 warning |
| `CYVEYL_ENABLE_NEURAL=OFF` (Release, compilation seule) | 0 erreur, 0 warning ; 16 tests (exécutés pendant l'audit précédent, 16/16) |
| `scripts/validate.py --run-examples --run-sandbox-headless` | réussi lors de l'audit du 29/11 (3 exemples, sandbox headless, consommateur externe) |

Plateformes validées par ce dépôt :
- **Validé** : uniquement Windows / MSVC (Release et Debug).
- **Compilé mais jamais testé** : Android (`build_android.py`, `CYVEYL_BUILD_TESTS=OFF`).
- **Hors validation** : le preset `portable` (Ninja) n'est pas validé ; Linux et macOS jamais.

---

## 8. Plan de migration (après accord sur D1-D3)

Chaque étape laisse le dépôt constructible, avec le ctest Release + Debug complet et `validate.py` passés.

1. **Construction.**
   - `find_package(CySkalyr <D1> CONFIG REQUIRED)`, lier `CySkalyr::CySkalyr` à `CyveylRhi`/`CyveylCore`.
   - Préfixes statiques, plus variantes Debug et sanitizer de CySokl dans `build/deps`, sur le modèle de `CySkalyr/scripts/build.py`.
   - Test `cyveyl_cyskalyr_contracts` : `floatEnvironmentIsStrict()`, `libraryFloatEnvironmentIsStrict()`, `linkedVersion() == kCySkalyrVersion`.
   - Aucun type changé à cette étape.
2. **Frontière Cyprisme** (si D2 = b) : un seul fichier de conversion par flux (`RawMesh`, assets, glTF, `WorldPos`). Sans objet si Cyprisme migre d'abord.
3. **Types sans changement de convention** :
   - `cyprisme::Vec*/Quat/Mat4` → `cyskalyr::` dans `src/` puis dans l'API publique ;
   - `.at(c,r)` → `.at(r,c)` ;
   - bourrage de `VolumetricFogParamsGpu` (C++ + Slang) et `static_assert` manquants ;
   - les tests doivent rester verts sans changement.
4. **Fonctions** :
   - `cyskalyr::sin/cos/tan/sqrt/pow`, `normalizeOr`, `Frustum::fromViewProjection`, `Mat3x4` pour la TLAS, `floatToHalfBits` (changement de bits signalé §6) ;
   - `<random>` → `cyskalyr::uniform` + `cysokl::Pcg32` dans les tests ;
   - suppression de `include/cyveyl/neural/Half.h` au profit de `extra/Half.h`.
5. **Bascule de repère et d'unités** (si D3 = A) : caméra, vues d'ombres, shaders (ciel, brouillard, profondeur `view.x`, replis Z haut, instances massives), valeurs par défaut ×100, conversion glTF via `kGltfFrame`, sandbox, exemples, scènes de test. **C'est le seul lot qui change l'image** : il sera validé par les PSNR existants et par une capture visuelle.
6. **Manques** : intégrer les fonctions ajoutées à CySkalyr (§5) dès qu'elles existent. D'ici là, les endroits concernés restent marqués et listés, sans implémentation locale.
7. **Nettoyage et documentation** :
   - vérifier qu'il ne reste plus aucun `cyprisme::` mathématique, aucun `std::sin` dans le code reproductible, aucune bibliothèque de maths tierce ;
   - README, `docs/`, `VERSION.md` (changement d'API publique → version mineure : 1.1.0, ou 2.0.0 si le repère change).
