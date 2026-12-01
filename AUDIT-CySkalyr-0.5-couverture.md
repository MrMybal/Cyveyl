# Cyveyl → CySkalyr 0.5 : couverture des besoins (30/11/2026)

Suite de [AUDIT-CySkalyr-migration.md](AUDIT-CySkalyr-migration.md).

- **Aucun fichier suivi n'a été modifié**, ni dans Cyveyl, ni dans CySkalyr, CySokl ou Cyprism.
- **Programme de preuve** : `build/cyskalyr-probe/` (dossier de build, non suivi).
- **Résultats bruts** : `build/cyskalyr-probe/probe-result.txt`.

> **Verdict : prête à migrer, sauf sur l'ordre.** CySkalyr 0.5 couvre tous les besoins de Cyveyl : rien ne manque plus, et rien ne bloque. En revanche, la bascule des types de l'API publique et celle du repère et des unités attendent Cyprism, parce que les maillages, les assets et l'import glTF viennent de Cyprism, dans son repère.

---

## 1. Couverture des manques du premier rapport

Chaque nom et chaque signature ont été lus dans `../CySkalyr/include/cyskalyr/` (commit `dde36bf`, arbre propre, préfixes en 0.5.0).

| Besoin (premier rapport) | Statut | Nom exact, en-tête, signature | Écart et conséquence pour Cyveyl |
|---|---|---|---|
| `tanh` | **couvert** | `core/Math.h:1202/1221` `constexpr f64 tanh(f64)`, `constexpr f32 tanh(f32)` ; `core/FastMath.h:91` `fast::tanh` | — |
| `exp2` | **couvert** | `core/Math.h:1102/1115` `constexpr f64/f32 exp2(...)` ; `fast::exp2` | — |
| `log2`, `log10` | **couvert** | `core/Math.h:1121/1139`, `1148/1164` ; `fast::log2`, `fast::log10` | — |
| `ldexp`, `frexp` | **couvert, avec un écart** | `core/Math.h:1267/1283` `constexpr f64/f32 ldexp(x, int)` ; `1244/1260` `constexpr FrexpResult<T> frexp(T)` | `frexp` rend une structure `{mantissa, exponent}` au lieu d'un `int*` : il faut réécrire les deux appels RGBE (`TextureManager.cpp:863-886`). Les bits sont identiques (§2). |
| Halton | **couvert, avec un écart** | `random/Sequences.h:79` `constexpr f32 halton(u32 index, u32 base)` ; `:92` `constexpr Vec2 halton2D(u32)` | La valeur est arrondie correctement : en base 3, jusqu'à 3 ulp d'écart avec la boucle f32 de `Camera.cpp:10`. Le jitter TAA change de 4 ulp au plus sur 1 phase sur 16 (§2). |
| Secteurs | **couvert, avec un écart** | `lwc/Sectors.h:38` `struct SectorCoord` (i64 x, y, z), `sectorOf`, `sectorOrigin`, `localInSector`, `worldFromSector`, `sectorShift`, `kDefaultSectorSize = kDefaultOriginCell` | La position locale n'est plus dans le secteur : f64 via `sectorOrigin(s, size) + DVec3`, ou f32 via `worldFromSector(s, Vec3)`. La taille par défaut passe de 1 000 000 m (Cyprisme) à 65 536 cm (655 m). `Camera::setSectorPosition` change donc de signature et de valeur par défaut (décision 4). |
| `packHalf2x16` | **couvert** | `extra/Half.h:161/164` `constexpr u32 packHalf2x16(f32, f32)` / `(const Vec2&)` ; `:167` `unpackHalf2x16` | Bits différents de `GpuScene.cpp:50` : l'arrondi se fait au plus proche au lieu de tronquer, et les sous-normaux sont conservés (§2). |
| `halfUlp` | **couvert** | `extra/Half.h:175` `constexpr f32 halfUlp(f32)` | Identique sur les 2^32 entrées (§2). |
| `linearToSrgb` en f64 | **couvert, avec un écart** | `extra/Color.h:52` `constexpr f32 linearToSrgb(f32)` (f32 seulement) | Seul un test l'utilise (référence AgX, `tests/UploadAndFormatsRegression.cpp:185`). L'écart avec la version f64 est de 4,8e-8, contre une tolérance de test de 2,5/255 : la version f32 suffit. **Pas de demande.** |
| Inverse avec repli identité | **couvert, avec un écart** | `linear/Mat4.h:281` `cysokl::Result<TMat4<T>> tryInverse(const TMat4<T>&)` ; `:250` `inverse` | Pas de repli intégré : `tryInverse` renvoie l'erreur `SingularMatrix`, et l'appelant (`Camera.cpp:22`, `invViewProj`) choisit l'identité. C'est une gestion d'erreur, pas une réimplémentation. **Pas de demande.** |
| `normalizeOr` avec seuil | **couvert** | `linear/Vec3.h:171` `normalizeOr(v, fallback, T minLength)` ; `linear/Quat.h:176` | Le seuil `1e-20` sur la longueur au carré de `normalizeSafe` s'exprime en `minLength = 1e-10` : comportement reproduit (vérifié §2). |
| Repère de l'existant | **couvert** | `conventions/CoordinateSystems.h:78` `kOpenXrFrame` = main droite, +X droite, +Y haut, −Z avant, mètres | C'est **exactement le repère actuel de Cyveyl**. `pointFromFrame`, `directionFromFrame`, `rotationFromFrame`, `matrixFromFrame` font la conversion. Vérifié par le calcul (§2). |
| glTF | **couvert** | `kGltfFrame` (`:72`) ; `linear/Decomposition.h:118` `decompose(const TMat4<T>&)` → `TDecomposition<T>{transform, shear, mirrored}` | Un miroir ressort sur l'échelle **X** (sur Z dans `GltfSceneLoader.cpp:23`). La matrice reconstruite est équivalente (§2). |
| Fonctions rapides | **couvert** | `core/FastMath.h` : `cyskalyr::fast::sin/cos/sinCos/tan/tanh/exp/exp2/log2/log10/pow…` (gabarits sur `Real T`) | Sous MSVC, ce sont exactement les fonctions de la CRT (100 % identiques, §2). |

Ce qui reste du **code métier de Cyveyl**, écrit avec les types de CySkalyr : encodage RGBE, nombre de mips et réduction en boîte, métriques d'image des tests (PSNR, etc.), générateurs de maillages, `projectionScale`, inverse rigide avec garde sur une échelle nulle. Aucun ne justifie un ajout à CySkalyr. Les noyaux d'animation, le bruit et les autres éléments listés comme absents ne concernent pas Cyveyl.

**Encore manquant : rien.**

---

## 2. Écarts mesurés (programme `build/cyskalyr-probe`)

**Méthode du programme** :
- `find_package(CySkalyr 0.5 CONFIG REQUIRED)` sur le préfixe statique Windows (`CySkalyr/build/install` + `CySokl/build/install`), et `Cyprisme::Runtime` ;
- liaison de `CyveylCore.lib` (Release) pour appeler la vraie `Camera` de Cyveyl ;
- copies mot pour mot des helpers internes de Cyveyl (namespaces anonymes), avec fichier et ligne d'origine dans `CyveylCopies.cpp` ;
- MSVC 19.4x, `/W4`, Release.

**Environnement** : `linkedVersion() == kCySkalyrVersion == 0.5.0`, `floatEnvironmentIsStrict() == libraryFloatEnvironmentIsStrict() == true`.

### 2.1 Identiques au bit près

| Comparaison | Jeu d'entrées | Résultat |
|---|---|---|
| `dot`, `cross`, `length` (f32 et f64) | 300 000 vecteurs | 100 % identiques |
| `toCameraRelative` (Cyprisme `WorldPos` / CySkalyr `DVec3`) | 300 000 positions à 1e11 m | 100 % |
| `sectorToWorldPos` / `sectorOrigin(s, 1e6) + local` | 100 000 secteurs | 100 % |
| `mat4ToRowMajor3x4` (TLAS, `RtScene.cpp:14`) / octets de `Mat3x4(Mat4)` | 100 000 matrices | 100 % |
| `sqrt` f32 et f64 | 200 000 + 200 000 | 100 % |
| `frexp` / `ldexp` f32 | 22 052 527 motifs | 100 % |
| `cyveyl::neural::floatToHalf` / `floatToHalfBits` | **2^32 motifs (exhaustif)** | 100 %, charge utile des NaN comprise |
| `halfToFloat` / `halfBitsToFloat` | 65 536 motifs | 100 % |
| `cyveyl::neural::halfUlp` / `halfUlp` | **2^32 motifs** | 100 % |
| Halton base 2 | index 0 à 1e6 | 100 % |
| `cyskalyr::fast::*` / CRT MSVC (`std::`) | tous les jeux ci-dessous | 100 % |

### 2.2 Différences et leur cause

| Comparaison | Écart | Cause |
|---|---|---|
| `tan` (fov/2), `cos` (cônes), `sin`/`cos` [0, 2π], `pow` (LUT, lobes), `exp`, `tanh` exacts / CRT | 98,4 à 99,99 % identiques, **≤ 1 ulp** | Fonction élémentaire différente : CySkalyr arrondit correctement, pas toujours la CRT |
| `exp2` exacte / CRT (exposition) | 61,75 % identiques, **≤ 2 ulp** | idem (`exp2f` de MSVC) |
| f64 `log10`, `log2`, `pow(x, 1/2.4)` exacts / CRT (tests) | 98,5 à 99,98 %, ≤ 1 ulp | idem |
| Halton base 3 | 47 % identiques, ≤ 3 ulp | Somme accumulée en f32 contre fraction exacte arrondie une fois (documenté par CySkalyr) |
| `Camera::haltonJitterNdc` (16 phases, 1080p) | 15/16 identiques, ≤ 4 ulp | idem : décalage de 1e-9 pixel, sans effet visible |
| `normalizeSafe` / `normalizeOr` | 44,5 % identiques, ≤ 1 ulp | Ordre des opérations (division ou multiplication par l'inverse) |
| `normalizeQuat` / `normalizeOr(Quat)` | 35,7 % identiques, ≤ 3 ulp | idem |
| Vecteurs minuscules (\|v\| de 2^-10 à 2^-45) | 12 cas sur 36 où un seul des deux renvoie le repli | Seuil : `lenSq <= 1e-20` contre « non normalisable ». **Comportement reproduit** avec `normalizeOr(v, repli, 1e-10)` (vérifié) |
| `mat4FromTrs` / `Mat4::fromTRS`, `multiply` / `operator*`, `transformPoint` | 37 à 44 % identiques ; écart relatif à la norme 3,6e-7, 1,3e-6, 1,6e-6 | Ordre des opérations : `((a+b)+c)+d` contre `(a+b)+(c+d)`. Les écarts en ulp affichés (jusqu'à 1,8e6) portent sur des éléments proches de 0 |
| `invertMat4` (`Camera.cpp:22`) / `inverse` | écart relatif 2,8e-7 | Algorithme différent (cofacteurs contre CySkalyr) |
| Matrice singulière | Cyveyl renvoie l'identité ; `tryInverse` renvoie `SingularMatrix` | Repli à garder chez l'appelant |
| `invertRigidScaleMat4` / `inverseAffine(fromTRS)` | écart relatif 3e-5 | Ordre des opérations (S⁻¹·Rᵀ·T⁻¹ composé contre inverse affine) |
| Échelle nulle | Cyveyl remplace 1/0 par 1 ; `inverseAffine` fait un assert | Garde métier à garder dans Cyveyl |
| Plans du frustum (Gauche, Droite, Bas, Haut, Proche) | écart ≤ 6e-8, même ordre | Normalisation |
| Plan lointain infini | Cyveyl `(0,0,0,1)`, CySkalyr normale nulle avec `d = 0,1` | Représentation différente ; les deux acceptent tout point. Même comportement |
| **Repère** : caméra Cyveyl (m, −Z) / CySkalyr (cm, +X) via `kOpenXrFrame` | NDC identiques à **2,1e-6** près (relatif) ; ombres (`lookAt` + perspective finie) à 1,3e-6 près | Correspondance confirmée par le calcul. Profondeur identique, `ClipSpaceY::Down` = l'inversion Y actuelle |
| **Caméra ou lumière quasi verticale** (\|forward·haut\| > 0,99) | NDC différentes (rotation de l'image autour de l'axe de visée) | **Comportement** : le vecteur « haut » de repli diffère (`Camera.cpp:103-106` et `Renderer.cpp:644` contre `lookRotation`/`lookAt`). Voir décision 2 |
| Décomposition glTF | Rotations identiques à 1e-6 (sans miroir). Reconstruction : Cyveyl 1,4e-6, CySkalyr 4,5e-15 | CySkalyr garde la rotation en f64. Un miroir ressort sur X au lieu de Z, la matrice est équivalente |
| `floatToHalfBits` / `GpuScene.cpp:35` (troncature) | 452 M motifs sur 2^32 diffèrent : 251 M d'1 ulp (arrondi), 184 M sous-normaux (mis à 0 chez Cyveyl), 16,8 M NaN (charge utile), 8 192 en bord de débordement | Troncature contre arrondi au plus proche |
| `packHalf2x16` (directions de spot) | 25 % identiques ; ≤ 1 ulp en plage normale, jusqu'à 1 014 ulp dans les sous-normaux (\|x\| < 6,1e-5) | idem : Cyveyl met les sous-normaux à 0 |
| `floatToHalfBits` / `TextureManager.cpp:848` (export RGBA16F) | En plus des écarts ci-dessus, tout \|x\| ≥ 65 520 donne 65 504 chez Cyveyl et l'infini chez CySkalyr | Saturation voulue par Cyveyl : voir décision 3 |
| `linearToSrgb` f32 / `srgbEncode` f64 (test) | 4,8e-8 | Précision f32 ; sans effet sur le test |

Aucune différence ne tient à une convention mal comprise : le repère, l'espace clip, le stockage des matrices et l'ordre des produits correspondent tous à la mesure.

---

## 3. Fonctions exactes ou rapides (décision 2) : proposition par usage

Toutes les fonctions élémentaires de Cyveyl côté CPU tournent une fois par image ou une fois au chargement, jamais dans une boucle chaude : le surcoût des fonctions exactes (×1,2 à ×8) est négligeable en valeur absolue. Les shaders (GPU) ne sont pas concernés.

| Usage (fichier) | Proposition | Raison |
|---|---|---|
| `tan` de la projection et `projectionScale` (`Camera.cpp:140, 178`) | **exact** | Alimente la sélection des pages DAG (`selectDagCut`), le picking renvoyé à l'application et la clé de remise à zéro de l'accumulation du path tracing : des décisions qui doivent se reproduire |
| `sqrt` (plans du frustum, longueurs, glTF) | exact (`cyskalyr::sqrt`, pas de variante rapide) | C'est déjà l'instruction matérielle |
| `cos` des cônes de spot (`GpuScene.cpp:1071`), `tan` des ombres locales (`Renderer.cpp:614`) | **exact** | Données de scène envoyées au GPU et suivies par la version de contenu ; coût nul |
| `exp2(exposureBias)` (`Renderer.cpp`, 3 appels) | **exact** | Une fois par image : rien à gagner, et l'exposition entre dans les captures |
| `sqrt` f64 de la décomposition glTF (`GltfSceneLoader.cpp`) | exact | Données importées (transformations d'instance) |
| `sin`, `cos`, `pow` des textures procédurales, de l'environnement HDR et des LUT (`TextureManager.cpp`, 20 appels) | **exact** | Données cuites, quantifiées en u8 ou RGBE : un ulp change un octet |
| `exp`, `tanh` de la référence neuronale (`ReferenceExecutor.cpp`) | **exact** | C'est la référence des tests de parité : elle doit être la même sur toutes les machines |
| Métriques des tests (`log10`, `log2`, `pow`, `sqrt`, `sin`/`cos` des générateurs), environ 150 appels | **exact** | Un test doit donner les mêmes nombres partout |
| Caméra orbitale du sandbox (`SandboxMain.cpp:445, 561-566`, 12 appels `sin`/`cos`) | **rapide** (`cyskalyr::fast::`) | Interface consommée sur place |
| Exemples (`HeadlessPathTrace`, `MultiScalePlanetScene`, 10 appels) | exact | Ils valident leur sortie (`validate.py --run-examples`) |
| Noyaux (`worldToCameraRelative`, `multiply`, `transformPoints` si adoptés pour les instances) | `KernelArithmetic::Exact` | Matrices d'instance partagées avec la TLAS et le picking. `Fused` n'aurait d'intérêt qu'avec un culling CPU, qui n'existe pas (le culling est sur GPU) |

---

## 4. Conventions (décision 1) : ce qui change dans Cyveyl et l'effort

Le repère actuel de Cyveyl est `kOpenXrFrame` (main droite, +X droite, +Y haut, −Z avant, mètres). La bascule vers le repère Cyngine (+X avant, +Y droite, +Z haut, main gauche, cm) touche les points suivants.

| Zone | Ce qui change | Ampleur |
|---|---|---|
| Caméra (`Camera.cpp/.h`) | base caméra, `viewMatrix`, projection et jitter via `viewMatrix`/`perspectiveReversedZ(…, ClipSpaceY::Down)`/`lookRotation`, `Frustum::fromViewProjection` ; `up` par défaut `{0,1,0}` → `Vec3::up()` | 1 fichier, API publique |
| Vues d'ombres (`Renderer.cpp:609-670`, CSM, ombres locales, VSM) | `lookAt`, `perspectiveReversedZ` à far fini, `orthographicReversedZ` (prend des largeurs totales) | 3 helpers, 4 appelants |
| Shaders : axe haut en dur | ciel, nuages et atmosphère (`dir.y`, equirect autour de Y), brouillard en hauteur, replis `float3(0,1,0)`, lacet des instances massives `Ry`, `SurfaceFrame`, `OpenPbrBsdf`, `RayQueryCommon`, `CinematicPostFx`, `StereoMultiview`, `Wboit` | 23 occurrences dans 10 fichiers |
| Shaders : profondeur de vue | `-view.z` → `view.x` (`ClusterCull`, `MassiveInstancing`, `VolumetricFog`, `ClusteredLights`, `VisibilityResolve`, `Wboit`) | 3 expressions directes + les profondeurs linéaires dérivées, environ 7 fichiers |
| C++ : axe haut en dur | `{0,1,0}` dans les replis, la planète `(0,−R,0)`, le soleil par défaut, le brouillard `fogBaseHeight − camera.y` | 25 occurrences |
| Unités ×100 : réglages | `RenderSettings` : 34 champs flottants à revoir (portée GTAO, distance et épaisseur SSR, profondeurs des clusters, splits CSM, espacement DDGI, densité et décroissance du brouillard par mètre, hauteur de base du brouillard, distances des rayons d'ombre…) | 34 champs, dont environ 15 en longueur |
| Unités ×100 : constantes | rayon planétaire 6 371 000 m, épaisseur d'atmosphère, hauteurs d'échelle, conversion du ciel en km (`*1e-3` → `*1e-5`), near 0,05 → 5, rayons et portées des lumières, décalques | environ 15 constantes C++ + leurs équivalents dans les shaders |
| Tolérances des tests | picking < 0,12 m → 12 cm ; LWC à 1e11 m → 1e13 cm (la résolution f64 reste de 0,002 cm) ; distances des scènes | 45 placements de caméra ou de positions dans les tests, exemples et sandbox |
| Données de maillage générées | 32 générateurs `RawMesh` (sphères, plans, boîtes en mètres et Y haut) | à convertir à la source, ou via `pointFromFrame(kOpenXrFrame, …)` |
| glTF | conversion à la frontière, une fois, via `kGltfFrame` (`rotationFromFrame`, `pointFromFrame`, ou `matrixFromFrame` avant `decompose`) | 1 endroit (`GltfSceneLoader.cpp`) |
| Formats de fichiers | **aucun format Cyveyl à versionner** : captures, KTX2, `.cube`, `.hdr` et cache de pipeline ne contiennent pas de données spatiales. Les assets Cyprisme relèvent de la migration de Cyprism | — |
| Disposition GPU | `VolumetricFogParamsGpu` : bourrage de 8 octets (C++ + Slang) ; `CameraUniformsSnapshot` 504 → 512 octets (ABI des extensions) ; `static_assert` à ajouter (`DagCutParamsGpu`) | 3 structures |

**Effort estimé** (travail effectif, validations comprises) :

| Étape | Effort |
|---|---|
| Types | 1 à 1,5 jour |
| Fonctions | 0,5 jour |
| Bascule de repère et d'unités | 3 à 4 jours : shaders et caméra 1,5 j, unités et réglages 1 j, scènes de test, exemples et sandbox 1 j, vérification visuelle 0,5 j |
| Documentation et version | 0,5 jour |
| **Total** | **environ 6 jours** |

---

## 5. Dépendances d'ordre

| Faisable **maintenant**, Cyprism non migré | Doit **attendre Cyprism** |
|---|---|
| Construction : `find_package(CySkalyr 0.5)`, lien, variantes Debug et sanitizer de CySokl dans `build/deps`, test d'environnement strict et de version | Types de l'API publique (`Camera`, `GpuScene`, `Lights`, `FrameBlackboard`…). Ils reçoivent et rendent des données Cyprisme : les changer avant imposerait une couche de conversion jetable |
| Fonctions élémentaires `std::` → `cyskalyr::` (et `fast::` dans le sandbox) | Bascule de repère et d'unités. Les maillages de Cyprisme sont cuits et quantifiés en mètres, Y haut, et envoyés tels quels au GPU. Les convertir côté Cyveyl voudrait dire une matrice de changement de repère par instance, avec miroir, donc l'ordre des faces inversé : à éviter. Cyprism doit cuire dans le repère Cyngine. |
| Helpers internes sans type dans l'API : Halton, half (`neural/Half.h` supprimé au profit de `extra/Half.h`), `packHalf2x16`, `frexp`/`ldexp` RGBE, `tryInverse` + repli, métriques des tests, `<random>` → `cyskalyr::uniform` + `cysokl::Pcg32` dans les tests neural | Import glTF : l'importeur de Cyprisme rend des `Mat4d`, et la conversion `kGltfFrame` doit vivre à un seul endroit, probablement dans Cyprism |
| Bourrage de `VolumetricFogParamsGpu` et `static_assert` manquants | Générateurs `RawMesh` des tests, exemples et sandbox (type Cyprisme) |
| Préfixe Android de CySokl (0.1.0 → 0.2.0) : uniquement si l'on veut valider la compilation Android (aujourd'hui compilée, jamais testée) | — |

---

## 6. Décisions restantes (recommandation en premier)

1. **Version de Cyveyl.** L'API publique change de types, de repère et d'unités. **Recommandé : 2.0.0** (rupture). Autre option : 1.1.0.
2. **Caméra et lumières quasi verticales** : un roulis de repli différent quand on regarde droit vers le haut ou le bas. **Recommandé : adopter `lookRotation`/`lookAt` de CySkalyr.** Autre option : garder les replis actuels de Cyveyl, avec du code métier écrit en types CySkalyr.
3. **Export RGBA16F** (`TextureManager.cpp:848`) : Cyveyl sature à 65 504, `floatToHalfBits` rend l'infini. **Recommandé : borner à 65 504 avant `floatToHalfBits`** (on garde l'intention : pas d'infini dans les images exportées), en acceptant le passage à l'arrondi au plus proche. Autre option : accepter l'infini.
4. **Secteurs** : la taille par défaut passe de 1 000 000 m à 65 536 cm (puissance de deux, exacte), et `Camera::setSectorPosition` prend un `cyskalyr::SectorCoord` plus une position locale séparée. **Recommandé : adopter la taille et la forme de CySkalyr.** Autre option : passer explicitement une taille de 1e8 cm.
5. **Fonctions rapides** : **Recommandé : exact partout côté CPU, sauf la caméra orbitale du sandbox** (§3). Autre option : exact partout, sandbox compris.
6. **Préfixe Android de CySokl** : **Recommandé : le reconstruire au moment de l'étape Android**, Cyveyl n'y faisant que compiler. Autre option : tout de suite.

---

## 7. Plan de migration mis à jour

Chaque étape : build Release et Debug sans warning, ctest complet (18 tests, couches de validation), `validate.py --run-examples --run-sandbox-headless`.

**Possible dès ton accord (avant Cyprism) :**
1. **Construction.**
   - `find_package(CySkalyr 0.5 CONFIG REQUIRED)`, lien `CySkalyr::CySkalyr` sur `CyveylRhi`/`CyveylCore`/`CyveylNeural`.
   - Préfixes CySokl Debug et sanitizer reconstruits dans `build/deps`.
   - Test `cyveyl_cyskalyr_contracts` : `floatEnvironmentIsStrict`, `libraryFloatEnvironmentIsStrict`, `linkedVersion == kCySkalyrVersion`.
   - Aucun changement de comportement.
2. **Fonctions élémentaires** : `std::` → `cyskalyr::` (exact) et `cyskalyr::fast::` (sandbox). Changement de bits attendu (§2), aucun test figé.
3. **Helpers internes** :
   - Halton, `extra/Half.h` (suppression de `include/cyveyl/neural/Half.h`), `packHalf2x16` ;
   - RGBE avec `frexp`/`ldexp`, `tryInverse` avec repli ;
   - `<random>` → `cyskalyr::uniform` + `cysokl::Pcg32` dans les tests ;
   - métriques des tests en `cyskalyr::log10`.
   - Changements de bits annoncés au §2, avant toute mise à jour.
4. **Disposition GPU** : bourrage de `VolumetricFogParamsGpu` (C++ et Slang) et `static_assert` manquants.

**Après la migration de Cyprism :**

5. **Types** : `cyprisme::` mathématique → `cyskalyr::` partout, API publique comprise. `.at(c, r)` → `.at(r, c)` (59 lignes). Suppression des derniers usages des en-têtes maths de Cyprisme.
6. **Repère et unités** (§4) : caméra, ombres, shaders, réglages ×100, scènes de tests, exemples, sandbox. Conversion glTF à la frontière (si elle reste dans Cyveyl). **Seul lot qui change l'image** : PSNR existants plus capture visuelle avant/après.
7. **Nettoyage et documentation** :
   - plus aucun type ni fonction mathématique maison, plus aucun `std::sin` dans le code reproductible ;
   - README, `docs/`, `VERSION.md` (version selon la décision 1) ;
   - mention des dépendances CySokl et CySkalyr et des conventions.

---

## 8. Vérifié / non vérifié

**Vérifié :**
- état de CySkalyr (`dde36bf`, arbre propre, 0.5.0) et versions des cinq préfixes ;
- chaque nom et signature du §1 dans les en-têtes ;
- compilation `/W4` sans warning d'un consommateur `find_package(CySkalyr 0.5)` avec le préfixe statique Windows, et exécution ;
- tous les chiffres du §2 ;
- environnement strict et version liée ;
- correspondance des repères par le calcul, via `kOpenXrFrame`.

**Non vérifié :**
- les préfixes partagés, Linux et Android, et un autre compilateur que MSVC ;
- les performances (aucune mesure de vitesse) ;
- le comportement en Debug des assertions de CySkalyr sur les vrais chemins de Cyveyl ;
- les copies Slang de `pcgHash` (Cyveyl a ses propres fonctions de hachage GPU, non concernées) ;
- les copies de helpers du programme, relues contre la source mais pas diffusées en test automatique ;
- les gabarits `fast::` en f64 sous glibc et sur ARM64.
