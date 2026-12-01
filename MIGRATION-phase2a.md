# Portage de Cyveyl sur CySokl / CySkalyr / Cyprism — Phase 2a : types et fonctions

Date : 2026-12-01. Branche `port/cyngine-base`, sur les commits de la phase 1 (`2316bf1`, `9c7650a`).
Rien n'est commité. La version de Cyveyl n'a pas changé (1.0.0), et je n'ai pas réinstallé son
préfixe : les installations de mesure vont dans `build/phase2a-install` et `build/variants/…`.
Rien n'a été écrit dans CySokl, CySkalyr ou Cyprism.

## 1. Ce qui est fait

**Cyprism 0.4 et CySkalyr partout, API publique comprise. Le repère ne change pas encore** : toujours
mètres, +Y en haut, −Z en avant, main droite.

| Domaine | Changement |
|---|---|
| Dépendances | `find_package(Cyprisme 0.4)` ; le paquet installé demande aussi 0.4 |
| Types (47 fichiers) | `cyprisme::Vec2/3/4, Quat, Mat4` → `cyskalyr::` ; `Vec3d` → `DVec3` ; `Mat4d` → `DMat4` ; `WorldPos` → `DVec3` ; `BoundingSphere` → `Sphere` ; `FrustumPlanes` → `Frustum`. Les 13 inclusions de `cyprisme/math/*.h` sont remplacées par les en-têtes CySkalyr. Aucun alias |
| `Mat4::at` | **Les 83 appels à deux arguments, tous dans `Camera.cpp`, `Renderer.cpp` et `RtScene.cpp`, ont été relus un par un** (section 2) |
| Fonctions de Cyprism | `normalizeSafe` → `normalizeOr(v, repli, 1e-10f)` (même seuil : longueur² ≤ 1e-20) ; `normalizeQuat` → `normalizeOr(q, identité, 1e-10f)` ; `mat4FromTrs` → `Mat4::fromTRS` (quaternion normalisé avant, comme le faisait l'ancienne fonction) ; `multiply` → `operator*` ; `toCameraRelative` → `cyskalyr::toCameraRelative` |
| Helpers propres à Cyveyl | Halton → `cyskalyr::halton` ; inverse de la vue-projection → `tryInverse`, avec l'identité en repli comme avant ; extraction du frustum → `Frustum::fromViewProjection` ; inverse rigide → `fromScale * fromQuat(conjugate) * fromTranslation`, en gardant le repli 1/s = 1 sur une échelle nulle ; demi-flottants de `GpuScene` → `cyskalyr::packHalf2x16` (arrondi au lieu de troncature) ; export RGBA16F → `floatToHalfBits(clamp(v, ±65504))` ; RGBE → `cyskalyr::frexp/ldexp` ; décomposition glTF → `cyskalyr::decompose` ; arrondi de `renderScale` → `roundToInt` |
| Fonctions élémentaires | Toutes passent en `cyskalyr::` dans `src/`, les tests, les exemples et le sandbox : 153 appels (`sin`, `cos`, `tan`, `pow`, `exp`, `exp2`, `log2`, `log10`, `tanh`, `sqrt`). Elles sont exactes partout, sandbox compris. `<random>` est remplacé par `cysokl::Pcg32` et `cyskalyr::uniform` dans les deux tests neuronaux |
| API publique | `include/cyveyl/neural/Half.h` est retiré : le runtime utilise `cyskalyr/extra/Half.h`, bit à bit identique sur les 2^32 entrées. `Camera::setSectorPosition(SectorCoord, Vec3 local, f64 taille = kDefaultSectorSize)`. Les membres de `DecalDesc` sont réordonnés du plus aligné au moins aligné (avertissement C4324) |
| Shaders | Un seul change : `VolumetricFog.slang`. Avec `Mat4` aligné sur 16, la structure C++ plaçait `cascadeViewProj` à 48 alors que le shader l'attend à 40 ; les `static_assert` l'ont détecté. Les membres sont désormais rangés du plus aligné au moins aligné des deux côtés, avec 3 `static_assert` de plus. C'est le défaut de disposition déjà signalé par l'audit |
| Tests | Les maillages de test sont en mètres ; on donne à Cyprism la tolérance de triangle dégénéré correspondante, 1e-12 m⁴ (= 1e-4 cm⁴), sur les 21 `CookSettings`. La partie D de `cyveyl_textured_pbr_picking_regression` vise maintenant le glTF importé, qui arrive déjà dans le repère Cyngine, par ses bornes (+X, Z en haut). Les deux lignes sont marquées « until migration phase 2b » |

## 2. Relecture de `Mat4::at` (piège principal)

| Fichier | Appels | Ce qu'ils deviennent |
|---|---|---|
| `Camera.cpp` | 28 | Vue : `Mat4::fromRows(right, up, −forward, (0,0,0,1))`. Projection : 6 écritures réécrites en `at(ligne, colonne)` (`at(3,2) = −1`, `at(2,3) = near`, jitter en `at(0,2)` et `at(1,2)`). Les 4 `row()` du frustum disparaissent dans `fromViewProjection` |
| `Renderer.cpp` | 43 | Perspective d'ombre (6) et orthographique (5) réécrites en `at(ligne, colonne)`. Vue des ombres (16) : `fromRows` avec la translation dans chaque ligne. Soleil en espace de clip (16) : `viewProj * sunFar` |
| `RtScene.cpp` | 12 | Matrice 3×4 de la TLAS par `m.row(0..2)` |

Vérifications :
- Il ne reste aucun `.m[...]` ni appel `at(colonne, ligne)`.
- Les matrices de vue et de projection donnent **les mêmes bits** qu'en phase 1 : les variantes de mesure (section 3) ne montrent aucun changement de `view`, `proj` ou `viewProj` qui ne s'explique pas par `operator*` ou par le repli de normalisation.
- La matrice de la TLAS est inchangée : `instanceData` ne change qu'à l'étape D1.

## 3. Empreintes : une cause par empreinte

**Méthode.** Quatre copies de mesure de la 2a, hors dépôt (`build/migration-baseline/phase2a/variants/`).
Chacune remet le code d'avant pour une cause, puis on les compare en chaîne ; chaque étape n'ajoute
qu'une cause.

| Étape | Variante | Cause ajoutée |
|---|---|---|
| — | phase 1 | référence |
| A2 | V1 | Cyprism 0.4 et types CySkalyr seuls |
| D1 | V1b | maths de Cyprism 0.3 → CySkalyr |
| D2 | V2 | helpers propres à Cyveyl → CySkalyr |
| C | 2a | fonctions élémentaires |

Une cinquième variante, V2p, n'annule que l'arrondi demi-flottant de la direction du spot.

**Causes annulées dans toute la mesure.** A1 (tolérance de Cyprism en cm) est annulée dans le programme
d'empreintes comme dans les tests (1e-12 m⁴). B (import glTF) n'intervient pas : le programme
d'empreintes n'importe pas de glTF.

### Résultat : 122 empreintes, 51 changent

Le détail est dans `build/migration-baseline/phase2a/attribution.txt`. Sept des 51 sont des agrégats ;
leurs champs sont attribués un par un.

| Cause | Ce qui change | Ampleur |
|---|---|---|
| **A2 — Cyprism 0.4 lui-même** : à géométrie identique, les **normales encodées** des sphères changent | `cooked.sphere.normals`, `cooked.smallSphere.normals` ; images `cornell.raster.normals`, `cornell.hybrid`, `cornell.ptRealtime` | 1 à 2 niveaux sur 255, PSNR ≥ 77 dB. Positions, meshlets et LOD identiques au bit près |
| **D1 — maths de Cyprism → CySkalyr** (`fromTRS`, `operator*`, `normalizeOr`) | `instanceData` des 4 scènes ; caméra « tilted » : `view`, `viewProj`, `prevViewProj`, `viewProjNoJitter` | ≤ 1 ulp (normalisation) ; ordre des additions du produit matriciel |
| **D2a — `tryInverse`, `Frustum::fromViewProjection`, Halton** | `invViewProj` et `frustumPlanes` des 6 caméras ; `haltonJitter` ; `cameraBuffer` | Plan lointain infini : (0,0,0,1) devient (0,0,0 \| d > 0), même comportement ; Halton correctement arrondi (≤ 3 ulp) |
| **D2b — arrondi de la direction du spot en demi-flottant** (troncature → arrondi), isolé par V2p | Les 14 images éclairées des scènes extérieures, la seule scène avec un spot | 1 niveau sur 255, PSNR 74 à 79 dB |
| **C — fonctions élémentaires** | **Aucune empreinte sous Windows** : la CRT de MSVC et CySkalyr donnent ici les mêmes bits | Écart Windows/Linux supprimé (section 4) |

**Six empreintes gardent deux causes**, chacune montrée par sa propre étape :
- `tilted.invViewProj` et `tilted.frustumPlanes` (D1 + D2a) : D1 change leur entrée (`viewProj`), puis D2a change l'algorithme qui en tire l'inverse et les plans.
- `cornell.ptOffline` (A2 + D2a : normales, puis rayons primaires tirés de `invViewProj`).
- `outdoor.hybrid` et `outdoorFar.hybrid` (A2 + D2b).
- `outdoor.raster.motion` (D1 + D2b).

Une image additionne les calculs : on ne peut pas la découper par champ.

**Les autres causes, mesurées à part :**

| Cause | Effet |
|---|---|
| **A1 — tolérance de Cyprism en cm sur des données en mètres** | Laissée par défaut, elle jette beaucoup plus de triangles dégénérés. La sphère de 0,35 m perd 324 triangles au lieu de 36 et tombe de 762 à 182 triangles. Les 23 images s'écartent de 27 à 58 dB (écart maximal 190 niveaux). Le test Hi-Z échouait pour cette raison : la sphère occultée, trop grossière, n'était plus éliminée. Avec 1e-12 m⁴, la géométrie redevient identique au bit près à Cyprism 0.3. Mesures : `cookcheck/`, `run3-libraryeps` |
| **B — import glTF** | Cyprism 0.4 livre le glTF en centimètres, Z en haut, face avant vers +X. Seule la partie D du test de picking en dépend ; elle vise maintenant ce contenu par ses bornes |

### Images, phase 1 → 2a

Les 23 images restent à **1 ou 2 niveaux sur 255**, PSNR entre 74 et 97 dB. Les vues `depth`, `albedo`
et `cornell.raster` sont identiques au bit près.

## 4. L'écart Windows / Linux dû à `std::tan` a disparu

| Comparaison | Phase 1 | Phase 2a |
|---|---|---|
| Windows / Linux (GCC 13, glibc) | projection 2 ulp sur 2 valeurs, frustum 1 à 7 ulp, 6 caméras sur 6 différentes | **18 blocs de valeurs détaillées sur 18 identiques ; 10 empreintes CPU sur 10 identiques** |
| Windows / Meta Quest 3 (ARM64, NEON, Clang + libc++) | non mesuré | **64 empreintes CPU sur 64 et 18 blocs sur 18 identiques au bit près** (caméras champ par champ, Halton, demi-flottants) |

## 5. Ce qui est vérifié, et comment

| Plateforme / variante | Résultat |
|---|---|
| Windows MSVC 19.44, statique, Release, validation obligatoire | **19/19**, 0 warning |
| Windows, partagé | **19/19**, 0 warning |
| Windows, Debug (Cyprism `99ba0e7`, CySkalyr `a54eb5f`, CySokl `6893421`, reconstruits depuis leur commit) | **19/19**, 0 warning |
| Windows, ASan (les trois dépendances sous ASan) | **19/19**, 0 warning |
| Linux GCC 13, statique et partagé | **19/19** : 3 tests CPU passent, 16 tests GPU sautés. Les 1 135 `-Wmissing-field-initializers` sont les mêmes qu'en phase 0 |
| Android arm64, NDK r27 | Construit, tests compris |
| Meta Quest 3 | 3 tests CPU passent ; empreintes CPU identiques à Windows |
| Empreintes | 2 passes 2a identiques (avec et sans validation), 0 erreur ni avertissement de validation |

## 6. Temps, avant et après

Mesures alternées phase 1 / 2a, meilleure de plusieurs passes (`phase2a/timings-vs-phase1.txt`) :

| Mesure | Phase 1 | Phase 2a |
|---|---|---|
| `syncToGpu`, 50 176 instances (6 passes × 41 appels) | 10,80 ms (médiane 11,1) | **4,68 ms** (médiane 5,1) |
| Images complètes à 192×144 | 0,27 à 1,15 ms | rapport 0,97 à 1,03 |
| Raster, GPU 1280×720 | 1,220 ms | 1,235 ms |
| Hybrid, GPU 1280×720 | 2,922 ms | 2,929 ms |
| PT temps réel, GPU 1280×720 | 4,001 ms | 4,061 ms |
| PT offline, GPU 1280×720 | 2,105 ms | 2,110 ms |

Le gain sur `syncToGpu` vient des produits et de l'inverse de CySkalyr. Un micro-banc donne, pour
l'inverse rigide seul, 8,5 ms avant contre 1,4 ms après, et 0,9 ms par la forme `Mat3` (à voir en
phase 4).

Une première série de 3 passes avait donné l'inverse (+18 %). C'était le bruit d'une machine chargée :
les 6 passes alternées le corrigent.

## 7. Scènes déjà dans le nouveau repère, et celles qui ne le sont pas

| Déjà en cm, Z en haut, main gauche | Encore en mètres, Y en haut, main droite |
|---|---|
| Tout ce qui passe par l'**importeur glTF de Cyprism 0.4** : partie D du test de picking, et les glTF chargés par le sandbox ou les exemples | Toutes les scènes construites à la main : 15 tests GPU, 4 exemples, sandbox, programme d'empreintes |
| La caméra par défaut de `DagViewParams`, (−500, 0, 0), sans effet : Cyveyl renseigne tous les champs | Le renderer : caméra (−Z, Y en haut), ciel et soleil, planète en (0, −R, 0), brouillard en hauteur sur Y, sondes DDGI, cascades d'ombre, distances de `RenderSettings` en mètres |
| — | Les assets que les tests cuisent en mémoire : Cyprism 0.4 les marque « format 2.0, cm, Z en haut » alors qu'ils contiennent des mètres. C'est sans effet tant qu'ils ne sortent pas du processus, et cela disparaît en 2b |

## 8. Ce qui n'est pas vérifié

- Aucun test GPU hors de Windows.
- Linux : seulement les valeurs CPU calculables sans GPU ; sur le Quest, le device Vulkan se crée mais les shaders n'y sont pas déployés.
- L'export RGBA16F : un NaN devient maintenant −65 504 (avant : ±65 504 selon le signe) ; aucun test n'exerce ce cas.
- La décomposition glTF d'un nœud en miroir (échelle X négative au lieu de Z) : aucun test n'en a.

## 9. Ce qui change pour ceux qui dépendent de moi (CyVekyr, CyNebyr)

- **Les en-têtes publics utilisent les types CySkalyr** et ne passent plus par `cyprisme/math`. `find_package(Cyveyl)` demande Cyprism **0.4**.
- `cyveyl/neural/Half.h` n'existe plus : utiliser `cyskalyr/extra/Half.h`.
- `Camera::setSectorPosition` prend `(SectorCoord, Vec3 local, taille)`.
- `DecalDesc` a un nouvel ordre de membres. Les initialisations nommées ou par défaut ne changent pas ; seules les initialisations positionnelles seraient touchées, et il n'y en a pas dans Cyveyl.
- Les unités restent les mètres jusqu'à la 2b.
- Ce n'est pas encore une version publiée : le préfixe et le numéro de version changent en phase 3.

## 10. Ce qui manque dans CySkalyr, CySokl ou Cyprism

Rien. Une remarque pour Cyprism : `CookSettings::clean.degenerateAreaEpsilon` est sa seule tolérance
qui dépende de l'unité. Une bibliothèque qui garderait des mètres pendant son portage doit la régler
(1e-12), sinon la cuisson dégrade ses petits maillages sans le dire.

## 11. Décisions qui te reviennent

1. **Commit de la 2a.** *Recommandation* : un commit « Use CySkalyr's types and functions with
   Cyprisme 0.4 (migration phase 2, step 1) », puis la 2b.
2. **Les deux réglages provisoires des tests** (tolérance 1e-12 m⁴, caméra du glTF) disparaissent en 2b,
   quand les scènes passent en centimètres. *Recommandation* : les garder ainsi dans le commit 2a.
