# Portage de Cyveyl sur CySokl / CySkalyr / Cyprism — Phase 2b : repère, unités, faces, profondeur

Date : 2026-12-01. Branche `port/cyngine-base`, sur le commit 2a `c1e18c2`. Rien n'est commité.
La version reste 1.0.0 et le préfixe de Cyveyl n'a pas été réinstallé : les installations de mesure
vont dans `build/phase2b-install`. Rien n'a été écrit dans CySokl, CySkalyr ou Cyprism.

## 1. Ce qui est fait

Cyveyl travaille maintenant dans le repère Cyngine :

| Convention | Valeur |
|---|---|
| Axes | +X en avant, +Y à droite, +Z en haut, main gauche |
| Unité | 1 = 1 cm |
| Espace de vue | le repère de la caméra (X en avant) |
| Projection | profondeur inversée [0, 1], plan lointain infini, `ClipSpaceY::Down` (clip natif de Vulkan) |
| Profondeur | test GREATER_OR_EQUAL, tampon vidé à 0 (déjà le cas avant) |
| Faces avant | sens horaire, `cross(b - a, c - a)` sortant |

67 fichiers changent, dont 34 shaders.

### C++

| Domaine | Changement |
|---|---|
| `Camera` | Base de la caméra par `cyskalyr::lookBasis` (up +Z par défaut). Vue = `fromRows(avant, droite, haut)`. Projection = `cyskalyr::perspectiveReversedZ(fov, aspect, near, ClipSpaceY::Down)`. Le jitter garde exactement le même décalage en NDC. Plan proche par défaut 5 cm |
| Ombres | Vues d'ombre par `cyskalyr::lookAt` ; `orthographicReversedZ` et `perspectiveReversedZ` (plan lointain fini). Coupures, étendues et profondeurs des cascades en cm |
| Valeurs par défaut publiques, en cm | Lumières : portée, rayon, demi-tailles du rect. Brouillard : densité et décroissance par cm, hauteur sur Z. Profondeur de champ, SSR. DDGI : coin inférieur d'une grille 8 × 8 × 4 (X, Y, Z), espacement, biais. Instancing massif : distances. Rayon SSS et distance d'absorption de `MaterialBuilder`. Ciel : soleil, planète en (0, 0, −R) |
| Planète | `PlanetaryBodyDesc` : `radiusMeters` → `radius`, `atmosphereHeightMeters` → `atmosphereHeight`, tout en cm |
| Soleil | **Nouveau champ `LightDesc::angularRadius`** (tangente du rayon angulaire du soleil, 0,05) séparé de `radius` (cm). Le même champ servait aux deux ; avec un défaut de 5 cm, le soleil devenait un cône immense |
| DDGI | L'atlas persistant était créé avec l'ancienne grille, codée en dur à deux endroits : il prend maintenant les mêmes constantes |
| RHI | `GraphicsPipelineDesc::frontFace` vaut `Clockwise` par défaut. Aucun pipeline n'élimine de faces aujourd'hui (`CullMode::None`) : c'est une déclaration, sans effet sur les images |
| Ciel procédural | `TextureManager::createProceduralHdrEnvironment` convertit sa direction de soleil vers l'image latitude-longitude, qui reste au format standard Y en haut |

### Shaders : ce qui change

Le portage des shaders a été fait par un agent sous mon contrat ; je l'ai relu, puis vérifié avec les
images.

**Nouveau module `common/Units.slang`.** Il définit :
- `kUnitsPerMetre` = 100 et ses dérivées ;
- `kWorldUp` = (0, 0, 1) ;
- les conversions vers et depuis la convention Y en haut des images latitude-longitude.

Chaque longueur codée en dur s'écrit maintenant `x * kUnitsPerMetre`, ce qui la rend lisible.

| Sujet | Fichiers | Changement |
|---|---|---|
| Profondeur de vue | `ClusterCull`, `MassiveInstancing`, `ClusteredLights`, `VisibilityResolve`, `Wboit`, `VolumetricFog` | `view.x` au lieu de `−view.z`. Tout le reste passe par `viewProj` / `invViewProj` et ne change pas |
| Axe vertical | `SkyAndMultiScale` (élévation, nuages, ambiant, planète), `VolumetricFog` (brouillard en hauteur), replis de normale | `.y` → `.z` |
| Longueurs en cm | ~25 fichiers | `tMin` / `tMax` des rayons, décalages d'origine des rayons, biais de normale des ombres, pas de la SSR, seuils de profondeur des débruiteurs, rayons minimaux, profondeur de champ (focale en mm × 0,1). Atmosphère : facteur m → km devenu cm → km |
| Photométrie | `Lights` | Point et spot : `I / d²` avec d² en m² (facteur 1e-4). La radiance d'une sphère émissive tirée de son intensité suit la même règle. Les formules en rapport (angle solide, LTC, aire / d²) ne changent pas |
| Images latitude-longitude | `IblPrefilter`, `SkyAndMultiScale` | Conversion de direction à cette frontière seulement ; la rotation de l'IBL reste autour de la verticale |
| Décals | `VisibilityResolve` | Projection selon +Z local, UV `(y, −x)`, ce qui garde l'orientation physique |
| Lumière rect | `Lights`, `LtcAreaLight` | La base (normale, roulis) garde la même orientation physique |
| Instancing massif | `MassiveInstancing` | Rotation par instance autour de +Z, **yaw dans le sens Cyngine** (positif = vers la droite) |
| Fp16 | `Ddgi` / `DdgiCommon` (je l'ai corrigé) ; `VolumetricFog` | Les moments de distance de l'atlas RG16F sont stockés en mètres : en cm, d² dépasse 65 504 dès 2,56 m. Les froxels du brouillard (RGBA16F) gardent leurs coefficients par mètre |
| Disposition | `VolumetricFog` (fait en 2a) | Aucune autre structure partagée ne change |

### Scènes

Tous les tests, les 4 exemples et le sandbox sont **réécrits nativement** dans le nouveau repère, par
quatre agents sur des fichiers séparés, puis relus et testés :
- nombres convertis, générateurs de maillages en Z haut, faces sortantes vérifiées triangle par triangle ;
- le sandbox orbite autour de +Z ;
- les deux réglages provisoires de la 2a sont retirés (tolérance de cuisson en mètres, caméra du glTF).

**Toutes les scènes sont désormais dans le nouveau repère.** Le glTF reste dans son propre format :
c'est l'importeur de Cyprism qui le convertit.

Le programme d'empreintes, lui, garde ses scènes écrites dans l'ancien repère et les convertit par
`cyskalyr::kOpenXrFrame`. Il rend ainsi la même scène physique dans toutes les phases.

## 2. Images et empreintes, 2a → 2b

Les 24 images sont rendues à partir de la même scène physique
(`build/migration-baseline/phase2b/compare-2a-2b.txt`).

| Images | Écart | Explication |
|---|---|---|
| 15 images raster (ombres, brouillard, VSM, SSR, DoF, bloom, TAA, objet lointain) | PSNR 74 à 99 dB, écart maximal ≤ 8 | Ordre des calculs flottants dans un autre repère |
| `albedo` | identique | — |
| `cornell.raster` | 51,6 dB | Un seul pixel |
| Hybrid ×3, PT temps réel, PT offline, DDGI | 50 à 81 dB | Bruit stochastique : les graines suivent les pixels, mais les directions tirées changent de repère |
| `normals` ×2 | 12 et 20 dB | **Attendu** : leurs couleurs encodent les axes du monde |
| `outdoorGlass.raster.wboit` | 48,4 dB | Silhouette seulement : la grille de quantification Unorm16 des sommets suit maintenant d'autres axes |
| `outdoorGlass.raster.refraction` | **34,9 dB** | Voir ci-dessous |

**La réfraction écran.** Je n'en ai pas la preuve directe, mais tout converge vers une cause déjà
présente avant le portage, que le portage rend visible :
- La passe de visibilité translucide teste la profondeur sans l'écrire, et n'élimine aucune face. Pour
  un pixel couvert à la fois par la face avant et la face arrière de la sphère de verre, **c'est le
  dernier fragment dessiné qui gagne**.
- Sur une entrée tournée, Cyprism ne range pas les triangles dans le même ordre : 760 triangles au lieu
  de 762 pour cette sphère. La face retenue change donc dans une zone de la sphère, et la réfraction
  avec elle.
- Le WBOIT, qui ne dépend pas de l'ordre par construction, ne diffère qu'aux bords.

J'ai écarté le Hi-Z et les LOD en les désactivant ou en forçant le LOD 0, sans effet.

**Empreintes CPU** : toutes changent, c'est attendu (matrices de vue et de projection dans le nouveau
repère, maillages convertis).

**Windows / Linux** : en 2b, les 64 empreintes CPU et les 18 blocs de valeurs détaillées sont
identiques au bit près.

**Déterminisme.** Avec et sans validation, deux passes validées sont identiques. Une seule image,
`cornell.ptRealtime`, varie : **un pixel d'un niveau, dans 2 passes sur 7** sans validation.
- La 2a était stable sur 8 passes.
- C'est probablement une réduction ou une file non ordonnée du chemin temps réel, que les nouvelles
  données font basculer.
- Je ne l'ai pas encore isolé.

## 3. Ce qui est vérifié, et comment

| Plateforme / variante | Résultat |
|---|---|
| Windows MSVC, statique, Release, validation obligatoire | **19/19**, 0 warning, 0 erreur de validation |
| Windows, partagé | **19/19** |
| Windows, Debug | **19/19** |
| Windows, ASan | **19/19** |
| Linux GCC 13, statique et partagé | **19/19** (3 tests CPU, 16 tests GPU sautés), même nombre de warnings qu'en phase 0 |
| Android arm64 | Construit, tests compris |
| Meta Quest 3 | Les 3 tests CPU passent |

Les tests ont aussi servi à trouver des défauts. Trois échecs du premier passage ont fait apparaître
les deux bugs corrigés : le rayon du soleil (Hybrid LWC à 28 dB au lieu de 35, WBOIT Hybrid) et
l'atlas DDGI. Après correction, ils retrouvent des valeurs proches de la 2a, pas identiques (voir la section 9) :

| Mesure | 2a | 2b |
|---|---|---|
| LWC Hybrid | 35,16 dB | 35,13 dB |
| WBOIT Hybrid | 31,45 dB | 31,45 dB |
| Effet du DDGI | 22,13 dB | 22,47 dB |

## 4. Temps, 2a → 2b

Mesures alternées, meilleure de 3 passes (`phase2b/timings-vs-2a.txt`) :

| Mesure | 2a | 2b |
|---|---|---|
| Images à 192×144 | — | rapport 0,975 à 1,031 |
| `syncToGpu` | 4,86 ms | 5,10 ms |
| Raster, GPU 1280×720 | 1,230 ms | 1,244 ms |
| Hybrid | 2,941 ms | 2,968 ms |
| PT temps réel | 4,012 ms | 4,060 ms |
| PT offline | 2,39–2,54 ms (5 passes) | 2,41–2,47 ms (5 passes) |

Un premier relevé du PT offline donnait 2,13 contre 2,41 ms ; c'était du bruit. Rien ne change au-delà
du bruit.

## 5. Ce qui n'est pas vérifié

- Tests GPU hors de Windows : le Quest viendra avant la fin du portage, comme demandé.
- Le sandbox interactif et les exemples sont construits, pas exécutés.
- Les nuages volumétriques, l'atmosphère multi-échelle, la stéréo et l'instancing massif ne sont couverts que par les tests existants (seuils), pas par une comparaison d'images 2a/2b.
- La cause exacte de l'écart de réfraction (section 2) et du pixel instable du PT temps réel.
- La documentation : elle est prévue en phase 5.

## 6. Ce qui change pour ceux qui dépendent de moi (CyVekyr, CyNebyr)

**Tout est en cm, Z en haut, X en avant, main gauche**, comme les autres bibliothèques Cyngine :
positions, distances, réglages et valeurs par défaut.

**Changements d'API :**
- `LightDesc::angularRadius` pour le soleil ;
- `PlanetaryBodyDesc::radius` / `atmosphereHeight` ;
- `RenderSettings` : fog par cm, DDGI 8 × 8 × 4 en cm ;
- `MaterialBuilder::subsurface` et `transmission` en cm ;
- `GraphicsPipelineDesc::frontFace` = `Clockwise` par défaut ;
- le yaw de l'instancing massif suit la règle Cyngine ;
- les décals projettent selon +Z local.

**Ce qui ne change pas :** les intensités lumineuses gardent leurs unités photométriques (candela,
lux, nits).

**Pour les shaders d'extension :** l'espace de vue est le repère de la caméra (profondeur = `view.x`),
et `common/Units.slang` est disponible.

## 7. Ce qui manque dans CySkalyr, CySokl ou Cyprism

Rien. Une remarque pour Cyprism : sa cuisson n'est pas invariante par rotation de l'entrée (ordre et
simplification des triangles). Ce n'est pas un défaut, mais deux scènes équivalentes ne donnent pas les
mêmes assets.

## 8. Décisions qui te reviennent

1. **Photométrie.** Les intensités des lumières ponctuelles et des spots restent en candela, et leur
   `1/d²` se calcule en m². *Recommandation* : garder ce choix, qui laisse les valeurs physiques et
   l'exposition inchangées. L'autre choix serait de tout exprimer en cm : il faudrait alors multiplier
   par 10⁴ toutes les intensités des scènes.
2. **Commit de la 2b.** *Recommandation* : « Move Cyveyl to Cyngine's frame, centimetres and
   clockwise front faces (migration phase 2, step 2) ».
3. **Visibilité translucide qui garde le dernier fragment (défaut préexistant).** *Recommandation* :
   la corriger dans un commit à part, hors portage, en gardant le fragment le plus proche. Ce n'est pas
   une régression du portage.
4. **Pixel instable du PT temps réel.** *Recommandation* : l'isoler avant la phase 3.


## 9. Complément (après validation de la 2b, commit `f7d787a`)

### Photométrie

- Le facteur `1/d²` en m² ne vit qu'à un endroit : `kSquareMetresPerSquareUnit`, dans
  `common/Units.slang`. Aucun code C++ ne calcule d'atténuation.
- L'unité est écrite sur chaque champ d'intensité :

| Champ | Unité |
|---|---|
| `LightDesc::intensity` (point, spot, sphère) | candela |
| `LightDesc::intensity` (soleil) | lux |
| `LightDesc::intensity` (rect) | nits |
| `GpuLight` | selon le type, comme `LightDesc::intensity` |
| `GpuSkyParams::sunDirAndIntensity.w` | lux |
| Émission des matériaux | nits |
| Intensité de l'IBL | facteur sans unité |

### Réfraction écran : l'hypothèse de l'ordre est réfutée

J'ai appliqué le correctif « fragment le plus proche » à la 2a et à la 2b (patch
`build/migration-baseline/nearest-fragment.patch`, non commité) :
- profondeur propre à la passe translucide ;
- rejet contre la profondeur opaque dans le fragment shader.

Résultats :
- **2a : aucune image ne change** ;
- **2b + correctif contre 2a + correctif : 31,5 dB** ; l'écart ne remonte pas au niveau du WBOIT.

Je n'ai donc pas commité le correctif. J'ai isolé l'écart en remplaçant temporairement la sortie du
shader, dans les deux versions :

| Ce qui est écrit | 2a / 2b | Conclusion |
|---|---|---|
| Image normale, mais décalage réfracté nul | 30,4 dB | le décalage n'est pas en cause |
| Tampon opaque derrière le verre seul | 79 dB, identiques | le fond n'est pas en cause |
| Éclairage direct du verre seul (`directSpec`) | 26 dB | **l'écart est ici** |

- En **2a**, l'éclairage direct de la sphère de verre a une discontinuité nette, un croissant sombre,
  exactement là où elle recouvre la sphère dorée. La 2b est continue et cohérente avec la géométrie :
  le verre est devant l'or, à 1,7 m de la caméra contre 2,4 m.
- La même discontinuité est visible dans les images de la phase 0.

**Ce n'est pas une régression du portage : c'est un défaut de la 2a et des phases antérieures, que la
2b ne déclenche plus.** Son mécanisme n'est pas encore établi. La piste suivante est le décodage, par
la passe de réfraction, des identifiants de clusters du tampon translucide.

### Pixel instable du PT temps réel : isolé en partie

- Ce n'est **ni une arête ni des surfaces de même profondeur**. Le pixel (138, 114) est à l'intérieur
  de la sphère dorée, avec une profondeur et des normales lisses. Seul le bleu passe de 40 à 41 : une
  valeur à la limite d'arrondi de la sortie 8 bits.
- Le correctif du point 3 ne s'applique pas : la Cornell box n'a pas de matériau translucide.
- En sortie **RGBA16F**, j'ai rendu 5 passes de chaque version :
  - **la 2a est stable** sur toutes les images ;
  - **la 2b ne l'est pas** pour `cornell.ptRealtime` seulement : 3 résultats différents en 5 passes.
- Les différences touchent 3 à 10 pixels, d'un pas de demi-flottant (2,4·10⁻⁴), tous dans la zone
  x 135–141, y 103–117 de la sphère dorée.
- Elles **persistent sans ReSTIR DI, sans ReSTIR GI, sans SVGF et sans calcul asynchrone**. Le tracé
  wavefront écrit chaque pixel une seule fois.
- Pistes restantes :
  - l'ordre de la file triée par matériau, si un calcul dépend du voisinage dans un groupe ;
  - des égalités de distance sur des arêtes de triangles dans un BVH reconstruit à chaque exécution ;
  - une lecture de mémoire non initialisée.
- **Ce n'est pas encore résolu.**

### 0,03 dB et 0,34 dB : des valeurs proches, pas identiques

- **LWC Hybrid (35,16 → 35,13 dB) et WBOIT Hybrid** : l'éclairage Hybrid est stochastique. Les graines
  suivent les pixels, mais les directions tirées sont exprimées dans un autre repère : ce ne sont pas
  les mêmes échantillons physiques.
- **DDGI (22,13 → 22,47 dB)** : le test mesure l'écart entre le rendu sans DDGI et avec, après quelques
  images d'accumulation. Trois choses changent avec le repère :
  - les directions des rayons des sondes (Fibonacci sphérique, pôle sur l'axe Z du monde) ne pointent
    plus dans les mêmes directions physiques ;
  - les sondes sont rangées autrement (grille 8 × 8 × 4) ;
  - les moments sont stockés en mètres.
- L'estimation du DDGI, non convergée, diffère donc de quelques dixièmes de dB. L'image DDGI du
  programme d'empreintes (même scène, 6 images) est à 53,4 dB entre la 2a et la 2b.

### Nouvelles comparaisons 2a / 2b

| Image | PSNR | Remarque |
|---|---|---|
| Nuages | 78,7 dB | |
| Atmosphère multi-échelle au sol | 71,4 dB | |
| Atmosphère multi-échelle, avec nuages | 71,4 dB | |
| Atmosphère multi-échelle en orbite (420 km) | 88,3 dB | |
| Instancing massif, raster | 79,1 dB | |
| Instancing massif, Hybrid (stochastique) | 50,0 dB | |
| Stéréo, œil gauche | 85,3 dB | |
| Stéréo, œil droit | 86,2 dB | |

- **Étoiles.** Cette comparaison a trouvé un défaut : le champ d'étoiles était haché sur la direction
  dans les nouveaux axes, ce qui donnait un autre ciel étoilé (orbite à 32 dB). Il est maintenant haché
  dans les anciens axes, comme les nuages. Correctif non commité.
- **Yaw.** Le shader donne, pour yaw = +90°, une colonne « avant » de l'instance égale à (0, 1, 0) :
  l'avant tourne vers +Y, la droite. Les rangées de barres orientées (yaw 0, ±90°, +45°) se superposent
  à 79 dB, l'ancien yaw étant converti par son opposé.
- **Stéréo.** Les yeux sont à ±3,2 cm le long de l'ancien +X, qui devient +Y, et l'écart entre eux est
  en cm. L'image de l'œil droit est décalée de 2 pixels vers la gauche par rapport à l'œil gauche, en
  2a comme en 2b : l'œil droit est bien du côté +Y.

### Valeurs internes qui restent en mètres (ou dans les anciens axes), et pourquoi

| Où | Quoi | Pourquoi |
|---|---|---|
| `Ddgi.slang`, `DdgiCommon.slang` | Moments de distance de l'atlas de visibilité | RG16F : d² en cm déborde 65 504 au-delà de 2,56 m |
| `VolumetricFog.slang` | Extinction et diffusion des froxels par mètre ; pas de marche en mètres | RGBA16F : par cm, un brouillard léger tombe dans les sous-normaux fp16 |
| `SkyAndMultiScale.slang` | Géométrie de l'atmosphère en km ; coefficients de diffusion par mètre | Précision f32 à l'échelle planétaire ; coefficients physiques publiés par mètre |
| `Lights.slang` | `1/d²` des lumières ponctuelles, spots et sphères en m² | Unités photométriques |
| `OpenPbrBsdf.slang`, `ScreenSpaceRefraction.slang` | Rayon SSS et distance de Beer-Lambert ramenés en mètres là où les constantes sont calibrées en mètres | Mêmes rendus ; les résultats restent par cm |
| `Wboit.slang` | Profondeur dans le poids de McGuire-Bavoil | Constantes définies en mètres |
| `MipFeedback.slang`, vue de profondeur de `VisibilityBuffer.slang`, phase du vent de `MassiveInstancing.slang` | Distances ramenées en mètres avant des formules calibrées | Mêmes résultats |
| `IblPrefilter.slang`, `SkyAndMultiScale.slang` | Images latitude-longitude adressées en convention Y en haut | C'est le format de ces images |
| `SkyAndMultiScale.slang` (nuages, continents, étoiles), `VolumetricFog.slang` (bruit) | Bruits procéduraux évalués dans les anciens axes | Mêmes motifs |
| `Lights.slang` (base du rect), `MassiveInstancing.slang` (rotation, yaw de signe opposé) | Construits dans les anciens axes puis convertis | Même orientation physique |

La même liste est dans `docs/CyngineFrameMigration.md`, nouveau fichier non commité, avec tout ce qui
change pour CyVekyr et CyNebyr (section 6).

### Cyprism

Je reste sur Cyprism 0.4 : les deux écarts ne sont pas fermés.

## 10. Les deux écarts sont fermés : deux défauts antérieurs au portage

Les deux écarts ouverts à la section 9 viennent de deux défauts de Cyveyl, présents depuis la phase 0.
Ils sont corrigés dans l'arbre de travail, rien n'est commité. Les résultats sont dans
`build/migration-baseline/lodfix/`.

### Défaut 1 : des meshlets du niveau 1 dessinés avec le niveau 0

**Comment je l'ai trouvé.** J'ai isolé le PT temps réel de la Cornell box, puis instrumenté le
tracé dans une copie de travail :
- toutes les fonctions temporelles coupées (TAA, ReSTIR DI/GI, SVGF, calcul asynchrone) ;
- un seul pixel diffère, le (137, 111), sur l'image 5 seulement ;
- dès la surface primaire, son origine diffère d'un ulp ;
- le tampon de visibilité y garde, d'une exécution à l'autre, soit le triangle 26 du meshlet 8, soit
  le triangle 4 du meshlet 17 ;
- ces deux triangles ne sont pas voisins, ils se **recouvrent**. Ils coupent le même quadrilatère de
  la sphère par ses deux diagonales et partagent l'arête (186, 235).

**La cause.** `flattenAsset` (`src/scene/GpuScene.cpp`) et le chemin CLAS de `RtScene.cpp` lisaient le
niveau d'un meshlet dans `dagGroups[meshlet.groupIndex].lodLevel`. Ce champ ne donne pas le niveau du
meshlet. Cyprism range le niveau dans les nœuds du graphe (`dagNodes`, `node.pageIndex` et
`node.childOffset`), et son propre extracteur de géométrie le lit là.

Sur la sphère du banc d'essai, les meshlets 8 à 14 (niveau 1 d'après les nœuds) étaient classés au
niveau 0. Le renderer dessinait donc ensemble :

| Sphère du banc | Triangles « niveau 0 » | Arêtes orientées en double |
|---|---|---|
| Avant, phase 1 (Cyprism 0.3) | 1078 | 546 |
| Avant, 2a | 1078 | 546 |
| Avant, 2b | 1080 | 518 |
| Après | 720, ceux de la source | 0 |

**Pourquoi le PT temps réel variait.** Là où les deux maillages superposés ont exactement la même
profondeur, sur leurs arêtes et sommets communs, le test `GREATER_OR_EQUAL` garde le dernier cluster
dessiné. Cet ordre vient d'un compteur atomique, donc il change d'une exécution à l'autre. En 2b, un
centre de pixel tombe sur une telle arête ; en 2a, par hasard, aucun.

**Le correctif.** Un en-tête privé `src/scene/MeshletLod.h` lit le niveau de chaque meshlet dans les
nœuds du graphe (repli sur `page.lodMin` sans graphe). `flattenAsset` et le chemin CLAS l'utilisent.
Le BVH principal du tracé lisait déjà les nœuds et ne change pas.

**Test.** `tests/VisibilityBufferRegression.cpp` vérifie que le nombre de tâches de clusters vaut
exactement le nombre de meshlets de niveau 0 donné par les nœuds :
- **avant le correctif, il échoue** : 112 tâches au lieu de 73 ;
- après, il passe.

### Défaut 2 : la passe translucide gardait le dernier fragment dessiné

**Ma conclusion de la section 9 était fausse.** J'y écrivais que le correctif « fragment le plus
proche » ne changeait rien en 2a. Refait aujourd'hui sur des copies propres, il change bien l'image.
L'essai précédent était donc défaillant. La cause la plus probable est un shader non recompilé : j'ai
rencontré le même piège aujourd'hui, avec un fichier restauré qui garde une date plus ancienne que
son `.spv`. Je ne l'ai pas prouvé.

**Preuve directe.** J'ai remplacé temporairement la sortie de la réfraction par la face du verre
retenue (rouge : face avant, bleu : face arrière ; images `glass-faces-*.png`) :
- **sans correctif**, la 2a montre un patchwork de plaques avant et arrière sur la sphère de verre ;
  la 2b montre presque partout la face arrière ; le cube rose passe de tout avant (2a) à tout arrière
  (2b) ;
- **avec le correctif**, la 2a et la 2b montrent la face avant partout.

Le croissant de la 2a était la limite entre ces plaques. Là où la sphère dorée est derrière le verre,
l'hémisphère arrière du verre échoue au test de profondeur opaque, et seule la face avant reste.

**Le correctif** est celui de la section 9, `build/migration-baseline/nearest-fragment.patch`. La
passe translucide :
- écrit dans sa propre profondeur (D32, effacée à 0) ;
- teste la profondeur opaque dans le fragment shader.

Le fragment translucide le plus proche gagne, quel que soit l'ordre de dessin. J'y ajoute
`TransferSrc` sur le tampon de visibilité translucide et sur la liste des clusters visibles, que
l'en-tête expose déjà « pour les tests et la relecture ».

**Test.** Le même fichier rend deux sphères de verre alignées, ajoutées dans les deux ordres, avec le
chemin indirect et avec les mesh shaders. Aucun pixel ne doit montrer la sphère lointaine, et chaque
pixel de la sphère proche doit venir de son hémisphère tourné vers la caméra.
- **Avec le code d'origine, il échoue** dans les 4 cas : 3342 à 6408 pixels montrent la sphère
  lointaine, 8716 à 11 731 la face arrière.
- Avec le correctif, il passe.

Il fallait `passMode = 1` (opaque seul), comme le renderer avec la réfraction. Sinon, la passe opaque
dessine aussi le verre et masque le défaut.

### Attribution : chaque correctif mesuré seul

Copies propres de `c1e18c2` (2a) et de `f7d787a` (2b), construites hors du dépôt. Les correctifs sont
ajoutés un par un, dans l'ordre des commits proposés. Les empreintes sont prises avec la validation
Vulkan : 0 erreur, 0 avertissement.

| Étape | Images qui changent | Détail |
|---|---|---|
| 2a → 2a + LOD | 11 | `wboit` 41,9 dB : le verre double était compté deux fois dans l'accumulation (image `wboit-2a-vs-2afix.png`). Les 10 autres images sont stochastiques ou en raster, à plus de 65 dB |
| 2b → 2b + LOD | 7 | `wboit` 41,9 dB, les autres à plus de 76 dB |
| + fragment le plus proche, 2a et 2b | 1 | `outdoorGlass.raster.refraction` seulement (31,5 et 30,9 dB) |
| Empreintes CPU | 3 | `cpu.*.instanceData` : seuls `firstClusterTask` et `clusterTaskCount` changent (moins de tâches par sphère) |

### Écart 2a → 2b, avec les deux correctifs des deux côtés

| Image | Avant | Après |
|---|---|---|
| `outdoorGlass.raster.refraction` | 34,9 dB | **79,1 dB** |
| `outdoorGlass.raster.wboit` | 48,4 dB | **79,0 dB** |
| `cornell.ptRealtime` | 49,7 dB, et variable d'une exécution à l'autre | 49,8 dB, **stable** |
| Toutes les autres | | Inchangées |

- Le PT temps réel reste à 49,8 dB : c'est du bruit stochastique, comme le Hybrid. Il est maintenant
  stable :
  - 100 exécutions isolées de `cornell.ptRealtime` en RGBA16F donnent toutes le même résultat
    (avant : 3 résultats sur 6) ;
  - 3 rendus RGBA16F complets de l'arbre de travail sont identiques, image par image.
- `cornell.raster` garde son pixel isolé (51,6 dB). C'est le pixel (108, 119), sur une silhouette
  entre une surface claire et une surface sombre, et il ne varie pas d'une exécution à l'autre.
  L'arrondi du nouveau repère le fait passer d'une surface à l'autre.
- **Ma section 2 se trompait sur le WBOIT.** J'avais attribué son écart à la grille de quantification
  des sommets. Il venait des couches LOD superposées, dont le recouvrement différait entre la 2a et
  la 2b.

### Vérifié

- **Windows Release** : 19/19 tests, 0 avertissement.
- Les deux nouveaux contrôles **échouent sans leur correctif** et passent avec.
- **Empreintes** : l'arbre de travail (`build/phase2b-fixes-install`, préfixe à côté) ne diffère de la
  copie corrigée que par les étoiles (`orbit`, `sky`), comme prévu.

**Pas refait** pour ces correctifs : Debug, ASan, la bibliothèque partagée, Linux, Android, le Quest 3
et les temps. Le renderer dessine moins de clusters (73 tâches au lieu de 112 dans le test), mais je
ne l'ai pas chronométré.

### Cyprism

Les deux écarts sont fermés. **Cyprism peut installer la 0.5.0.** Je passerai ensuite à
`find_package(Cyprisme 0.5)` et je montrerai que rien ne change avant la phase 3.
