# Portage de Cyveyl sur CySokl / CySkalyr / Cyprism — Rapport final (2.0.1)

Date : 2026-12-01. Branche `port/cyngine-base`, sur `aefee0a` (« Release Cyveyl 2.0.1 »).
**Rien n'est fusionné dans `main` ni poussé.** Rien n'a été écrit dans CySokl, CySkalyr, Cyprism ou
CyNebyr. Rapports de phase : `MIGRATION-phase0.md` à `MIGRATION-phase5.md`.

## 1. Où en est Cyveyl

| Commit | Contenu |
|---|---|
| `2316bf1`, `9c7650a` | Phase 1 : correctifs Linux et Android ; CySkalyr et CySokl liés |
| `c1e18c2` | Phase 2a : types et fonctions de CySkalyr, Cyprism 0.4 |
| `f7d787a` | Phase 2b : repère de Cyngine, centimètres, faces avant horaires |
| `9914a39`, `890de80`, `ac13e66` | Deux défauts antérieurs au portage (LOD des meshlets, fragment translucide le plus proche) ; étoiles ; doc de migration |
| `86bd24f` | Audits et rapports des phases 0 à 2b |
| `92600b2`, `77742ed` | Phase 3 : Cyprism 0.5 et CySkalyr 0.10 ; **2.0.0** |
| `19372af`, `4f23360`, `3348c69` | Phases 4 et 5 : tables par image, avertissements, documentation |
| `aefee0a` | **2.0.1** : notes de version, état du Quest 3, `tools/quest3-adreno/` |

Dépendances : CySokl 0.2, CySkalyr 0.10, Cyprisme 0.5.

## 2. Les trois préfixes, réinstallés de zéro

**Méthode**, la même pour chaque préfixe :
1. Sources tirées de `aefee0a` par `git archive`.
2. Dossier de build neuf (`build/release-201`, `build/release-201-android-b`, et
   `~/cyveyl-migration/r201` sous WSL).
3. Installation à côté (`*-next`).
4. Vérification :
   - l'exemple externe, `examples/ExternalExtensionPlugin`, est construit contre le préfixe neuf ;
   - un projet CMake de contrôle exige `find_package(Cyveyl 2.0.1 EXACT CONFIG REQUIRED)` et affiche
     la version et le dossier trouvés.
5. Remplacement fichier par fichier ; les fichiers que la nouvelle version n'a plus sont déplacés, pas
   effacés (aucun cette fois).
6. Les trois préfixes `*-next`, identiques aux préfixes installés, sont ensuite supprimés.

| Préfixe | Build et tests | Version annoncée à CMake | Exemple externe | Remplacement |
|---|---|---|---|---|
| `build/install` (Windows x64, Release) | 0 avertissement ; 19/19 | 2.0.1 (`EXACT`) | construit et lancé : « Consuming Cyveyl v2.0.1 », validation 0 erreur | 13 fichiers remplacés, 201 inchangés, aucun sorti |
| `build/install-android-arm64-v8a` | 0 avertissement ; 3 tests CPU sur le Quest 3 (aucun test GPU lancé) | 2.0.1 (`EXACT`, chaîne Android) | construit et lié | 13 remplacés, 201 inchangés, aucun sorti |
| `build/install-linux` (WSL, GCC, statique) | 0 avertissement ; 19/19 sur llvmpipe, sans validation | 2.0.1 (`EXACT`) | construit et lancé : « Consuming Cyveyl v2.0.1 » | 8 remplacés, 206 inchangés, aucun sorti |

Les 13 fichiers remplacés sous Windows sont :
- les 5 bibliothèques ;
- `Version.h`, `GpuScene.h` et `RtScene.h` ;
- `VisibilityBufferPipeline.h`, qui ne diffère que par ses fins de ligne : la 2.0.0 avait été
  installée depuis un arbre de travail en CRLF, la 2.0.1 depuis `git archive` ;
- `CyveylConfigVersion.cmake` ;
- 3 fichiers du manuel (`DocAI.md`, `data.js`, `manifest.json`).

## 3. Ce qui change pour CyNebyr, qui attend la 2.0.1 pour sa phase 3

**Depuis la 2.0.0 :**
- **Il faut recompiler.** La disposition de `scene::GpuScene` et `scene::RtScene` change : trois
  membres privés, les tables d'instances par image. Aucune signature publique ne change.
  L'extension Cyveyl de CyNebyr n'utilise ni l'une ni l'autre classe, mais elle se lie aux mêmes
  bibliothèques statiques.
- `find_package(Cyveyl 2.0.1 CONFIG REQUIRED)`, déjà écrit dans l'arbre de travail de CyNebyr, trouve
  `../Cyveyl/build/install`.
- La compatibilité CMake est `SameMinorVersion` : une demande `2.0` ou `2.0.0` accepte aussi la
  2.0.1.
- **Préfixe Windows en Release seul**, comme ceux de CySkalyr et CySokl. Un consommateur Debug doit
  compiler les trois en Debug.
- Les préfixes Linux (`build/install-linux`) et Android (`build/install-android-arm64-v8a`) existent
  depuis la 2.0.0 et sont en 2.0.1.

**Inchangé depuis la 2.0.0, à retenir pour sa phase 3 :**
- `FrameBlackboard` et `CameraUniformsSnapshot` sont identiques.
  - La matrice de vue a pour lignes (devant, droite, haut) : la profondeur est `view.x`. L'extension
    de CyNebyr la lit déjà ainsi.
  - `nearPlane` est en centimètres (5 par défaut).
  - La projection a une profondeur inversée infinie, en `ClipSpaceY::Down`.
- Repère, centimètres, photométrie, formats Cyprisme 1.x refusés, cache de pipelines au format 2 :
  tout est décrit dans `docs/CyngineFrameMigration.md`.
- **Rendus différents de la 1.x, par correction de défauts.**
  - Les meshlets d'un niveau de détail plus grossier ne sont plus dessinés par-dessus le LOD 0.
  - La passe translucide garde le fragment le plus proche. La réfraction et le WBOIT changent là où
    il y a du verre.

  Des images de référence prises avec Cyveyl 1.x ne sont pas comparables telles quelles.
- **Quest 3** : les passes GPU de Cyveyl ne tournent pas sur l'Adreno 740 (section 5). Une extension
  qui s'y greffe ne peut pas y être testée sur GPU.

## 4. Pour CySkalyr : pourquoi `worldToCameraRelative` m'oblige à recopier

Rien n'a changé chez Cyveyl pour cette note.

**Disposition des positions.** `GpuScene` range ses instances dans un
`std::vector<GpuScene::SceneInstance>`, mesuré à la compilation (MSVC, x64) :

| Champ | Type | Décalage dans l'enregistrement |
|---|---|---|
| `desc.worldPos` (position courante) | `cyskalyr::DVec3`, 24 octets | 8 |
| `desc.rotation` | `cyskalyr::Quat` | 32 |
| `desc.scale` | `cyskalyr::Vec3` | 48 |
| `prevWorldPos` (position de l'image précédente) | `cyskalyr::DVec3`, 24 octets | 80 |

- `sizeof(SceneInstance)` = **160 octets**, alignement 16. Deux positions successives sont donc à
  **160 octets** l'une de l'autre, pas 24 ; et ce n'est pas un tableau de structures de positions
  seules.
- `worldToCameraRelative` prend des `DVec3` contigus (pas de 24 octets) ou trois tableaux séparés
  (`ConstDVec3Soa`). Pour l'appeler, il faut d'abord recopier les 50 176 positions courantes et les
  50 176 positions précédentes dans deux tableaux de `DVec3` (2,4 Mo), puis relire les deux tableaux
  de `Vec3` qu'il écrit.

**Ce que calcule la boucle, par instance :**
1. `relPos = toCameraRelative(desc.worldPos, cameraPos)` ;
2. `prevRelPos = toCameraRelative(hasPrev ? prevWorldPos : desc.worldPos, prevCameraPos)` : **une
   autre origine** que la première ;
3. `rotation = normalizeOr(desc.rotation)` (une fois) ;
4. `model = Mat4::fromTRS(relPos, rotation, desc.scale)` ;
5. `prevModel = Mat4::fromTRS(prevRelPos, hasPrev ? normalizeOr(prevRotation) : rotation, prevScale ou scale)` ;
6. `invModel` = inverse rigide avec échelle, en produit de trois `Mat4` (`S⁻¹ · R⁻¹ · T⁻¹`), avec une
   garde sur une échelle nulle ;
7. le centre de la sphère englobante, `transformPoint(model, localSphere.center)`, et son rayon
   (`radius × max |scale|`) ;
8. l'écriture des 240 octets de `GpuInstanceData` dans la table d'envoi.

La soustraction en f64 n'est qu'une petite partie de ce travail, et ses entrées sont déjà dans le
cache quand la boucle lit l'enregistrement.

**Les deux temps** (50 176 instances, 10 passes alternées de 41 appels, sans validation, mêmes octets
produits) :

| Variante | Meilleur | Médiane des médianes |
|---|---|---|
| Boucle de Cyveyl (gardée) | **3,77 ms** | 6,4 ms |
| Même boucle, positions recopiées puis `worldToCameraRelative` deux fois | **5,38 ms** | 7,5 ms |

**Ce qui l'éviterait** (une suggestion, pas un manque pour Cyveyl) : une forme de
`worldToCameraRelative` qui lise des `DVec3` à pas fixe dans un tableau de structures, comme
`ConstFloat4Records` pour les bornes. Par exemple `{const f64* first; usize stride}` avec un pas de
160 octets, et une sortie elle aussi à pas fixe. Même alors, le gain serait borné par la part de la
soustraction dans la boucle.

## 5. Quest 3 (chantier à part)

- **13 tests GPU sur 19** plantent dans le compilateur de shaders du pilote Adreno
  (`libllvm-qgl.so`), comme en 1.0.0.
- Les **16 shaders compute** qui le font planter avec le SPIR-V de la 1.0.0 comme avec celui de la
  2.0.x : `ClusterCull`, `ClusterCullPass1`, `ClusterCullPass2`, `ClusteredLights`, `DagCutGpu`,
  `DdgiTraceProbes`, `DdgiUpdateIrradiance`, `DdgiUpdateVisibility`, `DebugVisualize`,
  `DepthOfField`, `ExtHookSim`, `Gtao`, `HizSsr`, `HybridLighting`, `MassiveInstanceCull`,
  `MipFeedback`.
- `neural_op_parity` dépasse sa tolérance sur deux convolutions F16.
- Le casque a redémarré deux fois pendant les sondes, sur `NnConv2dCoopMatF16.cs.spv`.
- Depuis ta consigne, **aucune sonde ni aucun test GPU** n'a été lancé sur le casque. Seuls les trois
  tests CPU de la 2.0.1 y ont tourné.
- Tout est écrit en tête des README, de `docs/ConsumerHandoff.md` et du manuel. La sonde, le script,
  la procédure et les résultats sont dans `tools/quest3-adreno/`.

## 6. Ce qui reste

1. **Validation sous Linux** : installer `vulkan-validationlayers` dans WSL, pour que les tests GPU
   Linux tournent avec validation.
2. **Quest 3** : le chantier de `tools/quest3-adreno/`.
3. **Dossiers de travail à supprimer quand tu le décides** :
   - `build/install-1.0.0-removed` : les bibliothèques Debug de la 1.0.0 ;
   - les copies et builds de mesure sous `build/deps` et `build/migration-baseline`.
4. **Fusion dans `main` et push** : seulement si tu le demandes.
