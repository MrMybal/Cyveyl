# Portage de Cyveyl sur CySokl / CySkalyr / Cyprism — Phase 3 : version, formats, préfixes

Date : 2026-12-01. Branche `port/cyngine-base`, sur le commit `86bd24f`. Cette phase tient en deux
commits : « Require Cyprisme 0.5 and CySkalyr 0.10 », puis « Release Cyveyl 2.0.0 (migration
phase 3) ». Rien n'a été écrit dans CySokl, CySkalyr ou Cyprism. Les données de
mesure sont dans `build/migration-baseline/cyprism05/` et `build/migration-baseline/phase3/`.

## 1. Ce qui est fait

### Avant la phase 3

- **Commit `86bd24f`** : les deux audits CySkalyr et les rapports des phases 0 à 2b.
- **Cyprism 0.5.0 et CySkalyr 0.10.0** :
  - `find_package(Cyprisme 0.5 CONFIG REQUIRED)` et `find_package(CySkalyr 0.10 CONFIG REQUIRED)` dans
    `CMakeLists.txt` ;
  - les deux `find_dependency` correspondants dans `cmake/CyveylConfig.cmake.in` ;
  - la version citée dans `docs/ConsumerHandoff.md`.

  Aucun code ne change : Cyveyl n'appelait pas `refitMeshletBounds(..., CpuBackend, bool)` et n'utilise
  pas les fonctions de pose rigide de CySkalyr.

### Version 2.0.0

| Fichier | Changement |
|---|---|
| `CMakeLists.txt`, `include/cyveyl/core/Version.h` | 1.0.0 → **2.0.0** |
| `README.md`, `README.fr.md` | Badge et bandeau 2.0.0 |
| `VERSION.md`, `VERSION.fr.md` | Entrée 2.0.0 (dépendances, types, repère et unités, photométrie, API, formats, corrections, N0) ; 19 suites de tests au lieu de 15 |
| `docs/Validation.md` | Version attendue par `cyveyl_contracts` ; la commande de l'exemple externe donne les préfixes de CySkalyr et CySokl, qu'elle oubliait |
| `docs/CyngineFrameMigration.md` | Rédigé pour la 2.0.0 : versions des dépendances, formats refusés |

2.0.0 parce que l'API publique change de types, de repère et d'unités. C'est la recommandation de
l'audit `AUDIT-CySkalyr-0.5-couverture.md`.

### Formats

- **Assets Cyprisme de format 1.x (mètres, +Y en haut)** : `flattenAsset`, le passage commun de tous
  les chargements de `GpuScene`, les refuse avec un message qui demande de les recuire. Cyprism 0.5
  refuse déjà ces fichiers à la lecture. Le contrôle de Cyveyl couvre aussi un asset construit en
  mémoire. `VisibilityBufferRegression` le vérifie.
- **Cache de pipelines** : son format passe de 1 à 2. Un cache écrit par Cyveyl 1.x est ignoré et
  reconstruit. Il ne contenait que des pipelines de l'ancien repère.
- Cyveyl n'a pas d'autre format à lui. Il lit des `.hdr` et des `.cube` standard, et écrit des
  captures `.bmp`, `.ppm` et `.hdr`.

### API publique

Il ne restait rien à retirer dans les sources :
- aucun en-tête de maths propre à Cyveyl ;
- aucun alias de l'ancienne API ;
- aucun champ en mètres.

`cyprisme/math` et `cyveyl/neural/Half.h` avaient disparu en 2a. Seul l'ancien préfixe installé les
contenait encore (voir plus bas).

### Préfixes installés

Chaque préfixe a été installé à côté (`*-next`), vérifié, puis recopié fichier par fichier. Aucun
fichier n'est effacé : ceux que la 2.0.0 n'a plus sont déplacés.

| Préfixe | Avant | Après | Vérification avant de remplacer |
|---|---|---|---|
| `build/install` (Windows x64) | 1.0.0 du 28 novembre, Release + Debug, sans N0 | 2.0.0 Release, 214 fichiers : 109 ajoutés, 76 remplacés, 29 inchangés | Exemple externe compilé et lancé (validation : 0 erreur) ; empreintes |
| `build/install-android-arm64-v8a` | n'existait pas | 2.0.0, 214 fichiers | Exemple externe compilé et lié pour Android ; 3 tests CPU sur le Quest 3 |
| `build/install-linux` | n'existait pas | 2.0.0, 214 fichiers | Tests sous Linux ; exemple externe compilé et lancé sous Linux |

- **Les cinq fichiers Debug de la 1.0.0 sont sortis de `build/install`.** Ce sont `CyveylCored.lib`,
  `CyveylGltfd.lib`, `CyveylRenderGraphd.lib`, `CyveylRhid.lib` et `CyveylTargets-debug.cmake`, rangés
  dans `build/install-1.0.0-removed/`. Les préfixes de CySkalyr et CySokl n'ont que du Release : un
  Cyveyl Debug lié à eux mélangerait les runtimes MSVC. Voir la décision 2.
- Aucun des trois préfixes ne contient de chemin absolu.
- Les préfixes intermédiaires `build/install-next`, `build/install-linux-next` et
  `build/install-android-arm64-v8a-next` sont gardés tant que tu n'as pas validé.

## 2. Ce qui est vérifié, et comment

### Empreintes : Cyprism 0.5 et CySkalyr 0.10 ne changent rien

J'ai comparé les mêmes sources (`ac13e66`) sur Cyprism 0.4 avec CySkalyr 0.8, puis sur Cyprism 0.5.0
avec CySkalyr 0.10.0 :
- **les 131 empreintes sont identiques bit à bit**, avec la validation Vulkan (0 erreur) ;
- le rendu RGBA16F est identique aussi ;
- les maillages cuits par Cyprism 0.5 sont identiques.

Après le passage en 2.0.0 et le remplacement de `build/install`, j'ai reconstruit le banc d'essai
contre le préfixe canonique. Les 131 empreintes sont encore identiques.

### Les deux correctifs de la 2b hors de Windows Release

Pour Debug et ASan, les dépendances sont reconstruites depuis leur dernier commit : CySkalyr
`a5263db`, Cyprism `ebaf5b0`, CySokl `6893421`.

| Variante | Construction | Tests |
|---|---|---|
| Windows Release | 0 avertissement | 19/19 |
| Windows Debug | 0 avertissement | 19/19 |
| Windows ASan | 0 avertissement | 19/19 |
| Windows CySkalyr/CySokl partagés | 0 avertissement | 19/19 |
| Linux statique (WSL, llvmpipe) | 1142 avertissements GCC, comme en 2a et 2b | 19/19 |
| Linux partagé (WSL, llvmpipe) | idem | 19/19 |
| Android arm64-v8a | 1350 avertissements NDK, comme en 2b | 3 tests CPU sur le Quest 3 |

- Dans chaque variante Windows et Linux, `VisibilityBufferRegression` trouve 73 tâches de clusters,
  et aucun pixel de la sphère lointaine ni de face arrière dans ses quatre cas.
- **Pour la première fois, les tests GPU tournent sous Linux.** Jusqu'à la 2b, ils étaient sautés.
  - Les shaders sont compilés par le `slangc` Linux trouvé dans
    `Shaderixel/external/slang-linux`.
  - llvmpipe (Mesa 25.2) expose le ray query, les structures d'accélération, le ray tracing
    pipeline, les mesh shaders et le multiview : ces chemins ont tourné, sans repli.
  - Ils tournent **sans couche de validation**, faute du paquet `vulkan-validationlayers` dans WSL.
    Voir la décision 3.
- Les avertissements GCC et NDK sont les mêmes qu'avant le portage. Ils viennent de l'initialisation
  des structures Vulkan : `-Wmissing-field-initializers` et `-Wnullability-extension`.

### Sources 2.0.0

- **Windows Release** : 19/19, 0 avertissement.
- **Linux statique** : 18/19 au premier passage.
  - `cyveyl_rhi_headless_regression` a échoué une fois dans sa partie rechargement à chaud des
    shaders : après une attente de 30 ms, la modification du fichier n'est pas vue.
  - Il passe ensuite **60 fois sur 60**, et 10 fois sur 10 avec les sources d'avant la version. C'est
    un test instable, antérieur au portage.
  - Le code qu'il teste n'a pas changé. Je n'en ai pas trouvé la cause.
- **Android** : construit ; 3 tests CPU sur le Quest 3.
- Le test des assets de format 1.x passe sous Windows et sous Linux.

## 3. Temps : fin de la 2b → phase 3

Le tableau complet est dans `build/migration-baseline/phase3/timings-vs-2b.txt`. La méthode : les deux
versions en alternance, 21 images chronométrées par élément, sans validation, meilleur temps sur 8
passes.

- **Les 31 éléments sont entre 0,972 et 1,017.**
- **`cpu.syncToGpu.many`** (50 176 instances) : 4,601 ms avant, 4,617 ms après.
  - Le meilleur de 3 passes donnait d'abord +47 %. J'ai refait 5 passes en alternant trois versions :
    la fin de la 2b, les mêmes sources sur les nouvelles dépendances, et la 2.0.0.
  - Les trois alternent entre deux régimes, vers 4,6 ms et vers 6 à 8 ms, quelle que soit la version.
  - Ce n'est donc pas une régression. Ce régime lent mériterait une étude en phase 4.

## 4. Ce qui n'est pas vérifié

- **Validation Vulkan sous Linux** : les tests Linux tournent sans elle (décision 3).
- **Tests GPU sur le Quest 3** : pas encore. La variante Android est construite avec la validation, et
  le casque n'a pas la couche : il faut une construction sans validation et les `.spv` sur l'appareil.
  Je propose de les faire en tête de la phase 4.
- **`Documentation/Documentation.html`** n'est pas régénéré (CyDoc) : il décrit encore la 1.0.0.
  Prévu en phase 5.
- **CyNebyr et CyVekyr** ne sont pas portés (section 5).

## 5. Ce qui change pour ceux qui dépendent de moi (CyVekyr, CyNebyr)

- `find_package(Cyveyl)` trouve maintenant **Cyveyl 2.0.0** dans `../Cyveyl/build/install`.
  - La compatibilité du paquet est `SameMinorVersion` : une demande `find_package(Cyveyl 1.0)` échoue.
    Sans version, ça passe.
  - Il faut aussi les préfixes de CySkalyr 0.10 et CySokl 0.2, de la même variante (statique ou
    partagée).
- **Plus de bibliothèques Debug** dans le préfixe Windows (décision 2).
- **Nouveaux préfixes** `build/install-linux` et `build/install-android-arm64-v8a`.
- Les assets Cyprisme 1.x sont refusés. Les caches de pipelines 1.x sont ignorés.
- **L'extension Cyveyl de CyNebyr ne compile pas encore contre la 2.0.0.** Je l'ai compilée dans un
  dossier de build à moi, sans rien écrire dans CyNebyr, contre `build/install-next`. Ses 30 erreurs
  sont toutes dans `src/integration/CyveylVfxExtension.cpp` :
  - `cyprisme::Mat4` et `cyprisme::WorldPos`, disparus avec Cyprism 0.4 ;
  - `relativeTo` et une fonction `row(m, r)` locale, construites sur ces types.

  C'est le portage décrit dans `docs/CyngineFrameMigration.md` : types CySkalyr, repère de Cyngine,
  centimètres. L'option `CYNEBYR_ENABLE_CYVEYL` est désactivée par défaut : le reste de CyNebyr ne
  dépend pas de Cyveyl.
- Le détail des changements reste dans `docs/CyngineFrameMigration.md`.

## 6. Ce qui manque dans CySkalyr, CySokl ou Cyprism

Rien.

## 7. Décisions qui te reviennent

1. **Commits.** *Recommandation* : deux commits.
   - « Require Cyprisme 0.5 and CySkalyr 0.10 » : `CMakeLists.txt` (les deux `find_package`),
     `cmake/CyveylConfig.cmake.in`, `docs/ConsumerHandoff.md`.
   - « Release Cyveyl 2.0.0 (migration phase 3) » : le reste, avec ce rapport.
2. **Debug dans le préfixe Windows.** *Recommandation* : Release seul, comme CySkalyr et CySokl. Si un
   consommateur Debug en a besoin, il faudra un préfixe Debug complet, avec CySkalyr et CySokl Debug,
   par exemple `build/install-debug`.
3. **Validation sous Linux.** *Recommandation* : installer `vulkan-validationlayers` dans WSL. Les tests
   GPU Linux tourneraient alors avec validation, comme sous Windows. C'est une modification de ton
   système, donc à toi de le faire ou de me le confier.
4. **Le test instable de rechargement à chaud.** *Recommandation* : le traiter en phase 5, en
   remplaçant l'attente de 30 ms par une date de fichier explicite.
5. **Préfixes intermédiaires** (`*-next`, `install-1.0.0-removed`). *Recommandation* : les garder
   jusqu'à ce que CyNebyr ait compilé contre la 2.0.0, puis les supprimer.
