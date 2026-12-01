# Portage de Cyveyl sur CySokl / CySkalyr / Cyprism — Phase 1 : branchement

Date : 2026-12-01. Branche `port/cyngine-base`, créée depuis `feature/neural-n0` (`4052eff`).
Rien n'est commité. Rien n'a été écrit dans CySokl, CySkalyr ou Cyprism.

## 1. Ce qui est fait

Deux changements indépendants, dans des fichiers distincts, prêts pour deux commits.

**A. Défauts Linux et Android de la base** (décision 2 de la phase 0)

| Fichier | Changement |
|---|---|
| `src/rhi/vulkan/VulkanDevice.cpp` | `std::max<u64>(needed, 1024ull * 1024ull)`. Sous Linux et Android, `u64` est `unsigned long` et l'appel ne compilait pas |
| `cmake/toolchains/android-arm64.cmake` | `list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ANDROID_NDK)` : `-DANDROID_NDK` suffit désormais, sans variable d'environnement |

**B. Branchement de CySokl 0.2 et CySkalyr 0.8**

| Fichier | Changement |
|---|---|
| `CMakeLists.txt` | `find_package(CySokl 0.2)` et `find_package(CySkalyr 0.8)`, qui affichent la variante trouvée (statique ou partagée). `Cyveyl::Core` lie `CySkalyr::CySkalyr` en PUBLIC : ses en-têtes publics l'utiliseront et `-ffp-contract=off` est propagé aux clients GCC/Clang. Sous Windows, en variante partagée, `cyskalyr.dll` et `cysokl.dll` sont copiées à côté de chaque exécutable (`$<TARGET_RUNTIME_DLLS>`). Nouveau test `cyveyl_cyskalyr_link_contracts` |
| `cmake/CyveylConfig.cmake.in` | `find_dependency(CySkalyr 0.8 CONFIG)` ; CySkalyr trouve CySokl lui-même |
| `tests/CySkalyrLinkContracts.cpp` (nouveau) | Vérifie : en-têtes = bibliothèques pour CySkalyr et CySokl ; un seul CySokl dans le processus (`builtAgainstCySoklVersion() == cysokl::linkedVersion()`) ; `floatEnvironmentIsStrict()` et `libraryFloatEnvironmentIsStrict()`. Affiche le processeur, le palier des noyaux et la disponibilité de la FMA |
| `README.md`, `README.fr.md`, `docs/ConsumerHandoff.md` | Préfixes CySkalyr et CySokl dans `CMAKE_PREFIX_PATH`, dans la même variante |
| `scripts/build_android.py` | `--cyskalyr-android-prefix` et `--cysokl-android-prefix` |

Cyveyl reste sur **Cyprism 0.3** (`a83ec5f`, reconstruit dans `build/deps/`) pendant cette phase. La
section 7 explique pourquoi et ce que cela implique pour la phase 2.

## 2. Ce qui est vérifié, et comment

| Plateforme / variante | Résultat |
|---|---|
| Windows MSVC 19.44, statique, Release, validation obligatoire | **19/19** (26,9 s), 0 warning |
| Windows, partagé (`install-shared`), Release | **19/19** (23,9 s), 0 warning ; DLL copiées |
| Windows, Debug (CySokl `6893421` et CySkalyr `a54eb5f` reconstruits en Debug depuis leur commit) | **19/19** (28,5 s), 0 warning |
| Windows, ASan (les trois dépendances aussi sous ASan) | **19/19** (81,7 s), 0 warning |
| Linux GCC 13.3 (WSL), statique et partagé | **19/19** dans les deux cas : 3 tests CPU passent, 16 tests GPU sautés (pas de couche de validation, llvmpipe seulement, décision 3). En partagé, `libcyskalyr.so.0.8` trouve `libcysokl.so.0.2` seule : aucun contournement |
| Android arm64-v8a, NDK r27, tests compris | Construit avec `-DANDROID_NDK` seul ; `scripts/build_android.py` construit aussi avec les trois préfixes |
| Meta Quest 3 (Snapdragon XR2 Gen 2, NEON) | `cyveyl_cyskalyr_link_contracts`, `cyveyl_contracts` et `cyveyl_neural_contracts` passent |
| Correctifs A seuls, avant le branchement | Linux compile (2 tests CPU sur 2), Android compile |

Le test de liaison affiche « AMD Ryzen 9 7900X, palier avx512, FMA disponible » sous Windows et
Linux, et « Qualcomm SXR2230P, palier neon » sur le Quest.

## 3. Empreintes et temps, avant et après

**Empreintes : aucune ne change.** Les 46 entrées de la phase 0 sont identiques au bit près, images GPU
et valeurs CPU détaillées comprises, dans les quatre cas suivants :

- client du préfixe statique, avec validation ;
- client du préfixe statique, sans validation ;
- client du **préfixe partagé** ;
- sous Linux, les 10 empreintes CPU calculables sans GPU, identiques entre la phase 0 (avec le
  correctif A) et la phase 1.

**Constat utile pour la phase 2.** Entre Windows et Linux, la même base donne déjà des résultats
différents :

- les matrices de vue sont identiques ;
- la projection diffère de 2 ulp sur 2 valeurs ;
- les plans du frustum diffèrent de 1 à 7 ulp.

La cause est `std::tan` dans `Camera`, qui vient de la bibliothèque C (MSVC contre glibc). La
phase 2a doit faire disparaître cet écart.

**Temps.** Mesures alternées phase 0 / phase 1, meilleure de 3 passes
(`build/migration-baseline/phase1/timings-vs-phase0.txt`) :

| Mesure | Phase 0 | Phase 1 |
|---|---|---|
| `syncToGpu`, 50 176 instances (CPU) | 7,57 ms | 7,74 ms |
| Raster, GPU 1280×720 | 1,231 ms | 1,235 ms |
| Hybrid, GPU 1280×720 | 3,636 ms | 2,954 ms |
| PT temps réel, GPU 1280×720 | 4,027 ms | 3,906 ms |
| PT offline, GPU 1280×720 | 2,386 ms | 2,112 ms |
| Images complètes à 192×144 | 0,34 à 1,21 ms | ±10 % |

Aucun chemin de calcul ne change dans cette phase : ces écarts sont le bruit d'une machine partagée.

## 4. Ce qui n'est pas vérifié

- Tests GPU hors de Windows : sous Linux faute de GPU dans WSL ; sur le Quest parce que les tests
  pointent vers des chemins de shaders de l'hôte.
- Android en bibliothèques partagées : il n'existe pas de préfixe CySkalyr
  `install-android-arm64-v8a-shared`.
- Les temps restent bruités (machine partagée).

## 5. Ce qui change pour ceux qui dépendent de moi (CyVekyr, CyNebyr)

- `find_package(Cyveyl)` exige maintenant **CySkalyr 0.8 et CySokl 0.2** dans `CMAKE_PREFIX_PATH`,
  dans la variante avec laquelle Cyveyl a été construit.
- Les clients GCC et Clang reçoivent `-ffp-contract=off` à travers `Cyveyl::Core`.
- Aucun en-tête, type ni résultat ne change.

## 6. Ce qui manque dans CySkalyr, CySokl ou Cyprism

- CySkalyr, CySokl : rien.
- Cyprism : sa documentation à `HEAD` décrit toujours la 0.3 (déjà signalé en phase 0). Les en-têtes
  installés de la 0.4 sont clairs :
  - `core/Version.h` : « Format 2.0: Cyngine's frame and unit » ;
  - `RawMesh::positions` est un `std::vector<cyskalyr::Vec3>`.

## 7. Décisions qui te reviennent

1. **Ordre de la phase 2, imposé par Cyprism 0.4.** Les en-têtes publics de Cyveyl (`Camera.h`,
   `GpuScene.h`, `Lights.h`…) utilisent les types de `cyprisme/math`, qui n'existent plus en 0.4.
   Passer à Cyprism 0.4 change donc forcément les types de l'API publique, en même temps que les
   types internes. Rester sur Cyprism 0.3 en phase 2a demanderait des conversions provisoires
   `cyprisme::` ↔ `cyskalyr::` à chaque appel de Cyprism, ce que tes règles excluent.
   *Recommandation* :
   - **Phase 2a.** Cyprism 0.4 et les types et fonctions de CySkalyr partout, en-têtes publics
     compris. Le repère de Cyveyl ne change pas encore. Les maillages générés par Cyveyl et ses
     tests sont de simples données : ils passent par Cyprism 0.4 sans conversion. Différences
     attendues, chacune à expliquer :
     - les fonctions élémentaires ;
     - les tolérances de cuisson de Cyprism, désormais en centimètres, appliquées à des données en
       mètres ;
     - l'import glTF de Cyprism 0.4, qui livre du Z en haut en centimètres. Seule la partie D de
       `cyveyl_textured_pbr_picking_regression` est touchée, et elle sera réalignée en 2b.
   - **Phase 2b.** Le repère, les unités, le sens des faces et les shaders.
   - **Phase 3.** Comme prévu : numéro de version, formats, installation des préfixes, retrait de
     ce qui reste de l'ancienne API.
2. **Commits de la phase 1.** *Recommandation* : deux commits.
   - A, « Fix the Linux and Android builds » : les deux fichiers de la section 1.A.
   - B, « Link CySkalyr 0.8 and CySokl 0.2 (migration phase 1) » : le reste.
