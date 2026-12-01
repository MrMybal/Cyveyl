# Portage de Cyveyl sur CySokl / CySkalyr / Cyprism — Phase 4 : chemins chauds

Date : 2026-12-01. Branche `port/cyngine-base`, sur le commit `77742ed` (2.0.0). Commité dans
« Keep the per-frame instance tables between frames (migration phase 4) ». Les mesures sont dans `build/migration-baseline/phase4/`.

## 1. Ce qui est fait

### Recensement

J'ai comparé les boucles CPU de Cyveyl aux noyaux batch de CySkalyr 0.10 (`batch/Kernels.h`) :
transformations de points, produits de matrices, `worldToCameraRelative`, culling de sphères, de
boîtes et de cônes (y compris sur `ConstFloat4Records`), bornes de nuages de points.

| Boucle de Cyveyl | Fréquence | Noyau CySkalyr possible | Décision |
|---|---|---|---|
| `GpuScene::syncToGpu` (par instance : 2 `toCameraRelative`, 2 `fromTRS`, l'inverse, le centre de la sphère) | chaque image | `worldToCameraRelative` | Mesuré (section 2) : la boucle de Cyveyl est plus rapide |
| `RtScene::syncFromScene` (par instance : `toCameraRelative`, `fromTRS`, l'inverse, matrice 3×4 de la TLAS) | chaque image en mode ray-tracé | `worldToCameraRelative` | Même structure ; même décision |
| Culling de bornes au format GPU (`ConstFloat4Records`) | — | `cullSpheres`, `cullSpheresAndCones` | **Sans objet** : Cyveyl ne fait aucun culling sur le CPU (clusters, instances, instancing massif et DAG sont filtrés sur le GPU) |
| Skinning | chaque image | `multiply` | **Sans objet** : l'appelant fournit les matrices d'os déjà composées |
| Chargement glTF, mips, BLAS, RGBE | au chargement | — | Hors chemin chaud |

Ta note de la phase 1 disait : « Si ton rendu garde des bornes au format GPU, c'est fait pour ça. »
Cyveyl garde bien des bornes au format GPU (`GpuMeshlet`, `GpuMeshletBounds`,
`GpuInstanceData::boundingSphere`), mais il ne les lit que sur le GPU. Je n'ai pas ajouté de culling
CPU pour avoir l'usage de `ConstFloat4Records` : ce serait une nouvelle fonction, pas un portage.

### Ce qui change

Le temps de `syncToGpu` venait surtout d'une table allouée à chaque image : 240 octets × 50 176
instances, soit 12 Mo. `RtScene` faisait de même avec deux tables.

- `GpuScene` garde sa table d'instances d'une image à l'autre (`instanceUploadScratch_`), écrite par
  indice. La rotation n'est normalisée qu'une fois par instance, au lieu de deux.
- `RtScene` garde ses deux tables (`tlasInstancesScratch_`, `rtInstancesScratch_`). La table de la
  TLAS est échangée avec `lastTlasInstances_` au lieu d'être déplacée.
- `clear()` libère ces tables dans les deux classes.
- Les calculs sont les mêmes, dans le même ordre : **les octets produits sont identiques**.

Fichiers : `include/cyveyl/scene/GpuScene.h`, `include/cyveyl/scene/RtScene.h`,
`src/scene/GpuScene.cpp`, `src/scene/RtScene.cpp`. Les deux en-têtes publics gagnent un membre
privé : la taille des classes change (décision 1 du rapport de phase 5).

## 2. Mesures

**Méthode** : versions alternées, sans validation. Pour la boucle des 50 176 instances : 10 passes
de 41 appels avec `--only many`, nouvelle option du banc d'essai. Pour les images : 8 passes de 21
images.

### Variantes de `syncToGpu`, avant le choix

Copie de travail où une variable d'environnement choisit l'implémentation. Les trois variantes
produisent la même empreinte `cpu.many.instanceData`.

| Variante | Meilleur | Médiane des médianes |
|---|---|---|
| 0 : boucle de la 2.0.0 | 5,67 ms | 9,7 ms |
| 1 : table persistante + rotation normalisée une fois (**retenue**) | **3,77 ms** | **6,4 ms** |
| 2 : variante 1 + noyau `worldToCameraRelative` de CySkalyr | 5,38 ms | 7,5 ms |

Le noyau de CySkalyr est plus lent ici. Les positions sont rangées dans la table des instances, au
milieu d'autres champs : il faut d'abord les copier dans des tableaux à part, et cette copie coûte
plus que le noyau ne fait gagner sur la soustraction. Comme le prévoit ta règle, je garde la boucle
de Cyveyl, et voici les deux chiffres : **3,77 ms pour la boucle de Cyveyl, 5,38 ms avec le noyau**.

### Phase 3 → phase 4

Le tableau complet est dans `build/migration-baseline/phase4/timings-vs-phase3.txt`.

| Mesure | Phase 3 | Phase 4 | Rapport |
|---|---|---|---|
| `syncToGpu`, 50 176 instances, meilleur | 5,04 ms | 4,18 ms | 0,83 |
| `syncToGpu`, médiane des médianes | 9,21 ms | 5,86 ms | **0,64** |
| `RtScene::syncFromScene`, 50 176 instances, meilleur | 5,14 ms | 4,45 ms | 0,87 |
| `RtScene::syncFromScene`, médiane des médianes | 8,07 ms | 5,31 ms | **0,66** |
| 30 images à 192 × 144 | | | 0,96 à 1,15 |

- Le gain porte surtout sur la médiane : sans allocation de 12 Mo par appel, le régime lent
  (6 à 10 ms) signalé en phase 3 devient rare.
- Les images ne passent pas par ces boucles de façon mesurable (moins de 10 instances). Leur
  dispersion est celle de la machine pendant cette mesure. D'autres programmes tournaient
  (`codex`, ChatGPT, Firefox), et `cornell.raster` a varié de 0,39 à 1,66 ms entre deux passes de
  la même version.

## 3. Ce qui est vérifié

- **Windows Release : 19/19, 0 avertissement.**
- **Empreintes : les 131 sont identiques à la phase 3**, avec la validation Vulkan (0 erreur).
- Le banc d'essai mesure maintenant aussi `RtScene::syncFromScene` (`cpu.rtSyncFromScene.many`).

## 4. Ce qui n'est pas vérifié

- Debug, ASan, Linux et Android : rejoués avec la phase 5. Debug et ASan passent 19/19, Linux aussi ;
  pour Android, voir le rapport de phase 5.
- L'inverse rigide par la forme `Mat3` (0,9 ms contre 1,4 ms au micro-banc de la phase 2a) n'est pas
  reprise : elle change les bits de `invModelMatrix`, donc les images.

## 5. Ce qui change pour CyVekyr et CyNebyr

Rien dans l'API ni dans les résultats. `GpuScene` et `RtScene` gagnent chacune un membre privé : un
consommateur doit recompiler contre les nouveaux en-têtes.

## 6. Ce qui manque dans les bibliothèques

Rien. Pour CySkalyr, une remarque, pas un manque : `worldToCameraRelative` n'aide que si les positions
sont déjà rangées en tableaux. Une variante qui lirait des positions à pas fixe dans un tableau de
structures (comme `ConstFloat4Records` pour les bornes) éviterait la copie. Cyveyl n'en a pas besoin :
sa boucle reste plus rapide.
