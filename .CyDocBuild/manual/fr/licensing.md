---
id: licensing
title: Licences et distribution
description: Comprendre la licence MIT de Cyveyl et le périmètre des composants tiers.
section: Référence
order: 10
sourceRevision: 2
previous: tracing
next:
---

## Cyveyl {#license}

Cyveyl est sous licence MIT, copyright 2026 MrMybal CyberAlien. Conservez le fichier `LICENSE` complet fourni avec les sources ou le SDK installé. La licence MIT autorise l'utilisation, la modification et la redistribution sous réserve de ses obligations de conservation des mentions et de son exclusion de garantie.

## Composants {#components}

| Composant | Licence | Périmètre |
| --- | --- | --- |
| Cyprisme | MIT ; conserver les notices de son paquet | Runtime géométrique externe ; Cook pour les exemples et outils ; support glTF facultatif |
| volk | MIT | Chargeur dynamique Vulkan fourni |
| VulkanMemoryAllocator | MIT | Implémentation d'allocation GPU fournie |
| Vulkan-Headers | Apache-2.0 OR MIT | En-têtes de l'API Vulkan fournis |
| Slang | Apache-2.0 avec exception LLVM et notices tierces associées | Compilateur de shaders externe ; bibliothèque d'exécution facultative |
| Couches de validation Vulkan Khronos | Apache-2.0 | Diagnostics de développement facultatifs |
| CyDoc 0.2.0 | MIT | Lecteur et outil de génération de ce manuel, distincts de la bibliothèque de rendu |
| CyInsightLib 0.1.0 | MIT | Runtime partagé de débogage facultatif avec `CYVEYL_TRACE=ON` ; absent de la compilation OFF par défaut |

Cyveyl fournit les notices intégrées dans `third_party/licenses/` ; le SDK les installe dans `share/Cyveyl/licenses/`. Le manifeste des sources consigne les révisions fixées et les empreintes SHA-256. La notice CyDoc du manuel est fournie dans `DocData/cydoc.LICENSE.txt`. Conservez ces notices avec les composants redistribués concernés. Le tableau est un index, sans remplacer les textes complets ni les notices des paquets externes.

## Intégrations facultatives {#optional}

Les SDK externes de débruitage et de mise à l'échelle ont leurs propres conditions de distribution. Les interfaces de hooks ne contiennent pas le code des fournisseurs et n'accordent aucun droit sur leurs SDK. Android demande un NDK installé séparément ; le pilote Vulkan provient de la plateforme ou du fabricant du matériel.

## Liens du projet {#links}

- [Dépôt des sources](https://github.com/MrMybal/Cyveyl)
- [Suivi des problèmes](https://github.com/MrMybal/Cyveyl/issues)
- [Sources de CyDoc](https://github.com/MrMybal/CyDoc)
