---
id: sandbox
title: Explorer le sandbox
description: Changer de mode de rendu, examiner les vues de débogage et charger une scène glTF.
section: Guides
parent: quickstart
order: 2
sourceRevision: 1
previous: quickstart
next: rendering
---

## Parcourir la démonstration {#controls}

Lancez `cyveyl_sandbox` après l'avoir [compilé](doc:quickstart#windows). La fenêtre interactive native est disponible sous Windows. La scène intégrée utilise la géométrie Cyprisme et des matériaux OpenPBR.

| Entrée | Action |
| --- | --- |
| 1 / 2 / 3 / 4 | RasterPure / Hybrid / PathTraceRealtime / PathTraceOffline |
| A / D | Faire tourner la caméra autour de la scène |
| W / S | Réduire / augmenter la distance d'orbite |
| Bouton gauche de la souris | Demander une sélection GPU dans le buffer de visibilité |
| M | Activer ou désactiver l'atmosphère multi-échelle |
| R | Demander le rechargement des shaders |
| Échap | Fermer la fenêtre |

Le changement de mode et le déplacement de la caméra réinitialisent l'accumulation temporelle. Un mode ray tracé non pris en charge se replie sur le rendu raster.

## Examiner une image {#debug}

F1 sélectionne l'image normale ; F2 affiche les identifiants de meshlets, F3 les niveaux de détail du DAG, F4 les cônes de normales, F5 les normales du monde et F6 la variance. F1–F6 sont des commandes de débogage, pas des raccourcis d'aide. La variance permet d'examiner le path tracer temps réel et son historique de débruitage.

## Charger du glTF {#gltf}

Si votre installation Cyprisme exporte `Cyprisme::Gltf`, CMake ajoute la cible facultative `Cyveyl::Gltf` et active le chargement glTF dans le sandbox :

```sh
cyveyl_sandbox --gltf /path/to/demo.glb
```

Conservez les textures et les buffers externes à côté des fichiers `.gltf`. La prise en charge des formats dépend du chargeur Cyprisme installé. Si la cible facultative est absente, recompilez Cyprisme avec son support glTF avant de recompiler Cyveyl.

## Exécuter sans fenêtre {#headless}

```sh
cyveyl_sandbox --headless --frames 4
```

Utilisez `--frames` pour limiter la durée d'exécution. Le fonctionnement hors écran demande toujours un périphérique Vulkan compatible et les shaders. Les trois exemples d'intégration présentent le path tracing progressif, une vue intégrée et une scène planétaire multi-échelle ; les noms de leurs exécutables figurent dans [l'intégration](doc:integration#examples).
