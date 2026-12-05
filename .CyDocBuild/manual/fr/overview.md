---
id: overview
title: Cyveyl
description: Un moteur Vulkan modulaire pour applications C++ et vues intégrées.
section: Guides
order: 0
sourceRevision: 5
next: quickstart
---

> **Problème connu — Meta Quest 3 (Adreno 740).** Mesuré avec la 2.0.1, pas refait depuis : 13 tests sur 19 font planter le compilateur de shaders du pilote Adreno à la création de leurs pipelines, comme en 1.0.0, et le test de parité neuronale dépasse sa tolérance sur deux convolutions F16. Les 16 shaders compute qui font planter le compilateur : `ClusterCull`, `ClusterCullPass1`, `ClusterCullPass2`, `ClusteredLights`, `DagCutGpu`, `DdgiTraceProbes`, `DdgiUpdateIrradiance`, `DdgiUpdateVisibility`, `DebugVisualize`, `DepthOfField`, `ExtHookSim`, `Gtao`, `HizSsr`, `HybridLighting`, `MassiveInstanceCull`, `MipFeedback`. Les passes GPU de Cyveyl ne tournent pas sur ce casque. La sonde et les résultats sont dans `tools/quest3-adreno/` du dépôt des sources.

## Ce que vous pouvez créer {#purpose}

Cyveyl est un moteur de rendu C++20 pour les applications qui ont besoin d'une vue hors écran ou d'une swapchain Vulkan. Il associe une interface de rendu indépendante du backend, un graphe de rendu, la géométrie virtualisée Cyprisme et un modèle de matériau OpenPBR partagé. Vous pouvez afficher une scène en rastérisation (résolution du buffer de visibilité ou Forward+), en éclairage hybride, en path tracing temps réel ou en path tracing progressif hors ligne. Un moteur hôte peut aussi garder la fenêtre, les fils, le journal et les allocations, et apporter son propre rendu neuronal par les crochets de Cyveyl.

Cette distribution des sources porte la version **2.3.0**, sous licence MIT. Elle ne contient pas d'installateur autonome. Compilez les bibliothèques et le sandbox facultatif avec votre compilateur local, des installations de CySokl 0.3.1, CySkalyr 0.12.0 et Cyprisme 0.8, et les outils Slang.

## Commencer {#getting-started}

1. [Compilez et lancez le sandbox](doc:quickstart) pour obtenir une première vue.
2. [Choisissez un mode de rendu](doc:rendering) et examinez les capacités du GPU.
3. [Intégrez le moteur](doc:integration) à votre application.
4. Découvrez les [matériaux](doc:materials), le [graphe de rendu](doc:render-graph) et les [grands mondes](doc:large-worlds).

## Plateformes et prérequis {#platforms}

Le sandbox interactif utilise Win32 sous Windows x64. Le rendu hors écran et les presets CMake portables permettent de développer sur d'autres systèmes Vulkan ; Linux et Android exigent leurs propres chaînes de compilation et des essais sur la cible. La chaîne Android ARM64 cible l'API 33 par défaut. Aucun backend Metal ou DirectX n'est fourni.

Le rendu raster exige Vulkan 1.3 et les fonctions requises par la RHI, notamment l'indexation des descripteurs, les adresses de buffers, le rendu dynamique, synchronization2 et les sémaphores timeline. Les modes ray tracés nécessitent aussi les requêtes de rayons et les structures d'accélération. Le numéro de version Vulkan ne suffit pas à établir qu'un GPU possède toutes les capacités nécessaires.

## Trouver une réponse {#navigation}

Parcourez l'arbre des pages ou utilisez Ctrl+K pour la recherche locale. Choisissez English ou Français dans le lecteur. Les liens directs désignent la même page et la même section dans les deux langues. Le manuel s'ouvre depuis les fichiers locaux ; gardez `DocData/` à côté de `Documentation.html` lorsque vous le copiez.
