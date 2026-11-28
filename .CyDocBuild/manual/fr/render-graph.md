---
id: render-graph
title: Organiser les passes de rendu
description: Déclarer les dépendances de ressources, synchroniser les passes et mesurer le travail GPU.
section: Rendu
parent: rendering
order: 5
sourceRevision: 1
previous: materials
next: large-worlds
---

## Déclarer les accès aux ressources {#passes}

`cyveyl::graph::RenderGraph` construit une image à partir de passes qui déclarent leurs lectures et écritures de textures et de buffers. Importez les ressources de l'application, créez les intermédiaires transitoires et décrivez chaque accès. Des déclarations exactes permettent au graphe d'ordonner le travail et d'insérer les barrières synchronization2.

La compilation détecte les cycles et renvoie `StatusCode::GraphCycle`. Les passes qui ne contribuent ni à une sortie importée ni à un effet de bord déclaré peuvent être éliminées. Marquez le travail visible à l'extérieur avec `setSideEffect(true)` lorsqu'il n'a pas de sortie dans le graphe.

## Réutiliser la mémoire transitoire {#memory}

Le graphe calcule la durée de vie des ressources et peut faire partager la mémoire à des textures transitoires dont les durées de vie ne se chevauchent pas. Les ressources importées restent sous la responsabilité de l'appelant. Décrivez correctement les layouts initiaux et finaux aux frontières d'intégration et conservez les handles importés jusqu'à la fin du travail GPU.

L'aliasing dépend des durées de vie et de la compatibilité des allocations ; toutes les ressources ne partagent pas nécessairement la mémoire. Examinez le plan compilé et le profileur pour la charge réellement exécutée.

## Mesurer une image {#profiling}

Passez un `GpuProfiler` à `Renderer::renderFrame` pour relever les horodatages GPU autour des passes exécutées. `exportChromeTraceJson()` produit un fichier Chrome Trace JSON consultable dans les outils compatibles, dont Perfetto. Conservez la même vue, scène, qualité et quantité d'échantillons pour comparer les modes. Une étape d'accumulation progressive ne correspond pas à une image hors ligne convergée.
