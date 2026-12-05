---
id: large-worlds
title: Diffuser la géométrie des grands mondes
description: Conserver les positions en double précision, budgéter les pages et composer les vues planétaires.
section: Rendu
parent: rendering
order: 6
sourceRevision: 2
previous: render-graph
next: integration
---

## Conserver les positions en double précision {#coordinates}

Cyveyl travaille dans le repère de Cyngine : +X devant, +Y à droite, +Z en haut, main gauche, et une unité vaut un centimètre. Utilisez `DVec3` et `SectorCoord` de CySkalyr pour la scène et la caméra. Les instances, les lumières et les corps planétaires conservent leurs coordonnées du monde en double précision. Lors de la synchronisation, le CPU soustrait la position de la caméra avant d'envoyer des positions flottantes relatives à celle-ci. Évitez de convertir les positions absolues du monde en float dans le code de l'application.

L'espace de vue de la caméra est son propre repère (profondeur selon +X), avec une projection reversed-Z infinie, et les faces avant sont dans le sens horaire. Conservez les mêmes conventions de coordonnées et de projection pour fournir des transformations ou composer une autre vue. Réinitialisez l'historique après une téléportation de la caméra.

## Budgéter la géométrie virtualisée {#streaming}

`StreamingManager` relie la sélection du DAG Cyprisme et `PageStreamer` à un budget VRAM. La page racine 0 reste épinglée pour conserver une représentation affichable même lors des évictions. Le shader GPU de sélection du DAG évalue l'erreur géométrique projetée et produit les demandes de résidence.

Choisissez les budgets et les niveaux de détail adaptés à votre scène. La racine épinglée maintient une représentation grossière ; les pages plus détaillées demandent toujours de la mémoire et des transferts.

Les pages sont décodées en arrière-plan. Par défaut, le chargeur de chaque maillage diffusé décode sur un fil qui lui est propre. Un moteur qui a son propre système de tâches passe un exécuteur avec `StreamingManager::setPageExecutor` (un `cyprisme::IPageExecutor`) : Cyveyl ne crée alors aucun fil et confie le décodage à cet exécuteur. L'exécuteur doit vivre plus longtemps que le gestionnaire.

## Animer et mettre à jour les structures {#animation}

`SkeletalRefitPipeline` utilise les poids de skinning GPU Cyprisme, applique le skinning linéaire et actualise les bornes des meshlets. `RtScene::refitMeshBlas` permet les mises à jour sur place des BLAS pour la géométrie dynamique. Fournissez des entrées d'animation valides et synchronisez les données d'accélération avec la géométrie affichée.

## Ajouter un arrière-plan planétaire {#planet}

Définissez un `PlanetaryBodyDesc` sur `GpuScene` et activez `RenderSettings::enableMultiScaleAtmosphere`. Le shader atmosphérique utilise des calculs rayon-sphère à l'échelle du kilomètre et la diffusion Rayleigh/Mie derrière la scène locale. L'exemple multi-échelle illustre cette composition. Cette fonction assure le rendu, sans générateur de terrain ni simulation planétaire.
