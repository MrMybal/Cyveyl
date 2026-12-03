---
id: rendering
title: Choisir un mode de rendu
description: Raster, éclairage hybride, path tracing temps réel et images de référence progressives.
section: Rendu
order: 3
sourceRevision: 2
previous: sandbox
next: materials
---

## Quatre modes, une scène {#modes}

Définissez `RenderSettings::mode` avant d'appeler `Renderer::renderFrame`. La scène, la caméra et les matériaux OpenPBR sont partagés entre les modes.

| Mode | Pipeline | Utilisation |
| --- | --- | --- |
| `RasterPure` | Buffer de visibilité clusterisé, résolution OpenPBR, cartes d'ombres, GTAO et post-traitement | Rendu raster de base sans requêtes de rayons |
| `Hybrid` | Buffer de visibilité et éclairage par requêtes de rayons | Ombres, réflexions et éclairage indirect ray tracés |
| `PathTraceRealtime` | Calcul wavefront, groupes de matériaux, ReSTIR DI/GI et SVGF | Path tracing à faible échantillonnage reconstruit temporellement |
| `PathTraceOffline` | Path tracing progressif à plusieurs rebonds | Images de référence accumulées et comparaison de matériaux |

Le moteur sélectionne `RasterPure` si un mode ray tracé est demandé sans support des requêtes de rayons ou sans scène RT. Les mesh shaders sont facultatifs ; le rendu de visibilité possède aussi un chemin compute/indirect. Consultez `Device::capabilities()` pour présenter le périphérique réel à vos utilisateurs.

## Régler la qualité {#quality}

`RenderSettings` contrôle les éliminations par frustum, cônes de normales et Hi-Z, la préférence pour les mesh shaders, les ombres, GTAO, TAA, le bloom et l'exposition automatique. Réglez `toneMapper` sur `AgX`, `ACES` ou `None`. Utilisez `maxBounces` et `samplesPerPixel` pour le path tracing, ainsi que `enableRestirDi`, `enableRestirGi` et `enableSvgf` pour la reconstruction temps réel. La réutilisation spatiale de ReSTIR choisit ses voisins selon leur compatibilité dans le G-buffer, et une carte de duplication réduit le poids de l'historique GI là où un même échantillon a été recopié sur beaucoup de pixels voisins : moins de taches de bruit d'une image à l'autre, pour une petite perte d'énergie.

Le rendu hors ligne accumule les échantillons sur plusieurs images. Utilisez `pathTraceAccumulatedSamples()` pour afficher la progression. Appelez `resetTemporalHistory()` après une coupe caméra ou une modification brutale de la scène ; sinon, l'historique de la vue précédente peut influencer la nouvelle image.

## Étendre la reconstruction {#hooks}

`DenoiserHook` et `UpscalerHook` permettent à une application d'ajouter des passes au graphe de rendu. Attachez une implémentation avec `setDenoiserHook` ou `setUpscalerHook` et conservez-la tant que le moteur l'utilise. Un hook de débruitage nul utilise SVGF natif ; un hook de mise à l'échelle nul utilise TAA natif.

NRD, OIDN, DLSS, FSR et XeSS sont des intégrations possibles pour l'application. Leurs SDK et adaptateurs ne sont pas fournis par ces interfaces. Vérifiez les conditions de chaque fournisseur et les exigences de la cible avant de les intégrer.
