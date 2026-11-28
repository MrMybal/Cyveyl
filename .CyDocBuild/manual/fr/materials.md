---
id: materials
title: Créer des matériaux OpenPBR
description: Construire les paramètres de matériau et partager le modèle d'ombrage entre les modes.
section: Rendu
parent: rendering
order: 4
sourceRevision: 1
previous: rendering
next: render-graph
---

## Ajouter un matériau {#builder}

Incluez `cyveyl/scene/Material.h` ou l'en-tête principal. `MaterialBuilder` produit les données utilisées par `GpuScene::addMaterial`. L'indice renvoyé peut être affecté à `InstanceDesc::materialIndex`.

```cpp
const auto gold = scene.addMaterial(
    cyveyl::scene::MaterialBuilder{}
        .baseColor(0.98f, 0.78f, 0.30f)
        .metallic(1.0f)
        .roughness(0.16f)
        .build());
```

Utilisez une base diélectrique avec une couche de vernis pour une surface de type céramique, ou une pondération métallique et une couleur de base pour un conducteur. `TextureManager` assure la gestion des textures. Le chargeur de scène glTF facultatif actuel crée des couleurs OpenPBR par défaut ; il ne transfère pas une configuration complète de textures et matériaux glTF.

## Comprendre la BSDF partagée {#bsdf}

La résolution raster, l'éclairage hybride et les deux path tracers évaluent le modèle Slang `OpenPbrSlab`. Il comprend GGX anisotrope, diffusion rugueuse, teinte des conducteurs, compensation des diffusions multiples, vernis, interférences de couche mince et duvet. Les différences de visibilité, d'échantillonnage et de reconstruction peuvent néanmoins produire des images différentes.

`ISlab` définit l'évaluation, l'échantillonnage, l'albédo directionnel et l'émission. `VerticalLayer<Top, Bottom>` compose des couches ; `HorizontalMix<A, B>` mélange des modèles de slabs. Ces interfaces sont résolues à la compilation des shaders ; aucun éditeur graphique de matériaux n'est fourni.

## Comparer une surface {#compare}

Utilisez la même caméra, le même éclairage et la même exposition en raster et en mode hors ligne. Laissez l'image hors ligne accumuler des échantillons avant la comparaison. Réinitialisez l'historique temporel après une modification et examinez les normales du monde si l'ombrage semble incorrect. Vérifiez l'espace colorimétrique des textures, les UV et la rugosité avant d'augmenter le nombre d'échantillons.
