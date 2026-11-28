---
id: troubleshooting
title: Dépanner la préparation et le rendu
description: Résoudre les paquets absents, les erreurs de shaders, les capacités GPU et l'historique périmé.
section: Référence
order: 9
sourceRevision: 1
previous: api
next: licensing
---

## CMake ne trouve pas Cyprisme {#package}

Vérifiez que le préfixe contient `lib/cmake/Cyprisme/CyprismeConfig.cmake` et correspond à l'architecture compilée. Définissez `CYPRISME_PREFIX` pour les presets Windows ou passez `-DCMAKE_PREFIX_PATH=...` à CMake. Reconfigurez après avoir changé la dépendance. Une configuration réussie affiche le chemin des shaders Cyprisme installés.

## Les shaders manquent ou ne compilent pas {#shaders}

Vérifiez que `slangc` est dans PATH ou que `SLANG_DIR` désigne la racine du SDK. Reconfigurez et recompilez la cible des shaders. Assurez-vous que la racine des shaders Cyveyl, les chemins des shaders et en-têtes partagés Cyprisme et le répertoire SPIR-V précompilé correspondent à l'installation actuelle. Conservez les diagnostics du compilateur en cas de `ShaderCompileFailed`.

## Le périphérique échoue ou un mode RT affiche du raster {#device}

Actualisez le pilote Vulkan et examinez les capacités du périphérique. Le chemin raster exige davantage qu'un numéro de version Vulkan ; consultez les [prérequis de plateforme](doc:overview#platforms). L'absence de requêtes de rayons entraîne volontairement un repli raster. Aucune fenêtre ne s'ouvre avec `--headless` ; hors Windows, ce sandbox propose uniquement le chemin hors écran.

Si la couche de validation est introuvable, installez les couches Vulkan Khronos et définissez au besoin `VK_LAYER_PATH` vers leur répertoire de manifestes. Les diagnostics signalent un mauvais usage de l'application ou de l'API ; corrigez-les avant d'attribuer un défaut visuel au matériau.

## Images fantômes, accumulation périmée ou sélection inattendue {#history}

Réinitialisez l'historique temporel après un déplacement brutal de caméra ou le remplacement d'une scène. Vérifiez les dimensions de la cible et les coordonnées envoyées avec `RenderSettings::enablePick`. Lisez `Renderer::lastPickResult()` après la fin du rendu. Une absence de résultat est normale si le pixel sélectionné ne contient aucune géométrie.

## Le manuel local reste vide {#manual}

Copiez tout le répertoire `Documentation/`. `Documentation.html` a besoin du dossier `DocData/` placé à côté. Ouvrez le HTML lui-même plutôt que son manifeste JSON. Le lecteur exporté ne demande ni Node.js, ni serveur, ni connexion réseau.
