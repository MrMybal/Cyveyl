---
id: tracing
title: Capturer des traces de débogage
description: Enregistrer les portées CPU, marqueurs d'image, diagnostics et résultats du profileur GPU avec CyInsightLib.
section: Référence
order: 9.5
previous: troubleshooting
next: licensing
sourceRevision: 1
---

## Activer le traçage {#enable}

Configurez votre compilation habituelle de Cyveyl avec `-DCYVEYL_TRACE=ON`, puis recompilez. Ce mode facultatif fonctionne indépendamment de Release ou Debug. Il utilise un runtime CyInsightLib partagé unique. Un paquet partagé compatible déjà installé est réutilisé ; sinon CMake récupère la révision indiquée par le guide officiel d'intégration. Le dépôt privé utilise vos identifiants Git habituels. Une copie locale ou un paquet installé permet la compilation hors ligne.

La valeur par défaut `CYVEYL_TRACE=OFF` retire l'instrumentation sans évaluer ses arguments. Aucun runtime ni téléchargement de CyInsightLib n'est requis. Seul Cyveyl est instrumenté ; ses dépendances de rendu ne sont pas modifiées.

## Enregistrer une exécution {#capture}

Le sandbox et les trois exemples intégrés acceptent les mêmes options de capture :

```powershell
./build/trace/Release/cyveyl_sandbox.exe --headless --frames 4 --trace build/trace/sandbox.cytrace
```

Utilisez l'emplacement de l'exécutable produit par votre compilation. `--trace-live` collecte en mémoire sans fichier et affiche un bilan final. Ces options n'ajoutent pas de mode de rendu. Si le traçage ne peut pas démarrer, l'application affiche l'erreur et poursuit son travail normal. Sans option de capture, ces applications ne démarrent aucune session.

La capture contient les portées CPU, marqueurs d'image, valeurs numériques de rendu et avertissements/erreurs Vulkan. Les fichiers peuvent contenir des chemins sources et des diagnostics ; conservez-les avec vos données de débogage.

## Utiliser la session de votre application {#host}

Si vous intégrez Cyveyl, démarrez la session CyInsightLib de votre application et placez ses marqueurs d'image autour de la boucle. Cyveyl contribue au même runtime. Conservez la session jusqu'à la fin des producteurs et des portées, puis arrêtez-la avant de décharger les modules instrumentés. L'initialisation des bibliothèques ne démarre aucune session et n'ouvre aucun fichier.

## Temps GPU {#gpu}

Passez et résolvez un `GpuProfiler` comme d'habitude pour inclure les temps des passes GPU avec leurs noms. Le traçage CPU seul n'ajoute ni attente ni requête GPU. Ces zones GPU ne sont pas calibrées et n'ont pas d'identifiant d'image CPU : leur horloge n'est pas alignée sur celle du CPU, et les résultats différés ne doivent pas être attribués à l'image courante.

Pour les instructions complètes de paquet CMake et d'intégration à l'application hôte, consultez `docs/Tracing.md` dans les sources et le [guide d'intégration CyInsightLib](https://github.com/MrMybal/CyInsightLib/blob/main/docs/Integration.md).
