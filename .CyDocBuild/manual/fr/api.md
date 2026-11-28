---
id: api
title: Repères de l'API publique
description: Trouver les en-têtes publics, les points d'entrée et les règles de durée de vie.
section: Intégration
parent: integration
order: 8
sourceRevision: 1
previous: integration
next: troubleshooting
---

## Modules et en-têtes {#modules}

Utilisez `#include <cyveyl/Cyveyl.h>` comme en-tête principal. Les en-têtes publics exposent des types indépendants du backend ; les modules de l'application n'ont pas besoin d'en-têtes Vulkan, volk ou VMA.

| Espace de noms / en-tête | Rôle |
| --- | --- |
| `rhi/Device.h` | Création du périphérique, capacités, ressources et files |
| `rhi/CommandList.h` | Commandes, barrières, copies et dispatch |
| `shader/ShaderSystem.h` | Compilation des shaders, inspection SPIR-V et rechargement |
| `graph/RenderGraph.h` | Déclaration des passes et dépendances de ressources |
| `graph/GpuProfiler.h` | Temps des passes et export de traces |
| `scene/GpuScene.h`, `scene/Camera.h` | Assets de scène, instances, éclairage et caméra |
| `scene/Material.h`, `scene/TextureManager.h` | Paramètres de matériaux et envoi des textures |
| `renderer/Renderer.h`, `renderer/RenderSettings.h` | Cycle de vie du moteur, cibles et qualité |
| `renderer/DenoiserHook.h`, `renderer/UpscalerHook.h` | Extensions de reconstruction fournies par l'application |

## Points d'entrée principaux {#entry-points}

```cpp
// cyveyl::renderer::Renderer
Status initialize(rhi::Device&, shader::ShaderSystem&, const RendererDesc&);
Status renderFrame(scene::GpuScene&, scene::Camera&,
                   const RenderTargetDesc&, const RenderSettings&,
                   graph::GpuProfiler* profiler = nullptr);
void resetTemporalHistory() noexcept;
void shutdown();
```

`initialize` associe le périphérique et les shaders et prépare les pipelines. `renderFrame` écrit dans la cible fournie et renvoie un statut d'erreur en cas d'échec. `resetTemporalHistory` efface l'historique accumulé. `shutdown` libère les ressources du moteur. Ces signatures appartiennent à l'espace de noms et à la classe du moteur ; cet extrait est une référence, pas une unité de compilation autonome.

## Erreurs et durée de vie {#errors}

Les opérations utilisent `Status` ou `Result<T>`. Testez `isOk()` ou la conversion booléenne avant d'appeler `value()` ou `takeValue()`. Conservez `Status::message` pour présenter les échecs. Les handles de ressources appartiennent à leur périphérique ; détruisez-les via celui-ci après la fin du travail qui les utilise. `Device::readBuffer` lit la mémoire visible par le CPU et exige que l'appelant attende la fin des écritures GPU.

Les en-têtes installés définissent le contrat public complet. Ce manuel explique les points d'entrée sans distribuer les implémentations. Consultez [l'intégration](doc:integration) pour la séquence de préparation et le [dépannage](doc:troubleshooting) pour les échecs courants.
