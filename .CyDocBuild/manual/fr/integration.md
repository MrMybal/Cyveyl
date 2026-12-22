---
id: integration
title: Intégrer Cyveyl à une application
description: Lier le SDK, initialiser le moteur et gérer une cible hors écran ou une swapchain.
section: Intégration
order: 7
sourceRevision: 3
previous: large-worlds
next: api
---

## Lier le paquet installé {#cmake}

Configurez votre application avec un `CMAKE_PREFIX_PATH` contenant les préfixes d'installation de CySokl, CySkalyr, Cyprisme et Cyveyl. Tous doivent correspondre à votre compilateur, votre architecture et votre configuration, et CySkalyr et CySokl doivent être de la même variante (statiques ou partagés tous les deux).

```cmake
find_package(Cyveyl CONFIG REQUIRED)
add_executable(MyViewport main.cpp)
target_link_libraries(MyViewport PRIVATE Cyveyl::Cyveyl)
target_compile_definitions(MyViewport PRIVATE
    CYVEYL_SHADERS_DIR="${Cyveyl_SHADERS_DIR}"
    CYPRISME_SHADERS_DIR="${Cyprisme_SHADERS_DIR}"
    CYPRISME_SHARED_HEADERS_DIR="${Cyprisme_SHARED_HEADERS_DIR}"
)
```

Le paquet installé exporte `Cyveyl::Rhi`, `Cyveyl::RenderGraph`, `Cyveyl::Core` et la cible principale `Cyveyl::Cyveyl`. Liez séparément `Cyveyl::Gltf` si elle est disponible et nécessaire. Les répertoires d'inclusion des shaders et les SPIR-V précompilés doivent être déployés par l'application ; la liaison de la bibliothèque ne les déploie pas automatiquement.

## Initialiser un périphérique et le moteur {#initialize}

La fonction suivante initialise un moteur hors écran. Fournissez les chemins des shaders Cyveyl installés, des shaders et en-têtes partagés Cyprisme, ainsi que du répertoire SPIR-V compilé. Conservez ces objets pendant la boucle de rendu de votre application.

```cpp
#include <cyveyl/Cyveyl.h>
#include <filesystem>

cyveyl::Status initializeViewport(
    cyveyl::renderer::Renderer& renderer,
    cyveyl::rhi::Device& device,
    cyveyl::shader::ShaderSystem& shaders,
    const std::filesystem::path& shaderRoot,
    const std::filesystem::path& cyprismeShaders,
    const std::filesystem::path& cyprismeShared,
    const std::filesystem::path& spirvDirectory) {
    shaders.addDefaultIncludeDir(shaderRoot);
    shaders.addDefaultIncludeDir(cyprismeShaders);
    shaders.addDefaultIncludeDir(cyprismeShared);
    return renderer.initialize(device, shaders,
        {shaderRoot, spirvDirectory, 1024u});
}
```

Créez le périphérique avec `rhi::createVulkanDevice(DeviceDesc)` et examinez son `Result` avant d'en prendre possession. Activez `DeviceDesc::headless` pour le rendu hors écran. Construisez `ShaderSystem` avec le pointeur du périphérique. L'initialisation renvoie un `Status` ; affichez son message si la préparation échoue.

## Produire une image {#frame}

Envoyez un asset Cyprisme à `GpuScene`, ajoutez les matériaux, les instances et les lumières, puis configurez `Camera`. Créez une texture de couleur avec les usages requis par le moteur ou acquérez l'image suivante de la swapchain. Remplissez `RenderTargetDesc` avec son handle, ses dimensions, son format et ses layouts initial/final, puis appelez `renderFrame(scene, camera, target, settings)` et vérifiez le statut renvoyé.

Le moteur soumet et synchronise son travail. Présentez l'image selon l'API de la swapchain ou utilisez la texture hors écran dans votre application avec les bons layout et synchronisation. Conservez le périphérique, la scène, les shaders, la cible et les hooks tant qu'ils sont utilisés. Arrêtez le moteur avant de détruire son périphérique.

## Intégrer à un moteur hôte {#host-engine}

Un moteur qui embarque Cyveyl peut garder la main sur ce que la bibliothèque posséderait sinon :

| Besoin | API |
| --- | --- |
| Votre fenêtre et votre surface | `DeviceDesc::headless = false`, `DeviceDesc::instanceExtensions`, `SwapchainDesc::createSurface` |
| Aucun fil créé par Cyveyl | `RenderGraph::setRecordingExecutor`, `StreamingManager::setPageExecutor` |
| Votre journal et votre compte de la mémoire | `setLogSink`, `DeviceDesc::hostAllocation` (allocations CPU de Vulkan et de VMA) |
| Aucun processus lancé à l'exécution | construire avec `CYVEYL_RUNTIME_SLANGC=OFF` (SPIR-V précompilé seulement) |
| Des entités qui disparaissent | `GpuScene::removeInstance` (identifiants à génération) |
| Une image en mémoire | `Renderer::captureLdrTexture` |

Une extension peut aussi éclairer elle-même les surfaces opaques : avec `RenderSettings::enableOpaqueLighting = false`, les modes raster et Hybrid écrivent le ciel, les vecteurs de mouvement et des surfaces noires, sautent les passes qui ne servent qu'à leur propre éclairage, et appellent l'extension à `RenderStage::OpaqueLighting`, avant la transparence et le brouillard. `enableRayScene` lui donne la scène de lancer de rayons dans les modes raster.

Le rendu neuronal passe lui aussi par l'hôte : Cyveyl n'exécute aucun réseau et lui fournit des extensions de périphérique (`hostDeviceRequest`), ses objets Vulkan (`cyveyl/interop/VulkanInterop.h`), des passes en Vulkan brut dans le graphe de rendu (`addNativePass`), des conversions entre textures et tampons plats FP32 (`FlatBufferPasses`), des données d'image, un crochet de reconstruction, l'image finale sans interface et le rythme de présentation (`Swapchain::presentWithId`, `waitForPresent`), des crochets dans les shaders du traceur de chemins compilés depuis le module Slang de l'hôte, ses propres textures et fournisseurs de mips. Rien de tout cela ne coûte quoi que ce soit s'il n'est pas utilisé. Le fichier `docs/NeuralHostIntegration.md` du dépôt des sources décrit chaque point d'entrée.

## Utiliser les exemples {#examples}

| Exécutable | Utilisation |
| --- | --- |
| `cyveyl_example_headless_pathtrace` | Path tracing progressif ; `--spp 32 --out image.ppm` exporte une image |
| `cyveyl_example_cygamesdk_viewport` | Intégration d'une vue et utilisation de sa cible de rendu |
| `cyveyl_example_multiscale_planet` | Scène relative à la caméra avec atmosphère planétaire |

Les exemples s'activent avec `CYVEYL_BUILD_EXAMPLES`. L'exemple de vue illustre l'intégration sans exiger une installation de CyGameSDK.
