<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel (HTML local)</a><br>
      <a href="https://github.com/MrMybal/Cyveyl">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>Cyveyl</strong></td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>Distribution des sources</strong></p>
      <p><sub>C++20 · Vulkan 1.3+</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">Cyveyl</h1>

Un moteur de rendu C++20 modulaire pour les développeurs qui ont besoin d'une vue Vulkan, de rendu hors écran ou d'une couche de rendu pour leur moteur. Cyveyl associe un graphe de rendu déclaratif, la géométrie virtualisée Cyprisme et un modèle de matériau OpenPBR partagé entre quatre modes de rendu.

> **0.1.0 · Distribution des sources**
>
> Compilez les bibliothèques et le sandbox facultatif depuis les sources. Consultez les [notes de version et limites actuelles](VERSION.fr.md) et signalez les problèmes dans le [suivi](https://github.com/MrMybal/Cyveyl/issues).

## Ce que vous pouvez faire

Intégrez Cyveyl à votre application, produisez une image dans une texture ou une swapchain et choisissez le raster, l'éclairage hybride, le path tracing temps réel ou le path tracing progressif hors ligne. Le sandbox Windows propose une scène de démonstration, des vues de débogage, des commandes de caméra et la sélection GPU. Un chargeur de scène glTF facultatif est disponible si Cyprisme fournit le support glTF.

Ouvrez [Documentation/Documentation.html](Documentation/Documentation.html#/fr/overview) depuis une copie téléchargée pour lire le manuel complet anglais/français. Conservez `DocData/` à côté. Le lecteur fonctionne depuis les fichiers locaux ; la vue des sources GitHub n'exécute pas le manuel HTML.

## Fonctionnalités

- **RHI publique** : en-têtes indépendants du backend, implémentation Vulkan isolée, détection des capacités, ressources bindless, swapchain et rendu hors écran.
- **Graphe de rendu** : dépendances de ressources, suppression des passes inutiles, barrières synchronization2, aliasing mémoire des textures transitoires et horodatages GPU exportables en Chrome Trace JSON.
- **Géométrie Cyprisme** : visibilité clusterisée, rendu par mesh shaders ou compute/indirect, diffusion des pages DAG, skinning GPU et mise à jour des structures d'accélération.
- **Ombrage OpenPBR partagé** : composition de slabs en Slang, paramètres de vernis, couche mince et duvet, avec gestion des textures.
- **Quatre modes** : `RasterPure`, `Hybrid`, `PathTraceRealtime` et `PathTraceOffline` ; calcul wavefront, ReSTIR DI/GI et SVGF pour le chemin temps réel.
- **Grands mondes** : positions en double précision, données GPU relatives à la caméra, reversed-Z et composition d'atmosphères planétaires.
- **Interfaces d'extension** : hooks de débruitage et de mise à l'échelle fournis par l'application. Les SDK et adaptateurs des fournisseurs sont des intégrations séparées.

---

## Installation

Ce dépôt fournit les sources, sans installateur précompilé. Le sandbox interactif utilise Win32 sous Windows x64. Des presets CMake portables/hors écran et une chaîne Android ARM64 sont fournis ; les autres cibles exigent leurs propres compilations et validations. Aucun backend Metal ou DirectX n'est fourni.

Le rendu raster exige Vulkan 1.3 avec indexation des descripteurs, adresses de buffers, rendu dynamique, synchronization2 et sémaphores timeline. Les modes ray tracés demandent aussi les requêtes de rayons et les structures d'accélération ; les demandes non prises en charge se replient sur le raster. Les mesh shaders sont facultatifs.

## Sources, compilation et bibliothèques nécessaires

Utilisez **CMake 3.24+**, un **compilateur C++20** et **Python 3**. Les presets Windows sélectionnent Visual Studio 2022 x64 ; les presets portables utilisent Ninja. Installez d'abord **Cyprisme** pour la même architecture et configuration : `Cyprisme::Runtime` est requis, et les exemples, le sandbox et les tests GPU utilisent aussi `Cyprisme::Cook`. Le chargeur facultatif demande `Cyprisme::Gltf`.

Installez **Slang** pour compiler les shaders de rendu et les **couches de validation Vulkan Khronos** pour les exécutions avec validation. Définissez `SLANG_DIR` vers la racine du SDK ou placez `slangc` dans PATH. Les en-têtes Vulkan, volk et VMA sont fournis ; CMake ne télécharge pas de dépendances. Une compilation hors ligne suppose que les dépendances et outils externes sont déjà installés.

```sh
git clone https://github.com/MrMybal/Cyveyl.git
cd Cyveyl
```

Dans PowerShell, adaptez ces exemples de chemins de SDK :

```powershell
$env:CYPRISME_PREFIX = 'C:/SDK/Cyprisme'
$env:SLANG_DIR = 'C:/SDK/slang'
python scripts/build.py --preset windows-x64-tests --examples --sandbox --measurements
./build/windows-x64-tests/Release/cyveyl_sandbox.exe
```

**1–4** sélectionnent le mode, **A/D** font tourner la caméra, **W/S** changent la distance d'orbite, **F1–F6** choisissent les vues de débogage et le bouton gauche demande une sélection GPU.

<details>
<summary>Exécution hors écran, installation du SDK et compilations portables</summary>

```sh
python scripts/validate.py --run-examples --run-sandbox-headless
cmake --install build/windows-x64-tests --config Release --prefix build/install
```

Les applications lient `Cyveyl::Cyveyl` avec `find_package(Cyveyl CONFIG REQUIRED)`. Le SDK installé contient les en-têtes, les bibliothèques statiques, les sources des shaders, les notices et le manuel complet. Déployez aussi les shaders compilés et les ressources d'exécution de votre application.

Avec Ninja et un préfixe Cyprisme local compatible :

```sh
cmake --preset portable-tests -DCMAKE_PREFIX_PATH=/opt/cyprisme -DCYVEYL_BUILD_EXAMPLES=ON -DCYVEYL_BUILD_SANDBOX=ON
cmake --build --preset portable-tests
```

Utilisez `cyveyl_sandbox --headless --frames 4` hors Windows. Le [manuel](Documentation/Documentation.html#/fr/quickstart/portable) décrit la compilation avec le NDK Android et ses limites.

</details>

---

## Licence

Cyveyl utilise la [licence MIT](LICENSE). Copyright © 2026 MrMybal CyberAlien.

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [Cyprisme](https://github.com/MrMybal/Cyprism) | [MIT](https://github.com/MrMybal/Cyprism/blob/main/LICENSE), et notices de son paquet | Runtime géométrique externe ; Cook pour les exemples/outils ; glTF facultatif |
| [volk](https://github.com/zeux/volk) | [MIT](third_party/licenses/volk.LICENSE.md) | Chargeur dynamique Vulkan fourni |
| [VulkanMemoryAllocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) | [MIT](third_party/licenses/vma.LICENSE.txt) | Allocateur GPU fourni |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 OR MIT](third_party/licenses/vulkan-headers.LICENSE.md) | En-têtes d'API fournis |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 avec exception LLVM et notices associées](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilateur de shaders externe ; bibliothèque d'exécution facultative |
| [Couches de validation Vulkan](https://github.com/KhronosGroup/Vulkan-ValidationLayers) | [Apache-2.0](https://github.com/KhronosGroup/Vulkan-ValidationLayers/blob/main/LICENSE.txt) | Diagnostics de développement facultatifs |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/cydoc.LICENSE.txt) | Lecteur et génération du manuel, distincts du moteur |

Conservez les notices complètes des composants redistribués. Consultez les [détails des licences](docs/Licensing.md) et le [manifeste des révisions fixées](third_party/manifest.json). Les SDK externes de débruitage et de mise à l'échelle conservent leurs propres conditions.

## Références et liens

- [Manuel français](Documentation/Documentation.html#/fr/overview) · [English manual](Documentation/Documentation.html#/en/overview)
- [Notes de version et limites](VERSION.fr.md)
- [Dépôt](https://github.com/MrMybal/Cyveyl) · [Problèmes](https://github.com/MrMybal/Cyveyl/issues)
- [Architecture](docs/Architecture.md) · [Intégration](docs/ConsumerHandoff.md)
