---
id: quickstart
title: Compiler votre première vue
description: Configurer les dépendances, compiler sous Windows et lancer le sandbox.
section: Guides
parent: overview
order: 1
sourceRevision: 1
previous: overview
next: sandbox
---

## Préparer les outils {#requirements}

Utilisez CMake 3.24+, un compilateur C++20 et Python 3. Les presets Windows sélectionnent Visual Studio 2022 x64. Pour une compilation portable, installez Ninja et un compilateur adapté. Installez un pilote Vulkan répondant aux [capacités requises](doc:overview#platforms).

Compilez et installez d'abord Cyprisme pour la même architecture et la même configuration. Son paquet doit fournir `Cyprisme::Runtime` ; les exemples, le sandbox et les tests GPU utilisent aussi `Cyprisme::Cook`. Le chargeur glTF facultatif est compilé uniquement si `Cyprisme::Gltf` est disponible.

Installez Slang localement pour compiler les shaders de rendu. Définissez `SLANG_DIR` vers la racine de son SDK ou placez `slangc` dans PATH. Un SDK Vulkan peut aussi fournir le compilateur. Les bibliothèques de base peuvent être compilées sans Slang, mais l'exécution du moteur demande des binaires de shaders correspondants ou un compilateur. Installez les couches de validation Khronos si vous laissez la validation activée.

## Compiler sous Windows {#windows}

Depuis la racine des sources Cyveyl, définissez `CYPRISME_PREFIX` vers le préfixe d'installation de Cyprisme. Les chemins suivants sont des exemples à adapter :

```powershell
$env:CYPRISME_PREFIX = 'C:/SDK/Cyprisme'
$env:SLANG_DIR = 'C:/SDK/slang'
python scripts/build.py --preset windows-x64-tests --examples --sandbox --measurements
```

CMake utilise les en-têtes Vulkan, volk et VMA fournis sans les télécharger. Les dépendances et les chaînes de compilation doivent être installées au préalable. La commande compile en Release les bibliothèques, le sandbox, les exemples, les mesures et les exécutables de tests dans `build/windows-x64-tests/`.

```powershell
./build/windows-x64-tests/Release/cyveyl_sandbox.exe
```

Le sandbox ouvre une scène de démonstration. Consultez ses [commandes et modes](doc:sandbox). Pour une exécution hors écran :

```powershell
./build/windows-x64-tests/Release/cyveyl_sandbox.exe --headless --frames 4
```

## Compilation portable et Android {#portable}

Avec Ninja, une installation locale de Slang et un préfixe Cyprisme compatible :

```sh
cmake --preset portable-tests -DCMAKE_PREFIX_PATH=/opt/cyprisme -DCYVEYL_BUILD_EXAMPLES=ON -DCYVEYL_BUILD_SANDBOX=ON
cmake --build --preset portable-tests
```

Hors Windows, le sandbox ne possède pas d'implémentation de fenêtre native ; utilisez `--headless`. Pour Android, placez CMake et Ninja dans PATH et fournissez un NDK local ainsi qu'une installation Android ARM64 de Cyprisme :

```sh
python scripts/build_android.py --ndk /opt/android-ndk --cyprisme-android-prefix /opt/cyprisme-android
```

Cette commande produit des bibliothèques, sans application Android ni intégration de fenêtre.

## Installer le SDK {#install}

```sh
cmake --install build/windows-x64-tests --config Release --prefix build/install
```

Le préfixe reçoit les en-têtes, les bibliothèques statiques, les exports CMake, les sources des shaders, les notices de licence et le manuel complet dans `share/Cyveyl/Documentation/`. Le déploiement de l'application doit aussi fournir ses binaires de shaders et ses ressources d'exécution. Passez à [l'intégration dans une application](doc:integration).
