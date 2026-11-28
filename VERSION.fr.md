# Historique des versions de Cyveyl

[English](VERSION.md)

## Distribution actuelle

La version **0.1.0** est distribuée sous forme de sources, avec un sandbox, des exemples et des tests compilables localement en option. Aucun installateur précompilé n'est inclus. Le manuel humain anglais/français est fourni dans `Documentation/Documentation.html`, généré avec CyDoc **0.2.0** ; la bibliothèque de rendu reste en **0.1.0**.

### Limites actuelles

- Le sandbox interactif utilise uniquement Win32. Linux/hors écran et Android ARM64 disposent d'outils de compilation mais nécessitent une validation sur cible ; les outils Android produisent des bibliothèques, sans application. Aucun backend Metal ou DirectX n'est fourni.
- Une version Vulkan 1.3 ne garantit pas toutes les fonctions de base requises. Les modes ray tracés exigent les requêtes de rayons et les structures d'accélération ; les mesh shaders sont facultatifs.
- Les hooks de débruitage et de mise à l'échelle sont des interfaces d'extension, sans adaptateurs NRD, OIDN, DLSS, FSR ou XeSS intégrés.
- Le chargeur de scène glTF facultatif exige `Cyprisme::Gltf`. Il crée actuellement des couleurs OpenPBR par défaut et ne transfère pas une configuration complète de textures et matériaux glTF.
- Les outils externes Cyprisme et Slang doivent être installés avant une compilation de rendu hors ligne. L'application doit déployer les shaders et ressources d'exécution correspondants.

Utilisez le [suivi des problèmes](https://github.com/MrMybal/Cyveyl/issues) pour les signalements. Ces notes ne fournissent pas d'inventaire des tickets défaut par défaut.

## 0.1.0 — Architecture et fonctions de rendu (jalons 0 à 6)

- **Jalon 0 — RHI Vulkan 1.3/1.4, Slang et graphe de rendu** : dépendances volk, Vulkan-Headers et VMA fournies avec révisions fixées et manifeste SHA-256. RHI isolée dans `src/rhi/vulkan/`, détection des capacités, files et sémaphores timeline, mémoire VMA, bindless, adresses de buffers, rendu dynamique, swapchain et rendu hors écran. `ShaderSystem` compile les shaders Slang et gère le rechargement facultatif. Le graphe gère les dépendances, les passes inutiles, les barrières, l'aliasing mémoire et les traces GPU.
- **Jalon 1 — Cyprisme et visibilité** : utilisation directe de `Cyprisme::Runtime` et des structures partagées. Caméra à grands mondes, reversed-Z infini, jitter et vecteurs de mouvement ; scène GPU et buffer de visibilité clusterisé avec frustum, cônes de normales, Hi-Z, mesh shaders ou repli compute/indirect et vues de débogage.
- **Jalon 2 — OpenPBR, slabs et raster** : interfaces `ISlab`, composition verticale et mélange horizontal, modèle OpenPBR avec GGX compensé, diffusion EON, teinte conductrice F82, vernis, couche mince et duvet. Le test de four blanc décrit dans les notes d'origine relève une erreur de 0,015 % à 0,786 %. Pipeline raster avec ombres CSM/PCF, GTAO, ciel IBL, TAA, exposition, bloom et tone mapping AgX/ACES.
- **Jalon 3 — Structures RT, hybride et référence hors ligne** : `RtScene` exploite les descripteurs BLAS/TLAS/CLAS de Cyprisme. Éclairage hybride par requêtes de rayons et path tracing progressif hors ligne pour les images de référence.
- **Jalon 4 — Path tracing temps réel et reconstruction** : calcul wavefront trié en 32 groupes de matériaux, ReSTIR DI/GI et SVGF avec historique temporel, moments et filtrage À-Trous. Interfaces publiques `DenoiserHook` et `UpscalerHook` pour les intégrations externes.
- **Jalon 5 — Streaming, animation et grands mondes** : `StreamingManager` utilise le DAG et `PageStreamer`, avec page racine 0 épinglée et sélection GPU. `SkeletalRefitPipeline` assure le skinning et les bornes ; les BLAS dynamiques peuvent être mis à jour. Coordonnées relatives à la caméra et composition atmosphérique planétaire en kilomètres. La régression décrite dans les notes d'origine couvre un décalage de 10^8 km (1e11 m).
- **Jalon 6 — Sandbox, exemples et outils** : sandbox Win32 et hors écran ; exemples de path tracing progressif, vue intégrée et planète multi-échelle ; scripts Python de compilation et validation ; chaîne Android ARM64 et documentation de l'architecture.
