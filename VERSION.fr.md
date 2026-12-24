# Historique des versions de Cyveyl

[English](VERSION.md)

## Distribution actuelle

La version **2.7.0** est distribuée sous forme de sources avec export CMake complet (`find_package(Cyveyl CONFIG REQUIRED)`), sandbox interactif/hors écran, exemples d'intégration (incluant le projet consommateur externe indépendant `examples/ExternalExtensionPlugin`) et **61 suites de tests CTest automatisées** (63 avec la bibliothèque neuronale gelée). Le manuel local anglais/français est fourni dans `Documentation/Documentation.html` (généré avec CyDoc **0.2.0**).

### Périmètre & notes

- Le sandbox interactif utilise Win32 sous Windows x64 ; les compilations portables hors écran et Android ARM64 (bibliothèques) sont fournies via presets/toolchains. Aucun backend Metal ou DirectX n'est inclus (l'isolation RHI maintient `include/cyveyl/` sans Vulkan, hormis l'en-tête d'interopération facultatif `cyveyl/interop/VulkanInterop.h`).
- Les modes ray-tracés requièrent `VK_KHR_ray_query` et `VK_KHR_acceleration_structure` (repli automatique propre vers `RasterPure`) ; Mesh Shaders, RT Pipeline, CLAS, OMM, SER, VRS, `VK_EXT_descriptor_buffer` (capacité sondée, non activée) et `VK_NV_device_diagnostic_checkpoints` sont sondés dynamiquement.
- Les toolchains externes `Cyprisme` et `Slang` doivent être installées avant une compilation hors ligne (zéro téléchargement pendant le configure CMake).

Utilisez le [suivi des problèmes](https://github.com/MrMybal/Cyveyl/issues) pour les signalements.

## Pas encore publiée — Niveaux de détail par cluster, 8 os, texture de reflet, emplacements de matériau

- **Demande le Cyprisme qui a `MeshletPageData::skinWeightsMore`** (sources 0.9.0 du 24/12/2026 ou
  après). **Recompilez tous les programmes qui utilisent Cyveyl et tous les fichiers SPIR-V** :
  `GpuMeshHeader`, `GpuSceneBuffers`, `InstanceDesc` et la liste des clusters changent.
  `ClusterLod.cs.spv` est nouveau et **obligatoire** pour le `Renderer`.
- **Niveaux de détail choisis par cluster pendant l'exécution** (`GpuScene::setMeshDetailPixels`,
  nouveau) : les maillages étaient toujours dessinés à leur niveau le plus fin. Une passe GPU fait
  maintenant la coupe de `cyprisme::selectDagCut` pour chaque instance, à chaque image ; la vue, les
  cartes d'ombres et la stéréo lisent la même liste. Les modes à lancer de rayons gardent le niveau le
  plus fin, celui que les rayons touchent. 0, par défaut : comme avant.
- **Place des clusters visibles** : au-delà de 262 144, le reste disparaissait de l'image. La place
  grandit jusqu'à 4 194 304 ; `Renderer::readClusterCullStats` (nouveau) donne les clusters dessinés et
  perdus.
- **Jusqu'à 8 os par sommet** (`SkeletalRefitPipeline`) : les os après le quatrième, pour les maillages
  qui en ont.
- **Poids du reflet dans une texture** (`MaterialBuilder::specularInOrmAlpha`, nouveau) : l'alpha de la
  texture ORM multiplie le poids du reflet. Sans lui, l'alpha n'est pas lu, comme avant.
- **Emplacements de matériau d'un maillage** (`InstanceDesc::materialSlot` et `alsoSlotsFrom`,
  nouveaux) : une instance peut dessiner les meshlets d'un seul emplacement, ou de celui-ci et de tous
  ceux à partir d'un autre. Une instance par emplacement donne à chacun son matériau. Par défaut, une
  instance dessine tous les emplacements, comme avant.
- Nouvelle suite `cyveyl_cluster_lod_regression` ; sommets de 8 os dans `cyveyl_skinning_regression`.
- **L’objet des messages de validation est toujours libéré** : il restait vivant quand une autre
  bibliothèque du processus avait chargé, après l’appareil, une instance sans `VK_EXT_debug_utils`.
  Nouveau cas dans `cyveyl_sync_validation_regression`.

## 2.7.0 — Audit des librairies du 22/12/2026

- **Recompilez tous les programmes qui utilisent Cyveyl** : `RenderSettings`, `Renderer`, `GpuScene`,
  `Camera`, `DeviceDesc`, `DeviceCapabilities` et `rhi::Device` changent. Une classe qui réalise
  elle-même `rhi::Device` ajoute `retirePipeline()` et `retireQueryPool()`.
- **Les shaders vont avec la bibliothèque** : refaites tous les fichiers SPIR-V depuis les sources de
  cette version. Dix sont nouveaux, tous facultatifs : `VisibilityBufferPlain.{vs,fs,ms}.spv`,
  `VisibilityBufferPlainMesh.fs.spv`, `VisibilityClassDraws.cs.spv`, `ShadowsTested.{vs,fs}.spv`,
  `ShadowCull.cs.spv`, `MassiveShadowCull.cs.spv` et `MassiveInstanceRetest.cs.spv`. Aucun asset n'est à recuire.
- **Toutes les images avec des textures ordinaires changent** en raster, en Hybrid, en stéréo et pour
  l'impact primaire de `PathTraceRealtime` (`RestirDiGi`) : les textures sont lues au mip donné par
  les dérivées d'UV du pixel, avec l'anisotropie du sampler, et non plus toujours au mip 0. Le test
  alpha, les traceurs de chemins, les rebonds, DDGI et ReSTIR restent au mip 0. Avec un upscaler
  (`renderScale` sous 1), le mip est celui de la résolution d'affichage
  (`Camera::setTextureGradientScale`, posé par le renderer ; `GpuCameraData::pad0` devient
  `textureGradScale`, même disposition). *(Rendu B4)*
- **Les chemins donnés en texte sont en UTF-8** : `cyveyl/core/Path.h` (nouveau) fournit `pathToUtf8`
  et `pathFromUtf8`. Les maillages se diffusent depuis un dossier au nom quelconque
  (`registerStreamedMeshFromFile`) : une lettre hors de la page de code de Windows levait une
  exception. Ces lettres-là demandent Cyprisme 0.8.1 ou plus récent. *(RHI B1)*
- **`DeviceDesc::pipelineCachePath` et `Device::savePipelineCache` attendent de l'UTF-8** : avec un
  accent dans le chemin, le cache n'était jamais relu. Un hôte qui donne `path.string()` garde son
  cache ; préférer `pathToUtf8(path)`. *(RHI B2)*
- **Les mips fabriqués par `createTextureRgba8` pour les images sRGB sont plus clairs**, à la bonne
  lumière : les octets sRGB étaient moyennés sans être décodés (un damier gardait 43 % de sa
  lumière). L'alpha, les images UNORM et les textures fournies avec leurs mips ne changent pas.
  *(RHI B4)*
- **`Swapchain::surfaceLost()` est aussi posé par `resize()`** (pause puis reprise sur Android) :
  `resize()` rendait `DeviceCreationFailed`, il rend maintenant `SwapchainOutOfDate`, comme
  l'acquisition et la présentation. Après un autre échec de création, `needsResize()` est vrai et le
  `resize()` suivant repart de zéro. *(RHI B15)*
- **Une seule nouvelle swapchain, et non une par image**, pour un pilote qui répond toujours
  `VK_SUBOPTIMAL_KHR`. *(RHI B16)*
- **Les sommets et meshlets animés sont rendus visibles à l'image suivante** par une barrière ;
  aucune n'était posée. *(RHI B17)*
- **Une texture changée derrière un emplacement stable ne touche plus les images en vol**
  (`Device::writeSampledTextureSlot`, mips chargés par l'hôte, streaming de textures) : elles gardent
  l'ancienne texture, les suivantes lisent la nouvelle. L'index ne change pas et rien n'attend ;
  jusqu'à trois copies de plus du jeu de descripteurs bindless sont créées, seulement quand un tel
  changement a lieu. *(RHI B18)*
- **`shutdown()` de `SkeletalRefitPipeline` et de `StreamingManager` attend leur dernier travail GPU**
  avant de détruire leurs pipelines.
- **Nouveau : `SkeletalRefitPipeline::unregisterSkinnedMesh(scene, mesh)`** (et `(mesh)` pour un
  maillage déjà retiré de sa scène), `isRegistered(mesh)`, `GpuScene::unbindDeformedPositions(mesh)` :
  la mémoire d'un personnage animé est rendue quand il part. *(RHI B19)*
- **Le soleil garde son ombre en raster quelle que soit sa place dans la liste des lumières.** Les
  cascades et la VSM n'étaient lues que pour `lights[0]`. `GpuLight::shadowSlot` vaut maintenant 0
  pour la lumière directionnelle des cascades. *(Rendu B1)*
- **Une lumière rectangulaire avec `castShadows` ne décale plus les ombres des spots et des points
  qui la suivent**, et ne prend plus une des quatre tuiles. *(Rendu B2)*
- **Un maillage animé peut être streamé ou rechargé** : `evaluateAndRefit()` voit la nouvelle
  géométrie et l'anime. Il lisait les tampons libérés de l'ancienne. Nouveau
  `RtScene::canRefitMesh(mesh, version)`. Jusqu'au `syncFromScene()` puis à l'évaluation suivants,
  le ray tracing voit le nouveau maillage dans sa pose de repos. *(RHI B3)*
- **Une lumière qui bouge, arrive ou s'en va ne laisse plus de traînée en `PathTraceRealtime`**
  (ReSTIR DI, GI et PT) : l'historique désignait les lumières par leur position dans la liste et
  gardait l'ancien éclairage une vingtaine d'images (69 % d'une lampe restait à l'image suivant son
  départ, et la lumière k devenait la k + 1 quand on en retirait une). L'historique suit maintenant
  chaque lumière. Nouveau dans `GpuScene` : `updateLight(id, desc)`, `removeLight(id)`,
  `isLightAlive(id)`, `lightIndex(id)`, `lightKeys()`, `lightsVersion()` ; `addLight` renvoie l'id de
  la lumière, `lights()` n'a pas de trou. Un hôte qui appelle `clearLights()` puis rajoute tout a le
  même résultat tant que chaque lumière garde son rang. Une scène dont les lumières ne changent pas
  donne la même image, au bit près. *(Rendu B3)*
- **`MaterialBuilder::opacity()` est bien une opacité en `RasterPure` et `RasterForward`** : la passe
  par défaut (réfraction en espace écran) ajoutait la surface à un fond gardé à 100 %, sans ombre ni
  lumière ambiante. Le pixel vaut maintenant `lerp(fond, surface éclairée, opacité)`, la surface ayant
  la lumière, les ombres et l'ambiant qu'elle a quand elle est opaque ; la part d'une surface qui ne
  transmet pas (`transmission` sous 1) cache le fond. WBOIT a aussi les ombres et l'ambiant des
  surfaces opaques dans ces modes (il n'avait aucune ombre, et environ trois fois leur lumière du
  ciel) ; en Hybrid il ne change pas. Les reflets du verre sont maintenant ombrés, et une lumière
  rectangulaire ne donne plus à une surface transmissive la lumière diffuse d'une opaque.
  *(Rendu B5)*
- **Les ombres raster lisent les matériaux** (cascades, virtual shadow maps, spots et points) : une
  surface découpée par sa texture (`AlphaMasked`) fait de l'ombre là où la texture est opaque, comme
  les rayons d'ombre, et non plus un rectangle plein. Une surface translucide fait de l'ombre là où
  elle cache au moins la moitié de ce qui est derrière elle (opacité fois 1 - transmission) : une
  vitre n'en fait pas, un panneau d'opacité 0,9 en fait. Dans les modes à rayons, toute surface
  translucide arrête encore les rayons d'ombre. Nouveaux shaders optionnels `ShadowsTested.vs.spv` et
  `ShadowsTested.fs.spv` ; sans eux, les découpes gardent leur ombre pleine dans les cascades et les
  spots. *(Rendu B6)*
- **Les lots d'instances massives font de l'ombre dans les modes raster** (`RasterPure`,
  `RasterForward`) : dans les cascades ou clipmaps de virtual shadow map les plus fines,
  `RenderSettings::massiveShadowCascades` (2 par défaut, 0 pour aucune comme avant), et dans les
  cartes des spots et des points. Une image avec de tels lots change, et paie le dessin de leurs
  ombres. Nouveau shader optionnel `MassiveShadowCull.cs.spv` ; sans lui, elles n'en font pas. Les
  rayons ne les voient toujours pas : c'est écrit dans `GpuScene.h`. *(Rendu B7)*
- **La limite d'instances massives visibles se règle** : `GpuScene::setMaxVisibleMassiveInstances`
  (16384 par défaut, comme avant), 240 octets par instance et par image en cours, jamais plus que
  les instances ajoutées. `MassiveInstancingStats::visibleInstances` ne compte plus celles qui sont
  perdues : elles sont dans le nouveau `droppedInstances`, avec `shadowInstances` et
  `droppedShadowInstances`, et un avertissement est écrit une fois. `VsmStats::droppedDraws`
  (nouveau) compte ce qui ne tient pas dans les virtual shadow maps, les instances massives
  d'abord. *(Rendu B7)*
- **Le ciel et l'environnement reflétés par une surface opaque suivent son poids spéculaire**
  (`specularColorWeight.w`, `MaterialBuilder::specularTint`) dans les modes raster, comme tout le
  reste : un diélectrique de poids 0 ne les reflète plus. Rien ne change au poids par défaut, 1.
- **Les cartes d'ombre des grandes scènes coûtent bien moins** : une passe de calcul
  (`ShadowCull.cs.spv`, nouveau) liste les clusters que chaque cascade et chaque lumière locale peut
  montrer, chaque carte dessine sa liste par un draw indirect. Champ de 196 608 clusters, RTX 3090 :
  cascades 12,4 → 3,3 ms, quatre spots 15,3 → 0,27 ms. Mêmes ombres. Sans ce fichier SPIR-V les
  cartes dessinent tout comme avant, et les lots massifs n'ont pas d'ombre. *(Rendu O1)*
- **Le visibility buffer dessine d'abord les surfaces opaques, sans test alpha**, puis celles que
  leur texture découpe ; les passes translucides (réfraction, WBOIT) ne dessinent que les clusters
  translucides. Mêmes images. RTX 3090, 96 murs plein écran : draws indirects 2,3-3,6 →
  1,3-2,3 ms, passe translucide 1,1-4,0 → 0,01 ms. Cinq nouveaux fichiers SPIR-V optionnels
  (`VisibilityBufferPlain.{vs,fs,ms}.spv`, `VisibilityBufferPlainMesh.fs.spv`,
  `VisibilityClassDraws.cs.spv`) : sans eux tout est dessiné comme avant. Nouveaux
  `GpuScene::hasAlphaTestedMaterials()` et `VisibilityBufferPipeline::addTranslucentDraws()`.
  *(Rendu O2)*
- **Vraies unités photométriques** : `GpuScene::setLuminanceUnit(nits)` (nouveau, 1 par défaut) divise
  les lumières, le ciel, l'environnement et l'émission à leur envoi au GPU. Avec 32 768, un soleil de
  98 304 lux donne l'image d'un soleil de 3. Les extensions qui lisent les descriptions CPU des
  lumières les divisent par `luminanceUnit()` ; les tampons GPU sont déjà convertis. Nouveaux
  `RenderSettings::autoExposureMin` et `autoExposureMax` (0,1 et 16, comme avant). *(Rendu A2)*
- **Les images changent là où une valeur dépassait 64** : Hybrid, réfraction, WBOIT, stéréo, SSR,
  brouillard et rayons de lumière la coupaient ; un émetteur de 1 000 nits donne maintenant 1 000 dans
  tous les modes, son bloom est donc plus fort. La limite est celle des demi-flottants, 65 000.
  *(Rendu A2)*
- **`PathTraceOffline` ne perd plus de lumière directe à son dernier rebond** (lumières étendues) :
  avec `maxBounces = 1` un sol gardait 38 % de la lumière d'un rectangle à 50 cm. Avec 4, la valeur
  par défaut, seul le quatrième rebond est plus clair. *(Rendu B8)*
- **Les envois et les constructions de structures d'accélération n'attendent plus le GPU**
  (`uploadBuffer` vers la mémoire GPU, `uploadTextureMips`, `createBlas`, `createClasBlas`,
  `refitBlas`, `createTlas`). Rien ne change pour qui soumet par `rhi::Device`. **Un hôte qui soumet
  lui-même sur une autre `VkQueue`** attend `queueTimelineValue(QueueType::Graphics)` avant de lire
  ce qu'il vient d'envoyer. *(RHI O1)*
- **Nouveau `rhi::UploadBatch`** (`Device::beginUploadBatch` / `endUploadBatch`) : les envois et
  constructions d'un fil d'exécution en une seule soumission. 200 envois de 64 Kio : 19,7 → 1,1 ms.
  *(RHI O1)*
- **Nouveau `SkeletalRefitPipeline::evaluateAndRefit(scene, rtScene, std::span<const SkinnedPose>)`** :
  tous les personnages d'une image en deux soumissions, sans attente. 24 personnages avec ray
  tracing : environ 25 → 0,6 ms de processeur. La version pour un maillage reste, et n'attend plus
  non plus ; préférer la nouvelle dès deux personnages. *(RHI O2)*
- **Un maillage en streaming n'a qu'un envoi en vol à la fois** : les pages reçues entre-temps partent
  ensemble dans le suivant (15 pages une par une : 1,1 → 0,4 Mio envoyés). Nouveau
  `GpuScene::hasPendingUpload(mesh)`. *(RHI O3)*
- **Tout chemin donné ou rendu en texte est en UTF-8**, messages compris, et toute lettre est admise
  dans le nom d'une texture, d'un ciel, d'un fichier glTF, d'une capture ou d'un shader : un nom
  japonais sur un Windows français finissait en exception. Un `.gltf` à tampons séparés dans un tel
  dossier demande Cyprisme 0.8.1. Un hôte qui lit les messages d'un `Status` dans la page de code de
  Windows reçoit maintenant de l'UTF-8. *(RHI A1, RHI B5)*
- **Nouveau `DeviceDesc::enableSynchronizationValidation`** (désactivé par défaut) : la couche de
  validation signale une barrière manquante. Tous les tests GPU de Cyveyl s'en servent.
  **`enableGpuAssistedValidation` a maintenant un effet** : elle était ignorée sans rien dire ; un hôte
  qui la demande verra la couche démarrer plus lentement et peut-être signaler davantage. *(RHI A2)*
- Le graphe de rendu ordonne un changement de layout après le sémaphore de l'autre file. *(RHI B6)*
- **Les mips faits par `createTextureRgba8()` changent pour les tailles impaires** : chaque texel compte
  autant. *(RHI B7)*
- Un `InstanceHandle` gardé après `GpuScene::clear()` ou `rollbackTo()` est refusé ; il pouvait
  désigner une instance créée ensuite. *(RHI B8)*
- La fermeture du device ne détruit plus la vue d'une texture importée par `importHostTexture()`.
  *(RHI B9)*
- `Swapchain::waitForPresent()` d'un identifiant présenté avant un redimensionnement répond tout de
  suite. *(RHI B10)*
- **`StreamingManager::waitForAsyncStreamingIdle()` rend `StatusCode::Timeout`** quand des pages ou des
  envois sont encore en route après `maxWaitMs` ; il rendait Ok. *(RHI B14)*
- **`TextureManager::writeKtx2ToMemory()` écrit des fichiers KTX2 conformes** (descripteur de format,
  plus petit mip d'abord). Les anciens fichiers sont toujours lus. *(RHI B12)*
- **Les textures au-delà des limites du GPU, ou contraires aux règles de Vulkan, sont refusées** par
  `UnsupportedFeature` ou `InvalidArgument` (taille, couches, échantillons, mips), au lieu d'un
  comportement indéfini. *(RHI B13)*
- **Nouveau : `rhi::Device::retirePipeline()` et `retireQueryPool()`.** Le `shutdown()` de `GpuProfiler`,
  `FlatBufferPasses`, `VisibilityBufferPipeline`, `StreamingManager`, `SkeletalRefitPipeline`, et ceux
  de l'upscaler et du débruiteur intégrés peuvent être appelés pendant que le GPU travaille, et aucun
  n'attend. *(RHI B11)*
- L'atmosphère planétaire (`enableMultiScaleAtmosphere`) montre aussi le sol à moins de 0,8 m
  d'altitude, et sous la surface ; il était noir. `GpuSkyParams::iblParams.w` est maintenant l'altitude
  de la caméra, écrite par `GpuScene`. *(Rendu B9)*
- La barrière avant une écriture par un shader, dans le graphe de rendu, couvre aussi les lectures de ce
  shader : images mélangées à leur historique (DDGI), compteurs. *(Rendu B10)*
- La carte d'ombre virtuelle grandit avec la scène, de 65 536 à 1 048 576 dessins : l'image qui suit un
  dépassement a ses ombres. Nouveau : `DeviceCapabilities::maxDrawIndirectCount`. *(Rendu B11)*
- Les vecteurs de mouvement du vent des instances massives viennent du temps donné à
  `GpuScene::setAnimationTime()`, image après image, au lieu d'un 1/60 s fixe. *(Rendu B12)*
- Un pixel vu exactement selon la normale garde la lumière des lumières rectangulaires. *(Rendu B13)*
- Les vues de debug (`MeshletId`, `DagLodLevel`, `NormalCone`, `DepthLinear`) remplissent la cible avec
  `renderScale` < 1. *(Rendu B14)*
- Une texture qui ne sert qu'aux copies (`TransferSrc`, `TransferDst`) n'enfreint plus une règle de
  Vulkan à sa création.
- `Renderer::captureLdrTexture()` et `captureLdrTextureToFile()` rendent `InvalidArgument` pour un autre
  format que RGBA8 ou BGRA8, ou une taille plus grande que la texture ; le GPU pouvait être perdu.
  *(Rendu B16)*
- **`IRenderExtension::onUnregister()` est aussi appelé après un `onRegister()` qui a échoué**, pour que
  l'extension libère ce qu'elle avait déjà créé. Elle peut n'en avoir créé qu'une partie.
- **`PathTraceRealtime` avec `RestirDiGi` montre les lumières sphériques et rectangulaires** vues
  directement par la caméra, comme `PathTraceOffline` et `RestirPt`. Elles sont dans l'émission donnée
  aux débruiteurs et à un `ReconstructionHook` : leur contour reste net, avec `RestirPt` aussi. Une
  image où une telle lumière est visible change. *(limite connue)*
- **Les niveaux de détail gardent toutes les parties du maillage** : une petite partie séparée, sans
  version plus grossière, disparaissait des lots massifs au-delà de `lod1Distance` et d'une instance
  avec `forcedLodLevel` ; un maillage en flux sans découpe pouvait se réduire à cette seule partie.
  `forcedLodLevel` au-delà du dernier niveau dessine maintenant la surface la plus grossière au lieu de
  rien. Les champs de `GpuMassiveBatchHeader` changent (même taille). *(limite connue)*
- **L'occlusion Hi-Z en deux passes couvre les instances massives** (`enableTwoPassHizCulling`) : un lot
  qui sort de derrière un objet est dessiné dans cette image même, et non dans la suivante, et une
  scène faite de lots seuls a aussi les deux passes. `TwoPassCullStats::pass2Rescued` compte aussi
  leurs clusters. Il faut `MassiveInstanceRetest.cs.spv` ; sans lui, comme avant. *(limite connue)*

## 2.6.0 — Éclairage opaque par une extension, ReSTIR GI sur les surfaces lisses

- **Recompiler tous les consommateurs** : `RenderSettings`, `Renderer` et `RenderStage::Count`
  changent.
- **Une extension peut éclairer les surfaces opaques** (demande de CyNDL) : avec
  `RenderSettings::enableOpaqueLighting = false`, les modes raster et Hybrid écrivent le ciel, les
  vecteurs de mouvement et des surfaces noires, et n'enregistrent plus leur éclairage opaque ni les
  passes qui ne servent qu'à lui (GTAO, listes de lumières, ombres locales, et cartes d'ombres du
  soleil sauf si le brouillard volumétrique les lit). La nouvelle étape
  `RenderStage::OpaqueLighting` donne l'image opaque à l'extension, avant la transparence, les SSR
  et le brouillard ; elle est appelée quelle que soit la valeur du réglage.
  `RenderSettings::enableRayScene` prépare le TLAS pour les extensions dans les modes raster, sans
  DDGI. Les valeurs par défaut ne changent rien : les images raster, Hybrid, hors ligne et stéréo
  sont celles de 2.5.0, au bit près.
  Image GPU en 1920x1080 sur une RTX 3090 (pièce fermée, 6 parois et 4 sphères, une lumière,
  réglages par défaut), sans le coût propre de l'extension : `RasterPure` 1,94 ms à 0,44 ms,
  `RasterForward` 1,46 ms à 0,44 ms, Hybrid 7,92 ms à 0,44 ms. Avec CyNDL comme éclairage, dans la
  pièce de sa démo : 16,5 ms à 11,3 ms, à qualité égale.
- **ReSTIR GI n'assombrit plus les surfaces lisses** (`RealtimePathTracer::RestirDiGi`) : sur les
  métaux lisses, les vernis et le brillant, la réutilisation des voisins et de l'historique prend
  des poids MIS par paires, et l'historique suit le retard du reflet quand la caméra bouge. Une
  sphère d'acier de rugosité 0,08 dans une pièce fermée avait 21 % de la lumière du traceur de
  chemins hors ligne, elle en a 102 % ; le noir brillant passe de 48 % à 99 %. Les surfaces
  rugueuses gardent les anciens poids. La passe `RestirGi_SpatioTemporal` passe de 4,3 ms à 5,2 ms
  en 1920x1080 dans cette pièce avec quatre sphères lisses, de 4,0 ms à 11,4 ms quand une sphère
  lisse remplit l'écran, et de 4,65 ms à 4,85 ms avec des surfaces rugueuses seulement.
- **Hôtes avec leur propre liste de shaders** : ajouter `VisibilitySkyMotion.cs.spv`
  (`csVisibilitySkyMotion` dans `raster/VisibilityResolve.slang`) ; sans lui,
  `enableOpaqueLighting = false` est ignoré.
- **Tests** : `cyveyl_opaque_lighting_regression` ; vue C (sphères lisses, caméra fixe et mobile)
  dans `cyveyl_restir_di_gi_regression`.

## 2.5.0 — Envoi Cyngine du 13/12/2026 : durée de vie des textures et des maillages, mips à la demande, textures virtuelles

- **Recompiler tous les consommateurs** : `RenderSettings` (`enableVirtualTextureFeedback`),
  `GpuScene`, `TextureManager` et `Renderer` changent de disposition ; un indice de texture de
  `GpuMaterial` peut désormais désigner une texture virtuelle (bit de poids fort). Requiert
  CySokl 0.4.0 et CySkalyr 0.12.1.
- **Textures** : `TextureManager::createTextureFromMips`, `replaceTextureMips`, `destroyTexture`,
  `isTextureAlive` ; les emplacements portent une génération et sont réutilisés, un emplacement
  détruit échantillonne la texture de repli. Les textures non diffusées ne gardent aucun pixel
  côté CPU.
- **Mips chargés par l'hôte** (coupé tant qu'inutilisé) : `createTextureTail` crée une texture à
  partir de ses mips grossiers, `addFinerMips` et `dropFinerMips` changent son mip le plus fin,
  `isTextureReady`, `targetTopMip`, `pollTextureUploads`. Les envois sont enregistrés dans l'ordre
  sur la file graphique, jamais attendus dans une image ; les nouveaux mips sont échantillonnés
  une fois leur envoi terminé. La passe de retour des mips (`enableTextureMipFeedback`) dit à
  l'hôte quel mip chaque texture demande.
- **Textures virtuelles éparses** (nouveau `scene/VirtualTextures.h`, coupé tant qu'aucune n'est
  créée) : l'hôte tient la table des pages et le plan du cache de tuiles (disposition de CyTexyr,
  sans dépendance) ; Cyveyl tient le cache physique, la queue de mips et les entrées de pages,
  prend les tuiles (`uploadTiles`) et les entrées (`updatePageEntries`), et donne l'indice de
  matériau (`materialTextureIndex`). Tous les chemins qui lisent une texture de matériau les
  échantillonnent : résolution du tampon de visibilité, éclairage hybride, Forward+, stéréo,
  WBOIT, SSR et réfraction, guides d'image, primaire du wavefront (trilinéaire, avec les dérivées
  écran), et traceurs, rebonds, DDGI et ReSTIR (tuile résidente la plus fine).
  `RenderSettings::enableVirtualTextureFeedback` écrit les tuiles que chaque vue demande
  (`Renderer::readVirtualTextureFeedback`, triées, une image de latence).
- **Maillages et matériaux** : `GpuScene::removeMesh` et `removeMaterial` à n'importe quelle
  position, `liveMeshCount`, `liveMaterialCount`, `isMaterialAlive` ; `MeshCpuData` (`Copy`,
  `HostKeeps`, `None`) : aucune copie CPU quand l'hôte n'en veut pas. `rollbackTo` libère les
  emplacements abandonnés du plus récent au plus ancien. `Device::memoryStats()` donne les
  allocations VMA.
- **Pipelines** : les pipelines d'une technique sont créés à la première image qui en a besoin ;
  `Renderer::prepareTechniques` les crée à l'avance.
- **Corrections du moteur** : écriture atomique du cache de pipelines, table d'instances
  construite sur l'exécuteur de l'hôte, test du four blanc en 16 passes, `PathVertex::radiance`
  pour les crochets, crochets des traceurs choisis par l'hôte (`CYVEYL_HOST_SHADER_HOOKS_MODULE`,
  `Renderer::setPathTracerSpvDir`), deux réécritures SPIR-V pour les pilotes Adreno,
  `CYVEYL_LIBRARY_THREADS` (ON par défaut ; OFF enregistre et décode sur le fil appelant quand
  l'hôte ne donne pas d'exécuteur), `CYVEYL_CYNGINE_STRICT`.
- **Shaders** : nouveaux modules `material/VirtualTexture.slang` et
  `raster/VirtualTextureFeedback.slang`, nouveau SPIR-V `VirtualTextureFeedback.cs.spv`.
- **Tests** : 4 nouvelles suites (`cyveyl_scene_lifecycle_regression`,
  `cyveyl_renderer_techniques_regression`, `cyveyl_texture_on_demand_regression`,
  `cyveyl_virtual_texture_regression`), 44 au total, 46 avec la bibliothèque neuronale, toutes
  réussies sous Windows avec la validation Vulkan propre. Non passés pour cette version : Linux et
  lavapipe, Android, Quest 3. Le manuel HTML de `Documentation/` n'a pas été régénéré.

## 2.4.0 — Corrections de l'audit du 05/12/2026

- **Recompiler tous les consommateurs** : `GpuMeshHeader` passe de 96 à 128 octets,
  `DeviceCapabilities`, `RendererDesc`, `RenderSettings`, `rhi::Swapchain` (nouvelle méthode
  virtuelle `surfaceLost()`) et les statistiques de streaming et de culling gagnent des membres,
  et plusieurs blocs de paramètres GPU changent de taille.
- **Path tracing et ReSTIR** : les réservoirs de poids nul gardent leur nombre d'échantillons
  (l'éclairage direct était trop clair avec beaucoup de lumières), le rayon de visibilité du
  ReSTIR GI ne touche plus la surface de son propre échantillon, le dispatch wavefront respecte la
  limite de groupes de l'appareil, le soleil est trouvé à n'importe quel indice de la liste de
  lumières, les lobes fuzz et subsurface conservent l'énergie.
- **Éclairage raster** : le lobe spéculaire LTC des lumières de surface pointe du bon côté, les
  cascades d'ombre sont choisies par contenance (plus de trous entre cascades), les occulteurs
  lointains vers le soleil projettent leur ombre, les biais de profondeur suivent la taille du
  texel, les cartes d'environnement sont préfiltrées depuis une chaîne de mips complète, le bruit
  du brouillard volumétrique est ancré au monde et le brouillard continue au-delà des froxels.
- **Maillages skinnés en raster** : normales, tangentes et positions précédentes déformées
  (l'éclairage et les vecteurs de mouvement suivent l'animation).
- **Visibilité** : toutes les tâches de clusters sont testées (seule la sortie est plafonnée, les
  pertes sont comptées), le test Hi-Z utilise les matrices de la frame précédente, les grilles de
  mesh tasks respectent les limites de l'appareil, `DagCutGpu` choisit la même coupe que le CPU.
  `enableNormalConeCull` vaut désormais `false` par défaut (faux sur des maillages ouverts
  dessinés sans culling de faces).
- **Scène et streaming** : le BLAS d'un maillage streamé est construit depuis sa coupe résidente,
  l'éviction des textures a une hystérésis, le feedback de mips couvre tout le tas bindless, les
  chargements de pages en échec sont comptés et retentés, `MeshHandle` porte une vraie génération.
- **RHI** : écriture hors limites dans la fusion de la chaîne de features de l'hôte, un handle
  invalide dans une liste de commandes fait échouer `submit`, un tas bindless plein fait échouer
  la création, les requêtes de timestamps n'attendent plus sans fin, `waitTimeline` renvoie
  `Timeout`.
- **Renderer, graphe de rendu, système de shaders, post-traitement** : durée de vie des
  extensions et des hooks, extent nul, vivacité du culling, exceptions dans les callbacks de
  passes, lancement de slangc et fichiers temporaires, auto-exposition indépendante du framerate,
  rayon de la profondeur de champ, FXAA avec aberration chromatique, SSR, rayon du GTAO, vecteurs
  de mouvement du ciel.
- **Tests** : 12 nouvelles suites de régression (40 au total, 42 avec la bibliothèque neuronale),
  toutes vertes sous Windows avec la validation Vulkan propre. Non refaits pour cette version :
  Linux (llvmpipe), Android, Quest 3 et la comparaison des empreintes. Le manuel HTML de
  `Documentation/` n'a pas été régénéré.
- Le détail de chaque constat, y compris ceux laissés ouverts, est dans
  [`AUDIT-2026-12-05.md`](AUDIT-2026-12-05.md).

## 2.3.0 — Forward+, ReSTIR PT et rendu neuronal par l'hôte

- **Recompiler tous les consommateurs** : des structures publiques gagnent des membres
  (`RenderSettings`, `DeviceDesc`, `DeviceCapabilities`, `FrameBlackboard`, `rhi::Swapchain`,
  `rhi::Format`…) et la disposition de `renderer::Renderer`, `scene::GpuScene` et
  `scene::TextureManager` change.
- **Dépendances** : Cyprisme **0.8** et CySkalyr **0.12.0** (la 2.2.0 exigeait 0.7 et 0.11.1) ;
  CySokl 0.3.1 et CyInsightLib 0.1.1 inchangés.
- **Forward+** (`RenderMode::RasterForward`) : la passe de visibilité sert de prépasse de
  profondeur et de tri, les lumières sont rangées par tranche de profondeur et par tuile d'écran,
  et la géométrie opaque est éclairée pendant sa rastérisation, avec MSAA au choix
  (`RenderSettings::forwardMsaaSamples`, de 1 à 8). Même modèle d'éclairage, ombres, GTAO, ciel,
  matériaux et passes translucides que `RasterPure`. `renderStereoFrame` le prend en charge en une
  passe multivue, avec des masques de tuiles par œil. Test : `cyveyl_forward_plus_regression`.
  Un nombre d'échantillons que l'appareil n'a pas est abaissé au suivant qu'il a : le nouveau
  `DeviceCapabilities::msaaSampleCounts` liste tous les nombres utilisables en couleur et en
  profondeur (un appareil peut en manquer un sous `maxMsaaSamples` ; llvmpipe a 1 et 4).
- **ReSTIR PT Enhanced** (`RenderSettings::realtimePathTracer = RealtimePathTracer::RestirPt`, en
  `PathTraceRealtime`) : réutilisation de chemins entiers avec le décalage hybride, réutilisation
  spatiale appariée, reconnexion selon l'empreinte, cartes de duplication, poids vectoriels et
  doubles vecteurs de mouvement. `RestirDiGi` reste le défaut. Test :
  `cyveyl_restir_pt_regression` (sans biais face au traceur hors ligne, sans réutilisation et avec
  réutilisation, plafond de duplication coupé).
- **Ajouts pour un moteur hôte** (fiche Cyngine, partie A) :
  - `GpuScene::removeInstance`, `isInstanceAlive`, `liveInstanceCount`, `instanceAt` : la place
    d'une instance retirée est redonnée avec une nouvelle génération ; les autres gardent leur
    place et leur historique.
  - `RenderGraph::setRecordingExecutor` (`IRecordingExecutor`) : l'enregistrement parallèle des
    commandes sur les fils de l'hôte ; sans exécuteur, tout est enregistré sur le fil appelant.
  - `DeviceDesc::instanceExtensions` et `SwapchainDesc::createSurface` : l'hôte possède la fenêtre.
  - `setLogSink` (`cyveyl/core/Log.h`) : tous les messages, ceux de validation compris, vont à
    l'hôte. `Renderer::captureLdrTexture` : une image relue en mémoire.
  - `DeviceDesc::hostAllocation` : les fonctions d'allocation de l'hôte, données à Vulkan
    (`VkAllocationCallbacks` de chaque objet, instance et périphérique compris) et à VMA. Sans
    elles, la comptabilité de VMA passe par `operator new`.
  - `CYVEYL_RUNTIME_SLANGC=OFF` : aucun processus `slangc` lancé à l'exécution ; SPIR-V
    précompilé seulement.
  - Les shaders de test passent de `shaders/cyveyl/tests` à `tests/shaders` et ne sont plus
    installés.
- **Rendu neuronal par l'hôte** (fiche Cyngine, partie B ; guide :
  [`docs/NeuralHostIntegration.md`](docs/NeuralHostIntegration.md)). Cyveyl n'exécute aucun
  réseau ; il donne à l'hôte :
  - B1 `DeviceDesc::hostDeviceRequest` : extensions et structures de fonctionnalités fusionnées
    dans le périphérique (`VK_NV_cooperative_vector`, `VK_KHR_present_id`, `VK_KHR_present_wait`
    parmi celles que signale `DeviceCapabilities`) ; B2 `cyveyl/interop/VulkanInterop.h` (le seul
    en-tête public avec des types Vulkan) : objets Vulkan, `runOnQueue`, `withQueueLock` ;
  - B3 `RenderGraph::addNativePass` (passes en Vulkan brut) ; B4 `FlatBufferPasses` (textures ↔
    tampons plats FP32) ;
  - B5 `RenderSettings::frameData` (`FrameDataMask` : guides, radiance diffuse / spéculaire
    démodulée, masque réactif) et `FrameParameters` ; B6 `ReconstructionHook`,
    `RenderStage::PostReconstruction`, `renderScale` dynamique ;
  - B7 `FrameDataMask::FinalWithoutUi` (l'image finale avant `UiOverlay`, celle de l'image et la
    précédente) et `Swapchain::presentWithId`, `waitForPresent`, `presentState` (plusieurs
    présentations par image rendue, au rythme de l'hôte ; `VK_EXT_present_timing` pas encore
    utilisé) ;
  - B8 crochets du traceur de chemins (`cyveyl/hooks/PathHooks.slang`,
    `CYVEYL_HOST_SHADER_HOOKS_DIR`, `CYVEYL_PATH_HOOKS`, `CYVEYL_PATH_HOOKS_COOPVEC`,
    `Renderer::setPathHookData`, `MaterialBuilder::hostMaterial`) dans `PathTraceOffline` et les
    chemins de ReSTIR DI/GI ;
  - B9 formats BC1–BC6H et ASTC 6×6 / 8×8, `interop::importHostTexture`,
    `TextureManager::createProvidedTexture` (mips écrits par un `TextureMipProvider`).
  - Sans consommateur, rien ne change : aucune ressource ni passe en plus ; les programmes avec
    crochets n'existent que dans les constructions qui les demandent (le SPIR-V par défaut est
    identique octet pour octet).
- `Cyveyl::Neural` (`CYVEYL_ENABLE_NEURAL`, coupé par défaut) est gelé : une bibliothèque à part
  qu'aucune cible de Cyveyl ne lie et qu'aucun en-tête de Cyveyl n'inclut.
  [`docs/NeuralRenderingPlan.md`](docs/NeuralRenderingPlan.md) est réécrit dans ce sens.
- Nouveaux tests : `cyveyl_forward_plus_regression`, `cyveyl_restir_pt_regression`,
  `cyveyl_host_integration_regression`, `cyveyl_host_interop_regression`,
  `cyveyl_host_allocation_regression`, `cyveyl_reconstruction_hook_regression`,
  `cyveyl_path_hooks_regression`, `cyveyl_neural_texture_regression`,
  `cyveyl_frame_interpolation_regression`, `cyveyl_fake_neural_consumer_regression`.
- Meta Quest 3 (Adreno 740) : problème connu inchangé. Tous les tests qui créent les pipelines du
  renderer plantent encore dans le compilateur de shaders Adreno (`libllvm-qgl.so`), comme en 2.0.x ;
  `contracts`, `cyskalyr_link_contracts`, `neural_contracts`, `rhi_headless`, `upload_formats`,
  `trace_disabled` et `host_interop` passent
  ([`tools/quest3-adreno/results/tests-2.3.0.txt`](tools/quest3-adreno/results/tests-2.3.0.txt)).
  `host_interop` a révélé un défaut Adreno : le dernier membre d'un tableau de push constants indexé
  dans une boucle était lu à 0. Les conversions de tampons plats l'indexent désormais par des
  constantes.

## 2.2.0 — Décodage des pages sur l'exécuteur de l'hôte (Cyprisme 0.7)

- **Recompilez tout consommateur : la disposition de `scene::StreamingManager` change** (un membre
  privé).
- `StreamingManager::setPageExecutor(cyprisme::IPageExecutor*)` : avec un exécuteur, les chargeurs de
  pages lui confient le décodage et Cyveyl ne crée aucun fil ; sans (par défaut), chaque maillage diffusé
  décode sur un fil qui lui est propre, comme avant. Les maillages déjà inscrits passent au nouveau choix
  et gardent leurs pages en attente.
- **Dépendances** : Cyprisme **0.7** (`IPageExecutor`) ; CySkalyr 0.11.1 et CySokl 0.3.1 inchangés.
- Nouvelle vérification dans `cyveyl_runtime_async_v04_regression` : diffusion sur un exécuteur de
  l'hôte, changement d'exécuteur en cours de diffusion.

## 2.1.1 — CySokl 0.3.1, CySkalyr 0.11.1, Cyprisme 0.6.1 et CyInsightLib 0.1.1

- **Dépendances** : `find_package(Cyveyl)` exige maintenant Cyprisme **0.6.1**, CySkalyr **0.11.1** et
  CySokl **0.3.1** (la 2.1.0 exigeait 0.5, 0.10 et 0.2). Le traçage facultatif (`CYVEYL_TRACE=ON`)
  utilise CyInsightLib **0.1.1**, récupéré à son commit `v0.1.1` (`bc844721`) quand aucun paquet installé
  n'est trouvé.
- Aucun changement de source ni d'API dans Cyveyl ; recompilez contre les nouveaux préfixes des
  dépendances. Les 64 images et les données CPU des scènes d'empreintes sont identiques bit à bit à
  celles de la 2.1.0 (Windows, RTX 3090, validation active).

## 2.1.0 — Sélection des voisins ReSTIR, carte de duplication et traçage facultatif

- **Recompilez tout consommateur : la disposition de `renderer::Renderer` change.** Elle gagne des
  membres privés (deux pipelines et trois tampons par pixel pour les passes ci-dessous) ; l'API
  publique ne change pas. `PathTraceRealtime` alloue 24 octets de plus par pixel (environ 50 Mo en
  1920×1080).
- `PathTraceRealtime` : la réutilisation spatiale de ReSTIR DI et GI choisit jusqu'à 4 voisins selon
  leur compatibilité dans le G-buffer (Junkins et al., HPG 2026) parmi 32 candidats dans un disque de
  8 pixels, dans une nouvelle passe, `Restir_SelectNeighbours`, partagée par les deux. Les décalages
  fixes et le test binaire profondeur/normale disparaissent.
- `PathTraceRealtime` : carte de duplication du GI (ReSTIR PT Enhanced, Lin et al. 2026) dans une
  nouvelle passe, `RestirGi_Duplication`. La réutilisation temporelle abaisse son plafond de confiance
  là où un échantillon est dupliqué autour d'un pixel : moins de corrélation, pour une petite perte
  d'énergie (environ 0,5 % de la luminance dans les scènes de test).
- Mesuré en 1920×1080 sur une RTX 3090 face à une référence hors ligne à 1024 spp, sans SVGF : MSE
  relative de la moyenne sur 48 images -7 % (pièce simple) et -17 % (pièce encombrée), corrélation
  temporelle au décalage 3 -18 % et -22 %. Les deux passes ajoutent 0,8 à 0,9 ms de temps GPU. Voir
  [`docs/PathTracingPipeline.md`](docs/PathTracingPipeline.md).
- **Traçage CyInsightLib facultatif** (`-DCYVEYL_TRACE=ON`, désactivé par défaut) : portées CPU,
  marqueurs d'image, journaux de validation et durées des passes GPU ; `--trace` et `--trace-live`
  dans le sandbox et les exemples. Voir [`docs/Tracing.md`](docs/Tracing.md). Nouveau test :
  `cyveyl_trace_disabled`.
- Meta Quest 3 : pas refait. Les deux nouveaux shaders compute (`RestirSelectNeighbours`,
  `RestirGiDuplication`) n'ont pas été essayés sur le casque.

## 2.0.1 — Tables par image, compilations propres et état du Quest 3

- **Recompilez tout consommateur : la disposition de `scene::GpuScene` et `scene::RtScene` change.**
  Elles gagnent trois membres privés (les tables d'instances par image ci-dessous) ; l'API publique ne
  change pas.
- `GpuScene::syncToGpu` et `RtScene::syncFromScene` gardent leurs tables d'instances d'une image à
  l'autre au lieu de les allouer (12 Mo pour 50 176 instances) : temps médian -35 % pour les deux ; les
  données écrites sont identiques au bit près.
- Plus aucun avertissement non plus avec GCC et le NDK Android (en-têtes tiers inclus comme en-têtes
  système ; initialisation des structures Vulkan ; sept conditions sur des drapeaux corrigées).
- Le manuel et `docs/` décrivent le repère, les unités et les dépendances de la 2.0.
- **Problème connu — Meta Quest 3 (Adreno 740)** : 13 tests sur 19 font planter le compilateur de
  shaders du pilote Adreno, comme en 1.0.0, et deux convolutions F16 du runtime neuronal dépassent leur
  tolérance. Voir [`tools/quest3-adreno/`](tools/quest3-adreno/README.md) pour les 16 shaders compute
  concernés.

## 2.0.0 — Socle Cyngine : maths CySkalyr, repère de Cyngine et centimètres

Version incompatible : Cyveyl utilise désormais les types, les maths, le repère et l'unité de toutes
les bibliothèques Cyngine. Les applications et les extensions de rendu écrites pour la 1.x doivent
être portées ; voir [`docs/CyngineFrameMigration.md`](docs/CyngineFrameMigration.md).

- **Dépendances** : CySokl **0.2**, CySkalyr **0.10** et Cyprisme **0.5** (`find_package(Cyveyl)` les
  trouve). CySkalyr et CySokl statiques ou partagés, la même variante pour les deux.
- **Types** : chaque type public est un type CySkalyr écrit en entier (`cyskalyr::Vec3`,
  `cyskalyr::DVec3`, `cyskalyr::Mat4`, `cyskalyr::Frustum`...). `cyprisme/math` et
  `cyveyl/neural/Half.h` disparaissent (demi-flottants : `cyskalyr/extra/Half.h`).
- **Repère et unités** : +X devant, +Y à droite, +Z en haut, main gauche ; 1 unité = 1 cm pour toutes
  les longueurs ; l'espace vue est le repère de la caméra (la profondeur est `view.x`) ; profondeur
  inversée infinie dans l'espace de découpe natif de Vulkan ; faces avant dans le sens horaire
  (`FrontFace::Clockwise` par défaut).
- **Photométrie** inchangée et documentée sur chaque champ d'intensité : candela (point, spot,
  sphère), lux (soleil), nits (lumières rectangulaires, émission).
- **API** : `LightDesc::angularRadius` (soleil) séparé de `radius` ; `PlanetaryBodyDesc::radius` et
  `atmosphereHeight` en cm ; `Camera::setSectorPosition(SectorCoord, Vec3, f64)` ; distances du
  brouillard, de la profondeur de champ, du SSR, du DDGI, de la diffusion sous-surfacique, de la
  transmission et de l'instancing massif en cm.
- **Formats** : les fichiers Cyprisme de format 1.x (mètres, +Y en haut) sont refusés par Cyprisme 0.5
  et par `GpuScene::uploadAsset` ; les caches de pipelines écrits par la 1.x sont ignorés (format de
  cache 2).
- **Corrections** : les niveaux de détail des meshlets viennent des nœuds du graphe de clusters (des
  meshlets plus grossiers étaient dessinés par-dessus le LOD 0) ; la passe de visibilité translucide
  garde le fragment translucide le plus proche, quel que soit l'ordre de dessin ; compilation Linux
  (GCC) et Android.
- **Expérimental** : runtime d'inférence `Cyveyl::Neural` (jalon N0).

## 1.0.0 — Cœur de Rendu Production Complet & Architecture d'Extensions Externes

- **Architecture d'extensions RenderGraph externes** : `IRenderExtension` (7 `RenderStage` ordonnés : `FrameUpload`, `PreCullCompute`, `GeometryOpaque`, `PreRayTrace`, `TransparentAndVolumetric`, `DebugOverlay`, `UiOverlay`), `FrameBlackboard` (handles RenderGraph Sync2 + caméra LWC + TLAS + accès contrôlé `Device`/`BindlessHeap`/`ShaderSystem`), export CMake `Cyveyl_SHADERS_DIR` et `Cyveyl_SLANG_INCLUDE_DIRS`, validé par `cyveyl_extension_hook_regression` et le consommateur CMake externe `examples/ExternalExtensionPlugin`.
- **VR Stéréo, Réflexions, Post-Process Cinématique & Performances Bas Niveau** :
  - Rendu Stéréo VR monopasse (`VK_KHR_multiview` + VRS dynamique `VK_KHR_fragment_shading_rate` via `Renderer::renderStereoFrame`).
  - **Hi-Z Screen-Space Reflections (SSR)** hiérarchiques et **GPU Texture Streaming Mip-Feedback** (`MipFeedback.slang` → `TextureManager::processMipFeedbackFrame`, branché via `Renderer::setTextureManager`).
  - **Auto-Exposure par histogramme 256 bins** (troncature 5 %–95 %), **Volumetric Light Shafts / God Rays**, **FXAA 3.11 + Chromatic Aberration + Vignette + Film Grain**, et **capture native LDR (`.bmp`/`.ppm`) & HDR linéaire (`.hdr`)**.
  - **Two-Pass Hi-Z Occlusion Culling exact intra-frame** (zéro popping), **enregistrement multi-thread des CommandLists par batch**, **GPU Crash Breadcrumbs / `VK_NV_device_diagnostic_checkpoints`**.
- **Order-Independent Transparency (WBOIT)** : transparence pondérée McGuire & Bavoil (2013) avec `independentBlend` par attachment (`BlendMode::WboitRevealage`) en Modes 1 & 2 (`cyveyl_wboit_regression`).
- **Next-Gen RT, Instancing & Hooks Intégrés (v0.6)** : GPU Indirect Instancing massif (100k+), Virtual Shadow Maps (VSM) paginées, Area Lights LTC analytiques, sondes DDGI ray-tracées, Hardware `VK_KHR_ray_tracing_pipeline` + Hardware SER, et hooks concrets `SpatialTemporalUpscalerHook` & `JointBilateralDenoiserHook`.
- **Pipelining, IBL, Clustered Lights & Effets Cinématiques (v0.5)** : 3 Frames-in-Flight CPU/GPU, HDRI `.hdr` + préfiltrage GPU IBL, Clustered Light Culling 3D (16×9×24) + atlas d'ombres spots 2×2, OBB Decals, DoF physique, Motion Blur et LUT 3D `.cube`.
- **Streaming Asynchrone, AsyncCompute & Robustesse (v0.4)** : streaming 100 % asynchrone sur file Transfer dédiée (zéro `waitIdle()`), chevauchement AsyncCompute via Timeline Semaphores, `VkPipelineCache` sur disque, redimensionnement swapchain & gestion `VK_ERROR_DEVICE_LOST`.
- **Matériaux Avancés, CLAS/OMM & Volumétrie (v0.3)** : Hardware CLAS & OMM, verre Beer-Lambert, SSS, Screen-Space Refraction, CSM 4 cascades, Froxel Volumetric Fog et nuages volumétriques.

## 0.1.0 — Socle Architectural & Pipeline 4 Modes Initial (Jalons 0 à 6)

- RHI Vulkan 1.3/1.4 isolée (`volk`, VMA, Vulkan-Headers vendored), RenderGraph déclaratif, Visibility Buffer `Cyprisme::Runtime`, OpenPBR + Slabs Slang (White Furnace Test `< 1 %`), modes Hybride & PT Offline, Wavefront RT-PT + ReSTIR DI/GI + SVGF, streaming DAG + skinning GPU/refit BLAS + LWC Multi-Échelle `10^8 km`, sandbox, exemples et chaîne Android ARM64.
