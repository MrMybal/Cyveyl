# Cyveyl in Cyngine's frame: what changed for dependent libraries

Cyveyl **2.0** (2.0.0 and later) uses the frame, unit and maths of every Cyngine library (CySkalyr 0.10, CySokl 0.2,
Cyprisme 0.5). This page is for the libraries built on Cyveyl (CyVekyr, CyNebyr): what their code must
now assume, and what changed in the API since 1.x. `find_package(Cyveyl 2.0)` finds the three
dependencies itself.

## Conventions

| Topic | Convention |
|---|---|
| World axes | **+X forward, +Y right, +Z up**, left-handed (`cyskalyr::kCyngineFrame`) |
| Unit | **1 unit = 1 cm** for every position, distance, radius, range, size, spacing and offset |
| World positions | `cyskalyr::DVec3` (f64); the GPU only sees camera-relative f32 (`cyskalyr::toCameraRelative`) |
| Matrices | `cyskalyr::Mat4`: column vectors, stored by columns, `M * v`; `m.at(row, column)` |
| View space | the camera's own frame, same axes: **linear view depth is `view.x`** |
| Projection | reversed depth in [0, 1] (1 = near), infinite far plane, Vulkan's native clip space (`ClipSpaceY::Down`); GREATER_OR_EQUAL depth test, depth cleared to 0 |
| Front faces | `cross(b - a, c - a)` points out of the surface: vertices clockwise seen from the front. `rhi::GraphicsPipelineDesc::frontFace` defaults to `FrontFace::Clockwise` |
| Angles | radians; a positive rotation about +Z turns +X toward +Y (a positive yaw turns right) |

Assets of Cyprisme format 2.0 are already in this frame. glTF files are converted by Cyprisme's
importer; nothing else in Cyveyl converts frames. Assets of format 1.x (metres, +Y up) are refused by
Cyprisme's reader and by `GpuScene::uploadAsset`: re-cook them. Pipeline-cache files written by
Cyveyl 1.x are ignored (cache format 2) and rebuilt.

## Photometry (unchanged units)

| Light | `LightDesc::intensity` |
|---|---|
| Point, Spot, AreaSphere | candela (luminous intensity) |
| Directional (sun) | lux (illuminance at normal incidence); `GpuSkyParams::sunDirAndIntensity.w` too |
| AreaRect | nits (cd/m^2, emitted luminance) |
| Material emission (`MaterialBuilder::emission`) | nits |
| IBL `intensity` | unitless scale of the map's luminance |

These are the units of the host. The renderer itself is made for a sun around 3: the images are half
floats (65 000 at most), the ray-traced modes bound their noise at 64, the auto-exposure goes from
0.1 to 16. With real values, give the scene its unit once, `GpuScene::setLuminanceUnit(32768.0f)` for
a sun of 100 000 lux: every value above is divided by it on its way to the GPU, and the images are
those of a sun of 3. `RenderSettings::autoExposureMin` and `autoExposureMax` widen the exposure for a
scene that goes from full sun to a dark room.

The shaders' inverse-square law of point, spot and sphere lights uses the distance in **square
metres**: the factor lives in one place, `shaders/cyveyl/common/Units.slang`
(`kSquareMetresPerSquareUnit`). No C++ code computes a falloff.

## API changes

- Every public type is a CySkalyr type written out (`cyskalyr::Vec3`, `cyskalyr::DVec3`,
  `cyskalyr::Mat4`, `cyskalyr::Frustum`...); `cyprisme/math` and `cyveyl/neural/Half.h` no longer
  exist (half floats: `cyskalyr/extra/Half.h`).
- `Camera::setSectorPosition(cyskalyr::SectorCoord, cyskalyr::Vec3 local, f64 sectorSize)`.
  `Camera::lookAt` / `setOrientation` use +Z as the default up; default near plane 5 cm.
- `LightDesc::angularRadius` (new): tangent of the sun's angular radius, unitless. `radius` is a
  length in cm for point, spot and sphere lights.
- `PlanetaryBodyDesc::radius` and `atmosphereHeight` (formerly `radiusMeters`,
  `atmosphereHeightMeters`), all fields in cm; a ground planet lies at (0, 0, -radius).
- `RenderSettings`: fog density and height falloff per cm; `fogBaseHeight` along Z in cm; DoF focus
  distance, SSR distance and thickness in cm; DDGI origin is the lower corner of an
  8 (X) x 8 (Y) x 4 (Z) grid in cm.
- `MaterialBuilder::subsurface` radius and `transmission` absorption distance in cm.
- `MassiveInstanceBatchDesc` distances in cm; `CompactInstanceData::yawRad` follows Cyngine's sense.
- Decals project along their local +Z.
- `DecalDesc` members are ordered from the most aligned to the least (designated or default
  initialisation is unaffected).

## Shader-side notes for render extensions

- Import `cyveyl.common.Units` for `kUnitsPerMetre`, `kWorldUp` and the photometric factor.
- Anything that goes through `viewProj` / `invViewProj` is frame-agnostic; code that reads view-space
  components must use `view.x` as depth, `view.y` right, `view.z` up.

## Values that stay in metres (or another frame) inside the renderer, and why

| Where | What | Why |
|---|---|---|
| `lighting/Ddgi.slang`, `DdgiCommon.slang` | Probe distance moments (mean, mean^2) in the visibility atlas | The atlas is RG16F: a squared distance in cm overflows half floats (65504) beyond 2.56 m |
| `atmosphere/VolumetricFog.slang` | Froxel extinction and in-scattering stored per metre; ray-march step in metres | The froxel grid is RGBA16F: per-cm coefficients of a light fog fall into half-float subnormals |
| `atmosphere/SkyAndMultiScale.slang` | Atmosphere geometry in km, scattering coefficients per metre | Planet-scale ray-sphere tests in f32 need km; the physical coefficients are published per metre |
| `common/Lights.slang` | 1/d^2 of point, spot and sphere lights in m^2 | Photometric units (cd, lux) are defined per square metre |
| `material/OpenPbrBsdf.slang`, `raster/ScreenSpaceRefraction.slang` | Subsurface radius / Beer-Lambert reference distance converted to metres where metre-calibrated constants apply | Keeps the calibrated looks; the results are per cm |
| `raster/Wboit.slang` | Depth in the McGuire-Bavoil weight | Its constants are defined for metres |
| `scene/MipFeedback.slang`, `geometry/VisibilityBuffer.slang` (depth debug view), `geometry/MassiveInstancing.slang` (wind phase) | Distances converted to metres before calibrated formulas | Same results as before |
| `atmosphere/IblPrefilter.slang`, `SkyAndMultiScale.slang` | Latitude-longitude images addressed in the +Y-up convention | The image format itself is +Y up; directions are converted at that boundary only |
| `SkyAndMultiScale.slang`, `VolumetricFog.slang` | Procedural noise (clouds, planet continents, fog) evaluated in the former axes | Same patterns as before |
| `common/Lights.slang` | Rect-light tangent basis built in the former axes, then converted | Same physical orientation for the same (normal, roll) |
| `geometry/MassiveInstancing.slang` | Instance rotation built in the former axes, then converted, with the yaw negated | Pitch and sway keep their meaning; the yaw follows Cyngine's sense (positive turns right) |
