#include "cyveyl/scene/GltfSceneLoader.h"

#include <cyprisme/cook/Cooker.h>
#include <cyprisme/io/GltfImporter.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cyveyl::scene {

namespace {

void decomposeMat4d(const cyprisme::Mat4d& m, cyprisme::WorldPos& outPos,
                    cyprisme::Quat& outRot, cyprisme::Vec3& outScale) noexcept {
    outPos = {m.m[12], m.m[13], m.m[14]};

    cyprisme::Vec3d cx{m.m[0], m.m[1], m.m[2]};
    cyprisme::Vec3d cy{m.m[4], m.m[5], m.m[6]};
    cyprisme::Vec3d cz{m.m[8], m.m[9], m.m[10]};

    const f64 sx = cyprisme::length(cx);
    const f64 sy = cyprisme::length(cy);
    f64 sz = cyprisme::length(cz);

    const f64 det = cyprisme::dot(cyprisme::cross(cx, cy), cz);
    if (det < 0.0) {
        sz = -sz;
    }

    outScale = {
        static_cast<f32>(sx > 1e-12 ? sx : 1.0),
        static_cast<f32>(sy > 1e-12 ? sy : 1.0),
        static_cast<f32>(std::abs(sz) > 1e-12 ? sz : 1.0),
    };

    const cyprisme::Vec3d r0 = sx > 1e-12 ? cx / sx : cyprisme::Vec3d{1.0, 0.0, 0.0};
    const cyprisme::Vec3d r1 = sy > 1e-12 ? cy / sy : cyprisme::Vec3d{0.0, 1.0, 0.0};
    const cyprisme::Vec3d r2 = std::abs(sz) > 1e-12 ? cz / sz : cyprisme::Vec3d{0.0, 0.0, 1.0};

    // Convert 3x3 column-major rotation matrix [r0 r1 r2] to quaternion
    const f64 m00 = r0.x, m01 = r1.x, m02 = r2.x;
    const f64 m10 = r0.y, m11 = r1.y, m12 = r2.y;
    const f64 m20 = r0.z, m21 = r1.z, m22 = r2.z;
    const f64 trace = m00 + m11 + m22;

    f64 qw = 1.0, qx = 0.0, qy = 0.0, qz = 0.0;
    if (trace > 0.0) {
        const f64 s = 0.5 / std::sqrt(trace + 1.0);
        qw = 0.25 / s;
        qx = (m21 - m12) * s;
        qy = (m02 - m20) * s;
        qz = (m10 - m01) * s;
    } else if (m00 > m11 && m00 > m22) {
        const f64 s = 2.0 * std::sqrt(std::max(1e-12, 1.0 + m00 - m11 - m22));
        qw = (m21 - m12) / s;
        qx = 0.25 * s;
        qy = (m01 + m10) / s;
        qz = (m02 + m20) / s;
    } else if (m11 > m22) {
        const f64 s = 2.0 * std::sqrt(std::max(1e-12, 1.0 + m11 - m00 - m22));
        qw = (m02 - m20) / s;
        qx = (m01 + m10) / s;
        qy = 0.25 * s;
        qz = (m12 + m21) / s;
    } else {
        const f64 s = 2.0 * std::sqrt(std::max(1e-12, 1.0 + m22 - m00 - m11));
        qw = (m10 - m01) / s;
        qx = (m02 + m20) / s;
        qy = (m12 + m21) / s;
        qz = 0.25 * s;
    }

    outRot = cyprisme::normalizeQuat({static_cast<f32>(qx), static_cast<f32>(qy),
                                      static_cast<f32>(qz), static_cast<f32>(qw)});
}

// ---------------------------------------------------------------------------------------------
// Minimal JSON reader (glTF material factors only; Cyprisme's importer exposes no PBR data).
// ---------------------------------------------------------------------------------------------
struct JsonValue {
    enum class Type : u8 { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    f64 number = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::vector<std::pair<std::string, JsonValue>> obj;

    [[nodiscard]] const JsonValue* find(std::string_view key) const noexcept {
        if (type != Type::Object) return nullptr;
        for (const auto& [k, v] : obj) {
            if (k == key) return &v;
        }
        return nullptr;
    }
    [[nodiscard]] f32 numberOr(std::string_view key, f32 fallback) const noexcept {
        const JsonValue* v = find(key);
        return (v != nullptr && v->type == Type::Number) ? static_cast<f32>(v->number) : fallback;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view text) : text_(text) {}

    bool parse(JsonValue& out) {
        skipWs();
        if (!parseValue(out, 0u)) return false;
        skipWs();
        return pos_ == text_.size();
    }

private:
    static constexpr u32 kMaxDepth = 128u;

    void skipWs() noexcept {
        while (pos_ < text_.size() &&
               (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == '\n' ||
                text_[pos_] == '\r')) {
            ++pos_;
        }
    }
    bool literal(std::string_view lit) noexcept {
        if (text_.substr(pos_, lit.size()) == lit) {
            pos_ += lit.size();
            return true;
        }
        return false;
    }
    bool parseString(std::string& out) {
        if (pos_ >= text_.size() || text_[pos_] != '"') return false;
        ++pos_;
        while (pos_ < text_.size()) {
            const char c = text_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= text_.size()) return false;
                const char e = text_[pos_++];
                switch (e) {
                case 'n': out.push_back('\n'); break;
                case 't': out.push_back('\t'); break;
                case 'r': out.push_back('\r'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'u':
                    // Material names only: keep a placeholder for non-ASCII code points.
                    if (pos_ + 4u > text_.size()) return false;
                    pos_ += 4u;
                    out.push_back('?');
                    break;
                default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parseNumber(f64& out) {
        const usize start = pos_;
        while (pos_ < text_.size() &&
               (std::isdigit(static_cast<unsigned char>(text_[pos_])) || text_[pos_] == '-' ||
                text_[pos_] == '+' || text_[pos_] == '.' || text_[pos_] == 'e' ||
                text_[pos_] == 'E')) {
            ++pos_;
        }
        if (pos_ == start) return false;
        const std::string tmp(text_.substr(start, pos_ - start));
        char* endPtr = nullptr;
        out = std::strtod(tmp.c_str(), &endPtr);
        return endPtr != nullptr && *endPtr == '\0';
    }
    bool parseValue(JsonValue& out, u32 depth) {
        if (depth > kMaxDepth || pos_ >= text_.size()) return false;
        const char c = text_[pos_];
        if (c == '{') {
            out.type = JsonValue::Type::Object;
            ++pos_;
            skipWs();
            if (pos_ < text_.size() && text_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                skipWs();
                std::string key;
                if (!parseString(key)) return false;
                skipWs();
                if (pos_ >= text_.size() || text_[pos_] != ':') return false;
                ++pos_;
                skipWs();
                JsonValue v;
                if (!parseValue(v, depth + 1u)) return false;
                out.obj.emplace_back(std::move(key), std::move(v));
                skipWs();
                if (pos_ < text_.size() && text_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < text_.size() && text_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                return false;
            }
        }
        if (c == '[') {
            out.type = JsonValue::Type::Array;
            ++pos_;
            skipWs();
            if (pos_ < text_.size() && text_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                skipWs();
                JsonValue v;
                if (!parseValue(v, depth + 1u)) return false;
                out.arr.push_back(std::move(v));
                skipWs();
                if (pos_ < text_.size() && text_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < text_.size() && text_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                return false;
            }
        }
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parseString(out.str);
        }
        if (literal("true")) {
            out.type = JsonValue::Type::Bool;
            out.boolean = true;
            return true;
        }
        if (literal("false")) {
            out.type = JsonValue::Type::Bool;
            return true;
        }
        if (literal("null")) {
            out.type = JsonValue::Type::Null;
            return true;
        }
        out.type = JsonValue::Type::Number;
        return parseNumber(out.number);
    }

    std::string_view text_;
    usize pos_ = 0u;
};

struct GltfMaterialFactors {
    f32 baseColor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    f32 metallic = 1.0f;
    f32 roughness = 1.0f;
    f32 emissive[3] = {0.0f, 0.0f, 0.0f};
    f32 emissiveStrength = 1.0f;
    f32 ior = 1.5f;
    f32 transmission = 0.0f;
    f32 clearcoat = 0.0f;
    f32 clearcoatRoughness = 0.0f;
    f32 sheen = 0.0f;
    f32 sheenRoughness = 0.0f;
    f32 sheenColor[3] = {0.0f, 0.0f, 0.0f};
};

// Extracts the glTF JSON chunk from a .glb container, or returns the text of a .gltf file.
std::string_view gltfJsonText(std::span<const u8> bytes) {
    if (bytes.size() >= 20u && std::memcmp(bytes.data(), "glTF", 4u) == 0) {
        auto rd32 = [&](usize o) {
            return static_cast<u32>(bytes[o]) | (static_cast<u32>(bytes[o + 1u]) << 8u) |
                   (static_cast<u32>(bytes[o + 2u]) << 16u) | (static_cast<u32>(bytes[o + 3u]) << 24u);
        };
        const u32 chunkLen = rd32(12u);
        const u32 chunkType = rd32(16u);
        if (chunkType != 0x4E4F534Au /* "JSON" */ || chunkLen > bytes.size() - 20u) {
            return {};
        }
        return {reinterpret_cast<const char*>(bytes.data() + 20u), chunkLen};
    }
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

// glTF material index -> PBR factors (empty when the JSON cannot be parsed: palette fallback).
std::vector<GltfMaterialFactors> parseGltfMaterialFactors(std::span<const u8> bytes) {
    std::vector<GltfMaterialFactors> out;
    const std::string_view json = gltfJsonText(bytes);
    if (json.empty()) return out;
    JsonValue root;
    JsonParser parser(json);
    if (!parser.parse(root)) return out;
    const JsonValue* mats = root.find("materials");
    if (mats == nullptr || mats->type != JsonValue::Type::Array) return out;
    out.reserve(mats->arr.size());
    for (const auto& m : mats->arr) {
        GltfMaterialFactors f{};
        if (const JsonValue* pbr = m.find("pbrMetallicRoughness")) {
            if (const JsonValue* bc = pbr->find("baseColorFactor");
                bc != nullptr && bc->type == JsonValue::Type::Array && bc->arr.size() >= 4u) {
                for (usize i = 0u; i < 4u; ++i) {
                    f.baseColor[i] = static_cast<f32>(bc->arr[i].number);
                }
            }
            f.metallic = pbr->numberOr("metallicFactor", 1.0f);
            f.roughness = pbr->numberOr("roughnessFactor", 1.0f);
        }
        if (const JsonValue* em = m.find("emissiveFactor");
            em != nullptr && em->type == JsonValue::Type::Array && em->arr.size() >= 3u) {
            for (usize i = 0u; i < 3u; ++i) {
                f.emissive[i] = static_cast<f32>(em->arr[i].number);
            }
        }
        if (const JsonValue* ext = m.find("extensions")) {
            if (const JsonValue* es = ext->find("KHR_materials_emissive_strength")) {
                f.emissiveStrength = es->numberOr("emissiveStrength", 1.0f);
            }
            if (const JsonValue* io = ext->find("KHR_materials_ior")) {
                f.ior = io->numberOr("ior", 1.5f);
            }
            if (const JsonValue* tr = ext->find("KHR_materials_transmission")) {
                f.transmission = tr->numberOr("transmissionFactor", 0.0f);
            }
            if (const JsonValue* cc = ext->find("KHR_materials_clearcoat")) {
                f.clearcoat = cc->numberOr("clearcoatFactor", 0.0f);
                f.clearcoatRoughness = cc->numberOr("clearcoatRoughnessFactor", 0.0f);
            }
            if (const JsonValue* sh = ext->find("KHR_materials_sheen")) {
                f.sheenRoughness = sh->numberOr("sheenRoughnessFactor", 0.0f);
                if (const JsonValue* sc = sh->find("sheenColorFactor");
                    sc != nullptr && sc->type == JsonValue::Type::Array && sc->arr.size() >= 3u) {
                    for (usize i = 0u; i < 3u; ++i) {
                        f.sheenColor[i] = static_cast<f32>(sc->arr[i].number);
                    }
                    f.sheen = std::max({f.sheenColor[0], f.sheenColor[1], f.sheenColor[2]});
                }
            }
        }
        out.push_back(f);
    }
    return out;
}

// glTF material slot of a RawMesh: the submesh material covering the most indices.
u32 dominantGltfMaterial(const cyprisme::RawMesh& rm) noexcept {
    u32 best = 0u;
    u32 bestCount = 0u;
    for (const auto& sm : rm.submeshes) {
        if (sm.indexCount > bestCount) {
            bestCount = sm.indexCount;
            best = sm.materialIndex;
        }
    }
    return best;
}

Result<LoadedGltfScene> cookAndUploadGltf(const cyprisme::GltfImportResult& imported,
                                          std::span<const u8> sourceBytes, GpuScene& scene,
                                          const GltfLoadOptions& options) {
    cyprisme::CookSettings cookCfg{};
    cookCfg.buildClusterDag = options.buildClusterDag;
    cookCfg.buildRtMetadata = options.buildRtMetadata;

    // Roll back every mesh / instance / material created by this load on any mid-load failure.
    const GpuSceneCheckpoint checkpoint = scene.checkpoint();
    auto fail = [&](Status st) -> Result<LoadedGltfScene> {
        scene.rollbackTo(checkpoint);
        return st;
    };

    const std::vector<GltfMaterialFactors> gltfFactors = parseGltfMaterialFactors(sourceBytes);
    std::unordered_map<u32, u32> gltfToSceneMaterial;

    LoadedGltfScene out{};
    cyprisme::WorldPos bMin{std::numeric_limits<f64>::max(), std::numeric_limits<f64>::max(),
                            std::numeric_limits<f64>::max()};
    cyprisme::WorldPos bMax{-std::numeric_limits<f64>::max(), -std::numeric_limits<f64>::max(),
                            -std::numeric_limits<f64>::max()};
    bool hasBounds = false;

    auto expandBounds = [&](const cyprisme::RawMesh& rm, const cyprisme::Mat4d& xf) {
        for (const auto& p : rm.positions) {
            const cyprisme::Vec3d wp = cyprisme::transformPoint(xf, p);
            const f64 wx = options.worldOrigin.x + wp.x;
            const f64 wy = options.worldOrigin.y + wp.y;
            const f64 wz = options.worldOrigin.z + wp.z;
            bMin.x = std::min(bMin.x, wx);
            bMin.y = std::min(bMin.y, wy);
            bMin.z = std::min(bMin.z, wz);
            bMax.x = std::max(bMax.x, wx);
            bMax.y = std::max(bMax.y, wy);
            bMax.z = std::max(bMax.z, wz);
            hasBounds = true;
        }
    };

    auto pickMaterialIndex = [&](const cyprisme::RawMesh& rm, usize meshIdx) -> u32 {
        if (options.overrideMaterialIndex != kInvalidBindlessIndex) {
            return options.overrideMaterialIndex;
        }
        const u32 slotIdx = dominantGltfMaterial(rm);
        const cyprisme::MaterialSlot* slot =
            (slotIdx < rm.materials.size()) ? &rm.materials[slotIdx] : nullptr;
        // MaterialSlot::userTag carries the glTF material index (Cyprisme importer).
        const u32 gltfIdx = (slot != nullptr) ? slot->userTag : kInvalidIndex;
        if (gltfIdx != kInvalidIndex && gltfIdx < gltfFactors.size()) {
            if (const auto it = gltfToSceneMaterial.find(gltfIdx); it != gltfToSceneMaterial.end()) {
                return it->second;
            }
        }

        MaterialBuilder mb{};
        if (gltfIdx != kInvalidIndex && gltfIdx < gltfFactors.size()) {
            // glTF 2.0 metallic-roughness factors (+ common KHR_materials_* extensions).
            const auto& f = gltfFactors[gltfIdx];
            mb.baseColor(f.baseColor[0], f.baseColor[1], f.baseColor[2])
                .metallic(std::clamp(f.metallic, 0.0f, 1.0f))
                .roughness(std::clamp(f.roughness, 0.0f, 1.0f))
                .ior(std::max(1.0f, f.ior));
            if (f.emissive[0] > 0.0f || f.emissive[1] > 0.0f || f.emissive[2] > 0.0f) {
                mb.emission(f.emissive[0] * f.emissiveStrength, f.emissive[1] * f.emissiveStrength,
                            f.emissive[2] * f.emissiveStrength);
            }
            if (f.transmission > 0.0f) {
                mb.transmission(std::clamp(f.transmission, 0.0f, 1.0f));
            }
            if (f.clearcoat > 0.0f) {
                mb.coat(std::clamp(f.clearcoat, 0.0f, 1.0f),
                        std::clamp(f.clearcoatRoughness, 0.0f, 1.0f));
            }
            if (f.sheen > 0.0f) {
                const f32 inv = 1.0f / f.sheen;
                mb.fuzz(std::clamp(f.sheen, 0.0f, 1.0f), std::clamp(f.sheenRoughness, 0.0f, 1.0f),
                        f.sheenColor[0] * inv, f.sheenColor[1] * inv, f.sheenColor[2] * inv);
            }
            if (f.baseColor[3] < 1.0f && slot != nullptr &&
                (static_cast<u32>(slot->flags) &
                 static_cast<u32>(cyprisme::SurfaceFlags::Translucent)) != 0u) {
                mb.opacity(std::clamp(f.baseColor[3], 0.0f, 1.0f));
            }
        } else {
            // No parsable glTF material: deterministic palette fallback.
            static constexpr f32 kPalette[6][3] = {
                {0.78f, 0.78f, 0.80f}, {0.82f, 0.36f, 0.24f}, {0.26f, 0.62f, 0.78f},
                {0.85f, 0.68f, 0.28f}, {0.34f, 0.72f, 0.42f}, {0.65f, 0.42f, 0.76f},
            };
            const auto& col = kPalette[meshIdx % 6u];
            mb.baseColor(col[0], col[1], col[2]).roughness(0.45f).metallic(0.05f);
        }
        if (slot != nullptr) {
            mb.flags(slot->flags);
            mb.alphaCutoff(slot->alphaCutoff);
        }
        const u32 matIdx = scene.addMaterial(mb.build());
        out.materials.push_back(matIdx);
        if (gltfIdx != kInvalidIndex && gltfIdx < gltfFactors.size()) {
            gltfToSceneMaterial[gltfIdx] = matIdx;
        }
        return matIdx;
    };

    if (options.mergeMeshes || imported.meshes.empty()) {
        if (imported.mergedMesh.positions.empty() || imported.mergedMesh.indices.empty()) {
            return fail(Status::error(StatusCode::InvalidArgument,
                                      "glTF contains no triangle geometry"));
        }
        auto cookRes = cyprisme::cookMesh(imported.mergedMesh, cookCfg);
        if (!cookRes) {
            return fail(Status::error(StatusCode::InvalidArgument,
                                      "Cyprisme failed to cook merged glTF mesh"));
        }
        auto asset = std::move(cookRes.takeValue().asset);
        auto meshRes = scene.uploadAsset(asset, "GltfMergedMesh");
        if (!meshRes) {
            return fail(meshRes.status());
        }
        const u32 matIdx = pickMaterialIndex(imported.mergedMesh, 0u);
        auto instRes = scene.addInstance(
            {meshRes.value(), options.worldOrigin, cyprisme::Quat::identity(), {1, 1, 1}, matIdx});
        if (!instRes) {
            return fail(instRes.status());
        }
        expandBounds(imported.mergedMesh, cyprisme::Mat4d::identity());
        out.meshes.push_back(meshRes.value());
        out.instances.push_back(instRes.value());
        out.totalTriangles += static_cast<u32>(imported.mergedMesh.indices.size() / 3u);
        for (const auto& p : asset.pages) {
            out.totalMeshlets += static_cast<u32>(p.meshlets.size());
        }
    } else {
        for (usize i = 0; i < imported.meshes.size(); ++i) {
            const auto& gm = imported.meshes[i];
            if (gm.mesh.positions.empty() || gm.mesh.indices.empty()) {
                continue;
            }
            auto cookRes = cyprisme::cookMesh(gm.mesh, cookCfg);
            if (!cookRes) {
                return fail(Status::error(StatusCode::InvalidArgument,
                                          "Cyprisme failed to cook glTF mesh '" + gm.name + "'"));
            }
            auto asset = std::move(cookRes.takeValue().asset);
            const std::string debugName =
                gm.name.empty() ? ("GltfMesh_" + std::to_string(i)) : gm.name;
            auto meshRes = scene.uploadAsset(asset, debugName);
            if (!meshRes) {
                return fail(meshRes.status());
            }

            cyprisme::WorldPos localPos{};
            cyprisme::Quat rot{};
            cyprisme::Vec3 scale{1.0f, 1.0f, 1.0f};
            decomposeMat4d(gm.worldTransform, localPos, rot, scale);
            const cyprisme::WorldPos finalPos{
                options.worldOrigin.x + localPos.x,
                options.worldOrigin.y + localPos.y,
                options.worldOrigin.z + localPos.z,
            };

            const u32 matIdx = pickMaterialIndex(gm.mesh, i);
            auto instRes = scene.addInstance({meshRes.value(), finalPos, rot, scale, matIdx});
            if (!instRes) {
                return fail(instRes.status());
            }

            expandBounds(gm.mesh, gm.worldTransform);
            out.meshes.push_back(meshRes.value());
            out.instances.push_back(instRes.value());
            out.totalTriangles += static_cast<u32>(gm.mesh.indices.size() / 3u);
            for (const auto& p : asset.pages) {
                out.totalMeshlets += static_cast<u32>(p.meshlets.size());
            }
        }
    }

    if (out.instances.empty()) {
        return fail(Status::error(StatusCode::InvalidArgument,
                                  "glTF contained no renderable mesh instances"));
    }

    if (hasBounds) {
        out.boundsMin = bMin;
        out.boundsMax = bMax;
        out.boundsCenter = {
            0.5 * (bMin.x + bMax.x),
            0.5 * (bMin.y + bMax.y),
            0.5 * (bMin.z + bMax.z),
        };
        const cyprisme::Vec3d half{
            0.5 * (bMax.x - bMin.x),
            0.5 * (bMax.y - bMin.y),
            0.5 * (bMax.z - bMin.z),
        };
        out.boundsRadius = std::max(0.1, cyprisme::length(half));
    }
    return out;
}

} // namespace

Result<LoadedGltfScene> GltfSceneLoader::loadFromFile(const std::filesystem::path& path,
                                                      GpuScene& scene,
                                                      const GltfLoadOptions& options) {
    cyprisme::GltfImportOptions importOpts{};
    importOpts.mergeMeshes = options.mergeMeshes;
    importOpts.applyNodeTransforms = options.mergeMeshes;

    auto imp = cyprisme::importGltfFromFile(path.string(), importOpts);
    if (!imp) {
        return Result<LoadedGltfScene>::error(StatusCode::IoError,
                                              "Cyprisme::Gltf failed to import file: " +
                                                  path.string());
    }
    // Raw bytes are only needed for the glTF JSON material factors (best effort).
    std::vector<u8> bytes;
    {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (ifs) {
            const auto sz = ifs.tellg();
            if (sz > 0) {
                bytes.resize(static_cast<usize>(sz));
                ifs.seekg(0, std::ios::beg);
                if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
                    bytes.clear();
                }
            }
        }
    }
    return cookAndUploadGltf(imp.value(), bytes, scene, options);
}

Result<LoadedGltfScene> GltfSceneLoader::loadFromMemory(std::span<const u8> glbOrGltfBytes,
                                                        GpuScene& scene,
                                                        const GltfLoadOptions& options) {
    if (glbOrGltfBytes.empty()) {
        return Result<LoadedGltfScene>::error(StatusCode::InvalidArgument, "Empty glTF buffer");
    }
    cyprisme::GltfImportOptions importOpts{};
    importOpts.mergeMeshes = options.mergeMeshes;
    importOpts.applyNodeTransforms = options.mergeMeshes;

    const cyprisme::ByteSpan span{glbOrGltfBytes.data(), glbOrGltfBytes.size()};
    auto imp = cyprisme::importGltfFromMemory(span, importOpts);
    if (!imp) {
        return Result<LoadedGltfScene>::error(StatusCode::InvalidArgument,
                                              "Cyprisme::Gltf failed to parse glTF/GLB memory");
    }
    return cookAndUploadGltf(imp.value(), glbOrGltfBytes, scene, options);
}

} // namespace cyveyl::scene
