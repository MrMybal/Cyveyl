import cyveyl.common.Camera;
import cyveyl.common.Lights;
import cyveyl.common.Units;

struct ClusterLightGridHeader {
    uint offset;
    uint count;
};

struct ClusterCullParams {
    GpuCameraData* camera;
    GpuLight* lights;
    ClusterLightGridHeader* clusterGrid;
    uint* clusterLightIndices;
    uint lightCount;
    uint gridX; // 16
    uint gridY; // 9
    uint gridZ; // 24
    uint maxLightsPerCluster; // 128 (Renderer.cpp); the lights of a cluster beyond it are dropped
    float nearZ; // view depth (cm)
    float farZ;  // view depth (cm)
    uint pad0;
};

struct ClusterCullPush {
    ClusterCullParams* params;
};

[[vk::push_constant]]
ConstantBuffer<ClusterCullPush> pc;

float sliceToDepth(uint slice, uint gridZ, float nearZ, float farZ) {
    float t = float(slice) / float(max(gridZ, 1u));
    return nearZ * pow(max(farZ / max(nearZ, 0.01 * kUnitsPerMetre), 1.01), t);
}

float3 rayAtNdc(float2 ndc, GpuCameraData cam) {
    float3 farPt = reconstructCameraRelativePos(ndc * 0.5 + 0.5, 0.0001, cam);
    // Transform into view space (+X forward = linear view depth, +Y right, +Z up) and normalize
    // to unit view depth. The cluster AABBs below live in these view axes.
    float4 viewPt = mulMat4(cam.view, float4(farPt, 1.0));
    float z = viewPt.x;
    return viewPt.xyz / max(z, 1e-5);
}

bool sphereIntersectsAabb(float3 center, float radius, float3 aabbMin, float3 aabbMax) {
    float3 closest = clamp(center, aabbMin, aabbMax);
    float3 d = center - closest;
    return dot(d, d) <= radius * radius;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void csClusterLightCull(uint3 tid : SV_DispatchThreadID) {
    ClusterCullParams p = pc.params[0];
    if (tid.x >= p.gridX || tid.y >= p.gridY || tid.z >= p.gridZ) {
        return;
    }

    GpuCameraData cam = p.camera[0];
    uint clusterIdx = (tid.z * p.gridY + tid.y) * p.gridX + tid.x;
    uint baseOffset = clusterIdx * p.maxLightsPerCluster;

    float2 tileMinNdc =
        (float2(tid.xy) / float2(float(p.gridX), float(p.gridY))) * 2.0 - 1.0;
    float2 tileMaxNdc =
        (float2(tid.xy + 1u) / float2(float(p.gridX), float(p.gridY))) * 2.0 - 1.0;

    float zNear = sliceToDepth(tid.z, p.gridZ, p.nearZ, p.farZ);
    float zFar = sliceToDepth(tid.z + 1u, p.gridZ, p.nearZ, p.farZ);

    // 4 frustum corner rays normalized to unit view-depth, then scaled to [zNear, zFar]
    float3 r00 = rayAtNdc(float2(tileMinNdc.x, tileMinNdc.y), cam);
    float3 r10 = rayAtNdc(float2(tileMaxNdc.x, tileMinNdc.y), cam);
    float3 r01 = rayAtNdc(float2(tileMinNdc.x, tileMaxNdc.y), cam);
    float3 r11 = rayAtNdc(float2(tileMaxNdc.x, tileMaxNdc.y), cam);

    float3 c0 = r00 * zNear;
    float3 c1 = r10 * zNear;
    float3 c2 = r01 * zNear;
    float3 c3 = r11 * zNear;
    float3 c4 = r00 * zFar;
    float3 c5 = r10 * zFar;
    float3 c6 = r01 * zFar;
    float3 c7 = r11 * zFar;

    float3 aabbMin = min(min(min(c0, c1), min(c2, c3)), min(min(c4, c5), min(c6, c7)));
    float3 aabbMax = max(max(max(c0, c1), max(c2, c3)), max(max(c4, c5), max(c6, c7)));

    // The last slice is open towards infinity, like the last Forward+ depth bin: the surfaces
    // beyond farZ are shaded with it, so the lights out there must still be in its list. Its cell
    // has no AABB: it is bounded by the tile's four side planes through the eye (view space,
    // normals pointing into the tile) and by its near depth.
    bool openSlice = (tid.z + 1u >= p.gridZ);
    float3 centreRay = r00 + r10 + r11 + r01;
    float3 planes[4];
    planes[0] = normalize(cross(r00, r10));
    planes[1] = normalize(cross(r10, r11));
    planes[2] = normalize(cross(r11, r01));
    planes[3] = normalize(cross(r01, r00));
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        if (dot(planes[k], centreRay) < 0.0) {
            planes[k] = -planes[k];
        }
    }

    uint count = 0u;
    for (uint li = 0u; li < p.lightCount && count < p.maxLightsPerCluster; ++li) {
        GpuLight l = p.lights[li];
        uint lType = lightType(l);
        if (lType == kLightDirectional) {
            // Directional lights always affect every cluster
            p.clusterLightIndices[baseOffset + count] = li;
            ++count;
            continue;
        }
        float3 lightView = mulMat4(cam.view, float4(l.posOrDirAndType.xyz, 1.0)).xyz;
        // lightRangeWindow() is exactly 0 beyond max(range, 10 cm) from the light centre (all
        // types, rect included) -> conservative bound
        float range = max(l.radiusAndRange.y, 0.25 * kUnitsPerMetre);
        bool inside;
        if (openSlice) {
            inside = lightView.x + range >= zNear;
            [unroll]
            for (uint q = 0u; q < 4u; ++q) {
                inside = inside && (dot(planes[q], lightView) >= -range);
            }
        } else {
            inside = sphereIntersectsAabb(lightView, range, aabbMin, aabbMax);
        }
        if (inside) {
            p.clusterLightIndices[baseOffset + count] = li;
            ++count;
        }
    }

    ClusterLightGridHeader hdr;
    hdr.offset = baseOffset;
    hdr.count = count;
    p.clusterGrid[clusterIdx] = hdr;
}
