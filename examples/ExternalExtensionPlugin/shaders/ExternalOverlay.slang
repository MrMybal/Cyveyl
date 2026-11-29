// External plugin Slang shader directly importing Cyveyl's installed Bindless & Camera modules
// via `${Cyveyl_SLANG_INCLUDE_DIRS}` without duplicating any structs or descriptor layouts!
import Bindless;
import Camera;

struct ExternalHudPush {
    GpuCameraData* camera;
    uint ldrTargetStorageIndex;
    uint width;
    uint height;
    uint borderThickness;
};

[[vk::push_constant]]
ConstantBuffer<ExternalHudPush> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csExternalHudOverlay(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }

    // Verify we can access Cyveyl's camera uniforms over BDA
    GpuCameraData cam = pc.camera[0];
    if (cam.viewportAndInv.x <= 0.0) {
        return;
    }

    bool onBorder = (tid.x < pc.borderThickness) || (tid.y < pc.borderThickness) ||
                    (tid.x + pc.borderThickness >= pc.width) ||
                    (tid.y + pc.borderThickness >= pc.height);
    if (onBorder) {
        gStorageTextures[NonUniformResourceIndex(pc.ldrTargetStorageIndex)][tid.xy] =
            float4(0.15, 0.92, 0.72, 1.0);
    }
}
