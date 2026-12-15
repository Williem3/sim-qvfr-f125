// The focus camera for F1 25's g_scene constant block (layout read from the game's shader reflection, see
// PLAN-FOKUS-MOD.md): two SceneViews (this frame at 0, previous frame at 1264), each narrowed consistently:
//   forward:  vp' = narrow(vp_nj) + (vp - vp_nj); every other vp-family matrix X' = vp' * inverse(vp) * X
//             (the same for the projection family); inverses recomputed; fp16 copy of invProjection repacked;
//   rays at z=-1 (world and view space, jittered and not): centre moved to the focus centre, spans divided by zoom;
//   tanFovYOver2 divided by zoom.
// narrow(M): clip x' = zoom*(x - cx*w), y' = zoom*(y - cy*w), (cx, cy) the focus centre in the eye's NDC.
#pragma once

#include <cstdint>
#include <string>

namespace f1f {

struct SceneNarrow {
    float zoom = 2.0f, cx = 0.0f, cy = 0.0f;
    float zoomY = 0.0f;  // the vertical zoom (0: as zoom)
    float zy() const { return zoomY > 0 ? zoomY : zoom; }
};

// Narrows one SceneView at `base` bytes into `block`. report: residuals of the self-checks (for the log).
bool narrow_scene_view(uint8_t* block, uint32_t base, const SceneNarrow& n, std::string* report);
// Both views of a g_scene block (5888 bytes).
bool narrow_g_scene(uint8_t* block, uint32_t size, const SceneNarrow& n, std::string* report);

}  // namespace f1f
