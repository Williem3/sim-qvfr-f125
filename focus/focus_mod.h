// What the Sim-QVFR mod calls: the focus views drawn by replaying the game's own command lists into copies of its
// textures, with the camera narrowed to the focus box. API-level D3D12 hooks only; the game's code and memory are
// never touched.
#pragma once
#include <d3d12.h>

#include <cstdint>

namespace f1f {

// Before the game makes its renderer: hooks the D3D12 interfaces (any device of the same kind, e.g. a temporary one).
bool focus_install_hooks(ID3D12Device* device, const char** failed = nullptr);
// At the session's start: the eye size the core offered, the zoom (1 / the box's half extent) and the focus image's
// size as a share of the eye. Looks for the game's eye image, then runs the focus views every frame.
void focus_begin(ID3D12Device* device, uint32_t eyeW, uint32_t eyeH, float zoom, float scale, const char* logPath);
// Every frame's end.
void focus_frame();
// Running: the eye image was found.
bool focus_live();
// The focus image (both eyes side by side, ALL_SHADER_RESOURCE), or null until the first focus views ran.
ID3D12Resource* focus_output();
// Every stereo xrLocateViews: each eye's box centre off its forward axis, in its NDC (x right, y up).
void focus_set_gaze(const float ndc[2][2]);
// The centres the focus image was drawn with (for SqvfrFocusImage::offset).
void focus_gaze_used(float out[2][2]);
// Every stereo xrLocateViews: each eye's FOV as tangents (left, right, up, down); the game's cameras are found by it.
void focus_set_fov(const float tan[2][4]);
// Every stereo xrLocateViews (Sim-QVFR's qvfr_set_fixation_aim): the left eye's gaze with no convergence, as tangents.
void focus_set_fixation_aim(const float tan[2], bool valid);
// How far away the player looks (metres along that gaze, from the scene depth a frame ago); 0: not known yet.
double focus_fixation_m();
// The safety stop's reason once the focus views stopped for this launch, else null.
const char* focus_stopped();
// Stops them for this launch (a test of the stop).
void focus_stop(const char* why);
// Live: the focus box's zoom (1 / its half extent), from the next frame.
void focus_set_zoom(float zoom, float zoomY);
// Live: no focus views while on (Sim-QVFR's Stock).
void focus_pause(bool on);
// The focus box's half extent the focus image was drawn with.
void focus_box_used(double& box, double& boxY);
// Test switches (the mod's settings, read at the start): one signed build tries many things. The defaults are the normal
// run.
struct FocusTest {
    int stage = 4;      // 1: only find the eyes; 2: and copy, look for the camera; 3: and replay, not shown; 4: all
    int fill = 1;       // the copies' first contents: 0 none; 1 on the game's queue; 2 on our own (as up to 0.2.4)
    bool right = true;  // the right eye's own pass
    bool skipDraws = false, skipIndirect = false, skipCompute = false, skipCopies = false;  // left out of the replay
    uint32_t maxLists = 0;  // the chain's first lists only (0: all)
    bool wait = false;      // each replay's end awaited (slow)
};
// Before focus_begin.
void focus_set_test(const FocusTest& t);
// Before focus_begin: the guard band (1: none; 1.1: the views drawn 10% wider and higher than the box, their middle
// handed on). focus_begin's `scale` is then the guard's larger image (scale x guard).
void focus_set_guard(float guard);
// Live: the focus views' sampler mip bias (0: the game's samplers as they are; below 0: sharper textures).
void focus_set_mip_bias(float bias);

}  // namespace f1f
