// Milestone 2: the focus camera on the GPU. The constants the recorded draws bind (root CBVs) are copied into a
// buffer of ours, one window per address, and a compute shader finds the per-object matrices
// (M = World x View x Proj, see LANDKARTE.md) and narrows the chosen eye's to the focus view:
//   x' = zoom * (x - cx * w),  y' = zoom * (y - cy * w)   (columns; cx, cy: focus centre in NDC)
// Nothing of the game's own buffers is written: the replay (milestone 3) binds our copies instead.
#pragma once

#include <d3d12.h>

#include <cstdint>
#include <vector>

namespace f1f {

// Bytes copied per bound constant buffer address: a cap; the real window is the gap to the next bound address.
constexpr uint32_t kCameraWindow = 16384;

struct CameraParams {
    float zoom = 2.0f;
    float zoomY = 0.0f;  // the vertical zoom (0: as zoom)
    float cx = 0.0f, cy = 0.0f;
    uint32_t eye = 0;  // 0 left, 1 right
};

struct CameraResult {
    uint32_t addresses = 0;       // distinct root CBV addresses recorded
    uint32_t windows = 0;         // copied
    uint32_t noBuffer = 0;        // address in no tracked buffer
    uint32_t notUpload = 0;       // in a buffer outside an upload heap (left out for now)
    uint32_t viaHeap = 0;         // read through a buffer of ours over the whole heap
    uint32_t gpuHits[2][2] = {};  // [layout rows/cols][eye]
    uint32_t cpuHits[2][2] = {};  // the CPU reference, same positions
    uint32_t cpuUnaligned = 0;    // CPU hits at a position not 16-byte aligned in its window (the GPU can't see)
    uint32_t maxHitOffset = 0;    // the largest offset of a hit inside its window
    uint64_t mismatches = 0;      // floats where GPU result and CPU reference differ
    float maxDiff = 0.0f;
};

// Runs once on what recorder.h recorded (lab test): GPU pass, read back, compared with the CPU reference.
bool camera_pass_test(ID3D12Device* device, const CameraParams& params, CameraResult& result, const char* logPath);

}  // namespace f1f

namespace f1f {
// The per-matrix test (layout*2 + eye, or -1) on 16 floats, as the shader does it; without narrowing.
int camera_match(const float* m16);
// The same test; a match for p.eye is narrowed in place (x' = zoom(x - cx w), y' = zoom(y - cy w)). Returns layout*2+eye or -1.
int camera_narrow(float* m16, const CameraParams& p);
// Where the eye's forward axis falls in its NDC, from a matching camera matrix (false: no match).
bool camera_axis(const float* m16, float& ax, float& ay);
// The same and the eye's scales: its NDC is (xs tanX + ax, ys tanY + ay) for a direction (tanX, tanY) in it.
bool camera_proj(const float* m16, float& ax, float& ay, float& xs, float& ys);
// The headset's FOV per eye as tangents (left, right, up, down): the game's cameras are recognised by it (any thread).
void camera_set_fov(const float tan[2][4]);
// On the render thread, before matching: takes a new FOV in; true when it changed (out: y scale, off-centre per eye).
bool camera_take_fov(float out[2][2]);
// After each camera search, until known: learns each eye's projection from the matrices seen (0: not yet, 1: learnt,
// 2: learnt but both eyes look the same). out: y scale and off-centre per eye.
int camera_learn(float out[2][2]);
// How many camera-shaped matrices were seen while learning.
uint64_t camera_observed();
// Reads `size` bytes at a GPU address (a tracked buffer) through a copy to a readback buffer (lab use).
bool read_back(ID3D12Device* device, uint64_t va, uint32_t size, std::vector<uint8_t>& out);
}  // namespace f1f
