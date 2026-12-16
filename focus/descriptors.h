// The game's descriptors (API level: the device's descriptor methods are hooked):
//  - what the constant buffer views in its heaps point to;
//  - a MIRROR of each shader-visible CBV/SRV/UAV heap: every descriptor the game writes there is written to our heap
//    at the same place too, so our replay lists can run on the mirror, where a few entries are ours (the focus
//    camera) while the game's heap stays untouched;
//  - what each render target / depth view handle holds (snapshot at the time a list names it).
#pragma once

#include <d3d12.h>

#include <cstdint>
#include <vector>

namespace f1f {

struct CbvEntry {
    uint64_t va = 0;
    uint32_t size = 0;
};

struct ViewSnap {
    ID3D12Resource* resource = nullptr;  // weak
    bool hasDesc = false;
    bool depth = false;
    D3D12_RENDER_TARGET_VIEW_DESC rtv{};
    D3D12_DEPTH_STENCIL_VIEW_DESC dsv{};
};

bool install_descriptor_tracking(ID3D12Device* device);
// The CBV in a shader-visible CBV/SRV/UAV heap at (table start + index); false: none known there.
bool cbv_at_gpu(uint64_t gpuHandle, uint32_t index, CbvEntry& out);
uint64_t cpu_of_gpu(uint64_t gpuHandle, uint32_t index);

// The focus views' mip bias: with a bias (not 0) the replay runs on mirrors of the game's shader-visible sampler heaps
// holding its samplers with the bias added; 0 (the default) uses the game's sampler heaps as they are. Called between
// replays only (mirror_of and mirror_gpu follow it), on the replay's thread. Samplers in root signatures (static
// samplers) keep their own bias.
struct SamplerBias {
    bool hooked = false, changed = false;
    uint32_t heaps = 0, mirrored = 0, samplers = 0;
};
SamplerBias sampler_bias_apply(float bias);

// The mirror of a game heap (null: none; a sampler heap's only while a mip bias is set).
ID3D12DescriptorHeap* mirror_of(ID3D12DescriptorHeap* gameHeap);
// A game table's GPU handle in the mirror; 0 when it isn't in a mirrored heap.
uint64_t mirror_gpu(uint64_t gameGpu);
// The game's shader-visible slots (CPU handles) whose CBV points at `va`.
std::vector<uint64_t> slots_with_cbv(uint64_t va);
// Writes a CBV into the mirror at the place of a game slot (game CPU handle).
void mirror_write_cbv(uint64_t gameCpuSlot, uint64_t va, uint32_t size);

// What an RTV / DSV handle holds now.
bool view_snapshot(uint64_t cpuHandle, ViewSnap& out);
uint32_t rtv_increment();

// Shader resource / unordered access views (any CBV/SRV/UAV heap), by CPU handle.
struct ResView {
    uint8_t kind = 0;                    // 1 SRV, 2 UAV
    ID3D12Resource* resource = nullptr;  // weak
    ID3D12Resource* counter = nullptr;
    bool hasDesc = false;
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
};
bool res_view_at(uint64_t cpuHandle, ResView& out);
// All views / CBVs in shader-visible heaps (game CPU handles).
void visible_res_views(std::vector<std::pair<uint64_t, ResView>>& out);
void visible_cbvs(std::vector<std::pair<uint64_t, CbvEntry>>& out);
// Writes a view in the mirror at the place of a game slot, on another resource (same description).
void mirror_write_view(uint64_t gameCpuSlot, const ResView& v, ID3D12Resource* resource, ID3D12Resource* counter);
// The same view on another resource at a CPU handle of ours (for UAV clears).
void write_view_at(uint64_t cpu, const ResView& v, ID3D12Resource* resource, ID3D12Resource* counter);
// The live chain: every view the game writes into a visible heap goes to the mirror with our copy where `res` names one
// (and CBVs to moved addresses with `va`). nullptr: off.
void set_redirect(ID3D12Resource* (*res)(ID3D12Resource*), uint64_t (*va)(uint64_t));

}  // namespace f1f
