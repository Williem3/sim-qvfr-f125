#include "descriptors.h"

#include <windows.h>

#include <mutex>
#include <unordered_map>
#include <vector>

#include "vt_index.h"

namespace f1f {
namespace {

struct VisibleHeap {
    ID3D12DescriptorHeap* game;  // weak
    uint64_t cpu, gpu;
    uint32_t count;
    ID3D12DescriptorHeap* mirror;  // ours (held)
    uint64_t mcpu, mgpu;
};
std::mutex g_mutex;
std::unordered_map<size_t, CbvEntry> g_cbv;    // by CPU handle (any CBV/SRV/UAV heap)
std::unordered_map<size_t, ViewSnap> g_views;  // RTV / DSV handles
std::unordered_map<size_t, ResView> g_res;     // SRV / UAV views (any CBV/SRV/UAV heap)
std::vector<VisibleHeap> g_visible;
uint32_t g_inc = 0;
F1fDevIndex g_dv{};
ID3D12Device* g_device = nullptr;
void* g_o[512] = {};
bool g_installed = false;
// The live chain: where a game resource / buffer address has our copy. Set: every view the game writes into a visible
// heap is written to the mirror with the copy instead (no per-frame scan).
ID3D12Resource* (*g_redirect)(ID3D12Resource*) = nullptr;
uint64_t (*g_vaRedirect)(uint64_t) = nullptr;
void redo_mirror(size_t game, uint64_t m);

template <class F>
F orig(int slot) {
    return reinterpret_cast<F>(g_o[slot]);
}

// The mirror's CPU handle for a game CPU handle in a visible heap; 0: not in one. (caller holds g_mutex)
uint64_t mirror_cpu_locked(uint64_t cpu) {
    for (const VisibleHeap& h : g_visible)
        if (cpu >= h.cpu && cpu < h.cpu + uint64_t(h.count) * g_inc) return h.mcpu + (cpu - h.cpu);
    return 0;
}
uint64_t mirror_cpu(uint64_t cpu) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return mirror_cpu_locked(cpu);
}

HRESULT STDMETHODCALLTYPE hHeap(ID3D12Device* d, const D3D12_DESCRIPTOR_HEAP_DESC* desc, REFIID id, void** ppv) {
    using F = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_DESCRIPTOR_HEAP_DESC*, REFIID, void**);
    const HRESULT hr = orig<F>(g_dv.CreateDescriptorHeap)(d, desc, id, ppv);
    if (SUCCEEDED(hr) && desc && ppv && *ppv && desc->Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV &&
        (desc->Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)) {
        ID3D12DescriptorHeap* h = nullptr;
        ID3D12DescriptorHeap* m = nullptr;
        if (SUCCEEDED(static_cast<IUnknown*>(*ppv)->QueryInterface(IID_PPV_ARGS(&h))) && h) {
            D3D12_DESCRIPTOR_HEAP_DESC md = *desc;
            md.NodeMask = desc->NodeMask;
            orig<F>(g_dv.CreateDescriptorHeap)(d, &md, IID_PPV_ARGS(&m));
            std::lock_guard<std::mutex> lock(g_mutex);
            g_visible.push_back({h, h->GetCPUDescriptorHandleForHeapStart().ptr,
                                 h->GetGPUDescriptorHandleForHeapStart().ptr, desc->NumDescriptors, m,
                                 m ? m->GetCPUDescriptorHandleForHeapStart().ptr : 0,
                                 m ? m->GetGPUDescriptorHandleForHeapStart().ptr : 0});
            h->Release();
        }
    }
    return hr;
}

void STDMETHODCALLTYPE hCbv(ID3D12Device* d, const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc,
                            D3D12_CPU_DESCRIPTOR_HANDLE h) {
    using F =
        void(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_CONSTANT_BUFFER_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
    uint64_t m = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (desc)
            g_cbv[h.ptr] = CbvEntry{desc->BufferLocation, desc->SizeInBytes};
        else
            g_cbv.erase(h.ptr);
        g_res.erase(h.ptr);
        m = mirror_cpu_locked(h.ptr);
    }
    orig<F>(g_dv.CreateConstantBufferView)(d, desc, h);
    if (m) orig<F>(g_dv.CreateConstantBufferView)(d, desc, D3D12_CPU_DESCRIPTOR_HANDLE{static_cast<SIZE_T>(m)});
    redo_mirror(h.ptr, m);
}
void STDMETHODCALLTYPE hSrv(ID3D12Device* d, ID3D12Resource* r, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                            D3D12_CPU_DESCRIPTOR_HANDLE h) {
    using F = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*,
                                       D3D12_CPU_DESCRIPTOR_HANDLE);
    uint64_t m = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_cbv.erase(h.ptr);
        ResView v;
        v.kind = 1;
        v.resource = r;
        v.hasDesc = desc != nullptr;
        if (desc) v.srv = *desc;
        g_res[h.ptr] = v;
        m = mirror_cpu_locked(h.ptr);
    }
    orig<F>(g_dv.CreateShaderResourceView)(d, r, desc, h);
    if (m) orig<F>(g_dv.CreateShaderResourceView)(d, r, desc, D3D12_CPU_DESCRIPTOR_HANDLE{static_cast<SIZE_T>(m)});
    redo_mirror(h.ptr, m);
}
void STDMETHODCALLTYPE hUav(ID3D12Device* d, ID3D12Resource* r, ID3D12Resource* c,
                            const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE h) {
    using F = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, ID3D12Resource*,
                                       const D3D12_UNORDERED_ACCESS_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
    uint64_t m = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_cbv.erase(h.ptr);
        ResView v;
        v.kind = 2;
        v.resource = r;
        v.counter = c;
        v.hasDesc = desc != nullptr;
        if (desc) v.uav = *desc;
        g_res[h.ptr] = v;
        m = mirror_cpu_locked(h.ptr);
    }
    orig<F>(g_dv.CreateUnorderedAccessView)(d, r, c, desc, h);
    if (m) orig<F>(g_dv.CreateUnorderedAccessView)(d, r, c, desc, D3D12_CPU_DESCRIPTOR_HANDLE{static_cast<SIZE_T>(m)});
    redo_mirror(h.ptr, m);
}
void STDMETHODCALLTYPE hRtv(ID3D12Device* d, ID3D12Resource* r, const D3D12_RENDER_TARGET_VIEW_DESC* desc,
                            D3D12_CPU_DESCRIPTOR_HANDLE h) {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        ViewSnap s;
        s.resource = r;
        s.hasDesc = desc != nullptr;
        if (desc) s.rtv = *desc;
        g_views[h.ptr] = s;
    }
    orig<void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, const D3D12_RENDER_TARGET_VIEW_DESC*,
                                  D3D12_CPU_DESCRIPTOR_HANDLE)>(g_dv.CreateRenderTargetView)(d, r, desc, h);
}
void STDMETHODCALLTYPE hDsv(ID3D12Device* d, ID3D12Resource* r, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc,
                            D3D12_CPU_DESCRIPTOR_HANDLE h) {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        ViewSnap s;
        s.resource = r;
        s.depth = true;
        s.hasDesc = desc != nullptr;
        if (desc) s.dsv = *desc;
        g_views[h.ptr] = s;
    }
    orig<void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, const D3D12_DEPTH_STENCIL_VIEW_DESC*,
                                  D3D12_CPU_DESCRIPTOR_HANDLE)>(g_dv.CreateDepthStencilView)(d, r, desc, h);
}

void copy_one(size_t dst, size_t src) {
    auto it = g_cbv.find(src);
    if (it == g_cbv.end())
        g_cbv.erase(dst);
    else
        g_cbv[dst] = it->second;
    auto rv = g_res.find(src);
    if (rv == g_res.end())
        g_res.erase(dst);
    else
        g_res[dst] = rv->second;
}
void copy_view(size_t dst, size_t src) {
    auto it = g_views.find(src);
    if (it == g_views.end())
        g_views.erase(dst);
    else
        g_views[dst] = it->second;
}
void STDMETHODCALLTYPE hCopySimple(ID3D12Device* d, UINT n, D3D12_CPU_DESCRIPTOR_HANDLE dst,
                                   D3D12_CPU_DESCRIPTOR_HANDLE src, D3D12_DESCRIPTOR_HEAP_TYPE t) {
    using F = void(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE,
                                       D3D12_DESCRIPTOR_HEAP_TYPE);
    uint64_t m = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (t == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) {
            for (UINT i = 0; i < n; ++i) copy_one(dst.ptr + size_t(i) * g_inc, src.ptr + size_t(i) * g_inc);
            m = mirror_cpu_locked(dst.ptr);
        } else if (t == D3D12_DESCRIPTOR_HEAP_TYPE_RTV || t == D3D12_DESCRIPTOR_HEAP_TYPE_DSV) {
            const UINT inc = g_device->GetDescriptorHandleIncrementSize(t);
            for (UINT i = 0; i < n; ++i) copy_view(dst.ptr + size_t(i) * inc, src.ptr + size_t(i) * inc);
        }
    }
    orig<F>(g_dv.CopyDescriptorsSimple)(d, n, dst, src, t);
    if (m) orig<F>(g_dv.CopyDescriptorsSimple)(d, n, D3D12_CPU_DESCRIPTOR_HANDLE{static_cast<SIZE_T>(m)}, src, t);
    if (m && g_redirect && t == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        for (UINT i = 0; i < n; ++i) redo_mirror(dst.ptr + size_t(i) * g_inc, m + uint64_t(i) * g_inc);
}
void STDMETHODCALLTYPE hCopy(ID3D12Device* d, UINT nd, const D3D12_CPU_DESCRIPTOR_HANDLE* ds, const UINT* dsz, UINT ns,
                             const D3D12_CPU_DESCRIPTOR_HANDLE* ss, const UINT* ssz, D3D12_DESCRIPTOR_HEAP_TYPE t) {
    using F = void(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, const UINT*, UINT,
                                       const D3D12_CPU_DESCRIPTOR_HANDLE*, const UINT*, D3D12_DESCRIPTOR_HEAP_TYPE);
    std::vector<D3D12_CPU_DESCRIPTOR_HANDLE> mirrored;
    bool any = false;
    if (t == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) {
        std::lock_guard<std::mutex> lock(g_mutex);
        UINT di = 0, dk = 0, si = 0, sk = 0;
        while (di < nd && si < ns) {
            const UINT dn = dsz ? dsz[di] : 1, sn = ssz ? ssz[si] : 1;
            if (dk >= dn) {
                ++di;
                dk = 0;
                continue;
            }
            if (sk >= sn) {
                ++si;
                sk = 0;
                continue;
            }
            copy_one(ds[di].ptr + size_t(dk) * g_inc, ss[si].ptr + size_t(sk) * g_inc);
            ++dk;
            ++sk;
        }
        mirrored.resize(nd);
        for (UINT i = 0; i < nd; ++i) {
            const uint64_t m = mirror_cpu_locked(ds[i].ptr);
            mirrored[i].ptr = static_cast<SIZE_T>(m ? m : ds[i].ptr);
            any = any || m != 0;
        }
    }
    orig<F>(g_dv.CopyDescriptors)(d, nd, ds, dsz, ns, ss, ssz, t);
    if (any) orig<F>(g_dv.CopyDescriptors)(d, nd, mirrored.data(), dsz, ns, ss, ssz, t);
    if (any && g_redirect)
        for (UINT i = 0; i < nd; ++i) {
            if (mirrored[i].ptr == ds[i].ptr) continue;
            const UINT k = dsz ? dsz[i] : 1;
            for (UINT j = 0; j < k; ++j)
                redo_mirror(ds[i].ptr + size_t(j) * g_inc, mirrored[i].ptr + uint64_t(j) * g_inc);
        }
}

bool patch_slot(void** vtable, int slot, void* hook) {
    if (vtable[slot] == hook) return true;
    DWORD old = 0;
    if (!VirtualProtect(&vtable[slot], sizeof(void*), PAGE_READWRITE, &old)) return false;
    g_o[slot] = vtable[slot];
    vtable[slot] = hook;
    VirtualProtect(&vtable[slot], sizeof(void*), old, &old);
    return true;
}

}  // namespace

bool install_descriptor_tracking(ID3D12Device* device) {
    if (g_installed) return true;
    f1f_dev_indices(&g_dv);
    g_device = device;
    g_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    void** vt = *reinterpret_cast<void***>(device);
    g_installed = patch_slot(vt, g_dv.CreateDescriptorHeap, (void*)hHeap) &&
                  patch_slot(vt, g_dv.CreateConstantBufferView, (void*)hCbv) &&
                  patch_slot(vt, g_dv.CreateShaderResourceView, (void*)hSrv) &&
                  patch_slot(vt, g_dv.CreateUnorderedAccessView, (void*)hUav) &&
                  patch_slot(vt, g_dv.CreateRenderTargetView, (void*)hRtv) &&
                  patch_slot(vt, g_dv.CreateDepthStencilView, (void*)hDsv) &&
                  patch_slot(vt, g_dv.CopyDescriptors, (void*)hCopy) &&
                  patch_slot(vt, g_dv.CopyDescriptorsSimple, (void*)hCopySimple);
    return g_installed;
}

uint64_t cpu_of_gpu(uint64_t gpu, uint32_t index) {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const VisibleHeap& h : g_visible)
        if (gpu >= h.gpu && gpu < h.gpu + uint64_t(h.count) * g_inc)
            return h.cpu + (gpu - h.gpu) + uint64_t(index) * g_inc;
    return 0;
}

bool cbv_at_gpu(uint64_t gpu, uint32_t index, CbvEntry& out) {
    const uint64_t cpu = cpu_of_gpu(gpu, index);
    if (!cpu) return false;
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_cbv.find(static_cast<size_t>(cpu));
    if (it == g_cbv.end()) return false;
    out = it->second;
    return true;
}

ID3D12DescriptorHeap* mirror_of(ID3D12DescriptorHeap* game) {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const VisibleHeap& h : g_visible)
        if (h.game == game) return h.mirror;
    return nullptr;
}

uint64_t mirror_gpu(uint64_t gpu) {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const VisibleHeap& h : g_visible)
        if (gpu >= h.gpu && gpu < h.gpu + uint64_t(h.count) * g_inc) return h.mgpu + (gpu - h.gpu);
    return 0;
}

std::vector<uint64_t> slots_with_cbv(uint64_t va) {
    std::lock_guard<std::mutex> lock(g_mutex);
    std::vector<uint64_t> out;
    for (const auto& e : g_cbv)
        if (e.second.va == va)
            for (const VisibleHeap& h : g_visible)
                if (e.first >= h.cpu && e.first < h.cpu + uint64_t(h.count) * g_inc) out.push_back(e.first);
    return out;
}

void mirror_write_cbv(uint64_t gameCpu, uint64_t va, uint32_t size) {
    const uint64_t m = mirror_cpu(gameCpu);
    if (!m) return;
    D3D12_CONSTANT_BUFFER_VIEW_DESC d{va, size};
    orig<void(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_CONSTANT_BUFFER_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE)>(
        g_dv.CreateConstantBufferView)(g_device, &d, D3D12_CPU_DESCRIPTOR_HANDLE{static_cast<SIZE_T>(m)});
}

bool view_snapshot(uint64_t cpu, ViewSnap& out) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_views.find(static_cast<size_t>(cpu));
    if (it == g_views.end()) return false;
    out = it->second;
    return true;
}

bool res_view_at(uint64_t cpu, ResView& out) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_res.find(static_cast<size_t>(cpu));
    if (it == g_res.end()) return false;
    out = it->second;
    return true;
}

namespace {
bool in_visible_locked(uint64_t cpu) {
    for (const VisibleHeap& h : g_visible)
        if (cpu >= h.cpu && cpu < h.cpu + uint64_t(h.count) * g_inc) return true;
    return false;
}
void create_view(uint64_t cpu, const ResView& v, ID3D12Resource* r, ID3D12Resource* c) {
    const D3D12_CPU_DESCRIPTOR_HANDLE h{static_cast<SIZE_T>(cpu)};
    if (v.kind == 1)
        orig<void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*,
                                      D3D12_CPU_DESCRIPTOR_HANDLE)>(g_dv.CreateShaderResourceView)(
            g_device, r, v.hasDesc ? &v.srv : nullptr, h);
    else if (v.kind == 2)
        orig<void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, ID3D12Resource*,
                                      const D3D12_UNORDERED_ACCESS_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE)>(
            g_dv.CreateUnorderedAccessView)(g_device, r, c, v.hasDesc ? &v.uav : nullptr, h);
}
void redo_mirror(size_t game, uint64_t m) {
    if (!g_redirect || !m) return;
    ResView v;
    CbvEntry cb{};
    int kind = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_res.find(game);
        if (it != g_res.end()) {
            v = it->second;
            kind = 1;
        } else {
            auto c = g_cbv.find(game);
            if (c != g_cbv.end()) {
                cb = c->second;
                kind = 2;
            }
        }
    }
    if (kind == 1) {
        ID3D12Resource* r = g_redirect(v.resource);
        ID3D12Resource* c = v.counter ? g_redirect(v.counter) : nullptr;
        if (r || c) create_view(m, v, r ? r : v.resource, c ? c : v.counter);
    } else if (kind == 2 && g_vaRedirect) {
        const uint64_t va = g_vaRedirect(cb.va);
        if (va != cb.va) {
            D3D12_CONSTANT_BUFFER_VIEW_DESC d{va, cb.size};
            orig<void(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_CONSTANT_BUFFER_VIEW_DESC*,
                                          D3D12_CPU_DESCRIPTOR_HANDLE)>(g_dv.CreateConstantBufferView)(
                g_device, &d, D3D12_CPU_DESCRIPTOR_HANDLE{static_cast<SIZE_T>(m)});
        }
    }
}
}  // namespace

void visible_res_views(std::vector<std::pair<uint64_t, ResView>>& out) {
    std::lock_guard<std::mutex> lock(g_mutex);
    out.clear();
    for (const auto& e : g_res)
        if (in_visible_locked(e.first)) out.emplace_back(e.first, e.second);
}
void visible_cbvs(std::vector<std::pair<uint64_t, CbvEntry>>& out) {
    std::lock_guard<std::mutex> lock(g_mutex);
    out.clear();
    for (const auto& e : g_cbv)
        if (in_visible_locked(e.first)) out.emplace_back(e.first, e.second);
}
void mirror_write_view(uint64_t gameCpu, const ResView& v, ID3D12Resource* r, ID3D12Resource* c) {
    const uint64_t m = mirror_cpu(gameCpu);
    if (m) create_view(m, v, r, c);
}
void write_view_at(uint64_t cpu, const ResView& v, ID3D12Resource* r, ID3D12Resource* c) {
    create_view(cpu, v, r, c);
}
void set_redirect(ID3D12Resource* (*res)(ID3D12Resource*), uint64_t (*va)(uint64_t)) {
    g_vaRedirect = va;
    g_redirect = res;
}

}  // namespace f1f

namespace f1f {
uint32_t rtv_increment() {
    return g_device ? g_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) : 0;
}
}  // namespace f1f
