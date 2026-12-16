#include "buffers.h"

#include <windows.h>

#include <atomic>
#include <map>
#include <mutex>

#include "vt_index.h"

namespace f1f {
namespace {

struct Range {
    uint64_t end;
    ID3D12Resource* resource;
    D3D12_HEAP_TYPE heap;
    bool cpuVisible;
};
struct HeapRange {
    uint64_t end;
    ID3D12Heap* heap;
    ID3D12Resource* whole;  // our buffer over the whole heap, made at the first lookup that needs it
    bool tried;
};
std::map<uint64_t, HeapRange> g_heapRanges;  // by base address (derived from a placed buffer)
ID3D12Device* g_device = nullptr;
std::mutex g_mutex;
std::map<uint64_t, Range> g_ranges;  // by start address
F1fDevIndex g_dv{};
void* g_orig[512] = {};
bool g_installed = false;

struct HeapInfo {
    D3D12_HEAP_TYPE type;
    bool cpuVisible;
};
HeapInfo info_of(const D3D12_HEAP_PROPERTIES& p) {
    const bool cpu = p.Type == D3D12_HEAP_TYPE_UPLOAD ||
                     (p.Type == D3D12_HEAP_TYPE_CUSTOM && p.CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE &&
                      p.MemoryPoolPreference == D3D12_MEMORY_POOL_L0);
    return {p.Type, cpu};
}
HeapInfo heap_of(ID3D12Heap* heap) {
    if (!heap) return {D3D12_HEAP_TYPE_DEFAULT, false};
    return info_of(heap->GetDesc().Properties);
}
HeapInfo props_of(const D3D12_HEAP_PROPERTIES* p) {
    return p ? info_of(*p) : HeapInfo{D3D12_HEAP_TYPE_DEFAULT, false};
}

// When the game destroys a buffer (or a heap) it noted, its note goes: a small object of ours rides on it as private
// data (SetPrivateDataInterface), and D3D12 releases it as the buffer is destroyed. A note never outlives its buffer,
// so no lookup hands out a buffer the game has freed.
// {6C1F3A2E-8B4D-4E71-9A52-3D10E647B10C}
const GUID kGoneGuid = {0x6c1f3a2e, 0x8b4d, 0x4e71, {0x9a, 0x52, 0x3d, 0x10, 0xe6, 0x47, 0xb1, 0x0c}};
std::atomic<uint64_t> g_gone{0};  // notes dropped (the report)
struct Gone final : IUnknown {
    std::atomic<ULONG> refs{1};
    uint64_t va = 0;
    ID3D12Resource* res = nullptr;  // weak: what the note named
    ID3D12Heap* heap = nullptr;     // weak
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == __uuidof(IUnknown)) {
            *ppv = static_cast<IUnknown*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs; }
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG n = --refs;
        if (n == 0) {
            forget();
            delete this;
        }
        return n;
    }
    void forget() {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (res) {
            auto it = g_ranges.find(va);
            if (it != g_ranges.end() && it->second.resource == res) {
                g_ranges.erase(it);
                ++g_gone;
            }
        }
        if (heap)
            for (auto it = g_heapRanges.begin(); it != g_heapRanges.end();)
                if (it->second.heap == heap && !it->second.whole) {
                    it = g_heapRanges.erase(it);
                    ++g_gone;
                } else {
                    ++it;
                }
    }
};
void ride_on(ID3D12Object* o, uint64_t va, ID3D12Resource* res, ID3D12Heap* heap) {
    Gone* g = new Gone;
    g->va = va;
    g->res = res;
    g->heap = heap;
    o->SetPrivateDataInterface(kGoneGuid, g);  // holds it until the object is destroyed
    g->Release();
}

void note(HRESULT hr, void** ppv, HeapInfo heap, ID3D12Heap* placedIn = nullptr, uint64_t placedAt = 0) {
    if (FAILED(hr) || !ppv || !*ppv) return;
    ID3D12Resource* r = nullptr;
    if (FAILED(static_cast<IUnknown*>(*ppv)->QueryInterface(IID_PPV_ARGS(&r))) || !r) return;
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    if (d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        const uint64_t va = r->GetGPUVirtualAddress();
        if (va) {
            bool newHeap = false;
            const uint64_t heapSize = placedIn ? placedIn->GetDesc().SizeInBytes : 0;
            {
                std::lock_guard<std::mutex> lock(g_mutex);
                g_ranges[va] = Range{va + d.Width, r, heap.type, heap.cpuVisible};
                if (placedIn && va >= placedAt) {
                    const uint64_t base = va - placedAt;
                    if (g_heapRanges.find(base) == g_heapRanges.end()) {
                        g_heapRanges[base] = HeapRange{base + heapSize, placedIn, nullptr, false};
                        newHeap = true;
                    }
                }
            }
            ride_on(r, va, r, nullptr);
            if (newHeap) ride_on(placedIn, 0, nullptr, placedIn);
        }
    }
    r->Release();
}

template <class F>
F orig(int slot) {
    return reinterpret_cast<F>(g_orig[slot]);
}
using Dev = ID3D12Device;

HRESULT STDMETHODCALLTYPE hCommitted(Dev* d, const D3D12_HEAP_PROPERTIES* p, D3D12_HEAP_FLAGS f,
                                     const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES s,
                                     const D3D12_CLEAR_VALUE* c, REFIID id, void** ppv) {
    const HRESULT hr = orig<HRESULT(STDMETHODCALLTYPE*)(
        Dev*, const D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC*, D3D12_RESOURCE_STATES,
        const D3D12_CLEAR_VALUE*, REFIID, void**)>(g_dv.CreateCommittedResource)(d, p, f, desc, s, c, id, ppv);
    note(hr, ppv, props_of(p));
    return hr;
}
HRESULT STDMETHODCALLTYPE hPlaced(Dev* d, ID3D12Heap* h, UINT64 o, const D3D12_RESOURCE_DESC* desc,
                                  D3D12_RESOURCE_STATES s, const D3D12_CLEAR_VALUE* c, REFIID id, void** ppv) {
    const HRESULT hr =
        orig<HRESULT(STDMETHODCALLTYPE*)(Dev*, ID3D12Heap*, UINT64, const D3D12_RESOURCE_DESC*, D3D12_RESOURCE_STATES,
                                         const D3D12_CLEAR_VALUE*, REFIID, void**)>(g_dv.CreatePlacedResource)(
            d, h, o, desc, s, c, id, ppv);
    note(hr, ppv, heap_of(h), h, o);
    return hr;
}
HRESULT STDMETHODCALLTYPE hCommitted1(Dev* d, const D3D12_HEAP_PROPERTIES* p, D3D12_HEAP_FLAGS f,
                                      const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES s,
                                      const D3D12_CLEAR_VALUE* c, ID3D12ProtectedResourceSession* ps, REFIID id,
                                      void** ppv) {
    const HRESULT hr = orig<HRESULT(STDMETHODCALLTYPE*)(
        Dev*, const D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC*, D3D12_RESOURCE_STATES,
        const D3D12_CLEAR_VALUE*, ID3D12ProtectedResourceSession*, REFIID, void**)>(g_dv.CreateCommittedResource1)(
        d, p, f, desc, s, c, ps, id, ppv);
    note(hr, ppv, props_of(p));
    return hr;
}
HRESULT STDMETHODCALLTYPE hCommitted2(Dev* d, const D3D12_HEAP_PROPERTIES* p, D3D12_HEAP_FLAGS f,
                                      const D3D12_RESOURCE_DESC1* desc, D3D12_RESOURCE_STATES s,
                                      const D3D12_CLEAR_VALUE* c, ID3D12ProtectedResourceSession* ps, REFIID id,
                                      void** ppv) {
    const HRESULT hr = orig<HRESULT(STDMETHODCALLTYPE*)(
        Dev*, const D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC1*, D3D12_RESOURCE_STATES,
        const D3D12_CLEAR_VALUE*, ID3D12ProtectedResourceSession*, REFIID, void**)>(g_dv.CreateCommittedResource2)(
        d, p, f, desc, s, c, ps, id, ppv);
    note(hr, ppv, props_of(p));
    return hr;
}
HRESULT STDMETHODCALLTYPE hPlaced1(Dev* d, ID3D12Heap* h, UINT64 o, const D3D12_RESOURCE_DESC1* desc,
                                   D3D12_RESOURCE_STATES s, const D3D12_CLEAR_VALUE* c, REFIID id, void** ppv) {
    const HRESULT hr =
        orig<HRESULT(STDMETHODCALLTYPE*)(Dev*, ID3D12Heap*, UINT64, const D3D12_RESOURCE_DESC1*, D3D12_RESOURCE_STATES,
                                         const D3D12_CLEAR_VALUE*, REFIID, void**)>(g_dv.CreatePlacedResource1)(
            d, h, o, desc, s, c, id, ppv);
    note(hr, ppv, heap_of(h), h, o);
    return hr;
}
HRESULT STDMETHODCALLTYPE hCommitted3(Dev* d, const D3D12_HEAP_PROPERTIES* p, D3D12_HEAP_FLAGS f,
                                      const D3D12_RESOURCE_DESC1* desc, D3D12_BARRIER_LAYOUT l,
                                      const D3D12_CLEAR_VALUE* c, ID3D12ProtectedResourceSession* ps, UINT32 n,
                                      const DXGI_FORMAT* fm, REFIID id, void** ppv) {
    const HRESULT hr = orig<HRESULT(STDMETHODCALLTYPE*)(
        Dev*, const D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC1*, D3D12_BARRIER_LAYOUT,
        const D3D12_CLEAR_VALUE*, ID3D12ProtectedResourceSession*, UINT32, const DXGI_FORMAT*, REFIID, void**)>(
        g_dv.CreateCommittedResource3)(d, p, f, desc, l, c, ps, n, fm, id, ppv);
    note(hr, ppv, props_of(p));
    return hr;
}
HRESULT STDMETHODCALLTYPE hPlaced2(Dev* d, ID3D12Heap* h, UINT64 o, const D3D12_RESOURCE_DESC1* desc,
                                   D3D12_BARRIER_LAYOUT l, const D3D12_CLEAR_VALUE* c, UINT32 n, const DXGI_FORMAT* fm,
                                   REFIID id, void** ppv) {
    const HRESULT hr =
        orig<HRESULT(STDMETHODCALLTYPE*)(Dev*, ID3D12Heap*, UINT64, const D3D12_RESOURCE_DESC1*, D3D12_BARRIER_LAYOUT,
                                         const D3D12_CLEAR_VALUE*, UINT32, const DXGI_FORMAT*, REFIID, void**)>(
            g_dv.CreatePlacedResource2)(d, h, o, desc, l, c, n, fm, id, ppv);
    note(hr, ppv, heap_of(h), h, o);
    return hr;
}

bool patch_slot(void** vtable, int slot, void* hook, void** saved) {
    if (vtable[slot] == hook) return true;
    DWORD old = 0;
    if (!VirtualProtect(&vtable[slot], sizeof(void*), PAGE_READWRITE, &old)) return false;
    *saved = vtable[slot];
    vtable[slot] = hook;
    VirtualProtect(&vtable[slot], sizeof(void*), old, &old);
    return true;
}

}  // namespace

bool install_buffer_tracking(ID3D12Device* device) {
    if (g_installed) return true;
    // The methods a device has depend on its version (the newest ones only with the Agility runtime): each is hooked
    // where the device has it.
    auto has = [&](REFIID iid) {
        IUnknown* u = nullptr;
        if (FAILED(device->QueryInterface(iid, reinterpret_cast<void**>(&u))) || !u) return false;
        u->Release();
        return true;
    };
    f1f_dev_indices(&g_dv);
    g_device = device;
    void** vt = *reinterpret_cast<void***>(device);
    bool ok = patch_slot(vt, g_dv.CreateCommittedResource, (void*)hCommitted, &g_orig[g_dv.CreateCommittedResource]) &&
              patch_slot(vt, g_dv.CreatePlacedResource, (void*)hPlaced, &g_orig[g_dv.CreatePlacedResource]);
    if (ok && has(__uuidof(ID3D12Device4)))
        ok = patch_slot(vt, g_dv.CreateCommittedResource1, (void*)hCommitted1, &g_orig[g_dv.CreateCommittedResource1]);
    if (ok && has(__uuidof(ID3D12Device8)))
        ok =
            patch_slot(vt, g_dv.CreateCommittedResource2, (void*)hCommitted2, &g_orig[g_dv.CreateCommittedResource2]) &&
            patch_slot(vt, g_dv.CreatePlacedResource1, (void*)hPlaced1, &g_orig[g_dv.CreatePlacedResource1]);
    if (ok && has(__uuidof(ID3D12Device10)))
        ok =
            patch_slot(vt, g_dv.CreateCommittedResource3, (void*)hCommitted3, &g_orig[g_dv.CreateCommittedResource3]) &&
            patch_slot(vt, g_dv.CreatePlacedResource2, (void*)hPlaced2, &g_orig[g_dv.CreatePlacedResource2]);
    g_installed = ok;
    return ok;
}

bool find_buffer(uint64_t va, BufferAt& out) {
    ID3D12Heap* makeFor = nullptr;
    uint64_t heapBase = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_ranges.upper_bound(va);
        if (it != g_ranges.begin()) {
            --it;
            if (va < it->second.end) {
                out.resource = it->second.resource;
                out.offset = va - it->first;
                out.remaining = it->second.end - va;
                out.heap = it->second.heap;
                out.cpuVisible = it->second.cpuVisible;
                out.viaHeap = false;
                return true;
            }
        }
        auto h = g_heapRanges.upper_bound(va);
        if (h == g_heapRanges.begin()) return false;
        --h;
        if (va >= h->second.end) return false;
        if (h->second.whole) {
            const HeapInfo hi = heap_of(h->second.heap);
            out.resource = h->second.whole;
            out.offset = va - h->first;
            out.remaining = h->second.end - va;
            out.heap = hi.type;
            out.cpuVisible = hi.cpuVisible;
            out.viaHeap = true;
            return true;
        }
        if (h->second.tried || !g_device) return false;
        h->second.tried = true;
        makeFor = h->second.heap;
        heapBase = h->first;
    }
    // A buffer of ours over the whole heap (read only: a copy source), outside the lock: its creation is hooked too.
    const D3D12_HEAP_DESC hd = makeFor->GetDesc();
    if (hd.Flags & D3D12_HEAP_FLAG_DENY_BUFFERS) return false;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = hd.SizeInBytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    const HeapInfo hi = heap_of(makeFor);
    ID3D12Resource* whole = nullptr;
    if (FAILED(g_device->CreatePlacedResource(
            makeFor, 0, &rd, hi.cpuVisible ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COMMON, nullptr,
            IID_PPV_ARGS(&whole))) ||
        !whole)
        return false;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto h = g_heapRanges.find(heapBase);
        if (h != g_heapRanges.end()) h->second.whole = whole;
    }
    return find_buffer(va, out);
}

size_t tracked_buffers() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_ranges.size();
}

}  // namespace f1f
