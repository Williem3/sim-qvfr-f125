#include "recorder.h"

#include <windows.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>

#include "descriptors.h"
#include "vt_index.h"

namespace f1f {
namespace {

std::mutex g_mutex;
bool g_installed = false;
bool g_recording = false;
std::unordered_map<ID3D12GraphicsCommandList*, std::shared_ptr<ListRec>> g_open;    // Reset while recording
std::unordered_map<ID3D12GraphicsCommandList*, std::shared_ptr<ListRec>> g_closed;  // Closed, not yet submitted
std::vector<Submit> g_submits;
void (*g_after)(ID3D12CommandQueue*, size_t) = nullptr;
F1fVtIndex g_vt{};
// Original methods per vtable (the runtime may use one per list or queue type) and slot.
void** g_listVt[4] = {};
void* g_origTab[4][256] = {};
void** g_queueVt[4] = {};
void* g_origQueueTab[4] = {};
int g_listVts = 0, g_queueVts = 0;

// The list's record, or null when it isn't being recorded. One map lookup per call (milestone 1: counts first).
ListRec* rec_of(ID3D12GraphicsCommandList* list) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_open.find(list);
    return it == g_open.end() ? nullptr : it->second.get();
}

uint8_t* put(ListRec* r, Op op, size_t bytes) {
    Rec rec{op, static_cast<uint32_t>(r->arena.size())};
    r->arena.resize(r->arena.size() + ((bytes + 7) & ~size_t(7)));
    r->ops.push_back(rec);
    return r->arena.data() + rec.off;
}
template <class T>
void put_value(ListRec* r, Op op, const T& v) {
    std::memcpy(put(r, op, sizeof(T)), &v, sizeof(T));
}

template <class F>
F orig_for(const void* obj, int slot) {
    void** vt = *reinterpret_cast<void** const*>(obj);
    for (int i = 0; i < g_listVts; ++i)
        if (g_listVt[i] == vt) return reinterpret_cast<F>(g_origTab[i][slot]);
    return reinterpret_cast<F>(g_origTab[0][slot]);
}
using L = ID3D12GraphicsCommandList;

// ---- hooks (each records, then calls the runtime) ----
HRESULT STDMETHODCALLTYPE hReset(L* l, ID3D12CommandAllocator* a, ID3D12PipelineState* p) {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_open.erase(l);
        g_closed.erase(l);
        if (g_recording) {
            auto r = std::make_shared<ListRec>();
            r->list = l;
            g_open[l] = r;
            if (p) {
                Rec rec{Op::Pso, static_cast<uint32_t>(r->arena.size())};
                r->arena.resize(r->arena.size() + 8);
                std::memcpy(r->arena.data() + rec.off, &p, sizeof(p));
                r->ops.push_back(rec);
            }
        }
    }
    return orig_for<HRESULT(STDMETHODCALLTYPE*)(L*, ID3D12CommandAllocator*, ID3D12PipelineState*)>(l, g_vt.Reset)(l, a,
                                                                                                                   p);
}
HRESULT STDMETHODCALLTYPE hClose(L* l) {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_open.find(l);
        if (it != g_open.end()) {
            g_closed[l] = it->second;
            g_open.erase(it);
        }
    }
    return orig_for<HRESULT(STDMETHODCALLTYPE*)(L*)>(l, g_vt.Close)(l);
}
void STDMETHODCALLTYPE hDrawInstanced(L* l, UINT a, UINT b, UINT c, UINT d) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::Draw, PDraw{a, b, c, d});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, UINT, UINT, UINT)>(l, g_vt.DrawInstanced)(l, a, b, c, d);
}
void STDMETHODCALLTYPE hDrawIndexedInstanced(L* l, UINT a, UINT b, UINT c, INT d, UINT e) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::DrawIndexed, PDrawIdx{a, b, c, d, e});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, UINT, UINT, INT, UINT)>(l, g_vt.DrawIndexedInstanced)(l, a, b, c, d, e);
}
void STDMETHODCALLTYPE hDispatch(L* l, UINT x, UINT y, UINT z) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::Dispatch, PDraw{x, y, z, 0});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, UINT, UINT)>(l, g_vt.Dispatch)(l, x, y, z);
}
void STDMETHODCALLTYPE hCopyBufferRegion(L* l, ID3D12Resource* d, UINT64 dof, ID3D12Resource* s, UINT64 sof, UINT64 n) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::Copy, PCopyBuf{kCopyBuf, d, dof, s, sof, n});
    orig_for<void(STDMETHODCALLTYPE*)(L*, ID3D12Resource*, UINT64, ID3D12Resource*, UINT64, UINT64)>(
        l, g_vt.CopyBufferRegion)(l, d, dof, s, sof, n);
}
void STDMETHODCALLTYPE hCopyTextureRegion(L* l, const D3D12_TEXTURE_COPY_LOCATION* d, UINT x, UINT y, UINT z,
                                          const D3D12_TEXTURE_COPY_LOCATION* s, const D3D12_BOX* b) {
    if (ListRec* r = rec_of(l)) {
        PCopyTex c{};
        c.kind = kCopyTex;
        c.dst = *d;
        c.src = *s;
        c.x = x;
        c.y = y;
        c.z = z;
        c.hasBox = b ? 1u : 0u;
        if (b) c.box = *b;
        put_value(r, Op::Copy, c);
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, const D3D12_TEXTURE_COPY_LOCATION*, UINT, UINT, UINT,
                                      const D3D12_TEXTURE_COPY_LOCATION*, const D3D12_BOX*)>(l, g_vt.CopyTextureRegion)(
        l, d, x, y, z, s, b);
}
void STDMETHODCALLTYPE hCopyResource(L* l, ID3D12Resource* d, ID3D12Resource* s) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::Copy, PCopyBuf{kCopyRes, d, 0, s, 0, 0});
    orig_for<void(STDMETHODCALLTYPE*)(L*, ID3D12Resource*, ID3D12Resource*)>(l, g_vt.CopyResource)(l, d, s);
}
void STDMETHODCALLTYPE hResolveSubresource(L* l, ID3D12Resource* d, UINT ds, ID3D12Resource* s, UINT ss,
                                           DXGI_FORMAT f) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::Resolve, PResolve{d, ds, s, ss, f});
    orig_for<void(STDMETHODCALLTYPE*)(L*, ID3D12Resource*, UINT, ID3D12Resource*, UINT, DXGI_FORMAT)>(
        l, g_vt.ResolveSubresource)(l, d, ds, s, ss, f);
}
void STDMETHODCALLTYPE hIASetPrimitiveTopology(L* l, D3D12_PRIMITIVE_TOPOLOGY t) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::Topology, static_cast<uint32_t>(t));
    orig_for<void(STDMETHODCALLTYPE*)(L*, D3D12_PRIMITIVE_TOPOLOGY)>(l, g_vt.IASetPrimitiveTopology)(l, t);
}
void STDMETHODCALLTYPE hRSSetViewports(L* l, UINT n, const D3D12_VIEWPORT* v) {
    if (ListRec* r = rec_of(l)) {
        uint8_t* p = put(r, Op::Viewports, sizeof(PRects) + n * sizeof(D3D12_VIEWPORT));
        PRects h{n};
        std::memcpy(p, &h, sizeof(h));
        if (n) std::memcpy(p + sizeof(PRects), v, n * sizeof(D3D12_VIEWPORT));
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, const D3D12_VIEWPORT*)>(l, g_vt.RSSetViewports)(l, n, v);
}
void STDMETHODCALLTYPE hRSSetScissorRects(L* l, UINT n, const D3D12_RECT* v) {
    if (ListRec* r = rec_of(l)) {
        uint8_t* p = put(r, Op::Scissors, sizeof(PRects) + n * sizeof(D3D12_RECT));
        PRects h{n};
        std::memcpy(p, &h, sizeof(h));
        if (n) std::memcpy(p + sizeof(PRects), v, n * sizeof(D3D12_RECT));
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, const D3D12_RECT*)>(l, g_vt.RSSetScissorRects)(l, n, v);
}
void STDMETHODCALLTYPE hOMSetBlendFactor(L* l, const FLOAT f[4]) {
    if (ListRec* r = rec_of(l)) {
        float v[4] = {f ? f[0] : 1.f, f ? f[1] : 1.f, f ? f[2] : 1.f, f ? f[3] : 1.f};
        std::memcpy(put(r, Op::Blend, sizeof(v)), v, sizeof(v));
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, const FLOAT*)>(l, g_vt.OMSetBlendFactor)(l, f);
}
void STDMETHODCALLTYPE hOMSetStencilRef(L* l, UINT s) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::Stencil, static_cast<uint32_t>(s));
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT)>(l, g_vt.OMSetStencilRef)(l, s);
}
void STDMETHODCALLTYPE hSetPipelineState(L* l, ID3D12PipelineState* p) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::Pso, p);
    orig_for<void(STDMETHODCALLTYPE*)(L*, ID3D12PipelineState*)>(l, g_vt.SetPipelineState)(l, p);
}
void STDMETHODCALLTYPE hResourceBarrier(L* l, UINT n, const D3D12_RESOURCE_BARRIER* b) {
    if (ListRec* r = rec_of(l)) {
        uint8_t* p = put(r, Op::Barrier, 8 + n * sizeof(D3D12_RESOURCE_BARRIER));
        PBarriers h{n};
        std::memcpy(p, &h, sizeof(h));
        if (n) std::memcpy(p + 8, b, n * sizeof(D3D12_RESOURCE_BARRIER));
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, const D3D12_RESOURCE_BARRIER*)>(l, g_vt.ResourceBarrier)(l, n, b);
}
void STDMETHODCALLTYPE hExecuteBundle(L* l, ID3D12GraphicsCommandList* b) {
    if (ListRec* r = rec_of(l)) put(r, Op::Bundle, 0);
    orig_for<void(STDMETHODCALLTYPE*)(L*, ID3D12GraphicsCommandList*)>(l, g_vt.ExecuteBundle)(l, b);
}
void STDMETHODCALLTYPE hSetDescriptorHeaps(L* l, UINT n, ID3D12DescriptorHeap* const* h) {
    if (ListRec* r = rec_of(l)) {
        uint8_t* p = put(r, Op::Heaps, sizeof(PHeaps) + n * sizeof(void*));
        PHeaps hd{n};
        std::memcpy(p, &hd, sizeof(hd));
        if (n) std::memcpy(p + sizeof(PHeaps), h, n * sizeof(void*));
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, ID3D12DescriptorHeap* const*)>(l, g_vt.SetDescriptorHeaps)(l, n, h);
}
void STDMETHODCALLTYPE hSetComputeRootSignature(L* l, ID3D12RootSignature* s) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::RootSigC, s);
    orig_for<void(STDMETHODCALLTYPE*)(L*, ID3D12RootSignature*)>(l, g_vt.SetComputeRootSignature)(l, s);
}
void STDMETHODCALLTYPE hSetGraphicsRootSignature(L* l, ID3D12RootSignature* s) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::RootSigG, s);
    orig_for<void(STDMETHODCALLTYPE*)(L*, ID3D12RootSignature*)>(l, g_vt.SetGraphicsRootSignature)(l, s);
}
void STDMETHODCALLTYPE hSetComputeRootDescriptorTable(L* l, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE h) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::TableC, PTable{i, h.ptr});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE)>(l, g_vt.SetComputeRootDescriptorTable)(
        l, i, h);
}
void STDMETHODCALLTYPE hSetGraphicsRootDescriptorTable(L* l, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE h) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::TableG, PTable{i, h.ptr});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE)>(l, g_vt.SetGraphicsRootDescriptorTable)(
        l, i, h);
}
void STDMETHODCALLTYPE hSetGraphicsRoot32BitConstant(L* l, UINT i, UINT v, UINT d) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::Const1G, PConst1{i, v, d});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, UINT, UINT)>(l, g_vt.SetGraphicsRoot32BitConstant)(l, i, v, d);
}
void STDMETHODCALLTYPE hSetGraphicsRoot32BitConstants(L* l, UINT i, UINT n, const void* v, UINT d) {
    if (ListRec* r = rec_of(l)) {
        uint8_t* p = put(r, Op::ConstNG, sizeof(PConstN) + n * 4);
        PConstN h{i, n, d};
        std::memcpy(p, &h, sizeof(h));
        if (n) std::memcpy(p + sizeof(PConstN), v, n * 4);
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, UINT, const void*, UINT)>(l, g_vt.SetGraphicsRoot32BitConstants)(
        l, i, n, v, d);
}
void STDMETHODCALLTYPE hSetComputeRootConstantBufferView(L* l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::CbvC, PAddr{i, a});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, D3D12_GPU_VIRTUAL_ADDRESS)>(l, g_vt.SetComputeRootConstantBufferView)(
        l, i, a);
}
void STDMETHODCALLTYPE hSetGraphicsRootConstantBufferView(L* l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::CbvG, PAddr{i, a});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, D3D12_GPU_VIRTUAL_ADDRESS)>(l, g_vt.SetGraphicsRootConstantBufferView)(
        l, i, a);
}
void STDMETHODCALLTYPE hSetGraphicsRootShaderResourceView(L* l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::SrvG, PAddr{i, a});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, D3D12_GPU_VIRTUAL_ADDRESS)>(l, g_vt.SetGraphicsRootShaderResourceView)(
        l, i, a);
}
void STDMETHODCALLTYPE hSetGraphicsRootUnorderedAccessView(L* l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::UavG, PAddr{i, a});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, D3D12_GPU_VIRTUAL_ADDRESS)>(l, g_vt.SetGraphicsRootUnorderedAccessView)(
        l, i, a);
}
void STDMETHODCALLTYPE hIASetIndexBuffer(L* l, const D3D12_INDEX_BUFFER_VIEW* v) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::Ib, PIb{v ? 1u : 0u, v ? *v : D3D12_INDEX_BUFFER_VIEW{}});
    orig_for<void(STDMETHODCALLTYPE*)(L*, const D3D12_INDEX_BUFFER_VIEW*)>(l, g_vt.IASetIndexBuffer)(l, v);
}
void STDMETHODCALLTYPE hIASetVertexBuffers(L* l, UINT s, UINT n, const D3D12_VERTEX_BUFFER_VIEW* v) {
    if (ListRec* r = rec_of(l)) {
        const UINT k = v ? n : 0;
        uint8_t* p = put(r, Op::Vb, sizeof(PVb) + k * sizeof(D3D12_VERTEX_BUFFER_VIEW));
        PVb h{s, n};
        std::memcpy(p, &h, sizeof(h));
        if (k) std::memcpy(p + sizeof(PVb), v, k * sizeof(D3D12_VERTEX_BUFFER_VIEW));
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, UINT, const D3D12_VERTEX_BUFFER_VIEW*)>(l, g_vt.IASetVertexBuffers)(
        l, s, n, v);
}
void STDMETHODCALLTYPE hOMSetRenderTargets(L* l, UINT n, const D3D12_CPU_DESCRIPTOR_HANDLE* rt, BOOL single,
                                           const D3D12_CPU_DESCRIPTOR_HANDLE* ds) {
    if (ListRec* r = rec_of(l)) {
        const UINT k = rt ? (single ? (n ? 1u : 0u) : n) : 0;
        uint8_t* p = put(r, Op::Om, sizeof(POm) + k * sizeof(D3D12_CPU_DESCRIPTOR_HANDLE));
        POm h{n, single ? 1u : 0u, ds ? 1u : 0u, ds ? *ds : D3D12_CPU_DESCRIPTOR_HANDLE{}};
        std::memcpy(p, &h, sizeof(h));
        if (k) std::memcpy(p + sizeof(POm), rt, k * sizeof(D3D12_CPU_DESCRIPTOR_HANDLE));
        // what the handles name now (the game rewrites its RTV/DSV slots all through the frame)
        const UINT cnt = rt ? n : 0;
        const uint32_t inc = rtv_increment();
        uint8_t* q = put(r, Op::OmViews, sizeof(POmViews) + (cnt + (ds ? 1 : 0)) * sizeof(ViewSnap));
        const POmViews hv{cnt, ds ? 1u : 0u};
        std::memcpy(q, &hv, sizeof(hv));
        ViewSnap* vs = reinterpret_cast<ViewSnap*>(q + sizeof(POmViews));
        for (UINT i = 0; i < cnt; ++i) {
            ViewSnap s{};
            view_snapshot(single ? rt[0].ptr + uint64_t(i) * inc : rt[i].ptr, s);
            std::memcpy(vs + i, &s, sizeof(s));
        }
        if (ds) {
            ViewSnap s{};
            view_snapshot(ds->ptr, s);
            std::memcpy(vs + cnt, &s, sizeof(s));
        }
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL,
                                      const D3D12_CPU_DESCRIPTOR_HANDLE*)>(l, g_vt.OMSetRenderTargets)(l, n, rt, single,
                                                                                                       ds);
}
void STDMETHODCALLTYPE hClearDepthStencilView(L* l, D3D12_CPU_DESCRIPTOR_HANDLE h, D3D12_CLEAR_FLAGS f, FLOAT d,
                                              UINT8 s, UINT n, const D3D12_RECT* rc) {
    if (ListRec* r = rec_of(l)) {
        put_value(r, Op::ClearDsv, PClearDsv{h, static_cast<uint32_t>(f), d, s});
        ViewSnap v{};
        view_snapshot(h.ptr, v);
        put_value(r, Op::ClearView, v);
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, FLOAT, UINT8, UINT,
                                      const D3D12_RECT*)>(l, g_vt.ClearDepthStencilView)(l, h, f, d, s, n, rc);
}
void STDMETHODCALLTYPE hClearRenderTargetView(L* l, D3D12_CPU_DESCRIPTOR_HANDLE h, const FLOAT c[4], UINT n,
                                              const D3D12_RECT* rc) {
    if (ListRec* r = rec_of(l)) {
        put_value(r, Op::ClearRtv, PClearRtv{h, {c[0], c[1], c[2], c[3]}});
        ViewSnap v{};
        view_snapshot(h.ptr, v);
        put_value(r, Op::ClearView, v);
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, D3D12_CPU_DESCRIPTOR_HANDLE, const FLOAT*, UINT, const D3D12_RECT*)>(
        l, g_vt.ClearRenderTargetView)(l, h, c, n, rc);
}
void STDMETHODCALLTYPE hExecuteIndirect(L* l, ID3D12CommandSignature* s, UINT m, ID3D12Resource* a, UINT64 ao,
                                        ID3D12Resource* c, UINT64 co) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::Indirect, PIndirect{s, m, a, ao, c, co});
    orig_for<void(STDMETHODCALLTYPE*)(L*, ID3D12CommandSignature*, UINT, ID3D12Resource*, UINT64, ID3D12Resource*,
                                      UINT64)>(l, g_vt.ExecuteIndirect)(l, s, m, a, ao, c, co);
}

void STDMETHODCALLTYPE hSetComputeRoot32BitConstant(L* l, UINT i, UINT v, UINT d) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::Const1C, PConst1{i, v, d});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, UINT, UINT)>(l, g_vt.SetComputeRoot32BitConstant)(l, i, v, d);
}
void STDMETHODCALLTYPE hSetComputeRoot32BitConstants(L* l, UINT i, UINT n, const void* v, UINT d) {
    if (ListRec* r = rec_of(l)) {
        uint8_t* p = put(r, Op::ConstNC, sizeof(PConstN) + n * 4);
        PConstN h{i, n, d};
        std::memcpy(p, &h, sizeof(h));
        if (n) std::memcpy(p + sizeof(PConstN), v, n * 4);
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, UINT, const void*, UINT)>(l, g_vt.SetComputeRoot32BitConstants)(l, i, n,
                                                                                                                v, d);
}
void STDMETHODCALLTYPE hSetComputeRootShaderResourceView(L* l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::SrvC, PAddr{i, a});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, D3D12_GPU_VIRTUAL_ADDRESS)>(l, g_vt.SetComputeRootShaderResourceView)(
        l, i, a);
}
void STDMETHODCALLTYPE hSetComputeRootUnorderedAccessView(L* l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::UavC, PAddr{i, a});
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, D3D12_GPU_VIRTUAL_ADDRESS)>(l, g_vt.SetComputeRootUnorderedAccessView)(
        l, i, a);
}
void STDMETHODCALLTYPE hClearUavUint(L* l, D3D12_GPU_DESCRIPTOR_HANDLE g, D3D12_CPU_DESCRIPTOR_HANDLE c,
                                     ID3D12Resource* res, const UINT* v, UINT n, const D3D12_RECT* rc) {
    if (ListRec* r = rec_of(l)) {
        put_value(r, Op::ClearUavU, PClearUav{g.ptr, c.ptr, res, {v[0], v[1], v[2], v[3]}});
        ResView rv{};
        res_view_at(c.ptr, rv);
        put_value(r, Op::UavView, rv);
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource*,
                                      const UINT*, UINT, const D3D12_RECT*)>(l, g_vt.ClearUnorderedAccessViewUint)(
        l, g, c, res, v, n, rc);
}
void STDMETHODCALLTYPE hClearUavFloat(L* l, D3D12_GPU_DESCRIPTOR_HANDLE g, D3D12_CPU_DESCRIPTOR_HANDLE c,
                                      ID3D12Resource* res, const FLOAT* v, UINT n, const D3D12_RECT* rc) {
    if (ListRec* r = rec_of(l)) {
        PClearUav p{g.ptr, c.ptr, res, {}};
        std::memcpy(p.v, v, 16);
        put_value(r, Op::ClearUavF, p);
        ResView rv{};
        res_view_at(c.ptr, rv);
        put_value(r, Op::UavView, rv);
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource*,
                                      const FLOAT*, UINT, const D3D12_RECT*)>(l, g_vt.ClearUnorderedAccessViewFloat)(
        l, g, c, res, v, n, rc);
}
void STDMETHODCALLTYPE hClearState(L* l, ID3D12PipelineState* p) {
    if (ListRec* r = rec_of(l)) put_value(r, Op::ClearState, p);
    orig_for<void(STDMETHODCALLTYPE*)(L*, ID3D12PipelineState*)>(l, g_vt.ClearState)(l, p);
}
void STDMETHODCALLTYPE hWriteBufferImmediate(L* l, UINT n, const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER* prm,
                                             const D3D12_WRITEBUFFERIMMEDIATE_MODE* modes) {
    if (ListRec* r = rec_of(l)) {
        uint8_t* p = put(r, Op::WriteImm, 8 + n * sizeof(*prm) + n * 4);
        PWriteImm h{n};
        std::memcpy(p, &h, sizeof(h));
        if (n) std::memcpy(p + 8, prm, n * sizeof(*prm));
        for (UINT i = 0; i < n; ++i) {
            const uint32_t m = modes ? static_cast<uint32_t>(modes[i]) : 0u;
            std::memcpy(p + 8 + n * sizeof(*prm) + i * 4, &m, 4);
        }
    }
    orig_for<void(STDMETHODCALLTYPE*)(L*, UINT, const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER*,
                                      const D3D12_WRITEBUFFERIMMEDIATE_MODE*)>(l, g_vt.WriteBufferImmediate)(l, n, prm,
                                                                                                             modes);
}

void STDMETHODCALLTYPE hQueueExecute(ID3D12CommandQueue* q, UINT n, ID3D12CommandList* const* lists) {
    size_t pushed = ~size_t(0);
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        Submit sub;
        sub.queue = q;
        for (UINT i = 0; i < n; ++i) {
            ID3D12GraphicsCommandList* gl = nullptr;
            // (the runtime's list objects implement ID3D12GraphicsCommandList; a plain cast is what the vtable is)
            gl = static_cast<ID3D12GraphicsCommandList*>(lists[i]);
            auto it = g_closed.find(gl);
            if (it != g_closed.end()) sub.lists.push_back(it->second);
        }
        if (!sub.lists.empty()) {
            g_submits.push_back(std::move(sub));
            pushed = g_submits.size() - 1;
        }
    }
    void** qv = *reinterpret_cast<void***>(q);
    void* o = g_origQueueTab[0];
    for (int i = 0; i < g_queueVts; ++i)
        if (g_queueVt[i] == qv) o = g_origQueueTab[i];
    reinterpret_cast<void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*)>(o)(q, n, lists);
    if (g_after && pushed != ~size_t(0)) g_after(q, pushed);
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

const char* op_name(Op op) {
    static const char* const names[] = {"RootSigG",   "RootSigC", "Pso",      "Heaps",       "TableG",    "TableC",
                                        "Const1G",    "ConstNG",  "CbvG",     "CbvC",        "SrvG",      "UavG",
                                        "Topology",   "Ib",       "Vb",       "Viewports",   "Scissors",  "Stencil",
                                        "Blend",      "Om",       "Draw",     "DrawIndexed", "Indirect",  "Dispatch",
                                        "Barrier",    "ClearRtv", "ClearDsv", "Copy",        "Resolve",   "Bundle",
                                        "Const1C",    "ConstNC",  "SrvC",     "UavC",        "ClearUavU", "ClearUavF",
                                        "ClearState", "WriteImm", "OmViews",  "ClearView",   "UavView"};
    return static_cast<size_t>(op) < sizeof(names) / sizeof(names[0]) ? names[static_cast<size_t>(op)] : "?";
}

bool install(ID3D12Device* device) {
    if (g_installed) return true;
    f1f_vt_indices(&g_vt);

    bool ok = true;
    const D3D12_COMMAND_LIST_TYPE types[] = {D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE,
                                             D3D12_COMMAND_LIST_TYPE_COPY};
    for (D3D12_COMMAND_LIST_TYPE type : types) {
        ID3D12CommandAllocator* alloc = nullptr;
        ID3D12GraphicsCommandList* list = nullptr;
        ID3D12CommandQueue* queue = nullptr;
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = type;
        const bool made = SUCCEEDED(device->CreateCommandAllocator(type, IID_PPV_ARGS(&alloc))) &&
                          SUCCEEDED(device->CreateCommandList(0, type, alloc, nullptr, IID_PPV_ARGS(&list))) &&
                          SUCCEEDED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));
        if (!made && type == D3D12_COMMAND_LIST_TYPE_DIRECT) ok = false;
        if (made) {
            void** vt = *reinterpret_cast<void***>(list);
            bool known = false;
            for (int i = 0; i < g_listVts; ++i) known = known || g_listVt[i] == vt;
            struct Slot {
                int slot;
                void* hook;
            };
            const Slot slots[] = {
                {g_vt.Reset, (void*)hReset},
                {g_vt.Close, (void*)hClose},
                {g_vt.DrawInstanced, (void*)hDrawInstanced},
                {g_vt.DrawIndexedInstanced, (void*)hDrawIndexedInstanced},
                {g_vt.Dispatch, (void*)hDispatch},
                {g_vt.CopyBufferRegion, (void*)hCopyBufferRegion},
                {g_vt.CopyTextureRegion, (void*)hCopyTextureRegion},
                {g_vt.CopyResource, (void*)hCopyResource},
                {g_vt.ResolveSubresource, (void*)hResolveSubresource},
                {g_vt.IASetPrimitiveTopology, (void*)hIASetPrimitiveTopology},
                {g_vt.RSSetViewports, (void*)hRSSetViewports},
                {g_vt.RSSetScissorRects, (void*)hRSSetScissorRects},
                {g_vt.OMSetBlendFactor, (void*)hOMSetBlendFactor},
                {g_vt.OMSetStencilRef, (void*)hOMSetStencilRef},
                {g_vt.SetPipelineState, (void*)hSetPipelineState},
                {g_vt.ResourceBarrier, (void*)hResourceBarrier},
                {g_vt.ExecuteBundle, (void*)hExecuteBundle},
                {g_vt.SetDescriptorHeaps, (void*)hSetDescriptorHeaps},
                {g_vt.SetComputeRootSignature, (void*)hSetComputeRootSignature},
                {g_vt.SetGraphicsRootSignature, (void*)hSetGraphicsRootSignature},
                {g_vt.SetComputeRootDescriptorTable, (void*)hSetComputeRootDescriptorTable},
                {g_vt.SetGraphicsRootDescriptorTable, (void*)hSetGraphicsRootDescriptorTable},
                {g_vt.SetGraphicsRoot32BitConstant, (void*)hSetGraphicsRoot32BitConstant},
                {g_vt.SetGraphicsRoot32BitConstants, (void*)hSetGraphicsRoot32BitConstants},
                {g_vt.SetComputeRootConstantBufferView, (void*)hSetComputeRootConstantBufferView},
                {g_vt.SetGraphicsRootConstantBufferView, (void*)hSetGraphicsRootConstantBufferView},
                {g_vt.SetGraphicsRootShaderResourceView, (void*)hSetGraphicsRootShaderResourceView},
                {g_vt.SetGraphicsRootUnorderedAccessView, (void*)hSetGraphicsRootUnorderedAccessView},
                {g_vt.IASetIndexBuffer, (void*)hIASetIndexBuffer},
                {g_vt.IASetVertexBuffers, (void*)hIASetVertexBuffers},
                {g_vt.OMSetRenderTargets, (void*)hOMSetRenderTargets},
                {g_vt.ClearDepthStencilView, (void*)hClearDepthStencilView},
                {g_vt.ClearRenderTargetView, (void*)hClearRenderTargetView},
                {g_vt.ExecuteIndirect, (void*)hExecuteIndirect},
                {g_vt.SetComputeRoot32BitConstant, (void*)hSetComputeRoot32BitConstant},
                {g_vt.SetComputeRoot32BitConstants, (void*)hSetComputeRoot32BitConstants},
                {g_vt.SetComputeRootShaderResourceView, (void*)hSetComputeRootShaderResourceView},
                {g_vt.SetComputeRootUnorderedAccessView, (void*)hSetComputeRootUnorderedAccessView},
                {g_vt.ClearUnorderedAccessViewUint, (void*)hClearUavUint},
                {g_vt.ClearUnorderedAccessViewFloat, (void*)hClearUavFloat},
                {g_vt.ClearState, (void*)hClearState},
                {g_vt.WriteBufferImmediate, (void*)hWriteBufferImmediate},
            };
            if (!known && g_listVts < 4) {
                const int t = g_listVts++;
                g_listVt[t] = vt;
                for (const Slot& s : slots)
                    ok = ok && s.slot > 0 && s.slot < 256 && patch_slot(vt, s.slot, s.hook, &g_origTab[t][s.slot]);
            }
            void** qvt = *reinterpret_cast<void***>(queue);
            bool qknown = false;
            for (int i = 0; i < g_queueVts; ++i) qknown = qknown || g_queueVt[i] == qvt;
            if (!qknown && g_queueVts < 4) {
                const int t = g_queueVts++;
                g_queueVt[t] = qvt;
                ok = ok && patch_slot(qvt, g_vt.QueueExecuteCommandLists, (void*)hQueueExecute, &g_origQueueTab[t]);
            }
            list->Close();
        }
        if (list) list->Release();
        if (alloc) alloc->Release();
        if (queue) queue->Release();
    }
    {
        char b[96];
        std::snprintf(b, sizeof(b), "f1focus: %d list vtable(s), %d queue vtable(s)", g_listVts, g_queueVts);
        OutputDebugStringA(b);
    }
    g_installed = ok;
    return ok;
}

void set_after_submit(void (*fn)(ID3D12CommandQueue*, size_t)) {
    g_after = fn;
}

void set_recording(bool on) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_recording = on;
}
const std::vector<Submit>& submits() {
    return g_submits;
}
void clear() {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_submits.clear();
    g_closed.clear();
}

void write_report(const char* path) {
    FILE* f = nullptr;
    if (fopen_s(&f, path, "w") != 0 || !f) return;
    size_t totals[static_cast<size_t>(Op::Count)] = {};
    size_t lists = 0;
    std::fprintf(f, "# passes: submit list | viewport WxH | draws (indexed+plain+indirect) | dispatches\n");
    for (size_t s = 0; s < g_submits.size(); ++s) {
        for (const auto& lr : g_submits[s].lists) {
            ++lists;
            uint32_t vw = 0, vh = 0, draws = 0, disp = 0;
            bool open = false;
            auto flush = [&] {
                if (open && (draws || disp))
                    std::fprintf(f, "pass s%zu %p | %ux%u | %u | %u\n", s, (void*)lr->list, vw, vh, draws, disp);
                draws = disp = 0;
            };
            for (const Rec& r : lr->ops) {
                ++totals[static_cast<size_t>(r.op)];
                switch (r.op) {
                    case Op::Om:
                        flush();
                        open = true;
                        break;
                    case Op::Viewports: {
                        const PRects& h = lr->at<PRects>(r);
                        if (h.count) {
                            D3D12_VIEWPORT v;
                            std::memcpy(&v, lr->arena.data() + r.off + sizeof(PRects), sizeof(v));
                            vw = static_cast<uint32_t>(v.Width);
                            vh = static_cast<uint32_t>(v.Height);
                        }
                        break;
                    }
                    case Op::Draw:
                    case Op::DrawIndexed:
                    case Op::Indirect:
                        ++draws;
                        open = true;
                        break;
                    case Op::Dispatch:
                        ++disp;
                        open = true;
                        break;
                    default:
                        break;
                }
            }
            flush();
        }
    }
    std::fprintf(f, "# vtables: %d list, %d queue\n", g_listVts, g_queueVts);
    std::fprintf(f, "# totals over %zu submits, %zu lists\n", g_submits.size(), lists);
    for (size_t i = 0; i < static_cast<size_t>(Op::Count); ++i)
        std::fprintf(f, "total %s %zu\n", op_name(static_cast<Op>(i)), totals[i]);
    std::fclose(f);
}

}  // namespace f1f
