// Milestone 4 (lab): replay one eye's whole chain (G-buffer, shadows, lighting, post) into SHADOW copies of every
// resource the chain writes. The game's resources are only read; every write of the replay lands in a shadow:
//  - render/depth targets, UAV clears, copies, resolves and buffer writes are pointed at shadows;
//  - the mirror descriptor heap names the shadows wherever the game's heap names a shadowed resource;
//  - root buffer addresses inside shadowed buffers are moved to the shadow;
//  - with zoom > 1 the eye's g_scene blocks are replaced by narrowed copies (scene.h).
// zoom 1 must reproduce the game's eye image; zoom 2 gives the focus image.
#include <windows.h>
#include <smmintrin.h>

#include <d3d12.h>
#include <share.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <atomic>
#include <unordered_map>
#include <set>
#include <string>
#include <vector>

#include "buffers.h"
#include "camera.h"
#include "descriptors.h"
#include "focus_mod.h"
#include "recorder.h"
#include "scene.h"
#include "shaders.h"

namespace f1f {
namespace {

FILE* g_log = nullptr;
FocusTest g_test;        // the mod's test switches (set before focus_begin)
bool g_quiet = false;    // the live chain: no per-frame lines
bool g_gpuRead = false;  // lab: constant blocks by GPU copies only (to compare)
// Each eye's projection as its camera was found (for the fixation read): NDC = (xs tanX + ax, ys tanY + ay).
struct EyeAxis {
    float ax = 0, ay = 0, xs = 0, ys = 0;
    bool ok = false;
};
EyeAxis g_axis[2];
// The last camera search's matches (0: this run drew the whole eye, not its focus view: not handed on).
uint32_t g_camHits = 0;
// This run's vertical zoom (0: as the horizontal one; the lab's runs)
float g_zoomY = 0;
void L(const char* fmt, ...) {
    if (!g_log || g_quiet) return;
    va_list a;
    va_start(a, fmt);
    std::vfprintf(g_log, fmt, a);
    va_end(a);
    std::fputc('\n', g_log);
    std::fflush(g_log);
}

// The crash trail: a small file mapped into memory that names, at every step, where the focus views' work is (and
// the replay's list and op). A mapped file's pages reach the disk even when the process dies, so the next launch logs
// where the last one ended: in which step of ours, or outside our work (after which step).
struct Trail {
    char magic[8];
    uint32_t frame;     // the focus views' frame
    uint32_t inside;    // 1: in our work now; 0: outside it
    uint64_t crumb;     // the replay's list, op and op type (see crumb)
    int64_t qpc;        // when the step began
    int32_t removed;    // the device's removed reason once it was seen (0: never)
    char stage[60];     // the step
    char lastDone[60];  // the last step finished before leaving our work
};
Trail* g_trail = nullptr;
uint32_t g_trailFrame = 0;
void trail_copy(char (&dst)[60], const char* s) {
    size_t i = 0;
    for (; s && s[i] && i + 1 < sizeof(dst); ++i) dst[i] = s[i];
    dst[i] = 0;
}
void trail(const char* stage) {
    Trail* t = g_trail;
    if (!t) return;
    LARGE_INTEGER q;
    QueryPerformanceCounter(&q);
    t->frame = g_trailFrame;
    t->qpc = q.QuadPart;
    trail_copy(t->stage, stage);
}
// Our work's entry points (on the game's threads) nest: the trail is inside while any of them runs.
struct TrailScope {
    explicit TrailScope(const char* s) {
        if (!g_trail) return;
        ++g_trail->inside;
        trail(s);
    }
    ~TrailScope() {
        Trail* t = g_trail;
        if (!t || !t->inside) return;
        if (--t->inside == 0) trail_copy(t->lastDone, t->stage);
    }
};
void trail_open(const std::string& logPath) {
    const std::string path = logPath + ".trail";
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return;
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READWRITE, 0, 4096, nullptr);
    CloseHandle(f);  // the mapping keeps the file
    if (!m) return;
    Trail* t = static_cast<Trail*>(MapViewOfFile(m, FILE_MAP_ALL_ACCESS, 0, 0, 4096));
    CloseHandle(m);  // the view keeps the mapping
    if (!t) return;
    if (std::memcmp(t->magic, "F1FTRAIL", 8) == 0) {
        t->stage[59] = t->lastDone[59] = 0;
        if (t->inside)
            L("trail: the last launch ended inside the focus views' work: frame %u, step '%s', replay list %u op %u "
              "(%s)%s",
              t->frame, t->stage, unsigned(t->crumb >> 40), unsigned((t->crumb >> 8) & 0xffffffffu),
              op_name(static_cast<Op>(uint8_t(t->crumb & 0xff))), t->removed ? "; the device had been removed" : "");
        else
            L("trail: the last launch ended outside the focus views' work: frame %u, after step '%s'%s", t->frame,
              t->lastDone, t->removed ? "; the device had been removed" : "");
        if (t->removed) L("trail: the device's removed reason then: 0x%08X", unsigned(t->removed));
    }
    std::memset(t, 0, sizeof(Trail));
    std::memcpy(t->magic, "F1FTRAIL", 8);
    g_trail = t;
}

ID3D12Resource* make_buffer(ID3D12Device* d, D3D12_HEAP_TYPE t, uint64_t size, D3D12_RESOURCE_STATES s) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = t;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = size;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* r = nullptr;
    d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, s, nullptr, IID_PPV_ARGS(&r));
    return r;
}

void debug_messages(ID3D12Device* d, const char* when) {
    ID3D12InfoQueue* q = nullptr;
    if (FAILED(d->QueryInterface(IID_PPV_ARGS(&q))) || !q) {
        L("  (%s: no debug layer)", when);
        return;
    }
    const UINT64 n = q->GetNumStoredMessages();
    uint32_t shown = 0;
    std::map<std::string, uint32_t> seen;
    for (UINT64 i = 0; i < n; ++i) {
        SIZE_T len = 0;
        q->GetMessage(i, nullptr, &len);
        std::vector<uint8_t> buf(len);
        auto* m = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
        if (FAILED(q->GetMessage(i, m, &len))) continue;
        if (m->Severity > D3D12_MESSAGE_SEVERITY_WARNING) continue;
        std::string s(m->pDescription, m->DescriptionByteLength ? m->DescriptionByteLength - 1 : 0);
        if (++seen[s.substr(0, 120)] > 1) continue;
        if (shown++ < 40)
            L("  [d3d12 %s] %s", m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR ? "error" : "warning", s.c_str());
    }
    L("  (%s: %llu debug messages, %zu kinds)", when, (unsigned long long)n, seen.size());
    q->ClearStoredMessages();
    q->Release();
}

struct Exec {
    ID3D12Device* d;
    ID3D12CommandQueue* q = nullptr;
    ID3D12CommandAllocator* a = nullptr;
    ID3D12GraphicsCommandList* l = nullptr;
    ID3D12Fence* f = nullptr;
    uint64_t v = 0;
    // `on`: another queue than our own (the game's, for what reads the game's resources)
    bool submit(const char* what, ID3D12CommandQueue* on = nullptr) {
        if (!on) on = q;
        ID3D12CommandList* ls[] = {l};
        on->ExecuteCommandLists(1, ls);
        on->Signal(f, ++v);
        HANDLE ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
        f->SetEventOnCompletion(v, ev);
        const DWORD w = WaitForSingleObject(ev, 30000);
        CloseHandle(ev);
        const HRESULT rr = d->GetDeviceRemovedReason();
        if (w != WAIT_OBJECT_0 || rr != S_OK)
            L("  %s: %s, device %08lx", what, w == WAIT_OBJECT_0 ? "done" : "TIMEOUT", (unsigned long)rr);
        a->Reset();
        l->Reset(a, nullptr);
        return w == WAIT_OBJECT_0 && rr == S_OK;
    }
    explicit Exec(ID3D12Device* dev) : d(dev) {
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        d->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
        d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a));
        d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a, nullptr, IID_PPV_ARGS(&l));
        d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f));
    }
    bool run(const char* what) {
        if (FAILED(l->Close())) {
            L("  %s: list Close failed", what);
            a->Reset();
            l->Reset(a, nullptr);
            return false;
        }
        ID3D12CommandList* ls[] = {l};
        LARGE_INTEGER t0, t1, fq;
        QueryPerformanceCounter(&t0);
        q->ExecuteCommandLists(1, ls);
        q->Signal(f, ++v);
        HANDLE ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
        f->SetEventOnCompletion(v, ev);
        const DWORD w = WaitForSingleObject(ev, 30000);
        CloseHandle(ev);
        QueryPerformanceCounter(&t1);
        QueryPerformanceFrequency(&fq);
        const HRESULT rr = d->GetDeviceRemovedReason();
        L("  %s: %s, %.1f ms, device %08lx", what, w == WAIT_OBJECT_0 ? "done" : "TIMEOUT",
          1000.0 * double(t1.QuadPart - t0.QuadPart) / double(fq.QuadPart), (unsigned long)rr);
        debug_messages(d, what);
        a->Reset();
        l->Reset(a, nullptr);
        return w == WAIT_OBJECT_0 && rr == S_OK;
    }
};

// ---- focus views of another size than the game's eye ----
// Every texture whose size is the eye's (or a halving of it) is made at `s` of that; viewports, scissors, dispatch
// counts and the size constants in root constants and constant buffers follow. Sizes are matched as values the game
// uses (the eye's width/height divided by 1, 2, 4, ...; rounded either way).
struct SizeMap {
    bool on = false;
    float s = 1;
    std::map<uint32_t, uint32_t> w, h;  // a size the game uses -> ours
};
SizeMap g_sz;
std::map<std::string, uint32_t> g_szHits;  // what was changed (the report)
float g_szMinFloat = 64;
std::vector<uint32_t> g_szTab;  // every value below 65536 -> ours (0: not a size); one look-up per word

void size_map_init(uint32_t W, uint32_t H, float s) {
    g_sz = SizeMap{};
    if (s > 0.999f && s < 1.001f) return;
    g_sz.on = true;
    g_sz.s = s;
    for (int k = 0; k < 9; ++k) {
        const double fw = double(W) / double(1u << k), fh = double(H) / double(1u << k);
        for (uint32_t v : {uint32_t(std::floor(fw)), uint32_t(std::ceil(fw))})
            if (v >= 8) g_sz.w[v] = (std::max)(1u, uint32_t(std::lround(double(v) * s)));
        for (uint32_t v : {uint32_t(std::floor(fh)), uint32_t(std::ceil(fh))})
            if (v >= 8) g_sz.h[v] = (std::max)(1u, uint32_t(std::lround(double(v) * s)));
    }
    g_szTab.assign(65536, 0);
    for (const auto& kv : g_sz.h)
        if (kv.first < 65536) g_szTab[kv.first] = kv.second;
    for (const auto& kv : g_sz.w)
        if (kv.first < 65536) g_szTab[kv.first] = kv.second;  // as sz_any: width first
}
uint32_t sz_w(uint32_t v) {
    auto it = g_sz.w.find(v);
    return it == g_sz.w.end() ? v : it->second;
}
uint32_t sz_h(uint32_t v) {
    auto it = g_sz.h.find(v);
    return it == g_sz.h.end() ? v : it->second;
}
bool sz_is(uint32_t v) {
    return v < g_szTab.size() && g_szTab[v] != 0;
}
uint32_t sz_any(uint32_t v) {
    return v < g_szTab.size() && g_szTab[v] ? g_szTab[v] : v;
}

// One 32-bit word: an image size as an integer (>= 128), as a float (>= 64), or its reciprocal as a float.
uint32_t patch_word(uint32_t v) {
    if (v < 128) return v;
    if (v >= 128 && v < 65536 && sz_is(v)) {
        if (!g_quiet) ++g_szHits["int " + std::to_string(v)];
        return sz_any(v);
    }
    float f;
    std::memcpy(&f, &v, 4);
    if (!(f > 0) || !std::isfinite(f)) return v;
    if (f >= g_szMinFloat && f < 65536 && f == std::floor(f) && sz_is(uint32_t(f))) {
        if (!g_quiet) ++g_szHits["float " + std::to_string(uint32_t(f))];
        const float n = float(sz_any(uint32_t(f)));
        std::memcpy(&v, &n, 4);
        return v;
    }
    if (f < 1.0f / 64) {
        const double inv = 1.0 / double(f);
        const uint32_t r = uint32_t(std::lround(inv));
        if (r >= g_szMinFloat && r < 65536 && std::fabs(inv - double(r)) < 1e-3 * inv && sz_is(r)) {
            if (!g_quiet) ++g_szHits["1/" + std::to_string(r)];
            const float n = 1.0f / float(sz_any(r));
            std::memcpy(&v, &n, 4);
        }
    }
    return v;
}
uint32_t patch_sizes(uint8_t* p, uint32_t size) {
    uint32_t n = 0;
    for (uint32_t o = 0; o + 4 <= size; o += 4) {
        uint32_t v;
        std::memcpy(&v, p + o, 4);
        const uint32_t w = patch_word(v);
        if (w != v) {
            std::memcpy(p + o, &w, 4);
            ++n;
        }
    }
    return n;
}
// A dispatch count along x (y): the groups of a size the game uses, for a group width of 4..256.
uint32_t sz_groups(uint32_t g, bool y) {
    if (!g_sz.on) return g;
    const auto& m = y ? g_sz.h : g_sz.w;
    for (auto it = m.rbegin(); it != m.rend(); ++it)
        for (uint32_t gw : {8u, 16u, 32u, 4u, 64u, 128u, 256u})
            if ((it->first + gw - 1) / gw == g && it->first >= gw) return (it->second + gw - 1) / gw;
    return g;
}

struct Shadow {
    ID3D12Resource* res = nullptr;
    D3D12_RESOURCE_DESC desc{};
    bool buffer = false;
    uint32_t subs = 1;
    std::vector<D3D12_RESOURCE_STATES> initial, now;
    std::vector<bool> initialKnown;
    bool filled = false;   // started with the game's contents (or tried)
    bool scaled = false;   // made at the focus views' size (SizeMap)
    bool display = false;  // a swapchain's back buffer (the game's picture on the monitor)
};

struct VaRange {
    uint64_t start, size, to;
};

struct Chain {
    ID3D12Device* d = nullptr;
    std::vector<const ListRec*> lists;
    std::map<ID3D12Resource*, Shadow> shadows;
    std::vector<VaRange> vas;                       // game VA -> ours: shadow buffers
    std::vector<VaRange> camVas;                    // game VA -> ours: this frame's narrowed camera blocks
    std::map<uint64_t, uint64_t> rtv, dsv, uavCpu;  // game handle -> ours
    ID3D12DescriptorHeap* rtvHeap = nullptr;
    ID3D12DescriptorHeap* dsvHeap = nullptr;
    ID3D12DescriptorHeap* uavHeap = nullptr;  // non-visible, for UAV clears
    uint32_t nRtv = 0, nDsv = 0, nUav = 0;
    uint32_t viaHeapSkipped = 0;
    uint32_t curList = 0;
    std::map<ID3D12Resource*, uint32_t> firstList;

    ID3D12Resource* sh(ID3D12Resource* r) const {
        auto it = shadows.find(r);
        return it == shadows.end() ? nullptr : it->second.res;
    }
    uint64_t va(uint64_t v) const {
        for (const VaRange& x : camVas)
            if (v >= x.start && v < x.start + x.size) return x.to + (v - x.start);
        for (const VaRange& x : vas)
            if (v >= x.start && v < x.start + x.size) return x.to + (v - x.start);
        return v;
    }
    bool va_moved(uint64_t v) const { return va(v) != v; }
};

uint32_t plane_count(ID3D12Device* d, DXGI_FORMAT f) {
    D3D12_FEATURE_DATA_FORMAT_INFO fi{f, 0};
    if (SUCCEEDED(d->CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, &fi, sizeof(fi))) && fi.PlaneCount)
        return fi.PlaneCount;
    return 1;
}

// A game resource the focus views copied carries a small object of ours as D3D12 private data: D3D12 releases it as the
// game destroys the resource, and the pointer is queued. The next run drops that copy before it looks at the frame, so
// a new resource the game makes at the same address never gets the old one's copy (of another size or format).
// {A3E81C52-47D0-4B9E-8F21-6C0B2D9E7A14}
const GUID kShadowTagGuid = {0xa3e81c52, 0x47d0, 0x4b9e, {0x8f, 0x21, 0x6c, 0x0b, 0x2d, 0x9e, 0x7a, 0x14}};
std::mutex g_freedMutex;
std::vector<ID3D12Resource*> g_freed;
struct FreedTag final : IUnknown {
    std::atomic<ULONG> refs{1};
    ID3D12Resource* res = nullptr;  // weak: only its address is kept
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
            {
                std::lock_guard<std::mutex> lk(g_freedMutex);
                g_freed.push_back(res);
            }
            delete this;
        }
        return n;
    }
};
void tag_freed(ID3D12Resource* r) {
    if (!r) return;
    IUnknown* had = nullptr;
    UINT size = sizeof(had);
    if (SUCCEEDED(r->GetPrivateData(kShadowTagGuid, &size, &had)) && had) {
        had->Release();  // GetPrivateData added a reference
        return;          // tagged already
    }
    FreedTag* t = new FreedTag;
    t->res = r;
    r->SetPrivateDataInterface(kShadowTagGuid, t);  // holds it until the resource is destroyed
    t->Release();
}

void want(Chain& c, ID3D12Resource* r, const char* why, std::map<std::string, uint32_t>& reasons) {
    if (!r || c.shadows.count(r)) return;
    {
        D3D12_HEAP_PROPERTIES hp{};
        D3D12_HEAP_FLAGS hf{};
        if (SUCCEEDED(r->GetHeapProperties(&hp, &hf)) &&
            (hp.Type == D3D12_HEAP_TYPE_READBACK || hp.Type == D3D12_HEAP_TYPE_UPLOAD)) {
            ++reasons[std::string("skipped-cpu-heap-") + why];
            return;
        }
    }
    Shadow s;
    {
        D3D12_HEAP_PROPERTIES hp{};
        D3D12_HEAP_FLAGS hf{};
        s.display = SUCCEEDED(r->GetHeapProperties(&hp, &hf)) && (hf & D3D12_HEAP_FLAG_ALLOW_DISPLAY);
    }
    s.desc = r->GetDesc();
    s.buffer = s.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
    if (!s.buffer) {
        const uint32_t arr = s.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1u : s.desc.DepthOrArraySize;
        s.subs = s.desc.MipLevels * arr * plane_count(c.d, s.desc.Format);
    }
    c.shadows[r] = s;
    c.firstList[r] = c.curList;
    tag_freed(r);
    ++reasons[why];
}

void want_va(Chain& c, uint64_t va, const char* why, std::map<std::string, uint32_t>& reasons) {
    BufferAt at;
    if (!va || !find_buffer(va, at)) return;
    if (at.viaHeap) {
        ++c.viaHeapSkipped;
        return;
    }
    want(c, at.resource, why, reasons);
}

void want_handle(Chain& c, uint64_t h, const char* why, std::map<std::string, uint32_t>& reasons) {
    ViewSnap s;
    if (view_snapshot(h, s)) want(c, s.resource, why, reasons);
}

bool writes(D3D12_RESOURCE_STATES s) {
    return (s & (D3D12_RESOURCE_STATE_RENDER_TARGET | D3D12_RESOURCE_STATE_UNORDERED_ACCESS |
                 D3D12_RESOURCE_STATE_DEPTH_WRITE | D3D12_RESOURCE_STATE_COPY_DEST | D3D12_RESOURCE_STATE_RESOLVE_DEST |
                 D3D12_RESOURCE_STATE_STREAM_OUT)) != 0;
}

// 1. Which resources the chain writes.
void collect(Chain& c) {
    std::map<std::string, uint32_t> reasons;
    for (const ListRec* lr : c.lists) {
        ++c.curList;
        for (const Rec& r : lr->ops) {
            const uint8_t* p = lr->arena.data() + r.off;
            switch (r.op) {
                case Op::OmViews: {
                    const POmViews& o = lr->at<POmViews>(r);
                    const ViewSnap* vs = reinterpret_cast<const ViewSnap*>(p + sizeof(POmViews));
                    for (uint32_t i = 0; i < o.count + o.hasDsv; ++i)
                        want(c, vs[i].resource, i < o.count ? "rtv" : "dsv", reasons);
                    break;
                }
                case Op::ClearView:
                    want(c, lr->at<ViewSnap>(r).resource, "clear", reasons);
                    break;
                case Op::ClearUavU:
                case Op::ClearUavF:
                    want(c, lr->at<PClearUav>(r).resource, "uavclear", reasons);
                    break;
                case Op::UavG:
                case Op::UavC:
                    want_va(c, lr->at<PAddr>(r).va, "rootuav", reasons);
                    break;
                case Op::Copy: {
                    const uint32_t kind = lr->at<uint32_t>(r);
                    if (kind == kCopyTex)
                        want(c, lr->at<PCopyTex>(r).dst.pResource, "copy", reasons);
                    else
                        want(c, lr->at<PCopyBuf>(r).dst, "copy", reasons);
                    break;
                }
                case Op::Resolve:
                    want(c, lr->at<PResolve>(r).dst, "resolve", reasons);
                    break;
                case Op::WriteImm: {
                    const PWriteImm& w = lr->at<PWriteImm>(r);
                    const auto* prm = reinterpret_cast<const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER*>(p + 8);
                    for (uint32_t i = 0; i < w.count; ++i) want_va(c, prm[i].Dest, "writeimm", reasons);
                    break;
                }
                case Op::Barrier: {
                    const PBarriers& b = lr->at<PBarriers>(r);
                    const auto* bs = reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(p + 8);
                    for (uint32_t i = 0; i < b.count; ++i) {
                        if (bs[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION && writes(bs[i].Transition.StateAfter))
                            want(c, bs[i].Transition.pResource, "barrier-to-write", reasons);
                        if (bs[i].Type == D3D12_RESOURCE_BARRIER_TYPE_UAV)
                            want(c, bs[i].UAV.pResource, "uavbarrier", reasons);
                    }
                    break;
                }
                default:
                    break;
            }
        }
    }
    uint64_t bytes = 0;
    for (auto& kv : c.shadows) bytes += c.d->GetResourceAllocationInfo(0, 1, &kv.second.desc).SizeInBytes;
    std::string why;
    for (auto& kv : reasons) why += " " + kv.first + "=" + std::to_string(kv.second);
    L("shadows wanted: %zu resources, %.1f MB (first reasons:%s); heap-wide buffers skipped %u", c.shadows.size(),
      bytes / 1048576.0, why.c_str(), c.viaHeapSkipped);
}

// 2. Create them, with the states the chain expects at its start.
bool create(Chain& c) {
    // first StateBefore per subresource
    for (const ListRec* lr : c.lists)
        for (const Rec& r : lr->ops) {
            if (r.op != Op::Barrier) continue;
            const PBarriers& b = lr->at<PBarriers>(r);
            const auto* bs = reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(lr->arena.data() + r.off + 8);
            for (uint32_t i = 0; i < b.count; ++i) {
                if (bs[i].Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) continue;
                auto it = c.shadows.find(bs[i].Transition.pResource);
                if (it == c.shadows.end()) continue;
                Shadow& s = it->second;
                if (s.initial.empty()) {
                    s.initial.assign(s.subs, D3D12_RESOURCE_STATE_COMMON);
                    s.initialKnown.assign(s.subs, false);
                }
                const UINT sub = bs[i].Transition.Subresource;
                for (uint32_t k = 0; k < s.subs; ++k)
                    if ((sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES || sub == k) && !s.initialKnown[k]) {
                        s.initial[k] = bs[i].Transition.StateBefore;
                        s.initialKnown[k] = true;
                    }
            }
        }
    uint32_t made = 0, failed = 0;
    for (auto& kv : c.shadows) {
        Shadow& s = kv.second;
        if (s.res) continue;
        if (s.initial.empty()) {
            s.initial.assign(s.subs, D3D12_RESOURCE_STATE_COMMON);
            s.initialKnown.assign(s.subs, false);
        }
        for (uint32_t k = 0; k < s.subs; ++k)
            if (!s.initialKnown[k] && !s.buffer) {
                const auto fl = s.desc.Flags;
                s.initial[k] = (fl & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)   ? D3D12_RESOURCE_STATE_DEPTH_WRITE
                               : (fl & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ? D3D12_RESOURCE_STATE_RENDER_TARGET
                               : (fl & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
                                   ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                                   : D3D12_RESOURCE_STATE_COMMON;
            }
        D3D12_RESOURCE_DESC rd = s.desc;
        rd.Alignment = 0;
        if (g_sz.on && rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && g_sz.w.count(uint32_t(rd.Width)) &&
            g_sz.h.count(rd.Height)) {
            const uint32_t nw = sz_w(uint32_t(rd.Width)), nh = sz_h(rd.Height);
            uint32_t maxMips = 1;
            for (uint32_t m = (std::max)(nw, nh); m > 1; m >>= 1) ++maxMips;
            if (rd.MipLevels <= maxMips) {
                rd.Width = nw;
                rd.Height = nh;
                s.scaled = true;
            } else
                L("  not scaled (mips): %llux%u mips %u", (unsigned long long)rd.Width, rd.Height, rd.MipLevels);
        }
        if (rd.Layout == D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE) rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        if (FAILED(c.d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                IID_PPV_ARGS(&s.res))) ||
            !s.res) {
            ++failed;
            L("  could not create a shadow: dim %u fmt %u %llux%u flags %x", rd.Dimension, rd.Format,
              (unsigned long long)rd.Width, rd.Height, rd.Flags);
            continue;
        }
        s.now.assign(s.subs, D3D12_RESOURCE_STATE_COMMON);
        ++made;
        if (s.buffer) c.vas.push_back({kv.first->GetGPUVirtualAddress(), s.desc.Width, s.res->GetGPUVirtualAddress()});
    }
    // drop the failed ones
    for (auto it = c.shadows.begin(); it != c.shadows.end();) it = it->second.res ? std::next(it) : c.shadows.erase(it);
    L("shadows made %u, failed %u", made, failed);
    return true;
}

// Buffers start with the game's contents (they often hold data the chain only reads, next to what it writes).
// The copies run on the game's own queue, after the lists it just submitted: the game's resources are then in the states
// those lists left them in, and nothing of the game's writes them meanwhile. A swapchain's back buffer is never touched:
// a barrier on it from another queue than its swapchain's, or while it isn't the current one, removes the device
// (DXGI_ERROR_ACCESS_DENIED: F1 25's crash in the loading screen up to 0.2.4). Its copy starts empty.
// False: the device was removed.
bool fill_buffers(Chain& c, Exec& ex, ID3D12CommandQueue* gameQueue) {
    if (g_test.fill == 0) {
        for (auto& kv : c.shadows) kv.second.filled = true;
        L("fill: off (test switch): the copies start empty");
        return true;
    }
    ID3D12CommandQueue* const on = g_test.fill == 2 ? nullptr : gameQueue;  // 2: our own queue, as up to 0.2.4
    // the game buffer's state at the end of the recording: its last transition
    std::map<ID3D12Resource*, D3D12_RESOURCE_STATES> last;
    std::set<ID3D12Resource*> perSub;
    for (const Submit& s : submits())
        for (const auto& lr : s.lists)
            for (const Rec& r : lr->ops) {
                if (r.op != Op::Barrier) continue;
                const PBarriers& b = lr->at<PBarriers>(r);
                const auto* bs = reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(lr->arena.data() + r.off + 8);
                for (uint32_t i = 0; i < b.count; ++i)
                    if (bs[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION &&
                        !(bs[i].Flags & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY)) {
                        last[bs[i].Transition.pResource] = bs[i].Transition.StateAfter;
                        if (bs[i].Transition.Subresource != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)
                            perSub.insert(bs[i].Transition.pResource);
                    }
            }
    uint32_t n = 0, nt = 0, skippedPerSub = 0, display = 0;
    for (auto& kv : c.shadows) {
        const bool tex = !kv.second.buffer;
        // a scaled copy starts with the top-left corner of the game's (whole is too big; depth can't be copied in part)
        if (kv.second.scaled && (kv.second.desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) {
            kv.second.filled = true;
            continue;
        }
        if (kv.second.filled) continue;
        kv.second.filled = true;
        if (kv.second.display) {
            ++display;
            if (g_test.fill != 2) continue;
        }
        if (tex && perSub.count(kv.first)) {
            ++skippedPerSub;
            continue;
        }
        D3D12_HEAP_PROPERTIES hp{};
        D3D12_HEAP_FLAGS hf{};
        const bool upload = SUCCEEDED(kv.first->GetHeapProperties(&hp, &hf)) &&
                            (hp.Type == D3D12_HEAP_TYPE_UPLOAD || hp.Type == D3D12_HEAP_TYPE_READBACK);
        auto it = last.find(kv.first);
        const D3D12_RESOURCE_STATES st = it == last.end() ? D3D12_RESOURCE_STATE_COMMON : it->second;
        const bool needT = !upload && st != D3D12_RESOURCE_STATE_COMMON && !(st & D3D12_RESOURCE_STATE_COPY_SOURCE) &&
                           st != D3D12_RESOURCE_STATE_GENERIC_READ;
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = kv.first;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = st;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        if (needT) ex.l->ResourceBarrier(1, &b);
        D3D12_RESOURCE_BARRIER sb{};
        sb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        sb.Transition.pResource = kv.second.res;
        sb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        sb.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        sb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        if (tex) ex.l->ResourceBarrier(1, &sb);
        if (kv.second.scaled) {
            const D3D12_RESOURCE_DESC nd = kv.second.res->GetDesc();
            for (uint32_t sl = 0; sl < nd.DepthOrArraySize; ++sl)
                for (uint32_t mp = 0; mp < nd.MipLevels; ++mp) {
                    D3D12_TEXTURE_COPY_LOCATION dl{kv.second.res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                    D3D12_TEXTURE_COPY_LOCATION sl2{kv.first, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                    dl.SubresourceIndex = mp + sl * nd.MipLevels;
                    sl2.SubresourceIndex = mp + sl * kv.second.desc.MipLevels;
                    const D3D12_BOX box{
                        0, 0, 0, (std::max)(1u, uint32_t(nd.Width) >> mp), (std::max)(1u, nd.Height >> mp), 1};
                    ex.l->CopyTextureRegion(&dl, 0, 0, 0, &sl2, &box);
                }
        } else
            ex.l->CopyResource(kv.second.res, kv.first);
        std::swap(sb.Transition.StateBefore, sb.Transition.StateAfter);
        if (tex) ex.l->ResourceBarrier(1, &sb);
        if (needT) {
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            ex.l->ResourceBarrier(1, &b);
        }
        if (FAILED(ex.l->Close())) {
            D3D12_HEAP_PROPERTIES h2{};
            D3D12_HEAP_FLAGS f2{};
            const HRESULT hh = kv.first->GetHeapProperties(&h2, &f2);
            L("  fill refused: buffer %llu bytes flags %x, state %x (barrier %d), heap %s type %u cpu %u",
              (unsigned long long)kv.second.desc.Width, kv.second.desc.Flags, st, int(needT),
              SUCCEEDED(hh) ? "committed" : "placed", h2.Type, h2.CPUPageProperty);
            ex.a->Reset();
            ex.l->Reset(ex.a, nullptr);
            continue;
        }
        if (!ex.submit("fill", on)) {
            const D3D12_RESOURCE_DESC& fd = kv.second.desc;
            L("  the fill that failed: %s %llux%u format %u flags %x, state %x%s", tex ? "texture" : "buffer",
              (unsigned long long)fd.Width, fd.Height, unsigned(fd.Format), unsigned(fd.Flags), unsigned(st),
              kv.second.display ? ", a back buffer" : "");
            return false;
        }
        ++(tex ? nt : n);
    }
    L("filled from the game (%s queue): %u buffers, %u textures (%u textures with per-subresource states left empty, "
      "%u back buffers of the monitor's picture%s)",
      on ? "its own" : "our", n, nt, skippedPerSub, display, on ? " left alone" : "");
    return true;
}

// 3. The mirror names the shadows; the camera blocks get narrowed copies.
// CPU-visible memory is write-combined: plain reads are uncached and slow, streaming loads read it at full speed.
void wc_copy(uint8_t* dst, const uint8_t* src, size_t n) {
    size_t i = 0;
    if ((reinterpret_cast<uintptr_t>(src) & 15) == 0)
        for (; i + 64 <= n; i += 64) {
            const __m128i a = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<uint8_t*>(src + i)));
            const __m128i b = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<uint8_t*>(src + i + 16)));
            const __m128i c = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<uint8_t*>(src + i + 32)));
            const __m128i e = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<uint8_t*>(src + i + 48)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), a);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16), b);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 32), c);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 48), e);
        }
    if (i < n) std::memcpy(dst + i, src + i, n - i);
}

// A game buffer mapped and read with a net: a buffer that went away under us (its note is dropped as it is destroyed,
// but a destruction on another thread can still race the read) is skipped, not the game's crash.
std::atomic<uint32_t> g_readFaults{0};
bool safe_map(ID3D12Resource* r, uint8_t** p) {
    __try {
        return SUCCEEDED(r->Map(0, nullptr, reinterpret_cast<void**>(p))) && *p;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION || GetExceptionCode() == EXCEPTION_IN_PAGE_ERROR
                    ? EXCEPTION_EXECUTE_HANDLER
                    : EXCEPTION_CONTINUE_SEARCH) {
        ++g_readFaults;
        *p = nullptr;
        return false;
    }
}
bool safe_copy(uint8_t* dst, const uint8_t* src, size_t n) {
    __try {
        wc_copy(dst, src, n);
        return true;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION || GetExceptionCode() == EXCEPTION_IN_PAGE_ERROR
                    ? EXCEPTION_EXECUTE_HANDLER
                    : EXCEPTION_CONTINUE_SEARCH) {
        ++g_readFaults;
        return false;
    }
}

// Many constant blocks at once: CPU-visible memory read straight by the CPU (no wait on the GPU, which is busy with
// the game's frame), the rest by GPU copies in one submit.
bool read_many(ID3D12Device* d, const std::vector<std::pair<uint64_t, uint32_t>>& want,
               std::vector<std::vector<uint8_t>>& out) {
    static Exec* ex = nullptr;
    static ID3D12Resource* rb = nullptr;
    static uint64_t rbSize = 0;
    if (d->GetDeviceRemovedReason() != S_OK) return false;  // nothing can be read (and nothing made) any more
    if (!ex) ex = new Exec(d);
    out.assign(want.size(), {});
    std::vector<uint64_t> at(want.size(), ~uint64_t(0));
    uint64_t total = 0;
    std::vector<BufferAt> bs(want.size());
    struct Maps {
        std::map<ID3D12Resource*, uint8_t*> m;
        ~Maps() {
            const D3D12_RANGE none{0, 0};
            for (auto& kv : m)
                if (kv.second) kv.first->Unmap(0, &none);
        }
    } maps;
    auto mapped = [&](ID3D12Resource* r) -> uint8_t* {
        auto it = maps.m.find(r);
        if (it != maps.m.end()) return it->second;
        uint8_t* p = nullptr;
        if (!safe_map(r, &p)) p = nullptr;
        maps.m[r] = p;
        return p;
    };
    for (size_t i = 0; i < want.size(); ++i) {
        BufferAt& b = bs[i];
        if (!find_buffer(want[i].first, b) || b.remaining < want[i].second) continue;
        if (b.cpuVisible && !g_gpuRead) {
            uint8_t* p = mapped(b.resource);
            if (p) {
                out[i].resize(want[i].second);
                if (!safe_copy(out[i].data(), p + b.offset, want[i].second)) out[i].clear();
                continue;
            }
        }
        at[i] = total;
        total += (want[i].second + 255) & ~uint64_t(255);
    }
    if (!total) return true;
    if (total > rbSize) {
        if (rb) rb->Release();
        rbSize = total * 2;
        rb = make_buffer(d, D3D12_HEAP_TYPE_READBACK, rbSize, D3D12_RESOURCE_STATE_COPY_DEST);
        if (!rb) rbSize = 0;
    }
    if (!rb || !ex->l) return false;
    for (size_t i = 0; i < want.size(); ++i)
        if (at[i] != ~uint64_t(0)) ex->l->CopyBufferRegion(rb, at[i], bs[i].resource, bs[i].offset, want[i].second);
#ifdef F1F_LAB
    static int probe = 0;
    LARGE_INTEGER q0, q1, qf;
    QueryPerformanceCounter(&q0);
#endif
    if (FAILED(ex->l->Close()) || !ex->submit("read")) return false;
#ifdef F1F_LAB
    QueryPerformanceCounter(&q1);
    QueryPerformanceFrequency(&qf);
    if (g_log && probe++ < 12) {
        uint32_t up = 0, cv = 0, hp = 0;
        for (const BufferAt& b : bs)
            up += b.heap == D3D12_HEAP_TYPE_UPLOAD && !b.viaHeap, cv += b.cpuVisible, hp += b.viaHeap;
        std::fprintf(
            g_log,
            "      read_many: %zu blocks, %llu bytes, upload %u, cpu-visible %u, via heap %u; copy+wait %.2f ms\n",
            want.size(), (unsigned long long)total, up, cv, hp,
            1000.0 * double(q1.QuadPart - q0.QuadPart) / double(qf.QuadPart));
        std::fflush(g_log);
    }
#endif
    uint8_t* p = nullptr;
    const D3D12_RANGE r{0, size_t(total)};
    if (FAILED(rb->Map(0, &r, reinterpret_cast<void**>(&p))) || !p) return false;
    for (size_t i = 0; i < want.size(); ++i)
        if (at[i] != ~uint64_t(0)) out[i].assign(p + at[i], p + at[i] + want[i].second);
    const D3D12_RANGE none{0, 0};
    rb->Unmap(0, &none);
    return true;
}

// A constant block: straight from the CPU when it sits in an upload buffer (the live path), else by a GPU copy.
bool read_cam(ID3D12Device* d, uint64_t va, uint32_t size, std::vector<uint8_t>& out) {
    BufferAt at;
    if (find_buffer(va, at) && !at.viaHeap && at.heap == D3D12_HEAP_TYPE_UPLOAD && at.remaining >= size) {
        uint8_t* p = nullptr;
        const D3D12_RANGE none{0, 0};
        if (SUCCEEDED(at.resource->Map(0, nullptr, reinterpret_cast<void**>(&p))) && p) {
            out.assign(p + at.offset, p + at.offset + size);
            at.resource->Unmap(0, &none);
            return true;
        }
    }
    return read_back(d, va, size, out);
}

void remap_descriptors(Chain& c, uint32_t eye, float zoom, float cx, float cy, ID3D12Resource* up = nullptr,
                       uint8_t* map = nullptr, uint64_t upSize = 0, bool quiet = false, bool scan = true) {
    static int calls = 0;
    ++calls;
    LARGE_INTEGER t0, fr;
    QueryPerformanceCounter(&t0);
    QueryPerformanceFrequency(&fr);
    auto mark = [&](const char* w, size_t a, size_t b) {
        trail(w);
        if (calls > 6 || !g_log) return;
        LARGE_INTEGER tn;
        QueryPerformanceCounter(&tn);
        std::fprintf(g_log, "    remap %s: %zu / %zu at %.1f ms\n", w, a, b,
                     1000.0 * double(tn.QuadPart - t0.QuadPart) / double(fr.QuadPart));
        std::fflush(g_log);
    };
    std::vector<std::pair<uint64_t, ResView>> views;
    if (scan) visible_res_views(views);
    uint32_t nv = 0;
    for (const auto& v : views) {
        ID3D12Resource* r = c.sh(v.second.resource);
        ID3D12Resource* ctr = c.sh(v.second.counter);
        if (!r && !ctr) continue;
        mirror_write_view(v.first, v.second, r ? r : v.second.resource, ctr ? ctr : v.second.counter);
        ++nv;
    }
    mark("views", nv, views.size());
    std::vector<std::pair<uint64_t, CbvEntry>> cbvs;
    visible_cbvs(cbvs);
    c.camVas.clear();
    uint32_t nc = 0;
    for (const auto& cb : cbvs)
        if (scan && c.va_moved(cb.second.va)) {
            mirror_write_cbv(cb.first, c.va(cb.second.va), cb.second.size);
            ++nc;
        }
    mark("cbvs", nc, cbvs.size());
    if (!quiet) L("mirror: %u of %zu views and %u of %zu CBVs moved to shadows", nv, views.size(), nc, cbvs.size());
    c.camVas.clear();
    if (zoom == 1.0f && !g_sz.on) return;
    {
        float p[2][2];
        if (camera_take_fov(p)) {
            const bool qq = g_quiet;
            g_quiet = false;
            L("camera: looking for the headset's projections: left y scale %.4f, off-centre %.4f; right %.4f, %.4f",
              p[0][0], p[0][1], p[1][0], p[1][1]);
            g_quiet = qq;
        }
    }
    // The focus box sits on the eye's forward axis plus the gaze (cx, cy); the axis is off the image's centre with an
    // off-centre projection, so the narrowing's centre is the axis's NDC (found from the camera) plus the gaze.
    bool axisFound = false;
    float axX = 0, axY = 0;
    float scX = 0, scY = 0;
    // camera blocks: every visible CBV of g_scene size whose first matrix is this eye's camera
    const uint64_t seen0 = camera_observed();
    std::map<uint64_t, uint32_t> blocks;
    if (zoom != 1.0f) {
        std::map<uint64_t, uint32_t> cand;
        for (const auto& cb : cbvs)
            if (cb.second.size >= 2528) cand.emplace(cb.second.va, cb.second.size);
        std::vector<std::pair<uint64_t, uint32_t>> want;
        for (const auto& k : cand) want.push_back({k.first, 64u});
        std::vector<std::vector<uint8_t>> got;
        mark("camera blocks to read", want.size(), 0);
        read_many(c.d, want, got);
        mark("camera blocks read (read faults so far)", want.size(), g_readFaults.load());
        for (size_t i = 0; i < want.size(); ++i) {
            if (got[i].size() < 64) continue;
            const int m = camera_match(reinterpret_cast<const float*>(got[i].data()));
            if (m >= 0 && m % 2 == int(eye)) {
                blocks[want[i].first] = cand[want[i].first];
                if (!axisFound)
                    axisFound = camera_proj(reinterpret_cast<const float*>(got[i].data()), axX, axY, scX, scY);
            }
        }
    }
    // while learning: a scene block shaped like a camera (F1 25) means the per-object blocks are not searched
    const bool sceneShaped = camera_observed() > seen0;
    // per-object constant blocks bound as root CBVs whose first matrix is this eye's projection x view x world
    std::map<uint64_t, uint32_t> objs;
    // only where no scene block holds the camera (F1 25 has one: its per-object matrices are left as they were)
    if (zoom != 1.0f && blocks.empty() && !sceneShaped) {
        std::vector<std::pair<uint64_t, uint32_t>> want;
        std::set<uint64_t> seen;
        for (const ListRec* lr : c.lists)
            for (const Rec& r : lr->ops)
                if (r.op == Op::CbvG || r.op == Op::CbvC) {
                    const uint64_t va = lr->at<PAddr>(r).va;
                    if (blocks.count(va) || !seen.insert(va).second) continue;
                    want.push_back({va, 64u});
                }
        std::vector<std::vector<uint8_t>> got;
        mark("object blocks to read", want.size(), 0);
        if (!want.empty()) read_many(c.d, want, got);
        mark("object blocks read (read faults so far)", want.size(), g_readFaults.load());
        for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
            if (got[i].size() < 64) continue;
            float m[16];
            std::memcpy(m, got[i].data(), 64);
            const int k = camera_match(m);
            if (k < 0 || k % 2 != int(eye)) continue;
            if (!axisFound) axisFound = camera_proj(m, axX, axY, scX, scY);
            BufferAt at;
            if (!find_buffer(want[i].first, at)) continue;
            objs[want[i].first] = uint32_t((std::min)(at.remaining, uint64_t(256))) & ~3u;
        }
    }
    {
        float p[2][2];
        if (const int learnt = camera_learn(p)) {
            const bool qq = g_quiet;
            g_quiet = false;
            L("camera: learnt from the game's cameras: left y scale %.3f, off-centre %.3f; right %.3f, %.3f%s", p[0][0],
              p[0][1], p[1][0], p[1][1],
              learnt == 2 ? " (both eyes look the same: the right eye's may be missed)" : "");
            g_quiet = qq;
        }
    }
    g_camHits = uint32_t(blocks.size() + objs.size());
    mark("camera search", blocks.size(), 0);
    if (zoom != 1.0f) {
        // No camera found: the game's projection is not the headset's as reported, and the focus view would show the
        // whole eye. Said once, after the first frames.
        static uint32_t misses = 0;
        static bool said = false;
        misses = (blocks.empty() && objs.empty()) ? misses + 1 : 0;
        if (misses == 30 && !said) {
            said = true;
            const bool qq = g_quiet;
            g_quiet = false;
            L("camera: no camera matched the headset's projection in 30 runs: the focus views are not narrowed");
            g_quiet = qq;
        }
    }
    // other constant blocks that may hold the image size (focus views of another size): every other visible CBV and
    // the root CBVs of the chain
    std::map<uint64_t, uint32_t> sized;
    if (g_sz.on) {
        for (const auto& cb : cbvs)
            if (!blocks.count(cb.second.va)) sized[cb.second.va] = (std::max)(sized[cb.second.va], cb.second.size);
        for (const ListRec* lr : c.lists)
            for (const Rec& r : lr->ops)
                if (r.op == Op::CbvG || r.op == Op::CbvC) {
                    const uint64_t va = lr->at<PAddr>(r).va;
                    if (blocks.count(va) || sized.count(va)) continue;
                    BufferAt at;
                    if (!find_buffer(va, at)) continue;
                    sized[va] = uint32_t((std::min)(at.remaining, uint64_t(4096))) & ~3u;
                }
    }
    if (axisFound) {
        cx += axX;
        cy += axY;
        if (eye < 2) g_axis[eye] = {axX, axY, scX, scY, true};
        static bool said = false;
        if (!said) {
            said = true;
            L("camera: the eye's forward axis at NDC %.4f, %.4f; focus centre %.4f, %.4f", axX, axY, cx, cy);
        }
    }
    std::multimap<uint64_t, uint64_t> slotsOf;  // block VA -> the visible slots holding it
    for (const auto& kv : objs) sized.erase(kv.first);
    for (const auto& cb : cbvs)
        if (blocks.count(cb.second.va) || sized.count(cb.second.va)) slotsOf.emplace(cb.second.va, cb.first);
    if (!up) {
        upSize = uint64_t(8192) * (blocks.size() + 1) + uint64_t(65536) * 64 + 4096 * sized.size();
        up = make_buffer(c.d, D3D12_HEAP_TYPE_UPLOAD, upSize, D3D12_RESOURCE_STATE_GENERIC_READ);
        up->Map(0, nullptr, reinterpret_cast<void**>(&map));
    }
    uint64_t off = 0;
    uint32_t slots = 0, patched = 0, words = 0;
    int64_t patchTicks = 0;
    uint32_t withSizes = 0;
    std::string rep;
    std::vector<std::pair<uint64_t, uint32_t>> wantB;
    for (const auto& bl : blocks) wantB.push_back({bl.first, bl.second});
    for (const auto& bl : objs) wantB.push_back({bl.first, bl.second});
    for (const auto& bl : sized) wantB.push_back({bl.first, bl.second});
    std::vector<std::vector<uint8_t>> gotB;
    read_many(c.d, wantB, gotB);
    mark("blocks read", wantB.size(), blocks.size() + objs.size());
    for (size_t bi = 0; bi < wantB.size(); ++bi) {
        const uint64_t va = wantB[bi].first;
        const uint32_t size = wantB[bi].second;
        const bool obj = bi >= blocks.size() && bi < blocks.size() + objs.size();
        const bool cam = bi < blocks.size() || obj;
        std::vector<uint8_t>& b = gotB[bi];
        if (b.size() < size || !size) continue;
        if (obj) {
            CameraParams p;
            p.zoom = zoom, p.zoomY = g_zoomY, p.cx = cx, p.cy = cy, p.eye = eye;
            camera_narrow(reinterpret_cast<float*>(b.data()), p);
        } else if (cam) {
            std::string* r = rep.empty() ? &rep : nullptr;
            narrow_g_scene(b.data(), size, SceneNarrow{zoom, cx, cy, g_zoomY}, r);
        }
        LARGE_INTEGER pa, pb;
        QueryPerformanceCounter(&pa);
        const uint32_t w = g_sz.on ? patch_sizes(b.data(), size) : 0;
        QueryPerformanceCounter(&pb);
        patchTicks += pb.QuadPart - pa.QuadPart;
        if (w) ++withSizes;
        if (!cam && !w) continue;
        words += w;
        const uint64_t need = (uint64_t(size) + 255) & ~uint64_t(255);
        if (off + need > upSize) break;
        std::memcpy(map + off, b.data(), size);
        const uint64_t to = up->GetGPUVirtualAddress() + off;
        c.camVas.push_back({va, size, to});
        if (!cam) ++patched;
        for (auto it = slotsOf.lower_bound(va); it != slotsOf.end() && it->first == va; ++it) {
            mirror_write_cbv(it->second, to, size);
            ++slots;
        }
        off += need;
    }
    mark("size patching (ms x100, blocks with sizes)", size_t(100000.0 * double(patchTicks) / double(fr.QuadPart)),
         withSizes);
    mark("camera write", slots, objs.size());
    if (!quiet && g_sz.on) {
        std::string h;
        for (const auto& kv : g_szHits) h += " " + kv.first + "x" + std::to_string(kv.second);
        L("size values changed:%s", h.c_str());
    }
    if (!quiet)
        L("camera blocks narrowed: %zu; size constants changed: %u words in %u blocks; %u slots; first block checks: "
          "%s",
          blocks.size(), words, patched, slots, rep.c_str());
}

// Our RTV/DSV for what a game handle named when the command was recorded (cached by resource and view).
uint64_t our_rtv(Chain& c, const ViewSnap& s) {
    const bool depth = s.depth;
    uint64_t key = reinterpret_cast<uint64_t>(s.resource);
    {
        const uint8_t* b = depth ? reinterpret_cast<const uint8_t*>(&s.dsv) : reinterpret_cast<const uint8_t*>(&s.rtv);
        const size_t n = depth ? sizeof(s.dsv) : sizeof(s.rtv);
        for (size_t i = 0; i < n; ++i) key = key * 1099511628211ull ^ b[i];
        key = key * 31 + (s.hasDesc ? 1 : 0);
    }
    auto& m = depth ? c.dsv : c.rtv;
    auto it = m.find(key);
    if (it != m.end()) return it->second;
    ID3D12Resource* r = c.sh(s.resource);
    if (!r) return 0;
    D3D12_CPU_DESCRIPTOR_HANDLE h;
    if (depth) {
        h = c.dsvHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += size_t(c.nDsv++) * c.d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        c.d->CreateDepthStencilView(r, s.hasDesc ? &s.dsv : nullptr, h);
    } else {
        h = c.rtvHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += size_t(c.nRtv++) * c.d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        c.d->CreateRenderTargetView(r, s.hasDesc ? &s.rtv : nullptr, h);
    }
    m[key] = h.ptr;
    return h.ptr;
}

uint64_t our_uav_cpu(Chain& c, const ResView& v) {
    if (!c.sh(v.resource)) return 0;
    D3D12_CPU_DESCRIPTOR_HANDLE h = c.uavHeap->GetCPUDescriptorHandleForHeapStart();
    h.ptr += size_t(c.nUav++ % 1024) * c.d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    write_view_at(h.ptr, v, c.sh(v.resource), c.sh(v.counter) ? c.sh(v.counter) : v.counter);
    return h.ptr;
}

// Transition one shadow (sub or all) to `after`, from the state we know it is in.
void to_state(Chain&, ID3D12GraphicsCommandList* l, Shadow& s, UINT sub, D3D12_RESOURCE_STATES after,
              D3D12_RESOURCE_STATES recordedBefore) {
    std::vector<D3D12_RESOURCE_BARRIER> bs;
    for (uint32_t k = 0; k < s.subs; ++k) {
        if (sub != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES && sub != k) continue;
        D3D12_RESOURCE_STATES before = s.now[k];
        if (before == D3D12_RESOURCE_STATE_COMMON && recordedBefore != D3D12_RESOURCE_STATE_COMMON && s.buffer)
            before = recordedBefore;  // implicitly promoted buffer
        if (before != after) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = s.res;
            b.Transition.Subresource = s.subs == 1 ? D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES : k;
            b.Transition.StateBefore = before;
            b.Transition.StateAfter = after;
            bs.push_back(b);
        }
        s.now[k] = after;
    }
    if (!bs.empty()) l->ResourceBarrier(UINT(bs.size()), bs.data());
}

struct Counts {
    uint32_t draws = 0, dispatches = 0, barriers = 0, copies = 0, skippedWrites = 0, clears = 0, imm = 0;
    uint32_t switchedOff = 0;  // left out by a test switch
};
// The test switches that leave a kind of work out of the replay.
bool test_skips(Op o) {
    switch (o) {
        case Op::Draw:
        case Op::DrawIndexed:
            return g_test.skipDraws;
        case Op::Indirect:
            return g_test.skipIndirect;
        case Op::Dispatch:
        case Op::ClearUavU:
        case Op::ClearUavF:
            return g_test.skipCompute;
        case Op::Copy:
        case Op::Resolve:
        case Op::WriteImm:
            return g_test.skipCopies;
        default:
            return false;
    }
}

// The replay's trail: where the live replay is (list, op, op type), read by the replay watch and after a fault.
std::atomic<uint64_t> g_crumb{0};
std::atomic<int64_t> g_replayT0{0};  // QueryPerformanceCounter at the live replay's start (0: not replaying)
inline void crumb(uint32_t li, uint32_t j, Op op) {
    const uint64_t k = (uint64_t(li) << 40) | (uint64_t(j & 0xffffffffu) << 8) | uint64_t(uint8_t(op));
    g_crumb.store(k, std::memory_order_relaxed);
    if (g_trail) g_trail->crumb = k;
}
uint32_t crumb_list(uint64_t k) {
    return uint32_t(k >> 40);
}
uint32_t crumb_op(uint64_t k) {
    return uint32_t((k >> 8) & 0xffffffffu);
}
Op crumb_type(uint64_t k) {
    return static_cast<Op>(uint8_t(k & 0xff));
}

// 4. One replay of the whole chain.
using SkipSet = std::set<std::pair<uint32_t, uint32_t>>;
void replay_list(Chain& c, ID3D12GraphicsCommandList* l, const ListRec* lr, uint32_t li, Counts& n, const SkipSet& skip,
                 uint32_t limit) {
    {
        l->ClearState(nullptr);
        for (uint32_t j = 0; j < lr->ops.size() && j < limit; ++j) {
            if (skip.count({li, j})) continue;
            const Rec& r = lr->ops[j];
            if (test_skips(r.op)) {
                ++n.switchedOff;
                continue;
            }
            crumb(li, j, r.op);
            const uint8_t* p = lr->arena.data() + r.off;
            switch (r.op) {
                case Op::RootSigG:
                    l->SetGraphicsRootSignature(lr->at<ID3D12RootSignature*>(r));
                    break;
                case Op::RootSigC:
                    l->SetComputeRootSignature(lr->at<ID3D12RootSignature*>(r));
                    break;
                case Op::Pso:
                    l->SetPipelineState(lr->at<ID3D12PipelineState*>(r));
                    break;
                case Op::ClearState:
                    l->ClearState(lr->at<ID3D12PipelineState*>(r));
                    break;
                case Op::Heaps: {
                    const PHeaps& h = lr->at<PHeaps>(r);
                    ID3D12DescriptorHeap* hs[4] = {};
                    const uint32_t k = h.count < 4 ? h.count : 4;
                    for (uint32_t i = 0; i < k; ++i) {
                        ID3D12DescriptorHeap* g = reinterpret_cast<ID3D12DescriptorHeap* const*>(p + sizeof(PHeaps))[i];
                        ID3D12DescriptorHeap* m = mirror_of(g);
                        hs[i] = m ? m : g;
                    }
                    l->SetDescriptorHeaps(k, hs);
                    break;
                }
                case Op::TableG:
                case Op::TableC: {
                    const PTable& t = lr->at<PTable>(r);
                    uint64_t g = mirror_gpu(t.gpu);
                    if (!g) g = t.gpu;
                    if (r.op == Op::TableG)
                        l->SetGraphicsRootDescriptorTable(t.index, D3D12_GPU_DESCRIPTOR_HANDLE{g});
                    else
                        l->SetComputeRootDescriptorTable(t.index, D3D12_GPU_DESCRIPTOR_HANDLE{g});
                    break;
                }
                case Op::Const1G: {
                    const PConst1& x = lr->at<PConst1>(r);
                    l->SetGraphicsRoot32BitConstant(x.index, g_sz.on ? patch_word(x.value) : x.value, x.dest);
                    break;
                }
                case Op::Const1C: {
                    const PConst1& x = lr->at<PConst1>(r);
                    l->SetComputeRoot32BitConstant(x.index, g_sz.on ? patch_word(x.value) : x.value, x.dest);
                    break;
                }
                case Op::ConstNG:
                case Op::ConstNC: {
                    const PConstN& x = lr->at<PConstN>(r);
                    uint32_t v[64];
                    const uint32_t cnt = x.count < 64 ? x.count : 64;
                    std::memcpy(v, p + sizeof(PConstN), cnt * 4);
                    if (g_sz.on) patch_sizes(reinterpret_cast<uint8_t*>(v), cnt * 4);
                    if (r.op == Op::ConstNG)
                        l->SetGraphicsRoot32BitConstants(x.index, cnt, v, x.dest);
                    else
                        l->SetComputeRoot32BitConstants(x.index, cnt, v, x.dest);
                    break;
                }
                case Op::CbvG: {
                    const PAddr& a = lr->at<PAddr>(r);
                    l->SetGraphicsRootConstantBufferView(a.index, c.va(a.va));
                    break;
                }
                case Op::CbvC: {
                    const PAddr& a = lr->at<PAddr>(r);
                    l->SetComputeRootConstantBufferView(a.index, c.va(a.va));
                    break;
                }
                case Op::SrvG: {
                    const PAddr& a = lr->at<PAddr>(r);
                    l->SetGraphicsRootShaderResourceView(a.index, c.va(a.va));
                    break;
                }
                case Op::SrvC: {
                    const PAddr& a = lr->at<PAddr>(r);
                    l->SetComputeRootShaderResourceView(a.index, c.va(a.va));
                    break;
                }
                case Op::UavG: {
                    const PAddr& a = lr->at<PAddr>(r);
                    l->SetGraphicsRootUnorderedAccessView(a.index, c.va(a.va));
                    break;
                }
                case Op::UavC: {
                    const PAddr& a = lr->at<PAddr>(r);
                    l->SetComputeRootUnorderedAccessView(a.index, c.va(a.va));
                    break;
                }
                case Op::Topology:
                    l->IASetPrimitiveTopology(static_cast<D3D12_PRIMITIVE_TOPOLOGY>(lr->at<uint32_t>(r)));
                    break;
                case Op::Ib: {
                    PIb b = lr->at<PIb>(r);
                    if (b.present) b.view.BufferLocation = c.va(b.view.BufferLocation);
                    l->IASetIndexBuffer(b.present ? &b.view : nullptr);
                    break;
                }
                case Op::Vb: {
                    const PVb& v = lr->at<PVb>(r);
                    std::vector<D3D12_VERTEX_BUFFER_VIEW> vb(v.count);
                    std::memcpy(vb.data(), p + sizeof(PVb), v.count * sizeof(D3D12_VERTEX_BUFFER_VIEW));
                    for (auto& x : vb) x.BufferLocation = c.va(x.BufferLocation);
                    l->IASetVertexBuffers(v.start, v.count, vb.data());
                    break;
                }
                case Op::Stencil:
                    l->OMSetStencilRef(lr->at<uint32_t>(r));
                    break;
                case Op::Blend:
                    l->OMSetBlendFactor(reinterpret_cast<const float*>(p));
                    break;
                case Op::Viewports: {
                    const PRects& k = lr->at<PRects>(r);
                    D3D12_VIEWPORT v[16];
                    const uint32_t cnt = k.count < 16 ? k.count : 16;
                    std::memcpy(v, p + sizeof(PRects), cnt * sizeof(D3D12_VIEWPORT));
                    if (g_sz.on)
                        for (uint32_t i = 0; i < cnt; ++i) {
                            const uint32_t w = uint32_t(std::lround(v[i].Width)),
                                           h = uint32_t(std::lround(v[i].Height));
                            if (!g_sz.w.count(w) || !g_sz.h.count(h)) continue;
                            const float fx = float(sz_w(w)) / float(w), fy = float(sz_h(h)) / float(h);
                            v[i].TopLeftX *= fx;
                            v[i].Width *= fx;
                            v[i].TopLeftY *= fy;
                            v[i].Height *= fy;
                        }
                    l->RSSetViewports(cnt, v);
                    break;
                }
                case Op::Scissors: {
                    const PRects& k = lr->at<PRects>(r);
                    D3D12_RECT v[16];
                    const uint32_t cnt = k.count < 16 ? k.count : 16;
                    std::memcpy(v, p + sizeof(PRects), cnt * sizeof(D3D12_RECT));
                    if (g_sz.on)
                        for (uint32_t i = 0; i < cnt; ++i) {
                            const uint32_t w = uint32_t(v[i].right - v[i].left), h = uint32_t(v[i].bottom - v[i].top);
                            if (!g_sz.w.count(w) || !g_sz.h.count(h)) continue;
                            const double fx = double(sz_w(w)) / w, fy = double(sz_h(h)) / h;
                            v[i].left = LONG(std::lround(v[i].left * fx));
                            v[i].right = v[i].left + LONG(sz_w(w));
                            v[i].top = LONG(std::lround(v[i].top * fy));
                            v[i].bottom = v[i].top + LONG(sz_h(h));
                        }
                    l->RSSetScissorRects(cnt, v);
                    break;
                }
                case Op::OmViews: {
                    const POmViews& o = lr->at<POmViews>(r);
                    const ViewSnap* vs = reinterpret_cast<const ViewSnap*>(p + sizeof(POmViews));
                    D3D12_CPU_DESCRIPTOR_HANDLE ours[8] = {};
                    for (uint32_t i = 0; i < o.count && i < 8; ++i)
                        ours[i].ptr = static_cast<SIZE_T>(our_rtv(c, vs[i]));
                    D3D12_CPU_DESCRIPTOR_HANDLE ds{static_cast<SIZE_T>(o.hasDsv ? our_rtv(c, vs[o.count]) : 0)};
                    l->OMSetRenderTargets(o.count, ours, FALSE, o.hasDsv && ds.ptr ? &ds : nullptr);
                    break;
                }
                case Op::ClearView: {
                    if (j == 0) break;
                    const Rec& prev = lr->ops[j - 1];
                    const uint64_t h = our_rtv(c, lr->at<ViewSnap>(r));
                    if (!h) {
                        ++n.skippedWrites;
                        break;
                    }
                    const D3D12_CPU_DESCRIPTOR_HANDLE hh{static_cast<SIZE_T>(h)};
                    if (prev.op == Op::ClearRtv)
                        l->ClearRenderTargetView(hh, lr->at<PClearRtv>(prev).color, 0, nullptr);
                    else if (prev.op == Op::ClearDsv) {
                        const PClearDsv& x = lr->at<PClearDsv>(prev);
                        l->ClearDepthStencilView(hh, static_cast<D3D12_CLEAR_FLAGS>(x.flags), x.depth, UINT8(x.stencil),
                                                 0, nullptr);
                    }
                    ++n.clears;
                    break;
                }
                case Op::ClearUavU:
                case Op::ClearUavF: {
                    const PClearUav& x = lr->at<PClearUav>(r);
                    ID3D12Resource* s = c.sh(x.resource);
                    const bool hasView = j + 1 < lr->ops.size() && lr->ops[j + 1].op == Op::UavView;
                    const uint64_t cpu = hasView ? our_uav_cpu(c, lr->at<ResView>(lr->ops[j + 1])) : 0;
                    uint64_t gpu = mirror_gpu(x.gpu);
                    if (!s || !cpu || !gpu) {
                        ++n.skippedWrites;
                        break;
                    }
                    if (r.op == Op::ClearUavU)
                        l->ClearUnorderedAccessViewUint(D3D12_GPU_DESCRIPTOR_HANDLE{gpu},
                                                        D3D12_CPU_DESCRIPTOR_HANDLE{static_cast<SIZE_T>(cpu)}, s, x.v,
                                                        0, nullptr);
                    else
                        l->ClearUnorderedAccessViewFloat(D3D12_GPU_DESCRIPTOR_HANDLE{gpu},
                                                         D3D12_CPU_DESCRIPTOR_HANDLE{static_cast<SIZE_T>(cpu)}, s,
                                                         reinterpret_cast<const float*>(x.v), 0, nullptr);
                    ++n.clears;
                    break;
                }
                case Op::Barrier: {
                    const PBarriers& b = lr->at<PBarriers>(r);
                    const auto* bs = reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(p + 8);
                    for (uint32_t i = 0; i < b.count; ++i) {
                        const D3D12_RESOURCE_BARRIER& x = bs[i];
                        if (x.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
                            if (x.Flags & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY) continue;
                            auto it = c.shadows.find(x.Transition.pResource);
                            if (it == c.shadows.end()) continue;
                            to_state(c, l, it->second, x.Transition.Subresource, x.Transition.StateAfter,
                                     x.Transition.StateBefore);
                            ++n.barriers;
                        } else if (x.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV) {
                            D3D12_RESOURCE_BARRIER u = x;
                            if (x.UAV.pResource) {
                                u.UAV.pResource = c.sh(x.UAV.pResource);
                                if (!u.UAV.pResource) continue;
                            }
                            l->ResourceBarrier(1, &u);
                            ++n.barriers;
                        }
                    }
                    break;
                }
                case Op::Copy: {
                    const uint32_t kind = lr->at<uint32_t>(r);
                    if (kind == kCopyTex) {
                        PCopyTex x = lr->at<PCopyTex>(r);
                        {
                            static int logged = 0;
                            if (g_sz.on && logged++ < 8) {
                                auto si = c.shadows.find(x.src.pResource);
                                auto di = c.shadows.find(x.dst.pResource);
                                L("copy tex in list %u: dst %s%s sub %u at %u,%u | src %s%s sub %u box %d [%u %u - %u "
                                  "%u]",
                                  li, di == c.shadows.end() ? "game" : "shadow",
                                  di != c.shadows.end() && di->second.scaled ? " scaled" : "", x.dst.SubresourceIndex,
                                  x.x, x.y, si == c.shadows.end() ? "game" : "shadow",
                                  si != c.shadows.end() && si->second.scaled ? " scaled" : "", x.src.SubresourceIndex,
                                  x.hasBox, x.box.left, x.box.top, x.box.right, x.box.bottom);
                            }
                        }
                        ID3D12Resource* d = c.sh(x.dst.pResource);
                        if (!d) {
                            ++n.skippedWrites;
                            break;
                        }
                        x.dst.pResource = d;
                        if (ID3D12Resource* s = c.sh(x.src.pResource)) x.src.pResource = s;
                        if (g_sz.on) {
                            x.x = sz_w(x.x);
                            x.y = sz_h(x.y);
                            if (x.hasBox) {
                                x.box.left = sz_w(x.box.left);
                                x.box.right = sz_w(x.box.right);
                                x.box.top = sz_h(x.box.top);
                                x.box.bottom = sz_h(x.box.bottom);
                            }
                        }
                        l->CopyTextureRegion(&x.dst, x.x, x.y, x.z, &x.src, x.hasBox ? &x.box : nullptr);
                    } else {
                        const PCopyBuf& x = lr->at<PCopyBuf>(r);
                        {
                            static int logged = 0;
                            if (g_sz.on && kind == kCopyRes && logged++ < 8) {
                                auto si = c.shadows.find(x.src);
                                auto di = c.shadows.find(x.dst);
                                L("copy resource in list %u: dst %s%s | src %s%s", li,
                                  di == c.shadows.end() ? "game" : "shadow",
                                  di != c.shadows.end() && di->second.scaled ? " scaled" : "",
                                  si == c.shadows.end() ? "game" : "shadow",
                                  si != c.shadows.end() && si->second.scaled ? " scaled" : "");
                            }
                        }
                        ID3D12Resource* d = c.sh(x.dst);
                        if (!d) {
                            ++n.skippedWrites;
                            break;
                        }
                        ID3D12Resource* s = c.sh(x.src) ? c.sh(x.src) : x.src;
                        if (kind == kCopyRes)
                            l->CopyResource(d, s);
                        else
                            l->CopyBufferRegion(d, x.dOff, s, x.sOff, x.n);
                    }
                    ++n.copies;
                    break;
                }
                case Op::Resolve: {
                    const PResolve& x = lr->at<PResolve>(r);
                    ID3D12Resource* d = c.sh(x.dst);
                    if (!d) {
                        ++n.skippedWrites;
                        break;
                    }
                    l->ResolveSubresource(d, x.ds, c.sh(x.src) ? c.sh(x.src) : x.src, x.ss, x.fmt);
                    break;
                }
                case Op::WriteImm: {
                    const PWriteImm& w = lr->at<PWriteImm>(r);
                    const auto* prm = reinterpret_cast<const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER*>(p + 8);
                    const auto* modes = reinterpret_cast<const uint32_t*>(p + 8 + w.count * sizeof(*prm));
                    for (uint32_t i = 0; i < w.count; ++i) {
                        if (!c.va_moved(prm[i].Dest)) {
                            ++n.skippedWrites;
                            continue;
                        }
                        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER q = prm[i];
                        q.Dest = c.va(q.Dest);
                        const D3D12_WRITEBUFFERIMMEDIATE_MODE m =
                            static_cast<D3D12_WRITEBUFFERIMMEDIATE_MODE>(modes[i]);
                        ID3D12GraphicsCommandList2* l2 = nullptr;
                        if (SUCCEEDED(l->QueryInterface(IID_PPV_ARGS(&l2)))) {
                            l2->WriteBufferImmediate(1, &q, &m);
                            l2->Release();
                            ++n.imm;
                        }
                    }
                    break;
                }
                case Op::Draw: {
                    const PDraw& x = lr->at<PDraw>(r);
                    l->DrawInstanced(x.a, x.b, x.c, x.d);
                    ++n.draws;
                    break;
                }
                case Op::DrawIndexed: {
                    const PDrawIdx& x = lr->at<PDrawIdx>(r);
                    l->DrawIndexedInstanced(x.count, x.instances, x.startIndex, x.baseVertex, x.startInstance);
                    ++n.draws;
                    break;
                }
                case Op::Indirect: {
                    const PIndirect& x = lr->at<PIndirect>(r);
                    l->ExecuteIndirect(x.sig, x.max, c.sh(x.args) ? c.sh(x.args) : x.args, x.argOff,
                                       x.countBuf && c.sh(x.countBuf) ? c.sh(x.countBuf) : x.countBuf, x.countOff);
                    ++n.draws;
                    break;
                }
                case Op::Dispatch: {
                    const PDraw& x = lr->at<PDraw>(r);
                    l->Dispatch(sz_groups(x.a, false), sz_groups(x.b, true), x.c);
                    ++n.dispatches;
                    break;
                }
                default:
                    break;
            }
        }
    }
}

// Each shadow to the state the chain expects at its start; one shadow per check, so a refused one is named.
void set_initial(Chain& c, Exec& ex) {
    uint32_t refused = 0;
    for (auto& kv : c.shadows) {
        Shadow& s = kv.second;
        const std::vector<D3D12_RESOURCE_STATES> before = s.now;
        for (uint32_t k = 0; k < s.subs; ++k)
            to_state(c, ex.l, s, s.subs == 1 ? D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES : k, s.initial[k],
                     D3D12_RESOURCE_STATE_COMMON);
        if (FAILED(ex.l->Close())) {
            if (refused++ < 12)
                L("  initial state refused: dim %u fmt %u flags %x subs %u, from %x to %x", s.desc.Dimension,
                  s.desc.Format, s.desc.Flags, s.subs, before.empty() ? 0 : before[0], s.initial[0]);
            s.now = before;
            ex.a->Reset();
            ex.l->Reset(ex.a, nullptr);
            continue;
        }
        ex.submit("initial");
    }
    if (refused) L("  initial states refused for %u shadows", refused);
}

// ---- reading an image back ----
#ifdef F1F_LAB  // lab: images read back and written as BMP
struct Image {
    uint32_t w = 0, h = 0, bpp = 0;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    std::vector<uint8_t> px;
};
bool read_tex(Chain& c, Exec& ex, ID3D12Resource* r, D3D12_RESOURCE_STATES state, Image& img) {
    D3D12_RESOURCE_DESC rd = r->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT rows = 0;
    UINT64 rowBytes = 0, total = 0;
    c.d->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &rows, &rowBytes, &total);
    ID3D12Resource* rb = make_buffer(c.d, D3D12_HEAP_TYPE_READBACK, total, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = 0;
    b.Transition.StateBefore = state;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    const bool t = state != D3D12_RESOURCE_STATE_COPY_SOURCE;
    if (t) ex.l->ResourceBarrier(1, &b);
    D3D12_TEXTURE_COPY_LOCATION dst{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION src{r, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    src.SubresourceIndex = 0;
    ex.l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
    if (t) ex.l->ResourceBarrier(1, &b);
    if (!ex.run("read back")) {
        rb->Release();
        return false;
    }
    img.w = UINT(rd.Width);
    img.h = rd.Height;
    img.fmt = rd.Format;
    img.bpp = UINT(rowBytes / rd.Width);
    img.px.resize(size_t(rowBytes) * rows);
    void* m = nullptr;
    rb->Map(0, nullptr, &m);
    for (UINT y = 0; y < rows; ++y)
        std::memcpy(img.px.data() + size_t(y) * rowBytes, static_cast<uint8_t*>(m) + size_t(y) * fp.Footprint.RowPitch,
                    rowBytes);
    rb->Unmap(0, nullptr);
    rb->Release();
    return true;
}
void write_bmp(const std::string& path, const Image& img) {
    FILE* f = nullptr;
    if (fopen_s(&f, path.c_str(), "wb") != 0 || !f) return;
    const uint32_t w = img.w, h = img.h, stride = (w * 3 + 3) & ~3u;
    uint8_t hdr[54] = {'B', 'M'};
    auto put32 = [&](int o, uint32_t v) { std::memcpy(hdr + o, &v, 4); };
    put32(2, 54 + stride * h);
    put32(10, 54);
    put32(14, 40);
    put32(18, w);
    put32(22, h);
    hdr[26] = 1;
    hdr[28] = 24;
    put32(34, stride * h);
    std::fwrite(hdr, 1, 54, f);
    std::vector<uint8_t> row(stride);
    const bool bgra = img.fmt == DXGI_FORMAT_B8G8R8A8_UNORM || img.fmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
                      img.fmt == DXGI_FORMAT_B8G8R8A8_TYPELESS;
    for (uint32_t yy = 0; yy < h; ++yy) {
        const uint8_t* s = img.px.data() + size_t(h - 1 - yy) * w * img.bpp;
        for (uint32_t x = 0; x < w; ++x, s += img.bpp) {
            uint8_t rgb[3] = {s[0], img.bpp > 1 ? s[1] : s[0], img.bpp > 2 ? s[2] : s[0]};
            if (img.fmt == DXGI_FORMAT_R11G11B10_FLOAT || img.fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) {
                float c3[3];
                if (img.fmt == DXGI_FORMAT_R11G11B10_FLOAT) {
                    uint32_t v;
                    std::memcpy(&v, s, 4);
                    auto f11 = [](uint32_t m, uint32_t e, int mb) {
                        if (!e) return std::ldexp(float(m), -14 - mb);
                        return std::ldexp(1.0f + float(m) / float(1u << mb), int(e) - 15);
                    };
                    c3[0] = f11(v & 63, (v >> 6) & 31, 6);
                    c3[1] = f11((v >> 11) & 63, (v >> 17) & 31, 6);
                    c3[2] = f11((v >> 22) & 31, (v >> 27) & 31, 5);
                } else {
                    for (int k = 0; k < 3; ++k) {
                        uint16_t hv;
                        std::memcpy(&hv, s + 2 * k, 2);
                        const uint32_t e = (hv >> 10) & 31, m = hv & 1023;
                        c3[k] = e ? std::ldexp(1.0f + m / 1024.0f, int(e) - 15) : std::ldexp(float(m), -24);
                    }
                }
                for (int k = 0; k < 3; ++k) rgb[k] = uint8_t(255.0f * std::sqrt(c3[k] / (1.0f + c3[k])));
            }
            if (bgra) std::swap(rgb[0], rgb[2]);
            row[x * 3 + 0] = rgb[2];
            row[x * 3 + 1] = rgb[1];
            row[x * 3 + 2] = rgb[0];
        }
        std::fwrite(row.data(), 1, stride, f);
    }
    std::fclose(f);
}

#endif  // F1F_LAB
// The lens mask (hidden area) is drawn in screen space: in a narrowed view it would black out the focus image's corners.
// Its first draw is the one draw of a list that clears depth and binds no colour; every other draw with the same vertex
// buffer (the mask's mesh, drawn again later as black colour) is the mask too.
uint32_t mask_skip_all(const Chain& c, SkipSet& skip) {
    uint64_t maskVb = 0;
    for (uint32_t li = 0; li < c.lists.size() && !maskVb; ++li) {
        const ListRec* lr = c.lists[li];
        uint32_t draws = 0, at = 0;
        bool clearDs = false, colour = false;
        uint64_t vb = 0, vbAt = 0;
        for (uint32_t j = 0; j < lr->ops.size(); ++j) {
            const Rec& r = lr->ops[j];
            if (r.op == Op::ClearDsv) clearDs = true;
            if (r.op == Op::OmViews && lr->at<POmViews>(r).count > 0) colour = true;
            if (r.op == Op::Vb && lr->at<PVb>(r).count > 0)
                vb = reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(lr->arena.data() + r.off + sizeof(PVb))
                         ->BufferLocation;
            if (r.op == Op::Draw || r.op == Op::DrawIndexed || r.op == Op::Indirect) {
                ++draws;
                at = j;
                vbAt = vb;
            }
        }
        if (draws == 1 && clearDs && !colour && vbAt) maskVb = vbAt;
    }
    uint32_t n = 0;
    if (!maskVb) return 0;
    for (uint32_t li = 0; li < c.lists.size(); ++li) {
        const ListRec* lr = c.lists[li];
        uint64_t vb = 0;
        for (uint32_t j = 0; j < lr->ops.size(); ++j) {
            const Rec& r = lr->ops[j];
            if (r.op == Op::ClearState) vb = 0;
            if (r.op == Op::Vb && lr->at<PVb>(r).count > 0)
                vb = reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(lr->arena.data() + r.off + sizeof(PVb))
                         ->BufferLocation;
            if ((r.op == Op::Draw || r.op == Op::DrawIndexed) && vb == maskVb) {
                skip.insert({li, j});
                ++n;
            }
        }
    }
    return n;
}

}  // namespace

#ifdef F1F_LAB  // lab: the offline chain test on a captured frame
// eyeTex: the game's eye image (lab: known from the capture). first..last: list numbers as in the outline.
bool focus_chain_test(ID3D12Device* d, uint32_t eye, uint32_t first, uint32_t last, float zoom, ID3D12Resource* eyeTex,
                      const char* outDir) {
    const std::string dir = outDir;
    CreateDirectoryA(outDir, nullptr);
    float scale = 1;
    {
        char ss[32] = {};
        if (GetEnvironmentVariableA("EYECHAIN_SCALE", ss, 32) > 0) scale = float(atof(ss));
        if (eyeTex) {
            const D3D12_RESOURCE_DESC ed = eyeTex->GetDesc();
            size_map_init(uint32_t(ed.Width), ed.Height, scale);
        }
    }
    const std::string tag = (zoom == 1.0f ? std::string("z1") : "z" + std::to_string(int(zoom))) +
                            (scale != 1.0f ? "s" + std::to_string(int(scale * 100 + 0.5f)) : std::string());
    if (fopen_s(&g_log, (dir + "\\chain_" + tag + ".txt").c_str(), "w") != 0) g_log = nullptr;
    Chain c;
    c.d = d;
    uint32_t li = 0;
    for (const Submit& s : submits())
        for (const auto& lr : s.lists) {
            if (li >= first && li <= last) c.lists.push_back(lr.get());
            ++li;
        }
    L("chain: lists %u..%u (%zu), eye %u, zoom %.2f", first, last, c.lists.size(), eye, zoom);
    {
        char mf[32] = {};
        if (GetEnvironmentVariableA("EYECHAIN_MINF", mf, 32) > 0) g_szMinFloat = float(atof(mf));
    }
    if (g_sz.on)
        L("focus size: %.2f of the eye (%u size values mapped)", scale, unsigned(g_sz.w.size() + g_sz.h.size()));
    collect(c);
    if (eyeTex) L("the game's eye image is %s the shadows", c.shadows.count(eyeTex) ? "among" : "NOT among");
    create(c);
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1024, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&c.rtvHeap));
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
    hd.NumDescriptors = 256;
    d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&c.dsvHeap));
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 1024;
    d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&c.uavHeap));

    Exec ex(d);
    fill_buffers(c, ex, nullptr);
    // focus centre: the middle of the eye's own projection is not the image centre; the lab uses the image centre
    remap_descriptors(c, eye, zoom, 0.0f, 0.0f);
    SkipSet skip;
    if (zoom != 1.0f) L("lens mask: %u draws left out in the focus view", mask_skip_all(c, skip));
    {
        // lab: EYECHAIN_VBINFO="29:1" prints the vertex/index buffers and the args of that draw
        char vi[64] = {};
        unsigned vl = 0, vk = 0;
        if (GetEnvironmentVariableA("EYECHAIN_VBINFO", vi, 64) > 0 && sscanf_s(vi, "%u:%u", &vl, &vk) == 2 &&
            vl >= first && vl - first < c.lists.size()) {
            const ListRec* lr = c.lists[vl - first];
            D3D12_VERTEX_BUFFER_VIEW vb{};
            D3D12_INDEX_BUFFER_VIEW ib{};
            unsigned seen = 0;
            for (uint32_t j = 0; j < lr->ops.size(); ++j) {
                const Rec& r = lr->ops[j];
                if (r.op == Op::Vb && lr->at<PVb>(r).count > 0)
                    vb = *reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(lr->arena.data() + r.off + sizeof(PVb));
                if (r.op == Op::Ib && lr->at<PIb>(r).present) ib = lr->at<PIb>(r).view;
                if (r.op == Op::Draw || r.op == Op::DrawIndexed) {
                    if (++seen != vk) continue;
                    const PDraw& x = lr->at<PDraw>(r);
                    L("vbinfo list %u draw %u: %s args %u %u %u %u | vb %llx size %u stride %u | ib %llx size %u fmt "
                      "%u",
                      vl, vk, r.op == Op::Draw ? "Draw" : "DrawIndexed", x.a, x.b, x.c, x.d,
                      (unsigned long long)vb.BufferLocation, vb.SizeInBytes, vb.StrideInBytes,
                      (unsigned long long)ib.BufferLocation, ib.SizeInBytes, ib.Format);
                    std::vector<std::pair<uint64_t, uint32_t>> want{
                        {vb.BufferLocation, (std::min)(vb.SizeInBytes, 256u)}};
                    std::vector<std::vector<uint8_t>> got;
                    if (vb.BufferLocation && read_many(c.d, want, got) && !got[0].empty()) {
                        std::string s;
                        for (size_t o = 0; o + 4 <= got[0].size() && o < 128; o += 4) {
                            float f;
                            std::memcpy(&f, got[0].data() + o, 4);
                            char t[32];
                            std::snprintf(t, sizeof(t), " %.4g", f);
                            s += t;
                        }
                        L("vbinfo data:%s", s.c_str());
                    }
                    // the hidden-area draw for comparison
                }
            }
        }
        // lab: EYECHAIN_SKIPDRAW="29:1,30:2" leaves out the k-th draw of list L (a search aid)
        char sd[256] = {};
        if (GetEnvironmentVariableA("EYECHAIN_SKIPDRAW", sd, 256) > 0) {
            for (char* t = sd; t && *t;) {
                unsigned L0 = 0, k = 0;
                if (sscanf_s(t, "%u:%u", &L0, &k) == 2 && L0 >= first && L0 - first < c.lists.size()) {
                    const ListRec* lr = c.lists[L0 - first];
                    unsigned seen = 0;
                    for (uint32_t j = 0; j < lr->ops.size(); ++j)
                        if (lr->ops[j].op == Op::Draw || lr->ops[j].op == Op::DrawIndexed ||
                            lr->ops[j].op == Op::Dispatch || lr->ops[j].op == Op::Indirect)
                            if (++seen == k) {
                                skip.insert({L0 - first, j});
                                L("search: list %u draw %u (op %u) left out", L0, k, j);
                            }
                }
                t = std::strchr(t, ',');
                if (t) ++t;
            }
        }
    }
    for (int run = 1; run <= 2; ++run) {
        set_initial(c, ex);
        Counts n;
        LARGE_INTEGER t0, t1, fq;
        QueryPerformanceCounter(&t0);
        bool dead = false;
        for (uint32_t li = 0; li < c.lists.size() && !dead; ++li) {
            const ListRec* lr = c.lists[li];
            std::map<ID3D12Resource*, std::vector<D3D12_RESOURCE_STATES>> saved;
            for (auto& kv : c.shadows) saved[kv.first] = kv.second.now;
            auto restore = [&] {
                for (auto& kv : c.shadows) kv.second.now = saved[kv.first];
            };
            for (int attempt = 0; attempt < 16; ++attempt) {
                restore();
                Counts tmp;
                replay_list(c, ex.l, lr, li, tmp, skip, ~0u);
                if (SUCCEEDED(ex.l->Close())) {
                    n.draws += tmp.draws;
                    n.dispatches += tmp.dispatches;
                    n.barriers += tmp.barriers;
                    n.copies += tmp.copies;
                    n.clears += tmp.clears;
                    n.imm += tmp.imm;
                    n.skippedWrites += tmp.skippedWrites;
                    if (!ex.submit("list")) {
                        L("  device lost in list %u", first + li);
                        dead = true;
                    }
                    break;
                }
                ex.a->Reset();
                ex.l->Reset(ex.a, nullptr);
                // find the first op that makes Close fail
                uint32_t lo = 0, hi = uint32_t(lr->ops.size());
                while (hi - lo > 1) {
                    const uint32_t mid = (lo + hi) / 2;
                    restore();
                    replay_list(c, ex.l, lr, li, tmp, skip, mid);
                    const bool ok = SUCCEEDED(ex.l->Close());
                    ex.a->Reset();
                    ex.l->Reset(ex.a, nullptr);
                    (ok ? lo : hi) = mid;
                }
                const uint32_t bad = hi - 1;
                skip.insert({li, bad});
                const Rec& r = lr->ops[bad];
                std::string det;
                if (r.op == Op::Barrier) {
                    const PBarriers& b = lr->at<PBarriers>(r);
                    const auto* bs = reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(lr->arena.data() + r.off + 8);
                    for (uint32_t i = 0; i < b.count && i < 6; ++i) {
                        char t[220];
                        auto it = c.shadows.find(bs[i].Transition.pResource);
                        std::snprintf(t, sizeof(t), " [type %u flags %u sub %u %x->%x shadow %s subs %u buf %d]",
                                      bs[i].Type, bs[i].Flags, bs[i].Transition.Subresource,
                                      bs[i].Transition.StateBefore, bs[i].Transition.StateAfter,
                                      it == c.shadows.end() ? "no" : "yes",
                                      it == c.shadows.end() ? 0u : it->second.subs,
                                      it == c.shadows.end() ? -1 : int(it->second.buffer));
                        det += t;
                    }
                }
                L("  list %u op %u (%s) refused by Close, left out%s", first + li, bad, op_name(r.op), det.c_str());
            }
        }
        QueryPerformanceCounter(&t1);
        QueryPerformanceFrequency(&fq);
        L("run %d: %u draws, %u dispatches, %u barriers, %u copies, %u clears, %u buffer writes; %u writes left out "
          "(no shadow); "
          "%.1f ms with a wait after every list",
          run, n.draws, n.dispatches, n.barriers, n.copies, n.clears, n.imm, n.skippedWrites,
          1000.0 * double(t1.QuadPart - t0.QuadPart) / double(fq.QuadPart));
        if (dead) {
            if (g_log) std::fclose(g_log);
            g_log = nullptr;
            return false;
        }
    }
    // run 3: the whole chain in one command list and one submit, timed on the GPU (what a frame would cost)
    {
        set_initial(c, ex);
        ID3D12QueryHeap* qh = nullptr;
        D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
        d->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh));
        ID3D12Resource* rb = make_buffer(d, D3D12_HEAP_TYPE_READBACK, 16, D3D12_RESOURCE_STATE_COPY_DEST);
        Counts n;
        ex.l->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        for (uint32_t li = 0; li < c.lists.size(); ++li) replay_list(c, ex.l, c.lists[li], li, n, skip, ~0u);
        ex.l->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
        ex.l->ResolveQueryData(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, rb, 0);
        if (SUCCEEDED(ex.l->Close()) && ex.submit("timed")) {
            uint64_t* t = nullptr;
            UINT64 hz = 1;
            ex.q->GetTimestampFrequency(&hz);
            if (SUCCEEDED(rb->Map(0, nullptr, reinterpret_cast<void**>(&t)))) {
                L("run 3 (one list, one submit): %.2f ms on the GPU for the whole chain",
                  1000.0 * double(t[1] - t[0]) / double(hz));
                rb->Unmap(0, nullptr);
            }
        } else {
            L("run 3: one-list replay refused");
            ex.a->Reset();
            ex.l->Reset(ex.a, nullptr);
        }
        if (rb) rb->Release();
        if (qh) qh->Release();
    }
    // every shadow texture: how much is in it (mip 0), next to the game's own copy
    {
        // the game resources' states at the end of the recording
        std::map<ID3D12Resource*, D3D12_RESOURCE_STATES> last;
        for (const Submit& s : submits())
            for (const auto& lr : s.lists)
                for (const Rec& r : lr->ops) {
                    if (r.op != Op::Barrier) continue;
                    const PBarriers& b = lr->at<PBarriers>(r);
                    const auto* bs = reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(lr->arena.data() + r.off + 8);
                    for (uint32_t i = 0; i < b.count; ++i)
                        if (bs[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION &&
                            !(bs[i].Flags & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY) &&
                            (bs[i].Transition.Subresource == 0 ||
                             bs[i].Transition.Subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES))
                            last[bs[i].Transition.pResource] = bs[i].Transition.StateAfter;
                }
        auto stats = [](const Image& im, double& nzPct, double& mean) {
            double sum = 0;
            uint64_t nz = 0, cnt = 0;
            const size_t step = size_t(im.bpp) * 97;
            for (size_t i = 0; i + im.bpp <= im.px.size(); i += step, ++cnt) {
                uint64_t v = 0;
                std::memcpy(&v, im.px.data() + i, im.bpp < 8 ? im.bpp : 8);
                if (v) ++nz;
                sum += im.px[i + (im.bpp > 1 ? 1 : 0)];
            }
            nzPct = cnt ? 100.0 * nz / cnt : 0;
            mean = cnt ? sum / cnt : 0;
        };
        std::vector<std::pair<uint32_t, ID3D12Resource*>> order;
        for (auto& kv : c.shadows) order.emplace_back(c.firstList[kv.first], kv.first);
        std::sort(order.begin(), order.end());
        int idx = 0;
        for (const auto& o : order) {
            Shadow& s = c.shadows[o.second];
            if (s.buffer || s.desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || s.desc.SampleDesc.Count != 1)
                continue;
            Image ours, game;
            const D3D12_RESOURCE_STATES st = s.now[0];
            double oNz = -1, oMean = -1, gNz = -1, gMean = -1;
            if (st != D3D12_RESOURCE_STATE_COMMON && read_tex(c, ex, s.res, st, ours)) stats(ours, oNz, oMean);
            auto lt = last.find(o.second);
            const D3D12_RESOURCE_STATES gs = lt == last.end() ? D3D12_RESOURCE_STATE_COMMON : lt->second;
            if (!(s.desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) && read_tex(c, ex, o.second, gs, game))
                stats(game, gNz, gMean);
            if (s.scaled && !ours.px.empty() && GetEnvironmentVariableA("EYECHAIN_DUMP", nullptr, 0) > 0)
                write_bmp(dir + "\\tex_" + std::to_string(idx) + ".bmp", ours);
            L("  tex %d (first in list %u): %llux%u fmt %u flags %x arr %u mips %u | ours: nonzero %.1f %% mean %.1f | "
              "game: nonzero %.1f %% mean %.1f",
              idx, first + o.first - 1, (unsigned long long)s.desc.Width, s.desc.Height, s.desc.Format, s.desc.Flags,
              s.desc.DepthOrArraySize, s.desc.MipLevels, oNz, oMean, gNz, gMean);
            ++idx;
        }
    }
    // the result
    if (eyeTex && c.shadows.count(eyeTex)) {
        Shadow& s = c.shadows[eyeTex];
        Image ours, game;
        if (read_tex(c, ex, s.res, s.now[0], ours) &&
            read_tex(c, ex, eyeTex, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, game)) {
            uint64_t diff = 0, sum = 0;
            for (size_t i = 0; i + 4 <= ours.px.size() && i + 4 <= game.px.size(); i += 4) {
                int dd = 0;
                for (int k = 0; k < 3; ++k) dd += std::abs(int(ours.px[i + k]) - int(game.px[i + k]));
                if (dd) {
                    ++diff;
                    sum += dd;
                }
            }
            const double total = double(ours.w) * ours.h;
            L("eye image (fmt %u %ux%u): %llu pixels differ from the game's (%.3f %%), mean diff %.4f per channel",
              ours.fmt, ours.w, ours.h, (unsigned long long)diff, 100.0 * diff / total, sum / (3.0 * total));
            write_bmp(dir + "\\chain_" + tag + "_eye.bmp", ours);
            if (zoom == 1.0f) write_bmp(dir + "\\game_eye.bmp", game);
        }
    }
    if (g_log) std::fclose(g_log);
    g_log = nullptr;
    return true;
}

#endif  // F1F_LAB
// ---- Milestone 5: the chain live, every frame ----
// The recorder keeps recording the game's lists; right after the submit in which the game writes its eye image, the
// whole chain up to that list is replayed into the shadows on the game's own queue (no CPU wait), with this frame's
// camera narrowed. The shadow of the eye image is the focus image.
namespace {

struct Live {
    ID3D12Device* d = nullptr;
    ID3D12Resource* eyeTex = nullptr;
    uint32_t eye = 0;
    float zoom = 2, cx = 0, cy = 0;
    bool busy = false, done = false, ready = false, broken = false;
    bool scanNext = true;  // views must be moved by a scan (new shadows); else the descriptor hooks do it
    Chain c;
    Exec* ex = nullptr;  // one-time work (fills, first states), waited on
    static const int kRing = 3;
    ID3D12CommandAllocator* a[kRing] = {};
    ID3D12GraphicsCommandList* l = nullptr;
    ID3D12Fence* f = nullptr;
    uint64_t v = 0, slotV[kRing] = {};
    bool slotTimed[kRing] = {};
    ID3D12Resource* cam[kRing] = {};
    uint8_t* camMap[kRing] = {};
    uint64_t camSize = 0;
    ID3D12QueryHeap* qh = nullptr;
    ID3D12Resource* qrb = nullptr;
    ID3D12CommandQueue* q = nullptr;
    uint32_t frames = 0, ran = 0, refused = 0, noWriter = 0;
    uint32_t firstList = 0;  // lists of the frame before this one are not part of the chain
    double cpuMs = 0, gpuMs = 0, gpuMax = 0;
    uint32_t gpuN = 0;
    // The safety stop: the last ~3 s of frames (setup runs left out); refusals in a row
    double winCpu = 0, winGpu = 0;
    uint32_t winFrames = 0, winSetup = 0, refusedRow = 0;
    uint32_t windows = 0, badWindows = 0;
    // The fixation read (the convergence distance): 3x3 texels of the left focus view's scene depth, read back a frame later
    ID3D12Resource* fixRb[kRing] = {};
    bool fixPending[kRing] = {};
    float fixTan[kRing][2] = {};
    bool camOk[2] = {};
    // The guard band (the mod's guard_percent, at the start): the focus views drawn this much wider and higher than the
    // box, at the same pixel density, and their middle (the box) handed on: effects that break at an image's edge stay
    // outside what is shown. 1: none.
    float guard = 1;
    float zr = 0, zrY = 0;               // this run's zoom as drawn (the box's zoom over the guard)
    bool leftSkipped = false;            // this frame's left eye ran without a camera: not replayed
    bool camGate = false;                // the last run waited for a camera (logged when it changes)
    float zoomUsed = 0, zoomUsedY = 0;   // the zoom the focus image was last drawn with (under gazeMutex)
    float zoomY = 0;                     // the vertical zoom (0: as zoom)
    std::string stopWhy;                 // the safety stop's reason (empty: running)
    ID3D12Resource* fixDepth = nullptr;  // the game's scene depth (its shadow is read)
    bool fixSearched = false;
    uint32_t fixBits = 0;  // 32: float, 24: D24 unorm
    bool setupRun = false;
    ID3D12Resource* out = nullptr;  // the focus image as Sim-QVFR takes it: both eyes side by side
    std::atomic<bool> outReady{false};
    float scaleSet = -1;                // the focus image's size share (set by the mod; -1: EYECHAIN_SCALE)
    ID3D12Resource* eyeTex2 = nullptr;  // the right eye's image (null: the left one fills both halves)
    bool doneR = false, rightRan = false;
    size_t writer0 = ~size_t(0);  // this frame: the list (counted from the frame's start) that wrote the left eye
    bool rightLater = false;      // the right eye is finished in a later list than the left (F1 25); else the same list
    std::mutex gazeMutex;
    float gaze[2][2] = {};      // the latest gaze per eye: the box centre off the eye's forward axis, in its NDC
    float gazeUsed[2][2] = {};  // what the last chain of each eye drew with (what the focus image shows)
};
Live g_live;

// What the descriptor hooks read (published whole, never changed in place).
std::atomic<const std::unordered_map<ID3D12Resource*, ID3D12Resource*>*> g_shMap{nullptr};
std::atomic<const std::vector<VaRange>*> g_vaMap{nullptr};
ID3D12Resource* redirect_res(ID3D12Resource* r) {
    const auto* m = g_shMap.load();
    if (!m || !r) return nullptr;
    auto it = m->find(r);
    return it == m->end() ? nullptr : it->second;
}
uint64_t redirect_va(uint64_t v) {
    const auto* m = g_vaMap.load();
    if (m)
        for (const VaRange& x : *m)
            if (v >= x.start && v < x.start + x.size) return x.to + (v - x.start);
    return v;
}
void publish(const Chain& c) {
    auto* sm = new std::unordered_map<ID3D12Resource*, ID3D12Resource*>();
    for (const auto& kv : c.shadows) (*sm)[kv.first] = kv.second.res;
    g_shMap.store(sm);  // the old ones are left (rare, small)
    g_vaMap.store(new std::vector<VaRange>(c.vas));
    set_redirect(&redirect_res, &redirect_va);
}

bool writes(const ListRec* lr, ID3D12Resource* t) {
    for (const Rec& r : lr->ops) {
        if (r.op == Op::OmViews) {
            const POmViews& o = lr->at<POmViews>(r);
            const ViewSnap* vs = reinterpret_cast<const ViewSnap*>(lr->arena.data() + r.off + sizeof(POmViews));
            for (uint32_t i = 0; i < o.count; ++i)
                if (vs[i].resource == t) return true;
        } else if (r.op == Op::ClearView) {
            if (lr->at<ViewSnap>(r).resource == t) return true;
        } else if (r.op == Op::Barrier) {
            const PBarriers& b = lr->at<PBarriers>(r);
            const auto* bs = reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(lr->arena.data() + r.off + 8);
            for (uint32_t i = 0; i < b.count; ++i)
                if (bs[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION && bs[i].Transition.pResource == t &&
                    (bs[i].Transition.StateAfter &
                     (D3D12_RESOURCE_STATE_RENDER_TARGET | D3D12_RESOURCE_STATE_UNORDERED_ACCESS |
                      D3D12_RESOURCE_STATE_COPY_DEST)))
                    return true;
        }
    }
    return false;
}

// The lens mask (see focus_chain_test): the one draw of a list that clears depth and binds no colour.
void mask_skip(const Chain& c, SkipSet& skip) {
    skip.clear();
    mask_skip_all(c, skip);
}

bool live_setup() {
    Live& g = g_live;
    Chain& c = g.c;
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1024, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    g.d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&c.rtvHeap));
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
    hd.NumDescriptors = 256;
    g.d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&c.dsvHeap));
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 1024;
    g.d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&c.uavHeap));
    g.ex = new Exec(g.d);
    for (int i = 0; i < Live::kRing; ++i) {
        g.d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.a[i]));
        g.camSize = uint64_t(16) << 20;
        g.cam[i] = make_buffer(g.d, D3D12_HEAP_TYPE_UPLOAD, g.camSize, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (g.cam[i]) g.cam[i]->Map(0, nullptr, reinterpret_cast<void**>(&g.camMap[i]));
    }
    g.d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.a[0], nullptr, IID_PPV_ARGS(&g.l));
    g.l->Close();
    g.d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.f));
    D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2 * Live::kRing, 0};
    g.d->CreateQueryHeap(&qd, IID_PPV_ARGS(&g.qh));
    g.qrb = make_buffer(g.d, D3D12_HEAP_TYPE_READBACK, 16 * Live::kRing, D3D12_RESOURCE_STATE_COPY_DEST);
    return g.l && g.f && g.qh && g.qrb && g.cam[0];
}

// The safety stop: no focus image from here on; the core then shows the game's eyes as they are (sharp only at the
// periphery's resolution) instead of a frame held up by the focus views or a broken one.
void live_stop(const char* why) {
    Live& g = g_live;
    if (g.broken) return;
    g.broken = true;
    g.outReady = false;
    g.stopWhy = why;
    const bool qq = g_quiet;
    g_quiet = false;
    L("live: STOPPED: %s; the focus views are off until the game restarts", why);
    g_quiet = qq;
}

void wait_value(Live& g, uint64_t v) {
    if (!v || g.f->GetCompletedValue() >= v) return;
    HANDLE ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    g.f->SetEventOnCompletion(v, ev);
    WaitForSingleObject(ev, 10000);
    CloseHandle(ev);
}

// Before a run: the copies of resources the game destroyed since the last one go (see FreedTag). Our earlier runs are
// waited for first; the RTV/DSV caches (keyed by the game's resource) start again, as do the views mirrored.
// False: the focus views stopped (the game destroyed an eye image).
bool drop_freed(Live& g) {
    std::vector<ID3D12Resource*> fr;
    {
        std::lock_guard<std::mutex> lk(g_freedMutex);
        fr.swap(g_freed);
    }
    if (fr.empty()) return true;
    Chain& c = g.c;
    for (ID3D12Resource* p : fr)
        if (p == g.eyeTex || (g.eyeTex2 && p == g.eyeTex2)) {
            live_stop("the game destroyed an eye image it drew into (a new session or a new eye size)");
            return false;
        }
    bool any = false;
    for (ID3D12Resource* p : fr) any = any || c.shadows.count(p);
    if (!any) return true;
    if (g.f) wait_value(g, g.v);
    uint32_t n = 0;
    for (ID3D12Resource* p : fr) {
        auto it = c.shadows.find(p);
        if (it == c.shadows.end()) continue;
        Shadow& s = it->second;
        if (s.res) {
            const uint64_t to = s.buffer ? s.res->GetGPUVirtualAddress() : 0;
            if (to)
                c.vas.erase(std::remove_if(c.vas.begin(), c.vas.end(), [&](const VaRange& x) { return x.to == to; }),
                            c.vas.end());
            s.res->Release();
        }
        c.shadows.erase(it);
        c.firstList.erase(p);
        if (p == g.fixDepth) g.fixDepth = nullptr, g.fixSearched = false;
        ++n;
    }
    c.rtv.clear();
    c.dsv.clear();
    c.uavCpu.clear();
    c.nRtv = c.nDsv = 0;
    publish(c);
    g.scanNext = true;
    const bool qq = g_quiet;
    g_quiet = false;
    L("live: frame %u: the game destroyed %u resources the focus views had copies of: their copies dropped", g.frames,
      n);
    g_quiet = qq;
    return true;
}

// ---- The fixation distance (Sim-QVFR's convergence: both eyes' boxes meet where the player looks) ----
// Where to read: the left eye's gaze with no convergence, as tangents (Sim-QVFR's qvfr_set_fixation_aim), else the
// left box's centre. The answer: metres along that ray, 0 until a read came back.
std::atomic<float> g_aimX{0}, g_aimY{0};
std::atomic<bool> g_aimValid{false};
std::atomic<double> g_fixM{0};
// Live settings from Sim-QVFR's headset menu: the focus box's zoom (0: none pending), Stock (no focus views).
std::atomic<float> g_zoomNext{0}, g_zoomNextY{0};
std::atomic<float> g_mipBias{0};  // the focus views' sampler mip bias (0: the game's samplers as they are)
std::atomic<bool> g_paused{false};

// The game's scene depth for the left eye: of the depth targets the size of the eye image, the one bound most often.
void fix_find_depth(Live& g) {
    g.fixSearched = true;
    const D3D12_RESOURCE_DESC ed = g.eyeTex->GetDesc();
    std::map<ID3D12Resource*, uint32_t> binds;
    std::set<ID3D12Resource*> notLeft;
    for (const ListRec* lr : g.c.lists)
        for (const Rec& r : lr->ops) {
            if (r.op != Op::OmViews) continue;
            const POmViews& o = lr->at<POmViews>(r);
            if (!o.hasDsv) continue;
            const ViewSnap* vs = reinterpret_cast<const ViewSnap*>(lr->arena.data() + r.off + sizeof(POmViews));
            ID3D12Resource* d = vs[o.count].resource;
            // bound with the left eye's image: that eye's for certain; with the right one's: not this eye's
            bool left = false, right = false;
            for (uint32_t i = 0; i < o.count; ++i) {
                left |= vs[i].resource == g.eyeTex;
                right |= g.eyeTex2 && vs[i].resource == g.eyeTex2;
            }
            if (right) {
                notLeft.insert(d);
                continue;
            }
            auto it = g.c.shadows.find(d);
            if (it == g.c.shadows.end()) continue;
            const D3D12_RESOURCE_DESC& sd = it->second.desc;
            if (sd.Width == ed.Width && sd.Height == ed.Height && sd.SampleDesc.Count == 1) binds[d] += left ? 1000 : 1;
        }
    uint32_t best = 0;
    for (const auto& kv : binds)
        if (!notLeft.count(kv.first) && kv.second > best) best = kv.second, g.fixDepth = kv.first;
    g.fixBits = 0;
    if (g.fixDepth) {
        switch (g.c.shadows[g.fixDepth].desc.Format) {
            case DXGI_FORMAT_D32_FLOAT:
            case DXGI_FORMAT_R32_TYPELESS:
            case DXGI_FORMAT_R32_FLOAT:
            case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
            case DXGI_FORMAT_R32G8X24_TYPELESS:
                g.fixBits = 32;
                break;
            case DXGI_FORMAT_D24_UNORM_S8_UINT:
            case DXGI_FORMAT_R24G8_TYPELESS:
                g.fixBits = 24;
                break;
            default:
                break;
        }
    }
    const bool qq = g_quiet;
    g_quiet = false;
    if (!g.fixDepth)
        L("fixation: no scene depth of the eye's size found: the boxes stay parallel");
    else
        L("fixation: the scene depth is %p (format %u, bound %u times)%s", (void*)g.fixDepth,
          unsigned(g.c.shadows[g.fixDepth].desc.Format), best,
          g.fixBits ? "" : ": a format not read, the boxes stay parallel");
    g_quiet = qq;
}

// Into the left eye's list, after its replay: the 3x3 texels round the aim, copied to this slot's readback buffer.
void fix_record(Live& g, int slot) {
    if (!g.fixSearched) fix_find_depth(g);
    g.fixPending[slot] = false;
    if (!g.fixBits || !g_axis[0].ok) return;
    auto it = g.c.shadows.find(g.fixDepth);
    if (it == g.c.shadows.end() || it->second.buffer) return;
    Shadow& s = it->second;
    const D3D12_RESOURCE_DESC rd = s.res->GetDesc();
    float tx = g_aimX.load(), ty = g_aimY.load();
    const EyeAxis& a = g_axis[0];
    if (!g_aimValid.load()) {  // the box's centre
        tx = g.cx / a.xs, ty = g.cy / a.ys;
    }
    // the focus view's NDC of that direction: narrowed round the box's centre (gaze + forward axis)
    const float fx = g.zr * (a.xs * tx - g.cx), fy = g.zrY * (a.ys * ty - g.cy);  // in the image as drawn
    if (std::fabs(fx) > 0.98f || std::fabs(fy) > 0.98f) return;                   // outside the left focus view
    const int W = int(rd.Width), H = int(rd.Height);
    const int px = int((fx + 1) * 0.5f * W), py = int((1 - fy) * 0.5f * H);
    const int step = (std::max)(2, W / 150);
    if (!g.fixRb[slot])
        g.fixRb[slot] = make_buffer(g.d, D3D12_HEAP_TYPE_READBACK, 9 * 512, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!g.fixRb[slot]) return;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT rows = 0;
    UINT64 rowBytes = 0, total = 0;
    g.d->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &rows, &rowBytes, &total);
    to_state(g.c, g.l, s, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE,
             D3D12_RESOURCE_STATE_COMMON);
    for (int k = 0; k < 9; ++k) {
        const int x = (std::min)((std::max)(px + (k % 3 - 1) * step, 0), W - 1);
        const int y = (std::min)((std::max)(py + (k / 3 - 1) * step, 0), H - 1);
        D3D12_TEXTURE_COPY_LOCATION src{s.res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        src.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION dst{g.fixRb[slot], D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
        dst.PlacedFootprint.Offset = uint64_t(k) * 512;
        dst.PlacedFootprint.Footprint = fp.Footprint;
        dst.PlacedFootprint.Footprint.Width = 1;
        dst.PlacedFootprint.Footprint.Height = 1;
        dst.PlacedFootprint.Footprint.Depth = 1;
        dst.PlacedFootprint.Footprint.RowPitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
        const D3D12_BOX box{UINT(x), UINT(y), 0, UINT(x + 1), UINT(y + 1), 1};
        g.l->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
    }
    g.fixPending[slot] = true;
    g.fixTan[slot][0] = tx, g.fixTan[slot][1] = ty;
}

// This slot's read, once its list is done (the slot's fence was waited for): metres along the aim's ray.
void fix_take(Live& g, int slot) {
    if (!g.fixPending[slot] || !g.fixRb[slot]) return;
    g.fixPending[slot] = false;
    uint8_t* p = nullptr;
    const D3D12_RANGE rr{0, 9 * 512};
    if (FAILED(g.fixRb[slot]->Map(0, &rr, reinterpret_cast<void**>(&p))) || !p) return;
    float m[9];
    for (int k = 0; k < 9; ++k) {
        uint32_t v = 0;
        std::memcpy(&v, p + k * 512, 4);
        float d = 0;
        if (g.fixBits == 32)
            std::memcpy(&d, &v, 4);
        else
            d = float(v & 0xffffff) / 16777215.0f;
        // reversed Z, infinite far plane, F1 25's near plane 0.03 (the matcher's): depth = near / z; 0 is the sky
        const float tx = g.fixTan[slot][0], ty = g.fixTan[slot][1];
        m[k] = d > 1e-7f ? (0.03f / d) * std::sqrt(1 + tx * tx + ty * ty) : 10000.0f;
    }
    const D3D12_RANGE none{0, 0};
    g.fixRb[slot]->Unmap(0, &none);
    std::nth_element(m, m + 4, m + 9);
    g_fixM.store((std::min)(10000.0f, (std::max)(0.2f, m[4])));
    static int said = 0;
    if (said < 5 && g_log) {
        ++said;
        const bool qq = g_quiet;
        g_quiet = false;
        L("fixation: %.2f m (aim %.3f, %.3f)", m[4], g.fixTan[slot][0], g.fixTan[slot][1]);
        g_quiet = qq;
    }
}

// The live replay with a net: a fault in it (an access violation, in this mod or in the driver it calls) stops the
// focus views instead of the game. What it caught is kept for the log.
DWORD g_faultCode = 0;
void* g_faultAt = nullptr;
int replay_filter(EXCEPTION_POINTERS* e) {
    const DWORD k = e->ExceptionRecord->ExceptionCode;
    if (k != EXCEPTION_ACCESS_VIOLATION && k != EXCEPTION_IN_PAGE_ERROR && k != EXCEPTION_ILLEGAL_INSTRUCTION &&
        k != EXCEPTION_PRIV_INSTRUCTION && k != EXCEPTION_INT_DIVIDE_BY_ZERO && k != EXCEPTION_ARRAY_BOUNDS_EXCEEDED)
        return EXCEPTION_CONTINUE_SEARCH;
    g_faultCode = k;
    g_faultAt = e->ExceptionRecord->ExceptionAddress;
    return EXCEPTION_EXECUTE_HANDLER;
}
void replay_all(Chain& c, ID3D12GraphicsCommandList* l, Counts& n, const SkipSet& skip) {
    const uint32_t most = g_test.maxLists ? g_test.maxLists : ~0u;  // the test switch: the chain's first lists only
    for (uint32_t li = 0; li < c.lists.size() && li < most; ++li) replay_list(c, l, c.lists[li], li, n, skip, ~0u);
}
bool replay_guarded(Chain& c, ID3D12GraphicsCommandList* l, Counts& n, const SkipSet& skip) {
    __try {
        replay_all(c, l, n, skip);
        return true;
    } __except (replay_filter(GetExceptionInformation())) {
        return false;
    }
}
// "module+0xoffset" for an address
std::string where_in(void* at) {
    HMODULE m = nullptr;
    char name[MAX_PATH] = "?";
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCSTR>(at), &m) &&
        GetModuleFileNameA(m, name, MAX_PATH)) {
        const char* base = std::strrchr(name, '\\');
        char out[MAX_PATH + 32];
        std::snprintf(out, sizeof(out), "%s+0x%llx", base ? base + 1 : name,
                      (unsigned long long)(reinterpret_cast<uintptr_t>(at) - reinterpret_cast<uintptr_t>(m)));
        return out;
    }
    char out[32];
    std::snprintf(out, sizeof(out), "0x%p", at);
    return out;
}

// The replay watch: a replay still running after 1 s (a hang, or the game's own crash handler at work) writes where it
// is, so a lost game still leaves its spot in the log.
void replay_watch_start() {
    static bool started = false;
    if (started) return;
    started = true;
    HANDLE t = CreateThread(
        nullptr, 0,
        [](LPVOID) -> DWORD {
            LARGE_INTEGER fr;
            QueryPerformanceFrequency(&fr);
            int64_t told = 0;
            int toldN = 0;
            for (;;) {
                Sleep(250);
                const int64_t t0 = g_replayT0.load();
                if (!t0) continue;
                if (t0 != told) {
                    told = t0;
                    toldN = 0;
                }
                LARGE_INTEGER now;
                QueryPerformanceCounter(&now);
                const double ms = 1000.0 * double(now.QuadPart - t0) / double(fr.QuadPart);
                if (toldN < 3 && ms > 1000.0 * (toldN + 1) && g_log) {
                    ++toldN;
                    const uint64_t k = g_crumb.load();
                    std::fprintf(g_log, "replay watch: the replay still runs after %.0f ms, at list %u op %u (%s)\n",
                                 ms, crumb_list(k), crumb_op(k), op_name(crumb_type(k)));
                    std::fflush(g_log);
                }
            }
        },
        nullptr, 0, nullptr);
    if (t) CloseHandle(t);
}

void live_run(ID3D12CommandQueue* q, std::vector<const ListRec*>& lists, bool partial = false) {
    Live& g = g_live;
    LARGE_INTEGER t0, t1, fq;
    QueryPerformanceCounter(&t0);
    TrailScope trailScope("live run");
    auto step = [&](const char* w) {
        trail(w);
        if (g.frames < 6 && g_log) {
            LARGE_INTEGER tn, fr;
            QueryPerformanceCounter(&tn);
            QueryPerformanceFrequency(&fr);
            std::fprintf(g_log, "  step: %s at %.1f ms\n", w,
                         1000.0 * double(tn.QuadPart - t0.QuadPart) / double(fr.QuadPart));
            std::fflush(g_log);
        }
    };
    step("enter");
    Chain& c = g.c;
    g.q = q;
    if (!drop_freed(g)) return;
    c.lists = lists;
    const size_t had = c.shadows.size();
    g_quiet = g.ready;
    collect(c);
    step("collected");
    if (!g.ready || c.shadows.size() != had) {
        g_quiet = false;
        if (g.ready) L("frame %u: %zu new resources to shadow", g.frames, c.shadows.size() - had);
        g.setupRun = true;
        create(c);
        const bool filled = fill_buffers(c, *g.ex, q);
        if (filled) set_initial(c, *g.ex);
        const HRESULT rr = g.d->GetDeviceRemovedReason();
        if (!filled || rr != S_OK) {
            if (g_trail) g_trail->removed = int32_t(rr);
            char why[128];
            std::snprintf(why, sizeof(why), "making the copies failed (device 0x%08X)", unsigned(rr));
            live_stop(why);
            return;
        }
        g.ready = true;
        publish(c);
        g.scanNext = true;
    }
    step("shadows ready");
    g_quiet = true;
    SkipSet skip;
    if (g.zoom != 1.0f) mask_skip(c, skip);

    const int slot = int(g.ran % Live::kRing);
    wait_value(g, g.slotV[slot]);
    fix_take(g, slot);
    if (g.slotTimed[slot]) {
        uint64_t* t = nullptr;
        const D3D12_RANGE rr{size_t(slot) * 16, size_t(slot) * 16 + 16};
        if (SUCCEEDED(g.qrb->Map(0, &rr, reinterpret_cast<void**>(&t)))) {
            UINT64 hz = 1;
            q->GetTimestampFrequency(&hz);
            const double ms = 1000.0 * double(t[slot * 2 + 1] - t[slot * 2]) / double(hz);
            g.gpuMs += ms;
            g.gpuMax = (std::max)(g.gpuMax, ms);
            g.winGpu += ms;
            ++g.gpuN;
            const D3D12_RANGE none{0, 0};
            g.qrb->Unmap(0, &none);
        }
    }
    g.a[slot]->Reset();
    g.l->Reset(g.a[slot], nullptr);
    step("remap");
    {
        std::lock_guard<std::mutex> lk(g.gazeMutex);
        const float zoomNext = g_zoomNext.exchange(0.0f),
                    zoomNextY = g_zoomNextY.exchange(0.0f);  // the focus box's size, changed live
        if (zoomNext > 0) g.zoom = zoomNext;
        if (zoomNextY > 0) g.zoomY = zoomNextY;
        if (g.zoomY <= 0) g.zoomY = g.zoom;
        // drawn wider by the guard band (the box is the middle of the image)
        g.zr = g.guard > 1.0f ? g.zoom / g.guard : g.zoom;
        g.zrY = g.guard > 1.0f ? g.zoomY / g.guard : g.zoomY;
        g_zoomY = g.zrY;
        g.cx = g.gaze[g.eye][0];
        g.cy = g.gaze[g.eye][1];
    }
    // the mip bias (the mod's mip_bias, live): applied between replays only
    {
        const SamplerBias sb = sampler_bias_apply(g_mipBias.load());
        if (sb.changed) {
            const bool qq = g_quiet;
            g_quiet = false;
            if (!sb.hooked)
                L("live: mip bias: the samplers aren't hooked; no bias");
            else if (g_mipBias.load() == 0.0f)
                L("live: mip bias off: the game's samplers as they are");
            else
                L("live: mip bias %.2f: %u of %u sampler heaps mirrored, %u samplers biased%s", g_mipBias.load(),
                  sb.mirrored, sb.heaps, sb.samplers,
                  sb.heaps ? "" : " (the game has no sampler heap: its samplers are in its root signatures, unbiased)");
            g_quiet = qq;
        }
    }
    g_camHits = 0;
    remap_descriptors(c, g.eye, g.zr, g.cx, g.cy, g.cam[slot], g.camMap[slot], g.camSize, true, g.scanNext);
    g.camOk[g.eye] = g_camHits > 0 || g.zr == 1.0f;
    g.scanNext = false;
    step("remapped");
    // No camera (a loading screen, a menu): nothing replayed, the game's eyes go on as they are. The right eye's own
    // pass goes on from the left chain's shadows, so it waits for a left eye that ran in this frame.
    {
        // (the test switch stage 2 ends here too: the copies made and the camera looked for, nothing replayed)
        const bool noCam = !g.camOk[g.eye] || (g.eye == 1 && partial && g.leftSkipped) || g_test.stage < 3;
        if (g.eye == 0) g.leftSkipped = noCam;
        if (noCam != g.camGate) {
            g.camGate = noCam;
            const bool qq = g_quiet;
            g_quiet = false;
            L(noCam && g.camOk[g.eye]
                  ? "live: frame %u: the game's camera found; nothing replayed (test switch: stage 2)"
              : noCam ? "live: frame %u: no camera of the game's (a loading screen or a menu): the focus views wait"
                      : "live: frame %u: the game's camera found: the focus views are drawn",
              g.frames);
            g_quiet = qq;
        }
        if (noCam) {
            g.l->Close();
            g.slotTimed[slot] = false;
            g.fixPending[slot] = false;
            g.outReady = false;
            return;
        }
    }

    std::map<ID3D12Resource*, std::vector<D3D12_RESOURCE_STATES>> saved;
    for (auto& kv : c.shadows) saved[kv.first] = kv.second.now;
    // back to the states the chain starts in (a partial run goes on from where the last one left the shadows)
    if (!partial)
        for (auto& kv : c.shadows) {
            Shadow& s = kv.second;
            for (uint32_t k = 0; k < s.subs; ++k)
                to_state(c, g.l, s, s.subs == 1 ? D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES : k, s.initial[k],
                         D3D12_RESOURCE_STATE_COMMON);
        }
    g.l->EndQuery(g.qh, D3D12_QUERY_TYPE_TIMESTAMP, UINT(slot * 2));
    step("replay");
    Counts n;
#ifdef F1F_LAB
    // lab: GPU time per list, once (EYE_LISTTIME=<run number>)
    static ID3D12QueryHeap* lqh = nullptr;
    static ID3D12Resource* lrb = nullptr;
    char ltv[16] = {};
    const bool listTime = GetEnvironmentVariableA("EYE_LISTTIME", ltv, 16) > 0 && g.ran == uint64_t(atoi(ltv));
    if (listTime && !lqh) {
        D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 1024, 0};
        g.d->CreateQueryHeap(&qd, IID_PPV_ARGS(&lqh));
        lrb = make_buffer(g.d, D3D12_HEAP_TYPE_READBACK, 8192, D3D12_RESOURCE_STATE_COPY_DEST);
    }
    for (uint32_t li = 0; li < c.lists.size(); ++li) {
        if (listTime && li < 1000) g.l->EndQuery(lqh, D3D12_QUERY_TYPE_TIMESTAMP, li);
        replay_list(c, g.l, c.lists[li], li, n, skip, ~0u);
    }
    if (listTime) {
        const UINT nl = UINT((std::min)(c.lists.size(), size_t(1000)));
        g.l->EndQuery(lqh, D3D12_QUERY_TYPE_TIMESTAMP, nl);
        g.l->ResolveQueryData(lqh, D3D12_QUERY_TYPE_TIMESTAMP, 0, nl + 1, lrb, 0);
    }
#else
    {
        LARGE_INTEGER rs;
        QueryPerformanceCounter(&rs);
        g_replayT0.store(rs.QuadPart);
        const bool ok = replay_guarded(c, g.l, n, skip);
        g_replayT0.store(0);
        if (!ok) {
            const uint64_t k = g_crumb.load();
            // the list is left as the fault left it: never closed, run or reset again (the focus views stop)
            for (auto& kv : c.shadows) kv.second.now = saved[kv.first];
            g.slotTimed[slot] = false;
            g.fixPending[slot] = false;
            char why[256];
            std::snprintf(why, sizeof(why), "the replay faulted (0x%08lX in %s) at list %u op %u (%s)", g_faultCode,
                          where_in(g_faultAt).c_str(), crumb_list(k), crumb_op(k), op_name(crumb_type(k)));
            live_stop(why);
            return;
        }
    }
#endif
    {
        if (g.eye == 0) fix_record(g, slot);
        // the focus image: this eye's image's shadow into its half (the left one into both until the right one ran)
        auto it = c.shadows.find(g.eye == 1 && g.eyeTex2 ? g.eyeTex2 : g.eyeTex);
        if (g.eye == 1 && g.frames < 3) {
            const bool qq = g_quiet;
            g_quiet = false;
            L("live: right eye image %s the shadows", it == c.shadows.end() ? "NOT among" : "among");
            g_quiet = qq;
        }
        if (it != c.shadows.end() && !it->second.buffer) {
            Shadow& s = it->second;
            const D3D12_RESOURCE_DESC sd = s.res->GetDesc();
            // the guard band: the image's middle, the box's share of it, is what is handed on
            const bool guarded = g.guard > 1.0f;
            const UINT cw = guarded ? UINT(std::lround(double(sd.Width) / g.guard)) : UINT(sd.Width),
                       ch = guarded ? UINT(std::lround(double(sd.Height) / g.guard)) : UINT(sd.Height);
            const D3D12_BOX crop{(UINT(sd.Width) - cw) / 2,      (sd.Height - ch) / 2,      0,
                                 (UINT(sd.Width) - cw) / 2 + cw, (sd.Height - ch) / 2 + ch, 1};
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            if (!g.out) {
                D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
                D3D12_RESOURCE_DESC od{};
                od.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                od.Width = uint64_t(cw) * 2;
                od.Height = ch;
                od.DepthOrArraySize = 1;
                od.MipLevels = 1;
                // The runtime's layer copies the eye image into an sRGB swapchain as it is: its values are sRGB-coded, so the
                // focus image is read as sRGB too (else the core's compositor sees it lighter).
                od.Format = sd.Format == DXGI_FORMAT_R8G8B8A8_UNORM   ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
                            : sd.Format == DXGI_FORMAT_B8G8R8A8_UNORM ? DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
                                                                      : sd.Format;
                od.SampleDesc.Count = 1;
                if (FAILED(g.d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &od, D3D12_RESOURCE_STATE_COPY_DEST,
                                                        nullptr, IID_PPV_ARGS(&g.out))))
                    g.out = nullptr;
                g_quiet = false;
                L("live: focus image %llux%u, format %u%s%s", (unsigned long long)od.Width, od.Height,
                  unsigned(od.Format), g.out ? "" : " (could not be made)",
                  guarded ? " (the middle of the views as drawn: guard band)" : "");
                g_quiet = true;
            } else {
                b.Transition.pResource = g.out;
                b.Transition.StateBefore = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
                b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
                g.l->ResourceBarrier(1, &b);
            }
            if (g.out) {
                to_state(c, g.l, s, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE,
                         D3D12_RESOURCE_STATE_COMMON);
                D3D12_TEXTURE_COPY_LOCATION dst{g.out, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX},
                    src{s.res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
                dst.SubresourceIndex = src.SubresourceIndex = 0;
                const D3D12_BOX* from = guarded ? &crop : nullptr;
                if (g.eye == 0) g.l->CopyTextureRegion(&dst, 0, 0, 0, &src, from);
                if (g.eye == 1 || !g.rightRan) g.l->CopyTextureRegion(&dst, cw, 0, 0, &src, from);
                b.Transition.pResource = g.out;
                b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
                b.Transition.StateAfter = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
                g.l->ResourceBarrier(1, &b);
            }
        }
    }
    g.l->EndQuery(g.qh, D3D12_QUERY_TYPE_TIMESTAMP, UINT(slot * 2 + 1));
    g.l->ResolveQueryData(g.qh, D3D12_QUERY_TYPE_TIMESTAMP, UINT(slot * 2), 2, g.qrb, uint64_t(slot) * 16);
    step("close");
    if (FAILED(g.l->Close())) {
        for (auto& kv : c.shadows) kv.second.now = saved[kv.first];
        g.slotTimed[slot] = false;
        g.fixPending[slot] = false;
        if (g.refused++ < 3) {
            g_quiet = false;
            L("frame %u: the chain's list was refused (Close)", g.frames);
        }
        if (++g.refusedRow >= 10) live_stop("the focus views' list was refused 10 times in a row");
        return;
    }
    g.refusedRow = 0;
    ID3D12CommandList* ls[] = {g.l};
    q->ExecuteCommandLists(1, ls);
    step("submitted");
    q->Signal(g.f, ++g.v);
    g.slotV[slot] = g.v;
    if (g.ran < 4) {
        const bool qq = g_quiet;
        g_quiet = false;
        L("live: replay %u (eye %u): %zu lists, draws %u, dispatches %u, copies %u, clears %u, writes left out %u, "
          "switched off %u",
          g.ran, g.eye, c.lists.size(), n.draws, n.dispatches, n.copies, n.clears, n.skippedWrites, n.switchedOff);
        g_quiet = qq;
    }
    if (g_test.wait) {  // the test switch: this replay's own end awaited, so a removed device names the run that did it
        step("waiting for the GPU (test switch)");
        wait_value(g, g.v);
        const HRESULT rr = g.d->GetDeviceRemovedReason();
        if (rr != S_OK) {
            if (g_trail) g_trail->removed = int32_t(rr);
            char why[128];
            std::snprintf(why, sizeof(why), "replay %u (eye %u) removed the device (0x%08X)", g.ran, g.eye,
                          unsigned(rr));
            live_stop(why);
            return;
        }
    }
#ifdef F1F_LAB
    if (listTime) {
        wait_value(g, g.v);
        UINT64 hz = 1;
        q->GetTimestampFrequency(&hz);
        uint64_t* t = nullptr;
        lrb->Map(0, nullptr, reinterpret_cast<void**>(&t));
        const bool qq = g_quiet;
        g_quiet = false;
        for (uint32_t li = 0; li < c.lists.size() && li < 1000; ++li) {
            uint32_t dr = 0, dp = 0, cp = 0, sk = 0;
            for (uint32_t j = 0; j < c.lists[li]->ops.size(); ++j) {
                const Op o = c.lists[li]->ops[j].op;
                if (skip.count({li, j})) ++sk;
                if (o == Op::Draw || o == Op::DrawIndexed || o == Op::Indirect)
                    ++dr;
                else if (o == Op::Dispatch)
                    ++dp;
                else if (o == Op::Copy)
                    ++cp;
            }
            L("listtime eye %u list %u: %.3f ms, draws %u, dispatches %u, copies %u, skipped %u", g.eye, li,
              1000.0 * double(t[li + 1] - t[li]) / double(hz), dr, dp, cp, sk);
        }
        g_quiet = qq;
        const D3D12_RANGE none{0, 0};
        lrb->Unmap(0, &none);
    }
#endif
    g.slotTimed[slot] = true;
    {
        std::lock_guard<std::mutex> lk(g.gazeMutex);
        g.zoomUsed = g.zoom;
        g.zoomUsedY = g.zoomY;
        g.gazeUsed[g.eye][0] = g.cx;
        g.gazeUsed[g.eye][1] = g.cy;
        if (!g.eyeTex2 || !g.rightRan) {
            g.gazeUsed[1][0] = g.cx;
            g.gazeUsed[1][1] = g.cy;
        }
    }
    // handed on only when each eye drawn so far was narrowed (no camera in a menu or a loading screen: the core then
    // shows the game's eyes as they are)
    if (g.out) g.outReady = g_test.stage >= 4 && g.camOk[0] && (g.camOk[1] || !g.eyeTex2 || !g.rightRan);
    ++g.ran;
    QueryPerformanceCounter(&t1);
    QueryPerformanceFrequency(&fq);
    {
        const double ms = 1000.0 * double(t1.QuadPart - t0.QuadPart) / double(fq.QuadPart);
        g.cpuMs += ms;
        if (g.setupRun)
            g.winSetup = 1;  // this window has a setup run: not judged
        else
            g.winCpu += ms;
        g.setupRun = false;
    }
}

void live_after_submit(ID3D12CommandQueue* q, size_t si) {
    TrailScope trailScope("after a submit");
    Live& g = g_live;
    if (g.busy || g.broken || g_test.stage < 2) return;
    if (g_paused.load()) {  // Sim-QVFR's Stock: no focus views (nothing handed on)
        g.outReady = false;
        return;
    }
    if (g.done && (g.doneR || !g.eyeTex2)) return;
    const auto& subs = submits();
    if (si >= subs.size()) return;
    if (g.frames < 4 && g_log) {
        std::fprintf(g_log, "  submit %zu (%zu lists)\n", si, subs[si].lists.size());
        std::fflush(g_log);
    }
    std::vector<const ListRec*> all;
    for (size_t s = 0; s <= si; ++s)
        for (const auto& lr : subs[s].lists) all.push_back(lr.get());
    const size_t base = all.size() - subs[si].lists.size();
    // each eye's chain: every list of the frame up to the one that writes that eye's image (left first)
    for (uint32_t e = 0; e < 2; ++e) {
        ID3D12Resource* t = e == 0 ? g.eyeTex : g.eyeTex2;
        if (!t || (e == 0 ? g.done : g.doneR) || (e == 1 && !g.done)) continue;
        size_t writer = ~size_t(0);
        for (size_t k = base; k < all.size(); ++k)
            if (writes(all[k], t)) writer = k;
        if (e == 1 && g.rightLater && (g.writer0 == ~size_t(0) || writer <= g.writer0))
            continue;  // an early touch, not its pass
        if (writer == ~size_t(0)) continue;
        // The right eye goes on from the left eye's chain: only the lists after the one that wrote the left eye (its own
        // pass), on the shadows as the left chain left them. Both eyes in one list: the whole chain again.
#ifdef F1F_LAB
        static const bool forceWhole = GetEnvironmentVariableA("EYELIVE_WHOLE", nullptr, 0) > 0;  // lab: compare
#else
        const bool forceWhole = false;
#endif
        const bool partial = !forceWhole && e == 1 && g.writer0 != ~size_t(0) && writer > g.writer0;
        std::vector<const ListRec*> chain(all.begin() + (partial ? g.writer0 + 1 : 0), all.begin() + writer + 1);
        if (!partial && g.firstList > 0 && g.firstList <= writer)
            chain.erase(chain.begin(), chain.begin() + g.firstList);
        if (e == 0) g.writer0 = writer;
        g.busy = true;
        g.eye = e;
        set_recording(false);
        live_run(q, chain, partial);
        if (e == 1 && g.frames < 4) {
            const bool qq = g_quiet;
            g_quiet = false;
            L("live: right eye chain of %zu lists (%s)", chain.size(), partial ? "its own pass" : "whole");
            g_quiet = qq;
        }
        set_recording(true);
        g.busy = false;
        if (e == 0)
            g.done = true;
        else
            g.doneR = g.rightRan = true;
    }
}

}  // namespace

bool live_start(ID3D12Device* d, ID3D12Resource* eyeTex, uint32_t eye, float zoom, const char* logPath) {
    Live& g = g_live;
    if (!g_log && (g_log = _fsopen(logPath, "w", _SH_DENYWR)) == nullptr) g_log = nullptr;
    g.d = d;
    g.eyeTex = eyeTex;
    tag_freed(eyeTex);
    g.eye = eye;
    g.zoom = zoom;
    {
        float scale = 1;
#ifdef F1F_LAB
        g_gpuRead = GetEnvironmentVariableA("EYE_GPUREAD", nullptr, 0) > 0;
        char ss[32] = {};
        if (GetEnvironmentVariableA("EYECHAIN_SCALE", ss, 32) > 0) scale = float(atof(ss));  // lab
#endif
        if (g.scaleSet > 0) scale = g.scaleSet;
        const D3D12_RESOURCE_DESC ed = eyeTex->GetDesc();
        size_map_init(uint32_t(ed.Width), ed.Height, scale);
    }
    g.c.d = d;
    if (!live_setup()) {
        L("live: setup failed");
        g.broken = true;
        return false;
    }
    set_after_submit(&live_after_submit);
    replay_watch_start();
    L("live: started, eye %u, zoom %.2f", eye, zoom);
    return true;
}

void live_set_right(ID3D12Resource* t) {
    if (!g_test.right) t = nullptr;  // the test switch: the left eye's view in both halves
    g_live.eyeTex2 = t;
    tag_freed(t);
}
void live_set_right_later(bool later) {
    g_live.rightLater = later;
}

// The game's frame starts: the recording begins anew.
void live_set_first(uint32_t n) {
    g_live.firstList = n;
}

void live_frame_begin() {
    Live& g = g_live;
    ++g_trailFrame;
    TrailScope trailScope("frame begin");
    // The device removed (the GPU stopped the game's work: a fault in a replay, or anything else): said at once, with
    // its reason, and kept in the trail. Checked every frame, waiting for a camera too.
    if (g.d) {
        const HRESULT rr = g.d->GetDeviceRemovedReason();
        if (rr != S_OK && g_trail && !g_trail->removed) {
            g_trail->removed = int32_t(rr);
            const bool qq = g_quiet;
            g_quiet = false;
            L("live: frame %u: the D3D12 device was removed, reason 0x%08X (during the focus views' %s)", g.frames,
              unsigned(rr), g.ran ? "replays" : "wait for a camera");
            g_quiet = qq;
        }
        if (rr != S_OK && !g.broken) live_stop("the D3D12 device was removed");
    }
    if (g.frames < 4 && g_log) {
        std::fprintf(g_log, "frame begin %u\n", g.frames + 1);
        std::fflush(g_log);
    }
    if (!g.done && g.frames) ++g.noWriter;
    // The safety stop, judged every ~3 s (at 72 fps): frames that hold the game up far past any display's period.
    constexpr uint32_t kWindow = 216;
    constexpr double kStopCpuMs = 20.0, kStopGpuMs = 50.0;  // per frame, both eyes
    if (!g.broken && g.ran) {
        if (++g.winFrames >= kWindow) {
            const double cpu = g.winCpu / g.winFrames, gpu = g.winGpu / g.winFrames;
            if (g.windows++ < 10) {
                const bool qq = g_quiet;
                g_quiet = false;
                L("live: the last %u frames: CPU %.2f ms, GPU %.2f ms per frame for the focus views%s", g.winFrames,
                  cpu, gpu, g.winSetup ? " (with a setup run)" : "");
                g_quiet = qq;
            }
            // two windows in a row (~6 s): one slow stretch (a load, a stutter) is no reason
            const bool bad = !g.winSetup && (cpu > kStopCpuMs || gpu > kStopGpuMs);
            g.badWindows = bad ? g.badWindows + 1 : 0;
            if (g.badWindows >= 2) {
                const bool cpuBad = cpu > kStopCpuMs;
                char why[128];
                std::snprintf(why, sizeof(why), "the %s took %.1f ms per frame for them twice in a row (limit %.0f)",
                              cpuBad ? "CPU" : "GPU", cpuBad ? cpu : gpu, cpuBad ? kStopCpuMs : kStopGpuMs);
                live_stop(why);
            }
            g.winCpu = g.winGpu = 0;
            g.winFrames = g.winSetup = 0;
        }
    }
    g.done = false;
    g.doneR = false;
    g.writer0 = ~size_t(0);
    ++g.frames;
    clear();
}

void live_wait_idle() {
    Live& g = g_live;
    if (!g.q) return;
    g.q->Signal(g.f, ++g.v);
    wait_value(g, g.v);
}

ID3D12Resource* live_focus_image() {
    return g_live.c.sh(g_live.eyeTex);
}

#ifdef F1F_LAB  // lab: the result as pictures
void live_finish(const char* outDir) {
    Live& g = g_live;
    live_wait_idle();
    set_after_submit(nullptr);
    set_redirect(nullptr, nullptr);
    g_quiet = false;
    L("live: %u frames, chain ran %u times, %u refused, %u frames without the eye image written", g.frames, g.ran,
      g.refused, g.noWriter);
    if (g.ran)
        L("live: CPU %.2f ms per frame (prepare + record), GPU %.2f ms per frame on average, %.2f ms at most (%u "
          "timed)",
          g.cpuMs / g.ran, g.gpuN ? g.gpuMs / g.gpuN : 0.0, g.gpuMax, g.gpuN);
    auto it = g.c.shadows.find(g.eyeTex);
    if (it != g.c.shadows.end() && outDir) {
        Image img;
        if (read_tex(g.c, *g.ex, it->second.res,
                     it->second.now.empty() ? D3D12_RESOURCE_STATE_COMMON : it->second.now[0], img))
            write_bmp(std::string(outDir) + "\\live_eye.bmp", img);
        L("live: focus image written");
    }
    if (g.eyeTex2 && outDir) {
        auto r = g.c.shadows.find(g.eyeTex2);
        Image img;
        if (r != g.c.shadows.end() &&
            read_tex(g.c, *g.ex, r->second.res, r->second.now.empty() ? D3D12_RESOURCE_STATE_COMMON : r->second.now[0],
                     img))
            write_bmp(std::string(outDir) + "\\live_right.bmp", img);
        Image gi;
        if (read_tex(g.c, *g.ex, g.eyeTex2, D3D12_RESOURCE_STATE_COMMON, gi))
            write_bmp(std::string(outDir) + "\\game_right.bmp", gi);
    }
    if (g.out && outDir) {
        Image img;
        if (read_tex(g.c, *g.ex, g.out, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, img))
            write_bmp(std::string(outDir) + "\\live_out.bmp", img);
    }
    if (g_log) std::fclose(g_log);
    g_log = nullptr;
}
#endif  // F1F_LAB

// ---- For the Sim-QVFR mod ----
// The game's eye image is found by how it leaves the frame: the runtime's layer (OpenComposite) copies each eye into
// its swapchain with a small list of its own (no draws, no dispatches, one copy of an eye-sized texture). Of the two
// textures copied out so, the one the game draws first is the left eye; the live chain then starts on it.
namespace {
struct Detect {
    ID3D12Device* d = nullptr;
    uint32_t w = 0, h = 0;
    float zoom = 2;
    std::string log;
    bool on = false, live = false;
    ID3D12Resource* cand[2] = {};  // the two eyes' images (copied out by the runtime's layer), order unknown
    uint32_t frames = 0, firstSeen = 0;
};
Detect g_det;

bool eye_sized(ID3D12Resource* r) {
    if (!r) return false;
    const D3D12_RESOURCE_DESC dd = r->GetDesc();
    return dd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && dd.Width == g_det.w && dd.Height == g_det.h &&
           dd.DepthOrArraySize == 1 && dd.SampleDesc.Count == 1;
}

// Whether op r of lr writes texture t (bound as a render target, cleared, or moved to a writable state).
bool op_writes(const ListRec* lr, const Rec& r, ID3D12Resource* t) {
    if (r.op == Op::OmViews) {
        const POmViews& o = lr->at<POmViews>(r);
        const ViewSnap* vs = reinterpret_cast<const ViewSnap*>(lr->arena.data() + r.off + sizeof(POmViews));
        for (uint32_t i = 0; i < o.count; ++i)
            if (vs[i].resource == t) return true;
    } else if (r.op == Op::ClearView) {
        return lr->at<ViewSnap>(r).resource == t;
    } else if (r.op == Op::Barrier) {
        const PBarriers& b = lr->at<PBarriers>(r);
        const auto* bs = reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(lr->arena.data() + r.off + 8);
        for (uint32_t i = 0; i < b.count; ++i)
            if (bs[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION && bs[i].Transition.pResource == t &&
                (bs[i].Transition.StateAfter &
                 (D3D12_RESOURCE_STATE_RENDER_TARGET | D3D12_RESOURCE_STATE_UNORDERED_ACCESS |
                  D3D12_RESOURCE_STATE_COPY_DEST)))
                return true;
    } else if (r.op == Op::Copy) {
        const uint32_t kind = lr->at<uint32_t>(r);
        if (kind == kCopyTex) return lr->at<PCopyTex>(r).dst.pResource == t;
        return lr->at<PCopyBuf>(r).dst == t;
    }
    return false;
}

// Where t is last written among the recorded submits up to si (a running count of ops), or ~0. (The last write, not
// the first: a game may touch both eye images early, e.g. F1 25 clears or copies into them before either pass.)
uint64_t first_write(size_t si, ID3D12Resource* t, size_t* listAt = nullptr) {
    const auto& subs = submits();
    uint64_t at = 0, last = ~uint64_t(0);
    size_t li = 0;
    for (size_t s = 0; s <= si && s < subs.size(); ++s)
        for (const auto& lr : subs[s].lists) {
            for (const Rec& r : lr->ops) {
                if (op_writes(lr.get(), r, t)) {
                    last = at;
                    if (listAt) *listAt = li;
                }
                ++at;
            }
            ++li;
        }
    return last;
}

void detect_after_submit(ID3D12CommandQueue*, size_t si) {
    TrailScope trailScope("eye image search");
    Detect& g = g_det;
    if (!g.on) return;
    const auto& subs = submits();
    if (si >= subs.size()) return;
    for (const auto& lr : subs[si].lists) {
        uint32_t work = 0, copies = 0;
        ID3D12Resource* src = nullptr;
        for (const Rec& r : lr->ops) {
            if (r.op == Op::Draw || r.op == Op::DrawIndexed || r.op == Op::Dispatch || r.op == Op::Indirect) ++work;
            if (r.op != Op::Copy) continue;
            ++copies;
            const uint32_t kind = lr->at<uint32_t>(r);
            if (kind == kCopyTex)
                src = lr->at<PCopyTex>(r).src.pResource;
            else if (kind == kCopyRes)
                src = lr->at<PCopyBuf>(r).src;
        }
        if (work || copies != 1 || !eye_sized(src)) continue;
        if (!g.cand[0]) {
            g.cand[0] = src;
            g.firstSeen = g.frames;
            L("search: frame %u: an eye image %p", g.frames, (void*)src);
        } else if (!g.cand[1] && src != g.cand[0]) {
            g.cand[1] = src;
            L("search: frame %u: the other eye image %p", g.frames, (void*)src);
        }
    }
    ID3D12Resource* left = nullptr;
    if (g.cand[0] && g.cand[1]) {
        // The left eye is the one the game draws first (each eye in a pass of its own, left first).
        size_t la = 0, lb = 0;
        const uint64_t a = first_write(si, g.cand[0], &la), b = first_write(si, g.cand[1], &lb);
        if (a == ~uint64_t(0) || b == ~uint64_t(0)) {
            static int said = 0;
            if (said++ < 3)
                L("search: frame %u: not both eye images written in this frame's recording yet (%s, %s)", g.frames,
                  a == ~uint64_t(0) ? "first unseen" : "first seen",
                  b == ~uint64_t(0) ? "second unseen" : "second seen");
            return;
        }  // not both drawn in what this frame recorded yet
        left = a < b ? g.cand[0] : g.cand[1];
        live_set_right_later(la !=
                             lb);  // each eye finished in a list of its own: the right one only after the left one
        L("search: frame %u: the left eye is %p (finished first; ops %llu and %llu)", g.frames, (void*)left,
          (unsigned long long)a, (unsigned long long)b);
    } else if (g.cand[0] && g.frames > g.firstSeen + 30) {
        left = g.cand[0];  // one eye image only: taken as it is
        L("search: only one eye image in 30 frames; taking %p", (void*)left);
    }
    if (!left) return;
    g.on = false;
    set_after_submit(nullptr);
    live_set_right(left == g.cand[0] ? g.cand[1] : g.cand[0]);
    g.live = live_start(g.d, left, 0, g.zoom, g.log.c_str());
}
}  // namespace

bool focus_install_hooks(ID3D12Device* d, const char** failed) {
    const char* f = !install(d)                       ? "command lists"
                    : !install_buffer_tracking(d)     ? "resources"
                    : !install_shader_tracking(d)     ? "pipelines"
                    : !install_descriptor_tracking(d) ? "descriptors"
                                                      : nullptr;
    if (failed) *failed = f;
    return !f;
}

void focus_begin(ID3D12Device* d, uint32_t eyeW, uint32_t eyeH, float zoom, float scale, const char* logPath) {
    Detect& g = g_det;
    g.d = d;
    g.w = eyeW;
    g.h = eyeH;
    g.zoom = zoom;
    g.log = logPath ? logPath : "";
    if (!g_log && logPath && (g_log = _fsopen(logPath, "w", _SH_DENYWR)) == nullptr) g_log = nullptr;
    if (logPath) trail_open(logPath);
    L("focus: looking for the eye image (%ux%u), zoom %.2f, size share %.2f", eyeW, eyeH, zoom, scale);
    L("test switches: stage %d, fill %d, right eye %d, draws off %d, indirect off %d, compute off %d, copies off %d, "
      "lists %u, wait %d",
      g_test.stage, g_test.fill, g_test.right, g_test.skipDraws, g_test.skipIndirect, g_test.skipCompute,
      g_test.skipCopies, g_test.maxLists, g_test.wait);
    g_live.scaleSet = scale;
    g.on = true;
    set_after_submit(&detect_after_submit);
    set_recording(true);
}

void focus_frame() {
    Detect& g = g_det;
    ++g.frames;
    if (g.live)
        live_frame_begin();
    else
        clear();
}

bool focus_live() {
    return g_det.live;
}

ID3D12Resource* focus_output() {
    return g_live.outReady ? g_live.out : nullptr;
}

void focus_set_gaze(const float ndc[2][2]) {
    std::lock_guard<std::mutex> lk(g_live.gazeMutex);
    for (int e = 0; e < 2; ++e) g_live.gaze[e][0] = ndc[e][0], g_live.gaze[e][1] = ndc[e][1];
}

void focus_gaze_used(float out[2][2]) {
    std::lock_guard<std::mutex> lk(g_live.gazeMutex);
    for (int e = 0; e < 2; ++e) out[e][0] = g_live.gazeUsed[e][0], out[e][1] = g_live.gazeUsed[e][1];
}

void focus_set_fov(const float tan[2][4]) {
    camera_set_fov(tan);
}

void focus_set_fixation_aim(const float tan[2], bool valid) {
    g_aimX = tan[0], g_aimY = tan[1];
    g_aimValid = valid;
}

double focus_fixation_m() {
    return g_fixM.load();
}

const char* focus_stopped() {
    return g_live.broken && !g_live.stopWhy.empty() ? g_live.stopWhy.c_str() : nullptr;
}

void focus_stop(const char* why) {
    live_stop(why);
}

void focus_set_zoom(float zoom, float zoomY) {
    if (zoom >= 1.0f) g_zoomNext = zoom;
    if (zoomY >= 1.0f) g_zoomNextY = zoomY;
}

void focus_pause(bool on) {
    g_paused = on;
}

void focus_set_test(const FocusTest& t) {
    g_test = t;
}

void focus_set_guard(float guard) {
    g_live.guard = guard > 1.0f && guard <= 1.5f ? guard : 1.0f;
}

void focus_set_mip_bias(float bias) {
    g_mipBias = bias >= -4.0f && bias <= 0.0f ? bias : 0.0f;
}

void focus_box_used(double& box, double& boxY) {
    std::lock_guard<std::mutex> lk(g_live.gazeMutex);
    const float zx = g_live.zoomUsed > 0 ? g_live.zoomUsed : g_live.zoom;
    const float zy = g_live.zoomUsedY > 0 ? g_live.zoomUsedY : zx;
    box = 1.0 / zx, boxY = 1.0 / zy;
}

}  // namespace f1f
