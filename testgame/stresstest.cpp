// A loading screen without a headset: a small D3D12 "game" draws two eye images every frame and hands each on in a
// list of one copy (as the runtime's layer does), while it makes and frees many constant buffers and leaves CBV
// descriptors naming freed ones in its shader-visible heap (as F1 25 does while it loads). The focus views run over
// it; the check passes when they run every frame without a crash and without being stopped. The game has a window too:
// each frame's first list draws into the swapchain's back buffer (F1 25's picture on the monitor).
#include <windows.h>
#include <d3d12.h>
#include <dbghelp.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <share.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "focus_mod.h"

namespace {
const UINT kW = 256, kH = 256;
#define CHECK(x)                                                 \
    do {                                                         \
        if (FAILED(x)) {                                         \
            std::printf("FAILED: %s (line %d)\n", #x, __LINE__); \
            return 2;                                            \
        }                                                        \
    } while (0)

ID3D12Resource* make_buffer(ID3D12Device* d, D3D12_HEAP_TYPE t, UINT64 size) {
    D3D12_HEAP_PROPERTIES hp{t};
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = size;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* r = nullptr;
    d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                               IID_PPV_ARGS(&r));
    return r;
}
ID3D12Resource* make_tex(ID3D12Device* d, bool rt, UINT w = kW, UINT h = kH) {
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rd.SampleDesc.Count = 1;
    rd.Flags = rt ? D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET : D3D12_RESOURCE_FLAG_NONE;
    D3D12_CLEAR_VALUE cv{DXGI_FORMAT_R8G8B8A8_UNORM, {0, 0, 0, 1}};
    ID3D12Resource* r = nullptr;
    d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                               rt ? D3D12_RESOURCE_STATE_RENDER_TARGET : D3D12_RESOURCE_STATE_COPY_DEST,
                               rt ? &cv : nullptr, IID_PPV_ARGS(&r));
    return r;
}
D3D12_RESOURCE_BARRIER tr(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER x{};
    x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    x.Transition.pResource = r;
    x.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    x.Transition.StateBefore = a;
    x.Transition.StateAfter = b;
    return x;
}
// name=value among the arguments, else `def`
int option(int argc, char** argv, const char* name, int def) {
    const size_t n = std::strlen(name);
    for (int i = 1; i < argc; ++i)
        if (std::strncmp(argv[i], name, n) == 0 && argv[i][n] == '=') return std::atoi(argv[i] + n + 1);
    return def;
}
// The eyes' work: a triangle (drawn directly and indirectly) and a compute pass into a buffer.
const char kShaders[] = R"(
float4 vs(uint i : SV_VertexID) : SV_Position { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }
float4 ps() : SV_Target { return float4(1, 0.5, 0, 1); }
RWByteAddressBuffer o : register(u0);
[numthreads(8, 8, 1)] void cs(uint3 id : SV_DispatchThreadID) { o.Store((id.x & 255) * 4, id.y); }
)";
ID3DBlob* compile(const char* entry, const char* target) {
    ID3DBlob *b = nullptr, *e = nullptr;
    if (FAILED(D3DCompile(kShaders, sizeof(kShaders) - 1, nullptr, nullptr, nullptr, entry, target, 0, 0, &b, &e)))
        std::printf("shader %s: %s\n", entry, e ? static_cast<const char*>(e->GetBufferPointer()) : "?");
    return b;
}
// A crash names where it happened (function and line, from the program's symbols) and the calls that led there.
LONG CALLBACK on_crash(EXCEPTION_POINTERS* x) {
    const DWORD code = x->ExceptionRecord->ExceptionCode;
    if (code != EXCEPTION_ACCESS_VIOLATION && code != EXCEPTION_ILLEGAL_INSTRUCTION) return EXCEPTION_CONTINUE_SEARCH;
    HANDLE p = GetCurrentProcess();
    SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME);
    SymInitialize(p, nullptr, TRUE);
    std::printf("CRASH 0x%08lX at %p\n", code, x->ExceptionRecord->ExceptionAddress);
    CONTEXT c = *x->ContextRecord;
    STACKFRAME64 s{};
    s.AddrPC.Offset = c.Rip, s.AddrPC.Mode = AddrModeFlat;
    s.AddrFrame.Offset = c.Rbp, s.AddrFrame.Mode = AddrModeFlat;
    s.AddrStack.Offset = c.Rsp, s.AddrStack.Mode = AddrModeFlat;
    for (int i = 0; i < 12 && StackWalk64(IMAGE_FILE_MACHINE_AMD64, p, GetCurrentThread(), &s, &c, nullptr,
                                          SymFunctionTableAccess64, SymGetModuleBase64, nullptr);
         ++i) {
        alignas(SYMBOL_INFO) char buf[sizeof(SYMBOL_INFO) + 256];
        SYMBOL_INFO* si = reinterpret_cast<SYMBOL_INFO*>(buf);
        si->SizeOfStruct = sizeof(SYMBOL_INFO);
        si->MaxNameLen = 255;
        DWORD64 off = 0;
        DWORD loff = 0;
        IMAGEHLP_LINE64 ln{sizeof(ln)};
        const bool named = SymFromAddr(p, s.AddrPC.Offset, &off, si);
        const bool lined = SymGetLineFromAddr64(p, s.AddrPC.Offset, &loff, &ln);
        std::printf("  %s%s line %lu\n", named ? si->Name : "?", lined ? "" : " (no line)", lined ? ln.LineNumber : 0);
    }
    std::fflush(stdout);
    return EXCEPTION_CONTINUE_SEARCH;
}
}  // namespace
int main(int argc, char** argv) {
    const int frames = option(argc, argv, "frames", 600);
    const int window = option(argc, argv, "window", 2);  // how the monitor's picture is drawn (1, 2; see below)
    const int zoom1 = option(argc, argv, "zoom1", 0);    // 1: no zoom, so the replay runs without a camera
    f1f::FocusTest test;                                 // the mod's test switches
    test.stage = option(argc, argv, "stage", test.stage);
    test.fill = option(argc, argv, "fill", test.fill);
    test.right = option(argc, argv, "right", 1) != 0;
    test.skipDraws = option(argc, argv, "nodraws", 0) != 0;
    test.skipIndirect = option(argc, argv, "noindirect", 0) != 0;
    test.skipCompute = option(argc, argv, "nocompute", 0) != 0;
    test.skipCopies = option(argc, argv, "nocopies", 0) != 0;
    test.maxLists = UINT(option(argc, argv, "lists", 0));
    test.wait = option(argc, argv, "wait", 0) != 0;
    AddVectoredExceptionHandler(1, on_crash);
    ID3D12Device* d = nullptr;
    CHECK(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d)));
    const char* failed = nullptr;
    if (!f1f::focus_install_hooks(d, &failed)) {
        std::printf("FAILED: hooks (%s)\n", failed ? failed : "?");
        return 2;
    }
    D3D12_COMMAND_QUEUE_DESC qd{};
    ID3D12CommandQueue* q = nullptr;
    CHECK(d->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ID3D12Fence* fence = nullptr;
    CHECK(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    UINT64 fv = 0;
    // the game's window (never shown): a flip swapchain on the game's queue
    const HWND wnd = CreateWindowExW(0, L"STATIC", L"stresstest", WS_OVERLAPPEDWINDOW, 0, 0, 320, 240, nullptr, nullptr,
                                     GetModuleHandleW(nullptr), nullptr);
    IDXGIFactory4* fac = nullptr;
    CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&fac)));
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = 320;
    sd.Height = 240;
    sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 3;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    IDXGISwapChain1* sc1 = nullptr;
    IDXGISwapChain3* sc = nullptr;
    CHECK(fac->CreateSwapChainForHwnd(q, wnd, &sd, nullptr, nullptr, &sc1));
    CHECK(sc1->QueryInterface(IID_PPV_ARGS(&sc)));
    ID3D12Resource* back[3] = {};
    auto wait = [&] {
        q->Signal(fence, ++fv);
        if (fence->GetCompletedValue() < fv) {
            fence->SetEventOnCompletion(fv, ev);
            WaitForSingleObject(ev, 5000);
        }
    };

    // the game's eye images and the runtime's copies of them
    ID3D12Resource* eye[2] = {make_tex(d, true), make_tex(d, true)};
    ID3D12Resource* out[2] = {make_tex(d, false), make_tex(d, false)};
    D3D12_DESCRIPTOR_HEAP_DESC rh{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 6};
    ID3D12DescriptorHeap* rtv = nullptr;
    CHECK(d->CreateDescriptorHeap(&rh, IID_PPV_ARGS(&rtv)));
    const UINT rinc = d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    for (int e = 0; e < 2; ++e) {
        D3D12_CPU_DESCRIPTOR_HANDLE h = rtv->GetCPUDescriptorHandleForHeapStart();
        h.ptr += e * rinc;
        d->CreateRenderTargetView(eye[e], nullptr, h);
    }
    // a render target of the game's that the left eye's pass clears (its copy is made by the focus views); halfway
    // through, the game destroys it and makes another of a new size, as when the loading screen gives way to the track
    ID3D12Resource* scene = make_tex(d, true, 192, 192);
    D3D12_CPU_DESCRIPTOR_HANDLE sceneRtv = rtv->GetCPUDescriptorHandleForHeapStart();
    sceneRtv.ptr += 2 * rinc;
    d->CreateRenderTargetView(scene, nullptr, sceneRtv);
    bool reused = false;
    for (UINT i = 0; i < 3; ++i) {
        CHECK(sc->GetBuffer(i, IID_PPV_ARGS(&back[i])));
        D3D12_CPU_DESCRIPTOR_HANDLE h = rtv->GetCPUDescriptorHandleForHeapStart();
        h.ptr += (3 + i) * rinc;
        d->CreateRenderTargetView(back[i], nullptr, h);
        D3D12_HEAP_PROPERTIES hp{};
        D3D12_HEAP_FLAGS hf{};
        const HRESULT hr = back[i]->GetHeapProperties(&hp, &hf);
        std::printf("back buffer %u: heap flags 0x%x (0x%08lX), resource flags 0x%x\n", i, unsigned(hf), hr,
                    unsigned(back[i]->GetDesc().Flags));
    }
    // the game's shader-visible heap: CBVs of scene-block size, rewritten every frame, many naming freed buffers
    const UINT kSlots = 512;
    D3D12_DESCRIPTOR_HEAP_DESC vh{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSlots,
                                  D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    ID3D12DescriptorHeap* vis = nullptr;
    CHECK(d->CreateDescriptorHeap(&vh, IID_PPV_ARGS(&vis)));
    const UINT vinc = d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    ID3D12CommandAllocator* al[4] = {};
    ID3D12GraphicsCommandList* li[4] = {};
    for (int i = 0; i < 4; ++i) {
        CHECK(d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al[i])));
        CHECK(d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al[i], nullptr, IID_PPV_ARGS(&li[i])));
        li[i]->Close();
    }

    // the eyes' draws and compute work
    D3D12_ROOT_PARAMETER rp{D3D12_ROOT_PARAMETER_TYPE_UAV};
    const D3D12_ROOT_SIGNATURE_DESC rsd{1, &rp};
    ID3DBlob *rsb = nullptr, *err = nullptr;
    CHECK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsb, &err));
    ID3D12RootSignature* rs = nullptr;
    CHECK(d->CreateRootSignature(0, rsb->GetBufferPointer(), rsb->GetBufferSize(), IID_PPV_ARGS(&rs)));
    ID3DBlob *vsb = compile("vs", "vs_5_0"), *psb = compile("ps", "ps_5_0"), *csb = compile("cs", "cs_5_0");
    if (!vsb || !psb || !csb) return 2;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC gp{};
    gp.pRootSignature = rs;
    gp.VS = {vsb->GetBufferPointer(), vsb->GetBufferSize()};
    gp.PS = {psb->GetBufferPointer(), psb->GetBufferSize()};
    gp.BlendState.RenderTarget[0].RenderTargetWriteMask = 15;
    gp.SampleMask = ~0u;
    gp.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    gp.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    gp.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    gp.NumRenderTargets = 1;
    gp.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    gp.SampleDesc.Count = 1;
    ID3D12PipelineState *gpso = nullptr, *cpso = nullptr;
    CHECK(d->CreateGraphicsPipelineState(&gp, IID_PPV_ARGS(&gpso)));
    D3D12_COMPUTE_PIPELINE_STATE_DESC cp{};
    cp.pRootSignature = rs;
    cp.CS = {csb->GetBufferPointer(), csb->GetBufferSize()};
    CHECK(d->CreateComputePipelineState(&cp, IID_PPV_ARGS(&cpso)));
    D3D12_INDIRECT_ARGUMENT_DESC ia{D3D12_INDIRECT_ARGUMENT_TYPE_DRAW};
    const D3D12_COMMAND_SIGNATURE_DESC csd{sizeof(D3D12_DRAW_ARGUMENTS), 1, &ia};
    ID3D12CommandSignature* sig = nullptr;
    CHECK(d->CreateCommandSignature(&csd, nullptr, IID_PPV_ARGS(&sig)));
    ID3D12Resource* args = make_buffer(d, D3D12_HEAP_TYPE_UPLOAD, 256);
    void* am = nullptr;
    CHECK(args->Map(0, nullptr, &am));
    const D3D12_DRAW_ARGUMENTS da{3, 1, 0, 0};
    std::memcpy(am, &da, sizeof(da));
    D3D12_RESOURCE_DESC ud = args->GetDesc();
    ud.Width = 4096;
    ud.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const D3D12_HEAP_PROPERTIES dh{D3D12_HEAP_TYPE_DEFAULT};
    ID3D12Resource* uav = nullptr;
    CHECK(d->CreateCommittedResource(&dh, D3D12_HEAP_FLAG_NONE, &ud, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                     IID_PPV_ARGS(&uav)));
    ID3D12Resource* copied = nullptr;  // a buffer the eyes' lists copy into
    CHECK(d->CreateCommittedResource(&dh, D3D12_HEAP_FLAG_NONE, &ud, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                     IID_PPV_ARGS(&copied)));

    char tmp[MAX_PATH];
    GetTempPathA(MAX_PATH, tmp);
    const std::string logPath = std::string(tmp) + "f1focus-stresstest.txt";
    f1f::focus_set_test(test);
    f1f::focus_begin(d, kW, kH, zoom1 ? 1.0f : 3.7f, 0.9f, logPath.c_str());

    std::vector<ID3D12Resource*> live;  // constant buffers the game still holds
    std::vector<ID3D12Heap*> heaps;     // heaps with buffers placed in them
    UINT slot = 0;
    unsigned made = 0, freed = 0, heapsFreed = 0;
    int liveFrames = 0, shown = 0;
    for (int f = 0; f < frames; ++f) {
        // the loading screen: 40 new constant buffers, each named by a CBV, then most of the older ones freed (their
        // CBVs stay in the heap); every 10th frame a heap of placed buffers comes and an older one goes
        for (int i = 0; i < 40; ++i) {
            ID3D12Resource* b = make_buffer(d, (i & 1) ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_DEFAULT, 4096);
            if (!b) continue;
            ++made;
            D3D12_CONSTANT_BUFFER_VIEW_DESC cd{b->GetGPUVirtualAddress(), 4096};
            D3D12_CPU_DESCRIPTOR_HANDLE h = vis->GetCPUDescriptorHandleForHeapStart();
            h.ptr += SIZE_T(slot++ % kSlots) * vinc;
            d->CreateConstantBufferView(&cd, h);
            live.push_back(b);
        }
        while (live.size() > 60) {
            live.front()->Release();
            live.erase(live.begin());
            ++freed;
        }
        if (f % 10 == 0) {
            D3D12_HEAP_DESC hd{65536 * 8, {D3D12_HEAP_TYPE_UPLOAD}, 0, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS};
            ID3D12Heap* hp = nullptr;
            if (SUCCEEDED(d->CreateHeap(&hd, IID_PPV_ARGS(&hp))) && hp) {
                for (UINT k = 0; k < 8; ++k) {
                    D3D12_RESOURCE_DESC rd{};
                    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                    rd.Width = 4096;
                    rd.Height = 1;
                    rd.DepthOrArraySize = 1;
                    rd.MipLevels = 1;
                    rd.SampleDesc.Count = 1;
                    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                    ID3D12Resource* pr = nullptr;
                    if (SUCCEEDED(d->CreatePlacedResource(hp, 65536 * k, &rd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                          nullptr, IID_PPV_ARGS(&pr))) &&
                        pr) {
                        D3D12_CONSTANT_BUFFER_VIEW_DESC cd{pr->GetGPUVirtualAddress(), 4096};
                        D3D12_CPU_DESCRIPTOR_HANDLE h = vis->GetCPUDescriptorHandleForHeapStart();
                        h.ptr += SIZE_T(slot++ % kSlots) * vinc;
                        d->CreateConstantBufferView(&cd, h);
                        pr->Release();  // the placed buffer goes now, its heap a few frames later
                    }
                }
                heaps.push_back(hp);
            }
            if (heaps.size() > 2) {
                heaps.front()->Release();
                heaps.erase(heaps.begin());
                ++heapsFreed;
            }
        }

        if (f == frames / 2) {
            void* was = scene;
            scene->Release();
            scene = make_tex(d, true, 320, 96);
            reused = was == scene;
            d->CreateRenderTargetView(scene, nullptr, sceneRtv);
            std::printf("frame %d: the scene target made anew (%s address)\n", f, reused ? "the same" : "another");
        }
        // each eye drawn in a list of its own (left first), then each handed on in a list of one copy
        for (int e = 0; e < 2; ++e) {
            al[e]->Reset();
            li[e]->Reset(al[e], nullptr);
            li[e]->SetDescriptorHeaps(1, &vis);
            // the monitor's picture. window 1: presented before the eyes are drawn (its buffer isn't the current one
            // then); window 2: still being drawn (a render target) while they are, presented after them
            if (e == 0) {
                const UINT bi = sc->GetCurrentBackBufferIndex();
                D3D12_CPU_DESCRIPTOR_HANDLE bh = rtv->GetCPUDescriptorHandleForHeapStart();
                bh.ptr += (3 + bi) * rinc;
                const float bc[4] = {0, 0, 1, 1};
                D3D12_RESOURCE_BARRIER b =
                    tr(back[bi], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
                li[0]->ResourceBarrier(1, &b);
                li[0]->ClearRenderTargetView(bh, bc, 0, nullptr);
                if (window == 1) {
                    std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
                    li[0]->ResourceBarrier(1, &b);
                    li[0]->Close();
                    ID3D12CommandList* first = li[0];
                    q->ExecuteCommandLists(1, &first);
                    sc->Present(0, 0);
                    li[0]->Reset(al[0], nullptr);
                    li[0]->SetDescriptorHeaps(1, &vis);
                }
            }
            D3D12_CPU_DESCRIPTOR_HANDLE h = rtv->GetCPUDescriptorHandleForHeapStart();
            h.ptr += e * rinc;
            const float c[4] = {0.1f * e, 0.2f, 0.3f, 1};
            li[e]->OMSetRenderTargets(1, &h, FALSE, nullptr);
            li[e]->ClearRenderTargetView(h, c, 0, nullptr);
            if (e == 0) li[e]->ClearRenderTargetView(sceneRtv, c, 0, nullptr);
            const D3D12_VIEWPORT vp{0, 0, float(kW), float(kH), 0, 1};
            const D3D12_RECT sr{0, 0, LONG(kW), LONG(kH)};
            li[e]->RSSetViewports(1, &vp);
            li[e]->RSSetScissorRects(1, &sr);
            li[e]->SetGraphicsRootSignature(rs);
            li[e]->SetPipelineState(gpso);
            li[e]->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            li[e]->DrawInstanced(3, 1, 0, 0);
            li[e]->ExecuteIndirect(sig, 1, args, 0, nullptr, 0);
            li[e]->SetComputeRootSignature(rs);
            li[e]->SetPipelineState(cpso);
            li[e]->SetComputeRootUnorderedAccessView(0, uav->GetGPUVirtualAddress());
            li[e]->Dispatch(kW / 8, kH / 8, 1);
            li[e]->CopyBufferRegion(copied, 0, args, 0, 16);
            li[e]->Close();
            ID3D12CommandList* one = li[e];
            q->ExecuteCommandLists(1, &one);
        }
        for (int e = 0; e < 2; ++e) {
            ID3D12GraphicsCommandList* l = li[2 + e];
            al[2 + e]->Reset();
            l->Reset(al[2 + e], nullptr);
            const UINT bi = sc->GetCurrentBackBufferIndex();
            if (e == 1 && window == 2 && f > 0) {
                const D3D12_RESOURCE_BARRIER b =
                    tr(back[bi], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
                l->ResourceBarrier(1, &b);
            }
            D3D12_RESOURCE_BARRIER b = tr(eye[e], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
            l->ResourceBarrier(1, &b);
            l->CopyResource(out[e], eye[e]);
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            l->ResourceBarrier(1, &b);
            l->Close();
            ID3D12CommandList* one = l;
            q->ExecuteCommandLists(1, &one);
        }
        if (f == 0 && window == 2) {  // the first frame: the eyes' own lists end it (no list of two jobs)
            wait();
            al[0]->Reset();
            li[0]->Reset(al[0], nullptr);
            const D3D12_RESOURCE_BARRIER b = tr(back[sc->GetCurrentBackBufferIndex()],
                                                D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
            li[0]->ResourceBarrier(1, &b);
            li[0]->Close();
            ID3D12CommandList* one = li[0];
            q->ExecuteCommandLists(1, &one);
        }
        if (window == 2) sc->Present(0, 0);
        wait();
        f1f::focus_frame();
        if (f1f::focus_live()) ++liveFrames;
        if (f1f::focus_output()) ++shown;
        if (const char* why = f1f::focus_stopped()) {
            std::printf("frame %d: the focus views stopped: %s\n", f, why);
            break;
        }
        if (d->GetDeviceRemovedReason() != S_OK) {
            std::printf("frame %d: device removed 0x%08lX\n", f, d->GetDeviceRemovedReason());
            return 1;
        }
    }
    wait();
    std::printf("frames %d, focus views live in %d; buffers made %u, freed %u, heaps freed %u\n", frames, liveFrames,
                made, freed, heapsFreed);
    std::printf("log: %s\n", logPath.c_str());
    // the destroyed scene target's copy must have gone (a new one of the new size made in its place)
    bool dropped = false;
    FILE* lf = nullptr;
    if ((lf = _fsopen(logPath.c_str(), "r", _SH_DENYNO)) != nullptr) {
        char line[512];
        while (std::fgets(line, sizeof(line), lf))
            dropped = dropped || std::strstr(line, "their copies dropped") != nullptr;
        std::fclose(lf);
    }
    std::printf("the destroyed target's copy dropped: %s\n", dropped ? "yes" : "no");
    // a focus image is handed on in the normal run only (and here only without zoom: this game has no camera)
    const bool wantShown = zoom1 && test.stage == 4;
    std::printf("focus image handed on in %d frames\n", shown);
    const bool ok = liveFrames > frames / 2 && !f1f::focus_stopped() && (dropped || test.stage < 2) &&
                    (wantShown ? shown > frames / 2 : shown == 0) && d->GetDeviceRemovedReason() == S_OK;
    std::printf("stress: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
