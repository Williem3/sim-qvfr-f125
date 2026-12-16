// A loading screen without a headset: a small D3D12 "game" draws two eye images every frame and hands each on in a
// list of one copy (as the runtime's layer does), while it makes and frees many constant buffers and leaves CBV
// descriptors naming freed ones in its shader-visible heap (as F1 25 does while it loads). The focus views run over
// it; the check passes when they run every frame without a crash and without being stopped.
#include <windows.h>
#include <d3d12.h>
#include <dbghelp.h>
#include <share.h>

#include <cstdio>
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
    const int frames = argc > 1 ? std::atoi(argv[1]) : 600;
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
    D3D12_DESCRIPTOR_HEAP_DESC rh{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 3};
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

    char tmp[MAX_PATH];
    GetTempPathA(MAX_PATH, tmp);
    const std::string logPath = std::string(tmp) + "f1focus-stresstest.txt";
    f1f::focus_begin(d, kW, kH, 3.7f, 0.9f, logPath.c_str());

    std::vector<ID3D12Resource*> live;  // constant buffers the game still holds
    std::vector<ID3D12Heap*> heaps;     // heaps with buffers placed in them
    UINT slot = 0;
    unsigned made = 0, freed = 0, heapsFreed = 0;
    int liveFrames = 0;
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
            D3D12_CPU_DESCRIPTOR_HANDLE h = rtv->GetCPUDescriptorHandleForHeapStart();
            h.ptr += e * rinc;
            const float c[4] = {0.1f * e, 0.2f, 0.3f, 1};
            li[e]->OMSetRenderTargets(1, &h, FALSE, nullptr);
            li[e]->ClearRenderTargetView(h, c, 0, nullptr);
            if (e == 0) li[e]->ClearRenderTargetView(sceneRtv, c, 0, nullptr);
            li[e]->Close();
            ID3D12CommandList* one = li[e];
            q->ExecuteCommandLists(1, &one);
        }
        for (int e = 0; e < 2; ++e) {
            ID3D12GraphicsCommandList* l = li[2 + e];
            al[2 + e]->Reset();
            l->Reset(al[2 + e], nullptr);
            D3D12_RESOURCE_BARRIER b = tr(eye[e], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
            l->ResourceBarrier(1, &b);
            l->CopyResource(out[e], eye[e]);
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            l->ResourceBarrier(1, &b);
            l->Close();
            ID3D12CommandList* one = l;
            q->ExecuteCommandLists(1, &one);
        }
        wait();
        f1f::focus_frame();
        if (f1f::focus_live()) ++liveFrames;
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
    const bool ok = liveFrames > frames / 2 && !f1f::focus_stopped() && dropped;
    std::printf("stress: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
