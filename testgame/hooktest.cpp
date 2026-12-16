// Checks that the focus hooks go on a device of the system D3D12 (no Agility runtime), as in the test program, and that
// the sampler notes and their mip-bias mirrors work (with the debug layer where Windows has it).
#include <windows.h>
#include <d3d12.h>
#include <cstdio>
#include "buffers.h"
#include "descriptors.h"
#include "focus_mod.h"
int main() {
    ID3D12Debug* dbg = nullptr;
    const bool debugLayer = SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg))) && dbg;
    if (debugLayer) dbg->EnableDebugLayer();
    std::printf("debug layer: %s\n", debugLayer ? "on" : "not installed");
    ID3D12Device* d = nullptr;
    if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d)))) {
        std::puts("no device");
        return 2;
    }
    const char* failed = nullptr;
    const bool ok = f1f::focus_install_hooks(d, &failed);
    std::printf("hooks: %s%s\n", ok ? "ok" : "FAILED at ", ok ? "" : failed);
    // d kept, as the mod does
    ID3D12Device* d2 = nullptr;  // a later device (the game's) gets the hooked methods too
    D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d2));
    std::printf("same device for the game: %s\n", d2 == d ? "yes" : "NO");
    ID3D12Resource* r = nullptr;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, 4096, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                           D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    std::printf("resource after hooks: %s\n",
                SUCCEEDED(d2->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                      nullptr, IID_PPV_ARGS(&r)))
                    ? "ok"
                    : "FAILED");

    // Buffers: a noted buffer is found by its address while it lives, and its note goes when the game destroys it
    // (committed, and placed in a heap the game then destroys too).
    bool bufOk = r != nullptr;
    if (r) {
        const UINT64 va = r->GetGPUVirtualAddress();
        f1f::BufferAt at;
        if (!f1f::find_buffer(va + 16, at) || at.resource != r || at.offset != 16) bufOk = false;
        r->Release();
        r = nullptr;
        if (f1f::find_buffer(va + 16, at) && at.resource && !at.viaHeap) bufOk = false;
    }
    {
        D3D12_HEAP_DESC hd{65536 * 4, {D3D12_HEAP_TYPE_UPLOAD}, 0, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS};
        ID3D12Heap* heap = nullptr;
        ID3D12Resource* pr = nullptr;
        if (SUCCEEDED(d2->CreateHeap(&hd, IID_PPV_ARGS(&heap))) && heap &&
            SUCCEEDED(d2->CreatePlacedResource(heap, 65536, &rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                               IID_PPV_ARGS(&pr))) &&
            pr) {
            const UINT64 va = pr->GetGPUVirtualAddress();
            f1f::BufferAt at;
            if (!f1f::find_buffer(va, at) || at.resource != pr) bufOk = false;
            pr->Release();
            heap->Release();  // the placed buffer and its heap gone: neither may be handed out
            if (f1f::find_buffer(va, at) || f1f::find_buffer(va - 65536, at)) bufOk = false;
        } else {
            bufOk = false;
        }
    }
    std::printf("buffers: notes dropped as the game destroys them: %s\n", bufOk ? "ok" : "FAILED");

    // Samplers: a game's visible sampler heap and a staging one, samplers written and copied into the visible one.
    bool sampOk = true;
    const UINT inc = d2->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    D3D12_DESCRIPTOR_HEAP_DESC vd{D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 16, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    D3D12_DESCRIPTOR_HEAP_DESC cd{D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 16, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    ID3D12DescriptorHeap *vis = nullptr, *stage = nullptr;
    if (FAILED(d2->CreateDescriptorHeap(&vd, IID_PPV_ARGS(&vis))) ||
        FAILED(d2->CreateDescriptorHeap(&cd, IID_PPV_ARGS(&stage)))) {
        std::puts("samplers: heaps FAILED");
        return 1;
    }
    const SIZE_T vc = vis->GetCPUDescriptorHandleForHeapStart().ptr,
                 sc = stage->GetCPUDescriptorHandleForHeapStart().ptr;
    const UINT64 vg = vis->GetGPUDescriptorHandleForHeapStart().ptr;
    D3D12_SAMPLER_DESC s{D3D12_FILTER_ANISOTROPIC,
                         D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                         D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                         D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                         0.0f,
                         16,
                         D3D12_COMPARISON_FUNC_NEVER,
                         {0, 0, 0, 0},
                         0.0f,
                         D3D12_FLOAT32_MAX};
    d2->CreateSampler(&s, D3D12_CPU_DESCRIPTOR_HANDLE{sc});        // staging 0
    d2->CreateSampler(&s, D3D12_CPU_DESCRIPTOR_HANDLE{vc + inc});  // visible 1
    d2->CopyDescriptorsSimple(1, D3D12_CPU_DESCRIPTOR_HANDLE{vc + 2 * inc}, D3D12_CPU_DESCRIPTOR_HANDLE{sc},
                              D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);  // visible 2
    // no bias: nothing mirrored, the game's heap as it is
    if (f1f::mirror_of(vis) || f1f::mirror_gpu(vg + inc)) sampOk = false;
    const f1f::SamplerBias on = f1f::sampler_bias_apply(-1.0f);
    ID3D12DescriptorHeap* m = f1f::mirror_of(vis);
    std::printf("samplers: hooked %d, heaps %u, mirrored %u, biased %u\n", on.hooked, on.heaps, on.mirrored,
                on.samplers);
    if (!on.hooked || on.mirrored < 1 || on.samplers != 2 || !m || m == vis) sampOk = false;
    if (m && f1f::mirror_gpu(vg + inc) != m->GetGPUDescriptorHandleForHeapStart().ptr + inc) sampOk = false;
    // with a bias on: new samplers and copies reach the mirror (CreateSampler, CopyDescriptorsSimple, CopyDescriptors)
    s.MipLODBias = 0.5f;
    d2->CreateSampler(&s, D3D12_CPU_DESCRIPTOR_HANDLE{vc + 3 * inc});
    d2->CreateSampler(&s, D3D12_CPU_DESCRIPTOR_HANDLE{sc + inc});
    d2->CopyDescriptorsSimple(2, D3D12_CPU_DESCRIPTOR_HANDLE{vc + 4 * inc}, D3D12_CPU_DESCRIPTOR_HANDLE{sc},
                              D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    const D3D12_CPU_DESCRIPTOR_HANDLE dsts[2] = {{vc + 6 * inc}, {vc + 8 * inc}};
    const UINT dszs[2] = {2, 1};
    const D3D12_CPU_DESCRIPTOR_HANDLE srcs[1] = {{sc}};
    const UINT sszs[1] = {3};  // staging 2 was never written: copied as it is
    d2->CopyDescriptors(2, dsts, dszs, 1, srcs, sszs, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    // CreateSampler2 (ID3D12Device11), where the system has it
    ID3D12Device11* d11 = nullptr;
    bool two = false;
    if (SUCCEEDED(d2->QueryInterface(IID_PPV_ARGS(&d11))) && d11) {
        D3D12_SAMPLER_DESC2 s2{};
        s2.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        s2.AddressU = s2.AddressV = s2.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        s2.MaxAnisotropy = 1;
        s2.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        s2.MaxLOD = D3D12_FLOAT32_MAX;
        d11->CreateSampler2(&s2, D3D12_CPU_DESCRIPTOR_HANDLE{vc + 9 * inc});
        d11->Release();
        two = true;
    }
    std::printf("samplers: CreateSampler2 %s\n", two ? "written" : "not offered by this system");
    // a heap made while a bias is on is mirrored from its start
    ID3D12DescriptorHeap* vis2 = nullptr;
    d2->CreateDescriptorHeap(&vd, IID_PPV_ARGS(&vis2));
    if (!vis2 || !f1f::mirror_of(vis2)) sampOk = false;
    // a new bias rewrites the mirror; 0 turns it off
    const f1f::SamplerBias again = f1f::sampler_bias_apply(-0.5f);
    if (!again.changed || again.samplers < (two ? 8u : 7u)) sampOk = false;
    const f1f::SamplerBias off = f1f::sampler_bias_apply(0.0f);
    if (!off.changed || f1f::mirror_of(vis) || f1f::mirror_gpu(vg + inc)) sampOk = false;
    std::printf("samplers: %s (after more writes: %u biased)\n", sampOk ? "ok" : "FAILED", again.samplers);

    // the debug layer's errors and corruption messages (none expected)
    UINT64 bad = 0;
    ID3D12InfoQueue* q = nullptr;
    if (debugLayer && SUCCEEDED(d2->QueryInterface(IID_PPV_ARGS(&q))) && q) {
        const UINT64 n = q->GetNumStoredMessages();
        for (UINT64 i = 0; i < n; ++i) {
            SIZE_T len = 0;
            q->GetMessage(i, nullptr, &len);
            auto* msg = static_cast<D3D12_MESSAGE*>(malloc(len));
            if (msg && SUCCEEDED(q->GetMessage(i, msg, &len)) &&
                (msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR || msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION)) {
                ++bad;
                std::printf("debug layer: %s\n", msg->pDescription);
            }
            free(msg);
        }
        q->Release();
        std::printf("debug layer errors: %llu\n", (unsigned long long)bad);
    }
    return ok && bufOk && sampOk && bad == 0 ? 0 : 1;
}
