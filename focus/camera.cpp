#include "camera.h"

#include <d3dcompiler.h>
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "buffers.h"
#include "recorder.h"

#pragma comment(lib, "d3dcompiler.lib")

namespace f1f {
namespace {

#ifdef F1F_LAB
const char kShader[] = R"(
RWByteAddressBuffer data : register(u0);
RWByteAddressBuffer counters : register(u1);
cbuffer C : register(b0) { uint count4; float zoom; float cx; float cy; uint eye; uint win4; uint pad0; uint pad1; };

float M(uint base, uint layout, uint c, uint r) {
    uint idx = layout == 0 ? r * 4 + c : c * 4 + r;
    return asfloat(data.Load(base + idx * 4));
}
void S(uint base, uint layout, uint c, uint r, float v) {
    uint idx = layout == 0 ? r * 4 + c : c * 4 + r;
    data.Store(base + idx * 4, asuint(v));
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint p = id.x;
    if (p >= count4 || (p % win4) + 4 > win4)
        return;
    uint base = p * 16;
    for (uint layout = 0; layout < 2; ++layout) {
        float wx = M(base, layout, 3, 0), wy = M(base, layout, 3, 1), wz = M(base, layout, 3, 2);
        float w2 = wx * wx + wy * wy + wz * wz;
        if (!(w2 > 1e-4 && w2 < 1e4))
            continue;
        if (abs(M(base, layout, 2, 0)) > 1e-4 || abs(M(base, layout, 2, 1)) > 1e-4 || abs(M(base, layout, 2, 2)) > 1e-4)
            continue;
        if (abs(M(base, layout, 2, 3) - 0.03) > 0.01)
            continue;
        float off = -(M(base, layout, 0, 0) * wx + M(base, layout, 0, 1) * wy + M(base, layout, 0, 2) * wz) / w2;
        float y0 = M(base, layout, 1, 0), y1 = M(base, layout, 1, 1), y2v = M(base, layout, 1, 2);
        float y2 = y0 * y0 + y1 * y1 + y2v * y2v;
        if (abs(sqrt(y2 / w2) - 1.016) > 0.02 || abs(abs(off) - 0.1686) > 0.01)
            continue;
        uint e = off < 0 ? 0 : 1;
        uint dummy;
        counters.InterlockedAdd((layout * 2 + e) * 4, 1, dummy);
        if (e == eye && zoom > 0) {
            for (uint r = 0; r < 4; ++r) {
                float w = M(base, layout, 3, r);
                S(base, layout, 0, r, zoom * (M(base, layout, 0, r) - cx * w));
                S(base, layout, 1, r, zoom * (M(base, layout, 1, r) - cy * w));
            }
        }
        return;
    }
}
)";
#endif  // F1F_LAB

// What each eye's projection looks like: its y scale 2/(up - down) and its off-centre (right + left)/(right - left), in
// tangents. Learnt from the game's own constant blocks (camera_learn), or given by the headset's FOV (camera_set_fov).
struct EyeProj {
    float ys, off;
};
EyeProj g_proj[2] = {};
bool g_known = false;
// While learning: how often each (y scale, off-centre) was seen, in thousandths, among the matrices shaped like an eye
// camera (reversed Z with F1 25's near plane 0.03).
std::map<std::pair<int, int>, uint32_t> g_seen;
std::mutex g_fovMutex;
EyeProj g_fovNew[2];
bool g_fovPending = false;

// The same test on the CPU, at one position. Returns layout*2+eye or -1.
int cpu_match(float* f, const CameraParams& prm, bool apply) {
    for (int layout = 0; layout < 2; ++layout) {
        const auto at = [&](int c, int r) -> float& { return layout == 0 ? f[r * 4 + c] : f[c * 4 + r]; };
        const float wx = at(3, 0), wy = at(3, 1), wz = at(3, 2);
        const float w2 = wx * wx + wy * wy + wz * wz;
        if (!(w2 > 1e-4f && w2 < 1e4f)) continue;
        if (std::fabs(at(2, 0)) > 1e-4f || std::fabs(at(2, 1)) > 1e-4f || std::fabs(at(2, 2)) > 1e-4f) continue;
        if (std::fabs(at(2, 3) - 0.03f) > 0.01f) continue;
        const float off = -(at(0, 0) * wx + at(0, 1) * wy + at(0, 2) * wz) / w2;
        const float y2 = at(1, 0) * at(1, 0) + at(1, 1) * at(1, 1) + at(1, 2) * at(1, 2);
        const float ys = std::sqrt(y2 / w2);
        if (!g_known) {
            if (ys > 0.3f && ys < 3.0f && std::fabs(off) < 0.6f)
                ++g_seen[{int(std::lround(ys * 1000)), int(std::lround(off * 1000))}];
            return -1;
        }
        int eye = -1;
        for (int e = 0; e < 2 && eye < 0; ++e)
            if (std::fabs(ys / g_proj[e].ys - 1.0f) < 0.02f && std::fabs(off - g_proj[e].off) < 0.01f) eye = e;
        if (eye < 0) continue;
        if (apply && eye == static_cast<int>(prm.eye) && prm.zoom > 0)
            for (int r = 0; r < 4; ++r) {
                const float w = at(3, r);
                at(0, r) = prm.zoom * (at(0, r) - prm.cx * w);
                at(1, r) = (prm.zoomY > 0 ? prm.zoomY : prm.zoom) * (at(1, r) - prm.cy * w);
            }
        return layout * 2 + eye;
    }
    return -1;
}

ID3D12Resource* make_buffer(ID3D12Device* d, D3D12_HEAP_TYPE heap, uint64_t size, D3D12_RESOURCE_STATES state,
                            D3D12_RESOURCE_FLAGS flags) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = heap;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = size;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    ID3D12Resource* r = nullptr;
    d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r));
    return r;
}

#ifdef F1F_LAB
D3D12_RESOURCE_BARRIER transition(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER x{};
    x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    x.Transition.pResource = r;
    x.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    x.Transition.StateBefore = a;
    x.Transition.StateAfter = b;
    return x;
}

void logf(FILE* f, const char* fmt, ...) {
    if (!f) return;
    va_list a;
    va_start(a, fmt);
    std::vfprintf(f, fmt, a);
    va_end(a);
    std::fputc('\n', f);
    std::fflush(f);
}

#endif  // F1F_LAB
}  // namespace

#ifdef F1F_LAB  // lab: the GPU camera pass test
bool camera_pass_test(ID3D12Device* device, const CameraParams& prm, CameraResult& res, const char* logPath) {
    FILE* log = nullptr;
    fopen_s(&log, logPath, "w");
    res = {};

    // 1. The distinct root CBV addresses the recorded frame bound (graphics).
    std::set<uint64_t> vas;
    for (const Submit& s : submits())
        for (const auto& lr : s.lists)
            for (const Rec& r : lr->ops)
                if (r.op == Op::CbvG) vas.insert(lr->at<PAddr>(r).va);
    res.addresses = static_cast<uint32_t>(vas.size());
    logf(log, "step 1: %u addresses", res.addresses);

    struct Win {
        BufferAt at;
        uint32_t len;
        uint64_t va;
    };
    // A bound address's constants end where the next bound address starts (the game sub-allocates a ring):
    // the window is that gap, at most kCameraWindow. Histogram of the gaps for the log.
    std::map<uint64_t, uint32_t> gaps;
    std::vector<uint64_t> sorted(vas.begin(), vas.end());
    std::vector<Win> wins;
    uint32_t looked = 0;
    for (size_t vi = 0; vi < sorted.size(); ++vi) {
        const uint64_t va = sorted[vi];
        const uint64_t gap = vi + 1 < sorted.size() ? sorted[vi + 1] - va : kCameraWindow;
        ++gaps[gap < 65536 ? gap : 65536];
        BufferAt at;
        if ((++looked % 500) == 0) logf(log, "  looked up %u", looked);
        if (!find_buffer(va, at)) {
            ++res.noBuffer;
            continue;
        }
        if (!at.cpuVisible) {
            ++res.notUpload;
            continue;
        }
        if (at.viaHeap) ++res.viaHeap;
        uint64_t len = at.remaining < kCameraWindow ? at.remaining : kCameraWindow;
        if (gap < len) len = gap;
        wins.push_back({at, static_cast<uint32_t>(len) & ~3u, va});
    }
    res.windows = static_cast<uint32_t>(wins.size());
    {
        std::string h = "gaps:";
        for (const auto& g : gaps) {
            char b[48];
            std::snprintf(b, sizeof(b), " %llu:%u", (unsigned long long)g.first, g.second);
            h += b;
        }
        logf(log, "%s", h.c_str());
    }
    logf(log, "addresses %u, windows %u (via heap %u), no buffer %u, not CPU-visible %u, tracked buffers %zu",
         res.addresses, res.windows, res.viaHeap, res.noBuffer, res.notUpload, tracked_buffers());
    if (wins.empty()) {
        if (log) std::fclose(log);
        return false;
    }

    // 2. Shader, root signature, pipeline.
    logf(log, "step 2: compile");
    ID3DBlob* cs = nullptr;
    ID3DBlob* err = nullptr;
    if (FAILED(D3DCompile(kShader, sizeof(kShader) - 1, "f1focus_camera", nullptr, nullptr, "main", "cs_5_0",
                          D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &cs, &err))) {
        logf(log, "shader: %s", err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        if (log) std::fclose(log);
        return false;
    }
    D3D12_ROOT_PARAMETER rp[3]{};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    rp[0].Descriptor.ShaderRegister = 0;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    rp[1].Descriptor.ShaderRegister = 1;
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp[2].Constants.ShaderRegister = 0;
    rp[2].Constants.Num32BitValues = 8;
    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 3;
    rsd.pParameters = rp;
    ID3DBlob* rsBlob = nullptr;
    ID3D12RootSignature* rs = nullptr;
    ID3D12PipelineState* pso = nullptr;
    D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsBlob, nullptr);
    device->CreateRootSignature(0, rsBlob->GetBufferPointer(), rsBlob->GetBufferSize(), IID_PPV_ARGS(&rs));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = rs;
    pd.CS = {cs->GetBufferPointer(), cs->GetBufferSize()};
    device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso));

    logf(log, "step 3: buffers (pso %p)", (void*)pso);
    // 3. Buffers: work (ours, patched), readbacks of the originals and of the result, counters.
    const uint64_t total = uint64_t(wins.size()) * kCameraWindow;
    ID3D12Resource* work = make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, total, D3D12_RESOURCE_STATE_COPY_DEST,
                                       D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    ID3D12Resource* origRb =
        make_buffer(device, D3D12_HEAP_TYPE_READBACK, total, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
    ID3D12Resource* outRb =
        make_buffer(device, D3D12_HEAP_TYPE_READBACK, total, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
    ID3D12Resource* cnt = make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_STATE_COPY_DEST,
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    ID3D12Resource* zero = make_buffer(device, D3D12_HEAP_TYPE_UPLOAD, total + 256, D3D12_RESOURCE_STATE_GENERIC_READ,
                                       D3D12_RESOURCE_FLAG_NONE);
    ID3D12Resource* cntRb =
        make_buffer(device, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
    {
        void* p = nullptr;
        zero->Map(0, nullptr, &p);
        std::memset(p, 0, static_cast<size_t>(total + 256));
        zero->Unmap(0, nullptr);
    }

    logf(log, "step 4: record");
    // 4. Record: zero, copy windows (to work and to the originals' readback), dispatch, read back.
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue* q = nullptr;
    ID3D12CommandAllocator* al = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    device->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al));
    device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al, nullptr, IID_PPV_ARGS(&cl));
    device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));

    cl->CopyBufferRegion(work, 0, zero, 0, total);
    cl->CopyBufferRegion(cnt, 0, zero, 0, 256);
    for (size_t i = 0; i < wins.size(); ++i) {
        cl->CopyBufferRegion(work, i * kCameraWindow, wins[i].at.resource, wins[i].at.offset, wins[i].len);
        cl->CopyBufferRegion(origRb, i * kCameraWindow, wins[i].at.resource, wins[i].at.offset, wins[i].len);
    }
    D3D12_RESOURCE_BARRIER b1[2] = {
        transition(work, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        transition(cnt, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
    cl->ResourceBarrier(2, b1);
    cl->SetComputeRootSignature(rs);
    cl->SetPipelineState(pso);
    cl->SetComputeRootUnorderedAccessView(0, work->GetGPUVirtualAddress());
    cl->SetComputeRootUnorderedAccessView(1, cnt->GetGPUVirtualAddress());
    const uint32_t count4 = static_cast<uint32_t>(total / 16);
    uint32_t c[8];
    c[0] = count4;
    std::memcpy(&c[1], &prm.zoom, 4);
    std::memcpy(&c[2], &prm.cx, 4);
    std::memcpy(&c[3], &prm.cy, 4);
    c[4] = prm.eye;
    c[5] = kCameraWindow / 16;
    c[6] = c[7] = 0;
    cl->SetComputeRoot32BitConstants(2, 8, c, 0);
    cl->Dispatch((count4 + 63) / 64, 1, 1);
    D3D12_RESOURCE_BARRIER b2[2] = {
        transition(work, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
        transition(cnt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)};
    cl->ResourceBarrier(2, b2);
    cl->CopyBufferRegion(outRb, 0, work, 0, total);
    cl->CopyBufferRegion(cntRb, 0, cnt, 0, 256);
    cl->Close();
    ID3D12CommandList* lists[] = {cl};
    const LARGE_INTEGER t0 = [] {
        LARGE_INTEGER t;
        QueryPerformanceCounter(&t);
        return t;
    }();
    logf(log, "step 5: execute");
    q->ExecuteCommandLists(1, lists);
    q->Signal(fence, 1);
    HANDLE ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    fence->SetEventOnCompletion(1, ev);
    WaitForSingleObject(ev, 10000);
    CloseHandle(ev);
    LARGE_INTEGER t1, fq;
    QueryPerformanceCounter(&t1);
    QueryPerformanceFrequency(&fq);
    logf(log, "gpu pass (copy %llu KB + dispatch + readback): %.2f ms wall", (unsigned long long)(total / 1024),
         1000.0 * double(t1.QuadPart - t0.QuadPart) / double(fq.QuadPart));

    logf(log, "step 6: compare");
    // 5. Compare with the CPU reference on the same windows.
    void* po = nullptr;
    void* pg = nullptr;
    void* pc = nullptr;
    D3D12_RANGE all{0, static_cast<SIZE_T>(total)};
    origRb->Map(0, &all, &po);
    outRb->Map(0, &all, &pg);
    D3D12_RANGE cr{0, 256};
    cntRb->Map(0, &cr, &pc);
    const uint32_t* gc = static_cast<const uint32_t*>(pc);
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 2; ++e) res.gpuHits[l][e] = gc[l * 2 + e];

    std::vector<float> ref(static_cast<size_t>(total / 4));
    std::memcpy(ref.data(), po, static_cast<size_t>(total));
    const float* gpu = static_cast<const float*>(pg);
    const uint32_t winF = kCameraWindow / 4;
    std::map<uint64_t, uint32_t> eyesAt;  // bound address -> bit 1 left, bit 2 right: matrices found in its window
    for (size_t w = 0; w < wins.size(); ++w) {
        float* base = ref.data() + w * winF;
        // aligned positions (what the GPU tests)
        for (uint32_t i = 0; i + 16 <= winF; i += 4) {
            const int m = cpu_match(base + i, prm, true);
            if (m >= 0) {
                eyesAt[wins[w].va] |= 1u << (m % 2);
                ++res.cpuHits[m / 2][m % 2];
                if (i * 4 > res.maxHitOffset) res.maxHitOffset = i * 4;
            }
        }
        // unaligned positions on an untouched copy: hits the GPU would miss
        std::vector<float> raw(static_cast<const float*>(po) + w * winF,
                               static_cast<const float*>(po) + (w + 1) * winF);
        for (uint32_t i = 0; i + 16 <= winF; ++i)
            if ((i % 4) != 0 && cpu_match(raw.data() + i, prm, false) >= 0) ++res.cpuUnaligned;
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        const float a = ref[i], g = gpu[i];
        if (std::memcmp(&a, &g, 4) != 0) {
            const float d = std::fabs(a - g);
            const float tol = 1e-5f * (std::fabs(a) > 1.0f ? std::fabs(a) : 1.0f);
            if (!(d <= tol)) ++res.mismatches;
            if (d > res.maxDiff) res.maxDiff = d;
        }
    }
    logf(log, "hits GPU rows L %u R %u, cols L %u R %u", res.gpuHits[0][0], res.gpuHits[0][1], res.gpuHits[1][0],
         res.gpuHits[1][1]);
    logf(log, "hits CPU rows L %u R %u, cols L %u R %u, unaligned %u, max offset in window %u", res.cpuHits[0][0],
         res.cpuHits[0][1], res.cpuHits[1][0], res.cpuHits[1][1], res.cpuUnaligned, res.maxHitOffset);
    logf(log, "GPU vs CPU: %llu floats differ beyond 1e-5, max diff %g", (unsigned long long)res.mismatches,
         res.maxDiff);

    // Coverage: per eye-size pass, how many draws have an eye matrix in one of their bound root CBVs.
    for (const Submit& s : submits())
        for (const auto& lr : s.lists) {
            uint64_t bound[16] = {};
            uint32_t vw = 0, vh = 0, draws = 0, withL = 0, withR = 0, none = 0;
            bool any = false;
            auto flush = [&] {
                if (draws && vw >= 4000)
                    logf(log, "pass %p %ux%u: %u draws, left matrix %u, right matrix %u, none %u", (void*)lr->list, vw,
                         vh, draws, withL, withR, none);
                draws = withL = withR = none = 0;
            };
            for (const Rec& r : lr->ops) {
                if (r.op == Op::Om) {
                    flush();
                } else if (r.op == Op::RootSigG) {
                    std::memset(bound, 0, sizeof(bound));
                } else if (r.op == Op::CbvG) {
                    const PAddr& a = lr->at<PAddr>(r);
                    if (a.index < 16) bound[a.index] = a.va;
                } else if (r.op == Op::Viewports) {
                    if (lr->at<PRects>(r).count) {
                        D3D12_VIEWPORT v;
                        std::memcpy(&v, lr->arena.data() + r.off + sizeof(PRects), sizeof(v));
                        vw = static_cast<uint32_t>(v.Width);
                        vh = static_cast<uint32_t>(v.Height);
                    }
                } else if (r.op == Op::Draw || r.op == Op::DrawIndexed || r.op == Op::Indirect) {
                    ++draws;
                    uint32_t eyes = 0;
                    for (uint64_t va : bound)
                        if (va) {
                            auto it = eyesAt.find(va);
                            if (it != eyesAt.end()) eyes |= it->second;
                        }
                    if (eyes & 1) ++withL;
                    if (eyes & 2) ++withR;
                    if (!eyes) ++none;
                    any = true;
                }
            }
            flush();
            (void)any;
        }

    origRb->Unmap(0, nullptr);
    outRb->Unmap(0, nullptr);
    cntRb->Unmap(0, nullptr);
    for (IUnknown* u :
         std::initializer_list<IUnknown*>{cl, al, q, fence, work, origRb, outRb, cnt, zero, cntRb, pso, rs, rsBlob, cs})
        if (u) u->Release();
    if (err) err->Release();
    if (log) std::fclose(log);
    return true;
}
#endif  // F1F_LAB

}  // namespace f1f

namespace f1f {

int camera_match(const float* m16) {
    float f[16];
    std::memcpy(f, m16, sizeof(f));
    CameraParams none;
    return cpu_match(f, none, false);
}

bool read_back(ID3D12Device* device, uint64_t va, uint32_t size, std::vector<uint8_t>& out) {
    BufferAt at;
    if (!find_buffer(va, at) || at.remaining < size) return false;
    ID3D12Resource* rb =
        make_buffer(device, D3D12_HEAP_TYPE_READBACK, size, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue* q = nullptr;
    ID3D12CommandAllocator* al = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    device->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al));
    device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al, nullptr, IID_PPV_ARGS(&cl));
    device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    cl->CopyBufferRegion(rb, 0, at.resource, at.offset, size);
    cl->Close();
    ID3D12CommandList* lists[] = {cl};
    q->ExecuteCommandLists(1, lists);
    q->Signal(fence, 1);
    HANDLE ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    fence->SetEventOnCompletion(1, ev);
    WaitForSingleObject(ev, 10000);
    CloseHandle(ev);
    void* p = nullptr;
    D3D12_RANGE r{0, size};
    bool ok = SUCCEEDED(rb->Map(0, &r, &p)) && p;
    if (ok) {
        out.assign(static_cast<uint8_t*>(p), static_cast<uint8_t*>(p) + size);
        rb->Unmap(0, nullptr);
    }
    for (IUnknown* u : std::initializer_list<IUnknown*>{cl, al, q, fence, rb})
        if (u) u->Release();
    return ok;
}

}  // namespace f1f

namespace f1f {
// Where the eye's forward axis falls in its NDC (the projection's off-centre: x = -(l+r)/(r-l), y the same), from a
// matching camera matrix. Sim-QVFR's focus box is centred on that axis (plus the gaze).
bool camera_axis(const float* m16, float& ax, float& ay) {
    float f[16];
    std::memcpy(f, m16, sizeof(f));
    CameraParams none;
    const int k = cpu_match(f, none, false);
    if (k < 0) return false;
    const int layout = k / 2;
    const auto at = [&](int c, int r) -> float { return layout == 0 ? f[r * 4 + c] : f[c * 4 + r]; };
    const float wx = at(3, 0), wy = at(3, 1), wz = at(3, 2);
    const float w2 = wx * wx + wy * wy + wz * wz;
    ax = (at(0, 0) * wx + at(0, 1) * wy + at(0, 2) * wz) / w2;
    ay = (at(1, 0) * wx + at(1, 1) * wy + at(1, 2) * wz) / w2;
    return true;
}

bool camera_proj(const float* m16, float& ax, float& ay, float& xs, float& ys) {
    if (!camera_axis(m16, ax, ay)) return false;
    float f[16];
    std::memcpy(f, m16, sizeof(f));
    CameraParams none;
    const int layout = cpu_match(f, none, false) / 2;
    const auto at = [&](int c, int r) -> float { return layout == 0 ? f[r * 4 + c] : f[c * 4 + r]; };
    const float w2 = at(3, 0) * at(3, 0) + at(3, 1) * at(3, 1) + at(3, 2) * at(3, 2);
    const float x2 = at(0, 0) * at(0, 0) + at(0, 1) * at(0, 1) + at(0, 2) * at(0, 2);
    const float y2 = at(1, 0) * at(1, 0) + at(1, 1) * at(1, 1) + at(1, 2) * at(1, 2);
    xs = std::sqrt((std::max)(0.0f, x2 / w2 - ax * ax));
    ys = std::sqrt((std::max)(0.0f, y2 / w2 - ay * ay));
    return xs > 0.1f && ys > 0.1f;
}

int camera_narrow(float* m16, const CameraParams& prm) {
    return cpu_match(m16, prm, true);
}
}  // namespace f1f

namespace f1f {
void camera_set_fov(const float tan[2][4]) {
    EyeProj p[2];
    for (int e = 0; e < 2; ++e) {
        const float l = tan[e][0], r = tan[e][1], u = tan[e][2], d = tan[e][3];
        if (!(r - l > 0.1f) || !(u - d > 0.1f)) return;
        p[e] = {2.0f / (u - d), (r + l) / (r - l)};
    }
    std::lock_guard<std::mutex> lk(g_fovMutex);
    g_fovNew[0] = p[0], g_fovNew[1] = p[1];
    g_fovPending = true;
}

bool camera_take_fov(float out[2][2]) {
    std::lock_guard<std::mutex> lk(g_fovMutex);
    if (!g_fovPending) return false;
    g_fovPending = false;
    static bool first = true;  // the first one is always said (it may equal the built-in values)
    bool changed = first;
    first = false;
    for (int e = 0; e < 2; ++e) {
        changed |=
            std::fabs(g_proj[e].ys - g_fovNew[e].ys) > 1e-4f || std::fabs(g_proj[e].off - g_fovNew[e].off) > 1e-4f;
        g_proj[e] = g_fovNew[e];
        g_known = true;
        out[e][0] = g_proj[e].ys, out[e][1] = g_proj[e].off;
    }
    return changed;
}
}  // namespace f1f

namespace f1f {
int camera_learn(float out[2][2]) {
    if (g_known) return 0;
    static uint32_t runs = 0;
    ++runs;
    // The most seen projection with the axis left of centre (the left eye) and right of it (the right eye).
    std::pair<int, int> best[2] = {};
    uint32_t n[2] = {};
    for (const auto& kv : g_seen) {
        const int e = kv.first.second < 0 ? 0 : 1;
        if (kv.second > n[e]) n[e] = kv.second, best[e] = kv.first;
    }
    const bool both = n[0] >= 2 && n[1] >= 2;
    // Both eyes seen: learnt. One side only for 30 runs (a headset whose eyes have centred projections): that one for
    // both eyes; they can't be told apart then.
    if (!both && (runs < 30 || (!n[0] && !n[1]))) return 0;
    for (int e = 0; e < 2; ++e) {
        const std::pair<int, int>& b = both ? best[e] : best[n[0] ? 0 : 1];
        g_proj[e] = {float(b.first) / 1000.0f, float(b.second) / 1000.0f};
        out[e][0] = g_proj[e].ys, out[e][1] = g_proj[e].off;
    }
    g_known = true;
    g_seen.clear();
    return both ? 1 : 2;
}
}  // namespace f1f

namespace f1f {
uint64_t camera_observed() {
    uint64_t n = 0;
    for (const auto& kv : g_seen) n += kv.second;
    return n;
}
}  // namespace f1f
