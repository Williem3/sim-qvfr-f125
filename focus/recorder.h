// F1 25 focus mod, milestone 1: record the game's D3D12 command lists (API level only: hooks on the D3D12
// runtime's command list and queue methods, nothing of the game's code or memory).
#pragma once

#include <d3d12.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace f1f {

enum class Op : uint8_t {
    RootSigG,
    RootSigC,
    Pso,
    Heaps,
    TableG,
    TableC,
    Const1G,
    ConstNG,
    CbvG,
    CbvC,
    SrvG,
    UavG,
    Topology,
    Ib,
    Vb,
    Viewports,
    Scissors,
    Stencil,
    Blend,
    Om,
    Draw,
    DrawIndexed,
    Indirect,
    Dispatch,
    Barrier,
    ClearRtv,
    ClearDsv,
    Copy,
    Resolve,
    Bundle,
    Const1C,
    ConstNC,
    SrvC,
    UavC,
    ClearUavU,
    ClearUavF,
    ClearState,
    WriteImm,
    OmViews,
    ClearView,
    UavView,  // what the handles of the op before named at record time (descriptors.h)
    Count
};
const char* op_name(Op op);

struct Rec {
    Op op;
    uint32_t off;  // payload start in ListRec::arena
};

// One recorded command list: from its Reset to its Close.
struct ListRec {
    ID3D12GraphicsCommandList* list = nullptr;
    std::vector<Rec> ops;
    std::vector<uint8_t> arena;
    template <class T>
    const T& at(const Rec& r) const {
        return *reinterpret_cast<const T*>(arena.data() + r.off);
    }
};

// What one ExecuteCommandLists sent while recording was on, in order.
struct Submit {
    ID3D12CommandQueue* queue = nullptr;
    std::vector<std::shared_ptr<const ListRec>> lists;
};

// Hooks the runtime's command list and queue methods (once). false: something didn't fit, nothing hooked.
bool install(ID3D12Device* device);
// Lists Reset while on are recorded; their submits are kept until clear().
void set_recording(bool on);
const std::vector<Submit>& submits();
void clear();
// Called after every ExecuteCommandLists that recorded a submit (outside the recorder's lock): the submit's index.
void set_after_submit(void (*fn)(ID3D12CommandQueue* q, size_t submit));
// Totals per op and the passes (render target changes) of what was submitted, into a text file.
void write_report(const char* path);

// Payloads (arena layout) the replay will read.
struct PTable {
    uint32_t index;
    uint64_t gpu;
};
struct PConst1 {
    uint32_t index, value, dest;
};
struct PConstN {
    uint32_t index, count, dest;
};  // followed by count uint32
struct PAddr {
    uint32_t index;
    uint64_t va;
};
struct PDraw {
    uint32_t a, b, c, d;
};
struct PDrawIdx {
    uint32_t count, instances, startIndex;
    int32_t baseVertex;
    uint32_t startInstance;
};
struct PIndirect {
    ID3D12CommandSignature* sig;
    uint32_t max;
    ID3D12Resource* args;
    uint64_t argOff;
    ID3D12Resource* countBuf;
    uint64_t countOff;
};
struct PIb {
    uint32_t present;
    D3D12_INDEX_BUFFER_VIEW view;
};
struct PVb {
    uint32_t start, count;
};  // followed by count D3D12_VERTEX_BUFFER_VIEW
struct PRects {
    uint32_t count;
};  // followed by count D3D12_VIEWPORT or D3D12_RECT
struct POm {
    uint32_t count, singleRange, hasDsv;
    D3D12_CPU_DESCRIPTOR_HANDLE dsv;
};  // then n RTV handles
struct PHeaps {
    uint32_t count;
};  // followed by count pointers
struct PClearRtv {
    D3D12_CPU_DESCRIPTOR_HANDLE rtv;
    float color[4];
};
struct PClearDsv {
    D3D12_CPU_DESCRIPTOR_HANDLE dsv;
    uint32_t flags;
    float depth;
    uint32_t stencil;
};
struct PBarriers {
    uint32_t count;
};  // followed by count D3D12_RESOURCE_BARRIER (8-aligned)
enum : uint32_t { kCopyBuf = 0, kCopyTex = 1, kCopyRes = 2 };
struct PCopyBuf {
    uint32_t kind;
    ID3D12Resource* dst;
    uint64_t dOff;
    ID3D12Resource* src;
    uint64_t sOff, n;
};
struct PCopyTex {
    uint32_t kind;
    D3D12_TEXTURE_COPY_LOCATION dst, src;
    uint32_t x, y, z, hasBox;
    D3D12_BOX box;
};
struct PResolve {
    ID3D12Resource* dst;
    uint32_t ds;
    ID3D12Resource* src;
    uint32_t ss;
    DXGI_FORMAT fmt;
};
struct PClearUav {
    uint64_t gpu, cpu;
    ID3D12Resource* resource;
    uint32_t v[4];
};  // v: uint or float bits
struct PWriteImm {
    uint32_t count;
};  // followed by count D3D12_WRITEBUFFERIMMEDIATE_PARAMETER, then count modes
struct POmViews {
    uint32_t count, hasDsv;
};  // followed by count+hasDsv ViewSnap (RTVs, then the DSV)

}  // namespace f1f
