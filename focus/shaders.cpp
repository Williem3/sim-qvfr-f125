#include "shaders.h"

#include <windows.h>

#include <mutex>
#include <unordered_map>

#include "vt_index.h"

namespace f1f {
namespace {

std::mutex g_mutex;
std::unordered_map<ID3D12PipelineState*, PsoInfo> g_psos;
F1fDevIndex g_dv{};
void* g_origGfx = nullptr;
void* g_origCompute = nullptr;
bool g_installed = false;

std::vector<uint8_t> copy_of(const D3D12_SHADER_BYTECODE& b) {
    if (!b.pShaderBytecode || !b.BytecodeLength) return {};
    const uint8_t* p = static_cast<const uint8_t*>(b.pShaderBytecode);
    return std::vector<uint8_t>(p, p + b.BytecodeLength);
}

void keep(HRESULT hr, void** ppv, PsoInfo&& info) {
    if (FAILED(hr) || !ppv || !*ppv) return;
    ID3D12PipelineState* pso = nullptr;
    if (FAILED(static_cast<IUnknown*>(*ppv)->QueryInterface(IID_PPV_ARGS(&pso))) || !pso) return;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_psos[pso] = std::move(info);
    }
    pso->Release();
}

HRESULT STDMETHODCALLTYPE hGfx(ID3D12Device* d, const D3D12_GRAPHICS_PIPELINE_STATE_DESC* desc, REFIID id, void** ppv) {
    const HRESULT hr = reinterpret_cast<HRESULT(STDMETHODCALLTYPE*)(
        ID3D12Device*, const D3D12_GRAPHICS_PIPELINE_STATE_DESC*, REFIID, void**)>(g_origGfx)(d, desc, id, ppv);
    if (desc) {
        PsoInfo i;
        i.rootSig = desc->pRootSignature;
        i.vs = copy_of(desc->VS);
        i.ps = copy_of(desc->PS);
        keep(hr, ppv, std::move(i));
    }
    return hr;
}
HRESULT STDMETHODCALLTYPE hCompute(ID3D12Device* d, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID id,
                                   void** ppv) {
    const HRESULT hr = reinterpret_cast<HRESULT(STDMETHODCALLTYPE*)(
        ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**)>(g_origCompute)(d, desc, id, ppv);
    if (desc) {
        PsoInfo i;
        i.rootSig = desc->pRootSignature;
        i.cs = copy_of(desc->CS);
        keep(hr, ppv, std::move(i));
    }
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

bool install_shader_tracking(ID3D12Device* device) {
    if (g_installed) return true;
    f1f_dev_indices(&g_dv);
    void** vt = *reinterpret_cast<void***>(device);
    g_installed = patch_slot(vt, g_dv.CreateGraphicsPipelineState, (void*)hGfx, &g_origGfx) &&
                  patch_slot(vt, g_dv.CreateComputePipelineState, (void*)hCompute, &g_origCompute);
    return g_installed;
}

const PsoInfo* pso_info(ID3D12PipelineState* pso) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_psos.find(pso);
    return it == g_psos.end() ? nullptr : &it->second;
}

}  // namespace f1f
