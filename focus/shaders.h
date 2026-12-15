// The shaders each pipeline state was made with (API level: the device's pipeline creation is hooked), so the
// focus replay can tell what a draw's shaders read.
#pragma once

#include <d3d12.h>

#include <cstdint>
#include <vector>

namespace f1f {

struct PsoInfo {
    ID3D12RootSignature* rootSig = nullptr;  // weak
    std::vector<uint8_t> vs, ps, cs;
};

bool install_shader_tracking(ID3D12Device* device);
const PsoInfo* pso_info(ID3D12PipelineState* pso);

}  // namespace f1f
