/* The vtable slot of each D3D12 method the recorder hooks, taken from d3d12.h's C interface (no hand-counted
   numbers). Compiled as C on purpose: the C++ view of d3d12.h has no vtable structs. */
#define CINTERFACE
#define COBJMACROS
#include <stddef.h>
#include <d3d12.h>

#include "vt_index.h"

#define L(m) (int)(offsetof(ID3D12GraphicsCommandListVtbl, m) / sizeof(void*))

void f1f_vt_indices(F1fVtIndex* o) {
    o->Close = L(Close);
    o->Reset = L(Reset);
    o->DrawInstanced = L(DrawInstanced);
    o->DrawIndexedInstanced = L(DrawIndexedInstanced);
    o->Dispatch = L(Dispatch);
    o->CopyBufferRegion = L(CopyBufferRegion);
    o->CopyTextureRegion = L(CopyTextureRegion);
    o->CopyResource = L(CopyResource);
    o->ResolveSubresource = L(ResolveSubresource);
    o->IASetPrimitiveTopology = L(IASetPrimitiveTopology);
    o->RSSetViewports = L(RSSetViewports);
    o->RSSetScissorRects = L(RSSetScissorRects);
    o->OMSetBlendFactor = L(OMSetBlendFactor);
    o->OMSetStencilRef = L(OMSetStencilRef);
    o->SetPipelineState = L(SetPipelineState);
    o->ResourceBarrier = L(ResourceBarrier);
    o->ExecuteBundle = L(ExecuteBundle);
    o->SetDescriptorHeaps = L(SetDescriptorHeaps);
    o->SetComputeRootSignature = L(SetComputeRootSignature);
    o->SetGraphicsRootSignature = L(SetGraphicsRootSignature);
    o->SetComputeRootDescriptorTable = L(SetComputeRootDescriptorTable);
    o->SetGraphicsRootDescriptorTable = L(SetGraphicsRootDescriptorTable);
    o->SetGraphicsRoot32BitConstant = L(SetGraphicsRoot32BitConstant);
    o->SetGraphicsRoot32BitConstants = L(SetGraphicsRoot32BitConstants);
    o->SetComputeRootConstantBufferView = L(SetComputeRootConstantBufferView);
    o->SetGraphicsRootConstantBufferView = L(SetGraphicsRootConstantBufferView);
    o->SetGraphicsRootShaderResourceView = L(SetGraphicsRootShaderResourceView);
    o->SetGraphicsRootUnorderedAccessView = L(SetGraphicsRootUnorderedAccessView);
    o->IASetIndexBuffer = L(IASetIndexBuffer);
    o->IASetVertexBuffers = L(IASetVertexBuffers);
    o->OMSetRenderTargets = L(OMSetRenderTargets);
    o->ClearDepthStencilView = L(ClearDepthStencilView);
    o->ClearRenderTargetView = L(ClearRenderTargetView);
    o->ExecuteIndirect = L(ExecuteIndirect);
    o->SetComputeRoot32BitConstant = L(SetComputeRoot32BitConstant);
    o->SetComputeRoot32BitConstants = L(SetComputeRoot32BitConstants);
    o->SetComputeRootShaderResourceView = L(SetComputeRootShaderResourceView);
    o->SetComputeRootUnorderedAccessView = L(SetComputeRootUnorderedAccessView);
    o->ClearUnorderedAccessViewUint = L(ClearUnorderedAccessViewUint);
    o->ClearUnorderedAccessViewFloat = L(ClearUnorderedAccessViewFloat);
    o->ClearState = L(ClearState);
    o->WriteBufferImmediate = (int)(offsetof(ID3D12GraphicsCommandList2Vtbl, WriteBufferImmediate) / sizeof(void*));
    o->QueueExecuteCommandLists = (int)(offsetof(ID3D12CommandQueueVtbl, ExecuteCommandLists) / sizeof(void*));
}

#define D(m) (int)(offsetof(ID3D12Device14Vtbl, m) / sizeof(void*))
void f1f_dev_indices(F1fDevIndex* o) {
    o->CreateCommittedResource = D(CreateCommittedResource);
    o->CreatePlacedResource = D(CreatePlacedResource);
    o->CreateCommittedResource1 = D(CreateCommittedResource1);
    o->CreateCommittedResource2 = D(CreateCommittedResource2);
    o->CreatePlacedResource1 = D(CreatePlacedResource1);
    o->CreateCommittedResource3 = D(CreateCommittedResource3);
    o->CreatePlacedResource2 = D(CreatePlacedResource2);
    o->CreateGraphicsPipelineState = D(CreateGraphicsPipelineState);
    o->CreateComputePipelineState = D(CreateComputePipelineState);
    o->CreateDescriptorHeap = D(CreateDescriptorHeap);
    o->CreateConstantBufferView = D(CreateConstantBufferView);
    o->CopyDescriptors = D(CopyDescriptors);
    o->CopyDescriptorsSimple = D(CopyDescriptorsSimple);
    o->CreateShaderResourceView = D(CreateShaderResourceView);
    o->CreateUnorderedAccessView = D(CreateUnorderedAccessView);
    o->CreateRenderTargetView = D(CreateRenderTargetView);
    o->CreateDepthStencilView = D(CreateDepthStencilView);
    o->CreateSampler = D(CreateSampler);
    o->CreateSampler2 = D(CreateSampler2);
}
