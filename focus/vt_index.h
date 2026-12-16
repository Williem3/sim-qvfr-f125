#pragma once
#ifdef __cplusplus
extern "C" {
#endif

typedef struct F1fVtIndex {
    int Close, Reset, DrawInstanced, DrawIndexedInstanced, Dispatch, CopyBufferRegion, CopyTextureRegion, CopyResource,
        ResolveSubresource, IASetPrimitiveTopology, RSSetViewports, RSSetScissorRects, OMSetBlendFactor,
        OMSetStencilRef, SetPipelineState, ResourceBarrier, ExecuteBundle, SetDescriptorHeaps, SetComputeRootSignature,
        SetGraphicsRootSignature, SetComputeRootDescriptorTable, SetGraphicsRootDescriptorTable,
        SetGraphicsRoot32BitConstant, SetGraphicsRoot32BitConstants, SetComputeRootConstantBufferView,
        SetGraphicsRootConstantBufferView, SetGraphicsRootShaderResourceView, SetGraphicsRootUnorderedAccessView,
        IASetIndexBuffer, IASetVertexBuffers, OMSetRenderTargets, ClearDepthStencilView, ClearRenderTargetView,
        ExecuteIndirect, QueueExecuteCommandLists, SetComputeRoot32BitConstant, SetComputeRoot32BitConstants,
        SetComputeRootShaderResourceView, SetComputeRootUnorderedAccessView, ClearUnorderedAccessViewUint,
        ClearUnorderedAccessViewFloat, ClearState, WriteBufferImmediate;
} F1fVtIndex;

void f1f_vt_indices(F1fVtIndex* out);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
extern "C" {
#endif
typedef struct F1fDevIndex {
    int CreateCommittedResource, CreatePlacedResource, CreateCommittedResource1, CreateCommittedResource2,
        CreatePlacedResource1, CreateCommittedResource3, CreatePlacedResource2, CreateGraphicsPipelineState,
        CreateComputePipelineState, CreateDescriptorHeap, CreateConstantBufferView, CopyDescriptors,
        CopyDescriptorsSimple, CreateShaderResourceView, CreateUnorderedAccessView, CreateRenderTargetView,
        CreateDepthStencilView, CreateSampler, CreateSampler2;
} F1fDevIndex;
void f1f_dev_indices(F1fDevIndex* out);
#ifdef __cplusplus
}
#endif
