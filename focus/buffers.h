// Which buffer a GPU virtual address belongs to: the device's resource creation methods are hooked (API level)
// and every buffer's address range is kept, so a root CBV address can be copied from (CopyBufferRegion needs the
// resource and an offset, not an address).
#pragma once

#include <d3d12.h>

#include <cstdint>

namespace f1f {

struct BufferAt {
    ID3D12Resource* resource = nullptr;  // not held (weak): valid while the game keeps the buffer
    uint64_t offset = 0;                 // of the address in the buffer
    uint64_t remaining = 0;              // bytes from the address to the buffer's end
    D3D12_HEAP_TYPE heap = D3D12_HEAP_TYPE_DEFAULT;
    bool cpuVisible = false;  // upload, or a custom heap the CPU writes (always readable by a copy)
    bool viaHeap = false;     // found through its heap: a buffer of ours placed over the whole heap
};

bool install_buffer_tracking(ID3D12Device* device);
bool find_buffer(uint64_t va, BufferAt& out);
size_t tracked_buffers();

}  // namespace f1f
