// Checks that the focus hooks go on a device of the system D3D12 (no Agility runtime), as in the test program.
#include <windows.h>
#include <d3d12.h>
#include <cstdio>
#include "focus_mod.h"
int main() {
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
    return ok ? 0 : 1;
}
