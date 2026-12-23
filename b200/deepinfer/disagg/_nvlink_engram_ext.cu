#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <string>

namespace {

constexpr int kMaxPeers = 8;
constexpr int kMaxLayers = 8;

struct PeerPtrTable {
    uint64_t data_ptrs[kMaxPeers];
    uint64_t sf_ptrs[kMaxPeers];
};

struct LayerLayoutTable {
    int64_t n_local[kMaxLayers];
    int64_t prefix_entries[kMaxLayers];
};

// 8 threads (quarter-warp) cooperate per (layer, token, slot) entry for coalesced 128B+ NVLink 5.0 loads.
__global__ void nvlink_engram_fetch_kernel(
    PeerPtrTable peers,
    LayerLayoutTable layout,
    const int32_t* __restrict__ indices,   // [num_layers, num_tokens, num_entries_per_token]
    uint8_t* __restrict__ fetched_base,    // [num_layers, num_max_tokens, num_entries_per_token, row_bytes]
    int32_t* __restrict__ fetched_sf_base, // nullable if num_sf_packs == 0
    int world_size,
    int num_layers,
    int num_tokens,
    int num_max_tokens,
    int num_entries_per_token,
    int row_bytes,       // multiple of 16
    int num_sf_packs,    // 0 if BF16, else >0 (each pack is int32 = 4 UE8M0 bytes)
    int sf_token_stride,
    int sf_hidden_stride,
    int sf_layer_stride
) {
    const int group_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const int lane8 = threadIdx.x & 7;
    const int num_groups = (gridDim.x * blockDim.x) >> 3;

    const int64_t entries_per_layer = static_cast<int64_t>(num_tokens) * num_entries_per_token;
    const int64_t total_entries = entries_per_layer * num_layers;
    const int n_vec16 = row_bytes >> 4;
    const int64_t layer_recv_bytes = static_cast<int64_t>(num_max_tokens) * num_entries_per_token * row_bytes;

    for (int64_t flat = group_id; flat < total_entries; flat += num_groups) {
        const int layer_idx = static_cast<int>(flat / entries_per_layer);
        const int64_t entry_idx = flat - static_cast<int64_t>(layer_idx) * entries_per_layer;
        const int32_t global_idx = __ldg(indices + flat);

        int4* __restrict__ dst_v4 = reinterpret_cast<int4*>(
            fetched_base + static_cast<int64_t>(layer_idx) * layer_recv_bytes + entry_idx * row_bytes
        );

        if (global_idx < 0) {
            const int4 zero4 = make_int4(0, 0, 0, 0);
            #pragma unroll 4
            for (int v = lane8; v < n_vec16; v += 8) {
                dst_v4[v] = zero4;
            }
            if (num_sf_packs > 0 && fetched_sf_base != nullptr) {
                const int token_idx = static_cast<int>(entry_idx / num_entries_per_token);
                const int slot_idx = static_cast<int>(entry_idx - static_cast<int64_t>(token_idx) * num_entries_per_token);
                int32_t* __restrict__ dst_sf = fetched_sf_base
                    + static_cast<int64_t>(layer_idx) * sf_layer_stride
                    + static_cast<int64_t>(token_idx) * sf_token_stride
                    + static_cast<int64_t>(slot_idx) * num_sf_packs * sf_hidden_stride;
                for (int p = lane8; p < num_sf_packs; p += 8) {
                    dst_sf[static_cast<int64_t>(p) * sf_hidden_stride] = 0;
                }
            }
            continue;
        }

        const int64_t n_local = layout.n_local[layer_idx];
        const int owner = static_cast<int>(global_idx / n_local);
        const int64_t local_idx = static_cast<int64_t>(global_idx) - static_cast<int64_t>(owner) * n_local;
        const int64_t row_off = layout.prefix_entries[layer_idx] + local_idx;

        if (owner >= 0 && owner < world_size) {
            const int4* __restrict__ src_v4 = reinterpret_cast<const int4*>(
                peers.data_ptrs[owner] + row_off * row_bytes
            );
            #pragma unroll 4
            for (int v = lane8; v < n_vec16; v += 8) {
                dst_v4[v] = __ldg(src_v4 + v);
            }
            if (num_sf_packs > 0 && fetched_sf_base != nullptr) {
                const int32_t* __restrict__ src_sf = reinterpret_cast<const int32_t*>(peers.sf_ptrs[owner])
                    + row_off * num_sf_packs;
                const int token_idx = static_cast<int>(entry_idx / num_entries_per_token);
                const int slot_idx = static_cast<int>(entry_idx - static_cast<int64_t>(token_idx) * num_entries_per_token);
                int32_t* __restrict__ dst_sf = fetched_sf_base
                    + static_cast<int64_t>(layer_idx) * sf_layer_stride
                    + static_cast<int64_t>(token_idx) * sf_token_stride
                    + static_cast<int64_t>(slot_idx) * num_sf_packs * sf_hidden_stride;
                for (int p = lane8; p < num_sf_packs; p += 8) {
                    dst_sf[static_cast<int64_t>(p) * sf_hidden_stride] = __ldg(src_sf + p);
                }
            }
        }
    }
}

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

uint64_t raw_cuda_malloc(int64_t nbytes) {
    void* ptr = nullptr;
    check_cuda(cudaMalloc(&ptr, static_cast<size_t>(nbytes)), "cudaMalloc");
    return reinterpret_cast<uint64_t>(ptr);
}

void raw_cuda_free(uint64_t ptr) {
    if (ptr != 0) {
        check_cuda(cudaFree(reinterpret_cast<void*>(ptr)), "cudaFree");
    }
}

py::bytes ipc_get_mem_handle(uint64_t ptr) {
    cudaIpcMemHandle_t handle;
    check_cuda(cudaIpcGetMemHandle(&handle, reinterpret_cast<void*>(ptr)), "cudaIpcGetMemHandle");
    return py::bytes(reinterpret_cast<const char*>(&handle), sizeof(handle));
}

uint64_t ipc_open_mem_handle(const std::string& handle_bytes) {
    if (handle_bytes.size() != sizeof(cudaIpcMemHandle_t)) {
        throw std::runtime_error("Invalid cudaIpcMemHandle_t size");
    }
    cudaIpcMemHandle_t handle;
    memcpy(&handle, handle_bytes.data(), sizeof(handle));
    void* ptr = nullptr;
    check_cuda(cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess), "cudaIpcOpenMemHandle");
    return reinterpret_cast<uint64_t>(ptr);
}

void ipc_close_mem_handle(uint64_t ptr) {
    if (ptr != 0) {
        cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr));
    }
}

void enable_peer_access(int peer_dev) {
    int cur_dev = 0;
    check_cuda(cudaGetDevice(&cur_dev), "cudaGetDevice");
    if (cur_dev == peer_dev) return;
    int can_access = 0;
    check_cuda(cudaDeviceCanAccessPeer(&can_access, cur_dev, peer_dev), "cudaDeviceCanAccessPeer");
    if (can_access) {
        cudaError_t err = cudaDeviceEnablePeerAccess(peer_dev, 0);
        if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
            check_cuda(err, "cudaDeviceEnablePeerAccess");
        }
        cudaGetLastError();
    }
}

void memcpy_async_default(uint64_t dst_ptr, uint64_t src_ptr, int64_t nbytes) {
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda(
        cudaMemcpyAsync(
            reinterpret_cast<void*>(dst_ptr),
            reinterpret_cast<const void*>(src_ptr),
            static_cast<size_t>(nbytes),
            cudaMemcpyDefault,
            stream
        ),
        "cudaMemcpyAsync"
    );
}

void launch_nvlink_engram_fetch(
    const std::vector<uint64_t>& peer_data_ptrs,
    const std::vector<uint64_t>& peer_sf_ptrs,
    const std::vector<int64_t>& n_local_per_layer,
    const std::vector<int64_t>& prefix_entries,
    const torch::Tensor& indices,
    uint64_t fetched_base_ptr,
    const c10::optional<torch::Tensor>& fetched_sf,
    int num_max_tokens,
    int row_bytes,
    int num_sf_packs,
    int sf_token_stride,
    int sf_hidden_stride,
    int sf_layer_stride
) {
    TORCH_CHECK(indices.is_cuda() && indices.is_contiguous() && indices.scalar_type() == torch::kInt32);
    TORCH_CHECK(indices.dim() == 3);
    TORCH_CHECK(row_bytes % 16 == 0, "row_bytes must be a multiple of 16");
    const int world_size = static_cast<int>(peer_data_ptrs.size());
    const int num_layers = static_cast<int>(indices.size(0));
    const int num_tokens = static_cast<int>(indices.size(1));
    const int num_entries_per_token = static_cast<int>(indices.size(2));
    TORCH_CHECK(world_size > 0 && world_size <= kMaxPeers);
    TORCH_CHECK(num_layers > 0 && num_layers <= kMaxLayers);
    TORCH_CHECK(num_tokens <= num_max_tokens);

    if (num_tokens == 0) return;

    PeerPtrTable peers{};
    for (int i = 0; i < world_size; ++i) {
        peers.data_ptrs[i] = peer_data_ptrs[i];
        peers.sf_ptrs[i] = (i < static_cast<int>(peer_sf_ptrs.size())) ? peer_sf_ptrs[i] : 0;
    }
    LayerLayoutTable layout{};
    for (int i = 0; i < num_layers; ++i) {
        layout.n_local[i] = n_local_per_layer[i];
        layout.prefix_entries[i] = prefix_entries[i];
    }

    int32_t* sf_ptr = nullptr;
    if (num_sf_packs > 0 && fetched_sf.has_value()) {
        sf_ptr = fetched_sf->data_ptr<int32_t>();
    }

    const int64_t total_entries = static_cast<int64_t>(num_layers) * num_tokens * num_entries_per_token;
    constexpr int kThreads = 256;
    constexpr int kEntriesPerBlock = kThreads / 8;  // 32
    int blocks = static_cast<int>((total_entries + kEntriesPerBlock - 1) / kEntriesPerBlock);
    // Cap grid for large prefills so the grid-stride loop stays resident (up to 8 blocks/SM).
    int cur_dev = 0;
    int num_sms = 148;
    if (cudaGetDevice(&cur_dev) == cudaSuccess) {
        int attr_sms = 0;
        if (cudaDeviceGetAttribute(&attr_sms, cudaDevAttrMultiProcessorCount, cur_dev) == cudaSuccess && attr_sms > 0) {
            num_sms = attr_sms;
        }
    }
    if (blocks > num_sms * 8) blocks = num_sms * 8;

    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    nvlink_engram_fetch_kernel<<<blocks, kThreads, 0, stream>>>(
        peers, layout,
        indices.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t*>(fetched_base_ptr),
        sf_ptr,
        world_size, num_layers, num_tokens, num_max_tokens, num_entries_per_token,
        row_bytes, num_sf_packs, sf_token_stride, sf_hidden_stride, sf_layer_stride
    );
    check_cuda(cudaGetLastError(), "nvlink_engram_fetch_kernel launch");
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("raw_cuda_malloc", &raw_cuda_malloc);
    m.def("raw_cuda_free", &raw_cuda_free);
    m.def("ipc_get_mem_handle", &ipc_get_mem_handle);
    m.def("ipc_open_mem_handle", &ipc_open_mem_handle);
    m.def("ipc_close_mem_handle", &ipc_close_mem_handle);
    m.def("enable_peer_access", &enable_peer_access);
    m.def("memcpy_async_default", &memcpy_async_default);
    m.def("launch_nvlink_engram_fetch", &launch_nvlink_engram_fetch);
}
