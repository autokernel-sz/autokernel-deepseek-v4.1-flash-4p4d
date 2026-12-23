"""Intra-node NVIDIA B200 NVLink 5.0 Direct P2P EngramBuffer.

Replaces multi-node InfiniBand ncclGin RDMA fetches (which route per-entry FP8 embedding
lookups through a host IB NIC even on a single-node 8x B200 NVSwitch server) with direct
vectorized int4 GPU loads across NVLink 5.0 via CUDA IPC peer-mapped HBM3e shards.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)
_EXT_MOD: Any = None


def _get_nvlink_engram_ext() -> Any:
    """Import prebuilt _nvlink_engram_ext or JIT-compile it from _nvlink_engram_ext.cu."""
    global _EXT_MOD
    if _EXT_MOD is not None:
        return _EXT_MOD
    try:
        from deepinfer.disagg import _nvlink_engram_ext as mod

        _EXT_MOD = mod
        return _EXT_MOD
    except ImportError:
        pass
    from torch.utils.cpp_extension import load

    src = Path(__file__).resolve().parent / "_nvlink_engram_ext.cu"
    build_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache" / "torch_extensions")) / "_nvlink_engram_ext"
    build_dir.mkdir(parents=True, exist_ok=True)
    arch = os.environ.get("NVLINK_ENGRAM_CUDA_ARCH", "sm_100a")
    _EXT_MOD = load(
        name="_nvlink_engram_ext",
        sources=[str(src)],
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "--use_fast_math", f"-arch={arch}", "-std=c++20"],
        verbose=False,
    )
    return _EXT_MOD


class NvlinkEngramBuffer:
    """Drop-in single-node NVLink 5.0 P2P replacement for DeepEP EngramBuffer."""

    def __init__(
        self,
        engram_group: dist.ProcessGroup,
        num_entries_per_layer: Sequence[int],
        hidden_size: int,
        max_num_tokens: int,
        num_entries_per_token: int,
        dtype: torch.dtype,
        num_sf_packs: int = 0,
    ) -> None:
        self.group = engram_group
        self.rank = dist.get_rank(group=engram_group)
        self.world_size = dist.get_world_size(group=engram_group)
        # Compile/load extension on rank 0 first to avoid multi-rank ninja races.
        if self.rank == 0:
            self._ext = _get_nvlink_engram_ext()
        dist.barrier(group=engram_group)
        if self.rank != 0:
            self._ext = _get_nvlink_engram_ext()
        self.num_entries_per_layer = [int(x) for x in num_entries_per_layer]
        self.num_layers = len(self.num_entries_per_layer)
        self.hidden = int(hidden_size)
        self.dtype = dtype
        self.elem_size = int(torch.empty((), dtype=dtype).element_size())
        self.row_bytes = self.hidden * self.elem_size
        assert self.row_bytes % 16 == 0, f"row_bytes={self.row_bytes} must be multiple of 16"
        self.max_num_tokens = int(max_num_tokens)
        self.num_entries_per_token = int(num_entries_per_token)
        self.num_sf_packs = int(num_sf_packs)
        self.sf_dtype = torch.int32

        self.prefix_entries: list[int] = []
        acc = 0
        for n in self.num_entries_per_layer:
            self.prefix_entries.append(acc)
            acc += n
        self.total_local_entries = acc

        # Enable direct NVLink peer access across all ranks in this group
        local_dev = torch.cuda.current_device()
        dev_t = torch.tensor([local_dev], dtype=torch.int32, device=torch.device("cuda", local_dev))
        all_devs_t = [torch.empty_like(dev_t) for _ in range(self.world_size)]
        dist.all_gather(all_devs_t, dev_t, group=engram_group)
        for t in all_devs_t:
            dev = int(t.item())
            if dev != local_dev:
                self._ext.enable_peer_access(dev)

        # Raw cudaMalloc allocations for IPC-shareable HBM3e Engram shards
        self.total_data_bytes = self.total_local_entries * self.row_bytes
        self.local_data_ptr = self._ext.raw_cuda_malloc(self.total_data_bytes)
        self.total_sf_bytes = self.total_local_entries * self.num_sf_packs * 4 if self.num_sf_packs > 0 else 0
        self.local_sf_ptr = self._ext.raw_cuda_malloc(self.total_sf_bytes) if self.total_sf_bytes > 0 else 0

        def _gather_ipc_handles(raw_bytes: bytes) -> list[bytes]:
            my_h = torch.tensor(list(raw_bytes), dtype=torch.uint8, device=torch.device("cuda", local_dev))
            outs = [torch.empty_like(my_h) for _ in range(self.world_size)]
            dist.all_gather(outs, my_h, group=engram_group)
            torch.cuda.synchronize()
            res = [bytes(o.cpu().tolist()) for o in outs]
            assert all(any(b != 0 for b in h) for h in res), f"Got all-zero IPC handle on rank {self.rank}"
            return res

        # Exchange IPC handles across NVLink peers
        all_data_handles = _gather_ipc_handles(self._ext.ipc_get_mem_handle(self.local_data_ptr))

        self.peer_data_ptrs: list[int] = []
        self._opened_ipc_ptrs: list[int] = []
        for r in range(self.world_size):
            if r == self.rank:
                self.peer_data_ptrs.append(self.local_data_ptr)
            else:
                p = self._ext.ipc_open_mem_handle(all_data_handles[r])
                self.peer_data_ptrs.append(p)
                self._opened_ipc_ptrs.append(p)

        self.peer_sf_ptrs: list[int] = []
        if self.total_sf_bytes > 0:
            all_sf_handles = _gather_ipc_handles(self._ext.ipc_get_mem_handle(self.local_sf_ptr))
            for r in range(self.world_size):
                if r == self.rank:
                    self.peer_sf_ptrs.append(self.local_sf_ptr)
                else:
                    p = self._ext.ipc_open_mem_handle(all_sf_handles[r])
                    self.peer_sf_ptrs.append(p)
                    self._opened_ipc_ptrs.append(p)

        # Persistent local output buffer (matches DeepEP EngramBuffer layout & CUDA-Graph safety)
        self._fetched_buf = torch.empty(
            (self.num_layers, self.max_num_tokens, self.num_entries_per_token * self.hidden),
            dtype=self.dtype,
            device=torch.device("cuda", local_dev),
        )
        self._destroyed = False
        dist.barrier(group=engram_group)
        logger.info(
            "Created NvlinkEngramBuffer: %.2f GiB data + %.2f GiB SF per GPU (world_size=%d, layers=%d, max_tokens=%d)",
            self.total_data_bytes / (1024**3),
            self.total_sf_bytes / (1024**3),
            self.world_size,
            self.num_layers,
            self.max_num_tokens,
        )

    def write(
        self,
        storages: Sequence[torch.Tensor],
        sfs: Sequence[torch.Tensor] | None = None,
    ) -> None:
        assert len(storages) == self.num_layers
        off_bytes = 0
        for i, storage in enumerate(storages):
            assert storage.dim() == 2 and storage.shape[0] == self.num_entries_per_layer[i]
            assert storage.shape[1] == self.hidden and storage.is_contiguous()
            nbytes = int(storage.nbytes)
            self._ext.memcpy_async_default(self.local_data_ptr + off_bytes, int(storage.data_ptr()), nbytes)
            off_bytes += nbytes

        if sfs is not None and self.total_sf_bytes > 0:
            assert len(sfs) == self.num_layers
            self.sf_dtype = sfs[0].dtype
            sf_off_bytes = 0
            for i, sf in enumerate(sfs):
                # sf has shape [world_size * n_local, num_sf_packs]; copy this rank's local shard.
                n_local = self.num_entries_per_layer[i]
                assert sf.is_contiguous() and sf.shape[0] == self.world_size * n_local
                assert sf.shape[1] == self.num_sf_packs and sf.element_size() == 4
                local_sf = sf[self.rank * n_local : (self.rank + 1) * n_local]
                nbytes = int(local_sf.nbytes)
                self._ext.memcpy_async_default(self.local_sf_ptr + sf_off_bytes, int(local_sf.data_ptr()), nbytes)
                sf_off_bytes += nbytes

        # Sync before caller releases Host RAM staging tensors & before peers read via NVLink
        torch.cuda.synchronize()
        dist.barrier(group=self.group)

    def fetch(
        self,
        indices: torch.Tensor,
        num_qps: int = 1,
        use_tma_aligned_col_major_sf: bool = True,
    ) -> list[Callable[[], object]]:
        num_layers, num_tokens, num_entries_per_token = indices.shape
        assert num_layers == self.num_layers and num_entries_per_token == self.num_entries_per_token
        assert num_tokens <= self.max_num_tokens

        use_fp8 = self.num_sf_packs > 0
        fetched = [self._fetched_buf[i, :num_tokens] for i in range(num_layers)]

        sf_backing: torch.Tensor | None = None
        fetched_sf: list[torch.Tensor] = []
        sf_token_stride = sf_hidden_stride = sf_layer_stride = 0
        if use_fp8:
            if use_tma_aligned_col_major_sf:
                sf_token_stride = 1
                sf_hidden_stride = ((num_tokens + 3) // 4) * 4  # kNumAlignedSFPacks = 4
                sf_layer_stride = num_entries_per_token * self.num_sf_packs * sf_hidden_stride
            else:
                sf_token_stride = num_entries_per_token * self.num_sf_packs
                sf_hidden_stride = 1
                sf_layer_stride = num_entries_per_token * self.num_sf_packs * num_tokens
            sf_backing = torch.empty((num_layers, sf_layer_stride), dtype=self.sf_dtype, device=indices.device)
            for i in range(num_layers):
                fetched_sf.append(
                    sf_backing[i].as_strided(
                        (num_tokens, num_entries_per_token * self.num_sf_packs),
                        (sf_token_stride, sf_hidden_stride),
                    )
                )

        self._ext.launch_nvlink_engram_fetch(
            self.peer_data_ptrs,
            self.peer_sf_ptrs,
            self.num_entries_per_layer,
            self.prefix_entries,
            indices,
            int(self._fetched_buf.data_ptr()),
            sf_backing,
            self.max_num_tokens,
            self.row_bytes,
            self.num_sf_packs,
            sf_token_stride,
            sf_hidden_stride,
            sf_layer_stride,
        )

        if use_fp8:
            return [lambda f=fetched[i], s=fetched_sf[i]: (f, s) for i in range(num_layers)]
        return [lambda f=fetched[i]: f for i in range(num_layers)]

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        try:
            torch.cuda.synchronize()
            if dist.is_initialized():
                dist.barrier(group=self.group)
        except Exception:
            pass
        for p in self._opened_ipc_ptrs:
            self._ext.ipc_close_mem_handle(p)
        self._opened_ipc_ptrs.clear()
        if self.local_data_ptr:
            self._ext.raw_cuda_free(self.local_data_ptr)
            self.local_data_ptr = 0
        if self.local_sf_ptr:
            self._ext.raw_cuda_free(self.local_sf_ptr)
            self.local_sf_ptr = 0
