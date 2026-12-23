# SPDX-License-Identifier: Apache-2.0
"""Direct Lingqu 1DMESH HCCL P2P bridge for 4P+4D Layer-20 YoCo handoff on Ascend 950DT.

Establishes four 1-to-1 device channels (P0->D4, P1->D5, P2->D6, P3->D7) via libhccl.so
HcclBatchSendRecv, transferring global KV blocks, active Producer SWA segments (skipping
the unused Consumer SWA region), and compact Layer-20 YoCo boundary tensors in a single
batched submission.
"""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
from typing import Any

HCCL_ROOT_INFO_BYTES = 4108
HCCL_SEND = 0
HCCL_RECV = 1
HCCL_DATA_TYPE_UINT8 = 7


class _HcclRootInfo(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_char * HCCL_ROOT_INFO_BYTES)]


class _HcclSendRecvItem(ctypes.Structure):
    _fields_ = [
        ("sendRecvType", ctypes.c_int),
        ("buf", ctypes.c_void_p),
        ("count", ctypes.c_uint64),
        ("dataType", ctypes.c_int),
        ("remoteRank", ctypes.c_uint32),
    ]


class LingquHcclP2PBridge:
    """Direct 2-rank libhccl.so D2D P2P communicator (NPU r <-> NPU r+4) over Lingqu Unified Bus."""

    def __init__(self, is_sender: bool, pair_idx: int, root_q: mp.Queue, base_port: int = 62200) -> None:
        self.is_sender = is_sender
        self.my_rank = 0 if is_sender else 1
        self.peer_rank = 1 if is_sender else 0
        self.lib = ctypes.CDLL("libhccl.so")
        self.lib.HcclGetRootInfo.argtypes = [ctypes.POINTER(_HcclRootInfo)]
        self.lib.HcclGetRootInfo.restype = ctypes.c_int
        self.lib.HcclCommInitRootInfo.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(_HcclRootInfo),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.HcclCommInitRootInfo.restype = ctypes.c_int
        self.lib.HcclBatchSendRecv.argtypes = [
            ctypes.POINTER(_HcclSendRecvItem),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.lib.HcclBatchSendRecv.restype = ctypes.c_int
        self.lib.HcclCommDestroy.argtypes = [ctypes.c_void_p]
        self.lib.HcclCommDestroy.restype = ctypes.c_int

        prev_port = os.environ.get("HCCL_IF_BASE_PORT")
        os.environ["HCCL_IF_BASE_PORT"] = str(base_port + pair_idx * 32)
        try:
            root = _HcclRootInfo()
            if is_sender:
                ret = self.lib.HcclGetRootInfo(ctypes.byref(root))
                if ret != 0:
                    raise RuntimeError(f"HcclGetRootInfo failed on pair {pair_idx}: ret={ret}")
                root_q.put(ctypes.string_at(ctypes.addressof(root), HCCL_ROOT_INFO_BYTES))
            else:
                raw = root_q.get(timeout=180)
                ctypes.memmove(ctypes.addressof(root), raw, HCCL_ROOT_INFO_BYTES)

            self.comm = ctypes.c_void_p()
            ret = self.lib.HcclCommInitRootInfo(2, ctypes.byref(root), self.my_rank, ctypes.byref(self.comm))
            if ret != 0:
                raise RuntimeError(f"HcclCommInitRootInfo failed on pair {pair_idx} rank {self.my_rank}: ret={ret}")
        finally:
            if prev_port is not None:
                os.environ["HCCL_IF_BASE_PORT"] = prev_port
            else:
                os.environ.pop("HCCL_IF_BASE_PORT", None)

    def transfer_tensors(self, tensors: list[Any]) -> int:
        import torch

        op_type = HCCL_SEND if self.is_sender else HCCL_RECV
        n = len(tensors)
        items = (_HcclSendRecvItem * n)()
        total_bytes = 0
        for idx, t in enumerate(tensors):
            if not t.is_contiguous():
                raise ValueError(f"P2P tensor at index {idx} must be contiguous")
            nbytes = int(t.nbytes)
            total_bytes += nbytes
            items[idx].sendRecvType = op_type
            items[idx].buf = ctypes.c_void_p(int(t.data_ptr()))
            items[idx].count = nbytes
            items[idx].dataType = HCCL_DATA_TYPE_UINT8
            items[idx].remoteRank = self.peer_rank

        stream_ptr = ctypes.c_void_p(int(torch.npu.current_stream().npu_stream))
        ret = self.lib.HcclBatchSendRecv(items, n, self.comm, stream_ptr)
        if ret != 0:
            raise RuntimeError(f"HcclBatchSendRecv failed (is_sender={self.is_sender}): ret={ret}")
        return total_bytes

    def close(self) -> None:
        if getattr(self, "comm", None) and self.comm.value:
            self.lib.HcclCommDestroy(self.comm)
            self.comm = ctypes.c_void_p()


def allocate_consumer_boundary(
    keep_tokens: int,
    hidden_size: int,
    hc_mult: int,
    hc_shifted: bool,
    device: Any,
):
    """Allocate compact Layer-20 YoCo boundary buffers on D ranks."""
    import torch
    from deepinfer.model_executor.models.v4_modules.hc_lazy import HCLazyPostData

    c_h = torch.zeros((keep_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    c_res = HCLazyPostData(
        torch.zeros((1, keep_tokens, hc_mult, hidden_size), dtype=torch.bfloat16, device=device),
        torch.zeros((1, keep_tokens, hc_mult, 1), dtype=torch.float32, device=device),
        torch.zeros((1, keep_tokens, hc_mult, hc_mult), dtype=torch.float32, device=device),
        torch.zeros((1, keep_tokens, hc_mult, 1), dtype=torch.float32, device=device) if hc_shifted else None,
    )
    return c_h, c_res


def build_layer20_yoco_p2p_tensors(
    cache_engine: Any,
    kv_caches: Any,
    block_start: int,
    num_blocks: int,
    state_slot: int,
    compact_h: Any,
    compact_res: Any,
) -> list[Any]:
    """Assemble segmented Layer-20 YoCo handoff tensors, skipping the blank Consumer SWA window."""
    swa_store_pad = int(kv_caches.swa_store_total_bytes_kvstore_pad)
    swa_total_pad = int(kv_caches.swa_total_bytes_kvstore_pad)
    tensors = [
        cache_engine.gpu_blocks[block_start : block_start + num_blocks],
        cache_engine.gpu_states[state_slot, :swa_store_pad],
        cache_engine.gpu_states[state_slot, swa_total_pad:],
        compact_h,
    ]
    for field_t in (
        compact_res.residual,
        compact_res.post_layer_mix,
        compact_res.comb_res_mix,
        compact_res.pre_layer_mix,
    ):
        if field_t is not None:
            tensors.append(field_t)
    return tensors
