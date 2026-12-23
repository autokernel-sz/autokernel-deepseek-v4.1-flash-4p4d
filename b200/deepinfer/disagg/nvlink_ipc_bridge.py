"""One-Sided Asynchronous NVLink 5.0 CUDA-IPC P2P Bridge for 4P+4D Disaggregation.

Uses standard PyTorch CUDA staging pools on 4D (compatible with _share_cuda_() alongside
DeepInfer's VMM KV allocator) with local HBM materialization on 4D:
- At startup, each 4D rank (GPU 4+i) exports CUDA IPC handles for per-slot KV, SWA-state,
  and YoCo Layer-20 boundary staging pools.
- Each 4P rank (GPU i) maps those remote staging pools once via CUDA IPC
  (cudaIpcMemLazyEnablePeerAccess).
- On every Prefill round, 4P pushes directly into the assigned 4D slot on a dedicated
  copy_stream and enqueues metadata without blocking on 4D's decode schedule.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from typing import Any

import torch
from torch.multiprocessing.reductions import rebuild_cuda_tensor


def allocate_consumer_boundary(
    keep_tokens: int,
    hidden_size: int,
    hc_mult: int,
    hc_shifted: bool,
    device: Any,
):
    """Allocate compact Layer-20 YoCo boundary buffers on 4D ranks."""
    from deepinfer.model_executor.models.v4_modules.hc_lazy import HCLazyPostData

    c_h = torch.zeros((keep_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    c_res = HCLazyPostData(
        torch.zeros((1, keep_tokens, hc_mult, hidden_size), dtype=torch.bfloat16, device=device),
        torch.zeros((1, keep_tokens, hc_mult, 1), dtype=torch.float32, device=device),
        torch.zeros((1, keep_tokens, hc_mult, hc_mult), dtype=torch.float32, device=device),
        torch.zeros((1, keep_tokens, hc_mult, 1), dtype=torch.float32, device=device) if hc_shifted else None,
    )
    return c_h, c_res


def _pack_ipc(t: torch.Tensor) -> tuple[Any, ...]:
    info = t._typed_storage()._share_cuda_()
    return (info, tuple(t.shape), tuple(t.stride()), int(t.storage_offset()), t.dtype)


def _unpack_ipc(packed: tuple[Any, ...]) -> torch.Tensor:
    info, shape, stride, offset, dtype = packed
    return rebuild_cuda_tensor(
        torch.Tensor,
        shape,
        stride,
        offset,
        torch.storage.TypedStorage,
        dtype,
        int(torch.cuda.current_device()),
        info[1],
        info[2],
        info[3],
        False,
        info[4],
        info[5],
        info[6],
        info[7],
    )


class NvlinkAsyncIpcReceiver:
    """4D-side receiver: owns PyTorch-allocated IPC staging pools and exports handles to 4P."""

    def __init__(
        self,
        pair_idx: int,
        root_q: mp.Queue,
        cache_engine: Any,
        d_slots: int,
        keep_tokens: int,
        hidden_size: int,
        hc_mult: int,
        hc_shifted: bool,
        blocks_per_slot: int,
        device: Any,
        max_stage_blocks: int | None = None,
    ) -> None:
        self.pair_idx = pair_idx
        self.d_slots = d_slots
        self.keep_tokens = keep_tokens
        self.hc_shifted = hc_shifted
        self.blocks_per_slot = blocks_per_slot
        self.device = device

        n_slots = d_slots + 1
        blk_bytes = int(cache_engine.gpu_blocks.shape[1])
        st_bytes = int(cache_engine.gpu_states.shape[1])

        if max_stage_blocks is None:
            env_cap = os.environ.get("DEEPINFER_IPC_MAX_STAGE_BLOCKS")
            if env_cap:
                max_stage_blocks = int(env_cap)
            else:
                # Auto-size up to blocks_per_slot (512 blocks = 32K tokens at block_size=64)
                # while preserving >= 2 GiB free HBM headroom after state/boundary pools.
                free_bytes, _ = torch.cuda.mem_get_info(device)
                aux_bytes = (
                    n_slots * st_bytes
                    + n_slots * keep_tokens * hidden_size * (2 + 2 * hc_mult)
                    + n_slots * keep_tokens * hc_mult * (4 * (1 + hc_mult + (1 if hc_shifted else 0)))
                )
                headroom_bytes = 2 * (1024**3)
                avail_for_kv = max(0, free_bytes - aux_bytes - headroom_bytes)
                fit_blocks = avail_for_kv // max(n_slots * blk_bytes, 1)
                max_stage_blocks = max(280, min(blocks_per_slot, int(fit_blocks)))
        self.max_stage_blocks = min(blocks_per_slot, max_stage_blocks)

        self.kv_stage = torch.empty((n_slots, self.max_stage_blocks, blk_bytes), dtype=cache_engine.gpu_blocks.dtype, device=device)
        self.state_stage = torch.empty((n_slots, st_bytes), dtype=cache_engine.gpu_states.dtype, device=device)
        self.h_pool = torch.zeros((n_slots, keep_tokens, hidden_size), dtype=torch.bfloat16, device=device)
        self.res_pool = torch.zeros((n_slots, keep_tokens, hc_mult, hidden_size), dtype=torch.bfloat16, device=device)
        self.post_mix_pool = torch.zeros((n_slots, keep_tokens, hc_mult, 1), dtype=torch.float32, device=device)
        self.comb_mix_pool = torch.zeros((n_slots, keep_tokens, hc_mult, hc_mult), dtype=torch.float32, device=device)
        self.pre_mix_pool = (
            torch.zeros((n_slots, keep_tokens, hc_mult, 1), dtype=torch.float32, device=device) if hc_shifted else None
        )
        torch.cuda.synchronize(device)

        payload = {
            "peer_dev": int(torch.device(device).index),
            "blocks_per_slot": int(blocks_per_slot),
            "max_stage_blocks": int(self.max_stage_blocks),
            "kv_stage": _pack_ipc(self.kv_stage),
            "state_stage": _pack_ipc(self.state_stage),
            "h_pool": _pack_ipc(self.h_pool),
            "res_pool": _pack_ipc(self.res_pool),
            "post_mix_pool": _pack_ipc(self.post_mix_pool),
            "comb_mix_pool": _pack_ipc(self.comb_mix_pool),
            "pre_mix_pool": _pack_ipc(self.pre_mix_pool) if self.pre_mix_pool is not None else None,
        }
        root_q.put(payload)

    def materialize_and_gather(
        self,
        cache_engine: Any,
        kv_caches: Any,
        items_spec: list[tuple[int, int, int]],  # [(slot_s, num_blks, keep_len), ...]
    ):
        """Copy received slots from local HBM staging into the VMM KV/state cache and gather boundary tensors."""
        from deepinfer.model_executor.models.v4_modules.hc_lazy import HCLazyPostData

        swa_store_pad = int(kv_caches.swa_store_total_bytes_kvstore_pad)
        swa_total_pad = int(kv_caches.swa_total_bytes_kvstore_pad)

        for slot_s, num_blks, _k in items_spec:
            d_blk_base = 2 + slot_s * self.blocks_per_slot
            cache_engine.gpu_blocks[d_blk_base : d_blk_base + num_blks].copy_(
                self.kv_stage[slot_s, :num_blks], non_blocking=True
            )
            cache_engine.gpu_states[slot_s, :swa_store_pad].copy_(
                self.state_stage[slot_s, :swa_store_pad], non_blocking=True
            )
            cache_engine.gpu_states[slot_s, swa_total_pad:].copy_(
                self.state_stage[slot_s, swa_total_pad:], non_blocking=True
            )

        if len(items_spec) == 1:
            s, _nb, k = items_spec[0]
            c_h = self.h_pool[s, :k]
            c_res = HCLazyPostData(
                self.res_pool[s, :k].unsqueeze(0),
                self.post_mix_pool[s, :k].unsqueeze(0),
                self.comb_mix_pool[s, :k].unsqueeze(0),
                self.pre_mix_pool[s, :k].unsqueeze(0) if self.pre_mix_pool is not None else None,
            )
            return c_h, c_res

        c_h = torch.cat([self.h_pool[s, :k] for s, _nb, k in items_spec], dim=0)
        res = torch.cat([self.res_pool[s, :k] for s, _nb, k in items_spec], dim=0).unsqueeze(0)
        post_m = torch.cat([self.post_mix_pool[s, :k] for s, _nb, k in items_spec], dim=0).unsqueeze(0)
        comb_m = torch.cat([self.comb_mix_pool[s, :k] for s, _nb, k in items_spec], dim=0).unsqueeze(0)
        pre_m = (
            torch.cat([self.pre_mix_pool[s, :k] for s, _nb, k in items_spec], dim=0).unsqueeze(0)
            if self.pre_mix_pool is not None
            else None
        )
        return c_h, HCLazyPostData(res, post_m, comb_m, pre_m)

    def close(self) -> None:
        pass


class NvlinkAsyncIpcSender:
    """4P-side sender: maps remote 4D staging pools once and pushes KV + YoCo boundary asynchronously."""

    def __init__(self, pair_idx: int, root_q: mp.Queue, local_device: Any) -> None:
        self.pair_idx = pair_idx
        self.local_device = local_device
        init_timeout = float(os.environ.get("DEEPINFER_IPC_INIT_TIMEOUT", "900"))
        payload = root_q.get(timeout=init_timeout)
        self.peer_dev = int(payload["peer_dev"])
        self.blocks_per_slot = int(payload["blocks_per_slot"])
        self.max_stage_blocks = int(payload["max_stage_blocks"])

        self.rem_kv_stage = _unpack_ipc(payload["kv_stage"])
        self.rem_state_stage = _unpack_ipc(payload["state_stage"])
        self.rem_h_pool = _unpack_ipc(payload["h_pool"])
        self.rem_res_pool = _unpack_ipc(payload["res_pool"])
        self.rem_post_mix_pool = _unpack_ipc(payload["post_mix_pool"])
        self.rem_comb_mix_pool = _unpack_ipc(payload["comb_mix_pool"])
        self.rem_pre_mix_pool = _unpack_ipc(payload["pre_mix_pool"]) if payload["pre_mix_pool"] is not None else None
        self.copy_stream = torch.cuda.Stream(device=local_device)
        self._ready_event = torch.cuda.Event()

    def push_round(
        self,
        cache_engine: Any,
        kv_caches: Any,
        p_layout: list[tuple[int, int, int, int, int]],  # (p_blk_start, num_blks, p_st_id, d_slot_s, keep_len)
        compact_h: torch.Tensor,
        compact_res: Any,
    ) -> None:
        swa_store_pad = int(kv_caches.swa_store_total_bytes_kvstore_pad)
        swa_total_pad = int(kv_caches.swa_total_bytes_kvstore_pad)

        self._ready_event.record(torch.cuda.current_stream(self.local_device))
        self.copy_stream.wait_event(self._ready_event)

        with torch.cuda.stream(self.copy_stream):
            h_off = 0
            for p_blk_start, num_blks, p_st_id, d_slot_s, keep_len in p_layout:
                if num_blks > self.max_stage_blocks:
                    raise RuntimeError(
                        f"num_blks={num_blks} exceeds max_stage_blocks={self.max_stage_blocks} "
                        "(override via DEEPINFER_IPC_MAX_STAGE_BLOCKS or reduce --d-slots)"
                    )
                self.rem_kv_stage[d_slot_s, :num_blks].copy_(
                    cache_engine.gpu_blocks[p_blk_start : p_blk_start + num_blks], non_blocking=True
                )
                self.rem_state_stage[d_slot_s, :swa_store_pad].copy_(
                    cache_engine.gpu_states[p_st_id, :swa_store_pad], non_blocking=True
                )
                self.rem_state_stage[d_slot_s, swa_total_pad:].copy_(
                    cache_engine.gpu_states[p_st_id, swa_total_pad:], non_blocking=True
                )
                self.rem_h_pool[d_slot_s, :keep_len].copy_(compact_h[h_off : h_off + keep_len], non_blocking=True)
                self.rem_res_pool[d_slot_s, :keep_len].copy_(
                    compact_res.residual[0, h_off : h_off + keep_len], non_blocking=True
                )
                self.rem_post_mix_pool[d_slot_s, :keep_len].copy_(
                    compact_res.post_layer_mix[0, h_off : h_off + keep_len], non_blocking=True
                )
                self.rem_comb_mix_pool[d_slot_s, :keep_len].copy_(
                    compact_res.comb_res_mix[0, h_off : h_off + keep_len], non_blocking=True
                )
                if self.rem_pre_mix_pool is not None and compact_res.pre_layer_mix is not None:
                    self.rem_pre_mix_pool[d_slot_s, :keep_len].copy_(
                        compact_res.pre_layer_mix[0, h_off : h_off + keep_len], non_blocking=True
                    )
                h_off += keep_len
        self.copy_stream.synchronize()

    def close(self) -> None:
        self.rem_kv_stage = None
        self.rem_state_stage = None
        self.rem_h_pool = None
        self.rem_res_pool = None
        self.rem_post_mix_pool = None
        self.rem_comb_mix_pool = None
        self.rem_pre_mix_pool = None
