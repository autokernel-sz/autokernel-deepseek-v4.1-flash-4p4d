#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Layer-20 Producer-Only 4P+4D Disaggregation & Lingqu 1DMESH P2P Handoff Microbenchmark.

Evaluates 4P+4D handoff latency, bandwidth, bit-exact token parity, and prefill-decode isolation on
8x Ascend 950DT (single-layer Lingqu 1DMESH):
- 4P (NPU 0..3, EP=4, DEEPINFER_PRODUCER_ONLY_PREFILL=1): executes Layers 0..19 + Layer-20 boundary KV write.
- 4D (NPU 4..7, EP=4, DEEPINFER_KV_ALLOW_2M_HUGEPAGE=1): receives segmented global KV, Producer SWA state, and
  140-token YoCo compact boundary activations over 4 parallel 1DMESH HcclBatchSendRecv channels (NPU r -> NPU r+4),
  compared against host /dev/shm bounce staging.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys as _sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "examples")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from _config import DEFAULT_MODEL_NAME, create_llm, resolve_model_path, setup_common_env
from deepinfer.disagg import (
    LingquHcclP2PBridge,
    allocate_consumer_boundary,
    build_layer20_yoco_p2p_tensors,
)


def _serialize_boundary(compact_h, compact_res):
    import torch
    from deepinfer.model_executor.models.v4_modules.hc_lazy import HCLazyPostData

    torch.cuda.synchronize()
    h_cpu = compact_h.detach().cpu()
    if isinstance(compact_res, HCLazyPostData):
        res_payload = (
            "hc_lazy",
            compact_res.residual.detach().cpu() if compact_res.residual is not None else None,
            compact_res.post_layer_mix.detach().cpu() if compact_res.post_layer_mix is not None else None,
            compact_res.comb_res_mix.detach().cpu() if compact_res.comb_res_mix is not None else None,
            compact_res.pre_layer_mix.detach().cpu() if compact_res.pre_layer_mix is not None else None,
        )
        res_bytes = sum(t.nbytes for t in res_payload[1:] if t is not None)
    elif isinstance(compact_res, torch.Tensor):
        res_payload = ("tensor", compact_res.detach().cpu())
        res_bytes = res_payload[1].nbytes
    else:
        res_payload = ("none", None)
        res_bytes = 0
    return h_cpu, res_payload, h_cpu.nbytes + res_bytes


def _deserialize_boundary(h_cpu, res_payload, device):
    from deepinfer.model_executor.models.v4_modules.hc_lazy import HCLazyPostData

    h = h_cpu.to(device=device, non_blocking=True)
    kind = res_payload[0]
    if kind == "hc_lazy":
        _, r, post, comb, pre = res_payload
        res = HCLazyPostData(
            r.to(device=device, non_blocking=True) if r is not None else None,
            post.to(device=device, non_blocking=True) if post is not None else None,
            comb.to(device=device, non_blocking=True) if comb is not None else None,
            pre.to(device=device, non_blocking=True) if pre is not None else None,
        )
    elif kind == "tensor":
        res = res_payload[1].to(device=device, non_blocking=True)
    else:
        res = None
    return h, res


def _build_prompt_seq_meta(runner, prompt_ids: np.ndarray, seq_id: int = 1, state_id: int = 1):
    from deepinfer.model_executor.models.v4_modules.engram import CompressedTokenizer
    from deepinfer.sampling_params import SamplingParams
    from deepinfer.sequence import SequenceData, SequenceMetadata

    seq_len = int(len(prompt_ids))
    compressed_ids = CompressedTokenizer.encode(prompt_ids)
    num_blocks = (seq_len + runner.block_size - 1) // runner.block_size
    block_table = list(range(2, 2 + num_blocks))
    seq = SequenceMetadata(
        request_id=f"req-{seq_id}",
        seq_id=seq_id,
        is_prompt=True,
        seq_data=SequenceData(prompt_ids),
        compressed_seq_data=SequenceData(compressed_ids),
        multi_modal_data=None,
        sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=64),
        block_table=block_table,
        seqlen_q=seq_len,
        seqlen_k=seq_len,
        last_output_token=0,
        last_accepted_token=[],
        last_next_n_token=[],
        mtp_info_write_slot=1,
        state_id=state_id,
    )
    return seq, num_blocks


def _run_spec_decode_steps(
    runner,
    kv_caches,
    prompt_ids: np.ndarray,
    block_table: list[int],
    first_tok: int,
    first_logp: float,
    next_n_toks: list[int],
    num_steps: int = 8,
):
    import torch
    from deepinfer.model_executor.layers.mtp_info_pool import get_nextn_pad_token_ids
    from deepinfer.model_executor.models.v4_modules.engram import CompressedTokenizer
    from deepinfer.model_executor.utils import Movable
    from deepinfer.sampling_params import SamplingParams
    from deepinfer.sequence import SequenceData, SequenceMetadata

    tokens = [int(first_tok)]
    logprobs = [float(first_logp)]
    history = list(int(x) for x in prompt_ids) + [int(first_tok)]
    cur_last_tok = int(first_tok)
    cur_accepted: list[int] = []
    cur_drafts = list(int(x) for x in next_n_toks)
    pad_drafts = get_nextn_pad_token_ids(runner.vocab_size)
    step_latencies_ms: list[float] = []

    for _ in range(num_steps):
        has_real_drafts = len(cur_drafts) > 0
        seqlen_q = 1 + len(cur_drafts) if has_real_drafts else 1
        drafts_field = cur_drafts if has_real_drafts else pad_drafts
        seqlen_k = len(history) - 1 + seqlen_q
        while len(block_table) * runner.block_size < seqlen_k + 16:
            block_table.append(block_table[-1] + 1)
        hist_arr = np.asarray(history, dtype=np.int32)
        comp_arr = CompressedTokenizer.encode(hist_arr)
        d_seq = SequenceMetadata(
            request_id="req-1",
            seq_id=1,
            is_prompt=False,
            seq_data=SequenceData(hist_arr),
            compressed_seq_data=SequenceData(comp_arr),
            multi_modal_data=None,
            sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=128),
            block_table=block_table,
            seqlen_q=seqlen_q,
            seqlen_k=seqlen_k,
            last_output_token=cur_last_tok,
            last_accepted_token=cur_accepted,
            last_next_n_token=drafts_field,
            mtp_info_write_slot=1,
            state_id=1,
        )
        d_seq.mtp_info_read_slot = 1 if has_real_drafts else 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        main_out = runner.execute_main_model([d_seq], kv_caches, total_q=seqlen_q)
        s_out = runner.execute_sample([d_seq], main_out.input_metadata, Movable(main_out.model_output), kv_caches)
        torch.cuda.synchronize()
        step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        runner.post_process([d_seq], s_out, False)

        n_acc = int(s_out.num_accepted_tokens_gpu[0].item()) if (has_real_drafts and s_out.num_accepted_tokens_gpu is not None) else 0
        acc_ids = cur_drafts[:n_acc]
        bonus_tok = int(s_out.token_ids[0].item())
        bonus_logp = float(s_out.token_logprobs[0].item())
        if s_out.accepted_token_logprobs is not None and n_acc > 0:
            acc_logps = [float(x) for x in s_out.accepted_token_logprobs[:n_acc].tolist()]
            logprobs.extend(acc_logps)
        tokens.extend(acc_ids)
        tokens.append(bonus_tok)
        logprobs.append(bonus_logp)
        history.extend(acc_ids)
        history.append(bonus_tok)
        cur_accepted = acc_ids
        cur_last_tok = bonus_tok
        cur_drafts = [int(x) for x in s_out.next_n_token_ids[0].tolist()] if s_out.next_n_token_ids is not None else []

    return tokens, logprobs, step_latencies_ms


def producer_worker(
    dp_rank: int,
    model_path: str,
    cmd_q: mp.Queue,
    out_q: mp.Queue,
    root_q: mp.Queue,
    p2p_barrier: Any,
    interference_flag: Any,
    hammer_started_evt: Any,
) -> None:
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "24100"
    os.environ["HCCL_IF_BASE_PORT"] = "52000"
    os.environ["DEVICE_OFFSET"] = "0"
    os.environ["DEEPINFER_PRODUCER_ONLY_PREFILL"] = "1"
    os.environ["DEEPINFER_UB_SHARDED_EMBED"] = "1"
    os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "compact"
    os.environ["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"] = "140"
    os.environ["DEEPINFER_PREFILL_STORE_EXTRA_STATE"] = "1"
    os.environ["DEEPINFER_MAX_BACKTRACKING_TOKENS"] = "1"
    os.environ["DEEPINFER_BATCH_INVARIANT"] = "1"
    os.environ["DEEPINFER_ENGRAM_TIERED_DDR"] = "1"
    os.environ["DEEPINFER_ENGRAM_HOT_CACHE_RATIO"] = "0.0"
    os.environ["DEEPINFER_ENGRAM_ASYNC_OVERLAP"] = "1"
    os.environ["DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K"] = "65536"
    os.environ["DEEPINFER_USE_MULTIMODAL_POOL"] = "0"

    setup_common_env(model_name=model_path, sampler_force_topk=1024, set_override_experts=False, enable_eplb=False)
    from deepinfer.engine.engine_type import EngineType

    llm = create_llm(
        model_path,
        dp_rank,
        ep_size=4,
        cp_size=1,
        data_parallel_size=4,
        engine_type=EngineType.PROMPT,
        max_num_batched_tokens=16384,
        max_model_len=32768,
        max_num_seqs=8,
        gpu_memory_utilization=0.85,
        disable_log_stats=True,
    )

    import torch
    import torch.distributed as dist

    runner = llm.llm_engine.driver_worker.model_runner
    cache_engine = llm.llm_engine.driver_worker.cache_engine
    kv_caches = cache_engine.gpu_cache
    free_mem, total_mem = torch.cuda.mem_get_info()
    stats = {
        "role": "4P_producer_only",
        "rank": dp_rank,
        "torch_allocated_gib": torch.cuda.memory_allocated() / (1 << 30),
        "occupied_with_kv_gib": (total_mem - free_mem) / (1 << 30),
        "total_hbm_gib": total_mem / (1 << 30),
        "num_gpu_blocks": llm.llm_engine.cache_config.num_gpu_blocks,
        "num_loaded_layers": len(runner.model.model.layers),
        "num_moe_layers": runner.model.num_moe_layers,
    }
    dist.barrier()
    if dp_rank == 0:
        out_q.put(("init_ok", stats))

    from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer

    bridge: LingquHcclP2PBridge | None = None
    try:
        with torch.inference_mode():
            while True:
                msg = cmd_q.get()
                cmd = msg[0]
                if cmd == "stop":
                    break
                if cmd == "init_ub_bridge":
                    bridge = LingquHcclP2PBridge(is_sender=True, pair_idx=dp_rank, root_q=root_q)
                    dummy = torch.ones((64,), dtype=torch.uint8, device=cache_engine.gpu_blocks.device)
                    p2p_barrier.wait()
                    bridge.transfer_tensors([dummy])
                    torch.cuda.synchronize()
                    dist.barrier()
                    if dp_rank == 0:
                        out_q.put(("bridge_ok", True))
                elif cmd == "prefill_and_p2p":
                    _, prompt_ids, shm_dir = msg
                    assert bridge is not None
                    cache_engine.gpu_blocks.zero_()
                    cache_engine.gpu_states.zero_()
                    seq, num_blocks = _build_prompt_seq_meta(runner, prompt_ids)
                    # Warmup prefill + warmup D2D P2P size once
                    in_meta_w, *_ = runner._prepare_input([seq], None, None)
                    wh, wres = runner.model.model.forward_producer_prefill(kv_caches, in_meta_w)
                    torch.cuda.synchronize()
                    w_tensors = build_layer20_yoco_p2p_tensors(cache_engine, kv_caches, 2, num_blocks, 1, wh, wres)
                    p2p_barrier.wait()
                    bridge.transfer_tensors(w_tensors)
                    torch.cuda.synchronize()

                    # Timed Producer prefill
                    cache_engine.gpu_blocks.zero_()
                    cache_engine.gpu_states.zero_()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    in_meta, *_ = runner._prepare_input([seq], None, None)
                    compact_h, compact_res = runner.model.model.forward_producer_prefill(kv_caches, in_meta)
                    torch.cuda.synchronize()
                    prefill_ms = (time.perf_counter() - t0) * 1000.0

                    # Timed Zero-Copy Lingqu Unified Bus D2D P2P handoff (NPU r -> NPU r+4)
                    p2p_tensors = build_layer20_yoco_p2p_tensors(cache_engine, kv_caches, 2, num_blocks, 1, compact_h, compact_res)
                    p2p_barrier.wait()
                    t_p2p0 = time.perf_counter()
                    p2p_total_bytes = bridge.transfer_tensors(p2p_tensors)
                    torch.cuda.synchronize()
                    ub_p2p_send_ms = (time.perf_counter() - t_p2p0) * 1000.0

                    # Measure raw segmented D2H->/dev/shm bounce latency on the exact P2P tensor payload
                    raw_shm_path = os.path.join(shm_dir, f"pd_raw_rank{dp_rank}.bin")
                    torch.cuda.synchronize()
                    t_raw0 = time.perf_counter()
                    raw_chunks = [t.view(torch.uint8).reshape(-1).cpu() for t in p2p_tensors]
                    with open(raw_shm_path, "wb") as f_raw:
                        for ch in raw_chunks:
                            f_raw.write(ch.numpy().tobytes())
                    raw_shm_write_ms = (time.perf_counter() - t_raw0) * 1000.0

                    # Stage full state/KV snapshot for ground-truth parity and Consumer hammer test
                    t_ser0 = time.perf_counter()
                    kv_slice = cache_engine.gpu_blocks[2 : 2 + num_blocks].detach().cpu()
                    state_slice = cache_engine.gpu_states[1].detach().cpu()
                    h_cpu, res_payload, act_bytes = _serialize_boundary(compact_h, compact_res)
                    payload_path = os.path.join(shm_dir, f"pd_handoff_rank{dp_rank}.pt")
                    tmp_path = payload_path + ".tmp"
                    torch.save(
                        {
                            "kv_blocks": kv_slice,
                            "state_slot": state_slice,
                            "compact_h": h_cpu,
                            "compact_res": res_payload,
                        },
                        tmp_path,
                    )
                    os.replace(tmp_path, payload_path)
                    dist.barrier()
                    ser_ms = (time.perf_counter() - t_ser0) * 1000.0

                    if dp_rank == 0:
                        out_q.put(
                            (
                                "prefill_done",
                                {
                                    "prompt_len": int(len(prompt_ids)),
                                    "producer_prefill_ms": prefill_ms,
                                    "producer_tok_s_per_npu": len(prompt_ids) / (prefill_ms / 1000.0),
                                    "producer_tok_s_4p_total": 4.0 * len(prompt_ids) / (prefill_ms / 1000.0),
                                    "kv_bytes": int(kv_slice.nbytes),
                                    "kv_bytes_per_tok": kv_slice.nbytes / len(prompt_ids),
                                    "producer_swa_state_bytes": int(cache_engine.state_size_to_disk),
                                    "full_state_slot_bytes": int(state_slice.nbytes),
                                    "compact_boundary_bytes": int(act_bytes),
                                    "ub_p2p_total_bytes_per_rank": int(p2p_total_bytes),
                                    "ub_p2p_send_ms": ub_p2p_send_ms,
                                    "raw_shm_d2h_write_ms": raw_shm_write_ms,
                                    "serialize_to_shm_ms": ser_ms,
                                },
                            )
                        )
                elif cmd == "hammer_16k":
                    _, prompt_ids = msg
                    seq, _ = _build_prompt_seq_meta(runner, prompt_ids)
                    loops = 0
                    keep_t = torch.zeros(1, dtype=torch.int32, device="cpu")
                    while True:
                        if dp_rank == 0:
                            keep_t.fill_(1 if interference_flag.value == 1 else 0)
                        dist.broadcast(keep_t, src=0)
                        if int(keep_t.item()) == 0:
                            break
                        in_meta, *_ = runner._prepare_input([seq], None, None)
                        _ = runner.model.model.forward_producer_prefill(kv_caches, in_meta)
                        torch.cuda.synchronize()
                        if loops == 0 and dp_rank == 0:
                            hammer_started_evt.set()
                        loops += 1
                    dist.barrier()
                    if dp_rank == 0:
                        out_q.put(("hammer_done", loops))
    finally:
        if bridge is not None:
            bridge.close()
        llm.close()


def consumer_worker(
    dp_rank: int,
    model_path: str,
    cmd_q: mp.Queue,
    out_q: mp.Queue,
    root_q: mp.Queue,
    p2p_barrier: Any,
) -> None:
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "25100"
    os.environ["HCCL_IF_BASE_PORT"] = "58000"
    os.environ["DEVICE_OFFSET"] = "4"
    os.environ["DEEPINFER_PRODUCER_ONLY_PREFILL"] = "0"
    os.environ["DEEPINFER_UB_SHARDED_EMBED"] = "1"
    os.environ["DEEPINFER_KV_ALLOW_2M_HUGEPAGE"] = "1"
    os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "compact"
    os.environ["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"] = "140"
    os.environ["DEEPINFER_PREFILL_STORE_EXTRA_STATE"] = "1"
    os.environ["DEEPINFER_MAX_BACKTRACKING_TOKENS"] = "1"
    os.environ["DEEPINFER_BATCH_INVARIANT"] = "1"
    os.environ["DEEPINFER_ENGRAM_TIERED_DDR"] = "1"
    os.environ["DEEPINFER_ENGRAM_HOT_CACHE_RATIO"] = "0.0"
    os.environ["DEEPINFER_ENGRAM_ASYNC_OVERLAP"] = "1"
    os.environ["DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K"] = "36864"
    os.environ["DEEPINFER_USE_MULTIMODAL_POOL"] = "0"

    setup_common_env(model_name=model_path, sampler_force_topk=1024, set_override_experts=False, enable_eplb=False)

    llm = create_llm(
        model_path,
        dp_rank,
        ep_size=4,
        cp_size=1,
        data_parallel_size=4,
        max_num_batched_tokens=2048,
        max_model_len=32768,
        max_num_seqs=4,
        gpu_memory_utilization=0.96,
        lookahead_tokens=1,
        disable_log_stats=True,
    )

    import torch
    import torch.distributed as dist
    from deepinfer.model_executor.utils import Movable

    runner = llm.llm_engine.driver_worker.model_runner
    cache_engine = llm.llm_engine.driver_worker.cache_engine
    kv_caches = cache_engine.gpu_cache
    free_mem, total_mem = torch.cuda.mem_get_info()
    stats = {
        "role": "4D_consumer_decode",
        "rank": dp_rank,
        "ub_sharded_embed": True,
        "torch_allocated_gib": torch.cuda.memory_allocated() / (1 << 30),
        "occupied_with_kv_gib": (total_mem - free_mem) / (1 << 30),
        "total_hbm_gib": total_mem / (1 << 30),
        "num_gpu_blocks": llm.llm_engine.cache_config.num_gpu_blocks,
        "num_loaded_layers": len(runner.model.model.layers),
        "num_moe_layers": runner.model.num_moe_layers,
    }
    dist.barrier()
    if dp_rank == 0:
        out_q.put(("init_ok", stats))

    from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer

    device = cache_engine.gpu_blocks.device
    hidden_size = int(runner.model.cfg.hidden_size)
    hc_mult = int(getattr(runner.model.cfg, "hc_mult", 4))
    hc_shifted = bool(runner.model.hc_shifted)
    bridge: LingquHcclP2PBridge | None = None
    try:
        with torch.inference_mode():
            while True:
                msg = cmd_q.get()
                cmd = msg[0]
                if cmd == "stop":
                    break
                if cmd == "init_ub_bridge":
                    bridge = LingquHcclP2PBridge(is_sender=False, pair_idx=dp_rank, root_q=root_q)
                    dummy = torch.zeros((64,), dtype=torch.uint8, device=device)
                    p2p_barrier.wait()
                    bridge.transfer_tensors([dummy])
                    torch.cuda.synchronize()
                    assert int(dummy.sum().item()) == 64
                    dist.barrier()
                    if dp_rank == 0:
                        out_q.put(("bridge_ok", True))
                elif cmd == "p2p_recv_verify_and_bench":
                    _, prompt_ids, shm_dir, decode_steps = msg
                    assert bridge is not None
                    seq, num_blocks = _build_prompt_seq_meta(runner, prompt_ids)
                    keep_toks = min(140, int(len(prompt_ids)))
                    w_h, w_res = allocate_consumer_boundary(keep_toks, hidden_size, hc_mult, hc_shifted, device)

                    # Match Producer warmup P2P and warmup consumer tail once.
                    cache_engine.gpu_blocks.zero_()
                    cache_engine.gpu_states.zero_()
                    w_tensors = build_layer20_yoco_p2p_tensors(cache_engine, kv_caches, 2, num_blocks, 1, w_h, w_res)
                    p2p_barrier.wait()
                    bridge.transfer_tensors(w_tensors)
                    torch.cuda.synchronize()
                    w_meta, *_ = runner._prepare_input([seq], None, None)
                    _ = runner.model.forward_consumer_tail(kv_caches, w_meta.get_consumer_view(), w_h, w_res)
                    torch.cuda.synchronize()

                    # Timed Zero-Copy Lingqu UB D2D P2P receive directly into live gpu_blocks & gpu_states.
                    c_h, c_res = allocate_consumer_boundary(keep_toks, hidden_size, hc_mult, hc_shifted, device)
                    cache_engine.gpu_blocks.zero_()
                    cache_engine.gpu_states.zero_()
                    torch.cuda.synchronize()
                    recv_tensors = build_layer20_yoco_p2p_tensors(cache_engine, kv_caches, 2, num_blocks, 1, c_h, c_res)
                    p2p_barrier.wait()
                    t_p2p0 = time.perf_counter()
                    p2p_bytes = bridge.transfer_tensors(recv_tensors)
                    torch.cuda.synchronize()
                    ub_p2p_recv_ms = (time.perf_counter() - t_p2p0) * 1000.0

                    # Timed Consumer 140-tok tail + sample + spec decode ON THE LINGQU UB D2D RECEIVED BUFFERS.
                    t_tail0 = time.perf_counter()
                    full_meta, *_ = runner._prepare_input([seq], None, None)
                    consumer_meta = full_meta.get_consumer_view()
                    tail_out = runner.model.forward_consumer_tail(kv_caches, consumer_meta, c_h, c_res)
                    tail_sample = runner.execute_sample([seq], full_meta, Movable(tail_out), kv_caches)
                    torch.cuda.synchronize()
                    consumer_tail_ms = (time.perf_counter() - t_tail0) * 1000.0
                    runner.post_process([seq], tail_sample, True)

                    disagg_first_tok = int(tail_sample.token_ids[0].item())
                    disagg_first_logp = float(tail_sample.token_logprobs[0].item())
                    disagg_next_n = (
                        [int(x) for x in tail_sample.next_n_token_ids[0].tolist()]
                        if tail_sample.next_n_token_ids is not None
                        else []
                    )

                    disagg_toks, disagg_logps, disagg_step_ms = _run_spec_decode_steps(
                        runner,
                        kv_caches,
                        prompt_ids,
                        list(seq.block_table),
                        disagg_first_tok,
                        disagg_first_logp,
                        disagg_next_n,
                        num_steps=decode_steps,
                    )

                    # Measure raw segmented /dev/shm->H2D read latency on the exact P2P tensor payload
                    raw_shm_path = os.path.join(shm_dir, f"pd_raw_rank{dp_rank}.bin")
                    torch.cuda.synchronize()
                    t_raw_r0 = time.perf_counter()
                    raw_buf = np.fromfile(raw_shm_path, dtype=np.uint8)
                    off = 0
                    for dst_t in recv_tensors:
                        nb = int(dst_t.nbytes)
                        dst_t.view(torch.uint8).reshape(-1).copy_(torch.from_numpy(raw_buf[off : off + nb]), non_blocking=True)
                        off += nb
                    torch.cuda.synchronize()
                    raw_shm_read_h2d_ms = (time.perf_counter() - t_raw_r0) * 1000.0

                    # Stage snapshot load for parity check
                    payload_path = os.path.join(shm_dir, f"pd_handoff_rank{dp_rank}.pt")
                    t_shm_load0 = time.perf_counter()
                    payload = torch.load(payload_path, map_location="cpu", weights_only=False)
                    shm_load_ms = (time.perf_counter() - t_shm_load0) * 1000.0
                    torch.cuda.synchronize()
                    t_xfer0 = time.perf_counter()
                    cache_engine.gpu_blocks[2 : 2 + num_blocks].copy_(payload["kv_blocks"], non_blocking=True)
                    cache_engine.gpu_states[1].copy_(payload["state_slot"], non_blocking=True)
                    _, _ = _deserialize_boundary(payload["compact_h"], payload["compact_res"], device)
                    torch.cuda.synchronize()
                    h2d_xfer_ms = (time.perf_counter() - t_xfer0) * 1000.0

                    # Ground-truth monolithic 40-layer prefill + spec decode on 4D
                    cache_engine.gpu_blocks.zero_()
                    cache_engine.gpu_states.zero_()
                    from deepinfer.model_executor.models.v4_modules.engram import CompressedTokenizer
                    from deepinfer.sampling_params import SamplingParams
                    from deepinfer.sequence import SequenceData, SequenceMetadata

                    total_len = int(len(prompt_ids))
                    chunk_size = 2048
                    num_mono_blocks = (total_len + runner.block_size - 1) // runner.block_size
                    mono_block_table = list(range(2, 2 + num_mono_blocks))
                    w_end = min(chunk_size, total_len)
                    w_sub = prompt_ids[:w_end]
                    w_seq_mono = SequenceMetadata(
                        request_id="req-1",
                        seq_id=1,
                        is_prompt=True,
                        seq_data=SequenceData(w_sub),
                        compressed_seq_data=SequenceData(CompressedTokenizer.encode(w_sub)),
                        multi_modal_data=None,
                        sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=64),
                        block_table=mono_block_table[: (w_end + runner.block_size - 1) // runner.block_size],
                        seqlen_q=w_end,
                        seqlen_k=w_end,
                        last_output_token=0,
                        last_accepted_token=[],
                        last_next_n_token=[],
                        mtp_info_write_slot=1,
                        state_id=1,
                    )
                    _ = runner.execute_main_model([w_seq_mono], kv_caches)
                    torch.cuda.synchronize()
                    cache_engine.gpu_blocks.zero_()
                    cache_engine.gpu_states.zero_()
                    torch.cuda.synchronize()
                    t_mono0 = time.perf_counter()
                    mono_sample = None
                    seq_mono = None
                    for end in range(min(chunk_size, total_len), total_len + 1, chunk_size):
                        start_q = end - chunk_size if end > chunk_size else 0
                        q_len = end - start_q
                        sub_ids = prompt_ids[:end]
                        comp_sub = CompressedTokenizer.encode(sub_ids)
                        seq_mono = SequenceMetadata(
                            request_id="req-1",
                            seq_id=1,
                            is_prompt=True,
                            seq_data=SequenceData(sub_ids),
                            compressed_seq_data=SequenceData(comp_sub),
                            multi_modal_data=None,
                            sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=64),
                            block_table=mono_block_table[: (end + runner.block_size - 1) // runner.block_size],
                            seqlen_q=q_len,
                            seqlen_k=end,
                            last_output_token=0,
                            last_accepted_token=[],
                            last_next_n_token=[],
                            mtp_info_write_slot=1,
                            state_id=1,
                        )
                        mono_main = runner.execute_main_model([seq_mono], kv_caches)
                        if end == total_len:
                            mono_sample = runner.execute_sample(
                                [seq_mono], mono_main.input_metadata, Movable(mono_main.model_output), kv_caches
                            )
                        if end == total_len:
                            break
                    torch.cuda.synchronize()
                    mono_prefill_ms = (time.perf_counter() - t_mono0) * 1000.0
                    assert mono_sample is not None and seq_mono is not None
                    runner.post_process([seq_mono], mono_sample, True)

                    mono_first_tok = int(mono_sample.token_ids[0].item())
                    mono_first_logp = float(mono_sample.token_logprobs[0].item())
                    mono_next_n = (
                        [int(x) for x in mono_sample.next_n_token_ids[0].tolist()]
                        if mono_sample.next_n_token_ids is not None
                        else []
                    )

                    mono_toks, mono_logps, _ = _run_spec_decode_steps(
                        runner,
                        kv_caches,
                        prompt_ids,
                        list(seq_mono.block_table),
                        mono_first_tok,
                        mono_first_logp,
                        mono_next_n,
                        num_steps=decode_steps,
                    )

                    max_logp_diff = (
                        max(abs(a - b) for a, b in zip(disagg_logps, mono_logps))
                        if len(disagg_logps) == len(mono_logps)
                        else 999.0
                    )
                    dist.barrier()
                    if dp_rank == 0:
                        out_q.put(
                            (
                                "verify_done",
                                {
                                    "prompt_len": int(len(prompt_ids)),
                                    "tokens_exact_match": disagg_toks == mono_toks,
                                    "nextn_drafts_exact_match": disagg_next_n == mono_next_n,
                                    "max_abs_logprob_diff": max_logp_diff,
                                    "num_generated_tokens": len(disagg_toks),
                                    "disagg_tokens_preview": disagg_toks[:16],
                                    "mono_tokens_preview": mono_toks[:16],
                                    "ub_p2p_d2d_transfer_ms": ub_p2p_recv_ms,
                                    "ub_p2p_bandwidth_gb_s_per_rank": (p2p_bytes / 1e9) / (ub_p2p_recv_ms / 1e3),
                                    "ub_p2p_bandwidth_gb_s_4rank_agg": (4.0 * p2p_bytes / 1e9) / (ub_p2p_recv_ms / 1e3),
                                    "raw_shm_read_h2d_ms": raw_shm_read_h2d_ms,
                                    "shm_load_cpu_ms": shm_load_ms,
                                    "h2d_transfer_ms": h2d_xfer_ms,
                                    "consumer_tail_140tok_ms": consumer_tail_ms,
                                    "monolithic_full_prefill_ms": mono_prefill_ms,
                                    "consumer_decode_stall_reduction_x": mono_prefill_ms / consumer_tail_ms,
                                    "avg_decode_step_ms_idle_4p": float(np.mean(disagg_step_ms[2:] if len(disagg_step_ms) > 2 else disagg_step_ms)),
                                },
                            )
                        )
                elif cmd == "measure_decode_under_4p_hammer":
                    _, prompt_ids, shm_dir, decode_steps = msg
                    payload_path = os.path.join(shm_dir, f"pd_handoff_rank{dp_rank}.pt")
                    payload = torch.load(payload_path, map_location="cpu", weights_only=False)
                    seq, num_blocks = _build_prompt_seq_meta(runner, prompt_ids)
                    cache_engine.gpu_blocks.zero_()
                    cache_engine.gpu_states.zero_()
                    cache_engine.gpu_blocks[2 : 2 + num_blocks].copy_(payload["kv_blocks"], non_blocking=True)
                    cache_engine.gpu_states[1].copy_(payload["state_slot"], non_blocking=True)
                    c_h, c_res = _deserialize_boundary(payload["compact_h"], payload["compact_res"], device)
                    full_meta, *_ = runner._prepare_input([seq], None, None)
                    tail_out = runner.model.forward_consumer_tail(kv_caches, full_meta.get_consumer_view(), c_h, c_res)
                    tail_sample = runner.execute_sample([seq], full_meta, Movable(tail_out), kv_caches)
                    torch.cuda.synchronize()
                    runner.post_process([seq], tail_sample, True)
                    first_tok = int(tail_sample.token_ids[0].item())
                    first_logp = float(tail_sample.token_logprobs[0].item())
                    next_n = (
                        [int(x) for x in tail_sample.next_n_token_ids[0].tolist()]
                        if tail_sample.next_n_token_ids is not None
                        else []
                    )

                    _, _, under_load_step_ms = _run_spec_decode_steps(
                        runner,
                        kv_caches,
                        prompt_ids,
                        list(seq.block_table),
                        first_tok,
                        first_logp,
                        next_n,
                        num_steps=decode_steps,
                    )
                    dist.barrier()
                    if dp_rank == 0:
                        out_q.put(
                            (
                                "under_load_done",
                                {
                                    "avg_decode_step_ms_under_16k_prefill_hammer": float(np.mean(under_load_step_ms)),
                                    "max_decode_step_ms_under_16k_prefill_hammer": float(np.max(under_load_step_ms)),
                                },
                            )
                        )
    finally:
        if bridge is not None:
            bridge.close()
        llm.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="4P + 4D Lingqu UB Zero-Copy D2D Asymmetric P/D Disaggregation Benchmark")
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output_json", default=str(_REPO_ROOT / "runs/microbench_lingqu_p2p.json"))
    args = parser.parse_args()

    model_path = resolve_model_path(args.model_name)
    shm_dir = tempfile.mkdtemp(prefix="deepinfer_pd_handoff_", dir="/dev/shm")

    ctx = mp.get_context("spawn")
    p_cmd_qs = [ctx.Queue() for _ in range(4)]
    d_cmd_qs = [ctx.Queue() for _ in range(4)]
    root_qs = [ctx.Queue() for _ in range(4)]
    p2p_barrier = ctx.Barrier(8)
    p_out_q = ctx.Queue()
    d_out_q = ctx.Queue()
    interference_flag = ctx.Value("i", 0)
    hammer_started_evt = ctx.Event()

    print("[4P+4D] Spawning 4P Producer-Only Engine (NPU 0..3) and 4D Consumer Decode Engine (NPU 4..7)...", flush=True)
    p_procs = [
        ctx.Process(
            target=producer_worker,
            args=(r, model_path, p_cmd_qs[r], p_out_q, root_qs[r], p2p_barrier, interference_flag, hammer_started_evt),
            daemon=False,
        )
        for r in range(4)
    ]
    d_procs = [
        ctx.Process(
            target=consumer_worker,
            args=(r, model_path, d_cmd_qs[r], d_out_q, root_qs[r], p2p_barrier),
            daemon=False,
        )
        for r in range(4)
    ]

    try:
        for p in p_procs:
            p.start()

        tag_p, p_init = p_out_q.get(timeout=1200)
        assert tag_p == "init_ok", tag_p
        print(f"[4P READY] {json.dumps(p_init, indent=2)}", flush=True)

        for p in d_procs:
            p.start()

        tag_d, d_init = d_out_q.get(timeout=1200)
        assert tag_d == "init_ok", tag_d
        print(f"[4D READY] {json.dumps(d_init, indent=2)}", flush=True)

        for q in p_cmd_qs + d_cmd_qs:
            q.put(("init_ub_bridge",))
        assert p_out_q.get(timeout=120)[0] == "bridge_ok"
        assert d_out_q.get(timeout=120)[0] == "bridge_ok"
        print("[LINGQU UB 1DMESH P2P BRIDGE READY] 4 parallel D2D channels {0->4, 1->5, 2->6, 3->7} online.", flush=True)

        rng = np.random.default_rng(20260410)
        results: dict[str, Any] = {
            "producer_4p_init": p_init,
            "consumer_4d_init": d_init,
            "hbm_weight_reduction_pct": 100.0 * (1.0 - p_init["torch_allocated_gib"] / d_init["torch_allocated_gib"]),
            "workloads": {},
        }

        for prompt_len in (2048, 4096, 16384):
            prompt_ids = rng.integers(100, 8000, size=prompt_len, dtype=np.int32)
            # Launch Producer prefill + Lingqu UB D2D P2P send AND Consumer Lingqu UB D2D P2P recv simultaneously.
            for q in p_cmd_qs:
                q.put(("prefill_and_p2p", prompt_ids, shm_dir))
            for q in d_cmd_qs:
                q.put(("p2p_recv_verify_and_bench", prompt_ids, shm_dir, 10))

            tag, p_res = p_out_q.get(timeout=600)
            assert tag == "prefill_done"
            tag, d_res = d_out_q.get(timeout=600)
            assert tag == "verify_done"

            assert d_res["tokens_exact_match"], f"Token mismatch at L={prompt_len}: {d_res}"
            assert d_res["nextn_drafts_exact_match"], f"Draft mismatch at L={prompt_len}: {d_res}"
            assert d_res["max_abs_logprob_diff"] == 0.0, f"Logprob diff at L={prompt_len}: {d_res}"

            raw_shm_bounce_ms = p_res["raw_shm_d2h_write_ms"] + d_res["raw_shm_read_h2d_ms"]
            host_shm_total_ms = p_res["serialize_to_shm_ms"] + d_res["shm_load_cpu_ms"] + d_res["h2d_transfer_ms"]
            ub_d2d_ms = max(p_res["ub_p2p_send_ms"], d_res["ub_p2p_d2d_transfer_ms"])
            merged = {
                **p_res,
                **d_res,
                "shm_bounce_handoff_ms": raw_shm_bounce_ms,
                "host_shm_total_handoff_ms": host_shm_total_ms,
                "ub_p2p_handoff_ms": ub_d2d_ms,
                "handoff_speedup_vs_shm_bounce_x": raw_shm_bounce_ms / max(ub_d2d_ms, 1e-6),
                "handoff_speedup_x": host_shm_total_ms / max(ub_d2d_ms, 1e-6),
            }
            results["workloads"][f"L{prompt_len}"] = merged
            print(f"[4P+4D UB-P2P VERIFIED BIT-EXACT L={prompt_len}] {json.dumps(merged, indent=2)}", flush=True)

        # Measure zero prefill-decode interference: hammer 16K prefills on 4P while 4D decodes.
        prompt_16k = rng.integers(100, 8000, size=16384, dtype=np.int32)
        interference_flag.value = 1
        hammer_started_evt.clear()
        for q in p_cmd_qs:
            q.put(("hammer_16k", prompt_16k))
        assert hammer_started_evt.wait(timeout=60), "4P hammer failed to start"
        for q in d_cmd_qs:
            q.put(("measure_decode_under_4p_hammer", prompt_16k, shm_dir, 20))
        tag, load_res = d_out_q.get(timeout=180)
        assert tag == "under_load_done"
        interference_flag.value = 0
        tag_h, hammer_loops = p_out_q.get(timeout=120)
        assert tag_h == "hammer_done"
        load_res["concurrent_4p_16k_prefill_waves"] = hammer_loops
        idle_ms = results["workloads"]["L16384"]["avg_decode_step_ms_idle_4p"]
        load_res["decode_step_jitter_pct"] = 100.0 * (load_res["avg_decode_step_ms_under_16k_prefill_hammer"] - idle_ms) / idle_ms
        results["interference_test"] = load_res
        print(f"[4P+4D ZERO-INTERFERENCE TEST] {json.dumps(load_res, indent=2)}", flush=True)

        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(results, indent=2) + "\n")
        print(f"LINGQU_P2P_BIT_EXACT_AND_BENCH_OK -> {args.output_json}", flush=True)

        for q in p_cmd_qs + d_cmd_qs:
            q.put(("stop",))
        for p in p_procs + d_procs:
            p.join(timeout=30)
    finally:
        for p in p_procs + d_procs:
            if p.pid is not None and p.is_alive():
                p.kill()
        for p in p_procs + d_procs:
            if p.pid is not None:
                p.join()
        shutil.rmtree(shm_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
