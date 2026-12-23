#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark and Bit-Exact Verification for Tiered Host-DDR Engram & Lingqu UB Sharded Embedding.

Evaluates on 8x Ascend 950DT (single-layer Lingqu 1DMESH):
1. One-Sided Lingqu UB Sharded VocabParallelEmbedding (`DEEPINFER_UB_SHARDED_EMBED=1`) + 2 MiB fallback KV allocation
   across 4-card EP=4 and 8-card EP=8 topologies: HBM savings, KV block expansion, and bit-exact greedy token parity.
2. Tiered Host-DDR Engram + Frequency-Aware UB_MEM Hot-Cache Promotion (`DEEPINFER_ENGRAM_DYNAMIC_HOT_CACHE=1`):
   hot-cache hit rate improvement, prefill throughput gain, and bit-exact output equivalence.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

import sys as _sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "examples")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from _config import DEFAULT_MODEL_NAME, create_llm, resolve_model_path, setup_common_env

CORPUS_BLOCKS: list[str] = [
    (
        "Distributed consensus protocols maintain state machine replication across unreliable networks by separating "
        "leader election from log replication. When a follower times out without receiving heartbeats, it increments "
        "its term, transitions to candidate state, and requests votes from a quorum of peers before appending entries.\n"
    ),
    (
        "Consider a second-order elliptic partial differential equation defined on a bounded Lipschitz domain with "
        "Dirichlet boundary conditions. By the Lax-Milgram theorem, coercivity and continuity of the bilinear form "
        "on the Sobolev space H_0^1 guarantee existence and uniqueness of the weak solution in finite element meshes.\n"
    ),
    (
        "现代关系型数据库普遍采用多版本并发控制（MVCC）与预写式日志（WAL）实现读写互不阻塞的事务隔离。缓冲池管理器通过页表跟踪脏页状态，"
        "在检查点线程后台刷盘时按日志序列号顺序持久化数据块，从而在崩溃恢复阶段利用重做与撤销日志精确还原一致性快照。\n"
    ),
    (
        "def longest_increasing_subsequence(nums: list[int]) -> int:\n"
        "    tails: list[int] = []\n"
        "    for x in nums:\n"
        "        lo, hi = 0, len(tails)\n"
        "        while lo < hi:\n"
        "            mid = (lo + hi) // 2\n"
        "            if tails[mid] < x: lo = mid + 1\n"
        "            else: hi = mid\n"
        "        if lo == len(tails): tails.append(x)\n"
        "        else: tails[lo] = x\n"
        "    return len(tails)\n"
    ),
    (
        "Compiler instruction scheduling reorders independent arithmetic operations within basic blocks to hide pipeline "
        "latencies while respecting register liveness and memory aliasing constraints represented in the dependence DAG.\n"
    ),
    (
        "Atmospheric general circulation models integrate the primitive equations of fluid motion on a rotating sphere, "
        "coupling radiative transfer, moist convection, and boundary-layer turbulence across nested vertical pressure levels.\n"
    ),
]


def _make_long_prompts(num_reqs: int, target_chars: int, rank: int, salt: int = 0) -> list[str]:
    rng = np.random.default_rng(1000 + rank * 97 + salt * 997)
    prompts: list[str] = []
    for i in range(num_reqs):
        header = f"Document {rank}-{i} (section {salt}):\n"
        chunks = [header]
        cur_len = len(header)
        while cur_len < target_chars:
            blk = CORPUS_BLOCKS[int(rng.integers(0, len(CORPUS_BLOCKS)))]
            note = f"Clause {int(rng.integers(10, 999))}: "
            chunks.append(note + blk)
            cur_len += len(note) + len(blk)
        prompts.append("".join(chunks)[:target_chars] + "\nProvide a concise technical analysis of the topics above:")
    return prompts


def _ep4_embed_worker(dp_rank: int, model_path: str, ub_sharded: bool, out_q: mp.Queue) -> None:
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "24810" if not ub_sharded else "24830"
    os.environ["HCCL_IF_BASE_PORT"] = "60810" if not ub_sharded else "60830"
    os.environ["DEVICE_OFFSET"] = "0"
    os.environ["DEEPINFER_UB_SHARDED_EMBED"] = "1" if ub_sharded else "0"
    os.environ["DEEPINFER_KV_ALLOW_2M_HUGEPAGE"] = "1" if ub_sharded else "0"
    os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "compact"
    os.environ["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"] = "140"
    os.environ["DEEPINFER_PREFILL_STORE_EXTRA_STATE"] = "1"
    os.environ["DEEPINFER_MAX_BACKTRACKING_TOKENS"] = "1"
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
        max_num_seqs=4,
        max_num_batched_tokens=2048,
        max_model_len=32768,
        gpu_memory_utilization=0.96,
        lookahead_tokens=1,
        disable_log_stats=True,
    )

    import torch
    import torch.distributed as dist
    from deepinfer.sampling_params import SamplingParams

    torch_gib = torch.cuda.memory_allocated() / (1 << 30)
    free_mem, total_mem = torch.cuda.mem_get_info()
    num_blocks = int(llm.llm_engine.cache_config.num_gpu_blocks)
    block_size = int(llm.llm_engine.cache_config.block_size)

    prompts = _make_long_prompts(4, 3200, dp_rank)
    sp_warm = [SamplingParams(temperature=0.0, top_p=1.0, max_tokens=8, ignore_eos=True) for _ in prompts]
    _ = llm.generate(prompts, sp_warm, use_tqdm=False)
    dist.barrier()

    # Use distinct uncached prefix for timed measurement
    m_prompts = [f"[Measured-{dp_rank}-{i}] " + p for i, p in enumerate(prompts)]
    sp = [SamplingParams(temperature=0.0, top_p=1.0, max_tokens=96, ignore_eos=True) for _ in m_prompts]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outputs = llm.generate(m_prompts, sp, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    tok_seqs: list[list[int]] = [[int(x.token_id) for x in out] for out in outputs]

    if dp_rank == 0:
        out_q.put(
            (
                "ok",
                {
                    "ep_size": 4,
                    "ub_sharded_embed": ub_sharded,
                    "torch_allocated_gib": torch_gib,
                    "occupied_with_kv_gib": (total_mem - free_mem) / (1 << 30),
                    "num_gpu_blocks": num_blocks,
                    "kv_capacity_tokens_per_rank": num_blocks * block_size,
                    "kv_capacity_tokens_4rank_total": 4 * num_blocks * block_size,
                    "elapsed_s": elapsed_s,
                    "token_seqs": tok_seqs,
                },
            )
        )
    dist.barrier()
    llm.close()


def _ep8_engram_eplb_worker(
    dp_rank: int,
    model_path: str,
    ub_sharded_embed: bool,
    dynamic_hot_cache: bool,
    out_q: mp.Queue,
) -> None:
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    port_idx = (1 if ub_sharded_embed else 0) + (2 if dynamic_hot_cache else 0)
    os.environ["MASTER_PORT"] = str(24900 + port_idx * 20)
    os.environ["HCCL_IF_BASE_PORT"] = str(60900 + port_idx * 40)
    os.environ["DEVICE_OFFSET"] = "0"
    os.environ["DEEPINFER_UB_SHARDED_EMBED"] = "1" if ub_sharded_embed else "0"
    os.environ["DEEPINFER_ENGRAM_TIERED_DDR"] = "1"
    os.environ["DEEPINFER_ENGRAM_HOT_CACHE_RATIO"] = "0.10"
    os.environ["DEEPINFER_ENGRAM_ASYNC_OVERLAP"] = "1"
    os.environ["DEEPINFER_ENGRAM_DYNAMIC_HOT_CACHE"] = "1" if dynamic_hot_cache else "0"
    os.environ["DEEPINFER_ENGRAM_REBALANCE_INTERVAL"] = "1"
    os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "compact"
    os.environ["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"] = "140"
    os.environ["DEEPINFER_PREFILL_STORE_EXTRA_STATE"] = "1"
    os.environ["DEEPINFER_MAX_BACKTRACKING_TOKENS"] = "1"
    os.environ["DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K"] = "65536"
    os.environ["DEEPINFER_USE_MULTIMODAL_POOL"] = "0"

    setup_common_env(model_name=model_path, sampler_force_topk=1024, set_override_experts=True, enable_eplb=True)

    llm = create_llm(
        model_path,
        dp_rank,
        ep_size=8,
        cp_size=1,
        data_parallel_size=8,
        max_num_seqs=16,
        max_num_batched_tokens=32768,
        max_model_len=32768,
        gpu_memory_utilization=0.90,
        lookahead_tokens=1,
        disable_log_stats=True,
    )

    import torch
    import torch.distributed as dist
    from deepinfer.sampling_params import SamplingParams

    runner = llm.llm_engine.driver_worker.model_runner
    engram_rt = runner.model.model.engram_runtime
    assert engram_rt is not None

    torch_gib = torch.cuda.memory_allocated() / (1 << 30)
    num_blocks = int(llm.llm_engine.cache_config.num_gpu_blocks)
    block_size = int(llm.llm_engine.cache_config.block_size)

    # Warmup kernels and populate frequency observations on domain traffic.
    warm_prompts = _make_long_prompts(8, 14500, dp_rank, salt=1)
    engram_rt.reset_hit_stats()
    sp_w = [SamplingParams(temperature=0.0, top_p=1.0, max_tokens=2, ignore_eos=True) for _ in warm_prompts]
    _ = llm.generate(warm_prompts, sp_w, use_tqdm=False)
    cold_hit_stats = engram_rt.get_hot_cache_hit_stats()
    dist.barrier()

    # Measure uncached prefill throughput (max_tokens=1).
    prefill_prompts = _make_long_prompts(8, 14500, dp_rank, salt=2)
    # Pre-tokenize on CPU before timing so prefill_s measures pure NPU engine prefill throughput
    tokenizer = llm.get_tokenizer()
    prefill_tok_ids = [tokenizer.encode(p) for p in prefill_prompts]
    prompt_tok_cnt = sum(len(ids) for ids in prefill_tok_ids)
    engram_rt.reset_hit_stats()
    sp_p = [SamplingParams(temperature=0.0, top_p=1.0, max_tokens=1, ignore_eos=True) for _ in prefill_tok_ids]
    dist.barrier()
    torch.cuda.synchronize()
    tp0 = time.perf_counter()
    p_outs = llm.generate(prompt_token_ids=prefill_tok_ids, sampling_params=sp_p, use_tqdm=False)
    torch.cuda.synchronize()
    dist.barrier()
    prefill_s = time.perf_counter() - tp0
    warm_hit_stats = engram_rt.get_hot_cache_hit_stats()

    # Measure Prefill + 64-token greedy decode for token-level parity verification.
    e2e_prompts = _make_long_prompts(8, 7200, dp_rank, salt=3)
    sp_d = [SamplingParams(temperature=0.0, top_p=1.0, max_tokens=64, ignore_eos=True) for _ in e2e_prompts]
    dist.barrier()
    torch.cuda.synchronize()
    td0 = time.perf_counter()
    d_outs = llm.generate(e2e_prompts, sp_d, use_tqdm=False)
    torch.cuda.synchronize()
    dist.barrier()
    e2e_s = time.perf_counter() - td0

    tok_seqs = [[int(x.token_id) for x in out] for out in d_outs]
    prefill_first_toks = [int(out[0].token_id) for out in p_outs]

    tok_cnt_t = torch.tensor([prompt_tok_cnt], dtype=torch.int64, device="cpu")
    dist.all_reduce(tok_cnt_t, op=dist.ReduceOp.SUM)
    global_prompt_toks = int(tok_cnt_t.item())

    if dp_rank == 0:
        out_q.put(
            (
                "ok",
                {
                    "ep_size": 8,
                    "ub_sharded_embed": ub_sharded_embed,
                    "dynamic_hot_cache": dynamic_hot_cache,
                    "torch_allocated_gib": torch_gib,
                    "num_gpu_blocks": num_blocks,
                    "kv_capacity_tokens_per_rank": num_blocks * block_size,
                    "global_prompt_tokens": global_prompt_toks,
                    "prefill_elapsed_s": prefill_s,
                    "prefill_tok_s_8npu": global_prompt_toks / prefill_s,
                    "prefill_tok_s_per_npu": (global_prompt_toks / 8.0) / prefill_s,
                    "cold_ub_hit_stats": cold_hit_stats,
                    "warm_ub_hit_stats": warm_hit_stats,
                    "engram_rebalance_stats": dict(engram_rt.rebalance_stats),
                    "e2e_elapsed_s": e2e_s,
                    "prefill_first_toks": prefill_first_toks,
                    "token_seqs": tok_seqs,
                },
            )
        )
    dist.barrier()
    llm.close()


def _spawn_group(n_ranks: int, target, args_fn) -> dict[str, Any]:
    import queue

    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [ctx.Process(target=target, args=(*args_fn(r), out_q), daemon=False) for r in range(n_ranks)]
    try:
        for p in procs:
            p.start()
        deadline = time.time() + 1800.0
        res = None
        while time.time() < deadline:
            try:
                tag, res = out_q.get(timeout=1.0)
                assert tag == "ok"
                break
            except queue.Empty:
                bad = [(idx, p.exitcode) for idx, p in enumerate(procs) if p.exitcode not in (None, 0)]
                if bad:
                    raise RuntimeError(f"Worker(s) exited early with error: {bad}")
        if res is None:
            raise TimeoutError("Timed out waiting for benchmark workers")
        for p in procs:
            p.join(timeout=60)
        return res
    finally:
        for p in procs:
            if p.is_alive():
                p.kill()
        for p in procs:
            p.join()


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiered Host-DDR Engram & Lingqu UB Sharded Embedding Microbenchmark")
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output_json", default=str(_REPO_ROOT / "runs/microbench_engram_ub_embed.json"))
    args = parser.parse_args()
    model_path = resolve_model_path(args.model_name)

    print("=== [1/4] EP=4 Replicated Embedding Baseline (DEEPINFER_UB_SHARDED_EMBED=0) ===", flush=True)
    ep4_base = _spawn_group(4, _ep4_embed_worker, lambda r: (r, model_path, False))
    print("=== [2/4] EP=4 One-Sided UB_MEM Sharded Embedding (DEEPINFER_UB_SHARDED_EMBED=1) ===", flush=True)
    ep4_ub = _spawn_group(4, _ep4_embed_worker, lambda r: (r, model_path, True))

    assert ep4_base["token_seqs"] == ep4_ub["token_seqs"], "EP=4 UB_MEM Sharded Embedding token mismatch."

    ep4_summary = {
        "baseline_replicated": {k: v for k, v in ep4_base.items() if k != "token_seqs"},
        "ub_sharded_embed": {k: v for k, v in ep4_ub.items() if k != "token_seqs"},
        "torch_hbm_saved_gib_per_card": ep4_base["torch_allocated_gib"] - ep4_ub["torch_allocated_gib"],
        "kv_blocks_multiplier_x": ep4_ub["num_gpu_blocks"] / max(ep4_base["num_gpu_blocks"], 1),
        "greedy_tokens_100pct_exact": True,
    }
    print(f"[EP=4 UB SHARDED EMBED VERIFIED] {json.dumps(ep4_summary, indent=2)}", flush=True)

    print("=== [3/4] EP=8 Static Cold UB_MEM Seed + Replicated Embed ===", flush=True)
    ep8_static = _spawn_group(8, _ep8_engram_eplb_worker, lambda r: (r, model_path, False, False))
    print("=== [4/4] EP=8 Engram-EPLB Dynamic UB_MEM Promotion + UB-Sharded Embed ===", flush=True)
    ep8_dynamic = _spawn_group(8, _ep8_engram_eplb_worker, lambda r: (r, model_path, True, True))

    assert ep8_static["prefill_first_toks"] == ep8_dynamic["prefill_first_toks"], "EP=8 prefill first token mismatch."
    assert ep8_static["token_seqs"] == ep8_dynamic["token_seqs"], "EP=8 e2e greedy sequence mismatch."

    ep8_summary = {
        "static_engram_replicated_embed": {k: v for k, v in ep8_static.items() if k not in ("token_seqs", "prefill_first_toks")},
        "dynamic_engram_eplb_plus_ub_embed": {k: v for k, v in ep8_dynamic.items() if k not in ("token_seqs", "prefill_first_toks")},
        "torch_hbm_saved_gib_per_card": ep8_static["torch_allocated_gib"] - ep8_dynamic["torch_allocated_gib"],
        "torch_hbm_saved_gib_8card_total": 8.0 * (ep8_static["torch_allocated_gib"] - ep8_dynamic["torch_allocated_gib"]),
        "ub_hit_rate_before": ep8_static["warm_ub_hit_stats"]["hit_rate"],
        "ub_hit_rate_after_promotion": ep8_dynamic["warm_ub_hit_stats"]["hit_rate"],
        "prefill_speedup_x": ep8_dynamic["prefill_tok_s_8npu"] / ep8_static["prefill_tok_s_8npu"],
        "prefill_gain_pct": 100.0 * (ep8_dynamic["prefill_tok_s_8npu"] / ep8_static["prefill_tok_s_8npu"] - 1.0),
        "greedy_tokens_100pct_exact": True,
    }
    print(f"[EP=8 TIERED ENGRAM + UB EMBED VERIFIED] {json.dumps(ep8_summary, indent=2)}", flush=True)

    full_report = {
        "ep4_ub_sharded_embed": ep4_summary,
        "ep8_ub_embed_and_tiered_engram": ep8_summary,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(full_report, indent=2) + "\n")
    print(f"TIERED_ENGRAM_AND_UB_EMBED_BIT_EXACT_OK -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
