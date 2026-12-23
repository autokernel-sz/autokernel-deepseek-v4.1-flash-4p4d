# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import json
import mmap
import multiprocessing as mp
import os
import queue
import statistics
import struct
import sys as _sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_BENCH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BENCH_DIR.parent
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "examples")):
    if _p not in _sys.path:
        _sys.path.append(_p)

from _config import create_llm, resolve_model_path, setup_common_env

def _load_adaptive_scheduler() -> Any:
    """Load adaptive_scheduler directly by file path so --system official does not require deepinfer.disagg."""
    sched_path = _REPO_ROOT / "deepinfer" / "disagg" / "adaptive_scheduler.py"
    spec = importlib.util.spec_from_file_location("_autokernel_adaptive_scheduler", sched_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SCHED_MOD = _load_adaptive_scheduler()
ADMISSIONS_FILE = _SCHED_MOD.ADMISSIONS_FILE
ClosedLoopIngress = _SCHED_MOD.ClosedLoopIngress
adaptive_vote = _SCHED_MOD.adaptive_vote
choose_short_round = _SCHED_MOD.choose_short_round
promote = _SCHED_MOD.promote
resolve_promotion_offset = _SCHED_MOD.resolve_promotion_offset

BENCH = "dt950_bench"
LIVE_BYTES = 25


def generate_poisson_arrivals(num_requests: int, qps: float, seed: int | None = None, q_idx: int = 0) -> list[float]:
    if seed is None:
        # Deterministic per-QPS arrival seed matching the archived online sweep traces.
        seed = (20261210 + q_idx) if qps < 4.0 else (20261210 + int(round(qps * 100)))
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / qps, size=num_requests)
    arrivals = np.cumsum(gaps)
    arrivals -= arrivals[0]
    return [float(x) for x in arrivals]


def summarize_slo_metrics(
    records: list[dict[str, Any]],
    qps: float,
    wall_elapsed_s: float,
) -> dict[str, Any]:
    """Compute online streaming SLO attainment and latency percentiles across all requests."""
    records_sorted = sorted(records, key=lambda r: r["req_idx"])
    ttfts_ms = [r["ttft_ms"] for r in records_sorted]
    tpots_ms = [r["tpot_ms"] for r in records_sorted]
    p95_itls_ms = [r["p95_itl_ms"] for r in records_sorted]
    max_itls_ms = [r["max_itl_ms"] for r in records_sorted]
    total_in_toks = sum(r["prompt_len"] for r in records_sorted)
    total_out_toks = sum(r["output_len"] for r in records_sorted)

    # Dual-tier online SLOs:
    # 1. Strict Streaming SLO: Short TTFT <= 2000 ms, Long TTFT <= 4000 ms, TPOT <= 35 ms, P95 ITL <= 120 ms.
    # 2. Relaxed Average SLO: Short TTFT <= 2500 ms, Long TTFT <= 4500 ms, TPOT <= 40 ms.
    strict_pass = 0
    avg_pass = 0
    ttft_fail_short = ttft_fail_long = tpot_fail = itl_fail = 0

    short_ttfts, long_ttfts, short_max_itls = [], [], []
    for r in records_sorted:
        is_long = r["prompt_len"] > 4096
        if is_long:
            long_ttfts.append(r["ttft_ms"])
        else:
            short_ttfts.append(r["ttft_ms"])
            short_max_itls.append(r["max_itl_ms"])

        ttft_lim_strict = 4000.0 if is_long else 2000.0
        ok_ttft = r["ttft_ms"] <= ttft_lim_strict
        ok_tpot = r["tpot_ms"] <= 35.0
        ok_itl = r["p95_itl_ms"] <= 120.0
        if not ok_ttft:
            if is_long:
                ttft_fail_long += 1
            else:
                ttft_fail_short += 1
        if not ok_tpot:
            tpot_fail += 1
        if not ok_itl:
            itl_fail += 1
        if ok_ttft and ok_tpot and ok_itl:
            strict_pass += 1

        ttft_lim_avg = 4500.0 if is_long else 2500.0
        if r["ttft_ms"] <= ttft_lim_avg and r["tpot_ms"] <= 40.0:
            avg_pass += 1

    n = max(len(records_sorted), 1)
    strict_att = 100.0 * strict_pass / n
    avg_att = 100.0 * avg_pass / n
    achieved_req_s = n / max(wall_elapsed_s, 1e-6)
    return {
        "target_qps": qps,
        "num_requests": n,
        "wall_elapsed_s": wall_elapsed_s,
        "achieved_req_s": achieved_req_s,
        "achieved_in_tok_s": total_in_toks / max(wall_elapsed_s, 1e-6),
        "achieved_out_tok_s": total_out_toks / max(wall_elapsed_s, 1e-6),
        "achieved_total_tok_s": (total_in_toks + total_out_toks) / max(wall_elapsed_s, 1e-6),
        "slo_attainment_strict_streaming_pct": strict_att,
        "slo_attainment_relaxed_avg_pct": avg_att,
        "effective_goodput_req_s_strict": achieved_req_s * (strict_att / 100.0),
        "strict_pass": strict_pass,
        "ttft_fail_short": ttft_fail_short,
        "ttft_fail_long": ttft_fail_long,
        "tpot_fail": tpot_fail,
        "itl_fail": itl_fail,
        "ttft_p50_ms": float(np.percentile(ttfts_ms, 50)),
        "ttft_p90_ms": float(np.percentile(ttfts_ms, 90)),
        "ttft_p99_ms": float(np.percentile(ttfts_ms, 99)),
        "sharegpt_ttft_p90_ms": float(np.percentile(short_ttfts, 90)) if short_ttfts else 0.0,
        "longbench_ttft_p90_ms": float(np.percentile(long_ttfts, 90)) if long_ttfts else 0.0,
        "tpot_p50_ms": float(np.percentile(tpots_ms, 50)),
        "tpot_p90_ms": float(np.percentile(tpots_ms, 90)),
        "tpot_p99_ms": float(np.percentile(tpots_ms, 99)),
        "p95_itl_p90_ms": float(np.percentile(p95_itls_ms, 90)),
        "max_itl_p50_ms": float(np.percentile(max_itls_ms, 50)),
        "max_itl_p90_ms": float(np.percentile(max_itls_ms, 90)),
        "max_itl_p99_ms": float(np.percentile(max_itls_ms, 99)),
        "sharegpt_max_itl_p90_ms": float(np.percentile(short_max_itls, 90)) if short_max_itls else 0.0,
    }


def _official_8npu_worker(
    dp_rank: int,
    model_path: str,
    workload: list[dict[str, Any]],
    qps_list: list[float],
    out_q: mp.Queue,
) -> None:
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "25280"
    os.environ["HCCL_IF_BASE_PORT"] = "59900"
    os.environ.setdefault("HCCL_CONNECT_TIMEOUT", "1800")
    os.environ.setdefault("HCCL_EXEC_TIMEOUT", "1800")
    os.environ["DEVICE_OFFSET"] = "0"
    os.environ.setdefault("TILELANG_CACHE_DIR", f"{os.environ.get('TILELANG_CACHE_ROOT', '/tmp')}/tilelang_cache_o{dp_rank}")

    os.environ["DEEPINFER_FORCE_LOAD_BALANCE"] = "0"
    os.environ["DEEPINFER_USE_MULTIMODAL_POOL"] = "0"
    os.environ["DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K"] = "65536"
    os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "compact"
    os.environ["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"] = "140"
    os.environ["DEEPINFER_PREFILL_STORE_EXTRA_STATE"] = "1"
    os.environ["DEEPINFER_MAX_BACKTRACKING_TOKENS"] = "1"
    os.environ["DEEPINFER_ENGRAM_TIERED_DDR"] = "0"
    os.environ["DEEPINFER_ENGRAM_DYNAMIC_HOT_CACHE"] = "0"
    os.environ["DEEPINFER_UB_SHARDED_EMBED"] = "0"
    os.environ["DEEPINFER_ENABLE_TREESPARK"] = "0"
    os.environ["DEEPINFER_DISABLE_V41F_FUSED_PROJ"] = "1"

    setup_common_env(
        model_name=model_path,
        sampler_force_topk=1024,
        set_override_experts=False,
        enable_eplb=False,
    )
    os.environ["DEEPINFER_FORCE_LOAD_BALANCE"] = "0"

    llm = create_llm(
        model_path,
        dp_rank,
        ep_size=8,
        cp_size=1,
        data_parallel_size=8,
        load_format="dummy" if cfg.get("dummy") else "auto",
        max_num_seqs=cfg["engine_bs"],
        max_num_batched_tokens=16384,
        max_model_len=32768,
        gpu_memory_utilization=0.90,
        lookahead_tokens=1,
        disable_log_stats=True,
    )

    import torch
    import torch.distributed as dist
    from deepinfer._C.engine import RequestOutput
    from deepinfer.sampling_params import SamplingParams

    engine = llm.llm_engine
    verify_yoco(engine, "colocated", dp_rank)

    # Pre-compile individual and batched warmup shapes before timed sweeps.
    my_all = WARM[dp_rank::8]
    for w_item in my_all:
        _ = llm.generate(
            prompt_token_ids=[[900, 1900 + w_item["req_idx"]] + w_item["prompt_token_ids"]],
            sampling_params=[SamplingParams(temperature=0.0, top_p=1.0, max_tokens=8, ignore_eos=True)],
            use_tqdm=False,
        )
    for pair_idx in range(max(0, len(my_all) - 1)):
        pair_items = my_all[pair_idx : pair_idx + 2]
        _ = llm.generate(
            prompt_token_ids=[[903 + pair_idx, 1920 + x["req_idx"]] + x["prompt_token_ids"] for x in pair_items],
            sampling_params=[SamplingParams(temperature=0.0, top_p=1.0, max_tokens=4, ignore_eos=True) for _ in pair_items],
            use_tqdm=False,
        )
    _ = llm.generate(
        prompt_token_ids=[[901, 1950 + x["req_idx"]] + x["prompt_token_ids"] for x in my_all],
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0, max_tokens=12, ignore_eos=True) for _ in my_all],
        use_tqdm=False,
    )
    torch.cuda.synchronize()
    dist.barrier()

    sweep_results: list[dict[str, Any]] = []
    default_out_toks = int(cfg["output_tokens_per_request"])

    for point, qps in enumerate(qps_list):
        q_idx = _point_id(point)
        arrivals = arrivals_for(point, len(workload))
        my_queue = [
            (arrivals[i], workload[i])
            for i in range(len(workload))
            if (i % 8) == dp_rank
        ]
        my_cursor = 0
        req_meta: dict[str, dict[str, Any]] = {}
        emit_times: dict[str, list[float]] = {}
        emit_tokens: dict[str, list[int]] = {}

        if dp_rank == 0:
            begin_point(point)
        sync_vec = torch.zeros((2,), dtype=torch.int64, device="cpu")
        dist.barrier()
        t_start = start_time(point, dp_rank == 0, dist.barrier)

        while True:
            if dp_rank == 0:
                sync_vec[0] = int((time.perf_counter() - t_start) * 1e6)
            dist.broadcast(sync_vec, src=0)
            elapsed_s = float(sync_vec[0].item()) / 1e6

            if cfg["mode"] == "offline":
                ingress.refresh(point, my_queue, dp_rank, 8)
            while my_cursor < len(my_queue) and my_queue[my_cursor][0] <= elapsed_s:
                arr_s, item = my_queue[my_cursor]
                my_cursor += 1
                rid = f"q{q_idx}_r{item['req_idx']}"
                req_max_toks = int(item.get("max_tokens", default_out_toks))
                # Prepend 2 run-isolation token IDs so prefix cache does not share state across sweep points.
                isolated_ids = np.asarray(
                    [1000 + q_idx, 2000 + item["req_idx"]] + item["prompt_token_ids"],
                    dtype=np.int32,
                )
                sp = SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=req_max_toks,
                    ignore_eos=True,
                )
                engine.add_request(
                    user_id="0",
                    request_id=rid,
                    sampling_params=sp,
                    prompt_token_ids=isolated_ids,
                    arrival_time=t_start + arr_s,
                )
                req_meta[rid] = {
                    "req_idx": int(item["req_idx"]),
                    "source": item["source"],
                    "prompt_len": int(len(isolated_ids)),
                    "arrival_s": arr_s,
                    "max_tokens": req_max_toks,
                }
                emit_times[rid] = []
                emit_tokens[rid] = []

            local_unfinished = engine.get_num_unfinished_requests()
            local_rem = len(my_queue) - my_cursor
            state_t = torch.tensor([local_unfinished, local_rem], dtype=torch.int64, device="cpu")
            dist.all_reduce(state_t, op=dist.ReduceOp.SUM)
            glob_unfinished = int(state_t[0].item())
            glob_rem = int(state_t[1].item())

            if glob_unfinished == 0 and glob_rem == 0:
                break
            if glob_unfinished == 0:
                time.sleep(0.002)
                continue

            step_outputs = engine.step()
            t_emit = time.perf_counter() - t_start
            for raw_out in step_outputs:
                cloned = RequestOutput.clone(raw_out)
                rid = cloned.request_id
                if rid in emit_times:
                    emit_times[rid].append(t_emit)
                    emit_tokens[rid].append(int(cloned.token_id))
                    if len(emit_times[rid]) == req_meta[rid]["max_tokens"]:
                        m = req_meta[rid]
                        mark_done(point, m["req_idx"], m["arrival_s"], emit_times[rid])

        dist.barrier()
        wall_s = time.perf_counter() - t_start

        local_records: list[dict[str, Any]] = []
        for rid, meta in req_meta.items():
            ts = emit_times[rid]
            tids = emit_tokens[rid]
            assert len(ts) >= 2, f"Request {rid} emitted only {len(ts)} tokens"
            ttft_ms = (ts[0] - meta["arrival_s"]) * 1000.0
            tpot_ms = ((ts[-1] - ts[0]) * 1000.0) / max(len(ts) - 1, 1)
            step_itls = [(ts[k] - ts[k - 1]) * 1000.0 for k in range(1, len(ts)) if (ts[k] - ts[k - 1]) > 1e-5]
            if not step_itls:
                step_itls = [tpot_ms]
            local_records.append(
                {
                    "req_idx": meta["req_idx"],
                    "source": meta["source"],
                    "prompt_len": meta["prompt_len"],
                    "output_len": len(tids),
                    "ttft_ms": ttft_ms,
                    "tpot_ms": tpot_ms,
                    "p95_itl_ms": float(np.percentile(step_itls, 95)),
                    "max_itl_ms": float(np.max(step_itls)),
                    "tokens": tids,
                    "emit_s": ts,
                    "planned_s": meta["arrival_s"],
                    "rank": dp_rank,
                }
            )

        gathered: list[list[dict[str, Any]]] = [None for _ in range(8)]  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_records)
        if dp_rank == 0:
            all_recs = [r for sub in gathered for r in sub]
            summary = summarize_point_metrics(point, all_recs, qps, wall_s)
            print(f"[{cfg['system']} load={qps}] {json.dumps(summary, indent=2)}", flush=True)
            sweep_results.append(save_point(point, all_recs, summary, workload))

    if dp_rank == 0:
        out_q.put(
            (
                "ok",
                {
                    "system": cfg["system"],
                    "prefill_attempt_interval": int(os.environ.get("DEEPINFER_PREFILL_ATTEMPT_INTERVAL", "70")),
                    "num_gpu_blocks_per_rank": int(engine.cache_config.num_gpu_blocks),
                    "qps_sweep": sweep_results,
                },
            )
        )
    dist.barrier()
    llm.close()


def _disagg_4p_worker(
    dp_rank: int,
    model_path: str,
    workload: list[dict[str, Any]],
    qps_list: list[float],
    root_q: mp.Queue,
    meta_q: mp.Queue,
    free_slot_q: mp.Queue,
    p2p_barrier: Any,
    handoff_ready: Any,
    prefill_all_done: Any,
    out_q: mp.Queue,
) -> None:
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "25410"
    os.environ["HCCL_IF_BASE_PORT"] = "52500"
    os.environ.setdefault("HCCL_CONNECT_TIMEOUT", "1800")
    os.environ.setdefault("HCCL_EXEC_TIMEOUT", "1800")
    os.environ["DEVICE_OFFSET"] = "0"
    os.environ["DEEPINFER_FORCE_LOAD_BALANCE"] = "0"
    os.environ["DEEPINFER_PRODUCER_ONLY_PREFILL"] = "1"
    os.environ["DEEPINFER_UB_SHARDED_EMBED"] = "1"
    os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "compact"
    os.environ["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"] = "140"
    os.environ["DEEPINFER_PREFILL_STORE_EXTRA_STATE"] = "1"
    os.environ["DEEPINFER_MAX_BACKTRACKING_TOKENS"] = "1"
    os.environ.setdefault("TILELANG_CACHE_DIR", f"{os.environ.get('TILELANG_CACHE_ROOT', '/tmp')}/tilelang_cache_p{dp_rank}")
    os.environ["DEEPINFER_ENGRAM_TIERED_DDR"] = "1"
    if cfg.get("dummy") and not os.path.exists(os.environ.get("DEEPINFER_ENGRAM_SHM_PATH", "/dev/shm/deepinfer_engram_v41f.bin") + ".ready"):
        os.environ["DEEPINFER_ENGRAM_SHM_PATH"] = f"/dev/shm/deepinfer_engram_dummy_{os.getppid()}.bin"
    os.environ["DEEPINFER_ENGRAM_HOT_CACHE_RATIO"] = "0.10"
    os.environ["DEEPINFER_ENGRAM_ASYNC_OVERLAP"] = "1"
    os.environ["DEEPINFER_ENGRAM_DYNAMIC_HOT_CACHE"] = "0" if cfg.get("dummy") else "1"
    # Rebalance once after warmup to avoid mid-sweep hot-cache promotion jitter.
    os.environ["DEEPINFER_ENGRAM_REBALANCE_INTERVAL"] = "100000"
    os.environ["DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K"] = "65536"
    os.environ["DEEPINFER_USE_MULTIMODAL_POOL"] = "0"

    setup_common_env(model_name=model_path, sampler_force_topk=1024, set_override_experts=False, enable_eplb=False)
    os.environ["DEEPINFER_FORCE_LOAD_BALANCE"] = "0"
    from deepinfer.engine.engine_type import EngineType

    llm = create_llm(
        model_path,
        dp_rank,
        ep_size=4,
        cp_size=1,
        data_parallel_size=4,
        engine_type=EngineType.PROMPT,
        load_format="dummy" if cfg.get("dummy") else "auto",
        max_num_batched_tokens=16384,
        max_model_len=32768,
        max_num_seqs=8,
        gpu_memory_utilization=0.85,
        disable_log_stats=True,
    )

    import torch
    import torch.distributed as dist
    from deepinfer.disagg.hccl_bridge import (
        LingquHcclP2PBridge,
        build_layer20_yoco_p2p_tensors as _build_p2p_tensors,
    )
    from deepinfer.model_executor.models.v4_modules.engram import CompressedTokenizer
    from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer
    from deepinfer.sampling_params import SamplingParams
    from deepinfer.sequence import SequenceData, SequenceMetadata

    runner = llm.llm_engine.driver_worker.model_runner
    verify_yoco(llm.llm_engine, "disagg_4p", dp_rank)
    cache_engine = llm.llm_engine.driver_worker.cache_engine
    kv_caches = cache_engine.gpu_cache

    dist.barrier()
    if dp_rank == 0:
        out_q.put(("p_llm_ready", int(llm.llm_engine.cache_config.num_gpu_blocks)))

    d_slots = int(cfg.get("d_slots", 12))
    default_out_toks = int(cfg["output_tokens_per_request"])
    p2p_barrier.wait()
    bridge = LingquHcclP2PBridge(is_sender=True, pair_idx=dp_rank, root_q=root_q)
    try:
        with torch.inference_mode():
            dummy = torch.ones((64,), dtype=torch.uint8, device=cache_engine.gpu_blocks.device)
            p2p_barrier.wait()
            bridge.transfer_tensors([dummy])
            torch.cuda.synchronize()

            cache_engine.gpu_blocks[:512].zero_()
            cache_engine.gpu_states.zero_()
            torch.cuda.synchronize()

            p_dummy = runner._placeholder_seq_metadata(is_prompt=True)
            in_d, *_ = runner._prepare_input([p_dummy], None, None)
            _ = runner.model.model.forward_producer_prefill(kv_caches, in_d)
            torch.cuda.synchronize()

            warm_items = WARM[dp_rank::4]
            for w_item in warm_items:
                w_ids = np.asarray([950, 1950 + w_item["req_idx"]] + w_item["prompt_token_ids"], dtype=np.int32)
                w_len = int(len(w_ids))
                w_nb = (w_len + runner.block_size - 1) // runner.block_size
                w_seq = SequenceMetadata(
                    request_id="warm_real",
                    seq_id=1,
                    is_prompt=True,
                    seq_data=SequenceData(w_ids),
                    compressed_seq_data=SequenceData(CompressedTokenizer.encode(w_ids)),
                    multi_modal_data=None,
                    sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=16),
                    block_table=list(range(2, 2 + w_nb)),
                    seqlen_q=w_len,
                    seqlen_k=w_len,
                    last_output_token=0,
                    last_accepted_token=[],
                    last_next_n_token=[],
                    mtp_info_write_slot=1,
                    state_id=1,
                )
                in_m, *_ = runner._prepare_input([w_seq], None, None)
                _ = runner.model.model.forward_producer_prefill(kv_caches, in_m)
                torch.cuda.synchronize()
            engram_rt = getattr(runner.model.model, "engram_runtime", None)
            if engram_rt is not None:
                engram_rt.rebalance_hot_cache()
                torch.cuda.synchronize()

            dist.barrier()
            if dp_rank == 0:
                out_q.put(("p_ready", int(llm.llm_engine.cache_config.num_gpu_blocks)))

            for point, _qps in enumerate(qps_list):
                q_idx = _point_id(point)
                rounds, steps, freed = [], [], []
                bypass: dict[int, int] = {}
                arrivals = arrivals_for(point, len(workload))
                my_queue = [
                    (arrivals[i], workload[i])
                    for i in range(len(workload))
                    if (i % 4) == dp_rank
                ]
                my_cursor = 0
                free_slots: list[int] = list(range(1, d_slots + 1))
                while True:
                    try:
                        _ = free_slot_q.get_nowait()
                    except queue.Empty:
                        break

                p2p_barrier.wait()
                t_start = start_time(point, dp_rank == 0, p2p_barrier.wait)
                sync_vec = torch.zeros((2,), dtype=torch.int64, device="cpu")

                while True:
                    while True:
                        try:
                            freed_s = free_slot_q.get_nowait()
                            free_slots.append(int(freed_s))
                            freed.append((int(freed_s), time.perf_counter()))
                        except queue.Empty:
                            break

                    if dp_rank == 0:
                        sync_vec[0] = int((time.perf_counter() - t_start) * 1e6)
                    dist.broadcast(sync_vec, src=0)
                    elapsed_s = float(sync_vec[0].item()) / 1e6

                    if cfg["mode"] == "offline":
                        ingress.refresh(point, my_queue, dp_rank, 4)

                    local = adaptive_vote(my_queue, my_cursor, elapsed_s, len(free_slots), bypass)
                    has_ready = local[0]
                    vote_t = torch.tensor(local[:5], dtype=torch.int64, device="cpu")
                    dist.all_reduce(vote_t, op=dist.ReduceOp.SUM)
                    any_ready = int(vote_t[0].item()) > 0
                    glob_rem = int(vote_t[1].item())

                    if glob_rem == 0:
                        if dp_rank == 0:
                            prefill_all_done.value = 1
                        break

                    if not any_ready:
                        time.sleep(0.001)
                        continue

                    # Execute Layer-0..19 Producer prefill on 4P concurrently with uninterrupted 4D decoding.
                    picked = time.perf_counter()
                    votes = vote_t.tolist()
                    short_round = choose_short_round(votes)
                    offset = resolve_promotion_offset(local, votes)
                    swap = offset > 0
                    if swap:
                        promote(my_queue, my_cursor, offset, bypass)

                    active_item = None
                    chosen_slot = 0
                    isolated_ids = None
                    num_blocks = 0
                    arr_s = 0.0
                    req_max_toks = default_out_toks
                    if has_ready:
                        arr_s, active_item = my_queue[my_cursor]
                        my_cursor += 1
                        chosen_slot = free_slots.pop(0)
                        req_max_toks = int(active_item.get("max_tokens", default_out_toks))
                        isolated_ids = np.asarray(
                            [1000 + q_idx, 2000 + active_item["req_idx"]] + active_item["prompt_token_ids"],
                            dtype=np.int32,
                        )
                        p_len = int(len(isolated_ids))
                        num_blocks = (p_len + runner.block_size - 1) // runner.block_size
                        seq = SequenceMetadata(
                            request_id=f"q{q_idx}_r{active_item['req_idx']}",
                            seq_id=1,
                            is_prompt=True,
                            seq_data=SequenceData(isolated_ids),
                            compressed_seq_data=SequenceData(CompressedTokenizer.encode(isolated_ids)),
                            multi_modal_data=None,
                            sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=req_max_toks),
                            block_table=list(range(2, 2 + num_blocks)),
                            seqlen_q=p_len,
                            seqlen_k=p_len,
                            last_output_token=0,
                            last_accepted_token=[],
                            last_next_n_token=[],
                            mtp_info_write_slot=1,
                            state_id=1,
                        )
                    else:
                        seq = runner._placeholder_seq_metadata(is_prompt=True)

                    prepared = time.perf_counter()
                    in_meta, *_ = runner._prepare_input([seq], None, None)
                    forward = time.perf_counter()
                    compact_h, compact_res = runner.model.model.forward_producer_prefill(kv_caches, in_meta)
                    torch.cuda.synchronize()
                    synced = time.perf_counter()
                    dist.barrier()
                    aligned = time.perf_counter()

                    if dp_rank == 0:
                        while handoff_ready.value != 0:
                            time.sleep(0.0003)
                    dist.barrier()

                    clear = time.perf_counter()
                    if active_item is not None and isolated_ids is not None:
                        meta_q.put(
                            (
                                True,
                                int(active_item["req_idx"]),
                                active_item["source"],
                                chosen_slot,
                                isolated_ids,
                                req_max_toks,
                                float(arr_s),
                                num_blocks,
                            )
                        )
                    else:
                        meta_q.put((False, -1, "", 0, None, 0, 0.0, 0))

                    dist.barrier()
                    if dp_rank == 0:
                        handoff_ready.value = 1

                    # Direct device-to-device HcclBatchSendRecv over single-layer Lingqu 1DMESH.
                    offered = time.perf_counter()
                    p2p_barrier.wait()
                    joined = time.perf_counter()
                    if active_item is not None:
                        if compact_h.shape[0] != min(140, p_len):
                            raise RuntimeError("producer/consumer boundary length mismatch")
                        send_list = _build_p2p_tensors(
                            cache_engine,
                            kv_caches,
                            block_start=2,
                            num_blocks=num_blocks,
                            state_slot=1,
                            compact_h=compact_h,
                            compact_res=compact_res,
                        )
                        bridge.transfer_tensors(send_list)
                    submitted = time.perf_counter()
                    torch.cuda.synchronize()
                    rounds.append(
                        dict(
                            req=active_item["req_idx"] if has_ready else -1,
                            slot=chosen_slot,
                            free=len(free_slots),
                            vote=local,
                            short_round=short_round,
                            offset=offset,
                            swap=swap,
                            elapsed=elapsed_s,
                            pick=picked,
                            prepared=prepared,
                            forward=forward,
                            synced=synced,
                            aligned=aligned,
                            clear=clear,
                            offered=offered,
                            joined=joined,
                            submitted=submitted,
                            done=time.perf_counter(),
                        )
                    )

                p2p_barrier.wait()
                _write_trace(HERE, point, "p", dp_rank, t_start, rounds, steps, freed)
    finally:
        bridge.close()
        userbuffer.close()


@dataclass
class _ActiveDecodeSlot:
    slot_id: int
    req_idx: int
    source: str
    prompt_len: int
    arrival_s: float
    max_tokens: int
    block_table: list[int]
    history: list[int]
    cur_last_tok: int
    cur_accepted: list[int] = field(default_factory=list)
    cur_drafts: list[int] = field(default_factory=list)
    emit_times: list[float] = field(default_factory=list)
    emit_tokens: list[int] = field(default_factory=list)


def _disagg_4d_worker(
    dp_rank: int,
    model_path: str,
    workload: list[dict[str, Any]],
    qps_list: list[float],
    root_q: mp.Queue,
    meta_q: mp.Queue,
    free_slot_q: mp.Queue,
    p2p_barrier: Any,
    handoff_ready: Any,
    prefill_all_done: Any,
    out_q: mp.Queue,
) -> None:
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "25460"
    os.environ["HCCL_IF_BASE_PORT"] = "58500"
    os.environ.setdefault("HCCL_CONNECT_TIMEOUT", "1800")
    os.environ.setdefault("HCCL_EXEC_TIMEOUT", "1800")
    os.environ["DEVICE_OFFSET"] = "4"
    os.environ["DEEPINFER_FORCE_LOAD_BALANCE"] = "0"
    os.environ["DEEPINFER_PRODUCER_ONLY_PREFILL"] = "0"
    os.environ["DEEPINFER_UB_SHARDED_EMBED"] = "1"
    os.environ["DEEPINFER_KV_ALLOW_2M_HUGEPAGE"] = "1"
    os.environ["DEEPINFER_ENABLE_TREESPARK"] = str(int(cfg.get("treespark", 1)))
    os.environ["DEEPINFER_TREESPARK_MAX_BRANCHES"] = "4"
    os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "compact"
    os.environ["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"] = "140"
    os.environ["DEEPINFER_PREFILL_STORE_EXTRA_STATE"] = "1"
    os.environ["DEEPINFER_MAX_BACKTRACKING_TOKENS"] = "1"
    os.environ.setdefault("TILELANG_CACHE_DIR", f"{os.environ.get('TILELANG_CACHE_ROOT', '/tmp')}/tilelang_cache_d{dp_rank}")
    os.environ["DEEPINFER_ENGRAM_TIERED_DDR"] = "1"
    if cfg.get("dummy") and not os.path.exists(os.environ.get("DEEPINFER_ENGRAM_SHM_PATH", "/dev/shm/deepinfer_engram_v41f.bin") + ".ready"):
        os.environ["DEEPINFER_ENGRAM_SHM_PATH"] = f"/dev/shm/deepinfer_engram_dummy_{os.getppid()}.bin"
    os.environ["DEEPINFER_ENGRAM_HOT_CACHE_RATIO"] = "0.0"
    os.environ["DEEPINFER_ENGRAM_ASYNC_OVERLAP"] = "1"
    os.environ["DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K"] = "36864"
    os.environ["DEEPINFER_USE_MULTIMODAL_POOL"] = "0"

    setup_common_env(model_name=model_path, sampler_force_topk=1024, set_override_experts=False, enable_eplb=False)
    os.environ["DEEPINFER_FORCE_LOAD_BALANCE"] = "0"

    qkv_comp = int(cfg.get("qkv_comp", 1))
    os.environ["DEEPINFER_DISABLE_V41F_FUSED_PROJ"] = "0" if qkv_comp else "1"
    os.environ["DEEPINFER_V41F_QKV_NORM_COMPENSATION"] = str(qkv_comp)
    d_slots = int(cfg.get("d_slots", 12))

    llm = create_llm(
        model_path,
        dp_rank,
        ep_size=4,
        cp_size=1,
        data_parallel_size=4,
        load_format="dummy" if cfg.get("dummy") else "auto",
        max_num_batched_tokens=2048,
        max_model_len=32768,
        max_num_seqs=d_slots,
        gpu_memory_utilization=0.96,
        lookahead_tokens=1,
        disable_log_stats=True,
    )

    import torch
    import torch.distributed as dist
    from deepinfer.disagg.hccl_bridge import (
        LingquHcclP2PBridge,
        allocate_consumer_boundary as _allocate_consumer_boundary,
        build_layer20_yoco_p2p_tensors as _build_p2p_tensors,
    )
    from deepinfer.model_executor.layers.mtp_info_pool import get_nextn_pad_token_ids
    from deepinfer.model_executor.models.v4_modules.engram import CompressedTokenizer
    from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer
    from deepinfer.model_executor.utils import Movable
    from deepinfer.sampling_params import SamplingParams
    from deepinfer.sequence import SequenceData, SequenceMetadata

    runner = llm.llm_engine.driver_worker.model_runner
    _record_projection_metadata(HERE, dp_rank, runner)
    verify_yoco(llm.llm_engine, "disagg_4d", dp_rank)
    cache_engine = llm.llm_engine.driver_worker.cache_engine
    kv_caches = cache_engine.gpu_cache
    device = cache_engine.gpu_blocks.device
    hidden_size = int(runner.model.cfg.hidden_size)
    hc_mult = int(getattr(runner.model.cfg, "hc_mult", 4))
    hc_shifted = bool(runner.model.hc_shifted)
    pad_drafts = get_nextn_pad_token_ids(runner.vocab_size)
    max_blocks_for_model = (32768 + runner.block_size - 1) // runner.block_size + 2
    avail_blocks_per_slot = (int(llm.llm_engine.cache_config.num_gpu_blocks) - 2) // (d_slots + 1)
    blocks_per_slot = min(max_blocks_for_model, avail_blocks_per_slot)
    if blocks_per_slot < 160:
        raise RuntimeError(f"Insufficient 4D KV blocks per slot: {blocks_per_slot} (d_slots={d_slots})")

    p2p_barrier.wait()
    bridge = LingquHcclP2PBridge(is_sender=False, pair_idx=dp_rank, root_q=root_q)
    try:
        with torch.inference_mode():
            dummy = torch.zeros((64,), dtype=torch.uint8, device=device)
            p2p_barrier.wait()
            bridge.transfer_tensors([dummy])
            torch.cuda.synchronize()
            assert int(dummy.sum().item()) == 64

            cache_engine.gpu_blocks[:512].zero_()
            cache_engine.gpu_states.zero_()
            torch.cuda.synchronize()

            # Warmup 140-token Consumer tail across placeholder and all warmup prompt lengths on this rank.
            my_rank_items = WARM[dp_rank::4]
            my_d_lens = [1] + [2 + x["prompt_len"] for x in my_rank_items]
            for w_len in my_d_lens:
                w_ids = np.full((w_len,), 120, dtype=np.int32)
                w_nb = (w_len + runner.block_size - 1) // runner.block_size
                w_keep = min(140, w_len)
                w_h, w_res = _allocate_consumer_boundary(w_keep, hidden_size, hc_mult, hc_shifted, device)
                w_h.zero_()
                w_seq = (
                    runner._placeholder_seq_metadata(is_prompt=True)
                    if w_len == 1
                    else SequenceMetadata(
                        request_id="warm",
                        seq_id=1,
                        is_prompt=True,
                        seq_data=SequenceData(w_ids),
                        compressed_seq_data=SequenceData(CompressedTokenizer.encode(w_ids)),
                        multi_modal_data=None,
                        sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=16),
                        block_table=list(range(2, 2 + w_nb)),
                        seqlen_q=w_len,
                        seqlen_k=w_len,
                        last_output_token=0,
                        last_accepted_token=[],
                        last_next_n_token=[],
                        mtp_info_write_slot=1,
                        state_id=1,
                    )
                )
                fm, *_ = runner._prepare_input([w_seq], None, None)
                tout = runner.model.forward_consumer_tail(kv_caches, fm.get_consumer_view(), w_h, w_res)
                tsamp = runner.execute_sample([w_seq], fm, Movable(tout), kv_caches)
                torch.cuda.synchronize()
                runner.post_process([w_seq], tsamp, True)

            dist.barrier()
            if dp_rank == 0:
                out_q.put(("d_ready", int(llm.llm_engine.cache_config.num_gpu_blocks)))

            sweep_results: list[dict[str, Any]] = []

            for point, qps in enumerate(qps_list):
                q_idx = _point_id(point)
                rounds, steps, freed = [], [], []
                if dp_rank == 0:
                    handoff_ready.value = 0
                    prefill_all_done.value = 0
                active_slots: list[_ActiveDecodeSlot] = []
                finished_records: list[dict[str, Any]] = []
                if dp_rank == 0:
                    begin_point(point)
                cmd_vec = torch.zeros((3,), dtype=torch.int64, device="cpu")

                p2p_barrier.wait()
                t_start = start_time(point, False, p2p_barrier.wait)

                while True:
                    local_active = len(active_slots)
                    act_t = torch.tensor([local_active], dtype=torch.int64, device="cpu")
                    dist.all_reduce(act_t, op=dist.ReduceOp.SUM)
                    glob_active = int(act_t[0].item())

                    if dp_rank == 0:
                        cmd_vec[0] = int(handoff_ready.value)
                        cmd_vec[1] = int(prefill_all_done.value)
                        cmd_vec[2] = glob_active
                    dist.broadcast(cmd_vec, src=0)
                    do_handoff = int(cmd_vec[0].item()) == 1
                    all_p_done = int(cmd_vec[1].item()) == 1

                    if do_handoff:
                        noticed = time.perf_counter()
                        has_real, req_idx, src_name, slot_s, isolated_ids, max_toks, arr_s, num_blks = meta_q.get(timeout=60)
                        block_base = 2 + slot_s * blocks_per_slot
                        if has_real and num_blks > blocks_per_slot:
                            raise RuntimeError(
                                f"Request {req_idx} requires {num_blks} KV blocks, exceeding per-slot limit {blocks_per_slot}"
                            )
                        if has_real and isolated_ids is not None:
                            keep_toks = min(140, int(len(isolated_ids)))
                            c_h, c_res = _allocate_consumer_boundary(keep_toks, hidden_size, hc_mult, hc_shifted, device)
                            recv_list = _build_p2p_tensors(
                                cache_engine,
                                kv_caches,
                                block_start=block_base,
                                num_blocks=num_blks,
                                state_slot=slot_s,
                                compact_h=c_h,
                                compact_res=c_res,
                            )
                        else:
                            c_h, c_res = _allocate_consumer_boundary(1, hidden_size, hc_mult, hc_shifted, device)
                            c_h.zero_()
                            if c_res.residual is not None:
                                c_res.residual.zero_()
                            if c_res.post_layer_mix is not None:
                                c_res.post_layer_mix.zero_()
                            if c_res.comb_res_mix is not None:
                                c_res.comb_res_mix.zero_()
                            if c_res.pre_layer_mix is not None:
                                c_res.pre_layer_mix.zero_()
                            recv_list = []

                        allocated = time.perf_counter()
                        p2p_barrier.wait()
                        joined = time.perf_counter()
                        if has_real:
                            bridge.transfer_tensors(recv_list)
                        submitted = time.perf_counter()
                        torch.cuda.synchronize()
                        received = time.perf_counter()
                        dist.barrier()
                        if dp_rank == 0:
                            handoff_ready.value = 0

                        cleared = time.perf_counter()
                        # Execute 140-token Layer-20..39 Consumer tail and emit the first token.
                        if has_real and isolated_ids is not None:
                            p_len = int(len(isolated_ids))
                            bt = list(range(block_base, block_base + num_blks))
                            t_seq = SequenceMetadata(
                                request_id=f"q{q_idx}_r{req_idx}",
                                seq_id=slot_s,
                                is_prompt=True,
                                seq_data=SequenceData(isolated_ids),
                                compressed_seq_data=SequenceData(CompressedTokenizer.encode(isolated_ids)),
                                multi_modal_data=None,
                                sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_toks),
                                block_table=bt,
                                seqlen_q=p_len,
                                seqlen_k=p_len,
                                last_output_token=0,
                                last_accepted_token=[],
                                last_next_n_token=[],
                                mtp_info_write_slot=slot_s,
                                state_id=slot_s,
                            )
                        else:
                            t_seq = runner._placeholder_seq_metadata(is_prompt=True)

                        f_meta, *_ = runner._prepare_input([t_seq], None, None)
                        tail_start = time.perf_counter()
                        tail_out = runner.model.forward_consumer_tail(kv_caches, f_meta.get_consumer_view(), c_h, c_res)
                        tail_samp = runner.execute_sample([t_seq], f_meta, Movable(tail_out), kv_caches)
                        torch.cuda.synchronize()
                        t_first = time.perf_counter() - t_start
                        rounds.append(
                            dict(
                                req=req_idx,
                                slot=slot_s,
                                active=local_active,
                                noticed=noticed,
                                allocated=allocated,
                                joined=joined,
                                submitted=submitted,
                                received=received,
                                cleared=cleared,
                                tail=tail_start,
                                first=t_first + t_start,
                            )
                        )
                        runner.post_process([t_seq], tail_samp, True)

                        if has_real and isolated_ids is not None:
                            first_tok = int(tail_samp.token_ids[0].item())
                            init_drafts = (
                                [int(x) for x in tail_samp.next_n_token_ids[0].tolist()]
                                if tail_samp.next_n_token_ids is not None
                                else []
                            )
                            active_slots.append(
                                _ActiveDecodeSlot(
                                    slot_id=slot_s,
                                    req_idx=req_idx,
                                    source=src_name,
                                    prompt_len=int(len(isolated_ids)),
                                    arrival_s=arr_s,
                                    max_tokens=max_toks,
                                    block_table=list(t_seq.block_table),
                                    history=list(int(x) for x in isolated_ids) + [first_tok],
                                    cur_last_tok=first_tok,
                                    cur_accepted=[],
                                    cur_drafts=init_drafts,
                                    emit_times=[t_first],
                                    emit_tokens=[first_tok],
                                )
                            )
                        continue

                    if glob_active == 0 and all_p_done:
                        break
                    if glob_active == 0:
                        time.sleep(0.001)
                        continue

                    step_start = time.perf_counter()
                    # Run one continuous-batched NPUGraph speculative decode step across active sequences.
                    if active_slots:
                        d_seqs: list[SequenceMetadata] = []
                        sum_q = 0
                        for st in active_slots:
                            has_dr = len(st.cur_drafts) > 0
                            sq = 1 + len(st.cur_drafts) if has_dr else 1
                            sk = len(st.history) - 1 + sq
                            while len(st.block_table) * runner.block_size < sk + 256:
                                if len(st.block_table) >= blocks_per_slot:
                                    raise RuntimeError(
                                        f"Request {st.req_idx} exceeded per-slot KV capacity ({blocks_per_slot} blocks)"
                                    )
                                st.block_table.append(st.block_table[-1] + 1)
                            h_arr = np.asarray(st.history, dtype=np.int32)
                            ds = SequenceMetadata(
                                request_id=f"q{q_idx}_r{st.req_idx}",
                                seq_id=st.slot_id,
                                is_prompt=False,
                                seq_data=SequenceData(h_arr),
                                compressed_seq_data=SequenceData(CompressedTokenizer.encode(h_arr)),
                                multi_modal_data=None,
                                sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=st.max_tokens),
                                block_table=st.block_table,
                                seqlen_q=sq,
                                seqlen_k=sk,
                                last_output_token=st.cur_last_tok,
                                last_accepted_token=st.cur_accepted,
                                last_next_n_token=st.cur_drafts if has_dr else pad_drafts,
                                mtp_info_write_slot=st.slot_id,
                                state_id=st.slot_id,
                            )
                            ds.mtp_info_read_slot = st.slot_id if has_dr else 0
                            d_seqs.append(ds)
                            sum_q += sq
                        is_dummy = False
                    else:
                        d_seqs = [runner._placeholder_seq_metadata(is_prompt=False)]
                        sum_q = 1
                        is_dummy = True

                    launch = time.perf_counter()
                    main_out = runner.execute_main_model(d_seqs, kv_caches, total_q=sum_q)
                    s_out = runner.execute_sample(d_seqs, main_out.input_metadata, Movable(main_out.model_output), kv_caches)
                    torch.cuda.synchronize()
                    t_emit = time.perf_counter() - t_start
                    steps.append((step_start, launch, t_emit + t_start, local_active, sum_q, main_out.graph_size))
                    runner.post_process(d_seqs, s_out, False)

                    if not is_dummy:
                        ftp = s_out.first_token_positions
                        acc_tensor = s_out.accepted_token_ids
                        has_acc_tensor = acc_tensor is not None and acc_tensor.numel() > 0
                        flat_offset = 0
                        still_active: list[_ActiveDecodeSlot] = []
                        for idx_s, st in enumerate(active_slots):
                            has_dr = len(st.cur_drafts) > 0
                            acc_ids: list[int] = []
                            if has_dr and has_acc_tensor:
                                base_off = int(ftp[idx_s].item()) if ftp is not None else flat_offset
                                for j in range(len(st.cur_drafts)):
                                    tid = int(acc_tensor[base_off + j].item())
                                    if tid != -1:
                                        acc_ids.append(tid)
                                    else:
                                        break
                            flat_offset += d_seqs[idx_s].seqlen_q
                            bonus_tok = int(s_out.token_ids[idx_s].item())

                            new_toks = acc_ids + [bonus_tok]
                            rem_needed = st.max_tokens - len(st.emit_tokens)
                            kept_new = new_toks[:rem_needed]
                            st.emit_tokens.extend(kept_new)
                            st.emit_times.extend([t_emit] * len(kept_new))

                            if len(st.emit_tokens) >= st.max_tokens:
                                ts = st.emit_times
                                ttft_ms = (ts[0] - st.arrival_s) * 1000.0
                                tpot_ms = ((ts[-1] - ts[0]) * 1000.0) / max(len(ts) - 1, 1)
                                step_itls = [(ts[k] - ts[k - 1]) * 1000.0 for k in range(1, len(ts)) if (ts[k] - ts[k - 1]) > 1e-5]
                                if not step_itls:
                                    step_itls = [tpot_ms]
                                finished_records.append(
                                    {
                                        "req_idx": st.req_idx,
                                        "source": st.source,
                                        "prompt_len": st.prompt_len,
                                        "output_len": len(st.emit_tokens),
                                        "ttft_ms": ttft_ms,
                                        "tpot_ms": tpot_ms,
                                        "p95_itl_ms": float(np.percentile(step_itls, 95)),
                                        "max_itl_ms": float(np.max(step_itls)),
                                        "tokens": list(st.emit_tokens),
                                        "emit_s": list(ts),
                                        "planned_s": st.arrival_s,
                                        "rank": dp_rank,
                                    }
                                )
                                free_slot_q.put(st.slot_id)
                                freed.append((st.slot_id, time.perf_counter(), st.req_idx))
                                mark_done(point, st.req_idx, st.arrival_s, ts)
                            else:
                                st.history.extend(new_toks)
                                st.cur_accepted = acc_ids
                                st.cur_last_tok = bonus_tok
                                st.cur_drafts = (
                                    [int(x) for x in s_out.next_n_token_ids[idx_s].tolist()]
                                    if s_out.next_n_token_ids is not None
                                    else []
                                )
                                still_active.append(st)
                        active_slots = still_active

                dist.barrier()
                wall_s = time.perf_counter() - t_start
                p2p_barrier.wait()

                _write_trace(HERE, point, "d", dp_rank, t_start, rounds, steps, freed)
                gathered: list[list[dict[str, Any]]] = [None for _ in range(4)]  # type: ignore[list-item]
                dist.all_gather_object(gathered, finished_records)
                if dp_rank == 0:
                    all_recs = [r for sub in gathered for r in sub]
                    summary = summarize_point_metrics(point, all_recs, qps, wall_s)
                    print(f"[{cfg['system']} load={qps}] {json.dumps(summary, indent=2)}", flush=True)
                    sweep_results.append(save_point(point, all_recs, summary, workload))

            if dp_rank == 0:
                out_q.put(
                    (
                        "ok",
                        {
                            "system": cfg["system"],
                            "num_gpu_blocks_4d_per_rank": int(llm.llm_engine.cache_config.num_gpu_blocks),
                            "qps_sweep": sweep_results,
                        },
                    )
                )
            dist.barrier()
    finally:
        bridge.close()
        userbuffer.close()


def _run_official_system(model_path: str, workload: list[dict[str, Any]], qps_list: list[float]) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(target=_official_8npu_worker, args=(r, model_path, workload, qps_list, out_q), daemon=False)
        for r in range(8)
    ]
    try:
        for p in procs:
            p.start()
        deadline = time.time() + 43200.0
        res = None
        while time.time() < deadline:
            try:
                tag, res = out_q.get(timeout=1.0)
                assert tag == "ok"
                break
            except queue.Empty:
                bad = [(i, p.exitcode) for i, p in enumerate(procs) if p.exitcode not in (None, 0)]
                if bad:
                    raise RuntimeError(f"Official worker(s) exited early with error: {bad}")
        if res is None:
            raise TimeoutError("Timed out waiting for official sweep")
        for p in procs:
            p.join(timeout=60)
        return res
    finally:
        for p in procs:
            if p.is_alive():
                p.kill()
        for p in procs:
            p.join()


def _run_disagg_4p4d_system(model_path: str, workload: list[dict[str, Any]], qps_list: list[float]) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    p_out_q = ctx.Queue()
    d_out_q = ctx.Queue()
    root_qs = [ctx.Queue() for _ in range(4)]
    meta_qs = [ctx.Queue() for _ in range(4)]
    free_slot_qs = [ctx.Queue() for _ in range(4)]
    p2p_barrier = ctx.Barrier(8)
    handoff_ready = ctx.Value("i", 0)
    prefill_all_done = ctx.Value("i", 0)

    p_procs = [
        ctx.Process(
            target=_disagg_4p_worker,
            args=(r, model_path, workload, qps_list, root_qs[r], meta_qs[r], free_slot_qs[r], p2p_barrier, handoff_ready, prefill_all_done, p_out_q),
            daemon=False,
        )
        for r in range(4)
    ]
    d_procs = [
        ctx.Process(
            target=_disagg_4d_worker,
            args=(r, model_path, workload, qps_list, root_qs[r], meta_qs[r], free_slot_qs[r], p2p_barrier, handoff_ready, prefill_all_done, d_out_q),
            daemon=False,
        )
        for r in range(4)
    ]
    all_procs = p_procs + d_procs
    try:
        for p in p_procs:
            p.start()

        deadline = time.time() + 43200.0
        p_blocks = None
        while time.time() < deadline:
            try:
                t_p, p_blocks = p_out_q.get(timeout=1.0)
                assert t_p == "p_llm_ready"
                print(f"[4P LLM & UB_MEM Initialized] num_gpu_blocks={p_blocks}", flush=True)
                break
            except queue.Empty:
                bad_p = [(i, p.exitcode) for i, p in enumerate(p_procs) if p.exitcode not in (None, 0)]
                if bad_p:
                    raise RuntimeError(f"4P worker(s) exited early during init: {bad_p}")
        if p_blocks is None:
            raise TimeoutError("Timed out waiting for 4P LLM init")

        for p in d_procs:
            p.start()

        p_warm_ok = False
        d_blocks = None
        res = None
        while time.time() < deadline:
            if not p_warm_ok:
                try:
                    t_pw, _ = p_out_q.get_nowait()
                    assert t_pw == "p_ready"
                    p_warm_ok = True
                    print(f"[4P Engine Warmup Ready] num_gpu_blocks={p_blocks}", flush=True)
                except queue.Empty:
                    pass
            if d_blocks is None:
                try:
                    t_d, d_blocks = d_out_q.get_nowait()
                    assert t_d == "d_ready"
                    print(f"[4D Engine Ready] num_gpu_blocks={d_blocks}", flush=True)
                except queue.Empty:
                    pass
            try:
                tag, res = d_out_q.get(timeout=1.0)
                if tag == "d_ready":
                    d_blocks = res
                    print(f"[4D Engine Ready] num_gpu_blocks={d_blocks}", flush=True)
                    res = None
                    continue
                assert tag == "ok"
                break
            except queue.Empty:
                bad = [(i, p.exitcode) for i, p in enumerate(all_procs) if p.exitcode not in (None, 0)]
                if bad:
                    raise RuntimeError(f"4P+4D worker(s) exited early with error: {bad}")
        if res is None:
            raise TimeoutError("Timed out waiting for 4P+4D sweep")
        res["num_gpu_blocks_4p_per_rank"] = p_blocks
        for p in all_procs:
            p.join(timeout=60)
        return res
    finally:
        for p in all_procs:
            if p.is_alive():
                p.kill()
        for p in all_procs:
            if p.pid is not None:
                p.join()
        if cfg.get("dummy"):
            for sfx in ("", ".ready"):
                dummy_shm = Path(f"/dev/shm/deepinfer_engram_dummy_{os.getpid()}.bin{sfx}")
                if dummy_shm.exists():
                    dummy_shm.unlink()


def _write_trace(folder: Path, point: int, side: str, rank: int, start: float, rounds, steps, freed) -> None:
    out = folder / f"trace_{point}_{side}{rank}.json"
    with out.open("w") as fp:
        json.dump({"start": start, "rounds": rounds, "steps": steps, "freed": freed}, fp)


def _record_projection_metadata(folder: Path, rank: int, runner: Any) -> None:
    import deep_gemm
    from deepinfer import envs

    layers = []
    backbone = getattr(runner.model, "model", runner.model)
    for layer in getattr(backbone, "layers", []):
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            layers.append(
                {
                    "layer": getattr(attn, "layer_idx", None),
                    "use_v41f_qkv_lora": bool(getattr(attn, "use_v41f_qkv_lora", False)),
                    "compensated_q_norm": getattr(attn, "_v41f_qkv_compensated_q_norm_weight", None) is not None,
                    "use_v41f_wv_o_proj": bool(getattr(attn, "use_v41f_wv_o_proj", False)),
                }
            )
    info = {
        "sms": deep_gemm.get_num_sms(),
        "disabled": envs.DEEPINFER_DISABLE_V41F_FUSED_PROJ,
        "qkv_norm_comp": envs.DEEPINFER_V41F_QKV_NORM_COMPENSATION,
        "graph_sizes": list(runner.cuda_graph_runner.graphs or {}),
        "layers": layers,
    }
    with (folder / f"projection_d{rank}.json").open("w") as fp:
        json.dump(info, fp, indent=2)


HERE = Path(os.environ.get("DEEPINFER_BENCH_RUN_DIR", str(Path(__file__).resolve().parent)))
WARM: list[dict[str, Any]] = []
cfg: dict[str, Any] = {}
live: Any = None
epoch: Any = None
ingress: Any = None


def _point_id(point: int) -> int:
    raw = cfg["points"][point]
    return int(raw[0] if isinstance(raw, list) else raw)


def _init_runtime_state() -> None:
    global WARM, cfg, live, epoch, ingress
    plan_path = HERE / "plan.json"
    if not plan_path.exists():
        return
    cfg = json.loads(plan_path.read_text())
    WARM = json.loads(Path(cfg["warmup_path"]).read_text())
    live_file = (HERE / "live.bin").open("r+b")
    live = mmap.mmap(live_file.fileno(), 0)
    if cfg["mode"] == "offline":
        assert time.get_clock_info("perf_counter").implementation == "clock_gettime(CLOCK_MONOTONIC)"
        ingress = ClosedLoopIngress(HERE / ADMISSIONS_FILE, cfg["num_requests_per_qps"])
    epoch_file = (HERE / "epoch.bin").open("r+b")
    epoch = mmap.mmap(epoch_file.fileno(), 0)


_init_runtime_state()


def start_time(point: int, leader: bool, barrier: Any) -> float:
    if leader:
        struct.pack_into("<d", epoch, 8 * point, time.perf_counter())
    barrier()
    t0 = struct.unpack_from("<d", epoch, 8 * point)[0]
    assert 0 < t0 <= time.perf_counter()
    return t0


def arrivals_for(point: int, n: int) -> list[float]:
    if cfg["mode"] == "offline":
        return [float("inf")] * n
    return generate_poisson_arrivals(
        n,
        cfg["qps_list"][point],
        q_idx=_point_id(point),
        seed=cfg["seed_override"][point],
    )


def summarize_point_metrics(point: int, records: list[dict[str, Any]], qps: float, elapsed: float) -> dict[str, Any]:
    end = max(r["emit_s"][-1] for r in records)
    assert 0 < end <= elapsed + 0.01
    result = summarize_slo_metrics(records, qps=qps, wall_elapsed_s=end)
    speeds = [(len(r["tokens"]) - 1) / max(r["emit_s"][-1] - r["emit_s"][0], 1e-6) for r in records]
    p50 = statistics.median(speeds)
    nin = sum(r["prompt_len"] for r in records)
    nout = sum(r["output_len"] for r in records)
    result.update(
        point=point,
        mode=cfg["mode"],
        batch_cap=qps if cfg["mode"] == "offline" else None,
        barrier_s=elapsed,
        input_tokens=nin,
        output_tokens=nout,
        decode_p50=p50,
        decode_ge55=sum(v >= 55 for v in speeds),
        sla55=p50 >= 55,
        input_per_npu=nin / (8 * end),
        output_per_npu=nout / (8 * end),
        payload_per_npu=(nin - 2 * len(records)) / (8 * end),
    )
    if cfg["mode"] == "offline":
        result.update(
            dual_sla=(
                p50 >= 55
                and result["sharegpt_ttft_p90_ms"] <= 2000
                and result["longbench_ttft_p90_ms"] <= 4000
            ),
            mean_inflight=sum(r["emit_s"][-1] - r["planned_s"] for r in records) / end,
            mean_streams=sum(r["emit_s"][-1] - r["emit_s"][0] for r in records) / end,
        )
    return result


def verify_yoco(engine: Any, mode: str, rank: int) -> None:
    import sys
    from deepinfer import envs

    runner = engine.driver_worker.model_runner
    keep = envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS
    if keep != 140 or runner.yoco_prefill_truncation_mode != "compact":
        raise RuntimeError("Incorrect live YoCo setting")
    if runner.window_size + envs.DEEPINFER_MAX_BACKTRACKING_TOKENS > keep:
        raise RuntimeError("Insufficient YoCo history")

    paths = {
        k: str(Path(sys.modules[k].__file__).resolve())
        for k in ("deepinfer", "deepinfer._C", "deep_gemm", "deep_ep", "flash_mla")
        if k in sys.modules and getattr(sys.modules[k], "__file__", None)
    }
    if cfg["label"] == "official_baseline":
        root = Path(cfg["repo_root"])
        assert len(paths) == 5 and all(Path(p).is_relative_to(root) for p in paths.values()), paths
    scheduler = None
    if mode == "colocated":
        scheduler = [
            envs.DEEPINFER_PREFILL_ATTEMPT_INTERVAL,
            envs.DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL,
            int(envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING),
        ]
        assert scheduler == [70, 100, 1], scheduler

    ident = os.getpid()
    (HERE / f"runtime_{ident}.json").write_text(
        json.dumps(
            dict(
                rank=rank,
                mode=mode,
                paths=paths,
                scheduler=scheduler,
                keep=keep,
                window=runner.window_size,
                yoco=runner.yoco_prefill_truncation_mode,
            )
        )
    )
    print(f"[YoCo check] mode={mode} rank={rank} window={runner.window_size} keep={keep}", flush=True)


def live_pos(qidx: int, slot: int) -> int:
    return LIVE_BYTES * ((cfg["num_requests_per_qps"] + 1) * qidx + slot)


def begin_point(qidx: int) -> None:
    pos = live_pos(qidx, 0)
    struct.pack_into("<d", live, pos, time.time())
    live[pos + 24] = 1


def mark_done(qidx: int, rid: int, planned: float, ts: list[float]) -> None:
    if cfg["mode"] == "offline":
        (origin,) = struct.unpack_from("<d", epoch, 8 * qidx)
        ingress.complete(qidx, rid, ts[-1], origin)
    pos = live_pos(qidx, rid + 1)
    struct.pack_into("<ddd", live, pos, planned, ts[0], ts[-1])
    live[pos + 24] = 1


def save_point(point_id: int, records: list[dict[str, Any]], summary: dict[str, Any], workload: list[dict[str, Any]]) -> dict[str, Any]:
    records = sorted(records, key=lambda r: r["req_idx"])
    if [r["req_idx"] for r in records] != list(range(len(workload))):
        raise RuntimeError("Incomplete request IDs")
    arrivals = ingress.result(point_id) if cfg["mode"] == "offline" else arrivals_for(point_id, len(workload))
    ranks = 4 if cfg["label"] == "disagg_4p4d" else 8
    default_out_toks = int(cfg["output_tokens_per_request"])
    for rec, x, arrival in zip(records, workload, arrivals):
        exp_out = int(x.get("max_tokens", default_out_toks))
        if (
            rec["rank"] != x["req_idx"] % ranks
            or abs(rec["planned_s"] - arrival) > 1e-6
            or len(rec["tokens"]) != exp_out
            or len(rec["emit_s"]) != exp_out
            or rec["prompt_len"] != x["prompt_len"] + 2
            or rec["source"] != x["source"]
        ):
            raise RuntimeError("Mismatched inputs or incomplete generation")
    point = HERE / f"{BENCH}_{point_id}_qps{summary['target_qps']}.json"
    tmp = point.with_suffix(".partial")
    with tmp.open("x") as f:
        json.dump(dict(system=cfg["system"], summary=summary, records=records), f)
    tmp.rename(point)
    brief = HERE / f"point_{point_id}.summary.json"
    tmp = brief.with_suffix(".partial")
    with tmp.open("x") as f:
        json.dump(summary, f)
    tmp.rename(brief)
    return summary


if __name__ == "__main__":
    prompts = json.loads(Path(cfg["workload_path"]).read_text())[: cfg["num_requests_per_qps"]]
    model = resolve_model_path(os.environ["DEEPINFER_HF_MODEL_DIR"])
    if cfg["label"] == "disagg_4p4d":
        result = _run_disagg_4p4d_system(model, prompts, cfg["qps_list"])
    else:
        result = _run_official_system(model, prompts, cfg["qps_list"])
    name = cfg["system"]
    sweep = result["qps_sweep"]
    if result["system"] != name or [s["target_qps"] for s in sweep] != cfg["qps_list"]:
        raise RuntimeError("System or sweep mismatch")
    report = {
        k: cfg[k]
        for k in (
            "qps_list",
            "num_requests_per_qps",
            "mean_prompt_tokens",
            "output_tokens_per_request",
            "datasets",
            "test_sha256",
            "warm_sha256",
        )
    }
    report.update(systems={name: result}, points=cfg["points"])
    with (HERE / f"{BENCH}.json").open("x") as f:
        json.dump(report, f, indent=2)
