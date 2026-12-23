"""Unified B200 Benchmark Worker: Official 8-GPU Colocated vs 4P+4D NVLink 5.0 Disaggregation."""
from __future__ import annotations

import gc
import json
import mmap
import multiprocessing as mp
import os
import queue
import struct
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(os.environ["DEEPINFER_BENCH_RUN_DIR"]).resolve()
cfg = json.loads((HERE / "plan.json").read_text())
REPO_ROOT = Path(cfg["repo_root"]).resolve()
OPT_ROOT = Path(__file__).resolve().parent.parent

# Ensure the selected repository (baseline or disaggregated checkout) takes precedence on sys.path.
for _p in (str(REPO_ROOT / "examples"), str(REPO_ROOT)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from _config import create_llm, resolve_model_path, setup_common_env

# Load pure-Python scheduler utilities directly without polluting the active deepinfer package for baseline runs.
import importlib.util

def _load_opt_module(rel_path: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, OPT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_sched_mod = _load_opt_module("deepinfer/disagg/adaptive_scheduler.py", "_b200_adaptive_scheduler")
ADMISSIONS_FILE = _sched_mod.ADMISSIONS_FILE
ClosedLoopIngress = _sched_mod.ClosedLoopIngress
plan_global_round = _sched_mod.plan_global_round

DEFAULT_ARRIVAL_SEED_BASE = 20261210  # Deterministic seed base for reproducible Poisson arrivals.

WARM = json.loads(Path(cfg["warmup_path"]).read_text())
BENCH = "b200_bench"
LIVE_BYTES = int(cfg.get("live_record_bytes", 25))
_live_fp = (HERE / "live.bin").open("r+b")
_epoch_fp = (HERE / "epoch.bin").open("r+b")
live = mmap.mmap(_live_fp.fileno(), 0)
epoch = mmap.mmap(_epoch_fp.fileno(), 0)
ingress = ClosedLoopIngress(HERE / ADMISSIONS_FILE, cfg["num_requests_per_qps"]) if cfg["mode"] == "offline" else None


def generate_poisson_arrivals(num_requests: int, qps: float, seed: int | None = None, q_idx: int = 0) -> list[float]:
    if seed is None:
        seed = (DEFAULT_ARRIVAL_SEED_BASE + q_idx) if qps < 4.0 else (DEFAULT_ARRIVAL_SEED_BASE + int(round(qps * 100)))
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / qps, size=num_requests)
    arrivals = np.cumsum(gaps)
    arrivals -= arrivals[0]
    return [float(x) for x in arrivals]


def _point_q_idx(point: int) -> int:
    entry = cfg["points"][point]
    return int(entry[0]) if isinstance(entry, (list, tuple)) else int(entry)


def arrivals_for(point: int, n: int) -> list[float]:
    if cfg["mode"] == "offline":
        return [1e18] * n
    qps = cfg["qps_list"][point]
    q_idx = _point_q_idx(point)
    seed = cfg["seed_override"][point]
    return generate_poisson_arrivals(n, qps, seed=seed, q_idx=q_idx)


def _now_mono() -> float:
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def start_time(point: int, is_master: bool, barrier_fn) -> float:
    barrier_fn()
    if is_master:
        struct.pack_into("<d", epoch, 8 * point, _now_mono())
    barrier_fn()
    (t0,) = struct.unpack_from("<d", epoch, 8 * point)
    return t0


def live_pos(qidx: int, slot: int) -> int:
    return LIVE_BYTES * ((cfg["num_requests_per_qps"] + 1) * qidx + slot)


def begin_point(qidx: int) -> None:
    pos = live_pos(qidx, 0)
    struct.pack_into("<d", live, pos, time.time())
    live[pos + 24] = 1


def mark_done(qidx: int, rid: int, planned: float, ts: list[float]) -> None:
    if cfg["mode"] == "offline" and ingress is not None:
        (origin,) = struct.unpack_from("<d", epoch, 8 * qidx)
        ingress.complete(qidx, rid, ts[-1], origin)
    pos = live_pos(qidx, rid + 1)
    struct.pack_into("<ddd", live, pos, planned, ts[0], ts[-1])
    live[pos + 24] = 1


def summarize_slo_metrics(records: list[dict[str, Any]], qps: float, wall_elapsed_s: float) -> dict[str, Any]:
    records_sorted = sorted(records, key=lambda r: r["req_idx"])
    ttfts_ms = [r["ttft_ms"] for r in records_sorted]
    tpots_ms = [r["tpot_ms"] for r in records_sorted]
    p95_itls_ms = [r["p95_itl_ms"] for r in records_sorted]
    max_itls_ms = [r["max_itl_ms"] for r in records_sorted]
    total_in_toks = sum(r["prompt_len"] for r in records_sorted)
    total_out_toks = sum(r["output_len"] for r in records_sorted)

    strict_pass = 0
    avg_pass = 0
    short_ttfts, long_ttfts, short_max_itls = [], [], []
    ttft_fail_short = ttft_fail_long = tpot_fail = itl_fail = 0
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


def summarize_point(point: int, records: list[dict[str, Any]], qps: float, barrier_s: float) -> dict[str, Any]:
    end = max(r["emit_s"][-1] for r in records)
    result = summarize_slo_metrics(records, qps, end)
    speeds = [
        (r["output_len"] - 1) / max(r["emit_s"][-1] - r["emit_s"][0], 1e-6)
        for r in records
    ]
    decode_p50 = float(np.percentile(speeds, 50))
    decode_p10 = float(np.percentile(speeds, 10))
    e2e_ms = [(r["emit_s"][-1] - r["planned_s"]) * 1000.0 for r in records]
    result.update(
        barrier_s=barrier_s,
        decode_p50=decode_p50,
        decode_p10=decode_p10,
        e2e_p50_ms=float(np.percentile(e2e_ms, 50)),
        e2e_p90_ms=float(np.percentile(e2e_ms, 90)),
        input_per_gpu=result["achieved_in_tok_s"] / 8.0,
        output_per_gpu=result["achieved_out_tok_s"] / 8.0,
        dual_sla_100=bool(
            decode_p50 >= 100.0
            and result["sharegpt_ttft_p90_ms"] <= 2000.0
            and result["longbench_ttft_p90_ms"] <= 4000.0
        ),
        mean_inflight=sum(r["emit_s"][-1] - r["planned_s"] for r in records) / max(end, 1e-6),
        mean_streams=sum(r["emit_s"][-1] - r["emit_s"][0] for r in records) / max(end, 1e-6),
    )
    return result


def verify_runtime(engine, mode: str, rank: int) -> None:
    from deepinfer import envs

    runner = engine.driver_worker.model_runner
    keep = envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS
    if keep != 140 or runner.yoco_prefill_truncation_mode != "compact":
        raise RuntimeError(f"Incorrect live YoCo setting: keep={keep}, mode={runner.yoco_prefill_truncation_mode}")
    if runner.window_size + envs.DEEPINFER_MAX_BACKTRACKING_TOKENS > keep:
        raise RuntimeError("Insufficient YoCo history")
    paths = {
        k: str(Path(sys.modules[k].__file__).resolve())
        for k in ("deepinfer", "deepinfer._C", "deep_gemm", "deep_ep", "flash_mla")
        if k in sys.modules
    }
    if cfg["label"] in ("O", "baseline"):
        assert Path(paths["deepinfer"]).is_relative_to(REPO_ROOT), f"Official baseline imported wrong deepinfer: {paths}"
        assert Path(paths["deepinfer._C"]).is_relative_to(REPO_ROOT), f"Official baseline imported wrong _C: {paths}"

    layers = runner.model.model.layers
    qkv_fused = sum(1 for l in layers if getattr(l.self_attn, "use_v41f_qkv_lora", False))
    wvo_fused = sum(1 for l in layers if getattr(l.self_attn, "use_v41f_wv_o_proj", False))
    scheduler = None
    if mode == "colocated":
        scheduler = [
            envs.DEEPINFER_PREFILL_ATTEMPT_INTERVAL,
            envs.DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL,
            int(envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING),
        ]
    ident = os.getpid()
    info = dict(
        rank=rank,
        mode=mode,
        repo=str(REPO_ROOT),
        paths=paths,
        scheduler=scheduler,
        keep=keep,
        window=runner.window_size,
        yoco=runner.yoco_prefill_truncation_mode,
        num_layers=len(layers),
        qkv_fused=qkv_fused,
        wvo_fused=wvo_fused,
        engram_gpu=bool(envs.DEEPINFER_ENGRAM_FORCE_GPU_STORAGE),
        engram_nvlink=bool(getattr(envs, "DEEPINFER_ENGRAM_NVLINK_DIRECT", False)),
        engram_pcie_host=bool(getattr(envs, "DEEPINFER_ENGRAM_PCIE_HOST", False)),
        fix_empty_decode_step=bool(os.environ.get("DEEPINFER_FIX_EMPTY_DECODE_STEP", "0") == "1"),
        max_consecutive_prefills=int(os.environ.get("DEEPINFER_MAX_CONSECUTIVE_PREFILLS", "0")),
        gc_interval_step=int(getattr(envs, "DEEPINFER_GC_INTERVAL_STEP", 1000)),
        zero_overhead_scheduling=bool(getattr(envs, "DEEPINFER_ZERO_OVERHEAD_SCHEDULING", False)),
        d_zos=bool(cfg.get("d_zos", 0)),
        max_num_batched_tokens=int(engine.scheduler_config.max_num_batched_tokens),
        num_gpu_blocks=int(engine.cache_config.num_gpu_blocks),
    )
    (HERE / f"runtime_{mode}_{rank}_{ident}.json").write_text(json.dumps(info, indent=2))
    if rank == 0:
        print(
            f"[RuntimeCheck] mode={mode} rank={rank} layers={len(layers)} qkv_fused={qkv_fused} "
            f"wvo_fused={wvo_fused} engram_gpu={info["engram_gpu"]} blocks={info["num_gpu_blocks"]} sched={scheduler}",
            flush=True,
        )


def save_point(point_id: int, q_idx: int, records: list[dict[str, Any]], summary: dict[str, Any], workload: list[dict[str, Any]]) -> dict[str, Any]:
    records = sorted(records, key=lambda r: r["req_idx"])
    if [r["req_idx"] for r in records] != list(range(len(workload))):
        raise RuntimeError(f"Incomplete request IDs: got {len(records)} vs {len(workload)}")
    arrivals = ingress.result(point_id) if cfg["mode"] == "offline" else arrivals_for(point_id, len(workload))
    ranks = 4 if cfg["case"] == "disagg_4p4d_yoco140" else 8
    allow_any_rank = cfg["case"] == "disagg_4p4d_yoco140"
    for rec, x, arrival in zip(records, workload, arrivals):
        bad_rank = not (0 <= rec["rank"] < ranks) if allow_any_rank else (rec["rank"] != x["req_idx"] % ranks)
        if (
            bad_rank
            or abs(rec["planned_s"] - arrival) > 1e-5
            or len(rec["tokens"]) != cfg["output_tokens_per_request"]
            or len(rec["emit_s"]) != cfg["output_tokens_per_request"]
            or rec["prompt_len"] != x["prompt_len"] + 2
            or rec["source"] != x["source"]
        ):
            raise RuntimeError(f"Mismatched record for req {x["req_idx"]}: {rec["rank"]=}, {len(rec["tokens"])=}")
    point_path = HERE / f"{BENCH}_{point_id}_qps{summary["target_qps"]}.json"
    tmp = point_path.with_suffix(".partial")
    with tmp.open("w") as f:
        json.dump(dict(system=cfg["system"], summary=summary, records=records), f)
    tmp.rename(point_path)
    brief = HERE / f"point_{point_id}.summary.json"
    tmp_b = brief.with_suffix(".partial")
    with tmp_b.open("w") as f:
        json.dump(summary, f, indent=2)
    tmp_b.rename(brief)
    return summary


# ==================== 8-GPU COLOCATED BASELINE WORKER ====================


def _colocated_8gpu_worker(
    dp_rank: int,
    model_path: str,
    workload: list[dict[str, Any]],
    qps_list: list[float],
    out_q: mp.Queue,
) -> None:
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = os.environ.get("BENCH_COLOCATED_MASTER_PORT", "25280")
    os.environ["DEVICE_OFFSET"] = "0"

    os.environ["DEEPINFER_FORCE_LOAD_BALANCE"] = "0"
    os.environ["DEEPINFER_USE_MULTIMODAL_POOL"] = "0"
    os.environ["DEEPINFER_GC_INTERVAL_STEP"] = str(int(cfg.get("gc_interval_step", 1000000)))
    os.environ["DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K"] = "65536"
    os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "compact"
    os.environ["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"] = "140"
    os.environ["DEEPINFER_PREFILL_STORE_EXTRA_STATE"] = "1"
    os.environ["DEEPINFER_MAX_BACKTRACKING_TOKENS"] = "1"

    # Colocated baseline: ZOS=1, Host-DDR Engram over 8x PCIe Gen5 x16, and empty-decode fix.
    baseline_pcie_engram = cfg.get("baseline_pcie_engram", cfg.get("o_pcie_engram", 1))
    baseline_fix_empty = cfg.get("baseline_fix_empty_decode", cfg.get("o_fix_empty_decode", 1))
    baseline_max_consec = int(cfg.get("baseline_max_consec_prefills", cfg.get("o_max_consec_prefills", 1)))
    baseline_prefill_iv = cfg.get("baseline_prefill_interval", cfg.get("o_prefill_interval"))
    baseline_prefill_any_iv = cfg.get("baseline_prefill_any_interval", cfg.get("o_prefill_any_interval"))
    baseline_max_batched = int(cfg.get("baseline_max_batched_tokens", cfg.get("o_max_batched_tokens", 16384)))

    os.environ["DEEPINFER_ZERO_OVERHEAD_SCHEDULING"] = "1"
    os.environ["DEEPINFER_ENGRAM_FORCE_GPU_STORAGE"] = "0"
    os.environ["DEEPINFER_ENGRAM_PCIE_HOST"] = str(baseline_pcie_engram)
    os.environ["DEEPINFER_FIX_EMPTY_DECODE_STEP"] = str(baseline_fix_empty)
    if baseline_max_consec > 0:
        os.environ["DEEPINFER_MAX_CONSECUTIVE_PREFILLS"] = str(baseline_max_consec)
    if baseline_prefill_iv is not None:
        os.environ["DEEPINFER_PREFILL_ATTEMPT_INTERVAL"] = str(int(baseline_prefill_iv))
    if baseline_prefill_any_iv is not None:
        os.environ["DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL"] = str(int(baseline_prefill_any_iv))

    setup_common_env(model_name=model_path, sampler_force_topk=1024, set_override_experts=False, enable_eplb=False)
    os.environ["DEEPINFER_FORCE_LOAD_BALANCE"] = "0"

    llm = create_llm(
        model_path,
        dp_rank,
        ep_size=8,
        cp_size=1,
        data_parallel_size=8,
        load_format="dummy" if cfg["dummy"] else "auto",
        max_num_seqs=cfg["engine_bs"],
        max_num_batched_tokens=baseline_max_batched,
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
    verify_runtime(engine, "colocated", dp_rank)

    # Warmup 32 prompts (4 per rank)
    my_all = WARM[dp_rank::8]
    for w_item in my_all:
        _ = llm.generate(
            prompt_token_ids=[[900, 1900 + w_item["req_idx"]] + w_item["prompt_token_ids"]],
            sampling_params=[SamplingParams(temperature=0.0, top_p=1.0, max_tokens=8, ignore_eos=True)],
            use_tqdm=False,
        )
    _ = llm.generate(
        prompt_token_ids=[[901, 1950 + x["req_idx"]] + x["prompt_token_ids"] for x in my_all],
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0, max_tokens=12, ignore_eos=True) for _ in my_all],
        use_tqdm=False,
    )
    # Pre-warm DeepGEMM M-shape JIT buckets up to 16384 and high-concurrency decode batches.
    warm_buckets = [256, 512, 768, 1024, 1536, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 10240, 12288, 14848, 15360, 16384]
    for b_idx, bucket_len in enumerate(warm_buckets):
        _ = llm.generate(
            prompt_token_ids=[[910 + b_idx, 1980 + dp_rank] + [120] * (bucket_len - 2)],
            sampling_params=[SamplingParams(temperature=0.0, top_p=1.0, max_tokens=2, ignore_eos=True)],
            use_tqdm=False,
        )
    # Multi-request high-concurrency packed prefill & decode warmup (covers packed M up to max_num_batched_tokens & decode bs up to engine_bs)
    _hi_bs = min(int(cfg["engine_bs"]), 32)
    _hi_plen = max(256, min(1024, baseline_max_batched // max(_hi_bs // 2, 1)))
    _ = llm.generate(
        prompt_token_ids=[[940, 2100 + dp_rank * 64 + j] + [120] * (_hi_plen - 2) for j in range(_hi_bs)],
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0, max_tokens=16, ignore_eos=True) for _ in range(_hi_bs)],
        use_tqdm=False,
    )
    torch.cuda.synchronize()
    dist.barrier()

    sweep_results: list[dict[str, Any]] = []
    for point, qps in enumerate(qps_list):
        q_idx = _point_q_idx(point)
        arrivals = arrivals_for(point, len(workload))
        my_queue = [(arrivals[i], workload[i]) for i in range(len(workload)) if (i % 8) == dp_rank]
        my_cursor = 0
        req_meta: dict[str, dict[str, Any]] = {}
        emit_times: dict[str, list[float]] = {}
        emit_tokens: dict[str, list[int]] = {}

        if dp_rank == 0:
            begin_point(point)
        sync_vec = torch.zeros((2,), dtype=torch.int64, device="cpu")
        gc.collect()
        t_start = start_time(point, dp_rank == 0, dist.barrier)

        while True:
            if dp_rank == 0:
                sync_vec[0] = int((_now_mono() - t_start) * 1e6)
            dist.broadcast(sync_vec, src=0)
            elapsed_s = float(sync_vec[0].item()) / 1e6

            if cfg["mode"] == "offline" and ingress is not None:
                ingress.refresh(point, my_queue, dp_rank, 8)
            while my_cursor < len(my_queue) and my_queue[my_cursor][0] <= elapsed_s:
                arr_s, item = my_queue[my_cursor]
                my_cursor += 1
                rid = f"q{q_idx}_r{item["req_idx"]}"
                isolated_ids = np.asarray(
                    [1000 + q_idx, 2000 + item["req_idx"]] + item["prompt_token_ids"],
                    dtype=np.int32,
                )
                sp = SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=cfg["output_tokens_per_request"],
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
                time.sleep(0.001)
                continue

            step_outputs = engine.step()
            t_emit = _now_mono() - t_start
            for raw_out in step_outputs:
                cloned = RequestOutput.clone(raw_out)
                rid = cloned.request_id
                if rid in emit_times:
                    emit_times[rid].append(t_emit)
                    emit_tokens[rid].append(int(cloned.token_id))
                    if len(emit_times[rid]) == cfg["output_tokens_per_request"]:
                        m = req_meta[rid]
                        mark_done(point, m["req_idx"], m["arrival_s"], emit_times[rid])

        dist.barrier()
        wall_s = _now_mono() - t_start

        local_records: list[dict[str, Any]] = []
        for rid, meta in req_meta.items():
            ts = emit_times[rid]
            tids = emit_tokens[rid]
            assert len(ts) >= 1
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
            summary = summarize_point(point, all_recs, qps, wall_s)
            print(f"[{cfg["system"]} pt={qps}] {json.dumps(summary, indent=2)}", flush=True)
            sweep_results.append(save_point(point, q_idx, all_recs, summary, workload))

    if dp_rank == 0:
        out_q.put(
            (
                "ok",
                {
                    "system": cfg["system"],
                    "num_gpu_blocks_per_rank": int(engine.cache_config.num_gpu_blocks),
                    "qps_sweep": sweep_results,
                },
            )
        )
    dist.barrier()
    llm.close()


# ==================== 4P+4D NVLINK 5.0 DISAGGREGATED WORKERS ====================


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
    os.environ["MASTER_PORT"] = os.environ.get("BENCH_4P_MASTER_PORT", "25410")
    os.environ["DEVICE_OFFSET"] = "0"

    os.environ["DEEPINFER_FORCE_LOAD_BALANCE"] = "0"
    os.environ["DEEPINFER_PRODUCER_ONLY_PREFILL"] = "1"
    os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "compact"
    os.environ["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"] = "140"
    os.environ["DEEPINFER_PREFILL_STORE_EXTRA_STATE"] = "1"
    os.environ["DEEPINFER_MAX_BACKTRACKING_TOKENS"] = "1"
    os.environ["DEEPINFER_ENGRAM_FORCE_GPU_STORAGE"] = str(cfg["engram_gpu"])
    os.environ["DEEPINFER_ENGRAM_NVLINK_DIRECT"] = str(cfg.get("engram_nvlink", 0))
    os.environ["DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K"] = "65536"
    os.environ["DEEPINFER_USE_MULTIMODAL_POOL"] = "0"
    os.environ["DEEPINFER_GC_INTERVAL_STEP"] = str(int(cfg.get("gc_interval_step", 1000000)))

    setup_common_env(model_name=model_path, sampler_force_topk=1024, set_override_experts=False, enable_eplb=False)
    os.environ["DEEPINFER_FORCE_LOAD_BALANCE"] = "0"
    from deepinfer.engine.engine_type import EngineType

    pack_max_seqs = int(cfg["pack_max_seqs"])
    pack_min_budget = int(cfg["pack_min_budget"])

    llm = create_llm(
        model_path,
        dp_rank,
        ep_size=4,
        cp_size=1,
        data_parallel_size=4,
        engine_type=EngineType.PROMPT,
        load_format="dummy" if cfg["dummy"] else "auto",
        max_num_batched_tokens=16384,
        max_model_len=32768,
        max_num_seqs=max(8, pack_max_seqs + 2),
        gpu_memory_utilization=0.85,
        disable_log_stats=True,
    )

    import torch
    import torch.distributed as dist
    from deepinfer.disagg.nvlink_ipc_bridge import NvlinkAsyncIpcSender
    from deepinfer.model_executor.models.v4_modules.engram import CompressedTokenizer
    from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer
    from deepinfer.sampling_params import SamplingParams
    from deepinfer.sequence import SequenceData, SequenceMetadata

    runner = llm.llm_engine.driver_worker.model_runner
    verify_runtime(llm.llm_engine, "disagg_4p", dp_rank)
    cache_engine = llm.llm_engine.driver_worker.cache_engine
    kv_caches = cache_engine.gpu_cache

    dist.barrier()
    if dp_rank == 0:
        out_q.put(("p_llm_ready", int(llm.llm_engine.cache_config.num_gpu_blocks)))

    bridge = NvlinkAsyncIpcSender(pair_idx=dp_rank, root_q=root_q, local_device=cache_engine.gpu_blocks.device)
    try:
        with torch.inference_mode():
            dummy = torch.ones((64,), dtype=torch.uint8, device=cache_engine.gpu_blocks.device)
            with torch.cuda.stream(bridge.copy_stream):
                bridge.rem_kv_stage.view(-1)[:64].copy_(dummy, non_blocking=True)
            bridge.copy_stream.synchronize()
            p2p_barrier.wait()

            cache_engine.gpu_blocks[:1024].zero_()
            cache_engine.gpu_states.zero_()
            torch.cuda.synchronize()

            p_dummy = runner._placeholder_seq_metadata(is_prompt=True)
            in_d, *_ = runner._prepare_input([p_dummy], None, None)
            _ = runner.model.model.forward_producer_prefill(kv_caches, in_d)
            torch.cuda.synchronize()

            # Warmup single prompts + packed multi-short prompt batch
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

            # Pre-warm representative M-buckets so DeepGEMM JIT cache never stalls timed runs
            for bucket_len in [256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 14848]:
                b_ids = np.full((bucket_len,), 120, dtype=np.int32)
                b_nb = (bucket_len + runner.block_size - 1) // runner.block_size
                b_seq = SequenceMetadata(
                    request_id=f"warm_jit_{bucket_len}", seq_id=1, is_prompt=True,
                    seq_data=SequenceData(b_ids), compressed_seq_data=SequenceData(CompressedTokenizer.encode(b_ids)),
                    multi_modal_data=None, sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=16),
                    block_table=list(range(2, 2 + b_nb)), seqlen_q=bucket_len, seqlen_k=bucket_len,
                    last_output_token=0, last_accepted_token=[], last_next_n_token=[],
                    mtp_info_write_slot=1, state_id=1,
                )
                in_b, *_ = runner._prepare_input([b_seq], None, None)
                _ = runner.model.model.forward_producer_prefill(kv_caches, in_b)
                torch.cuda.synchronize()

            # Warmup multi-short batch of 2 sequences
            short_warm = [x for x in warm_items if x["prompt_len"] <= 4096][:2]
            if len(short_warm) >= 2:
                b_seqs = []
                blk_cur = 2
                for j, w_item in enumerate(short_warm):
                    w_ids = np.asarray([951, 1950 + w_item["req_idx"]] + w_item["prompt_token_ids"], dtype=np.int32)
                    w_len = int(len(w_ids))
                    w_nb = (w_len + runner.block_size - 1) // runner.block_size
                    b_seqs.append(
                        SequenceMetadata(
                            request_id=f"warm_pack_{j}",
                            seq_id=j + 1,
                            is_prompt=True,
                            seq_data=SequenceData(w_ids),
                            compressed_seq_data=SequenceData(CompressedTokenizer.encode(w_ids)),
                            multi_modal_data=None,
                            sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=16),
                            block_table=list(range(blk_cur, blk_cur + w_nb)),
                            seqlen_q=w_len,
                            seqlen_k=w_len,
                            last_output_token=0,
                            last_accepted_token=[],
                            last_next_n_token=[],
                            mtp_info_write_slot=j + 1,
                            state_id=j + 1,
                        )
                    )
                    blk_cur += w_nb
                in_m, *_ = runner._prepare_input(b_seqs, None, None)
                _ = runner.model.model.forward_producer_prefill(kv_caches, in_m)
                torch.cuda.synchronize()

            dist.barrier()
            if dp_rank == 0:
                out_q.put(("p_ready", int(llm.llm_engine.cache_config.num_gpu_blocks)))

            d_slots = int(cfg["d_slots"])
            for point, qps in enumerate(qps_list):
                q_idx = _point_q_idx(point)
                bypass: dict[int, int] = {}
                arrivals = arrivals_for(point, len(workload))
                global_queue = [(arrivals[i], workload[i]) for i in range(len(workload))] if dp_rank == 0 else []
                dispatched = [False] * len(workload) if dp_rank == 0 else []
                head_ptr = 0
                remaining_total = len(workload)
                stride_r = 1 + 2 * pack_max_seqs
                sched_buf = torch.zeros((1 + 4 * stride_r,), dtype=torch.int64, device="cpu")
                free_slots: list[int] = list(range(1, d_slots + 1))
                while True:
                    try:
                        _ = free_slot_q.get_nowait()
                    except queue.Empty:
                        break

                p2p_barrier.wait()
                t_start = start_time(point, dp_rank == 0, p2p_barrier.wait)
                _prof_on = os.environ.get("DEEPINFER_PROFILE_4P4D", "0") == "1"
                _p_prof = {
                    "rounds": 0,
                    "seqs": 0,
                    "toks": 0,
                    "max_toks_sum": 0,
                    "prep_s": 0.0,
                    "fwd_s": 0.0,
                    "p2p_s": 0.0,
                    "idle_s": 0.0,
                }

                while True:
                    while True:
                        try:
                            freed_s = free_slot_q.get_nowait()
                            free_slots.append(int(freed_s))
                        except queue.Empty:
                            break

                    fc_vec = torch.zeros((4,), dtype=torch.int64, device="cpu")
                    fc_vec[dp_rank] = len(free_slots)
                    dist.all_reduce(fc_vec, op=dist.ReduceOp.SUM)
                    if dp_rank == 0:
                        elapsed_s = _now_mono() - t_start
                        if cfg["mode"] == "offline" and ingress is not None:
                            ingress.refresh(point, global_queue, 0, 1)
                        if remaining_total == 0:
                            sched_buf[0] = -1
                        else:
                            assigned, head_ptr = plan_global_round(
                                global_queue,
                                dispatched,
                                head_ptr,
                                elapsed_s,
                                fc_vec.tolist(),
                                bypass,
                                pack_max_seqs,
                                pack_min_budget,
                            )
                            total_picked = sum(len(x) for x in assigned)
                            if total_picked == 0:
                                sched_buf[0] = 0
                            else:
                                remaining_total -= total_picked
                                sched_buf[0] = 1
                                for r_idx in range(4):
                                    base_off = 1 + r_idx * stride_r
                                    r_items = assigned[r_idx]
                                    sched_buf[base_off] = len(r_items)
                                    for k_j, (rq_i, rq_arr) in enumerate(r_items):
                                        sched_buf[base_off + 1 + 2 * k_j] = int(rq_i)
                                        sched_buf[base_off + 2 + 2 * k_j] = int(round(rq_arr * 1e9))
                    dist.broadcast(sched_buf, src=0)
                    cmd_g = int(sched_buf[0].item())
                    if cmd_g == -1:
                        if dp_rank == 0:
                            prefill_all_done.value = 1
                        break
                    if cmd_g == 0:
                        _ti0 = time.perf_counter()
                        time.sleep(0.0005)
                        if _prof_on:
                            _p_prof["idle_s"] += time.perf_counter() - _ti0
                        continue
                    picked_entries: list[tuple[float, dict[str, Any], int]] = []
                    base_off = 1 + dp_rank * stride_r
                    cnt_r = int(sched_buf[base_off].item())
                    for k_j in range(cnt_r):
                        rq_i = int(sched_buf[base_off + 1 + 2 * k_j].item())
                        rq_arr = float(sched_buf[base_off + 2 + 2 * k_j].item()) / 1e9
                        picked_entries.append((rq_arr, workload[rq_i], free_slots.pop(0)))


                    p_seqs: list[SequenceMetadata] = []
                    p_layout: list[tuple[int, int, int, int, int]] = []
                    meta_items: list[tuple[int, str, int, np.ndarray, int, float, int]] = []
                    total_keep = 0
                    if picked_entries:
                        blk_cursor = 2
                        for j, (arr_s, item, slot_s) in enumerate(picked_entries):
                            isolated_ids = np.asarray(
                                [1000 + q_idx, 2000 + item["req_idx"]] + item["prompt_token_ids"],
                                dtype=np.int32,
                            )
                            p_len = int(len(isolated_ids))
                            num_blks = (p_len + runner.block_size - 1) // runner.block_size
                            st_id = j + 1
                            p_seqs.append(
                                SequenceMetadata(
                                    request_id=f"q{q_idx}_r{item["req_idx"]}",
                                    seq_id=st_id,
                                    is_prompt=True,
                                    seq_data=SequenceData(isolated_ids),
                                    compressed_seq_data=SequenceData(CompressedTokenizer.encode(isolated_ids)),
                                    multi_modal_data=None,
                                    sampling_params=SamplingParams(
                                        temperature=0.0, top_p=1.0, max_tokens=cfg["output_tokens_per_request"]
                                    ),
                                    block_table=list(range(blk_cursor, blk_cursor + num_blks)),
                                    seqlen_q=p_len,
                                    seqlen_k=p_len,
                                    last_output_token=0,
                                    last_accepted_token=[],
                                    last_next_n_token=[],
                                    mtp_info_write_slot=st_id,
                                    state_id=st_id,
                                )
                            )
                            p_layout.append((blk_cursor, num_blks, st_id, slot_s, min(140, p_len)))
                            meta_items.append(
                                (
                                    int(item["req_idx"]),
                                    item["source"],
                                    slot_s,
                                    isolated_ids,
                                    cfg["output_tokens_per_request"],
                                    float(arr_s),
                                    num_blks,
                                )
                            )
                            total_keep += min(140, p_len)
                            blk_cursor += num_blks
                    else:
                        p_seqs = [runner._placeholder_seq_metadata(is_prompt=True)]

                    _tp0 = time.perf_counter()
                    in_meta, *_ = runner._prepare_input(p_seqs, None, None)
                    _tp1 = time.perf_counter()
                    compact_h, compact_res = runner.model.model.forward_producer_prefill(kv_caches, in_meta)
                    _tp2 = time.perf_counter()
                    if meta_items:
                        if compact_h.shape[0] != total_keep:
                            raise RuntimeError(f"Boundary len mismatch: {compact_h.shape[0]} != {total_keep}")
                        bridge.push_round(cache_engine, kv_caches, p_layout, compact_h, compact_res)
                    else:
                        torch.cuda.synchronize()
                    meta_q.put(meta_items)
                    dist.barrier()
                    if dp_rank == 0:
                        handoff_ready.value += 1
                    _tp3 = time.perf_counter()
                    if _prof_on:
                        _loc_toks = sum(int(s.seqlen_q) for s in p_seqs) if meta_items else 0
                        _mt = torch.tensor([_loc_toks], dtype=torch.int64, device="cpu")
                        dist.all_reduce(_mt, op=dist.ReduceOp.MAX)
                        _p_prof["rounds"] += 1
                        _p_prof["seqs"] += len(meta_items)
                        _p_prof["toks"] += _loc_toks
                        _p_prof["max_toks_sum"] += int(_mt[0].item())
                        _p_prof["prep_s"] += _tp1 - _tp0
                        _p_prof["fwd_s"] += _tp2 - _tp1
                        _p_prof["p2p_s"] += _tp3 - _tp2

                if _prof_on and dp_rank == 0:
                    print(f"[PROF 4P rank0 pt={qps}] {_p_prof}", flush=True)
                p2p_barrier.wait()
        bridge.close()
    except BaseException:
        print(f"[4P rank={dp_rank}] FATAL EXCEPTION:", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        try:
            p2p_barrier.abort()
        except Exception:
            pass
        raise
    finally:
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
    raw_sd: Any
    comp_sd: Any
    sampling_params: Any
    cur_len: int
    cur_last_tok: int
    cur_accepted: list[int] = field(default_factory=list)
    cur_drafts: list[int] = field(default_factory=list)
    emit_times: list[float] = field(default_factory=list)
    emit_tokens: list[int] = field(default_factory=list)
    finished: bool = False


@dataclass
class _PendingDecodeStep:
    d_seqs: list[Any]
    slots: list[_ActiveDecodeSlot]
    s_out: Any
    sample_end_evt: Any
    is_dummy: bool
    graph_size: int
    pending_free_slots: list[int]
    t_launch: float


@dataclass
class _PendingTailStep:
    t_seqs: list[Any]
    meta_items: list[Any]
    raw_sds: list[Any]
    comp_sds: list[Any]
    sps: list[Any]
    tail_samp: Any
    tail_end_evt: Any
    tail_start_evt: Any
    t_launch: float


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
    os.environ["MASTER_PORT"] = os.environ.get("BENCH_4D_MASTER_PORT", "25460")
    os.environ["DEVICE_OFFSET"] = "4"

    os.environ["DEEPINFER_FORCE_LOAD_BALANCE"] = "0"
    os.environ["DEEPINFER_PRODUCER_ONLY_PREFILL"] = "0"
    os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "compact"
    os.environ["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"] = "140"
    os.environ["DEEPINFER_PREFILL_STORE_EXTRA_STATE"] = "1"
    os.environ["DEEPINFER_MAX_BACKTRACKING_TOKENS"] = "1"
    os.environ["DEEPINFER_ENGRAM_FORCE_GPU_STORAGE"] = str(cfg["engram_gpu"])
    os.environ["DEEPINFER_ENGRAM_NVLINK_DIRECT"] = str(cfg.get("engram_nvlink", 0))
    os.environ["DEEPINFER_V41F_QKV_NORM_COMPENSATION"] = str(cfg["qkv_comp"])
    os.environ["DEEPINFER_DISABLE_V41F_FUSED_PROJ"] = "0"
    os.environ["DEEPINFER_DECODE_SKIP_PADDING_ENGRAM"] = str(cfg["skip_pad_engram"])
    os.environ["DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K"] = "65536"
    os.environ["DEEPINFER_USE_MULTIMODAL_POOL"] = "0"
    os.environ["DEEPINFER_GC_INTERVAL_STEP"] = str(int(cfg.get("gc_interval_step", 1000000)))
    d_zos = bool(cfg.get("d_zos", 0))
    os.environ["DEEPINFER_ZERO_OVERHEAD_SCHEDULING"] = "1" if d_zos else "0"
    os.environ["DEEPINFER_ENABLE_MTP_VARLEN"] = "0"

    setup_common_env(model_name=model_path, sampler_force_topk=1024, set_override_experts=False, enable_eplb=False)
    os.environ["DEEPINFER_FORCE_LOAD_BALANCE"] = "0"
    os.environ["DEEPINFER_ZERO_OVERHEAD_SCHEDULING"] = "1" if d_zos else "0"
    os.environ["DEEPINFER_ENABLE_MTP_VARLEN"] = "0"

    d_slots = int(cfg["d_slots"])
    pack_max_seqs = int(cfg["pack_max_seqs"])

    llm = create_llm(
        model_path,
        dp_rank,
        ep_size=4,
        cp_size=1,
        data_parallel_size=4,
        load_format="dummy" if cfg["dummy"] else "auto",
        max_num_batched_tokens=max(2048, 160 * pack_max_seqs),
        max_model_len=32768,
        max_num_seqs=d_slots,
        gpu_memory_utilization=0.92,
        lookahead_tokens=1,
        disable_log_stats=True,
    )

    import torch
    import torch.distributed as dist
    from deepinfer.disagg.nvlink_ipc_bridge import (
        NvlinkAsyncIpcReceiver,
        allocate_consumer_boundary as _allocate_consumer_boundary,
    )
    from deepinfer.model_executor.layers.mtp_info_pool import get_nextn_pad_token_ids
    from deepinfer.model_executor.models.v4_modules.engram import CompressedTokenizer
    from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer
    from deepinfer.model_executor.utils import Movable
    from deepinfer import copy_streams
    from deepinfer._C.engine import prepare_zos_inputs
    from deepinfer.model_executor.layers.tilelang_ops.compute_seqlens_k_zos import compute_seqlens_k_zos
    from deepinfer.sampling_params import SamplingParams
    from deepinfer.sequence import SequenceData, SequenceMetadata
    from deepinfer.timer import cuda_graph_timer
    from deepinfer.worker.zos_status import MetadataZOS

    runner = llm.llm_engine.driver_worker.model_runner
    verify_runtime(llm.llm_engine, "disagg_4d", dp_rank)
    cache_engine = llm.llm_engine.driver_worker.cache_engine
    kv_caches = cache_engine.gpu_cache
    device = cache_engine.gpu_blocks.device
    hidden_size = int(runner.model.cfg.hidden_size)
    hc_mult = int(getattr(runner.model.cfg, "hc_mult", 4))
    hc_shifted = bool(runner.model.hc_shifted)
    pad_drafts = get_nextn_pad_token_ids(runner.vocab_size)
    num_gpu_blocks = int(llm.llm_engine.cache_config.num_gpu_blocks)
    blocks_per_slot = min(512, (num_gpu_blocks - 32) // (d_slots + 1))
    assert blocks_per_slot >= 128, f"Insufficient blocks_per_slot={blocks_per_slot} (num_gpu_blocks={num_gpu_blocks})"

    bridge = NvlinkAsyncIpcReceiver(
        pair_idx=dp_rank, root_q=root_q, cache_engine=cache_engine, d_slots=d_slots,
        keep_tokens=140, hidden_size=hidden_size, hc_mult=hc_mult, hc_shifted=hc_shifted,
        blocks_per_slot=blocks_per_slot, device=device,
    )
    try:
        with torch.inference_mode():
            p2p_barrier.wait()
            assert int(bridge.kv_stage.view(-1)[:64].sum().item()) == 64

            cache_engine.gpu_blocks[:1024].zero_()
            cache_engine.gpu_states.zero_()
            torch.cuda.synchronize()

            # Warmup single consumer tail shapes + batched consumer tail shapes (k=2..pack_max_seqs)
            my_rank_items = WARM[dp_rank::4]
            my_d_lens = [1] + [2 + x["prompt_len"] for x in my_rank_items]
            for w_len in my_d_lens:
                w_ids = np.full((w_len,), 120, dtype=np.int32)
                w_nb = (w_len + runner.block_size - 1) // runner.block_size
                w_keep = min(140, w_len)
                w_h, w_res = _allocate_consumer_boundary(w_keep, hidden_size, hc_mult, hc_shifted, device)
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

            # Warmup batched consumer tails (k=2..pack_max_seqs)
            for k_batch in range(2, pack_max_seqs + 1):
                w_seqs = []
                w_keep_tot = 0
                for j in range(k_batch):
                    w_len = 1024
                    w_ids = np.full((w_len,), 120, dtype=np.int32)
                    w_nb = (w_len + runner.block_size - 1) // runner.block_size
                    blk_base = 2 + (j + 1) * blocks_per_slot
                    w_seqs.append(
                        SequenceMetadata(
                            request_id=f"warm_b{k_batch}_{j}",
                            seq_id=j + 1,
                            is_prompt=True,
                            seq_data=SequenceData(w_ids),
                            compressed_seq_data=SequenceData(CompressedTokenizer.encode(w_ids)),
                            multi_modal_data=None,
                            sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=16),
                            block_table=list(range(blk_base, blk_base + w_nb)),
                            seqlen_q=w_len,
                            seqlen_k=w_len,
                            last_output_token=0,
                            last_accepted_token=[],
                            last_next_n_token=[],
                            mtp_info_write_slot=j + 1,
                            state_id=j + 1,
                        )
                    )
                    w_keep_tot += 140
                w_h, w_res = _allocate_consumer_boundary(w_keep_tot, hidden_size, hc_mult, hc_shifted, device)
                fm, *_ = runner._prepare_input(w_seqs, None, None)
                tout = runner.model.forward_consumer_tail(kv_caches, fm.get_consumer_view(), w_h, w_res)
                tsamp = runner.execute_sample(w_seqs, fm, Movable(tout), kv_caches)
                torch.cuda.synchronize()
                runner.post_process(w_seqs, tsamp, True)

            dist.barrier()
            if dp_rank == 0:
                out_q.put(("d_ready", num_gpu_blocks))

            sweep_results: list[dict[str, Any]] = []
            for point, qps in enumerate(qps_list):
                q_idx = _point_q_idx(point)
                if dp_rank == 0:
                    handoff_ready.value = 0
                    prefill_all_done.value = 0
                active_slots: list[_ActiveDecodeSlot] = []
                finished_records: list[dict[str, Any]] = []
                if dp_rank == 0:
                    begin_point(point)
                cmd_vec = torch.zeros((3,), dtype=torch.int64, device="cpu")
                _prof_on = os.environ.get("DEEPINFER_PROFILE_4P4D", "0") == "1"
                _d_prof = {"tails": 0, "tail_seqs": 0, "dec_steps": 0, "p2p_s": 0.0, "tail_prep_s": 0.0, "tail_fwd_s": 0.0, "tail_launch_s": 0.0, "tail_gpu_s": 0.0, "dec_prep_s": 0.0, "dec_fwd_s": 0.0, "dec_post_s": 0.0}
                consumed_rounds = 0
                just_ran_tail = False
                lookup_tbl = CompressedTokenizer.lookup_table_np
                prev_state: _PendingDecodeStep | None = None
                prev_tail: _PendingTailStep | None = None

                def _flush_prev_tail() -> None:
                    nonlocal prev_tail
                    if prev_tail is None:
                        return
                    pt = prev_tail
                    prev_tail = None
                    pt.tail_end_evt.synchronize()
                    t_first = _now_mono() - t_start
                    runner.post_process(pt.t_seqs, pt.tail_samp, True)
                    if _prof_on:
                        _d_prof["tail_fwd_s"] += (time.perf_counter() - pt.t_launch)
                        if pt.tail_start_evt is not None:
                            _d_prof["tail_gpu_s"] += pt.tail_start_evt.elapsed_time(pt.tail_end_evt) / 1000.0
                    if pt.meta_items:
                        tok_list_tail = pt.tail_samp.token_ids.cpu().tolist()
                        nextn_tail = pt.tail_samp.next_n_token_ids.cpu().tolist() if pt.tail_samp.next_n_token_ids is not None else None
                        for j, (req_idx, src_name, slot_s, isolated_ids, max_toks, arr_s, num_blks) in enumerate(pt.meta_items):
                            first_tok = int(tok_list_tail[j])
                            init_drafts = [int(x) for x in nextn_tail[j]] if nextn_tail is not None else []
                            p_len = int(len(isolated_ids))
                            r_sd = pt.raw_sds[j]
                            c_sd = pt.comp_sds[j]
                            r_sd.append_token_id(first_tok)
                            c_sd.append_token_id(int(lookup_tbl[first_tok]))
                            active_slots.append(
                                _ActiveDecodeSlot(
                                    slot_id=slot_s,
                                    req_idx=req_idx,
                                    source=src_name,
                                    prompt_len=p_len,
                                    arrival_s=arr_s,
                                    max_tokens=max_toks,
                                    block_table=list(pt.t_seqs[j].block_table),
                                    raw_sd=r_sd,
                                    comp_sd=c_sd,
                                    sampling_params=pt.sps[j],
                                    cur_len=p_len + 1,
                                    cur_last_tok=first_tok,
                                    cur_accepted=[],
                                    cur_drafts=init_drafts,
                                    emit_times=[t_first],
                                    emit_tokens=[first_tok],
                                )
                            )

                def _flush_prev_state(defer_slot_free: bool) -> list[int]:
                    nonlocal prev_state, active_slots
                    if prev_state is None:
                        return []
                    st_prev = prev_state
                    prev_state = None
                    _tf0 = time.perf_counter()
                    st_prev.sample_end_evt.synchronize()
                    t_emit_prev = _now_mono() - t_start
                    if st_prev.graph_size > 0:
                        cuda_graph_timer.flush_out()
                    runner.post_process(st_prev.d_seqs, st_prev.s_out, False)
                    _tf1 = time.perf_counter()
                    if _prof_on:
                        _d_prof["dec_steps"] += 1
                        _d_prof["dec_fwd_s"] += (_tf1 - st_prev.t_launch)

                    for sid in st_prev.pending_free_slots:
                        free_slot_q.put(sid)

                    newly_finished_sids: list[int] = []
                    if not st_prev.is_dummy:
                        s_out_p = st_prev.s_out
                        ftp_list = s_out_p.first_token_positions.cpu().tolist() if s_out_p.first_token_positions is not None else None
                        acc_list = s_out_p.accepted_token_ids.cpu().tolist() if (s_out_p.accepted_token_ids is not None and s_out_p.accepted_token_ids.numel() > 0) else None
                        tok_list = s_out_p.token_ids.cpu().tolist()
                        nextn_list = s_out_p.next_n_token_ids.cpu().tolist() if s_out_p.next_n_token_ids is not None else None
                        flat_offset = 0
                        any_finished = False
                        for idx_s, st in enumerate(st_prev.slots):
                            if st.finished:
                                flat_offset += st_prev.d_seqs[idx_s].seqlen_q
                                continue
                            has_dr = len(st.cur_drafts) > 0
                            acc_ids: list[int] = []
                            if has_dr and acc_list is not None:
                                base_off = int(ftp_list[idx_s]) if ftp_list is not None else flat_offset
                                for j in range(len(st.cur_drafts)):
                                    tid = int(acc_list[base_off + j])
                                    if tid != -1:
                                        acc_ids.append(tid)
                                    else:
                                        break
                            flat_offset += st_prev.d_seqs[idx_s].seqlen_q
                            bonus_tok = int(tok_list[idx_s])

                            new_toks = acc_ids + [bonus_tok]
                            k_new = len(new_toks)
                            rem_needed = st.max_tokens - len(st.emit_tokens)
                            kept_new = new_toks[:rem_needed]
                            st.emit_tokens.extend(kept_new)
                            st.emit_times.extend([t_emit_prev] * len(kept_new))

                            # Advance cur_len and cur_last_tok so an overlapping step_t
                            # gets exact seqlen_k and last_output_token for execute_sample.
                            st.cur_len += k_new
                            st.cur_accepted = acc_ids
                            st.cur_last_tok = bonus_tok
                            st.cur_drafts = [int(x) for x in nextn_list[idx_s]] if nextn_list is not None else []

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
                                st.finished = True
                                any_finished = True
                                if defer_slot_free:
                                    newly_finished_sids.append(st.slot_id)
                                else:
                                    free_slot_q.put(st.slot_id)
                                mark_done(point, st.req_idx, st.arrival_s, ts)
                            else:
                                st.raw_sd.extend_token_ids(new_toks)
                                st.comp_sd.extend_token_ids([int(lookup_tbl[t]) for t in new_toks])
                        if any_finished:
                            active_slots = [st for st in active_slots if not st.finished]
                        if _prof_on:
                            _d_prof["dec_post_s"] += (time.perf_counter() - _tf1)
                    return newly_finished_sids

                p2p_barrier.wait()
                t_start = start_time(point, False, p2p_barrier.wait)

                while True:
                    local_active = len(active_slots)
                    act_t = torch.tensor([local_active], dtype=torch.int64, device="cpu")
                    dist.all_reduce(act_t, op=dist.ReduceOp.SUM)
                    glob_active = int(act_t[0].item())

                    if dp_rank == 0:
                        cmd_vec[0] = int(handoff_ready.value) - consumed_rounds
                        cmd_vec[1] = int(prefill_all_done.value)
                        cmd_vec[2] = glob_active
                    dist.broadcast(cmd_vec, src=0)
                    avail = int(cmd_vec[0].item())
                    all_p_done = int(cmd_vec[1].item()) == 1
                    do_handoff = (avail > 0) and (glob_active == 0 or not just_ran_tail)

                    if do_handoff:
                        _td0 = time.perf_counter()
                        meta_items = list(meta_q.get(timeout=300))
                        n_drained = 1
                        while n_drained < avail and n_drained < 8:
                            cur_seqs = len(meta_items)
                            cur_k = sum(int(len(x[3])) for x in meta_items)
                            can_more = 1 if (cur_seqs <= 8 and cur_k <= 36000) else 0
                            c_t = torch.tensor([can_more], dtype=torch.int64, device="cpu")
                            dist.all_reduce(c_t, op=dist.ReduceOp.MIN)
                            if int(c_t[0].item()) == 0:
                                break
                            meta_items.extend(meta_q.get(timeout=300))
                            n_drained += 1
                        consumed_rounds += n_drained
                        just_ran_tail = True
                        if meta_items:
                            items_spec = [
                                (slot_s, num_blks, min(140, int(len(isolated_ids))))
                                for (_r, _src, slot_s, isolated_ids, _mt, _arr, num_blks) in meta_items
                            ]
                            c_h, c_res = bridge.materialize_and_gather(cache_engine, kv_caches, items_spec)
                        else:
                            c_h, c_res = _allocate_consumer_boundary(1, hidden_size, hc_mult, hc_shifted, device)
                        _td1 = time.perf_counter()
                        if _prof_on:
                            _d_prof["p2p_s"] += (_td1 - _td0)

                        # Run batched 140-token/seq Consumer Tail and sample first tokens in one pass.
                        if meta_items:
                            t_seqs: list[SequenceMetadata] = []
                            raw_sds: list[SequenceData] = []
                            comp_sds: list[SequenceData] = []
                            sps: list[SamplingParams] = []
                            for req_idx, src_name, slot_s, isolated_ids, max_toks, arr_s, num_blks in meta_items:
                                p_len = int(len(isolated_ids))
                                blk_base = 2 + slot_s * blocks_per_slot
                                bt = list(range(blk_base, blk_base + num_blks))
                                comp_ids = CompressedTokenizer.encode(isolated_ids)
                                r_sd = SequenceData(isolated_ids)
                                c_sd = SequenceData(comp_ids)
                                sp_obj = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_toks)
                                raw_sds.append(r_sd)
                                comp_sds.append(c_sd)
                                sps.append(sp_obj)
                                t_seqs.append(
                                    SequenceMetadata(
                                        request_id=f"q{q_idx}_r{req_idx}",
                                        seq_id=slot_s,
                                        is_prompt=True,
                                        seq_data=r_sd,
                                        compressed_seq_data=c_sd,
                                        multi_modal_data=None,
                                        sampling_params=sp_obj,
                                        block_table=bt,
                                        seqlen_q=p_len,
                                        seqlen_k=p_len,
                                        last_output_token=0,
                                        last_accepted_token=[],
                                        last_next_n_token=[],
                                        mtp_info_write_slot=slot_s,
                                        state_id=slot_s,
                                    )
                                )
                        else:
                            t_seqs = [runner._placeholder_seq_metadata(is_prompt=True)]
                            raw_sds = []
                            comp_sds = []
                            sps = []

                        _td2 = time.perf_counter()
                        f_meta, *_ = runner._prepare_input(t_seqs, None, None)
                        _td3 = time.perf_counter()
                        tail_start_evt = torch.cuda.Event(enable_timing=True) if _prof_on else None
                        if tail_start_evt is not None:
                            tail_start_evt.record()
                        tail_out = runner.model.forward_consumer_tail(kv_caches, f_meta.get_consumer_view(), c_h, c_res)
                        _td_launch = time.perf_counter()
                        # Overlap previous step post-processing with Consumer Tail GPU execution.
                        if prev_tail is not None:
                            _flush_prev_tail()
                        if prev_state is not None:
                            _flush_prev_state(defer_slot_free=False)
                        tail_samp = runner.execute_sample(t_seqs, f_meta, Movable(tail_out), kv_caches)
                        tail_end_evt = torch.cuda.Event(enable_timing=_prof_on)
                        tail_end_evt.record()
                        del f_meta, tail_out
                        if _prof_on:
                            _d_prof["tails"] += 1
                            _d_prof["tail_seqs"] += len(meta_items)
                            _d_prof["tail_prep_s"] += (_td3 - _td1)
                            _d_prof["tail_launch_s"] += (_td_launch - _td3)

                        prev_tail = _PendingTailStep(
                            t_seqs=t_seqs,
                            meta_items=meta_items,
                            raw_sds=raw_sds,
                            comp_sds=comp_sds,
                            sps=sps,
                            tail_samp=tail_samp,
                            tail_end_evt=tail_end_evt,
                            tail_start_evt=tail_start_evt,
                            t_launch=_td3,
                        )
                        # Under ZOS with active decode streams, defer Consumer-Tail synchronization so
                        # the next decode step launches immediately and overlaps _flush_prev_tail().
                        if not d_zos or glob_active == 0:
                            _flush_prev_tail()
                        continue

                    just_ran_tail = False
                    if glob_active == 0:
                        had_tail = prev_tail is not None
                        if prev_tail is not None:
                            _flush_prev_tail()
                        if prev_state is not None:
                            _flush_prev_state(defer_slot_free=False)
                        if had_tail:
                            continue
                        if all_p_done and avail == 0:
                            if _prof_on and dp_rank == 0:
                                print(f"[PROF 4D rank0 pt={qps}] {_d_prof}", flush=True)
                            break
                        time.sleep(0.0005)
                        continue

                    # Continuous-batched CUDA Graph speculative decode step with in-place C++ SequenceData.
                    _tdp0 = time.perf_counter()
                    if d_zos:
                        slots_t = list(active_slots)
                        in_prev_ids = (
                            {ps.slot_id for ps in prev_state.slots}
                            if (prev_state is not None and not prev_state.is_dummy)
                            else set()
                        )
                        if slots_t:
                            d_seqs: list[SequenceMetadata] = []
                            sum_q = 0
                            for st in slots_t:
                                has_dr = len(st.cur_drafts) > 0
                                sq = 1 + len(st.cur_drafts) if has_dr else 1
                                inflight_toks = (1 + runner.nextn) if (st.slot_id in in_prev_ids) else 0
                                sk = (st.cur_len - 1) + inflight_toks + sq
                                while len(st.block_table) * runner.block_size < sk + 256:
                                    st.block_table.append(st.block_table[-1] + 1)
                                ds = SequenceMetadata(
                                    request_id=f"q{q_idx}_r{st.req_idx}",
                                    seq_id=st.slot_id,
                                    is_prompt=False,
                                    seq_data=st.raw_sd,
                                    compressed_seq_data=st.comp_sd,
                                    multi_modal_data=None,
                                    sampling_params=st.sampling_params,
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

                        metadata_zos = None
                        if prev_state is not None and not prev_state.is_dummy and not is_dummy:
                            n_seq = len(d_seqs)
                            if runner.use_cuda_graph and bool(runner.cuda_graph_runner.graphs):
                                cg_bs, _ = runner.cuda_graph_runner.select(sum_q)
                                n_seq_with_padding = n_seq + cg_bs - sum_q
                            else:
                                n_seq_with_padding = n_seq
                            remap_cpu, seqlens_q_cpu, seqlens_k_cpu, has_overlap = prepare_zos_inputs(
                                d_seqs, prev_state.d_seqs, n_seq_with_padding, runner.nextn
                            )
                            if has_overlap:
                                metadata_zos = MetadataZOS(
                                    remap_cpu=remap_cpu,
                                    remap=remap_cpu,
                                    seqlens_q=seqlens_q_cpu,
                                    seqlens_k=seqlens_k_cpu,
                                    prev_sampled_token_ids=prev_state.s_out.sampled_token_ids_gpu,
                                    prev_predict_token_ids=prev_state.s_out.predict_token_ids_gpu,
                                    prev_num_accepted_tokens=prev_state.s_out.num_accepted_tokens_gpu,
                                )
                                with copy_streams.h2d_batch() as batch:
                                    batch.async_copy(metadata_zos, "remap", "seqlens_q", "seqlens_k")
                                if runner.nextn > 0:
                                    compute_seqlens_k_zos(
                                        metadata_zos.seqlens_k,
                                        metadata_zos.seqlens_q,
                                        metadata_zos.remap,
                                        prev_state.s_out.num_accepted_tokens_gpu,
                                        n_seq=n_seq,
                                        nextn=runner.nextn,
                                    )

                        _tdec0 = time.perf_counter()
                        if _prof_on:
                            _d_prof["dec_prep_s"] += (_tdec0 - _tdp0)
                        # 1. Launch step_t main model forward asynchronously without host sync.
                        main_out = runner.execute_main_model(d_seqs, kv_caches, metadata_zos=metadata_zos, total_q=sum_q)
                        input_metadata = main_out.input_metadata
                        model_output = Movable(main_out.model_output)
                        graph_size = main_out.graph_size
                        del main_out

                        # 2. Overlap previous step (or Consumer Tail) sync and post-processing with step_t GPU forward.
                        if prev_tail is not None:
                            _flush_prev_tail()
                        pending_free = _flush_prev_state(defer_slot_free=True)

                        # 3. Refresh step_t SequenceMetadata (seqlen_k & last_output_token) for execute_sample.
                        if not is_dummy and metadata_zos is not None:
                            for idx_s, st in enumerate(slots_t):
                                if st.slot_id in in_prev_ids:
                                    d_seqs[idx_s].seqlen_k = (st.cur_len - 1) + d_seqs[idx_s].seqlen_q
                                    d_seqs[idx_s].last_output_token = st.cur_last_tok

                        # 4. Launch step_t sampler asynchronously and record completion event.
                        s_out = runner.execute_sample(d_seqs, input_metadata, model_output, kv_caches)
                        sample_end_evt = torch.cuda.Event()
                        sample_end_evt.record()
                        del input_metadata, model_output
                        prev_state = _PendingDecodeStep(
                            d_seqs=d_seqs,
                            slots=slots_t,
                            s_out=s_out,
                            sample_end_evt=sample_end_evt,
                            is_dummy=is_dummy,
                            graph_size=graph_size,
                            pending_free_slots=pending_free,
                            t_launch=_tdec0,
                        )
                    else:
                        if active_slots:
                            d_seqs = []
                            sum_q = 0
                            for st in active_slots:
                                has_dr = len(st.cur_drafts) > 0
                                sq = 1 + len(st.cur_drafts) if has_dr else 1
                                sk = st.cur_len - 1 + sq
                                while len(st.block_table) * runner.block_size < sk + 256:
                                    st.block_table.append(st.block_table[-1] + 1)
                                ds = SequenceMetadata(
                                    request_id=f"q{q_idx}_r{st.req_idx}",
                                    seq_id=st.slot_id,
                                    is_prompt=False,
                                    seq_data=st.raw_sd,
                                    compressed_seq_data=st.comp_sd,
                                    multi_modal_data=None,
                                    sampling_params=st.sampling_params,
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

                        _tdec0 = time.perf_counter()
                        if _prof_on:
                            _d_prof["dec_prep_s"] += _tdec0 - _tdp0
                        main_out = runner.execute_main_model(d_seqs, kv_caches, total_q=sum_q)
                        s_out = runner.execute_sample(d_seqs, main_out.input_metadata, Movable(main_out.model_output), kv_caches)
                        torch.cuda.synchronize()
                        t_emit = _now_mono() - t_start
                        runner.post_process(d_seqs, s_out, False)
                        _tdec1 = time.perf_counter()
                        if _prof_on:
                            _d_prof["dec_steps"] += 1
                            _d_prof["dec_fwd_s"] += (_tdec1 - _tdec0)

                        if not is_dummy:
                            ftp_list = s_out.first_token_positions.cpu().tolist() if s_out.first_token_positions is not None else None
                            acc_list = s_out.accepted_token_ids.cpu().tolist() if (s_out.accepted_token_ids is not None and s_out.accepted_token_ids.numel() > 0) else None
                            tok_list = s_out.token_ids.cpu().tolist()
                            nextn_list = s_out.next_n_token_ids.cpu().tolist() if s_out.next_n_token_ids is not None else None
                            flat_offset = 0
                            still_active: list[_ActiveDecodeSlot] = []
                            for idx_s, st in enumerate(active_slots):
                                has_dr = len(st.cur_drafts) > 0
                                acc_ids: list[int] = []
                                if has_dr and acc_list is not None:
                                    base_off = int(ftp_list[idx_s]) if ftp_list is not None else flat_offset
                                    for j in range(len(st.cur_drafts)):
                                        tid = int(acc_list[base_off + j])
                                        if tid != -1:
                                            acc_ids.append(tid)
                                        else:
                                            break
                                flat_offset += d_seqs[idx_s].seqlen_q
                                bonus_tok = int(tok_list[idx_s])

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
                                    mark_done(point, st.req_idx, st.arrival_s, ts)
                                else:
                                    k_new = len(new_toks)
                                    st.raw_sd.extend_token_ids(new_toks)
                                    st.comp_sd.extend_token_ids([int(lookup_tbl[t]) for t in new_toks])
                                    st.cur_len += k_new
                                    st.cur_accepted = acc_ids
                                    st.cur_last_tok = bonus_tok
                                    st.cur_drafts = [int(x) for x in nextn_list[idx_s]] if nextn_list is not None else []
                                    still_active.append(st)
                            active_slots = still_active
                            if _prof_on:
                                _d_prof["dec_post_s"] += time.perf_counter() - _tdec1
                dist.barrier()
                wall_s = _now_mono() - t_start
                p2p_barrier.wait()

                gathered: list[list[dict[str, Any]]] = [None for _ in range(4)]  # type: ignore[list-item]
                dist.all_gather_object(gathered, finished_records)
                if dp_rank == 0:
                    all_recs = [r for sub in gathered for r in sub]
                    summary = summarize_point(point, all_recs, qps, wall_s)
                    print(f"[{cfg["system"]} pt={qps}] {json.dumps(summary, indent=2)}", flush=True)
                    sweep_results.append(save_point(point, q_idx, all_recs, summary, workload))

            if dp_rank == 0:
                out_q.put(
                    (
                        "ok",
                        {
                            "system": cfg["system"],
                            "num_gpu_blocks_4d_per_rank": num_gpu_blocks,
                            "qps_sweep": sweep_results,
                        },
                    )
                )
            dist.barrier()
        bridge.close()
    except BaseException:
        print(f"[4D rank={dp_rank}] FATAL EXCEPTION:", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        try:
            p2p_barrier.abort()
        except Exception:
            pass
        raise
    finally:
        userbuffer.close()


def _run_colocated_system(model_path: str, workload: list[dict[str, Any]], qps_list: list[float]) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(target=_colocated_8gpu_worker, args=(r, model_path, workload, qps_list, out_q), daemon=False)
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
                    raise RuntimeError(f"Colocated worker(s) exited early with error: {bad}")
        if res is None:
            raise TimeoutError("Timed out waiting for colocated sweep")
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
            args=(r, model_path, workload, qps_list, root_qs[r], meta_qs[r], free_slot_qs[r],
                  p2p_barrier, handoff_ready, prefill_all_done, p_out_q),
            daemon=False,
        )
        for r in range(4)
    ]
    d_procs = [
        ctx.Process(
            target=_disagg_4d_worker,
            args=(r, model_path, workload, qps_list, root_qs[r], meta_qs[r], free_slot_qs[r],
                  p2p_barrier, handoff_ready, prefill_all_done, d_out_q),
            daemon=False,
        )
        for r in range(4)
    ]
    all_procs = p_procs + d_procs
    try:
        # Start 4P first and wait for p_llm_ready before spawning 4D to avoid concurrent checkpoint loading spikes.
        for p in p_procs:
            p.start()
        deadline = time.time() + 1800.0
        p_llm_ready = False
        while time.time() < deadline:
            try:
                tag, val = p_out_q.get(timeout=1.0)
                if tag == "p_llm_ready":
                    p_llm_ready = True
                    print(f"[4P+4D] 4P LLM ready (blocks={val}); spawning 4D...", flush=True)
                    break
            except queue.Empty:
                bad = [(i, p.exitcode) for i, p in enumerate(p_procs) if p.exitcode not in (None, 0)]
                if bad:
                    raise RuntimeError(f"4P worker(s) failed during init: {bad}")
        if not p_llm_ready:
            raise TimeoutError("Timed out waiting for 4P LLM initialization")
        for p in d_procs:
            p.start()

        p_ready = d_ready = False
        res = None
        deadline = time.time() + 43200.0
        while time.time() < deadline:
            if not p_ready:
                try:
                    tag, val = p_out_q.get_nowait()
                    if tag == "p_ready":
                        p_ready = True
                        print(f"[4P+4D] 4P warmup done (blocks={val})", flush=True)
                except queue.Empty:
                    pass
            try:
                tag, val = d_out_q.get(timeout=1.0)
                if tag == "d_ready":
                    d_ready = True
                    print(f"[4P+4D] 4D warmup done (blocks={val})", flush=True)
                elif tag == "ok":
                    res = val
                    break
            except queue.Empty:
                bad = [(i, p.exitcode) for i, p in enumerate(all_procs) if p.exitcode not in (None, 0)]
                if bad:
                    raise RuntimeError(f"4P+4D worker(s) exited early with error: {bad}")
        if res is None:
            raise TimeoutError("Timed out waiting for 4P+4D sweep")
        for p in all_procs:
            p.join(timeout=60)
        return res
    finally:
        for p in all_procs:
            if p.is_alive():
                p.kill()
        for p in all_procs:
            if p._popen is not None:
                p.join()


if __name__ == "__main__":
    prompts = json.loads(Path(cfg["workload_path"]).read_text())[: cfg["num_requests_per_qps"]]
    model = resolve_model_path(os.environ["DEEPINFER_HF_MODEL_DIR"])
    if cfg["case"] == "disagg_4p4d_yoco140":
        result = _run_disagg_4p4d_system(model, prompts, cfg["qps_list"])
    else:
        result = _run_colocated_system(model, prompts, cfg["qps_list"])
    name = cfg["system"]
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
    with (HERE / f"{BENCH}.json").open("w") as f:
        json.dump(report, f, indent=2)
    print(f"[DONE] Saved report to {HERE}/{BENCH}.json", flush=True)
