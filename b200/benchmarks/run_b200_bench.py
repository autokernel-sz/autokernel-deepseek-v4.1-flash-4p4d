#!/usr/bin/env python3
"""Unified CLI for NVIDIA B200 4P+4D Disaggregated and 8-GPU Colocated Baseline Benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BENCH_DIR.parent
OPT_ROOT = PROJECT_ROOT
DEFAULT_OFFICIAL_ROOT = Path(os.environ.get("OFFICIAL_DEEPINFER_ROOT", str(PROJECT_ROOT.parent / "official_baseline")))
if str(OPT_ROOT) not in sys.path:
    sys.path.insert(0, str(OPT_ROOT))

from deepinfer.disagg.adaptive_scheduler import ADMISSIONS_FILE, init_closed_loop_admissions

DEFAULT_ONLINE_QPS = [2.0, 5.2, 10.0, 14.0, 18.0, 22.0, 26.0, 30.0, 35.0, 40.0, 48.0, 56.0]
DEFAULT_OFFLINE_CAPS = [16, 32, 48, 64, 80, 96, 112, 128]
LIVE_BYTES = 25

SYSTEM_MAP = {
    "4p4d": ("disagg", "disagg_4p4d_yoco140", "b200_4p4d_nvlink_disagg_yoco140"),
    "official": ("baseline", "colocated_8gpu_yoco140", "b200_official_default_8gpu_yoco140"),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_dataset(n: int, *, seed: int = 42, short_len: int = 512, long_len: int = 4608) -> list[dict]:
    """Generate a synthetic workload matching the expected JSON schema for --dummy verification."""
    items = []
    for i in range(n):
        is_long = (i % 4) == 3
        plen = long_len if is_long else short_len
        toks = [((seed + i * 31 + j * 17) % 30000) + 100 for j in range(plen)]
        items.append(
            {
                "req_idx": i,
                "source": "longbench" if is_long else "sharegpt",
                "prompt_len": plen,
                "prompt_token_ids": toks,
            }
        )
    return items


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run NVIDIA B200 4P+4D disaggregated or 8-GPU colocated baseline benchmarks.")
    p.add_argument("--system", choices=list(SYSTEM_MAP), default="4p4d")
    p.add_argument("--mode", choices=["online", "offline", "single"], default="online")
    p.add_argument("--pack-max-seqs", type=int, default=12, help="Max requests packed per P rank per round.")
    p.add_argument("--pack-min-budget", type=int, default=12288, help="Min token budget for multi-short packing on P ranks.")
    p.add_argument("--qkv-comp", type=int, choices=[0, 1], default=1, help="SM100 v41f_qkv_lora 0.5x norm compensation.")
    p.add_argument("--engram-gpu", type=int, choices=[0, 1], default=1, help="Place Engram table in B200 HBM3e (1) vs CPU RDMA (0).")
    p.add_argument("--engram-nvlink", type=int, choices=[0, 1], default=1, help="Use direct NVLink 5.0 P2P Engram gather kernel.")
    p.add_argument(
        "--baseline-pcie-engram",
        type=int,
        choices=[0, 1],
        default=1,
        help="Baseline: use 8x PCIe Gen5 x16 Host-DDR Engram instead of IB loopback.",
    )
    p.add_argument(
        "--baseline-fix-empty-decode",
        type=int,
        choices=[0, 1],
        default=1,
        help="Baseline: fix scheduler empty-decode spinning (0 running reqs -> immediate ANY prefill).",
    )
    p.add_argument(
        "--baseline-max-consec-prefills",
        type=int,
        default=1,
        help="Baseline: max consecutive prefills while decode streams are active (0=unlimited, 1=interleave decode).",
    )
    p.add_argument(
        "--baseline-prefill-interval",
        type=int,
        default=None,
        help="Baseline: override DEEPINFER_PREFILL_ATTEMPT_INTERVAL (default 70).",
    )
    p.add_argument(
        "--baseline-prefill-any-interval",
        type=int,
        default=None,
        help="Baseline: override DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL (default 100).",
    )
    p.add_argument(
        "--baseline-max-batched-tokens",
        type=int,
        default=16384,
        help="Baseline: native max_num_batched_tokens for chunked prefill (e.g. 6144/8192/16384).",
    )
    p.add_argument("--gc-interval-step", type=int, default=1000000, help="Unified DEEPINFER_GC_INTERVAL_STEP across both engines.")
    p.add_argument("--skip-pad-engram", type=int, choices=[0, 1], default=1, help="Mask CUDA Graph padding slots in decode Engram fetch.")
    p.add_argument("--d-slots", type=int, default=72, help="Concurrent decode slots per D rank on 4D (total = 4 * d_slots).")
    p.add_argument(
        "--d-zos",
        type=int,
        choices=[0, 1],
        default=1,
        help="Enable native Zero-Overhead Scheduling (1-step async GPU/CPU pipeline) on 4D decode.",
    )
    p.add_argument("--qps", type=float, nargs="+", default=None)
    p.add_argument("--concurrency", type=int, nargs="+", default=None)
    p.add_argument("--engine-bs", type=int, default=None, help="Colocated max_num_seqs per GPU (default: 32 online, 64 offline).")
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--limit-requests", type=int, default=None, help="Optional request cap for fast ablations/smoke tests.")
    p.add_argument("--dummy", action="store_true", help="Use load_format=dummy (synthetic weights) for fast functional verification.")
    p.add_argument(
        "--official-repo",
        type=Path,
        default=DEFAULT_OFFICIAL_ROOT,
        help="Path to patched upstream DeepInfer checkout for --system official.",
    )
    p.add_argument("--model", type=Path, default=Path(os.environ.get("DEEPINFER_MODEL_DIR", "/models/DeepSeek-V4.1-Flash-1017")))
    p.add_argument("--workload", type=Path, default=Path(os.environ.get("BENCH_WORKLOAD", "/datasets/workload_eval.json")))
    p.add_argument("--warmup", type=Path, default=Path(os.environ.get("BENCH_WARMUP", "/datasets/workload_warmup.json")))
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    label, case, system_name = SYSTEM_MAP[args.system]
    use_official = label == "baseline"
    repo_root = args.official_repo.resolve() if use_official else OPT_ROOT

    effective_mode = "offline" if args.mode in ("offline", "single") else "online"
    engine_bs = args.engine_bs or (32 if effective_mode == "online" else 64)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = (args.output_dir or (PROJECT_ROOT / "runs" / f"{args.system}_{args.mode}_{stamp}")).resolve()

    workload_path = args.workload.resolve()
    warmup_path = args.warmup.resolve()
    if not workload_path.exists() and not args.dummy:
        raise FileNotFoundError(
            f"Workload file not found: {workload_path}. Pass --workload <path> or use --dummy for synthetic verification."
        )
    if not warmup_path.exists() and not args.dummy:
        raise FileNotFoundError(
            f"Warmup file not found: {warmup_path}. Pass --warmup <path> or use --dummy for synthetic verification."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    if not workload_path.exists():
        syn_n = args.limit_requests or 32
        workload_path = run_dir / "synthetic_workload.json"
        workload_path.write_text(json.dumps(_make_synthetic_dataset(syn_n, seed=101)))
        print(f"[plan] Generated synthetic workload ({syn_n} prompts) at {workload_path}", flush=True)
    if not warmup_path.exists():
        warmup_path = run_dir / "synthetic_warmup.json"
        warmup_path.write_text(json.dumps(_make_synthetic_dataset(32, seed=202, short_len=256, long_len=2048)))
        print(f"[plan] Generated synthetic warmup (32 prompts) at {warmup_path}", flush=True)

    prompts = json.loads(workload_path.read_text())
    if args.limit_requests is not None:
        prompts = prompts[: args.limit_requests]
    n_req = len(prompts)

    # Distinct per-point IDs isolate prefix caches across sweep points (offline offsets by +50).
    if args.mode == "single":
        sweeps = [1]
        points = [51]
    elif args.mode == "offline":
        sweeps = args.concurrency or DEFAULT_OFFLINE_CAPS
        points = [50 + int(k) for k in sweeps]
    else:
        sweeps = args.qps or DEFAULT_ONLINE_QPS
        points = list(range(len(sweeps)))

    plan = {
        "label": label,
        "case": case,
        "system": system_name,
        "mode": effective_mode,
        "repo_root": str(repo_root),
        "engine_bs": engine_bs,
        "d_slots": 0 if use_official else args.d_slots,
        "d_zos": 0 if use_official else args.d_zos,
        "pack_max_seqs": 0 if use_official else args.pack_max_seqs,
        "pack_min_budget": 0 if use_official else args.pack_min_budget,
        "qkv_comp": 0 if use_official else args.qkv_comp,
        "engram_gpu": 0 if use_official else args.engram_gpu,
        "engram_nvlink": 0 if use_official else args.engram_nvlink,
        "baseline_pcie_engram": args.baseline_pcie_engram if use_official else 0,
        "baseline_fix_empty_decode": args.baseline_fix_empty_decode if use_official else 0,
        "baseline_max_consec_prefills": args.baseline_max_consec_prefills if use_official else 0,
        "baseline_prefill_interval": args.baseline_prefill_interval if use_official else None,
        "baseline_prefill_any_interval": args.baseline_prefill_any_interval if use_official else None,
        "baseline_max_batched_tokens": args.baseline_max_batched_tokens if use_official else 0,
        "gc_interval_step": args.gc_interval_step,
        "skip_pad_engram": 0 if use_official else args.skip_pad_engram,
        "dummy": bool(args.dummy),
        "qps_list": sweeps,
        "points": points,
        "seed_override": [None] * len(sweeps),
        "num_requests_per_qps": n_req,
        "output_tokens_per_request": args.output_tokens,
        "mean_prompt_tokens": sum(x["prompt_len"] for x in prompts) / max(n_req, 1),
        "datasets": dict(Counter(x["source"] for x in prompts)),
        "workload_path": str(workload_path),
        "warmup_path": str(warmup_path),
        "test_sha256": _sha256(workload_path),
        "warm_sha256": _sha256(warmup_path),
        "created_s": time.time(),
        "live_record_bytes": LIVE_BYTES,
    }
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2))
    (run_dir / "live.bin").write_bytes(b"\x00" * (LIVE_BYTES * (n_req + 1) * len(sweeps)))
    (run_dir / "epoch.bin").write_bytes(b"\x00" * (8 * len(sweeps)))
    if effective_mode == "offline":
        (run_dir / ADMISSIONS_FILE).write_bytes(init_closed_loop_admissions([int(k) for k in sweeps], n_req))

    print(
        f"[plan] run_dir={run_dir} system={system_name} repo={repo_root.name} mode={args.mode} n_req={n_req} points={sweeps}",
        flush=True,
    )
    if args.dry_run:
        return

    env = os.environ.copy()
    env["DEEPINFER_ACCELERATOR"] = "nvidia"
    env["DEEPINFER_HF_MODEL_DIR"] = str(args.model.resolve())
    env["DEEPINFER_BENCH_RUN_DIR"] = str(run_dir)
    env["PYTHONPATH"] = f"{repo_root}:{repo_root}/examples:{OPT_ROOT}:{env.get('PYTHONPATH', '')}"

    cmd = [sys.executable, "-u", str(BENCH_DIR / "_b200_worker.py")]
    print("[exec]", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=run_dir, env=env)
    (run_dir / "exit_code").write_text(f"{res.returncode}\n")
    if res.returncode != 0:
        raise SystemExit(res.returncode)


if __name__ == "__main__":
    main()
