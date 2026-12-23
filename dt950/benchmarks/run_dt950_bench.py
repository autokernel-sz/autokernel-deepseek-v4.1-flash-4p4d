#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unified CLI for 8x Ascend 950DT (Lingqu 1DMESH) 4P+4D Disaggregated and 8-NPU Official Baseline Benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BENCH_DIR.parent
DEFAULT_OFFICIAL_ROOT = Path(os.environ.get("OFFICIAL_DEEPINFER_ROOT", "/opt/official_baseline"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def _load_adaptive_scheduler():
    sched_path = PROJECT_ROOT / "deepinfer" / "disagg" / "adaptive_scheduler.py"
    spec = importlib.util.spec_from_file_location("_autokernel_adaptive_scheduler", sched_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SCHED_MOD = _load_adaptive_scheduler()
ADMISSIONS_FILE = _SCHED_MOD.ADMISSIONS_FILE
init_closed_loop_admissions = _SCHED_MOD.init_closed_loop_admissions

DEFAULT_ONLINE_QPS = [
    0.4, 0.8, 1.4, 2.0, 2.8, 3.8, 5.2, 7.2,
    10.0, 10.5, 11.0, 11.25, 11.5, 11.75, 12.0, 12.5, 13.0, 14.0, 16.0, 20.0,
]
DEFAULT_OFFLINE_CAPS = [
    8, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    32, 33, 34, 35, 36, 37, 38, 39, 40, 48,
]
LIVE_BYTES = 25

SYSTEM_MAP = {
    "4p4d": ("disagg_4p4d", "disagg_4p4d_yoco140", "dt950_4p4d_lingqu_disagg_yoco140"),
    "official": ("official_baseline", "official_8npu_yoco140", "dt950_official_default_8npu_yoco140"),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_npus_idle() -> None:
    res = subprocess.run(["npu-smi", "info"], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"npu-smi info failed: {res.stderr}")
    print("[check] npu-smi info ok; ensure all 8 Ascend 950DT NPUs are idle before running.", flush=True)


def _make_synthetic_dataset(
    n: int,
    *,
    output_tokens: int = 128,
    seed: int = 42,
    short_len: int = 1024,
    long_len: int = 10752,
) -> list[dict]:
    """Generate a synthetic workload matching the expected JSON schema for --dummy verification."""
    items = []
    for i in range(n):
        is_long = (i % 4) == 3
        plen = long_len if is_long else short_len
        toks = [((seed + i * 31 + j * 17) % 30000) + 100 for j in range(plen)]
        items.append(
            {
                "req_idx": i,
                "source": "LongBench:synthetic" if is_long else "ShareGPT",
                "prompt_len": plen,
                "prompt_token_ids": toks,
                "max_tokens": output_tokens,
            }
        )
    return items


def _is_canonical_item(item: dict) -> bool:
    return (
        isinstance(item.get("req_idx"), int)
        and isinstance(item.get("source"), str)
        and isinstance(item.get("prompt_len"), int)
        and isinstance(item.get("prompt_token_ids"), list)
    )


def _normalize_workload_file(
    src_path: Path,
    *,
    model_path: Path,
    default_output_tokens: int,
    out_path: Path,
    limit: int | None = None,
) -> tuple[list[dict], Path]:
    """Normalize workload JSON to canonical schema, tokenizing raw `prompt` strings when needed."""
    raw_items = json.loads(src_path.read_text())
    if not isinstance(raw_items, list):
        raise ValueError(f"Workload JSON must be a list of request objects: {src_path}")
    items = raw_items[:limit] if limit is not None else raw_items
    if all(_is_canonical_item(x) for x in items):
        return items, src_path

    tokenizer = None
    normalized: list[dict] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Workload entry {idx} in {src_path} is not a JSON object")
        req_idx = item["req_idx"] if isinstance(item.get("req_idx"), int) else idx
        source = str(item.get("source") or item.get("dataset") or "unknown")
        tok_ids = item.get("prompt_token_ids")
        if tok_ids is None:
            if "prompt" not in item:
                raise ValueError(
                    f"Workload entry {idx} in {src_path} must provide `prompt_token_ids` or `prompt`."
                )
            if tokenizer is None:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
            tok_ids = [int(t) for t in tokenizer.encode(str(item["prompt"]))]
        else:
            tok_ids = [int(t) for t in tok_ids]
        normalized.append(
            {
                "req_idx": int(req_idx),
                "source": source,
                "prompt_len": len(tok_ids),
                "prompt_token_ids": tok_ids,
                "max_tokens": int(item.get("max_tokens", default_output_tokens)),
            }
        )
    out_path.write_text(json.dumps(normalized))
    print(f"[plan] Normalized {len(normalized)} entries from {src_path} -> {out_path}", flush=True)
    return normalized, out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run 8x Ascend 950DT (Lingqu 1DMESH) 4P+4D disaggregated or 8-NPU official baseline benchmarks."
    )
    p.add_argument("--system", choices=list(SYSTEM_MAP), default="4p4d", help="System configuration to benchmark.")
    p.add_argument("--mode", choices=["online", "offline"], default="online", help="Online Poisson arrival or offline closed-loop mode.")
    p.add_argument("--qkv-comp", type=int, choices=[0, 1], default=1, help="28-core v41f_qkv_lora lossless 0.5x BF16 q_a_norm compensation.")
    p.add_argument("--treespark", type=int, choices=[0, 1], default=1, help="Enable TreeSpark NPUGraph padding-slot multi-branch verification on 4D.")
    p.add_argument("--d-slots", type=int, default=12, help="Concurrent decode slots per D rank on 4D (total = 4 * d_slots).")
    p.add_argument("--qps", type=float, nargs="+", default=None, help="Target QPS list for --mode online.")
    p.add_argument("--concurrency", type=int, nargs="+", default=None, help="Concurrency cap list for --mode offline.")
    p.add_argument("--engine-bs", type=int, default=None, help="Official 8-NPU colocated max_num_seqs per NPU (default: 20 online, 64 offline).")
    p.add_argument("--output-tokens", type=int, default=128, help="Fixed greedy decode length per request.")
    p.add_argument("--limit-requests", type=int, default=None, help="Optional request cap for fast smoke tests.")
    p.add_argument("--dummy", action="store_true", help="Use load_format=dummy (synthetic weights) for fast functional verification.")
    p.add_argument(
        "--official-runtime",
        type=Path,
        default=DEFAULT_OFFICIAL_ROOT,
        help="Isolated official baseline runtime directory built by scripts/build_official_baseline.sh.",
    )
    p.add_argument(
        "--model",
        type=Path,
        default=Path(os.environ.get("DEEPINFER_MODEL_DIR", os.environ.get("DEEPINFER_HF_MODEL_DIR", "/models/DeepSeek-V4.1-Flash-1017"))),
    )
    p.add_argument("--workload", type=Path, default=Path(os.environ.get("BENCH_WORKLOAD", "/datasets/workload_eval.json")))
    p.add_argument("--warmup", type=Path, default=Path(os.environ.get("BENCH_WARMUP", "/datasets/workload_warmup.json")))
    p.add_argument("--output-dir", type=Path, default=None, help="Run output directory.")
    p.add_argument("--skip-npu-check", action="store_true", help="Skip npu-smi preflight check.")
    p.add_argument("--dry-run", action="store_true", help="Generate plan and run directory without launching NPUs.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    label, case, system_name = SYSTEM_MAP[args.system]
    use_official = label == "official_baseline"
    official_rt = args.official_runtime.resolve()
    if use_official and not args.dry_run and not (official_rt / "src").is_dir():
        raise FileNotFoundError(
            f"Official baseline runtime not found at {official_rt}. "
            f"Build it first via: bash scripts/build_official_baseline.sh {official_rt}"
        )

    engine_bs = args.engine_bs or (20 if args.mode == "online" else 64)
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
        max_cap = max((int(k) for k in (args.concurrency or DEFAULT_OFFLINE_CAPS)), default=32) if args.mode == "offline" else 32
        syn_n = args.limit_requests or max(32, max_cap)
        workload_path = run_dir / "synthetic_workload.json"
        workload_path.write_text(json.dumps(_make_synthetic_dataset(syn_n, output_tokens=args.output_tokens, seed=101)))
        print(f"[plan] Generated synthetic workload ({syn_n} prompts) at {workload_path}", flush=True)
    if not warmup_path.exists():
        warmup_path = run_dir / "synthetic_warmup.json"
        warmup_path.write_text(
            json.dumps(_make_synthetic_dataset(32, output_tokens=args.output_tokens, seed=202, short_len=512, long_len=2048))
        )
        print(f"[plan] Generated synthetic warmup (32 prompts) at {warmup_path}", flush=True)

    prompts, workload_path = _normalize_workload_file(
        workload_path,
        model_path=args.model.resolve(),
        default_output_tokens=args.output_tokens,
        out_path=run_dir / "normalized_workload.json",
        limit=args.limit_requests,
    )
    _, warmup_path = _normalize_workload_file(
        warmup_path,
        model_path=args.model.resolve(),
        default_output_tokens=args.output_tokens,
        out_path=run_dir / "normalized_warmup.json",
    )
    n_req = len(prompts)

    if args.mode == "offline":
        sweeps = args.concurrency or DEFAULT_OFFLINE_CAPS
        # Offset offline point IDs above online indices (0..49) so prefix-isolation tokens stay disjoint.
        points = [50 + int(k) for k in sweeps]
    else:
        sweeps = args.qps or DEFAULT_ONLINE_QPS
        points = list(range(len(sweeps)))

    plan = {
        "label": label,
        "case": case,
        "system": system_name,
        "mode": args.mode,
        "repo_root": str(official_rt if use_official else PROJECT_ROOT),
        "engine_bs": engine_bs,
        "d_slots": 0 if use_official else args.d_slots,
        "qkv_comp": 0 if use_official else args.qkv_comp,
        "treespark": 0 if use_official else args.treespark,
        "dummy": bool(args.dummy),
        "qps_list": sweeps,
        "points": points,
        "seed_override": [None] * len(sweeps),
        "num_requests_per_qps": n_req,
        "output_tokens_per_request": args.output_tokens,
        "mean_prompt_tokens": sum(int(x["prompt_len"]) for x in prompts) / max(n_req, 1),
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
    if args.mode == "offline":
        (run_dir / ADMISSIONS_FILE).write_bytes(init_closed_loop_admissions([int(k) for k in sweeps], n_req))

    print(
        f"[plan] run_dir={run_dir} system={system_name} mode={args.mode} n_req={n_req} points={sweeps}",
        flush=True,
    )
    if args.dry_run:
        print("[dry-run] Plan prepared; exiting without launching NPUs.", flush=True)
        return

    if not args.skip_npu_check:
        _check_npus_idle()

    env = os.environ.copy()
    env["DEEPINFER_ACCELERATOR"] = "ascend"
    env["DEEPINFER_HF_MODEL_DIR"] = str(args.model.resolve())
    env["DEEPINFER_BENCH_RUN_DIR"] = str(run_dir)
    orig_pythonpath = env.get("PYTHONPATH", "")
    suffix = f":{orig_pythonpath}" if orig_pythonpath else ""
    if use_official:
        env["PYTHONPATH"] = f"{official_rt / 'src'}:{official_rt / 'site'}:{PROJECT_ROOT / 'examples'}:{PROJECT_ROOT}{suffix}"
    else:
        env["PYTHONPATH"] = f"{PROJECT_ROOT}:{PROJECT_ROOT / 'examples'}{suffix}"

    cmd = [sys.executable, "-u", str(BENCH_DIR / "_dt950_worker.py")]
    print("[exec]", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=run_dir, env=env)
    (run_dir / "exit_code").write_text(f"{res.returncode}\n")
    if res.returncode != 0:
        raise SystemExit(res.returncode)


if __name__ == "__main__":
    main()
