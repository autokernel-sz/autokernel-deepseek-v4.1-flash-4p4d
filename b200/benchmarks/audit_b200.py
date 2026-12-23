#!/usr/bin/env python3
"""Independent post-run auditor for NVIDIA B200 DeepInfer benchmarks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def audit_point_file(path: Path, expected_n: int, expected_out: int) -> dict[str, Any]:
    data = json.loads(path.read_text())
    recs = sorted(data["records"], key=lambda r: r["req_idx"])
    assert len(recs) == expected_n, f"{path.name}: expected {expected_n} records, got {len(recs)}"
    assert [r["req_idx"] for r in recs] == list(range(expected_n)), f"{path.name}: non-contiguous req_idx"

    ttfts, tpots, p95_itls, max_itls, short_ttfts, long_ttfts, speeds, e2es = [], [], [], [], [], [], [], []
    strict_pass = relaxed_pass = 0
    ttft_fail_s = ttft_fail_l = tpot_fail = itl_fail = 0
    total_in = total_out = 0
    max_end = 0.0
    inflight_sum = stream_sum = 0.0

    for r in recs:
        ts = r["emit_s"]
        toks = r["tokens"]
        assert len(ts) == expected_out and len(toks) == expected_out, f"req {r['req_idx']}: bad len"
        planned = float(r["planned_s"])
        ttft = (ts[0] - planned) * 1000.0
        tpot = ((ts[-1] - ts[0]) * 1000.0) / max(len(ts) - 1, 1)
        step_itls = [(ts[k] - ts[k - 1]) * 1000.0 for k in range(1, len(ts)) if (ts[k] - ts[k - 1]) > 1e-5]
        if not step_itls:
            step_itls = [tpot]
        p95_itl = float(np.percentile(step_itls, 95))
        max_itl = float(np.max(step_itls))
        spd = (len(ts) - 1) / max(ts[-1] - ts[0], 1e-6)
        e2e = (ts[-1] - planned) * 1000.0

        is_long = int(r["prompt_len"]) > 4096
        ttfts.append(ttft)
        tpots.append(tpot)
        p95_itls.append(p95_itl)
        max_itls.append(max_itl)
        speeds.append(spd)
        e2es.append(e2e)
        if is_long:
            long_ttfts.append(ttft)
        else:
            short_ttfts.append(ttft)

        ok_ttft = ttft <= (4000.0 if is_long else 2000.0)
        ok_tpot = tpot <= 35.0
        ok_itl = p95_itl <= 120.0
        if not ok_ttft:
            if is_long:
                ttft_fail_l += 1
            else:
                ttft_fail_s += 1
        if not ok_tpot:
            tpot_fail += 1
        if not ok_itl:
            itl_fail += 1
        if ok_ttft and ok_tpot and ok_itl:
            strict_pass += 1
        if ttft <= (4500.0 if is_long else 2500.0) and tpot <= 40.0:
            relaxed_pass += 1

        total_in += int(r["prompt_len"])
        total_out += len(toks)
        max_end = max(max_end, ts[-1])
        inflight_sum += ts[-1] - planned
        stream_sum += ts[-1] - ts[0]

    strict_pct = 100.0 * strict_pass / expected_n
    relaxed_pct = 100.0 * relaxed_pass / expected_n
    dec_p50 = float(np.percentile(speeds, 50))
    s_p90 = float(np.percentile(short_ttfts, 90)) if short_ttfts else 0.0
    l_p90 = float(np.percentile(long_ttfts, 90)) if long_ttfts else 0.0
    ach_req_s = expected_n / max_end

    # Cross-check against saved summary
    saved = data["summary"]
    assert abs(saved["wall_elapsed_s"] - max_end) < 1e-3, f"wall mismatch: {saved['wall_elapsed_s']} vs {max_end}"
    assert abs(saved["slo_attainment_strict_streaming_pct"] - strict_pct) < 1e-4, "strict pct mismatch"
    assert abs(saved["decode_p50"] - dec_p50) < 1e-3, "decode_p50 mismatch"

    return {
        "file": path.name,
        "target_qps": saved["target_qps"],
        "n": expected_n,
        "wall_s": round(max_end, 3),
        "req_s": round(ach_req_s, 3),
        "goodput_strict_req_s": round(ach_req_s * strict_pct / 100.0, 3),
        "strict_pct": round(strict_pct, 2),
        "relaxed_pct": round(relaxed_pct, 2),
        "fails": {"ttft_s": ttft_fail_s, "ttft_l": ttft_fail_l, "tpot": tpot_fail, "itl": itl_fail},
        "in_tok_s_gpu": round(total_in / max_end / 8.0, 2),
        "out_tok_s_gpu": round(total_out / max_end / 8.0, 2),
        "decode_p50": round(dec_p50, 2),
        "decode_p10": round(float(np.percentile(speeds, 10)), 2),
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
        "short_ttft_p90_ms": round(s_p90, 2),
        "long_ttft_p90_ms": round(l_p90, 2),
        "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2),
        "p95_itl_p90_ms": round(float(np.percentile(p95_itls, 90)), 2),
        "e2e_p50_ms": round(float(np.percentile(e2es, 50)), 2),
        "dual_sla_100": bool(dec_p50 >= 100.0 and s_p90 <= 2000.0 and l_p90 <= 4000.0),
        "mean_inflight": round(inflight_sum / max_end, 2),
        "mean_streams": round(stream_sum / max_end, 2),
    }


def audit_run_dir(
    run_dir: Path,
    *,
    expected_test_sha256: set[str] | None = None,
    expected_warm_sha256: str | None = None,
) -> dict[str, Any]:
    plan = json.loads((run_dir / "plan.json").read_text())
    if expected_test_sha256:
        assert plan["test_sha256"] in expected_test_sha256, f"Dataset SHA-256 mismatch: {plan['test_sha256']}"
    if expected_warm_sha256:
        assert plan["warm_sha256"] == expected_warm_sha256, f"Warmup SHA-256 mismatch: {plan['warm_sha256']}"

    runtimes = sorted(run_dir.glob("runtime_*.json"))
    rt_summary = []
    for rt_p in runtimes:
        rt = json.loads(rt_p.read_text())
        assert rt["keep"] == 140 and rt["yoco"] == "compact", f"Bad YoCo in {rt_p.name}"
        if plan["label"] in ("O", "baseline") and not str(plan["repo_root"]).startswith("<"):
            assert Path(rt["paths"]["deepinfer"]).is_relative_to(Path(plan["repo_root"])), (
                f"Repo mismatch in {rt_p.name}: {rt['paths']['deepinfer']}"
            )
        rt_summary.append({
            "mode": rt["mode"], "rank": rt["rank"], "layers": rt["num_layers"],
            "qkv_fused": rt["qkv_fused"], "wvo_fused": rt["wvo_fused"],
            "engram_gpu": rt["engram_gpu"], "blocks": rt["num_gpu_blocks"],
        })

    pts = sorted(run_dir.glob("b200_bench_*_qps*.json"))
    audited = [audit_point_file(p, plan["num_requests_per_qps"], plan["output_tokens_per_request"]) for p in pts]
    res: dict[str, Any] = {
        "run_dir": str(run_dir),
        "system": plan["system"],
        "label": plan["label"],
        "mode": plan["mode"],
        "runtimes": rt_summary,
        "points": audited,
    }
    if not pts:
        res["note"] = "No per-request b200_bench_*_qps*.json files found (summary-only archive directory)."
    return res


def compare_tokens(file_a: Path, file_b: Path) -> dict[str, Any]:
    da = json.loads(file_a.read_text())
    db = json.loads(file_b.read_text())
    ra = sorted(da["records"], key=lambda r: r["req_idx"])
    rb = sorted(db["records"], key=lambda r: r["req_idx"])
    assert len(ra) == len(rb)
    seq_exact = tok_exact = first_tok_exact = prefix4_exact = total_toks = 0
    ttft_faster_b = e2e_faster_b = 0
    first_diffs = []
    for a, b in zip(ra, rb):
        assert a["req_idx"] == b["req_idx"]
        ta, tb = a["tokens"], b["tokens"]
        assert len(ta) == len(tb)
        total_toks += len(ta)
        if ta and ta[0] == tb[0]:
            first_tok_exact += 1
        k_pref = min(4, len(ta))
        if k_pref > 0 and ta[:k_pref] == tb[:k_pref]:
            prefix4_exact += 1
        matches = sum(1 for x, y in zip(ta, tb) if x == y)
        tok_exact += matches
        if matches == len(ta):
            seq_exact += 1
        elif len(first_diffs) < 10:
            pos = next(i for i, (x, y) in enumerate(zip(ta, tb)) if x != y)
            first_diffs.append(
                {"req_idx": a["req_idx"], "prompt_len": a["prompt_len"], "first_diff_pos": pos, "tok_a": ta[pos], "tok_b": tb[pos]}
            )
        if b["ttft_ms"] < a["ttft_ms"]:
            ttft_faster_b += 1
        e2e_a = (a["emit_s"][-1] - a["planned_s"]) * 1000.0
        e2e_b = (b["emit_s"][-1] - b["planned_s"]) * 1000.0
        if e2e_b < e2e_a:
            e2e_faster_b += 1
    return {
        "file_a": str(file_a),
        "file_b": str(file_b),
        "num_requests": len(ra),
        "total_tokens": total_toks,
        "first_token_exact_count": first_tok_exact,
        "first_token_exact_pct": round(100.0 * first_tok_exact / len(ra), 4),
        "prefix4_exact_count": prefix4_exact,
        "prefix4_exact_pct": round(100.0 * prefix4_exact / len(ra), 4),
        "exact_sequences": seq_exact,
        "exact_sequence_pct": round(100.0 * seq_exact / len(ra), 4),
        "exact_tokens": tok_exact,
        "exact_token_pct": round(100.0 * tok_exact / total_toks, 6),
        "b_ttft_faster_count": ttft_faster_b,
        "b_e2e_faster_count": e2e_faster_b,
        "sample_diffs": first_diffs,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Verify raw per-request benchmark outputs and optional token parity.")
    p.add_argument("dirs", nargs="*", type=Path, help="Benchmark run directories containing plan.json and b200_bench_*_qps*.json.")
    p.add_argument("--compare-tokens", nargs=2, type=Path, default=None, help="Two per-request JSON files to check greedy token parity.")
    p.add_argument("--expected-test-sha256", nargs="*", default=None, help="Optional expected workload SHA-256 digest(s).")
    p.add_argument("--expected-warm-sha256", type=str, default=None, help="Optional expected warmup SHA-256 digest.")
    args = p.parse_args()
    out = {}
    expected_tests = set(args.expected_test_sha256) if args.expected_test_sha256 else None
    if args.dirs:
        out["runs"] = [
            audit_run_dir(d, expected_test_sha256=expected_tests, expected_warm_sha256=args.expected_warm_sha256)
            for d in args.dirs
        ]
    if args.compare_tokens:
        out["parity"] = compare_tokens(args.compare_tokens[0], args.compare_tokens[1])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
