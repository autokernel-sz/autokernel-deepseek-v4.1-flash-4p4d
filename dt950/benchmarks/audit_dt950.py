#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent post-run auditor for 8x Ascend 950DT (Lingqu 1DMESH) 4P+4D and Official Baseline benchmarks."""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np


def _validate_closed_loop_admissions(
    blob: bytes,
    point_idx: int,
    cap: int,
    num_requests: int,
    records_sorted: list[dict[str, Any]],
    saved_summary: dict[str, Any],
) -> dict[str, Any]:
    offset = point_idx * (8 + 16 * num_requests)
    (admitted,) = struct.unpack_from("<Q", blob, offset)
    assert admitted == num_requests, f"point {point_idx}: incomplete admissions {admitted}/{num_requests}"
    entries = [struct.unpack_from("<dq", blob, offset + 8 + 16 * j) for j in range(num_requests)]
    assert entries[:cap] == [(0.0, -1)] * cap, f"point {point_idx}: invalid initial cap admissions"
    arr = [at for at, _ in entries]
    assert arr == sorted(arr), f"point {point_idx}: non-monotonic admission timestamps"
    seen: set[int] = set()
    refill_lags_ms: list[float] = []
    for j, (at, src_req) in enumerate(entries[cap:], cap):
        assert 0 <= src_req < j and src_req not in seen, f"point {point_idx}: invalid refill source {src_req}"
        seen.add(src_req)
        refill_lags_ms.append(1000.0 * (at - records_sorted[src_req]["emit_s"][-1]))
    if refill_lags_ms:
        assert min(refill_lags_ms) >= -1e-6, f"point {point_idx}: negative refill lag"

    last = [r["emit_s"][-1] for r in records_sorted]
    cur = peak = 0
    for _, delta in sorted([(t, 1) for t in arr] + [(t, -1) for t in last]):
        cur += delta
        assert 0 <= cur <= cap, f"point {point_idx}: concurrency {cur} exceeded cap {cap}"
        peak = max(peak, cur)
    assert cur == 0 and peak <= cap
    return {
        "cap": cap,
        "peak_inflight": peak,
        "refill_p99_ms": round(float(np.percentile(refill_lags_ms, 99)), 4) if refill_lags_ms else 0.0,
        "refill_max_ms": round(max(refill_lags_ms), 4) if refill_lags_ms else 0.0,
        "saved_dual_sla": bool(saved_summary.get("dual_sla", False)),
    }


def audit_point_file(
    path: Path,
    expected_n: int,
    expected_out: int,
    *,
    point_idx: int = 0,
    admissions_blob: bytes | None = None,
) -> dict[str, Any]:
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
        assert len(ts) == expected_out and len(toks) == expected_out, f"req {r['req_idx']}: bad output len"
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

    saved = data["summary"]
    assert abs(saved["wall_elapsed_s"] - max_end) < 1e-3, f"wall mismatch: {saved['wall_elapsed_s']} vs {max_end}"
    assert abs(saved["slo_attainment_strict_streaming_pct"] - strict_pct) < 1e-4, "strict pct mismatch"
    assert abs(saved["decode_p50"] - dec_p50) < 1e-3, "decode_p50 mismatch"

    dual_sla_55 = bool(dec_p50 >= 55.0 and s_p90 <= 2000.0 and l_p90 <= 4000.0)
    out: dict[str, Any] = {
        "file": path.name,
        "target_load": saved["target_qps"],
        "n": expected_n,
        "wall_s": round(max_end, 3),
        "req_s": round(ach_req_s, 3),
        "goodput_strict_req_s": round(ach_req_s * strict_pct / 100.0, 3),
        "strict_pct": round(strict_pct, 2),
        "relaxed_pct": round(relaxed_pct, 2),
        "fails": {"ttft_s": ttft_fail_s, "ttft_l": ttft_fail_l, "tpot": tpot_fail, "itl": itl_fail},
        "in_tok_s_npu": round(total_in / max_end / 8.0, 2),
        "out_tok_s_npu": round(total_out / max_end / 8.0, 2),
        "decode_p50": round(dec_p50, 2),
        "decode_p10": round(float(np.percentile(speeds, 10)), 2),
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
        "short_ttft_p90_ms": round(s_p90, 2),
        "long_ttft_p90_ms": round(l_p90, 2),
        "tpot_p90_ms": round(float(np.percentile(tpots, 90)), 2),
        "p95_itl_p90_ms": round(float(np.percentile(p95_itls, 90)), 2),
        "e2e_p50_ms": round(float(np.percentile(e2es, 50)), 2),
        "dual_sla_55": dual_sla_55,
        "mean_inflight": round(inflight_sum / max_end, 2),
        "mean_streams": round(stream_sum / max_end, 2),
    }
    if admissions_blob is not None and saved.get("batch_cap") is not None:
        loop_info = _validate_closed_loop_admissions(
            admissions_blob, point_idx, int(saved["batch_cap"]), expected_n, recs, saved
        )
        assert loop_info["saved_dual_sla"] == dual_sla_55
        out["closed_loop"] = loop_info
    return out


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
        assert rt["keep"] == 140 and rt["yoco"] == "compact", f"Bad YoCo setting in {rt_p.name}"
        rt_summary.append(
            {
                "mode": rt["mode"],
                "rank": rt["rank"],
                "keep": rt["keep"],
                "window": rt["window"],
                "scheduler": rt.get("scheduler"),
            }
        )

    def _point_index(path: Path) -> tuple[int, str]:
        m = re.match(r"^dt950_bench_(\d+)_qps", path.name)
        return (int(m.group(1)), path.name) if m else (10**9, path.name)

    adm_path = run_dir / "admissions.bin"
    adm_blob = adm_path.read_bytes() if (plan.get("mode") == "offline" and adm_path.exists()) else None
    pts = sorted(run_dir.glob("dt950_bench_*_qps*.json"), key=_point_index)
    audited = [
        audit_point_file(
            p,
            plan["num_requests_per_qps"],
            plan["output_tokens_per_request"],
            point_idx=_point_index(p)[0] if _point_index(p)[0] < 10**9 else idx,
            admissions_blob=adm_blob,
        )
        for idx, p in enumerate(pts)
    ]
    res: dict[str, Any] = {
        "run_dir": str(run_dir),
        "system": plan["system"],
        "label": plan["label"],
        "mode": plan["mode"],
        "runtimes": rt_summary,
        "points": audited,
    }
    if not pts:
        res["note"] = "No per-request dt950_bench_*_qps*.json files found (summary-only archive directory)."
    return res


def audit_summary_json(
    summary_path: Path,
    *,
    expected_test_sha256: set[str] | None = None,
    expected_warm_sha256: str | None = None,
) -> dict[str, Any]:
    doc = json.loads(summary_path.read_text())
    if expected_test_sha256:
        assert doc["test_sha256"] in expected_test_sha256, f"Dataset SHA-256 mismatch: {doc['test_sha256']}"
    if expected_warm_sha256:
        assert doc["warm_sha256"] == expected_warm_sha256, f"Warmup SHA-256 mismatch: {doc['warm_sha256']}"
    mode = doc["mode"]
    req_key = "num_requests_per_qps" if "num_requests_per_qps" in doc else "num_requests_per_cap"
    n_req = int(doc[req_key])
    out_toks = int(doc["output_tokens_per_request"])
    for rt in doc.get("runtime", []):
        assert rt["keep"] == 140 and rt["yoco"] == "compact", f"Unexpected YoCo config in {summary_path.name}"
    verified_pts = []
    for pt in doc["points"]:
        ach = float(pt["achieved_req_s"])
        dec_p50 = float(pt["decode_p50"])
        s_p90 = float(pt["sharegpt_ttft_p90_ms"])
        l_p90 = float(pt["longbench_ttft_p90_ms"])
        assert int(pt["output_tokens"]) == n_req * out_toks, f"Output token count mismatch at {pt['point']}"
        assert bool(pt["sla55"]) == (dec_p50 >= 55.0), f"sla55 flag mismatch at {pt['point']}"
        dual_sla = bool(dec_p50 >= 55.0 and s_p90 <= 2000.0 and l_p90 <= 4000.0)
        if "dual_sla" in pt:
            assert bool(pt["dual_sla"]) == dual_sla, f"Dual-SLA flag mismatch at {pt['point']}"
        entry: dict[str, Any] = {
            "point": pt["point"],
            "load": pt.get("qps", pt.get("cap")),
            "achieved_req_s": round(ach, 3),
        }
        if "slo_attainment_strict_streaming_pct" in pt:
            strict_pct = float(pt["slo_attainment_strict_streaming_pct"])
            goodput = float(pt["effective_goodput_req_s_strict"])
            assert abs(goodput - ach * strict_pct / 100.0) < 0.05, f"Goodput invariant mismatch at {pt['point']}"
            entry["goodput_strict_req_s"] = round(goodput, 3)
            entry["strict_pct"] = round(strict_pct, 2)
        entry.update(
            {
                "decode_p50": round(dec_p50, 2),
                "short_ttft_p90_ms": round(s_p90, 2),
                "long_ttft_p90_ms": round(l_p90, 2),
                "out_tok_s_npu": round(float(pt["output_per_npu"]), 2),
                "dual_sla_55": dual_sla,
            }
        )
        verified_pts.append(entry)
    return {
        "summary_file": str(summary_path),
        "system": doc["system"],
        "label": doc["label"],
        "mode": mode,
        "num_points": len(verified_pts),
        "verified": True,
        "points": verified_pts,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Verify Ascend 950DT benchmark run directories or curated summary JSONs.")
    p.add_argument("targets", nargs="+", type=Path, help="Benchmark run directories (with plan.json) or summary JSON files.")
    p.add_argument("--expected-test-sha256", nargs="*", default=None)
    p.add_argument("--expected-warm-sha256", type=str, default=None)
    args = p.parse_args()
    expected_tests = set(args.expected_test_sha256) if args.expected_test_sha256 else None
    runs = []
    for t in args.targets:
        if t.is_file() and t.suffix == ".json":
            runs.append(audit_summary_json(t, expected_test_sha256=expected_tests, expected_warm_sha256=args.expected_warm_sha256))
        else:
            runs.append(audit_run_dir(t, expected_test_sha256=expected_tests, expected_warm_sha256=args.expected_warm_sha256))
    print(json.dumps({"runs": runs}, indent=2))


if __name__ == "__main__":
    main()
