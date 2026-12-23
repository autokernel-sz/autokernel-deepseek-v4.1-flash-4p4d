#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Accuracy and NPUGraph latency microbenchmark for 28-core v41f_qkv_lora with lossless 0.5x BF16 q_a_norm compensation."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def quantize_mx_fp8(values):
    import torch

    values = values.cpu().to(torch.bfloat16)
    groups = values.float().reshape(*values.shape[:-1], values.size(-1) // 32, 32)
    scales = torch.exp2(torch.ceil(torch.log2(groups.abs().amax(-1).clamp_min(1e-4) / 448.0)))
    quant = (groups / scales.unsqueeze(-1)).reshape(values.shape).to(torch.float8_e4m3fn)
    exp = (scales.view(torch.int32) >> 23) & 255
    packed_sf = (exp[..., ::2] | (exp[..., 1::2] << 8)).to(torch.int16)
    return quant, packed_sf


def make_fp8_pair(shape: tuple[int, ...], device: str = "npu"):
    import torch

    rows, cols = shape[-2], shape[-1] // 64
    data = torch.empty(shape, dtype=torch.float8_e4m3fn, device=device)
    sf = torch.empty((*shape[:-2], cols, rows), dtype=torch.int16, device=device).mT
    return data, sf


def fill_fp8_pair(pair, seed: int, cache: dict | None = None) -> None:
    import torch

    key = (tuple(pair[0].shape), seed)
    if cache is None or key not in cache:
        gen = torch.Generator().manual_seed(seed)
        values = torch.randn(pair[0].shape, generator=gen, dtype=torch.bfloat16)
        quantized = quantize_mx_fp8(values)
        if cache is not None:
            cache[key] = quantized
    else:
        quantized = cache[key]
    pair[0].copy_(quantized[0])
    pair[1].copy_(quantized[1])


def make_qkv_case(m: int, n: int, weight_cache: dict) -> dict:
    import torch

    num_pages = (m + 127) // 128 + 1
    c = dict(
        x=make_fp8_pair((m, 5120)),
        qkv_weight=make_fp8_pair((1792, 5120)),
        q_b_weight=make_fp8_pair((n, 1280)),
        q_norm_weight=torch.empty((1280,), dtype=torch.bfloat16, device="npu"),
        kv_norm_weight=torch.empty((512,), dtype=torch.bfloat16, device="npu"),
        positions=torch.arange(m, dtype=torch.int32, device="npu"),
        cos_sin=torch.empty((512, 64), dtype=torch.float32, device="npu"),
        slots=torch.arange(m, dtype=torch.int32, device="npu"),
        q=torch.empty((m, n), dtype=torch.bfloat16, device="npu"),
        cache=torch.empty((num_pages, 128, 1, 528), dtype=torch.uint8, device="npu"),
        eps=1e-20,
    )
    for idx, key in enumerate(("x", "qkv_weight", "q_b_weight")):
        fill_fp8_pair(c[key], 2026 + idx, weight_cache if key != "x" else None)
    gen = torch.Generator().manual_seed(2026)
    for key in ("q_norm_weight", "kv_norm_weight"):
        c[key].copy_(torch.randn(c[key].shape, generator=gen, dtype=torch.bfloat16))
    angles = torch.randn((512, 32), generator=gen)
    c["cos_sin"].copy_(torch.cat((angles.cos(), angles.sin()), dim=1))
    c["cache"].fill_(0x35)
    return c


def timed(graph, reps: int = 96) -> float:
    import torch

    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        graph.replay()
    torch.npu.synchronize()
    return 1e6 * (time.perf_counter() - t0) / reps


def capture(fn):
    import torch

    for _ in range(3):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        fn()
    timed(g, 8)
    return g


def bench_qkv_shape(m: int, n: int, weight_cache: dict) -> dict:
    import deep_gemm
    import torch
    from deepinfer.model_executor.layers.layernorm import RMSNorm
    from deepinfer.model_executor.models.v4_modules.attn import V4Attention

    c = make_qkv_case(m, n, weight_cache)
    original = c["q_norm_weight"]
    half = original * 0.5
    assert torch.equal((half * 2.0).cpu(), original.cpu())

    norm = SimpleNamespace(weight=original, variance_epsilon=c["eps"], use_fp8=True, out_scale=1.0)
    meta = SimpleNamespace(is_prompt=False, positions=c["positions"], slot_mapping_store_swa=c["slots"])
    layer = SimpleNamespace(
        kv_swa_norm=SimpleNamespace(weight=c["kv_norm_weight"], variance_epsilon=c["eps"]),
        rotary_emb=SimpleNamespace(is_neox_style=False, cos_sin_cache=c["cos_sin"]),
        swa_cache_num_per_channels=32,
        qk_rope_head_dim=64,
        qk_head_dim=512,
    )
    c["q_norm_weight"] = half
    mid = torch.empty((m, 1792), dtype=torch.bfloat16, device="npu")
    kv_stream = torch.npu.Stream()

    def plain():
        deep_gemm.fp8_fp4_gemm_nt(c["x"], c["qkv_weight"], mid, None, recipe=(1, 1, 32))
        qa, kv = mid.split([1280, 512], dim=-1)
        main = torch.npu.current_stream()
        kv_stream.wait_stream(main)
        with torch.npu.stream(kv_stream):
            V4Attention._prepare_swa_kv(layer, kv, c["cache"], meta, False)
        quant = RMSNorm.forward(norm, qa)
        deep_gemm.fp8_fp4_gemm_nt(quant, c["q_b_weight"], c["q"], None, recipe=(1, 1, 32))
        main.wait_stream(kv_stream)

    def fused():
        deep_gemm.experimental.v41f_qkv_lora(**c)

    g_plain, g_fused = capture(plain), capture(fused)
    mismatches = []
    for flip_sign in (False, True):
        if flip_sign:
            c["x"][0].view(torch.uint8).bitwise_xor_(128)
        values = []
        for g in (g_plain, g_fused):
            c["q"].fill_(float("nan"))
            c["cache"].fill_(0x35)
            g.replay()
            values.append([c["q"].cpu().clone(), c["cache"].cpu().clone()])
        assert all(torch.isfinite(x[0].float()).all() for x in values)
        mismatches.append([int((x != y).sum()) for x, y in zip(*values)])

    left, right = [], []
    for _ in range(3):
        left.append(timed(g_plain))
        right.append(timed(g_fused))
        right.append(timed(g_fused))
        left.append(timed(g_plain))
    u, v = statistics.median(left), statistics.median(right)
    return dict(
        m=m,
        n=n,
        plain_us=round(u, 3),
        fused_us=round(v, 3),
        speedup=round(u / v, 4),
        mismatches=mismatches,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="28-core v41f_qkv_lora NPUGraph microbenchmark on Ascend 950DT.")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--output-json", type=Path, default=REPO_ROOT / "runs/microbench_28c_qkv_lora.json")
    args = p.parse_args()

    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("DEEPINFER_ACCELERATOR", "ascend")
    import deep_gemm
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    torch.set_num_threads(8)
    assert deep_gemm.get_num_sms() == 28, f"Expected 28 AI cores on Ascend 950DT, got {deep_gemm.get_num_sms()}"

    weights: dict = {}
    rows = []
    with torch.inference_mode():
        for m in [8, 16, 24, 32, 40, 48, 56, 64, 72, 96, 192]:
            for n in (32768, 36864):
                row = bench_qkv_shape(m, n, weights)
                rows.append(row)
                print(f"[m={m:3d}, n={n}] plain={row['plain_us']:.2f}us fused={row['fused_us']:.2f}us speedup={row['speedup']:.3f}x mismatches={row['mismatches']}", flush=True)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Saved results to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
