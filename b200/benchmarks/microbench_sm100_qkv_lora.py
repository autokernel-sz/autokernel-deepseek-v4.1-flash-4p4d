#!/usr/bin/env python3
"""Accuracy and CUDA-Graph latency microbenchmark for SM100 v41f_qkv_lora with 0.5x BF16 q_a_norm compensation."""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import deep_gemm
import tile_kernels
import torch

from deepinfer.model_executor.layers.layernorm import RMSNorm
from deepinfer.model_executor.layers.linear import get_fp8_cast_params
from deepinfer.model_executor.models.v4_modules.attn import V4Attention

HIDDEN, Q_RANK, KV_DIM, ROPE_DIM = 5120, 1280, 512, 64
CACHE_BLOCK_SIZE = 136
EPS = 1e-20


def make_fp8_tensor(t: torch.Tensor):
    return tile_kernels.quant.per_token_cast(t, **get_fp8_cast_params())


def timed(graph: torch.cuda.CUDAGraph, reps: int = 200) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        graph.replay()
    torch.cuda.synchronize()
    return 1e6 * (time.perf_counter() - t0) / reps


def capture(fn, gstream: torch.cuda.Stream) -> torch.cuda.CUDAGraph:
    with torch.cuda.stream(gstream):
        for _ in range(5):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=gstream):
        fn()
    timed(g, 20)
    return g


def main() -> None:
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    gstream = torch.cuda.Stream()

    qkv_w = make_fp8_tensor(torch.randn((Q_RANK + KV_DIM, HIDDEN), dtype=torch.bfloat16, device="cuda") * 0.02)
    qb_weights = {
        32768: make_fp8_tensor(torch.randn((32768, Q_RANK), dtype=torch.bfloat16, device="cuda") * 0.02),
        36864: make_fp8_tensor(torch.randn((36864, Q_RANK), dtype=torch.bfloat16, device="cuda") * 0.02),
    }
    q_norm_orig = (torch.randn((Q_RANK,), dtype=torch.bfloat16, device="cuda") * 0.5 + 1.0).contiguous()
    q_norm_half = (q_norm_orig * 0.5).contiguous()
    assert torch.equal((q_norm_half * 2.0).cpu(), q_norm_orig.cpu()), "0.5x BF16 round-trip is not bit-exact"
    kv_norm_w = (torch.randn((KV_DIM,), dtype=torch.bfloat16, device="cuda") * 0.5 + 1.0).contiguous()
    cos_sin = torch.randn((4096, ROPE_DIM), dtype=torch.float32, device="cuda").contiguous()

    results = []
    with torch.inference_mode():
        for m in [8, 16, 24, 32, 48, 64, 96, 128, 192, 256]:
            x_fp8 = make_fp8_tensor(torch.randn((m, HIDDEN), dtype=torch.bfloat16, device="cuda"))
            positions = torch.arange(m, dtype=torch.int32, device="cuda")
            slots = torch.arange(m, dtype=torch.int32, device="cuda")
            num_blocks = (m + CACHE_BLOCK_SIZE - 1) // CACHE_BLOCK_SIZE + 2
            cache_plain = torch.zeros((num_blocks, CACHE_BLOCK_SIZE, 1, 528), dtype=torch.uint8, device="cuda")
            cache_fused = torch.zeros_like(cache_plain)
            mid = torch.empty((m, Q_RANK + KV_DIM), dtype=torch.bfloat16, device="cuda")
            kv_stream = torch.cuda.Stream()
            norm = SimpleNamespace(weight=q_norm_orig, variance_epsilon=EPS, use_fp8=True, out_scale=1.0)
            meta = SimpleNamespace(is_prompt=False, positions=positions, slot_mapping_store_swa=slots)
            layer = SimpleNamespace(
                kv_swa_norm=SimpleNamespace(weight=kv_norm_w, variance_epsilon=EPS),
                rotary_emb=SimpleNamespace(is_neox_style=False, cos_sin_cache=cos_sin),
                swa_cache_num_per_channels=32,
                qk_rope_head_dim=64,
                qk_head_dim=512,
            )
            for n in [32768, 36864]:
                q_plain = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
                q_fused = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
                qb_w = qb_weights[n]

                def plain() -> None:
                    deep_gemm.fp8_fp4_gemm_nt(x_fp8, qkv_w, mid, None, recipe=(1, 1, 32))
                    qa, kv = mid.split([Q_RANK, KV_DIM], dim=-1)
                    main_s = torch.cuda.current_stream()
                    kv_stream.wait_stream(main_s)
                    with torch.cuda.stream(kv_stream):
                        V4Attention._prepare_swa_kv(layer, kv, cache_plain, meta, False)
                    quant = RMSNorm.forward(norm, qa)
                    deep_gemm.fp8_fp4_gemm_nt(quant, qb_w, q_plain, None, recipe=(1, 1, 32))
                    main_s.wait_stream(kv_stream)

                def fused() -> None:
                    deep_gemm.experimental.v41f_qkv_lora(
                        x_fp8,
                        qkv_w,
                        qb_w,
                        q_norm_half,
                        kv_norm_w,
                        positions,
                        cos_sin,
                        slots,
                        q_fused,
                        cache_fused,
                        EPS,
                    )

                g_plain = capture(plain, gstream)
                g_fused = capture(fused, gstream)
                cache_plain.fill_(0x35)
                cache_fused.fill_(0x35)
                q_plain.fill_(float("nan"))
                q_fused.fill_(float("nan"))
                g_plain.replay()
                g_fused.replay()
                torch.cuda.synchronize()
                q_diff = (q_plain.float() - q_fused.float()).abs().max().item()
                q_rel = ((q_plain.float() - q_fused.float()).pow(2).sum() / (q_plain.float().pow(2).sum() + 1e-12)).sqrt().item()
                q_exact_mismatch = int((q_plain != q_fused).sum().item())
                c_mismatch = int((cache_plain != cache_fused).sum().item())

                left, right = [], []
                for _ in range(3):
                    left.append(timed(g_plain))
                    right.append(timed(g_fused))
                    right.append(timed(g_fused))
                    left.append(timed(g_plain))
                u, v = statistics.median(left), statistics.median(right)
                row = {
                    "m": m,
                    "n": n,
                    "plain_us": round(u, 2),
                    "fused_us": round(v, 2),
                    "speedup": round(u / v, 4),
                    "q_max_abs_diff": round(q_diff, 6),
                    "q_rel_l2": round(q_rel, 6),
                    "q_exact_mismatches": q_exact_mismatch,
                    "cache_byte_mismatches": c_mismatch,
                }
                results.append(row)
                print(
                    f"M={m:3d} N={n}: plain={u:6.2f} us | fused={v:6.2f} us | speedup={u / v:.3f}x | "
                    f"q_mismatch={q_exact_mismatch} | q_rel_l2={q_rel:.2e} | cache_diff={c_mismatch}",
                    flush=True,
                )

    out_path = Path(
        os.environ.get(
            "MICROBENCH_OUT",
            Path(__file__).resolve().parent.parent / "runs" / "microbenchmarks" / "sm100_v41f_qkv_lora.json",
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
