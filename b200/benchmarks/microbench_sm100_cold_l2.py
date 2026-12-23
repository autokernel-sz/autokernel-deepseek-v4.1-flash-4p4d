#!/usr/bin/env python3
"""Cold-L2 multi-layer latency microbenchmark for SM100 v41f_qkv_lora vs split projection."""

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
NLAYERS = 8  # 8 * ~56 MB = ~450 MB >> 126 MB B200 L2 cache


def make_fp8(shape: tuple[int, ...]):
    t = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.02
    return tile_kernels.quant.per_token_cast(t, **get_fp8_cast_params())


def timed(g: torch.cuda.CUDAGraph, reps: int = 40) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    return 1e6 * (time.perf_counter() - t0) / (reps * NLAYERS)


def capture(fn, gstream: torch.cuda.Stream) -> torch.cuda.CUDAGraph:
    with torch.cuda.stream(gstream):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=gstream):
        fn()
    timed(g, 5)
    return g


def main() -> None:
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    gstream = torch.cuda.Stream()

    qkv_ws = [make_fp8((Q_RANK + KV_DIM, HIDDEN)) for _ in range(NLAYERS)]
    qb32_ws = [make_fp8((32768, Q_RANK)) for _ in range(NLAYERS)]
    qb36_ws = [make_fp8((36864, Q_RANK)) for _ in range(NLAYERS)]
    q_norms_orig = [(torch.randn((Q_RANK,), dtype=torch.bfloat16, device="cuda") * 0.5 + 1.0).contiguous() for _ in range(NLAYERS)]
    q_norms_half = [(w * 0.5).contiguous() for w in q_norms_orig]
    kv_norms = [(torch.randn((KV_DIM,), dtype=torch.bfloat16, device="cuda") * 0.5 + 1.0).contiguous() for _ in range(NLAYERS)]
    cos_sin = torch.randn((4096, ROPE_DIM), dtype=torch.float32, device="cuda").contiguous()

    results = []
    with torch.inference_mode():
        for m in [8, 16, 24, 32, 48, 64, 96, 128, 192, 256]:
            x_fp8 = make_fp8((m, HIDDEN))
            positions = torch.arange(m, dtype=torch.int32, device="cuda")
            slots = torch.arange(m, dtype=torch.int32, device="cuda")
            num_blocks = (m + CACHE_BLOCK_SIZE - 1) // CACHE_BLOCK_SIZE + 2
            cache_p = torch.zeros((num_blocks, CACHE_BLOCK_SIZE, 1, 528), dtype=torch.uint8, device="cuda")
            cache_f = torch.zeros_like(cache_p)
            mid = torch.empty((m, Q_RANK + KV_DIM), dtype=torch.bfloat16, device="cuda")
            kv_stream = torch.cuda.Stream()
            meta = SimpleNamespace(is_prompt=False, positions=positions, slot_mapping_store_swa=slots)
            for n, qb_ws in [(32768, qb32_ws), (36864, qb36_ws)]:
                q_p = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
                q_f = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
                norms = [SimpleNamespace(weight=w, variance_epsilon=EPS, use_fp8=True, out_scale=1.0) for w in q_norms_orig]
                layers = [
                    SimpleNamespace(
                        kv_swa_norm=SimpleNamespace(weight=w, variance_epsilon=EPS),
                        rotary_emb=SimpleNamespace(is_neox_style=False, cos_sin_cache=cos_sin),
                        swa_cache_num_per_channels=32,
                        qk_rope_head_dim=64,
                        qk_head_dim=512,
                    )
                    for w in kv_norms
                ]

                def plain() -> None:
                    for i in range(NLAYERS):
                        deep_gemm.fp8_fp4_gemm_nt(x_fp8, qkv_ws[i], mid, None, recipe=(1, 1, 32))
                        qa, kv = mid.split([Q_RANK, KV_DIM], dim=-1)
                        main_s = torch.cuda.current_stream()
                        kv_stream.wait_stream(main_s)
                        with torch.cuda.stream(kv_stream):
                            V4Attention._prepare_swa_kv(layers[i], kv, cache_p, meta, False)
                        quant = RMSNorm.forward(norms[i], qa)
                        deep_gemm.fp8_fp4_gemm_nt(quant, qb_ws[i], q_p, None, recipe=(1, 1, 32))
                        main_s.wait_stream(kv_stream)

                def fused() -> None:
                    for i in range(NLAYERS):
                        deep_gemm.experimental.v41f_qkv_lora(
                            x_fp8,
                            qkv_ws[i],
                            qb_ws[i],
                            q_norms_half[i],
                            kv_norms[i],
                            positions,
                            cos_sin,
                            slots,
                            q_f,
                            cache_f,
                            EPS,
                        )

                gp, gf = capture(plain, gstream), capture(fused, gstream)
                left, right = [], []
                for _ in range(3):
                    left.append(timed(gp))
                    right.append(timed(gf))
                    right.append(timed(gf))
                    left.append(timed(gp))
                u, v = statistics.median(left), statistics.median(right)
                results.append({"m": m, "n": n, "plain_us": round(u, 2), "fused_us": round(v, 2), "speedup": round(u / v, 4)})
                print(
                    f"[Cold-L2] M={m:3d} N={n}: plain={u:6.2f} us | fused={v:6.2f} us | speedup={u / v:.3f}x | save/40L={(u - v) * 40:.0f} us",
                    flush=True,
                )

    out_path = Path(
        os.environ.get(
            "MICROBENCH_OUT",
            Path(__file__).resolve().parent.parent / "runs" / "microbenchmarks" / "sm100_v41f_qkv_lora_cold_l2.json",
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
