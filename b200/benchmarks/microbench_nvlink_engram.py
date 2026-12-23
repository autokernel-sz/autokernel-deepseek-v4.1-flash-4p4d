#!/usr/bin/env python3
"""Bit-exactness verification and latency microbenchmark for NvlinkEngramBuffer."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import statistics
import time
from pathlib import Path


def _worker(rank: int, world_size: int, master_port: int, out_q: mp.Queue) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)

    import torch
    import torch.distributed as dist

    from deepinfer.disagg.nvlink_engram import NvlinkEngramBuffer

    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    group = dist.new_group(list(range(world_size)))

    num_layers = 2
    n_local = 4096
    hidden = 256
    num_entries_per_token = 16
    num_sf_packs = 2
    max_num_tokens = 14848
    shapes = [1, 17, 64, 1024, 14848]

    buf = NvlinkEngramBuffer(
        engram_group=group,
        num_entries_per_layer=[n_local] * num_layers,
        hidden_size=hidden,
        max_num_tokens=max_num_tokens,
        num_entries_per_token=num_entries_per_token,
        dtype=torch.float8_e4m3fn,
        num_sf_packs=num_sf_packs,
    )

    gen = torch.Generator(device="cpu").manual_seed(12345)
    full_data_u8 = [
        torch.randint(0, 256, (world_size * n_local, hidden), dtype=torch.uint8, generator=gen)
        for _ in range(num_layers)
    ]
    full_sf = [
        torch.randint(-2**31, 2**31 - 1, (world_size * n_local, num_sf_packs), dtype=torch.int32, generator=gen)
        for _ in range(num_layers)
    ]

    local_storages = [
        full_data_u8[l][rank * n_local : (rank + 1) * n_local].view(torch.float8_e4m3fn).contiguous()
        for l in range(num_layers)
    ]
    buf.write(local_storages, full_sf)

    all_data_exact = True
    all_sf_exact = True
    idx_gen = torch.Generator(device="cpu").manual_seed(999 + rank)

    for num_tokens in shapes:
        # Include valid cross-rank indices and negative padding indices (-1).
        idx_cpu = torch.randint(
            -8,
            world_size * n_local,
            (num_layers, num_tokens, num_entries_per_token),
            dtype=torch.int32,
            generator=idx_gen,
        )
        idx_gpu = idx_cpu.cuda(rank)
        hooks = buf.fetch(idx_gpu, use_tma_aligned_col_major_sf=True)
        torch.cuda.synchronize(rank)

        for l in range(num_layers):
            fetched_fp8, fetched_sf = hooks[l]()
            got_u8 = fetched_fp8.view(torch.uint8).cpu().view(num_tokens, num_entries_per_token, hidden)
            got_sf = fetched_sf.cpu().view(num_tokens, num_entries_per_token, num_sf_packs)

            idx_l = idx_cpu[l].long()
            valid = idx_l >= 0
            safe_idx = idx_l.clamp(min=0)
            exp_u8 = full_data_u8[l][safe_idx]
            exp_u8 = torch.where(valid.unsqueeze(-1), exp_u8, torch.zeros_like(exp_u8))
            exp_sf = full_sf[l][safe_idx]
            exp_sf = torch.where(valid.unsqueeze(-1), exp_sf, torch.zeros_like(exp_sf))

            if not torch.equal(got_u8, exp_u8):
                all_data_exact = False
            if not torch.equal(got_sf, exp_sf):
                all_sf_exact = False

    assert all_data_exact, f"Rank {rank}: FP8 data mismatch"
    assert all_sf_exact, f"Rank {rank}: TMA scale-factor mismatch"

    timings: dict[str, dict[str, float]] = {}
    for tag, num_tokens in [("T64_decode", 64), ("T14848_prefill", 14848)]:
        idx_gpu = torch.randint(
            0,
            world_size * n_local,
            (num_layers, num_tokens, num_entries_per_token),
            dtype=torch.int32,
            device=f"cuda:{rank}",
        )
        for _ in range(10):
            buf.fetch(idx_gpu, use_tma_aligned_col_major_sf=True)
        torch.cuda.synchronize(rank)
        dist.barrier(group=group)

        samples_ms = []
        for _ in range(50):
            t0 = time.perf_counter()
            buf.fetch(idx_gpu, use_tma_aligned_col_major_sf=True)
            torch.cuda.synchronize(rank)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
        timings[tag] = {"nvlink_direct_ms": round(statistics.median(samples_ms), 4)}

    buf.destroy()
    dist.barrier(group=group)
    if rank == 0:
        props = torch.cuda.get_device_properties(0)
        out_q.put(
            {
                "hardware": f"{world_size}x {props.name} ({props.total_memory / (1024**3):.2f} GiB HBM/GPU)",
                "world_size": world_size,
                "num_layers": num_layers,
                "hidden": hidden,
                "num_entries_per_token": num_entries_per_token,
                "dtype": "float8_e4m3fn + UE8M0 TMA col-major SF (num_sf_packs=2)",
                "shapes_verified_bit_exact": shapes,
                "bit_exact_fp8_data": all_data_exact,
                "bit_exact_tma_sf": all_sf_exact,
                "timings_ms": timings,
            }
        )
    dist.destroy_process_group()


def main() -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "4"))
    master_port = int(os.environ.get("MASTER_PORT", "29610"))
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(r, world_size, master_port, out_q))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    result = out_q.get(timeout=300)
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs), f"Worker failed: {[p.exitcode for p in procs]}"

    print(json.dumps(result, indent=2))
    out_path = Path(
        os.environ.get(
            "MICROBENCH_OUT",
            Path(__file__).resolve().parent.parent / "runs" / "microbenchmarks" / "nvlink_engram_exact.json",
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
