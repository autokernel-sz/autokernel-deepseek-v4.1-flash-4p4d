# DeepSeek-V4.1-Flash on NVIDIA B200

[Overview](../README.md) · [Quick start](#quick-start) · [Hardware](docs/HARDWARE.md) · [Benchmarks](#benchmarks) · [Results](results/)

The B200 implementation packs prompts across four prefill GPUs and transfers the KV cache and YoCo activations over NVLink 5.0. The other four GPUs run the consumer tail and decode with CUDA Graphs.

## Quick start

### 1. Start a container

Run the following from `b200/`. The Compose file uses all eight GPUs.

For a smoke test you only need `config.json` and the tokenizer. For a full run, point `MODEL_DIR` at the checkpoint and run `export DATASET_DIR=/path/to/datasets` before starting Compose. That directory should contain `workload_eval.json` and `workload_warmup.json`.

```bash
image=autokernel-opensource.tencentcloudcr.com/deepinfer-opensource/autokernel-deepseek-v4.1-flash-b200-4p4d:ccab93a
docker pull "$image"

MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 IMAGE_TAG="$image" \
  docker compose -f docker/docker-compose.yml run --rm --pull never autokernel-4p4d
```

<details>
<summary>Use docker run without Compose</summary>

Use the same `image` variable as above.

```bash
docker run --rm -it --gpus all --ipc=host --net=host \
  --shm-size=256g --ulimit memlock=-1 --ulimit stack=67108864 \
  --cap-add=IPC_LOCK --cap-add=SYS_NICE --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -v /path/to/DeepSeek-V4.1-Flash-1017:/models/DeepSeek-V4.1-Flash-1017:ro \
  -v /path/to/datasets:/datasets:ro \
  -v "$PWD/runs:/workspace/autokernel-deepseek-v4.1-flash-b200-4p4d/runs" \
  "$image"
```

</details>

<details>
<summary>Build from source or include the upstream baseline</summary>

For the `--system official` comparison, include the patched baseline when you build. Omit the build argument for a standard build.

```bash
docker build -f docker/Dockerfile --build-arg INCLUDE_OFFICIAL_BASELINE=1 \
  -t autokernel-deepseek-v4.1-flash-b200-4p4d:local .
```

To use this local build, run the Compose command above without `IMAGE_TAG="$image"`.

For a bare-metal build, run these commands from `b200/`.

```bash
export DEEPINFER_ACCELERATOR=nvidia
./build.sh
# Optional patched upstream baseline checkout:
git clone https://github.com/deepseek-ai/DeepInfer.git ../official_baseline
git -C ../official_baseline checkout cdd32f0
git -C ../official_baseline apply "$PWD/patches/official_baseline.patch"
(cd ../official_baseline && DEEPINFER_ACCELERATOR=nvidia ./build.sh)
```

</details>

### 2. Run benchmarks

Run these commands inside the container. Start with the smoke test. The runner prints the output directory. On the host, look under `b200/runs/` for `b200_bench.json` and the per-request files.

```bash
python benchmarks/run_b200_bench.py \
  --system 4p4d --mode offline --concurrency 16 \
  --limit-requests 32 --output-tokens 16 --dummy
```

<details>
<summary>Real weights, baseline comparisons and audits</summary>

```bash
# 4P+4D Prefill-heavy Online (out=128)
python benchmarks/run_b200_bench.py \
  --system 4p4d --mode online \
  --pack-max-seqs 12 --pack-min-budget 12288 \
  --d-slots 72 --d-zos 1 --engram-gpu 1 --engram-nvlink 1 \
  --output-tokens 128 --qps 62 70 74 78 82 86 90 \
  --workload /datasets/workload_eval.json \
  --warmup /datasets/workload_warmup.json

# 4P+4D Balanced Offline (out=512)
python benchmarks/run_b200_bench.py \
  --system 4p4d --mode offline \
  --pack-max-seqs 12 --pack-min-budget 12288 \
  --d-slots 112 --d-zos 1 --engram-gpu 1 --engram-nvlink 1 \
  --output-tokens 512 --concurrency 64 128 192 256 320 384 448 \
  --workload /datasets/workload_eval.json \
  --limit-requests 2000 \
  --warmup /datasets/workload_warmup.json

# Patched Upstream 8-GPU Colocated Baseline (O_mb8192_i4, out=128 Online)
python benchmarks/run_b200_bench.py \
  --system official --mode online \
  --baseline-pcie-engram 1 --baseline-fix-empty-decode 1 \
  --baseline-max-consec-prefills 1 --baseline-max-batched-tokens 8192 \
  --baseline-prefill-interval 4 --baseline-prefill-any-interval 8 \
  --output-tokens 128 --qps 44 54 58 62 66 70 74 \
  --workload /datasets/workload_eval.json \
  --warmup /datasets/workload_warmup.json

# Microbenchmarks & Independent Post-Run Audit
python benchmarks/microbench_nvlink_engram.py
python benchmarks/microbench_sm100_qkv_lora.py
python benchmarks/microbench_sm100_cold_l2.py
RUN_DIR=/path/to/run  # Use the directory printed by the benchmark.
python benchmarks/audit_b200.py "$RUN_DIR"
```

Workloads are JSON arrays of tokenized prompts. Supply both the evaluation and warmup files. The original datasets are not included.

```json
[{"req_idx": 0, "source": "sharegpt", "prompt_len": 3, "prompt_token_ids": [101, 202, 303]}]
```

</details>

## Benchmarks

The [archive](results/) contains summaries, runtime metadata, microbenchmarks and audit reports. Recomputing individual request latencies requires a new run.

- **Comparison**: Full-stack `4P+4D` (`A_4p4d`) vs. tuned 8-GPU colocated upstream `DeepInfer@cdd32f0` (`O_mb8192_i4`, `O_mb6144_i4`, `O_mb8192_i8`) equipped with 8× PCIe Gen5 x16 Host-DDR Engram and scheduler fixes via [`patches/official_baseline.patch`](patches/official_baseline.patch).
- **SLOs**:
  - **Strict Streaming SLO** (passing threshold `≥ 90%`): Short prompt (`≤ 4096`) `TTFT ≤ 2,000 ms`, Long prompt (`> 4096`) `TTFT ≤ 4,000 ms`, `TPOT ≤ 35 ms`, `p95_itl ≤ 120 ms`.
  - **Dual-SLA-100**: `decode_p50 ≥ 100 tok/s` with `Short TTFT P90 ≤ 2,000 ms` and `Long TTFT P90 ≤ 4,000 ms`.
  - Strict goodput counts requests meeting all three streaming limits per second. Total throughput counts every completed request. Per-GPU output equals total throughput × output length / 8. Online ITL ranges cover load points with at least 90% attainment.

### 1. Prefill-Heavy Workload (`out = 128`, 75% ShareGPT + 25% LongBench, `mean_prompt = 4,241`)
Online `N = 4,000` / Offline `N = 3,000`:

| Metric | `O_mb8192_i4` (8-GPU Colocated `8K/i4`) | `O_mb6144_i4` (8-GPU Colocated `6K/i4`) | **`A_4p4d` (4P+4D Disaggregated)** |
| :--- | :---: | :---: | :---: |
| **Online `≥90%` SLO QPS** | `74.0 QPS` (`99.95%`) | `70.0 QPS` (`94.33%`) | **`90.0 QPS`** (`100.00%`) |
| **Online Peak Strict Goodput** | `68.82 req/s` (`300.9K tok/s`) | `61.42 req/s` | **`83.95 req/s`** (`367.0K tok/s`) |
| **Online `Dual-SLA-100` Limit (Strict Goodput)** | N/A (`81.2–98.7 tok/s`) | `58.0 QPS` (`55.29 req/s`) | **`90.0 QPS`** (`83.95 req/s`, `149.9 tok/s`) |
| **Online `p95_itl P90` / `MaxITL P90`** | `83.8–100.9` / `108.4–141.7 ms` | `61.1–80.6` / `85.6–113.3 ms` | **`29.0–32.1` / `39.5–46.2 ms`** |
| **Offline Peak Throughput / Goodput** | `75.15 / 74.35 req/s` (`@192`) | `67.41 / 63.49 req/s` | **`84.12 / 84.12 req/s`** (`@192`, `100%`) |
| **Offline `Dual-SLA-100` Peak (Strict Goodput)** | `41.16 req/s` (`@64`) | `54.14 req/s` (`@96`) | **`84.12 req/s`** (`@192`, `145.2 tok/s`) |

### 2. Balanced Workload (`out = 512`, approximately 75% ShareGPT + 25% LongBench)

The [512-token runs](results/out512/) used 2,500 requests per online load point (mean prompt 4,263 tokens) and 2,000 per offline concurrency (mean prompt 4,241 tokens). The following comparisons use the tuned 8K/i4 baseline.

- **Online.** The highest load with at least 90% of requests meeting the strict streaming limits rose from 62 to 86 QPS (+38.7%). Peak goodput rose from 54.13 to 68.28 req/s (+26.1%). The peak on 4P+4D occurred at 78 QPS. At 86 QPS, 91.36% of requests passed and goodput was 62.56 req/s.
- **At 68 QPS.** Attainment rose from [56% on DeepInfer](results/out512/O_mb8192_i4_online/b200_bench.json) to [100% on 4P+4D](results/out512/A_4p4d_online/b200_bench.json), a gain of 44 percentage points. All 2,500 requests on 4P+4D met their TTFT limits.
- **Offline.** The highest tested concurrency meeting Dual-SLA-100 rose from [320](results/out512/O_mb8192_i4_offline/b200_bench.json) to [448](results/out512/A_4p4d_offline/b200_bench.json) (+40.0%). At those points, total output per GPU rose from 3,161.05 to 4,438.02 tokens/s (**+40.4%**). Counting only requests that met all strict streaming limits gives 45.44 to 66.88 req/s (**+47.2%**).

The [extended online sweep](results/out512/A_4p4d_online_ext/b200_bench.json) covers 82, 86 and 90 QPS.

| Metric | `O_mb8192_i4` (8-GPU Colocated `8K/i4`) | `O_mb8192_i8` (8-GPU Colocated `8K/i8`) | **`A_4p4d` (4P+4D Disaggregated)** |
| :--- | :---: | :---: | :---: |
| **Online `≥90%` SLO QPS** | `62.0 QPS` (`100.00%`) | `56.0 QPS` (`94.60%`) | **`86.0 QPS`** (`91.36%`, `82 QPS` `100%`) |
| **Online Peak Strict Goodput** | `54.13 req/s` (`27.7K out/s`) | `44.74 req/s` | **`68.28 req/s`** (`35.0K out/s`) |
| **Online `Dual-SLA-100` Limit (Strict Goodput)** | `50.0 QPS` (`44.97 req/s`) | `56.0 QPS` (`44.74 req/s`) | **`82.0 QPS`** (`68.21 req/s`, `114.3 tok/s`) |
| **Online `p95_itl P90` / `MaxITL P90`** | `89.2–107.9` / `126.1–161.0 ms` | `84.8–93.8` / `125.6–142.7 ms` | **`32.7–48.8` / `53.5–70.0 ms`** |
| **Offline Peak Throughput / Goodput** | `49.39 / 45.44 req/s` (`@320`) | `48.84 / 43.98 req/s` | **`69.34 / 66.88 req/s`** (`@448`, `96.45%`) |
| **Offline `Dual-SLA-100` Peak (Strict Goodput)** | `45.44 req/s` (`@320`) | `43.98 req/s` (`@256`) | **`66.88 req/s`** (`@448`, `115.9 tok/s`) |

**Token Parity**: Full greedy decoding comparison (`N=3,000`, `out=128`, `conc=192`) between `A_4p4d` and `O_mb8192_i4` yields `97.70%` first-token exact match and `92.47%` 4-token prefix match.

## Implementation

- The [prefill scheduler](deepinfer/disagg/adaptive_scheduler.py) packs prompts across the four GPUs and gives priority to requests nearing their first-token deadline.
- The [CUDA IPC bridge](deepinfer/disagg/nvlink_ipc_bridge.py) writes the KV cache, sliding-window state and YoCo activations to staging buffers on the decode GPUs. [Engram](deepinfer/disagg/nvlink_engram.py) keeps FP8 shards in GPU memory and reads them directly over NVLink.
- The [decode worker](benchmarks/_b200_worker.py) overlaps GPU work with CPU updates to sequence state. The [SM100 projection code](deepinfer/model_executor/models/v4_modules/v41f_projections.py) corrects the QKV scale. The [512-token runtime record](results/out512/A_4p4d_online/runtime_4d_rank0.json) shows QKV fusion enabled on all 40 decode layers. See the [kernel measurements](results/microbenchmarks/).

## Reference environment

Reference server topology and interconnect specifications are documented in [`docs/HARDWARE.md`](docs/HARDWARE.md).

- **Hardware**: 8× NVIDIA B200 (180 GB HBM3e/GPU, NVLink 5.0 / NVSwitch, 8× PCIe Gen5 x16), Dual Intel Xeon 6960P (288 threads, 1.88 TiB DDR5, SNC-3 NUMA)
- **Software**: CUDA `13.2.1`, PyTorch `2.13.0+cu132`, Python `3.12`, `deep_gemm 2.9.4+09e7d8e`, `deep_ep 2.6.0+091d508`, `deep_select 1.1.0+e90f113`, `flash_mla 1.0.0+bfba1fd`, `flash-attn-4 4.0.0b39`, `tile_kernels 0.1.dev9+g370fc7fcc`, `tilelang 0.1.15`, `nvidia-nccl-cu13 2.32.3`
- **Base Commit**: `deepseek-ai/DeepInfer@cdd32f0`

## License

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution to [DeepSeek DeepInfer](https://github.com/deepseek-ai/DeepInfer).
