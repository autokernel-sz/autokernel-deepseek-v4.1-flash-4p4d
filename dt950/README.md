# DeepSeek-V4.1-Flash on Huawei Ascend 950DT

[Overview](../README.md) · [Quick start](#quick-start) · [Hardware](docs/HARDWARE.md) · [Benchmarks](#benchmarks) · [Results](results/)

The 950DT implementation transfers the KV cache and YoCo activations over four Lingqu links using HCCL. The eight NPUs share a 189 GiB Engram table in host memory.

## Quick start

### 1. Start a container

Run the following from `dt950/`. The Compose file uses a privileged container and mounts the Ascend drivers from the host. Check the device paths and reserve at least 256 GiB in the host’s `/dev/shm`.

For a smoke test you only need `config.json` and the tokenizer. For a full run, point `MODEL_DIR` at the checkpoint and run `export DATASET_DIR=/path/to/datasets` before starting Compose. That directory should contain `workload_eval.json` and `workload_warmup.json`.

```bash
image=autokernel-opensource.tencentcloudcr.com/deepinfer-opensource/autokernel-deepseek-v4.1-flash-dt950-4p4d:latest
docker pull "$image"

MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 IMAGE_TAG="$image" \
  docker compose -f docker/docker-compose.yml run --rm --pull never autokernel-4p4d
```

<details>
<summary>Use docker run without Compose</summary>

Use the same `image` variable as above.

```bash
docker run --rm -it --runtime=runc --ipc=host --net=host --privileged \
  --shm-size=256g --ulimit memlock=-1 --ulimit stack=67108864 \
  --device=/dev/davinci0 --device=/dev/davinci1 --device=/dev/davinci2 --device=/dev/davinci3 \
  --device=/dev/davinci4 --device=/dev/davinci5 --device=/dev/davinci6 --device=/dev/davinci7 \
  --device=/dev/davinci_manager --device=/dev/hisi_hdc --device=/dev/ummu --device=/dev/uburma \
  --device=/dev/ubcore --device=/dev/ubmempfd --device=/dev/ubagg \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /path/to/DeepSeek-V4.1-Flash-1017:/models/DeepSeek-V4.1-Flash-1017:ro \
  -v /path/to/datasets:/datasets:ro \
  -v "$PWD/runs:/workspace/autokernel-deepseek-v4.1-flash-dt950-4p4d/runs" \
  "$image"
```

</details>

<details>
<summary>Build from source or include the upstream baseline</summary>

For the `--system official` comparison, include the patched baseline when you build. Omit the build argument for a standard build.

```bash
docker build -f docker/Dockerfile --build-arg INCLUDE_OFFICIAL_BASELINE=1 \
  -t autokernel-deepseek-v4.1-flash-dt950-4p4d:local .
```

To use this local build, run the Compose command above without `IMAGE_TAG="$image"`.

For a bare-metal build, use CANN `9.2.1`, Python `3.12` and GCC `13.4+` on `aarch64`.

```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
export DEEPINFER_ACCELERATOR=ascend
./build.sh

# Optional isolated upstream baseline runtime for `--system official`:
bash scripts/build_official_baseline.sh /opt/official_baseline
```

</details>

### 2. Run benchmarks

Run these commands inside the container. Start with the smoke test. The runner prints the output directory. On the host, look under `dt950/runs/` for `dt950_bench.json` and the per-request files.

```bash
python benchmarks/run_dt950_bench.py \
  --system 4p4d --mode offline --concurrency 8 \
  --limit-requests 16 --output-tokens 16 --dummy
```

<details>
<summary>Real weights, baseline comparisons and audits</summary>

```bash
# 4P+4D Online Poisson Serving Sweep (out=128)
python benchmarks/run_dt950_bench.py \
  --system 4p4d --mode online \
  --d-slots 12 --qkv-comp 1 --treespark 1 \
  --output-tokens 128 --qps 0.4 0.8 1.4 2.0 2.8 3.8 5.2 7.2 10.0 10.5 11.0 11.25 11.5 11.75 12.0 12.5 13.0 14.0 16.0 20.0 \
  --workload /datasets/workload_eval.json \
  --warmup /datasets/workload_warmup.json

# 4P+4D Offline Closed-Loop Concurrency Sweep (out=128)
python benchmarks/run_dt950_bench.py \
  --system 4p4d --mode offline \
  --d-slots 12 --qkv-comp 1 --treespark 1 \
  --output-tokens 128 --concurrency 8 16 24 32 33 34 35 36 37 38 39 40 48 \
  --workload /datasets/workload_eval.json \
  --warmup /datasets/workload_warmup.json

# Patched Upstream 8-NPU Colocated Baseline (official_baseline)
python benchmarks/run_dt950_bench.py \
  --system official --mode online \
  --official-runtime /opt/official_baseline \
  --output-tokens 128 --qps 0.4 0.8 1.4 2.0 2.8 3.8 5.2 7.2 10.0 10.5 11.0 11.25 11.5 11.75 12.0 12.5 13.0 14.0 16.0 20.0 \
  --workload /datasets/workload_eval.json \
  --warmup /datasets/workload_warmup.json

# Microbenchmarks, Unit Tests & Independent Audit
python benchmarks/microbench_lingqu_p2p.py --model_name /models/DeepSeek-V4.1-Flash-1017
python benchmarks/microbench_engram_ub_embed.py --model_name /models/DeepSeek-V4.1-Flash-1017
python benchmarks/microbench_28c_qkv_lora.py
python -m pytest -v tests/unit/
RUN_DIR=/path/to/run  # Use the directory printed by the benchmark.
python benchmarks/audit_dt950.py "$RUN_DIR"
```

Workloads are JSON arrays. You can supply token IDs or a raw `prompt` string. If a request includes `max_tokens`, match it to `--output-tokens` so the runner and auditor use the same length. The original datasets are not included.

```json
[{"req_idx": 0, "source": "ShareGPT", "prompt_len": 3, "prompt_token_ids": [101, 202, 303]}]
```

</details>

## Benchmarks

Both systems ran DeepSeek-V4.1-Flash-1017 on one eight-NPU server. Each load point used 1,000 requests (750 ShareGPT, 250 LongBench), a mean prompt length of 4,241 tokens, and 128 output tokens per request. The runner adds two isolation tokens per prompt. Per-card throughput divides the server total by eight.

The baseline uses [DeepInfer at `68f0edbe`](https://github.com/deepseek-ai/DeepInfer/commit/68f0edbe) with the [950DT compatibility patch](patches/official_baseline.patch). It stages Engram weights in host RAM during loading, keeps them sharded in HBM at runtime and uses the default scheduler intervals of 70/100. See the [baseline build script](scripts/build_official_baseline.sh).

### Online

The runner simulates Poisson arrivals. Time to first token (TTFT) starts at the scheduled arrival and includes engine queueing. Each request must meet all three limits.

- TTFT ≤ 2 s for inputs of at most 4,096 tokens, or ≤ 4 s for longer inputs.
- Mean time per output token (TPOT) ≤ 35 ms.
- P95 inter-token gap ≤ 120 ms. The runner groups tokens emitted in the same step.

Goodput is the number of passing requests divided by elapsed time. We also require at least 90% of requests to pass when choosing the highest qualifying load.

| [Online measurements](results/online/online.csv) | DeepInfer | 4P+4D |
| --- | ---: | ---: |
| Highest passing load | 3.8 QPS | 13.0 QPS |
| Attainment at that load | 97.2% | 97.0% |
| Goodput at that load | 3.64 req/s | **12.22 req/s (3.36×)** |
| Peak goodput across all loads | 5.88 req/s at 10 QPS | **12.22 req/s at 13 QPS (2.08×)** |
| Estimated arrival rate at 90% attainment | 5.14 QPS | 13.14 QPS |

The highest passing arrival rates differ by 3.42× (13.0 / 3.8). Counting completed requests that met the targets at those two points gives 3.36×. Including every tested load gives 2.08× because the baseline reached its peak goodput at 10 QPS, where only 60.9% of requests passed.

The [90% crossing](results/online/summary.json) uses linear interpolation between 3.8 and 5.2 QPS for DeepInfer and between 13 and 14 QPS for 4P+4D. Dividing the displayed rates gives 13.14 / 5.14 ≈ **2.56×**. The unrounded baseline estimate is 5.144 QPS, giving a ratio of 2.5544×.

#### Same load, 10 QPS

| Metric | DeepInfer | 4P+4D |
| --- | ---: | ---: |
| Requests meeting all three limits | 609/1,000 | **995/1,000 (+38.6 percentage points)** |
| TTFT timeouts | 391 | **0** |
| Short / long TTFT P90 | 3,232 / 4,122 ms | 1,095 / 1,448 ms |
| Median decode speed per request | 122.45 tokens/s | 62.49 tokens/s |

All five misses on 4P+4D exceeded the TPOT limit.

### Offline

In the closed-loop test, each completed request frees a slot for a new request. **Dual-SLA-55** requires median per-request decode speed of at least 55 tokens/s and P90 TTFT of at most 2 s for short inputs and 4 s for long inputs.

| [Offline measurements](results/offline/offline.csv) | DeepInfer | 4P+4D | Change |
| --- | ---: | ---: | ---: |
| Highest passing concurrency | 23 | 39 | +69.6% |
| Peak qualifying throughput (req/s) | 9.33 | 11.77 | +26.2% |
| Input tokens/s per NPU at that point | 4,945.99 | 6,241.94 | +26.2% |
| Output tokens/s per NPU at that point | 149.21 | **188.30** | **+26.2%** |
| Unconstrained peak output tokens/s per NPU | 175.65 at 40 | 201.11 at 48 | +14.5% |

At 39 concurrent requests, 4P+4D decoded at a median 55.46 tokens/s. At 40, that dropped to 54.59 tokens/s, below the threshold. The [offline summary](results/offline/summary.json) lists the next failing points for both systems.

## Implementation

- **YoCo split.** The four prefill NPUs run layers 0–19 and write the boundary KV at layer 20. In the [8-NPU microbenchmark](results/microbenchmarks/lingqu_p2p_handoff.json), the prefill worker used 38.34 GiB for weights versus 78.66 GiB for the full model on the decode worker, a 51.3% reduction. Both used expert parallelism across four devices.
- **Memory.** All eight NPUs share one 189 GiB [Engram table](deepinfer/model_executor/models/v4_modules/engram.py) in host memory. With sharded embeddings and a 2 MiB page fallback, the [four-NPU test](results/microbenchmarks/tiered_engram_ub_embed.json) increased KV capacity from 9,414 to 49,426 blocks per NPU (5.25×). The [online run](results/online/disagg_4p4d_online.json) used 47,066 blocks per decode NPU.
- **Handoff.** The [HCCL bridge](deepinfer/disagg/hccl_bridge.py) transfers the KV cache, sliding-window state and compact activations over four Lingqu links. For 4,096 input tokens, [direct transfer took 0.75 ms](results/microbenchmarks/lingqu_p2p_handoff.json), compared with 22.43 ms for the same payload via host shared memory. The three rank-0 test cases produced matching tokens.
- **Scheduling and decode.** The [scheduler](deepinfer/disagg/adaptive_scheduler.py) groups similar prompt lengths when the queue grows. The decode worker uses [28-core QKV fusion](deepinfer/model_executor/models/v4_modules/v41f_projections.py) and [TreeSpark](deepinfer/model_executor/models/mtp/treespark.py) to verify additional drafts in unused graph slots.

## Reference environment

Reference server topology, Lingqu Unified Bus interconnect, and 4-NUMA layout are documented in [`docs/HARDWARE.md`](docs/HARDWARE.md).

- **Hardware**: 8× Huawei Ascend 950DT (`96 GiB` physical / `91.75 GiB` usable HBM per NPU, `28` AIC Cube / `56` AIVEC Vector cores, single-layer Lingqu `1DMESH` Unified Bus), Dual HiSilicon `aarch64` CPUs (`192` physical cores / `384` threads, `1.47 TiB` DDR5 across `4` NUMA nodes, `/dev/shm >= 256 GiB`)
- **Software**: `openEuler 24.03 (LTS-SP3)` (`aarch64`, Linux `6.6.0`), Ascend Driver `25.6.rc3.1`, CANN `9.2.1`, Python `3.12`, PyTorch `2.13.0+cpu` + `torch_npu 2.13.0`, `deep_gemm 0.1.6` (`DeepGEMM-Ascend`), `deep_ep 1.1.0` (`DeepEP-Ascend`), `deep_select 1.1.0`, `flash_mla 1.0.0`, `cann_shmem 1.7.0+multilink`, `tilelang 0.1.15`
- **Base Commit**: `deepseek-ai/DeepInfer@68f0edbe`

## License

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution to [DeepSeek DeepInfer](https://github.com/deepseek-ai/DeepInfer).
