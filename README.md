# AutoKernel · DeepSeek-V4.1-Flash 4P+4D

[简体中文](README.zh-CN.md) · [NVIDIA B200](b200/README.md) · [Ascend 950DT](dt950/README.md)

AutoKernel runs DeepSeek-V4.1-Flash-1017 on a single server with eight NVIDIA B200 GPUs or eight Ascend 950DT NPUs. Four devices process new prompts while the other four keep generating tokens for active requests.

The split happens at YoCo layer 20. For an 8K prompt, the decode group receives the KV cache, the sliding-window state and activations for just the last 140 tokens. It finishes prefill on that short tail, then runs the full model for each decode step.

![Four prefill devices send KV, sliding-window state and up to 140 tokens of activations to four decode devices.](docs/4p4d.svg)

## Performance

We used KernelCAT to tune memory placement, batching and kernels for each platform. The archived tests compare 4P+4D with a colocated DeepInfer baseline on the same eight devices, using a mix of ShareGPT and LongBench prompts.

Online **goodput** counts requests per second that meet the limits on first-token latency, average time per output token and P95 inter-token gap. A load point passes when at least 90% of requests qualify.

Offline, both platforms require P90 first-token latency of at most 2 s for short prompts and 4 s for long ones. Dual-SLA-55 and Dual-SLA-100 also require median decode speeds of at least 55 and 100 tokens/s per request, respectively.

### Ascend 950DT · 128 output tokens

| Metric | DeepInfer | 4P+4D | Change |
| --- | ---: | ---: | ---: |
| Goodput at the highest passing load (req/s) | 3.64 at 3.8 QPS | **12.22 at 13 QPS** | **3.36×** |
| Estimated arrival rate at 90% attainment (QPS) | 5.14 | **13.14** | ≈2.56× |
| Peak offline output per NPU under Dual-SLA-55 (tokens/s) | 149.21 | **188.30** | **+26.2%** |
| Highest tested concurrency meeting Dual-SLA-55 | 23 | **39** | +69.6% |

At **10 QPS**, first-token timeouts fell from 391 to 0 per 1,000 requests. Overall attainment rose from 60.9% to 99.5%. Median decode speed fell from 122.45 to 62.49 tokens/s per request.

The 90% crossing uses linear interpolation. The 2.56× ratio uses the displayed QPS values.

[950DT results and thresholds](dt950/README.md#benchmarks) · [Online data](dt950/results/online/online.csv) · [Offline data](dt950/results/offline/offline.csv)

### NVIDIA B200 · 512 output tokens

| Metric | DeepInfer (8K/i4) | 4P+4D | Change |
| --- | ---: | ---: | ---: |
| Highest passing arrival rate (QPS) | 62 | **86** | +38.7% |
| Peak online goodput (req/s) | 54.13 | **68.28** | +26.1% |
| Peak offline output per GPU under Dual-SLA-100 (tokens/s) | 3,161.05 | **4,438.02** | +40.4% |
| Highest tested concurrency meeting Dual-SLA-100 | 320 | **448** | +40.0% |

At **68 QPS**, 100% of 4P+4D requests met the latency limits, up from 56% on the tuned baseline. With [128 output tokens](b200/results/out128/), peak online goodput rose from 68.82 to 83.95 req/s (+22.0%).

[B200 results and thresholds](b200/README.md#benchmarks) · [512-token data](b200/results/out512/)

## Quick start

Run one of the examples from the repository root with Docker Compose. Set `MODEL_DIR` to the directory containing `config.json` and the tokenizer. The smoke test runs with synthetic weights and prompts, then exits. Results go to the platform's `runs/` directory.

### NVIDIA B200 · Linux amd64

Use [eight B200 GPUs with NVLink](b200/docs/HARDWARE.md) and the NVIDIA Container Toolkit.

```bash
image=autokernel-opensource.tencentcloudcr.com/deepinfer-opensource/autokernel-deepseek-v4.1-flash-b200-4p4d:ccab93a
docker pull "$image"

MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 IMAGE_TAG="$image" \
  docker compose -f b200/docker/docker-compose.yml run --rm --pull never autokernel-4p4d \
  python benchmarks/run_b200_bench.py --system 4p4d --mode offline \
  --concurrency 16 --limit-requests 32 --output-tokens 16 --dummy
```

### Huawei Ascend 950DT · Linux arm64

Use [eight 950DT NPUs on a single Lingqu mesh](dt950/docs/HARDWARE.md). The Compose file runs a privileged container and uses the host's `/dev/shm`. Reserve at least 256 GiB there.

```bash
image=autokernel-opensource.tencentcloudcr.com/deepinfer-opensource/autokernel-deepseek-v4.1-flash-dt950-4p4d:latest
docker pull "$image"

MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 IMAGE_TAG="$image" \
  docker compose -f dt950/docker/docker-compose.yml run --rm --pull never autokernel-4p4d \
  python benchmarks/run_dt950_bench.py --system 4p4d --mode offline \
  --concurrency 8 --limit-requests 16 --output-tokens 16 --dummy
```

<details>
<summary>Pull by digest to pin a build</summary>

```bash
docker pull autokernel-opensource.tencentcloudcr.com/deepinfer-opensource/autokernel-deepseek-v4.1-flash-b200-4p4d@sha256:aabbbc3ef2da62fe995c6e2e1cafbecc0fe96774a7496a5ba7ebfe5e18324b32
docker pull autokernel-opensource.tencentcloudcr.com/deepinfer-opensource/autokernel-deepseek-v4.1-flash-dt950-4p4d@sha256:5a09b35dba887c194645afe19493319e29824336568d16f07161cc465bf49e35
```

</details>

## Development

Without accelerators, run `./images/build.sh cpu` to test both schedulers and generate benchmark plans. This skips inference.

To build from the current checkout, run `./images/build.sh b200` or `./images/build.sh dt950`. For the local build, omit the pull step and the `IMAGE_TAG` override above. Compose will use the `:local` tag.

The [B200 image](images/b200/README.md) passed 13 CPU tests. We checked the 950DT image manifest and architecture. The numbers above come from earlier runs. Both images still need an eight-device run.

[Apache 2.0](LICENSE) · Based on [DeepSeek DeepInfer](https://github.com/deepseek-ai/DeepInfer). See the [B200](b200/NOTICE) and [950DT](dt950/NOTICE) notices.
