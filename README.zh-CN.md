# AutoKernel · DeepSeek-V4.1-Flash 4P+4D

[English](README.md) · [NVIDIA B200](b200/README.md) · [昇腾 950DT](dt950/README.md)

AutoKernel 在单台服务器上运行 DeepSeek-V4.1-Flash-1017，支持 8 张 NVIDIA B200 或 8 张昇腾 950DT。四张卡为新请求做预填充，另外四张卡继续为已有请求生成 token。

两组卡在 YoCo 第 20 层交接。以 8K 输入为例，预填充组会传送 KV 缓存、滑动窗口状态和最后 140 个 token 的激活值。解码组用这 140 个 token 完成剩余的预填充，之后每步解码都运行完整模型。

![四张预填充卡向四张解码卡传输 KV 缓存、滑动窗口状态和最多 140 个 token 的激活值。](docs/4p4d.svg)

## 性能

智子芯元团队使用 KernelCAT，针对两个平台分别优化了显存分配、请求组批和算子。归档测试使用 ShareGPT 和 LongBench 混合请求，在同一台八卡服务器上对比 DeepInfer 混部基线与 4P+4D 方案。

在线**有效吞吐**指每秒完成且首字延迟、平均每个输出 token 的耗时、P95 输出间隔均达标的请求数。一个档位至少有 90% 的请求达标，才算通过。

离线测试要求短、长输入的首字延迟 P90 分别不超过 2 秒和 4 秒。Dual-SLA-55 和 Dual-SLA-100 还要求单请求解码速度中位数分别达到 55 和 100 token/秒。

### 昇腾 950DT · 每条请求输出 128 个 token

| 指标 | DeepInfer | 4P+4D | 相对表现 |
| --- | ---: | ---: | ---: |
| 各自最高达标档位的有效吞吐（请求/秒） | 3.64（3.8 QPS） | **12.22（13 QPS）** | **3.36 倍** |
| 达标率为 90% 时的估算请求到达率（QPS） | 5.14 | **13.14** | 约 2.56 倍 |
| 满足 Dual-SLA-55 的离线每卡峰值输出吞吐（token/秒） | 149.21 | **188.30** | **+26.2%** |
| 满足 Dual-SLA-55 的最高实测并发（路） | 23 | **39** | +69.6% |

同为 **10 QPS** 时，每 1,000 条请求中，首字超时从 391 条降至 0 条，整体达标率从 60.9% 升至 99.5%。单请求解码速度中位数从 122.45 降至 62.49 token/秒。

90% 达标率对应的请求到达率由相邻实测点线性插值得出，2.56 倍按表中显示的 QPS 计算。

[950DT 评测条件](dt950/README.md#benchmarks) · [在线数据](dt950/results/online/online.csv) · [离线数据](dt950/results/offline/offline.csv)

### NVIDIA B200 · 每条请求输出 512 个 token

| 指标 | DeepInfer（8K/i4） | 4P+4D | 相对表现 |
| --- | ---: | ---: | ---: |
| 最高达标档位的请求到达率（QPS） | 62 | **86** | +38.7% |
| 在线峰值有效吞吐（请求/秒） | 54.13 | **68.28** | +26.1% |
| 满足 Dual-SLA-100 的离线每卡峰值输出吞吐（token/秒） | 3,161.05 | **4,438.02** | +40.4% |
| 满足 Dual-SLA-100 的最高实测并发（路） | 320 | **448** | +40.0% |

同为 **68 QPS** 时，调优后的 DeepInfer 基线达标率为 56%，4P+4D 为 100%。在[输出 128 个 token 的另一组测试](b200/results/out128/)中，在线峰值有效吞吐从 68.82 增至 83.95 请求/秒（+22.0%）。

[B200 评测条件](b200/README.md#benchmarks) · [512 token 测试数据](b200/results/out512/)

## 快速开始

在仓库根目录用 Docker Compose 运行对应平台的命令。将 `MODEL_DIR` 改为存放 `config.json` 和分词器的目录。下面的测试使用合成权重和提示词，跑完后自动退出，结果写入对应平台的 `runs/` 目录。

### NVIDIA B200 · Linux amd64

需要 [8 张通过 NVLink 互联的 B200](b200/docs/HARDWARE.md)，并安装 NVIDIA Container Toolkit。

```bash
image=autokernel-opensource.tencentcloudcr.com/deepinfer-opensource/autokernel-deepseek-v4.1-flash-b200-4p4d:ccab93a
docker pull "$image"

MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 IMAGE_TAG="$image" \
  docker compose -f b200/docker/docker-compose.yml run --rm --pull never autokernel-4p4d \
  python benchmarks/run_b200_bench.py --system 4p4d --mode offline \
  --concurrency 16 --limit-requests 32 --output-tokens 16 --dummy
```

### 华为昇腾 950DT · Linux arm64

需要 [8 张接入同一层灵衢网络的 950DT](dt950/docs/HARDWARE.md)。Compose 会启动特权容器，共享宿主机的 `/dev/shm`，请为它预留至少 256 GiB。

```bash
image=autokernel-opensource.tencentcloudcr.com/deepinfer-opensource/autokernel-deepseek-v4.1-flash-dt950-4p4d:latest
docker pull "$image"

MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 IMAGE_TAG="$image" \
  docker compose -f dt950/docker/docker-compose.yml run --rm --pull never autokernel-4p4d \
  python benchmarks/run_dt950_bench.py --system 4p4d --mode offline \
  --concurrency 8 --limit-requests 16 --output-tokens 16 --dummy
```

<details>
<summary>按摘要拉取，固定镜像版本</summary>

```bash
docker pull autokernel-opensource.tencentcloudcr.com/deepinfer-opensource/autokernel-deepseek-v4.1-flash-b200-4p4d@sha256:aabbbc3ef2da62fe995c6e2e1cafbecc0fe96774a7496a5ba7ebfe5e18324b32
docker pull autokernel-opensource.tencentcloudcr.com/deepinfer-opensource/autokernel-deepseek-v4.1-flash-dt950-4p4d@sha256:5a09b35dba887c194645afe19493319e29824336568d16f07161cc465bf49e35
```

</details>

## 开发与验证

没有加速卡时，运行 `./images/build.sh cpu` 可以测试两套调度器并生成压测计划，跳过实际推理。

用当前源码构建镜像，执行 `./images/build.sh b200` 或 `./images/build.sh dt950`。运行本地镜像时，跳过拉取步骤，删去上面命令中的 `IMAGE_TAG="$image"`，Compose 会使用本地的 `:local` 标签。

[B200 镜像](images/b200/README.md)已通过 13 项 CPU 测试。950DT 镜像已核对架构和清单。表中的性能数据来自此前的测试归档，两份镜像仍需在各自的八卡机器上验收。

[Apache 2.0](LICENSE) · 基于 [DeepSeek DeepInfer](https://github.com/deepseek-ai/DeepInfer) 开发。上游声明见 [B200](b200/NOTICE) 和 [950DT](dt950/NOTICE)。
