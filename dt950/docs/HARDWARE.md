# Reference Hardware & Interconnect Specification

This document records the hardware specification, Lingqu Unified Bus interconnect topology, and NUMA layout of the single-node **8× Huawei Ascend 950DT (single-layer Lingqu `1DMESH`)** server used to develop and benchmark `autokernel-deepseek-v4.1-flash-dt950-4p4d`.

---

## 1. Compute & Memory Hardware

| Subsystem | Specification |
| :--- | :--- |
| **NPUs** | **8× Huawei Ascend 950DT** (`28` DaVinci AIC Cube cores / `56` AIVEC Vector cores per NPU across 2 locality domains, `98,304 MiB` / `96 GiB` physical HBM per NPU, `91.75 GiB` usable HBM) |
| **NPU Driver / CANN** | Ascend Driver `25.6.rc3.1`, CANN `9.2.1`, PyTorch `2.13.0+cpu` + `torch_npu 2.13.0`, Python `3.12` |
| **Host CPUs** | **2× HiSilicon Arm64 (`aarch64`)** (`96` physical cores / socket, `192` physical cores / `384` hardware threads total, `2.30 GHz`, `546 MiB` L3 cache) |
| **Host Memory** | **1.47 TiB DDR5** across `4` NUMA nodes (`~376 GiB` per NUMA node); `/dev/shm` tmpfs (`>= 256 GiB` for the shared `189 GiB` Host-DDR Engram table) |
| **Operating System** | `openEuler 24.03 (LTS-SP3)` (`aarch64`, Linux kernel `6.6.0`) |

---

## 2. Interconnect Fabric

| Fabric | Topology | Role in 4P+4D Engine |
| :--- | :--- | :--- |
| **NPU-to-NPU Scale-Up** | **Single-Layer Lingqu Unified Bus (`1DMESH`)** — direct all-to-all UB mesh across all 8 NPUs (without external CLOS Layer-1 switches) | 1) 4 parallel `HcclBatchSendRecv` P2P channels (`NPU 0→4`, `1→5`, `2→6`, `3→7`) for Layer-20 YoCo KV, SWA state, and compact boundary handoff (`hccl_bridge.py`);<br/>2) One-sided UB remote reads for 4-card sharded input embedding (`vocab_parallel_embedding.py`) and symmetric Engram hot cache (`4P`);<br/>3) Intra-stage `EP=4` MoE All-to-All dispatch/combine |
| **Host-to-NPU Unified Bus Mapping** | `aclrtHostRegister` (`16 GiB` chunks over `/dev/shm`) | Maps a single shared `189 GiB` Host-DDR Engram table across all 8 NPUs with dedicated async fetch stream overlap (`engram.py`) |

---

## 3. Lingqu 1DMESH & 4-NUMA Topology

`npu-smi info -t topo` output on the single-node 8× Huawei Ascend 950DT (`1DMESH`) host:

```text
       NPU0    NPU1    NPU2    NPU3    NPU4    NPU5    NPU6    NPU7    CPU Affinity    NUMA
NPU0    X       UB      UB      UB      UB      UB      UB      UB      288-383         3
NPU1    UB      X       UB      UB      UB      UB      UB      UB      288-383         3
NPU2    UB      UB      X       UB      UB      UB      UB      UB      288-383         3
NPU3    UB      UB      UB      X       UB      UB      UB      UB      288-383         3
NPU4    UB      UB      UB      UB      X       UB      UB      UB      96-191          1
NPU5    UB      UB      UB      UB      UB      X       UB      UB      96-191          1
NPU6    UB      UB      UB      UB      UB      UB      X       UB      96-191          1
NPU7    UB      UB      UB      UB      UB      UB      UB      X       96-191          1
```

NUMA distance matrix:

```text
node     0    1    2    3
   0:   10   15   20   20
   1:   15   10   20   20
   2:   20   20   10   15
   3:   20   20   15   10
```

**4P+4D Placement**:
- **4P (Prefill Producer, `EP=4`)**: `NPU 0, 1, 2, 3` (Socket 1, NUMA `3`, CPUs `288–383`)
- **4D (Consumer-Tail + Decode, `EP=4`)**: `NPU 4, 5, 6, 7` (Socket 0, NUMA `1`, CPUs `96–191`)
- **Cross-Stage P→D Handoff**: 4 parallel 1-to-1 Lingqu `1DMESH` `HcclBatchSendRecv` channels (`NPU 0→4`, `1→5`, `2→6`, `3→7`).
