# Reference Hardware & Interconnect Specification

This document records the exact hardware chips, interconnect fabric, and NUMA topology of the single-node 8× NVIDIA B200 server used to develop and benchmark `autokernel-deepseek-v4.1-flash-b200-4p4d`, to aid reproduction and performance comparison.

---

## 1. Compute & Memory Hardware

| Subsystem | Specification |
| :--- | :--- |
| **GPUs** | **8× NVIDIA GB100 [B200]** (rev `a1`), SM100a architecture, `183,359 MiB` (~180 GB) HBM3e per GPU, `~8.0 TB/s` HBM3e bandwidth per GPU |
| **GPU Driver / CUDA** | NVIDIA Driver `615.71.09`, Container CUDA `13.2.1` / PyTorch `2.13.0+cu132`, Host CUDA Compiler `13.4.92` (`nvcc`) |
| **Host CPUs** | **2× Intel Xeon 6960P** (Granite Rapids), `72 cores / socket` (`144 physical cores / 288 hardware threads`), max boost `3.9 GHz`, `864 MiB` L3 cache (`2 × 432 MiB`) |
| **CPU Co-processors** | 8× Intel 402xx Series QAT + 8× Intel Dynamic Load Balancer 2.5 (DLB) |
| **Host Memory** | **1.88 TiB DDR5** (`~314 GiB × 6` NUMA nodes) |
| **Storage** | 2× Samsung NVMe SSD (`PM9A1/PM9A3`) + Broadcom/LSI MegaRAID `SAS38xx` (`7.0 TB` RAID array for model checkpoints & datasets) |

---

## 2. Interconnect & Communication Modules

| Fabric / Module | Chip / Controller | Measured Link Configuration | Role in 4P+4D Engine |
| :--- | :--- | :--- | :--- |
| **GPU-to-GPU Scale-Up** | **NVIDIA NVSwitch / NVLink 5.0** | **NV18 full mesh** (18 links/GPU × `53.125 GB/s` unidirectional = `956.25 GB/s` uni / `~1.8 TB/s` bi-dir per GPU) | 4P→4D async CUDA-IPC KV & YoCo Layer-20 boundary transfer (`nvlink_ipc_bridge.py`), direct NVLink 5.0 P2P Engram gather (`_nvlink_engram_ext.cu`), EP=4 MoE All-to-All |
| **Host-to-GPU PCIe** | **4× Broadcom/LSI PEX890xx PCIe Gen5 Switch** (rev `b0`) | Each B200 linked at **PCIe Gen5 x16** (`32 GT/s × 16`) | Used by optional Host-DDR baseline Engram (`pcie_engram.py` in `patches/official_baseline.patch`) |
| **InfiniBand / RDMA HCA** | **1× Mellanox/NVIDIA ConnectX-7** (`MT2910` / HCA `MT4129`, FW `28.48.1132`) | 4 virtual/physical ports (`mlx5_0`–`mlx5_3`, `100 Gb/s 2X HDR InfiniBand`), host PCIe link **Gen4 x2** (`16 GT/s × 2`, `~3.9 GB/s`) | Not used in the 4P+4D NVLink path. Because this single-node host only exposes a PCIe Gen4 x2 IB link, default multi-node DeepEP GIN RDMA Engram loopback is severely bottlenecked here; see `README.md` |
| **Host Ethernet** | **Intel Ethernet Controller X710** (dual-port `10GBASE-T`, rev `02`) | Management / control plane | Not on the inference data path |

---

## 3. GPU–NVLink & SNC-3 NUMA Topology

The dual-socket Xeon 6960P host runs in **SNC-3** mode (**6 NUMA nodes**, 3 per socket):
- **Socket 0**: NUMA `0` (GPUs `0, 1`), NUMA `1` (GPU-less companion), NUMA `2` (GPUs `2, 3`)
- **Socket 1**: NUMA `3` (GPUs `4, 5`), NUMA `4` (GPU-less companion), NUMA `5` (GPUs `6, 7`)

Because GPUs attach to multiple NUMA nodes per socket (`0, 2` on Socket 0; `3, 5` on Socket 1) while nodes `1, 4` have no directly attached GPUs, `deep_cluster/topology/cpu.py` and `deep_cluster/topology/bind.py` extend CPU affinity across same-socket companion NUMA nodes and use `MPOL_PREFERRED_MANY`.

```text
        GPU0    GPU1    GPU2    GPU3    GPU4    GPU5    GPU6    GPU7    CPU Affinity      NUMA
GPU0     X      NV18    NV18    NV18    NV18    NV18    NV18    NV18    0-23,144-167      0
GPU1    NV18     X      NV18    NV18    NV18    NV18    NV18    NV18    0-23,144-167      0
GPU2    NV18    NV18     X      NV18    NV18    NV18    NV18    NV18    48-71,192-215     2
GPU3    NV18    NV18    NV18     X      NV18    NV18    NV18    NV18    48-71,192-215     2
GPU4    NV18    NV18    NV18    NV18     X      NV18    NV18    NV18    72-95,216-239     3
GPU5    NV18    NV18    NV18    NV18    NV18     X      NV18    NV18    72-95,216-239     3
GPU6    NV18    NV18    NV18    NV18    NV18    NV18     X      NV18    120-143,264-287   5
GPU7    NV18    NV18    NV18    NV18    NV18    NV18    NV18     X      120-143,264-287   5
```

NUMA distance matrix:
```text
node     0    1    2    3    4    5
   0:   10   15   17   21   28   26
   1:   15   10   15   23   26   23
   2:   17   15   10   26   23   21
   3:   21   28   26   10   15   17
   4:   23   26   23   15   10   15
   5:   26   23   21   17   15   10
```

**4P+4D Placement**:
- **4P (Prefill Producer, EP=4)**: GPUs `0, 1, 2, 3` (all on **Socket 0**, NUMA `0, 2`)
- **4D (Consumer-Tail + Decode, EP=4)**: GPUs `4, 5, 6, 7` (all on **Socket 1**, NUMA `3, 5`)
- **Cross-stage P→D Handoff**: 4 parallel 1-to-1 NVLink 5.0 CUDA-IPC lanes (`GPU 0→4`, `1→5`, `2→6`, `3→7`) across the full-mesh NVSwitch.
