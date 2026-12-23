# AutoKernel DeepSeek-V4.1-Flash B200 4P+4D Disaggregated Inference Engine
# Base: NVIDIA CUDA 13.2 + Ubuntu 24.04 + Python 3.12 (SM100a / B200)

ARG BASE_IMAGE=nvcr.io/nvidia/cuda:13.2.1-devel-ubuntu24.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    DEEPINFER_ACCELERATOR=nvidia \
    TORCH_CUDA_ARCH_LIST="10.0a" \
    NVLINK_ENGRAM_CUDA_ARCH="sm_100a" \
    PCIE_ENGRAM_CUDA_ARCH="sm_100a" \
    TORCH_EXTENSIONS_DIR="/opt/torch_extensions" \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Layer 1: System toolchain, pciutils (DeepSelect), libdw-dev (DeepEP), NUMA & InfiniBand libs
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-dev python3.12-venv python3-pip \
        git build-essential g++ ninja-build cmake pkg-config \
        pciutils libdw-dev libelf-dev libnuma-dev numactl \
        libibverbs-dev librdmacm-dev ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python3

WORKDIR /workspace/autokernel-deepseek-v4.1-flash-b200-4p4d

# Layer 2: Python dependencies (cached independently of source edits)
COPY requirements.txt requirements-dev.txt requirements-nvidia.txt ./
RUN python -m pip install --break-system-packages --ignore-installed --upgrade pip setuptools wheel \
    && pip install --break-system-packages --ignore-installed -r requirements-nvidia.txt \
    && pip install --break-system-packages --no-deps --force-reinstall nvidia-nccl-cu13==2.32.3

# Layer 3: Vendored SM100 operators (DeepSelect, FlashMLA, DeepEP, DeepGEMM)
ENV PIP_BREAK_SYSTEM_PACKAGES=1
COPY scripts/build_vendor.sh ./scripts/build_vendor.sh
ARG MAX_JOBS=16
ARG FLASH_MLA_SKIP_REG_SPILL_CHECK=1
RUN MAX_JOBS=${MAX_JOBS} FLASH_MLA_SKIP_REG_SPILL_CHECK=${FLASH_MLA_SKIP_REG_SPILL_CHECK} \
    bash ./scripts/build_vendor.sh \
    && rm -rf vendor build/*/vendor-wheels

# Layer 4: Repository source + DeepInfer _C + pre-compiled SM100a NVLink Engram extension
COPY . .
RUN MAX_JOBS=${MAX_JOBS} bash ./scripts/build.sh build \
    && python -c "import torch; from deepinfer.disagg.nvlink_engram import _get_nvlink_engram_ext; _get_nvlink_engram_ext(); print('Prebuilt _nvlink_engram_ext OK')"

# Optional: also build patched upstream DeepInfer checkout for side-by-side baseline runs
ARG INCLUDE_OFFICIAL_BASELINE=0
RUN if [ "${INCLUDE_OFFICIAL_BASELINE}" = "1" ]; then \
        git clone https://github.com/deepseek-ai/DeepInfer.git /workspace/official_baseline \
        && cd /workspace/official_baseline \
        && git checkout cdd32f0 \
        && git apply /workspace/autokernel-deepseek-v4.1-flash-b200-4p4d/patches/official_baseline.patch \
        && MAX_JOBS=${MAX_JOBS} bash ./scripts/build.sh build \
        && python -c "from deepinfer.model_executor.parallel_utils.pcie_engram import _get_pcie_engram_ext; _get_pcie_engram_ext(); print('Prebuilt _pcie_engram_ext OK')"; \
    fi

ENV OFFICIAL_DEEPINFER_ROOT=/workspace/official_baseline \
    DEEPINFER_MODEL_DIR=/models/DeepSeek-V4.1-Flash-1017 \
    BENCH_WORKLOAD=/datasets/workload_eval.json \
    BENCH_WARMUP=/datasets/workload_warmup.json \
    PYTHONPATH=/workspace/autokernel-deepseek-v4.1-flash-b200-4p4d

CMD ["/bin/bash"]
