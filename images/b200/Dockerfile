# B200 build for an amd64 CPU host. The CUDA compiler targets SM100a explicitly.
ARG BASE_IMAGE=nvcr.io/nvidia/cuda:13.2.1-devel-ubuntu24.04@sha256:0e1f7b8e96fa9ec5e36d4709a38c62df7b5665977446081811c12b8234d874bf
FROM ${BASE_IMAGE} AS toolchain
ENV DEBIAN_FRONTEND=noninteractive \
    DEEPINFER_ACCELERATOR=nvidia \
    TORCH_CUDA_ARCH_LIST="10.0a" \
    NVLINK_ENGRAM_CUDA_ARCH=sm_100a \
    PCIE_ENGRAM_CUDA_ARCH=sm_100a \
    TORCH_EXTENSIONS_DIR=/opt/torch_extensions \
    PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
ARG UBUNTU_MIRROR=
RUN set -eux; \
    if [ -n "$UBUNTU_MIRROR" ]; then \
      sed -i -E "s@https?://(archive|security).ubuntu.com/ubuntu/?@$UBUNTU_MIRROR/@g" /etc/apt/sources.list.d/ubuntu.sources; \
    fi; \
    apt-get -o Dir::Etc::sourcelist=/etc/apt/sources.list.d/ubuntu.sources -o Dir::Etc::sourceparts=- -o Acquire::Retries=3 update; \
    apt-get install -y --no-install-recommends \
      python3.12 python3.12-dev python3.12-venv \
      git build-essential g++ ninja-build cmake pkg-config \
      pciutils libdw-dev libelf-dev libnuma-dev numactl \
      libibverbs-dev librdmacm-dev ca-certificates curl; \
    rm -rf /var/lib/apt/lists/*; \
    python3.12 -m venv /opt/venv; \
    nvcc --version
ENV PATH="/opt/venv/bin:${PATH}"
WORKDIR /workspace/autokernel-deepseek-v4.1-flash-b200-4p4d

FROM toolchain AS deps
COPY requirements.txt requirements-dev.txt requirements-nvidia.txt ./
# Mount a local wheelhouse, without copying the downloads into image layers.
RUN --network=none --mount=from=wheels,target=/wheels \
    set -eux; \
    cd /wheels; sha256sum --quiet -c SHA256SUMS; cd -; \
    export PIP_NO_INDEX=1 PIP_FIND_LINKS=/wheels; \
    python -m pip install pip==26.1.2 setuptools==80.9.0 wheel==0.45.1; \
    grep -vhE '^(tile-kernels |-r |--|#|$)' requirements.txt requirements-dev.txt requirements-nvidia.txt > /tmp/req; \
    python -m pip install -r /tmp/req setuptools-scm==9.2.2; \
    python -m pip install --force-reinstall --no-deps nvidia-nccl-cu13==2.32.3; \
    python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version()); assert torch.__version__ == '2.13.0+cu132'"; \
    rm /tmp/req
RUN --network=none --mount=from=src,source=TileKernels,target=/tmp/TileKernels,rw \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.1.dev9+g370fc7fcc python -m pip install --no-index --no-deps --no-build-isolation /tmp/TileKernels

# Compile the same pinned operator sources and wheels as scripts/build_vendor.sh.
# Isolate each package in a separate layer to keep the completed builds on retry.
FROM deps AS ep
ARG MAX_JOBS=4
ARG NVCC_THREADS=2
RUN --network=none --mount=from=src,source=DeepEP,target=/tmp/DeepEP,rw \
    set -ex; cd /tmp/DeepEP; \
    python setup.py bdist_wheel --dist-dir /tmp/whl; \
    python -m pip install --no-index --no-deps /tmp/whl/*.whl; rm -rf /tmp/whl

FROM ep AS mla
RUN --network=none --mount=from=src,source=FlashMLA,target=/tmp/FlashMLA,rw \
    --mount=type=cache,id=ak-mla-bfba1fd-cu132,target=/tmp/FlashMLA/build \
    set -ex; cd /tmp/FlashMLA; \
    FLASH_MLA_BUILD_TARGET_PLATFORM=CUDA FLASH_MLA_SKIP_REG_SPILL_CHECK=1 python setup.py bdist_wheel --dist-dir /tmp/whl; \
    python -m pip install --no-index --no-deps /tmp/whl/*.whl; rm -rf /tmp/whl

FROM mla AS gemm
RUN --network=none --mount=from=src,source=DeepGEMM,target=/tmp/DeepGEMM,rw \
    set -ex; cd /tmp/DeepGEMM; \
    DG_FORCE_BUILD=1 python setup.py bdist_wheel --dist-dir /tmp/whl; \
    python -m pip install --no-index --no-deps /tmp/whl/*.whl; rm -rf /tmp/whl

FROM gemm AS selection
RUN --network=none --mount=from=src,source=DeepSelect,target=/tmp/DeepSelect,rw \
    --mount=type=cache,id=ak-select-e90f113-cu132,target=/tmp/DeepSelect/build \
    set -ex; cd /tmp/DeepSelect; \
    DEEP_SELECT_BUILD_TARGET_PLATFORM=CUDA python setup.py bdist_wheel --dist-dir /tmp/whl; \
    python -m pip install --no-index --no-deps /tmp/whl/*.whl; rm -rf /tmp/whl

FROM selection AS engine
ARG SOURCE_REVISION=unknown
LABEL org.opencontainers.image.revision="${SOURCE_REVISION}" \
      org.opencontainers.image.title="AutoKernel DeepSeek V4.1 Flash 4P+4D for B200" \
      org.opencontainers.image.description="SM100a inference engine. Supply the model and datasets separately."
COPY . .
ENV DEEPINFER_MODEL_DIR=/models/DeepSeek-V4.1-Flash-1017 \
    BENCH_WORKLOAD=/datasets/workload_eval.json \
    BENCH_WARMUP=/datasets/workload_warmup.json \
    PYTHONPATH=/workspace/autokernel-deepseek-v4.1-flash-b200-4p4d
RUN --network=none --mount=type=cache,id=ak-engine-ccab93a-cu132,target=/workspace/autokernel-deepseek-v4.1-flash-b200-4p4d/build/nvidia-x86_64/temp.linux-x86_64-cpython-312 \
    bash scripts/build.sh build && test -f "$(find -L deepinfer/_so/ -name '_C*.so' -type f -print -quit)"
RUN --network=none python -c "import torch; from deepinfer.disagg.nvlink_engram import _get_nvlink_engram_ext; print(_get_nvlink_engram_ext().__file__)" \
    && cp /opt/torch_extensions/_nvlink_engram_ext/_nvlink_engram_ext.so deepinfer/disagg/ \
    && rm -rf /opt/torch_extensions/_nvlink_engram_ext \
    && python -c "import torch; from deepinfer.disagg import _nvlink_engram_ext; print(_nvlink_engram_ext.__file__)" \
    && python -m pip freeze --all > /opt/autokernel-packages.txt
CMD ["/bin/bash"]
