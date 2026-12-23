# AutoKernel DeepSeek-V4.1-Flash Ascend 950DT 4P+4D Disaggregated Inference Engine
# Target: Single-node 8x Huawei Ascend 950DT (single-layer Lingqu 1DMESH) | CANN 9.2.1 + openEuler 24.03 + Python 3.12 (aarch64)

ARG BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.30.0-a5-openeuler

# Empty by default for standard online builds; for air-gapped Ascend clusters pass:
#   --build-context offline_cache=/path/to/offline_cache
FROM scratch AS offline_cache

FROM ${BASE_IMAGE}

ARG SOC_VERSION=Ascend950DT_9572
ARG CANN_VERSION=9.2.1
ENV DEEPINFER_ACCELERATOR=ascend \
    SOC_VERSION=${SOC_VERSION} \
    CANN_VERSION=${CANN_VERSION} \
    ASCEND_HOME_PATH=/usr/local/Ascend/cann-${CANN_VERSION} \
    ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-${CANN_VERSION} \
    ASCEND_OPP_PATH=/usr/local/Ascend/cann-${CANN_VERSION}/opp \
    ASCEND_AICPU_PATH=/usr/local/Ascend/cann-${CANN_VERSION} \
    TOOLCHAIN_HOME=/usr/local/Ascend/cann-${CANN_VERSION}/toolkit \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Remove pre-bundled vLLM & triton-ascend residue from base image to keep runtime isolated
RUN python3 -m pip uninstall -y vllm vllm-ascend torchaudio torchvision triton-ascend triton >/dev/null 2>&1 || true \
    && python3 -c 'import glob, shutil, sysconfig; [shutil.rmtree(p, ignore_errors=True) for k in ("purelib", "platlib") for p in glob.glob(sysconfig.get_path(k) + "/triton*")]' \
    && rm -rf /vllm-workspace \
    && ln -sf "$(command -v python3)" /usr/local/bin/python

# Layer 0: GCC 13.4 C++20 toolchain (required by DeepSelect std::format and CANN 9.2.1 bisheng C++20 headers on openEuler 24.03)
RUN --mount=type=bind,from=offline_cache,target=/tmp/offline_cache \
    if [ -d /tmp/offline_cache/gcc13 ]; then \
        cp -a /tmp/offline_cache/gcc13 /opt/gcc13; \
    else \
        curl -fsSL https://micro.mamba.pm/api/micromamba/linux-aarch64/latest | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba \
        && micromamba create -y -p /opt/gcc13 -c conda-forge gcc_linux-aarch64=13.4.0 gxx_linux-aarch64=13.4.0 sysroot_linux-aarch64=2.28 elfutils patchelf \
        && ln -sf aarch64-conda-linux-gnu-gcc /opt/gcc13/bin/gcc \
        && ln -sf aarch64-conda-linux-gnu-g++ /opt/gcc13/bin/g++ \
        && ln -sf aarch64-conda-linux-gnu-cc /opt/gcc13/bin/cc \
        && ln -sf aarch64-conda-linux-gnu-c++ /opt/gcc13/bin/c++ \
        && micromamba clean -a -y \
        && rm -f /usr/local/bin/micromamba; \
    fi

ENV PATH="/opt/gcc13/bin:/usr/local/Ascend/cann-${CANN_VERSION}/bin:/usr/local/Ascend/cann-${CANN_VERSION}/tools/ccec_compiler/bin:/usr/local/Ascend/cann-${CANN_VERSION}/tools/bishengir/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/gcc13/lib:/usr/local/Ascend/cann-${CANN_VERSION}/lib64:/usr/local/Ascend/cann-${CANN_VERSION}/lib64/plugin/opskernel:/usr/local/Ascend/cann-${CANN_VERSION}/lib64/plugin/nnengine:/usr/local/Ascend/cann-${CANN_VERSION}/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH}" \
    LIBRARY_PATH="/opt/gcc13/lib:${LIBRARY_PATH}" \
    CPATH="/opt/gcc13/include:${CPATH}" \
    CPLUS_INCLUDE_PATH="/opt/gcc13/lib/gcc/aarch64-conda-linux-gnu/13.4.0/include/c++:/opt/gcc13/lib/gcc/aarch64-conda-linux-gnu/13.4.0/include/c++/aarch64-conda-linux-gnu:/opt/gcc13/lib/gcc/aarch64-conda-linux-gnu/13.4.0/include/c++/backward" \
    CC="/opt/gcc13/bin/gcc" \
    CXX="/opt/gcc13/bin/g++"

WORKDIR /workspace/autokernel-deepseek-v4.1-flash-dt950-4p4d

# Layer 1: Python dependencies (cached independently of source edits)
COPY requirements.txt requirements-dev.txt requirements-ascend.txt ./
RUN --mount=type=bind,from=offline_cache,target=/tmp/offline_cache \
    if [ -d /tmp/offline_cache/wheelhouse ]; then \
        grep -v -E '^(tile-kernels|ninja|-r |#|$)' requirements.txt > /tmp/req_offline.txt \
        && grep -v -E '^(clang-format|ruff|matplotlib|-r |#|$)' requirements-dev.txt >> /tmp/req_offline.txt \
        && python -m pip install --no-index --find-links=/tmp/offline_cache/wheelhouse \
            setuptools setuptools-scm torch==2.13.0+cpu torch-npu==2.13.0 triton==3.7.1 \
        && python -m pip install --no-index --find-links=/tmp/offline_cache/wheelhouse \
            -r /tmp/req_offline.txt \
        && cp -a /tmp/offline_cache/TileKernels /tmp/TileKernels_build \
        && python -m pip install --no-build-isolation --no-deps /tmp/TileKernels_build \
        && rm -rf /tmp/TileKernels_build \
        && rm -f /tmp/req_offline.txt; \
    else \
        python -m pip install --upgrade pip setuptools wheel \
        && python -m pip install -r requirements-ascend.txt; \
    fi

# Layer 2: Vendored Ascend 950DT operators (cann-shmem, DeepSelect, FlashMLA, DeepEP-Ascend, DeepGEMM-Ascend)
COPY scripts/build_shmem.sh scripts/build_vendor.sh scripts/build_official_baseline.sh ./scripts/
COPY patches/ ./patches/
ARG MAX_JOBS=16
RUN --mount=type=bind,from=offline_cache,target=/tmp/offline_cache \
    source /usr/local/Ascend/cann-${CANN_VERSION}/set_env.sh \
    && export PATH="/opt/gcc13/bin:${PATH}" LD_LIBRARY_PATH="/opt/gcc13/lib:${LD_LIBRARY_PATH}" \
    && if [ -d /tmp/offline_cache/vendor ]; then \
        export VENDOR_SRC_CACHE=/tmp/offline_cache/vendor; \
    fi \
    && if [ -d /tmp/offline_cache/shmem ]; then \
        export SHMEM_SRC_DIR=/tmp/offline_cache/shmem; \
    fi \
    && MAX_JOBS=${MAX_JOBS} DEEPINFER_ACCELERATOR=ascend bash ./scripts/build_vendor.sh \
    && rm -rf vendor build/*/vendor-wheels

# Optional Layer 2b: Build isolated upstream DeepInfer@68f0edbe baseline runtime for `--system official`
ARG INCLUDE_OFFICIAL_BASELINE=0
RUN --mount=type=bind,from=offline_cache,target=/tmp/offline_cache \
    if [ "${INCLUDE_OFFICIAL_BASELINE}" = "1" ]; then \
        source /usr/local/Ascend/cann-${CANN_VERSION}/set_env.sh \
        && export PATH="/opt/gcc13/bin:${PATH}" LD_LIBRARY_PATH="/opt/gcc13/lib:${LD_LIBRARY_PATH}" \
        && if [ -d /tmp/offline_cache/vendor ]; then \
            export VENDOR_SRC_CACHE=/tmp/offline_cache/vendor; \
        fi \
        && if [ -d /tmp/offline_cache/DeepInfer ]; then \
            export UPSTREAM_DEEPINFER_GIT=/tmp/offline_cache/DeepInfer; \
        fi \
        && MAX_JOBS=${MAX_JOBS} bash ./scripts/build_official_baseline.sh /opt/official_baseline; \
    fi

# Layer 3: Repository source + DeepInfer _C extensions + CPU unit-test sanity check
COPY . .
RUN source /usr/local/Ascend/cann-${CANN_VERSION}/set_env.sh \
    && export PATH="/opt/gcc13/bin:${PATH}" LD_LIBRARY_PATH="/opt/gcc13/lib:${LD_LIBRARY_PATH}" \
    && MAX_JOBS=${MAX_JOBS} DEEPINFER_ACCELERATOR=ascend bash ./scripts/build.sh build \
    && TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m unittest discover -s tests/unit -p "test_adaptive_scheduler.py" -v \
    && TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m unittest discover -s tests/unit -p "test_28c_qkv_compensation.py" -v

ENV OFFICIAL_DEEPINFER_ROOT=/opt/official_baseline \
    DEEPINFER_MODEL_DIR=/models/DeepSeek-V4.1-Flash-1017 \
    DEEPINFER_HF_MODEL_DIR=/models/DeepSeek-V4.1-Flash-1017 \
    BENCH_WORKLOAD=/datasets/workload_eval.json \
    BENCH_WARMUP=/datasets/workload_warmup.json \
    PYTHONPATH="/workspace/autokernel-deepseek-v4.1-flash-dt950-4p4d:/usr/local/Ascend/cann-${CANN_VERSION}/python/site-packages:/usr/local/Ascend/cann-${CANN_VERSION}/opp/built-in/op_impl/ai_core/tbe"

CMD ["/bin/bash"]
