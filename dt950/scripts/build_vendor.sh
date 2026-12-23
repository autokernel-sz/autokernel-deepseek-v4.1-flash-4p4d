#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="${VENDOR_DIR:-${REPO_ROOT}/vendor}"
VENDOR_PATCH_DIR="${VENDOR_PATCH_DIR:-${REPO_ROOT}/patches/vendor}"

case "${DEEPINFER_ACCELERATOR:-ascend}" in
  ascend)
    BUILD_TARGET=ASCEND
    PACKAGES=(DeepSelect FlashMLA DeepEP-Ascend DeepGEMM-Ascend)
    INSTALL=(deep_select flash_mla deep_ep deep_gemm)
    export CPATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/include:${CPATH:-}"
    ;;
  nvidia)
    BUILD_TARGET=CUDA
    PACKAGES=(DeepSelect FlashMLA DeepEP DeepGEMM)
    INSTALL=(deep_select flash_mla deep_ep deep_gemm)
    ;;
  *)
    echo "Unsupported DEEPINFER_ACCELERATOR: '${DEEPINFER_ACCELERATOR:-}' (expect ascend or nvidia)" >&2
    exit 1
    ;;
esac

PLATFORM_TAG="${DEEPINFER_ACCELERATOR:-ascend}-$(uname -m)"
WHEEL_DIR="${WHEEL_DIR:-${REPO_ROOT}/build/${PLATFORM_TAG}/vendor-wheels}"

vendor_repo_url() {
  case "$1" in
    DeepSelect) echo "https://github.com/deepseek-ai/DeepSelect.git" ;;
    FlashMLA) echo "https://github.com/deepseek-ai/FlashMLA.git" ;;
    DeepEP-Ascend) echo "https://github.com/deepseek-ai/DeepEP-Ascend.git" ;;
    DeepGEMM-Ascend) echo "https://github.com/deepseek-ai/DeepGEMM-Ascend.git" ;;
    DeepEP) echo "https://github.com/deepseek-ai/DeepEP.git" ;;
    DeepGEMM) echo "https://github.com/deepseek-ai/DeepGEMM.git" ;;
    *) echo "" ;;
  esac
}

vendor_repo_commit() {
  case "$1" in
    DeepSelect) echo "e90f113014a2b8ad49082ecc4829c4511b1e9c13" ;;
    FlashMLA) echo "bfba1fdfafc28fd9eb9b8e91319033976339940c" ;;
    DeepEP-Ascend) echo "f5ea3045ba7f5c181b10f804f1eabd572db7b431" ;;
    DeepGEMM-Ascend) echo "fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7" ;;
    DeepEP) echo "091d508330867de3e77c00c2c1afda14bb6e1219" ;;
    DeepGEMM) echo "09e7d8e7edfb12b84042526bff814844b2c1dbbf" ;;
    *) echo "" ;;
  esac
}

_git_retry() {
  local attempt
  for attempt in 1 2 3; do
    if git -c http.version=HTTP/1.1 "$@"; then
      return 0
    fi
    echo "Warning: git $* failed (attempt ${attempt}/3), retrying in 3s..." >&2
    sleep 3
  done
  return 1
}

_export_from_git_cache() {
  local src_git="$1" commit="$2" dst="$3"
  mkdir -p "${dst}"
  git -C "${src_git}" archive "${commit}" | tar -xf - -C "${dst}"
  for sub in third-party/deep_jit third-party/deep-jit third-party/magic_enum third-party/cutlass third-party/fmt; do
    if [[ -e "${src_git}/${sub}/.git" ]]; then
      local pin
      pin="$(git -C "${src_git}" rev-parse "${commit}:${sub}" 2>/dev/null || true)"
      if [[ -n "${pin}" ]]; then
        mkdir -p "${dst}/${sub}"
        git -C "${src_git}/${sub}" archive "${pin}" | tar -xf - -C "${dst}/${sub}"
      fi
    fi
  done
}

mkdir -p "${VENDOR_DIR}"
for pkg in "${PACKAGES[@]}"; do
  if [[ ! -f "${VENDOR_DIR}/${pkg}/setup.py" && ! -f "${VENDOR_DIR}/${pkg}/pyproject.toml" ]]; then
    url="$(vendor_repo_url "${pkg}")"
    commit="$(vendor_repo_commit "${pkg}")"
    rm -rf "${VENDOR_DIR:?}/${pkg}"
    if [[ -n "${VENDOR_SRC_CACHE:-}" && -d "${VENDOR_SRC_CACHE}/${pkg}" ]]; then
      echo "Staging ${pkg} @ ${commit} from local cache ${VENDOR_SRC_CACHE}/${pkg} ..."
      if [[ -e "${VENDOR_SRC_CACHE}/${pkg}/.git" ]]; then
        _export_from_git_cache "${VENDOR_SRC_CACHE}/${pkg}" "${commit}" "${VENDOR_DIR}/${pkg}"
      else
        cp -a "${VENDOR_SRC_CACHE}/${pkg}" "${VENDOR_DIR}/${pkg}"
      fi
    else
      echo "Cloning ${pkg} @ ${commit} ..."
      _git_retry clone "${url}" "${VENDOR_DIR}/${pkg}"
      git -C "${VENDOR_DIR}/${pkg}" checkout "${commit}"
      _git_retry -C "${VENDOR_DIR}/${pkg}" submodule update --init --recursive
    fi
  fi
  patch_file="${VENDOR_PATCH_DIR}/${pkg}.patch"
  if [[ -f "${patch_file}" && ! -f "${VENDOR_DIR}/${pkg}/.autokernel_patched" ]]; then
    echo "Applying ${patch_file} to ${pkg} ..."
    (cd "${VENDOR_DIR}/${pkg}" && git apply "${patch_file}")
    touch "${VENDOR_DIR}/${pkg}/.autokernel_patched"
  fi
done

target_var() {
  case "$1" in
    DeepSelect) echo DEEP_SELECT_BUILD_TARGET_PLATFORM ;;
    FlashMLA) echo FLASH_MLA_BUILD_TARGET_PLATFORM ;;
    *) echo "" ;;
  esac
}

mkdir -p "${WHEEL_DIR}"
if [[ "${BUILD_TARGET}" == "ASCEND" && "${SKIP_SHMEM_BUILD:-0}" != "1" ]]; then
  if ! compgen -G "${WHEEL_DIR}/cann_shmem-*.whl" >/dev/null; then
    bash "${REPO_ROOT}/scripts/build_shmem.sh" "${WHEEL_DIR}"
  fi
fi

for pkg in "${PACKAGES[@]}"; do
  echo "Building ${pkg} (${BUILD_TARGET}) ..."
  envs=()
  var="$(target_var "${pkg}")"
  [[ -n "${var}" ]] && envs+=("${var}=${BUILD_TARGET}")
  [[ "${pkg}" == "DeepGEMM" ]] && envs+=(DG_FORCE_BUILD=1)
  (
    cd "${VENDOR_DIR}/${pkg}"
    env "${envs[@]}" python setup.py bdist_wheel --dist-dir "${WHEEL_DIR}"
  )
done

if [[ "${SKIP_VENDOR_PIP_INSTALL:-0}" != "1" ]]; then
  echo "Installing vendor wheels from ${WHEEL_DIR} ..."
  python -m pip install --no-deps --no-index --find-links "${WHEEL_DIR}" --force-reinstall "${INSTALL[@]}"
  echo "Vendor operators installed."
fi
