#!/bin/bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="${REPO_ROOT}/vendor"

case "${DEEPINFER_ACCELERATOR:-nvidia}" in
  nvidia)
    BUILD_TARGET=CUDA
    PACKAGES=(DeepSelect FlashMLA DeepEP DeepGEMM)
    INSTALL=(deep_select flash_mla deep_ep deep_gemm)
    ;;
  ascend)
    BUILD_TARGET=ASCEND
    PACKAGES=(DeepSelect FlashMLA DeepEP-Ascend DeepGEMM-Ascend)
    INSTALL=(deep_select flash_mla deep_ep deep_gemm)
    ;;
  *)
    echo "Unsupported DEEPINFER_ACCELERATOR: '${DEEPINFER_ACCELERATOR}' (expect nvidia or ascend)" >&2
    exit 1
    ;;
esac

PLATFORM_TAG="${DEEPINFER_ACCELERATOR:-nvidia}-$(uname -m)"
WHEEL_DIR="${WHEEL_DIR:-${REPO_ROOT}/build/${PLATFORM_TAG}/vendor-wheels}"

if [ -f "${REPO_ROOT}/.gitmodules" ] && [ -d "${REPO_ROOT}/.git" ] && git -C "${REPO_ROOT}" submodule status >/dev/null 2>&1; then
  echo "📥 Initializing submodules ..."
  git -C "${REPO_ROOT}" submodule update --init || true
fi

vendor_repo_url() {
  case "$1" in
    DeepSelect) echo "https://github.com/deepseek-ai/DeepSelect.git" ;;
    FlashMLA) echo "https://github.com/deepseek-ai/FlashMLA.git" ;;
    DeepEP) echo "https://github.com/deepseek-ai/DeepEP.git" ;;
    DeepGEMM) echo "https://github.com/deepseek-ai/DeepGEMM.git" ;;
    *) echo "" ;;
  esac
}

vendor_repo_commit() {
  case "$1" in
    DeepSelect) echo "e90f113014a2b8ad49082ecc4829c4511b1e9c13" ;;
    FlashMLA) echo "bfba1fdfafc28fd9eb9b8e91319033976339940c" ;;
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
    echo "⚠️  git $* failed (attempt ${attempt}/3), retrying in 3s..." >&2
    sleep 3
  done
  return 1
}

mkdir -p "${VENDOR_DIR}"
for pkg in "${PACKAGES[@]}"; do
  if [ ! -f "${VENDOR_DIR}/${pkg}/setup.py" ] && [ ! -f "${VENDOR_DIR}/${pkg}/pyproject.toml" ]; then
    url="$(vendor_repo_url "${pkg}")"
    commit="$(vendor_repo_commit "${pkg}")"
    if [ -n "${url}" ] && [ -n "${commit}" ]; then
      echo "📥 Cloning ${pkg} @ ${commit} ..."
      rm -rf "${VENDOR_DIR:?}/${pkg}"
      _git_retry clone "${url}" "${VENDOR_DIR}/${pkg}"
      git -C "${VENDOR_DIR}/${pkg}" checkout "${commit}"
    fi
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
if [ "$BUILD_TARGET" = ASCEND ]; then
  bash "$REPO_ROOT/scripts/build_shmem.sh" "$WHEEL_DIR"
fi

mkdir -p "${VENDOR_DIR}"
for pkg in "${PACKAGES[@]}"; do
  echo "🔧 Building ${pkg} (${BUILD_TARGET}) ..."
  envs=()
  var="$(target_var "${pkg}")"
  [ -n "${var}" ] && envs+=("${var}=${BUILD_TARGET}")
  [ "${pkg}" = DeepGEMM ] && envs+=(DG_FORCE_BUILD=1)
  (
    cd "${VENDOR_DIR}/${pkg}"
    if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      _git_retry submodule update --init --recursive
    fi
    env "${envs[@]}" python setup.py bdist_wheel --dist-dir "${WHEEL_DIR}"
  )
done

echo "📦 Installing wheels from ${WHEEL_DIR} ..."
python -m pip install --no-deps --no-index --find-links "${WHEEL_DIR}" "${INSTALL[@]}"
echo "✅ vendor operators installed"
