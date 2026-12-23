#!/usr/bin/env bash
# Build an isolated upstream DeepInfer@68f0edbe runtime with minimal 950DT/CANN 9.2.1 compatibility patches
# for side-by-side `--system official` baseline comparisons without modifying the active Python environment.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_ROOT="$(realpath -m "${1:?Usage: bash scripts/build_official_baseline.sh <target_dir>}")"
UPSTREAM_REV="68f0edbe7f273b2465303b014a5b763b0d3643df"
UPSTREAM_URL="https://github.com/deepseek-ai/DeepInfer.git"

mkdir -p "${TARGET_ROOT}"/{src,wheels,site,tmp,vendor}
export TMPDIR="${TARGET_ROOT}/tmp"
export MAX_JOBS="${MAX_JOBS:-16}"
export DEEPINFER_ACCELERATOR=ascend

if [[ -n "${UPSTREAM_DEEPINFER_GIT:-}" && -e "${UPSTREAM_DEEPINFER_GIT}/.git" ]]; then
  git -C "${UPSTREAM_DEEPINFER_GIT}" archive "${UPSTREAM_REV}" | tar -xf - -C "${TARGET_ROOT}/src"
elif [[ -n "${UPSTREAM_DEEPINFER_GIT:-}" && -d "${UPSTREAM_DEEPINFER_GIT}" ]]; then
  cp -a "${UPSTREAM_DEEPINFER_GIT}/." "${TARGET_ROOT}/src/"
else
  git clone "${UPSTREAM_URL}" "${TARGET_ROOT}/src_clone"
  git -C "${TARGET_ROOT}/src_clone" checkout "${UPSTREAM_REV}"
  git -C "${TARGET_ROOT}/src_clone" archive "${UPSTREAM_REV}" | tar -xf - -C "${TARGET_ROOT}/src"
  rm -rf "${TARGET_ROOT}/src_clone"
fi

(cd "${TARGET_ROOT}/src" && git apply "${REPO_ROOT}/patches/official_baseline.patch")

VENDOR_DIR="${TARGET_ROOT}/vendor" WHEEL_DIR="${TARGET_ROOT}/wheels" VENDOR_PATCH_DIR="${REPO_ROOT}/patches/official_vendor" SKIP_SHMEM_BUILD=1 SKIP_VENDOR_PIP_INSTALL=1   bash "${REPO_ROOT}/scripts/build_vendor.sh"

python -m pip install --no-index --no-deps --target "${TARGET_ROOT}/site" "${TARGET_ROOT}/wheels"/*.whl
(cd "${TARGET_ROOT}/src" && DEEPINFER_ACCELERATOR=ascend bash scripts/build.sh build)
rm -rf "${TARGET_ROOT}/vendor" "${TARGET_ROOT}/tmp" "${TARGET_ROOT}/wheels"
echo "Official baseline runtime built at ${TARGET_ROOT}"
