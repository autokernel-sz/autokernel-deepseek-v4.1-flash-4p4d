#!/usr/bin/env bash
# Usage: ./rebuild.sh [path-to-B200-repo] [build-cache]
# Build from the verified B200 files in a checkout or extracted source archive.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo="${1:-$here/../../b200}"
cache="${2:-$HOME/.cache/autokernel-b200-ccab93a}"
revision=$(git -C "$repo" rev-parse --verify HEAD 2>/dev/null || echo unknown)
tag="${IMAGE_TAG:-autokernel-deepseek-v4.1-flash-b200-4p4d:ccab93a}"
if (( $# > 2 )); then echo "Usage: $0 [B200 repo] [cache]" >&2; exit 2; fi
test -f "$repo/benchmarks/run_b200_bench.py" || { echo "B200 source not found in $repo" >&2; exit 2; }
docker buildx version
docker info --format '{{.OSType}}/{{.Architecture}}: {{.NCPU}} cores'
# Only include the files listed in the source manifest.
context=$(mktemp -d)
trap 'rm -rf -- "$context"' EXIT
cut -c67- "$here/source.sums" | tar -C "$repo" -cf - -T - | tar -C "$context" -xf -
(cd "$context" && sha256sum --quiet -c "$here/source.sums") || {
  echo "B200 files differ from the release manifest. Use ./images/build.sh b200 for a local build." >&2
  exit 1
}
mkdir -p "$cache"
cache=$(cd "$cache" && pwd)
args=()
if [[ "${CACHE_ONLY:-0}" == 1 ]]; then args+=(--offline); fi
python3 "$here/prepare.py" "$cache" "${args[@]}"
docker buildx build --platform linux/amd64 --progress plain --load \
  --target engine -t "$tag" -f "$here/Dockerfile" \
  --build-context "wheels=$cache/wheels" --build-context "src=$cache/src" \
  --build-arg "SOURCE_REVISION=$revision" \
  --build-arg "MAX_JOBS=${MAX_JOBS:-4}" --build-arg "NVCC_THREADS=${NVCC_THREADS:-2}" \
  --build-arg "UBUNTU_MIRROR=${UBUNTU_MIRROR:-}" "$context"
"$here/verify.sh" "$tag"
