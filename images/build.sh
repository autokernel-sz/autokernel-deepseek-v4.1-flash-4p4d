#!/usr/bin/env bash
# Use DOCKER_CONTEXT to select a configured Linux builder. No registry push.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
variant="${1:-}"
action="${2:-build}"
case "$variant" in
  b200) platform=linux/amd64 ;;
  dt950) platform=linux/arm64 ;;
  cpu) platform="linux/$(docker version --format '{{.Server.Arch}}')" ;;
  *) echo "Usage: $0 {b200|dt950|cpu} [--check]" >&2; exit 2 ;;
esac
if [[ "$#" -gt 2 || ( "$action" != build && "$action" != --check ) ]]; then
  echo "Usage: $0 {b200|dt950|cpu} [--check]" >&2
  exit 2
fi
options=(--platform "$platform" --progress plain)
if [[ "$action" == --check ]]; then
  options+=(--check)
else
  options+=(--load)
fi
if [[ "$variant" == cpu ]]; then
  tag="autokernel-4p4d:cpu-${platform#linux/}"
  docker buildx build "${options[@]}" --tag "$tag" --file "$root/images/Dockerfile.cpu" "$root"
else
  name="autokernel-deepseek-v4.1-flash-${variant}-4p4d"
  repo="$root/$variant"
  tag="${IMAGE_TAG:-$name:local}"
  options+=(--tag "$tag" --build-arg "MAX_JOBS=${MAX_JOBS:-4}"
            --build-arg "INCLUDE_OFFICIAL_BASELINE=${INCLUDE_OFFICIAL_BASELINE:-0}")
  if [[ "$variant" == dt950 ]]; then
    # Declare optional compiler search paths before extending them, leaving the checkout untouched.
    sed '/^ENV PATH=/i\
ARG CPATH\
ARG LIBRARY_PATH' "$repo/docker/Dockerfile" |
      docker buildx build "${options[@]}" --file - "$repo"
  else
    docker buildx build "${options[@]}" --file "$repo/docker/Dockerfile" "$repo"
  fi
fi
if [[ "$action" == build ]]; then
  docker image inspect --format '{{.Os}}/{{.Architecture}} {{.Id}}' "$tag"
  if [[ "$variant" == cpu ]]; then
    docker run --rm --network none --read-only --tmpfs /tmp:rw,nosuid,nodev,size=32m "$tag"
  else
    # Verify the final filesystem, without launching workers or accessing an accelerator.
    docker run --rm --network none --entrypoint bash "$tag" -ec \
      'test -f "benchmarks/run_$1_bench.py" && test -f docker/Dockerfile || exit 1
       find -L deepinfer/_so -name "_C*.so" -type f -print | grep -q .
       python "benchmarks/run_$1_bench.py" --dummy --dry-run --mode offline --concurrency 8 --limit-requests 16 --output-tokens 16 --output-dir /tmp/check' \
      bash "$variant"
  fi
fi
