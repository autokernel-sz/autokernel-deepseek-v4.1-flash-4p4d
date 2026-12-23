#!/usr/bin/env bash
# Export a portable Docker archive only after the image passes CPU validation.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=autokernel-deepseek-v4.1-flash-b200-4p4d
tag="$repo:ccab93a"
out="${1:-$PWD/release}"
mkdir -p "$out"
cd "$out"
archive="$repo-ccab93a-linux-amd64.tar.zst"
if [[ -e "$archive" ]]; then echo "Archive already exists: $archive" >&2; exit 1; fi
tmp=$(mktemp "./$archive.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
"$here/verify.sh" "$tag" 2>&1 | tee verify.log
before=$(docker image inspect --format '{{.Id}}' "$tag")
echo "Saving $tag $before"
docker image save "$tag" | zstd --quiet -T4 -3 --stdout > "$tmp"
zstd -t --quiet "$tmp"
docker image load -i "$tmp"
after=$(docker image inspect --format '{{.Id}}' "$tag")
test "$before" = "$after"
mv "$tmp" "$archive"
sha256sum "$archive" > "$archive.sha256"
docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}} {{.Size}}' "$tag" > image-id.txt
docker run --rm --network none --entrypoint cat "$tag" /opt/autokernel-packages.txt > packages.txt
cat image-id.txt "$archive.sha256"
du -h "$archive"
