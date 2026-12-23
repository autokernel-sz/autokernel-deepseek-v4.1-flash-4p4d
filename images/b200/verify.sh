#!/usr/bin/env bash
# Run against a loaded image on a Linux CPU host, without driver stubs at runtime.
set -euo pipefail
image=${1:-autokernel-deepseek-v4.1-flash-b200-4p4d:ccab93a}
test "$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$image")" = linux/amd64
docker run --rm -i --network none --entrypoint bash "$image" -se <<'CONTAINER'
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
nvcc --version
python - <<'PY'
import ctypes
import importlib.metadata as md
from pathlib import Path
import re
import subprocess
import sysconfig
import torch

from deepinfer.disagg import _nvlink_engram_ext
from deepinfer.disagg.nvlink_engram import _get_nvlink_engram_ext

assert _get_nvlink_engram_ext() is _nvlink_engram_ext
assert torch.__version__ == "2.13.0+cu132"
assert torch.version.cuda == "13.2"
print("torch", torch.__version__, "CUDA", torch.version.cuda, "GPU visible", torch.cuda.is_available())
for pkg in ("nvidia-nccl-cu13", "tile-kernels", "tilelang", "flash-attn-4", "deep-ep", "deep-gemm", "deep-select", "flash-mla"):
    print(pkg, md.version(pkg))
nccl_paths = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "/libnccl.so" in line}
assert len(nccl_paths) == 1, nccl_paths
nccl = nccl_paths.pop()
num = ctypes.c_int()
assert ctypes.CDLL(nccl).ncclGetVersion(ctypes.byref(num)) == 0
print("NCCL library", nccl, "runtime", num.value, "PyTorch build", torch.cuda.nccl.version())
assert num.value == 23203
site = Path(sysconfig.get_paths()["purelib"])
for folder, pattern, has_cubin in (
    (Path("deepinfer/_so/nvidia-x86_64"), "_C*.so", False),
    (Path("deepinfer/disagg"), "_nvlink_engram_ext*.so", True),
    (site / "deep_ep", "_C*.so", False),
    (site / "deep_gemm", "_C*.so", False),
    (site / "deep_select", "*.so", True),
    (site / "flash_mla", "*.so", True),
):
    libs = [p for p in folder.rglob(pattern) if p.is_file() and p.stat().st_size]
    assert libs, folder
    for lib in libs:
        elf = subprocess.check_output(["readelf", "-h", str(lib)], text=True)
        assert "X86-64" in elf, lib
        print("ELF", lib, lib.stat().st_size)
    if has_cubin:
        listing = "".join(subprocess.check_output(["cuobjdump", "--list-elf", str(p)], text=True) for p in libs)
        assert "sm_100" in listing, (folder, listing[:250])
        print("GPU targets", sorted(set(re.findall(r"sm_\d+[af]?", listing))))
PY
python benchmarks/run_b200_bench.py --system 4p4d --mode offline --concurrency 16 --limit-requests 32 --output-tokens 16 --dummy --dry-run --output-dir /tmp/check
python -c 'import json; p=json.load(open("/tmp/check/plan.json")); assert p["num_requests_per_qps"]==32 and p["qps_list"]==[16] and p["dummy"]'
python -m pytest -q -p no:cacheprovider tests/unit/test_model_path.py tests/unit/test_topology_bind.py
# The host need not have an NVIDIA driver. This path is only applied to CPU checks.
export LD_LIBRARY_PATH="/usr/local/cuda/compat:$LD_LIBRARY_PATH"
python - <<'NATIVE'
import ctypes
import sysconfig
from pathlib import Path

import torch
from deepinfer._C.engine import SequenceData

s = SequenceData([1, 2, 3])
s.append_token_id(4)
s.extend_token_ids([9, 10])
assert s.get_token_ids() == [1, 2, 3, 4, 9, 10] and s.get_len() == 6 and s.get_last_token_id() == 10
print("SequenceData passed", s.get_token_ids())
for pkg in ("deep_select", "deep_gemm", "deep_ep", "flash_mla"):
    for so in (Path(sysconfig.get_paths()["purelib"]) / pkg).glob("*.so"):
        ctypes.CDLL(str(so))
        print("Loaded", so)
NATIVE
python -m pytest -q -p no:cacheprovider tests/unit/test_moe_profile_scope.py tests/unit/test_yoco_boundary.py
echo "CPU checks passed. Eight-B200 inference still needs hardware validation."
CONTAINER
