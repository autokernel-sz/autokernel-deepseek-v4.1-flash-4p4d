"""Run two CPU-only scheduling checks and generate synthetic plans with the original CLIs."""

import json
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    print("CPU verification only. This image cannot run GPU/NPU inference.")
    scheduler = runpy.run_path(str(ROOT / "b200/deepinfer/disagg/adaptive_scheduler.py"))
    queue = [(0.0, {"prompt_len": 512}) for _ in range(4)] + [(1.0, {"prompt_len": 1024})]
    sent = [False] * len(queue)
    plan = scheduler["plan_global_round"]
    batch, head = plan(queue, sent, 0, 0.0, [1] * 4, {}, 12, 12288)
    assert [len(rank) for rank in batch] == [1] * 4
    assert sorted(i for rank in batch for i, _ in rank) == list(range(4))
    assert sent == [True] * 4 + [False] and head == 4
    batch, head = plan(queue, sent, head, 1.0, [0, 1, 0, 0], {}, 12, 12288)
    assert batch == [[], [(4, 1.0)], [], []] and head == 5
    print("B200 scheduler passed arrival and capacity checks.")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests/unit",
            "-p",
            "test_adaptive_scheduler.py",
            "-v",
        ],
        cwd=ROOT / "dt950",
        check=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        for system, concurrency, n in [("b200", 16, 32), ("dt950", 8, 16)]:
            target = Path(tmp) / system
            subprocess.run(
                [
                    sys.executable,
                    f"benchmarks/run_{system}_bench.py",
                    "--system",
                    "4p4d",
                    "--mode",
                    "offline",
                    "--concurrency",
                    str(concurrency),
                    "--limit-requests",
                    str(n),
                    "--output-tokens",
                    "16",
                    "--dummy",
                    "--dry-run",
                    "--output-dir",
                    str(target),
                ],
                cwd=ROOT / system,
                check=True,
            )
            doc = json.loads((target / "plan.json").read_text())
            assert doc["num_requests_per_qps"] == n and doc["output_tokens_per_request"] == 16
            assert doc["qps_list"] == [concurrency] and doc["dummy"]
            assert (target / "admissions.bin").stat().st_size == 8 + n * 16
            print(f"{system} plan OK: {n} requests, concurrency {concurrency}, 16 output tokens.")


if __name__ == "__main__":
    main()
