# SPDX-License-Identifier: Apache-2.0
"""Unit tests for deepinfer.disagg.adaptive_scheduler and ClosedLoopIngress."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deepinfer.disagg.adaptive_scheduler import (
    ClosedLoopIngress,
    adaptive_vote,
    choose_short_round,
    init_closed_loop_admissions,
    promote,
    resolve_promotion_offset,
)


def _req(req_idx: int, prompt_len: int) -> dict:
    return {"req_idx": req_idx, "prompt_len": prompt_len}


class AdaptiveSchedulerTests(unittest.TestCase):
    def test_promotes_short_past_long_when_all_ranks_can_short(self):
        q0 = [(0.0, _req(0, 8000)), (0.1, _req(4, 500))]
        q1 = [(0.0, _req(1, 500)), (0.1, _req(5, 8000))]
        bypass: dict[int, int] = {}
        v0 = adaptive_vote(q0, 0, elapsed=0.5, free_slots=4, bypass=bypass)
        v1 = adaptive_vote(q1, 0, elapsed=0.5, free_slots=4, bypass=bypass)
        totals = [v0[i] + 3 * v1[i] for i in range(5)]
        self.assertTrue(choose_short_round(totals))
        self.assertEqual(resolve_promotion_offset(v0, totals), 1)
        self.assertEqual(resolve_promotion_offset(v1, totals), 0)
        promote(q0, 0, 1, bypass)
        self.assertEqual(q0[0][1]["req_idx"], 4)
        self.assertEqual(bypass[0], 1)

    def test_clusters_long_when_all_short_impossible(self):
        q0 = [(0.0, _req(0, 9000)), (0.1, _req(4, 9000))]
        q1 = [(0.0, _req(1, 500)), (0.1, _req(5, 9000))]
        bypass: dict[int, int] = {}
        v0 = adaptive_vote(q0, 0, elapsed=0.3, free_slots=4, bypass=bypass)
        v1 = adaptive_vote(q1, 0, elapsed=0.3, free_slots=4, bypass=bypass)
        totals = [v0[i] + 3 * v1[i] for i in range(5)]
        self.assertFalse(choose_short_round(totals))
        self.assertEqual(resolve_promotion_offset(v1, totals), 1)

    def test_expands_lookahead_under_backlog(self):
        q = [(0.0 + 0.01 * i, _req(i * 4, 8000)) for i in range(6)] + [(0.07, _req(24, 300))]
        v_busy = adaptive_vote(q, 0, elapsed=0.5, free_slots=4, bypass={})
        self.assertEqual(v_busy[6], 1)
        self.assertEqual(v_busy[4], 6)

    def test_starvation_cap_prevents_infinite_deferral(self):
        q = [(0.0, _req(0, 8000)), (0.1, _req(4, 300))]
        bypass = {0: 4}
        v = adaptive_vote(q, 0, elapsed=0.5, free_slots=4, bypass=bypass)
        self.assertEqual(v[2], 0)
        self.assertEqual(v[4], 0)

    def test_zero_wait_never_peeks_unarrived(self):
        q = [(0.0, _req(0, 8000)), (10.0, _req(4, 300))]
        v = adaptive_vote(q, 0, elapsed=0.5, free_slots=4, bypass={})
        self.assertEqual(v[4], 0)

    def test_closed_loop_admission_and_completion_progression(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "admissions.bin"
            p.write_bytes(init_closed_loop_admissions([2], 6))
            ing0 = ClosedLoopIngress(p, 6)
            ing1 = ClosedLoopIngress(p, 6)
            try:
                q0 = [(float("inf"), {"req_idx": i}) for i in (0, 2, 4)]
                q1 = [(float("inf"), {"req_idx": i}) for i in (1, 3, 5)]
                ing0.refresh(0, q0, rank=0, num_ranks=2)
                ing1.refresh(0, q1, rank=1, num_ranks=2)
                self.assertEqual(q0[0][0], 0.0)
                self.assertEqual(q1[0][0], 0.0)
                self.assertEqual(q0[1][0], float("inf"))
                self.assertEqual(q1[1][0], float("inf"))

                origin = time.clock_gettime(time.CLOCK_MONOTONIC) - 1.0
                for req_id in range(4):
                    ing0.complete(0, req_id, 0.1 + 0.01 * req_id, origin)
                ing0.refresh(0, q0, rank=0, num_ranks=2)
                ing1.refresh(0, q1, rank=1, num_ranks=2)
                res = ing0.result(0)
                self.assertEqual(len(res), 6)
                self.assertEqual(res[:2], [0.0, 0.0])
                self.assertTrue(all(0.0 < t < float("inf") for t in res[2:]))
            finally:
                ing0.close()
                ing1.close()


if __name__ == "__main__":
    unittest.main()
