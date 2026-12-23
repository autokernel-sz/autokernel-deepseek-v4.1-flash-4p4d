"""Global dynamic 4P prefill packing scheduler and closed-loop ingress.

Provides:
- ``plan_global_round``: zero-wait length-matched LPT + valley-filling bin-packer with EDF
  aging priority for 4P EP=4 prefill rounds.
- ``ClosedLoopIngress`` / ``init_closed_loop_admissions``: cross-process monotonic
  closed-loop concurrency admission ledger backed by flock + mmap.

Free of accelerator runtime imports at module load time.
"""

from __future__ import annotations

import fcntl
import mmap
import struct
import time
from pathlib import Path
from typing import Any

LONG_PROMPT_THRESHOLD = 4096
COUNT_STRUCT = struct.Struct("<Q")
ENTRY_STRUCT = struct.Struct("<dq")  # (ingress_seconds, completing_req_idx)
ADMISSIONS_FILE = "admissions.bin"


def init_closed_loop_admissions(caps: list[int], num_requests: int) -> bytes:
    """Build initial mmap payload for multi-process closed-loop concurrency admission."""
    data = bytearray()
    for cap in caps:
        if not 0 < cap <= num_requests:
            raise ValueError(f"Invalid concurrency cap {cap} for n={num_requests}")
        data += (
            COUNT_STRUCT.pack(cap)
            + ENTRY_STRUCT.pack(0.0, -1) * cap
            + ENTRY_STRUCT.pack(float("inf"), -1) * (num_requests - cap)
        )
    return bytes(data)


class ClosedLoopIngress:
    """Cross-process monotonic closed-loop admission ledger backed by flock + mmap."""

    def __init__(self, path: str | Path, num_requests: int) -> None:
        self.file = open(path, "r+b")
        self.data = mmap.mmap(self.file.fileno(), 0)
        self.n = num_requests
        self.stride = COUNT_STRUCT.size + num_requests * ENTRY_STRUCT.size
        self.cursor: dict[int, int] = {}

    def close(self) -> None:
        self.data.close()
        self.file.close()

    def complete(self, point: int, req_idx: int, end_rel_s: float, origin_s: float) -> None:
        off = point * self.stride
        fcntl.flock(self.file, fcntl.LOCK_EX)
        try:
            (k,) = COUNT_STRUCT.unpack_from(self.data, off)
            if k < self.n:
                at = time.clock_gettime(time.CLOCK_MONOTONIC) - origin_s
                if not (0 < end_rel_s <= at):
                    raise AssertionError(f"Monotonic violation: end={end_rel_s}, at={at}")
                ENTRY_STRUCT.pack_into(self.data, off + COUNT_STRUCT.size + k * ENTRY_STRUCT.size, at, req_idx)
                COUNT_STRUCT.pack_into(self.data, off, k + 1)
        finally:
            fcntl.flock(self.file, fcntl.LOCK_UN)

    def refresh(
        self,
        point: int,
        queue: list[tuple[float, dict[str, Any]]],
        rank: int,
        num_ranks: int,
    ) -> None:
        off = point * self.stride
        fcntl.flock(self.file, fcntl.LOCK_SH)
        try:
            (k,) = COUNT_STRUCT.unpack_from(self.data, off)
            pos = self.cursor.get(point, rank)
            while pos < k:
                j = pos // num_ranks
                _, item = queue[j]
                if item["req_idx"] != pos:
                    raise AssertionError(f"Expected req_idx={pos}, got {item['req_idx']}")
                at, _ = ENTRY_STRUCT.unpack_from(self.data, off + COUNT_STRUCT.size + pos * ENTRY_STRUCT.size)
                queue[j] = (at, item)
                pos += num_ranks
            self.cursor[point] = pos
        finally:
            fcntl.flock(self.file, fcntl.LOCK_UN)

    def result(self, point: int) -> list[float]:
        off = point * self.stride
        if COUNT_STRUCT.unpack_from(self.data, off)[0] != self.n:
            raise AssertionError(f"Point {point} did not complete all {self.n} requests")
        return [
            ENTRY_STRUCT.unpack_from(self.data, off + COUNT_STRUCT.size + j * ENTRY_STRUCT.size)[0]
            for j in range(self.n)
        ]


def plan_global_round(
    global_queue: list[tuple[float, dict[str, Any]]],
    dispatched: list[bool],
    head_ptr: int,
    elapsed: float,
    free_counts: list[int],
    bypass: dict[int, int],
    pack_max_seqs: int,
    pack_min_budget: int,
    prefix_tokens: int = 2,
    scan_limit: int = 128,
) -> tuple[list[list[tuple[int, float]]], int]:
    """Global length-matched 4-rank LPT + valley-filling bin-packer for 4P EP=4 rounds.

    Zero-wait: only considers already-arrived requests (arr_s <= elapsed).
    Eliminates static i%4 rank skew and minimizes EP=4 max/mean token straggler waste.
    """
    n_total = len(global_queue)
    while head_ptr < n_total and dispatched[head_ptr]:
        head_ptr += 1

    ready: list[tuple[int, float, int, bool, float]] = []  # (idx, arr_s, plen, is_long, age)
    idx = head_ptr
    while idx < n_total and len(ready) < scan_limit:
        if not dispatched[idx]:
            arr_s, item = global_queue[idx]
            if arr_s > elapsed:
                break
            plen = int(item["prompt_len"]) + prefix_tokens
            ready.append((idx, arr_s, plen, plen > LONG_PROMPT_THRESHOLD, elapsed - arr_s))
        idx += 1

    cap = [min(pack_max_seqs, max(0, fc)) for fc in free_counts]
    avail_ranks = [r for r in range(4) if cap[r] > 0]
    if not ready or not avail_ranks:
        return [[], [], [], []], head_ptr

    assigned: list[list[tuple[int, float]]] = [[], [], [], []]
    rtoks = [0, 0, 0, 0]
    picked_set: set[int] = set()

    def _pick_rank(plen: int, max_budget: int) -> int:
        best_r = -1
        best_key = None
        for r in avail_ranks:
            if len(assigned[r]) >= cap[r]:
                continue
            if rtoks[r] > 0 and rtoks[r] + plen > max_budget:
                continue
            key = (rtoks[r], -(free_counts[r] - len(assigned[r])), r)
            if best_key is None or key < best_key:
                best_key = key
                best_r = r
        return best_r

    def _assign(cand: tuple[int, float, int, bool, float], r: int) -> None:
        c_idx, c_arr, c_len, _, _ = cand
        assigned[r].append((c_idx, c_arr))
        rtoks[r] += c_len
        picked_set.add(c_idx)

    # 1. Urgent / aging requests first (EDF: tightest SLA slack first, then longest first -> LPT)
    urgent = [c for c in ready if (c[4] >= (2.0 if c[3] else 0.70)) or bypass.get(c[0], 0) >= 8]
    if urgent:
        # Bucket by remaining SLA slack (0.25s buckets) so near-deadline short prompts (2s SLA)
        # take priority over 4s long prompts, sorting descending by length within each bucket.
        urgent.sort(key=lambda c: (int(((4.0 if c[3] else 2.0) - c[4]) / 0.25), -c[2], c[1]))
        max_urg_budget = min(15872, max(urgent[0][2], pack_min_budget))
        for c in urgent:
            r = _pick_rank(c[2], max_urg_budget)
            if r >= 0:
                _assign(c, r)

    rem_long = [c for c in ready if c[3] and c[0] not in picked_set]
    rem_short = [c for c in ready if (not c[3]) and c[0] not in picked_set]

    # 2. Seed phase on remaining empty ranks
    empty_ranks = [r for r in avail_ranks if len(assigned[r]) == 0]
    if empty_ranks:
        has_urgent_long = any(rtoks[r] > LONG_PROMPT_THRESHOLD for r in avail_ranks)
        do_long_round = (
            has_urgent_long
            or len(rem_long) >= len(empty_ranks)
            or (len(rem_long) > 0 and (rem_long[0][4] >= 0.45 or len(rem_short) < len(empty_ranks)))
        )
        if do_long_round and rem_long:
            if has_urgent_long:
                anchor_len = max(rtoks)
                pool = sorted(rem_long[:24], key=lambda c: (0 if c[2] <= anchor_len else 1, abs(c[2] - anchor_len), c[1]))
            else:
                anchor = rem_long[0]
                anchor_len = anchor[2]
                others = sorted(rem_long[1:24], key=lambda c: (abs(c[2] - anchor_len), c[1]))
                pool = [anchor] + others
            for c in pool:
                if not empty_ranks:
                    break
                r = min(empty_ranks, key=lambda rk: (-(free_counts[rk] - len(assigned[rk])), rk))
                _assign(c, r)
                empty_ranks.remove(r)

    # 3. Valley-filling (under the longest rank's length) or balanced short packing
    max_seeded = max(rtoks)
    if max_seeded > LONG_PROMPT_THRESHOLD:
        round_target = min(15872, max_seeded)
        rem_all = [c for c in ready if c[0] not in picked_set]
        rem_all.sort(key=lambda c: (-c[2], c[1]))
        for c in rem_all:
            if c[2] > round_target:
                continue
            r = _pick_rank(c[2], round_target)
            if r >= 0:
                _assign(c, r)
    else:
        short_pool = [c for c in ready if (not c[3]) and c[0] not in picked_set][: 4 * pack_max_seqs]
        short_pool.sort(key=lambda c: (-c[2], c[1]))
        round_target = min(15872, pack_min_budget)
        for c in short_pool:
            r = _pick_rank(c[2], round_target)
            if r >= 0:
                _assign(c, r)

    # Safety fallback: guarantee progress if ready and avail_ranks are non-empty
    if not picked_set:
        _assign(ready[0], avail_ranks[0])

    max_picked_idx = max(picked_set)
    for c in ready:
        if c[0] not in picked_set and c[0] < max_picked_idx:
            bypass[c[0]] = bypass.get(c[0], 0) + 1
    for p_idx in picked_set:
        dispatched[p_idx] = True
        bypass.pop(p_idx, None)
    while head_ptr < n_total and dispatched[head_ptr]:
        head_ptr += 1

    return assigned, head_ptr
