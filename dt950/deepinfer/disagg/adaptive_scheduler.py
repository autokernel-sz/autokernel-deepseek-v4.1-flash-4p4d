# SPDX-License-Identifier: Apache-2.0
"""Backlog-adaptive 4P prefill batch scheduler and closed-loop admission ledger.

Zero-wait cooperative scheduling across 4 P ranks: each rank inspects only already-arrived
requests in its local prefix and exchanges a 5-integer CPU all_reduce vote to prioritize
all-short rounds under light load, widen lookahead to cluster long prompts under backlog,
and enforce per-request bypass and age bounds against starvation.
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


def _is_long(item: dict[str, Any], prefix_tokens: int = 2) -> bool:
    return int(item["prompt_len"]) + prefix_tokens > LONG_PROMPT_THRESHOLD


def choose_short_round(votes: list[int]) -> bool:
    """Return True when all active P ranks can form an all-short prefill round while bypassing at least one long head."""
    ready, _, can_short, long_heads, _ = votes[:5]
    return ready == can_short and long_heads > 0


def adaptive_vote(
    queue: list[tuple[float, dict[str, Any]]],
    cursor: int,
    elapsed: float,
    free_slots: int,
    bypass: dict[int, int],
    prefix_tokens: int = 2,
) -> list[int]:
    """Compute per-P-rank backlog-adaptive bidirectional lookahead vote.

    The first 5 integers participate in the cross-P-rank CPU all_reduce:
      [ready, remaining, can_form_short_round, head_is_long, short_offset]
    Elements [5] (local long offset for clustering) and [6] (busy flag) stay rank-local.
    """
    n = len(queue) - cursor
    if not n or not free_slots or queue[cursor][0] > elapsed:
        return [0, n, 0, 0, 0, 0, 0]
    head_long = _is_long(queue[cursor][1], prefix_tokens)
    busy = n >= 4 and queue[cursor + 3][0] <= elapsed
    cap = (12 if busy else 4) if head_long else (2 if busy else 1)
    offset = 0
    if free_slots >= 2:
        for j in range(min(n, 12 if busy else 4)):
            at, item = queue[cursor + j]
            if at > elapsed:
                break
            if _is_long(item, prefix_tokens) != head_long:
                offset = j
                break
            if bypass.get(item["req_idx"], 0) >= cap:
                break
            age = elapsed - at
            if head_long:
                if not busy and age >= 2.5 - 0.5 * j:
                    break
            else:
                reserve = 0.8 - (0.1 if busy else 0.15) * j
                if age >= reserve and (not busy or age < 2.0):
                    break
    return [
        1,
        n,
        int(not head_long or offset > 0),
        int(head_long),
        offset if head_long else 0,
        0 if head_long else offset,
        int(busy),
    ]


def resolve_promotion_offset(local: list[int], totals: list[int]) -> int:
    """Resolve per-rank promotion offset from local vote and all-reduced totals."""
    if choose_short_round(totals):
        return local[4]
    return local[5] if len(local) > 5 and totals[3] else 0


def promote(
    queue: list[tuple[float, dict[str, Any]]],
    cursor: int,
    offset: int,
    bypass: dict[int, int],
) -> None:
    """Promote queue[cursor + offset] to queue[cursor], incrementing bypass counts on deferred items."""
    if not offset:
        return
    for j in range(cursor, cursor + offset):
        idx = queue[j][1]["req_idx"]
        bypass[idx] = bypass.get(idx, 0) + 1
    prefix = queue[cursor : cursor + offset]
    queue[cursor : cursor + offset + 1] = [queue[cursor + offset]] + prefix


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

    def _base(self, point_id: int) -> int:
        return point_id * self.stride

    def complete(self, point_id: int, completing_req_idx: int, elapsed_s: float, origin_s: float) -> None:
        base = self._base(point_id)
        fcntl.flock(self.file, fcntl.LOCK_EX)
        try:
            (admitted,) = COUNT_STRUCT.unpack_from(self.data, base)
            if admitted >= self.n:
                return
            now = max(elapsed_s, time.clock_gettime(time.CLOCK_MONOTONIC) - origin_s)
            if admitted:
                prev, _ = ENTRY_STRUCT.unpack_from(self.data, base + COUNT_STRUCT.size + (admitted - 1) * ENTRY_STRUCT.size)
                now = max(now, prev)
            ENTRY_STRUCT.pack_into(
                self.data,
                base + COUNT_STRUCT.size + admitted * ENTRY_STRUCT.size,
                now,
                completing_req_idx,
            )
            COUNT_STRUCT.pack_into(self.data, base, admitted + 1)
        finally:
            fcntl.flock(self.file, fcntl.LOCK_UN)

    def refresh(self, point_id: int, local_queue: list[tuple[float, dict[str, Any]]], rank: int, num_ranks: int) -> None:
        base = self._base(point_id)
        (admitted,) = COUNT_STRUCT.unpack_from(self.data, base)
        cur = self.cursor.get(point_id, 0)
        for pos in range(cur, admitted):
            if pos % num_ranks == rank:
                j = pos // num_ranks
                at, _ = ENTRY_STRUCT.unpack_from(self.data, base + COUNT_STRUCT.size + pos * ENTRY_STRUCT.size)
                local_queue[j] = (at, local_queue[j][1])
        self.cursor[point_id] = admitted

    def result(self, point_id: int) -> list[float]:
        base = self._base(point_id)
        (admitted,) = COUNT_STRUCT.unpack_from(self.data, base)
        if admitted != self.n:
            raise RuntimeError(f"Incomplete closed-loop admissions: {admitted}/{self.n}")
        return [
            ENTRY_STRUCT.unpack_from(self.data, base + COUNT_STRUCT.size + i * ENTRY_STRUCT.size)[0]
            for i in range(self.n)
        ]
