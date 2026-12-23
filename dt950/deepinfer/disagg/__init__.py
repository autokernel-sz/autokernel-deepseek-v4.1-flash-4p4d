# SPDX-License-Identifier: Apache-2.0
"""Single-node 4P+4D Prefill/Decode disaggregation components for Ascend 950DT (Lingqu 1DMESH)."""

from deepinfer.disagg.adaptive_scheduler import (
    ADMISSIONS_FILE,
    LONG_PROMPT_THRESHOLD,
    ClosedLoopIngress,
    adaptive_vote,
    choose_short_round,
    init_closed_loop_admissions,
    promote,
    resolve_promotion_offset,
)
from deepinfer.disagg.hccl_bridge import (
    LingquHcclP2PBridge,
    allocate_consumer_boundary,
    build_layer20_yoco_p2p_tensors,
)

__all__ = [
    "ADMISSIONS_FILE",
    "LONG_PROMPT_THRESHOLD",
    "ClosedLoopIngress",
    "LingquHcclP2PBridge",
    "adaptive_vote",
    "allocate_consumer_boundary",
    "build_layer20_yoco_p2p_tensors",
    "choose_short_round",
    "init_closed_loop_admissions",
    "promote",
    "resolve_promotion_offset",
]
