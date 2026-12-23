"""NVIDIA B200 single-node 4P+4D Prefill/Decode Disaggregation utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from deepinfer.disagg.adaptive_scheduler import (
    ADMISSIONS_FILE,
    LONG_PROMPT_THRESHOLD,
    ClosedLoopIngress,
    init_closed_loop_admissions,
    plan_global_round,
)

if TYPE_CHECKING:
    from deepinfer.disagg.nvlink_engram import NvlinkEngramBuffer
    from deepinfer.disagg.nvlink_ipc_bridge import (
        NvlinkAsyncIpcReceiver,
        NvlinkAsyncIpcSender,
        allocate_consumer_boundary,
    )

__all__ = [
    "ADMISSIONS_FILE",
    "LONG_PROMPT_THRESHOLD",
    "ClosedLoopIngress",
    "NvlinkAsyncIpcReceiver",
    "NvlinkAsyncIpcSender",
    "NvlinkEngramBuffer",
    "allocate_consumer_boundary",
    "init_closed_loop_admissions",
    "plan_global_round",
]


def __getattr__(name: str) -> Any:
    """Lazily import CUDA/PyTorch-dependent disaggregation helpers on demand."""
    if name == "NvlinkEngramBuffer":
        from deepinfer.disagg.nvlink_engram import NvlinkEngramBuffer

        return NvlinkEngramBuffer
    if name in ("NvlinkAsyncIpcReceiver", "NvlinkAsyncIpcSender", "allocate_consumer_boundary"):
        from deepinfer.disagg import nvlink_ipc_bridge

        return getattr(nvlink_ipc_bridge, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
