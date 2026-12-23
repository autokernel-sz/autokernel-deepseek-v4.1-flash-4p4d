# SPDX-License-Identifier: Apache-2.0
# Derived from vLLM; modified by DeepSeek and AutoKernel Contributors.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from deepinfer import PLATFORM, envs
from deepinfer.model_executor.layers.tilelang_ops.gather import gather
from deepinfer.model_executor.parallel_utils.parallel_state import PG
from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer
from deepinfer.model_executor.utils import reconstruct_param

if TYPE_CHECKING:
    from deep_ep import EngramBuffer


class VocabParallelEmbedding(torch.nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        weight: torch.nn.Parameter,
        *,
        enable_ub_shard: bool = False,
    ) -> None:
        super().__init__()

        assert weight.shape == (num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self._ub_buffer: EngramBuffer | None = None
        self._pending_shard: torch.Tensor | None = None
        self._raw_source_weight: torch.Tensor | None = None
        self._ub_max_tokens = 4096

        ep_group = PG.expert_parallel_group() if torch.distributed.is_initialized() else None
        ep_size = ep_group.size() if ep_group is not None else 1
        use_ub_shard = (
            enable_ub_shard
            and not isinstance(self, ParallelLMHead)
            and PLATFORM.is_npu
            and envs.DEEPINFER_UB_SHARDED_EMBED
            and ep_group is not None
            and ep_size > 1
            and num_embeddings % ep_size == 0
        )

        if use_ub_shard:
            assert ep_group is not None
            self._ep_group = ep_group
            ep_rank = ep_group.rank()
            self._rows_per_rank = num_embeddings // ep_size
            start_row = ep_rank * self._rows_per_rank
            end_row = start_row + self._rows_per_rank
            self._pending_shard = weight.data[start_row:end_row].contiguous()
            self._raw_source_weight = weight.data
            # Keep a 0-row NPU parameter so .weight.dtype / .weight.device / .weight.new_zeros(...) remain valid
            self.weight = torch.nn.Parameter(
                torch.empty((0, embedding_dim), dtype=weight.dtype, device="cuda"),
                requires_grad=False,
            )
            self.register_buffer("_zero_i32", torch.zeros((), dtype=torch.int32, device="cuda"), persistent=False)
            self.register_buffer("_zero_bf16", torch.zeros((), dtype=weight.dtype, device="cuda"), persistent=False)
        else:
            self.weight = reconstruct_param(weight)

    def initialize_userbuffer(self) -> None:
        if self._pending_shard is None:
            return
        self._ub_buffer = userbuffer.allocate_vocab_embed(
            self._ep_group,
            self._rows_per_rank,
            self.embedding_dim,
            max_num_tokens=self._ub_max_tokens,
        )
        self._ub_buffer.write([self._pending_shard], sfs=None)
        self._pending_shard = None
        if self._raw_source_weight is not None:
            self._raw_source_weight.untyped_storage().resize_(0)
            self._raw_source_weight = None

    def _fetch_ub_chunk(self, ids_1d: torch.Tensor) -> torch.Tensor:
        assert self._ub_buffer is not None
        oob = (ids_1d < 0) | (ids_1d >= self.num_embeddings)
        ids_i32 = ids_1d if ids_1d.dtype == torch.int32 else ids_1d.to(torch.int32)
        safe_ids = torch.where(oob, self._zero_i32, ids_i32).view(1, -1, 1)
        fetched = self._ub_buffer.fetch(safe_ids, use_tma_aligned_col_major_sf=False)[0]()
        return torch.where(oob.unsqueeze(-1), self._zero_bf16, fetched)

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        if self._ub_buffer is None:
            return gather(self.weight, input_)

        orig_shape = input_.shape
        flat_ids = input_.reshape(-1)
        total_tokens = flat_ids.numel()
        if total_tokens == 0:
            return self.weight.new_empty((*orig_shape, self.embedding_dim))
        if total_tokens <= self._ub_max_tokens:
            out = self._fetch_ub_chunk(flat_ids)
        else:
            chunks = [
                self._fetch_ub_chunk(flat_ids[start : start + self._ub_max_tokens])
                for start in range(0, total_tokens, self._ub_max_tokens)
            ]
            out = torch.cat(chunks, dim=0)
        return out.view(*orig_shape, self.embedding_dim)


class ParallelLMHead(VocabParallelEmbedding):
    def forward(self, input_: torch.Tensor) -> None:
        del input_
        raise RuntimeError("LMHead's weights should be used in the sampler.")
