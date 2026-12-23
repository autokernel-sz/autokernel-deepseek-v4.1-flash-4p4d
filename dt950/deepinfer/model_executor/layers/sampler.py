# SPDX-License-Identifier: Apache-2.0
# Derived from vLLM; modified by DeepSeek and AutoKernel Contributors.

"""Coordinate target sampling and MTP draft generation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from deepinfer import envs
from deepinfer.model_executor.input_metadata import InputMetadata
from deepinfer.model_executor.layers.target_sampling import TargetSampling
from deepinfer.model_executor.sampling_inputs import MTPDecodeInput, MTPDriverInput, MTPSamplingInput, SamplerInputs
from deepinfer.model_executor.utils import Movable
from deepinfer.sequence import SamplerOutput, SequenceMetadata
from deepinfer.worker.cache_engine import GPUCacheInterface

if TYPE_CHECKING:
    from deepinfer.model_executor.models.mtp.dflash import DFlash
    from deepinfer.model_executor.models.mtp.treespark import TreeSparkRuntime


class Sampler(nn.Module):
    """顺序执行 target sampling 和 MTP draft generation。

    NOTE MTP info pool 存在跨 step 的写后读依赖：本轮 verification 读取上一轮 DFlash 写入的 pool；
    二者 cuda graph replay 当前位于同一 stream，执行顺序由 stream 保证。
    """

    def __init__(self, vocab_size: int, max_num_seqs: int) -> None:
        super().__init__()
        self.target_sampling = TargetSampling(vocab_size, max_num_seqs, nn.Identity())
        self.mtp_enabled = envs.DEEPINFER_USE_NEXTN_DECODE > 0
        self.treespark_runtime: TreeSparkRuntime | None = None

    def forward(
        self,
        mtp_module: DFlash | None,
        embedding: torch.Tensor,
        hidden_states: Movable[torch.Tensor],
        sampler_inputs: SamplerInputs,
        main_input_metadata: InputMetadata,
        nextn_kv_caches: GPUCacheInterface | None = None,
        seq_metadata_list: list[SequenceMetadata] | None = None,
    ) -> SamplerOutput:
        branch_hidden = None
        ts_max_offset = 0
        ts_min_offset = 0
        ts_rt = self.treespark_runtime
        if (
            ts_rt is not None
            and ts_rt.active_plan is not None
            and not main_input_metadata.is_prompt
        ):
            raw_h = hidden_states._value
            assert raw_h is not None
            ts_min_offset = ts_rt.active_plan.min_hidden_offset
            ts_max_offset = ts_rt.active_plan.max_hidden_offset
            branch_hidden = raw_h[ts_min_offset:ts_max_offset]

        output, verified_context = self.target_sampling(
            embedding,
            hidden_states,
            sampler_inputs,
            is_prompt=main_input_metadata.is_prompt,
            req_cnt=main_input_metadata.num_reqs,
            mtp_info_pool=mtp_module.mtp_info_pool if mtp_module is not None else None,
            seq_metadata_list=seq_metadata_list,
            treespark_max_offset=ts_max_offset,
        )
        if main_input_metadata.is_prompt or not self.mtp_enabled:
            return output

        assert mtp_module is not None
        if branch_hidden is not None and ts_rt is not None and mtp_module.mtp_info_pool is not None:
            precomputed_logits = (
                self.target_sampling.captured_logits[ts_min_offset:ts_max_offset]
                if (
                    self.target_sampling.decode_graph_runner is not None
                    and self.target_sampling.captured_logits is not None
                )
                else None
            )
            verified_context = ts_rt.verify_and_commit_on_device(
                branch_hidden=branch_hidden,
                precomputed_branch_logits=precomputed_logits,
                embedding=embedding,
                output_norm=self.target_sampling.output_norm,
                vocab_size=self.target_sampling.vocab_size,
                mtp_info_pool=mtp_module.mtp_info_pool,
                sampler_output=output,
                verified_context=verified_context,
            )

        driver = None
        if verified_context is not None:
            driver_inputs = sampler_inputs.driver
            assert driver_inputs is not None and driver_inputs.speculative is not None
            driver = MTPDriverInput(
                golden_tokens=verified_context.golden_tokens,
                last_valid_offset=verified_context.last_valid_offset,
                emitted_stop_token=verified_context.emitted_stop_token,
                sampling=MTPSamplingInput(
                    kernel_inputs=driver_inputs.kernel,
                    mtp_info_write_slots=driver_inputs.speculative.mtp_info_write_slots,
                ),
            )
        drafts = mtp_module.decode_forward(
            main_input_metadata=main_input_metadata,
            nextn_kv_caches=nextn_kv_caches,
            decode_input=MTPDecodeInput(first_token_positions=sampler_inputs.decode.mtp_first_token_positions, driver=driver),
        )
        if drafts is not None:
            output.predict_token_ids_gpu = drafts.token_ids
            output.confidence_rates_gpu = drafts.confidence_rates
            # Worker consumes these shared CPU buffers before the next sampler.
            output.predict_tokens = mtp_module.output_cpu.narrow(main_input_metadata.num_reqs)
            if envs.DEEPINFER_ENABLE_TREESPARK and mtp_module.mtp_info_pool is not None:
                mtp_module.mtp_info_pool.sync_alt_to_host_async()
        return output
