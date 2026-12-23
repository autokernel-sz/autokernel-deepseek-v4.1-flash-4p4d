# SPDX-License-Identifier: Apache-2.0
"""TreeSpark: NPUGraph padding-slot harvesting for multi-branch speculative draft verification.

Reuses unused static NPUGraph padding rows (B_free = B_graph - sum_i q_i) without additional
main-model NPUGraph forwards or DFlash transformer passes, verifying secondary Markov-conditioned
draft branches via sequential residual rejection sampling (exact greedy equivalence at T=0 and
unbiased target distribution p(y|x) at T>0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from deepinfer.environ import envs
from deepinfer.model_executor.layers.mtp_info_pool import MTPInfoPool, get_nextn_pad_token_ids
from deepinfer.model_executor.layers.sampler_utils import get_logits
from deepinfer.sampling_params import SAMPLING_EPS

if TYPE_CHECKING:
    from deepinfer.model_executor.layers.target_sampling import VerifiedContext
    from deepinfer.sequence import SamplerOutput, SequenceMetadata
    from deepinfer.worker.cache_engine import GPUCacheInterface


def _gumbel_sample(probs: torch.Tensor) -> torch.Tensor:
    """Exact categorical sampling via Gumbel-max using only async device kernels (sync-guard safe)."""
    u = torch.empty_like(probs).uniform_(1e-6, 1.0 - 1e-6)
    gumbel = -(-u.log()).log()
    return (probs.clamp_min(1e-20).log() + gumbel).argmax(dim=-1).to(torch.int32)


@dataclass
class TreeSparkBranchEntry:
    req_idx: int
    read_slot: int
    hidden_offset: int
    branch_q: int
    alt_t1: int
    alt_t2: int
    primary_t1: int
    orig_tail_blocks: list[int]
    scratch_blocks: list[int]
    orig_state_id: int
    scratch_state_id: int
    temperature: float
    primary_ftp: int
    primary_seqlen_q: int


@dataclass
class TreeSparkStepPlan:
    entries: list[TreeSparkBranchEntry]
    min_hidden_offset: int
    max_hidden_offset: int
    kv_caches: GPUCacheInterface
    all_greedy: bool
    req_idx_t: torch.Tensor
    row0_t: torch.Tensor
    row1_t: torch.Tensor
    row2_t: torch.Tensor
    has_q3_t: torch.Tensor
    alt_t1_t: torch.Tensor
    alt_t2_t: torch.Tensor
    src_blk_t: torch.Tensor
    dst_blk_t: torch.Tensor
    blk_branch_idx_t: torch.Tensor
    src_sid_t: torch.Tensor
    dst_sid_t: torch.Tensor
    swa_tok_bytes: int = 0
    state_chunks_per_seq: int = 0
    post_rel_chunks_t: torch.Tensor | None = None


class TreeSparkRuntime:
    """Per-worker runtime for NPUGraph padding-slot harvesting and lossless multi-branch commit."""

    def __init__(self) -> None:
        self.active_plan: TreeSparkStepPlan | None = None
        self._swa_layout_key: tuple[object, int, int, int] | None = None
        self._layer_base_t: torch.Tensor | None = None
        self._tail_offsets_t: torch.Tensor | None = None
        self._step_arange_t: torch.Tensor | None = None
        self.stats: dict[str, int] = {
            "total_decode_steps": 0,
            "steps_with_harvestable_slots": 0,
            "total_free_padding_slots": 0,
            "harvested_padding_slots": 0,
            "branches_scheduled": 0,
            "branches_rescued_1tok": 0,
            "branches_rescued_2tok": 0,
            "extra_accepted_tokens": 0,
        }

    def reset_stats(self) -> None:
        for k in self.stats:
            self.stats[k] = 0

    def _get_swa_chunk_helpers(
        self,
        kv_caches: GPUCacheInterface,
        gpu_states: torch.Tensor,
    ) -> tuple[int, int, int, int, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return zero-copy 528-byte chunk layout metadata & cached device index bases if SWA layout aligns."""
        swa_num_layer = getattr(kv_caches, "swa_num_layer", 0)
        swa_ring = getattr(kv_caches, "swa_block_size_kvstore", 0)
        swa_win = getattr(kv_caches, "swa_block_size_inference", 0)
        swa_bpl = getattr(kv_caches, "swa_bytes_per_layer_kvstore", 0)
        swa_bpl_pad = getattr(kv_caches, "swa_bytes_per_layer_kvstore_pad", -1)
        if swa_num_layer <= 0 or swa_ring <= 0 or swa_bpl <= 0 or swa_bpl != swa_bpl_pad:
            return None
        tok_bytes = swa_bpl // swa_ring
        if tok_bytes <= 0 or tok_bytes * swa_ring != swa_bpl or gpu_states.shape[1] % tok_bytes != 0:
            return None
        chunks_per_seq = gpu_states.shape[1] // tok_bytes
        swa_chunks = swa_num_layer * swa_ring
        if swa_chunks > chunks_per_seq:
            return None

        dev = gpu_states.device
        key = (dev, swa_num_layer, swa_ring, chunks_per_seq)
        if self._swa_layout_key != key:
            self._swa_layout_key = key
            self._layer_base_t = torch.arange(swa_num_layer, dtype=torch.int64, device=dev) * swa_ring
            self._tail_offsets_t = torch.arange(swa_chunks, chunks_per_seq, dtype=torch.int64, device=dev)
            self._step_arange_t = torch.arange(swa_ring, dtype=torch.int64, device=dev)
        assert self._layer_base_t is not None and self._tail_offsets_t is not None and self._step_arange_t is not None
        return (
            tok_bytes,
            chunks_per_seq,
            swa_ring,
            swa_win,
            self._layer_base_t,
            self._tail_offsets_t,
            self._step_arange_t,
        )

    def harvest_padding_slots(
        self,
        seq_metadata_list: list[SequenceMetadata],
        *,
        total_q: int,
        graph_size: int,
        kv_caches: GPUCacheInterface | None,
        mtp_info_pool: MTPInfoPool | None,
        block_size: int,
        nextn: int,
        vocab_size: int,
    ) -> list[SequenceMetadata]:
        """Pack sibling branch SequenceMetadata entries into free NPUGraph padding slots."""
        self.active_plan = None
        free_slots = graph_size - total_q
        self.stats["total_decode_steps"] += 1
        self.stats["total_free_padding_slots"] += max(free_slots, 0)

        if (
            free_slots < 2
            or free_slots * 8 < graph_size
            or len(seq_metadata_list) > envs.DEEPINFER_TREESPARK_MAX_ACTIVE_SEQS
            or nextn < 2
            or kv_caches is None
            or mtp_info_pool is None
            or mtp_info_pool.alt_token_ids_cpu is None
        ):
            return []

        scratch_block_base = getattr(kv_caches, "treespark_scratch_block_base", -1)
        scratch_state_base = getattr(kv_caches, "treespark_scratch_state_base", -1)
        max_branches = getattr(kv_caches, "treespark_max_branches", 0)
        if scratch_block_base < 0 or scratch_state_base < 0 or max_branches <= 0:
            return []

        self.stats["steps_with_harvestable_slots"] += 1
        alt_cpu = mtp_info_pool.alt_token_ids_cpu
        conf_cpu = mtp_info_pool.first_step_conf_cpu
        pad_id = vocab_size - 1
        pad_tail = get_nextn_pad_token_ids(vocab_size)

        primary_ftps: list[int] = []
        running_ftp = 0
        for seq in seq_metadata_list:
            primary_ftps.append(running_ftp)
            running_ftp += seq.seqlen_q

        # Rank eligible requests by ascending first-step confidence (most uncertain first).
        candidates: list[tuple[float, int, int, int, int, int]] = []
        for idx, seq in enumerate(seq_metadata_list):
            if seq.seqlen_q < 2 or seq.so_status != 0 or seq.has_golden_token:
                continue
            read_slot = seq.mtp_info_read_slot
            if read_slot <= 0 or read_slot >= alt_cpu.shape[0]:
                continue
            prim_drafts = seq.last_next_n_token
            if not prim_drafts:
                continue
            prim_t1 = int(prim_drafts[0])
            if prim_t1 < 0 or prim_t1 >= pad_id:
                continue
            alt_t1 = int(alt_cpu[read_slot, 0].item())
            alt_t2 = int(alt_cpu[read_slot, 1].item())
            if alt_t1 < 0 or alt_t1 >= pad_id or alt_t1 == prim_t1:
                continue
            if alt_t2 < 0 or alt_t2 >= vocab_size:
                alt_t2 = pad_id
            conf0 = float(conf_cpu[read_slot].item()) if conf_cpu is not None else 0.5
            if seq.temperature <= SAMPLING_EPS * 1.1 and conf0 > 0.88:
                continue
            candidates.append((conf0, idx, read_slot, alt_t1, alt_t2, prim_t1))

        if not candidates:
            return []

        candidates.sort(key=lambda item: (item[0], item[1]))

        gpu_blocks = kv_caches.gpu_blocks
        gpu_states = kv_caches.state_blocks
        branch_seqs: list[SequenceMetadata] = []
        entries: list[TreeSparkBranchEntry] = []
        cur_offset = total_q
        rem_free = free_slots

        all_orig_blks: list[int] = []
        all_scr_blks: list[int] = []
        all_blk_bidx: list[int] = []
        all_orig_sids: list[int] = []
        all_scr_sids: list[int] = []
        all_hists: list[int] = []
        row0_list: list[int] = []
        row1_list: list[int] = []
        row2_list: list[int] = []
        has_q3_list: list[bool] = []
        local_row = 0

        for _, req_idx, read_slot, alt_t1, alt_t2, prim_t1 in candidates:
            if len(entries) >= max_branches or rem_free < 2:
                break
            seq = seq_metadata_list[req_idx]
            branch_q = min(3, rem_free, seq.seqlen_q)
            if branch_q < 2:
                continue
            if branch_q == 3 and alt_t2 >= pad_id:
                branch_q = 2

            b_slot = len(entries)
            hist_before_g = seq.seqlen_k - seq.seqlen_q
            branch_seqlen_k = hist_before_g + branch_q
            max_seqlen_q_bound = max(branch_q, seq.seqlen_q, 1 + nextn)
            needed_blocks = (hist_before_g + max_seqlen_q_bound + block_size - 1) // block_size
            if len(seq.block_table) < needed_blocks:
                continue
            orig_bt = list(seq.block_table[:needed_blocks])
            if not orig_bt:
                continue

            first_write_blk_idx = hist_before_g // block_size
            num_tail_clone = needed_blocks - first_write_blk_idx
            if num_tail_clone <= 0 or num_tail_clone > 2:
                continue

            scratch_blks = [scratch_block_base + 2 * b_slot + t for t in range(num_tail_clone)]
            orig_tail_blks = orig_bt[first_write_blk_idx:]
            all_orig_blks.extend(orig_tail_blks)
            all_scr_blks.extend(scratch_blks)
            all_blk_bidx.extend([b_slot] * num_tail_clone)

            scratch_sid = scratch_state_base + b_slot
            orig_sid = seq.state_id
            all_orig_sids.append(orig_sid)
            all_scr_sids.append(scratch_sid)
            all_hists.append(hist_before_g)

            row0_list.append(local_row)
            row1_list.append(local_row + 1)
            row2_list.append(local_row + 2 if branch_q >= 3 else local_row + 1)
            has_q3_list.append(branch_q >= 3)
            local_row += branch_q

            branch_bt = orig_bt[:first_write_blk_idx] + scratch_blks
            draft_list = [alt_t1, alt_t2] + pad_tail[2:]
            branch_seq = seq.clone_for_treespark_branch(
                f"{seq.request_id}#ts{b_slot}",
                branch_bt,
                branch_q,
                branch_seqlen_k,
                draft_list[:nextn],
                scratch_sid,
            )

            branch_seqs.append(branch_seq)
            entries.append(
                TreeSparkBranchEntry(
                    req_idx=req_idx,
                    read_slot=read_slot,
                    hidden_offset=cur_offset,
                    branch_q=branch_q,
                    alt_t1=alt_t1,
                    alt_t2=alt_t2,
                    primary_t1=prim_t1,
                    orig_tail_blocks=orig_tail_blks,
                    scratch_blocks=scratch_blks,
                    orig_state_id=orig_sid,
                    scratch_state_id=scratch_sid,
                    temperature=float(seq.temperature),
                    primary_ftp=primary_ftps[req_idx],
                    primary_seqlen_q=seq.seqlen_q,
                )
            )
            cur_offset += branch_q
            rem_free -= branch_q

        if entries:
            self.stats["branches_scheduled"] += len(entries)
            self.stats["harvested_padding_slots"] += cur_offset - total_q
            dev = gpu_blocks.device
            # Pack all int64 metadata into one async H2D transfer overlapped with main NPUGraph
            num_b = len(entries)
            num_blks = len(all_orig_blks)
            packed_i64_cpu = torch.tensor(
                [e.req_idx for e in entries]
                + row0_list
                + row1_list
                + row2_list
                + [int(x) for x in has_q3_list]
                + [e.alt_t1 for e in entries]
                + [e.alt_t2 for e in entries]
                + all_orig_blks
                + all_scr_blks
                + all_blk_bidx
                + all_orig_sids
                + all_scr_sids
                + all_hists,
                dtype=torch.int64,
                device="cpu",
            )
            p_dev = packed_i64_cpu.to(dev, non_blocking=True)
            c = 0
            req_idx_t = p_dev[c : c + num_b]; c += num_b
            row0_t = p_dev[c : c + num_b]; c += num_b
            row1_t = p_dev[c : c + num_b]; c += num_b
            row2_t = p_dev[c : c + num_b]; c += num_b
            has_q3_t = p_dev[c : c + num_b].to(torch.bool); c += num_b
            alt_t1_t = p_dev[c : c + num_b].to(torch.int32); c += num_b
            alt_t2_t = p_dev[c : c + num_b].to(torch.int32); c += num_b
            src_blk_t = p_dev[c : c + num_blks]; c += num_blks
            dst_blk_t = p_dev[c : c + num_blks]; c += num_blks
            blk_branch_idx_t = p_dev[c : c + num_blks]; c += num_blks
            src_sid_t = p_dev[c : c + num_b]; c += num_b
            dst_sid_t = p_dev[c : c + num_b]; c += num_b
            hist_t = p_dev[c : c + num_b]; c += num_b

            # Single batched KV tail-block clone
            gpu_blocks.index_copy_(0, dst_blk_t, gpu_blocks.index_select(0, src_blk_t))

            swa_tok_bytes = 0
            state_chunks_per_seq = 0
            post_rel_chunks_t: torch.Tensor | None = None
            swa_helpers = self._get_swa_chunk_helpers(kv_caches, gpu_states)
            if swa_helpers is not None:
                (
                    swa_tok_bytes,
                    state_chunks_per_seq,
                    swa_ring,
                    swa_win,
                    layer_base_t,
                    tail_offsets_t,
                    step_arange_t,
                ) = swa_helpers
                max_w = max(e.primary_seqlen_q for e in entries)
                max_hist = max(all_hists)
                pre_hist_win = min(max_hist, swa_win) if swa_win > 0 else min(max_hist, swa_ring)
                pre_w = min(swa_ring, pre_hist_win + max_w)
                flat_states = gpu_states.view(-1, swa_tok_bytes)
                if pre_w < swa_ring:
                    pre_start_t = hist_t - pre_hist_win
                    pre_ring_t = torch.remainder(
                        pre_start_t.unsqueeze(1) + step_arange_t[:pre_w].unsqueeze(0),
                        swa_ring,
                    )
                    pre_swa_rel = (layer_base_t[None, :, None] + pre_ring_t[:, None, :]).reshape(num_b, -1)
                    pre_rel = torch.cat([pre_swa_rel, tail_offsets_t.unsqueeze(0).expand(num_b, -1)], dim=1)
                    pre_src_cidx = (src_sid_t.unsqueeze(1) * state_chunks_per_seq + pre_rel).reshape(-1)
                    pre_dst_cidx = (dst_sid_t.unsqueeze(1) * state_chunks_per_seq + pre_rel).reshape(-1)
                    flat_states.index_copy_(0, pre_dst_cidx, flat_states.index_select(0, pre_src_cidx))
                else:
                    gpu_states.index_copy_(0, dst_sid_t, gpu_states.index_select(0, src_sid_t))

                post_w = min(swa_ring, max_w)
                post_ring_t = torch.remainder(
                    hist_t.unsqueeze(1) + step_arange_t[:post_w].unsqueeze(0),
                    swa_ring,
                )
                post_swa_rel = (layer_base_t[None, :, None] + post_ring_t[:, None, :]).reshape(num_b, -1)
                post_rel_chunks_t = torch.cat([post_swa_rel, tail_offsets_t.unsqueeze(0).expand(num_b, -1)], dim=1)
            else:
                gpu_states.index_copy_(0, dst_sid_t, gpu_states.index_select(0, src_sid_t))

            self.active_plan = TreeSparkStepPlan(
                entries=entries,
                min_hidden_offset=total_q,
                max_hidden_offset=cur_offset,
                kv_caches=kv_caches,
                all_greedy=all(e.temperature <= SAMPLING_EPS * 1.1 for e in entries),
                req_idx_t=req_idx_t,
                row0_t=row0_t,
                row1_t=row1_t,
                row2_t=row2_t,
                has_q3_t=has_q3_t,
                alt_t1_t=alt_t1_t,
                alt_t2_t=alt_t2_t,
                src_blk_t=src_blk_t,
                dst_blk_t=dst_blk_t,
                blk_branch_idx_t=blk_branch_idx_t,
                src_sid_t=src_sid_t,
                dst_sid_t=dst_sid_t,
                swa_tok_bytes=swa_tok_bytes,
                state_chunks_per_seq=state_chunks_per_seq,
                post_rel_chunks_t=post_rel_chunks_t,
            )
        return branch_seqs

    def _commit_state_blocks_masked(
        self,
        plan: TreeSparkStepPlan,
        gpu_states: torch.Tensor,
        accept_1_mask: torch.Tensor,
    ) -> None:
        if plan.post_rel_chunks_t is not None and plan.swa_tok_bytes > 0:
            flat_states = gpu_states.view(-1, plan.swa_tok_bytes)
            rel = plan.post_rel_chunks_t
            src_cidx = (plan.src_sid_t.unsqueeze(1) * plan.state_chunks_per_seq + rel).reshape(-1)
            dst_cidx = (plan.dst_sid_t.unsqueeze(1) * plan.state_chunks_per_seq + rel).reshape(-1)
            cmask = accept_1_mask.unsqueeze(1).expand(-1, rel.shape[1]).reshape(-1, 1)
            flat_states.index_copy_(
                0,
                src_cidx,
                torch.where(cmask, flat_states.index_select(0, dst_cidx), flat_states.index_select(0, src_cidx)),
            )
        else:
            gpu_states.index_copy_(
                0,
                plan.src_sid_t,
                torch.where(
                    accept_1_mask.unsqueeze(-1),
                    gpu_states.index_select(0, plan.dst_sid_t),
                    gpu_states.index_select(0, plan.src_sid_t),
                ),
            )

    def verify_and_commit_on_device(
        self,
        *,
        branch_hidden: torch.Tensor,
        precomputed_branch_logits: torch.Tensor | None = None,
        embedding: torch.Tensor,
        output_norm: torch.nn.Module,
        vocab_size: int,
        mtp_info_pool: MTPInfoPool,
        sampler_output: SamplerOutput,
        verified_context: VerifiedContext | None,
    ) -> VerifiedContext | None:
        """Device-side multi-branch verification and masked KV/state commit without host synchronization."""
        plan = self.active_plan
        self.active_plan = None
        if plan is None or verified_context is None or not plan.entries:
            return verified_context

        device = branch_hidden.device
        entries = plan.entries
        num_b = len(entries)
        kv_caches = plan.kv_caches
        gpu_blocks = kv_caches.gpu_blocks
        gpu_states = kv_caches.state_blocks

        branch_logits = (
            precomputed_branch_logits
            if precomputed_branch_logits is not None
            else get_logits(output_norm(branch_hidden), embedding, vocab_size)
        )

        golden_tokens = verified_context.golden_tokens
        last_valid_offset = verified_context.last_valid_offset
        emitted_stop = verified_context.emitted_stop_token

        if plan.all_greedy:
            # Vectorized greedy verification across harvested branches without full-vocab FP32 log_softmax allocation.
            logits_f32 = branch_logits.float()
            lse = torch.logsumexp(logits_f32, dim=-1)
            greedy_all = branch_logits.argmax(dim=-1).to(torch.int32)

            cur_lvo = last_valid_offset.index_select(0, plan.req_idx_t)
            prim_failed = cur_lvo == 0
            if emitted_stop is not None:
                prim_failed = prim_failed & (~emitted_stop.index_select(0, plan.req_idx_t))

            cur_golden = golden_tokens.index_select(0, plan.req_idx_t)
            accept_1 = prim_failed & (cur_golden == plan.alt_t1_t)

            greedy_after_1 = greedy_all.index_select(0, plan.row1_t)
            greedy_after_2 = greedy_all.index_select(0, plan.row2_t)
            accept_2 = accept_1 & plan.has_q3_t & (greedy_after_1 == plan.alt_t2_t)

            k2 = accept_1.to(torch.int32) + accept_2.to(torch.int32)
            final_bonus = torch.where(accept_2, greedy_after_2, torch.where(accept_1, greedy_after_1, cur_golden))

            alt1_long = plan.alt_t1_t.long()
            alt2_long = plan.alt_t2_t.long()
            g1_long = greedy_after_1.long()
            g2_long = greedy_after_2.long()

            r0_logits = logits_f32.index_select(0, plan.row0_t)
            r1_logits = logits_f32.index_select(0, plan.row1_t)
            r2_logits = logits_f32.index_select(0, plan.row2_t)
            lse0 = lse.index_select(0, plan.row0_t)
            lse1 = lse.index_select(0, plan.row1_t)
            lse2 = lse.index_select(0, plan.row2_t)

            logp_acc1 = r0_logits.gather(1, alt1_long.unsqueeze(-1)).squeeze(-1) - lse0
            logp_acc2 = torch.where(
                plan.has_q3_t,
                r1_logits.gather(1, alt2_long.unsqueeze(-1)).squeeze(-1) - lse1,
                torch.zeros_like(logp_acc1),
            )
            logp_bon1 = r1_logits.gather(1, g1_long.unsqueeze(-1)).squeeze(-1) - lse1
            logp_bon2 = r2_logits.gather(1, g2_long.unsqueeze(-1)).squeeze(-1) - lse2
            final_bonus_logp = torch.where(accept_2, logp_bon2, logp_bon1)

            blk_mask = accept_1.index_select(0, plan.blk_branch_idx_t).unsqueeze(-1)
            gpu_blocks.index_copy_(
                0,
                plan.src_blk_t,
                torch.where(blk_mask, gpu_blocks.index_select(0, plan.dst_blk_t), gpu_blocks.index_select(0, plan.src_blk_t)),
            )
            self._commit_state_blocks_masked(plan, gpu_states, accept_1)

            last_valid_offset.index_copy_(0, plan.req_idx_t, torch.where(accept_1, k2, cur_lvo))
            golden_tokens.index_copy_(0, plan.req_idx_t, torch.where(accept_1, final_bonus, cur_golden))

            summary_int = torch.stack(
                [k2, accept_1.to(torch.int32), plan.alt_t1_t, plan.alt_t2_t, final_bonus],
                dim=-1,
            )
            summary_logp = torch.stack([logp_acc1, logp_acc2, final_bonus_logp], dim=-1)
        else:
            zero_i32 = torch.zeros((), dtype=torch.int32, device=device)
            one_i32 = torch.ones((), dtype=torch.int32, device=device)
            two_i32 = torch.full((), 2, dtype=torch.int32, device=device)
            zero_f32 = torch.zeros((), dtype=torch.float32, device=device)
            # [num_b, 5] int32 summary: [rescued_k2, override_bonus, tok_acc1, tok_acc2, tok_bonus]
            summary_int = torch.zeros((num_b, 5), dtype=torch.int32, device=device)
            # [num_b, 3] float32 summary: [logp_acc1, logp_acc2, logp_bonus]
            summary_logp = torch.zeros((num_b, 3), dtype=torch.float32, device=device)

            accept_1_list: list[torch.Tensor] = []
            local_cursor = 0
            for b_idx, entry in enumerate(entries):
                b_q = entry.branch_q
                logits_b = branch_logits[local_cursor : local_cursor + b_q]
                local_cursor += b_q

                req_i = entry.req_idx
                prim_failed = last_valid_offset[req_i] == 0
                if emitted_stop is not None:
                    prim_failed = prim_failed & (~emitted_stop[req_i])

                # Lossless SpecInfer multi-branch sequential residual rejection sampling (T > 0)
                inv_temp = 1.0 / max(entry.temperature, SAMPLING_EPS)
                scaled_b = logits_b.float() * inv_temp
                lse_b = torch.logsumexp(scaled_b, dim=-1, keepdim=True)
                logp_b = scaled_b - lse_b
                p_b = logp_b.exp()
                logp_0, p_0 = logp_b[0], p_b[0]
                logp_1, p_1 = logp_b[1], p_b[1]

                pool_row_0 = entry.read_slot * mtp_info_pool.slot_width
                q1_row_logp = mtp_info_pool.logprobs[pool_row_0]
                if mtp_info_pool.logprobs_index is not None:
                    q1_full = torch.zeros((vocab_size,), dtype=torch.float32, device=device)
                    q1_idx = mtp_info_pool.logprobs_index[pool_row_0].clamp(0, vocab_size - 1).long()
                    q1_full.scatter_(0, q1_idx, q1_row_logp.exp())
                else:
                    q1_full = q1_row_logp.exp()

                res1_unnorm = (p_0 - q1_full).clamp_min(0.0)
                p_res1 = res1_unnorm / res1_unnorm.sum().clamp_min(1e-12)

                q2_full = q1_full.clone()
                q2_full[entry.primary_t1] = 0.0
                q2_sum = q2_full.sum()
                has_q2 = q2_sum > 1e-6
                q2_full = torch.where(has_q2, q2_full / q2_sum.clamp_min(1e-8), torch.zeros_like(q2_full))

                q2_at_alt1 = q2_full[entry.alt_t1]
                p_res1_at_alt1 = p_res1[entry.alt_t1]
                alpha_2 = torch.where(
                    q2_at_alt1 > 1e-12,
                    (p_res1_at_alt1 / q2_at_alt1.clamp_min(1e-12)).clamp(0.0, 1.0),
                    zero_f32,
                )
                u1 = torch.empty((), dtype=torch.float32, device=device).uniform_()
                accept_1 = prim_failed & has_q2 & (u1 < alpha_2)
                accept_1_list.append(accept_1)

                res2_unnorm = (p_res1 - q2_full).clamp_min(0.0)
                res2_mass = res2_unnorm.sum()
                p_res2 = torch.where(res2_mass > 1e-12, res2_unnorm / res2_mass.clamp_min(1e-12), p_res1)
                fallback_bonus = _gumbel_sample(p_res2)
                fallback_logp = logp_0.gather(0, fallback_bonus.long())
                logp_acc1 = logp_0[entry.alt_t1]

                if b_q >= 3:
                    alpha_step2 = p_1[entry.alt_t2].clamp(0.0, 1.0)
                    u2 = torch.empty((), dtype=torch.float32, device=device).uniform_()
                    accept_2 = accept_1 & (u2 < alpha_step2)

                    p1_res = p_1.clone()
                    p1_res[entry.alt_t2] = 0.0
                    p1_res_sum = p1_res.sum()
                    p1_res = torch.where(p1_res_sum > 1e-12, p1_res / p1_res_sum.clamp_min(1e-12), p_1)
                    bonus_after_1 = _gumbel_sample(p1_res)
                    logp_bonus_1 = logp_1.gather(0, bonus_after_1.long())

                    logp_2, p_2 = logp_b[2], p_b[2]
                    bonus_after_2 = _gumbel_sample(p_2)
                    logp_bonus_2 = logp_2.gather(0, bonus_after_2.long())
                    logp_acc2 = logp_1[entry.alt_t2]

                    k2 = torch.where(accept_2, two_i32, torch.where(accept_1, one_i32, zero_i32))
                    rescued_bonus = torch.where(accept_2, bonus_after_2, bonus_after_1)
                    rescued_bonus_logp = torch.where(accept_2, logp_bonus_2, logp_bonus_1)
                else:
                    k2 = torch.where(accept_1, one_i32, zero_i32)
                    rescued_bonus = _gumbel_sample(p_1)
                    rescued_bonus_logp = logp_1.gather(0, rescued_bonus.long())
                    logp_acc2 = zero_f32

                override_bonus = prim_failed & has_q2
                final_bonus = torch.where(accept_1, rescued_bonus, torch.where(override_bonus, fallback_bonus, golden_tokens[req_i]))
                final_bonus_logp = torch.where(accept_1, rescued_bonus_logp, fallback_logp)

                last_valid_offset[req_i] = torch.where(accept_1, k2, last_valid_offset[req_i])
                golden_tokens[req_i] = torch.where(override_bonus, final_bonus, golden_tokens[req_i])

                summary_int[b_idx, 0] = k2
                summary_int[b_idx, 1] = override_bonus.to(torch.int32)
                summary_int[b_idx, 2].fill_(entry.alt_t1)
                summary_int[b_idx, 3].fill_(entry.alt_t2)
                summary_int[b_idx, 4] = final_bonus
                summary_logp[b_idx, 0] = logp_acc1
                summary_logp[b_idx, 1] = logp_acc2
                summary_logp[b_idx, 2] = final_bonus_logp

            acc1_vec = torch.stack(accept_1_list)
            blk_mask = acc1_vec.index_select(0, plan.blk_branch_idx_t).unsqueeze(-1)
            gpu_blocks.index_copy_(
                0,
                plan.src_blk_t,
                torch.where(blk_mask, gpu_blocks.index_select(0, plan.dst_blk_t), gpu_blocks.index_select(0, plan.src_blk_t)),
            )
            self._commit_state_blocks_masked(plan, gpu_states, acc1_vec)

        summary_int_cpu = summary_int.to("cpu", non_blocking=True)
        summary_logp_cpu = summary_logp.to("cpu", non_blocking=True)
        stats_ref = self.stats

        def _treespark_post_func() -> None:
            s_int = summary_int_cpu.tolist()
            s_lp = summary_logp_cpu.tolist()
            for b_idx, entry in enumerate(entries):
                k2_val, ovr_val, t_acc1, t_acc2, t_bon = s_int[b_idx]
                lp_acc1, lp_acc2, lp_bon = s_lp[b_idx]
                req_i = entry.req_idx
                ftp = entry.primary_ftp
                max_draft_i = entry.primary_seqlen_q - 1

                if ovr_val:
                    sampler_output.sampled_token.token_ids[req_i] = int(t_bon)
                    if sampler_output.sampled_token.token_logprobs is not None:
                        sampler_output.sampled_token.token_logprobs[req_i] = float(lp_bon)

                if k2_val >= 1 and sampler_output.verified_tokens.token_ids is not None:
                    v_ids = sampler_output.verified_tokens.token_ids
                    v_lps = sampler_output.verified_tokens.token_logprobs
                    v_ids[ftp + 0] = int(t_acc1)
                    if v_lps is not None:
                        v_lps[ftp + 0] = float(lp_acc1)
                    if k2_val >= 2 and max_draft_i >= 2:
                        v_ids[ftp + 1] = int(t_acc2)
                        if v_lps is not None:
                            v_lps[ftp + 1] = float(lp_acc2)
                        if max_draft_i > 2:
                            v_ids[ftp + 2] = -1
                        stats_ref["branches_rescued_2tok"] += 1
                        stats_ref["extra_accepted_tokens"] += 2
                    else:
                        if max_draft_i > 1:
                            v_ids[ftp + 1] = -1
                        stats_ref["branches_rescued_1tok"] += 1
                        stats_ref["extra_accepted_tokens"] += 1

                    if sampler_output.num_generated_tokens is not None and len(sampler_output.num_generated_tokens) >= 2:
                        sampler_output.num_generated_tokens[1] += 1
                        if k2_val >= 2 and len(sampler_output.num_generated_tokens) >= 3:
                            sampler_output.num_generated_tokens[2] += 1
                    if sampler_output.num_verified_tokens is not None and len(sampler_output.num_verified_tokens) >= 2:
                        sampler_output.num_verified_tokens[1] += 1
                        if k2_val >= 2 and len(sampler_output.num_verified_tokens) >= 3:
                            sampler_output.num_verified_tokens[2] += 1

        sampler_output.post_funcs.append(_treespark_post_func)
        return verified_context
