# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 28-core Ascend 950DT v41f_qkv_lora 0.5x BF16 norm compensation."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import os
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import torch

ROOT = Path(__file__).resolve().parents[2]


class V4Attention:
    pass


class OtherAttention:
    pass


def _make_fake_attn(cls, out_scale: float, weight: torch.Tensor):
    attn = cls()
    attn._v41f_num_sms = 28
    attn.use_fused_norm_rope_attn_rope_cast = True
    attn.rotary_emb = types.SimpleNamespace(is_neox_style=False)
    attn.qk_rope_head_dim = 64
    attn.qk_head_dim = 512
    attn.num_heads = 64
    attn.q_lora_rank = 1280
    attn.swa_cache_num_per_channels = 32
    attn.q_b_proj = types.SimpleNamespace(
        use_fp32_output=False, bias=None, output_size=32768, weight=types.SimpleNamespace(dtype=torch.float8_e4m3fn)
    )
    attn.q_a_norm = types.SimpleNamespace(use_fp8=True, weight=weight, out_scale=out_scale, variance_epsilon=1e-6)
    return attn


class Qkv28CoreCompensationTests(unittest.TestCase):
    def test_lossless_half_compensation_enabled_and_wvo_disabled_on_28c(self):
        fake_dg = types.SimpleNamespace(
            get_num_sms=lambda: 28,
            experimental=types.SimpleNamespace(
                v41f_qkv_lora=lambda *a, **kw: None,
                v41f_wv_o_proj=lambda *a, **kw: None,
            ),
        )
        fake_tk = types.SimpleNamespace()
        fake_platform = types.SimpleNamespace(is_gpu=False, is_npu=True)
        fake_envs = types.SimpleNamespace(
            DEEPINFER_DISABLE_V41F_FUSED_PROJ=False,
            DEEPINFER_V41F_QKV_NORM_COMPENSATION=True,
            DEEPINFER_BATCH_INVARIANT=False,
        )
        fake_linear = types.SimpleNamespace(
            ReplicatedLinear=object,
            get_fp8_cast_params=lambda: {},
            get_fp8_casting_granularity=lambda: 32,
        )
        fake_deepinfer = types.ModuleType("deepinfer")
        fake_deepinfer.PLATFORM = fake_platform
        fake_deepinfer.envs = fake_envs

        with mock.patch.dict(
            sys.modules,
            {
                "deep_gemm": fake_dg,
                "tile_kernels": fake_tk,
                "deepinfer": fake_deepinfer,
                "deepinfer.model_executor": types.ModuleType("deepinfer.model_executor"),
                "deepinfer.model_executor.layers": types.ModuleType("deepinfer.model_executor.layers"),
                "deepinfer.model_executor.layers.linear": fake_linear,
            },
        ):
            mod_path = ROOT / "deepinfer/model_executor/models/v4_modules/v41f_projections.py"
            spec = importlib.util.spec_from_file_location("v41f_projections_under_test", mod_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            qkv_proj = types.SimpleNamespace(
                use_fp32_output=False,
                bias=None,
                input_size=5120,
                output_size=1792,
                weight=types.SimpleNamespace(dtype=torch.float8_e4m3fn),
            )
            kv_norm = types.SimpleNamespace(
                weight=torch.ones(512, dtype=torch.bfloat16), out_scale=1.0, variance_epsilon=1e-6
            )

            orig_w = torch.linspace(0.5, 2.5, 1280, dtype=torch.bfloat16)
            attn = _make_fake_attn(V4Attention, out_scale=1.0, weight=orig_w.clone())
            attn.o_proj = types.SimpleNamespace(
                use_fp32_output=False, bias=None, input_size=8192, output_size=5120, weight=types.SimpleNamespace(dtype=torch.float8_e4m3fn)
            )
            attn.kv_b_proj = types.SimpleNamespace(weight=types.SimpleNamespace(dtype=torch.float8_e4m3fn, shape=(8, 1024, 4096)))
            mod.init_v41f_wv_o_proj(attn)
            self.assertFalse(attn.use_v41f_wv_o_proj)

            mod.init_v41f_qkv_lora(attn, qkv_proj, kv_norm)
            self.assertTrue(attn.use_v41f_qkv_lora)
            self.assertIsNotNone(attn._v41f_qkv_compensated_q_norm_weight)
            self.assertTrue(torch.equal(attn.q_a_norm.weight, orig_w))
            self.assertTrue(torch.equal(attn._v41f_qkv_compensated_q_norm_weight * 2.0, orig_w))

            other = _make_fake_attn(OtherAttention, out_scale=1.0, weight=orig_w.clone())
            mod.init_v41f_qkv_lora(other, qkv_proj, kv_norm)
            self.assertFalse(other.use_v41f_qkv_lora)
            self.assertIsNone(other._v41f_qkv_compensated_q_norm_weight)


if __name__ == "__main__":
    unittest.main()
