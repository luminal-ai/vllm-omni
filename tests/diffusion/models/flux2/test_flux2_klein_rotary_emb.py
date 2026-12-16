# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The FLUX.2 klein RoPE tables computed once and passed into the forward.

The tables depend only on the position ids, so a caller may compute them once
per request with ``rotary_emb`` and pass them to every step as
``image_rotary_emb``; the transformer must compute exactly what it computes
from the ids itself.
"""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.utils import default_unquantized_gemm

from vllm_omni.diffusion.forward_context import ForwardContext
from vllm_omni.diffusion.models.flux2_klein import flux2_klein_transformer as klein

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_TXT, _IMG = 6, 16


class _CPUAttention(torch.nn.Module):
    """Use SDPA while retaining the model's actual Q/K norm and RoPE."""

    def __init__(self, num_heads, head_size, softmax_scale, causal=False, **kwargs):
        super().__init__()
        self.scale = softmax_scale

    def forward(self, query, key, value, metadata=None):
        return F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=None if metadata is None else metadata.attn_mask,
            scale=self.scale,
        ).transpose(1, 2)


@pytest.fixture(autouse=True)
def _cpu_single_rank(monkeypatch):
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    monkeypatch.setattr(linear, "dispatch_unquantized_gemm", lambda *a, **kw: default_unquantized_gemm)
    monkeypatch.setattr(klein, "Attention", _CPUAttention)
    monkeypatch.setattr(klein, "get_forward_context", ForwardContext)
    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(klein, "get_tensor_model_parallel_world_size", lambda: 1)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


def _model(dtype=torch.bfloat16):
    torch.manual_seed(0)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = klein.Flux2Transformer2DModel(
            in_channels=8,
            num_layers=2,
            num_single_layers=2,
            attention_head_dim=16,
            num_attention_heads=4,
            joint_attention_dim=8,
            timestep_guidance_channels=8,
            axes_dims_rope=(4, 4, 4, 4),
            guidance_embeds=False,
        ).eval()
    finally:
        torch.set_default_dtype(previous)
    # vLLM's parallel linears allocate their weights uninitialized.
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape).mul_(0.2).to(param.dtype))
    for module in model.modules():
        if type(module).__name__ == "RMSNorm":
            module.forward = module.forward_native
    return model


def _inputs(dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(1)
    return {
        "hidden_states": torch.randn(1, _IMG, 8, generator=g).to(dtype),
        "encoder_hidden_states": torch.randn(1, _TXT, 8, generator=g).to(dtype),
        "timestep": torch.tensor([0.5], dtype=dtype),
        "img_ids": torch.randint(0, 32, (1, _IMG, 4), generator=g),
        "txt_ids": torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(_TXT))[None],
        "guidance": None,
        "return_dict": False,
    }


@pytest.mark.parametrize("cast", [True, False], ids=["model-dtype", "float64"])
@torch.no_grad()
def test_passed_tables_match_tables_from_ids(cast):
    model = _model()
    inputs = _inputs()

    from_ids = model(**inputs)[0]
    tables = model.rotary_emb(inputs["txt_ids"], inputs["img_ids"], dtype=model.dtype if cast else None)
    passed = model(**inputs, image_rotary_emb=tables)[0]

    assert torch.isfinite(from_ids.float()).all()
    torch.testing.assert_close(passed, from_ids, rtol=0, atol=0)


@torch.no_grad()
def test_passed_tables_skip_position_embedding():
    model = _model()
    inputs = _inputs()
    tables = model.rotary_emb(inputs["txt_ids"], inputs["img_ids"], dtype=model.dtype)

    with patch.object(model.pos_embed, "forward", side_effect=AssertionError("pos_embed evaluated")):
        model(**inputs, image_rotary_emb=tables)


@torch.no_grad()
def test_every_attention_reads_the_tables_in_its_query_dtype():
    """Casting once to the model's dtype is the cast every block makes: each block's own is then a no-op."""
    model = _model()
    inputs = _inputs()
    read = []
    blocks = [*model.transformer_blocks, *model.single_transformer_blocks]
    for block in blocks:
        original = block.attn.rope.forward

        def rope(x, cos, sin, original=original):
            read.append((x.dtype, cos.dtype, sin.dtype))
            return original(x, cos, sin)

        block.attn.rope.forward = rope

    model(**inputs)

    assert len(read) == 2 * len(blocks)  # query and key of every attention
    assert set(read) == {(model.dtype,) * 3}


def test_rotary_emb_joins_text_then_image_and_casts():
    model = _model()
    inputs = _inputs()

    cos, sin = model.rotary_emb(inputs["txt_ids"], inputs["img_ids"])
    txt_cos, txt_sin, img_cos, img_sin = model.rope_prepare(inputs["img_ids"][0], inputs["txt_ids"][0])

    assert cos.dtype == sin.dtype == torch.float64
    # pos_embed returns [S, head_dim / 2] cos and sin tables.
    assert cos.shape == sin.shape == (_TXT + _IMG, 8)
    torch.testing.assert_close(cos, torch.cat([txt_cos, img_cos]), rtol=0, atol=0)
    torch.testing.assert_close(sin, torch.cat([txt_sin, img_sin]), rtol=0, atol=0)

    unbatched = model.rotary_emb(inputs["txt_ids"][0], inputs["img_ids"][0], dtype=torch.bfloat16)
    for table, joined in zip(unbatched, (cos, sin)):
        assert table.dtype == torch.bfloat16
        torch.testing.assert_close(table, joined.to(torch.bfloat16), rtol=0, atol=0)
