#!/usr/bin/env python
"""CPU tests for Gemma 4 patch installation, dispatch wiring, rotary geometry, and fallback guards."""

from __future__ import annotations

import types

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4 as mg
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.model_loading.model_preparation import apply_family_patches
from halo.models import kernel_warmups
from halo.models.families import gemma4 as gemma4_family


def _tiny_gemma4_config() -> Gemma4TextConfig:
    return Gemma4TextConfig(
        hidden_size=64,
        hidden_size_per_layer_input=0,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=32,
        global_head_dim=64,
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=16,
        top_k_experts=4,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
        },
    )


def test_gemma4_rot_half_computes_default_and_proportional_dims():
    cfg = _tiny_gemma4_config()
    sliding = mg.Gemma4TextAttention(cfg, layer_idx=0)
    global_attn = mg.Gemma4TextAttention(cfg, layer_idx=1)
    assert gemma4_family.gemma4_rot_half(sliding) == 16
    assert gemma4_family.gemma4_rot_half(global_attn) == 8


def test_apply_family_patches_installs_gemma4_patches_idempotently(monkeypatch):
    monkeypatch.setattr(mg.Gemma4TextAttention, "forward", gemma4_family.UPSTREAM_ATTENTION_FORWARD)
    monkeypatch.setattr(mg.Gemma4TextRouter, "forward", gemma4_family.UPSTREAM_ROUTER_FORWARD)
    monkeypatch.setattr(mg.Gemma4TextDecoderLayer, "forward", gemma4_family.UPSTREAM_DECODER_LAYER_FORWARD)
    monkeypatch.setattr(kernel_warmups, "_warmups", list(kernel_warmups._warmups))

    text_cfg = types.SimpleNamespace(model_type="gemma4_text", sub_configs={})
    wrapper_cfg = types.SimpleNamespace(model_type="gemma4", text_config=text_cfg, sub_configs={"text_config": None})
    apply_family_patches(wrapper_cfg, None)

    assert mg.Gemma4TextAttention.forward is gemma4_family._gemma4_attention_forward
    assert mg.Gemma4TextRouter.forward is gemma4_family._gemma4_router_forward
    assert getattr(mg.Gemma4TextDecoderLayer.forward, "_halo_gemma4_patched", False) is True
    assert gemma4_family.warm_gemma4_kernels in kernel_warmups._warmups

    # Idempotent second call does not re-wrap.
    patched_layer_fwd = mg.Gemma4TextDecoderLayer.forward
    apply_family_patches(text_cfg, None)
    assert mg.Gemma4TextAttention.forward is gemma4_family._gemma4_attention_forward
    assert mg.Gemma4TextRouter.forward is gemma4_family._gemma4_router_forward
    assert mg.Gemma4TextDecoderLayer.forward is patched_layer_fwd


def test_gemma4_env_toggles_and_fallback_guards(monkeypatch):
    cfg = _tiny_gemma4_config()
    cfg._attn_implementation = "eager"
    attn = mg.Gemma4TextAttention(cfg, layer_idx=1)
    router = mg.Gemma4TextRouter(cfg)
    layer = mg.Gemma4TextDecoderLayer(cfg, layer_idx=1)

    monkeypatch.setenv("HALO_GEMMA4_FUSED_ROPE", "0")
    monkeypatch.setenv("HALO_GEMMA4_FUSED_ROUTER", "0")
    monkeypatch.setenv("HALO_GEMMA4_FUSED_NORMS", "0")
    monkeypatch.setenv("HALO_GEMMA4_MLP_EP_OVERLAP", "0")
    assert gemma4_family.uses_gemma4_fused_rope() is False
    assert gemma4_family.uses_gemma4_fused_router() is False
    assert gemma4_family.uses_gemma4_fused_norms() is False
    assert gemma4_family.uses_gemma4_mlp_ep_overlap() is False

    # CPU tensors fall back cleanly to upstream eager forward.
    monkeypatch.delenv("HALO_GEMMA4_FUSED_ROPE")
    monkeypatch.delenv("HALO_GEMMA4_FUSED_ROUTER")
    monkeypatch.delenv("HALO_GEMMA4_FUSED_NORMS")
    monkeypatch.delenv("HALO_GEMMA4_MLP_EP_OVERLAP")
    rotary = mg.Gemma4TextRotaryEmbedding(cfg)
    hs = torch.randn(1, 4, 64)
    pos_ids = torch.arange(4).unsqueeze(0)
    pe = rotary(hs, pos_ids, "full_attention")
    assert gemma4_family._attention_unfusable_reason(attn, hs, pe) == gemma4_family._EXPECTED_FALLBACK
    assert gemma4_family._router_unfusable_reason(router, hs.reshape(-1, 64)) == gemma4_family._EXPECTED_FALLBACK
    assert gemma4_family._decoder_norms_unfusable_reason(layer, hs) == gemma4_family._EXPECTED_FALLBACK
    assert gemma4_family._can_overlap_mlp_ep(layer, hs) is False

    # Fused wrappers produce exact upstream outputs on CPU via fallback.
    out_a, _ = gemma4_family._gemma4_attention_forward(attn, hs, pe, None, {})
    ref_a, _ = gemma4_family.UPSTREAM_ATTENTION_FORWARD(attn, hs, pe, None, {})
    assert torch.equal(out_a, ref_a)

    p_r, w_r, i_r = gemma4_family._gemma4_router_forward(router, hs.reshape(-1, 64))
    p_u, w_u, i_u = gemma4_family.UPSTREAM_ROUTER_FORWARD(router, hs.reshape(-1, 64))
    assert torch.equal(p_r, p_u) and torch.equal(w_r, w_u) and torch.equal(i_r, i_u)

    out_l = gemma4_family._gemma4_decoder_layer_forward(
        layer, hs, shared_kv_states={}, position_embeddings=pe, position_ids=pos_ids
    )
    ref_l = gemma4_family.UPSTREAM_DECODER_LAYER_FORWARD(
        layer, hs, shared_kv_states={}, position_embeddings=pe, position_ids=pos_ids
    )
    assert torch.equal(out_l, ref_l)

    # _SideStreamBackwardSync is an exact identity on CPU tensors and propagates gradients unchanged.
    x_sync = torch.randn(2, 4, requires_grad=True)
    y_sync = gemma4_family._SideStreamBackwardSync.apply(x_sync, None)
    assert torch.equal(y_sync, x_sync)
    g_sync = torch.randn_like(y_sync)
    (dx_sync,) = torch.autograd.grad(y_sync, (x_sync,), g_sync)
    assert torch.equal(dx_sync, g_sync)

    # Hook guard rejects modules with registered hooks.
    handle = router.norm.register_forward_hook(lambda m, inp, out: out)
    try:
        assert gemma4_family._has_hooks(router.norm) is True
    finally:
        handle.remove()

    # Warmup is a clean no-op on CPU / non-Gemma models.
    gemma4_family.warm_gemma4_kernels(torch.nn.Linear(4, 4))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
