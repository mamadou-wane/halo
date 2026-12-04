#!/usr/bin/env python
"""CPU tests for Gemma 4 patch installation, dispatch wiring, rotary geometry, and fallback guards."""

from __future__ import annotations

import types

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4 as mg
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.kernels.gemma4_norms import gemma4_post_ffn_sandwich
from halo.kernels.gemma4_rope import gemma4_qk_norm_rope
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

    # Defaults: rope/router/norms default on, side-stream overlap defaults off.
    monkeypatch.delenv("HALO_GEMMA4_FUSED_ROPE")
    monkeypatch.delenv("HALO_GEMMA4_FUSED_ROUTER")
    monkeypatch.delenv("HALO_GEMMA4_FUSED_NORMS")
    monkeypatch.delenv("HALO_GEMMA4_MLP_EP_OVERLAP")
    assert gemma4_family.uses_gemma4_fused_rope() is True
    assert gemma4_family.uses_gemma4_fused_router() is True
    assert gemma4_family.uses_gemma4_fused_norms() is True
    assert gemma4_family.uses_gemma4_mlp_ep_overlap() is False

    rotary = mg.Gemma4TextRotaryEmbedding(cfg)
    hs = torch.randn(1, 4, 64)
    pos_ids = torch.arange(4).unsqueeze(0)
    pe = rotary(hs, pos_ids, "full_attention")
    assert gemma4_family._attention_unfusable_reason(attn, hs, pe) == gemma4_family._EXPECTED_FALLBACK
    assert gemma4_family._router_unfusable_reason(router, hs.reshape(-1, 64)) == gemma4_family._EXPECTED_FALLBACK
    assert gemma4_family._decoder_norms_unfusable_reason(layer, hs) == gemma4_family._EXPECTED_FALLBACK
    assert gemma4_family._can_overlap_mlp_ep(layer, hs) is False

    # Overlap gate requires opt-in flag, active EP (ep_size > 1), training mode, and grad enabled.
    monkeypatch.setenv("HALO_GEMMA4_MLP_EP_OVERLAP", "1")
    assert gemma4_family._can_overlap_mlp_ep(layer, hs) is False
    layer.experts.ep_size = 2
    layer.eval()
    assert gemma4_family._can_overlap_mlp_ep(layer, hs) is False
    layer.train()
    with torch.no_grad():
        assert gemma4_family._can_overlap_mlp_ep(layer, hs) is False
    monkeypatch.delenv("HALO_GEMMA4_MLP_EP_OVERLAP")
    delattr(layer.experts, "ep_size")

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

    # Hook guard rejects modules with registered hooks or PEFT ModulesToSave wrappers.
    handle = router.norm.register_forward_hook(lambda m, inp, out: out)
    try:
        assert gemma4_family._has_hooks(router.norm) is True
    finally:
        handle.remove()
    router.norm.modules_to_save = {}
    try:
        assert gemma4_family._has_hooks(router.norm) is True
    finally:
        delattr(router.norm, "modules_to_save")

    # Warmup is a clean no-op on CPU / non-Gemma models.
    gemma4_family.warm_gemma4_kernels(torch.nn.Linear(4, 4))


def test_gemma4_norms_and_router_toggles_are_independent(monkeypatch):
    cfg = _tiny_gemma4_config()
    cfg._attn_implementation = "eager"
    layer = mg.Gemma4TextDecoderLayer(cfg, layer_idx=1)
    rotary = mg.Gemma4TextRotaryEmbedding(cfg)
    hs = torch.randn(1, 4, 64)
    pos_ids = torch.arange(4).unsqueeze(0)
    pe = rotary(hs, pos_ids, "full_attention")

    # Install patched router forward so upstream vs fused router dispatch is observed through layer.router().
    monkeypatch.setattr(mg.Gemma4TextRouter, "forward", gemma4_family._gemma4_router_forward)
    monkeypatch.setattr(gemma4_family, "_decoder_norms_unfusable_reason", lambda *_a, **_k: None)
    monkeypatch.setattr(gemma4_family, "_router_unfusable_reason", lambda *_a, **_k: None)
    monkeypatch.setattr(gemma4_family, "_can_overlap_mlp_ep", lambda *_a, **_k: False)

    counts = {"fused_norms": 0, "fused_topk": 0, "fused_router_body": 0, "upstream_router": 0}

    def _fake_rmsnorm(x, w, eps):
        counts["fused_norms"] += 1
        return torch.nn.functional.rms_norm(x, (x.shape[-1],), w, eps)

    def _fake_split(res, attn, w_pa, w_ff1, w_ff2, w_r, root_s, eps):
        res2 = res + torch.nn.functional.rms_norm(attn, (attn.shape[-1],), w_pa, eps)
        flat = res2.reshape(-1, res2.shape[-1])
        return (
            res2,
            torch.nn.functional.rms_norm(res2, (res2.shape[-1],), w_ff1, eps),
            torch.nn.functional.rms_norm(flat, (flat.shape[-1],), w_ff2, eps),
            torch.nn.functional.rms_norm(flat, (flat.shape[-1],), None, eps) * w_r * root_s,
        )

    def _fake_sandwich(res2, mlp, moe, w1, w2, wf, lscale, eps):
        h1 = torch.nn.functional.rms_norm(mlp, (mlp.shape[-1],), w1, eps)
        h2 = torch.nn.functional.rms_norm(moe, (moe.shape[-1],), w2, eps)
        return (res2 + torch.nn.functional.rms_norm(h1 + h2, (mlp.shape[-1],), wf, eps)) * lscale

    def _spy_topk(logits, pes, top_k):
        counts["fused_topk"] += 1
        probs = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
        vals, idx = torch.topk(probs, k=top_k, dim=-1)
        return probs, (vals / vals.sum(dim=-1, keepdim=True)) * pes[idx], idx

    orig_fused_router = gemma4_family._fused_router_body
    orig_upstream_router = gemma4_family.UPSTREAM_ROUTER_FORWARD

    def _spy_fused_router(self_r, x):
        counts["fused_router_body"] += 1
        return orig_upstream_router(self_r, x)

    def _spy_upstream_router(self_r, x):
        counts["upstream_router"] += 1
        return orig_upstream_router(self_r, x)

    monkeypatch.setattr(gemma4_family, "gemma4_rmsnorm", _fake_rmsnorm)
    monkeypatch.setattr(gemma4_family, "gemma4_post_attn_split_pre_ffn", _fake_split)
    monkeypatch.setattr(gemma4_family, "gemma4_post_ffn_sandwich", _fake_sandwich)
    monkeypatch.setattr(gemma4_family, "gemma4_router_topk_scale", _spy_topk)
    monkeypatch.setattr(gemma4_family, "_fused_router_body", _spy_fused_router)
    monkeypatch.setattr(gemma4_family, "UPSTREAM_ROUTER_FORWARD", _spy_upstream_router)
    assert orig_fused_router is not None

    expected = {
        ("1", "1"): {"fused_norms": 1, "fused_topk": 1, "fused_router_body": 0, "upstream_router": 0},
        ("1", "0"): {"fused_norms": 1, "fused_topk": 0, "fused_router_body": 0, "upstream_router": 1},
        ("0", "1"): {"fused_norms": 0, "fused_topk": 0, "fused_router_body": 1, "upstream_router": 0},
        ("0", "0"): {"fused_norms": 0, "fused_topk": 0, "fused_router_body": 0, "upstream_router": 1},
    }
    monkeypatch.setenv("HALO_GEMMA4_FUSED_ROPE", "0")
    for (norms_flag, router_flag), want in expected.items():
        for k in counts:
            counts[k] = 0
        monkeypatch.setenv("HALO_GEMMA4_FUSED_NORMS", norms_flag)
        monkeypatch.setenv("HALO_GEMMA4_FUSED_ROUTER", router_flag)
        gemma4_family._gemma4_decoder_layer_forward(
            layer, hs, shared_kv_states={}, position_embeddings=pe, position_ids=pos_ids
        )
        assert counts == want, f"(norms={norms_flag}, router={router_flag}): got {counts}, want {want}"


def test_gemma4_kernels_reject_grad_on_cos_sin_and_layer_scalar():
    x = torch.randn(1, 2, 2, 16)
    w = torch.ones(16)
    cos = torch.ones(1, 2, 16, requires_grad=True)
    sin = torch.zeros(1, 2, 16)
    with pytest.raises(ValueError, match="cos and sin"):
        gemma4_qk_norm_rope(x, w, cos, sin, 1e-6, 4)

    h = torch.randn(1, 2, 16)
    nw = torch.ones(16)
    with pytest.raises(ValueError, match="layer_scalar"):
        gemma4_post_ffn_sandwich(h, h, h, nw, nw, nw, torch.ones(1, requires_grad=True), 1e-6)
    with pytest.raises(ValueError, match="1 element"):
        gemma4_post_ffn_sandwich(h, h, h, nw, nw, nw, torch.ones(2), 1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
