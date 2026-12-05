#!/usr/bin/env python
"""CPU tests for Gemma 4 patch installation, dispatch wiring, rotary geometry, and fallback guards."""

from __future__ import annotations

import types

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4 as mg
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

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
    monkeypatch.setattr(kernel_warmups, "_warmups", list(kernel_warmups._warmups))

    text_cfg = types.SimpleNamespace(model_type="gemma4_text", sub_configs={})
    wrapper_cfg = types.SimpleNamespace(model_type="gemma4", text_config=text_cfg, sub_configs={"text_config": None})
    apply_family_patches(wrapper_cfg, None)

    assert mg.Gemma4TextAttention.forward is gemma4_family._gemma4_attention_forward
    assert mg.Gemma4TextRouter.forward is gemma4_family._gemma4_router_forward
    assert gemma4_family.warm_gemma4_kernels in kernel_warmups._warmups

    # Idempotent second call does not re-wrap.
    apply_family_patches(text_cfg, None)
    assert mg.Gemma4TextAttention.forward is gemma4_family._gemma4_attention_forward
    assert mg.Gemma4TextRouter.forward is gemma4_family._gemma4_router_forward


def test_gemma4_env_toggles_and_fallback_guards(monkeypatch):
    cfg = _tiny_gemma4_config()
    cfg._attn_implementation = "eager"
    attn = mg.Gemma4TextAttention(cfg, layer_idx=1)
    router = mg.Gemma4TextRouter(cfg)

    # One flag at a time, so a predicate reading another flag fails; each defaults on and the cache sees toggles.
    for name, uses in (
        ("HALO_GEMMA4_FUSED_ROPE", gemma4_family.uses_gemma4_fused_rope),
        ("HALO_GEMMA4_FUSED_ROUTER", gemma4_family.uses_gemma4_fused_router),
    ):
        monkeypatch.setenv(name, "0")
        assert uses() is False
        monkeypatch.delenv(name)
        assert uses() is True

    rotary = mg.Gemma4TextRotaryEmbedding(cfg)
    hs = torch.randn(1, 4, 64)
    pos_ids = torch.arange(4).unsqueeze(0)
    pe = rotary(hs, pos_ids, "full_attention")
    assert gemma4_family._attention_unfusable_reason(attn, hs, pe) == gemma4_family._EXPECTED_FALLBACK
    assert gemma4_family._router_unfusable_reason(router, hs.reshape(-1, 64)) == gemma4_family._EXPECTED_FALLBACK

    # Fused wrappers produce exact upstream outputs on CPU via fallback.
    out_a, _ = gemma4_family._gemma4_attention_forward(attn, hs, pe, None, {})
    ref_a, _ = gemma4_family.UPSTREAM_ATTENTION_FORWARD(attn, hs, pe, None, {})
    assert torch.equal(out_a, ref_a)

    p_r, w_r, i_r = gemma4_family._gemma4_router_forward(router, hs.reshape(-1, 64))
    p_u, w_u, i_u = gemma4_family.UPSTREAM_ROUTER_FORWARD(router, hs.reshape(-1, 64))
    assert torch.equal(p_r, p_u) and torch.equal(w_r, w_u) and torch.equal(i_r, i_u)

    # Per-module structural eligibility plans cache once per module instance and reject mismatched config.
    attn_plan = gemma4_family._attention_static_plan(attn)
    assert attn_plan[0] is None and gemma4_family._attention_static_plan(attn) is attn_plan
    router_plan = gemma4_family._router_static_plan(router)
    assert router_plan[0] is None and gemma4_family._router_static_plan(router) is router_plan

    bad_router = mg.Gemma4TextRouter(cfg)
    bad_router.norm.with_scale = True
    bad_plan = gemma4_family._router_static_plan(bad_router)
    assert bad_plan[0] is not None and "scale" in bad_plan[0]

    # Hook guard rejects modules with registered hooks or PEFT ModulesToSave wrappers even after caching.
    handle = router.norm.register_forward_hook(lambda m, inp, out: out)
    assert gemma4_family._has_hooks(router.norm) is True
    handle.remove()
    router.norm.modules_to_save = {}
    assert gemma4_family._has_hooks(router.norm) is True
    del router.norm.modules_to_save
    assert gemma4_family._has_hooks(router.norm) is False

    # Warmup is a clean no-op on CPU / non-Gemma models.
    gemma4_family.warm_gemma4_kernels(torch.nn.Linear(4, 4))


def test_gemma4_rope_and_router_toggles_are_independent(monkeypatch):
    cfg = _tiny_gemma4_config()
    cfg._attn_implementation = "eager"
    layer = mg.Gemma4TextDecoderLayer(cfg, layer_idx=1)
    rotary = mg.Gemma4TextRotaryEmbedding(cfg)
    hs = torch.randn(1, 4, 64)
    pos_ids = torch.arange(4).unsqueeze(0)
    pe = rotary(hs, pos_ids, "full_attention")

    monkeypatch.setattr(mg.Gemma4TextAttention, "forward", gemma4_family._gemma4_attention_forward)
    monkeypatch.setattr(mg.Gemma4TextRouter, "forward", gemma4_family._gemma4_router_forward)
    monkeypatch.setattr(gemma4_family, "_attention_unfusable_reason", lambda *_a, **_k: None)
    monkeypatch.setattr(gemma4_family, "_router_unfusable_reason", lambda *_a, **_k: None)

    counts = {"fused_attn": 0, "upstream_attn": 0, "fused_router": 0, "upstream_router": 0}
    orig_attn, orig_router = gemma4_family.UPSTREAM_ATTENTION_FORWARD, gemma4_family.UPSTREAM_ROUTER_FORWARD

    def _spy(key, fn):
        def _wrapped(*args, **kwargs):
            counts[key] += 1
            return fn(*args, **kwargs)

        return _wrapped

    monkeypatch.setattr(gemma4_family, "_fused_attention_body", _spy("fused_attn", orig_attn))
    monkeypatch.setattr(gemma4_family, "UPSTREAM_ATTENTION_FORWARD", _spy("upstream_attn", orig_attn))
    monkeypatch.setattr(gemma4_family, "_fused_router_body", _spy("fused_router", orig_router))
    monkeypatch.setattr(gemma4_family, "UPSTREAM_ROUTER_FORWARD", _spy("upstream_router", orig_router))

    for rope_flag, router_flag in (("1", "1"), ("1", "0"), ("0", "1"), ("0", "0")):
        counts.update(dict.fromkeys(counts, 0))
        monkeypatch.setenv("HALO_GEMMA4_FUSED_ROPE", rope_flag)
        monkeypatch.setenv("HALO_GEMMA4_FUSED_ROUTER", router_flag)
        layer(hs, shared_kv_states={}, position_embeddings=pe, position_ids=pos_ids)
        want = {
            "fused_attn": int(rope_flag == "1"),
            "upstream_attn": int(rope_flag == "0"),
            "fused_router": int(router_flag == "1"),
            "upstream_router": int(router_flag == "0"),
        }
        assert counts == want, f"(rope={rope_flag}, router={router_flag}): got {counts}, want {want}"


def test_gemma4_kernels_reject_grad_on_cos_sin():
    x = torch.randn(1, 2, 2, 16)
    w = torch.ones(16)
    cos = torch.ones(1, 2, 16, requires_grad=True)
    sin = torch.zeros(1, 2, 16)
    with pytest.raises(ValueError, match="cos and sin"):
        gemma4_qk_norm_rope(x, w, cos, sin, 1e-6, 4)
    with pytest.raises(ValueError, match="cos dtype"):
        gemma4_qk_norm_rope(x, w, torch.ones(1, 2, 16, dtype=torch.bfloat16), sin, 1e-6, 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
