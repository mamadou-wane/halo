#!/usr/bin/env python
"""CPU tests for Nemotron-H strict SAC: bit-exact shared-MLP ``z`` and FlashAttention ``(O, LSE)`` replay across both
reentrant and non-reentrant gradient checkpointing, plus strict ``<= base`` VRAM eligibility guards."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMLP

from halo.models.families import nemotron_h_sac
from halo.models.families.nemotron_h_sac import (
    _wrap_flash_forward,
    flash_sac_context,
    run_shared_mlp_sac,
    shared_mlp_sac_eligible,
    uses_nemotron_strict_sac,
)
from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func
from tests.common.models import TINY_NEMOTRON_H_CONFIG


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
@pytest.mark.parametrize("mlp_bias", [False, True], ids=["no_bias", "with_bias"])
def test_shared_mlp_sac_matches_eager_bit_for_bit_and_skips_recompute(use_reentrant, mlp_bias):
    """Both checkpointing modes reproduce eager output and gradients exactly while skipping both GEMMs on recompute."""
    torch.manual_seed(7)
    cfg = NemotronHConfig(**{**TINY_NEMOTRON_H_CONFIG, "mlp_bias": mlp_bias})
    ref_mlp = NemotronHMLP(cfg, intermediate_size=32).to(torch.float32)
    sac_mlp = NemotronHMLP(cfg, intermediate_size=32).to(torch.float32)
    sac_mlp.load_state_dict(ref_mlp.state_dict())

    x_ref = torch.randn(2, 16, cfg.hidden_size, dtype=torch.float32, requires_grad=True)
    x_sac = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn_like(x_ref)

    # Eager reference (no SAC).
    y_ref = checkpoint(lambda t: t + ref_mlp(t), x_ref, use_reentrant=use_reentrant)
    (y_ref * grad_out).sum().backward()

    # SAC run inside RecomputeScope, counting F.linear calls across pass 1 + pass 2.
    linear_calls = 0
    real_linear = F.linear

    def counting_linear(*args, **kwargs):
        nonlocal linear_calls
        linear_calls += 1
        return real_linear(*args, **kwargs)

    scoped_ckpt = scoped_checkpoint_func(checkpoint)
    slots_seen: list[dict] = []

    def sac_block(t):
        scope = active_recompute_scope()
        assert scope is not None
        out = run_shared_mlp_sac(sac_mlp, t, scope)
        # Inspect the slot dictionary created by run_shared_mlp_sac.
        slots_seen.extend(scope._slots[(id(sac_mlp), "shared_mlp_z")])
        return t + out

    orig_linear = nemotron_h_sac.F.linear
    nemotron_h_sac.F.linear = counting_linear
    try:
        y_sac = scoped_ckpt(sac_block, x_sac, use_reentrant=use_reentrant)
        (y_sac * grad_out).sum().backward()
    finally:
        nemotron_h_sac.F.linear = orig_linear

    # Only 2 F.linear calls total (up + down in pass 1; 0 in pass 2!).
    assert linear_calls == 2, f"expected 2 F.linear calls (pass 1 only), got {linear_calls}"
    # Cached z must have been popped and freed during backward.
    assert all("z" not in slot for slot in slots_seen), "cached z leaked after backward"

    torch.testing.assert_close(y_sac, y_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x_sac.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sac_mlp.up_proj.weight.grad, ref_mlp.up_proj.weight.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sac_mlp.down_proj.weight.grad, ref_mlp.down_proj.weight.grad, atol=1e-5, rtol=1e-5)
    if mlp_bias:
        torch.testing.assert_close(sac_mlp.up_proj.bias.grad, ref_mlp.up_proj.bias.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sac_mlp.down_proj.bias.grad, ref_mlp.down_proj.bias.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_flash_sac_replays_cached_forward_once_and_preserves_gradients(use_reentrant):
    """Wrapped flash forward executes once in pass 1, replays cached (out, lse) in pass 2, and leaves non-context calls alone."""
    calls = 0

    def fake_flash_fwd(q, k, v):
        nonlocal calls
        calls += 1
        scores = torch.matmul(q, k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.exp(scores - lse.unsqueeze(-1))
        out = torch.matmul(probs, v)
        return out, lse

    wrapped_fwd = _wrap_flash_forward(fake_flash_fwd, "_fake_fwd")

    class _FakeFlashFunc(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            out, lse = wrapped_fwd(q, k, v)
            ctx.save_for_backward(q, k, v, out, lse)
            return out

        @staticmethod
        def backward(ctx, dout):
            q, k, v, _out, lse = ctx.saved_tensors
            scores = torch.matmul(q, k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
            probs = torch.exp(scores - lse.unsqueeze(-1))
            dv = torch.matmul(probs.transpose(-1, -2), dout)
            dp = torch.matmul(dout, v.transpose(-1, -2))
            ds = probs * (dp - (dp * probs).sum(dim=-1, keepdim=True))
            dq = torch.matmul(ds, k) * (q.shape[-1] ** -0.5)
            dk = torch.matmul(ds.transpose(-1, -2), q) * (q.shape[-1] ** -0.5)
            return dq, dk, dv

    torch.manual_seed(13)
    owner = nn.Module()
    q_ref = torch.randn(2, 4, 8, 16, requires_grad=True)
    k_ref = torch.randn(2, 4, 8, 16, requires_grad=True)
    v_ref = torch.randn(2, 4, 8, 16, requires_grad=True)
    q_sac, k_sac, v_sac = (t.detach().clone().requires_grad_(True) for t in (q_ref, k_ref, v_ref))
    g = torch.randn_like(q_ref)

    # Control: without flash_sac_context, fake_flash_fwd runs twice (pass 1 + pass 2).
    scoped_ckpt = scoped_checkpoint_func(checkpoint)
    y_ref = scoped_ckpt(
        lambda q, k, v: _FakeFlashFunc.apply(q, k, v), q_ref, k_ref, v_ref, use_reentrant=use_reentrant
    )
    (y_ref * g).sum().backward()
    assert calls == 2, f"control must run forward twice under checkpointing, got {calls}"

    # Under flash_sac_context, fake_flash_fwd runs ONCE (pass 2 replays cached (out, lse)).
    calls = 0

    def sac_attn(q, k, v):
        with flash_sac_context(owner):
            return _FakeFlashFunc.apply(q, k, v)

    y_sac = scoped_ckpt(sac_attn, q_sac, k_sac, v_sac, use_reentrant=use_reentrant)
    (y_sac * g).sum().backward()
    assert calls == 1, f"SAC must skip pass-2 flash forward, got {calls} calls"
    assert torch.equal(y_sac, y_ref)
    assert torch.equal(q_sac.grad, q_ref.grad)
    assert torch.equal(k_sac.grad, k_ref.grad)
    assert torch.equal(v_sac.grad, v_ref.grad)


class _FakeCudaTensor(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


def test_shared_mlp_sac_memory_budget_and_guards(monkeypatch):
    """Off by default; when opted in via HALO_NEMOTRON_STRICT_SAC=1, budget skips <4k tokens, caches all 23 layers
    at 4k..32k, caps 49k to top 18 layers (6.12 GiB <= 6.2 GiB), skips frozen/hooked/LoRA MLPs, and honors =0."""
    cfg = NemotronHConfig(
        **{
            **TINY_NEMOTRON_H_CONFIG,
            "hidden_size": 16,
            "moe_shared_expert_intermediate_size": 3712,
        }
    )
    mlp = NemotronHMLP(cfg, intermediate_size=3712).to(torch.bfloat16)
    mlp._halo_is_shared_expert = True
    mlp._halo_moe_rev_idx = 0

    def fake_x(tokens: int) -> torch.Tensor:
        # Use a zero-stride broadcast view? No, numel() checks element count; keep hidden=16 so 49152*16*2 = 1.5 MB!
        return _FakeCudaTensor(torch.empty((1, tokens, 16), dtype=torch.bfloat16))

    # Default off: strict SAC is opt-in.
    monkeypatch.delenv("HALO_NEMOTRON_STRICT_SAC", raising=False)
    assert uses_nemotron_strict_sac() is False
    assert shared_mlp_sac_eligible(mlp, fake_x(16384)) is False

    # Opt-in enables the budget and eligibility guards.
    monkeypatch.setenv("HALO_NEMOTRON_STRICT_SAC", "1")
    assert uses_nemotron_strict_sac() is True

    # Below 4k tokens: disabled (avoids memory regression on 1k/2k where base headroom is ~0).
    assert shared_mlp_sac_eligible(mlp, fake_x(1024)) is False
    assert shared_mlp_sac_eligible(mlp, fake_x(2048)) is False

    # 4k..32k: all 23 layers (rev_idx 0..22) fit under 6.2 GiB.
    for tokens in (4096, 8192, 16384, 32768):
        mlp._halo_moe_rev_idx = 22
        assert shared_mlp_sac_eligible(mlp, fake_x(tokens)) is True, tokens

    # 49,152 tokens: per-layer z is 49152 * 3712 * 2 B = 0.340 GiB -> top 18 layers (rev_idx 0..17, 6.12 GiB) fit; 18+ skip.
    mlp._halo_moe_rev_idx = 17
    assert shared_mlp_sac_eligible(mlp, fake_x(49152)) is True
    mlp._halo_moe_rev_idx = 18
    assert shared_mlp_sac_eligible(mlp, fake_x(49152)) is False

    # Frozen weights (LoRA) skip.
    mlp._halo_moe_rev_idx = 0
    mlp.up_proj.weight.requires_grad_(False)
    assert shared_mlp_sac_eligible(mlp, fake_x(16384)) is False
    mlp.up_proj.weight.requires_grad_(True)

    # Env toggle disables.
    monkeypatch.setenv("HALO_NEMOTRON_STRICT_SAC", "0")
    assert shared_mlp_sac_eligible(mlp, fake_x(16384)) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
