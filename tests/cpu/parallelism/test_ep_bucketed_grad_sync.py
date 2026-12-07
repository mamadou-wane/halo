#!/usr/bin/env python
"""CPU tests for bucketed EP replicated-parameter gradient sync (C5).

Verifies:
  1. Multi-layer EP models coalesce all hooked replicated grads (mixed fp32 router + bf16 shared weights) into a
     single ``reduce_grads_bucketed`` burst in deterministic forward registration order under plain backward,
     reentrant checkpointing (zero premature per-block flushes), and non-reentrant checkpointing.
  2. ``HALO_EP_BUCKETED_GRAD_SYNC=0`` restores per-parameter ``reduce_grad`` calls with identical reduced values.
  3. Gradient accumulation (``sync_gradients=False`` then ``True``) buffers nothing on non-sync micro-steps and
     flushes all accumulated grads once on the sync micro-step.
  4. A partial backward outside reentrant checkpointing flushes via ``queue_callback`` without stranding grads.
  5. Direct hook invocation without a prior forward falls back immediately to ``reduce_grad``.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.moe_layer import grad_sync
from halo.distributed.expert_parallel.moe_layer.grad_sync import EPGradSyncMixin
from halo.models.gradient_checkpointing import scoped_checkpoint_func


class _FakeEPConfig:
    """Weakref-capable stand-in for EPConfig with in-backward grad hooks enabled."""

    def __init__(self, *, stage_world_size: int = 8, dp_scope_group=None, fp32_grad_reduce: bool = True):
        self.stage_world_size = stage_world_size
        self.dp_scope_group = dp_scope_group
        self.fp32_grad_reduce = fp32_grad_reduce
        self.uses_backward_grad_hooks = True
        self.has_grad_sync_peers = True


class _FakeEPLayer(EPGradSyncMixin, nn.Module):
    def __init__(self, ep_config: _FakeEPConfig, dim: int = 8):
        super().__init__()
        self.ep_config = ep_config
        self._grad_sync_hooks: list = []
        self.gate = nn.Linear(dim, 4, bias=False, dtype=torch.float32)
        self.shared_up = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.shared_down = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self._install_gradient_sync_hooks()

    def _live_router_module(self):
        return self.gate

    def replicated_named_params(self):
        return [
            ("shared_up.weight", self.shared_up.weight),
            ("shared_down.weight", self.shared_down.weight),
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._register_dp_average_grad_bucket()
        r = self.gate(x.float()).sum(dim=-1, keepdim=True).to(x.dtype)
        s = self.shared_down(torch.relu(self.shared_up(x)))
        return x + 0.1 * r + 0.1 * s


def _make_fake_reducers():
    bucket_calls: list[dict] = []
    single_calls: list[dict] = []

    def fake_bucketed(grads, *, op, divisor, group, fp32):
        bucket_calls.append(
            {
                "count": len(grads),
                "ids": [g.data_ptr() for g in grads],
                "dtypes": [g.dtype for g in grads],
                "divisor": divisor,
                "group": group,
                "fp32": fp32,
            }
        )
        for g in grads:
            g.div_(divisor)

    def fake_single(grad, *, op, divisor, group, fp32):
        single_calls.append(
            {
                "ptr": grad.data_ptr(),
                "dtype": grad.dtype,
                "divisor": divisor,
                "group": group,
                "fp32": fp32,
            }
        )
        grad.div_(divisor)

    return bucket_calls, single_calls, fake_bucketed, fake_single


@pytest.mark.parametrize("mode", ["plain", "reentrant", "non_reentrant"])
def test_multi_layer_bucketing_coalesces_once_in_deterministic_order(mode, monkeypatch):
    """4 EP layers x 3 params = 12 grads coalesce into 1 reduce_grads_bucketed call in exact forward order."""
    monkeypatch.setenv("HALO_EP_BUCKETED_GRAD_SYNC", "1")
    scope_group = object()
    ep_cfg = _FakeEPConfig(stage_world_size=8, dp_scope_group=scope_group, fp32_grad_reduce=True)
    torch.manual_seed(7)
    layers = nn.ModuleList([_FakeEPLayer(ep_cfg) for _ in range(4)])

    # Reference model with bucketing OFF (12 individual reduce_grad calls).
    ep_cfg_ref = _FakeEPConfig(stage_world_size=8, dp_scope_group=scope_group, fp32_grad_reduce=True)
    ref_layers = nn.ModuleList([_FakeEPLayer(ep_cfg_ref) for _ in range(4)])
    ref_layers.load_state_dict(layers.state_dict())

    x = torch.randn(2, 6, 8, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    scoped_ckpt = scoped_checkpoint_func(checkpoint)

    def run_stack(stack, inp):
        h = inp
        for layer in stack:
            if mode == "plain":
                h = layer(h)
            elif mode == "reentrant":
                h = scoped_ckpt(layer, h, use_reentrant=True)
            else:
                h = scoped_ckpt(layer, h, use_reentrant=False)
        return h.float().square().mean()

    b_calls, s_calls, fake_b, fake_s = _make_fake_reducers()
    with (
        patch.object(grad_sync, "reduce_grads_bucketed", fake_b),
        patch.object(grad_sync, "reduce_grad", fake_s),
        patch.object(grad_sync, "should_sync_gradients", return_value=True),
    ):
        loss = run_stack(layers, x)
        loss.backward()

    assert len(b_calls) == 1, f"mode={mode}: expected 1 bucketed flush, got {len(b_calls)} ({b_calls})"
    assert len(s_calls) == 0, f"mode={mode}: expected 0 single-param calls, got {len(s_calls)}"
    assert b_calls[0]["count"] == 12
    assert b_calls[0]["divisor"] == 8
    assert b_calls[0]["group"] is scope_group
    assert b_calls[0]["fp32"] is True
    expected_ptrs = [
        p.grad.data_ptr()
        for layer in layers
        for p in (layer.gate.weight, layer.shared_up.weight, layer.shared_down.weight)
    ]
    assert b_calls[0]["ids"] == expected_ptrs

    # Compare against bucketing OFF: 12 single calls, bit-identical grads!
    monkeypatch.setenv("HALO_EP_BUCKETED_GRAD_SYNC", "0")
    b_ref, s_ref, fake_b_ref, fake_s_ref = _make_fake_reducers()
    with (
        patch.object(grad_sync, "reduce_grads_bucketed", fake_b_ref),
        patch.object(grad_sync, "reduce_grad", fake_s_ref),
        patch.object(grad_sync, "should_sync_gradients", return_value=True),
    ):
        run_stack(ref_layers, x_ref).backward()

    assert len(b_ref) == 0
    assert len(s_ref) == 12
    for (name, p_b), (_, p_r) in zip(layers.named_parameters(), ref_layers.named_parameters(), strict=True):
        assert torch.equal(p_b.grad, p_r.grad), f"grad mismatch on {name} under mode={mode}"


def test_grad_accumulation_and_second_step_repeat_cleanly(monkeypatch):
    """Non-sync microbatch registers idempotently without reducing; sync microbatch flushes once; step 2 repeats."""
    monkeypatch.setenv("HALO_EP_BUCKETED_GRAD_SYNC", "1")
    ep_cfg = _FakeEPConfig(stage_world_size=4)
    torch.manual_seed(11)
    layers = nn.ModuleList([_FakeEPLayer(ep_cfg) for _ in range(3)])
    scoped_ckpt = scoped_checkpoint_func(checkpoint)
    b_calls, s_calls, fake_b, fake_s = _make_fake_reducers()

    with (
        patch.object(grad_sync, "reduce_grads_bucketed", fake_b),
        patch.object(grad_sync, "reduce_grad", fake_s),
    ):
        for _step in range(2):
            for p in layers.parameters():
                p.grad = None
            for sync_flag in (False, True):
                x = torch.randn(2, 4, 8, dtype=torch.bfloat16, requires_grad=True)
                with patch.object(grad_sync, "should_sync_gradients", return_value=sync_flag):
                    h = x
                    for layer in layers:
                        h = scoped_ckpt(layer, h, use_reentrant=True)
                    h.float().square().mean().backward()

    assert len(s_calls) == 0
    assert len(b_calls) == 2
    assert [c["count"] for c in b_calls] == [9, 9]


def test_partial_backward_flushes_via_queue_callback_and_direct_hook_falls_back(monkeypatch):
    """Outside reentrant checkpointing, a partial backward flushes via queue_callback; direct hook falls back."""
    monkeypatch.setenv("HALO_EP_BUCKETED_GRAD_SYNC", "1")
    ep_cfg = _FakeEPConfig(stage_world_size=4)
    layers = nn.ModuleList([_FakeEPLayer(ep_cfg) for _ in range(3)])
    b_calls, s_calls, fake_b, fake_s = _make_fake_reducers()

    with (
        patch.object(grad_sync, "reduce_grads_bucketed", fake_b),
        patch.object(grad_sync, "reduce_grad", fake_s),
        patch.object(grad_sync, "should_sync_gradients", return_value=True),
    ):
        # Forward all 3 layers, then backprop only from layer 1's output (layer 2 unused in backward!).
        x = torch.randn(2, 4, 8, dtype=torch.bfloat16, requires_grad=True)
        h0 = layers[0](x)
        h1 = layers[1](h0)
        _h2 = layers[2](h1.detach())
        h1.float().square().mean().backward()

        assert len(b_calls) == 1
        assert b_calls[0]["count"] == 6
        assert len(s_calls) == 0

        # Direct hook invocation without prior forward falls back to immediate reduce_grad.
        coord = grad_sync._coordinator_for(ep_cfg)
        assert coord is not None and not coord.expected and not coord.pending
        p = layers[0].gate.weight
        p.grad = torch.ones_like(p)
        hook = grad_sync.build_dp_average_grad_hook(ep_cfg)
        hook(p)
        assert len(s_calls) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
