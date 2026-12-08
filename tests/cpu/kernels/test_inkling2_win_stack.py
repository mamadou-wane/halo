#!/usr/bin/env python
"""CPU unit tests for the Inkling 2 optimization stack: padded route-sort, frozen/LoRA packed dense autograd,
grouped_mm frozen-operand release, and CUDA graph flat-slab/VRAM gating."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from halo.kernels.grouped_mm import _GroupedMMFunction
from halo.kernels.lowp.frozen_fp8_moe import padded_routing_capacity, sort_routing_padded_by_expert
from halo.kernels.moe_permute import padded_gather_reduce
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.families import inkling2 as ink2
from halo.models.families import inkling2_graph as ig


def test_sort_routing_padded_by_expert_matches_unpadded_and_aligns():
    torch.manual_seed(7)
    n_rows, top_k, num_experts, align = 19, 4, 8, 16
    experts = torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(n_rows)])
    weights = torch.rand(n_rows, top_k, dtype=torch.float32)

    tok_idx, p_weights, m_indices, dest, inv_map = sort_routing_padded_by_expert(
        experts, weights, num_experts, align=align
    )
    rows_cap = padded_routing_capacity(n_rows, top_k, num_experts, align)
    assert tok_idx.shape == (rows_cap,) and tok_idx.dtype is torch.int32
    assert p_weights.shape == (rows_cap,) and p_weights.dtype is torch.float32
    assert m_indices.shape == (rows_cap,) and m_indices.dtype is torch.int32
    assert dest.shape == (n_rows * top_k,) and inv_map.shape == (n_rows, top_k)

    # Every expert segment starts on a multiple of `align` and contains exact counts.
    for tile in range(0, rows_cap, align):
        tile_m = m_indices[tile : tile + align]
        valid_e = tile_m[tile_m >= 0]
        if valid_e.numel() == 0:
            assert bool((tok_idx[tile : tile + align] == -1).all())
        else:
            assert int(valid_e.unique().numel()) == 1
            # Real tokens are contiguous at the start of the segment.
            n_real = int(valid_e.numel())
            assert bool((tile_m[:n_real] == valid_e[0]).all())
            assert bool((tile_m[n_real:] == -1).all())
            assert bool((tok_idx[tile : tile + n_real] >= 0).all())
            assert bool((tok_idx[tile + n_real : tile + align] == -1).all())

    # End-to-end equivalence against unpadded sort + gather_reduce.
    u_tok, u_w, u_e, _, u_inv = sort_routing_by_expert(experts, weights, num_experts, None)
    x = torch.randn(n_rows, 12)
    w_exp = torch.randn(num_experts, 12, 12)
    ref_sorted = torch.einsum("ti,tij->tj", x[u_tok], w_exp[u_e])
    ref_out = padded_gather_reduce(ref_sorted, u_inv, u_w)

    padded_out = torch.zeros(rows_cap, 12)
    valid_mask = tok_idx >= 0
    padded_out[valid_mask] = torch.einsum(
        "ti,tij->tj", x[tok_idx[valid_mask].long()], w_exp[m_indices[valid_mask].long()]
    )
    got_out = padded_gather_reduce(padded_out, inv_map, p_weights)
    assert torch.allclose(got_out, ref_out, atol=1e-5, rtol=1e-5)

    # dest maps flat (row, k) back to exact padded weights.
    gathered_w = p_weights.gather(0, dest.long()).view(n_rows, top_k)
    assert torch.equal(gathered_w, weights)


def test_fused_frozen_linear_lora_and_packed_match_peft():
    torch.manual_seed(11)
    bsz, seq, k = 2, 7, 16
    x = torch.randn(bsz, seq, k, requires_grad=True)

    # 1) Single linear + LoRA parity (forward + dx, dA, dB).
    w_base = torch.randn(24, k)
    w_a = torch.randn(4, k, requires_grad=True)
    w_b = torch.randn(24, 4, requires_grad=True)
    scale = 2.0

    ref_x = x.detach().clone().requires_grad_(True)
    ref_a = w_a.detach().clone().requires_grad_(True)
    ref_b = w_b.detach().clone().requires_grad_(True)
    ref_y = torch.nn.functional.linear(ref_x, w_base) + (
        torch.nn.functional.linear(torch.nn.functional.linear(ref_x, ref_a), ref_b) * scale
    )
    dy = torch.randn_like(ref_y)
    ref_y.backward(dy)

    got_y = ink2._FusedFrozenLinearLoRA.apply(x, w_base, w_a, w_b, scale)
    got_y.backward(dy)
    assert torch.allclose(got_y, ref_y, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x.grad, ref_x.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_a.grad, ref_a.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_b.grad, ref_b.grad, atol=1e-5, rtol=1e-5)

    # 2) Packed 4-way mixed (2 LoRA + 2 plain frozen) parity.
    dims = (24, 12, 6, 20)
    bases = tuple(torch.randn(d, k) for d in dims)
    la0, lb0 = torch.randn(4, k, requires_grad=True), torch.randn(dims[0], 4, requires_grad=True)
    la1, lb1 = torch.randn(4, k, requires_grad=True), torch.randn(dims[1], 4, requires_grad=True)
    specs = (
        (bases[0], la0, lb0, 2.0),
        (bases[1], la1, lb1, 1.5),
        (bases[2], None, None, 0.0),
        (bases[3], None, None, 0.0),
    )
    w_cat = torch.cat(bases, dim=0)
    xp = torch.randn(bsz, seq, k, requires_grad=True)
    outs = ink2._apply_packed_frozen_specs(xp, w_cat, specs)
    dys = tuple(torch.randn_like(o) for o in outs)
    sum((o * g).sum() for o, g in zip(outs, dys, strict=True)).backward()

    xr = xp.detach().clone().requires_grad_(True)
    la0r, lb0r = la0.detach().clone().requires_grad_(True), lb0.detach().clone().requires_grad_(True)
    la1r, lb1r = la1.detach().clone().requires_grad_(True), lb1.detach().clone().requires_grad_(True)
    r_outs = (
        torch.nn.functional.linear(xr, bases[0])
        + torch.nn.functional.linear(torch.nn.functional.linear(xr, la0r), lb0r) * 2.0,
        torch.nn.functional.linear(xr, bases[1])
        + torch.nn.functional.linear(torch.nn.functional.linear(xr, la1r), lb1r) * 1.5,
        torch.nn.functional.linear(xr, bases[2]),
        torch.nn.functional.linear(xr, bases[3]),
    )
    sum((o * g).sum() for o, g in zip(r_outs, dys, strict=True)).backward()
    for got, ref in zip(outs, r_outs, strict=True):
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(xp.grad, xr.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(la0.grad, la0r.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lb0.grad, lb0r.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(la1.grad, la1r.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lb1.grad, lb1r.grad, atol=1e-5, rtol=1e-5)

    # 3) Mixed-dtype PEFT layout: bf16 x/base with fp32 lora_A/lora_B -> bf16 out/dx and fp32 dA/dB.
    xm = torch.randn(bsz, seq, k, dtype=torch.bfloat16, requires_grad=True)
    wb_m = torch.randn(24, k, dtype=torch.bfloat16)
    wa_m = torch.randn(4, k, dtype=torch.float32, requires_grad=True)
    wb2_m = torch.randn(24, 4, dtype=torch.float32, requires_grad=True)
    ym = ink2._FusedFrozenLinearLoRA.apply(xm, wb_m, wa_m, wb2_m, 2.0)
    assert ym.dtype is torch.bfloat16
    ym.sum().backward()
    assert xm.grad.dtype is torch.bfloat16
    assert wa_m.grad.dtype is torch.float32 and wb2_m.grad.dtype is torch.float32


def test_extract_frozen_linear_spec_guards(monkeypatch):
    class _Wrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False)

    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    plain = nn.Linear(8, 8, bias=False).to(torch.bfloat16)
    plain.weight.requires_grad_(False)
    assert ink2._extract_frozen_linear_spec(plain, torch.bfloat16) is not None
    plain.weight.requires_grad_(True)
    assert ink2._extract_frozen_linear_spec(plain, torch.bfloat16) is None
    plain.weight.requires_grad_(False)
    h = plain.register_forward_hook(lambda _m, _i, out: out)
    assert ink2._extract_frozen_linear_spec(plain, torch.bfloat16) is None
    h.remove()

    peft_mod = get_peft_model(_Wrap().to(torch.bfloat16), LoraConfig(r=2, lora_alpha=4, target_modules=["proj"]))
    lora_lin = peft_mod.base_model.model.proj
    spec = ink2._extract_frozen_linear_spec(lora_lin, torch.bfloat16)
    assert spec is not None and spec[1] is not None and spec[3] == pytest.approx(2.0)

    peft_mod.merge_adapter()
    assert ink2._extract_frozen_linear_spec(lora_lin, torch.bfloat16) is None
    peft_mod.unmerge_adapter()
    assert ink2._extract_frozen_linear_spec(lora_lin, torch.bfloat16) is not None

    lora_lin.lora_dropout["default"] = nn.Dropout(p=0.1)
    assert ink2._extract_frozen_linear_spec(lora_lin, torch.bfloat16) is None


def test_grouped_mm_skips_saving_mat_a_when_weight_frozen(monkeypatch):
    saved: list[tuple] = []

    def fake_gmm(a, b, offs=None):
        return a @ b[0]

    monkeypatch.setattr(torch.nn.functional, "grouped_mm", fake_gmm)
    orig_apply = _GroupedMMFunction.forward

    def spy_forward(ctx, mat_a, mat_b, offs):
        out = orig_apply(ctx, mat_a, mat_b, offs)
        saved.append(tuple(t is not None for t in ctx.to_save))
        return out

    monkeypatch.setattr(_GroupedMMFunction, "forward", staticmethod(spy_forward))
    a = torch.randn(4, 8, requires_grad=True)
    b = torch.randn(1, 8, 8, requires_grad=False)
    offs = torch.tensor([4], dtype=torch.int32)
    out = _GroupedMMFunction.apply(a, b, offs)
    assert saved[-1] == (False, True, True)
    assert out.shape == (4, 8)


def test_graph_flat_slab_allocation_packs_by_dtype():
    p1 = nn.Parameter(torch.randn(3, 5, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(7, dtype=torch.bfloat16))
    p3 = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
    grads, flats = ig._allocate_static_grads((p1, p2, p3), torch.device("cpu"))
    assert len(grads) == 3 and len(flats) == 2
    grads[0].fill_(2.0)
    grads[1].fill_(3.0)
    grads[2].fill_(5.0)
    for g, expected in zip(grads, (2.0, 3.0, 5.0), strict=True):
        assert torch.all(g == expected)
    for flat, _ in flats:
        flat.zero_()
    assert all(torch.all(g == 0.0) for g in grads)


def test_carbon_wave1_robustness_guards(monkeypatch):
    from types import SimpleNamespace  # noqa: PLC0415

    from halo.kernels import inkling2_router as rtr  # noqa: PLC0415
    from halo.kernels.lowp import frozen_fp8_moe as fp8m  # noqa: PLC0415
    from halo.models.segment_markers import cached_positions_restart  # noqa: PLC0415

    # I1: sm_120 101 KiB opt-in SMEM selects (32, 2); sm_103 228 KiB selects (64, 3).
    rtr._router_device_cfg.cache_clear()
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _i: SimpleNamespace(shared_memory_per_block_optin=101_376)
    )
    assert rtr._router_device_cfg(0) == (32, 2)
    rtr._router_device_cfg.cache_clear()
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _i: SimpleNamespace(shared_memory_per_block_optin=232_448)
    )
    assert rtr._router_device_cfg(0) == (64, 3)
    rtr._router_device_cfg.cache_clear()

    # I2: B200 (178 GiB) is rejected by 220 GiB B300-only threshold; T=0 rejected.
    fp8m._device_supports_frozen_fp8_moe.cache_clear()
    monkeypatch.setattr(fp8m, "deepgemm_available", lambda: True)
    monkeypatch.setattr(fp8m, "verify_deepgemm", lambda: None)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _i: SimpleNamespace(major=10, total_memory=178 << 30)
    )
    assert fp8m._device_supports_frozen_fp8_moe(0) is False
    fp8m._device_supports_frozen_fp8_moe.cache_clear()

    # I5: cached_positions_restart invalidates on in-place .copy_().
    pos = torch.arange(8, dtype=torch.long).unsqueeze(0)
    assert cached_positions_restart(pos) is False
    pos.copy_(torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=torch.long))
    assert cached_positions_restart(pos) is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
