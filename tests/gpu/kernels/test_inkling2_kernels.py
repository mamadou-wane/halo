#!/usr/bin/env python
"""Inkling 2's residual, message-gate, short-convolution, L2-clip, norm, output-gate, and fused softcap cross-entropy
Triton kernels against fp64/reference baselines forward and backward (trained, frozen, and mixed-dtype parameters), the
16-aligned split ``lm_head`` GEMM against ``F.linear``, mid-run recompile invariance across packed/padded rows and mask
dtypes, and load-time warm-up coverage through ``finalize_loaded_model`` on both Small and Mini."""

from __future__ import annotations

import contextlib
import copy
import itertools
import math
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopMessageAttentionResidual,
    Inkling2LoopMessageGate,
    Inkling2LoopTextConfig,
)

from halo.kernels import inkling2_conv, inkling2_lm_head, inkling2_norms, inkling2_residuals
from halo.kernels.inkling2_conv import fused_dynamic_short_conv, fused_short_conv
from halo.kernels.inkling2_lm_head import (
    fused_softcap_cross_entropy,
    install_aligned_lm_head_forward,
    supports_fused_softcap_ce,
    warm_softcap_ce_kernels,
)
from halo.kernels.inkling2_norms import fused_head_l2_clip, fused_sigmoid_mul, fused_unweighted_rmsnorm
from halo.kernels.inkling2_residuals import fused_attention_residual, fused_dual_rmsnorm_cat, fused_message_mix
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.attention import inkling2_relative_flex
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import (
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
    _message_attention_residual_forward,
    _message_gate_forward,
    apply_inkling2_patches,
    warm_inkling2_kernels,
)
from halo.models.introspection.config_access import LIGER_APPLIED_CONFIG_ATTR, set_config_field_run_scoped
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.numerics import autograd_nodes, fro_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

DEV = "cuda"
TOLS = {torch.float32: 1e-4, torch.bfloat16: 2e-2}

_CONV_KERNELS = (
    inkling2_conv._short_conv_fwd_kernel,
    inkling2_conv._short_conv_bwd_dx_kernel,
    inkling2_conv._dyn_short_conv_fwd_kernel,
    inkling2_conv._dyn_short_conv_bwd_kernel,
)
_NORM_KERNELS = (
    inkling2_norms._head_l2_clip_fwd_kernel,
    inkling2_norms._head_l2_clip_bwd_kernel,
    inkling2_norms._unweighted_rmsnorm_fwd_kernel,
    inkling2_norms._unweighted_rmsnorm_bwd_kernel,
    inkling2_norms._sigmoid_mul_fwd_kernel,
    inkling2_norms._sigmoid_mul_bwd_kernel,
)
_RES_KERNELS = (
    inkling2_residuals._attn_res_fwd_kernel,
    inkling2_residuals._attn_res_bwd_kernel,
    inkling2_residuals._dual_rmsnorm_cat_fwd_kernel,
    inkling2_residuals._dual_rmsnorm_cat_bwd_kernel,
    inkling2_residuals._message_mix_rmsnorm_single_fwd_kernel,
    inkling2_residuals._message_mix_rmsnorm_single_bwd_kernel,
)
_ALL_KERNELS = (*_RES_KERNELS, *_CONV_KERNELS, *_NORM_KERNELS)


def _compiled_binaries(kernels) -> int:
    device = torch.cuda.current_device()
    return sum(len(k.device_caches[device][0]) for k in kernels)


def _clear_caches(kernels) -> None:
    for k in kernels:
        k.device_caches.clear()


def _check_fp64(fused, ref, args, dout, tol, label, frozen=(), zero_tol=0.0) -> torch.Tensor:
    """Compare ``fused(*args)`` against fp64 ``ref(*args)`` fwd+bwd, keeping exact ``== 0`` checks by default."""
    r_args = tuple(a.double().requires_grad_(i not in frozen) for i, a in enumerate(args))
    f_args = tuple(a.clone().requires_grad_(i not in frozen) for i, a in enumerate(args))
    r_out, f_out = ref(*r_args), fused(*f_args)
    assert fro_rel_err(f_out, r_out) < tol, f"{label} out: {fro_rel_err(f_out, r_out):.3e}"
    if dout is None:
        return f_out
    r_out.backward(dout.double())
    f_out.backward(dout)
    for i, (orig, fa, ra) in enumerate(zip(args, f_args, r_args, strict=True)):
        if i in frozen:
            assert fa.grad is None, f"{label} arg[{i}] frozen received grad"
            continue
        assert fa.grad is not None and fa.grad.dtype == orig.dtype, f"{label} arg[{i}] missing/bad grad dtype"
        if orig.numel() == 0:
            continue
        if ra.grad.norm().item() == 0.0:
            max_abs = fa.grad.abs().max().item()
            assert max_abs == 0.0 if zero_tol == 0.0 else max_abs < zero_tol, f"{label} arg[{i}] zero {max_abs}"
        else:
            assert fa.grad.norm().item() > 0.0 and fro_rel_err(fa.grad, ra.grad) < tol, f"{label} arg[{i}] grad"
    return f_out


def _ref_attention_residual(blk: torch.Tensor, part: torch.Tensor, q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    stacked = torch.cat([blk, part.unsqueeze(-2)], dim=-2)
    normed = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed @ q.T * (part.shape[-1] ** -0.5)).softmax(dim=-2).transpose(-1, -2) @ normed


def check_attention_residual(dtype: torch.dtype) -> None:
    tol, gen = TOLS[dtype], torch.Generator(device=DEV).manual_seed(11)
    alts = (torch.float32,) if dtype == torch.float32 else (torch.float32, dtype)
    sweeps = (
        (False, alts, (dtype,), (1, 3, 4), (0, 1, 5, 8)),
        (True, (torch.float32,), alts, (1, 2, 3, 4), (0, 5)),
    )
    for qf, part_dts, q_dts, qs, ks in sweeps:
        for pdt, qdt, q_cnt, k_prev, hid, train_q in itertools.product(
            part_dts, q_dts, qs, ks, (300, 2304), (True, False)
        ):
            blk = torch.randn(2, 19, k_prev, hid, device=DEV, dtype=dtype, generator=gen)
            part = torch.randn(2, 19, hid, device=DEV, dtype=pdt, generator=gen)
            q = torch.randn(q_cnt, hid, device=DEV, dtype=qdt, generator=gen)
            out_shape = (q_cnt, 2, 19, hid) if qf else (2, 19, q_cnt, hid)
            dout = torch.randn(out_shape, device=DEV, dtype=torch.float32, generator=gen)
            f_out = _check_fp64(
                lambda b, p, qq: fused_attention_residual(b, p, qq, 1e-6, query_first=qf),
                lambda b, p, qq: _ref_attention_residual(b, p, qq).movedim(-2, 0) if qf else _ref_attention_residual(b, p, qq),
                (blk, part, q), dout, tol, f"res qf={qf} Q={q_cnt} K={k_prev} H={hid}", () if train_q else (2,), 1e-5 if k_prev == 0 else 0.0,
            )  # fmt: skip
            if qf:
                assert f_out.shape == out_shape and all(t.is_contiguous() for t in f_out.unbind(0))

    # Bitwise repeatability on Q=4.
    blk = torch.randn(1, 33, 5, 300, device=DEV, dtype=dtype, generator=gen)
    part = torch.randn(1, 33, 300, device=DEV, dtype=torch.float32, generator=gen)
    q = torch.randn(4, 300, device=DEV, dtype=dtype, generator=gen)
    dout = torch.randn(1, 33, 4, 300, device=DEV, dtype=torch.float32, generator=gen)
    outs = []
    for _ in range(2):
        b, p, qq = blk.clone().requires_grad_(), part.clone().requires_grad_(), q.clone().requires_grad_()
        o = fused_attention_residual(b, p, qq, 1e-6)
        o.backward(dout)
        outs.append((o.detach(), b.grad, p.grad, qq.grad))
    for a, b in zip(outs[0], outs[1], strict=True):
        assert torch.equal(a, b)


def check_message_residual_module() -> None:
    """``Inkling2LoopMessageAttentionResidual`` (Q=4) matches upstream's eager attention on CUDA, including d_query."""
    config = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    config._attn_implementation = "eager"
    module = Inkling2LoopMessageAttentionResidual(config).to(DEV, dtype=torch.bfloat16)
    gen = torch.Generator(device=DEV).manual_seed(17)
    with torch.no_grad():
        module.query.normal_(generator=gen)
    blk = torch.randn(2, 19, 3, config.hidden_size, device=DEV, dtype=torch.bfloat16, generator=gen)
    part = torch.randn(2, 19, config.hidden_size, device=DEV, dtype=torch.float32, generator=gen)
    dout = torch.randn(2, 19, 4, config.hidden_size, device=DEV, dtype=torch.float32, generator=gen)
    ref_mod = Inkling2LoopMessageAttentionResidual(config).to(DEV, dtype=torch.float64)
    ref_mod.load_state_dict({k: v.double() for k, v in module.state_dict().items()})
    module.zero_grad(set_to_none=True)
    tol = TOLS[torch.bfloat16]
    f_out = _check_fp64(
        lambda b, p: _message_attention_residual_forward(module, b, p, 1),
        lambda b, p: UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD(ref_mod, b, p, 1),
        (blk, part), dout, tol, "msg_res_mod",
    )  # fmt: skip
    assert f_out.shape == (2, 19, 4, config.hidden_size)
    assert module.query.grad is not None and module.query.grad[1].norm().item() > 0.0
    assert fro_rel_err(module.query.grad[1], ref_mod.query.grad[1]) < tol


def _ref_rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _ref_dual_rmsnorm_cat(h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return torch.cat([_ref_rmsnorm(h), _ref_rmsnorm(m)], dim=-1)


def _ref_message_mix(h: torch.Tensor, m: torch.Tensor, fl: torch.Tensor, ml: torch.Tensor) -> torch.Tensor:
    return (1.0 - torch.tanh(fl)) * h + torch.tanh(ml) * m


def check_message_gate(dtype: torch.dtype) -> None:
    tol, gen = TOLS[dtype], torch.Generator(device=DEV).manual_seed(23)
    config = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "hidden_size": 300, "loop_gate_rank": 32})
    module = Inkling2LoopMessageGate(config).to(DEV, dtype=dtype)
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(std=0.2, generator=gen)
    h = torch.randn(2, 19, 300, device=DEV, dtype=torch.float32, generator=gen)
    m = torch.randn(2, 19, 300, device=DEV, dtype=torch.float32, generator=gen)
    h[0, 0] = 0.0  # All-zero row safety.
    dout = torch.randn(2, 19, 300, device=DEV, dtype=torch.float32, generator=gen)

    w_refs = [
        p.detach().double().requires_grad_()
        for p in (module.down_proj.weight, module.forget_gate_proj.weight, module.message_gate_proj.weight)
    ]
    module.zero_grad(set_to_none=True)

    def _ref_gate(rh, rm):
        gh = F.linear(_ref_dual_rmsnorm_cat(rh, rm), w_refs[0])
        return _ref_message_mix(rh, rm, F.linear(gh, w_refs[1]), F.linear(gh, w_refs[2]))

    _check_fp64(lambda a, b: _message_gate_forward(module, a, b), _ref_gate, (h, m), dout, tol, f"gate_mod {dtype}")
    for mod_w, ref_w in zip(
        (module.down_proj.weight, module.forget_gate_proj.weight, module.message_gate_proj.weight), w_refs, strict=True
    ):
        assert mod_w.grad is not None and mod_w.grad.norm().item() > 0.0 and fro_rel_err(mod_w.grad, ref_w.grad) < tol

    # Direct kernel API + strided messages[:, :, 2, :] + irregular slice fp64 parity.
    dcat = torch.randn(2, 19, 600, device=DEV, dtype=dtype, generator=gen)
    fl = torch.randn(2, 19, 300, device=DEV, dtype=dtype, generator=gen)
    ml = torch.randn(2, 19, 300, device=DEV, dtype=dtype, generator=gen)
    messages = torch.randn(2, 19, 4, 300, device=DEV, dtype=torch.float32, generator=gen)

    def cat_fn(a, b):
        return fused_dual_rmsnorm_cat(a, b, 1e-6, dtype)

    assert _check_fp64(cat_fn, _ref_dual_rmsnorm_cat, (h, m), dcat, tol, f"cat {dtype}").dtype == dtype
    assert (
        _check_fp64(fused_message_mix, _ref_message_mix, (h, m, fl, ml), dout, tol, f"mix {dtype}").dtype
        == torch.float32
    )
    _check_fp64(lambda a, ms: cat_fn(a, ms[:, :, 2, :]), lambda a, ms: _ref_dual_rmsnorm_cat(a, ms[:, :, 2, :]), (h, messages), dcat, tol, "cat_strided")  # fmt: skip
    _check_fp64(lambda a, ms, f, l: fused_message_mix(a, ms[:, :, 2, :], f, l), lambda a, ms, f, l: _ref_message_mix(a, ms[:, :, 2, :], f, l), (h, messages, fl, ml), dout, tol, "mix_strided")  # fmt: skip
    _check_fp64(cat_fn, _ref_dual_rmsnorm_cat, (h[:, ::2, :], messages[:, ::2, 2, :]), None, tol, "cat_irreg")

    # Public-API zero-copy verification: a strided messages[:, :, 2, :] forward allocates no extra input-sized buffer.
    h_big = torch.randn(2, 256, 300, device=DEV, dtype=torch.float32, generator=gen)
    m_strided = torch.randn(2, 256, 4, 300, device=DEV, dtype=torch.float32, generator=gen)[:, :, 2, :]
    m_contig = m_strided.contiguous()
    fl_big = torch.randn(2, 256, 300, device=DEV, dtype=dtype, generator=gen)
    ml_big = torch.randn(2, 256, 300, device=DEV, dtype=dtype, generator=gen)

    def _alloc_bytes(fn) -> int:
        with torch.no_grad():
            fn()
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            out_t = fn()
            after = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
        del out_t
        return after - before

    assert _alloc_bytes(lambda: cat_fn(h_big, m_strided)) == _alloc_bytes(lambda: cat_fn(h_big, m_contig))
    assert _alloc_bytes(lambda: fused_message_mix(h_big, m_strided, fl_big, ml_big)) == _alloc_bytes(
        lambda: fused_message_mix(h_big, m_contig, fl_big, ml_big)
    )


def _ref_short_conv(x, w, mask, doc_pos, inv_scale, dw=None):
    batch, seq_len, channels = x.shape
    k, num_heads = (w.shape[1], 1) if dw is None else (w.shape[0], dw.shape[2])
    head_dim = channels // num_heads
    masked = (x * mask[:, :, None] if mask is not None else x).view(batch, seq_len, num_heads, head_dim)
    acc = x.view(batch, seq_len, num_heads, head_dim).clone()
    sw_h = (w.flip(-1).T if dw is None else w).view(k, num_heads, head_dim)
    for lag in range(k):
        shifted = (
            masked
            if lag == 0
            else (torch.zeros_like(masked) if lag >= seq_len else F.pad(masked[:, :-lag], (0, 0, 0, 0, lag, 0)))
        )
        if doc_pos is not None:
            shifted = shifted * (doc_pos >= lag).to(x.dtype)[None, :, None, None]
        acc = acc + shifted * (sw_h[lag][None, None, :, :] + (0.0 if dw is None else dw[:, :, :, lag : lag + 1]))
    return (acc * inv_scale).reshape(batch, seq_len, channels)


def check_short_convs(dtype: torch.dtype) -> None:
    tol, gen, k = TOLS[dtype], torch.Generator(device=DEV).manual_seed(31), 4
    inv_s, inv_d = 1.0 / math.sqrt(k + 1), 1.0 / math.sqrt(2 * k + 1)
    regimes = (
        ("plain", False, False, torch.bool), ("padded_bool", True, False, torch.bool),
        ("padded_i64", True, False, torch.int64), ("packed", False, True, torch.bool), ("padded_packed", True, True, torch.int64),
    )  # fmt: skip
    for name, use_mask, use_pos, mask_dtype in regimes:
        batch = 1 if use_pos else 2
        for seq_len, channels, train_w in itertools.product((1, 17, 130), (100, 1024), (False, True)):
            x = torch.randn(batch, seq_len, channels, device=DEV, dtype=dtype, generator=gen)
            w = torch.randn(channels, k, device=DEV, dtype=dtype, generator=gen) * 0.5
            dout = torch.randn(batch, seq_len, channels, device=DEV, dtype=dtype, generator=gen)
            mask = torch.ones(batch, seq_len, device=DEV, dtype=mask_dtype) if use_mask else None
            if mask is not None:
                mask[0, : min(3, seq_len)] = 0
            pos = (
                torch.cat([torch.arange(seq_len // 2, device=DEV), torch.arange(seq_len - seq_len // 2, device=DEV)])
                if use_pos
                else None
            )
            rm = mask.double() if mask is not None else None
            _check_fp64(
                lambda fx, fw: fused_short_conv(fx, fw, mask, pos, inv_s),
                lambda rx, rw: _ref_short_conv(rx, rw, rm, pos, inv_s),
                (x, w), dout, tol, f"sconv {name} T={seq_len} C={channels}", () if train_w else (1,),
            )  # fmt: skip

        for head_dim, num_heads in ((32, 4), (80, 2), (128, 4)):
            seq_len, channels = 37, num_heads * head_dim
            x = torch.randn(batch, seq_len, channels, device=DEV, dtype=dtype, generator=gen)
            sw = torch.randn(k, channels, device=DEV, dtype=dtype, generator=gen) * 0.5
            dw = torch.randn(batch, seq_len, num_heads, k, device=DEV, dtype=dtype, generator=gen) * 0.5
            dout = torch.randn(batch, seq_len, channels, device=DEV, dtype=dtype, generator=gen)
            mask = torch.ones(batch, seq_len, device=DEV, dtype=mask_dtype) if use_mask else None
            if mask is not None:
                mask[0, :5] = 0
            pos = (
                torch.cat([torch.arange(15, device=DEV), torch.arange(seq_len - 15, device=DEV)]) if use_pos else None
            )
            rm = mask.double() if mask is not None else None
            for train_sw in (True, False):
                _check_fp64(
                    lambda fx, fsw, fdw: fused_dynamic_short_conv(fx, fsw, fdw, mask, pos, inv_d),
                    lambda rx, rsw, rdw: _ref_short_conv(rx, rsw, rm, pos, inv_d, dw=rdw),
                    (x, sw, dw), dout, tol, f"dconv {name} D={head_dim}", () if train_sw else (1,),
                )  # fmt: skip

    # Mixed-dtype native weight loads (bf16 activations + fp32 master weights).
    if dtype == torch.bfloat16:
        x = torch.randn(1, 23, 128, device=DEV, dtype=dtype, generator=gen)
        w = torch.randn(128, k, device=DEV, dtype=torch.float32, generator=gen) * 0.5
        dy = torch.randn(1, 23, 128, device=DEV, dtype=dtype, generator=gen)
        _check_fp64(lambda fx, fw: fused_short_conv(fx, fw, None, None, inv_s), lambda rx, rw: _ref_short_conv(rx, rw, None, None, inv_s), (x, w), dy, tol, "sconv mixed")  # fmt: skip
        sw = torch.randn(k, 128, device=DEV, dtype=torch.float32, generator=gen) * 0.5
        dw = torch.randn(1, 23, 2, k, device=DEV, dtype=dtype, generator=gen) * 0.5
        _check_fp64(lambda fx, fsw, fdw: fused_dynamic_short_conv(fx, fsw, fdw, None, None, inv_d), lambda rx, rsw, rdw: _ref_short_conv(rx, rsw, None, None, inv_d, dw=rdw), (x, sw, dw), dy, tol, "dconv mixed")  # fmt: skip


def check_conv_no_midrun_recompile() -> None:
    """Packed and padded rows and varying length, width and head count reuse one compiled binary per kernel."""
    _clear_caches(_CONV_KERNELS)
    assert _compiled_binaries(_CONV_KERNELS) == 0
    x = torch.randn(1, 16, 256, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(256, 4, device=DEV, dtype=torch.bfloat16)
    fused_short_conv(x, w, None, None, 0.5).sum().backward()
    sw = torch.randn(4, 256, device=DEV, dtype=torch.bfloat16)
    dw = torch.randn(1, 16, 2, 4, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    fused_dynamic_short_conv(x, sw, dw, None, None, 0.5).sum().backward()
    warm = _compiled_binaries(_CONV_KERNELS)
    assert warm == 4, f"expected 4 compiled conv kernels, got {warm}"

    for seq_len, channels, heads in ((1, 192, 1), (17, 1024, 8), (64, 2304, 4), (33, 512, 4)):
        x2 = torch.randn(1, seq_len, channels, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        w2 = torch.randn(channels, 4, device=DEV, dtype=torch.bfloat16)
        mask_b = torch.ones(1, seq_len, device=DEV, dtype=torch.bool)
        mask_i = torch.ones(1, seq_len, device=DEV, dtype=torch.int64)
        pos = torch.arange(seq_len, device=DEV, dtype=torch.int64)
        xd = torch.randn(1, seq_len, heads * 128, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        swd = torch.randn(4, heads * 128, device=DEV, dtype=torch.bfloat16)
        dwd = torch.randn(1, seq_len, heads, 4, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        for m, p in ((mask_b, None), (mask_i, None), (None, pos), (mask_i, pos)):
            fused_short_conv(x2, w2, m, p, 0.5).sum().backward()
            fused_dynamic_short_conv(xd, swd, dwd, m, p, 0.5).sum().backward()
    assert _compiled_binaries(_CONV_KERNELS) == warm, (
        f"{_compiled_binaries(_CONV_KERNELS) - warm} conv binaries mid-run"
    )


def _ref_l2_clip(x, threshold, scale=None, pos=None, log_alpha=0.0, log_n_floor=1.0):
    u = x * scale[None, None, :, :] if scale is not None else x
    y = u * torch.clamp(threshold / (u.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
    if pos is not None:
        y = (
            y
            * (1.0 + log_alpha * torch.log(torch.clamp((pos.double() + 1.0) / log_n_floor, min=1.0)))[:, :, None, None]
        )
    return y


def check_norms_and_gate(dtype: torch.dtype) -> None:
    tol, gen = TOLS[dtype], torch.Generator(device=DEV).manual_seed(41)
    # 2 * 19 * 5 = 190 rows (not divisible by 4, 8, or 16) exercises ragged final tiles on every ROWS={16,8,4} path.
    sc_dtypes = (torch.float32,) if dtype == torch.float32 else (dtype, torch.float32)
    for head_dim in (16, 48, 80, 128):
        x = torch.randn(2, 19, 5, head_dim, device=DEV, dtype=dtype, generator=gen) * 3.0
        x[:, :9] = x[:, :9] * (0.15 / math.sqrt(head_dim))  # half strictly below, half strictly above threshold
        dout = torch.randn(2, 19, 5, head_dim, device=DEV, dtype=dtype, generator=gen)
        pos_b1 = torch.cat([torch.arange(9, device=DEV), torch.arange(10, device=DEV)]).unsqueeze(0)
        pos_b2 = torch.stack(
            [torch.arange(19, device=DEV), torch.cat([torch.arange(7, device=DEV), torch.arange(12, device=DEV)])]
        )
        threshold = 2.0
        raw_norms = x.float().norm(dim=-1)
        assert bool((raw_norms < threshold).any() and (raw_norms > threshold).any())

        _check_fp64(lambda fx: fused_head_l2_clip(fx, threshold), lambda rx: _ref_l2_clip(rx, threshold), (x,), dout, tol, f"l2 D={head_dim}")  # fmt: skip
        for sc_dtype in sc_dtypes:
            sc = torch.randn(5, head_dim, device=DEV, dtype=sc_dtype, generator=gen) * 0.25 + 1.0
            scaled_norms = (x.float() * sc.float()[None, None, :, :]).norm(dim=-1)
            assert bool((scaled_norms < threshold).any() and (scaled_norms > threshold).any())
            for pos, train_sc in itertools.product((None, pos_b1, pos_b2), (True, False)):
                _check_fp64(
                    lambda fx, fsc: fused_head_l2_clip(fx, threshold, scale=fsc, position_ids=pos, log_alpha=0.15, log_n_floor=4.0),
                    lambda rx, rsc: _ref_l2_clip(rx, threshold, scale=rsc, pos=pos, log_alpha=0.15, log_n_floor=4.0),
                    (x, sc), dout, tol, f"scaled_l2 D={head_dim} {sc_dtype}", () if train_sc else (1,),
                )  # fmt: skip
        _check_fp64(lambda fx: fused_unweighted_rmsnorm(fx, 1e-6), _ref_rmsnorm, (x,), dout, tol, f"rmsnorm D={head_dim}")  # fmt: skip

    for width in (300, 2304):
        x = torch.randn(2, 19, width, device=DEV, dtype=dtype, generator=gen)
        g = torch.randn(2, 19, width, device=DEV, dtype=dtype, generator=gen)
        dout = torch.randn(2, 19, width, device=DEV, dtype=dtype, generator=gen)
        _check_fp64(fused_sigmoid_mul, lambda rx, rg: rx * torch.sigmoid(rg), (x, g), dout, tol, f"sigmul W={width}")


def check_norms_no_midrun_recompile() -> None:
    """Trained vs frozen ``scale`` and varying head/token counts reuse one L2-clip binary."""
    kernels = (inkling2_norms._head_l2_clip_fwd_kernel, inkling2_norms._head_l2_clip_bwd_kernel)
    _clear_caches(kernels)
    x = torch.randn(1, 16, 8, 128, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    sc = torch.ones(8, 128, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    pos = torch.arange(16, device=DEV, dtype=torch.int64).unsqueeze(0)
    fused_head_l2_clip(x, 2.0, scale=sc, position_ids=pos, log_alpha=0.1, log_n_floor=4.0).sum().backward()
    warm = _compiled_binaries(kernels)
    assert warm == 2
    for heads, seq_len, train_sc in ((24, 37, False), (2, 1, True), (16, 64, False)):
        x2 = torch.randn(2, seq_len, heads, 128, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        sc2 = torch.ones(heads, 128, device=DEV, dtype=torch.bfloat16, requires_grad=train_sc)
        pos2 = torch.arange(seq_len, device=DEV, dtype=torch.int64).unsqueeze(0).expand(2, -1)
        fused_head_l2_clip(x2, 2.0, scale=sc2, position_ids=pos2, log_alpha=0.1, log_n_floor=4.0).sum().backward()
    assert _compiled_binaries(kernels) == warm, f"{_compiled_binaries(kernels) - warm} L2-clip binaries compiled"


def check_gradient_chunk_seams() -> None:
    """Exercise the 4096-row gradient reduction seams in ``d_query``, conv ``dw``/``dsw``, and L2-clip ``d_scale``."""
    seq_len, gen, tol = 4100, torch.Generator(device=DEV).manual_seed(61), TOLS[torch.float32]
    blk = torch.randn(1, seq_len, 2, 64, device=DEV, generator=gen)
    part = torch.randn(1, seq_len, 64, device=DEV, generator=gen)
    q = torch.randn(3, 64, device=DEV, generator=gen)
    dout = torch.randn(1, seq_len, 3, 64, device=DEV, generator=gen)
    _check_fp64(lambda b, p, qq: fused_attention_residual(b, p, qq, 1e-6), _ref_attention_residual, (blk, part, q), dout, tol, "seam dq", (0, 1))  # fmt: skip

    x = torch.randn(1, seq_len, 64, device=DEV, generator=gen)
    w = torch.randn(64, 4, device=DEV, generator=gen) * 0.5
    dy = torch.randn(1, seq_len, 64, device=DEV, generator=gen)
    mask = torch.ones(1, seq_len, device=DEV, dtype=torch.int64)
    mask[0, :11] = 0
    pos = torch.cat([torch.arange(2050, device=DEV), torch.arange(seq_len - 2050, device=DEV)])
    inv_s, inv_d = 1.0 / math.sqrt(5), 1.0 / math.sqrt(9)
    _check_fp64(lambda fx, fw: fused_short_conv(fx, fw, mask, pos, inv_s), lambda rx, rw: _ref_short_conv(rx, rw, mask.double(), pos, inv_s), (x, w), dy, tol, "seam sconv", (0,))  # fmt: skip

    sw = torch.randn(4, 64, device=DEV, generator=gen) * 0.5
    dw = torch.randn(1, seq_len, 2, 4, device=DEV, generator=gen) * 0.5
    _check_fp64(lambda fx, fsw, fdw: fused_dynamic_short_conv(fx, fsw, fdw, mask, pos, inv_d), lambda rx, rsw, rdw: _ref_short_conv(rx, rsw, mask.double(), pos, inv_d, dw=rdw), (x, sw, dw), dy, tol, "seam dconv", (0, 2))  # fmt: skip

    xh = torch.randn(1, seq_len, 2, 32, device=DEV, generator=gen) * 3.0
    xh[:, :2048] = xh[:, :2048] * 0.02
    sc = torch.randn(2, 32, device=DEV, generator=gen) * 0.25 + 1.0
    dyh = torch.randn(1, seq_len, 2, 32, device=DEV, generator=gen)
    _check_fp64(lambda fx, fsc: fused_head_l2_clip(fx, 2.0, scale=fsc, position_ids=pos.unsqueeze(0), log_alpha=0.15, log_n_floor=4.0), lambda rx, rsc: _ref_l2_clip(rx, 2.0, scale=rsc, pos=pos.unsqueeze(0), log_alpha=0.15, log_n_floor=4.0), (xh, sc), dyh, tol, "seam l2", (0,))  # fmt: skip


def _expected_family_kernels(family: str) -> tuple:
    base = (*_RES_KERNELS[:2], *_CONV_KERNELS, *_NORM_KERNELS)
    return (*base, *_RES_KERNELS[2:]) if family == "inkling2_loop_text" else base


def check_finalizing_warms_all_inkling2_kernels(
    family: str, *, fp32_masters: bool = False, host_resident: bool = False
) -> None:
    """After ``finalize_loaded_model`` (on device or host), no packed, padded, no-grad or LoRA-style step compiles."""
    torch.manual_seed(0)
    model_dtype = torch.float32 if fp32_masters else torch.bfloat16
    model = tiny_family_model(TINY_MOE_FAMILIES[family]).to("cpu" if host_resident else DEV, dtype=model_dtype)
    if fp32_masters:
        model.config.dtype = torch.bfloat16
    excite_messages(model)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX

    expected = _expected_family_kernels(family)
    _clear_caches(_ALL_KERNELS)
    assert _compiled_binaries(_ALL_KERNELS) == 0
    finalize_loaded_model(model)
    if host_resident:
        model = model.to(DEV)
    device = torch.cuda.current_device()
    before_keys = {k.__name__: set(k.device_caches[device][0]) for k in _ALL_KERNELS}
    missing_warm = [k.__name__ for k in expected if not before_keys[k.__name__]]
    assert not missing_warm, f"{family}: finalize_loaded_model missed kernels {missing_warm}"

    gen = torch.Generator(device=DEV).manual_seed(51)
    padded_ids = torch.randint(3, model.config.vocab_size, (2, 48), device=DEV, generator=gen)
    attn_mask = torch.ones_like(padded_ids)
    attn_mask[1, :7] = 0
    docs = (15, 22, 11)
    packed_ids = torch.randint(3, model.config.vocab_size, (1, sum(docs)), device=DEV, generator=gen)
    pos_ids = torch.cat([torch.arange(n, device=DEV) for n in docs]).unsqueeze(0)
    batches = (
        {"input_ids": padded_ids, "attention_mask": attn_mask},
        {"input_ids": packed_ids, "position_ids": pos_ids},
    )

    for lora_only in (False, True):
        for name, param in model.named_parameters():
            param.requires_grad_(not lora_only or name.endswith("o_proj.linear.weight"))
        for batch in batches:
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=fp32_masters):
                out = model(use_cache=False, **batch).logits
                out.float().square().mean().backward()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=fp32_masters):
                model(use_cache=False, **batch)

    new = {k.__name__: set(k.device_caches[device][0]) - before_keys[k.__name__] for k in _ALL_KERNELS}
    assert not any(new.values()), f"{family}: compiled after finalize_loaded_model: {new}"


def check_aligned_lm_head() -> None:
    """The 16-aligned split GEMM on an unaligned CUDA ``lm_head`` matches ``F.linear`` without touching ``weight``."""
    gen = torch.Generator(device=DEV).manual_seed(73)
    for dtype in (torch.bfloat16, torch.float16):
        tol = 1.5e-2
        cases = (
            ((1, 1, 128), 502),
            ((2, 17, 128), 502),
            ((2, 1030, 128), 502),  # 2060 rows > _BWD_CHUNK_ROWS (2048)
            ((0, 128), 502),
            ((1, 32, 128), 200058),  # Inkling 2's exact unpadded vocab
        )
        for x_shape, vocab in cases:
            v_align = (vocab // 16) * 16
            v_pad = v_align + 16
            for train_w in (False, True):
                linear = nn.Linear(x_shape[-1], vocab, bias=False, device=DEV, dtype=dtype)
                with torch.no_grad():
                    linear.weight.normal_(std=0.05, generator=gen)
                linear.weight.requires_grad_(train_w)
                orig_ptr = linear.weight.data_ptr()

                assert install_aligned_lm_head_forward(linear)
                assert install_aligned_lm_head_forward(linear)  # idempotent
                assert type(linear).forward is nn.Linear.forward
                assert linear.weight.shape == (vocab, x_shape[-1])
                assert linear.weight.data_ptr() == orig_ptr

                x = torch.randn(x_shape, device=DEV, dtype=dtype, generator=gen)
                dout = torch.randn((*x_shape[:-1], vocab), device=DEV, dtype=dtype, generator=gen)

                rx = x.clone().requires_grad_()
                rw = linear.weight.detach().clone().requires_grad_(train_w)
                r_out = F.linear(rx, rw)
                r_out.backward(dout)

                fx = x.clone().requires_grad_()
                linear.zero_grad(set_to_none=True)
                f_out = linear(fx)
                assert type(f_out.grad_fn).__name__ == "_AlignedLinearBackward"
                if x.numel() > 0 and f_out.ndim >= 2:
                    assert f_out.stride(-2) == v_pad
                f_out.backward(dout)

                assert f_out.shape == r_out.shape and f_out.dtype == dtype
                if x.numel() > 0:
                    assert fro_rel_err(f_out, r_out) < tol, f"out {x_shape} V={vocab} {dtype}"
                    assert fro_rel_err(f_out[..., v_align:], r_out[..., v_align:]) < tol, (
                        f"tail out {x_shape} V={vocab} {dtype}"
                    )
                    assert fro_rel_err(fx.grad, rx.grad) < tol, f"dx {x_shape} V={vocab} {dtype}"
                if train_w:
                    assert linear.weight.grad is not None
                    if x.numel() > 0:
                        assert fro_rel_err(linear.weight.grad, rw.grad) < tol, f"dw {x_shape} V={vocab} {dtype}"
                        assert fro_rel_err(linear.weight.grad[v_align:], rw.grad[v_align:]) < tol, (
                            f"tail dw {x_shape} V={vocab} {dtype}"
                        )
                else:
                    assert linear.weight.grad is None

    # Base-tensor output accepts in-place ops under autograd (matching nn.Linear).
    linear = nn.Linear(128, 502, bias=False, device=DEV, dtype=torch.bfloat16)
    linear.weight.requires_grad_(False)
    assert install_aligned_lm_head_forward(linear)
    x_ip = torch.randn(2, 13, 128, device=DEV, dtype=torch.bfloat16, generator=gen)
    dout_ip = torch.randn(2, 13, 502, device=DEV, dtype=torch.bfloat16, generator=gen)
    rx_ip = x_ip.clone().requires_grad_()
    (F.linear(rx_ip, linear.weight.detach()) / 2.0).backward(dout_ip)
    fx_ip = x_ip.clone().requires_grad_()
    f_ip = linear(fx_ip)
    assert f_ip._base is None and type(f_ip.grad_fn).__name__ == "_AlignedLinearBackward"
    f_ip.div_(2.0)
    f_ip.backward(dout_ip)
    assert fro_rel_err(fx_ip.grad, rx_ip.grad) < 1e-2

    # Autocast fp32 input + bf16 weight (HF Trainer bf16 path).
    x_fp32 = torch.randn(2, 13, 128, device=DEV, dtype=torch.float32, generator=gen)
    dout = torch.randn(2, 13, 502, device=DEV, dtype=torch.bfloat16, generator=gen)
    rx = x_fp32.clone().requires_grad_()
    fx = x_fp32.clone().requires_grad_()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        r_out = F.linear(rx, linear.weight.detach())
        f_out = linear(fx)
    assert type(f_out.grad_fn).__name__ == "_AlignedLinearBackward" and f_out.stride(-2) == 512
    r_out.backward(dout)
    f_out.backward(dout)
    assert f_out.dtype == torch.bfloat16 and fro_rel_err(f_out, r_out) < 1e-2
    assert fx.grad.dtype == torch.float32 and fro_rel_err(fx.grad, rx.grad) < 1e-2

    # Refusal guards: aligned vocab, bias, CPU, fp32, or nn.Linear subclass stay untouched.
    class _SubLinear(nn.Linear):
        pass

    assert not install_aligned_lm_head_forward(nn.Linear(128, 512, bias=False, device=DEV, dtype=torch.bfloat16))
    assert not install_aligned_lm_head_forward(nn.Linear(128, 502, bias=True, device=DEV, dtype=torch.bfloat16))
    assert not install_aligned_lm_head_forward(nn.Linear(128, 502, bias=False, device="cpu", dtype=torch.bfloat16))
    assert not install_aligned_lm_head_forward(nn.Linear(128, 502, bias=False, device=DEV, dtype=torch.float32))
    assert not install_aligned_lm_head_forward(_SubLinear(128, 502, bias=False, device=DEV, dtype=torch.bfloat16))

    # Process-wide warm_inkling2_kernels must not arm a non-Inkling model's unaligned head.
    other = nn.Module()
    other.lm_head = nn.Linear(128, 502, bias=False, device=DEV, dtype=torch.bfloat16)
    other.get_output_embeddings = lambda: other.lm_head
    warm_inkling2_kernels(other)
    assert not getattr(other.lm_head.forward, "_halo_aligned_lm_head", False)


def check_fused_softcap_ce() -> None:
    """Fused softcap CE against fp64 ``ForCausalLMLoss``, its fp16 routing, warm-up, and wiring in every head class."""
    gen = torch.Generator(device=DEV).manual_seed(89)
    dtype = torch.bfloat16
    grad_tol = 1e-2
    # bf16 loss tolerances absorb one cuBLAS 1-ulp target-logit flip at small n_sup (single_rounding pins 1e-5).
    small_loss_tol = 1e-4
    large_vocab_loss_tol = 5e-5
    sat_loss_tol = 3e-4
    cases = (
        ((2, 17, 128), 502, 5, 30.0),
        ((2, 17, 128), 502, None, 30.0),  # Single-chunk trainable dW (out= GEMM path)
        ((2, 17, 128), 512, 5, None),
        ((1, 40, 128), 200058, 16, 30.0),  # Inkling 2's exact unpadded vocab across chunk seams
    )
    for x_shape, vocab, chunk_rows, softcap in cases:
        for train_w in (False, True):
            for num_items in (None, torch.tensor(19, device=DEV)):
                x = torch.randn(x_shape, device=DEV, dtype=dtype, generator=gen) * 0.5
                w = torch.randn((vocab, x_shape[-1]), device=DEV, dtype=dtype, generator=gen) * 0.1
                labels = torch.randint(0, vocab, x_shape[:-1], device=DEV, generator=gen)
                labels[..., : labels.shape[-1] // 2] = -100

                # fp64 reference: bf16 GEMM backward drifts ~1.6e-2 on SM103, past the kernel's ~2e-3 error.
                ex = x.double().clone().requires_grad_(True)
                ew = w.double().clone().requires_grad_(train_w)
                logits = F.linear(ex, ew)
                if softcap is not None:
                    logits = torch.tanh(logits / softcap) * softcap
                r_loss = ForCausalLMLoss(logits, labels, vocab_size=vocab, num_items_in_batch=num_items)
                (r_loss * 2.0).backward()

                fx = x.clone().requires_grad_(True)
                fw = w.clone().requires_grad_(train_w)
                f_loss, f_acc = fused_softcap_cross_entropy(
                    fx, fw, labels, softcap=softcap, num_items_in_batch=num_items, chunk_rows=chunk_rows
                )
                (f_loss * 2.0).backward()

                loss_tol = large_vocab_loss_tol if vocab == 200058 else small_loss_tol
                assert abs(f_loss.item() - r_loss.item()) / max(abs(r_loss.item()), 1e-6) < loss_tol
                assert fro_rel_err(fx.grad, ex.grad) < grad_tol
                shift_l = F.pad(labels, (0, 1), value=-100)[..., 1:]
                mask = shift_l != -100
                want_acc = ((logits.argmax(dim=-1) == shift_l) & mask).sum().float() / mask.sum().float()
                assert f_acc is not None and abs(f_acc.item() - want_acc.item()) < 1e-6
                if train_w:
                    assert fw.grad is not None and fro_rel_err(fw.grad, ew.grad) < grad_tol
                else:
                    assert fw.grad is None

    # fp16 heads route to _AlignedLinear (never fused CE) so GradScaler 65536 never underflows subnormal gradients.
    x_fp16 = torch.randn((1, 2049, 128), device=DEV, dtype=torch.float16, generator=gen) * 0.5
    w_fp16 = torch.randn((2010, 128), device=DEV, dtype=torch.float16, generator=gen) * 0.1
    y_fp16 = torch.randint(0, 2010, (1, 2049), device=DEV, generator=gen)
    assert not supports_fused_softcap_ce(x_fp16, w_fp16)
    aligned_fp16 = nn.Linear(128, 2010, bias=False, device=DEV, dtype=torch.float16)
    aligned_fp16.weight.data.copy_(w_fp16)
    aligned_fp16.weight.requires_grad_(False)
    assert install_aligned_lm_head_forward(aligned_fp16)
    ax_fp16 = x_fp16.clone().requires_grad_(True)
    (
        ForCausalLMLoss(torch.tanh(aligned_fp16(ax_fp16).float() / 30.0) * 30.0, y_fp16, vocab_size=2010) * 65536.0
    ).backward()
    rx_fp16 = x_fp16.double().requires_grad_(True)
    (
        ForCausalLMLoss(torch.tanh(F.linear(rx_fp16, w_fp16.double()) / 30.0) * 30.0, y_fp16, vocab_size=2010)
        * 65536.0
    ).backward()
    assert fro_rel_err(ax_fp16.grad, rx_fp16.grad) < 1e-3, (
        f"fp16 GradScaler 65536 dX error: {fro_rel_err(ax_fp16.grad, rx_fp16.grad):.3e}"
    )

    # Saturated softcap (|raw| > 90) parity on GPU.
    x_sat = torch.randn((1, 16, 128), device=DEV, dtype=torch.bfloat16, generator=gen) * 8.0
    w_sat = torch.randn((502, 128), device=DEV, dtype=torch.bfloat16, generator=gen) * 2.0
    y_sat = torch.randint(0, 502, (1, 16), device=DEV, generator=gen)
    assert F.linear(x_sat, w_sat).float().abs().max().item() > 90.0
    rx_sat = x_sat.clone().requires_grad_(True)
    r_sat_loss = ForCausalLMLoss(torch.tanh(F.linear(rx_sat, w_sat).double() / 30.0) * 30.0, y_sat, vocab_size=502)
    r_sat_loss.backward()
    fx_sat = x_sat.clone().requires_grad_(True)
    f_sat_loss, _ = fused_softcap_cross_entropy(fx_sat, w_sat, y_sat, softcap=30.0)
    f_sat_loss.backward()
    assert abs(f_sat_loss.item() - r_sat_loss.item()) / r_sat_loss.item() < sat_loss_tol
    assert fro_rel_err(fx_sat.grad, rx_sat.grad) < 1e-2

    # Warm-up skips fp16 and at Inkling 2's exact V=200058 bf16 compiles 2 binaries and 0 new mid-run.
    ce_kernels = (inkling2_lm_head._softcap_ce_fwd_bwd_kernel,)
    _clear_caches(ce_kernels)
    warm_softcap_ce_kernels(torch.device(DEV), torch.float16, 200058, 128, True)
    assert _compiled_binaries(ce_kernels) == 0, "fp16 unexpectedly compiled fused CE binaries"
    warm_softcap_ce_kernels(torch.device(DEV), torch.bfloat16, 200058, 128, True)
    warm_200k = _compiled_binaries(ce_kernels)
    assert warm_200k == 2, f"expected 2 warmed binaries at V=200058, got {warm_200k}"
    x_200k = torch.randn((1, 16, 128), device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=True)
    w_200k = torch.randn((200058, 128), device=DEV, dtype=torch.bfloat16, generator=gen) * 0.05
    y_200k = torch.randint(0, 200058, (1, 16), device=DEV, generator=gen)
    fused_softcap_cross_entropy(x_200k, w_200k, y_200k, softcap=30.0)[0].backward()
    with torch.no_grad():
        fused_softcap_cross_entropy(x_200k.detach(), w_200k, y_200k, softcap=30.0)
    assert _compiled_binaries(ce_kernels) == warm_200k, "mid-run CE compile at V=200058"

    # Each head class warms its train and eval binaries at load, fuses a step through the CUDA gates, runs an unfused
    # one through _AlignedLinear, and compiles nothing mid-run. The wiring itself is pinned on CPU.
    ids = torch.randint(0, 502, (2, 16), device=DEV, generator=gen)
    labels = ids.clone()
    labels[:, :6] = -100
    for key in ("inkling2_text", "inkling2", "inkling2_loop_text", "inkling2_loop"):
        lm = tiny_family_model({**TINY_MOE_FAMILIES, **TINY_MOE_VLM_FAMILIES}[key], overrides={"vocab_size": 502})
        lm.config._attn_implementation = "eager"
        lm = lm.to(DEV, dtype=torch.bfloat16).train()
        lm.lm_head.weight.requires_grad_(False)
        set_config_field_run_scoped(lm.config, LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": True})
        _clear_caches(ce_kernels)
        finalize_loaded_model(lm)
        warmed = _compiled_binaries(ce_kernels)
        assert warmed == 2, f"{key}: expected train+eval CE binaries, got {warmed}"

        fused = lm(input_ids=ids, labels=labels, use_cache=False)
        fused.loss.backward()
        unfused = lm(input_ids=ids, labels=labels, use_cache=False, skip_logits=False)
        assert getattr(lm.lm_head.forward, "_halo_aligned_lm_head", False), key
        assert any(type(n).__name__ == "_AlignedLinearBackward" for n in autograd_nodes(unfused.logits)), key
        unfused.loss.backward()
        assert fused.logits is None, key
        assert abs(fused.loss.item() - unfused.loss.item()) < small_loss_tol * unfused.loss.item(), key

        with torch.no_grad():
            eval_out = lm.eval()(input_ids=ids, labels=labels, use_cache=False, skip_logits=True)
            eval_ref = lm(input_ids=ids, labels=labels, use_cache=False, skip_logits=False)
        assert eval_out.logits is None, key
        assert abs(eval_out.loss.item() - eval_ref.loss.item()) < small_loss_tol * eval_ref.loss.item(), key
        assert _compiled_binaries(ce_kernels) == warmed, f"{key} recompiled CE kernel mid-run"


def check_fused_softcap_ce_single_rounding() -> None:
    """Single-rounding ``dX`` gate at non-power-of-two ``n_sup=1000`` against the aligned head path."""
    gen = torch.Generator(device=DEV).manual_seed(97)
    x_sr = torch.randn((1, 1001, 512), device=DEV, dtype=torch.bfloat16, generator=gen) * 0.5
    w_sr = torch.randn((2010, 512), device=DEV, dtype=torch.bfloat16, generator=gen) * 0.1
    y_sr = torch.randint(0, 2010, (1, 1001), device=DEV, generator=gen)
    aligned_ref = nn.Linear(512, 2010, bias=False, device=DEV, dtype=torch.bfloat16)
    aligned_ref.weight.data.copy_(w_sr)
    aligned_ref.weight.requires_grad_(False)
    install_aligned_lm_head_forward(aligned_ref)
    rx_sr = x_sr.clone().requires_grad_(True)
    r_sr_loss = ForCausalLMLoss(torch.tanh(aligned_ref(rx_sr).float() / 30.0) * 30.0, y_sr, vocab_size=2010)
    r_sr_loss.backward()
    fx_sr = x_sr.clone().requires_grad_(True)
    f_sr_loss, _ = fused_softcap_cross_entropy(fx_sr, w_sr, y_sr, softcap=30.0)
    f_sr_loss.backward()
    assert abs(f_sr_loss.item() - r_sr_loss.item()) / max(abs(r_sr_loss.item()), 1e-6) < 1e-5
    assert fro_rel_err(fx_sr.grad, rx_sr.grad) < 1e-4, (
        f"dX double-rounding regression: {fro_rel_err(fx_sr.grad, rx_sr.grad):.3e}"
    )
    diff_frac = (fx_sr.grad != rx_sr.grad).float().mean().item()
    assert diff_frac < 0.005, f"too many bf16 dX elements differ from aligned base: {diff_frac:.3%}"


def check_short_seq_and_batched_conv_smokes() -> None:
    """Robustness smokes: (a) seq 1, 2, 3, 7, 15 through full Inkling2LoopForCausalLM fwd+bwd with 0 mid-run compiles,
    and (b) unpacked batch > 1 ((2, 7) and (3, 17)) on fused_short_conv and fused_dynamic_short_conv vs fp64."""
    gen = torch.Generator(device=DEV).manual_seed(909)
    tol = TOLS[torch.bfloat16]
    inv_s = 1.0 / math.sqrt(5)
    for batch, seq_len in ((2, 7), (3, 17)):
        x = torch.randn(batch, seq_len, 128, device=DEV, dtype=torch.bfloat16, generator=gen)
        w = torch.randn(128, 4, device=DEV, dtype=torch.bfloat16, generator=gen) * 0.5
        sw = torch.randn(4, 128, device=DEV, dtype=torch.bfloat16, generator=gen) * 0.5
        dw = torch.randn(batch, seq_len, 2, 4, device=DEV, dtype=torch.bfloat16, generator=gen) * 0.5
        dy = torch.randn(batch, seq_len, 128, device=DEV, dtype=torch.bfloat16, generator=gen)
        mask = torch.ones(batch, seq_len, device=DEV, dtype=torch.int64)
        mask[0, :2] = 0
        for m in (None, mask):
            rm = m.double() if m is not None else None
            tag = f"B={batch} S={seq_len} mask={m is not None}"
            _check_fp64(
                lambda fx, fw, m=m: fused_short_conv(fx, fw, m, None, inv_s),
                lambda rx, rw, rm=rm: _ref_short_conv(rx, rw, rm, None, inv_s),
                (x, w),
                dy,
                tol,
                f"sconv {tag}",
            )
            _check_fp64(
                lambda fx, fsw, fdw, m=m: fused_dynamic_short_conv(fx, fsw, fdw, m, None, inv_s),
                lambda rx, rsw, rdw, rm=rm: _ref_short_conv(rx, rsw, rm, None, inv_s, dw=rdw),
                (x, sw, dw),
                dy,
                tol,
                f"dconv {tag}",
            )

    torch.manual_seed(77)
    ref32 = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV, dtype=torch.float32).train()
    excite_messages(ref32)
    # Pin every token to experts 6 and 7 via a spaced router bias so 1-ULP bf16 rounding cannot flip discrete top-k
    # expert assignments between the fused and eager models.
    with torch.no_grad():
        for mod in ref32.modules():
            bias = getattr(mod, "e_score_correction_bias", None)
            if isinstance(bias, torch.Tensor):
                bias.copy_(torch.linspace(-2.0, 2.0, bias.numel(), device=bias.device, dtype=bias.dtype))
    ref32.config._attn_implementation = "eager"
    ref32.lm_head.weight.requires_grad_(False)
    ref_bf16 = copy.deepcopy(ref32).to(dtype=torch.bfloat16)
    model = copy.deepcopy(ref32).to(dtype=torch.bfloat16)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    set_config_field_run_scoped(model.config, LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": True})
    finalize_loaded_model(model)
    warm = _compiled_binaries(_ALL_KERNELS)

    # (a) Short seqs (1, 2, 3, 7, 15) + right-padded B=2 S=15 with partial -100 labels: loss & grads vs fp32 eager ref.
    cases = [
        (f"seq={s}", torch.randint(3, model.config.vocab_size, (1, s), device=DEV), None, None)
        for s in (1, 2, 3, 7, 15)
    ]
    ids_b2 = torch.randint(3, model.config.vocab_size, (2, 15), device=DEV)
    mask_b2 = torch.ones((2, 15), device=DEV, dtype=torch.long)
    mask_b2[0, 11:] = 0
    mask_b2[1, 8:] = 0
    labels_b2 = ids_b2.masked_fill(mask_b2 == 0, -100)
    labels_b2[0, :3] = -100
    cases.append(("b2_rpad_partial_ignore", ids_b2, mask_b2, labels_b2))

    fused_hooks = (
        ("relative_sink_attention", inkling2_relative_flex, "relative_sink_attention"),
        ("fused_attention_residual", inkling2_family, "fused_attention_residual"),
        ("fused_dual_rmsnorm_cat", inkling2_family, "fused_dual_rmsnorm_cat"),
        ("fused_message_mix_rmsnorm", inkling2_family, "fused_message_mix_rmsnorm"),
        ("fused_short_conv", inkling2_family, "fused_short_conv"),
        ("fused_dynamic_short_conv", inkling2_family, "fused_dynamic_short_conv"),
        ("fused_head_l2_clip", inkling2_family, "fused_head_l2_clip"),
        ("fused_unweighted_rmsnorm", inkling2_family, "fused_unweighted_rmsnorm"),
        ("fused_sigmoid_mul", inkling2_family, "fused_sigmoid_mul"),
        ("fused_softcap_cross_entropy", inkling2_family, "fused_softcap_cross_entropy"),
    )

    def _run_counting_fused(fn):
        with contextlib.ExitStack() as stack:
            mocks = {
                key: stack.enter_context(patch.object(mod, attr, wraps=getattr(mod, attr)))
                for key, mod, attr in fused_hooks
            }
            res = fn()
        return res, {key: mock.call_count for key, mock in mocks.items()}

    def _grad_vec(mod: nn.Module) -> torch.Tensor:
        return torch.cat(
            [
                (p.grad.detach().float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)).reshape(
                    -1
                )
                for p in mod.parameters()
                if p.requires_grad
            ]
        )

    def _check_per_param_grads(tag: str) -> tuple[str, float, float]:
        max_rg_norm = max(
            (
                p.grad.detach().float().norm().item()
                for p in ref32.parameters()
                if p.requires_grad and p.grad is not None
            ),
            default=0.0,
        )
        worst_name, worst_fg, worst_eg = "", 0.0, 0.0
        for (name, pf), (_, pe), (_, pr) in zip(
            model.named_parameters(), ref_bf16.named_parameters(), ref32.named_parameters(), strict=True
        ):
            if not pf.requires_grad:
                continue
            rg = pr.grad.detach().float() if pr.grad is not None else torch.zeros_like(pr, dtype=torch.float32)
            fg_t = pf.grad.detach().float() if pf.grad is not None else torch.zeros_like(pf, dtype=torch.float32)
            eg_t = pe.grad.detach().float() if pe.grad is not None else torch.zeros_like(pe, dtype=torch.float32)
            rg_norm = rg.norm().item()
            if rg_norm == 0.0:
                assert fg_t.abs().max().item() <= max(2.0 * eg_t.abs().max().item(), 1e-6), (
                    f"{tag} param {name}: non-zero grad against zero ref"
                )
                continue
            if rg_norm >= 5e-2 * max_rg_norm:
                fp = fro_rel_err(fg_t, rg)
                ep = fro_rel_err(eg_t, rg)
                assert fp <= max(2.0 * ep, 3e-2), f"{tag} param {name}: fused={fp:.4e} eager={ep:.4e}"
                if fp > worst_fg:
                    worst_name, worst_fg, worst_eg = name, fp, ep
            else:
                f_abs = (fg_t - rg).norm().item()
                e_abs = (eg_t - rg).norm().item()
                assert f_abs <= max(2.0 * e_abs, 3e-2 * rg_norm, 3e-3 * max_rg_norm), (
                    f"{tag} small-grad param {name} (norm={rg_norm:.2e}/{max_rg_norm:.2e}): "
                    f"fused_abs={f_abs:.4e} eager_abs={e_abs:.4e}"
                )
        return worst_name, worst_fg, worst_eg

    for tag, ids, attn_mask, labels in cases:
        lbl = ids if labels is None else labels
        has_supervised = int((lbl[:, 1:] != -100).sum().item()) > 0
        kw = {"use_cache": False} if attn_mask is None else {"attention_mask": attn_mask, "use_cache": False}
        for mod in (ref32, ref_bf16, model):
            mod.zero_grad(set_to_none=True)
        out, fused_counts = _run_counting_fused(lambda lbl=lbl, kw=kw: model(input_ids=ids, labels=lbl, **kw))
        missing_calls = [k for k, v in fused_counts.items() if v == 0]
        assert not missing_calls, f"{tag}: fused entry points did not run: {missing_calls}"
        assert out.logits is None and out.loss is not None and torch.isfinite(out.loss), (
            f"{tag}: unexpected fused CE output {out.loss}"
        )
        out.loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None), f"{tag}: bad grads"
        if not has_supervised:
            assert out.loss.item() == 0.0 and torch.equal(_grad_vec(model), torch.zeros_like(_grad_vec(model))), (
                f"{tag}: expected zero loss and grads when zero shifted targets are supervised"
            )
        else:
            with patch.object(inkling2_family, "_is_fused_cuda", lambda *_args: False):
                r32_out, r32_counts = _run_counting_fused(
                    lambda lbl=lbl, kw=kw: ref32(input_ids=ids, labels=lbl, **kw)
                )
                assert not any(r32_counts.values()), f"{tag}: ref32 hit fused path: {r32_counts}"
                r32_out.loss.backward()
                rbf_out, rbf_counts = _run_counting_fused(
                    lambda lbl=lbl, kw=kw: ref_bf16(input_ids=ids, labels=lbl, **kw)
                )
                assert not any(rbf_counts.values()), f"{tag}: ref_bf16 hit fused path: {rbf_counts}"
                rbf_out.loss.backward()
            r32_loss = r32_out.loss.item()
            fl = abs(out.loss.item() - r32_loss) / abs(r32_loss)
            el = abs(rbf_out.loss.item() - r32_loss) / abs(r32_loss)
            fg = fro_rel_err(_grad_vec(model), _grad_vec(ref32))
            eg = fro_rel_err(_grad_vec(ref_bf16), _grad_vec(ref32))
            w_name, w_fg, w_eg = _check_per_param_grads(tag)
            print(
                f"inkling_smoke {tag}: fl={fl:.4e} el={el:.4e} fg={fg:.4e} eg={eg:.4e} "
                f"max_param_fg={w_fg:.4e} (eg={w_eg:.4e}, {w_name})",
                flush=True,
            )
            assert fl <= max(2.0 * el, 1e-3), f"{tag}: loss fused={fl:.4e} eager={el:.4e}"
            assert fg <= max(2.0 * eg, 3e-2), f"{tag}: grad fused={fg:.4e} eager={eg:.4e}"
        if ids.shape == (1, 1):
            for mod in (ref32, ref_bf16, model):
                mod.zero_grad(set_to_none=True)
            with patch.object(inkling2_family, "_is_fused_cuda", lambda *_args: False):
                r32_1, r32_1_counts = _run_counting_fused(lambda: ref32(input_ids=ids, use_cache=False))
                assert not any(r32_1_counts.values()), f"seq=1_logits: ref32 hit fused path: {r32_1_counts}"
                r32_1.logits.float().square().mean().backward()
                rbf_1, rbf_1_counts = _run_counting_fused(lambda: ref_bf16(input_ids=ids, use_cache=False))
                assert not any(rbf_1_counts.values()), f"seq=1_logits: ref_bf16 hit fused path: {rbf_1_counts}"
                rbf_1.logits.float().square().mean().backward()
            out1, out1_counts = _run_counting_fused(lambda: model(input_ids=ids, use_cache=False))
            assert out1_counts["fused_softcap_cross_entropy"] == 0, f"seq=1_logits ran CE: {out1_counts}"
            missing_1 = [k for k, v in out1_counts.items() if k != "fused_softcap_cross_entropy" and v == 0]
            assert not missing_1, f"seq=1_logits: fused entry points did not run: {missing_1}"
            assert torch.isfinite(out1.logits).all()
            out1.logits.float().square().mean().backward()
            fl1 = fro_rel_err(out1.logits, r32_1.logits)
            el1 = fro_rel_err(rbf_1.logits, r32_1.logits)
            fg1 = fro_rel_err(_grad_vec(model), _grad_vec(ref32))
            eg1 = fro_rel_err(_grad_vec(ref_bf16), _grad_vec(ref32))
            w1_name, w1_fg, w1_eg = _check_per_param_grads("seq=1_logits")
            print(
                f"inkling_smoke seq=1_logits: fl={fl1:.4e} el={el1:.4e} fg={fg1:.4e} eg={eg1:.4e} "
                f"max_param_fg={w1_fg:.4e} (eg={w1_eg:.4e}, {w1_name})",
                flush=True,
            )
            assert fl1 <= max(2.0 * el1, 1e-3), f"seq=1 logits: fused={fl1:.4e} eager={el1:.4e}"
            assert fg1 <= max(2.0 * eg1, 3e-2), f"seq=1 grads: fused={fg1:.4e} eager={eg1:.4e}"
    assert _compiled_binaries(_ALL_KERNELS) == warm, (
        f"short-seq smoke compiled {_compiled_binaries(_ALL_KERNELS) - warm} binaries mid-run"
    )


def check_missing_warmup_is_caught() -> None:
    """Negative control: without ``finalize_loaded_model``, a training step compiles every Inkling-2-Mini kernel."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV, dtype=torch.bfloat16)
    excite_messages(model)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    _clear_caches(_ALL_KERNELS)
    ids = torch.randint(3, model.config.vocab_size, (1, 16), device=DEV)
    model(input_ids=ids, use_cache=False).logits.float().square().mean().backward()
    device = torch.cuda.current_device()
    uncompiled = [k.__name__ for k in _expected_family_kernels("inkling2_loop_text") if not k.device_caches[device][0]]
    assert not uncompiled, f"step silently fell back to eager on {uncompiled}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    for dtype in TOLS:
        record_check(checks, f"attention_residual[{dtype}]", lambda d=dtype: check_attention_residual(d))
        record_check(checks, f"message_gate[{dtype}]", lambda d=dtype: check_message_gate(d))
        record_check(checks, f"short_convs[{dtype}]", lambda d=dtype: check_short_convs(d))
        record_check(checks, f"norms_and_gate[{dtype}]", lambda d=dtype: check_norms_and_gate(d))
    record_check(checks, "message_residual_module", check_message_residual_module)
    record_check(checks, "gradient_chunk_seams", check_gradient_chunk_seams)
    record_check(checks, "aligned_lm_head", check_aligned_lm_head)
    record_check(checks, "fused_softcap_ce", check_fused_softcap_ce)
    record_check(checks, "fused_softcap_ce_single_rounding", check_fused_softcap_ce_single_rounding)
    record_check(checks, "conv_no_midrun_recompile", check_conv_no_midrun_recompile)
    record_check(checks, "norms_no_midrun_recompile", check_norms_no_midrun_recompile)
    for name, family, options in (
        ("small", "inkling2_text", {}),
        ("mini", "inkling2_loop_text", {}),
        ("mini_fp32_masters", "inkling2_loop_text", {"fp32_masters": True}),
        ("mini_from_host", "inkling2_loop_text", {"host_resident": True}),
    ):
        record_check(
            checks, f"finalizing_warms_{name}", lambda: check_finalizing_warms_all_inkling2_kernels(family, **options)
        )
    record_check(checks, "short_seq_and_batched_conv_smokes", check_short_seq_and_batched_conv_smokes)
    record_check(checks, "missing_warmup_is_caught", check_missing_warmup_is_caught)
    return {"checks": checks}


if __name__ == "__main__":
    run()
