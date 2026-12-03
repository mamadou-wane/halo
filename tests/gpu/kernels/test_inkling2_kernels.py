#!/usr/bin/env python
"""Inkling 2's residual, message-gate, short-convolution, L2-clip, norm, output-gate, and fused softcap cross-entropy
Triton kernels against fp64/reference baselines forward and backward (trained, frozen, and mixed-dtype parameters), the
16-aligned split ``lm_head`` GEMM against ``F.linear``, mid-run recompile invariance across packed/padded rows and mask
dtypes, and load-time warm-up coverage through ``finalize_loaded_model`` on both Small and Mini."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate.utils.operations import convert_to_fp32
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.inkling2.configuration_inkling2 import Inkling2Config, Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM, Inkling2ForConditionalGeneration
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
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
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families.inkling2 import (
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
    _message_attention_residual_forward,
    _message_gate_forward,
    apply_inkling2_patches,
    warm_inkling2_kernels,
)
from halo.models.introspection.config_access import LIGER_APPLIED_CONFIG_ATTR, set_config_field_run_scoped
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT, TINY_INKLING2_VISION, excite_messages
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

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
    inkling2_residuals._attn_res_fwd_stats_kernel,
    inkling2_residuals._attn_res_fwd_softmax_wr_kernel,
    inkling2_residuals._attn_res_fwd_combine_kernel,
    inkling2_residuals._attn_res_bwd_gw_kernel,
    inkling2_residuals._attn_res_bwd_prep_kernel,
    inkling2_residuals._attn_res_bwd_grad_kernel,
    inkling2_residuals._dual_rmsnorm_cat_fwd_kernel,
    inkling2_residuals._dual_rmsnorm_cat_bwd_kernel,
    inkling2_residuals._message_mix_fwd_kernel,
    inkling2_residuals._message_mix_bwd_kernel,
)
_ALL_KERNELS = (*_RES_KERNELS, *_CONV_KERNELS, *_NORM_KERNELS)


def _compiled_binaries(kernels) -> int:
    device = torch.cuda.current_device()
    return sum(len(k.device_caches[device][0]) for k in kernels)


def _clear_caches(kernels) -> None:
    for k in kernels:
        k.device_caches.clear()


def _ref_attention_residual(blk: torch.Tensor, part: torch.Tensor, q: torch.Tensor, eps: float) -> torch.Tensor:
    stacked = torch.cat([blk, part.unsqueeze(-2)], dim=-2)
    normed = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)
    weights = (normed @ q.T * (part.shape[-1] ** -0.5)).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def check_attention_residual(dtype: torch.dtype) -> None:
    tol = TOLS[dtype]
    gen = torch.Generator(device=DEV).manual_seed(11)
    part_dtypes = (torch.float32,) if dtype == torch.float32 else (torch.float32, dtype)
    for part_dtype in part_dtypes:
        for q_count in (1, 3, 4):
            for k_prev in (0, 1, 5, 8):
                for hidden in (300, 2304):
                    for train_q in (True, False):
                        blk = torch.randn(2, 19, k_prev, hidden, device=DEV, dtype=dtype, generator=gen)
                        part = torch.randn(2, 19, hidden, device=DEV, dtype=part_dtype, generator=gen)
                        q = torch.randn(q_count, hidden, device=DEV, dtype=dtype, generator=gen)
                        dout = torch.randn(2, 19, q_count, hidden, device=DEV, dtype=torch.float32, generator=gen)

                        r_blk = blk.double().requires_grad_()
                        r_part = part.double().requires_grad_()
                        r_q = q.double().requires_grad_(train_q)
                        r_out = _ref_attention_residual(r_blk, r_part, r_q, 1e-6)
                        r_out.backward(dout.double())

                        f_blk = blk.clone().requires_grad_()
                        f_part = part.clone().requires_grad_()
                        f_q = q.clone().requires_grad_(train_q)
                        f_out = fused_attention_residual(f_blk, f_part, f_q, 1e-6)
                        f_out.backward(dout)

                        assert fro_rel_err(f_out, r_out) < tol, (
                            f"out Q={q_count} K={k_prev} H={hidden} {dtype}/{part_dtype}"
                        )
                        if k_prev > 0:
                            assert fro_rel_err(f_blk.grad, r_blk.grad) < tol
                        assert fro_rel_err(f_part.grad, r_part.grad) < tol
                        if train_q:
                            assert f_q.grad is not None
                            if k_prev == 0:
                                assert f_q.grad.abs().max().item() < 1e-5
                            else:
                                assert f_q.grad.norm().item() > 0.0
                                assert fro_rel_err(f_q.grad, r_q.grad) < tol
                        else:
                            assert f_q.grad is None

    # Query-first layout (incl. generic Q=2 and mixed fp32-master query): unbind(0) yields contiguous [B, T, H].
    q_dtypes = (torch.float32,) if dtype == torch.float32 else (dtype, torch.float32)
    for q_dtype in q_dtypes:
        for q_count in (1, 2, 3, 4):
            for k_prev in (0, 5):
                for hidden in (300, 2304):
                    for train_q in (True, False):
                        blk = torch.randn(2, 19, k_prev, hidden, device=DEV, dtype=dtype, generator=gen)
                        part = torch.randn(2, 19, hidden, device=DEV, dtype=torch.float32, generator=gen)
                        q = torch.randn(q_count, hidden, device=DEV, dtype=q_dtype, generator=gen)
                        dout_qf = torch.randn(q_count, 2, 19, hidden, device=DEV, dtype=torch.float32, generator=gen)

                        r_blk = blk.double().requires_grad_()
                        r_part = part.double().requires_grad_()
                        r_q = q.double().requires_grad_(train_q)
                        r_out = _ref_attention_residual(r_blk, r_part, r_q, 1e-6).movedim(-2, 0)
                        r_out.backward(dout_qf.double())

                        f_blk = blk.clone().requires_grad_()
                        f_part = part.clone().requires_grad_()
                        f_q = q.clone().requires_grad_(train_q)
                        f_out = fused_attention_residual(f_blk, f_part, f_q, 1e-6, query_first=True)
                        assert f_out.shape == (q_count, 2, 19, hidden)
                        assert all(t.is_contiguous() for t in f_out.unbind(0))
                        f_out.backward(dout_qf)

                        assert fro_rel_err(f_out, r_out) < tol, (
                            f"qf out Q={q_count} K={k_prev} H={hidden} {dtype}/{q_dtype}"
                        )
                        if k_prev > 0:
                            assert fro_rel_err(f_blk.grad, r_blk.grad) < tol
                        assert fro_rel_err(f_part.grad, r_part.grad) < tol
                        if train_q and k_prev > 0:
                            assert f_q.grad is not None and f_q.grad.dtype == q_dtype
                            assert fro_rel_err(f_q.grad, r_q.grad) < tol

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
    r_blk, r_part = blk.double().requires_grad_(), part.double().requires_grad_()
    r_out = UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD(ref_mod, r_blk, r_part, 1)
    r_out.backward(dout.double())

    module.zero_grad(set_to_none=True)
    f_blk, f_part = blk.clone().requires_grad_(), part.clone().requires_grad_()
    f_out = _message_attention_residual_forward(module, f_blk, f_part, 1)
    f_out.backward(dout)

    tol = TOLS[torch.bfloat16]
    assert f_out.shape == (2, 19, 4, config.hidden_size)
    assert fro_rel_err(f_out, r_out) < tol
    assert fro_rel_err(f_blk.grad, r_blk.grad) < tol
    assert fro_rel_err(f_part.grad, r_part.grad) < tol
    assert module.query.grad is not None and module.query.grad[1].norm().item() > 0.0
    assert fro_rel_err(module.query.grad[1], ref_mod.query.grad[1]) < tol


def check_message_gate(dtype: torch.dtype) -> None:
    tol = TOLS[dtype]
    config = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "hidden_size": 300, "loop_gate_rank": 32})
    module = Inkling2LoopMessageGate(config).to(DEV, dtype=dtype)
    gen = torch.Generator(device=DEV).manual_seed(23)
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(std=0.2, generator=gen)
    h = torch.randn(2, 19, 300, device=DEV, dtype=torch.float32, generator=gen)
    m = torch.randn(2, 19, 300, device=DEV, dtype=torch.float32, generator=gen)
    h[0, 0] = 0.0  # All-zero row safety.
    dout = torch.randn(2, 19, 300, device=DEV, dtype=torch.float32, generator=gen)

    # Exact fp64 reference.
    ref_h, ref_m = h.double().requires_grad_(), m.double().requires_grad_()
    w_down = module.down_proj.weight.detach().double().requires_grad_()
    w_fg = module.forget_gate_proj.weight.detach().double().requires_grad_()
    w_mg = module.message_gate_proj.weight.detach().double().requires_grad_()
    nh = ref_h * torch.rsqrt(ref_h.pow(2).mean(-1, keepdim=True) + 1e-6)
    nm = ref_m * torch.rsqrt(ref_m.pow(2).mean(-1, keepdim=True) + 1e-6)
    gh = F.linear(torch.cat([nh, nm], dim=-1), w_down)
    ref_out = (1.0 - torch.tanh(F.linear(gh, w_fg))) * ref_h + torch.tanh(F.linear(gh, w_mg)) * ref_m
    ref_out.backward(dout.double())

    module.zero_grad(set_to_none=True)
    f_h, f_m = h.clone().requires_grad_(), m.clone().requires_grad_()
    f_out = _message_gate_forward(module, f_h, f_m)
    f_out.backward(dout)

    assert fro_rel_err(f_out, ref_out) < tol
    assert fro_rel_err(f_h.grad, ref_h.grad) < tol
    assert fro_rel_err(f_m.grad, ref_m.grad) < tol
    for got, want in (
        (module.down_proj.weight.grad, w_down.grad),
        (module.forget_gate_proj.weight.grad, w_fg.grad),
        (module.message_gate_proj.weight.grad, w_mg.grad),
    ):
        assert got is not None and got.norm().item() > 0.0
        assert fro_rel_err(got, want) < tol

    # Direct kernel API numerical fp64 parity (forward and backward).
    dcat = torch.randn(2, 19, 600, device=DEV, dtype=dtype, generator=gen)
    rc_h, rc_m = h.double().requires_grad_(), m.double().requires_grad_()
    rc_out = torch.cat(
        [
            rc_h * torch.rsqrt(rc_h.pow(2).mean(-1, keepdim=True) + 1e-6),
            rc_m * torch.rsqrt(rc_m.pow(2).mean(-1, keepdim=True) + 1e-6),
        ],
        dim=-1,
    )
    rc_out.backward(dcat.double())
    fc_h, fc_m = h.clone().requires_grad_(), m.clone().requires_grad_()
    fc_out = fused_dual_rmsnorm_cat(fc_h, fc_m, 1e-6, dtype)
    fc_out.backward(dcat)
    assert fc_out.dtype == dtype
    assert fro_rel_err(fc_out, rc_out) < tol
    assert fro_rel_err(fc_h.grad, rc_h.grad) < tol
    assert fro_rel_err(fc_m.grad, rc_m.grad) < tol

    fl = torch.randn(2, 19, 300, device=DEV, dtype=dtype, generator=gen)
    ml = torch.randn(2, 19, 300, device=DEV, dtype=dtype, generator=gen)
    rm_h, rm_m = h.double().requires_grad_(), m.double().requires_grad_()
    rm_fl, rm_ml = fl.double().requires_grad_(), ml.double().requires_grad_()
    rm_out = (1.0 - torch.tanh(rm_fl)) * rm_h + torch.tanh(rm_ml) * rm_m
    rm_out.backward(dout.double())
    fm_h, fm_m = h.clone().requires_grad_(), m.clone().requires_grad_()
    fm_fl, fm_ml = fl.clone().requires_grad_(), ml.clone().requires_grad_()
    fm_out = fused_message_mix(fm_h, fm_m, fm_fl, fm_ml)
    fm_out.backward(dout)
    assert fm_out.dtype == torch.float32
    assert fro_rel_err(fm_out, rm_out) < tol
    assert fro_rel_err(fm_h.grad, rm_h.grad) < tol
    assert fro_rel_err(fm_m.grad, rm_m.grad) < tol
    assert fro_rel_err(fm_fl.grad, rm_fl.grad) < tol
    assert fro_rel_err(fm_ml.grad, rm_ml.grad) < tol

    # Non-contiguous row-strided slice matching MessageAttentionResidual's messages[:, :, i, :] layout.
    messages = torch.randn(2, 19, 4, 300, device=DEV, dtype=torch.float32, generator=gen)
    rs_h, rs_msgs = h.double().requires_grad_(), messages.double().requires_grad_()
    rs_m = rs_msgs[:, :, 2, :]
    rs_cat = torch.cat(
        [
            rs_h * torch.rsqrt(rs_h.pow(2).mean(-1, keepdim=True) + 1e-6),
            rs_m * torch.rsqrt(rs_m.pow(2).mean(-1, keepdim=True) + 1e-6),
        ],
        dim=-1,
    )
    rs_cat.backward(dcat.double())
    fs_h, fs_msgs = h.clone().requires_grad_(), messages.clone().requires_grad_()
    fs_cat = fused_dual_rmsnorm_cat(fs_h, fs_msgs[:, :, 2, :], 1e-6, dtype)
    fs_cat.backward(dcat)
    assert fro_rel_err(fs_cat, rs_cat) < tol
    assert fro_rel_err(fs_h.grad, rs_h.grad) < tol
    assert fro_rel_err(fs_msgs.grad, rs_msgs.grad) < tol

    rm2_h, rm2_msgs = h.double().requires_grad_(), messages.double().requires_grad_()
    rm2_fl, rm2_ml = fl.double().requires_grad_(), ml.double().requires_grad_()
    rm2_out = (1.0 - torch.tanh(rm2_fl)) * rm2_h + torch.tanh(rm2_ml) * rm2_msgs[:, :, 2, :]
    rm2_out.backward(dout.double())
    fm2_h, fm2_msgs = h.clone().requires_grad_(), messages.clone().requires_grad_()
    fm2_fl, fm2_ml = fl.clone().requires_grad_(), ml.clone().requires_grad_()
    fm2_out = fused_message_mix(fm2_h, fm2_msgs[:, :, 2, :], fm2_fl, fm2_ml)
    fm2_out.backward(dout)
    assert fro_rel_err(fm2_out, rm2_out) < tol
    assert fro_rel_err(fm2_h.grad, rm2_h.grad) < tol
    assert fro_rel_err(fm2_msgs.grad, rm2_msgs.grad) < tol
    assert fro_rel_err(fm2_fl.grad, rm2_fl.grad) < tol
    assert fro_rel_err(fm2_ml.grad, rm2_ml.grad) < tol

    # Public-API zero-copy verification: a strided messages[:, :, 2, :] forward allocates no extra input-sized buffer.
    h_big = torch.randn(2, 256, 300, device=DEV, dtype=torch.float32, generator=gen)
    msgs_big = torch.randn(2, 256, 4, 300, device=DEV, dtype=torch.float32, generator=gen)
    m_strided = msgs_big[:, :, 2, :]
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

    assert _alloc_bytes(lambda: fused_dual_rmsnorm_cat(h_big, m_strided, 1e-6, dtype)) == _alloc_bytes(
        lambda: fused_dual_rmsnorm_cat(h_big, m_contig, 1e-6, dtype)
    )
    assert _alloc_bytes(lambda: fused_message_mix(h_big, m_strided, fl_big, ml_big)) == _alloc_bytes(
        lambda: fused_message_mix(h_big, m_contig, fl_big, ml_big)
    )

    # Irregular non-uniform slice falls back safely and still matches fp64.
    h_half = h[:, ::2, :]
    m_irreg = messages[:, ::2, 2, :]
    rh_i, rm_i = h_half.double().requires_grad_(), m_irreg.double().requires_grad_()
    rc_i = torch.cat(
        [
            rh_i * torch.rsqrt(rh_i.pow(2).mean(-1, keepdim=True) + 1e-6),
            rm_i * torch.rsqrt(rm_i.pow(2).mean(-1, keepdim=True) + 1e-6),
        ],
        dim=-1,
    )
    fc_i = fused_dual_rmsnorm_cat(h_half.clone(), m_irreg, 1e-6, dtype)
    assert fro_rel_err(fc_i, rc_i) < tol


def _ref_short_conv(x, w, b, mask, doc_pos, inv_scale):
    batch, seq_len, channels = x.shape
    k = w.shape[1]
    masked = x * mask[:, :, None] if mask is not None else x
    acc = x.clone()
    if b is not None:
        acc = acc + b[None, None, :]
    for lag in range(k):
        if lag == 0:
            shifted = masked
        elif lag >= seq_len:
            shifted = torch.zeros_like(masked)
        else:
            shifted = F.pad(masked[:, :-lag, :], (0, 0, lag, 0))
        if doc_pos is not None:
            reach = (doc_pos >= lag).to(x.dtype)[None, :, None]
            shifted = shifted * reach
        acc = acc + shifted * w[:, k - 1 - lag][None, None, :]
    return acc * inv_scale


def _ref_dyn_short_conv(x, sw, dw, mask, doc_pos, inv_scale):
    batch, seq_len, channels = x.shape
    k, num_heads = sw.shape[0], dw.shape[2]
    head_dim = channels // num_heads
    masked = (x * mask[:, :, None] if mask is not None else x).view(batch, seq_len, num_heads, head_dim)
    sw_h = sw.view(k, num_heads, head_dim)
    acc = x.view(batch, seq_len, num_heads, head_dim).clone()
    for lag in range(k):
        if lag == 0:
            shifted = masked
        elif lag >= seq_len:
            shifted = torch.zeros_like(masked)
        else:
            shifted = F.pad(masked[:, :-lag, :, :], (0, 0, 0, 0, lag, 0))
        if doc_pos is not None:
            shifted = shifted * (doc_pos >= lag).to(x.dtype)[None, :, None, None]
        w_eff = sw_h[lag][None, None, :, :] + dw[:, :, :, lag : lag + 1]
        acc = acc + shifted * w_eff
    return (acc * inv_scale).reshape(batch, seq_len, channels)


def check_short_convs(dtype: torch.dtype) -> None:
    tol = TOLS[dtype]
    gen = torch.Generator(device=DEV).manual_seed(31)
    k = 4
    inv_s = 1.0 / math.sqrt(k + 1)
    inv_d = 1.0 / math.sqrt(2 * k + 1)

    regimes = (
        ("plain", False, False, torch.bool),
        ("padded_bool", True, False, torch.bool),
        ("padded_i64", True, False, torch.int64),
        ("packed", False, True, torch.bool),
        ("padded_packed", True, True, torch.int64),
    )
    for name, use_mask, use_pos, mask_dtype in regimes:
        batch = 1 if use_pos else 2
        for seq_len in (1, 17, 130):
            for channels in (100, 1024):
                for has_bias, train_w in ((False, False), (True, True)):
                    x = torch.randn(batch, seq_len, channels, device=DEV, dtype=dtype, generator=gen)
                    w = torch.randn(channels, k, device=DEV, dtype=dtype, generator=gen) * 0.5
                    b = torch.randn(channels, device=DEV, dtype=dtype, generator=gen) * 0.1 if has_bias else None
                    dout = torch.randn(batch, seq_len, channels, device=DEV, dtype=dtype, generator=gen)
                    mask = None
                    if use_mask:
                        mask = torch.ones(batch, seq_len, device=DEV, dtype=mask_dtype)
                        mask[0, : min(3, seq_len)] = 0
                    pos = None
                    if use_pos:
                        half = seq_len // 2
                        pos = torch.cat([torch.arange(half, device=DEV), torch.arange(seq_len - half, device=DEV)])

                    rx = x.double().requires_grad_()
                    rw = w.double().requires_grad_(train_w)
                    rb = b.double().requires_grad_(train_w) if b is not None else None
                    rm = mask.double() if mask is not None else None
                    rout = _ref_short_conv(rx, rw, rb, rm, pos, inv_s)
                    rout.backward(dout.double())

                    fx = x.clone().requires_grad_()
                    fw = w.clone().requires_grad_(train_w)
                    fb = b.clone().requires_grad_(train_w) if b is not None else None
                    fout = fused_short_conv(fx, fw, fb, mask, pos, inv_s)
                    fout.backward(dout)

                    assert fro_rel_err(fout, rout) < tol, f"sconv out {name} T={seq_len} C={channels} {dtype}"
                    assert fro_rel_err(fx.grad, rx.grad) < tol, f"sconv dx {name} T={seq_len} C={channels} {dtype}"
                    if train_w:
                        assert fw.grad is not None
                        if rw.grad.norm().item() == 0.0:
                            assert fw.grad.abs().max().item() == 0.0
                        else:
                            assert fro_rel_err(fw.grad, rw.grad) < tol
                        if fb is not None:
                            assert fb.grad is not None and fro_rel_err(fb.grad, rb.grad) < tol
                    else:
                        assert fw.grad is None

        # Dynamic short conv across head_dims (32, 80, 128).
        for head_dim, num_heads in ((32, 4), (80, 2), (128, 4)):
            seq_len = 37
            channels = num_heads * head_dim
            x = torch.randn(batch, seq_len, channels, device=DEV, dtype=dtype, generator=gen)
            sw = torch.randn(k, channels, device=DEV, dtype=dtype, generator=gen) * 0.5
            dw = torch.randn(batch, seq_len, num_heads, k, device=DEV, dtype=dtype, generator=gen) * 0.5
            dout = torch.randn(batch, seq_len, channels, device=DEV, dtype=dtype, generator=gen)
            mask = None
            if use_mask:
                mask = torch.ones(batch, seq_len, device=DEV, dtype=mask_dtype)
                mask[0, :5] = 0
            pos = (
                torch.cat([torch.arange(15, device=DEV), torch.arange(seq_len - 15, device=DEV)]) if use_pos else None
            )

            for train_sw in (True, False):
                rx = x.double().requires_grad_()
                rsw = sw.double().requires_grad_(train_sw)
                rdw = dw.double().requires_grad_()
                rout = _ref_dyn_short_conv(rx, rsw, rdw, mask.double() if mask is not None else None, pos, inv_d)
                rout.backward(dout.double())

                fx = x.clone().requires_grad_()
                fsw = sw.clone().requires_grad_(train_sw)
                fdw = dw.clone().requires_grad_()
                fout = fused_dynamic_short_conv(fx, fsw, fdw, mask, pos, inv_d)
                fout.backward(dout)

                assert fro_rel_err(fout, rout) < tol, f"dconv out {name} D={head_dim} {dtype}"
                assert fro_rel_err(fx.grad, rx.grad) < tol, f"dconv dx {name} D={head_dim} {dtype}"
                assert fro_rel_err(fdw.grad, rdw.grad) < tol, f"dconv ddw {name} D={head_dim} {dtype}"
                if train_sw:
                    assert fsw.grad is not None and fro_rel_err(fsw.grad, rsw.grad) < tol
                else:
                    assert fsw.grad is None

    # Mixed-dtype native weight loads (bf16 activations + fp32 master weights).
    if dtype == torch.bfloat16:
        x = torch.randn(1, 23, 128, device=DEV, dtype=dtype, generator=gen)
        w = torch.randn(128, k, device=DEV, dtype=torch.float32, generator=gen) * 0.5
        b = torch.randn(128, device=DEV, dtype=torch.float32, generator=gen) * 0.1
        dy = torch.randn(1, 23, 128, device=DEV, dtype=dtype, generator=gen)
        rx, rw, rb = x.double().requires_grad_(), w.double().requires_grad_(), b.double().requires_grad_()
        _ref_short_conv(rx, rw, rb, None, None, inv_s).backward(dy.double())
        fx, fw, fb = x.clone().requires_grad_(), w.clone().requires_grad_(), b.clone().requires_grad_()
        fout = fused_short_conv(fx, fw, fb, None, None, inv_s)
        fout.backward(dy)
        assert fw.grad is not None and fw.grad.dtype == torch.float32 and fro_rel_err(fw.grad, rw.grad) < tol
        assert fb.grad is not None and fb.grad.dtype == torch.float32 and fro_rel_err(fb.grad, rb.grad) < tol
        assert fro_rel_err(fx.grad, rx.grad) < tol

        sw = torch.randn(k, 128, device=DEV, dtype=torch.float32, generator=gen) * 0.5
        dw = torch.randn(1, 23, 2, k, device=DEV, dtype=dtype, generator=gen) * 0.5
        rx, rsw, rdw = x.double().requires_grad_(), sw.double().requires_grad_(), dw.double().requires_grad_()
        _ref_dyn_short_conv(rx, rsw, rdw, None, None, inv_d).backward(dy.double())
        fx, fsw, fdw = x.clone().requires_grad_(), sw.clone().requires_grad_(), dw.clone().requires_grad_()
        fused_dynamic_short_conv(fx, fsw, fdw, None, None, inv_d).backward(dy)
        assert fsw.grad is not None and fsw.grad.dtype == torch.float32 and fro_rel_err(fsw.grad, rsw.grad) < tol
        assert fro_rel_err(fx.grad, rx.grad) < tol and fro_rel_err(fdw.grad, rdw.grad) < tol


def check_conv_no_midrun_recompile() -> None:
    """Packed rows, padded rows (bool or int64 mask), and varying sequence length and head count at 16-aligned channel
    widths reuse one compiled binary per kernel."""
    _clear_caches(_CONV_KERNELS)
    assert _compiled_binaries(_CONV_KERNELS) == 0
    x = torch.randn(1, 16, 256, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(256, 4, device=DEV, dtype=torch.bfloat16)
    fused_short_conv(x, w, None, None, None, 0.5).sum().backward()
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
        for m, p in ((mask_b, None), (mask_i, None), (None, pos), (mask_i, pos)):
            fused_short_conv(x2, w2, None, m, p, 0.5).sum().backward()

        xd = torch.randn(1, seq_len, heads * 128, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        swd = torch.randn(4, heads * 128, device=DEV, dtype=torch.bfloat16)
        dwd = torch.randn(1, seq_len, heads, 4, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        for m, p in ((mask_b, None), (mask_i, None), (None, pos), (mask_i, pos)):
            fused_dynamic_short_conv(xd, swd, dwd, m, p, 0.5).sum().backward()
    assert _compiled_binaries(_CONV_KERNELS) == warm, (
        f"{_compiled_binaries(_CONV_KERNELS) - warm} conv binaries compiled mid-run"
    )


def _ref_l2_clip(x, threshold, scale=None, pos=None, log_alpha=0.0, log_n_floor=1.0):
    u = x * scale[None, None, :, :] if scale is not None else x
    norm = u.norm(dim=-1, keepdim=True)
    y = u * torch.clamp(threshold / (norm + 1e-6), max=1.0)
    if pos is not None:
        ratio = torch.clamp((pos.double() + 1.0) / log_n_floor, min=1.0)
        tau = 1.0 + log_alpha * torch.log(ratio)
        y = y * tau[:, :, None, None]
    return y


def check_norms_and_gate(dtype: torch.dtype) -> None:
    tol = TOLS[dtype]
    gen = torch.Generator(device=DEV).manual_seed(41)

    # 2 * 19 * 5 = 190 rows (not divisible by 4, 8, or 16) exercises ragged final tiles on every ROWS={16,8,4} path.
    sc_dtypes = (torch.float32,) if dtype == torch.float32 else (dtype, torch.float32)
    for head_dim in (16, 48, 80, 128):
        x = torch.randn(2, 19, 5, head_dim, device=DEV, dtype=dtype, generator=gen) * 3.0
        # Keep the first half strictly below the clip threshold and the second half strictly above it.
        x[:, :9] = x[:, :9] * (0.15 / math.sqrt(head_dim))
        dout = torch.randn(2, 19, 5, head_dim, device=DEV, dtype=dtype, generator=gen)
        pos_b1 = torch.cat([torch.arange(9, device=DEV), torch.arange(10, device=DEV)]).unsqueeze(0)
        pos_row2 = torch.cat([torch.arange(7, device=DEV), torch.arange(12, device=DEV)])
        pos_b2 = torch.stack([torch.arange(19, device=DEV), pos_row2])
        threshold = 2.0
        raw_norms = x.float().norm(dim=-1)
        assert bool((raw_norms < threshold).any() and (raw_norms > threshold).any())

        # Plain L2Clip
        rx = x.double().requires_grad_()
        rout = _ref_l2_clip(rx, threshold)
        rout.backward(dout.double())
        fx = x.clone().requires_grad_()
        fout = fused_head_l2_clip(fx, threshold)
        fout.backward(dout)
        assert fro_rel_err(fout, rout) < tol and fro_rel_err(fx.grad, rx.grad) < tol

        # ScaledL2Clip & LogScaledL2Clip (trained/frozen scale, 1-row/multi-row position_ids, mixed fp32-master scale)
        for sc_dtype in sc_dtypes:
            sc = torch.randn(5, head_dim, device=DEV, dtype=sc_dtype, generator=gen) * 0.25 + 1.0
            scaled_norms = (x.float() * sc.float()[None, None, :, :]).norm(dim=-1)
            assert bool((scaled_norms < threshold).any() and (scaled_norms > threshold).any())
            for pos in (None, pos_b1, pos_b2):
                for train_sc in (True, False):
                    rx, rsc = x.double().requires_grad_(), sc.double().requires_grad_(train_sc)
                    rout = _ref_l2_clip(rx, threshold, scale=rsc, pos=pos, log_alpha=0.15, log_n_floor=4.0)
                    rout.backward(dout.double())

                    fx, fsc = x.clone().requires_grad_(), sc.clone().requires_grad_(train_sc)
                    fout = fused_head_l2_clip(
                        fx, threshold, scale=fsc, position_ids=pos, log_alpha=0.15, log_n_floor=4.0
                    )
                    fout.backward(dout)
                    assert fro_rel_err(fout, rout) < tol and fro_rel_err(fx.grad, rx.grad) < tol
                    if train_sc:
                        assert fsc.grad is not None and fsc.grad.dtype == sc_dtype and fsc.grad.norm().item() > 0.0
                        assert fro_rel_err(fsc.grad, rsc.grad) < tol
                    else:
                        assert fsc.grad is None

        # UnweightedRMSNorm
        rx = x.double().requires_grad_()
        rout = rx * torch.rsqrt(rx.pow(2).mean(-1, keepdim=True) + 1e-6)
        rout.backward(dout.double())
        fx = x.clone().requires_grad_()
        fout = fused_unweighted_rmsnorm(fx, 1e-6)
        fout.backward(dout)
        assert fro_rel_err(fout, rout) < tol and fro_rel_err(fx.grad, rx.grad) < tol

    # GatedOutputProjection sigmoid-mul
    for width in (300, 2304):
        x = torch.randn(2, 19, width, device=DEV, dtype=dtype, generator=gen)
        g = torch.randn(2, 19, width, device=DEV, dtype=dtype, generator=gen)
        dout = torch.randn(2, 19, width, device=DEV, dtype=dtype, generator=gen)
        rx, rg = x.double().requires_grad_(), g.double().requires_grad_()
        rout = rx * torch.sigmoid(rg)
        rout.backward(dout.double())
        fx, fg = x.clone().requires_grad_(), g.clone().requires_grad_()
        fout = fused_sigmoid_mul(fx, fg)
        fout.backward(dout)
        assert fro_rel_err(fout, rout) < tol
        assert fro_rel_err(fx.grad, rx.grad) < tol
        assert fro_rel_err(fg.grad, rg.grad) < tol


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
    seq_len = 4100
    gen = torch.Generator(device=DEV).manual_seed(61)
    tol = TOLS[torch.float32]

    # Attention residual d_query across _QUERY_GRAD_ROWS = 4096.
    blk = torch.randn(1, seq_len, 2, 64, device=DEV, dtype=torch.float32, generator=gen)
    part = torch.randn(1, seq_len, 64, device=DEV, dtype=torch.float32, generator=gen)
    q = torch.randn(3, 64, device=DEV, dtype=torch.float32, generator=gen)
    dout = torch.randn(1, seq_len, 3, 64, device=DEV, dtype=torch.float32, generator=gen)
    rq = q.double().requires_grad_()
    _ref_attention_residual(blk.double(), part.double(), rq, 1e-6).backward(dout.double())
    fq = q.clone().requires_grad_()
    fused_attention_residual(blk, part, fq, 1e-6).backward(dout)
    assert fq.grad is not None and fro_rel_err(fq.grad, rq.grad) < tol

    # Short conv & dynamic short conv weight grads across _DW_CHUNK_TOKENS = 4096 (with mask and packed restarts).
    x = torch.randn(1, seq_len, 64, device=DEV, dtype=torch.float32, generator=gen)
    w = torch.randn(64, 4, device=DEV, dtype=torch.float32, generator=gen) * 0.5
    b = torch.randn(64, device=DEV, dtype=torch.float32, generator=gen) * 0.1
    dy = torch.randn(1, seq_len, 64, device=DEV, dtype=torch.float32, generator=gen)
    mask = torch.ones(1, seq_len, device=DEV, dtype=torch.int64)
    mask[0, :11] = 0
    pos = torch.cat([torch.arange(2050, device=DEV), torch.arange(seq_len - 2050, device=DEV)])
    inv_s = 1.0 / math.sqrt(5)
    rw, rb = w.double().requires_grad_(), b.double().requires_grad_()
    _ref_short_conv(x.double(), rw, rb, mask.double(), pos, inv_s).backward(dy.double())
    fw, fb = w.clone().requires_grad_(), b.clone().requires_grad_()
    fused_short_conv(x, fw, fb, mask, pos, inv_s).backward(dy)
    assert fw.grad is not None and fro_rel_err(fw.grad, rw.grad) < tol
    assert fb.grad is not None and fro_rel_err(fb.grad, rb.grad) < tol

    sw = torch.randn(4, 64, device=DEV, dtype=torch.float32, generator=gen) * 0.5
    dw = torch.randn(1, seq_len, 2, 4, device=DEV, dtype=torch.float32, generator=gen) * 0.5
    inv_d = 1.0 / math.sqrt(9)
    rsw = sw.double().requires_grad_()
    _ref_dyn_short_conv(x.double(), rsw, dw.double(), mask.double(), pos, inv_d).backward(dy.double())
    fsw = sw.clone().requires_grad_()
    fused_dynamic_short_conv(x, fsw, dw, mask, pos, inv_d).backward(dy)
    assert fsw.grad is not None and fro_rel_err(fsw.grad, rsw.grad) < tol

    # LogScaledL2Clip d_scale across _SCALE_GRAD_ROWS = 4096 (mix of clipped and unclipped rows).
    xh = torch.randn(1, seq_len, 2, 32, device=DEV, dtype=torch.float32, generator=gen) * 3.0
    xh[:, :2048] = xh[:, :2048] * 0.02
    sc = torch.randn(2, 32, device=DEV, dtype=torch.float32, generator=gen) * 0.25 + 1.0
    dyh = torch.randn(1, seq_len, 2, 32, device=DEV, dtype=torch.float32, generator=gen)
    rsc = sc.double().requires_grad_()
    _ref_l2_clip(xh.double(), 2.0, scale=rsc, pos=pos.unsqueeze(0), log_alpha=0.15, log_n_floor=4.0).backward(
        dyh.double()
    )
    fsc = sc.clone().requires_grad_()
    fused_head_l2_clip(xh, 2.0, scale=fsc, position_ids=pos.unsqueeze(0), log_alpha=0.15, log_n_floor=4.0).backward(
        dyh
    )
    assert fsc.grad is not None and fro_rel_err(fsc.grad, rsc.grad) < tol


def _expected_family_kernels(family: str) -> tuple:
    base = (*_RES_KERNELS[:6], *_CONV_KERNELS, *_NORM_KERNELS)
    return (*base, *_RES_KERNELS[6:]) if family == "inkling2_loop_text" else base


def check_finalizing_warms_all_inkling2_kernels(
    family: str, *, fp32_masters: bool = False, host_resident: bool = False
) -> None:
    """``finalize_loaded_model`` warms every Inkling 2 non-attention Triton kernel (including when the model is still
    in host memory at finalize) so packed, padded, no-grad, full-trainable, and LoRA-style steps compile zero new
    binaries."""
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
    warmed = _compiled_binaries(_ALL_KERNELS)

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

    after = _compiled_binaries(_ALL_KERNELS)
    if after != warmed:
        for k in _ALL_KERNELS:
            diff = set(k.device_caches[device][0]) - before_keys[k.__name__]
            if diff:
                log(f"  new binary in {k.__name__}: {sorted(diff)}")
    assert after == warmed, f"{family}: {after - warmed} binaries compiled after finalize_loaded_model"


def _has_grad_fn(fn, name: str, max_depth: int = 16) -> bool:
    seen = set()
    frontier = [(fn, 0)]
    while frontier:
        node, depth = frontier.pop()
        if node is None or node in seen or depth > max_depth:
            continue
        seen.add(node)
        if type(node).__name__ == name:
            return True
        frontier.extend((nxt, depth + 1) for nxt, _ in node.next_functions)
    return False


def check_aligned_lm_head() -> None:
    """16-aligned split GEMM on unaligned CUDA ``lm_head`` matches ``F.linear`` forward and backward (frozen and
    trainable, across the 2048-row backward chunk seam, with and without autocast, including tail slices and in-place
    ops) without mutating ``weight`` or leaking onto non-Inkling models during warm-up."""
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
                orig_nbytes = linear.weight.untyped_storage().nbytes()

                assert install_aligned_lm_head_forward(linear)
                assert install_aligned_lm_head_forward(linear)  # idempotent
                assert type(linear).forward is nn.Linear.forward
                assert linear.weight.shape == (vocab, x_shape[-1])
                assert linear.weight.data_ptr() == orig_ptr
                assert linear.weight.untyped_storage().data_ptr() == orig_ptr
                assert linear.weight.nelement() * linear.weight.element_size() == orig_nbytes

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
    class _OtherModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(128, 502, bias=False, device=DEV, dtype=torch.bfloat16)

        def get_output_embeddings(self):
            return self.lm_head

    other = _OtherModel()
    warm_inkling2_kernels(other)
    assert not getattr(other.lm_head.forward, "_halo_aligned_lm_head", False)

    # All four Inkling 2 CausalLM / ConditionalGeneration classes install and execute _AlignedLinear end to end.
    text_base = {**TINY_INKLING2_TEXT, "vocab_size": 502, "unpadded_vocab_size": 502}
    loop_base = {**TINY_INKLING2_LOOP_TEXT, "vocab_size": 502, "unpadded_vocab_size": 502}
    model_specs = (
        (Inkling2ForCausalLM, Inkling2TextConfig(**text_base)),
        (Inkling2ForConditionalGeneration, Inkling2Config(text_config=text_base, vision_config=TINY_INKLING2_VISION)),
        (Inkling2LoopForCausalLM, Inkling2LoopTextConfig(**loop_base)),
        (
            Inkling2LoopForConditionalGeneration,
            Inkling2LoopConfig(text_config=loop_base, vision_config=TINY_INKLING2_VISION),
        ),
    )
    ids = torch.randint(0, 502, (1, 16), device=DEV, generator=gen)
    for model_cls, cfg in model_specs:
        cfg._attn_implementation = "eager"
        if hasattr(cfg, "text_config"):
            cfg.text_config._attn_implementation = "eager"
        lm = model_cls(cfg).to(DEV, dtype=torch.bfloat16)
        out = lm(input_ids=ids, use_cache=False).logits
        head = lm.get_output_embeddings()
        assert getattr(head.forward, "_halo_aligned_lm_head", False), model_cls.__name__
        assert type(head).forward is nn.Linear.forward
        assert _has_grad_fn(out.grad_fn, "_AlignedLinearBackward"), f"{model_cls.__name__} bypassed _AlignedLinear"
        assert out.shape == (1, 16, 502)
        out.float().square().mean().backward()


def check_fused_softcap_ce() -> None:
    """Compacted, 16-aligned, chunked bf16 fused softcap cross-entropy matches an fp64 ``ForCausalLMLoss`` reference and
    Liger's ``liger_fused_linear_cross_entropy`` across Inkling 2's exact 200,058 vocab, fp16 routing to aligned logits
    under a 65536 GradScaler loss scale, saturated softcap logits, chunk seams, ``num_items_in_batch``, frozen and
    trainable ``lm_head``, and compiles zero new binaries after ``finalize_loaded_model``."""
    gen = torch.Generator(device=DEV).manual_seed(89)
    dtype = torch.bfloat16
    grad_tol = 1e-2
    # Small-n_sup bf16 loss tolerances absorb a single cuBLAS tile 1-ulp target-logit flip (max ~7.2e-5 at V=502/512
    # n_sup=18, ~3.2e-5 at V=200058 n_sup=20, and ~2.4e-4 in the saturated n_sup=15 case);
    # check_fused_softcap_ce_single_rounding pins < 1e-5 at n_sup=1000.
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

                # Use an fp64 reference so bf16 GEMM backward drift on SM103 (1.5-1.7e-2 at hidden=128, V=200058)
                # does not mask the fused kernel's ~2e-3 accuracy against exact math.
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
                    fx,
                    fw,
                    labels,
                    softcap=softcap,
                    num_items_in_batch=num_items,
                    return_token_accuracy=True,
                    chunk_rows=chunk_rows,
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

                # Cross-check against Liger FLCE on the unaligned Inkling 2 vocab when num_items is None.
                if vocab == 200058 and num_items is None and not train_w:
                    lx = x.clone().requires_grad_(True)
                    l_res = liger_fused_linear_cross_entropy(
                        lx.reshape(-1, x_shape[-1]),
                        w,
                        shift_l.reshape(-1),
                        ignore_index=-100,
                        reduction="mean",
                        softcap=softcap,
                        accum_dtype=torch.float32,
                    )
                    (l_res * 2.0).backward()
                    assert abs(f_loss.item() - l_res.item()) / max(abs(l_res.item()), 1e-6) < large_vocab_loss_tol
                    assert fro_rel_err(fx.grad, lx.grad) < grad_tol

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

    # Zero supervised tokens -> 0.0 loss (matching Liger CE) and zero grads; out-of-range target raises IndexError.
    all_ign = torch.full((1, 8), -100, device=DEV, dtype=torch.long)
    fx_z = torch.randn((1, 8, 128), device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=True)
    loss_z, acc_z = fused_softcap_cross_entropy(fx_z, w_sat, all_ign, softcap=30.0, return_token_accuracy=True)
    loss_z.backward()
    assert loss_z.item() == 0.0 and acc_z is not None and acc_z.item() == 0.0 and (fx_z.grad == 0).all()

    bad_y = torch.full((1, 8), -100, device=DEV, dtype=torch.long)
    bad_y[0, 1] = 505  # Inside pad [502, 512)
    try:
        fused_softcap_cross_entropy(fx_z.detach(), w_sat, shift_labels=bad_y, softcap=30.0)
        raise AssertionError("out-of-range target did not raise IndexError")
    except IndexError:
        pass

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
    fused_softcap_cross_entropy(x_200k, w_200k, y_200k, softcap=30.0, return_token_accuracy=True)[0].backward()
    with torch.no_grad():
        fused_softcap_cross_entropy(x_200k.detach(), w_200k, y_200k, softcap=30.0, return_token_accuracy=True)
    assert _compiled_binaries(ce_kernels) == warm_200k, "mid-run CE compile at V=200058"

    # End-to-end wiring, train loss/grad parity, guard fallback, and zero mid-run recompile across all 4 classes.
    text_base = {**TINY_INKLING2_TEXT, "vocab_size": 502, "unpadded_vocab_size": 502}
    loop_base = {**TINY_INKLING2_LOOP_TEXT, "vocab_size": 502, "unpadded_vocab_size": 502}
    model_specs = (
        (Inkling2ForCausalLM, Inkling2TextConfig(**text_base)),
        (Inkling2ForConditionalGeneration, Inkling2Config(text_config=text_base, vision_config=TINY_INKLING2_VISION)),
        (Inkling2LoopForCausalLM, Inkling2LoopTextConfig(**loop_base)),
        (
            Inkling2LoopForConditionalGeneration,
            Inkling2LoopConfig(text_config=loop_base, vision_config=TINY_INKLING2_VISION),
        ),
    )
    ids = torch.randint(0, 502, (2, 16), device=DEV, generator=gen)
    labels = ids.clone()
    labels[:, :6] = -100
    for model_cls, cfg in model_specs:
        cfg._attn_implementation = "eager"
        if hasattr(cfg, "text_config"):
            cfg.text_config._attn_implementation = "eager"
        lm = model_cls(cfg).to(DEV, dtype=torch.bfloat16)
        lm.lm_head.weight.requires_grad_(False)
        set_config_field_run_scoped(lm.config, LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": True})
        _clear_caches(ce_kernels)
        finalize_loaded_model(lm)
        warmed = _compiled_binaries(ce_kernels)
        assert warmed == 2, f"{model_cls.__name__}: expected train+eval CE binaries, got {warmed}"

        lm.train()
        lm.zero_grad(set_to_none=True)
        fused_out = lm(input_ids=ids, labels=labels, use_cache=False)
        assert fused_out.logits is None and getattr(fused_out, "token_accuracy", None) is not None
        assert getattr(convert_to_fp32(fused_out), "token_accuracy", None) is not None
        fused_out.loss.backward()
        fused_grads = {n: p.grad.detach().clone() for n, p in lm.named_parameters() if p.grad is not None}

        lm.zero_grad(set_to_none=True)
        unfused_train = lm(input_ids=ids, labels=labels, use_cache=False, skip_logits=False)
        assert unfused_train.logits is not None
        unfused_train.loss.backward()
        unfused_grads = {n: p.grad.detach().clone() for n, p in lm.named_parameters() if p.grad is not None}
        assert (
            abs(fused_out.loss.item() - unfused_train.loss.item()) / max(abs(unfused_train.loss.item()), 1e-6)
            < small_loss_tol
        )
        shift_l = labels[:, 1:]
        mask = shift_l != -100
        want_acc = ((unfused_train.logits[:, :-1].argmax(dim=-1) == shift_l) & mask).sum().float() / mask.sum().float()
        assert abs(fused_out.token_accuracy.item() - want_acc.item()) < 1e-6
        assert fused_grads.keys() == unfused_grads.keys()
        for name, fg in fused_grads.items():
            assert fro_rel_err(fg, unfused_grads[name]) < 2e-2, f"{model_cls.__name__} train grad mismatch on {name}"

        # Guard fallback on GPU: label_smoothing != 0 must materialize logits.
        assert lm(input_ids=ids, labels=labels, use_cache=False, label_smoothing=0.1).logits is not None

        with torch.no_grad():
            eval_out = lm.eval()(input_ids=ids, labels=labels, use_cache=False, skip_logits=True)
            assert eval_out.logits is None and eval_out.loss is not None
            unfused_out = lm.eval()(input_ids=ids, labels=labels, use_cache=False, skip_logits=False)
            assert unfused_out.logits is not None
            assert (
                abs(eval_out.loss.item() - unfused_out.loss.item()) / max(abs(unfused_out.loss.item()), 1e-6)
                < small_loss_tol
            )

        assert _compiled_binaries(ce_kernels) == warmed, f"{model_cls.__name__} recompiled CE kernel mid-run"

    # End-to-end fp16 model routes to aligned logits (never fused CE) even with Liger cross_entropy stamped.
    fp16_cfg = Inkling2LoopConfig(text_config=loop_base, vision_config=TINY_INKLING2_VISION)
    fp16_cfg._attn_implementation = "eager"
    fp16_cfg.text_config._attn_implementation = "eager"
    fp16_lm = Inkling2LoopForConditionalGeneration(fp16_cfg).to(DEV, dtype=torch.float16).train()
    fp16_lm.lm_head.weight.requires_grad_(False)
    set_config_field_run_scoped(fp16_lm.config, LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": True})
    fp16_out = fp16_lm(input_ids=ids, labels=labels, use_cache=False)
    assert fp16_out.logits is not None and getattr(fp16_out, "token_accuracy", None) is None
    assert getattr(fp16_lm.lm_head.forward, "_halo_aligned_lm_head", False)
    fp16_out.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in fp16_lm.parameters() if p.grad is not None)


def check_fused_softcap_ce_single_rounding() -> None:
    """Single-rounding ``dX`` gate at non-power-of-two ``n_sup=1000`` against the aligned head path, plus an explicit
    non-power-of-two ``grad_loss`` (GA=3) bound, isolated in its own ``record_check``."""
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

    # Documented non-power-of-two grad_loss (GA=3): second bf16 rounding stays within ~4e-3 relative (< 1e-2).
    rx_ga3 = x_sr.clone().requires_grad_(True)
    (ForCausalLMLoss(torch.tanh(aligned_ref(rx_ga3).float() / 30.0) * 30.0, y_sr, vocab_size=2010) / 3.0).backward()
    fx_ga3 = x_sr.clone().requires_grad_(True)
    (fused_softcap_cross_entropy(fx_ga3, w_sr, y_sr, softcap=30.0)[0] / 3.0).backward()
    assert fro_rel_err(fx_ga3.grad, rx_ga3.grad) < 1e-2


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
    record_check(
        checks, "finalizing_warms_small", lambda: check_finalizing_warms_all_inkling2_kernels("inkling2_text")
    )
    record_check(
        checks, "finalizing_warms_mini", lambda: check_finalizing_warms_all_inkling2_kernels("inkling2_loop_text")
    )
    record_check(
        checks,
        "finalizing_warms_mini_fp32_masters",
        lambda: check_finalizing_warms_all_inkling2_kernels("inkling2_loop_text", fp32_masters=True),
    )
    record_check(
        checks,
        "finalizing_warms_mini_from_host",
        lambda: check_finalizing_warms_all_inkling2_kernels("inkling2_loop_text", host_resident=True),
    )
    record_check(checks, "missing_warmup_is_caught", check_missing_warmup_is_caught)
    return {"checks": checks}


if __name__ == "__main__":
    run()
