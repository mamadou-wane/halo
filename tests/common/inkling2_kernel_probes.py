"""Interpreted-Triton verification probes for Inkling 2 kernels, run in a fresh process where ``TRITON_INTERPRET=1``
is set before Triton decorates the kernels."""

from __future__ import annotations

import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate.utils.operations import convert_to_fp32
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.inkling2.configuration_inkling2 import Inkling2Config, Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM, Inkling2ForConditionalGeneration
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig, Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
)

from halo.kernels import inkling2_lm_head as lm_head_mod
from halo.kernels import inkling2_residuals
from halo.kernels.inkling2_lm_head import FUSED_CE_DTYPES, fused_softcap_cross_entropy, is_plain_2d_weight
from halo.kernels.inkling2_residuals import fused_attention_residual
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.introspection.config_access import LIGER_APPLIED_CONFIG_ATTR, set_config_field_run_scoped
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import _record_loss_metrics
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT, TINY_INKLING2_VISION

_DTYPES = {"bf16": torch.bfloat16}


def _ref_softcap_ce(
    x: torch.Tensor,
    w: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    softcap: float | None = 30.0,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = F.linear(x, w).float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss = ForCausalLMLoss(
        logits,
        labels,
        vocab_size=w.shape[0],
        num_items_in_batch=num_items_in_batch,
        ignore_index=ignore_index,
        shift_labels=shift_labels,
    )
    if shift_labels is None:
        assert labels is not None
        sl = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    else:
        sl = shift_labels
    mask = sl != ignore_index
    n_sup = mask.sum()
    acc = (
        ((logits.argmax(dim=-1) == sl) & mask).sum().float() / n_sup.float()
        if n_sup.item() > 0
        else torch.zeros((), dtype=torch.float32)
    )
    return loss, acc


def _rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    return (got.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-12)


def _cpu_fused_ce_ready(weight: torch.Tensor) -> bool:
    return is_plain_2d_weight(weight, dtypes=FUSED_CE_DTYPES)


def _cpu_supports_fused_ce(hidden: torch.Tensor, weight: torch.Tensor) -> bool:
    return is_plain_2d_weight(weight, dtypes=FUSED_CE_DTYPES) and lm_head_mod._matches_head_dtype(hidden, weight)


def _build_inkling2_model(class_name: str):
    text_base = {**TINY_INKLING2_TEXT, "vocab_size": 138, "unpadded_vocab_size": 138, "final_logit_softcapping": 30.0}
    loop_base = {
        **TINY_INKLING2_LOOP_TEXT,
        "vocab_size": 138,
        "unpadded_vocab_size": 138,
        "final_logit_softcapping": 30.0,
    }
    specs = {
        "Inkling2ForCausalLM": (Inkling2ForCausalLM, Inkling2TextConfig(**text_base)),
        "Inkling2ForConditionalGeneration": (
            Inkling2ForConditionalGeneration,
            Inkling2Config(text_config=text_base, vision_config=TINY_INKLING2_VISION),
        ),
        "Inkling2LoopForCausalLM": (Inkling2LoopForCausalLM, Inkling2LoopTextConfig(**loop_base)),
        "Inkling2LoopForConditionalGeneration": (
            Inkling2LoopForConditionalGeneration,
            Inkling2LoopConfig(text_config=loop_base, vision_config=TINY_INKLING2_VISION),
        ),
    }
    model_cls, cfg = specs[class_name]
    cfg._attn_implementation = "eager"
    if hasattr(cfg, "text_config"):
        cfg.text_config._attn_implementation = "eager"
    torch.manual_seed(0)
    return model_cls, model_cls(cfg).to(dtype=torch.bfloat16)


def fused_ce_parity_findings(dtype_name: str, vocab: int, softcap: float | None) -> list[str]:
    """Multi-tile Triton loops (BLOCK_SIZE=64 < vocab), single-chunk and multi-chunk accumulation, saturation,
    near-zero Taylor, and exact ``inv_denom`` folding."""
    findings: list[str] = []
    dtype = _DTYPES[dtype_name]
    grad_tol = 1.5e-2 if dtype == torch.bfloat16 else 2e-3
    orig_max_block = lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE
    lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE = 64
    try:
        gen = torch.Generator().manual_seed(11)
        B, S, H = 2, 13, 64
        x = torch.randn(B, S, H, dtype=dtype, generator=gen) * 2.5
        x[0, :3] *= 0.005
        x[1, :3] *= 25.0
        w = torch.randn(vocab, H, dtype=dtype, generator=gen) * 0.35
        labels = torch.randint(0, vocab, (B, S), generator=gen)
        labels[0, :6] = -100
        labels[1, 4:7] = -100
        shift_l = F.pad(labels, (0, 1), value=-100)[..., 1:]

        cases = (
            (None, False, 5, 1.0),
            (None, True, 5, 1.7),
            (None, True, None, 1.0),  # Single-chunk trainable dW (out= GEMM path)
            (19, False, 5, 1.0),
            (torch.tensor(19), True, 5, 1.7),
        )
        for num_items, train_w, chunk_rows, grad_scale in cases:
            tag = f"{dtype_name} V={vocab} sc={softcap} n={num_items} w={train_w} c={chunk_rows} g={grad_scale}"
            rx = x.clone().requires_grad_(True)
            rw = w.clone().requires_grad_(train_w)
            r_loss, r_acc = _ref_softcap_ce(rx, rw, labels, softcap=softcap, num_items_in_batch=num_items)
            (r_loss * grad_scale).backward()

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
            (f_loss * grad_scale).backward()

            if f_loss.dtype != torch.float32:
                findings.append(f"{tag}: loss dtype {f_loss.dtype} != float32")
            loss_rel = abs(f_loss.item() - r_loss.item()) / max(abs(r_loss.item()), 1e-6)
            if loss_rel >= 1e-5:
                findings.append(f"{tag}: loss rel {loss_rel:.3e} >= 1e-5")
            if f_acc is None or abs(f_acc.item() - r_acc.item()) >= 1e-6:
                findings.append(f"{tag}: acc mismatch got={f_acc} want={r_acc}")
            if fx.grad is None or fx.grad.dtype != dtype:
                findings.append(f"{tag}: missing/bad dx dtype")
            else:
                dx_rel = _rel_err(fx.grad, rx.grad)
                if dx_rel >= grad_tol:
                    findings.append(f"{tag}: dx rel {dx_rel:.3e} >= {grad_tol}")
                if not (fx.grad[shift_l == -100] == 0).all():
                    findings.append(f"{tag}: ignored positions carry non-zero dx")
            if train_w:
                if fw.grad is None or fw.grad.dtype != dtype:
                    findings.append(f"{tag}: missing/bad dw dtype")
                else:
                    dw_rel = _rel_err(fw.grad, rw.grad)
                    if dw_rel >= grad_tol:
                        findings.append(f"{tag}: dw rel {dw_rel:.3e} >= {grad_tol}")
            elif fw.grad is not None:
                findings.append(f"{tag}: frozen weight received grad")
    finally:
        lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE = orig_max_block
    return findings


def fused_ce_saturation_findings() -> list[str]:
    """Anti-vacuity: saturated logits where naive ``1 - tanh^2`` loses digits match fp64 and uncapped fails."""
    findings: list[str] = []
    orig_max_block = lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE
    lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE = 64
    try:
        gen = torch.Generator().manual_seed(29)
        x = torch.randn(1, 8, 64, dtype=torch.bfloat16, generator=gen) * 8.0
        w = torch.randn(138, 64, dtype=torch.bfloat16, generator=gen) * 2.0
        labels = torch.randint(0, 138, (1, 8), generator=gen)

        raw_max = F.linear(x, w).float().abs().max().item()
        if raw_max <= 90.0:
            findings.append(f"premise: raw_max {raw_max} <= 90")

        rx = x.clone().requires_grad_(True)
        raw = F.linear(rx, w)
        capped = torch.tanh(raw.double() / 30.0) * 30.0
        r_loss = ForCausalLMLoss(capped, labels, vocab_size=138)
        r_loss.backward()

        mx = x.clone().requires_grad_(True)
        m_loss = ForCausalLMLoss(F.linear(mx, w).float(), labels, vocab_size=138)
        m_loss.backward()
        if _rel_err(mx.grad, rx.grad) <= 0.5:
            findings.append("premise: softcap did not move dx substantially")

        fx = x.clone().requires_grad_(True)
        f_loss, _ = fused_softcap_cross_entropy(fx, w, labels, softcap=30.0, return_token_accuracy=True)
        f_loss.backward()
        loss_rel = abs(f_loss.item() - r_loss.item()) / r_loss.item()
        dx_rel = _rel_err(fx.grad, rx.grad)
        if loss_rel >= 1e-5:
            findings.append(f"saturated loss rel {loss_rel:.3e} >= 1e-5")
        if dx_rel >= 1.5e-2:
            findings.append(f"saturated dx rel {dx_rel:.3e} >= 1.5e-2")
    finally:
        lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE = orig_max_block
    return findings


def fused_ce_edge_cases_findings() -> list[str]:
    """All-ignored batches return 0.0 (matching Liger CE), out-of-range labels raise IndexError, 100% supervised
    shift_labels, cross-tile argmax ties, no_grad skipping dW on trainable heads, and direct ignore_index kernel row."""
    findings: list[str] = []
    orig_max_block = lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE
    lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE = 64
    try:
        gen = torch.Generator().manual_seed(37)
        x = torch.randn(2, 6, 32, dtype=torch.bfloat16, generator=gen)
        w = torch.randn(138, 32, dtype=torch.bfloat16, generator=gen) * 0.2

        # 1. All-ignored with num_items_in_batch=None -> 0.0 loss (matching Liger CE), exact zero grads, 0.0 accuracy.
        all_ign = torch.full((2, 6), -100, dtype=torch.long)
        fx, fw = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        loss_mean, acc_zero = fused_softcap_cross_entropy(fx, fw, all_ign, softcap=30.0, return_token_accuracy=True)
        loss_mean.backward()
        if loss_mean.item() != 0.0 or acc_zero is None or acc_zero.item() != 0.0:
            findings.append(f"all-ignored mean: loss={loss_mean.item()} acc={acc_zero}")
        if not ((fx.grad == 0).all() and (fw.grad == 0).all()):
            findings.append("all-ignored mean: non-zero grads")

        # 2. All-ignored with num_items_in_batch=12 -> 0.0 loss, exact zero grads.
        fx, fw = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        loss_zero, _ = fused_softcap_cross_entropy(
            fx, fw, all_ign, softcap=30.0, num_items_in_batch=12, return_token_accuracy=True
        )
        loss_zero.backward()
        if loss_zero.item() != 0.0 or not ((fx.grad == 0).all() and (fw.grad == 0).all()):
            findings.append(f"all-ignored num_items=12: loss={loss_zero.item()} or non-zero grads")

        # 3. Out-of-range targets (in pad range [V, v_pad), past v_pad, or negative != ignore_index) fail loudly.
        for bad_target in (138, 141, 200, -1, -101):
            bad_labels = torch.full((2, 6), -100, dtype=torch.long)
            bad_labels[0, 2] = bad_target
            try:
                fused_softcap_cross_entropy(x, w, shift_labels=bad_labels, softcap=30.0)
                findings.append(f"out-of-range target {bad_target} did not raise IndexError")
            except IndexError as exc:
                msg = str(exc)
                if "138" not in msg or str(bad_target) not in msg:
                    findings.append(f"out-of-range message missing target/vocab: {msg}")

        # 4. 100% supervised shift_labels (all_supervised fast path, no index_select/index_copy).
        shift_l = torch.randint(0, 138, (2, 6), generator=gen)
        rx, rw = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        r_loss, r_acc = _ref_softcap_ce(rx, rw, shift_labels=shift_l, softcap=30.0)
        r_loss.backward()
        fx, fw = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        f_loss, f_acc = fused_softcap_cross_entropy(
            fx, fw, shift_labels=shift_l, softcap=30.0, return_token_accuracy=True, chunk_rows=4
        )
        f_loss.backward()
        loss_rel = abs(f_loss.item() - r_loss.item()) / max(abs(r_loss.item()), 1e-6)
        if loss_rel >= 1e-5:
            findings.append(f"all_supervised loss rel {loss_rel:.3e} >= 1e-5")
        if f_acc is None or abs(f_acc.item() - r_acc.item()) >= 1e-6:
            findings.append("all_supervised acc mismatch")
        if _rel_err(fx.grad, rx.grad) >= 1.5e-2 or _rel_err(fw.grad, rw.grad) >= 1.5e-2:
            findings.append("all_supervised grad mismatch")

        # 5. Exact cross-tile argmax ties break to lowest index (matching torch.argmax).
        tie_w = torch.zeros(138, 32, dtype=torch.bfloat16)
        tie_w[17, 0] = 5.0
        tie_w[95, 0] = 5.0
        tie_x = torch.zeros(1, 2, 32, dtype=torch.bfloat16)
        tie_x[0, 0, 0] = 1.0
        _, acc_low = fused_softcap_cross_entropy(
            tie_x, tie_w, shift_labels=torch.tensor([[17, -100]]), softcap=30.0, return_token_accuracy=True
        )
        _, acc_high = fused_softcap_cross_entropy(
            tie_x, tie_w, shift_labels=torch.tensor([[95, -100]]), softcap=30.0, return_token_accuracy=True
        )
        if acc_low is None or acc_low.item() != 1.0 or acc_high is None or acc_high.item() != 0.0:
            findings.append(f"argmax tie break wrong: low={acc_low} high={acc_high}")

        # 6. Eval / no_grad with trainable weight skips WRITE_GRAD and dW GEMMs (only 2 fwd split GEMMs, not 4).
        x_nc = x.transpose(0, 1).contiguous().transpose(0, 1)
        if x_nc.is_contiguous():
            findings.append("premise: x_nc should be non-contiguous")
        labels = torch.randint(0, 138, (2, 6), generator=gen)
        labels[0, :2] = -100
        trainable_w = nn.Parameter(w.clone())
        mm_count = 0
        orig_mm = torch.mm

        def _counting_mm(*args, **kwargs):
            nonlocal mm_count
            mm_count += 1
            return orig_mm(*args, **kwargs)

        with torch.no_grad():
            r_eval_loss, r_eval_acc = _ref_softcap_ce(x_nc, trainable_w, labels, softcap=30.0)
            torch.mm = _counting_mm
            try:
                f_eval_loss, f_eval_acc = fused_softcap_cross_entropy(
                    x_nc, trainable_w, labels, softcap=30.0, return_token_accuracy=True
                )
            finally:
                torch.mm = orig_mm
        eval_rel = abs(f_eval_loss.item() - r_eval_loss.item()) / max(abs(r_eval_loss.item()), 1e-6)
        if eval_rel >= 1e-5:
            findings.append(f"no_grad loss rel {eval_rel:.3e} >= 1e-5")
        if f_eval_acc is None or abs(f_eval_acc.item() - r_eval_acc.item()) >= 1e-6:
            findings.append("no_grad acc mismatch")
        if mm_count != 2:
            findings.append(f"no_grad with trainable head ran {mm_count} torch.mm calls (expected 2 forward-only)")

        # 7. fp16 weights are refused by fused_softcap_cross_entropy so fp16 heads route to aligned logits.
        x_fp16 = torch.randn(1, 8, 64, dtype=torch.float16, generator=gen)
        w_fp16 = torch.randn(138, 64, dtype=torch.float16, generator=gen)
        try:
            fused_softcap_cross_entropy(x_fp16, w_fp16, labels[:1, :8], softcap=30.0)
            findings.append("fp16 fused_softcap_cross_entropy did not raise ValueError")
        except ValueError as exc:
            if "GradScaler" not in str(exc):
                findings.append(f"unexpected fp16 ValueError: {exc}")
    finally:
        lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE = orig_max_block
    return findings


def fused_ce_wiring_findings(class_name: str) -> list[str]:
    """One Inkling 2 CausalLM / ConditionalGeneration class wires fused softcap-CE through the production precheck
    (monkeypatching only the CUDA device check), preserves ``token_accuracy`` through ``convert_to_fp32``, matches
    ``skip_logits=False`` loss and gradients, and feeds ``DistributedSFTTrainer._record_loss_metrics``."""
    findings: list[str] = []
    apply_inkling2_patches()
    orig_max_block = lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE
    orig_cuda_ready = inkling2_family._is_fused_ce_cuda_ready
    orig_supports = inkling2_family.supports_fused_softcap_ce
    lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE = 64
    inkling2_family._is_fused_ce_cuda_ready = _cpu_fused_ce_ready
    inkling2_family.supports_fused_softcap_ce = _cpu_supports_fused_ce
    try:
        model_cls, model = _build_inkling2_model(class_name)
        model.train()
        model.lm_head.weight.requires_grad_(False)
        if "skip_logits" not in inspect.signature(model_cls.forward).parameters:
            findings.append(f"{class_name}: skip_logits missing from forward signature")

        gen = torch.Generator().manual_seed(53)
        ids = torch.randint(0, 138, (2, 10), generator=gen)
        labels = ids.clone()
        labels[0, :4] = -100

        # Without Liger applied, skip_logits=None keeps full logits.
        plain = model(input_ids=ids, labels=labels, use_cache=False)
        if plain.logits is None or plain.logits.shape != (2, 10, 138):
            findings.append(f"{class_name}: un-stamped forward did not keep full logits")

        # With Liger applied (stamped run-scoped via shared constant), training engages fused CE.
        set_config_field_run_scoped(model.config, LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": True, "rms_norm": True})
        model.zero_grad(set_to_none=True)
        fused = model(input_ids=ids, labels=labels, use_cache=False, num_items_in_batch=14)
        if fused.logits is not None:
            findings.append(f"{class_name}: failed to skip logits")
        if getattr(fused, "token_accuracy", None) is None:
            findings.append(f"{class_name}: missing token_accuracy")
        else:
            converted = convert_to_fp32(fused)
            if getattr(converted, "token_accuracy", None) is None or "token_accuracy" not in converted:
                findings.append(f"{class_name}: accelerate convert_to_fp32 dropped token_accuracy")
        fused.loss.backward()
        fused_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

        # Explicit skip_logits=False returns full logits and matching loss & gradients.
        model.zero_grad(set_to_none=True)
        unfused = model(input_ids=ids, labels=labels, use_cache=False, num_items_in_batch=14, skip_logits=False)
        if unfused.logits is None or unfused.logits.shape != (2, 10, 138):
            findings.append(f"{class_name}: skip_logits=False did not return full logits")
        unfused.loss.backward()
        unfused_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

        loss_rel = abs(fused.loss.item() - unfused.loss.item()) / max(abs(unfused.loss.item()), 1e-6)
        if loss_rel >= 1e-5:
            findings.append(f"{class_name}: loss rel {loss_rel:.3e} >= 1e-5")
        shift_l = labels[:, 1:]
        mask = shift_l != -100
        want_acc = ((unfused.logits[:, :-1].argmax(dim=-1) == shift_l) & mask).sum().float() / mask.sum().float()
        if abs(fused.token_accuracy.item() - want_acc.item()) >= 1e-6:
            findings.append(f"{class_name}: token_accuracy mismatch")
        if fused_grads.keys() != unfused_grads.keys():
            findings.append(f"{class_name}: grad key sets differ")
        else:
            for name, fg in fused_grads.items():
                rel = _rel_err(fg, unfused_grads[name])
                if rel >= 3e-2:
                    findings.append(f"{class_name}: grad mismatch on {name} ({rel:.3e})")

        wm = WorldMetrics()
        _record_loss_metrics(wm, fused, {"input_ids": ids}, labels, cp_shard=None, training=True)
        flushed = wm.flush()
        if "mean_token_accuracy" not in flushed or "entropy" in flushed:
            findings.append(f"{class_name}: unexpected WorldMetrics keys {sorted(flushed)}")
        elif abs(flushed["mean_token_accuracy"] - want_acc.item()) >= 1e-6:
            findings.append(f"{class_name}: WorldMetrics mean_token_accuracy mismatch")
    finally:
        lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE = orig_max_block
        inkling2_family._is_fused_ce_cuda_ready = orig_cuda_ready
        inkling2_family.supports_fused_softcap_ce = orig_supports
    return findings


def fused_ce_guard_findings() -> list[str]:
    """Production guards in ``_reject_unsupported_fused_ce_options`` and ``_find_fused_ce_head`` run unmodified
    (only the CUDA device check is bypassed on CPU), including fp16 routing under a 65536 GradScaler loss scale."""
    findings: list[str] = []
    apply_inkling2_patches()
    orig_max_block = lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE
    orig_cuda_ready = inkling2_family._is_fused_ce_cuda_ready
    orig_supports = inkling2_family.supports_fused_softcap_ce
    lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE = 64
    inkling2_family._is_fused_ce_cuda_ready = _cpu_fused_ce_ready
    inkling2_family.supports_fused_softcap_ce = _cpu_supports_fused_ce
    try:
        _, model = _build_inkling2_model("Inkling2LoopForConditionalGeneration")
        gen = torch.Generator().manual_seed(53)
        ids = torch.randint(0, 138, (2, 10), generator=gen)
        labels = ids.clone()
        labels[0, :4] = -100
        shift_labels = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()

        set_config_field_run_scoped(model.config, LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": True})

        try:
            model(input_ids=ids, use_cache=False, skip_logits=True)
            findings.append("skip_logits=True without labels did not raise")
        except ValueError as exc:
            if "skip_logits is True" not in str(exc):
                findings.append(f"unexpected skip_logits error: {exc}")

        try:
            model.train()(input_ids=ids, labels=labels, use_cache=False, use_token_scaling=True)
            findings.append("use_token_scaling=True did not raise")
        except ValueError as exc:
            if "does not support use_token_scaling" not in str(exc):
                findings.append(f"unexpected use_token_scaling error: {exc}")

        # TP/CP/PP sets cross_entropy=False -> stays unfused.
        set_config_field_run_scoped(model.config, LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": False})
        if model.train()(input_ids=ids, labels=labels, use_cache=False).logits is None:
            findings.append("cross_entropy=False unexpectedly fused")

        set_config_field_run_scoped(model.config, LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": True})

        # Eval with skip_logits=None stays unfused; eval with skip_logits=True fuses cleanly.
        with torch.no_grad():
            if model.eval()(input_ids=ids, labels=labels, use_cache=False).logits is None:
                findings.append("eval skip_logits=None unexpectedly fused")
            eval_fused = model.eval()(input_ids=ids, labels=labels, use_cache=False, skip_logits=True)
            if eval_fused.logits is not None or eval_fused.loss is None or eval_fused.token_accuracy is None:
                findings.append("eval skip_logits=True failed to fuse")

        # shift_labels without labels: implicit skip_logits=None stays unfused (matches upstream); explicit True fuses.
        model.train()
        shift_only = model(input_ids=ids, shift_labels=shift_labels, use_cache=False)
        if shift_only.logits is None:
            findings.append("shift_labels without labels unexpectedly fused on skip_logits=None")
        shift_explicit = model(input_ids=ids, shift_labels=shift_labels, use_cache=False, skip_logits=True)
        if shift_explicit.logits is not None or shift_explicit.loss is None:
            findings.append("shift_labels with skip_logits=True failed to fuse")

        # Production fallback guards: logits_to_keep, label_smoothing, use_cache, return_dict=False, custom
        # loss_function, past_key_values, fp16 + GradScaler 65536, post-backbone mismatch, and subclassed head.
        if model(input_ids=ids, labels=labels[:, -4:], use_cache=False, logits_to_keep=4).logits is None:
            findings.append("logits_to_keep=4 failed to fall back")
        if model(input_ids=ids, labels=labels, use_cache=False, label_smoothing=0.1).logits is None:
            findings.append("label_smoothing=0.1 failed to fall back")
        if model(input_ids=ids, labels=labels, use_cache=True).logits is None:
            findings.append("use_cache=True failed to fall back")
        if (
            inkling2_family._find_fused_ce_head(
                model, use_cache=False, cache=None, logits_to_keep=0, kwargs={"past_key_values": object()}
            )
            is not None
        ):
            findings.append("past_key_values failed to fall back")
        if (
            inkling2_family._find_fused_ce_head(model, use_cache=False, cache=object(), logits_to_keep=0, kwargs={})
            is not None
        ):
            findings.append("cache failed to fall back")
        orig_loss_fn = model.loss_function
        model.loss_function = lambda **kw: ForCausalLMLoss(**kw)
        try:
            if model(input_ids=ids, labels=labels, use_cache=False).logits is None:
                findings.append("custom loss_function failed to fall back")
        finally:
            model.loss_function = orig_loss_fn
        tuple_out = model(input_ids=ids, labels=labels, use_cache=False, return_dict=False)
        if not isinstance(tuple_out, tuple) or tuple_out[1] is None:
            findings.append("return_dict=False failed to fall back to tuple with logits")

        # fp16 model routes to the aligned-logits path even with Liger cross_entropy stamped, so GradScaler 65536
        # never underflows d_logits or dX.
        _, fp16_model = _build_inkling2_model("Inkling2LoopForConditionalGeneration")
        fp16_model = fp16_model.to(dtype=torch.float16).train()
        set_config_field_run_scoped(fp16_model.config, LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": True})
        fp16_out = fp16_model(input_ids=ids, labels=labels, use_cache=False)
        if fp16_out.logits is None or getattr(fp16_out, "token_accuracy", None) is not None:
            findings.append("fp16 model unexpectedly engaged fused softcap CE instead of aligned-logits path")
        # 2048 supervised tokens at loss scale 65536: the routed fp16 logits path must stay accurate vs fp64.
        n_sup_fp16 = 2048
        h_fp16 = torch.randn(1, n_sup_fp16 + 1, 64, dtype=torch.float16, generator=gen) * 0.5
        w_fp16 = torch.randn(502, 64, dtype=torch.float16, generator=gen) * 0.1
        y_fp16 = torch.randint(0, 502, (1, n_sup_fp16 + 1), generator=gen)
        hx = h_fp16.clone().requires_grad_(True)
        logits_fp16 = torch.tanh(F.linear(hx, w_fp16).float() / 30.0) * 30.0
        (ForCausalLMLoss(logits_fp16, y_fp16, vocab_size=502) * 65536.0).backward()
        hx64 = h_fp16.double().requires_grad_(True)
        logits64 = torch.tanh(F.linear(hx64, w_fp16.double()) / 30.0) * 30.0
        (ForCausalLMLoss(logits64, y_fp16, vocab_size=502) * 65536.0).backward()
        assert hx.grad is not None and hx64.grad is not None
        fp16_err = _rel_err(hx.grad, hx64.grad)
        if fp16_err >= 1e-3:
            findings.append(f"fp16 GradScaler 65536 dX rel err {fp16_err:.3e} >= 1e-3")

        # Post-backbone fallback in _finish_head_after_backbone when supports_fused_softcap_ce returns False.
        inkling2_family.supports_fused_softcap_ce = lambda _h, _w: False
        post_fb = model(input_ids=ids, labels=labels, use_cache=False)
        if post_fb.logits is None or post_fb.loss is None or getattr(post_fb, "token_accuracy", None) is not None:
            findings.append("post-backbone fallback did not return logits + loss without token_accuracy")
        inkling2_family.supports_fused_softcap_ce = _cpu_supports_fused_ce

        class _WrappedHead(nn.Linear):
            pass

        model.lm_head = _WrappedHead(model.lm_head.in_features, 138, bias=False, dtype=torch.bfloat16)
        if model(input_ids=ids, labels=labels, use_cache=False).logits is None:
            findings.append("subclassed lm_head failed to fall back")
    finally:
        lm_head_mod._FUSED_CE_MAX_BLOCK_SIZE = orig_max_block
        inkling2_family._is_fused_ce_cuda_ready = orig_cuda_ready
        inkling2_family.supports_fused_softcap_ce = orig_supports
    return findings


def residual_softmax_bwd_prep_findings(q_count: int) -> list[str]:
    """Fused softmax+wr and 14-in-1 backward prep kernels match fp64 references across Inkling 2 block counts."""
    findings: list[str] = []
    n_tokens, hidden = 23, 64
    alpha = 1.0 / math.sqrt(hidden)
    for k_prev in (0, 1, 4, 8, 15):
        gen = torch.Generator().manual_seed(17 + q_count * 31 + k_prev)
        k_total = k_prev + 1

        logits = torch.randn(n_tokens, k_total, q_count, dtype=torch.float32, generator=gen) * 1.5
        inv_rms = torch.rand(n_tokens, k_total, dtype=torch.float32, generator=gen) * 0.8 + 0.2
        gw = torch.randn(n_tokens, k_total, q_count, dtype=torch.float32, generator=gen)

        z64, r64, gw64 = logits.double(), inv_rms.double(), gw.double()
        w_ref = torch.softmax(z64, dim=-2)
        wr_ref = w_ref * r64.unsqueeze(-1)
        mu_ref = (w_ref * gw64).sum(dim=-2, keepdim=True)
        gz_ref = w_ref * (gw64 - mu_ref)
        cr2_ref = (((w_ref * gw64 + gz_ref * z64).sum(dim=-1) / hidden) * (r64 * r64)).float()
        rw_ref = (r64.unsqueeze(-1) * w_ref).float()
        ragz_ref = ((r64 * alpha).unsqueeze(-1) * gz_ref).float()

        w_out = torch.empty_like(logits)
        wr_out = torch.empty_like(logits)
        inkling2_residuals._attn_res_fwd_softmax_wr_kernel[(2,)](
            logits, inv_rms, w_out, wr_out, n_tokens, k_prev, Q=q_count, BK=16, ROWS=16, num_warps=4
        )
        if _rel_err(w_out, w_ref) >= 1e-6:
            findings.append(f"Q={q_count} K={k_total}: w_out rel {_rel_err(w_out, w_ref):.3e}")
        if _rel_err(wr_out, wr_ref) >= 1e-6:
            findings.append(f"Q={q_count} K={k_total}: wr_out rel {_rel_err(wr_out, wr_ref):.3e}")

        cr2_out = torch.empty(n_tokens, k_total, dtype=torch.float32)
        rw_out = torch.empty_like(gw)
        ragz_out = torch.empty_like(gw)
        inkling2_residuals._attn_res_bwd_prep_kernel[(2,)](
            logits,
            w_out,
            inv_rms,
            gw,
            cr2_out,
            rw_out,
            ragz_out,
            n_tokens,
            k_prev,
            1.0 / hidden,
            alpha,
            Q=q_count,
            BK=16,
            ROWS=16,
            num_warps=4,
        )
        if _rel_err(cr2_out, cr2_ref) >= 1e-5:
            findings.append(f"Q={q_count} K={k_total}: cr2_out rel {_rel_err(cr2_out, cr2_ref):.3e}")
        if _rel_err(rw_out, rw_ref) >= 1e-6:
            findings.append(f"Q={q_count} K={k_total}: rw_out rel {_rel_err(rw_out, rw_ref):.3e}")
        if _rel_err(ragz_out, ragz_ref) >= 1e-5:
            findings.append(f"Q={q_count} K={k_total}: ragz_out rel {_rel_err(ragz_out, ragz_ref):.3e}")
    return findings


def residual_prep_seam_findings(k_prev: int) -> list[str]:
    """``_FusedAttentionResidual`` routes ``K <= 16`` through the fused Triton softmax/bwd-prep kernels and ``K > 16``
    through the PyTorch fallback, matching fp64 forward and backward across both seams."""
    findings: list[str] = []
    gen = torch.Generator().manual_seed(41 + k_prev)
    B, T, H, Q = 1, 7, 32, 3
    k_total = k_prev + 1
    blk = torch.randn(B, T, k_prev, H, dtype=torch.bfloat16, generator=gen)
    part = torch.randn(B, T, H, dtype=torch.float32, generator=gen)
    q = torch.randn(Q, H, dtype=torch.bfloat16, generator=gen)
    dout = torch.randn(Q, B, T, H, dtype=torch.float32, generator=gen)

    def fake_fwd_stats(_dev, _grid, _key, args, _kw=None):
        b_t, p_t, q_t, inv_rms, logits, _n, _kp, hid, eps, alpha, _q, _bd = args
        stacked = torch.cat([b_t.float(), p_t.float().unsqueeze(-2)], dim=-2)
        r = torch.rsqrt(stacked.pow(2).mean(-1) + eps)
        inv_rms.copy_(r)
        logits.copy_((stacked @ q_t.float().T) * (r.unsqueeze(-1) * alpha))

    def fake_fwd_combine(_dev, _grid, _key, args, _kw=None):
        b_t, p_t, wr, out, _n, _kp, _hid, _q, q_first, _bd = args
        stacked = torch.cat([b_t.float(), p_t.float().unsqueeze(-2)], dim=-2)
        y = wr.transpose(-1, -2) @ stacked
        out.copy_(y.movedim(-2, 0) if q_first else y)

    def fake_bwd_gw(_dev, _grid, _key, args, _kw=None):
        b_t, p_t, inv_rms, dy, gw, _n, _kp, _hid, _q, q_first, _bd = args
        stacked = torch.cat([b_t.float(), p_t.float().unsqueeze(-2)], dim=-2)
        dy_nq = dy.movedim(0, -2) if q_first else dy
        gw.copy_((stacked @ dy_nq.transpose(-1, -2)) * inv_rms.unsqueeze(-1))

    def fake_bwd_grad(_dev, _grid, _key, args, _kw=None):
        b_t, p_t, q_t, dy, rw, ragz, cr2, dblk, dpart, _n, kp, _hid, _q, q_first, _bd = args
        stacked = torch.cat([b_t.float(), p_t.float().unsqueeze(-2)], dim=-2)
        dy_nq = dy.movedim(0, -2) if q_first else dy
        gs = rw @ dy_nq + ragz @ q_t.float() - cr2.unsqueeze(-1) * stacked
        if kp > 0:
            dblk.copy_(gs[:, :kp].to(dblk.dtype))
        dpart.copy_(gs[:, -1].to(dpart.dtype))

    prep_calls = {"fwd": 0, "bwd": 0}
    orig_fwd_stats = inkling2_residuals._launch_attn_res_fwd_stats
    orig_fwd_combine = inkling2_residuals._launch_attn_res_fwd_combine
    orig_bwd_gw = inkling2_residuals._launch_attn_res_bwd_gw
    orig_bwd_grad = inkling2_residuals._launch_attn_res_bwd_grad
    orig_fwd_prep = inkling2_residuals._launch_attn_res_fwd_softmax_wr
    orig_bwd_prep = inkling2_residuals._launch_attn_res_bwd_prep

    def spy_fwd_prep(*args, **kwargs):
        prep_calls["fwd"] += 1
        return orig_fwd_prep(*args, **kwargs)

    def spy_bwd_prep(*args, **kwargs):
        prep_calls["bwd"] += 1
        return orig_bwd_prep(*args, **kwargs)

    inkling2_residuals._launch_attn_res_fwd_stats = fake_fwd_stats
    inkling2_residuals._launch_attn_res_fwd_combine = fake_fwd_combine
    inkling2_residuals._launch_attn_res_bwd_gw = fake_bwd_gw
    inkling2_residuals._launch_attn_res_bwd_grad = fake_bwd_grad
    inkling2_residuals._launch_attn_res_fwd_softmax_wr = spy_fwd_prep
    inkling2_residuals._launch_attn_res_bwd_prep = spy_bwd_prep
    try:
        rb, rp, rq = blk.double().requires_grad_(), part.double().requires_grad_(), q.double().requires_grad_()
        stacked = torch.cat([rb, rp.unsqueeze(-2)], dim=-2)
        normed = stacked * torch.rsqrt(stacked.pow(2).mean(-1, keepdim=True) + 1e-6)
        w = (normed @ rq.T * (H**-0.5)).softmax(dim=-2)
        rout = (w.transpose(-1, -2) @ normed).movedim(-2, 0)
        rout.backward(dout.double())

        fb, fp, fq = blk.clone().requires_grad_(), part.clone().requires_grad_(), q.clone().requires_grad_()
        fout = fused_attention_residual(fb, fp, fq, 1e-6, query_first=True)
        fout.backward(dout)

        expected_calls = 1 if k_total <= inkling2_residuals._PREP_MAX_K else 0
        if prep_calls != {"fwd": expected_calls, "bwd": expected_calls}:
            findings.append(f"K={k_total}: prep_calls={prep_calls} expected={expected_calls}")
        if _rel_err(fout, rout) >= 1e-4:
            findings.append(f"K={k_total}: fout rel {_rel_err(fout, rout):.3e}")
        if k_prev > 0 and _rel_err(fb.grad, rb.grad) >= 2e-2:
            findings.append(f"K={k_total}: dblk rel {_rel_err(fb.grad, rb.grad):.3e}")
        if _rel_err(fp.grad, rp.grad) >= 1e-4:
            findings.append(f"K={k_total}: dpart rel {_rel_err(fp.grad, rp.grad):.3e}")
        if _rel_err(fq.grad, rq.grad) >= 2e-2:
            findings.append(f"K={k_total}: dq rel {_rel_err(fq.grad, rq.grad):.3e}")
    finally:
        inkling2_residuals._launch_attn_res_fwd_stats = orig_fwd_stats
        inkling2_residuals._launch_attn_res_fwd_combine = orig_fwd_combine
        inkling2_residuals._launch_attn_res_bwd_gw = orig_bwd_gw
        inkling2_residuals._launch_attn_res_bwd_grad = orig_bwd_grad
        inkling2_residuals._launch_attn_res_fwd_softmax_wr = orig_fwd_prep
        inkling2_residuals._launch_attn_res_bwd_prep = orig_bwd_prep
    return findings
