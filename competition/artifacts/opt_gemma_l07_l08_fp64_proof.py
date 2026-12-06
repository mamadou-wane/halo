#!/usr/bin/env python
"""Layer-local plain-PyTorch fp64 and bf16 backward check for Gemma 4 16384x1 sliding layers (7 and 8).

Usage (from the Halo repository root):
    torchrun --standalone --nproc_per_node=2 \
        competition/artifacts/opt_gemma_l07_l08_fp64_proof.py \
        --out-json proof_summary.json \
        <sft_config.yaml> [extra sft.py args...]

Runs step 1 of the configured Gemma 4 training launch, captures on every rank for the selected
sliding-window decoder layers (sliding layers only; global layers have no v_proj):
  - layer input hidden_states, output hidden_states, position_embeddings, attention_mask, position_ids
  - forced top_k_index and top_k_weights (hooked on layer.experts rather than layer.router so the
    fused router remains active during step 1)
  - dL/dh_out and dL/dh_in via tensor hooks on h_out and h_in
  - gathered full layer weights and full step-1 run gradients (FSDP2 full_tensor + EP all_gather)

Then frees the full model and recomputes each sliding layer locally on every rank using a
plain-PyTorch re-implementation of stock HF Gemma 4 layer math (not HF's module classes):
  (a) pure fp64 (chunked exact sliding-window attention, forced top_k_index with router gradients
      flowing through the top-k softmax)
  (b) bf16 noise floor (fp32 internal RMSNorm/softmax, forced top_k_index)

Compares dL/dh_in (overall relative L2 and top-10 largest-|dL/dh_in| tokens), all per-parameter
gradients across both layers, and reports pre-norm RMS of raw Q, raw K (min over heads), and
attention output before post_attention_layernorm for those top-10 tokens.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import logging
import os
import runpy
import sys
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import Trainer

from halo.trainers.parallelism.grad_clipping import GradientClippingMixin

logger = logging.getLogger(__name__)


class _CaptureComplete(BaseException):
    """Raised after step-1 backward and tensor capture to skip the optimizer step."""


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 2
) -> torch.Tensor:
    return (x * cos.unsqueeze(unsqueeze_dim)) + (_rotate_half(x) * sin.unsqueeze(unsqueeze_dim))


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, num_kv_heads, n_rep, slen, head_dim)
        .reshape(batch, num_kv_heads * n_rep, slen, head_dim)
    )


def _rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    pure_fp64: bool,
) -> torch.Tensor:
    if pure_fp64:
        xf = x.to(torch.float64)
        mean_sq = xf.pow(2).mean(-1, keepdim=True) + eps
        y = xf * torch.pow(mean_sq, -0.5)
        if weight is not None:
            y = y * weight.to(torch.float64)
        return y
    # Stock HF Gemma4RMSNorm: fp32 internal norm and scale multiply, then cast back to x.dtype.
    xf = x.float()
    mean_sq = xf.pow(2).mean(-1, keepdim=True) + eps
    y = xf * torch.pow(mean_sq, -0.5)
    if weight is not None:
        y = y * weight.float()
    return y.type_as(x)


def _chunked_sliding_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: torch.Tensor | None,
    sliding_window: int,
    scaling: float,
    *,
    pure_fp64: bool,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Exact causal sliding-window attention (matching stock HF mask/scores) in chunked memory."""
    _bsz, n_heads, seq_len, _head_dim = q.shape
    n_kv = k.shape[1]
    k_rep = _repeat_kv(k, n_heads // n_kv)
    v_rep = _repeat_kv(v, n_heads // n_kv)
    device = q.device
    out_chunks = []
    for q_start in range(0, seq_len, chunk_size):
        q_end = min(seq_len, q_start + chunk_size)
        k_start = max(0, q_start - sliding_window + 1)
        k_end = q_end
        q_c = q[:, :, q_start:q_end, :]
        k_c = k_rep[:, :, k_start:k_end, :]
        v_c = v_rep[:, :, k_start:k_end, :]
        scores = torch.matmul(q_c, k_c.transpose(-1, -2)) * scaling
        if attention_mask is not None:
            m_c = attention_mask[:, :, q_start:q_end, k_start:k_end]
            if m_c.dtype == torch.bool:
                scores = scores.masked_fill(~m_c, float("-inf"))
            else:
                scores = scores + m_c.to(scores.dtype)
        else:
            q_idx = torch.arange(q_start, q_end, device=device)[:, None]
            k_idx = torch.arange(k_start, k_end, device=device)[None, :]
            valid = (q_idx >= k_idx) & ((q_idx - k_idx) < sliding_window)
            scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
        if pure_fp64:
            probs = F.softmax(scores, dim=-1, dtype=torch.float64)
            out_c = torch.matmul(probs, v_c)
        else:
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(v_c.dtype)
            out_c = torch.matmul(probs, v_c)
        out_chunks.append(out_c)
    return torch.cat(out_chunks, dim=2)


def _recompute_layer(
    cap: dict[str, Any],
    *,
    pure_fp64: bool,
) -> dict[str, Any]:
    """Rebuild one Gemma4TextDecoderLayer in pure fp64 or stock bf16 and run forward + backward."""
    dtype = torch.float64 if pure_fp64 else torch.bfloat16
    device = cap["h_in"].device
    meta = cap["meta"]
    w_src = cap["weights"]

    params: dict[str, torch.Tensor] = {
        pname: tensor.to(device=device, dtype=dtype).detach().clone().requires_grad_(True)
        for pname, tensor in w_src.items()
    }

    h_in = cap["h_in"].to(device=device, dtype=dtype).detach().clone().requires_grad_(True)
    cos = cap["cos"].to(device=device, dtype=dtype)
    sin = cap["sin"].to(device=device, dtype=dtype)
    attn_mask = cap["attention_mask"]
    if attn_mask is not None:
        attn_mask = attn_mask.to(device=device)
    forced_idx = cap["top_k_index"].to(device=device, dtype=torch.long)
    dL_dh_out = cap["dL_dh_out"].to(device=device, dtype=dtype)
    layer_scalar = cap["layer_scalar"].to(device=device, dtype=dtype)

    eps = float(meta["rms_norm_eps"])
    q_eps = float(meta["q_norm_eps"])
    k_eps = float(meta["k_norm_eps"])
    v_eps = float(meta["v_norm_eps"])
    router_eps = float(meta["router_norm_eps"])
    head_dim = int(meta["head_dim"])
    sliding_window = int(meta["sliding_window"])
    scaling = float(meta["scaling"])
    scalar_root_size = float(meta["scalar_root_size"])

    # --- 1. Attention block ---
    residual = h_in
    h_norm = _rms_norm(h_in, params["input_layernorm.weight"], eps, pure_fp64=pure_fp64)
    bsz, seq_len, hidden_size = h_norm.shape

    raw_q = F.linear(h_norm, params["self_attn.q_proj.weight"]).view(bsz, seq_len, -1, head_dim)
    raw_k = F.linear(h_norm, params["self_attn.k_proj.weight"]).view(bsz, seq_len, -1, head_dim)
    raw_v = F.linear(h_norm, params["self_attn.v_proj.weight"]).view(bsz, seq_len, -1, head_dim)

    with torch.no_grad():
        q_rms_per_head = torch.sqrt(raw_q[0].to(torch.float64).pow(2).mean(dim=-1))
        k_rms_per_head = torch.sqrt(raw_k[0].to(torch.float64).pow(2).mean(dim=-1))
        v_rms_per_head = torch.sqrt(raw_v[0].to(torch.float64).pow(2).mean(dim=-1))

    q_normed = _rms_norm(raw_q, params["self_attn.q_norm.weight"], q_eps, pure_fp64=pure_fp64)
    k_normed = _rms_norm(raw_k, params["self_attn.k_norm.weight"], k_eps, pure_fp64=pure_fp64)
    v_normed = _rms_norm(raw_v, None, v_eps, pure_fp64=pure_fp64)

    q_rot = _apply_rotary_pos_emb(q_normed, cos, sin, unsqueeze_dim=2).transpose(1, 2)
    k_rot = _apply_rotary_pos_emb(k_normed, cos, sin, unsqueeze_dim=2).transpose(1, 2)
    v_t = v_normed.transpose(1, 2)

    attn_raw = _chunked_sliding_attention(q_rot, k_rot, v_t, attn_mask, sliding_window, scaling, pure_fp64=pure_fp64)
    attn_flat = attn_raw.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
    attn_out = F.linear(attn_flat, params["self_attn.o_proj.weight"])

    with torch.no_grad():
        attn_out_rms = torch.sqrt(attn_out[0].to(torch.float64).pow(2).mean(dim=-1))
        h_in_rms = torch.sqrt(h_in[0].to(torch.float64).pow(2).mean(dim=-1))

    h_post_attn = _rms_norm(attn_out, params["post_attention_layernorm.weight"], eps, pure_fp64=pure_fp64)
    res1 = residual + h_post_attn

    # --- 2. Dense MLP branch ---
    h_mlp_in = _rms_norm(res1, params["pre_feedforward_layernorm.weight"], eps, pure_fp64=pure_fp64)
    mlp_gate = F.linear(h_mlp_in, params["mlp.gate_proj.weight"])
    mlp_up = F.linear(h_mlp_in, params["mlp.up_proj.weight"])
    h_mlp = F.linear(F.gelu(mlp_gate, approximate="tanh") * mlp_up, params["mlp.down_proj.weight"])
    h1 = _rms_norm(h_mlp, params["post_feedforward_layernorm_1.weight"], eps, pure_fp64=pure_fp64)

    # --- 3. MoE branch (forced top_k_index; router gradient still flows through top-k softmax) ---
    flat = res1.reshape(-1, hidden_size)
    r_normed = _rms_norm(flat, None, router_eps, pure_fp64=pure_fp64)
    r_scaled = r_normed * params["router.scale"] * scalar_root_size
    expert_scores = F.linear(r_scaled, params["router.proj.weight"])
    if pure_fp64:
        router_probs = F.softmax(expert_scores, dim=-1, dtype=torch.float64)
        top_k_w = router_probs.gather(-1, forced_idx)
        top_k_w = top_k_w / top_k_w.sum(dim=-1, keepdim=True)
        top_k_w = top_k_w * params["router.per_expert_scale"][forced_idx]
    else:
        router_probs = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
        top_k_w = router_probs.gather(-1, forced_idx)
        top_k_w = top_k_w / top_k_w.sum(dim=-1, keepdim=True)
        top_k_w = top_k_w * params["router.per_expert_scale"][forced_idx].float()

    h_e_in = _rms_norm(flat, params["pre_feedforward_layernorm_2.weight"], eps, pure_fp64=pure_fp64)
    gate_up_w = params["experts.gate_up_proj"]  # [E, H, 2M] matmul convention
    down_w = params["experts.down_proj"]  # [E, M, H] matmul convention
    num_experts = gate_up_w.shape[0]
    h2_flat = torch.zeros_like(h_e_in)
    with torch.no_grad():
        flat_e = forced_idx.reshape(-1)
        flat_tok = torch.arange(flat.shape[0], device=device).repeat_interleave(forced_idx.shape[1])
        flat_k = torch.arange(forced_idx.shape[1], device=device).repeat(flat.shape[0])
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        sorted_tok = flat_tok[order]
        sorted_k = flat_k[order]
        counts = torch.bincount(sorted_e, minlength=num_experts).tolist()

    offset = 0
    for e_idx, cnt in enumerate(counts):
        if cnt == 0:
            continue
        t_ids = sorted_tok[offset : offset + cnt]
        k_ids = sorted_k[offset : offset + cnt]
        offset += cnt
        x_e = h_e_in.index_select(0, t_ids)
        gu = x_e @ gate_up_w[e_idx]
        g_e, u_e = gu.chunk(2, dim=-1)
        act_e = F.gelu(g_e, approximate="tanh") * u_e
        y_e = act_e @ down_w[e_idx]
        w_e = top_k_w[t_ids, k_ids].unsqueeze(-1)
        y_e = y_e * w_e if pure_fp64 else (y_e.float() * w_e).to(h2_flat.dtype)
        h2_flat.index_add_(0, t_ids, y_e)

    h2 = _rms_norm(
        h2_flat.reshape(res1.shape), params["post_feedforward_layernorm_2.weight"], eps, pure_fp64=pure_fp64
    )
    h_ff = _rms_norm(h1 + h2, params["post_feedforward_layernorm.weight"], eps, pure_fp64=pure_fp64)
    h_out = (res1 + h_ff) * layer_scalar

    # --- 4. Backward ---
    h_out.backward(dL_dh_out)

    with torch.no_grad():
        tw_run = cap["top_k_weights"].to(device=device, dtype=torch.float64)
        tw_ref = top_k_w.detach().to(torch.float64)
        topk_w_rel = float((tw_ref - tw_run).norm().item() / max(tw_run.norm().item(), 1e-30))
        h_out_run = cap["h_out"].to(device=device, dtype=torch.float64)
        h_out_ref = h_out.detach().to(torch.float64)
        fwd_rel = float((h_out_ref - h_out_run).norm().item() / max(h_out_run.norm().item(), 1e-30))

    grads = {k: p.grad.detach().to(torch.float64) for k, p in params.items()}
    return {
        "dL_dh_in": h_in.grad.detach().to(torch.float64),
        "grads": grads,
        "fwd_rel_err": fwd_rel,
        "topk_w_rel_err": topk_w_rel,
        "q_rms_per_head": q_rms_per_head,
        "k_rms_per_head": k_rms_per_head,
        "v_rms_per_head": v_rms_per_head,
        "attn_out_rms": attn_out_rms,
        "h_in_rms": h_in_rms,
    }


def _gather_full_param(p: torch.Tensor, is_ep: bool, world: int) -> torch.Tensor:
    t = p.detach()
    if hasattr(t, "full_tensor"):
        return t.full_tensor().detach().clone()
    if is_ep and world > 1:
        parts = [torch.empty_like(t) for _ in range(world)]
        dist.all_gather(parts, t.contiguous())
        return torch.cat(parts, dim=0).detach().clone()
    return t.detach().clone()


def _install_hooks_and_capture(
    target_layers: tuple[int, ...],
    captured: dict[int, dict[str, Any]],
    meta_out: dict[str, Any],
) -> None:
    orig_compute = GradientClippingMixin._compute_global_grad_norm
    orig_training_step = Trainer.training_step
    installed = {"hooks": False}

    def wrapped_training_step(self, model, inputs, num_items_in_batch=None):
        if not installed["hooks"]:
            installed["hooks"] = True
            base_model = model
            while hasattr(base_model, "module"):
                base_model = base_model.module
            lm = base_model.model.language_model
            for li in target_layers:
                layer = lm.layers[li]
                rec: dict[str, Any] = {}
                captured[li] = rec

                def _make_pre(store: dict[str, Any]):
                    def _pre(_mod, args, kwargs):
                        if "h_in" in store:
                            return
                        h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                        store["h_in"] = h_in.detach().clone()
                        pos_emb = kwargs.get("position_embeddings")
                        store["cos"] = pos_emb[0].detach().clone()
                        store["sin"] = pos_emb[1].detach().clone()
                        am = kwargs.get("attention_mask")
                        store["attention_mask"] = am.detach().clone() if isinstance(am, torch.Tensor) else None
                        pid = kwargs.get("position_ids")
                        store["position_ids"] = pid.detach().clone() if isinstance(pid, torch.Tensor) else None

                        def _bwd_in(grad: torch.Tensor):
                            if "dL_dh_in" not in store:
                                store["dL_dh_in"] = grad.detach().clone()

                        h_in.register_hook(_bwd_in)

                    return _pre

                def _make_post(store: dict[str, Any]):
                    def _post(_mod, _args, output):
                        if "h_out" in store:
                            return
                        h_out = output[0] if isinstance(output, tuple) else output
                        store["h_out"] = h_out.detach().clone()

                        def _bwd_out(grad: torch.Tensor):
                            if "dL_dh_out" not in store:
                                store["dL_dh_out"] = grad.detach().clone()

                        h_out.register_hook(_bwd_out)

                    return _post

                def _make_experts_pre(store: dict[str, Any]):
                    def _epre(_mod, args):
                        if "top_k_index" in store:
                            return
                        store["top_k_index"] = args[1].detach().clone()
                        store["top_k_weights"] = args[2].detach().clone()

                    return _epre

                layer.register_forward_pre_hook(_make_pre(rec), with_kwargs=True)
                layer.register_forward_hook(_make_post(rec))
                layer.experts.register_forward_pre_hook(_make_experts_pre(rec))
                rec["layer_ref"] = layer
        return orig_training_step(self, model, inputs, num_items_in_batch)

    Trainer.training_step = wrapped_training_step

    def wrapped_compute(self, params):
        global_norm = orig_compute(self, params)
        gn_val = float(global_norm.detach().float().item())
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        meta_out["step1_global_norm"] = gn_val
        if rank == 0:
            logger.info("[proof] Step 1 global_grad_norm = %.4f", gn_val)
        for li in target_layers:
            rec = captured[li]
            layer = rec.pop("layer_ref")
            attn = layer.self_attn
            am = rec.get("attention_mask")
            rec["meta"] = {
                "layer_idx": li,
                "layer_type": getattr(attn, "layer_type", "unknown"),
                "head_dim": int(attn.head_dim),
                "sliding_window": int(attn.sliding_window),
                "scaling": float(attn.scaling),
                "is_kv_shared_layer": bool(attn.is_kv_shared_layer),
                "store_full_length_kv": bool(attn.store_full_length_kv),
                "rms_norm_eps": float(layer.input_layernorm.eps),
                "q_norm_eps": float(attn.q_norm.eps),
                "k_norm_eps": float(attn.k_norm.eps),
                "v_norm_eps": float(attn.v_norm.eps),
                "router_norm_eps": float(layer.router.norm.eps),
                "scalar_root_size": float(layer.router.scalar_root_size),
                "num_experts": int(layer.config.num_experts),
                "top_k_experts": int(layer.config.top_k_experts),
                "hidden_size_per_layer_input": int(layer.hidden_size_per_layer_input),
                "has_v_proj": attn.v_proj is not None,
                "attention_mask_shape": list(am.shape) if isinstance(am, torch.Tensor) else None,
                "attention_mask_dtype": str(am.dtype) if isinstance(am, torch.Tensor) else None,
            }
            rec["layer_scalar"] = _gather_full_param(layer.layer_scalar, False, world).cpu()
            weights_cpu: dict[str, torch.Tensor] = {}
            grads_cpu: dict[str, torch.Tensor] = {}
            for pname, p in layer.named_parameters():
                is_ep = pname.startswith("experts.")
                weights_cpu[pname] = _gather_full_param(p, is_ep, world).cpu()
                if p.grad is not None:
                    grads_cpu[pname] = _gather_full_param(p.grad, is_ep, world).cpu()
            rec["weights"] = weights_cpu
            rec["run_grads"] = grads_cpu
            for k in (
                "h_in",
                "h_out",
                "cos",
                "sin",
                "attention_mask",
                "position_ids",
                "top_k_index",
                "top_k_weights",
                "dL_dh_in",
                "dL_dh_out",
            ):
                if isinstance(rec.get(k), torch.Tensor):
                    rec[k] = rec[k].cpu()
        if dist.is_initialized():
            dist.barrier()
        raise _CaptureComplete()

    GradientClippingMixin._compute_global_grad_norm = wrapped_compute


def _analyze_and_report(
    target_layers: tuple[int, ...],
    captured: dict[int, dict[str, Any]],
    meta_out: dict[str, Any],
    out_json: str,
    min_grad_norm: float,
) -> None:
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    device = torch.device("cuda", torch.cuda.current_device())

    gn_val = meta_out.get("step1_global_norm", 0.0)
    if gn_val < min_grad_norm:
        raise RuntimeError(f"Gate failed: expected step-1 grad norm >= {min_grad_norm:.1f}, got {gn_val:.2f}")

    results_local: dict[str, Any] = {
        "rank": rank,
        "world_size": world,
        "step1_global_norm": gn_val,
        "layers": {},
    }

    for li in target_layers:
        t0 = time.time()
        cap = captured[li]
        cap_gpu = dict(cap)
        for k in (
            "h_in",
            "h_out",
            "cos",
            "sin",
            "attention_mask",
            "position_ids",
            "top_k_index",
            "top_k_weights",
            "dL_dh_in",
            "dL_dh_out",
            "layer_scalar",
        ):
            if isinstance(cap.get(k), torch.Tensor):
                cap_gpu[k] = cap[k].to(device=device)

        ref64 = _recompute_layer(cap_gpu, pure_fp64=True)
        ref16 = _recompute_layer(cap_gpu, pure_fp64=False)
        torch.cuda.synchronize()
        elapsed = time.time() - t0

        dL_in_run = cap_gpu["dL_dh_in"].to(torch.float64)
        dL_out_run = cap_gpu["dL_dh_out"].to(torch.float64)
        dL_in_64 = ref64["dL_dh_in"]
        dL_in_16 = ref16["dL_dh_in"]

        norm_out = float(dL_out_run.norm().item())
        norm_in_run = float(dL_in_run.norm().item())
        norm_in_64 = float(dL_in_64.norm().item())
        norm_in_16 = float(dL_in_16.norm().item())

        rel_run_vs_64 = float((dL_in_run - dL_in_64).norm().item() / max(norm_in_64, 1e-30))
        rel_16_vs_64 = float((dL_in_16 - dL_in_64).norm().item() / max(norm_in_64, 1e-30))
        rel_run_vs_16 = float((dL_in_run - dL_in_16).norm().item() / max(norm_in_16, 1e-30))

        tok_norm_run = dL_in_run[0].norm(dim=-1)
        tok_norm_64 = dL_in_64[0].norm(dim=-1)
        tok_norm_16 = dL_in_16[0].norm(dim=-1)
        tok_norm_out = dL_out_run[0].norm(dim=-1)
        tok_err_run_64 = (dL_in_run[0] - dL_in_64[0]).norm(dim=-1) / tok_norm_64.clamp_min(1e-30)
        tok_err_16_64 = (dL_in_16[0] - dL_in_64[0]).norm(dim=-1) / tok_norm_64.clamp_min(1e-30)

        _top10_vals, top10_idx = torch.topk(tok_norm_run, k=10)
        top10_list = []
        q_rms = ref64["q_rms_per_head"]
        k_rms = ref64["k_rms_per_head"]
        v_rms = ref64["v_rms_per_head"]
        attn_rms = ref64["attn_out_rms"]
        hin_rms = ref64["h_in_rms"]

        rms_context = {
            "q_min_head_rms_median": float(q_rms.min(dim=-1).values.median().item()),
            "q_min_head_rms_min_all": float(q_rms.min().item()),
            "k_min_head_rms_median": float(k_rms.min(dim=-1).values.median().item()),
            "k_min_head_rms_min_all": float(k_rms.min().item()),
            "v_min_head_rms_median": float(v_rms.min(dim=-1).values.median().item()),
            "attn_out_rms_median": float(attn_rms.median().item()),
            "attn_out_rms_min_all": float(attn_rms.min().item()),
            "h_in_rms_median": float(hin_rms.median().item()),
        }

        for idx_t in top10_idx.tolist():
            q_min, q_arg = q_rms[idx_t].min(dim=0)
            k_min, k_arg = k_rms[idx_t].min(dim=0)
            v_min, _v_arg = v_rms[idx_t].min(dim=0)
            top10_list.append(
                {
                    "tok": int(idx_t),
                    "dL_dh_out_norm": float(tok_norm_out[idx_t].item()),
                    "dL_dh_in_run": float(tok_norm_run[idx_t].item()),
                    "dL_dh_in_fp64": float(tok_norm_64[idx_t].item()),
                    "dL_dh_in_bf16": float(tok_norm_16[idx_t].item()),
                    "rel_err_run_vs_fp64": float(tok_err_run_64[idx_t].item()),
                    "rel_err_bf16_vs_fp64": float(tok_err_16_64[idx_t].item()),
                    "q_min_head_rms": float(q_min.item()),
                    "q_min_head_idx": int(q_arg.item()),
                    "k_min_head_rms": float(k_min.item()),
                    "k_min_head_idx": int(k_arg.item()),
                    "v_min_head_rms": float(v_min.item()),
                    "attn_out_rms": float(attn_rms[idx_t].item()),
                    "h_in_rms": float(hin_rms[idx_t].item()),
                }
            )

        param_report: dict[str, Any] = {}
        for pname in sorted(cap["weights"].keys()):
            g64_sum = ref64["grads"][pname].clone()
            g16_sum = ref16["grads"][pname].clone()
            if world > 1:
                dist.all_reduce(g64_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(g16_sum, op=dist.ReduceOp.SUM)
            g_run = cap["run_grads"][pname].to(device=device, dtype=torch.float64)

            n_run = float(g_run.norm().item())
            n64_sum = float(g64_sum.norm().item())
            # Every parameter matched at 0.5 = 1/world: FSDP2 averages gradients over DP=2 (all 84 JSON entries = 0.5).
            rel_sum = float((g_run - g64_sum).norm().item() / max(n64_sum, 1e-30))
            rel_avg = float((g_run - 0.5 * g64_sum).norm().item() / max(0.5 * n64_sum, 1e-30))
            scale_used = 0.5 if rel_avg < rel_sum else 1.0
            g64_scaled = g64_sum * scale_used
            g16_scaled = g16_sum * scale_used
            rel_run_64_p = float((g_run - g64_scaled).norm().item() / max(float(g64_scaled.norm().item()), 1e-30))
            rel_16_64_p = float((g16_scaled - g64_scaled).norm().item() / max(float(g64_scaled.norm().item()), 1e-30))
            param_report[pname] = {
                "norm_run": n_run,
                "norm_fp64_scaled": float(g64_scaled.norm().item()),
                "norm_bf16_scaled": float(g16_scaled.norm().item()),
                "dp_scale_matched": scale_used,
                "ratio_run_to_fp64": n_run / max(float(g64_scaled.norm().item()), 1e-30),
                "rel_err_run_vs_fp64": rel_run_64_p,
                "rel_err_bf16_vs_fp64": rel_16_64_p,
            }

        results_local["layers"][str(li)] = {
            "meta": cap["meta"],
            "recompute_secs": round(elapsed, 2),
            "fwd_rel_err_fp64": ref64["fwd_rel_err"],
            "fwd_rel_err_bf16": ref16["fwd_rel_err"],
            "topk_w_rel_err_fp64": ref64["topk_w_rel_err"],
            "topk_w_rel_err_bf16": ref16["topk_w_rel_err"],
            "dL_dh_out_norm": norm_out,
            "dL_dh_in_norm_run": norm_in_run,
            "dL_dh_in_norm_fp64": norm_in_64,
            "dL_dh_in_norm_bf16": norm_in_16,
            "amp_run": norm_in_run / max(norm_out, 1e-30),
            "amp_fp64": norm_in_64 / max(norm_out, 1e-30),
            "amp_bf16": norm_in_16 / max(norm_out, 1e-30),
            "dL_dh_in_rel_err_run_vs_fp64": rel_run_vs_64,
            "dL_dh_in_rel_err_bf16_vs_fp64": rel_16_vs_64,
            "dL_dh_in_rel_err_run_vs_bf16": rel_run_vs_16,
            "rms_context": rms_context,
            "top10_tokens": top10_list,
            "params": param_report,
        }
        del ref64, ref16, cap_gpu
        gc.collect()
        torch.cuda.empty_cache()

    if world > 1:
        gathered: list[Any] = [None for _ in range(world)]
        dist.all_gather_object(gathered, results_local)
    else:
        gathered = [results_local]

    if rank == 0:
        combined = {
            "step1_global_norm": gn_val,
            "ranks": {f"rank{r['rank']}": r for r in gathered},
        }
        out_dir = os.path.dirname(os.path.abspath(out_json))
        os.makedirs(out_dir, exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(combined, f, indent=2)
        logger.info("=== PROOF SUMMARY ===")
        for r in gathered:
            rk = r["rank"]
            for li_str, ld in r["layers"].items():
                logger.info(
                    "R%d L%02d | fwd_err64=%.2e | dL_out=%.2f -> dL_in: run=%.2f fp64=%.2f bf16=%.2f | "
                    "amp(run/64/16)=%.2fx/%.2fx/%.2fx | rel(run_vs_64)=%.3e rel(16_vs_64)=%.3e",
                    rk,
                    int(li_str),
                    ld["fwd_rel_err_fp64"],
                    ld["dL_dh_out_norm"],
                    ld["dL_dh_in_norm_run"],
                    ld["dL_dh_in_norm_fp64"],
                    ld["dL_dh_in_norm_bf16"],
                    ld["amp_run"],
                    ld["amp_fp64"],
                    ld["amp_bf16"],
                    ld["dL_dh_in_rel_err_run_vs_fp64"],
                    ld["dL_dh_in_rel_err_bf16_vs_fp64"],
                )
        logger.info("[proof] Wrote %s", out_json)


def _parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out-json", default=os.environ.get("PROOF_OUT_JSON", "proof_summary.json"))
    parser.add_argument("--layers", default="7,8")
    parser.add_argument("--sft-script", default="scripts/training/sft.py")
    parser.add_argument("--min-grad-norm", type=float, default=10000.0)
    return parser.parse_known_args(argv)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args, sft_argv = _parse_args(sys.argv[1:])
    target_layers = tuple(int(x.strip()) for x in args.layers.split(",") if x.strip())
    captured: dict[int, dict[str, Any]] = {}
    meta_out: dict[str, Any] = {}
    _install_hooks_and_capture(target_layers, captured, meta_out)
    sys.argv = [args.sft_script, *sft_argv]
    with contextlib.suppress(_CaptureComplete):
        runpy.run_path(args.sft_script, run_name="__main__")
    gc.collect()
    torch.cuda.empty_cache()
    _analyze_and_report(target_layers, captured, meta_out, args.out_json, args.min_grad_norm)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
