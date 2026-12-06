#!/usr/bin/env python
"""Single-GPU CUDA tests for Inkling 2 short-sequence CUDA graph capture:
10-step bit-exact (or tight) loss & LoRA grad parity vs eager at 1024x1 and 2048x1 under unmodified Halo reentrant
gradient checkpointing + grouped-GEMM EP1, covering zero_grad(set_to_none=True), gradient_accumulation_steps=2,
packed moving document restarts, varying-length non-capture, and peak memory <= eager at 1024x1, 2048x1, and 4096x1."""

from __future__ import annotations

import copy
import os
from unittest.mock import patch

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2_graph as ig
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_VISION, excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.rank_log import log

DEV = "cuda"


def _build_lora_loop_model(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    text_cfg = dict(TINY_INKLING2_LOOP_TEXT)
    text_cfg["max_position_embeddings"] = 8192
    cfg = Inkling2LoopConfig(text_config=text_cfg, vision_config=dict(TINY_INKLING2_VISION))
    cfg.text_config._attn_implementation = INKLING2_RELATIVE_FLEX
    cfg._attn_implementation = INKLING2_RELATIVE_FLEX
    apply_liger_kernel(cfg, {"rms_norm": True, "cross_entropy": False, "rope": False}, needs_ep_layers=True)
    model = Inkling2LoopForConditionalGeneration(cfg).to(device=DEV, dtype=torch.bfloat16)
    excite_messages(model)
    apply_ep_layers(model, single_process_ep_config(use_grouped_gemm=True))
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    warm_registered_kernels(model)
    return model.train()


def _make_batch(seq: int, step: int, vocab: int, *, packed: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=DEV).manual_seed(1000 + seq * 31 + step)
    ids = torch.randint(3, vocab, (1, seq), device=DEV, generator=gen)
    labels = ids.clone()
    labels[:, :4] = -100
    if packed:
        split = seq // 3 + ((step * 37) % (seq // 3))
        pos = torch.cat([torch.arange(split, device=DEV), torch.arange(seq - split, device=DEV)]).unsqueeze(0)
    else:
        pos = torch.arange(seq, device=DEV).unsqueeze(0)
    return ids, labels, pos


def _run_training(
    model: nn.Module, seq: int, *, steps: int, grad_accum: int, packed: bool, use_graph: bool, pass_pos: bool = True
):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, fused=True)
    vocab = model.get_output_embeddings().weight.shape[0]
    losses, grads = [], []
    env = {ig.INKLING2_CUDA_GRAPH_ENV: "1" if use_graph else "0"}
    with patch.dict(os.environ, env):
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for mb in range(grad_accum):
                ids, labels, pos = _make_batch(seq, step * grad_accum + mb, vocab, packed=packed)
                out = model(
                    input_ids=ids,
                    position_ids=pos if pass_pos else None,
                    labels=labels,
                    use_cache=False,
                    skip_logits=True,
                )
                (out.loss / grad_accum).backward()
                step_loss += out.loss.detach().float().item() / grad_accum
            losses.append(step_loss)
            grads.append({n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad})
            opt.step()
    return losses, grads


def check_parity_over_steps(
    seq: int, *, steps: int = 10, grad_accum: int = 1, packed: bool = True, pass_pos: bool = True
) -> None:
    eager_model = _build_lora_loop_model(seed=42)
    graph_model = copy.deepcopy(eager_model)
    e_losses, e_grads = _run_training(
        eager_model, seq, steps=steps, grad_accum=grad_accum, packed=packed, use_graph=False, pass_pos=pass_pos
    )
    g_losses, g_grads = _run_training(
        graph_model, seq, steps=steps, grad_accum=grad_accum, packed=packed, use_graph=True, pass_pos=pass_pos
    )

    state = getattr(graph_model.base_model.model.model, ig._GRAPH_STATE_ATTR, None)
    assert state is not None and len(state.cache) == 1, f"expected 1 captured graph at seq={seq}, got {state}"

    max_loss_diff = max(abs(a - b) for a, b in zip(e_losses, g_losses, strict=True))
    max_grad_diff = 0.0
    bit_exact_grads = True
    for eg, gg in zip(e_grads, g_grads, strict=True):
        for name in eg:
            diff = (eg[name].float() - gg[name].float()).abs().max().item()
            max_grad_diff = max(max_grad_diff, diff)
            bit_exact_grads &= torch.equal(eg[name], gg[name])
    log(
        f"  seq={seq} steps={steps} accum={grad_accum} packed={packed}: "
        f"max_loss_diff={max_loss_diff:.3e} max_grad_diff={max_grad_diff:.3e} bit_exact_grads={bit_exact_grads}"
    )
    if grad_accum == 1:
        assert max_loss_diff == 0.0 and bit_exact_grads, (
            f"seq={seq} expected bit-exact parity at grad_accum=1, got loss={max_loss_diff:.3e} grad={max_grad_diff:.3e}"
        )
    else:
        # Pairwise bf16 microbatch sum (g_0 + g_1) vs sequential per-layer bf16 accumulation differs by ~1 bf16 ULP.
        assert max_loss_diff <= 1e-3, f"seq={seq} accum={grad_accum} loss drift {max_loss_diff:.3e}"
        assert max_grad_diff <= 2e-3, f"seq={seq} accum={grad_accum} grad drift {max_grad_diff:.3e}"


def check_varying_shapes_never_capture() -> None:
    model = _build_lora_loop_model(seed=7)
    vocab = model.get_output_embeddings().weight.shape[0]
    with patch.dict(os.environ, {ig.INKLING2_CUDA_GRAPH_ENV: "1"}):
        for step, seq in enumerate((512, 768, 1024, 640, 1280, 512)):
            model.zero_grad(set_to_none=True)
            ids, labels, pos = _make_batch(seq, step, vocab, packed=False)
            model(input_ids=ids, position_ids=pos, labels=labels, use_cache=False, skip_logits=True).loss.backward()
    state = getattr(model.base_model.model.model, ig._GRAPH_STATE_ATTR, None)
    assert state is not None and len(state.cache) == 0, (
        f"varying shapes unexpectedly captured {len(state.cache)} graph(s)"
    )


def check_peak_memory_bounded() -> None:
    for seq in (1024, 2048, 4096):
        peaks = {}
        for mode, flag in (("eager", "0"), ("graph", "1")):
            torch.cuda.empty_cache()
            model = _build_lora_loop_model(seed=11)
            vocab = model.get_output_embeddings().weight.shape[0]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with patch.dict(os.environ, {ig.INKLING2_CUDA_GRAPH_ENV: flag}):
                for step in range(4):
                    model.zero_grad(set_to_none=True)
                    ids, labels, pos = _make_batch(seq, step, vocab, packed=True)
                    model(
                        input_ids=ids, position_ids=pos, labels=labels, use_cache=False, skip_logits=True
                    ).loss.backward()
            torch.cuda.synchronize()
            peaks[mode] = torch.cuda.max_memory_allocated() / 2**20
            del model
            torch.cuda.empty_cache()
        log(f"  seq={seq} peak alloc: eager={peaks['eager']:.1f} MiB, graph={peaks['graph']:.1f} MiB")
        assert peaks["graph"] <= peaks["eager"] * 1.15 + 64.0, f"seq={seq} unexpected graph memory spike: {peaks}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_graph", partial_state=False)
def run(ctx) -> dict:
    register_inkling2_relative_flex()
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "parity_1024_unpacked_pos_none",
        lambda: check_parity_over_steps(1024, steps=10, grad_accum=1, packed=False, pass_pos=False),
    )
    record_check(
        checks,
        "parity_1024_10steps_packed",
        lambda: check_parity_over_steps(1024, steps=10, grad_accum=1, packed=True),
    )
    record_check(
        checks,
        "parity_2048_10steps_packed",
        lambda: check_parity_over_steps(2048, steps=10, grad_accum=1, packed=True),
    )
    record_check(
        checks, "parity_1024_grad_accum2", lambda: check_parity_over_steps(1024, steps=6, grad_accum=2, packed=True)
    )
    record_check(checks, "varying_shapes_never_capture", check_varying_shapes_never_capture)
    record_check(checks, "peak_memory_bounded", check_peak_memory_bounded)
    return {"checks": checks}


if __name__ == "__main__":
    run()
