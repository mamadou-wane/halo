#!/usr/bin/env python
"""Single-GPU CUDA tests for Inkling 2 short-sequence CUDA graph capture:
10-step bit-exact (0.0 diff) loss & LoRA grad parity vs eager at 1024x1 (position_ids=None and packed), 2048x1,
4096x1, gradient_accumulation_steps=2, and two overlapping forwards before one backward under unmodified Halo
reentrant gradient checkpointing + LigerRMSNorm + grouped-GEMM EP1, plus Warmup-2 sync-debug capture refusal,
varying-shape non-capture, and bounded peak memory (<= 15% + 64 MiB single-graph, <= 50% + 128 MiB two-graph)."""

from __future__ import annotations

import copy
import logging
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


def _assert_bit_exact(label: str, e_losses, g_losses, e_grads, g_grads) -> None:
    max_loss_diff = max(abs(a - b) for a, b in zip(e_losses, g_losses, strict=True))
    max_grad_diff = 0.0
    bit_exact_grads = True
    for eg, gg in zip(e_grads, g_grads, strict=True):
        for name in eg:
            diff = (eg[name].float() - gg[name].float()).abs().max().item()
            max_grad_diff = max(max_grad_diff, diff)
            bit_exact_grads &= torch.equal(eg[name], gg[name])
    log(
        f"  {label}: max_loss_diff={max_loss_diff:.3e} "
        f"max_grad_diff={max_grad_diff:.3e} bit_exact_grads={bit_exact_grads}"
    )
    assert max_loss_diff == 0.0 and bit_exact_grads, (
        f"{label} expected bit-exact parity, got loss={max_loss_diff:.3e} grad={max_grad_diff:.3e}"
    )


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
    assert state is not None and len(state.cache) == 1 and state.captures == 1, f"expected 1 graph at seq={seq}"
    entry = next(iter(state.cache.values()))
    expected_replays = steps * grad_accum - 1
    assert entry.replays == expected_replays, f"expected {expected_replays} replays, got {entry.replays}"
    _assert_bit_exact(
        f"seq={seq} steps={steps} accum={grad_accum} packed={packed} pass_pos={pass_pos} replays={entry.replays}",
        e_losses,
        g_losses,
        e_grads,
        g_grads,
    )


def check_two_forwards_before_one_backward() -> None:
    eager_model = _build_lora_loop_model(seed=99)
    graph_model = copy.deepcopy(eager_model)
    vocab = eager_model.get_output_embeddings().weight.shape[0]
    results = {}
    for mode, flag in (("eager", "0"), ("graph", "1")):
        model = eager_model if mode == "eager" else graph_model
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, fused=True)
        losses, grads = [], []
        with patch.dict(os.environ, {ig.INKLING2_CUDA_GRAPH_ENV: flag}):
            # First 2 regular steps arm and capture the (1, 1024) graph; step 2 sums two forwards before one backward;
            # step 3 confirms the graph replays again after the overlapping step finishes.
            for step in range(4):
                opt.zero_grad(set_to_none=True)
                if step == 2:
                    ids_a, lab_a, pos_a = _make_batch(1024, 20, vocab, packed=True)
                    ids_b, lab_b, pos_b = _make_batch(1024, 21, vocab, packed=True)
                    loss_a = model(
                        input_ids=ids_a, position_ids=pos_a, labels=lab_a, use_cache=False, skip_logits=True
                    ).loss
                    loss_b = model(
                        input_ids=ids_b, position_ids=pos_b, labels=lab_b, use_cache=False, skip_logits=True
                    ).loss
                    total = 0.5 * (loss_a + loss_b)
                    total.backward()
                    losses.append(total.detach().float().item())
                else:
                    ids, lab, pos = _make_batch(1024, step, vocab, packed=True)
                    loss = model(input_ids=ids, position_ids=pos, labels=lab, use_cache=False, skip_logits=True).loss
                    loss.backward()
                    losses.append(loss.detach().float().item())
                grads.append({n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad})
                opt.step()
        results[mode] = (losses, grads)

    state = getattr(graph_model.base_model.model.model, ig._GRAPH_STATE_ATTR, None)
    assert state is not None and len(state.cache) == 1
    entry = next(iter(state.cache.values()))
    # Step 0 eager, step 1 capture+replay (1), step 2 first fwd replay (2) + second fwd eager, step 3 replay (3).
    assert entry.replays == 3 and not state.pending, f"unexpected state after overlapping fwd: {state}"
    _assert_bit_exact(
        f"two_fwds_one_bwd replays={entry.replays}",
        results["eager"][0],
        results["graph"][0],
        results["eager"][1],
        results["graph"][1],
    )


def check_sync_debug_capture_refusal() -> None:
    """A host sync inside the model refuses cleanly on Warmup 2 before torch.cuda.graph, leaving RNG and pool intact."""
    eager_model = _build_lora_loop_model(seed=55)
    graph_model = copy.deepcopy(eager_model)
    e_losses, e_grads = _run_training(eager_model, 1024, steps=3, grad_accum=1, packed=True, use_graph=False)

    layer0 = graph_model.base_model.model.model.language_model.layers[0]
    orig_forward = layer0.forward

    def syncing_forward(hidden_states, *args, **kwargs):
        _ = hidden_states.detach().sum().item()
        return orig_forward(hidden_states, *args, **kwargs)

    records: list[logging.LogRecord] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _ListHandler(level=logging.WARNING)
    ig.logger.addHandler(handler)
    try:
        with patch.object(layer0, "forward", side_effect=syncing_forward):
            g_losses, g_grads = _run_training(graph_model, 1024, steps=3, grad_accum=1, packed=True, use_graph=True)
    finally:
        ig.logger.removeHandler(handler)

    state = getattr(graph_model.base_model.model.model, ig._GRAPH_STATE_ATTR, None)
    assert state is not None and len(state.cache) == 0 and len(state.failed_keys) == 1 and state.captures == 1, (
        f"expected clean refusal on Warmup 2, got {state}"
    )
    assert not state.pending and torch.cuda.get_sync_debug_mode() == 0
    assert any(f"{ig.INKLING2_CUDA_GRAPH_ENV}=0" in r.getMessage() for r in records), (
        f"expected refusal warning naming {ig.INKLING2_CUDA_GRAPH_ENV}=0"
    )
    # Confirm neither the default CUDA RNG generator nor the caching allocator was left in capture state.
    _ = torch.randn(64, device=DEV).sum().item()
    torch.cuda.empty_cache()
    _assert_bit_exact("sync_debug_capture_refusal", e_losses, g_losses, e_grads, g_grads)


def check_varying_shapes_never_capture() -> None:
    model = _build_lora_loop_model(seed=7)
    vocab = model.get_output_embeddings().weight.shape[0]
    with patch.dict(os.environ, {ig.INKLING2_CUDA_GRAPH_ENV: "1"}):
        for step, seq in enumerate((512, 768, 1024, 640, 1280, 512)):
            model.zero_grad(set_to_none=True)
            ids, labels, pos = _make_batch(seq, step, vocab, packed=False)
            model(input_ids=ids, position_ids=pos, labels=labels, use_cache=False, skip_logits=True).loss.backward()
    state = getattr(model.base_model.model.model, ig._GRAPH_STATE_ATTR, None)
    assert state is not None and len(state.cache) == 0 and state.captures == 0, (
        f"varying shapes unexpectedly captured: {state}"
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
            if mode == "graph":
                state = getattr(model.base_model.model.model, ig._GRAPH_STATE_ATTR, None)
                assert state is not None and len(state.cache) == 1 and next(iter(state.cache.values())).replays == 3, (
                    f"seq={seq} expected captured graph with 3 replays, got {state}"
                )
            peaks[mode] = torch.cuda.max_memory_allocated() / 2**20
            del model
            torch.cuda.empty_cache()
        log(f"  seq={seq} peak alloc: eager={peaks['eager']:.1f} MiB, graph={peaks['graph']:.1f} MiB")
        assert peaks["graph"] <= peaks["eager"] * 1.15 + 64.0, f"seq={seq} unexpected graph memory spike: {peaks}"

    # Two resident cached graphs (2048 + 4096 under MAX_CAPTURES_PER_BACKBONE=2) stay bounded too.
    torch.cuda.empty_cache()
    model = _build_lora_loop_model(seed=12)
    vocab = model.get_output_embeddings().weight.shape[0]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with patch.dict(os.environ, {ig.INKLING2_CUDA_GRAPH_ENV: "1"}):
        for step, seq in enumerate((2048, 2048, 4096, 4096, 2048, 4096)):
            model.zero_grad(set_to_none=True)
            ids, labels, pos = _make_batch(seq, step, vocab, packed=True)
            model(input_ids=ids, position_ids=pos, labels=labels, use_cache=False, skip_logits=True).loss.backward()
    torch.cuda.synchronize()
    state = getattr(model.base_model.model.model, ig._GRAPH_STATE_ATTR, None)
    assert state is not None and len(state.cache) == 2 and state.captures == 2
    two_peak = torch.cuda.max_memory_allocated() / 2**20
    log(f"  two-graph (2048+4096) peak alloc: {two_peak:.1f} MiB")
    assert two_peak <= peaks["eager"] * 1.5 + 128.0, f"two-graph memory spike: {two_peak:.1f} MiB"
    del model
    torch.cuda.empty_cache()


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
        checks,
        "parity_4096_10steps_packed",
        lambda: check_parity_over_steps(4096, steps=10, grad_accum=1, packed=True),
    )
    record_check(
        checks, "parity_1024_grad_accum2", lambda: check_parity_over_steps(1024, steps=6, grad_accum=2, packed=True)
    )
    record_check(checks, "parity_two_forwards_one_backward", check_two_forwards_before_one_backward)
    record_check(checks, "sync_debug_capture_refusal", check_sync_debug_capture_refusal)
    record_check(checks, "varying_shapes_never_capture", check_varying_shapes_never_capture)
    record_check(checks, "peak_memory_bounded", check_peak_memory_bounded)
    return {"checks": checks}


if __name__ == "__main__":
    run()
