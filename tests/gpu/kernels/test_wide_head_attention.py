#!/usr/bin/env python
"""SM100/SM103 GPU tests for ``wide_head_attention``: fp64/SDPA parity, tails, dispatch, training, warmup, timing."""

import os
import sys
from functools import partial
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels import wide_head_attention as kernels
from halo.kernels.wide_head_attention import (
    DEFAULT_CONFIG,
    HEAD_SPLIT_8_CONFIG,
    supports_wide_head_attention,
    warm_wide_head_attention,
    wide_head_attention,
)
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

HEADS, KV_HEADS, HEAD_DIM, SEQ, SCALE = 16, 2, 512, 2048, 1.0
FP64_REL_TOL, SDPA_ERROR_RATIO, MODEL_ERROR_RATIO, MODEL_ERROR_FLOOR = 2e-2, 2.0, 2.0, 1e-3
LAUNCH_LENGTHS = (1, 37, 333, 2048, 2049, 4100)
LAUNCH_VARIANTS = ((2, SCALE), (1, HEAD_DIM**-0.5), (1, 1))
TIMED_POINTS = ((1024, 1), (1024, 16), (2048, 1), (2048, 8), (4096, 1), (4096, 5), (8192, 1), (8192, 2), (16384, 1))
KERNELS = (kernels._forward_kernel, kernels._delta_kernel, kernels._dv_kernel, kernels._dkdq_kernel)

_probe = [torch.zeros(1, h, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) for h in (HEADS, KV_HEADS, KV_HEADS)]
if not supports_wide_head_attention(*_probe):
    log(f"SKIP: the wide-head attention kernel does not run on capability {torch.cuda.get_device_capability()}")
    sys.exit(0)


def _gemma4_inputs(seq=SEQ, heads=HEADS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, seed=0, batch=1):
    gen = torch.Generator("cuda").manual_seed(seed)

    def rms_normed(count):
        x = torch.randn(batch, seq, count, head_dim, device="cuda", generator=gen)
        return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16().transpose(1, 2)

    upstream = torch.randn(batch, seq, heads, head_dim, device="cuda", generator=gen).bfloat16().transpose(1, 2)
    return rms_normed(heads), rms_normed(kv_heads), rms_normed(kv_heads), upstream


def _fp64_reference(q, k, v, upstream, trained="qkv", scale=SCALE):
    ins = [t.detach().double().requires_grad_(n in trained) for t, n in zip((q, k, v), "qkv", strict=True)]
    g = q.shape[1] // k.shape[1]
    ks, vs = (t.repeat_interleave(g, 1) for t in ins[1:])
    causal = torch.ones(q.shape[2], q.shape[2], dtype=torch.bool, device="cuda").tril()
    out = torch.softmax((ins[0] @ ks.transpose(-1, -2) * scale).masked_fill(~causal, float("-inf")), -1) @ vs
    out.backward(upstream.double())
    return out.detach(), *(t.grad for t in ins)


def _run(attention, q, k, v, upstream, trained="qkv"):
    ins = [t.detach().clone().requires_grad_(n in trained) for t, n in zip((q, k, v), "qkv", strict=True)]
    out = attention(*ins)
    out.backward(upstream)
    return out.detach(), *(t.grad for t in ins)


def _errors(measured, reference) -> dict[str, float]:
    return {n: fro_rel_err(g, w) for n, g, w in zip(("out", "dq", "dk", "dv"), measured, reference, strict=True) if w is not None}  # fmt: skip


def _mem_efficient_sdpa(q, k, v):
    g = q.shape[1] // k.shape[1]
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        return torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1), is_causal=True, scale=SCALE
        )


def test_gemma4_global_call_matches_fp64(config):
    q, k, v, upstream = _gemma4_inputs()
    reference = _fp64_reference(q, k, v, upstream)
    kernel = _errors(_run(lambda *t: wide_head_attention(*t, SCALE, config=config), q, k, v, upstream), reference)
    sdpa = _errors(_run(_mem_efficient_sdpa, q, k, v, upstream), reference)
    log(f"  vs fp64 at {SEQ} tokens: kernel {kernel}, mem-efficient SDPA {sdpa}")
    for name, error in kernel.items():
        assert error <= FP64_REL_TOL and error <= SDPA_ERROR_RATIO * sdpa[name], (
            f"{name}: {error:.2e} vs {sdpa[name]:.2e}"
        )


def test_strided_tails_and_partial_gradients_match_fp64():
    cases = [
        ("bshd", "qkv", HEADS, KV_HEADS, 1, SCALE),
        ("contiguous", "qkv", HEADS, KV_HEADS, 1, SCALE),
        ("bshd", "qkv", HEADS, KV_HEADS, 2, HEAD_DIM**-0.5),
        *(("bshd", tr, HEADS, KV_HEADS, 1, SCALE) for tr in ("q", "kv", "v")),
        ("bshd", "qkv", 6, 2, 1, SCALE),
    ]
    for layout, trained, heads, kv_heads, batch, scale in cases:
        q, k, v, upstream = _gemma4_inputs(333, heads, kv_heads, seed=len(trained), batch=batch)
        if layout == "contiguous":
            q, k, v = (t.contiguous() for t in (q, k, v))
        measured = _run(lambda *t, sc=scale: wide_head_attention(*t, sc), q, k, v, upstream, trained)
        reference = _fp64_reference(q, k, v, upstream, trained, scale)
        tag = f"{layout} trained={trained} heads={heads}/{kv_heads} batch={batch} scale={scale:.3g}"
        for name, got in zip("qkv", measured[1:], strict=True):
            assert (got is None) == (name not in trained), f"{tag}: d{name} present={got is not None}"
        for name, error in _errors(measured, reference).items():
            assert error <= FP64_REL_TOL, f"{tag}: {name} {error:.2e}"


def _counting(fn, calls: list):
    return lambda *a, **kw: calls.append(1) or fn(*a, **kw)


def test_a_gemma4_global_call_dispatches_to_the_kernel():
    q, k, v, upstream = _gemma4_inputs()
    module = causal_attention(HEADS, KV_HEADS, HEAD_DIM, scaling=SCALE)
    wide, matmul = [], []
    with (
        patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": "1"}),
        patch.object(sdpa_flex_sliding, "wide_head_attention", _counting(wide_head_attention, wide)),
        patch.object(sdpa_flex_sliding, "_matmul_global_attention", _counting(sdpa_flex_sliding._matmul_global_attention, matmul)),
    ):  # fmt: skip
        ins = [t.detach().clone().requires_grad_() for t in (q, k, v)]
        out, weights = sdpa_flex_sliding.flex_sliding_attention(module, *ins, None, scaling=SCALE)
        out.backward(upstream.transpose(1, 2))
        assert (wide, matmul, weights) == ([1], [], None)
        assert out.shape == (1, SEQ, HEADS, HEAD_DIM) and out.is_contiguous()
        assert torch.equal(out, wide_head_attention(q, k, v, SCALE).transpose(1, 2))
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in ins)
        with patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": "0"}):
            sdpa_flex_sliding.flex_sliding_attention(module, q, k, v, None, scaling=SCALE)
        pos = torch.arange(SEQ, device="cuda")
        doc = pos >= SEQ // 2
        packed = (doc[:, None] == doc[None]) & (pos[None] <= pos[:, None])
        sdpa_flex_sliding.flex_sliding_attention(module, q, k, v, packed[None, None], scaling=SCALE)
    assert (wide, matmul) == ([1], [1, 1])


def _tiny_gemma4(attn: str) -> Gemma4ForCausalLM:
    cfg = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=["full_attention", "full_attention"])
    cfg._attn_implementation = attn
    return Gemma4ForCausalLM(cfg).cuda()


def _loss_and_grads(model, ids):
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    loss.backward()
    return loss.detach().float(), {n: p.grad.float() for n, p in model.named_parameters() if p.grad is not None}


def test_a_tiny_gemma4_trains_on_the_kernel_as_on_the_previous_path():
    name = sdpa_flex_sliding.register_flex_sliding_attention()
    torch.manual_seed(0)
    reference = _tiny_gemma4(name).float()
    ids = torch.randint(3, 256, (1, 300), device="cuda")
    ref_loss, ref_grads = _loss_and_grads(reference, ids)
    errors, calls = {}, []
    for knob in ("1", "0"):
        model = _tiny_gemma4(name)
        model.load_state_dict(reference.state_dict())
        with (
            patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": knob}),
            patch.object(sdpa_flex_sliding, "wide_head_attention", _counting(wide_head_attention, calls)),
        ):
            loss, grads = _loss_and_grads(model.to(torch.bfloat16), ids)
        errors[knob] = (
            abs(loss.item() - ref_loss.item()),
            {k: fro_rel_err(grads[k], ref_grads[k]) for k in ref_grads},
        )
    assert len(calls) == 2, f"{len(calls)} kernel calls, want one per global layer"
    (k_loss, k_grads), (m_loss, m_grads) = errors["1"], errors["0"]
    assert k_loss <= MODEL_ERROR_RATIO * m_loss + MODEL_ERROR_FLOOR, (k_loss, m_loss)
    for key, floor in m_grads.items():
        assert k_grads[key] <= MODEL_ERROR_RATIO * floor + MODEL_ERROR_FLOOR, (key, k_grads[key], floor)


def _binaries() -> list[int]:
    dev = torch.cuda.current_device()
    return [len(k.device_caches[dev][0]) for k in KERNELS]


def test_the_warm_up_leaves_no_compile():
    assert warm_wide_head_attention(HEADS, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=torch.device("cuda"))
    warmed = _binaries()
    assert all(warmed), f"warm-up did not compile every kernel: {warmed}"
    for seq in LAUNCH_LENGTHS:
        for trained in ("qkv", "q", "v"):
            q, k, v, upstream = _gemma4_inputs(seq)
            _run(lambda *t: wide_head_attention(*t, SCALE), q, k, v, upstream, trained)
        with torch.no_grad():
            wide_head_attention(q, k, v, SCALE)
    for batch, scale in LAUNCH_VARIANTS:
        q, k, v, upstream = _gemma4_inputs(37, batch=batch)
        _run(lambda *t, sc=scale: wide_head_attention(*t, sc), q, k, v, upstream)
    assert _binaries() == warmed, f"{_binaries()} binaries after warm-up's {warmed}"


def _milliseconds(step, repeats: int = 5) -> float:
    for _ in range(2):
        step()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        step()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def _print_timings() -> None:
    patch_sdpa_for_wide_heads()
    module = causal_attention(HEADS, KV_HEADS, HEAD_DIM, scaling=SCALE)
    for seq, batch in TIMED_POINTS:
        try:
            q, k, v, upstream = _gemma4_inputs(seq, batch=batch)
            ins = [t.detach().clone().requires_grad_() for t in (q, k, v)]
            row = []
            for knob in ("1", "0"):
                with patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": knob}):
                    row.append(
                        _milliseconds(
                            lambda: sdpa_flex_sliding.flex_sliding_attention(module, *ins, None, scaling=SCALE)[
                                0
                            ].backward(upstream.transpose(1, 2))
                        )
                    )
            log(
                f"  timing {seq:5d}x{batch:<2d}: forward + backward {row[0]:.2f} ms on the kernel, {row[1]:.2f} ms before ({row[1] / row[0]:.2f}x)"
            )
        except Exception as error:
            log(f"  timing {seq:5d}x{batch:<2d}: not measured ({type(error).__name__}: {error})")
        finally:
            torch.cuda.empty_cache()


@gpu_test_main(exact_world_size=1, prefix="wide_head_attention")
def run(ctx):
    checks: dict[str, bool] = {}
    # Warm-up first so no earlier check compiles a length class that warm-up would have missed.
    record_check(checks, "warm_up_leaves_no_compile", test_the_warm_up_leaves_no_compile)
    for config_name, config in (("default", DEFAULT_CONFIG), ("head_split_8", HEAD_SPLIT_8_CONFIG)):
        record_check(
            checks,
            f"gemma4_global_call_matches_fp64_{config_name}",
            partial(test_gemma4_global_call_matches_fp64, config),
        )
    record_check(checks, "strided_tails_and_partial_gradients", test_strided_tails_and_partial_gradients_match_fp64)
    record_check(checks, "gemma4_call_dispatches_to_the_kernel", test_a_gemma4_global_call_dispatches_to_the_kernel)
    record_check(
        checks, "tiny_gemma4_trains_on_the_kernel", test_a_tiny_gemma4_trains_on_the_kernel_as_on_the_previous_path
    )
    _print_timings()
    return {"checks": checks}


if __name__ == "__main__":
    run()
