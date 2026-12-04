#!/usr/bin/env python
"""The wide-head attention kernel on SM100/SM103: Gemma 4's global call (16 query / 2 KV heads, head_dim 512, scale
1.0, RMS-normed rows) at 2,048 tokens against fp64, forward and backward, within a bound and beside mem-efficient SDPA's
error; strided inputs, a tail, batch 2 at the default scale, a group no head split divides and partial gradients; the
dispatch of a Gemma-4-shaped call and of a tiny Gemma 4; no compile after the warm-up at any length, batch or scale; and
a timing print that never fails."""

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
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

HEADS, KV_HEADS, HEAD_DIM, SEQ = 16, 2, 512, 2048
# Gemma 4 attends its RMS-normed rows unscaled: logits with a standard deviation of about 22.
SCALE = 1.0
# Any masking, indexing or reduction error moves a tensor by O(1); bf16 rounding at these logits stays under this.
FP64_REL_TOL = 2e-2
# Two bf16 kernels with fp32 accumulators and different rounding points.
SDPA_ERROR_RATIO = 2.0
# The tiny model's bf16 loss and gradients against fp32, over the same model on the previous path's.
MODEL_ERROR_RATIO = 2.0
MODEL_ERROR_FLOOR = 1e-3
# After the warm-up: one token, odd tails, and multiples of 16 on and off a 64-key block.
LAUNCH_LENGTHS = (1, 37, 333, 2048, 2049, 4100)
# (batch, scale) off the warm-up's (1, 1.0): batch 2, the default scale, and an integer scale a module may hold.
LAUNCH_VARIANTS = ((2, SCALE), (1, HEAD_DIM**-0.5), (1, 1))
TIMED_LENGTHS = (2048, 8192, 16384)
KERNELS = (kernels._forward_kernel, kernels._delta_kernel, kernels._dv_kernel, kernels._dkdq_kernel)

_probe = [
    torch.zeros(1, heads, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) for heads in (HEADS, KV_HEADS, KV_HEADS)
]
if not supports_wide_head_attention(*_probe):
    log(f"SKIP: the wide-head attention kernel does not run on capability {torch.cuda.get_device_capability()}")
    sys.exit(0)


def _gemma4_inputs(seq=SEQ, heads=HEADS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, seed=0, batch=1):
    """RMS-normed rows in the layout ``Gemma4TextAttention`` hands over: ``[B, S, H, D]`` projections transposed."""
    generator = torch.Generator("cuda").manual_seed(seed)

    def rms_normed(count):
        x = torch.randn(batch, seq, count, head_dim, device="cuda", generator=generator)
        return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16().transpose(1, 2)

    upstream = torch.randn(batch, seq, heads, head_dim, device="cuda", generator=generator).bfloat16().transpose(1, 2)
    return rms_normed(heads), rms_normed(kv_heads), rms_normed(kv_heads), upstream


def _fp64_reference(q, k, v, upstream, trained="qkv", scale=SCALE):
    inputs = [t.detach().double().requires_grad_(name in trained) for t, name in zip((q, k, v), "qkv", strict=True)]
    group = q.shape[1] // k.shape[1]
    keys, values = (t.repeat_interleave(group, 1) for t in inputs[1:])
    causal = torch.ones(q.shape[2], q.shape[2], dtype=torch.bool, device="cuda").tril()
    scores = (inputs[0] @ keys.transpose(-1, -2) * scale).masked_fill(~causal, float("-inf"))
    out = torch.softmax(scores, -1) @ values
    out.backward(upstream.double())
    return out.detach(), *(t.grad for t in inputs)


def _run(attention, q, k, v, upstream, trained="qkv"):
    inputs = [t.detach().clone().requires_grad_(name in trained) for t, name in zip((q, k, v), "qkv", strict=True)]
    out = attention(*inputs)
    out.backward(upstream)
    return out.detach(), *(t.grad for t in inputs)


def _errors(measured, reference) -> dict[str, float]:
    return {
        name: fro_rel_err(got, want)
        for name, got, want in zip(("out", "dq", "dk", "dv"), measured, reference, strict=True)
        if want is not None
    }


def _mem_efficient_sdpa(q, k, v):
    group = q.shape[1] // k.shape[1]
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        return torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(group, 1), v.repeat_interleave(group, 1), is_causal=True, scale=SCALE
        )


def test_gemma4_global_call_matches_fp64(config):
    q, k, v, upstream = _gemma4_inputs()
    reference = _fp64_reference(q, k, v, upstream)
    kernel = _errors(_run(lambda *t: wide_head_attention(*t, SCALE, config=config), q, k, v, upstream), reference)
    sdpa = _errors(_run(_mem_efficient_sdpa, q, k, v, upstream), reference)
    log(f"  vs fp64 at {SEQ} tokens: kernel {kernel}, mem-efficient SDPA {sdpa}")
    for name, error in kernel.items():
        assert error <= FP64_REL_TOL, f"{name}: {error:.2e} against fp64"
        assert error <= SDPA_ERROR_RATIO * sdpa[name], f"{name}: {error:.2e} against SDPA's {sdpa[name]:.2e}"


def test_strided_tails_and_partial_gradients_match_fp64():
    """333 tokens end mid-block; strided and contiguous inputs; batch 2 at the default scale; each partial set of
    trained inputs leaves the others without a gradient; a group of 3, which no head split divides, stores dK/dV
    instead of reducing them."""
    cases = [
        ("bshd", "qkv", HEADS, KV_HEADS, 1, SCALE),
        ("contiguous", "qkv", HEADS, KV_HEADS, 1, SCALE),
        ("bshd", "qkv", HEADS, KV_HEADS, 2, HEAD_DIM**-0.5),
        ("bshd", "q", HEADS, KV_HEADS, 1, SCALE),
        ("bshd", "kv", HEADS, KV_HEADS, 1, SCALE),
        ("bshd", "v", HEADS, KV_HEADS, 1, SCALE),
        ("bshd", "qkv", 6, 2, 1, SCALE),
    ]
    for layout, trained, heads, kv_heads, batch, scale in cases:
        q, k, v, upstream = _gemma4_inputs(333, heads, kv_heads, seed=len(trained), batch=batch)
        if layout == "contiguous":
            q, k, v = (t.contiguous() for t in (q, k, v))
        measured = _run(lambda *t, scale=scale: wide_head_attention(*t, scale), q, k, v, upstream, trained)
        reference = _fp64_reference(q, k, v, upstream, trained, scale)
        tag = f"{layout} trained={trained} heads={heads}/{kv_heads} batch={batch} scale={scale:.3g}"
        for name, got, want in zip("qkv", measured[1:], reference[1:], strict=True):
            assert (got is None) == (name not in trained), f"{tag}: d{name} present={got is not None}"
        for name, error in _errors(measured, reference).items():
            assert error <= FP64_REL_TOL, f"{tag}: {name} {error:.2e} against fp64"


def _counting(function, calls: list):
    return lambda *args, **kwargs: calls.append(1) or function(*args, **kwargs)


def test_a_gemma4_global_call_dispatches_to_the_kernel():
    """The interface's layout, ``[B, S, H, D]`` contiguous, bitwise the kernel's forward; the opt-out and a packed
    mask keep the matmul path."""
    q, k, v, upstream = _gemma4_inputs()
    module = causal_attention(HEADS, KV_HEADS, HEAD_DIM, scaling=SCALE)
    wide, matmul = [], []
    with (
        patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": "1"}),
        patch.object(sdpa_flex_sliding, "wide_head_attention", _counting(wide_head_attention, wide)),
        patch.object(
            sdpa_flex_sliding,
            "_matmul_global_attention",
            _counting(sdpa_flex_sliding._matmul_global_attention, matmul),
        ),
    ):
        inputs = [t.detach().clone().requires_grad_() for t in (q, k, v)]
        out, weights = sdpa_flex_sliding.flex_sliding_attention(module, *inputs, None, scaling=SCALE)
        out.backward(upstream.transpose(1, 2))
        assert (wide, matmul, weights) == ([1], [], None)
        assert out.shape == (1, SEQ, HEADS, HEAD_DIM) and out.is_contiguous()
        assert torch.equal(out, wide_head_attention(q, k, v, SCALE).transpose(1, 2))
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in inputs)

        with patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": "0"}):
            sdpa_flex_sliding.flex_sliding_attention(module, q, k, v, None, scaling=SCALE)
        document = torch.arange(SEQ, device="cuda") >= SEQ // 2
        positions = torch.arange(SEQ, device="cuda")
        packed = (document[:, None] == document[None]) & (positions[None] <= positions[:, None])
        sdpa_flex_sliding.flex_sliding_attention(module, q, k, v, packed[None, None], scaling=SCALE)
    assert (wide, matmul) == ([1], [1, 1]), "the opt-out and a packed row take the matmul path"


def _tiny_gemma4(attn: str) -> Gemma4ForCausalLM:
    config = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=["full_attention", "full_attention"])
    config._attn_implementation = attn
    return Gemma4ForCausalLM(config).cuda()


def _loss_and_grads(model, ids):
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    loss.backward()
    return loss.detach().float(), {n: p.grad.float() for n, p in model.named_parameters() if p.grad is not None}


def test_a_tiny_gemma4_trains_on_the_kernel_as_on_the_previous_path():
    """One unpadded document: both global layers run the kernel, and the bf16 loss and every gradient stay as close to
    the fp32 model as the same bf16 model on matmul attention."""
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
    (kernel_loss, kernel_grads), (matmul_loss, matmul_grads) = errors["1"], errors["0"]
    assert kernel_loss <= MODEL_ERROR_RATIO * matmul_loss + MODEL_ERROR_FLOOR, (kernel_loss, matmul_loss)
    for key, floor in matmul_grads.items():
        assert kernel_grads[key] <= MODEL_ERROR_RATIO * floor + MODEL_ERROR_FLOOR, (key, kernel_grads[key], floor)


def _binaries() -> list[int]:
    device = torch.cuda.current_device()
    return [len(kernel.device_caches[device][0]) for kernel in KERNELS]


def test_the_warm_up_leaves_no_compile():
    """Every length, partial gradients, a forward without grad, batch 2 and other scales run on the binaries the
    warm-up compiled."""
    assert warm_wide_head_attention(HEADS, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=torch.device("cuda"))
    warmed = _binaries()
    assert all(warmed), f"premise: the warm-up compiled every kernel, {warmed}"
    for seq in LAUNCH_LENGTHS:
        for trained in ("qkv", "q", "v"):
            q, k, v, upstream = _gemma4_inputs(seq)
            _run(lambda *t: wide_head_attention(*t, SCALE), q, k, v, upstream, trained)
        with torch.no_grad():
            wide_head_attention(q, k, v, SCALE)
    for batch, scale in LAUNCH_VARIANTS:
        q, k, v, upstream = _gemma4_inputs(37, batch=batch)
        _run(lambda *t, scale=scale: wide_head_attention(*t, scale), q, k, v, upstream)
    assert _binaries() == warmed, f"{_binaries()} binaries after the warm-up's {warmed}"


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


def _forward_backward(module, inputs, upstream) -> None:
    out, _ = sdpa_flex_sliding.flex_sliding_attention(module, *inputs, None, scaling=SCALE)
    out.backward(upstream.transpose(1, 2))


def _print_timings() -> None:
    """Forward + backward of one Gemma 4 global layer's attention, kernel against the previous path. Never fails."""
    module = causal_attention(HEADS, KV_HEADS, HEAD_DIM, scaling=SCALE)
    for seq in TIMED_LENGTHS:
        try:
            q, k, v, upstream = _gemma4_inputs(seq)
            inputs = [t.detach().clone().requires_grad_() for t in (q, k, v)]
            row = []
            for knob in ("1", "0"):
                with patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": knob}):
                    row.append(_milliseconds(partial(_forward_backward, module, inputs, upstream)))
            log(f"  timing {seq} tokens: forward + backward {row[0]:.2f} ms on the kernel, {row[1]:.2f} ms before")
        except Exception as error:  # a timing only reports
            log(f"  timing {seq} tokens: not measured ({type(error).__name__}: {error})")
        finally:
            torch.cuda.empty_cache()


@gpu_test_main(exact_world_size=1, prefix="wide_head_attention")
def run(ctx):
    checks: dict[str, bool] = {}
    # First, so no other check has compiled a length class the warm-up would have missed.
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
