#!/usr/bin/env python
"""The sliding-window attention kernel on SM100/SM103: Gemma 4's sliding call (16 query / 8 KV heads, head_dim 256,
window 1,024, scale 1.0, RMS-normed rows) against fp64 and FlexAttention / mem-efficient SDPA, batch 1 and 2, tails,
partial gradients, determinism, dispatch, tiny Gemma 4 training, zero post-warmup compiles, and timing."""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels import sliding_window_attention as kernels
from halo.kernels.sliding_window_attention import (
    sliding_window_attention,
    supports_sliding_window_attention,
    warm_sliding_window_attention,
)
from halo.models.attention import sdpa_flex_sliding
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

HEADS, KV_HEADS, HEAD_DIM, WINDOW, SEQ = 16, 8, 256, 1024, 2048
SCALE = 1.0
FP64_REL_TOL = 2e-2
SDPA_ERROR_RATIO = 2.0
MODEL_ERROR_RATIO = 2.0
MODEL_ERROR_FLOOR = 1e-3
LAUNCH_LENGTHS = (1, 37, 333, 1024, 2048, 2049)
LAUNCH_VARIANTS = ((2, 1024, SCALE), (1, 32, HEAD_DIM**-0.5), (1, 1024, 1))
TIMED_POINTS = ((1024, 1), (1024, 16), (2048, 1), (2048, 8), (4096, 1), (4096, 4), (8192, 1), (8192, 2), (16384, 1))
KERNELS = (
    kernels._sliding_forward_kernel,
    kernels._sliding_delta_kernel,
    kernels._sliding_dv_kernel,
    kernels._sliding_dk_kernel,
    kernels._sliding_dq_kernel,
)

_probe = [
    torch.zeros(1, count, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) for count in (HEADS, KV_HEADS, KV_HEADS)
]
if not supports_sliding_window_attention(*_probe, WINDOW):
    log(f"SKIP: sliding_window_attention does not run on capability {torch.cuda.get_device_capability()}")
    sys.exit(0)


def _gemma4_inputs(seq=SEQ, heads=HEADS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, seed=0, batch=1):
    generator = torch.Generator("cuda").manual_seed(seed)

    def rms_normed(count):
        x = torch.randn(batch, seq, count, head_dim, device="cuda", generator=generator)
        return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16().transpose(1, 2)

    upstream = torch.randn(batch, seq, heads, head_dim, device="cuda", generator=generator).bfloat16()
    return rms_normed(heads), rms_normed(kv_heads), rms_normed(kv_heads), upstream


def _sliding_mask(seq: int, window: int = WINDOW, batch: int = 1) -> torch.Tensor:
    pos = torch.arange(seq, device="cuda")
    diff = pos[:, None] - pos[None, :]
    m = (diff >= 0) & (diff < window)
    return m[None, None].expand(batch, 1, seq, seq).contiguous()


def _fp64_reference(q, k, v, upstream, window=WINDOW, trained="qkv", scale=SCALE):
    group = q.shape[1] // k.shape[1]
    mask = _sliding_mask(q.shape[2], window)[0, 0]
    parts = []
    # One KV head at a time keeps the fp64 scores at 8,192 tokens to a few GiB.
    for kv in range(k.shape[1]):
        heads = slice(kv * group, (kv + 1) * group)
        slices = (q[:, heads], k[:, kv : kv + 1], v[:, kv : kv + 1])
        inputs = [t.detach().double().requires_grad_(name in trained) for t, name in zip(slices, "qkv", strict=True)]
        keys, values = (t.repeat_interleave(group, 1) for t in inputs[1:])
        scores = (inputs[0] @ keys.transpose(-1, -2) * scale).masked_fill(~mask, float("-inf"))
        out = (torch.softmax(scores, -1) @ values).transpose(1, 2).contiguous()
        out.backward(upstream[:, :, heads].double())
        parts.append((out.detach(), *(t.grad for t in inputs)))
    return tuple(
        None if pieces[0] is None else torch.cat(pieces, dim)
        for pieces, dim in zip(zip(*parts, strict=True), (2, 1, 1, 1), strict=True)
    )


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


def _mem_efficient_sdpa(q, k, v, window=WINDOW, scale=SCALE):
    group = q.shape[1] // k.shape[1]
    mask = _sliding_mask(q.shape[2], window, q.shape[0])
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        return (
            torch.nn.functional.scaled_dot_product_attention(
                q, k.repeat_interleave(group, 1), v.repeat_interleave(group, 1), attn_mask=mask, scale=scale
            )
            .transpose(1, 2)
            .contiguous()
        )


def test_gemma4_sliding_call_matches_fp64_and_is_deterministic():
    for seq in (1024, 2048, 4096, 8192):
        q, k, v, upstream = _gemma4_inputs(seq=seq)
        reference = _fp64_reference(q, k, v, upstream, window=WINDOW)
        got1 = _run(lambda *t: sliding_window_attention(*t, WINDOW, SCALE), q, k, v, upstream)
        got2 = _run(lambda *t: sliding_window_attention(*t, WINDOW, SCALE), q, k, v, upstream)
        for nm, a, b in zip(("out", "dq", "dk", "dv"), got1, got2, strict=True):
            assert torch.equal(a, b), f"seq={seq} {nm} not bitwise deterministic"
        kernel = _errors(got1, reference)
        sdpa = _errors(_run(lambda *t: _mem_efficient_sdpa(*t, WINDOW, SCALE), q, k, v, upstream), reference)
        log(f"  vs fp64 at {seq} tokens (W={WINDOW}): kernel {kernel}, SDPA {sdpa}")
        for name, error in kernel.items():
            assert error <= FP64_REL_TOL, f"seq={seq} {name}: {error:.2e}"
            assert error <= SDPA_ERROR_RATIO * sdpa[name], f"seq={seq} {name}: {error:.2e} vs SDPA {sdpa[name]:.2e}"
        del q, k, v, upstream, reference, got1, got2
        torch.cuda.empty_cache()


def test_tails_batch2_scales_and_partial_gradients_match_fp64():
    cases = [
        ("bshd", "qkv", HEADS, KV_HEADS, 1, 333, 128, SCALE),
        ("contiguous", "qkv", HEADS, KV_HEADS, 1, 333, 128, SCALE),
        ("bshd", "qkv", HEADS, KV_HEADS, 2, 2048, 1024, HEAD_DIM**-0.5),
        ("bshd", "q", HEADS, KV_HEADS, 1, 333, 128, SCALE),
        ("bshd", "k", HEADS, KV_HEADS, 1, 333, 128, SCALE),
        ("bshd", "kv", HEADS, KV_HEADS, 1, 333, 128, SCALE),
        ("bshd", "v", HEADS, KV_HEADS, 1, 333, 128, SCALE),
        ("bshd", "qkv", 6, 2, 1, 333, 97, SCALE),
    ]
    for layout, trained, heads, kv_heads, batch, seq, window, scale in cases:
        q, k, v, upstream = _gemma4_inputs(seq, heads, kv_heads, seed=len(trained) + batch, batch=batch)
        if layout == "contiguous":
            q, k, v = (t.contiguous() for t in (q, k, v))
        measured = _run(lambda *t, w=window, sc=scale: sliding_window_attention(*t, w, sc), q, k, v, upstream, trained)
        reference = _fp64_reference(q, k, v, upstream, window=window, trained=trained, scale=scale)
        tag = f"{layout} trained={trained} H={heads}/{kv_heads} B={batch} S={seq} W={window}"
        for name, got, want in zip("qkv", measured[1:], reference[1:], strict=True):
            assert (got is None) == (name not in trained), f"{tag}: d{name} present={got is not None}"
        for name, error in _errors(measured, reference).items():
            assert error <= FP64_REL_TOL, f"{tag}: {name} {error:.2e}"


def _counting(function, calls: list):
    return lambda *args, **kwargs: calls.append(1) or function(*args, **kwargs)


def test_gemma4_sliding_dispatch_and_fallback():
    q, k, v, upstream = _gemma4_inputs(seq=2048, batch=2)
    module = causal_attention(HEADS, KV_HEADS, HEAD_DIM, scaling=SCALE, sliding_window=WINDOW)
    pure = _sliding_mask(2048, WINDOW, batch=2)
    pos = torch.arange(2048, device="cuda")
    doc = pos >= 1024
    packed = (
        (((doc[:, None] == doc[None]) & (pos[None] <= pos[:, None]) & (pos[:, None] - pos[None] < WINDOW))[None, None])
        .expand(2, 1, 2048, 2048)
        .contiguous()
    )
    tma_calls, flex_calls = [], []
    with (
        patch.dict(os.environ, {"HALO_SLIDING_WINDOW_ATTN": "1"}),
        patch.object(sdpa_flex_sliding, "sliding_window_attention", _counting(sliding_window_attention, tma_calls)),
        patch.object(
            sdpa_flex_sliding,
            "_block_sparse_attention",
            _counting(sdpa_flex_sliding._block_sparse_attention, flex_calls),
        ),
    ):
        inputs = [t.detach().clone().requires_grad_() for t in (q, k, v)]
        out, weights = sdpa_flex_sliding.flex_sliding_attention(
            module, *inputs, pure, scaling=SCALE, sliding_window=WINDOW
        )
        out.backward(upstream)
        assert (tma_calls, flex_calls, weights) == ([1], [], None)
        assert out.shape == (2, 2048, HEADS, HEAD_DIM) and out.is_contiguous()
        assert torch.equal(out, sliding_window_attention(q, k, v, WINDOW, SCALE))
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in inputs)

        sdpa_flex_sliding.flex_sliding_attention(module, q, k, v, packed, scaling=SCALE, sliding_window=WINDOW)
        with patch.dict(os.environ, {"HALO_SLIDING_WINDOW_ATTN": "0"}):
            sdpa_flex_sliding.flex_sliding_attention(module, q, k, v, pure, scaling=SCALE, sliding_window=WINDOW)
    assert (tma_calls, flex_calls) == ([1], [1, 1])


def _tiny_gemma4(attn: str) -> Gemma4ForCausalLM:
    config = Gemma4TextConfig(
        **{**TINY_GEMMA4_WIDE_HEAD_CONFIG, "head_dim": 64, "sliding_window": 128},
        layer_types=["sliding_attention", "full_attention"],
    )
    config._attn_implementation = attn
    return Gemma4ForCausalLM(config).cuda()


def _loss_and_grads(model, ids):
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    loss.backward()
    return loss.detach().float(), {n: p.grad.float() for n, p in model.named_parameters() if p.grad is not None}


def test_tiny_gemma4_trains_with_sliding_window_kernel():
    name = sdpa_flex_sliding.register_flex_sliding_attention()
    torch.manual_seed(0)
    reference = _tiny_gemma4(name).float()
    ids = torch.randint(3, 256, (2, 300), device="cuda")
    ref_loss, ref_grads = _loss_and_grads(reference, ids)
    errors, calls = {}, []
    for knob in ("1", "0"):
        model = _tiny_gemma4(name)
        model.load_state_dict(reference.state_dict())
        with (
            patch.dict(os.environ, {"HALO_SLIDING_WINDOW_ATTN": knob}),
            patch.object(sdpa_flex_sliding, "sliding_window_attention", _counting(sliding_window_attention, calls)),
        ):
            loss, grads = _loss_and_grads(model.to(torch.bfloat16), ids)
        errors[knob] = (
            abs(loss.item() - ref_loss.item()),
            {k: fro_rel_err(grads[k], ref_grads[k]) for k in ref_grads},
        )
    assert len(calls) == 1, f"{len(calls)} sliding kernel calls, want 1"
    (k_loss, k_grads), (f_loss, f_grads) = errors["1"], errors["0"]
    assert k_loss <= MODEL_ERROR_RATIO * f_loss + MODEL_ERROR_FLOOR, (k_loss, f_loss)
    for key, floor in f_grads.items():
        assert k_grads[key] <= MODEL_ERROR_RATIO * floor + MODEL_ERROR_FLOOR, (key, k_grads[key], floor)


def _binaries() -> list[int]:
    device = torch.cuda.current_device()
    return [len(kernel.device_caches[device][0]) for kernel in KERNELS]


def test_warm_up_leaves_no_post_warmup_compiles():
    assert warm_sliding_window_attention(
        HEADS, KV_HEADS, HEAD_DIM, WINDOW, dtype=torch.bfloat16, device=torch.device("cuda")
    )
    warmed = _binaries()
    assert all(warmed), f"warm-up did not compile every kernel: {warmed}"
    for seq in LAUNCH_LENGTHS:
        for trained in ("qkv", "q", "v"):
            q, k, v, upstream = _gemma4_inputs(seq)
            _run(lambda *t: sliding_window_attention(*t, WINDOW, SCALE), q, k, v, upstream, trained)
        with torch.no_grad():
            sliding_window_attention(q, k, v, WINDOW, SCALE)
    for batch, window, scale in LAUNCH_VARIANTS:
        q, k, v, upstream = _gemma4_inputs(37, batch=batch)
        _run(lambda *t, w=window, sc=scale: sliding_window_attention(*t, w, sc), q, k, v, upstream)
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


def report_timings():
    module = causal_attention(HEADS, KV_HEADS, HEAD_DIM, scaling=SCALE, sliding_window=WINDOW)
    for seq, batch in TIMED_POINTS:
        try:
            q, k, v, upstream = _gemma4_inputs(seq=seq, batch=batch)
            # Gemma 4's fused RoPE/V-norm hand contiguous [B, H, S, D] inputs to attention.
            ins_tma = [t.detach().contiguous().requires_grad_() for t in (q, k, v)]
            ins_prev = [t.detach().contiguous().requires_grad_() for t in (q, k, v)]
            mask = _sliding_mask(seq, WINDOW, batch=batch)

            def run_tma(ins=ins_tma, upstream=upstream):
                for t in ins:
                    t.grad = None
                sliding_window_attention(*ins, WINDOW, SCALE).backward(upstream)

            def run_prev(ins=ins_prev, upstream=upstream, mask=mask):
                for t in ins:
                    t.grad = None
                with patch.dict(os.environ, {"HALO_SLIDING_WINDOW_ATTN": "0"}):
                    out, _ = sdpa_flex_sliding.flex_sliding_attention(
                        module, *ins, mask, scaling=SCALE, sliding_window=WINDOW
                    )
                out.backward(upstream)

            t_tma = _milliseconds(run_tma)
            t_prev = _milliseconds(run_prev)
            log(
                f"  {seq:5d}x{batch:<2d} fwd+bwd (1 layer): sliding_tma {t_tma:6.2f} ms vs prev {t_prev:6.2f} ms ({t_prev / t_tma:.2f}x)"
            )
        except Exception as error:
            log(f"  {seq:5d}x{batch:<2d} fwd+bwd (1 layer): not measured ({type(error).__name__}: {error})")
        finally:
            torch.cuda.empty_cache()


@gpu_test_main(exact_world_size=1, prefix="sliding_window_attention")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    # First, so no earlier check has already compiled a shape that warm-up would have missed.
    record_check(checks, "warm_up_leaves_no_compile", test_warm_up_leaves_no_post_warmup_compiles)
    record_check(
        checks, "gemma4_sliding_fp64_and_determinism", test_gemma4_sliding_call_matches_fp64_and_is_deterministic
    )
    record_check(
        checks, "tails_batch2_scales_and_partial_grads", test_tails_batch2_scales_and_partial_gradients_match_fp64
    )
    record_check(checks, "gemma4_sliding_dispatch_and_fallback", test_gemma4_sliding_dispatch_and_fallback)
    record_check(checks, "tiny_gemma4_sliding_training", test_tiny_gemma4_trains_with_sliding_window_kernel)
    report_timings()
    return {"checks": checks}


if __name__ == "__main__":
    run()
