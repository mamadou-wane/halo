"""Short-sequence launch overhead optimizations for Inkling 2: fused attention-residual softmax & backward-prep kernels
under ``TRITON_INTERPRET=1`` in a fresh process, ``CachedTritonLauncher`` cache/invalidation/alignment/const/hook/debug
guards, cached ``proj.flip`` (including across ``inference_mode``), cached ``conv_mask`` fp32 conversion (including on
inference tensors), and zero-``nonzero`` CUDA conv position handling."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopRelativePositionBias
from triton import knobs
from triton.backends.nvidia.compiler import CUDABackend, GPUTarget
from triton.runtime import driver, jit

from halo.kernels import inkling2_norms
from halo.kernels.inkling2_conv import _CONV_MASK_FP32_ATTR, _conv_mask_fp32
from halo.kernels.triton_launch import CachedTritonLauncher
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.repo import probe_findings

_MARKER = "INKLING2_LAUNCH_OPTS_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.inkling2_kernel_probes import {fn}
print({marker!r} + "|".join({fn}({args})))
"""


@pytest.mark.parametrize("q_count", [1, 3, 4], ids=["Q1", "Q3", "Q4"])
def test_fused_residual_softmax_and_bwd_prep_kernels(q_count):
    """Fused softmax+wr and 14-in-1 backward prep kernels match fp64 references across Inkling 2 block counts."""
    probe = _PROBE.format(fn="residual_softmax_bwd_prep_findings", marker=_MARKER, args=f"{q_count!r}")
    findings = probe_findings(probe, _MARKER)
    assert not findings, "\n".join(findings)


@pytest.mark.parametrize("k_prev", [0, 3, 15, 16], ids=["K1", "K4", "K16_fused", "K17_fallback"])
def test_fused_attention_residual_prep_seam_end_to_end(k_prev):
    """``_FusedAttentionResidual`` routes ``K <= 16`` through the fused Triton softmax/bwd-prep kernels and ``K > 16``
    through the PyTorch fallback, matching fp64 forward and backward across both seams."""
    probe = _PROBE.format(fn="residual_prep_seam_findings", marker=_MARKER, args=f"{k_prev!r}")
    findings = probe_findings(probe, _MARKER)
    assert not findings, "\n".join(findings)


def test_cached_triton_launcher_hits_guards_and_invalidates(monkeypatch):
    """``CachedTritonLauncher`` bypasses ``JITFunction.run`` on cache hit, falls back on misaligned pointers, bad int
    divisibility, constant-arg mismatch, ``i32`` overflow, hooks, debug, and instrumentation mode, and auto-invalidates
    on ``device_caches.clear()`` (including const-guarded entries and external direct recompiles)."""
    raw = inkling2_norms._sigmoid_mul_fwd_kernel
    if not hasattr(raw, "device_caches"):
        pytest.skip("requires non-interpreted Triton JITFunction (unset TRITON_INTERPRET)")
    k = raw
    backend = CUDABackend(GPUTarget("cuda", 90, 64))
    binder = jit.create_function_from_signature(k.signature, k.params, backend)

    fast_calls: list[tuple[int, tuple]] = []
    fallback_calls: list[tuple] = []
    compiled_gen = 0

    class _FakeCompiled:
        def __init__(self, gen_id, sig, consts, attrs):
            self.gen_id = gen_id
            self.function = 777 + gen_id
            self.packed_metadata = (4, 1, 0)
            self.src = types.SimpleNamespace(
                fn=types.SimpleNamespace(launch_metadata=None),
                signature=sig,
                constants=consts,
                attrs=attrs,
            )

        def run(self, *args):
            fast_calls.append((self.gen_id, args))

    class _FakeDriver:
        def get_current_device(self):
            return 0

        def get_current_stream(self, dev):
            return 4242

    def fake_run(*args, grid, warmup, **kwargs):
        nonlocal compiled_gen
        fallback_calls.append((grid, args, kwargs))
        kw = {**kwargs, "debug": False, "instrumentation_mode": ""}
        bound, spec, opts = binder(*args, **kw)
        _, sig, consts, attrs = k._pack_args(backend, kw, bound, spec, opts)
        ck = jit.compute_cache_key(k.device_caches[0][1], spec, opts)
        compiled = k.device_caches[0][0].get(ck)
        if compiled is None:
            compiled_gen += 1
            compiled = _FakeCompiled(compiled_gen, sig, consts, attrs)
            k.device_caches[0][0][ck] = compiled
        return compiled

    orig_caches = dict(k.device_caches)
    k.device_caches.clear()
    k.device_caches[0] = ({}, {}, backend.target, backend, binder)
    monkeypatch.setattr(k, "run", fake_run)
    monkeypatch.setattr(driver, "_active", _FakeDriver())
    try:
        launcher = CachedTritonLauncher(k)
        # Allocate oversized buffers so base pointers are 16B-aligned and [1:] is misaligned by 2 bytes.
        x_big = torch.empty(2049, dtype=torch.bfloat16)
        x = x_big[:2048].view(32, 64)
        g = torch.empty(32, 64, dtype=torch.bfloat16)
        out = torch.empty(32, 64, dtype=torch.bfloat16)
        assert (x.data_ptr() & 15) == 0 and (g.data_ptr() & 15) == 0 and (out.data_ptr() & 15) == 0

        # 1. First call misses and populates cache.
        launcher(0, (8, 1), (x.dtype, g.dtype, 64), (x, g, out, 32, 64, 512, 4))
        assert len(fallback_calls) == 1 and len(fast_calls) == 0

        # 2. Second call hits fast path directly without invoking JITFunction.run.
        launcher(0, (8, 1), (x.dtype, g.dtype, 64), (x, g, out, 32, 64, 512, 4))
        assert len(fallback_calls) == 1 and len(fast_calls) == 1
        assert fast_calls[0][0] == 1 and fast_calls[0][1][:6] == (8, 1, 1, 4242, 778, (4, 1, 0))

        # 3. Misaligned pointer (div16_ptrs guard) falls back safely.
        x_unaligned = x_big[1:2049].view(32, 64)
        assert (x_unaligned.data_ptr() & 15) != 0
        launcher(0, (8, 1), (x.dtype, g.dtype, 64), (x_unaligned, g, out, 32, 64, 512, 4))
        assert len(fallback_calls) == 2 and len(fast_calls) == 1

        # 4. Odd integer violating div16_ints guard (compiled with width=64) falls back safely.
        launcher(0, (8, 1), (x.dtype, g.dtype, 64), (x, g, out, 32, 65, 512, 4))
        assert len(fallback_calls) == 3 and len(fast_calls) == 1

        # 5. Constant-arg guard (width=1 specialized as constexpr 1): width=1 hits fast, width=2 falls back.
        launcher(0, (8, 1), (x.dtype, g.dtype, "const1"), (x, g, out, 32, 1, 512, 4))
        assert len(fallback_calls) == 4 and len(fast_calls) == 1
        launcher(0, (8, 1), (x.dtype, g.dtype, "const1"), (x, g, out, 32, 1, 512, 4))
        assert len(fallback_calls) == 4 and len(fast_calls) == 2
        launcher(0, (8, 1), (x.dtype, g.dtype, "const1"), (x, g, out, 32, 2, 512, 4))
        assert len(fallback_calls) == 5 and len(fast_calls) == 2

        # 6. i32 overflow guard falls back safely.
        launcher(0, (8, 1), (x.dtype, g.dtype, 64), (x, g, out, 1 << 32, 64, 512, 4))
        assert len(fallback_calls) == 6 and len(fast_calls) == 2

        # 7. launch_enter_hook active -> falls back safely.
        def _hook(_meta):
            return None

        knobs.runtime.launch_enter_hook.add(_hook)
        try:
            launcher(0, (8, 1), (x.dtype, g.dtype, 64), (x, g, out, 32, 64, 512, 4))
            assert len(fallback_calls) == 7 and len(fast_calls) == 2
        finally:
            knobs.runtime.launch_enter_hook.remove(_hook)

        # 8. knobs.runtime.debug / knobs.compilation.instrumentation_mode -> fall back safely.
        orig_debug = knobs.runtime.debug
        knobs.runtime.debug = True
        try:
            launcher(0, (8, 1), (x.dtype, g.dtype, 64), (x, g, out, 32, 64, 512, 4))
            assert len(fallback_calls) == 8 and len(fast_calls) == 2
        finally:
            knobs.runtime.debug = orig_debug

        orig_inst = knobs.compilation.instrumentation_mode
        knobs.compilation.instrumentation_mode = "proton"
        try:
            launcher(0, (8, 1), (x.dtype, g.dtype, 64), (x, g, out, 32, 64, 512, 4))
            assert len(fallback_calls) == 9 and len(fast_calls) == 2
        finally:
            knobs.compilation.instrumentation_mode = orig_inst

        # 9. Clearing device_caches automatically invalidates the fast entry (including const-guarded entries).
        k.device_caches.clear()
        k.device_caches[0] = ({}, {}, backend.target, backend, binder)
        launcher(0, (8, 1), (x.dtype, g.dtype, 64), (x, g, out, 32, 64, 512, 4))
        assert len(fallback_calls) == 10 and len(fast_calls) == 2
        launcher(0, (8, 1), (x.dtype, g.dtype, 64), (x, g, out, 32, 64, 512, 4))
        assert len(fallback_calls) == 10 and len(fast_calls) == 3
        gen_before_ext = fast_calls[-1][0]

        # Stale const-guarded entry re-caches after clear rather than falling back forever.
        launcher(0, (8, 1), (x.dtype, g.dtype, "const1"), (x, g, out, 32, 1, 512, 4))
        assert len(fallback_calls) == 11 and len(fast_calls) == 3
        launcher(0, (8, 1), (x.dtype, g.dtype, "const1"), (x, g, out, 32, 1, 512, 4))
        assert len(fallback_calls) == 11 and len(fast_calls) == 4

        # 10. Clear followed by external direct k.run recompile invalidates stale compiled binary too.
        k.device_caches.clear()
        k.device_caches[0] = ({}, {}, backend.target, backend, binder)
        ext_compiled = k.run(x, g, out, 32, 64, grid=(8, 1), warmup=False, BLOCK=512, ROWS=4)
        assert ext_compiled.gen_id > gen_before_ext and len(fallback_calls) == 12
        launcher(0, (8, 1), (x.dtype, g.dtype, 64), (x, g, out, 32, 64, 512, 4))
        assert len(fallback_calls) == 13 and len(fast_calls) == 4
        launcher(0, (8, 1), (x.dtype, g.dtype, 64), (x, g, out, 32, 64, 512, 4))
        assert len(fallback_calls) == 13 and len(fast_calls) == 5
        assert fast_calls[-1][0] == ext_compiled.gen_id
    finally:
        k.device_caches.clear()
        k.device_caches.update(orig_caches)


def test_conv_mask_cache_proj_flip_cache_and_conv_doc_positions(monkeypatch):
    """Cached ``conv_mask`` fp32 conversion (including inference tensors), frozen ``proj.flip(-1)`` cache (including
    across ``inference_mode`` -> train backward), and zero-``nonzero`` conv positions."""
    apply_inkling2_patches()

    # 1. _conv_mask_fp32 caches per tensor version, invalidates on mutation, and stays safe under inference_mode.
    mask_i64 = torch.ones(2, 16, dtype=torch.int64)
    m1 = _conv_mask_fp32(mask_i64)
    m2 = _conv_mask_fp32(mask_i64)
    assert m1 is m2 and m1.dtype is torch.float32
    mask_i64[0, 0] = 0
    m3 = _conv_mask_fp32(mask_i64)
    assert m3 is not m1 and m3[0, 0].item() == 0.0

    # Normal mask allocated outside inference_mode, cast inside inference_mode, must not poison cache for training.
    fresh_mask = torch.ones(2, 4, dtype=torch.int64)
    assert not fresh_mask.is_inference()
    with torch.inference_mode():
        inf_mask = torch.tensor([[1, 1, 0, 1], [1, 1, 1, 1]], dtype=torch.int64)
        assert inf_mask.is_inference()
        inf_out = _conv_mask_fp32(inf_mask)
        assert inf_out is not None and inf_out.dtype is torch.float32 and inf_out[0, 2].item() == 0.0

        in_mode_out = _conv_mask_fp32(fresh_mask)
        assert in_mode_out is not None and in_mode_out.dtype is torch.float32
        assert not hasattr(fresh_mask, _CONV_MASK_FP32_ATTR)
    train_out = _conv_mask_fp32(fresh_mask)
    assert train_out is not None and not train_out.is_inference()

    # 2. Frozen proj.flip(-1) cache in Inkling2LoopRelativePositionBias reuses flipped tensor, tracks mutation, and
    #    survives an inference_mode forward followed by a training backward.
    cfg = Inkling2LoopTextConfig(
        hidden_size=32, num_attention_heads=2, swa_num_attention_heads=2, d_rel=8, rel_extent=16, swa_rel_extent=16
    )
    rpb = Inkling2LoopRelativePositionBias(cfg, num_heads=2, rel_extent=16, log_scaling=False).eval()
    nn.init.normal_(rpb.proj)
    rpb.emits_compact_logits = True
    h = torch.randn(1, 8, 32)
    rel_dist = torch.zeros((), dtype=torch.long).expand(8, 8)
    pos = torch.arange(8).unsqueeze(0)

    rpb.proj.requires_grad_(False)
    with torch.inference_mode():
        inf_rpb_out = rpb(h, rel_dist, pos)
        assert inf_rpb_out.shape == (1, 2, 8, 16)
    h_train = h.clone().requires_grad_(True)
    rpb.train()(h_train, rel_dist, pos).sum().backward()
    assert h_train.grad is not None and h_train.grad.norm().item() > 0.0

    rpb.eval()
    out1 = rpb(h, rel_dist, pos)
    cached1 = rpb._halo_proj_flipped[1]
    assert not cached1.is_inference()
    out2 = rpb(h, rel_dist, pos)
    assert rpb._halo_proj_flipped[1] is cached1
    torch.testing.assert_close(out1, out2)
    with torch.no_grad():
        rpb.proj.mul_(2.0)
    out3 = rpb(h, rel_dist, pos)
    assert rpb._halo_proj_flipped[1] is not cached1
    torch.testing.assert_close(out3, out1 * 2.0)

    # Trainable proj stays live for autograd.
    rpb.proj.requires_grad_(True)
    rpb.zero_grad(set_to_none=True)
    rpb(h, rel_dist, pos).sum().backward()
    assert rpb.proj.grad is not None and rpb.proj.grad.norm().item() > 0.0

    # 3. _conv_doc_positions never calls crossing_taps (torch.nonzero) and preserves all restart ValueErrors.
    monkeypatch.setattr(
        inkling2_family, "crossing_taps", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("sync"))
    )
    conv = types.SimpleNamespace(document_positions=torch.arange(12).unsqueeze(0), conv_kernel_size=4)
    assert inkling2_family._conv_doc_positions(conv, torch.zeros(1, 12, 8)) is None

    packed_pos = torch.tensor([[0, 1, 2, 0, 1, 2]])
    conv.document_positions = packed_pos
    doc_pos = inkling2_family._conv_doc_positions(conv, torch.zeros(1, 6, 8))
    assert doc_pos is not None and torch.equal(doc_pos, packed_pos[0])
    with pytest.raises(ValueError, match="shares one position_ids row that restarts"):
        inkling2_family._conv_doc_positions(conv, torch.zeros(2, 6, 8))

    conv.document_positions = packed_pos.expand(2, 6).clone()
    with pytest.raises(ValueError, match="restart inside a row"):
        inkling2_family._conv_doc_positions(conv, torch.zeros(2, 6, 8))

    # 4. _is_unweighted_norm matches parameter-free norm semantics without calling named_modules().
    class _Unweighted(nn.Module):
        def __init__(self):
            super().__init__()
            self.eps = 1e-6

    class _Weighted(nn.Module):
        def __init__(self):
            super().__init__()
            self.eps = 1e-6
            self.weight = nn.Parameter(torch.ones(4))

    class _ChildParam(nn.Module):
        def __init__(self):
            super().__init__()
            self.eps = 1e-6
            self.sub = nn.Linear(4, 4)

    assert inkling2_family._is_unweighted_norm(_Unweighted())
    assert not inkling2_family._is_unweighted_norm(_Weighted())
    assert not inkling2_family._is_unweighted_norm(_ChildParam())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
