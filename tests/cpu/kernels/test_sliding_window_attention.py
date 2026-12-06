#!/usr/bin/env python
"""CPU + Triton-interpreter tests for ``sliding_window_attention`` and its ``sdpa_flex_sliding`` dispatch."""

from __future__ import annotations

import inspect
import os
import subprocess
import tempfile

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import sliding_window_attention as swa
from halo.kernels.sliding_window_attention import (
    DEFAULT_CONFIG,
    SUPPORTED_HEAD_DIMS,
    sliding_window_attention,
    supports_sliding_window_attention,
    warm_sliding_window_attention,
)
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV
from tests.common.attention_stubs import causal_attention
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

_MARKER = "SLIDING_WINDOW_ATTENTION_FINDINGS:"

_NUMERICS_PROBE = """
import os, warnings
os.environ["TRITON_INTERPRET"] = "1"
warnings.filterwarnings("ignore", category=RuntimeWarning)
import torch
from tests.common import wide_head_attention_reference as _
from halo.kernels.sliding_window_attention import DEFAULT_CONFIG, LaunchConfig, sliding_window_attention

def fp64_ref(q, k, v, window, scale, grad_out, trained="qkv"):
    qs = [t.detach().double().requires_grad_(c in trained) for t, c in zip((q, k, v), "qkv", strict=True)]
    g, pos = q.shape[1] // k.shape[1], torch.arange(q.shape[2])
    mask = ((pos[:, None] - pos[None, :]) >= 0) & ((pos[:, None] - pos[None, :]) < window)
    scores = (qs[0] @ qs[1].repeat_interleave(g, 1).transpose(-1, -2) * scale).masked_fill(~mask, float("-inf"))
    out = (torch.softmax(scores, -1) @ qs[2].repeat_interleave(g, 1)).transpose(1, 2).contiguous()
    if any(t.requires_grad for t in qs):
        out.backward(grad_out.double())
    return out.detach(), *(t.grad for t in qs)

dtype = getattr(torch, {dtype_name!r})
tol = 2e-5 if dtype == torch.float32 else 2e-2
small = LaunchConfig(32, 16, 2, 16, 32, 2, 16, 32, 2, 32, 16, 2, 4)
cases = [
    (1, 4, 2, 1, 64, 1, 1.0, small, "qkv", "contiguous"),
    (1, 4, 2, 31, 64, 16, 1.0, DEFAULT_CONFIG, "qkv", "bshd"),
    (2, 4, 2, 70, 64, 32, 64**-0.5, small, "qkv", "bshd"),
    (1, 6, 2, 65, 64, 32, 1.0, DEFAULT_CONFIG, "qkv", "misaligned"),
    (1, 4, 4, 50, 64, 1, 1.0, small, "qkv", "contiguous"),
    *((1, 4, 2, 50, 64, 20, 1.0, small, tr, "contiguous") for tr in ("q", "k", "kv", "v", "")),
    (1, 4, 2, 200, 256, 97, 1.0, DEFAULT_CONFIG, "qkv", "bshd"),
    (2, 4, 2, 130, 256, 1024, 1.0, DEFAULT_CONFIG, "qkv", "bshd"),
]
findings = []
torch.manual_seed(0)
for b, hq, hkv, s, d, w, sc, cfg, trained, layout in cases:
    def mk(nh):
        if layout == "bshd": return (torch.randn(b, s, nh, d) * 0.25).to(dtype).transpose(1, 2)
        if layout == "misaligned": return (torch.randn(b, nh, s + 1, d) * 0.25).to(dtype)[:, :, 1:]
        return (torch.randn(b, nh, s, d) * 0.25).to(dtype)
    q, k, v = mk(hq), mk(hkv), mk(hkv)
    go = torch.randn(b, s, hq, d).to(dtype)
    ref = fp64_ref(q, k, v, w, sc, go, trained)
    ins = [t.detach().clone().requires_grad_(c in trained) for t, c in zip((q, k, v), "qkv", strict=True)]
    out = sliding_window_attention(*ins, w, sc, config=cfg)
    if out.shape != (b, s, hq, d) or not out.is_contiguous():
        findings.append(f"bad layout {{out.shape}} contig={{out.is_contiguous()}}")
    if trained:
        out.backward(go)
    for nm, a, r in zip(("out", "dq", "dk", "dv"), (out.detach(), *(t.grad for t in ins)), ref, strict=True):
        if r is None:
            if a is not None: findings.append(f"S={{s}} W={{w}} {{nm}}: expected None")
        elif a is None or not torch.isfinite(a).all():
            findings.append(f"S={{s}} W={{w}} {{nm}}: missing or non-finite")
        else:
            bn = r.double().norm().item()
            err = (a.double() - r.double()).norm().item() / (bn if bn > 1e-10 else 1.0)
            if err >= tol: findings.append(f"S={{s}} W={{w}} {{nm}}: err={{err:.3e}} >= {{tol}}")
    if trained == "qkv" and s == 70:
        ins2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
        out2 = sliding_window_attention(*ins2, w, sc, config=cfg)
        out2.backward(go)
        if not (torch.equal(out, out2) and all(torch.equal(a.grad, b.grad) for a, b in zip(ins, ins2, strict=True))):
            findings.append("non-deterministic repeat")
print({marker!r} + "|".join(findings))
"""

_LAUNCH_KEY_PROBE = """
import os, warnings
os.environ["TRITON_INTERPRET"] = "1"
warnings.filterwarnings("ignore", category=RuntimeWarning)
import torch, triton
from tests.common import wide_head_attention_reference as _
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys
from halo.kernels import sliding_window_attention as sw

if {specialize_s}:
    sw._sliding_forward_kernel = triton.jit(sw._sliding_forward_kernel.fn)
small = sw.LaunchConfig(32, 16, 2, 16, 32, 2, 16, 32, 2, 32, 16, 2, 4)
kernels = (sw._sliding_forward_kernel, sw._sliding_delta_kernel, sw._sliding_dv_kernel, sw._sliding_dk_kernel, sw._sliding_dq_kernel)
with recorded_launch_keys(kernels) as keys:
    for b, hq, hkv, s, w, sc in [
        (1, 4, 2, 32, 1024, 1.0), (1, 4, 2, 1, 1, 1), (1, 4, 2, 17, 16, 256**-0.5),
        (2, 4, 2, 33, 1024, 1.0), (1, 8, 4, 33, 64, 1.0),
    ]:
        qkv = [torch.zeros(b, nh, s, 64, dtype=torch.bfloat16, requires_grad=True) for nh in (hq, hkv, hkv)]
        sw.sliding_window_attention(*qkv, w, sc, config=small).sum().backward()
by_fn = {{}}
for name, names, key in keys:
    by_fn.setdefault(name, (names, []))[1].append(key)
findings = [
    f"{{name}}: {{moved_arguments(names, k, klist[0])}}"
    for name, (names, klist) in by_fn.items()
    for k in klist[1:]
    if k != klist[0]
]
print({marker!r} + "|".join(findings))
"""


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_sliding_window_kernels_match_fp64_and_are_deterministic(dtype_name):
    assert probe_findings(_NUMERICS_PROBE.format(dtype_name=dtype_name, marker=_MARKER), _MARKER) == []


def test_every_length_batch_window_and_scale_runs_one_binary():
    assert probe_findings(_LAUNCH_KEY_PROBE.format(specialize_s=False, marker=_MARKER), _MARKER) == []


def test_launch_key_check_fails_its_negative_control():
    findings = probe_findings(_LAUNCH_KEY_PROBE.format(specialize_s=True, marker=_MARKER), _MARKER)
    assert findings and any(f.startswith("_sliding_forward_kernel:") for f in findings), findings


def test_sm103_kernels_fit_shared_memory_tmem_and_zero_spills_at_gemma4_width():
    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    if not os.path.exists(ptxas):
        pytest.skip("bundled ptxas-blackwell not installed")
    target, cfg = GPUTarget("cuda", 103, 32), DEFAULT_CONFIG
    base = {"lse_ptr": "*fp32", "qk_scale": "fp32", "S": "i32", "WINDOW": "i32"}
    bwd = base | {"delta_ptr": "*fp32", "sm_scale": "fp32"}
    for d in SUPPORTED_HEAD_DIMS:

        def t3(r, dim=d):
            return f"tensordesc<bf16[1,{r},{dim}]>"

        def t4(r, dim=d):
            return f"tensordesc<bf16[1,{r},1,{dim}]>"

        def c(r, k, st, dim=d):
            return {"GROUP": 2, "D": dim, "BLOCK_M": r, "BLOCK_N": k, "NUM_STAGES": st}

        specs = (
            ("fwd", swa._sliding_forward_kernel,
             {"q_desc": t3(cfg.forward_rows), "k_desc": t3(cfg.forward_keys), "v_desc": t3(cfg.forward_keys), "o_desc": t4(cfg.forward_rows), "H_Q": "i32", **base},
             c(cfg.forward_rows, cfg.forward_keys, cfg.forward_stages), cfg.warps, cfg.forward_stages),
            ("delta", swa._sliding_delta_kernel,
             {"o_ptr": "*bf16", "do_ptr": "*bf16", "delta_ptr": "*fp32", "S": "i32", "H_Q": "i32"},
             {"D": d, "BLOCK_M": swa._DELTA_ROWS}, 4, 2),
            ("dv", swa._sliding_dv_kernel,
             {"q_desc": t3(cfg.dv_rows), "k_desc": t3(cfg.dv_keys), "do_desc": t4(cfg.dv_rows), "dv_desc": t3(cfg.dv_keys), "H_KV": "i32", **base},
             c(cfg.dv_rows, cfg.dv_keys, cfg.dv_stages), cfg.warps, cfg.dv_stages),
            ("dk", swa._sliding_dk_kernel,
             {"q_desc": t3(cfg.dk_rows), "k_desc": t3(cfg.dk_keys), "v_desc": t3(cfg.dk_keys), "do_desc": t4(cfg.dk_rows), "dk_desc": t3(cfg.dk_keys), "H_KV": "i32", **bwd},
             c(cfg.dk_rows, cfg.dk_keys, cfg.dk_stages), cfg.warps, cfg.dk_stages),
            ("dq", swa._sliding_dq_kernel,
             {"q_desc": t3(cfg.dq_rows), "k_desc": t3(cfg.dq_keys), "v_desc": t3(cfg.dq_keys), "do_ptr": "*bf16", "dq_desc": t3(cfg.dq_rows), "H_Q": "i32", **bwd},
             c(cfg.dq_rows, cfg.dq_keys, cfg.dq_stages), cfg.warps, cfg.dq_stages),
        )  # fmt: skip
        for name, fn, sig, consts, warps, stages in specs:
            compiled = triton.compile(
                ASTSource(fn=fn, signature=sig, constexprs=consts),
                target=target,
                options={"num_warps": warps, "num_stages": stages},
            )
            assert compiled.metadata.shared <= 232448, f"D={d} {name} smem={compiled.metadata.shared}"
            assert getattr(compiled.metadata, "tmem_size", 0) <= 512, f"D={d} {name} tmem"
            with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as handle:
                handle.write(compiled.asm["ptx"])
                ptx_path = handle.name
            try:
                res = subprocess.run(
                    [ptxas, "-v", "-arch=sm_103a", ptx_path, "-o", "/dev/null"],
                    capture_output=True, text=True, check=False,
                )  # fmt: skip
                assert res.returncode == 0, f"D={d} {name} ptxas failed: {res.stderr}"
                if d == 256:
                    assert "0 bytes spill stores, 0 bytes spill loads" in res.stderr, f"D=256 {name} spilled"
            finally:
                os.unlink(ptx_path)


def _inputs(batch=1, heads=16, kv_heads=8, seq=32, head_dim=256, dtype=torch.bfloat16, kv_seq=None):
    k_seq = seq if kv_seq is None else kv_seq
    return tuple(
        torch.zeros(batch, nh, s, head_dim, dtype=dtype)
        for nh, s in ((heads, seq), (kv_heads, k_seq), (kv_heads, k_seq))
    )


@pytest.fixture
def on_cuda(monkeypatch):
    capability = {"major": 10}
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (capability["major"], 3))
    return capability


@pytest.mark.parametrize(
    ("inputs", "window", "supported"),
    [
        (_inputs(head_dim=256), 1024, True),
        (_inputs(head_dim=128), 512, True),
        (_inputs(head_dim=64), 32, True),
        (_inputs(batch=4, head_dim=256), 1024, True),
        (_inputs(dtype=torch.float16), 1024, False),
        (_inputs(dtype=torch.float32), 1024, False),
        (_inputs(head_dim=512), 1024, False),
        (_inputs(head_dim=96), 1024, False),
        (_inputs(heads=6, kv_heads=4), 1024, False),
        (_inputs(kv_seq=16), 1024, False),
        (_inputs(), 0, False),
        (_inputs(batch=0), 1024, False),
        (_inputs(heads=0), 1024, False),
        (_inputs(kv_heads=0), 1024, False),
        (_inputs(seq=0), 1024, False),
    ],
    ids=[
        "gemma4_256",
        "d128",
        "d64",
        "batch4",
        "fp16",
        "fp32",
        "d512",
        "d96",
        "ungrouped",
        "unequal",
        "zero_window",
        "empty_batch",
        "empty_heads",
        "empty_kv",
        "empty_seq",
    ],
)
def test_supports_names_what_sliding_window_runs(on_cuda, inputs, window, supported):
    assert supports_sliding_window_attention(*inputs, window) is supported


def test_supports_refuses_non_sm100_subclasses_and_cpu(monkeypatch):
    assert supports_sliding_window_attention(*_inputs(), 1024) is False
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    for major in (9, 12):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, m=major: (m, 0))
        assert supports_sliding_window_attention(*_inputs(), 1024) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 3))
    q, k, v = _inputs()
    assert supports_sliding_window_attention(q.as_subclass(CudaLike), k, v, 1024) is False


@pytest.mark.parametrize(
    ("inputs", "window", "message"),
    [
        (_inputs(), 0, "window >= 1"),
        (_inputs(head_dim=512), 1024, "head width"),
        (_inputs(kv_seq=16), 1024, "one length"),
        (_inputs(heads=6, kv_heads=4), 1024, "do not group"),
        (_inputs(batch=0), 1024, "non-empty"),
        (_inputs(heads=0), 1024, "non-empty"),
        (_inputs(kv_heads=0), 1024, "non-empty"),
        (_inputs(seq=0), 1024, "non-empty"),
    ],
)
def test_unsupported_shapes_raise(inputs, window, message):
    with pytest.raises(ValueError, match=message):
        sliding_window_attention(*inputs, window, 1.0)


def test_backward_binds_cuda_stream_context():
    src = inspect.getsource(swa._SlidingWindowAttention.backward)
    assert "with _device_ctx(" in src
    assert "current_stream(" in src and ".query()" in src


def _mask(seq: int, window: int, batch: int = 1, split: int | None = None) -> torch.Tensor:
    pos = torch.arange(seq)
    diff = pos[:, None] - pos[None, :]
    m = (diff >= 0) & (diff < window)
    if split is not None:
        m = m & ((pos >= split)[:, None] == (pos >= split)[None, :])
    return m[None, None].expand(batch, 1, seq, seq).contiguous()


def test_flex_sliding_dispatch_routes_pure_sliding_and_rejects_packed_padded_and_optout(monkeypatch):
    paths = []

    def stub(name):
        return lambda q, *a, **kw: paths.append(name) or torch.zeros(q.shape[0], q.shape[2], q.shape[1], q.shape[3])

    monkeypatch.setattr(sdpa_flex_sliding, "sliding_window_attention", stub("sliding_tma"))
    monkeypatch.setattr(sdpa_flex_sliding, "_block_sparse_attention", stub("flex"))
    monkeypatch.setitem(
        sdpa_flex_sliding.ALL_ATTENTION_FUNCTIONS._global_mapping,
        "sdpa",
        lambda module, q, *a, **kw: (stub("sdpa")(q), None),
    )
    monkeypatch.setattr(sdpa_flex_sliding, "supports_sliding_window_attention", lambda q, k, v, w: True)
    monkeypatch.delenv("HALO_SLIDING_WINDOW_ATTN", raising=False)
    monkeypatch.delenv(FLASH_ATTENTION_DETERMINISTIC_ENV, raising=False)
    mod = causal_attention(16, 8, 256, scaling=1.0, sliding_window=160)

    def call(b, s, mask):
        qkv = tuple(
            torch.randn(b, s, h, 256, dtype=torch.bfloat16).transpose(1, 2).as_subclass(CudaLike) for h in (16, 8, 8)
        )
        sdpa_flex_sliding.flex_sliding_attention(mod, *qkv, mask, scaling=1.0, sliding_window=160)

    call(2, 160, _mask(160, 160, 2))  # pure S<=W -> TMA
    call(2, 200, _mask(200, 160, 2))  # pure S>W batch 2 -> TMA
    call(1, 160, None)  # unmasked S<=W -> TMA
    call(1, 200, None)  # unmasked S>W -> SDPA
    call(1, 200, _mask(200, 160, 1, split=100))  # packed -> Flex
    padded = _mask(200, 160)
    padded[:, :, :, -8:] = False
    call(1, 200, padded)  # padded -> Flex
    monkeypatch.setenv(FLASH_ATTENTION_DETERMINISTIC_ENV, "1")
    call(1, 200, _mask(200, 160))  # deterministic -> TMA (zero atomics)
    monkeypatch.delenv(FLASH_ATTENTION_DETERMINISTIC_ENV, raising=False)
    monkeypatch.setenv("HALO_SLIDING_WINDOW_ATTN", "0")
    call(1, 200, _mask(200, 160))  # opt-out -> Flex
    assert paths == ["sliding_tma", "sliding_tma", "sliding_tma", "sdpa", "flex", "flex", "sliding_tma", "flex"]


def test_warm_up_waits_for_sliding_window_launches(on_cuda, monkeypatch):
    synchronized = []
    monkeypatch.setattr(torch.cuda, "synchronize", synchronized.append)
    monkeypatch.setattr(
        "halo.kernels.sliding_window_attention.sliding_window_attention",
        lambda q, k, v, w, scale, config: q.transpose(1, 2) * 1,
    )
    device = torch.device("cpu")
    assert warm_sliding_window_attention(16, 8, 256, 1024, dtype=torch.bfloat16, device=device)
    assert synchronized == [device]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
