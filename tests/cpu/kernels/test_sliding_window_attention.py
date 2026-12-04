#!/usr/bin/env python
"""CPU + Triton-interpreter tests for ``halo/kernels/sliding_window_attention.py`` and its ``sdpa_flex_sliding``
dispatch: fp64 parity across asymmetric tiles, determinism, single-binary launch-key invariance, SM103 compilation
budgets, predicate guards, mask classification, and load-time warm-up."""

from __future__ import annotations

import os
import subprocess
import tempfile

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.sliding_window_attention import (
    _DELTA_ROWS,
    DEFAULT_CONFIG,
    SUPPORTED_HEAD_DIMS,
    _sliding_delta_kernel,
    _sliding_dk_kernel,
    _sliding_dq_kernel,
    _sliding_dv_kernel,
    _sliding_forward_kernel,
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
    g = q.shape[1] // k.shape[1]
    pos = torch.arange(q.shape[2])
    diff = pos[:, None] - pos[None, :]
    mask = (diff >= 0) & (diff < window)
    scores = (qs[0] @ qs[1].repeat_interleave(g, 1).transpose(-1, -2) * scale).masked_fill(~mask, float("-inf"))
    out = (torch.softmax(scores, dim=-1) @ qs[2].repeat_interleave(g, 1)).transpose(1, 2).contiguous()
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
    (1, 4, 2, 50, 64, 20, 1.0, small, "q", "contiguous"),
    (1, 4, 2, 50, 64, 20, 1.0, small, "k", "contiguous"),
    (1, 4, 2, 50, 64, 20, 1.0, small, "kv", "contiguous"),
    (1, 4, 2, 50, 64, 20, 1.0, small, "v", "contiguous"),
    (1, 4, 2, 50, 64, 20, 1.0, small, "", "contiguous"),
    (1, 4, 2, 200, 256, 97, 1.0, DEFAULT_CONFIG, "qkv", "bshd"),
    (2, 4, 2, 130, 256, 1024, 1.0, DEFAULT_CONFIG, "qkv", "bshd"),
]
findings = []
torch.manual_seed(0)
for b, hq, hkv, s, d, w, sc, cfg, trained, layout in cases:
    if layout == "bshd":
        q = (torch.randn(b, s, hq, d) * 0.25).to(dtype).transpose(1, 2)
        k = (torch.randn(b, s, hkv, d) * 0.25).to(dtype).transpose(1, 2)
        v = (torch.randn(b, s, hkv, d) * 0.25).to(dtype).transpose(1, 2)
    elif layout == "misaligned":
        q = (torch.randn(b, hq, s + 1, d) * 0.25).to(dtype)[:, :, 1:]
        k = (torch.randn(b, hkv, s + 1, d) * 0.25).to(dtype)[:, :, 1:]
        v = (torch.randn(b, hkv, s + 1, d) * 0.25).to(dtype)[:, :, 1:]
    else:
        q = (torch.randn(b, hq, s, d) * 0.25).to(dtype)
        k = (torch.randn(b, hkv, s, d) * 0.25).to(dtype)
        v = (torch.randn(b, hkv, s, d) * 0.25).to(dtype)
    go = torch.randn(b, s, hq, d).to(dtype)
    ref = fp64_ref(q, k, v, w, sc, go, trained)
    ins = [t.detach().clone().requires_grad_(c in trained) for t, c in zip((q, k, v), "qkv", strict=True)]
    out = sliding_window_attention(*ins, w, sc, config=cfg)
    if out.shape != (b, s, hq, d) or not out.is_contiguous():
        findings.append(f"bad layout {{out.shape}} contig={{out.is_contiguous()}}")
    if trained:
        out.backward(go)
    got = (out.detach(), *(t.grad for t in ins))
    for nm, a, r in zip(("out", "dq", "dk", "dv"), got, ref, strict=True):
        if r is None:
            if a is not None:
                findings.append(f"S={{s}} W={{w}} {{nm}}: expected None")
        elif a is None or not torch.isfinite(a).all():
            findings.append(f"S={{s}} W={{w}} {{nm}}: missing or non-finite")
        else:
            bn = r.double().norm().item()
            err = (a.double() - r.double()).norm().item() / (bn if bn > 1e-10 else 1.0)
            if err >= tol:
                findings.append(f"S={{s}} W={{w}} {{nm}}: err={{err:.3e}} >= {{tol}}")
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
import torch
import triton
from tests.common import wide_head_attention_reference as _
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys
from halo.kernels import sliding_window_attention as sw

if {specialize_s}:
    sw._sliding_forward_kernel = triton.jit(sw._sliding_forward_kernel.fn)

small = sw.LaunchConfig(32, 16, 2, 16, 32, 2, 16, 32, 2, 32, 16, 2, 4)
kernels = (
    sw._sliding_forward_kernel,
    sw._sliding_delta_kernel,
    sw._sliding_dv_kernel,
    sw._sliding_dk_kernel,
    sw._sliding_dq_kernel,
)
with recorded_launch_keys(kernels) as keys:
    for b, hq, hkv, s, w, sc in [
        (1, 4, 2, 32, 1024, 1.0),
        (1, 4, 2, 1, 1, 1),
        (1, 4, 2, 17, 16, 256**-0.5),
        (2, 4, 2, 33, 1024, 1.0),
        (1, 8, 4, 33, 64, 1.0),
    ]:
        q = torch.zeros(b, hq, s, 64, dtype=torch.bfloat16, requires_grad=True)
        k = torch.zeros(b, hkv, s, 64, dtype=torch.bfloat16, requires_grad=True)
        v = torch.zeros(b, hkv, s, 64, dtype=torch.bfloat16, requires_grad=True)
        sw.sliding_window_attention(q, k, v, w, sc, config=small).sum().backward()

by_fn = {{}}
for name, names, key in keys:
    by_fn.setdefault(name, (names, []))[1].append(key)
findings = []
for name, (names, klist) in by_fn.items():
    ref = klist[0]
    for k in klist[1:]:
        if k != ref:
            findings.append(f"{{name}}: {{moved_arguments(names, k, ref)}}")
            break
print({marker!r} + "|".join(findings))
"""


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_sliding_window_kernels_match_fp64_and_are_deterministic(dtype_name):
    script = _NUMERICS_PROBE.format(dtype_name=dtype_name, marker=_MARKER)
    assert probe_findings(script, _MARKER) == []


def test_every_length_batch_window_and_scale_runs_one_binary():
    script = _LAUNCH_KEY_PROBE.format(specialize_s=False, marker=_MARKER)
    assert probe_findings(script, _MARKER) == []


def test_launch_key_check_fails_its_negative_control():
    script = _LAUNCH_KEY_PROBE.format(specialize_s=True, marker=_MARKER)
    findings = probe_findings(script, _MARKER)
    assert findings and any(f.startswith("_sliding_forward_kernel:") for f in findings), findings


def test_sm103_kernels_fit_shared_memory_tmem_and_zero_spills_at_gemma4_width():
    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    if not os.path.exists(ptxas):
        pytest.skip("bundled ptxas-blackwell not installed")
    target = GPUTarget("cuda", 103, 32)
    cfg = DEFAULT_CONFIG
    for d in SUPPORTED_HEAD_DIMS:

        def td_bhsd(r, dim=d):
            return f"tensordesc<bf16[1,{r},{dim}]>"

        def td_bshd(r, dim=d):
            return f"tensordesc<bf16[1,{r},1,{dim}]>"

        specs = (
            (
                "fwd",
                _sliding_forward_kernel,
                {
                    "q_desc": td_bhsd(cfg.forward_rows),
                    "k_desc": td_bhsd(cfg.forward_keys),
                    "v_desc": td_bhsd(cfg.forward_keys),
                    "o_desc": td_bshd(cfg.forward_rows),
                    "lse_ptr": "*fp32",
                    "qk_scale": "fp32",
                    "S": "i32",
                    "WINDOW": "i32",
                    "H_Q": "i32",
                },
                {
                    "GROUP": 2,
                    "D": d,
                    "BLOCK_M": cfg.forward_rows,
                    "BLOCK_N": cfg.forward_keys,
                    "NUM_STAGES": cfg.forward_stages,
                },
                cfg.warps,
                cfg.forward_stages,
            ),
            (
                "delta",
                _sliding_delta_kernel,
                {"o_ptr": "*bf16", "do_ptr": "*bf16", "delta_ptr": "*fp32", "S": "i32", "H_Q": "i32"},
                {"D": d, "BLOCK_M": _DELTA_ROWS},
                4,
                2,
            ),
            (
                "dv",
                _sliding_dv_kernel,
                {
                    "q_desc": td_bhsd(cfg.dv_rows),
                    "k_desc": td_bhsd(cfg.dv_keys),
                    "do_desc": td_bshd(cfg.dv_rows),
                    "dv_desc": td_bhsd(cfg.dv_keys),
                    "lse_ptr": "*fp32",
                    "qk_scale": "fp32",
                    "S": "i32",
                    "WINDOW": "i32",
                    "H_KV": "i32",
                },
                {
                    "GROUP": 2,
                    "D": d,
                    "BLOCK_M": cfg.dv_rows,
                    "BLOCK_N": cfg.dv_keys,
                    "NUM_STAGES": cfg.dv_stages,
                },
                cfg.warps,
                cfg.dv_stages,
            ),
            (
                "dk",
                _sliding_dk_kernel,
                {
                    "q_desc": td_bhsd(cfg.dk_rows),
                    "k_desc": td_bhsd(cfg.dk_keys),
                    "v_desc": td_bhsd(cfg.dk_keys),
                    "do_desc": td_bshd(cfg.dk_rows),
                    "dk_desc": td_bhsd(cfg.dk_keys),
                    "lse_ptr": "*fp32",
                    "delta_ptr": "*fp32",
                    "qk_scale": "fp32",
                    "sm_scale": "fp32",
                    "S": "i32",
                    "WINDOW": "i32",
                    "H_KV": "i32",
                },
                {
                    "GROUP": 2,
                    "D": d,
                    "BLOCK_M": cfg.dk_rows,
                    "BLOCK_N": cfg.dk_keys,
                    "NUM_STAGES": cfg.dk_stages,
                },
                cfg.warps,
                cfg.dk_stages,
            ),
            (
                "dq",
                _sliding_dq_kernel,
                {
                    "q_desc": td_bhsd(cfg.dq_rows),
                    "k_desc": td_bhsd(cfg.dq_keys),
                    "v_desc": td_bhsd(cfg.dq_keys),
                    "do_ptr": "*bf16",
                    "dq_desc": td_bhsd(cfg.dq_rows),
                    "lse_ptr": "*fp32",
                    "delta_ptr": "*fp32",
                    "qk_scale": "fp32",
                    "sm_scale": "fp32",
                    "S": "i32",
                    "WINDOW": "i32",
                    "H_Q": "i32",
                },
                {"GROUP": 2, "D": d, "BLOCK_M": cfg.dq_rows, "BLOCK_N": cfg.dq_keys, "NUM_STAGES": cfg.dq_stages},
                cfg.warps,
                cfg.dq_stages,
            ),
        )
        for name, fn, sig, consts, warps, stages in specs:
            compiled = triton.compile(
                ASTSource(fn=fn, signature=sig, constexprs=consts),
                target=target,
                options={"num_warps": warps, "num_stages": stages},
            )
            assert compiled.metadata.shared <= 232448, f"D={d} {name} smem={compiled.metadata.shared}"
            assert getattr(compiled.metadata, "tmem_size", 0) <= 512, (
                f"D={d} {name} tmem={compiled.metadata.tmem_size}"
            )
            with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as handle:
                handle.write(compiled.asm["ptx"])
                ptx_path = handle.name
            try:
                res = subprocess.run(
                    [ptxas, "-v", "-arch=sm_103a", ptx_path, "-o", "/dev/null"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert res.returncode == 0, f"D={d} {name} ptxas failed: {res.stderr}"
                if d == 256:
                    assert "0 bytes spill stores, 0 bytes spill loads" in res.stderr, (
                        f"D=256 {name} spilled: {res.stderr}"
                    )
            finally:
                os.unlink(ptx_path)


def _inputs(batch=1, heads=16, kv_heads=8, seq=32, head_dim=256, dtype=torch.bfloat16, kv_seq=None):
    return (
        torch.zeros(batch, heads, seq, head_dim, dtype=dtype),
        torch.zeros(batch, kv_heads, kv_seq or seq, head_dim, dtype=dtype),
        torch.zeros(batch, kv_heads, kv_seq or seq, head_dim, dtype=dtype),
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
    ],
    ids=["gemma4_256", "d128", "d64", "batch4", "fp16", "fp32", "d512", "d96", "ungrouped", "unequal", "zero_window"],
)
def test_supports_names_what_sliding_window_runs(on_cuda, inputs, window, supported):
    assert supports_sliding_window_attention(*inputs, window) is supported


@pytest.mark.parametrize("major", [9, 12])
def test_supports_refuses_non_sm100_gpus(on_cuda, major):
    on_cuda["major"] = major
    assert supports_sliding_window_attention(*_inputs(), 1024) is False


def test_supports_refuses_tensor_subclass_and_cpu(on_cuda):
    q, k, v = _inputs()
    assert supports_sliding_window_attention(q.as_subclass(CudaLike), k, v, 1024) is False


def test_supports_refuses_plain_cpu():
    assert supports_sliding_window_attention(*_inputs(), 1024) is False


@pytest.mark.parametrize(
    ("inputs", "window", "message"),
    [
        (_inputs(), 0, "window >= 1"),
        (_inputs(head_dim=512), 1024, "head width"),
        (_inputs(kv_seq=16), 1024, "one length"),
        (_inputs(heads=6, kv_heads=4), 1024, "do not group"),
    ],
)
def test_unsupported_shapes_raise(inputs, window, message):
    with pytest.raises(ValueError, match=message):
        sliding_window_attention(*inputs, window, 1.0)


def _pure_mask(batch: int, seq: int, window: int) -> torch.Tensor:
    pos = torch.arange(seq)
    diff = pos[:, None] - pos[None, :]
    m = (diff >= 0) & (diff < window)
    return m[None, None].expand(batch, 1, seq, seq).contiguous()


def _packed_mask(seq: int, split: int, window: int) -> torch.Tensor:
    pos = torch.arange(seq)
    doc = pos >= split
    diff = pos[:, None] - pos[None, :]
    return ((doc[:, None] == doc[None, :]) & (diff >= 0) & (diff < window))[None, None]


def test_flex_sliding_dispatch_routes_pure_sliding_and_rejects_packed_padded_and_optout(monkeypatch):
    paths = []

    def stub(name):
        def run(query, *args, **kwargs):
            paths.append(name)
            return torch.zeros(query.shape[0], query.shape[2], query.shape[1], query.shape[3])

        return run

    monkeypatch.setattr(sdpa_flex_sliding, "sliding_window_attention", stub("sliding_tma"))
    monkeypatch.setattr(sdpa_flex_sliding, "_block_sparse_attention", stub("flex"))
    monkeypatch.setitem(
        sdpa_flex_sliding.ALL_ATTENTION_FUNCTIONS._global_mapping,
        "sdpa",
        lambda module, query, *args, **kwargs: (stub("sdpa")(query), None),
    )
    monkeypatch.setattr(sdpa_flex_sliding, "supports_sliding_window_attention", lambda q, k, v, w: True)
    monkeypatch.delenv("HALO_SLIDING_WINDOW_ATTN", raising=False)
    monkeypatch.delenv(FLASH_ATTENTION_DETERMINISTIC_ENV, raising=False)

    def make_qkv(batch, seq):
        return tuple(
            torch.randn(batch, seq, h, 256, dtype=torch.bfloat16).transpose(1, 2).as_subclass(CudaLike)
            for h in (16, 8, 8)
        )

    mod = causal_attention(16, 8, 256, scaling=1.0, sliding_window=160)
    # 1. Pure sliding mask at S <= W (where FlexAttention declines) -> TMA kernel
    sdpa_flex_sliding.flex_sliding_attention(
        mod, *make_qkv(2, 160), _pure_mask(2, 160, 160), scaling=1.0, sliding_window=160
    )
    # 2. Pure sliding mask at S > W, batch 2 -> TMA kernel
    sdpa_flex_sliding.flex_sliding_attention(
        mod, *make_qkv(2, 200), _pure_mask(2, 200, 160), scaling=1.0, sliding_window=160
    )
    # 3. No mask at S <= W -> TMA kernel
    sdpa_flex_sliding.flex_sliding_attention(mod, *make_qkv(1, 160), None, scaling=1.0, sliding_window=160)
    # 4. No mask at S > W -> falls through to SDPA (must not silently apply a window SDPA wouldn't)
    sdpa_flex_sliding.flex_sliding_attention(mod, *make_qkv(1, 200), None, scaling=1.0, sliding_window=160)
    # 5. Packed multi-document mask -> FlexAttention
    sdpa_flex_sliding.flex_sliding_attention(
        mod, *make_qkv(1, 200), _packed_mask(200, 100, 160), scaling=1.0, sliding_window=160
    )
    # 6. Padded mask -> FlexAttention
    padded = _pure_mask(1, 200, 160)
    padded[:, :, :, -8:] = False
    sdpa_flex_sliding.flex_sliding_attention(mod, *make_qkv(1, 200), padded, scaling=1.0, sliding_window=160)
    # 7. Deterministic mode still routes to sliding TMA (zero atomics)
    monkeypatch.setenv(FLASH_ATTENTION_DETERMINISTIC_ENV, "1")
    sdpa_flex_sliding.flex_sliding_attention(
        mod, *make_qkv(1, 200), _pure_mask(1, 200, 160), scaling=1.0, sliding_window=160
    )
    monkeypatch.delenv(FLASH_ATTENTION_DETERMINISTIC_ENV, raising=False)
    # 8. Opt-out -> FlexAttention
    monkeypatch.setenv("HALO_SLIDING_WINDOW_ATTN", "0")
    sdpa_flex_sliding.flex_sliding_attention(
        mod, *make_qkv(1, 200), _pure_mask(1, 200, 160), scaling=1.0, sliding_window=160
    )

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
