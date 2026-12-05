#!/usr/bin/env python
"""CPU routing and warm-up tests for ``wide_head_attention`` behind ``sdpa_flex_sliding``."""

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV
from tests.common.attention_stubs import causal_attention
from tests.common.fake_cuda import CudaLike
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG

HEADS, KV_HEADS, HEAD_DIM, SEQ = 16, 2, 512, 24
WIDE, MATMUL, VARLEN, SDPA = "wide_head_attention", "_matmul_global_attention", "_varlen_causal_attention", "sdpa"


@pytest.fixture
def taken(monkeypatch):
    paths = []

    def stub(name):
        return lambda q, *a, **kw: paths.append(name) or torch.zeros(q.shape[0], q.shape[2], q.shape[1], q.shape[3])

    for name in (WIDE, MATMUL, VARLEN, "_block_sparse_attention"):
        monkeypatch.setattr(sdpa_flex_sliding, name, stub(name))
    monkeypatch.setitem(
        sdpa_flex_sliding.ALL_ATTENTION_FUNCTIONS._global_mapping, SDPA, lambda m, q, *a, **kw: (stub(SDPA)(q), None)
    )
    monkeypatch.setattr(sdpa_flex_sliding, "supports_wide_head_attention", lambda q, k, v: True)
    monkeypatch.delenv("HALO_WIDE_HEAD_ATTN", raising=False)
    monkeypatch.delenv(FLASH_ATTENTION_DETERMINISTIC_ENV, raising=False)
    return paths


def _qkv(seq=SEQ, kv_seq=None, head_dim=HEAD_DIM, dtype=torch.bfloat16):
    return tuple(
        torch.randn(1, s, h, head_dim).to(dtype).transpose(1, 2).as_subclass(CudaLike)
        for h, s in ((HEADS, seq), (KV_HEADS, kv_seq or seq), (KV_HEADS, kv_seq or seq))
    )


def _call(*, module=None, mask=None, qkv=None, **kwargs):
    q, k, v = qkv or _qkv()
    module = module or causal_attention(HEADS, KV_HEADS, q.shape[-1])
    kwargs.setdefault("scaling", 1.0)
    return sdpa_flex_sliding.flex_sliding_attention(module, q, k, v, mask, **kwargs)


def _packed_mask(lengths=(10, SEQ - 10)) -> torch.Tensor:
    doc = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)])
    pos = torch.arange(doc.numel())
    return ((doc[:, None] == doc[None]) & (pos[None] <= pos[:, None]))[None, None]


def _padded_mask(pad=4) -> torch.Tensor:
    mask = torch.ones(SEQ, SEQ, dtype=torch.bool).tril()
    mask[:, SEQ - pad :] = False
    return mask[None, None]


@pytest.mark.parametrize(
    ("budget", "kwargs"),
    [(None, {}), (None, {"is_causal": True}), (None, {"scaling": None}), (0, {})],
    ids=["module_causal", "call_causal", "default_scaling", "past_budget"],
)
def test_unmasked_causal_global_call_takes_the_kernel(taken, monkeypatch, budget, kwargs):
    if budget is not None:
        monkeypatch.setattr(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", budget)
    _call(**kwargs)
    assert taken == [WIDE]


def test_scale_interface_layout_and_autocast_dtype(monkeypatch):
    seen, kernel_out = {}, torch.randn(1, HEADS, SEQ, HEAD_DIM)
    monkeypatch.setattr(
        sdpa_flex_sliding, "wide_head_attention", lambda q, k, v, sc: (seen.setdefault("s", sc), kernel_out)[1]
    )
    monkeypatch.setattr(sdpa_flex_sliding, "supports_wide_head_attention", lambda q, k, v: True)
    monkeypatch.delenv("HALO_WIDE_HEAD_ATTN", raising=False)
    out, weights = _call(scaling=None)
    assert weights is None and seen["s"] == HEAD_DIM**-0.5
    assert (
        out.shape == (1, SEQ, HEADS, HEAD_DIM) and out.is_contiguous() and torch.equal(out, kernel_out.transpose(1, 2))
    )
    dtypes = []
    monkeypatch.setattr(
        sdpa_flex_sliding,
        "supports_wide_head_attention",
        lambda q, k, v: dtypes.append((q.dtype, k.dtype, v.dtype)) or True,
    )
    monkeypatch.setattr(sdpa_flex_sliding, "wide_head_attention", lambda q, k, v, sc: q)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _call(qkv=_qkv(dtype=torch.float32))
    assert dtypes == [(torch.bfloat16,) * 3]


@pytest.mark.parametrize(
    ("mode", "budget", "path"),
    [
        ("opt_out", None, MATMUL), ("opt_out", 0, SDPA),
        ("torch_det", None, MATMUL), ("flash_det", None, MATMUL),
        ("predicate_false", None, MATMUL), ("predicate_false", 0, SDPA),
    ],
)  # fmt: skip
def test_opt_out_determinism_and_predicate_refusal_keep_previous_path(taken, monkeypatch, mode, budget, path):
    if mode == "opt_out":
        monkeypatch.setenv("HALO_WIDE_HEAD_ATTN", "0")
    elif mode == "torch_det":
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    elif mode == "flash_det":
        monkeypatch.setenv(FLASH_ATTENTION_DETERMINISTIC_ENV, "1")
    else:
        monkeypatch.setattr(sdpa_flex_sliding, "supports_wide_head_attention", lambda q, k, v: False)
    if budget is not None:
        monkeypatch.setattr(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", budget)
    _call()
    assert taken == [path]


@pytest.mark.parametrize("decline", ["opt_out", "deterministic", "unequal_lengths"])
def test_a_call_declined_before_the_predicate_is_not_cast(taken, monkeypatch, decline):
    casts = []
    monkeypatch.setattr(sdpa_flex_sliding, "to_autocast_dtype", lambda *ts: casts.append(ts) or ts)
    if decline == "opt_out":
        monkeypatch.setenv("HALO_WIDE_HEAD_ATTN", "0")
    elif decline == "deterministic":
        monkeypatch.setenv(FLASH_ATTENTION_DETERMINISTIC_ENV, "1")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _call(qkv=_qkv(kv_seq=SEQ + 8 if decline == "unequal_lengths" else None, dtype=torch.float32))
    assert taken == [MATMUL] and casts == []


@pytest.mark.parametrize(
    ("mask", "budget", "path"),
    [
        (_packed_mask(), None, MATMUL),
        (_packed_mask(), 0, VARLEN),
        (_padded_mask(), None, MATMUL),
        (_padded_mask(), 0, SDPA),
    ],
    ids=["packed_within_budget", "packed_past_budget", "padded_within_budget", "padded_past_budget"],
)
def test_a_masked_call_keeps_the_previous_path(taken, monkeypatch, mask, budget, path):
    if budget is not None:
        monkeypatch.setattr(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", budget)
    _call(mask=mask)
    assert taken == [path]


def test_calls_off_the_kernels_shape_keep_the_previous_path(taken, monkeypatch):
    _call(is_causal=False)
    _call(qkv=_qkv(kv_seq=SEQ + 8))
    monkeypatch.setattr(torch.backends.cuda, "flash_sdp_enabled", lambda: False)
    _call(qkv=_qkv(head_dim=256))
    assert taken == [MATMUL] * 3
    taken.clear()
    tower = causal_attention(HEADS, KV_HEADS, HEAD_DIM)
    tower.is_causal = False
    for kw in (
        {"sliding_window": 8},
        {"module": tower},
        {"dropout": 0.1},
        {"softcap": 30.0},
        {"mask": torch.zeros(1, 1, SEQ, SEQ)},
    ):
        _call(**kw)
    assert taken == [SDPA] * 5


def _wide_gemma4() -> Gemma4ForCausalLM:
    cfg = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=["full_attention", "full_attention"])
    cfg._attn_implementation = sdpa_flex_sliding.register_flex_sliding_attention()
    return Gemma4ForCausalLM(cfg)


@pytest.fixture
def warmed(monkeypatch):
    calls = []
    monkeypatch.setattr(
        sdpa_flex_sliding,
        "warm_wide_head_attention",
        lambda h, kv, d, *, dtype, device: calls.append((h, kv, d, dtype, device)) or True,
    )
    monkeypatch.delenv("HALO_WIDE_HEAD_ATTN", raising=False)
    return calls


def test_warm_up_gating_and_error_message(warmed, monkeypatch):
    dev, model = torch.device("cpu"), _wide_gemma4()
    sdpa_flex_sliding.warm_flex_sliding_kernels(model, dtype=torch.bfloat16, device=dev)
    assert warmed == [(4, 2, 512, torch.bfloat16, dev)]
    warmed.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    sdpa_flex_sliding.warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    with monkeypatch.context() as mp:
        mp.setenv("HALO_WIDE_HEAD_ATTN", "0")
        sdpa_flex_sliding.warm_flex_sliding_kernels(model, dtype=torch.bfloat16, device=dev)
    with monkeypatch.context() as mp:
        mp.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        sdpa_flex_sliding.warm_flex_sliding_kernels(model, dtype=torch.bfloat16, device=dev)
    with monkeypatch.context() as mp:
        mp.setenv(FLASH_ATTENTION_DETERMINISTIC_ENV, "1")
        sdpa_flex_sliding.warm_flex_sliding_kernels(model, dtype=torch.bfloat16, device=dev)
    assert warmed == []
    monkeypatch.setattr(
        sdpa_flex_sliding, "warm_wide_head_attention", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("OOM"))
    )
    with pytest.raises(RuntimeError, match="HALO_WIDE_HEAD_ATTN=0"):
        sdpa_flex_sliding.warm_flex_sliding_kernels(model, dtype=torch.bfloat16, device=dev)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
