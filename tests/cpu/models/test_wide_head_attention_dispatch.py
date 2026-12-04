#!/usr/bin/env python
"""Which calls ``sdpa_flex_sliding`` hands the wide-head kernel: unmasked causal global calls wider than flash runs,
under ``HALO_WIDE_HEAD_ATTN`` and outside deterministic mode, where the kernel's predicate holds; every other call keeps
the path it took before. Every path is a stand-in recording its name, so the routing runs on CPU."""

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV
from tests.common.attention_stubs import causal_attention
from tests.common.fake_cuda import CudaLike
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG

HEADS, KV_HEADS, HEAD_DIM, SEQ = 16, 2, 512, 24
WIDE = "wide_head_attention"
MATMUL = "_matmul_global_attention"
VARLEN = "_varlen_causal_attention"
SDPA = "sdpa"


@pytest.fixture
def taken(monkeypatch):
    """The names of the paths calls took, in order; the kernel's predicate holds unless a test says otherwise."""
    paths = []

    def stand_in(name):
        def run(query, *args, **kwargs):
            paths.append(name)
            return torch.zeros(query.shape[0], query.shape[2], query.shape[1], query.shape[3])

        return run

    for name in (WIDE, MATMUL, VARLEN, "_block_sparse_attention"):
        monkeypatch.setattr(sdpa_flex_sliding, name, stand_in(name))
    monkeypatch.setitem(
        sdpa_flex_sliding.ALL_ATTENTION_FUNCTIONS._global_mapping,
        SDPA,
        lambda module, query, *args, **kwargs: (stand_in(SDPA)(query), None),
    )
    monkeypatch.setattr(sdpa_flex_sliding, "supports_wide_head_attention", lambda query, key, value: True)
    monkeypatch.delenv("HALO_WIDE_HEAD_ATTN", raising=False)
    monkeypatch.delenv(FLASH_ATTENTION_DETERMINISTIC_ENV, raising=False)
    return paths


def _qkv(seq=SEQ, kv_seq=None, head_dim=HEAD_DIM, dtype=torch.bfloat16):
    """The views a decoder layer hands over: ``[B, S, H, D]`` projections transposed, reporting CUDA."""

    def draw(heads, length):
        return torch.randn(1, length, heads, head_dim).to(dtype).transpose(1, 2).as_subclass(CudaLike)

    return draw(HEADS, seq), draw(KV_HEADS, kv_seq or seq), draw(KV_HEADS, kv_seq or seq)


def _call(*, module=None, mask=None, qkv=None, **kwargs):
    query, key, value = qkv or _qkv()
    module = module or causal_attention(HEADS, KV_HEADS, query.shape[-1])
    kwargs.setdefault("scaling", 1.0)
    return sdpa_flex_sliding.flex_sliding_attention(module, query, key, value, mask, **kwargs)


def _packed_mask(lengths=(10, SEQ - 10)) -> torch.Tensor:
    document = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)])
    positions = torch.arange(document.numel())
    return ((document[:, None] == document[None]) & (positions[None] <= positions[:, None]))[None, None]


def _padded_mask(pad=4) -> torch.Tensor:
    mask = torch.ones(SEQ, SEQ, dtype=torch.bool).tril()
    mask[:, SEQ - pad :] = False
    return mask[None, None]


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"is_causal": True}, {"scaling": None}],
    ids=["module_causal", "call_causal", "default_scaling"],
)
def test_an_unmasked_causal_global_call_takes_the_kernel(taken, kwargs):
    _call(**kwargs)
    assert taken == [WIDE]


def test_past_the_matmul_budget_the_kernel_still_takes_it(taken, monkeypatch):
    """Where mem-efficient SDPA took the call before."""
    monkeypatch.setattr(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0)
    _call()
    assert taken == [WIDE]


def test_the_kernel_gets_the_calls_scale_and_returns_the_interface_layout(monkeypatch):
    """``[B, S, H, D]`` contiguous and no weights, as the matmul path and SDPA return it."""
    seen = {}
    kernel_out = torch.randn(1, HEADS, SEQ, HEAD_DIM)

    def kernel(query, key, value, scale):
        seen["scale"] = scale
        return kernel_out

    monkeypatch.setattr(sdpa_flex_sliding, "wide_head_attention", kernel)
    monkeypatch.setattr(sdpa_flex_sliding, "supports_wide_head_attention", lambda query, key, value: True)
    monkeypatch.delenv("HALO_WIDE_HEAD_ATTN", raising=False)
    out, weights = _call(scaling=None)
    assert weights is None
    assert seen["scale"] == HEAD_DIM**-0.5
    assert out.shape == (1, SEQ, HEADS, HEAD_DIM) and out.is_contiguous()
    assert torch.equal(out, kernel_out.transpose(1, 2))


def test_fp32_inputs_under_autocast_reach_the_kernel_in_the_autocast_dtype(monkeypatch):
    """As SDPA's would, so the call runs the warmed bf16 binaries and passes the 16-bit predicate."""
    seen = []
    monkeypatch.setattr(
        sdpa_flex_sliding,
        "supports_wide_head_attention",
        lambda query, key, value: seen.append((query.dtype, key.dtype, value.dtype)) or True,
    )
    monkeypatch.setattr(sdpa_flex_sliding, "wide_head_attention", lambda query, key, value, scale: query)
    monkeypatch.delenv("HALO_WIDE_HEAD_ATTN", raising=False)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _call(qkv=_qkv(dtype=torch.float32))
    assert seen == [(torch.bfloat16,) * 3]


@pytest.mark.parametrize(("budget", "path"), [(None, MATMUL), (0, SDPA)], ids=["within_budget", "past_budget"])
def test_the_opt_out_keeps_the_previous_path(taken, monkeypatch, budget, path):
    monkeypatch.setenv("HALO_WIDE_HEAD_ATTN", "0")
    if budget is not None:
        monkeypatch.setattr(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", budget)
    _call()
    assert taken == [path]


@pytest.mark.parametrize("switch", ["torch", "flash_env"])
def test_deterministic_mode_keeps_the_previous_path(taken, monkeypatch, switch):
    """The kernel's dQ and head-split dK/dV accumulate with atomics."""
    if switch == "torch":
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    else:
        monkeypatch.setenv(FLASH_ATTENTION_DETERMINISTIC_ENV, "1")
    _call()
    assert taken == [MATMUL]


@pytest.mark.parametrize("decline", ["opt_out", "deterministic", "unequal_lengths"])
def test_a_call_declined_before_the_predicate_is_not_cast(taken, monkeypatch, decline):
    """fp32 inputs under autocast are cast for the kernel only once its dtype-free conditions hold."""
    casts = []
    monkeypatch.setattr(sdpa_flex_sliding, "to_autocast_dtype", lambda *tensors: casts.append(tensors) or tensors)
    if decline == "opt_out":
        monkeypatch.setenv("HALO_WIDE_HEAD_ATTN", "0")
    elif decline == "deterministic":
        monkeypatch.setenv(FLASH_ATTENTION_DETERMINISTIC_ENV, "1")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _call(qkv=_qkv(kv_seq=SEQ + 8 if decline == "unequal_lengths" else None, dtype=torch.float32))
    assert taken == [MATMUL]
    assert casts == []


@pytest.mark.parametrize(("budget", "path"), [(None, MATMUL), (0, SDPA)], ids=["within_budget", "past_budget"])
def test_a_call_the_predicate_refuses_keeps_the_previous_path(taken, monkeypatch, budget, path):
    """Another model's wide heads, a GPU the tiles do not fit, or a dtype the kernel does not take."""
    monkeypatch.setattr(sdpa_flex_sliding, "supports_wide_head_attention", lambda query, key, value: False)
    if budget is not None:
        monkeypatch.setattr(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", budget)
    _call()
    assert taken == [path]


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
    """A non-causal call, keys longer than the queries, and a 256-wide head with flash SDPA off (matmul, within budget);
    a sliding layer, a bidirectional module, dropout, a softcap and a float mask (SDPA)."""
    _call(is_causal=False)
    _call(qkv=_qkv(kv_seq=SEQ + 8))
    monkeypatch.setattr(torch.backends.cuda, "flash_sdp_enabled", lambda: False)
    _call(qkv=_qkv(head_dim=256))
    assert taken == [MATMUL] * 3
    taken.clear()
    _call(sliding_window=8)
    tower = causal_attention(HEADS, KV_HEADS, HEAD_DIM)
    tower.is_causal = False
    _call(module=tower)
    _call(dropout=0.1)
    _call(softcap=30.0)
    _call(mask=torch.zeros(1, 1, SEQ, SEQ))
    assert taken == [SDPA] * 5


def _wide_gemma4() -> Gemma4ForCausalLM:
    """Global layers alone: 4 query / 2 KV heads at head_dim 512, no FlexAttention call to compile."""
    config = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=["full_attention", "full_attention"])
    config._attn_implementation = sdpa_flex_sliding.register_flex_sliding_attention()
    return Gemma4ForCausalLM(config)


@pytest.fixture
def warmed(monkeypatch):
    calls = []

    def warm(heads, kv_heads, head_dim, *, dtype, device):
        calls.append((heads, kv_heads, head_dim, dtype, device))
        return True

    monkeypatch.setattr(sdpa_flex_sliding, "warm_wide_head_attention", warm)
    monkeypatch.delenv("HALO_WIDE_HEAD_ATTN", raising=False)
    return calls


def test_the_warm_up_compiles_each_global_call_the_kernel_takes(warmed):
    device = torch.device("cpu")
    sdpa_flex_sliding.warm_flex_sliding_kernels(_wide_gemma4(), dtype=torch.bfloat16, device=device)
    assert warmed == [(4, 2, 512, torch.bfloat16, device)]


def test_the_warm_up_compiles_nothing_under_the_opt_out_or_without_a_gpu(warmed, monkeypatch):
    model = _wide_gemma4()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    sdpa_flex_sliding.warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    monkeypatch.setenv("HALO_WIDE_HEAD_ATTN", "0")
    sdpa_flex_sliding.warm_flex_sliding_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert warmed == []


@pytest.mark.parametrize("switch", ["torch", "flash_env"])
def test_the_warm_up_compiles_nothing_in_deterministic_mode(warmed, monkeypatch, switch):
    """Where every call keeps the previous path, so the warm-up would run a non-deterministic kernel for nothing."""
    if switch == "torch":
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    else:
        monkeypatch.setenv(FLASH_ATTENTION_DETERMINISTIC_ENV, "1")
    sdpa_flex_sliding.warm_flex_sliding_kernels(_wide_gemma4(), dtype=torch.bfloat16, device=torch.device("cpu"))
    assert warmed == []


def test_a_failed_build_names_the_opt_out(monkeypatch):
    def failing(*args, **kwargs):
        raise RuntimeError("out of shared memory")

    monkeypatch.setattr(sdpa_flex_sliding, "warm_wide_head_attention", failing)
    monkeypatch.delenv("HALO_WIDE_HEAD_ATTN", raising=False)
    with pytest.raises(RuntimeError, match="HALO_WIDE_HEAD_ATTN=0"):
        sdpa_flex_sliding.warm_flex_sliding_kernels(_wide_gemma4(), dtype=torch.bfloat16, device=torch.device("cpu"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
