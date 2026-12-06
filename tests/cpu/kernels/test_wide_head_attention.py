#!/usr/bin/env python
"""The wide-head attention kernels (``halo/kernels/wide_head_attention.py``) under Triton's interpreter in a fresh
process: forward and backward against an fp32 reference and, through ``sdpa_flex_sliding``, against transformers' SDPA
attention, what backward holds, and one binary per kernel for every length. In process: the predicate the dispatch
reads, the shapes the entry point refuses and the warm-up's wait."""

import inspect

import pytest
import torch

from halo.kernels.wide_head_attention import (
    _WideHeadAttention,
    supports_wide_head_attention,
    warm_wide_head_attention,
    wide_head_attention,
)
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

_MARKER = "WIDE_HEAD_ATTENTION_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common import wide_head_attention_reference as reference
{setup}print({marker!r} + "|".join(reference.{check}({args})))
"""


def _probe(check: str, args: str = "", setup: str = "") -> list[str]:
    return probe_findings(_PROBE.format(setup=setup, check=check, args=args, marker=_MARKER), _MARKER)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_the_kernels_match_an_fp32_reference(dtype):
    """Gemma 4's 16 / 2 heads at head_dim 512 and scale 1.0, single tokens, block edges and tails, batch 2, strided,
    sliced and misaligned inputs, every partial set of trained inputs and groups the head split does not divide, under
    the default and the head-split-8 configs."""
    assert _probe("numerics_findings", repr(dtype)) == []


def test_sdpa_flex_sliding_returns_what_transformers_sdpa_returns():
    """The real kernel behind the dispatch, against the attention the decoder layer would run without it."""
    assert _probe("dispatch_findings") == []


def test_backward_holds_one_copy_of_each_input():
    assert _probe("saved_tensor_findings") == []


def test_every_length_launches_the_binaries_the_warm_up_compiled():
    """A binary compiled after the warm-up stalls every peer in the next collective."""
    assert _probe("launch_key_findings") == []


def test_the_launch_key_check_fails_its_negative_control():
    """A forward kernel specialized on the sequence length compiles apart for each class of it."""
    findings = _probe("launch_key_findings", setup="reference.rebuild_forward_kernel_specialized()\n")
    assert findings and all(finding.startswith("_forward_kernel: ['S']") for finding in findings), findings


def _inputs(batch=1, heads=16, kv_heads=2, seq=8, head_dim=512, dtype=torch.bfloat16, kv_seq=None):
    k_seq = seq if kv_seq is None else kv_seq
    return (
        torch.zeros(batch, heads, seq, head_dim, dtype=dtype),
        torch.zeros(batch, kv_heads, k_seq, head_dim, dtype=dtype),
        torch.zeros(batch, kv_heads, k_seq, head_dim, dtype=dtype),
    )


@pytest.fixture
def on_cuda(monkeypatch):
    """Plain CPU tensors report CUDA, on a GPU of the major the fixture's value sets (SM100 by default)."""
    capability = {"major": 10}
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (capability["major"], 0))
    return capability


@pytest.mark.parametrize(
    ("inputs", "supported"),
    [
        (_inputs(), True),  # Gemma 4's global layers
        (_inputs(heads=8, kv_heads=1), True),
        (_inputs(dtype=torch.float16), False),
        (_inputs(dtype=torch.float32), False),  # fp32 tiles at these widths overflow shared memory
        (_inputs(head_dim=256), False),  # flash kernels take it
        (_inputs(head_dim=384), False),
        (_inputs(heads=6, kv_heads=4), False),
        (_inputs(kv_seq=4), False),
        (_inputs(batch=0), False),
        (_inputs(heads=0), False),
        (_inputs(kv_heads=0), False),
        (_inputs(seq=0), False),
    ],
    ids=[
        "gemma4",
        "one_kv_head",
        "fp16",
        "fp32",
        "head_dim_256",
        "head_dim_384",
        "ungrouped",
        "unequal_lengths",
        "empty_batch",
        "empty_heads",
        "empty_kv",
        "empty_seq",
    ],
)
def test_supports_names_what_the_kernel_runs(on_cuda, inputs, supported):
    assert supports_wide_head_attention(*inputs) is supported


def test_supports_refuses_mixed_dtypes(on_cuda):
    query, key, value = _inputs()
    assert supports_wide_head_attention(query, key, value.float()) is False


@pytest.mark.parametrize("major", [9, 12])
def test_supports_refuses_gpus_the_tiles_do_not_fit(on_cuda, major):
    """Hopper has no tcgen05 path tuned here, and SM120 has about 100 KiB of shared memory per block."""
    on_cuda["major"] = major
    assert supports_wide_head_attention(*_inputs()) is False


def test_supports_refuses_tensor_subclasses(on_cuda):
    """A DTensor is a subclass; a TMA descriptor reads a plain tensor's storage."""
    query, key, value = _inputs()
    assert supports_wide_head_attention(query.as_subclass(CudaLike), key, value) is False


def test_supports_refuses_cpu_tensors():
    assert supports_wide_head_attention(*_inputs()) is False


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        (_inputs(kv_seq=4), "one length"),
        (_inputs(head_dim=256), "head width 512"),
        (_inputs(heads=6, kv_heads=4), "6 query heads do not group over 4 KV heads"),
        (_inputs(batch=0), "non-empty"),
        (_inputs(heads=0), "non-empty"),
        (_inputs(kv_heads=0), "non-empty"),
        (_inputs(seq=0), "non-empty"),
    ],
    ids=["unequal_lengths", "head_dim_256", "ungrouped", "empty_batch", "empty_heads", "empty_kv", "empty_seq"],
)
def test_shapes_the_kernel_does_not_take_raise(inputs, message):
    with pytest.raises(ValueError, match=message):
        wide_head_attention(*inputs, 1.0)


def test_backward_binds_cuda_stream_context():
    src = inspect.getsource(_WideHeadAttention.backward)
    assert "with _device_ctx(" in src
    assert "current_stream(" in src and ".query()" in src


def test_the_warm_up_waits_for_its_launches(on_cuda, monkeypatch):
    """A launch that faults raises inside the warm-up, where the load names the opt-out, not in the next collective."""
    synchronized = []
    monkeypatch.setattr(torch.cuda, "synchronize", synchronized.append)
    monkeypatch.setattr(
        "halo.kernels.wide_head_attention.wide_head_attention", lambda query, key, value, scale, config: query * 1
    )
    device = torch.device("cpu")
    assert warm_wide_head_attention(16, 2, 512, dtype=torch.bfloat16, device=device)
    assert synchronized == [device]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
