#!/usr/bin/env python
"""The relative-bias and sink attention kernels against the dense form in fp64: output and every gradient over head
geometries, lengths off and on the tile grid, padding, packed documents and sink extremes; a backward that is the
autograd thread's first CUDA call; every bias-gradient entry written once; bit-for-bit repeats across runs, grad modes
and reentrant checkpointing; batch offsets past 2**31; and from empty caches, four binaries and no compile after."""

from typing import NamedTuple

import torch
from torch.utils.checkpoint import checkpoint

from halo.kernels import relative_attention
from halo.kernels.relative_attention import (
    RowMask,
    build_row_mask,
    dense_relative_sink_attention,
    relative_sink_attention,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEV = "cuda"
# The L2 clip on Inkling 2's queries and keys: logits reach 512 / sqrt(head_dim).
CLIP_NORM = 22.627416997969522
TOLERANCE = {torch.bfloat16: (6e-3, 8e-3), torch.float32: (1e-5, 1e-5)}
GRADIENTS = ("query", "key", "value", "bias", "sinks")
KERNELS = (
    relative_attention._forward_kernel,
    relative_attention._grad_query_kernel,
    relative_attention._grad_key_value_kernel,
)


class Geometry(NamedTuple):
    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    window: int | None


MINI_FULL = Geometry(24, 8, 128, 1024, None)
MINI_SLIDING = Geometry(24, 8, 128, 1024, 1024)
TINY_SLIDING = Geometry(4, 2, 32, 16, 16)
TINY_FULL = Geometry(4, 2, 32, 16, None)
OFF_GRID = Geometry(8, 8, 64, 100, None)
NO_REACH = Geometry(4, 2, 32, 1, None)


def _documents(lengths, batch: int) -> torch.Tensor:
    return torch.cat([torch.arange(n) for n in lengths]).to(DEV).expand(batch, -1)


def _inputs(geometry: Geometry, batch: int, length: int, dtype, *, seed: int, sink_shift: float = 0.0):
    """Canonical-layout inputs at the clip norm, with a bias of std 2."""
    generator = torch.Generator(device=DEV).manual_seed(seed)

    def normal(*shape, std: float = 1.0) -> torch.Tensor:
        return torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator) * std

    def clipped(*shape) -> torch.Tensor:
        t = normal(*shape)
        return t / t.norm(dim=-1, keepdim=True) * CLIP_NORM

    tensors = {
        "query": clipped(batch, length, geometry.heads, geometry.head_dim),
        "key": clipped(batch, length, geometry.kv_heads, geometry.head_dim),
        "value": normal(batch, length, geometry.kv_heads, geometry.head_dim),
        "bias": normal(batch, length, geometry.heads, geometry.extent, std=2.0),
        "sinks": normal(batch, length, geometry.heads) + sink_shift,
    }
    return {name: t.to(dtype) for name, t in tensors.items()}


def _run(attention, inputs: dict, mask: RowMask, cotangent: torch.Tensor, scale: float, dtype=None):
    """Output and the five gradients, the inputs cast to ``dtype`` (their own when ``None``)."""
    leaves = {name: (t if dtype is None else t.to(dtype)).detach().requires_grad_() for name, t in inputs.items()}
    output = attention(*leaves.values(), mask, scale)
    (output.double() * cotangent).sum().backward()
    return {"output": output.detach(), **{name: leaves[name].grad for name in GRADIENTS}}


def _compare(
    label: str,
    geometry: Geometry,
    batch: int,
    length: int,
    dtype,
    *,
    position_ids=None,
    valid=None,
    sink_shift: float = 0.0,
    seed: int = 0,
) -> list[str]:
    """The case's violations of the tolerances, its errors logged."""
    inputs = _inputs(geometry, batch, length, dtype, seed=seed, sink_shift=sink_shift)
    if position_ids is None:
        position_ids = torch.arange(length, device=DEV).expand(batch, -1)
    mask = build_row_mask(position_ids, geometry.window, valid, batch)
    scale = geometry.head_dim**-0.5
    # The output's gradient at the output's dtype, the one the kernel receives, so both sides start from it.
    cotangent = torch.randn(
        batch, length, geometry.heads, geometry.head_dim, device=DEV, dtype=torch.float64,
        generator=torch.Generator(device=DEV).manual_seed(seed + 1),
    ).to(dtype).double()  # fmt: skip
    got = _run(relative_sink_attention, inputs, mask, cotangent, scale)
    reference = _run(dense_relative_sink_attention, inputs, mask, cotangent, scale, dtype=torch.float64)
    forward_tolerance, backward_tolerance = TOLERANCE[dtype]
    errors = {}
    for name, ref in reference.items():
        assert torch.isfinite(got[name]).all(), f"{label}: {name} has a non-finite entry"
        errors[name] = fro_rel_err(got[name], ref) if ref.norm() > 0 else got[name].abs().max().item()
    log(f"  {label}: " + ", ".join(f"{name} {error:.1e}" for name, error in errors.items()))
    limits = {"output": forward_tolerance, **dict.fromkeys(GRADIENTS, backward_tolerance)}
    return [f"{label}: {name} {errors[name]:.2e} > {limits[name]}" for name in limits if errors[name] > limits[name]]


def test_matches_the_dense_form_in_fp64() -> None:
    violations = []
    for geometry, label in ((MINI_FULL, "mini full"), (MINI_SLIDING, "mini sliding")):
        for length in (1, 65, 129, 1000, 1025, 2053):
            violations += _compare(f"{label} L={length}", geometry, 1, length, torch.bfloat16)
        violations += _compare(f"{label} ragged batch", geometry, 2, 1000, torch.bfloat16)
        violations += _compare(
            f"{label} packed", geometry, 1, 557, torch.bfloat16, position_ids=_documents((127, 130, 300), 1)
        )
    valid = torch.ones(3, 300, dtype=torch.bool, device=DEV)
    valid[0, -100:], valid[1, :37], valid[2] = False, False, False
    violations += _compare("mini padded", MINI_FULL, 3, 300, torch.bfloat16, valid=valid)
    violations += _compare(
        "mini one-token documents", MINI_FULL, 1, 67, torch.bfloat16, position_ids=_documents((1, 1, 5, 60), 1)
    )
    for shift in (30.0, -30.0):
        violations += _compare(f"mini sinks {shift:+.0f}", MINI_FULL, 1, 1000, torch.bfloat16, sink_shift=shift)
    for dtype in (torch.bfloat16, torch.float32):
        for geometry, label in ((TINY_SLIDING, "tiny sliding"), (TINY_FULL, "tiny full"), (OFF_GRID, "off-grid")):
            for length in (1, 17, 48, 300):
                violations += _compare(f"{label} {dtype} L={length}", geometry, 1, length, dtype)
            violations += _compare(
                f"{label} {dtype} packed", geometry, 1, 64, dtype, position_ids=_documents((20, 33, 11), 1)
            )
    violations += _compare("extent 1", NO_REACH, 1, 200, torch.bfloat16)
    assert not violations, "\n".join(violations)


def _mini_call(batch: int, length: int, *, seed: int = 0):
    inputs = _inputs(MINI_FULL, batch, length, torch.bfloat16, seed=seed)
    mask = build_row_mask(torch.arange(length, device=DEV).unsqueeze(0), None, None, batch)
    cotangent = torch.randn(batch, length, MINI_FULL.heads, MINI_FULL.head_dim, device=DEV, dtype=torch.float64)
    return inputs, mask, cotangent, MINI_FULL.head_dim**-0.5


def test_a_backward_that_is_the_autograd_threads_first_cuda_call() -> None:
    """The autograd engine's device thread makes its CUDA context current only at its first runtime call, and Triton
    encodes the backward's TMA descriptors through the driver API before that. Runs before any other backward of the
    process, or the thread already holds its context."""
    inputs, mask, cotangent, scale = _mini_call(1, 300)
    leaves = [t.detach().requires_grad_() for t in inputs.values()]
    grads = torch.autograd.grad(relative_sink_attention(*leaves, mask, scale), leaves, cotangent.to(torch.bfloat16))
    assert all(torch.isfinite(grad).all() for grad in grads)


def test_every_bias_gradient_entry_is_written() -> None:
    """Under deterministic algorithms every ``torch.empty`` comes back NaN-filled, so an entry no store reaches stays
    NaN. Slot ``u`` of row ``i`` is key ``i - 1023 + u``, out of reach below key 0."""
    length = 1500
    inputs, mask, cotangent, scale = _mini_call(2, length)
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        got = _run(relative_sink_attention, inputs, mask, cotangent, scale)
    finally:
        torch.use_deterministic_algorithms(deterministic)
    for name, value in got.items():
        assert torch.isfinite(value).all(), f"a {name} entry was never written"
    slots, rows = torch.arange(MINI_FULL.extent, device=DEV), torch.arange(length, device=DEV)
    out_of_reach = slots[None, :] < MINI_FULL.extent - 1 - rows[:, None]
    assert out_of_reach.any() and not out_of_reach.all(), "premise: both kinds of slot"
    assert (got["bias"].permute(0, 2, 1, 3)[:, :, out_of_reach] == 0).all(), "an out-of-reach dBias entry is nonzero"


def test_repeats_bit_for_bit() -> None:
    """Across runs, between a no-grad and a recorded forward, and through a reentrant checkpoint."""
    inputs, mask, cotangent, scale = _mini_call(1, 1500)
    first, second = (_run(relative_sink_attention, inputs, mask, cotangent, scale) for _ in range(2))
    for name in first:
        assert torch.equal(first[name], second[name]), f"{name} differs between two runs"
    with torch.no_grad():
        assert torch.equal(relative_sink_attention(*inputs.values(), mask, scale), first["output"])

    def checkpointed(*args):
        return checkpoint(relative_sink_attention, *args, use_reentrant=True)

    through = _run(checkpointed, inputs, mask, cotangent, scale)
    for name in first:
        assert torch.equal(through[name], first[name]), f"{name} differs through a reentrant checkpoint"


def test_batch_offsets_past_two_to_the_31() -> None:
    """At 4 rows of 32,768 tokens the bias holds 3.2e9 elements: the last row matches the same row run alone."""
    length = 32768
    inputs, mask, cotangent, scale = _mini_call(4, length, seed=5)
    assert inputs["bias"].numel() > 2**31, "premise: the bias offsets pass int32"
    batched = _run(relative_sink_attention, inputs, mask, cotangent, scale)
    last = {name: t[-1:] for name, t in inputs.items()}
    alone = _run(relative_sink_attention, last, RowMask(*(t[-1:] for t in mask)), cotangent[-1:], scale)
    for name, value in alone.items():
        assert torch.equal(batched[name][-1:], value), f"the last row's {name} differs from the row run alone"


def _binaries(kernel) -> dict:
    return kernel.device_caches[torch.cuda.current_device()][0]


def _no_grad_and_recorded(inputs: dict, mask: RowMask, cotangent: torch.Tensor, scale: float) -> None:
    with torch.no_grad():
        relative_sink_attention(*inputs.values(), mask, scale)
    _run(relative_sink_attention, inputs, mask, cotangent, scale)


def test_four_binaries_and_no_compile_after_the_first_calls() -> None:
    """From empty caches a no-grad and a recorded call compile both forward variants, dQ and dK/dV; both kinds of call
    at other lengths, batches, padding and documents add none. Each binary's registers and spills are logged, a tuning
    signal rather than a contract."""
    for kernel in KERNELS:
        kernel.device_caches.clear()
    _no_grad_and_recorded(*_mini_call(1, 300))
    compiled = sum(len(_binaries(kernel)) for kernel in KERNELS)
    for kernel in KERNELS:
        for binary in _binaries(kernel).values():
            log(
                f"  {kernel.fn.__name__}: {binary.metadata.shared} B shared, {binary.n_regs} regs, {binary.n_spills} spills"
            )
    assert compiled == 4, f"the first calls compiled {compiled} binaries, not 4"
    for batch, length in ((1, 1), (1, 1024), (2, 4097), (4, 8192), (1, 32768)):
        _no_grad_and_recorded(*_mini_call(batch, length))
    valid = torch.ones(2, 777, dtype=torch.bool, device=DEV)
    valid[1, :50] = False
    packed = build_row_mask(_documents((300, 477), 2), 1024, valid, 2)
    inputs = _inputs(MINI_SLIDING, 2, 777, torch.bfloat16, seed=7)
    _no_grad_and_recorded(inputs, packed, torch.randn(2, 777, 24, 128, device=DEV, dtype=torch.float64), 0.1)
    after = sum(len(_binaries(kernel)) for kernel in KERNELS)
    assert after == compiled, f"{after - compiled} binaries compiled after the first calls"


@gpu_test_main(exact_world_size=1, prefix="relative_attention", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "first_cuda_call_backward", test_a_backward_that_is_the_autograd_threads_first_cuda_call)
    record_check(checks, "matches_dense_fp64", test_matches_the_dense_form_in_fp64)
    record_check(checks, "every_bias_gradient_written", test_every_bias_gradient_entry_is_written)
    record_check(checks, "repeats_bit_for_bit", test_repeats_bit_for_bit)
    record_check(checks, "batch_offsets_past_2_31", test_batch_offsets_past_two_to_the_31)
    record_check(checks, "four_binaries_no_recompile", test_four_binaries_and_no_compile_after_the_first_calls)
    return {"checks": checks}


if __name__ == "__main__":
    run()
