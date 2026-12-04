"""The wide-head attention kernels (``halo/kernels/wide_head_attention.py``) as Triton's interpreter runs them on CPU,
against an fp32 softmax reference and, dispatched by ``sdpa_flex_sliding``, against transformers' SDPA attention, plus
their saved tensors and launch keys. Imported only by a process that set ``TRITON_INTERPRET=1`` before Triton loaded;
importing it patches the interpreter's gaps the kernels reach."""

import os
from typing import NamedTuple
from unittest import mock

import numpy as np
import torch
import triton
import triton.language as tl
import triton.runtime.interpreter as interpreter
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from halo.kernels import wide_head_attention as kernels
from halo.models.attention import sdpa_flex_sliding
from tests.common.attention_stubs import causal_attention
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys

# fp32 runs exact dots in the interpreter, so it holds the algorithm; bf16 holds the kernel's own rounding points.
TOLERANCE = {torch.float32: 1e-4, torch.bfloat16: 1e-2}
# The query lengths a run reaches after the warm-up: a single token, odd tails and multiples of 16 on and off a block.
LAUNCH_LENGTHS = (1, 37, 65, 130, 256)
# (batch, scale) off the warm-up's (1, 1.0): batch 2, the default scale, and an integer scale a module may hold.
LAUNCH_VARIANTS = ((2, 1.0), (1, 512**-0.5), (1, 1))
# (scaling, query heads, KV heads, length) of the dispatched calls: Gemma 4's, the default scale, no grouping.
DISPATCH_CALLS = ((1.0, 16, 2, 70), (None, 8, 2, 33), (0.7, 4, 4, 17))


class Case(NamedTuple):
    name: str
    batch: int
    heads: int
    kv_heads: int
    seq: int
    head_dim: int
    scale: float
    layout: str  # "bshd": a [B, S, H, D] buffer viewed as [B, H, S, D]; "slice": half of a fused buffer's last dim
    trained: str


CASES = (
    Case("gemma_scale", 1, 16, 2, 129, 512, 1.0, "bshd", "qkv"),  # logits' std about 22
    Case("one_token", 1, 16, 2, 1, 512, 512**-0.5, "bshd", "qkv"),
    Case("one_block", 1, 16, 2, 64, 512, 512**-0.5, "bshd", "qkv"),
    Case("one_key_tail", 1, 16, 2, 65, 512, 512**-0.5, "bshd", "qkv"),
    Case("batch_2", 2, 16, 2, 70, 512, 512**-0.5, "bshd", "qkv"),
    Case("contiguous", 1, 16, 2, 33, 512, 512**-0.5, "contiguous", "qkv"),
    Case("fused_slice", 1, 16, 2, 33, 512, 512**-0.5, "slice", "qkv"),
    Case("misaligned", 1, 16, 2, 33, 512, 512**-0.5, "misaligned", "qkv"),
    Case("query_grad", 1, 16, 2, 70, 512, 1.0, "bshd", "q"),
    Case("key_value_grads", 1, 16, 2, 70, 512, 1.0, "bshd", "kv"),
    Case("value_grad", 1, 16, 2, 70, 512, 1.0, "bshd", "v"),
    Case("no_grad", 1, 16, 2, 33, 512, 1.0, "bshd", ""),
    Case("group_4", 1, 8, 2, 97, 512, 512**-0.5, "bshd", "qkv"),  # one query head per CTA under the default split
    Case("group_1", 1, 2, 2, 40, 512, 512**-0.5, "bshd", "qkv"),  # no head split: dK/dV stored, not reduced
    Case("group_2", 1, 4, 2, 40, 512, 512**-0.5, "bshd", "qkv"),  # the split falls to 2
    Case("group_3", 1, 6, 2, 40, 512, 512**-0.5, "bshd", "qkv"),  # the split falls to 1
)
CONFIGS = {"default": kernels.DEFAULT_CONFIG, "head_split_8": kernels.HEAD_SPLIT_8_CONFIG}


def _patch_lang_tensor(original):
    """Loop bounds reach the interpreter as one-element arrays, which NumPy 2's ``int()`` refuses."""

    def patched(tensor, scope):
        original(tensor, scope)
        scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.item()))

    return patched


def _create_dot(original):
    """The interpreter holds bf16 as raw ``uint16`` bits and multiplies those; widen to fp32 first, exactly, as the
    tensor core does before it accumulates."""

    def patched(self, a, b, d, input_precision, max_num_imprecise_acc):
        a, b = (self.cast_impl(x, tl.float32) if x.dtype == tl.bfloat16 else x for x in (a, b))
        return original(self, a, b, d, input_precision, max_num_imprecise_acc)

    return patched


def _cast_impl(original):
    """The interpreter rounds fp32 to bf16 toward zero; the GPU (``cvt.rn.bf16.f32``) rounds to nearest even."""

    def patched(self, src, dst_type):
        if src.dtype.scalar == tl.float32 and dst_type.scalar == tl.bfloat16:
            rounded = torch.from_numpy(np.ascontiguousarray(src.data, dtype=np.float32)).to(torch.bfloat16)
            return interpreter.TensorHandle(rounded.view(torch.int16).numpy().view(np.uint16), dst_type.scalar)
        return original(self, src, dst_type)

    return patched


def _create_descriptor_reduce(self, kind, desc, value, indices):
    """The interpreter has no TMA reduce: a masked fp32 atomic add over the box, clipped at the bounds as TMA clips."""
    assert kind == interpreter._ir.DESCRIPTOR_REDUCE_KIND.ADD
    ptrs, mask = desc.materialize_pointers(indices)
    return self.create_atomic_rmw(
        interpreter._ir.ATOMIC_OP.FADD,
        ptrs,
        value,
        interpreter.TensorHandle(mask, tl.int1),
        interpreter._ir.MEM_SEMANTIC.RELAXED,
        interpreter._ir.MEM_SYNC_SCOPE.GPU,
    )


interpreter._patch_lang_tensor = _patch_lang_tensor(interpreter._patch_lang_tensor)
interpreter.InterpreterBuilder.create_dot = _create_dot(interpreter.InterpreterBuilder.create_dot)
interpreter.InterpreterBuilder.cast_impl = _cast_impl(interpreter.InterpreterBuilder.cast_impl)
interpreter.InterpreterBuilder.create_descriptor_reduce = _create_descriptor_reduce


def _draw(shape: tuple[int, ...], generator: torch.Generator, layout: str, dtype: torch.dtype) -> torch.Tensor:
    batch, heads, seq, dim = shape
    values = torch.randn((batch, seq, heads, dim), generator=generator).to(dtype)
    if layout == "bshd":
        return values.transpose(1, 2)
    if layout == "slice":
        fused = torch.zeros((batch, seq, heads, 2 * dim), dtype=dtype)
        fused[..., dim:] = values
        return fused[..., dim:].transpose(1, 2)
    contiguous = values.transpose(1, 2).contiguous()
    if layout == "contiguous":
        return contiguous
    shifted = torch.empty(contiguous.numel() + 1, dtype=dtype)[1:].view(contiguous.shape)  # 2 bytes off 16
    return shifted.copy_(contiguous)


def reference(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    """Causal softmax attention in fp32 with the KV heads repeated per query group."""
    group = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(group, 1), value.repeat_interleave(group, 1)
    causal = torch.ones(query.shape[2], query.shape[2], dtype=torch.bool).tril()
    scores = (query @ key.transpose(-1, -2) * scale).masked_fill(~causal, float("-inf"))
    return torch.softmax(scores, -1) @ value


def _relative_error(got: torch.Tensor, want: torch.Tensor, floor: float) -> float:
    """Frobenius, over ``floor`` where the reference is all zeros (one token: dq and dk vanish)."""
    norm = want.norm().item()
    return (got.float() - want).norm().item() / (norm if norm > 0 else floor)


def _case_findings(case: Case, dtype: torch.dtype, config_name: str) -> list[str]:
    tag = f"{case.name} {config_name} {str(dtype).removeprefix('torch.')}"
    generator = torch.Generator().manual_seed(sum(map(ord, case.name)))
    q = _draw((case.batch, case.heads, case.seq, case.head_dim), generator, case.layout, dtype)
    k = _draw((case.batch, case.kv_heads, case.seq, case.head_dim), generator, case.layout, dtype)
    v = _draw((case.batch, case.kv_heads, case.seq, case.head_dim), generator, case.layout, dtype)
    upstream = _draw((case.batch, case.heads, case.seq, case.head_dim), generator, "bshd", dtype)
    inputs = [t.detach().requires_grad_(name in case.trained) for t, name in zip((q, k, v), "qkv", strict=True)]
    out = kernels.wide_head_attention(*inputs, case.scale, config=CONFIGS[config_name])
    if case.trained:
        out.backward(upstream)
    refs = [t.detach().float().requires_grad_(name in case.trained) for t, name in zip((q, k, v), "qkv", strict=True)]
    expected = reference(*refs, case.scale)
    if case.trained:
        expected.backward(upstream.float())

    findings = []
    floor = expected.norm().item()
    if out.dtype != dtype or out.shape != q.shape:
        findings.append(f"{tag}: output {out.dtype} {tuple(out.shape)}, want {dtype} {tuple(q.shape)}")
    errors = {"out": _relative_error(out, expected, floor)}
    for name, got, want in zip("qkv", inputs, refs, strict=True):
        if name not in case.trained:
            if got.grad is not None:
                findings.append(f"{tag}: d{name} computed for an input that requires no grad")
            continue
        if got.grad is None or got.grad.dtype != dtype:
            findings.append(f"{tag}: d{name} is {None if got.grad is None else got.grad.dtype}, want {dtype}")
            continue
        errors[f"d{name}"] = _relative_error(got.grad, want.grad, floor)
    findings += [
        f"{tag}: {name} relative error {error:.2e} over {TOLERANCE[dtype]:.0e}"
        for name, error in errors.items()
        if not error <= TOLERANCE[dtype]
    ]
    return findings


def numerics_findings(dtype_name: str) -> list[str]:
    """Empty when every case matches the reference under both launch configs: fp32 to the algorithm's round-off,
    bf16 to its rounding points."""
    dtype = getattr(torch, dtype_name)
    return [finding for case in CASES for name in CONFIGS for finding in _case_findings(case, dtype, name)]


def saved_tensor_findings() -> list[str]:
    """Empty when backward holds exactly q, k, v, the output and the log-sum-exp: the inputs themselves where they are
    contiguous and aligned, else one contiguous copy each, never the strided original beside it."""
    findings = []
    for layout in ("contiguous", "bshd"):
        generator = torch.Generator().manual_seed(0)
        inputs = [
            _draw((1, heads, 33, 512), generator, layout, torch.bfloat16).requires_grad_() for heads in (16, 2, 2)
        ]
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            out = kernels.wide_head_attention(*inputs, 1.0)
        shapes = sorted(tuple(t.shape) for t in saved)
        expected = sorted([*(tuple(t.shape) for t in inputs), tuple(out.shape), (1, 16, 33)])
        if shapes != expected:
            findings.append(f"{layout}: saved {shapes}, want q, k, v, the output and the log-sum-exp {expected}")
        input_storages = {t.untyped_storage().data_ptr() for t in inputs}
        saved_storages = {t.untyped_storage().data_ptr() for t in saved}
        if any(not t.is_contiguous() for t in saved):
            findings.append(f"{layout}: a saved tensor is strided")
        shared = input_storages & saved_storages
        if layout == "contiguous" and shared != input_storages:
            findings.append(f"{layout}: contiguous inputs were copied before saving")
        if layout == "bshd" and shared:
            findings.append(f"{layout}: a strided input was saved beside its copy")
    return findings


def _launch(seq: int, batch: int = 1, scale: float = 1.0) -> None:
    inputs = [torch.randn(batch, heads, seq, 512, dtype=torch.bfloat16, requires_grad=True) for heads in (16, 2, 2)]
    kernels.wide_head_attention(*inputs, scale).sum().backward()


def launch_key_findings() -> list[str]:
    """Empty when every query length, batch and scale launches each kernel on the specialization the warm-up compiled,
    the warm-up taking a Gemma 4 global call."""
    launched = [kernels._forward_kernel, kernels._delta_kernel, kernels._dv_kernel, kernels._dkdq_kernel]
    kernels.supports_wide_head_attention = lambda query, key, value: True  # its CUDA gate, which the interpreter fails
    torch.cuda.synchronize = lambda device=None: None  # the warm-up's, on the CPU device the interpreter runs
    with recorded_launch_keys(launched) as launches:
        kernels.warm_wide_head_attention(16, 2, 512, dtype=torch.bfloat16, device=torch.device("cpu"))
        warmed = {name: (names, key) for name, names, key in launches}
        launches.clear()
        for seq in LAUNCH_LENGTHS:
            _launch(seq)
        for batch, scale in LAUNCH_VARIANTS:
            _launch(37, batch, scale)
    findings = [f"the warm-up launched no {kernel.__name__}" for kernel in launched if kernel.__name__ not in warmed]
    for name, names, key in launches:
        if name in warmed:
            moved = moved_arguments(names, key, warmed[name][1])
            if moved:
                findings.append(f"{name}: {moved} specialize apart from the warm-up")
    return findings


def rebuild_forward_kernel_specialized() -> None:
    """The negative control: the forward kernel jitted again with every integer specialized."""
    kernels._forward_kernel = triton.jit(kernels._forward_kernel.fn)


def _dispatched_call_findings(scaling: float | None, heads: int, kv_heads: int, seq: int) -> list[str]:
    tag = f"dispatch scaling={scaling} heads={heads}/{kv_heads} seq={seq}"
    generator = torch.Generator().manual_seed(seq)
    qkv = [
        torch.randn(1, seq, count, 512, generator=generator).transpose(1, 2) for count in (heads, kv_heads, kv_heads)
    ]
    upstream = torch.randn(1, seq, heads, 512, generator=generator)
    module = causal_attention(heads, kv_heads, 512)
    routed, expected_inputs = ([t.detach().clone().requires_grad_() for t in qkv] for _ in range(2))
    calls = []
    kernel = sdpa_flex_sliding.wide_head_attention
    # CPU tensors report CUDA on an SM100 GPU, and the dtype gate takes fp32, whose dots the interpreter runs exactly.
    with (
        mock.patch.object(torch.Tensor, "is_cuda", True),
        mock.patch.object(torch.cuda, "get_device_capability", lambda device=None: (10, 0)),
        mock.patch.object(kernels, "DTYPE", torch.float32),
        mock.patch.object(sdpa_flex_sliding, "wide_head_attention", lambda *args: calls.append(1) or kernel(*args)),
        mock.patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": "1"}),
    ):
        out, weights = sdpa_flex_sliding.flex_sliding_attention(module, *routed, None, scaling=scaling)
    out.backward(upstream)
    expected, _ = sdpa_attention_forward(module, *expected_inputs, None, scaling=scaling)
    expected.backward(upstream)

    if calls != [1]:
        return [f"{tag}: {len(calls)} kernel calls, want 1"]
    if weights is not None or out.shape != expected.shape or not out.is_contiguous():
        return [f"{tag}: weights {weights}, output {tuple(out.shape)} contiguous={out.is_contiguous()}"]
    errors = {"out": _relative_error(out, expected, 1.0)}
    errors |= {
        f"d{name}": _relative_error(a.grad, b.grad, 1.0)
        for name, a, b in zip("qkv", routed, expected_inputs, strict=True)
    }
    return [
        f"{tag}: {name} relative error {error:.2e} over {TOLERANCE[torch.float32]:.0e}"
        for name, error in errors.items()
        if not error <= TOLERANCE[torch.float32]
    ]


def dispatch_findings() -> list[str]:
    """Empty when ``sdpa_flex_sliding`` hands each unmasked causal call to the kernel and returns what transformers'
    SDPA attention returns, gradients included: the layout, head grouping and scale the decoder layer reads."""
    return [finding for call in DISPATCH_CALLS for finding in _dispatched_call_findings(*call)]
