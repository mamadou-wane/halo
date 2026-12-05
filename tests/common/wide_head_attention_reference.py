"""Triton-interpreter CPU reference checks for ``wide_head_attention`` (requires ``TRITON_INTERPRET=1`` on import)."""

import os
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

TOLERANCE = {torch.float32: 1e-4, torch.bfloat16: 1e-2}
LAUNCH_LENGTHS = (1, 37, 65, 130, 256)
LAUNCH_VARIANTS = ((2, 1.0), (1, 512**-0.5), (1, 1))
DISPATCH_CALLS = ((1.0, 16, 2, 70), (None, 8, 2, 33), (0.7, 4, 4, 17))
CONFIGS = {"default": kernels.DEFAULT_CONFIG, "head_split_8": kernels.HEAD_SPLIT_8_CONFIG}
_S = 512**-0.5
# (name, batch, heads, kv_heads, seq, scale, layout, trained) at head_dim=512
CASES = (
    ("gemma_scale", 1, 16, 2, 129, 1.0, "bshd", "qkv"),
    ("one_token", 1, 16, 2, 1, _S, "bshd", "qkv"),
    ("one_block", 1, 16, 2, 64, _S, "bshd", "qkv"),
    ("one_key_tail", 1, 16, 2, 65, _S, "bshd", "qkv"),
    ("batch_2", 2, 16, 2, 70, _S, "bshd", "qkv"),
    ("contiguous", 1, 16, 2, 33, _S, "contiguous", "qkv"),
    ("fused_slice", 1, 16, 2, 33, _S, "slice", "qkv"),
    ("misaligned", 1, 16, 2, 33, _S, "misaligned", "qkv"),
    ("query_grad", 1, 16, 2, 70, 1.0, "bshd", "q"),
    ("key_value_grads", 1, 16, 2, 70, 1.0, "bshd", "kv"),
    ("value_grad", 1, 16, 2, 70, 1.0, "bshd", "v"),
    ("no_grad", 1, 16, 2, 33, 1.0, "bshd", ""),
    ("group_4", 1, 8, 2, 97, _S, "bshd", "qkv"),
    ("group_1", 1, 2, 2, 40, _S, "bshd", "qkv"),
    ("group_2", 1, 4, 2, 40, _S, "bshd", "qkv"),
    ("group_3", 1, 6, 2, 40, _S, "bshd", "qkv"),
)


def _patch_interpreter() -> None:
    """Patch Triton interpreter gaps: NumPy 2 scalar ``__index__``, bf16 dot/RN cast, and TMA reduce."""
    orig_patch = interpreter._patch_lang_tensor
    orig_dot = interpreter.InterpreterBuilder.create_dot
    orig_cast = interpreter.InterpreterBuilder.cast_impl

    def patch_lang_tensor(tensor, scope):
        orig_patch(tensor, scope)
        scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.item()))

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        a, b = (self.cast_impl(x, tl.float32) if x.dtype == tl.bfloat16 else x for x in (a, b))
        return orig_dot(self, a, b, d, input_precision, max_num_imprecise_acc)

    def cast_impl(self, src, dst_type):
        if src.dtype.scalar == tl.float32 and dst_type.scalar == tl.bfloat16:
            rounded = torch.from_numpy(np.ascontiguousarray(src.data, dtype=np.float32)).to(torch.bfloat16)
            return interpreter.TensorHandle(rounded.view(torch.int16).numpy().view(np.uint16), dst_type.scalar)
        return orig_cast(self, src, dst_type)

    def create_descriptor_reduce(self, kind, desc, value, indices):
        assert kind == interpreter._ir.DESCRIPTOR_REDUCE_KIND.ADD
        ptrs, mask = desc.materialize_pointers(indices)
        return self.create_atomic_rmw(
            interpreter._ir.ATOMIC_OP.FADD, ptrs, value, interpreter.TensorHandle(mask, tl.int1),
            interpreter._ir.MEM_SEMANTIC.RELAXED, interpreter._ir.MEM_SYNC_SCOPE.GPU,
        )  # fmt: skip

    interpreter._patch_lang_tensor = patch_lang_tensor
    interpreter.InterpreterBuilder.create_dot = create_dot
    interpreter.InterpreterBuilder.cast_impl = cast_impl
    interpreter.InterpreterBuilder.create_descriptor_reduce = create_descriptor_reduce


_patch_interpreter()


def _draw(shape: tuple[int, ...], gen: torch.Generator, layout: str, dtype: torch.dtype) -> torch.Tensor:
    b, h, s, d = shape
    vals = torch.randn((b, s, h, d), generator=gen).to(dtype)
    if layout == "bshd":
        return vals.transpose(1, 2)
    if layout == "slice":
        fused = torch.zeros((b, s, h, 2 * d), dtype=dtype)
        fused[..., d:] = vals
        return fused[..., d:].transpose(1, 2)
    contig = vals.transpose(1, 2).contiguous()
    if layout == "contiguous":
        return contig
    return torch.empty(contig.numel() + 1, dtype=dtype)[1:].view(contig.shape).copy_(contig)  # 2 bytes off 16


def reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    g = q.shape[1] // k.shape[1]
    causal = torch.ones(q.shape[2], q.shape[2], dtype=torch.bool).tril()
    scores = (q @ k.repeat_interleave(g, 1).transpose(-1, -2) * scale).masked_fill(~causal, float("-inf"))
    return torch.softmax(scores, -1) @ v.repeat_interleave(g, 1)


def _rel_err(got: torch.Tensor, want: torch.Tensor, floor: float) -> float:
    norm = want.norm().item()
    return (got.float() - want).norm().item() / (norm if norm > 0 else floor)


def _case_findings(case, dtype: torch.dtype, config_name: str) -> list[str]:
    cname, b, h, kv, s, scale, layout, trained = case
    tag = f"{cname} {config_name} {str(dtype).removeprefix('torch.')}"
    gen = torch.Generator().manual_seed(sum(map(ord, cname)))
    q, k, v = (_draw((b, nh, s, 512), gen, layout, dtype) for nh in (h, kv, kv))
    upstream = _draw((b, h, s, 512), gen, "bshd", dtype)
    ins = [t.detach().requires_grad_(n in trained) for t, n in zip((q, k, v), "qkv", strict=True)]
    out = kernels.wide_head_attention(*ins, scale, config=CONFIGS[config_name])
    refs = [t.detach().float().requires_grad_(n in trained) for t, n in zip((q, k, v), "qkv", strict=True)]
    expected = reference(*refs, scale)
    if trained:
        out.backward(upstream)
        expected.backward(upstream.float())
    findings, floor = [], expected.norm().item()
    if out.dtype != dtype or out.shape != q.shape:
        findings.append(f"{tag}: output {out.dtype} {tuple(out.shape)}, want {dtype} {tuple(q.shape)}")
    errors = {"out": _rel_err(out, expected, floor)}
    for name, got, want in zip("qkv", ins, refs, strict=True):
        if name not in trained:
            if got.grad is not None:
                findings.append(f"{tag}: d{name} computed unexpectedly")
        elif got.grad is None or got.grad.dtype != dtype:
            findings.append(f"{tag}: d{name} is {None if got.grad is None else got.grad.dtype}, want {dtype}")
        else:
            errors[f"d{name}"] = _rel_err(got.grad, want.grad, floor)
    return findings + [
        f"{tag}: {n} rel err {e:.2e} > {TOLERANCE[dtype]:.0e}" for n, e in errors.items() if not e <= TOLERANCE[dtype]
    ]


def numerics_findings(dtype_name: str) -> list[str]:
    dtype = getattr(torch, dtype_name)
    return [f for case in CASES for name in CONFIGS for f in _case_findings(case, dtype, name)]


def saved_tensor_findings() -> list[str]:
    findings = []
    for layout in ("contiguous", "bshd"):
        gen = torch.Generator().manual_seed(0)
        ins = [_draw((1, nh, 33, 512), gen, layout, torch.bfloat16).requires_grad_() for nh in (16, 2, 2)]
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            out = kernels.wide_head_attention(*ins, 1.0)
        shapes = sorted(tuple(t.shape) for t in saved)
        expected = sorted([*(tuple(t.shape) for t in ins), tuple(out.shape), (1, 16, 33)])
        if shapes != expected:
            findings.append(f"{layout}: saved {shapes}, want {expected}")
        in_ptrs, saved_ptrs = ({t.untyped_storage().data_ptr() for t in ts} for ts in (ins, saved))
        if any(not t.is_contiguous() for t in saved):
            findings.append(f"{layout}: a saved tensor is strided")
        shared = in_ptrs & saved_ptrs
        if (layout == "contiguous" and shared != in_ptrs) or (layout == "bshd" and shared):
            findings.append(f"{layout}: unexpected input storage sharing")
    return findings


def _launch(seq: int, batch: int = 1, scale: float = 1.0) -> None:
    ins = [torch.randn(batch, nh, seq, 512, dtype=torch.bfloat16, requires_grad=True) for nh in (16, 2, 2)]
    kernels.wide_head_attention(*ins, scale).sum().backward()


def launch_key_findings() -> list[str]:
    launched = [
        kernels._forward_gqa_kernel,
        kernels._delta_kernel,
        kernels._dv_kernel,
        kernels._dkdq_kernel,
        kernels._reduce_hs_kernel,
    ]
    kernels.supports_wide_head_attention = lambda q, k, v: True
    torch.cuda.synchronize = lambda device=None: None
    with recorded_launch_keys(launched) as launches:
        kernels.warm_wide_head_attention(16, 2, 512, dtype=torch.bfloat16, device=torch.device("cpu"))
        warmed = {name: (names, key) for name, names, key in launches}
        launches.clear()
        for seq in LAUNCH_LENGTHS:
            _launch(seq)
        for batch, scale in LAUNCH_VARIANTS:
            _launch(37, batch, scale)
    findings = [f"the warm-up launched no {k.__name__}" for k in launched if k.__name__ not in warmed]
    for name, names, key in launches:
        if name in warmed and (moved := moved_arguments(names, key, warmed[name][1])):
            findings.append(f"{name}: {moved} specialize apart from the warm-up")
    return findings


def rebuild_forward_kernel_specialized() -> None:
    kernels._forward_gqa_kernel = triton.jit(kernels._forward_gqa_kernel.fn)


def _dispatched_call_findings(scaling: float | None, heads: int, kv_heads: int, seq: int) -> list[str]:
    tag = f"dispatch scaling={scaling} heads={heads}/{kv_heads} seq={seq}"
    gen = torch.Generator().manual_seed(seq)
    qkv = [torch.randn(1, seq, c, 512, generator=gen).transpose(1, 2) for c in (heads, kv_heads, kv_heads)]
    upstream, module = torch.randn(1, seq, heads, 512, generator=gen), causal_attention(heads, kv_heads, 512)
    routed, exp_ins = ([t.detach().clone().requires_grad_() for t in qkv] for _ in range(2))
    calls, kernel = [], sdpa_flex_sliding.wide_head_attention
    with (
        mock.patch.object(torch.Tensor, "is_cuda", True),
        mock.patch.object(torch.cuda, "get_device_capability", lambda device=None: (10, 0)),
        mock.patch.object(kernels, "DTYPE", torch.float32),
        mock.patch.object(sdpa_flex_sliding, "wide_head_attention", lambda *a: calls.append(1) or kernel(*a)),
        mock.patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": "1"}),
    ):
        out, weights = sdpa_flex_sliding.flex_sliding_attention(module, *routed, None, scaling=scaling)
    out.backward(upstream)
    expected, _ = sdpa_attention_forward(module, *exp_ins, None, scaling=scaling)
    expected.backward(upstream)
    if calls != [1]:
        return [f"{tag}: {len(calls)} kernel calls, want 1"]
    if weights is not None or out.shape != expected.shape or not out.is_contiguous():
        return [f"{tag}: weights={weights}, shape={tuple(out.shape)}, contig={out.is_contiguous()}"]
    errors = {"out": _rel_err(out, expected, 1.0)} | {
        f"d{n}": _rel_err(a.grad, b.grad, 1.0) for n, a, b in zip("qkv", routed, exp_ins, strict=True)
    }
    return [f"{tag}: {n} rel err {e:.2e}" for n, e in errors.items() if not e <= TOLERANCE[torch.float32]]


def dispatch_findings() -> list[str]:
    return [f for call in DISPATCH_CALLS for f in _dispatched_call_findings(*call)]
