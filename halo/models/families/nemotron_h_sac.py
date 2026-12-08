"""Strict memory-bounded selective activation checkpointing (FA3 ``O+LSE`` and shared-MLP ``z``) for Nemotron-H."""

from __future__ import annotations

import contextlib
import functools
import importlib
import logging
import threading
from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ReLUSquaredActivation

from halo.env import env_flag
from halo.kernels.nemotron_relu2 import relu2_bwd, relu2_fwd
from halo.models.gradient_checkpointing import active_recompute_scope

logger = logging.getLogger(__name__)

# Skip shared-MLP z caching below 4k tokens (where base headroom is near zero and shared recomp is <2 ms),
# and cap cached z bytes per forward step so total SAC stays strictly <= Mamba SSD's memory savings at 49k.
_SAC_SHARED_MLP_MIN_TOKENS = 4096
_SAC_SHARED_MLP_MAX_BYTES = int(6.2 * (1024**3))

# Flash backend modules and internal forward function names whose (out, softmax_lse, ...) tuple can be replayed.
_FLASH_FWD_HOOKS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "flash_attention_3": (
        ("flash_attn_interface", ("_flash_attn_forward", "_flash_attn_varlen_forward")),
        ("flash_attn_3.flash_attn_interface", ("_flash_attn_forward", "_flash_attn_varlen_forward")),
    ),
    "flash_attention_4": (("flash_attn.cute.interface", ("_flash_attn_fwd",)),),
    "flash_attention_2": (("flash_attn.flash_attn_interface", ("_flash_attn_forward", "_flash_attn_varlen_forward")),),
}

_FLASH_WRAP_MARKER = "_halo_nemotron_sac_wrapped"
_local = threading.local()
_wrapped_flash_impls: set[str] = set()


def uses_nemotron_strict_sac() -> bool:
    """Read per call so tests and A/Bs toggle without reinstalling patches. Off by default; opt-in via env."""
    return env_flag("HALO_NEMOTRON_STRICT_SAC", False)


def _detach_flash_result(res):
    if isinstance(res, tuple):
        return tuple(t.detach() if torch.is_tensor(t) else t for t in res)
    return res.detach() if torch.is_tensor(res) else res


def _wrap_flash_forward(orig, name: str):
    if getattr(orig, _FLASH_WRAP_MARKER, False):
        return orig

    @functools.wraps(orig)
    def wrapped(*args, **kwargs):
        owner = getattr(_local, "attn_owner", None)
        if owner is not None:
            scope = active_recompute_scope()
            if scope is not None and scope.grad_enabled:
                slot = scope.slot(owner, f"flash_sac:{name}")
                if scope.is_recompute and "res" in slot:
                    return slot.pop("res")
                if not scope.is_recompute:
                    res = orig(*args, **kwargs)
                    slot["res"] = _detach_flash_result(res)
                    return res
        return orig(*args, **kwargs)

    setattr(wrapped, _FLASH_WRAP_MARKER, True)
    return wrapped


def ensure_flash_sac_hook(attn_impl: str | None) -> bool:
    """Idempotently wrap the active FlashAttention backend's internal forward so checkpoint recompute replays
    ``(out, softmax_lse, ...)`` from ``RecomputeScope``. Returns whether any entry point was wrapped."""
    if not attn_impl or attn_impl not in _FLASH_FWD_HOOKS:
        return False
    if attn_impl in _wrapped_flash_impls:
        return True
    wrapped_any = False
    for mod_name, fn_names in _FLASH_FWD_HOOKS[attn_impl]:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for fn_name in fn_names:
            orig = getattr(mod, fn_name, None)
            if callable(orig):
                setattr(mod, fn_name, _wrap_flash_forward(orig, fn_name))
                wrapped_any = True
    if wrapped_any:
        _wrapped_flash_impls.add(attn_impl)
    return wrapped_any


@contextlib.contextmanager
def flash_sac_context(attn_module: nn.Module) -> Iterator[None]:
    """Scope flash-forward ``(O, LSE)`` replay to one ``NemotronHAttention`` call inside an active ``RecomputeScope``."""
    prev = getattr(_local, "attn_owner", None)
    _local.attn_owner = attn_module
    try:
        yield
    finally:
        _local.attn_owner = prev


def _is_plain_hook_free_linear(module: nn.Module) -> bool:
    return (
        type(module) is nn.Linear
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not module._backward_hooks
        and not module._backward_pre_hooks
    )


class _SharedMLPSACFunction(torch.autograd.Function):
    """Caches ``z = up_proj(x)`` in ``RecomputeScope`` on pass 1 and skips both ``up_proj`` and ``down_proj``
    GEMMs during checkpoint recompute, then runs exact backward using the cached ``z``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_up: torch.Tensor,
        b_up: torch.Tensor | None,
        w_down: torch.Tensor,
        b_down: torch.Tensor | None,
        slot: dict,
        is_recompute: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, w_up, b_up, w_down, b_down)
        ctx.slot = slot
        if is_recompute:
            # NemotronHMoE only adds shared output into routed + residual (linear adds whose backward reads grad_out).
            return torch.empty((*x.shape[:-1], w_down.shape[0]), device=x.device, dtype=x.dtype)
        z = F.linear(x, w_up, b_up)
        slot["z"] = z.detach()
        h = relu2_fwd(z)
        return F.linear(h, w_down, b_down)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w_up, b_up, w_down, b_down = ctx.saved_tensors
        z = ctx.slot.pop("z")
        g_2d = grad_out.to(x.dtype).reshape(-1, w_down.shape[0])
        x_2d = x.reshape(-1, w_up.shape[1])
        z_2d = z.reshape(-1, w_up.shape[0])

        h_2d = relu2_fwd(z_2d).to(x.dtype)
        d_h = g_2d @ w_down
        d_w_down = g_2d.t() @ h_2d if ctx.needs_input_grad[3] else None
        d_b_down = g_2d.sum(0) if (b_down is not None and ctx.needs_input_grad[4]) else None

        d_z = relu2_bwd(z_2d, d_h)
        d_x = (d_z @ w_up).view_as(x) if ctx.needs_input_grad[0] else None
        d_w_up = d_z.t() @ x_2d if ctx.needs_input_grad[1] else None
        d_b_up = d_z.sum(0) if (b_up is not None and ctx.needs_input_grad[2]) else None
        return d_x, d_w_up, d_b_up, d_w_down, d_b_down, None, None


def shared_mlp_sac_eligible(
    mlp: nn.Module,
    x: torch.Tensor,
    *,
    min_tokens: int = _SAC_SHARED_MLP_MIN_TOKENS,
    max_bytes: int = _SAC_SHARED_MLP_MAX_BYTES,
) -> bool:
    """Whether ``mlp`` should run through :class:`_SharedMLPSACFunction` under the strict ``<= base`` VRAM budget."""
    if not uses_nemotron_strict_sac() or not getattr(mlp, "_halo_is_shared_expert", False):
        return False
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16) or x.numel() == 0:
        return False
    if not (_is_plain_hook_free_linear(mlp.up_proj) and _is_plain_hook_free_linear(mlp.down_proj)):
        return False
    if not isinstance(mlp.act_fn, ReLUSquaredActivation):
        return False
    w_up, w_down = mlp.up_proj.weight, mlp.down_proj.weight
    if not (w_up.requires_grad and w_down.requires_grad):
        return False
    if w_up.dtype != x.dtype or w_down.dtype != x.dtype:
        return False
    num_tokens = x.numel() // x.shape[-1]
    if num_tokens < min_tokens:
        return False
    rev_idx = getattr(mlp, "_halo_moe_rev_idx", None)
    if rev_idx is None:
        return False
    per_layer_bytes = num_tokens * w_up.shape[0] * x.element_size()
    max_layers = max_bytes // per_layer_bytes
    return rev_idx < max_layers


def run_shared_mlp_sac(mlp: nn.Module, x: torch.Tensor, scope) -> torch.Tensor:
    """Execute ``mlp`` with cached pre-activation ``z`` inside ``scope`` (both reentrant and non-reentrant GC)."""
    slot = scope.slot(mlp, "shared_mlp_z")
    return _SharedMLPSACFunction.apply(
        x,
        mlp.up_proj.weight,
        mlp.up_proj.bias,
        mlp.down_proj.weight,
        mlp.down_proj.bias,
        slot,
        scope.is_recompute,
    )
