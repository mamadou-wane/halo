"""Modular PEFT LoRA fast path for Halo: patches ``peft.tuners.lora.layer.Linear.forward`` to route eligible single-adapter
vanilla bf16/fp16 CUDA LoRA projections through :func:`halo.kernels.fused_lora.fused_lora_linear`."""

from __future__ import annotations

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo.kernels.fused_lora import fused_lora_linear, uses_fused_lora, warm_fused_lora_kernels
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup

UPSTREAM_PEFT_LORA_LINEAR_FORWARD = PeftLoraLinear.forward
_LORA_FAST_DTYPES = (torch.bfloat16, torch.float16)


def _is_plain_tensor(t: object) -> bool:
    return type(t) in (torch.Tensor, nn.Parameter)


def extract_fused_lora_args(
    mod: object, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float, float] | None:
    """Return ``(base_w, base_b, lora_a, lora_b, scaling, dropout_p)`` if ``mod`` is an eligible single-adapter CUDA
    vanilla bf16/fp16 PEFT LoRA Linear, else ``None``."""
    if (
        not isinstance(mod, PeftLoraLinear)
        or not uses_fused_lora()
        or mod.disable_adapters
        or mod.merged
        or not x.is_cuda
        or x.dtype not in _LORA_FAST_DTYPES
        or torch.is_autocast_enabled("cuda")
    ):
        return None
    active = mod.active_adapters
    if len(active) != 1:
        return None
    adapter = active[0]
    if adapter not in mod.lora_A or adapter in mod.lora_variant:
        return None
    base = mod.base_layer
    if not isinstance(base, nn.Linear) or type(base).forward is not nn.Linear.forward:
        return None
    la_mod, lb_mod = mod.lora_A[adapter], mod.lora_B[adapter]
    if (
        not isinstance(la_mod, nn.Linear)
        or not isinstance(lb_mod, nn.Linear)
        or la_mod.bias is not None
        or lb_mod.bias is not None
    ):
        return None
    bw, bb, la, lb = base.weight, base.bias, la_mod.weight, lb_mod.weight
    if not (
        _is_plain_tensor(bw)
        and (bb is None or (_is_plain_tensor(bb) and bb.dtype == x.dtype and bb.device == x.device))
        and _is_plain_tensor(la)
        and _is_plain_tensor(lb)
        and bw.device == x.device
        and la.device == x.device
        and lb.device == x.device
        and bw.dtype == x.dtype
        and la.dtype == x.dtype
        and lb.dtype == x.dtype
    ):
        return None
    drop_mod = mod.lora_dropout[adapter]
    if isinstance(drop_mod, nn.Identity):
        p = 0.0
    elif isinstance(drop_mod, nn.Dropout) and not drop_mod.inplace:
        p = float(drop_mod.p) if mod.training else 0.0
    else:
        return None
    if not (0.0 <= p < 1.0):
        return None
    return bw, bb, la, lb, float(mod.scaling[adapter]), p


def _fused_peft_lora_forward(self: PeftLoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    if args or kwargs:
        return UPSTREAM_PEFT_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    extracted = extract_fused_lora_args(self, x)
    if extracted is None:
        return UPSTREAM_PEFT_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    return fused_lora_linear(x, *extracted)


def _warm_fused_lora_model(model: nn.Module) -> None:
    if not uses_fused_lora():
        return
    for mod in model.modules():
        if isinstance(mod, (PeftLoraLinear, nn.Linear)):
            w = mod.base_layer.weight if isinstance(mod, PeftLoraLinear) else mod.weight
            if isinstance(w, torch.Tensor) and w.device.type == "cuda" and w.dtype in _LORA_FAST_DTYPES:
                warm_fused_lora_kernels(device=w.device, dtype=w.dtype)
                return


def apply_fused_lora_patches() -> None:
    """Idempotent. Installs the fused PEFT LoRA linear fast path and registers its kernel warm-up."""
    if getattr(PeftLoraLinear.forward, "_halo_fused_lora_patched", False):
        return
    _fused_peft_lora_forward._halo_fused_lora_patched = True  # type: ignore[attr-defined]
    patch_layer_forward(PeftLoraLinear, _fused_peft_lora_forward)
    register_kernel_warmup(_warm_fused_lora_model)
