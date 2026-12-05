"""The load-time kernel warm-ups a family's patches register, run once by the post-load finalization so no kernel
compiles mid-run."""

from collections.abc import Callable

import torch
from torch import nn

KernelWarmup = Callable[[nn.Module], None]

_warmups: list[KernelWarmup] = []


def register_kernel_warmup(warmup: KernelWarmup) -> None:
    """Idempotent. ``warmup(model)`` is rank-local, takes no collective and compiles only what ``model``'s own
    modules run."""
    if warmup not in _warmups:
        _warmups.append(warmup)


def _cuda_devices_for(model: nn.Module) -> list[int]:
    if not torch.cuda.is_available():
        return []
    devices: set[int] = set()
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.device.type == "cuda":
            devices.add(tensor.device.index if tensor.device.index is not None else torch.cuda.current_device())
    if torch.cuda.is_initialized():
        devices.add(torch.cuda.current_device())
    return sorted(devices)


def warm_registered_kernels(model: nn.Module) -> None:
    """Runs every registered warm-up with autograd on, inference mode off, and RNG state isolated so dummy warm-up
    draws never shift later parameter or adapter initialization."""
    with torch.random.fork_rng(devices=_cuda_devices_for(model)), torch.inference_mode(False), torch.enable_grad():
        for warmup in _warmups:
            warmup(model)
