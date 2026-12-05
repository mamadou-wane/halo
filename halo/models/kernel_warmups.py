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


def warm_registered_kernels(model: nn.Module) -> None:
    """Runs every registered warm-up with autograd on, inference mode off, and forked CPU/CUDA RNG so dummy warm-up
    draws never perturb downstream model or adapter initialization."""
    devices: list[int] = []
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        dev_set = {
            p.device.index for p in model.parameters() if p.device.type == "cuda" and p.device.index is not None
        }
        dev_set.add(torch.cuda.current_device())
        devices = sorted(dev_set)
    with torch.random.fork_rng(devices=devices), torch.inference_mode(False), torch.enable_grad():
        for warmup in _warmups:
            warmup(model)
