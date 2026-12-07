"""Gradient sync for EP MoE layers: post-accumulate hooks on the FSDP-ignored router and replicated params. Expert
grads take no hook; their divide and cross-replica sum run once per optimizer step in the trainer's post-backward
sweep, which every rank enters."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence

import torch
import torch.distributed as dist
from accelerate.state import GradientState

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.grad_reduce import reduce_grad, reduce_grads_bucketed
from halo.env import env_flag
from halo.models.gradient_checkpointing import active_recompute_scope


def should_sync_gradients() -> bool:
    """True on the final accumulation step; also True when GradientState is uninitialized (no Accelerator)."""
    return GradientState().sync_gradients


def uses_bucketed_ep_grad_sync() -> bool:
    """Read per call so tests and A/Bs toggle bucketed EP replicated-param sync without reinstalling hooks."""
    return env_flag("HALO_EP_BUCKETED_GRAD_SYNC", True)


class _EPGradBucketCoordinator:
    """Collects EP replicated-param grads across MoE layers in one backward pass and flushes them together through
    :func:`reduce_grads_bucketed` once every registered param of the pass has accumulated."""

    def __init__(self, *, divisor: int, group: dist.ProcessGroup | None, fp32: bool) -> None:
        self.divisor = divisor
        self.group = group
        self.fp32 = fp32
        self.expected: dict[int, int] = {}
        self.pending: dict[int, torch.Tensor] = {}
        self._streams: set[torch.cuda.Stream] = set()
        self.defer_callback: bool = False
        self._callback_queued: bool = False

    def register_params(self, params: Sequence[torch.nn.Parameter], *, is_reentrant_pass1: bool) -> None:
        """Record trainable hooked params entering forward pass 1 in deterministic layer order (idempotent across
        recomputes and gradient-accumulation micro-batches)."""
        if is_reentrant_pass1:
            self.defer_callback = True
        for param in params:
            pid = id(param)
            if pid not in self.expected:
                self.expected[pid] = len(self.expected)

    def on_grad(self, param: torch.nn.Parameter) -> None:
        pid = id(param)
        if not uses_bucketed_ep_grad_sync() or pid not in self.expected:
            reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=self.divisor, group=self.group, fp32=self.fp32)
            return
        grad = param.grad
        if grad is not None and grad.is_cuda:
            self._streams.add(torch.cuda.current_stream(grad.device))
        self.pending[pid] = grad
        if len(self.pending) >= len(self.expected):
            self.flush()
            return
        # Outside reentrant checkpointing (where queue_callback fires per block), queue an end-of-backward safety
        # flush so even a partial or detached backward never leaves pending grads unreduced.
        if not self.defer_callback and not self._callback_queued:
            self._callback_queued = True
            torch.autograd.Variable._execution_engine.queue_callback(self._callback_flush)

    def _callback_flush(self) -> None:
        self._callback_queued = False
        if self.pending:
            self.flush()

    def flush(self) -> None:
        streams = list(self._streams)
        self._streams.clear()
        if not self.pending:
            self.expected.clear()
            self.defer_callback = False
            self._callback_queued = False
            return
        ordered = [
            self.pending[pid] for pid, _ in sorted(self.expected.items(), key=lambda kv: kv[1]) if pid in self.pending
        ]
        self.pending.clear()
        self.expected.clear()
        self.defer_callback = False
        self._callback_queued = False

        def _reduce() -> None:
            if len(ordered) == 1:
                reduce_grad(ordered[0], op=dist.ReduceOp.SUM, divisor=self.divisor, group=self.group, fp32=self.fp32)
            else:
                reduce_grads_bucketed(
                    ordered, op=dist.ReduceOp.SUM, divisor=self.divisor, group=self.group, fp32=self.fp32
                )

        dev = ordered[0].device
        if dev.type == "cuda":
            dst = torch.cuda.default_stream(dev)
            for stream in streams:
                if stream != dst:
                    dst.wait_stream(stream)
            with torch.cuda.stream(dst):
                _reduce()
        else:
            _reduce()


_bucket_coordinators: weakref.WeakKeyDictionary[EPConfig, _EPGradBucketCoordinator] = weakref.WeakKeyDictionary()


def _coordinator_for(ep_config: EPConfig) -> _EPGradBucketCoordinator | None:
    try:
        coord = _bucket_coordinators.get(ep_config)
    except TypeError:
        return None
    if coord is None:
        coord = _EPGradBucketCoordinator(
            divisor=ep_config.stage_world_size,
            group=ep_config.dp_scope_group,
            fp32=ep_config.fp32_grad_reduce,
        )
        _bucket_coordinators[ep_config] = coord
    return coord


def build_dp_average_grad_hook(ep_config: EPConfig) -> Callable[[torch.Tensor], None]:
    """Router-param hook: ``all_reduce(SUM)`` over the DP-scope group (under PP this stage's rank block),
    divided by its size ``stage_world_size``. When layers register their trainable replicated params during forward
    and ``HALO_EP_BUCKETED_GRAD_SYNC`` is on, hooks coalesce across layers into pipelined buckets."""
    divisor, group, fp32 = ep_config.stage_world_size, ep_config.dp_scope_group, ep_config.fp32_grad_reduce
    coord = _coordinator_for(ep_config)

    def router_grad_hook(param):
        if param.grad is not None and should_sync_gradients():
            if coord is not None:
                coord.on_grad(param)
            else:
                reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)

    return router_grad_hook


class EPGradSyncMixin:
    """The layer's grad-sync hooks, mixed into :class:`EPMoELayerBase`."""

    ep_config: EPConfig
    _grad_sync_hooks: list
    _hooked_dp_averaged_params: list

    def reattach_dp_average_grad_hooks(self) -> int:
        """Hook the trainable router/replicated params again for PEFT ``modules_to_save``, which trains a copy the
        construction hooks never saw; returns how many."""
        return self._hook_dp_averaged_params()

    def synced_trainable_param_ids(self) -> set:
        """Ids of the trainable params this layer keeps DP/EP-consistent: all under the FSDP-sharded or deferred sweep,
        else the experts and adapters (the sweep's divide), router and replicated submodules (the router hook)."""
        trainable = {id(p) for p in self.parameters() if p.requires_grad}
        if not self.ep_config.uses_backward_grad_hooks:
            return trainable
        ids = {id(p) for _n, p in self.expert_named_params() if p.requires_grad}
        ids |= {id(p) for _n, p in self._dp_averaged_named_params() if p.requires_grad}
        return ids

    def _install_gradient_sync_hooks(self) -> None:
        self._hook_dp_averaged_params()

    def _hook_dp_averaged_params(self) -> int:
        # FSDP reduce-scatters fully replicated experts (ep_group_size==1, not pure ETP), and the deferred
        # sweep owns every cross-replica topology and PP rank block: a hook would double-sync or race it.
        if not (self.ep_config.uses_backward_grad_hooks and self.ep_config.has_grad_sync_peers):
            return 0
        dp_hook = build_dp_average_grad_hook(self.ep_config)
        trainable = [param for _, param in self._dp_averaged_named_params() if param.requires_grad]
        hooked = getattr(self, "_hooked_dp_averaged_params", None)
        if hooked is None:
            hooked = self._hooked_dp_averaged_params = []
        seen = {id(p) for p in hooked}
        for param in trainable:
            self._grad_sync_hooks.append(param.register_post_accumulate_grad_hook(dp_hook))
            if id(param) not in seen:
                hooked.append(param)
                seen.add(id(param))
        return len(trainable)

    def _register_dp_average_grad_bucket(self) -> None:
        """Register this layer's active hooked replicated params with the model's bucket coordinator on forward."""
        hooked = getattr(self, "_hooked_dp_averaged_params", None)
        if not hooked or not uses_bucketed_ep_grad_sync():
            return
        if not (self.ep_config.uses_backward_grad_hooks and self.ep_config.has_grad_sync_peers):
            return
        grad_on = torch.is_grad_enabled()
        scope = active_recompute_scope()
        is_reentrant_pass1 = (not grad_on) and (scope is not None and scope.grad_enabled)
        if not (grad_on or is_reentrant_pass1):
            return
        active = [param for param in hooked if param.requires_grad]
        if not active:
            return
        coord = _coordinator_for(self.ep_config)
        if coord is not None:
            coord.register_params(active, is_reentrant_pass1=is_reentrant_pass1)

    def _dp_averaged_named_params(self) -> list:
        """What the router hook DP-averages: the live router, ``modules_to_save`` copy included, and replicas."""
        router = self._live_router_module()
        router_params = list(router.named_parameters()) if router is not None else []
        return router_params + self.replicated_named_params()
