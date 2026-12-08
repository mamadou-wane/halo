"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
from collections.abc import Callable
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.modeling_flash_attention_utils as flash_utils
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from transformers.activations import ReLUSquaredActivation

from halo.env import env_flag
from halo.kernels.mamba2_ssd import (
    fused_grouped_gated_rmsnorm,
    fused_mamba2_chunk_scan,
    fused_nemotron_mamba2_path,
    grouped_gated_rmsnorm_fallback_reason,
    mamba2_chunk_scan_fallback_reason,
    uses_nemotron_mamba_kernels,
    warm_nemotron_mamba_kernels,
)
from halo.kernels.nemotron_relu2 import (
    fused_relu2,
    relu2_fallback_reason,
    uses_nemotron_relu2_kernel,
    warm_nemotron_relu2_kernels,
)
from halo.log import warn_once
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import in_backward_pass, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
# Per-step rank-uniform real packed token thresholds for ROI-ordered selective checkpoint skipping
# (full_attention -> linear_attention -> moe), calibrated for Lightning-scale models (<= 52 layers,
# hidden_size <= 2688) on >= 75 GiB GPUs so peak VRAM stays bounded inside 80 GB H100 headroom with zero
# allocator retries while denser steps, larger models, and smaller GPUs stay on full checkpointing.
_SELECTIVE_GC_ALL_LAYERS_MAX_TOKENS = 5632
_SELECTIVE_GC_PARTIAL_MOE_MAX_TOKENS = 6656
_SELECTIVE_GC_MAX_REAL_TOKENS = 8192
_SELECTIVE_GC_PARTIAL_MOE_NUM = 16
_SELECTIVE_GC_PARTIAL_MOE_DEN = 23
_SELECTIVE_GC_MAX_LAYERS = 52
_SELECTIVE_GC_MAX_HIDDEN_SIZE = 2688
_SELECTIVE_GC_MIN_CUDA_VRAM_BYTES = 75 * (1024**3)
# The upstream originals, read here before apply_nemotron_h_patches replaces them.
UPSTREAM_MAMBA2_CHUNK_SCAN = nemotron_modeling.mamba2_chunk_scan
UPSTREAM_MAMBA2_SPLIT_CONV1D_SCAN_COMBINED = nemotron_modeling.mamba2_split_conv1d_scan_combined
UPSTREAM_MAMBA2_MIXER_INIT = nemotron_modeling.NemotronHMamba2Mixer.__init__
UPSTREAM_MAMBA2_MIXER_FORWARD = nemotron_modeling.NemotronHMamba2Mixer.forward
UPSTREAM_RMSNORM_GATED_FORWARD = nemotron_modeling.NemotronHRMSNormGated.forward
UPSTREAM_RELU2_FORWARD = ReLUSquaredActivation.forward
UPSTREAM_ATTENTION_FORWARD = nemotron_modeling.NemotronHAttention.forward
UPSTREAM_MODEL_FORWARD = nemotron_modeling.NemotronHModel.forward
UPSTREAM_RADIO_LAYER_SCALE_INIT = radio_modeling.RadioLayerScale.__init__
# None on a PEFT release without it, which apply_nemotron_h_patches refuses.
UPSTREAM_PEFT_MAMBA_TARGET_CHECK = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
_warned_fallbacks: set[str] = set()
_logged_selective_gc: set[str] = set()
_selective_gc_config_enabled: bool = False
_selective_gc_max_tokens_reducer: Callable[[int, torch.device], int] | None = None
_POSIDS_VARLEN_MEMO_ATTR = "_halo_posids_varlen_kwargs"
_FLASH_ATTN_IMPLS = frozenset({"flash_attention_2", "flash_attention_3", "flash_attention_4"})


def uses_nemotron_selective_gc() -> bool:
    """Read per call so tests and A/Bs toggle selective checkpoint skipping without reinstalling patches."""
    return env_flag("HALO_NEMOTRON_SELECTIVE_GC", True)


def set_selective_gc_enabled(enabled: bool) -> None:
    """Arm or disarm config-gated selective GC; called rank-uniformly from the script lifecycle."""
    global _selective_gc_config_enabled
    _selective_gc_config_enabled = bool(enabled)


def set_selective_gc_max_tokens_reducer(reducer: Callable[[int, torch.device], int] | None) -> None:
    """Register the world MAX int64 reducer used to keep the per-step token tier rank-uniform across ranks."""
    global _selective_gc_max_tokens_reducer
    _selective_gc_max_tokens_reducer = reducer


def is_selective_gc_enabled() -> bool:
    """True when the row config armed selective GC and ``HALO_NEMOTRON_SELECTIVE_GC`` is enabled."""
    return _selective_gc_config_enabled and uses_nemotron_selective_gc()


def _resolve_rank_uniform_max_tokens(local_tokens: int, device: torch.device) -> int | None:
    """World MAX of ``local_tokens``. Single-rank runs use ``local_tokens`` directly; multi-rank runs call the
    registered collective reducer and fail safe (``None``, keeping full checkpointing) if none is registered."""
    if get_global_world_size() <= 1:
        return local_tokens
    reducer = _selective_gc_max_tokens_reducer
    if reducer is None:
        return None
    return int(reducer(local_tokens, device))


def _device_vram_ok_for_selective_gc(device: torch.device) -> bool:
    """True on non-CUDA devices (for CPU tests) or CUDA devices with at least ``_SELECTIVE_GC_MIN_CUDA_VRAM_BYTES``."""
    if device.type != "cuda":
        return True
    return torch.cuda.get_device_properties(device).total_memory >= _SELECTIVE_GC_MIN_CUDA_VRAM_BYTES


def _model_eligible_for_selective_gc(model: nn.Module, device: torch.device) -> bool:
    """True when model depth, hidden width, and device VRAM fit the calibrated selective-GC activation budget."""
    layers = getattr(model, "layers", None)
    if layers is None or len(layers) > _SELECTIVE_GC_MAX_LAYERS:
        return False
    hidden_size = getattr(getattr(model, "config", None), "hidden_size", None)
    if hidden_size is None or int(hidden_size) > _SELECTIVE_GC_MAX_HIDDEN_SIZE:
        return False
    return _device_vram_ok_for_selective_gc(device)


def _select_layers_to_skip_gc(
    layers, global_max_tokens: int
) -> tuple[str, int, list[nn.Module], tuple[int, int, int]]:
    """Select checkpointed layers to skip in ROI order (full_attention -> linear_attention -> moe) for
    ``global_max_tokens``:
      - <= 5,632: skip all attention, Mamba-2, and MoE layers (52/52 on Lightning)
      - <= 6,656: skip all attention, Mamba-2, and the tail 16/23 MoE layers (45/52 on Lightning)
      - <= 8,192: skip all attention and Mamba-2 layers, keeping every MoE layer checkpointed (29/52 on Lightning)
      -  > 8,192: keep full checkpointing on all layers (0 skipped)
    """
    if global_max_tokens > _SELECTIVE_GC_MAX_REAL_TOKENS:
        return "cap_fallback", _SELECTIVE_GC_MAX_REAL_TOKENS, [], (0, 0, 0)
    attn = [
        layer
        for layer in layers
        if getattr(layer, "block_type", None) == "full_attention" and getattr(layer, "gradient_checkpointing", False)
    ]
    mamba = [
        layer
        for layer in layers
        if getattr(layer, "block_type", None) == "linear_attention" and getattr(layer, "gradient_checkpointing", False)
    ]
    moe = [
        layer
        for layer in layers
        if getattr(layer, "block_type", None) == "moe" and getattr(layer, "gradient_checkpointing", False)
    ]
    if global_max_tokens <= _SELECTIVE_GC_ALL_LAYERS_MAX_TOKENS:
        skipped = attn + mamba + moe
        return "tier_all", _SELECTIVE_GC_ALL_LAYERS_MAX_TOKENS, skipped, (len(attn), len(mamba), len(moe))
    if global_max_tokens <= _SELECTIVE_GC_PARTIAL_MOE_MAX_TOKENS:
        n_moe = (len(moe) * _SELECTIVE_GC_PARTIAL_MOE_NUM) // _SELECTIVE_GC_PARTIAL_MOE_DEN
        moe_keep = moe[-n_moe:] if n_moe > 0 else []
        skipped = attn + mamba + moe_keep
        return (
            "tier_partial_moe",
            _SELECTIVE_GC_PARTIAL_MOE_MAX_TOKENS,
            skipped,
            (len(attn), len(mamba), len(moe_keep)),
        )
    skipped = attn + mamba
    return "tier_non_moe", _SELECTIVE_GC_MAX_REAL_TOKENS, skipped, (len(attn), len(mamba), 0)


try:
    from causal_conv1d.causal_conv1d_interface import (
        causal_conv1d_bwd_function as _CONV1D_BWD_FN,
    )
    from causal_conv1d.causal_conv1d_interface import (
        causal_conv1d_fwd_function as _CONV1D_FWD_FN,
    )
except ImportError:
    _CONV1D_FWD_FN = None
    _CONV1D_BWD_FN = None


def _log_kernel_fallback(scope: str, label: str, reason: str) -> None:
    if is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            f"{scope}:{reason}",
            "Nemotron-H %s fell back to eager: %s.",
            label,
            reason,
        )


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16."""
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        if uses_nemotron_mamba_kernels() and hidden_states.is_cuda:
            reason = (
                "fp32 scan uses eager grouped path"
                if hidden_states.dtype == torch.float32
                else mamba2_chunk_scan_fallback_reason(
                    hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, seq_idx
                )
            )
            if reason is None:
                effective_seq_idx = seq_idx
                if seq_idx is not None and (initial_states is not None or return_final_states):
                    if seq_idx.shape[1] > 1 and bool((seq_idx[:, 1:] != seq_idx[:, :-1]).any()):
                        raise ValueError(
                            "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                            "training rows, which take none."
                        )
                    effective_seq_idx = None
                return fused_mamba2_chunk_scan(
                    hidden_states,
                    dt,
                    A,
                    B,
                    C,
                    chunk_size,
                    D=D,
                    dt_bias=dt_bias,
                    initial_states=initial_states,
                    dt_softplus=dt_softplus,
                    dt_limit=dt_limit,
                    return_final_states=return_final_states,
                    seq_idx=effective_seq_idx,
                )
            _log_kernel_fallback("mamba2_chunk_scan", "Mamba-2 chunk scan", reason)
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


@functools.wraps(UPSTREAM_RMSNORM_GATED_FORWARD)
def _patched_rmsnorm_gated_forward(self, hidden_states, gate=None):
    if uses_nemotron_mamba_kernels() and hidden_states.is_cuda:
        reason = grouped_gated_rmsnorm_fallback_reason(hidden_states, gate, self.weight, self.group_size)
        if reason is None:
            return fused_grouped_gated_rmsnorm(
                hidden_states, gate, self.weight, self.group_size, self.variance_epsilon
            )
        _log_kernel_fallback("rmsnorm_gated", "NemotronHRMSNormGated", reason)
    return UPSTREAM_RMSNORM_GATED_FORWARD(self, hidden_states, gate=gate)


@functools.wraps(UPSTREAM_RELU2_FORWARD)
def _patched_relu2_forward(self, input):
    if uses_nemotron_relu2_kernel() and input.is_cuda:
        reason = relu2_fallback_reason(input)
        if reason is None:
            return fused_relu2(input)
        _log_kernel_fallback("relu2", "ReLUSquaredActivation", reason)
    return UPSTREAM_RELU2_FORWARD(self, input)


def _memoized_packed_varlen_kwargs(
    position_ids: torch.Tensor, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    """Derive ``(cu_seq_lens_q, cu_seq_lens_k, max_length_q, max_length_k)`` once per packed ``position_ids`` tensor
    across all Nemotron-H attention layers and their checkpoint recomputes, avoiding repeated ``_is_packed_sequence``
    and ``nonzero`` CUDA stream syncs."""
    if position_ids.is_inference():
        if not flash_utils._is_packed_sequence(position_ids, batch_size):
            return None
        (cu_q, cu_k), (mq, mk) = flash_utils.prepare_fa_kwargs_from_position_ids(position_ids)
        mq_i = int(mq) if torch.is_tensor(mq) else mq
        mk_i = mq_i if mk is mq else (int(mk) if torch.is_tensor(mk) else mk)
        return (cu_q, cu_k, mq_i, mk_i)
    key = (position_ids._version, batch_size)
    memo = getattr(position_ids, _POSIDS_VARLEN_MEMO_ATTR, None)
    if memo is None or memo[0] != key:
        if flash_utils._is_packed_sequence(position_ids, batch_size):
            (cu_q, cu_k), (mq, mk) = flash_utils.prepare_fa_kwargs_from_position_ids(position_ids)
            mq_i = int(mq) if torch.is_tensor(mq) else mq
            mk_i = mq_i if mk is mq else (int(mk) if torch.is_tensor(mk) else mk)
            val = (cu_q, cu_k, mq_i, mk_i)
        else:
            val = None
        memo = (key, val)
        setattr(position_ids, _POSIDS_VARLEN_MEMO_ATTR, memo)
    return memo[1]


@functools.wraps(UPSTREAM_ATTENTION_FORWARD)
def _patched_attention_forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
    attn_impl = getattr(self.config, "_attn_implementation", None)
    if (
        attention_mask is None
        and cache is None
        and kwargs.get("cu_seq_lens_q") is None
        and attn_impl in _FLASH_ATTN_IMPLS
        and hidden_states.is_cuda
    ):
        position_ids = kwargs.get("position_ids")
        if position_ids is not None and position_ids.is_cuda:
            varlen = _memoized_packed_varlen_kwargs(position_ids, hidden_states.shape[0])
            if varlen is not None:
                cu_q, cu_k, mq_i, mk_i = varlen
                kwargs = {
                    **kwargs,
                    "cu_seq_lens_q": cu_q,
                    "cu_seq_lens_k": cu_k,
                    "max_length_q": mq_i,
                    "max_length_k": mk_i,
                }
    return UPSTREAM_ATTENTION_FORWARD(
        self,
        hidden_states,
        attention_mask=attention_mask,
        cache=cache,
        **kwargs,
    )


def _warm_nemotron_h_model(model: nn.Module) -> None:
    """Precompile Mamba-2 SSD, grouped gated RMSNorm, and ReLU^2 kernels for every distinct CUDA geometry on ``model``."""
    if not torch.cuda.is_available():
        return
    if uses_nemotron_relu2_kernel():
        relu2_seen: set[tuple[torch.device, torch.dtype]] = set()
        for module in model.modules():
            if not isinstance(module, nemotron_modeling.NemotronHMLP):
                continue
            param = next(module.parameters(), None)
            if param is None or not param.is_cuda:
                continue
            dtype = torch.bfloat16 if param.dtype == torch.float32 else param.dtype
            key = (param.device, dtype)
            if key not in relu2_seen:
                relu2_seen.add(key)
                warm_nemotron_relu2_kernels(param.device, dtype)
    if not uses_nemotron_mamba_kernels():
        return
    seen: set[tuple] = set()
    for module in model.modules():
        if not isinstance(module, nemotron_modeling.NemotronHMamba2Mixer):
            continue
        if not module.D.is_cuda:
            continue
        in_param = next(module.in_proj.parameters(), module.D)
        if in_param.dtype == torch.float32:
            # fp32_non_ep_params trains under bf16 autocast (fused scan + norm); pure fp32 only fuses norm.
            warm_targets = ((torch.bfloat16, True), (torch.float32, False))
        else:
            warm_targets = ((in_param.dtype, True),)
        for act_dtype, include_scan in warm_targets:
            if act_dtype not in (torch.bfloat16, torch.float16, torch.float32):
                continue
            key = (
                module.D.device,
                act_dtype,
                include_scan,
                module.D.dtype,
                module.dt_bias.dtype,
                module.norm.weight.dtype,
                module.num_heads,
                module.head_dim,
                module.n_groups,
                module.ssm_state_size,
                module.chunk_size,
                module.norm.group_size,
            )
            if key in seen:
                continue
            seen.add(key)
            warm_nemotron_mamba_kernels(
                device=module.D.device,
                dtype=act_dtype,
                num_heads=module.num_heads,
                head_dim=module.head_dim,
                n_groups=module.n_groups,
                state_size=module.ssm_state_size,
                chunk_size=module.chunk_size,
                group_size=module.norm.group_size,
                d_dtype=module.D.dtype,
                bias_dtype=module.dt_bias.dtype,
                norm_weight_dtype=module.norm.weight.dtype,
                include_scan=include_scan,
            )


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _can_use_fused_mamba_mixer_path(
    mixer,
    hidden_states: torch.Tensor,
    cache,
    attention_mask: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    kwargs: dict,
) -> bool:
    if (
        _CONV1D_FWD_FN is None
        or _CONV1D_BWD_FN is None
        or nemotron_modeling.mamba2_chunk_scan is not _document_chunk_scan
        or not uses_nemotron_mamba_kernels()
        or not hidden_states.is_cuda
        or cache is not None
        or attention_mask is not None
        or kwargs.get("initial_states") is not None
        or kwargs.get("return_final_states")
        or getattr(mixer, "activation", None) not in ("silu", "swish")
        or _has_module_hooks(mixer.conv1d)
        or type(mixer.norm) is not nemotron_modeling.NemotronHRMSNormGated
        or _has_module_hooks(mixer.norm)
    ):
        return False
    proj_dtype = (
        torch.get_autocast_dtype(hidden_states.device.type)
        if torch.is_autocast_enabled(hidden_states.device.type)
        else hidden_states.dtype
    )
    if proj_dtype not in (torch.bfloat16, torch.float16):
        return False
    conv_w = mixer.conv1d.weight
    if (
        not conv_w.is_cuda
        or conv_w.ndim != 3
        or conv_w.shape[1] != 1
        or conv_w.shape[2] not in (2, 3, 4)
        or conv_w.shape[0] != mixer.conv_dim
    ):
        return False
    if mixer.conv1d.bias is not None and (
        not mixer.conv1d.bias.is_cuda or mixer.conv1d.bias.shape != (mixer.conv_dim,)
    ):
        return False
    norm_w = mixer.norm.weight
    if (
        (type(norm_w) is not torch.Tensor and type(norm_w) is not torch.nn.Parameter)
        or not norm_w.is_cuda
        or norm_w.device != hidden_states.device
        or mixer.norm.group_size <= 0
        or mixer.norm.group_size > 4096
        or mixer.intermediate_size != norm_w.numel()
        or mixer.intermediate_size % mixer.norm.group_size != 0
    ):
        return False
    B, S, _ = hidden_states.shape
    if (
        B * S == 0
        or mixer.num_heads <= 0
        or mixer.head_dim <= 0
        or mixer.n_groups <= 0
        or mixer.ssm_state_size <= 0
        or mixer.num_heads % mixer.n_groups != 0
        or mixer.chunk_size <= 0
        or (mixer.chunk_size & (mixer.chunk_size - 1)) != 0
        or mixer.chunk_size > 256
    ):
        return False
    if not (mixer.A_log.is_cuda and mixer.D.is_cuda and mixer.dt_bias.is_cuda):
        return False
    return not (seq_idx is not None and (not seq_idx.is_cuda or seq_idx.shape != (B, S)))


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        seq_idx = kwargs.get("seq_idx")
        if _can_use_fused_mamba_mixer_path(self, hidden_states, cache, attention_mask, seq_idx, kwargs):
            projected_states = self.in_proj(hidden_states)
            A = -torch.exp(self.A_log.float())
            with torch.autocast(hidden_states.device.type, enabled=False):
                scan_output = fused_nemotron_mamba2_path(
                    projected_states,
                    self.conv1d.weight.squeeze(1),
                    self.conv1d.bias,
                    self.dt_bias,
                    A,
                    self.D,
                    self.norm.weight,
                    seq_idx,
                    intermediate_size=self.intermediate_size,
                    conv_dim=self.conv_dim,
                    num_heads=self.num_heads,
                    head_dim=self.head_dim,
                    n_groups=self.n_groups,
                    state_size=self.ssm_state_size,
                    chunk_size=self.chunk_size,
                    dt_limit=self.time_step_limit,
                    norm_group_size=self.norm.group_size,
                    norm_eps=self.norm.variance_epsilon,
                    conv_fwd_fn=_CONV1D_FWD_FN,
                    conv_bwd_fn=_CONV1D_BWD_FN,
                )
            return self.out_proj(scan_output)
        return original_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _patched_model_forward(
    self,
    input_ids=None,
    inputs_embeds=None,
    position_ids=None,
    cache=None,
    use_cache=None,
    attention_mask=None,
    **kwargs,
):
    skipped_layers: list[nn.Module] = []
    effective_use_cache = getattr(self.config, "use_cache", False) if use_cache is None else use_cache
    if (
        is_selective_gc_enabled()
        and self.training
        and torch.is_grad_enabled()
        and not in_backward_pass()
        and cache is None
        and kwargs.get("past_key_values") is None
        and not effective_use_cache
    ):
        total_gc_layers = sum(1 for layer in self.layers if getattr(layer, "gradient_checkpointing", False))
        if total_gc_layers > 0:
            token_source = input_ids if input_ids is not None else inputs_embeds
            if token_source is not None and token_source.ndim >= 2:
                local_tokens = int(token_source.shape[0] * token_source.shape[1])
                seq_idx = kwargs.get("seq_idx")
                cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
                is_packed = torch.is_tensor(seq_idx) or (torch.is_tensor(cu_seq_lens_q) and cu_seq_lens_q.numel() > 2)
                eligible = is_packed and _model_eligible_for_selective_gc(self, token_source.device)
                # Encode ineligible/non-packed ranks above the cap before the collective so every rank stays in lockstep.
                effective_tokens = local_tokens if eligible else _SELECTIVE_GC_MAX_REAL_TOKENS + 1
                global_max_tokens = _resolve_rank_uniform_max_tokens(effective_tokens, token_source.device)
                if global_max_tokens is not None:
                    tier, cap, skipped_layers, (n_attn, n_mamba, n_moe) = _select_layers_to_skip_gc(
                        self.layers, global_max_tokens
                    )
                    if skipped_layers:
                        if is_global_main_process() and tier not in _logged_selective_gc:
                            _logged_selective_gc.add(tier)
                            logger.info(
                                "Nemotron-H selective GC enabled (%s, packed offline GRPO, max_tokens=%d <= %d): "
                                "skipping recompute on %d/%d checkpointed layers (attn=%d, mamba=%d, moe=%d)",
                                tier,
                                global_max_tokens,
                                cap,
                                len(skipped_layers),
                                total_gc_layers,
                                n_attn,
                                n_mamba,
                                n_moe,
                            )
                    elif is_global_main_process() and "cap_fallback" not in _logged_selective_gc:
                        _logged_selective_gc.add("cap_fallback")
                        logger.info(
                            "Nemotron-H selective GC kept full checkpointing (max_tokens=%d > %d)",
                            global_max_tokens,
                            _SELECTIVE_GC_MAX_REAL_TOKENS,
                        )
    if not skipped_layers:
        return UPSTREAM_MODEL_FORWARD(
            self,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            attention_mask=attention_mask,
            **kwargs,
        )
    for layer in skipped_layers:
        layer.gradient_checkpointing = False
    try:
        return UPSTREAM_MODEL_FORWARD(
            self,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            attention_mask=attention_mask,
            **kwargs,
        )
    finally:
        for layer in skipped_layers:
            layer.gradient_checkpointing = True


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(ReLUSquaredActivation.forward, ("self", "input"), patch)
    verify_upstream_parameters(
        nemotron_modeling.NemotronHAttention.forward,
        ("self", "hidden_states", "attention_mask", "cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHModel.forward,
        ("self", "input_ids", "inputs_embeds", "position_ids", "cache", "use_cache", "attention_mask", "kwargs"),
        patch,
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    patch_layer_forward(nemotron_modeling.NemotronHRMSNormGated, _patched_rmsnorm_gated_forward)
    patch_layer_forward(ReLUSquaredActivation, _patched_relu2_forward)
    patch_layer_forward(nemotron_modeling.NemotronHAttention, _patched_attention_forward)
    patch_layer_forward(nemotron_modeling.NemotronHModel, _patched_model_forward)
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    register_kernel_warmup(_warm_nemotron_h_model)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan (Triton SSD on CUDA, per-group/document fallback), grouped gated "
            "RMSNorm, fused ReLU^2, packed varlen memoization, tiered selective GC, time-step limit, Radio's lambda1, "
            "and PEFT's Mamba target check to admit out_proj"
        )
