"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on Halo's relative-bias and sink kernel
(:mod:`halo.kernels.relative_attention`), the relative logits read at their compact key-aligned ``[batch, heads, q_len,
rel_extent]`` size, and causality, the sliding window, padding and packed documents in one row mask per forward. A
KV-cache decode step runs the eager attention."""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.relative_attention import RowMask, build_row_mask, relative_sink_attention

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_ROW_MASKS_ATTR = "_inkling2_relative_flex_row_masks"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)


class _WarmupCall(NamedTuple):
    """One attention signature: the kernels compile once per heads, KV heads, head dim and extent at the run dtype."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def clear_row_masks(position_ids: torch.Tensor) -> None:
    """Drop cached per-forward row masks on ``position_ids`` so the next forward rebuilds them."""
    if hasattr(position_ids, _ROW_MASKS_ATTR):
        delattr(position_ids, _ROW_MASKS_ATTR)


def _row_mask(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int
) -> RowMask:
    """The row mask of one window, built once per forward. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row
    every batch row shares."""
    cache = getattr(position_ids, _ROW_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _ROW_MASKS_ATTR, cache)
    key = (window, batch)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]
    mask = build_row_mask(position_ids, window, padding_mask, batch)
    cache[key] = (padding_mask, mask)
    return mask


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact key-aligned
    ``[B, H, Q, rel_extent]`` logits (entry ``u`` biases the key ``rel_extent - 1 - u`` back), ``sinks`` ``[B, H, Q,
    1]``, ``attention_mask`` the 2D padding mask or None. Returns ``[B, Q, H, D]``.

    No ``[q_len, kv_len]`` bias, score or mask plane is built. The sink column, logit ``sink`` and value zero, takes
    the share ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    mask = _row_mask(position_ids, attention_mask, sliding_window, batch)
    output = relative_sink_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        position_bias.transpose(1, 2),
        sinks.squeeze(-1).transpose(1, 2),
        mask,
        scaling,
        is_full=sliding_window is None,
    )
    return output, None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on Halo's "
            "relative-bias attention kernel."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the kernels once per attention signature of the model, the forward of a no-grad and of a recorded call
    and both backward kernels, so no rank compiles one mid-run. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.extent, 128)
        # Warm both SM10 tile tiers (unified sliding/short + full >=4096) with zero mid-step compilation.
        warm_specs = [(2 * span + 3, call.extent)]
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10 and dtype != torch.float32:
            warm_specs = [(2 * span + 3, call.extent), (4096, None)]
        for seq, win in warm_specs:
            half = min(span, seq // 2)
            position_ids = torch.cat([torch.arange(half), torch.arange(seq - half)]).to(device).unsqueeze(0)

            for records_grad in (False, True):

                def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                    return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

                out, _ = inkling2_relative_flex_attention(
                    None,
                    zeros(1, seq, call.heads, call.head_dim).transpose(1, 2),
                    zeros(1, seq, call.kv_heads, call.head_dim).transpose(1, 2),
                    zeros(1, seq, call.kv_heads, call.head_dim).transpose(1, 2),
                    None,
                    call.scaling,
                    sliding_window=win,
                    position_bias=zeros(1, seq, call.heads, call.extent).transpose(1, 2),
                    sinks=zeros(1, seq, call.heads).transpose(1, 2).unsqueeze(-1),
                    position_ids=position_ids,
                )
                if records_grad:
                    out.sum().backward()
    logger.info(f"Compiled the {INKLING2_RELATIVE_FLEX} kernels of {len(calls)} call(s) (forward and backward)")
