"""``inkling2_relative_flex`` off CUDA, where the kernel's dense form runs: its row mask against the dense mask it
stands for, its logits against the eager path on padded and packed rows, KV-cache decoding, the warm-up's selection of
models, the family's short convolutions on packed rows, and the resolver's choice of the kernel."""

from __future__ import annotations

import contextlib
from unittest import mock

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling

from halo.kernels.relative_attention import relative_sink_attention
from halo.model_loading.parallel import whole_model
from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention import selection
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.attention.selection import _TOOLKIT_ATTENTION_REGISTRARS, resolve_attn_implementation
from halo.models.families.inkling2 import UPSTREAM_GET_RELATIVE_DISTANCE, apply_inkling2_patches
from halo.models.moe.family_specs import MOE_FAMILY_SPECS, find_moe_family_spec
from tests.common.composite_rows import composite_model_and_rows
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4


@pytest.fixture(autouse=True)
def patched_family():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


# Inkling 2, and Inkling-2-Mini, whose looped layers call the kernel once per pass.
FAMILIES = ("inkling2_text", "inkling2_loop_text")


def _model(dtype: torch.dtype = torch.float32, family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(dtype)


def _ids(model, *shape, seed: int = 1) -> torch.Tensor:
    return torch.randint(3, model.config.vocab_size, shape, generator=torch.Generator().manual_seed(seed))


def _packed_positions(documents=DOCUMENTS) -> torch.Tensor:
    return torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)


@contextlib.contextmanager
def counted_calls(calls: list):
    """``calls`` receives the ``(batch, queries)`` of each kernel call."""

    def counting(query, *args, **kwargs):
        calls.append(tuple(query.shape[:2]))
        return relative_sink_attention(query, *args, **kwargs)

    with mock.patch.object(kernel, "relative_sink_attention", counting):
        yield


def _logits(model, attn_implementation: str, input_ids, **kwargs) -> torch.Tensor:
    model.config._attn_implementation = attn_implementation
    with torch.no_grad():
        return model(input_ids=input_ids, use_cache=False, **kwargs).logits


def _gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).abs().max() / b.abs().max()).item()


def _dense_reference(position_ids, padding_mask, window, batch, length) -> torch.Tensor:
    """``[batch, q_len, kv_len]``, written over the document index of each token as the eager mask reads it."""
    documents = (position_ids.expand(batch, -1) == 0).cumsum(dim=-1)
    index = torch.arange(length)
    keep = (index[:, None] >= index[None, :]) & (documents[:, :, None] == documents[:, None, :])
    if window is not None:
        keep = keep & (index[:, None] - index[None, :] < window)
    if padding_mask is not None:
        keep = keep & padding_mask.bool()[:, None, :]
    return keep


def _left_padded(batch: int, length: int) -> torch.Tensor:
    mask = torch.ones(batch, length, dtype=torch.long)
    mask[-1, :37] = 0
    return mask


def _right_padded(batch: int, length: int) -> torch.Tensor:
    mask = torch.ones(batch, length, dtype=torch.long)
    mask[0, -150:] = 0
    return mask


# Past several of the kernels' tiles.
_MASK_LENGTH = 520
_MASK_CASES = {
    "one document": (torch.arange(_MASK_LENGTH).unsqueeze(0), None, None, 1),
    "window": (torch.arange(_MASK_LENGTH).unsqueeze(0), None, 300, 1),
    "packed row": (_packed_positions((260, 219, 41)), None, None, 1),
    "packed row, window": (_packed_positions((260, 219, 41)), None, 300, 1),
    "left padding": (torch.arange(_MASK_LENGTH).unsqueeze(0), _left_padded(2, _MASK_LENGTH), None, 2),
    "right padding, window": (torch.arange(_MASK_LENGTH).unsqueeze(0), _right_padded(2, _MASK_LENGTH), 300, 2),
}


@pytest.mark.parametrize("case", list(_MASK_CASES))
def test_the_row_mask_is_the_dense_mask_of_the_documents_window_and_padding(case):
    position_ids, padding_mask, window, batch = _MASK_CASES[case]
    reference = _dense_reference(position_ids, padding_mask, window, batch, _MASK_LENGTH)
    mask = kernel._row_mask(position_ids, padding_mask, window, batch)
    index = torch.arange(_MASK_LENGTH)
    keep = (index[None, None, :] <= index[None, :, None]) & (index[None, None, :] >= mask.first[:, :, None])
    assert torch.equal(keep & mask.valid.bool()[:, None, :], reference)
    assert (mask.first.diff(dim=-1) >= 0).all(), "the kernels' tile ranges need first keys that never decrease"
    pad_free = torch.ones(batch, dtype=torch.bool) if padding_mask is None else padding_mask.bool().all(dim=-1)
    assert torch.equal(mask.pad_free, pad_free.to(torch.int32))


def test_one_forward_builds_each_row_mask_once():
    position_ids = _packed_positions()
    first = kernel._row_mask(position_ids, None, 16, 1)
    assert kernel._row_mask(position_ids, None, 16, 1) is first
    assert kernel._row_mask(position_ids, None, None, 1) is not first


def test_a_padded_batch_matches_eager():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    eager = _logits(model, "eager", input_ids, attention_mask=attention_mask)
    calls: list = []
    with counted_calls(calls):
        logits = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, attention_mask=attention_mask)
    assert calls == [(2, LENGTH)] * model.config.num_hidden_layers, "one call per layer, every row at once"
    real = attention_mask.bool()
    assert _gap(logits[real], eager[real]) < TOLERANCE


def test_an_uncached_forward_builds_no_dense_relative_distance():
    """transformers 5.24 builds two int64 ``[q_len, kv_len]`` distance matrices per forward, of which the kernel reads
    the shape alone: every layer gets a zero-stride view."""
    bias_cls = inkling2_modeling.Inkling2RelativePositionBias
    patched, seen = bias_cls.forward, []

    def recording(self, hidden_states, relative_distance, position_ids):
        seen.append(relative_distance)
        return patched(self, hidden_states, relative_distance, position_ids)

    model = _model()
    with mock.patch.object(bias_cls, "forward", recording):
        _logits(model, INKLING2_RELATIVE_FLEX, _ids(model, 1, LENGTH))
    assert len(seen) == model.config.num_hidden_layers
    assert all(d.shape == (LENGTH, LENGTH) and d.untyped_storage().nbytes() == d.element_size() for d in seen)


def test_the_eager_bias_rebuilds_the_distances_upstream_builds():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    patched = _logits(model, "eager", input_ids)
    with mock.patch.object(inkling2_modeling, "get_relative_distance", UPSTREAM_GET_RELATIVE_DISTANCE):
        upstream = _logits(model, "eager", input_ids)
    torch.testing.assert_close(patched, upstream, rtol=0, atol=0)


def test_an_image_row_runs_its_vision_tower_on_the_eager_attention():
    """The composite's vision config takes the kernel's name with the text config, and its attention passes no
    relative bias or sinks."""
    torch.manual_seed(0)
    model, image_row, _ = composite_model_and_rows("inkling2")
    model.eval()
    row = {key: value for key, value in image_row.items() if key != "labels"}
    input_ids = row.pop("input_ids")
    eager = _logits(model, "eager", input_ids, **row)
    assert model.config.vision_config._attn_implementation == "eager"
    calls: list = []
    with counted_calls(calls):
        logits = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, **row)
    assert model.config.vision_config._attn_implementation == INKLING2_RELATIVE_FLEX
    assert len(calls) == model.config.text_config.num_hidden_layers, "the text layers alone reach the kernel"
    assert _gap(logits, eager) < TOLERANCE


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("attn_implementation", ["eager", INKLING2_RELATIVE_FLEX])
def test_a_packed_row_scores_each_document_as_that_document_alone(attn_implementation, family):
    """On eager the attention reads the documents off its own mask, so the row isolates through the convolution
    patches alone."""
    model = _model(family=family)
    input_ids = _ids(model, 1, sum(DOCUMENTS), seed=2)
    packed = _logits(model, attn_implementation, input_ids, position_ids=_packed_positions())
    alone = torch.cat(
        [_logits(model, attn_implementation, document) for document in input_ids.split(DOCUMENTS, dim=1)], dim=1
    )
    crossed = _logits(model, attn_implementation, input_ids)
    assert _gap(packed, alone) < TOLERANCE
    assert _gap(crossed, alone) > 100 * TOLERANCE, "premise: the row read as one document differs"


@pytest.mark.parametrize("family", FAMILIES)
def test_packed_gradients_are_the_documents_alone_on_eager(family):
    """The convolution patches carry the gradient of each document to its own tokens only."""
    model = _model(family=family)
    model.config._attn_implementation = "eager"
    input_ids = _ids(model, 1, sum(DOCUMENTS), seed=2)

    def gradients(ids, **kwargs) -> dict[str, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        model(input_ids=ids, use_cache=False, **kwargs).logits.float().square().mean(-1).sum().backward()
        return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    packed = gradients(input_ids, position_ids=_packed_positions())
    alone: dict[str, torch.Tensor] = {}
    for document in input_ids.split(DOCUMENTS, dim=1):
        for name, grad in gradients(document).items():
            alone[name] = alone.get(name, 0) + grad
    assert packed.keys() == alone.keys()
    for name, grad in alone.items():
        gap = ((packed[name] - grad).abs().max() / grad.abs().max().clamp(min=1e-6)).item()
        assert gap < TOLERANCE, f"{name}: {gap:.2e}"


@pytest.mark.parametrize("attn_implementation", ["eager", INKLING2_RELATIVE_FLEX])
def test_a_batch_whose_rows_restart_is_refused(attn_implementation):
    """The kernel isolates each row's documents, the short convolutions those of one ``[1, N]`` row only."""
    model = _model()
    input_ids = _ids(model, 2, sum(DOCUMENTS))
    with pytest.raises(ValueError, match=r"position_ids of shape \(2, 64\) restart inside a row"):
        _logits(model, attn_implementation, input_ids, position_ids=_packed_positions().expand(2, -1).contiguous())


def test_a_batch_with_one_document_per_row_runs_with_per_row_positions():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    position_ids = torch.arange(LENGTH).unsqueeze(0).expand(2, -1).contiguous()
    with_positions = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, position_ids=position_ids)
    without = _logits(model, INKLING2_RELATIVE_FLEX, input_ids)
    assert torch.equal(with_positions, without)


def test_generation_decodes_on_the_eager_attention():
    """The prefill is a full-sequence forward on the kernel; each decode step has one query over the cached keys."""
    model = _model().eval()
    input_ids = _ids(model, 2, 30)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :5] = 0
    new_tokens = 8

    def generate(attn_implementation: str) -> torch.Tensor:
        model.config._attn_implementation = attn_implementation
        return model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
            pad_token_id=0,
        )

    eager = generate("eager")
    calls: list = []
    with counted_calls(calls):
        generated = generate(INKLING2_RELATIVE_FLEX)
    assert generated.shape == (2, 30 + new_tokens)
    assert torch.equal(generated, eager)
    assert calls == [(2, 30)] * model.config.num_hidden_layers, "the prefill alone runs the kernel"


def test_the_warmup_skips_a_model_on_another_attention():
    model = _model()
    model.config._attn_implementation = "eager"
    with mock.patch.object(kernel, "inkling2_relative_flex_attention", side_effect=AssertionError("warmed")):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device("cpu"))
        model.config._attn_implementation = INKLING2_RELATIVE_FLEX
        with pytest.raises(AssertionError, match="warmed"):
            warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device("cpu"))


def test_every_load_warms_the_kernel_behind_the_fence(monkeypatch):
    warmed = []
    monkeypatch.setattr(whole_model, "get_global_world_size", lambda: 2)
    monkeypatch.setattr(whole_model, "barrier_on_exit", lambda _: contextlib.nullcontext())
    for other in (
        "warm_fa4_kernels",
        "warm_flex_sliding_kernels",
        "warm_masked_matmul_kernels",
        "_warm_frozen_bank_kernels",
    ):
        monkeypatch.setattr(whole_model, other, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        whole_model, "warm_inkling2_relative_flex_kernels", lambda model, *, dtype: warmed.append((model, dtype))
    )
    whole_model.warm_attention_kernels("model", dtype=torch.bfloat16)
    assert warmed == [("model", torch.bfloat16)]


def test_every_spec_kernel_has_its_registrar():
    named = {spec.toolkit_attention for spec in MOE_FAMILY_SPECS if spec.toolkit_attention}
    assert named == set(_TOOLKIT_ATTENTION_REGISTRARS)
    assert find_moe_family_spec("inkling2_text").toolkit_attention == INKLING2_RELATIVE_FLEX
    for name, register in _TOOLKIT_ATTENTION_REGISTRARS.items():
        assert register() == name


def _resolve(monkeypatch, pinned: str | None, *, cuda: bool) -> str:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(selection, "_detect_attention_impl", lambda: "flash_attention_2")
    config = _model().config
    return resolve_attn_implementation(config, pinned, torch.bfloat16, sinks_policy=SinksPolicy.LIVE)


@pytest.mark.parametrize(
    ("pinned", "cuda", "expected"),
    [
        (None, True, INKLING2_RELATIVE_FLEX),
        (INKLING2_RELATIVE_FLEX, True, INKLING2_RELATIVE_FLEX),
        ("sdpa", True, INKLING2_RELATIVE_FLEX),
        ("eager", True, "eager"),
        (None, False, "eager"),
        ("sdpa", False, "eager"),
        (INKLING2_RELATIVE_FLEX, False, "eager"),
    ],
)
def test_the_family_resolves_to_its_kernel_on_cuda_unless_eager_is_pinned(monkeypatch, pinned, cuda, expected):
    assert _resolve(monkeypatch, pinned, cuda=cuda) == expected


def test_a_pin_the_kernel_replaces_is_named_in_a_warning(monkeypatch, caplog):
    with caplog.at_level("WARNING", logger=selection.logger.name):
        _resolve(monkeypatch, "sdpa", cuda=True)
        assert "ignoring attn_implementation='sdpa'" in caplog.text
        caplog.clear()
        _resolve(monkeypatch, None, cuda=True)
        _resolve(monkeypatch, "eager", cuda=True)
        assert "ignoring attn_implementation" not in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
