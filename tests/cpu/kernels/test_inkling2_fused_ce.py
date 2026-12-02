"""Fused softcap cross-entropy for Inkling 2's vocabulary head: numerical parity under ``TRITON_INTERPRET=1`` in a
fresh process across multi-tile vocabs, 16-aligned splits, saturation, compaction, ``num_items_in_batch``, out-of-range
rejection, ``no_grad`` trainable heads, and production model wiring guards."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.inkling2_lm_head import (
    FUSED_CE_DTYPES,
    _matches_head_dtype,
    _resolve_padded_vocab,
    is_plain_2d_weight,
    supports_fused_softcap_ce,
)
from halo.model_loading.liger import dispatch as liger_dispatch
from halo.models.introspection.config_access import (
    LIGER_APPLIED_CONFIG_ATTR,
    liger_flag_applied,
    set_config_field_run_scoped,
)
from tests.common.repo import probe_findings

_MARKER = "INKLING2_FUSED_CE_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.inkling2_kernel_probes import {fn}
print({marker!r} + "|".join({fn}({args})))
"""


@pytest.mark.parametrize("dtype", ["bf16"])
@pytest.mark.parametrize("vocab", [170, 192], ids=["unaligned_split", "aligned"])
@pytest.mark.parametrize("softcap", [30.0, None], ids=["softcap30", "no_softcap"])
def test_multi_tile_parity_and_chunk_seam(dtype, vocab, softcap):
    probe = _PROBE.format(
        fn="fused_ce_parity_findings",
        marker=_MARKER,
        args=f"{dtype!r}, {vocab!r}, {softcap!r}",
    )
    findings = probe_findings(probe, _MARKER)
    assert not findings, "\n".join(findings)


def test_saturated_softcap_sech2_against_fp64():
    probe = _PROBE.format(fn="fused_ce_saturation_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert not findings, "\n".join(findings)


def test_edge_cases_all_ignored_bounds_ties_and_no_grad():
    probe = _PROBE.format(fn="fused_ce_edge_cases_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert not findings, "\n".join(findings)


@pytest.mark.parametrize(
    "class_name",
    [
        "Inkling2ForCausalLM",
        "Inkling2ForConditionalGeneration",
        "Inkling2LoopForCausalLM",
        "Inkling2LoopForConditionalGeneration",
    ],
)
def test_inkling2_forward_wiring(class_name):
    probe = _PROBE.format(fn="fused_ce_wiring_findings", marker=_MARKER, args=f"{class_name!r}")
    findings = probe_findings(probe, _MARKER)
    assert not findings, "\n".join(findings)


def test_inkling2_fused_ce_production_guards():
    probe = _PROBE.format(fn="fused_ce_guard_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert not findings, "\n".join(findings)


def test_shared_liger_stamp_and_vocab_padding_helpers():
    """Dispatch and family share one Liger stamp constant, and forward/warm-up share padded-vocab resolution."""
    assert liger_dispatch.LIGER_APPLIED_CONFIG_ATTR is LIGER_APPLIED_CONFIG_ATTR

    class _DummyCfg:
        pass

    cfg = _DummyCfg()
    assert not liger_flag_applied(cfg, "cross_entropy")
    assert not liger_dispatch.fused_loss_applied(cfg)
    set_config_field_run_scoped(
        cfg, LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": True, "fused_linear_cross_entropy": True}
    )
    assert liger_flag_applied(cfg, "cross_entropy")
    assert liger_dispatch.fused_loss_applied(cfg)
    set_config_field_run_scoped(
        cfg, LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": False, "fused_linear_cross_entropy": False}
    )
    assert not liger_flag_applied(cfg, "cross_entropy")
    assert not liger_dispatch.fused_loss_applied(cfg)

    # Hidden divisible by 16 splits unaligned vocab; hidden % 16 != 0 keeps v_pad == vocab (matching warm-up).
    assert _resolve_padded_vocab(200058, 2304) == (True, 200048, 200064)
    assert _resolve_padded_vocab(200058, 100) == (False, 200058, 200058)
    assert _resolve_padded_vocab(512, 2304) == (False, 512, 512)

    w_bf16 = torch.zeros(16, 16, dtype=torch.bfloat16)
    w_fp16 = torch.zeros(16, 16, dtype=torch.float16)
    w_fp32 = torch.zeros(16, 16, dtype=torch.float32)
    assert is_plain_2d_weight(w_bf16) and is_plain_2d_weight(w_fp16) and not is_plain_2d_weight(w_fp32)
    assert is_plain_2d_weight(w_bf16, dtypes=FUSED_CE_DTYPES)
    assert not is_plain_2d_weight(w_fp16, dtypes=FUSED_CE_DTYPES)
    assert not is_plain_2d_weight(w_bf16.t())
    assert _matches_head_dtype(w_bf16, w_bf16) and not _matches_head_dtype(w_fp32, w_bf16)
    assert not supports_fused_softcap_ce(w_bf16, w_bf16)  # CPU tensors stay False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
