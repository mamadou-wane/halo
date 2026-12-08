#!/usr/bin/env python
"""CPU tests for Nemotron-H fused ``ReLU^2``: Triton interpreter parity, SM90/SM103 zero-spill compilation,
fallback guards, env toggle, and EP layer activation identity."""

from __future__ import annotations

import inspect
import re
import subprocess
import tempfile

import pytest
import torch
import triton
from transformers import NemotronHConfig
from transformers.activations import ReLUSquaredActivation
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.compiler import ASTSource

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.kernels.nemotron_relu2 import (
    _BLOCK_SIZE,
    _NUM_WARPS,
    _relu2_bwd_kernel,
    _relu2_fwd_kernel,
    fused_relu2,
    relu2_fallback_reason,
    uses_nemotron_relu2_kernel,
)
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.parallelism import single_process_ep_config
from tests.common.repo import probe_findings

_MARKER = "NEMOTRON_RELU2_FINDINGS:"
_INTERP_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.kernels.nemotron_relu2 import _BLOCK_SIZE, _relu2_fwd_kernel, _relu2_bwd_kernel

findings = []
for n, aligned in ((16, True), (17, False), (2048, True), (2051, False)):
    torch.manual_seed(42 + n)
    grid = ((n + _BLOCK_SIZE - 1) // _BLOCK_SIZE,)
    # fp32 inputs must be bit-exact in Triton's CPU interpreter.
    xf32 = torch.randn(n, dtype=torch.float32) * 3.0
    xf32[0] = 0.0
    xf32[1] = -0.0
    dyf32 = torch.randn(n, dtype=torch.float32) * 2.0
    yf32 = torch.empty_like(xf32)
    dxf32 = torch.empty_like(xf32)
    _relu2_fwd_kernel[grid](xf32, yf32, n, ALIGNED_8=aligned, BLOCK_SIZE=_BLOCK_SIZE)
    _relu2_bwd_kernel[grid](xf32, dyf32, dxf32, n, ALIGNED_8=aligned, BLOCK_SIZE=_BLOCK_SIZE)
    if not torch.equal(yf32, F.relu(xf32).pow(2)):
        findings.append(f"fp32_fwd_mismatch_n{{n}}")
    if not torch.equal(dxf32, torch.where(xf32 > 0.0, 2.0 * xf32 * dyf32, 0.0)):
        findings.append(f"fp32_bwd_mismatch_n{{n}}")
    # bf16 inputs: Triton's CPU interpreter truncates fp32->bf16 instead of round-to-nearest-even (<= 1 BF16 ULP).
    x = xf32.to(torch.bfloat16)
    dy = dyf32.to(torch.bfloat16)
    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    _relu2_fwd_kernel[grid](x, y, n, ALIGNED_8=aligned, BLOCK_SIZE=_BLOCK_SIZE)
    _relu2_bwd_kernel[grid](x, dy, dx, n, ALIGNED_8=aligned, BLOCK_SIZE=_BLOCK_SIZE)
    y_ref = (F.relu(x.float()).pow(2)).to(torch.bfloat16)
    dx_ref = torch.where(x.float() > 0.0, 2.0 * x.float() * dy.float(), 0.0).to(torch.bfloat16)
    y_ulps = torch.where(y == y_ref, 0, (y.view(torch.int16).int() - y_ref.view(torch.int16).int()).abs())
    dx_ulps = torch.where(dx == dx_ref, 0, (dx.view(torch.int16).int() - dx_ref.view(torch.int16).int()).abs())
    if int(y_ulps.max()) > 1:
        findings.append(f"bf16_fwd_ulp_n{{n}}:max_ulp={{int(y_ulps.max())}}")
    if int(dx_ulps.max()) > 1:
        findings.append(f"bf16_bwd_ulp_n{{n}}:max_ulp={{int(dx_ulps.max())}}")
print({_MARKER!r} + "|".join(findings))
"""


def test_relu2_kernels_match_reference_interpreted():
    assert probe_findings(_INTERP_PROBE, _MARKER) == []


@pytest.mark.parametrize("arch", [90, 100, 103, 120], ids=["sm90", "sm100", "sm103", "sm120"])
@pytest.mark.parametrize("aligned_8", [True, False], ids=["aligned8", "tail"])
def test_relu2_kernels_compile_with_zero_spills(arch, aligned_8):
    smem_limit = 101_376 if arch == 120 else 232_448
    target = GPUTarget("cuda", arch, 32)
    ptxas = get_ptxas().path if not inspect.signature(get_ptxas).parameters else get_ptxas(arch).path
    specs = [
        (
            "fwd",
            _relu2_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "y_ptr": "*bf16",
                "n_elements": "i64",
                "ALIGNED_8": "constexpr",
                "BLOCK_SIZE": "constexpr",
            },
            {(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]} if aligned_8 else {},
        ),
        (
            "bwd",
            _relu2_bwd_kernel,
            {
                "x_ptr": "*bf16",
                "dy_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "n_elements": "i64",
                "ALIGNED_8": "constexpr",
                "BLOCK_SIZE": "constexpr",
            },
            {(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]], (2,): [["tt.divisibility", 16]]}
            if aligned_8
            else {},
        ),
    ]
    for name, kernel, sig, attrs in specs:
        src = ASTSource(
            fn=kernel,
            signature=sig,
            constexprs={"ALIGNED_8": aligned_8, "BLOCK_SIZE": _BLOCK_SIZE},
            attrs=attrs,
        )
        compiled = triton.compile(src, target=target, options={"num_warps": _NUM_WARPS})
        assert int(compiled.metadata.shared) <= smem_limit, (
            f"{name} sm_{arch} shared={compiled.metadata.shared}B > limit={smem_limit}B"
        )
        ptx = compiled.asm["ptx"]
        if aligned_8:
            assert "ld.global.v4.b32" in ptx and "st.global.v4.b32" in ptx, (
                f"{name} sm_{arch} aligned8 failed to vectorize to 128-bit loads/stores"
            )
            assert "ld.global.b16" not in ptx and "st.global.b16" not in ptx, (
                f"{name} sm_{arch} aligned8 emitted scalar 2-byte bf16 memory ops"
            )
        with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as ptx_file:
            ptx_file.write(ptx)
            ptx_file.flush()
            proc = subprocess.run(
                [ptxas, "-v", f"-arch=sm_{arch}a", ptx_file.name, "-o", "/dev/null"],
                capture_output=True,
                text=True,
                check=True,
            )
        m = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", proc.stderr)
        stores, loads = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        assert stores == 0 and loads == 0, f"{name} sm_{arch} aligned={aligned_8} spilled: {stores}/{loads} B"


def test_relu2_fallback_env_toggle_and_ep_adoption(monkeypatch):
    assert relu2_fallback_reason(torch.zeros(8, dtype=torch.bfloat16)) == "input is not on CUDA"
    monkeypatch.delenv("HALO_NEMOTRON_RELU2_KERNEL", raising=False)
    assert uses_nemotron_relu2_kernel() is True
    monkeypatch.setenv("HALO_NEMOTRON_RELU2_KERNEL", "0")
    assert uses_nemotron_relu2_kernel() is False
    monkeypatch.delenv("HALO_NEMOTRON_RELU2_KERNEL", raising=False)

    # CPU fallback matches eager forward and backward.
    x = torch.randn(32, dtype=torch.float32, requires_grad=True)
    y = fused_relu2(x)
    y.sum().backward()
    x_ref = x.detach().clone().requires_grad_(True)
    torch.relu(x_ref).pow(2).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad)

    # Patched ReLUSquaredActivation keeps EP layer act_fn identity.
    apply_nemotron_h_patches()
    block = NemotronHMoE(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG), layer_idx=1)
    layer = EPNemotronHMoELayer(block, single_process_ep_config(TINY_NEMOTRON_H_CONFIG["n_routed_experts"])).cpu()
    assert isinstance(block.experts.act_fn, ReLUSquaredActivation)
    assert layer.act_fn is block.experts.act_fn


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
