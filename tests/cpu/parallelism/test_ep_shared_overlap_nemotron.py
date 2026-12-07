"""CPU tests for Nemotron-H default-on shared-expert/DeepEP side-stream overlap and cross-stream grad-bucket sync."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer import grad_sync
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer


class _FakeStream:
    def __init__(self, name: str) -> None:
        self.name = name
        self.waited_on: list[_FakeStream] = []

    def wait_stream(self, other: _FakeStream) -> None:
        self.waited_on.append(other)


def _stub_nemotron_layer(ep_size: int) -> EPNemotronHMoELayer:
    obj = object.__new__(EPNemotronHMoELayer)
    nn.Module.__init__(obj)
    obj.ep_size = ep_size
    return obj


def _stub_other_ep_layer(ep_size: int) -> ep_layer.EPMoELayerBase:
    class _OtherEPLayer(ep_layer.EPMoELayerBase):
        def forward(self, hidden_states: torch.Tensor, **kwargs):
            return hidden_states

    obj = object.__new__(_OtherEPLayer)
    nn.Module.__init__(obj)
    obj.ep_size = ep_size
    return obj


def test_nemotron_shared_overlap_defaults_on_for_multi_rank_ep(monkeypatch):
    monkeypatch.delenv("HALO_EP_SHARED_OVERLAP", raising=False)
    assert _stub_nemotron_layer(ep_size=8)._uses_shared_overlap() is True
    assert _stub_nemotron_layer(ep_size=2)._uses_shared_overlap() is True
    assert _stub_nemotron_layer(ep_size=1)._uses_shared_overlap() is False

    # Other EP families keep overlap opt-in by default even when ep_size > 1.
    assert _stub_other_ep_layer(ep_size=8)._uses_shared_overlap() is False

    # Explicit env override wins on both Nemotron-H and other families.
    monkeypatch.setenv("HALO_EP_SHARED_OVERLAP", "0")
    assert _stub_nemotron_layer(ep_size=8)._uses_shared_overlap() is False
    assert _stub_other_ep_layer(ep_size=8)._uses_shared_overlap() is False

    monkeypatch.setenv("HALO_EP_SHARED_OVERLAP", "1")
    assert _stub_nemotron_layer(ep_size=1)._uses_shared_overlap() is True
    assert _stub_other_ep_layer(ep_size=8)._uses_shared_overlap() is True


def test_dispatch_compute_combine_shared_records_input_and_output_streams(monkeypatch):
    monkeypatch.delenv("HALO_EP_SHARED_OVERLAP", raising=False)
    layer = _stub_nemotron_layer(ep_size=8)

    current = _FakeStream("default")
    side = _FakeStream("side")
    active: list[_FakeStream] = [current]
    events: list[str] = []

    @contextlib.contextmanager
    def _stream_ctx(stream: _FakeStream):
        active.append(stream)
        events.append(f"enter:{stream.name}")
        try:
            yield
        finally:
            active.pop()
            events.append(f"exit:{stream.name}")

    class _FakeCudaTensor:
        def __init__(self, value: torch.Tensor, label: str) -> None:
            self._t = value
            self.label = label
            self.is_cuda = True
            self.device = SimpleNamespace(index=0, type="cuda")
            self.recorded: list[_FakeStream] = []

        def record_stream(self, stream: _FakeStream) -> None:
            self.recorded.append(stream)
            events.append(f"record_stream:{self.label}:{stream.name}")

        def __radd__(self, other: torch.Tensor) -> torch.Tensor:
            return other + self._t

    flat = _FakeCudaTensor(torch.ones(4, 8), "flat")
    shared_out = _FakeCudaTensor(torch.full((2, 2, 8), 3.0), "shared")

    def _shared_fn():
        events.append(f"shared_fn:{active[-1].name}")
        return shared_out

    def _routed(_flat, _experts, _weights, _dtype):
        events.append(f"routed:{active[-1].name}")
        return torch.full((4, 8), 2.0)

    layer._dispatch_compute_combine = _routed

    with (
        patch.dict(ep_layer._shared_overlap_streams, {0: side}, clear=True),
        patch.object(torch.cuda, "current_stream", return_value=current),
        patch.object(torch.cuda, "stream", side_effect=_stream_ctx),
    ):
        out = layer._dispatch_compute_combine_shared(
            flat,
            torch.zeros(4, 1, dtype=torch.long),
            torch.ones(4, 1),
            torch.bfloat16,
            torch.Size([2, 2, 8]),
            _shared_fn,
        )

    assert torch.equal(out, torch.full((2, 2, 8), 5.0))
    assert side.waited_on == [current]
    assert current.waited_on == [side]
    assert flat.recorded == [side]
    assert shared_out.recorded == [current]
    assert events == [
        "enter:side",
        "record_stream:flat:side",
        "shared_fn:side",
        "exit:side",
        "routed:default",
        "record_stream:shared:default",
    ]


def test_bucket_coordinator_waits_for_side_stream_before_reducing():
    default = _FakeStream("default")
    side = _FakeStream("side")
    entered_streams: list[_FakeStream] = []
    reduced_on_stream: list[_FakeStream] = []
    active: list[_FakeStream] = [default]

    @contextlib.contextmanager
    def _stream_ctx(stream: _FakeStream):
        entered_streams.append(stream)
        active.append(stream)
        try:
            yield
        finally:
            active.pop()

    class _FakeCudaGrad:
        def __init__(self, name: str) -> None:
            self.name = name
            self.is_cuda = True
            self.device = SimpleNamespace(type="cuda", index=0)

    p_routed = SimpleNamespace(grad=_FakeCudaGrad("routed"))
    p_shared = SimpleNamespace(grad=_FakeCudaGrad("shared"))

    coord = grad_sync._EPGradBucketCoordinator(divisor=2, group=None, fp32=False)
    coord.register_params([p_routed, p_shared], is_reentrant_pass1=True)

    def _fake_reduce_bucketed(grads, **_kwargs):
        reduced_on_stream.append(active[-1])
        assert grads == [p_routed.grad, p_shared.grad]

    with (
        patch.object(grad_sync, "reduce_grads_bucketed", side_effect=_fake_reduce_bucketed),
        patch.object(torch.cuda, "default_stream", return_value=default),
        patch.object(torch.cuda, "stream", side_effect=_stream_ctx),
    ):
        with patch.object(torch.cuda, "current_stream", return_value=side):
            coord.on_grad(p_shared)
        with patch.object(torch.cuda, "current_stream", return_value=default):
            coord.on_grad(p_routed)

    assert default.waited_on == [side]
    assert entered_streams == [default]
    assert reduced_on_stream == [default]
    assert not coord._streams
    assert not coord.pending
    assert not coord.expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
