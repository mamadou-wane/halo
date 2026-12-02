"""Shared fixtures for ShieldAgent CPU tests."""

from __future__ import annotations

import os
import shutil

import pytest

from halo.environments.registry import _environment_registry
from halo.environments.sandbox import baseten
from tests.common.session_users import worker_session_uids
from tests.cpu.environments.test_sandbox_baseten import API_KEY, FakeBaseten


@pytest.fixture
def isolated_registry():
    snapshot = dict(_environment_registry)
    try:
        yield _environment_registry
    finally:
        _environment_registry.clear()
        _environment_registry.update(snapshot)


@pytest.fixture
def fake_baseten(monkeypatch):
    if os.geteuid() != 0:
        pytest.skip("the in-sandbox runner sets session uids, which requires root")
    monkeypatch.setenv("BASETEN_API_KEY", API_KEY)
    for name in [name for name in os.environ if name.startswith("HALO_SANDBOX_")]:
        monkeypatch.delenv(name)
    monkeypatch.setattr(baseten, "SESSION_UIDS", worker_session_uids())
    server = FakeBaseten()
    try:
        yield server
    finally:
        server.server.shutdown()
        server.server.server_close()
        for root in server.roots.values():
            shutil.rmtree(root, ignore_errors=True)
