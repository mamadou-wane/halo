#!/usr/bin/env python
"""Wrapper launching Halo Environmental GRPO with the ``shield_swe`` environment registered."""

import os
import sys
from pathlib import Path


def _ensure_repo_root_on_pythonpath() -> None:
    # Path-invoked scripts in images baking PYTHONPATH=/workspace omit the checkout root for driver and Ray actors.
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    entries = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if repo_root not in entries:
        os.environ["PYTHONPATH"] = os.pathsep.join([repo_root, *entries])


_ensure_repo_root_on_pythonpath()

from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from projects.shield_agent.env import register_shield_environment  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

register_shield_environment()

if __name__ == "__main__":
    with_distributed_teardown(main)()
