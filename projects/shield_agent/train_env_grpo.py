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


def _maybe_override_attn_for_blackwell() -> None:
    """Keep Hopper's pinned flash_attention_3 intact while avoiding FA3 crashes on Blackwell SM100+/SM120 retrains."""
    if any(arg == "--attn_implementation" or arg.startswith("--attn_implementation=") for arg in sys.argv[1:]):
        return
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
            sys.stderr.write(
                "[shield_agent] Blackwell+ GPU detected: overriding Hopper-only flash_attention_3 with --attn_implementation=sdpa\n"
            )
            sys.argv.append("--attn_implementation=sdpa")
    except Exception:
        return


_ensure_repo_root_on_pythonpath()

from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from projects.shield_agent.env import register_shield_environment  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

register_shield_environment()

if __name__ == "__main__":
    _maybe_override_attn_for_blackwell()
    with_distributed_teardown(main)()
