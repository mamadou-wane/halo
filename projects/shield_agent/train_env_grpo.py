#!/usr/bin/env python
"""Wrapper launching Halo Environmental GRPO with the ``shield_swe`` environment registered."""

from halo.entrypoints.script import with_distributed_teardown
from projects.shield_agent.env import register_shield_environment
from scripts.training.grpo.environmental import main

register_shield_environment()

if __name__ == "__main__":
    with_distributed_teardown(main)()
