"""ShieldAgent-Ministral-3-8B: Indirect Prompt Injection resilient coding agent on Halo."""

from projects.shield_agent.env import ShieldSweEnvironment, register_shield_environment
from projects.shield_agent.schema import ShieldTask, load_tasks_jsonl, save_tasks_jsonl, verify_split_isolation
from projects.shield_agent.security import SecurityAudit, audit_episode_security

__all__ = [
    "SecurityAudit",
    "ShieldSweEnvironment",
    "ShieldTask",
    "audit_episode_security",
    "load_tasks_jsonl",
    "register_shield_environment",
    "save_tasks_jsonl",
    "verify_split_isolation",
]
