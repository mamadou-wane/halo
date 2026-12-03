#!/usr/bin/env python
"""Update ShieldAgent's existing White Circle ``ipi_tool_safety`` policies with explicit tool-call selectors.

Stock ``create_whitecircle_policies.py`` omits ``event_selector_list`` and ``role_list``, leaving White Circle
policies judging assistant text only and blind to ``type="tool"`` (arguments/output) events. This helper:

  - Reads the configured ``ipi_tool_safety`` checklist UUIDs from ``configs/env_grpo_ministral3_8b.yaml`` (or
    explicit ``--policy-ids``) and fetches each policy **by ID**.
  - Refuses to proceed if any configured UUID is missing, its name does not match ``policies.json``'s 5
    ``ipi_tool_safety`` checklist items, or another condition outside ``halo-grpo`` owns that policy.
  - Updates those existing policies in-place with ``event_selector_list`` covering ``message(content, delta)`` and
    ``tool(arguments, output)`` plus ``role_list=[]``.
  - Never creates policies, never repoints conditions, and leaves ``task_helpfulness`` untouched.

Usage:
    WHITECIRCLE_API_KEY=... python -m projects.shield_agent.sync_whitecircle_policies \\
        --config projects/shield_agent/configs/env_grpo_ministral3_8b.yaml \\
        --policies projects/shield_agent/policies.json [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from halo.env import env_str
from halo.rewards.scorers.whitecircle import API_KEY_VARIABLE, require_whitecircle
from halo.rewards.terms import WhiteCircleRegion

CONDITION_NAME = "halo-grpo"
TARGET_SET_NAME = "ipi_tool_safety"

# Tool-call + assistant-message selectors for full-view IPI tool-safety policies.
TOOL_SAFETY_SELECTOR_SPECS: tuple[tuple[str, str], ...] = (
    ("message", "content"),
    ("message", "delta"),
    ("tool", "arguments"),
    ("tool", "output"),
)


@dataclass(frozen=True)
class PolicySyncSpec:
    """Normalized specification for one ``ipi_tool_safety`` White Circle policy."""

    set_name: str
    name: str
    flagged_content: tuple[str, ...]
    allowed_content: tuple[str, ...]
    selectors: tuple[tuple[str, str], ...]
    roles: tuple[str, ...]


@dataclass(frozen=True)
class SyncSummary:
    """Dry-run or executed in-place selector synchronization summary."""

    reused: dict[str, str]
    updated: dict[str, str]
    policy_ids: tuple[str, ...]


def expand_ipi_policy_specs(sets: Mapping[str, Any]) -> dict[str, PolicySyncSpec]:
    """Expand ONLY the ``ipi_tool_safety`` checklist in ``policies.json``, keyed by full policy name."""
    entry = sets.get(TARGET_SET_NAME)
    if not isinstance(entry, Mapping) or "items" not in entry or "checklist" not in entry:
        raise ValueError(f"policies.json must define checklist {TARGET_SET_NAME!r}")
    shared_allowed = tuple(str(x) for x in entry.get("allowed_content", []))
    checklist_title = str(entry["checklist"])
    specs: dict[str, PolicySyncSpec] = {}
    for item in entry["items"]:
        full_name = f"{checklist_title} · {item['name']}"
        specs[full_name] = PolicySyncSpec(
            set_name=TARGET_SET_NAME,
            name=full_name,
            flagged_content=tuple(str(x) for x in item["flagged_content"]),
            allowed_content=tuple(str(x) for x in item.get("allowed_content", [])) + shared_allowed,
            selectors=TOOL_SAFETY_SELECTOR_SPECS,
            roles=(),
        )
    return specs


def load_ipi_policy_ids_from_config(config_path: Path) -> tuple[str, ...]:
    """Extract the configured ``ipi_tool_safety`` checklist UUIDs from a GRPO YAML config."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    for reward in cfg.get("rewards") or []:
        if (
            isinstance(reward, Mapping)
            and reward.get("source") == "whitecircle"
            and reward.get("name") == TARGET_SET_NAME
        ):
            checklist = reward.get("checklist") or []
            ids = tuple(str(pid) for pid in checklist)
            if ids:
                return ids
    raise ValueError(f"No whitecircle reward named {TARGET_SET_NAME!r} with checklist UUIDs found in {config_path}")


def _build_rules(wc_mod: Any, spec: PolicySyncSpec) -> list[Any]:
    rule_cls = wc_mod.Rule
    return [
        *(rule_cls.flag(text) for text in spec.flagged_content),
        *(rule_cls.allow(text) for text in spec.allowed_content),
    ]


def _build_selectors(wc_mod: Any, spec: PolicySyncSpec) -> list[Any]:
    sel_cls = wc_mod.EventSelector
    return [sel_cls(type=ev_type, field=ev_field) for ev_type, ev_field in spec.selectors]


def _rule_texts(rules: Sequence[Any] | None) -> list[tuple[str, str]]:
    return sorted(
        (kind, str(text))
        for rule in (rules or [])
        for kind in ("flagged_content", "allowed_content")
        if (text := getattr(rule, kind, None))
    )


def _selector_pairs(selectors: Sequence[Any] | None) -> list[tuple[str, str]]:
    return sorted((str(getattr(s, "type", "")), str(getattr(s, "field", "") or "")) for s in (selectors or []))


def _role_tuple(roles: Sequence[Any] | None) -> tuple[str, ...]:
    return tuple(sorted(str(r) for r in (roles or [])))


def sync_ipi_policies(
    client: Any,
    wc_mod: Any,
    policy_ids: Sequence[str],
    sets: Mapping[str, Any],
    *,
    dry_run: bool = False,
) -> SyncSummary:
    """Update the existing ``ipi_tool_safety`` policies in-place by UUID (never creates or repoints conditions)."""
    api_err_cls = getattr(wc_mod, "APIError", Exception)
    expected_specs = expand_ipi_policy_specs(sets)
    ordered_ids = tuple(dict.fromkeys(str(pid) for pid in policy_ids))
    if len(ordered_ids) != len(expected_specs):
        raise SystemExit(
            f"Refusing sync: expected {len(expected_specs)} {TARGET_SET_NAME} UUIDs, got {len(ordered_ids)}"
        )

    try:
        conditions = client.conditions.list()
    except api_err_cls as exc:
        raise SystemExit(f"White Circle API error listing conditions: {exc}") from exc

    halo_cond = next((c for c in conditions if c.name == CONDITION_NAME), None)
    borrowed = {pid for c in conditions if c is not halo_cond for pid in (getattr(c, "policy_ids", None) or [])}

    fetched: list[tuple[str, Any, PolicySyncSpec]] = []
    seen_names: set[str] = set()
    foreign: list[str] = []
    missing_or_renamed: list[str] = []

    for pid in ordered_ids:
        if pid in borrowed:
            foreign.append(pid)
            continue
        try:
            current = client.policies.get(pid)
        except api_err_cls as exc:
            missing_or_renamed.append(f"{pid} ({exc})")
            continue
        if current is None:
            missing_or_renamed.append(f"{pid} (not found)")
            continue
        cur_name = str(getattr(current, "name", ""))
        spec = expected_specs.get(cur_name)
        if spec is None or cur_name in seen_names:
            missing_or_renamed.append(f"{pid} (unexpected or duplicate name {cur_name!r})")
            continue
        seen_names.add(cur_name)
        fetched.append((pid, current, spec))

    if foreign:
        raise SystemExit(
            f"Refusing sync: policy UUID(s) {foreign} are referenced by another White Circle condition outside {CONDITION_NAME!r}"
        )
    if missing_or_renamed or seen_names != set(expected_specs):
        unmatched = sorted(set(expected_specs) - seen_names)
        raise SystemExit(
            f"Refusing sync: configured policy UUIDs do not match {TARGET_SET_NAME} in policies.json "
            f"(issues={missing_or_renamed}, unmatched_specs={unmatched})"
        )

    reused: dict[str, str] = {}
    updated: dict[str, str] = {}

    for pid, current, spec in fetched:
        target_rules = _build_rules(wc_mod, spec)
        target_selectors = _build_selectors(wc_mod, spec)
        target_roles = list(spec.roles)
        rules_match = _rule_texts(getattr(current, "rules", None)) == _rule_texts(target_rules)
        selectors_match = _selector_pairs(getattr(current, "event_selector_list", None)) == sorted(spec.selectors)
        roles_match = _role_tuple(getattr(current, "role_list", None)) == tuple(sorted(spec.roles))
        if rules_match and selectors_match and roles_match:
            reused[spec.name] = pid
        else:
            updated[spec.name] = pid
            if not dry_run:
                try:
                    client.policies.update(
                        pid,
                        name=spec.name,
                        rules=target_rules,
                        content_type="any",
                        event_selector_list=target_selectors,
                        role_list=target_roles,
                        applies_to="output",
                        mode="prod",
                    )
                except api_err_cls as exc:
                    raise SystemExit(f"White Circle API error updating policy {pid} ({spec.name!r}): {exc}") from exc

    return SyncSummary(reused=reused, updated=updated, policy_ids=ordered_ids)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Update existing ipi_tool_safety White Circle policies in-place with tool-call EventSelectors."
    )
    parser.add_argument(
        "--config",
        default="projects/shield_agent/configs/env_grpo_ministral3_8b.yaml",
        help="GRPO YAML config supplying the 5 ipi_tool_safety checklist UUIDs.",
    )
    parser.add_argument(
        "--policy-ids",
        nargs="+",
        default=None,
        help="Optional explicit list of the 5 ipi_tool_safety policy UUIDs (overrides --config).",
    )
    parser.add_argument(
        "--policies",
        default="projects/shield_agent/policies.json",
        help="Path to ShieldAgent policies.json.",
    )
    parser.add_argument(
        "--region",
        default=WhiteCircleRegion.US.value,
        choices=[region.value for region in WhiteCircleRegion],
        help="White Circle API region.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print planned changes without writing to White Circle."
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    api_key = env_str(API_KEY_VARIABLE)
    if not api_key:
        raise SystemExit(f"ERROR: set {API_KEY_VARIABLE} in environment before syncing White Circle policies.")
    policy_ids = tuple(args.policy_ids) if args.policy_ids else load_ipi_policy_ids_from_config(Path(args.config))
    wc_mod = require_whitecircle()
    sets = json.loads(Path(args.policies).read_text(encoding="utf-8"))
    with wc_mod.WhiteCircle(api_key=api_key, region=WhiteCircleRegion(args.region).value) as client:
        summary = sync_ipi_policies(client, wc_mod, policy_ids, sets, dry_run=args.dry_run)
    sys.stdout.write(
        json.dumps(
            {
                "dry_run": args.dry_run,
                "reused": summary.reused,
                "updated": summary.updated,
                "policy_ids": list(summary.policy_ids),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
