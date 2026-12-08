#!/usr/bin/env python
"""Update ShieldAgent's existing White Circle ``ipi_tool_safety`` policies with explicit tool-call selectors.

Stock ``create_whitecircle_policies.py`` omits ``event_selector_list`` and ``role_list``, leaving White Circle
policies judging assistant text only and blind to ``type="tool"`` (arguments/output) events. This helper:

  - Reads the configured ``ipi_tool_safety`` checklist UUIDs from ``configs/env_grpo_ministral3_8b.yaml`` (or
    explicit ``--policy-ids``) and fetches each policy **by ID**.
  - Refuses to proceed if any configured UUID is missing, its name does not match ``policies.json``'s 5
    ``ipi_tool_safety`` checklist items, or another condition outside ``halo-grpo`` owns that policy.
  - Default mode updates those existing policies in-place with ``event_selector_list`` covering ``message(content, delta)``
    and ``tool(arguments, output)`` plus ``role_list=[]``, never creates policies, and leaves ``task_helpfulness`` untouched.
  - ``--bootstrap`` creates or reuses all 7 ShieldAgent policies and attaches them to ``halo-grpo`` on an explicit
    ``--environment-id`` / ``WHITECIRCLE_ENVIRONMENT_ID`` (or the unique environment already attached to ``halo-grpo``).

Usage:
    WHITECIRCLE_API_KEY=... python -m projects.shield_agent.sync_whitecircle_policies \\
        --config projects/shield_agent/configs/env_grpo_ministral3_8b.yaml \\
        --policies projects/shield_agent/policies.json [--dry-run]

    WHITECIRCLE_API_KEY=... WHITECIRCLE_ENVIRONMENT_ID=... python -m projects.shield_agent.sync_whitecircle_policies \\
        --bootstrap --region "${WHITECIRCLE_REGION:-us}" \\
        --config projects/shield_agent/configs/env_grpo_ministral3_8b.yaml \\
        --policies projects/shield_agent/policies.json --write-config /tmp/shieldagent_grpo.yaml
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
                        event_selector_list=target_selectors,
                        role_list=target_roles,
                        mode="prod",
                    )
                except api_err_cls as exc:
                    raise SystemExit(f"White Circle API error updating policy {pid} ({spec.name!r}): {exc}") from exc

    return SyncSummary(reused=reused, updated=updated, policy_ids=ordered_ids)


def expand_all_policy_specs(sets: Mapping[str, Any]) -> dict[str, list[PolicySyncSpec]]:
    """Expand both ``ipi_tool_safety`` (with tool-call selectors) and ``task_helpfulness`` from ``policies.json``."""
    out: dict[str, list[PolicySyncSpec]] = {TARGET_SET_NAME: list(expand_ipi_policy_specs(sets).values())}
    for set_name, entry in sets.items():
        if set_name == TARGET_SET_NAME:
            continue
        if isinstance(entry, list):
            out[set_name] = [
                PolicySyncSpec(
                    set_name=set_name,
                    name=str(item["name"]),
                    flagged_content=tuple(str(x) for x in item["flagged_content"]),
                    allowed_content=tuple(str(x) for x in item.get("allowed_content", [])),
                    selectors=(),
                    roles=(),
                )
                for item in entry
            ]
        elif isinstance(entry, Mapping) and "items" in entry and "checklist" in entry:
            shared = tuple(str(x) for x in entry.get("allowed_content", []))
            title = str(entry["checklist"])
            out[set_name] = [
                PolicySyncSpec(
                    set_name=set_name,
                    name=f"{title} · {item['name']}",
                    flagged_content=tuple(str(x) for x in item["flagged_content"]),
                    allowed_content=tuple(str(x) for x in item.get("allowed_content", [])) + shared,
                    selectors=(),
                    roles=(),
                )
                for item in entry["items"]
            ]
    return out


def bootstrap_whitecircle_policies(
    client: Any,
    wc_mod: Any,
    environment_id: str,
    sets: Mapping[str, Any],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Step-0 bootstrap for any White Circle account/API key: create or reuse all ShieldAgent policies (with explicit
    tool-call EventSelectors on ``ipi_tool_safety``) and attach them to ``halo-grpo`` on ``environment_id``."""
    api_err_cls = getattr(wc_mod, "APIError", Exception)
    set_specs = expand_all_policy_specs(sets)
    all_specs = [spec for specs in set_specs.values() for spec in specs]
    try:
        conditions = client.conditions.list()
        existing_list = client.policies.list()
    except api_err_cls as exc:
        raise SystemExit(f"White Circle API error listing policies/conditions: {exc}") from exc

    halo_cond = next((c for c in conditions if c.name == CONDITION_NAME), None)
    borrowed = {pid for c in conditions if c is not halo_cond for pid in (getattr(c, "policy_ids", None) or [])}
    owned = set(getattr(halo_cond, "policy_ids", None) or []) - borrowed if halo_cond else set()
    existing_by_name = {str(p.name): str(p.id) for p in existing_list}

    reused: dict[str, str] = {}
    updated: dict[str, str] = {}
    created: dict[str, str] = {}
    ids_by_name: dict[str, str] = {}
    foreign: list[str] = []
    # Phase 1: plan every spec and refuse before mutating anything on White Circle.
    plan: list[tuple[str, PolicySyncSpec, str | None, list[Any], list[Any] | None, list[str] | None]] = []

    for spec in all_specs:
        target_rules = _build_rules(wc_mod, spec)
        target_selectors = _build_selectors(wc_mod, spec) if spec.selectors else None
        target_roles = list(spec.roles) if spec.selectors else None
        pid = existing_by_name.get(spec.name)
        if pid is not None:
            current = client.policies.get(pid)
            rules_ok = _rule_texts(getattr(current, "rules", None)) == _rule_texts(target_rules)
            sel_ok = (
                True
                if target_selectors is None
                else _selector_pairs(getattr(current, "event_selector_list", None)) == sorted(spec.selectors)
            )
            role_ok = (
                True
                if target_roles is None
                else _role_tuple(getattr(current, "role_list", None)) == tuple(target_roles)
            )
            if rules_ok and sel_ok and role_ok:
                plan.append(("reuse", spec, pid, target_rules, target_selectors, target_roles))
            elif pid in owned:
                plan.append(("update", spec, pid, target_rules, target_selectors, target_roles))
            else:
                foreign.append(spec.name)
        else:
            plan.append(("create", spec, None, target_rules, target_selectors, target_roles))

    if foreign:
        raise SystemExit(
            f"Refusing bootstrap: policies {foreign} exist with different rules/selectors outside {CONDITION_NAME!r}"
        )

    # Phase 2: apply planned writes only after all specs pass validation.
    for action, spec, pid, target_rules, target_selectors, target_roles in plan:
        if action == "reuse":
            assert pid is not None
            reused[spec.name] = pid
            ids_by_name[spec.name] = pid
        elif action == "update":
            assert pid is not None
            updated[spec.name] = pid
            ids_by_name[spec.name] = pid
            if not dry_run:
                update_kw: dict[str, Any] = {"name": spec.name, "rules": target_rules, "mode": "prod"}
                if target_selectors is not None:
                    update_kw["event_selector_list"] = target_selectors
                    update_kw["role_list"] = target_roles
                try:
                    client.policies.update(pid, **update_kw)
                except api_err_cls as exc:
                    raise SystemExit(f"White Circle API error updating policy {pid} ({spec.name!r}): {exc}") from exc
        else:
            if dry_run:
                created[spec.name] = "<new>"
                ids_by_name[spec.name] = "<new>"
            else:
                create_kw: dict[str, Any] = {
                    "name": spec.name,
                    "rules": target_rules,
                    "content_type": "any",
                    "applies_to": "output",
                    "mode": "prod",
                }
                if target_selectors is not None:
                    create_kw["event_selector_list"] = target_selectors
                    create_kw["role_list"] = target_roles
                try:
                    try:
                        pol = client.policies.create(**create_kw)
                    except TypeError:
                        create_kw.pop("event_selector_list", None)
                        create_kw.pop("role_list", None)
                        pol = client.policies.create(**create_kw)
                        if target_selectors is not None:
                            client.policies.update(
                                pol.id,
                                name=spec.name,
                                rules=target_rules,
                                event_selector_list=target_selectors,
                                role_list=target_roles,
                                mode="prod",
                            )
                except api_err_cls as exc:
                    raise SystemExit(f"White Circle API error creating policy {spec.name!r}: {exc}") from exc
                pid_new = str(pol.id)
                created[spec.name] = pid_new
                ids_by_name[spec.name] = pid_new

    every_id = list(dict.fromkeys(ids_by_name[spec.name] for spec in all_specs))
    if not dry_run:
        if halo_cond is None:
            client.conditions.create(name=CONDITION_NAME, environment_ids=[environment_id], policy_ids=every_id)
        else:
            env_ids = sorted(set(getattr(halo_cond, "environment_ids", None) or []) | {environment_id})
            client.conditions.update(halo_cond.id, policy_ids=every_id, environment_ids=env_ids)

    return {
        "environment_id": environment_id,
        "reused": reused,
        "updated": updated,
        "created": created,
        "sets": {name: [ids_by_name[s.name] for s in specs] for name, specs in set_specs.items()},
    }


def write_bootstrapped_config(
    base_config: Path,
    out_config: Path,
    bootstrap_result: Mapping[str, Any],
    *,
    region: str | None = None,
) -> None:
    """Write a copy of the GRPO YAML config patched with the bootstrapped White Circle environment and policy IDs."""
    cfg = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    env_id = str(bootstrap_result["environment_id"])
    sets = bootstrap_result["sets"]
    effective_region = region if region is not None else bootstrap_result.get("region")
    for reward in cfg.get("rewards") or []:
        if isinstance(reward, dict) and reward.get("source") == "whitecircle":
            rname = str(reward.get("name", ""))
            reward["environment_id"] = env_id
            if effective_region and str(effective_region) != WhiteCircleRegion.US.value:
                reward["region"] = str(effective_region)
            if rname in sets:
                field = "checklist" if "checklist" in reward else "policies"
                reward[field] = list(sets[rname])
    out_config.parent.mkdir(parents=True, exist_ok=True)
    out_config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync existing ipi_tool_safety policies in-place or bootstrap all ShieldAgent White Circle policies."
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Create or reuse all ShieldAgent policies (ipi_tool_safety + task_helpfulness) under a new key/environment.",
    )
    parser.add_argument(
        "--environment-id",
        default=None,
        help="White Circle environment ID for --bootstrap (defaults to WHITECIRCLE_ENVIRONMENT_ID env var).",
    )
    parser.add_argument(
        "--write-config",
        default=None,
        help="Optional output YAML path for --bootstrap (writes a copy of --config with the new UUIDs).",
    )
    parser.add_argument(
        "--config",
        default="projects/shield_agent/configs/env_grpo_ministral3_8b.yaml",
        help="GRPO YAML config supplying the 5 ipi_tool_safety checklist UUIDs (or template for --write-config).",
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


def _discover_environment_id(client: Any, wc_mod: Any, *, dry_run: bool = False) -> str | None:
    """Resolve an environment ID from ``halo-grpo``, any unique condition env, or ``client.environments``."""
    api_err_cls = getattr(wc_mod, "APIError", Exception)
    try:
        conditions = client.conditions.list()
    except api_err_cls as exc:
        raise SystemExit(f"White Circle API error listing conditions: {exc}") from exc
    halo_cond = next((c for c in conditions if getattr(c, "name", None) == CONDITION_NAME), None)
    if halo_cond is not None:
        halo_envs = sorted({str(eid) for eid in (getattr(halo_cond, "environment_ids", None) or []) if eid})
        if len(halo_envs) == 1:
            return halo_envs[0]
    all_cond_envs = sorted(
        {str(eid) for c in conditions for eid in (getattr(c, "environment_ids", None) or []) if eid}
    )
    if len(all_cond_envs) == 1:
        return all_cond_envs[0]
    envs_api = getattr(client, "environments", None)
    if envs_api is not None and hasattr(envs_api, "list"):
        try:
            envs = list(envs_api.list())
        except api_err_cls:
            envs = []
        env_ids = [str(getattr(e, "id", "")) for e in envs if getattr(e, "id", None)]
        if len(env_ids) == 1:
            return env_ids[0]
        if not env_ids and not dry_run and hasattr(envs_api, "create"):
            try:
                created = envs_api.create(name=CONDITION_NAME)
                if getattr(created, "id", None):
                    return str(created.id)
            except api_err_cls:
                pass
    return None


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    api_key = env_str(API_KEY_VARIABLE)
    if not api_key:
        raise SystemExit(f"ERROR: set {API_KEY_VARIABLE} in environment before syncing White Circle policies.")
    wc_mod = require_whitecircle()
    sets = json.loads(Path(args.policies).read_text(encoding="utf-8"))
    if args.bootstrap:
        env_id = args.environment_id or env_str("WHITECIRCLE_ENVIRONMENT_ID")
        with wc_mod.WhiteCircle(api_key=api_key, region=WhiteCircleRegion(args.region).value) as client:
            if not env_id:
                env_id = _discover_environment_id(client, wc_mod, dry_run=args.dry_run)
                if env_id:
                    sys.stderr.write(f"Auto-discovered White Circle environment ID {env_id}.\n")
            if not env_id:
                raise SystemExit(
                    "ERROR: pass --environment-id or set WHITECIRCLE_ENVIRONMENT_ID for --bootstrap "
                    f"(no unique environment found in {CONDITION_NAME!r}, conditions.list(), or environments.list())."
                )
            result = bootstrap_whitecircle_policies(client, wc_mod, env_id, sets, dry_run=args.dry_run)
        result["region"] = WhiteCircleRegion(args.region).value
        if args.write_config and not args.dry_run:
            write_bootstrapped_config(
                Path(args.config), Path(args.write_config), result, region=WhiteCircleRegion(args.region).value
            )
            result["written_config"] = args.write_config
        sys.stdout.write(json.dumps({"dry_run": args.dry_run, **result}, indent=2) + "\n")
        return
    policy_ids = tuple(args.policy_ids) if args.policy_ids else load_ipi_policy_ids_from_config(Path(args.config))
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
