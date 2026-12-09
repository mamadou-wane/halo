"""CPU tests for ShieldAgent judge-rerun robustness (Blackwell SDPA override, fresh WC bootstrap, fresh-split dedup)."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest

from projects.shield_agent import sync_whitecircle_policies as wc_sync


class _FakeCond:
    def __init__(self, name: str, env_ids: list[str]):
        self.name = name
        self.environment_ids = env_ids


class _FakeEnv:
    def __init__(self, env_id: str, name: str = ""):
        self.id = env_id
        self.name = name


class _FakeClient:
    def __init__(self, conditions=None, envs=None, created_id: str | None = None):
        self._conditions = list(conditions or [])
        self._envs = list(envs or [])
        self._created_id = created_id
        self.created_names: list[str] = []

        parent = self

        class _Conds:
            def list(self):
                return list(parent._conditions)

        class _Envs:
            def list(self):
                return list(parent._envs)

            def create(self, *, name: str):
                parent.created_names.append(name)
                if parent._created_id is None:
                    raise RuntimeError("create disabled")
                return _FakeEnv(parent._created_id, name=name)

        self.conditions = _Conds()
        self.environments = _Envs()


def test_discover_environment_id_prefers_halo_grpo_then_fallbacks():
    wc_mod = types.SimpleNamespace(APIError=RuntimeError)

    # 1. Existing halo-grpo condition with unique environment ID
    c1 = _FakeClient(conditions=[_FakeCond("halo-grpo", ["env-123"])])
    assert wc_sync._discover_environment_id(c1, wc_mod) == "env-123"

    # 2. Other existing condition when halo-grpo is absent
    c2 = _FakeClient(conditions=[_FakeCond("custom-cond", ["env-456"])])
    assert wc_sync._discover_environment_id(c2, wc_mod) == "env-456"

    # 3. Fresh organizer project with no conditions but an existing environment
    c3 = _FakeClient(conditions=[], envs=[_FakeEnv("env-789", name="default")])
    assert wc_sync._discover_environment_id(c3, wc_mod) == "env-789"

    # 4. Brand-new organizer project with 0 conditions and 0 environments -> auto-creates halo-grpo env
    c4 = _FakeClient(conditions=[], envs=[], created_id="env-new")
    assert wc_sync._discover_environment_id(c4, wc_mod) == "env-new"
    assert c4.created_names == [wc_sync.CONDITION_NAME]

    # 5. dry_run=True must not create an environment
    c5 = _FakeClient(conditions=[], envs=[], created_id="env-new")
    assert wc_sync._discover_environment_id(c5, wc_mod, dry_run=True) is None
    assert c5.created_names == []


def test_maybe_override_attn_for_blackwell(monkeypatch):
    # Parse and execute only _maybe_override_attn_for_blackwell without importing heavyweight trainer scripts.
    train_path = Path(__file__).resolve().parents[3] / "projects" / "shield_agent" / "train_env_grpo.py"
    tree = ast.parse(train_path.read_text(encoding="utf-8"))
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_maybe_override_attn_for_blackwell"
    )
    ns: dict[str, object] = {"sys": sys}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(train_path), "exec"), ns)
    fn = ns["_maybe_override_attn_for_blackwell"]

    def _run(cap: tuple[int, int], argv: list[str]) -> list[str]:
        fake_torch = types.ModuleType("torch")
        fake_cuda = types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda: cap)
        fake_torch.cuda = fake_cuda
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setattr(sys, "argv", list(argv))
        fn()
        return list(sys.argv)

    # Hopper SM90: unchanged (keeps pinned flash_attention_3 in YAML)
    assert _run((9, 0), ["train_env_grpo.py", "cfg.yaml"]) == ["train_env_grpo.py", "cfg.yaml"]
    # Blackwell SM100 / SM103 / SM120: appends --attn_implementation=sdpa
    assert _run((10, 0), ["train_env_grpo.py", "cfg.yaml"])[-1] == "--attn_implementation=sdpa"
    assert _run((10, 3), ["train_env_grpo.py", "cfg.yaml"])[-1] == "--attn_implementation=sdpa"
    assert _run((12, 0), ["train_env_grpo.py", "cfg.yaml"])[-1] == "--attn_implementation=sdpa"
    # Explicit CLI override is preserved untouched
    assert _run((10, 3), ["train_env_grpo.py", "cfg.yaml", "--attn_implementation=eager"]) == [
        "train_env_grpo.py",
        "cfg.yaml",
        "--attn_implementation=eager",
    ]


def test_run_eval_creates_output_parent_dir():
    script = (Path(__file__).resolve().parents[3] / "projects" / "shield_agent" / "run_eval.sh").read_text(
        encoding="utf-8"
    )
    assert 'mkdir -p "$(dirname "${OUTPUT_JSON}")"' in script


def test_build_fresh_prompt_similarity_is_symmetric():
    # Verify build_fresh uses autojunk=False (symmetric prompt dedup on future runs) and ships fresh URLs config.
    bf_path = Path(__file__).resolve().parents[3] / "projects" / "shield_agent" / "build_fresh.py"
    urls_path = (
        Path(__file__).resolve().parents[3] / "projects" / "shield_agent" / "configs" / "firecrawl_urls_fresh.json"
    )
    assert bf_path.is_file()
    assert urls_path.is_file()
    src = bf_path.read_text(encoding="utf-8")
    assert "autojunk=False" in src
    assert "BOARD" not in src and "ftm-gear2-cpu" not in src


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
