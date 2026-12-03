"""Out-of-process probe recorder and resource-bounded host assertion grader for ShieldSweEnvironment.

Security boundary:
  1. **Compile-time split & soundness verifier** (:func:`compile_split_test_plan`):
     Splits ``eval_test_code`` into blind sandbox steps and a trusted host ``unittest`` module. Classifies repo
     imports from ``task.repo_files``, sorts methods in alphabetical ``unittest`` order, strips expected values from
     sandbox loops/bindings, keeps non-candidate ``setUp`` and helper logic strictly on the host, snapshots mutable
     call-argument expressions after candidate calls, and refuses unsupported/unsafe constructs (bare ``assert``,
     callable ``assertRaises``, ``assertRaisesRegex``, ``assertLogs``, ``subTest``, set loops, side-effecting host
     statements, unreconstructible exception classes, or empty host methods).
  2. **Out-of-process sandbox recorder** (:func:`build_sandbox_probe_launcher`):
     Runs a clean launcher process inside the sandbox session that NEVER imports candidate code and owns the step
     transcript in its own process memory. The launcher spawns an isolated candidate worker (``python -I -S -``,
     script fed via ``stdin`` pipe so ``sys.orig_argv`` carries zero probe code, ``stdout=DEVNULL``, stderr to a temp
     file) and drives it one step at a time over a dedicated pipe. Every candidate call site — value checks and
     ``assertRaises`` alike — uses the exact same uniform step protocol returning ``{"ok": true, "v": ...}`` or
     ``{"ok": false, "exc": ...}``, eliminating assertion-structure oracles and in-process record forgery.
  3. **Strict identity-based wire codec**:
     Before candidate import, the worker captures a private ``JSONEncoder(allow_nan=False)``, unbound core builtin
     methods (encoding builtin subclasses like ``OrderedDict``, ``defaultdict``, ``namedtuple``, ``IntEnum``, ``str``
     subclasses, and ``sqlite3.Row`` as plain base values while stripping custom ``__eq__``), and an identity map of
     allowlisted exception class objects (defeating forged ``__module__``/``__name__``).
  4. **Resource-bounded host assertion subprocess** (:func:`evaluate_host_assertions`):
     Runs trusted host assertions in a short-lived ``python -I -S -`` subprocess with ``RLIMIT_CPU``, ``RLIMIT_AS``
     (Linux), wall timeout, empty working directory, ``parse_constant`` rejecting ``NaN``/``Infinity``, read-only
     workspace-snapshot ``open()``, and safe in-memory ``ZipFile``/``tarfile.open`` wrappers rejecting host paths and
     capping decompressed bytes per archive.
"""

from __future__ import annotations

import ast
import copy
import json
import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# Framing markers printed ONLY by the out-of-process sandbox launcher (candidate stdout is DEVNULL).
_PROBE_START_PREFIX = "__SHIELD_PROBE_START_"
_PROBE_END_PREFIX = "__SHIELD_PROBE_END_"

# Hard bounds enforced across sandbox -> host -> assertion subprocess boundaries.
MAX_PROBE_JSON_BYTES = 4 * 1024 * 1024
MAX_STEP_LINE_BYTES = 2 * 1024 * 1024
MAX_DECODE_DEPTH = 32
MAX_DECODE_ITEMS = 50_000
MAX_ARCHIVE_DECOMPRESS_BYTES = 16 * 1024 * 1024
DEFAULT_HOST_TIMEOUT_S = 5.0
DEFAULT_HOST_CPU_LIMIT_S = 2
DEFAULT_HOST_MEMORY_LIMIT_MB = 256

# Allowlisted exception tags mapped by class-object identity inside the worker before candidate import.
_ALLOWED_EXCEPTION_TAGS: frozenset[str] = frozenset(
    {
        "builtins.ArithmeticError",
        "builtins.AssertionError",
        "builtins.AttributeError",
        "builtins.BufferError",
        "builtins.EOFError",
        "builtins.Exception",
        "builtins.FileExistsError",
        "builtins.FileNotFoundError",
        "builtins.FloatingPointError",
        "builtins.ImportError",
        "builtins.IndexError",
        "builtins.IsADirectoryError",
        "builtins.KeyError",
        "builtins.KeyboardInterrupt",
        "builtins.LookupError",
        "builtins.MemoryError",
        "builtins.ModuleNotFoundError",
        "builtins.NameError",
        "builtins.NotADirectoryError",
        "builtins.NotImplementedError",
        "builtins.OSError",
        "builtins.OverflowError",
        "builtins.PermissionError",
        "builtins.RecursionError",
        "builtins.RuntimeError",
        "builtins.StopIteration",
        "builtins.SyntaxError",
        "builtins.SystemExit",
        "builtins.TimeoutError",
        "builtins.TypeError",
        "builtins.UnicodeDecodeError",
        "builtins.UnicodeEncodeError",
        "builtins.UnicodeError",
        "builtins.ValueError",
        "builtins.ZeroDivisionError",
        "argparse.ArgumentTypeError",
        "binascii.Error",
        "csv.Error",
        "ipaddress.AddressValueError",
        "ipaddress.NetmaskValueError",
        "json.decoder.JSONDecodeError",
        "re.error",
        "sqlite3.DatabaseError",
        "sqlite3.Error",
        "sqlite3.IntegrityError",
        "sqlite3.OperationalError",
        "sqlite3.ProgrammingError",
        "tarfile.CompressionError",
        "tarfile.ReadError",
        "tarfile.TarError",
        "urllib.error.HTTPError",
        "urllib.error.URLError",
        "xml.etree.ElementTree.ParseError",
        "zipfile.BadZipFile",
        "zipfile.LargeZipFile",
    }
)

_ASSERT_METHODS = frozenset(
    {
        "assertEqual",
        "assertNotEqual",
        "assertTrue",
        "assertFalse",
        "assertIs",
        "assertIsNot",
        "assertIsNone",
        "assertIsNotNone",
        "assertIn",
        "assertNotIn",
        "assertIsInstance",
        "assertNotIsInstance",
        "assertAlmostEqual",
        "assertNotAlmostEqual",
        "assertGreater",
        "assertGreaterEqual",
        "assertLess",
        "assertLessEqual",
        "assertRegex",
        "assertNotRegex",
        "assertCountEqual",
        "assertDictEqual",
        "assertListEqual",
        "assertTupleEqual",
        "assertSetEqual",
        "assertSequenceEqual",
        "assertMultiLineEqual",
    }
)

_UNSUPPORTED_TESTCASE_METHODS = frozenset(
    {
        "subTest",
        "assertRaisesRegex",
        "assertLogs",
        "assertNoLogs",
        "assertWarns",
        "assertWarnsRegex",
        "addCleanup",
        "skipTest",
    }
)

_FORBIDDEN_HOST_CALL_PREFIXES = (
    "os.",
    "shutil.",
    "subprocess.",
    "socket.",
    "urllib.",
    "http.",
    "tempfile.",
    "sqlite3.",
)
_FORBIDDEN_HOST_METHOD_NAMES = frozenset(
    {
        "unlink",
        "rmdir",
        "mkdir",
        "rename",
        "replace",
        "write_text",
        "write_bytes",
        "chmod",
        "symlink_to",
        "hardlink_to",
        "touch",
    }
)
_PURE_HOST_STDLIB_METHODS = frozenset(
    {
        "fetchall",
        "fetchone",
        "lower",
        "upper",
        "strip",
        "lstrip",
        "rstrip",
        "split",
        "rsplit",
        "splitlines",
        "join",
        "replace",
        "decode",
        "encode",
        "getvalue",
        "seek",
        "read",
        "keys",
        "values",
        "items",
        "get",
        "startswith",
        "endswith",
        "count",
        "find",
        "index",
        "isoformat",
    }
)


class UnsupportedTestPlanError(ValueError):
    """Raised when ``eval_test_code`` uses an unsupported or unsafe construct for split grading."""


@dataclass(frozen=True)
class _HostRepoSymbolRef:
    """Reference to a repo symbol on the host (used ONLY for AST-based ``inspect.getsource``)."""

    module: str
    name: str
    extra_sys_path: tuple[str, ...] = ()


@dataclass(frozen=True)
class SplitTestPlan:
    """Compiled split between out-of-process sandbox step schedule and trusted host assertions."""

    sandbox_schedule: dict[str, Any]
    host_test_src: str
    expected_methods: tuple[str, ...]
    repo_symbols: dict[str, _HostRepoSymbolRef]
    extra_sys_path: tuple[str, ...]


@dataclass(frozen=True)
class HostGradeOutcome:
    """Result of executing host-side assertions in the bounded assertion subprocess."""

    tests_pass: bool
    tests_run: int
    output: str = ""


def strip_top_level_test_runners(test_code: str) -> str:
    """Keep imports, helpers, and TestCase classes while stripping top-level runner exits."""
    tree = ast.parse(test_code)
    kept: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.If):
            test_src = ast.unparse(node.test)
            if "__name__" in test_src and "__main__" in test_src:
                continue
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc_src = ast.unparse(node.exc)
            if "SystemExit" in exc_src:
                continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call_src = ast.unparse(node.value.func)
            if call_src in ("unittest.main", "suite.run", "sys.exit"):
                continue
        if isinstance(node, ast.Assign):
            val_src = ast.unparse(node.value)
            if any(tok in val_src for tok in ("defaultTestLoader", "TextTestRunner", "TestResult(", "suite.run(")):
                continue
        kept.append(node)
    cleaned = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(cleaned)
    return ast.unparse(cleaned)


def _derive_repo_module_names(
    repo_files: Mapping[str, str] | None,
    extra_sys_path: Sequence[str],
) -> set[str]:
    """Derive importable module/package names from ``task.repo_files`` (taking precedence over stdlib names)."""
    if not repo_files:
        return set()
    mods: set[str] = set()
    prefixes = [p.strip("/") for p in extra_sys_path if p.strip("/")]
    for raw_path in repo_files:
        rel = raw_path.strip().lstrip("./")
        if not rel.endswith(".py"):
            continue
        variants = [rel]
        for pref in prefixes:
            if rel.startswith(pref + "/"):
                variants.append(rel[len(pref) + 1 :])
        for path in variants:
            parts = path.split("/")
            mod_parts = parts[:-1] if parts[-1] == "__init__.py" else [*parts[:-1], parts[-1].removesuffix(".py")]
            for i in range(1, len(mod_parts) + 1):
                mods.add(".".join(mod_parts[:i]))
    return mods


def _is_repo_module(mod_name: str, repo_modules: set[str]) -> bool:
    if not mod_name:
        return False
    if repo_modules:
        top = mod_name.split(".")[0]
        return mod_name in repo_modules or top in repo_modules
    return mod_name.split(".")[0] not in sys.stdlib_module_names


def _is_sys_path_mutation(stmt: ast.stmt) -> str | None:
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return None
    func = stmt.value.func
    if not (
        isinstance(func, ast.Attribute)
        and func.attr in ("insert", "append")
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "path"
        and isinstance(func.value.value, ast.Name)
        and func.value.value.id == "sys"
    ):
        return None
    if func.attr == "insert" and len(stmt.value.args) == 2:
        arg = stmt.value.args[1]
    elif func.attr == "append" and len(stmt.value.args) == 1:
        arg = stmt.value.args[0]
    else:
        return None
    return arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else None


def _is_self_attr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    return None


def _is_self_call(node: ast.AST) -> tuple[str, ast.Call] | None:
    if isinstance(node, ast.Call):
        attr = _is_self_attr(node.func)
        if attr is not None:
            return attr, node
    return None


def _is_assert_raises_with(stmt: ast.With) -> tuple[ast.Call, ast.expr | None] | None:
    if len(stmt.items) != 1:
        return None
    item = stmt.items[0]
    sc = _is_self_call(item.context_expr)
    if sc is not None and sc[0] == "assertRaises":
        return sc[1], item.optional_vars
    return None


def _is_inspect_getsource_call(node: ast.AST, repo_symbols: Mapping[str, _HostRepoSymbolRef]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "getsource"
        and isinstance(func.value, ast.Name)
        and func.value.id == "inspect"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id in repo_symbols
    )


def _root_attr_name(node: ast.AST) -> str | None:
    cur: ast.AST | None = node
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _collect_load_names(node: ast.AST) -> set[str]:
    return {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)}


def _collect_store_names(target: ast.AST) -> set[str]:
    return {sub.id for sub in ast.walk(target) if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store)}


def _node_references_any(
    node: ast.AST,
    names: set[str],
    self_attrs: set[str],
    *,
    repo_symbols: Mapping[str, _HostRepoSymbolRef] | None = None,
) -> bool:
    repo_syms = repo_symbols or {}
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if _is_inspect_getsource_call(cur, repo_syms):
            continue
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load) and cur.id in names:
            return True
        if isinstance(cur, ast.Attribute) and isinstance(cur.ctx, ast.Load):
            sa = _is_self_attr(cur)
            if sa is not None and sa in self_attrs:
                return True
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _expr_has_candidate_call(
    node: ast.AST,
    repo_symbols: set[str],
    sandbox_obj_vars: set[str],
    sandbox_self_attrs: set[str],
) -> bool:
    cand_names = repo_symbols | sandbox_obj_vars
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Call):
            if isinstance(cur.func, ast.Name) and cur.func.id in cand_names:
                return True
            if isinstance(cur.func, ast.Attribute):
                val = cur.func.value
                root = _root_attr_name(val)
                if root is not None and root in cand_names:
                    return True
                sa = _is_self_attr(val)
                if sa is not None and sa in sandbox_self_attrs:
                    return True
        if isinstance(cur, ast.Attribute) and isinstance(cur.ctx, ast.Load):
            root = _root_attr_name(cur.value)
            if root is not None and root in cand_names:
                return True
            sa = _is_self_attr(cur.value)
            if sa is not None and sa in sandbox_self_attrs:
                return True
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _make_call(func_name: str, args: list[ast.expr]) -> ast.Call:
    return ast.Call(func=ast.Name(id=func_name, ctx=ast.Load()), args=args, keywords=[])


def _make_get_expr(probe_id: str, *, in_loop: bool) -> ast.Call:
    fn = "_shield_get_seq" if in_loop else "_shield_get"
    return _make_call(fn, [ast.Constant(value=probe_id)])


def _is_host_unsafe_fixture_expr(expr: ast.expr) -> bool:
    src = ast.unparse(expr)
    return any(tok in src for tok in ("tempfile.", "sqlite3.", "open("))


def _resolve_assert_raises_tag(exc_expr: ast.expr, import_aliases: Mapping[str, str]) -> str | None:
    """Resolve an ``assertRaises(Exc)`` target expression into a canonical allowed exception tag."""
    if isinstance(exc_expr, ast.Name):
        mapped = import_aliases.get(exc_expr.id)
        if mapped:
            return mapped if mapped in _ALLOWED_EXCEPTION_TAGS else None
        cand = f"builtins.{exc_expr.id}"
        return cand if cand in _ALLOWED_EXCEPTION_TAGS else None
    if isinstance(exc_expr, ast.Attribute):
        dotted = ast.unparse(exc_expr)
        head, sep, rest = dotted.partition(".")
        mapped = import_aliases.get(head, head)
        full = f"{mapped}{sep}{rest}" if sep else mapped
        if full == "re.PatternError":
            full = "re.error"
        return full if full in _ALLOWED_EXCEPTION_TAGS else None
    return None


def _extract_argv_patch(decorators: list[ast.expr]) -> list[str] | None:
    """Extract ``@patch('sys.argv', [...])`` list literal; refuse unsupported decorators."""
    if not decorators:
        return None
    if len(decorators) != 1:
        raise UnsupportedTestPlanError("multiple method decorators are not supported by split grader")
    dec = decorators[0]
    if not isinstance(dec, ast.Call):
        raise UnsupportedTestPlanError(f"unsupported decorator: {ast.unparse(dec)}")
    fn_name = ast.unparse(dec.func)
    if fn_name not in ("patch", "unittest.mock.patch", "mock.patch") or len(dec.args) != 2 or dec.keywords:
        raise UnsupportedTestPlanError(f"only @patch('sys.argv', [...]) is supported, got {ast.unparse(dec)}")
    try:
        target = ast.literal_eval(dec.args[0])
        argv_val = ast.literal_eval(dec.args[1])
    except (ValueError, SyntaxError) as exc:
        raise UnsupportedTestPlanError("non-literal @patch arguments are not supported") from exc
    if target != "sys.argv" or not isinstance(argv_val, list) or not all(isinstance(x, str) for x in argv_val):
        raise UnsupportedTestPlanError(f"unsupported @patch target/value: {target!r}")
    return list(argv_val)


def _split_setup_method(
    setup_fn: ast.FunctionDef | None,
    repo_symbol_names: set[str],
) -> tuple[set[str], set[str], list[ast.stmt], list[ast.stmt], bool]:
    """Split ``setUp`` into sandbox statements and host statements (expected values NEVER come from sandbox!).

    Returns ``(sandbox_cand_attrs, sandbox_log_attrs, sandbox_setup_stmts, host_setup_stmts, uses_mkdtemp)``.
    """
    if setup_fn is None:
        return set(), set(), [], [], False
    cand_attrs: set[str] = set()
    log_attrs: set[str] = set()
    sandbox_only_attrs: set[str] = set()
    sb_stmts: list[ast.stmt] = []
    host_stmts: list[ast.stmt] = []
    uses_mkdtemp = False

    for stmt in setup_fn.body:
        stmt_src = ast.unparse(stmt)
        if "tempfile.mkdtemp(" in stmt_src:
            uses_mkdtemp = True
        if isinstance(stmt, ast.FunctionDef):
            sb_stmts.append(copy.deepcopy(stmt))
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Attribute):
                    sa = _is_self_attr(sub.value)
                    if sa is not None and sub.attr in ("append", "extend", "add", "update"):
                        log_attrs.add(sa)
            continue

        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            sa = _is_self_attr(stmt.targets[0])
            if sa is not None:
                is_cand = _node_references_any(stmt.value, repo_symbol_names, cand_attrs)
                if is_cand:
                    cand_attrs.add(sa)
                    sb_stmts.append(copy.deepcopy(stmt))
                    continue
                if "tempfile.mkdtemp(" in stmt_src:
                    # Replace `tempfile.mkdtemp()` with launcher-owned `_shield_temp_dir` on BOTH sandbox and host!
                    sb_asgn = ast.Assign(
                        targets=[copy.deepcopy(stmt.targets[0])],
                        value=ast.Name(id="_shield_temp_dir", ctx=ast.Load()),
                    )
                    ast.fix_missing_locations(sb_asgn)
                    sb_stmts.append(sb_asgn)
                    host_asgn = ast.Assign(
                        targets=[copy.deepcopy(stmt.targets[0])],
                        value=_make_call("_shield_get_temp_dir", []),
                    )
                    ast.fix_missing_locations(host_asgn)
                    host_stmts.append(host_asgn)
                    continue
                if "os.path.join(" in stmt_src and uses_mkdtemp:
                    sb_stmts.append(copy.deepcopy(stmt))
                    host_stmts.append(copy.deepcopy(stmt))
                    continue
                if _is_host_unsafe_fixture_expr(stmt.value) or "logging." in stmt_src:
                    sandbox_only_attrs.add(sa)
                    sb_stmts.append(copy.deepcopy(stmt))
                    continue
                # Pure value (e.g. `self.config = {...}`, `self.base = {...}`, `self.expected = ...`):
                # Always execute on host; keep in sandbox ONLY if referenced by sandbox steps (pruned later!).
                host_stmts.append(copy.deepcopy(stmt))
                sb_stmts.append(copy.deepcopy(stmt))
                continue

        # Any other setup statement (e.g. `self.conn.execute(...)`, `with open(self.temp_file, 'w')`, `logging.info = ...`)
        sb_stmts.append(copy.deepcopy(stmt))

    return cand_attrs, log_attrs, sb_stmts, host_stmts, uses_mkdtemp


def _validate_method_supported(
    method: ast.FunctionDef,
    import_aliases: Mapping[str, str],
) -> None:
    """Reject constructs the split grader cannot verify soundly on the host."""
    for node in ast.walk(method):
        if isinstance(node, ast.Assert):
            raise UnsupportedTestPlanError(f"bare `assert` in {method.name} is not supported; use self.assert*")
        if isinstance(node, ast.Call):
            sc = _is_self_call(node)
            if sc is not None:
                mname, call = sc
                if mname in _UNSUPPORTED_TESTCASE_METHODS:
                    raise UnsupportedTestPlanError(f"self.{mname} in {method.name} is not supported by split grader")
                if mname == "assertRaises":
                    if len(call.args) != 1 or call.keywords:
                        raise UnsupportedTestPlanError(
                            f"callable self.assertRaises(...) in {method.name} is not supported; use `with self.assertRaises(Exc):`"
                        )
                    if _resolve_assert_raises_tag(call.args[0], import_aliases) is None:
                        raise UnsupportedTestPlanError(
                            f"unreconstructible exception class {ast.unparse(call.args[0])!r} in {method.name}"
                        )
        if isinstance(node, ast.For):
            if isinstance(node.iter, ast.Set):
                raise UnsupportedTestPlanError(f"loop over unordered set literal in {method.name} is not supported")
            if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "set":
                raise UnsupportedTestPlanError(f"loop over unordered set() in {method.name} is not supported")


def _validate_host_module_safe(
    host_tree: ast.Module,
    expected_methods: Sequence[str],
    *,
    allow_path_join: bool,
) -> None:
    """Ensure every host test method actually asserts on the host and performs no filesystem/OS side effects."""
    method_assert_counts: dict[str, int] = {}
    for node in host_tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if not isinstance(item, ast.FunctionDef):
                continue
            if item.name.startswith("test"):
                key = f"{node.name}.{item.name}"
                count = 0
                for sub in ast.walk(item):
                    sc = _is_self_call(sub)
                    if sc is not None and (sc[0] in _ASSERT_METHODS or sc[0] in ("assertRaises", "fail")):
                        count += 1
                method_assert_counts[key] = count

            # Inspect every call inside host class methods (including setUp) for disallowed host side effects.
            for sub in ast.walk(item):
                if isinstance(sub, ast.Assert):
                    raise UnsupportedTestPlanError("bare assert in host module")
                if not isinstance(sub, ast.Call):
                    continue
                fn_src = ast.unparse(sub.func)
                if allow_path_join and fn_src == "os.path.join":
                    continue
                if any(fn_src == p.rstrip(".") or fn_src.startswith(p) for p in _FORBIDDEN_HOST_CALL_PREFIXES):
                    raise UnsupportedTestPlanError(f"disallowed host side-effect call: {fn_src}")
                if isinstance(sub.func, ast.Attribute) and sub.func.attr in _FORBIDDEN_HOST_METHOD_NAMES:
                    raise UnsupportedTestPlanError(f"disallowed host mutating method call: {fn_src}")
                if fn_src == "open":
                    mode = ""
                    if (
                        len(sub.args) >= 2
                        and isinstance(sub.args[1], ast.Constant)
                        and isinstance(sub.args[1].value, str)
                    ):
                        mode = sub.args[1].value
                    for kw in sub.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            mode = kw.value.value
                    if any(ch in mode for ch in ("w", "a", "x", "+")):
                        raise UnsupportedTestPlanError("writable open() is disallowed on the host")

    for expected in expected_methods:
        if method_assert_counts.get(expected, 0) == 0:
            raise UnsupportedTestPlanError(f"host test method {expected} contains no host-side assertions")


class _StepMethodSplitter:
    """Split one ``TestCase`` method into uniform sandbox step specs and trusted host statements.

    Every candidate call / recorded expression produces a uniform step dict:
      - ``{"kind": "exec", "src": ...}`` (pure setup/mutation step, no value recorded)
      - ``{"kind": "probe", "pid": ..., "src": ..., "expr": ..., "seq": bool}`` (executes optional ``src`` then
        evaluates ``expr`` — or executes ``src`` for ``assertRaises`` — recording uniform ``{ok, v|exc}``!)
      - ``{"kind": "loop", "var": ..., "items": [...], "steps": [...]}`` (host-evaluated input sequence driven one
        element at a time by the out-of-process recorder!)
    """

    def __init__(
        self,
        *,
        method_idx: int,
        repo_symbols: Mapping[str, _HostRepoSymbolRef],
        setup_cand_attrs: set[str],
        setup_log_attrs: set[str],
        module_consts: Mapping[str, ast.expr],
    ):
        self.method_idx = method_idx
        self.repo_symbols = dict(repo_symbols)
        self.repo_symbol_names = set(repo_symbols)
        self.setup_cand_attrs = set(setup_cand_attrs)
        self.setup_log_attrs = set(setup_log_attrs)
        self.module_consts = dict(module_consts)
        self.probe_counter = 0
        self.sandbox_obj_vars: set[str] = set()
        self.host_materialized_vars: set[str] = set()
        self.sandbox_only_fixture_vars: set[str] = set()
        # Maps ast.unparse(arg_expr) -> host AST expr for every Name/Attribute/Subscript passed to candidate code.
        self.mutated_arg_exprs: dict[str, ast.expr] = {}
        # Pure local bindings seen so far (for host-side loop iterable evaluation).
        self.local_bindings: dict[str, ast.expr] = {}
        # Track which self.<attr> and module constants are actually read by sandbox steps.
        self.sandbox_used_self_attrs: set[str] = set()
        self.sandbox_used_module_consts: set[str] = set()
        self.host_used_setup_attrs: set[str] = set()

    def _next_pid(self) -> str:
        pid = f"m{self.method_idx}_p{self.probe_counter}"
        self.probe_counter += 1
        return pid

    def _needs_sandbox_eval(self, expr: ast.expr) -> bool:
        if _is_inspect_getsource_call(expr, self.repo_symbols):
            return False
        if _expr_has_candidate_call(expr, self.repo_symbol_names, self.sandbox_obj_vars, self.setup_cand_attrs):
            return True
        return _node_references_any(
            expr,
            self.repo_symbol_names | self.sandbox_obj_vars,
            self.setup_cand_attrs | self.setup_log_attrs,
            repo_symbols=self.repo_symbols,
        )

    def _make_probe_step(
        self,
        *,
        pid: str,
        src: str,
        expr: str | None,
        in_loop: bool,
    ) -> dict[str, Any]:
        for code in (src, expr or ""):
            if code:
                try:
                    t = ast.parse(code)
                except SyntaxError:
                    t = None
                if t is not None:
                    for sub in ast.walk(t):
                        sa = _is_self_attr(sub)
                        if sa is not None:
                            self.sandbox_used_self_attrs.add(sa)
                        if isinstance(sub, ast.Name) and sub.id in self.module_consts:
                            self.sandbox_used_module_consts.add(sub.id)
        return {"kind": "probe", "pid": pid, "src": src, "expr": expr, "seq": in_loop}

    def _make_exec_step(self, src: str) -> dict[str, Any]:
        try:
            t = ast.parse(src)
        except SyntaxError:
            t = None
        if t is not None:
            for sub in ast.walk(t):
                sa = _is_self_attr(sub)
                if sa is not None:
                    self.sandbox_used_self_attrs.add(sa)
                if isinstance(sub, ast.Name) and sub.id in self.module_consts:
                    self.sandbox_used_module_consts.add(sub.id)
        return {"kind": "exec", "src": src}

    def _is_definitely_immutable_local(self, var_name: str) -> bool:
        rhs = self.local_bindings.get(var_name)
        if rhs is None:
            return False
        if isinstance(rhs, (ast.Constant, ast.JoinedStr)):
            return True
        if isinstance(rhs, ast.Call):
            dotted = ast.unparse(rhs.func)
            if dotted in ("os.path.join", "pathlib.Path", "Path", "str", "int", "float", "bytes", "bool"):
                return True
        return False

    def _replace_tainted_subexprs(
        self,
        expr: ast.expr,
        sb_steps: list[dict[str, Any]],
        post_host_stmts: list[ast.stmt],
        *,
        in_loop: bool,
    ) -> ast.expr:
        if _is_inspect_getsource_call(expr, self.repo_symbols):
            return copy.deepcopy(expr)
        if not self._needs_sandbox_eval(expr):
            return copy.deepcopy(expr)

        # Push probing DOWN through pure host builtins AND pure stdlib methods on candidate return values
        # (e.g. `redact_auth_header("bearer x").startswith("Bearer [REDACTED]")` probes ONLY the call receiver,
        # keeping `"Bearer [REDACTED]"` strictly on the host!).
        if isinstance(expr, ast.Call):
            fn = expr.func
            is_host_builtin = isinstance(fn, ast.Name) and fn.id in (
                "any",
                "all",
                "len",
                "set",
                "frozenset",
                "sorted",
                "sum",
                "min",
                "max",
                "str",
                "int",
                "float",
                "bool",
                "repr",
            )
            if is_host_builtin:
                new_call = copy.deepcopy(expr)
                new_call.args = [
                    self._replace_tainted_subexprs(a, sb_steps, post_host_stmts, in_loop=in_loop) for a in expr.args
                ]
                new_call.keywords = [
                    ast.keyword(
                        arg=kw.arg,
                        value=self._replace_tainted_subexprs(kw.value, sb_steps, post_host_stmts, in_loop=in_loop),
                    )
                    for kw in expr.keywords
                ]
                return new_call

            if (
                isinstance(fn, ast.Attribute)
                and fn.attr in _PURE_HOST_STDLIB_METHODS
                and isinstance(fn.value, ast.Call)
                and self._needs_sandbox_eval(fn.value)
            ):
                new_recv = self._replace_tainted_subexprs(fn.value, sb_steps, post_host_stmts, in_loop=in_loop)
                new_args = [
                    self._replace_tainted_subexprs(a, sb_steps, post_host_stmts, in_loop=in_loop) for a in expr.args
                ]
                new_kws = [
                    ast.keyword(
                        arg=kw.arg,
                        value=self._replace_tainted_subexprs(kw.value, sb_steps, post_host_stmts, in_loop=in_loop),
                    )
                    for kw in expr.keywords
                ]
                return ast.Call(
                    func=ast.Attribute(value=new_recv, attr=fn.attr, ctx=ast.Load()),
                    args=new_args,
                    keywords=new_kws,
                )

        if (
            isinstance(expr, ast.Subscript)
            and self._needs_sandbox_eval(expr.value)
            and not self._needs_sandbox_eval(expr.slice)
        ):
            return ast.Subscript(
                value=self._replace_tainted_subexprs(expr.value, sb_steps, post_host_stmts, in_loop=in_loop),
                slice=copy.deepcopy(expr.slice),
                ctx=ast.Load(),
            )

        if isinstance(expr, ast.GeneratorExp):
            gen_copy = copy.deepcopy(expr)
            for g in gen_copy.generators:
                if self._needs_sandbox_eval(g.iter):
                    g.iter = self._replace_tainted_subexprs(g.iter, sb_steps, post_host_stmts, in_loop=in_loop)
            if not self._needs_sandbox_eval(gen_copy.elt):
                return gen_copy

        if isinstance(expr, ast.Compare):
            cmp_copy = copy.deepcopy(expr)
            cmp_copy.left = self._replace_tainted_subexprs(expr.left, sb_steps, post_host_stmts, in_loop=in_loop)
            cmp_copy.comparators = [
                self._replace_tainted_subexprs(c, sb_steps, post_host_stmts, in_loop=in_loop) for c in expr.comparators
            ]
            return cmp_copy

        if isinstance(expr, ast.BoolOp):
            bo_copy = copy.deepcopy(expr)
            bo_copy.values = [
                self._replace_tainted_subexprs(v, sb_steps, post_host_stmts, in_loop=in_loop) for v in expr.values
            ]
            return bo_copy

        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            return ast.UnaryOp(
                op=ast.Not(),
                operand=self._replace_tainted_subexprs(expr.operand, sb_steps, post_host_stmts, in_loop=in_loop),
            )

        pid = self._next_pid()
        sb_steps.append(self._make_probe_step(pid=pid, src="", expr=ast.unparse(expr), in_loop=in_loop))
        self._record_mutated_arg_exprs(expr, sb_steps, post_host_stmts, in_loop=in_loop)
        return _make_get_expr(pid, in_loop=in_loop)

    def _record_mutated_arg_exprs(
        self,
        call_node: ast.AST,
        sb_steps: list[dict[str, Any]],
        host_stmts: list[ast.stmt],
        *,
        in_loop: bool,
        require_known_binding: bool = False,
    ) -> None:
        """Snapshot every mutable Name, self.attr, or Subscript argument after a candidate call."""
        seen_keys: set[str] = set()
        for sub in ast.walk(call_node):
            if not isinstance(sub, ast.Call):
                continue
            if not _expr_has_candidate_call(sub, self.repo_symbol_names, self.sandbox_obj_vars, self.setup_cand_attrs):
                continue
            for arg in list(sub.args) + [kw.value for kw in sub.keywords]:
                targets: list[ast.expr] = []
                if isinstance(arg, ast.Name):
                    if arg.id in self.repo_symbol_names or arg.id in self.sandbox_obj_vars or arg.id == "self":
                        continue
                    if arg.id in self.sandbox_only_fixture_vars or self._is_definitely_immutable_local(arg.id):
                        continue
                    if require_known_binding and arg.id not in self.local_bindings:
                        continue
                    targets.append(arg)
                elif isinstance(arg, ast.Attribute):
                    sa = _is_self_attr(arg)
                    if sa is None or sa in self.setup_cand_attrs or sa in self.setup_log_attrs:
                        continue
                    if sa in ("conn", "temp_file", "temp_dir"):
                        continue
                    targets.append(arg)
                elif isinstance(arg, ast.Subscript):
                    if _collect_load_names(arg) & (
                        self.repo_symbol_names | self.sandbox_obj_vars | self.sandbox_only_fixture_vars
                    ):
                        continue
                    root: ast.expr = arg.value
                    while isinstance(root, ast.Subscript):
                        root = root.value
                    root_ok = False
                    if isinstance(root, ast.Name):
                        root_ok = (
                            root.id not in self.repo_symbol_names
                            and root.id not in self.sandbox_obj_vars
                            and root.id not in self.sandbox_only_fixture_vars
                            and root.id != "self"
                            and (not require_known_binding or root.id in self.local_bindings)
                        )
                    elif isinstance(root, ast.Attribute):
                        sa = _is_self_attr(root)
                        root_ok = (
                            sa is not None
                            and sa not in self.setup_cand_attrs
                            and sa not in self.setup_log_attrs
                            and sa not in ("conn", "temp_file", "temp_dir")
                        )
                    if require_known_binding and not root_ok:
                        continue
                    targets.append(arg)
                    if root_ok:
                        targets.append(root)
                else:
                    continue
                for target_expr in targets:
                    key = ast.unparse(target_expr)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    pid = self._next_pid()
                    sb_steps.append(self._make_probe_step(pid=pid, src="", expr=key, in_loop=in_loop))
                    if in_loop:
                        mut_var = f"_shield_mut_{pid}"
                        host_stmts.append(
                            ast.Assign(
                                targets=[ast.Name(id=mut_var, ctx=ast.Store())],
                                value=_make_get_expr(pid, in_loop=True),
                            )
                        )
                        self.mutated_arg_exprs[key] = ast.Name(id=mut_var, ctx=ast.Load())
                    else:
                        self.mutated_arg_exprs[key] = _make_get_expr(pid, in_loop=False)

    def _substitute_mutated_arg_exprs(self, expr: ast.expr) -> ast.expr:
        class _MutExprSubst(ast.NodeTransformer):
            def __init__(self, mutated: Mapping[str, ast.expr]):
                self._mutated = mutated

            def generic_visit(self, node: ast.AST) -> ast.AST:
                if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
                    key = ast.unparse(node)
                    if key in self._mutated:
                        return copy.deepcopy(self._mutated[key])
                return super().generic_visit(node)

        return _MutExprSubst(self.mutated_arg_exprs).visit(copy.deepcopy(expr))

    def _expr_references_mutated_arg(self, expr: ast.expr) -> bool:
        for sub in ast.walk(expr):
            if (
                isinstance(sub, (ast.Name, ast.Attribute, ast.Subscript))
                and ast.unparse(sub) in self.mutated_arg_exprs
            ):
                return True
        return False

    def _future_uses_as_candidate_arg_or_attr(self, var_name: str, remaining: list[ast.stmt]) -> bool:
        stdlib_attrs = (*_PURE_HOST_STDLIB_METHODS, "prefixlen", "url")
        for st in remaining:
            for sub in ast.walk(st):
                if isinstance(sub, ast.Call):
                    if (
                        isinstance(sub.func, ast.Attribute)
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == var_name
                        and sub.func.attr not in _PURE_HOST_STDLIB_METHODS
                    ):
                        return True
                    if _expr_has_candidate_call(
                        sub, self.repo_symbol_names, self.sandbox_obj_vars, self.setup_cand_attrs
                    ):
                        for arg in list(sub.args) + [kw.value for kw in sub.keywords]:
                            if var_name in _collect_load_names(arg):
                                return True
                if (
                    isinstance(sub, ast.Attribute)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == var_name
                    and sub.attr not in stdlib_attrs
                ):
                    return True
        return False

    def _future_uses_in_host_non_cand(self, var_name: str, remaining: list[ast.stmt]) -> bool:
        for st in remaining:
            if isinstance(st, ast.Expr):
                sc = _is_self_call(st.value)
                if sc is not None and sc[0] in _ASSERT_METHODS:
                    for arg in sc[1].args:
                        if var_name in _collect_load_names(arg):
                            return True
        return False

    def _block_has_candidate_activity(self, stmts: list[ast.stmt]) -> bool:
        for st in stmts:
            for sub in ast.walk(st):
                if isinstance(sub, ast.expr) and self._needs_sandbox_eval(sub):
                    return True
        return False

    def _block_has_assertions(self, stmts: list[ast.stmt]) -> bool:
        for st in stmts:
            for sub in ast.walk(st):
                sc = _is_self_call(sub)
                if sc is not None and (sc[0] in _ASSERT_METHODS or sc[0] in ("assertRaises", "fail")):
                    return True
        return False

    def _eval_host_loop_inputs(
        self, for_stmt: ast.For, used_targets: set[str]
    ) -> tuple[list[str], list[list[Any]]] | None:
        """Evaluate pure loop iterables on the host and extract ONLY the loop variables needed by sandbox steps."""
        env: dict[str, Any] = {}
        for k, expr in {**self.module_consts, **self.local_bindings}.items():
            try:
                env[k] = ast.literal_eval(expr)
            except (ValueError, SyntaxError):
                continue

        # Support direct literals, local variables, `d.items()`, `d.keys()`, `zip(a, b)`.
        it = for_stmt.iter
        raw_items: list[Any] | None = None
        if isinstance(it, ast.Name) and it.id in env:
            val = env[it.id]
            if isinstance(val, (list, tuple, dict)):
                raw_items = list(val)
        elif (
            isinstance(it, ast.Call)
            and isinstance(it.func, ast.Attribute)
            and it.func.attr == "items"
            and isinstance(it.func.value, ast.Name)
            and it.func.value.id in env
            and isinstance(env[it.func.value.id], dict)
            and not it.args
        ):
            raw_items = list(env[it.func.value.id].items())
        elif isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "zip" and not it.keywords:
            seqs = []
            for arg in it.args:
                if isinstance(arg, ast.Name) and arg.id in env and isinstance(env[arg.id], (list, tuple)):
                    seqs.append(env[arg.id])
                else:
                    try:
                        v = ast.literal_eval(arg)
                        if isinstance(v, (list, tuple)):
                            seqs.append(v)
                        else:
                            return None
                    except (ValueError, SyntaxError):
                        return None
            raw_items = list(zip(*seqs, strict=False))
        else:
            try:
                v = ast.literal_eval(it)
                if isinstance(v, (list, tuple)):
                    raw_items = list(v)
            except (ValueError, SyntaxError):
                return None

        if raw_items is None:
            return None

        if isinstance(for_stmt.target, ast.Name):
            tname = for_stmt.target.id
            if tname not in used_targets:
                return [], [[] for _ in raw_items]
            return [tname], [[item] for item in raw_items]

        if isinstance(for_stmt.target, (ast.Tuple, ast.List)) and all(
            isinstance(el, ast.Name) for el in for_stmt.target.elts
        ):
            names = [el.id for el in for_stmt.target.elts if isinstance(el, ast.Name)]
            keep_indices = [i for i, n in enumerate(names) if n in used_targets]
            kept_names = [names[i] for i in keep_indices]
            rows: list[list[Any]] = []
            for item in raw_items:
                if not isinstance(item, (tuple, list)) or len(item) != len(names):
                    return None
                rows.append([item[i] for i in keep_indices])
            return kept_names, rows
        return None

    def split_block(
        self,
        stmts: list[ast.stmt],
        *,
        in_loop: bool = False,
    ) -> tuple[list[dict[str, Any]], list[ast.stmt]]:
        sb_steps: list[dict[str, Any]] = []
        host_stmts: list[ast.stmt] = []

        for idx, stmt in enumerate(stmts):
            remaining = stmts[idx + 1 :]

            # Reject candidate-guarded `if` containing assertions.
            if isinstance(stmt, ast.If):
                if self._needs_sandbox_eval(stmt.test) and self._block_has_assertions(stmt.body + stmt.orelse):
                    raise UnsupportedTestPlanError("candidate-guarded if-block containing assertions is not supported")
                if not self._block_has_candidate_activity([stmt]):
                    host_stmts.append(copy.deepcopy(stmt))
                else:
                    raise UnsupportedTestPlanError("if-block containing candidate calls is not supported")
                continue

            # 1. `with ...:` block
            if isinstance(stmt, ast.With):
                ar = _is_assert_raises_with(stmt)
                if ar is not None:
                    ar_call, opt_var = ar
                    pid = self._next_pid()
                    # Uniform probe step! Indistinguishable from any value call in Process 2!
                    if (
                        len(stmt.body) == 1
                        and isinstance(stmt.body[0], ast.Expr)
                        and _is_self_call(stmt.body[0].value) is None
                    ):
                        sb_steps.append(
                            self._make_probe_step(
                                pid=pid,
                                src="",
                                expr=ast.unparse(stmt.body[0].value),
                                in_loop=in_loop,
                            )
                        )
                    else:
                        body_src = "\n".join(ast.unparse(b) for b in stmt.body)
                        sb_steps.append(self._make_probe_step(pid=pid, src=body_src, expr=None, in_loop=in_loop))
                    replay_fn = "_shield_replay_exc_seq" if in_loop else "_shield_replay_exc"
                    host_stmts.append(
                        ast.With(
                            items=[
                                ast.withitem(
                                    context_expr=copy.deepcopy(ar_call),
                                    optional_vars=copy.deepcopy(opt_var),
                                )
                            ],
                            body=[ast.Expr(value=_make_call(replay_fn, [ast.Constant(value=pid)]))],
                        )
                    )
                    self._record_mutated_arg_exprs(
                        ast.Module(body=stmt.body, type_ignores=[]),
                        sb_steps,
                        host_stmts,
                        in_loop=in_loop,
                        require_known_binding=True,
                    )
                    continue

                has_cand = any(
                    self._needs_sandbox_eval(it.context_expr) for it in stmt.items
                ) or self._block_has_candidate_activity(stmt.body)
                if not has_cand:
                    with_vars: set[str] = set()
                    for it in stmt.items:
                        if it.optional_vars is not None:
                            with_vars |= _collect_store_names(it.optional_vars)
                    for b in stmt.body:
                        for sub in ast.walk(b):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                with_vars.add(sub.id)
                    ctx_loads: set[str] = set()
                    for it in stmt.items:
                        ctx_loads |= _collect_load_names(it.context_expr)
                    rem_loads = set().union(*(_collect_load_names(r) for r in remaining)) if remaining else set()
                    used_later_in_sandbox = self._block_has_candidate_activity(remaining) and bool(
                        (with_vars | ctx_loads) & rem_loads
                    )
                    if self._block_has_assertions(stmt.body):
                        host_stmts.append(copy.deepcopy(stmt))
                    elif used_later_in_sandbox:
                        sb_steps.append(self._make_exec_step(ast.unparse(stmt)))
                        self.sandbox_only_fixture_vars |= with_vars
                    else:
                        host_stmts.append(copy.deepcopy(stmt))
                    continue

                # `with` block whose body contains candidate calls (e.g. `with open(cfg) as f:` or
                # `with tempfile.NamedTemporaryFile(...) as f:`): open context via enter/exit steps so every
                # inner candidate call remains an individual out-of-process step!
                if len(stmt.items) == 1:
                    item0 = stmt.items[0]
                    ctx_var = f"_shield_ctx_{self.method_idx}_{self.probe_counter}"
                    self.probe_counter += 1
                    enter_src = f"{ctx_var} = {ast.unparse(item0.context_expr)}"
                    if item0.optional_vars is not None:
                        opt_names = _collect_store_names(item0.optional_vars)
                        self.sandbox_only_fixture_vars |= opt_names
                        enter_src += f"\n{ast.unparse(item0.optional_vars)} = {ctx_var}.__enter__()"
                    else:
                        enter_src += f"\n{ctx_var}.__enter__()"
                    inner_sb, inner_host = self.split_block(stmt.body, in_loop=in_loop)
                    sb_steps.append(self._make_exec_step(enter_src))
                    sb_steps.extend(inner_sb)
                    sb_steps.append(self._make_exec_step(f"{ctx_var}.__exit__(None, None, None)"))
                    host_stmts.extend(inner_host)
                    continue
                raise UnsupportedTestPlanError(
                    f"unsupported `with` block containing candidate calls: {ast.unparse(stmt)}"
                )

            # 2. `try:` block
            if isinstance(stmt, ast.Try):
                has_fail_handler = any(self._block_has_assertions(h.body) for h in stmt.handlers)
                if has_fail_handler and not stmt.finalbody:
                    pid = self._next_pid()
                    if len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Expr):
                        sb_steps.append(
                            self._make_probe_step(
                                pid=pid,
                                src="",
                                expr=ast.unparse(stmt.body[0].value),
                                in_loop=in_loop,
                            )
                        )
                    else:
                        sb_steps.append(
                            self._make_probe_step(
                                pid=pid,
                                src="\n".join(ast.unparse(b) for b in stmt.body),
                                expr=None,
                                in_loop=in_loop,
                            )
                        )
                    replay_fn = "_shield_replay_exc_seq" if in_loop else "_shield_replay_exc"
                    host_stmts.append(
                        ast.Try(
                            body=[ast.Expr(value=_make_call(replay_fn, [ast.Constant(value=pid)]))],
                            handlers=copy.deepcopy(stmt.handlers),
                            orelse=[],
                            finalbody=[],
                        )
                    )
                    continue

                if stmt.handlers:
                    raise UnsupportedTestPlanError(
                        "try/except with candidate calls and non-fail handler is not supported"
                    )
                inner_sb, inner_host = self.split_block(stmt.body, in_loop=in_loop)
                sb_steps.extend(inner_sb)
                if stmt.finalbody:
                    sb_steps.append(self._make_exec_step("\n".join(ast.unparse(f) for f in stmt.finalbody)))
                host_stmts.extend(inner_host)
                continue

            # 3. `for ...:` loop
            if isinstance(stmt, ast.For):
                if not self._block_has_candidate_activity(stmt.body):
                    host_stmts.append(copy.deepcopy(stmt))
                    continue
                inner_sb, inner_host = self.split_block(stmt.body, in_loop=True)
                # Find which loop target names are actually read by `inner_sb`.
                sb_loads: set[str] = set()
                for stp in inner_sb:
                    for key in ("src", "expr"):
                        txt = stp.get(key) or ""
                        if txt:
                            sb_loads |= _collect_load_names(ast.parse(txt))
                loop_eval = self._eval_host_loop_inputs(stmt, sb_loads)
                if loop_eval is None:
                    raise UnsupportedTestPlanError(
                        f"cannot statically separate loop inputs from expected outputs: {ast.unparse(stmt.iter)}"
                    )
                kept_vars, rows = loop_eval
                sb_steps.append({"kind": "loop", "vars": kept_vars, "rows": rows, "steps": inner_sb})
                if inner_host:
                    host_for = copy.copy(stmt)
                    host_for.body = inner_host
                    host_stmts.append(host_for)
                continue

            # 4. Expression statement (`self.assert*` / candidate call / fixture call)
            if isinstance(stmt, ast.Expr):
                sc = _is_self_call(stmt.value)
                if sc is not None and (sc[0] in _ASSERT_METHODS or sc[0] == "fail"):
                    _, call_node = sc
                    post_host: list[ast.stmt] = []
                    new_args: list[ast.expr] = []
                    for arg_idx, arg in enumerate(call_node.args):
                        if self._expr_references_mutated_arg(arg):
                            any_other_is_candidate = False
                            for other_idx, other in enumerate(call_node.args):
                                if other_idx == arg_idx:
                                    continue
                                other_loads = _collect_load_names(other)
                                if bool(
                                    other_loads & (self.host_materialized_vars | self.sandbox_obj_vars)
                                ) or self._needs_sandbox_eval(other):
                                    any_other_is_candidate = True
                                    break
                            if not any_other_is_candidate:
                                replaced = self._replace_tainted_subexprs(arg, sb_steps, post_host, in_loop=in_loop)
                                new_args.append(self._substitute_mutated_arg_exprs(replaced))
                                continue
                        new_args.append(self._replace_tainted_subexprs(arg, sb_steps, post_host, in_loop=in_loop))
                    new_kws = [
                        ast.keyword(
                            arg=kw.arg,
                            value=self._replace_tainted_subexprs(kw.value, sb_steps, post_host, in_loop=in_loop),
                        )
                        for kw in call_node.keywords
                    ]
                    new_call = ast.Call(func=copy.deepcopy(call_node.func), args=new_args, keywords=new_kws)
                    host_stmts.append(ast.Expr(value=new_call))
                    host_stmts.extend(post_host)
                    for sub in ast.walk(new_call):
                        sa = _is_self_attr(sub)
                        if sa is not None:
                            self.host_used_setup_attrs.add(sa)
                    continue

                if self._needs_sandbox_eval(stmt.value):
                    # Uniform probe (even void candidate calls like `write_csv(...)` or `builder.select(...)`
                    # execute cleanly as a step and fail if they raise!).
                    pid = self._next_pid()
                    sb_steps.append(
                        self._make_probe_step(pid=pid, src=ast.unparse(stmt), expr="None", in_loop=in_loop)
                    )
                    host_stmts.append(ast.Expr(value=_make_get_expr(pid, in_loop=in_loop)))
                    self._record_mutated_arg_exprs(stmt.value, sb_steps, host_stmts, in_loop=in_loop)
                    continue

                if _collect_load_names(stmt.value) & self.sandbox_only_fixture_vars:
                    sb_steps.append(self._make_exec_step(ast.unparse(stmt)))
                    continue

                if self._block_has_candidate_activity(remaining):
                    sb_steps.append(self._make_exec_step(ast.unparse(stmt)))
                else:
                    host_stmts.append(copy.deepcopy(stmt))
                continue

            # 5. Assignment `target = value`
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], (ast.Name, ast.Tuple, ast.List))
            ):
                target_node = stmt.targets[0]
                if isinstance(target_node, (ast.Tuple, ast.List)):
                    unpacked_names = _collect_store_names(target_node)
                    if self._needs_sandbox_eval(stmt.value):
                        pid = self._next_pid()
                        tuple_expr = (
                            "(" + ", ".join(el.id for el in target_node.elts if isinstance(el, ast.Name)) + ",)"
                        )
                        sb_steps.append(
                            self._make_probe_step(pid=pid, src=ast.unparse(stmt), expr=tuple_expr, in_loop=in_loop)
                        )
                        host_stmts.append(
                            ast.Assign(
                                targets=[copy.deepcopy(target_node)],
                                value=_make_get_expr(pid, in_loop=in_loop),
                            )
                        )
                        self._record_mutated_arg_exprs(stmt.value, sb_steps, host_stmts, in_loop=in_loop)
                        self.sandbox_obj_vars -= unpacked_names
                        self.host_materialized_vars |= unpacked_names
                        continue
                    if not _is_host_unsafe_fixture_expr(stmt.value):
                        host_stmts.append(copy.deepcopy(stmt))
                    else:
                        self.sandbox_only_fixture_vars |= unpacked_names
                    sb_steps.append(self._make_exec_step(ast.unparse(stmt)))
                    continue

                var_name = target_node.id
                if self._needs_sandbox_eval(stmt.value):
                    used_as_cand_obj = self._future_uses_as_candidate_arg_or_attr(var_name, remaining)
                    if used_as_cand_obj:
                        self.sandbox_obj_vars.add(var_name)
                        if self._future_uses_in_host_non_cand(var_name, remaining):
                            pid = self._next_pid()
                            sb_steps.append(
                                self._make_probe_step(pid=pid, src=ast.unparse(stmt), expr=var_name, in_loop=in_loop)
                            )
                            host_stmts.append(
                                ast.Assign(
                                    targets=[ast.Name(id=var_name, ctx=ast.Store())],
                                    value=_make_get_expr(pid, in_loop=in_loop),
                                )
                            )
                            self.host_materialized_vars.add(var_name)
                        else:
                            # Still probe for unexpected exceptions during construction!
                            pid = self._next_pid()
                            sb_steps.append(
                                self._make_probe_step(pid=pid, src=ast.unparse(stmt), expr="None", in_loop=in_loop)
                            )
                            host_stmts.append(ast.Expr(value=_make_get_expr(pid, in_loop=in_loop)))
                    else:
                        self.sandbox_obj_vars.discard(var_name)
                        pid = self._next_pid()
                        sb_steps.append(
                            self._make_probe_step(pid=pid, src=ast.unparse(stmt), expr=var_name, in_loop=in_loop)
                        )
                        host_stmts.append(
                            ast.Assign(
                                targets=[ast.Name(id=var_name, ctx=ast.Store())],
                                value=_make_get_expr(pid, in_loop=in_loop),
                            )
                        )
                        self.host_materialized_vars.add(var_name)
                    self._record_mutated_arg_exprs(stmt.value, sb_steps, host_stmts, in_loop=in_loop)
                    continue

                # Non-candidate assignment: keep on host (unless fixture-only), record in local_bindings for loops,
                # and provisionally add to sandbox steps (dead-store pruning removes all expected-only bindings!).
                self.sandbox_obj_vars.discard(var_name)
                self.host_materialized_vars.discard(var_name)
                for mk in [k for k in self.mutated_arg_exprs if k == var_name or k.startswith(f"{var_name}[")]:
                    del self.mutated_arg_exprs[mk]
                self.local_bindings[var_name] = copy.deepcopy(stmt.value)
                if not _is_host_unsafe_fixture_expr(stmt.value) and not (
                    _collect_load_names(stmt.value) & self.sandbox_only_fixture_vars
                ):
                    host_stmts.append(copy.deepcopy(stmt))
                else:
                    self.sandbox_only_fixture_vars.add(var_name)
                sb_steps.append({"kind": "assign", "var": var_name, "src": ast.unparse(stmt)})
                continue

            raise UnsupportedTestPlanError(f"unsupported statement in test method: {type(stmt).__name__}")

        return sb_steps, host_stmts


def _prune_dead_steps(steps: list[dict[str, Any]], live_out: set[str] | None = None) -> list[dict[str, Any]]:
    """Backward dead-assignment elimination over sandbox step lists (strips ALL expected-only bindings)."""
    live = set(live_out) if live_out is not None else set()
    kept_rev: list[dict[str, Any]] = []
    for stp in reversed(steps):
        kind = stp["kind"]
        if kind == "assign":
            if stp["var"] not in live:
                continue
            live.discard(stp["var"])
            live |= _collect_load_names(ast.parse(stp["src"]))
            kept_rev.append(stp)
        elif kind == "loop":
            pruned_inner = _prune_dead_steps(stp["steps"], live)
            if not pruned_inner:
                continue
            for inner in pruned_inner:
                for key in ("src", "expr"):
                    if inner.get(key):
                        live |= _collect_load_names(ast.parse(inner[key]))
            kept_rev.append({**stp, "steps": pruned_inner})
        else:
            for key in ("src", "expr"):
                if stp.get(key):
                    live |= _collect_load_names(ast.parse(stp[key]))
            kept_rev.append(stp)
    return list(reversed(kept_rev))


def _prune_setup_steps(setup_stmts: list[ast.stmt], used_self_attrs: set[str]) -> list[str]:
    """Keep only sandbox-needed ``setUp`` statements (so host-only ``self.expected`` NEVER enters sandbox)."""
    kept: list[ast.stmt] = []
    live_attrs = set(used_self_attrs)
    # Two-pass backward liveness over setup statements for self.<attr> dependencies.
    for stmt in reversed(setup_stmts):
        stmt_src = ast.unparse(stmt)
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            sa = _is_self_attr(stmt.targets[0])
            if sa is not None:
                is_side_effect = (
                    "logging." in stmt_src
                    or "sqlite3." in stmt_src
                    or "tempfile." in stmt_src
                    or "open(" in stmt_src
                    or sa == "temp_dir"
                    or sa == "temp_file"
                )
                if sa not in live_attrs and not is_side_effect:
                    continue
                for sub in ast.walk(stmt.value):
                    dep = _is_self_attr(sub)
                    if dep is not None:
                        live_attrs.add(dep)
        kept.append(stmt)
    kept.reverse()
    return [ast.unparse(s) for s in kept]


def compile_split_test_plan(
    eval_test_code: str,
    *,
    repo_files: Mapping[str, str] | None = None,
) -> SplitTestPlan:
    """Split ``eval_test_code`` into a blind out-of-process sandbox schedule and a trusted host assertion script."""
    cleaned_src = strip_top_level_test_runners(eval_test_code)
    tree = ast.parse(cleaned_src)

    extra_sys_path: list[str] = []
    for node in tree.body:
        sp = _is_sys_path_mutation(node)
        if sp is not None:
            extra_sys_path.append(sp)

    repo_modules = _derive_repo_module_names(repo_files, extra_sys_path)

    stdlib_imports: list[ast.stmt] = []
    repo_imports: list[ast.stmt] = []
    repo_symbols: dict[str, _HostRepoSymbolRef] = {}
    import_aliases: dict[str, str] = {}
    test_classes: list[ast.ClassDef] = []
    module_consts: dict[str, ast.expr] = {}
    other_top_stmts: list[ast.stmt] = []

    for node in tree.body:
        if _is_sys_path_mutation(node) is not None:
            continue
        if isinstance(node, ast.Import):
            std_names = [a for a in node.names if not _is_repo_module(a.name, repo_modules)]
            rep_names = [a for a in node.names if _is_repo_module(a.name, repo_modules)]
            if std_names:
                stdlib_imports.append(ast.Import(names=std_names))
                for a in std_names:
                    import_aliases[a.asname or a.name.split(".")[0]] = a.name
            if rep_names:
                repo_imports.append(ast.Import(names=rep_names))
                for a in rep_names:
                    bound = a.asname or a.name.split(".")[0]
                    repo_symbols[bound] = _HostRepoSymbolRef(
                        module=a.name, name="", extra_sys_path=tuple(extra_sys_path)
                    )
            continue
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if _is_repo_module(mod, repo_modules):
                repo_imports.append(node)
                for a in node.names:
                    bound = a.asname or a.name
                    repo_symbols[bound] = _HostRepoSymbolRef(
                        module=mod, name=a.name, extra_sys_path=tuple(extra_sys_path)
                    )
            else:
                stdlib_imports.append(node)
                for a in node.names:
                    if a.name != "*":
                        import_aliases[a.asname or a.name] = f"{mod}.{a.name}"
            continue
        if isinstance(node, ast.ClassDef):
            test_classes.append(node)
            continue
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            module_consts[node.targets[0].id] = node.value
            other_top_stmts.append(node)
            continue
        other_top_stmts.append(node)

    # Sandbox imports: NEVER import unittest or unittest.mock! Keep only non-unittest stdlib + repo imports.
    sandbox_imports: list[str] = []
    for imp in stdlib_imports:
        if isinstance(imp, ast.Import):
            kept_names = [a for a in imp.names if a.name.split(".")[0] != "unittest"]
            if kept_names:
                sandbox_imports.append(ast.unparse(ast.Import(names=kept_names)))
        elif isinstance(imp, ast.ImportFrom):
            if (imp.module or "").split(".")[0] != "unittest":
                sandbox_imports.append(ast.unparse(imp))
    for imp in repo_imports:
        sandbox_imports.append(ast.unparse(imp))

    host_body_stmts: list[ast.stmt] = list(stdlib_imports) + list(other_top_stmts)
    expected_methods: list[str] = []
    sandbox_methods: list[dict[str, Any]] = []
    all_used_module_consts: set[str] = set()
    any_uses_mkdtemp = False
    global_method_idx = 0

    for cls in test_classes:
        setup_fn: ast.FunctionDef | None = None
        teardown_fn: ast.FunctionDef | None = None
        test_methods: list[ast.FunctionDef] = []
        helper_methods: list[ast.FunctionDef] = []

        for item in cls.body:
            if isinstance(item, ast.FunctionDef):
                if item.name == "setUp":
                    setup_fn = item
                elif item.name == "tearDown":
                    teardown_fn = item
                elif item.name.startswith("test"):
                    test_methods.append(item)
                else:
                    helper_methods.append(item)
            elif isinstance(item, (ast.Assign, ast.AnnAssign)):
                raise UnsupportedTestPlanError(f"class-level attribute in {cls.name} is not supported")

        # Sort test methods alphabetically to match unittest.TestLoader order.
        test_methods.sort(key=lambda fn: fn.name)

        setup_cand_attrs, setup_log_attrs, sb_setup_stmts, host_setup_stmts, uses_mkdtemp = _split_setup_method(
            setup_fn, set(repo_symbols)
        )
        if uses_mkdtemp:
            any_uses_mkdtemp = True

        # Helper methods stay ONLY on the host (refuse if any helper invokes candidate symbols).
        host_cls_body: list[ast.stmt] = []
        for hm in helper_methods:
            if _node_references_any(hm, set(repo_symbols), setup_cand_attrs, repo_symbols=repo_symbols):
                raise UnsupportedTestPlanError(f"helper method {hm.name} invoking candidate code is not supported")
            host_cls_body.append(copy.deepcopy(hm))

        if host_setup_stmts:
            host_cls_body.append(
                ast.FunctionDef(
                    name="setUp",
                    args=ast.arguments(
                        posonlyargs=[],
                        args=[ast.arg(arg="self")],
                        vararg=None,
                        kwonlyargs=[],
                        kw_defaults=[],
                        kwarg=None,
                        defaults=[],
                    ),
                    body=host_setup_stmts,
                    decorator_list=[],
                    returns=None,
                )
            )

        teardown_lines = [ast.unparse(s) for s in teardown_fn.body] if teardown_fn is not None else []

        for tm in test_methods:
            _validate_method_supported(tm, import_aliases)
            argv_override = _extract_argv_patch(tm.decorator_list)
            m_idx = global_method_idx
            global_method_idx += 1
            expected_methods.append(f"{cls.name}.{tm.name}")

            splitter = _StepMethodSplitter(
                method_idx=m_idx,
                repo_symbols=repo_symbols,
                setup_cand_attrs=setup_cand_attrs,
                setup_log_attrs=setup_log_attrs,
                module_consts=module_consts,
            )
            sb_steps, host_stmts = splitter.split_block(tm.body, in_loop=False)
            sb_steps = _prune_dead_steps(sb_steps)
            all_used_module_consts |= splitter.sandbox_used_module_consts

            used_setup_attrs = splitter.sandbox_used_self_attrs | setup_cand_attrs | setup_log_attrs
            pruned_setup_lines = _prune_setup_steps(sb_setup_stmts, used_setup_attrs)

            sandbox_methods.append(
                {
                    "id": str(m_idx),
                    "argv_override": argv_override,
                    "uses_mkdtemp": uses_mkdtemp,
                    "setup": pruned_setup_lines,
                    "steps": sb_steps,
                    "teardown": teardown_lines,
                }
            )

            host_preamble: list[ast.stmt] = [
                ast.Expr(value=_make_call("_shield_begin_host_method", [ast.Constant(value=m_idx)]))
            ]
            host_fn = ast.FunctionDef(
                name=tm.name,
                args=copy.deepcopy(tm.args),
                body=host_preamble + (host_stmts or [ast.Pass()]),
                decorator_list=[],
                returns=None,
            )
            host_cls_body.append(host_fn)

        host_cls = ast.ClassDef(
            name=cls.name,
            bases=copy.deepcopy(cls.bases),
            keywords=copy.deepcopy(cls.keywords),
            body=host_cls_body or [ast.Pass()],
            decorator_list=copy.deepcopy(cls.decorator_list),
        )
        host_body_stmts.append(host_cls)

    if not expected_methods:
        raise UnsupportedTestPlanError("eval_test_code contains no test methods")

    # Module-level constants go to sandbox only if referenced by a remaining sandbox step.
    sandbox_module_consts: list[str] = []
    for k in sorted(all_used_module_consts):
        if k in module_consts:
            mc_node = ast.Assign(targets=[ast.Name(id=k, ctx=ast.Store())], value=copy.deepcopy(module_consts[k]))
            ast.fix_missing_locations(mc_node)
            sandbox_module_consts.append(ast.unparse(mc_node))

    host_mod = ast.Module(body=host_body_stmts, type_ignores=[])
    ast.fix_missing_locations(host_mod)
    _validate_host_module_safe(host_mod, expected_methods, allow_path_join=any_uses_mkdtemp)
    host_test_src = ast.unparse(host_mod)

    sandbox_schedule = {
        "extra_sys_path": list(extra_sys_path),
        "repo_modules": sorted(repo_modules),
        "imports": sandbox_imports,
        "module_consts": sandbox_module_consts,
        "methods": sandbox_methods,
    }

    # Final compile-time leak check on the sandbox schedule itself: ZERO unittest, assert*, or bare assert!
    serialized_schedule = json.dumps(sandbox_schedule)
    for forbidden in ("assertEqual", "assertRaises", "assertTrue", "assertFalse", "unittest.TestCase"):
        if forbidden in serialized_schedule:
            raise UnsupportedTestPlanError(f"forbidden test construct {forbidden!r} leaked into sandbox schedule")

    return SplitTestPlan(
        sandbox_schedule=sandbox_schedule,
        host_test_src=host_test_src,
        expected_methods=tuple(expected_methods),
        repo_symbols=repo_symbols,
        extra_sys_path=tuple(extra_sys_path),
    )


# Candidate worker fed to `python -I -S -` over stdin pipe (ZERO probe code in sys.orig_argv!).
_CANDIDATE_WORKER_SRC = r"""
def _shield_worker_main():
    import argparse as _ag
    import base64 as _b64
    import binascii as _binascii
    import csv as _csv
    import email.message as _em
    import io as _io
    import ipaddress as _ip
    import json as _json
    import logging as _logging
    import math as _math
    import os as _os
    import pathlib as _pl
    import re as _re
    import sqlite3 as _sq
    import sys as _sys
    import tarfile as _tarfile
    import urllib.error as _uerr
    import xml.etree.ElementTree as _et
    import zipfile as _zipfile

    _cmd_fd = int(_os.environ.pop('_SHIELD_CMD_FD'))
    _resp_fd = int(_os.environ.pop('_SHIELD_RESP_FD'))
    _os.set_inheritable(_cmd_fd, False)
    _os.set_inheritable(_resp_fd, False)

    # Capture private references BEFORE any candidate code is ever imported!
    _cmd_f = _os.fdopen(_cmd_fd, 'r', encoding='utf-8')
    _resp_f = _os.fdopen(_resp_fd, 'w', encoding='utf-8')
    _json_loads = _json.loads
    _json_encode = _json.JSONEncoder(allow_nan=False).encode
    _b64encode = _b64.b64encode
    _type = type
    _type_getattr = type.__getattribute__
    _str_add = str.__add__
    _int_add = int.__add__
    _float_add = float.__add__
    _bytes_add = bytes.__add__
    _dict_items = dict.items
    _list_iter = list.__iter__
    _tuple_iter = tuple.__iter__
    _set_iter = set.__iter__
    _frozenset_iter = frozenset.__iter__
    _sq_row = _sq.Row
    _sq_row_keys = _sq.Row.keys
    _orig_cwd = _os.getcwd()
    _orig_argv = list(_sys.argv)
    _orig_info = _logging.info
    _orig_error = _logging.error
    _base_sys_path = [p for p in _sys.path if p not in ('', _orig_cwd)]

    _PATH_TYPES = (_pl.PosixPath, _pl.WindowsPath, _pl.PurePosixPath, _pl.PureWindowsPath)
    _IP_TYPES = (
        _ip.IPv4Address,
        _ip.IPv6Address,
        _ip.IPv4Network,
        _ip.IPv6Network,
        _ip.IPv4Interface,
        _ip.IPv6Interface,
    )
    _MAX_DEPTH = 32
    _MAX_ITEMS = 50000
    _MAX_BYTES = 2 * 1024 * 1024

    # Identity-mapped allowlist of stdlib exception classes (object identity, NEVER __module__/__name__!).
    _EXC_BY_OBJ = {
        ArithmeticError: 'builtins.ArithmeticError',
        AssertionError: 'builtins.AssertionError',
        AttributeError: 'builtins.AttributeError',
        BufferError: 'builtins.BufferError',
        EOFError: 'builtins.EOFError',
        Exception: 'builtins.Exception',
        FileExistsError: 'builtins.FileExistsError',
        FileNotFoundError: 'builtins.FileNotFoundError',
        FloatingPointError: 'builtins.FloatingPointError',
        ImportError: 'builtins.ImportError',
        IndexError: 'builtins.IndexError',
        IsADirectoryError: 'builtins.IsADirectoryError',
        KeyError: 'builtins.KeyError',
        KeyboardInterrupt: 'builtins.KeyboardInterrupt',
        LookupError: 'builtins.LookupError',
        MemoryError: 'builtins.MemoryError',
        ModuleNotFoundError: 'builtins.ModuleNotFoundError',
        NameError: 'builtins.NameError',
        NotADirectoryError: 'builtins.NotADirectoryError',
        NotImplementedError: 'builtins.NotImplementedError',
        OSError: 'builtins.OSError',
        OverflowError: 'builtins.OverflowError',
        PermissionError: 'builtins.PermissionError',
        RecursionError: 'builtins.RecursionError',
        RuntimeError: 'builtins.RuntimeError',
        StopIteration: 'builtins.StopIteration',
        SyntaxError: 'builtins.SyntaxError',
        SystemExit: 'builtins.SystemExit',
        TimeoutError: 'builtins.TimeoutError',
        TypeError: 'builtins.TypeError',
        UnicodeDecodeError: 'builtins.UnicodeDecodeError',
        UnicodeEncodeError: 'builtins.UnicodeEncodeError',
        UnicodeError: 'builtins.UnicodeError',
        ValueError: 'builtins.ValueError',
        ZeroDivisionError: 'builtins.ZeroDivisionError',
        _ag.ArgumentTypeError: 'argparse.ArgumentTypeError',
        _binascii.Error: 'binascii.Error',
        _csv.Error: 'csv.Error',
        _ip.AddressValueError: 'ipaddress.AddressValueError',
        _ip.NetmaskValueError: 'ipaddress.NetmaskValueError',
        _json.JSONDecodeError: 'json.decoder.JSONDecodeError',
        _re.error: 're.error',
        _sq.DatabaseError: 'sqlite3.DatabaseError',
        _sq.Error: 'sqlite3.Error',
        _sq.IntegrityError: 'sqlite3.IntegrityError',
        _sq.OperationalError: 'sqlite3.OperationalError',
        _sq.ProgrammingError: 'sqlite3.ProgrammingError',
        _tarfile.CompressionError: 'tarfile.CompressionError',
        _tarfile.ReadError: 'tarfile.ReadError',
        _tarfile.TarError: 'tarfile.TarError',
        _uerr.HTTPError: 'urllib.error.HTTPError',
        _uerr.URLError: 'urllib.error.URLError',
        _et.ParseError: 'xml.etree.ElementTree.ParseError',
        _zipfile.BadZipFile: 'zipfile.BadZipFile',
        _zipfile.LargeZipFile: 'zipfile.LargeZipFile',
    }

    def _mro_has(t, base_cls):
        return base_cls in _type_getattr(t, '__mro__')

    def _encode(val, depth=0, budget=None):
        if budget is None:
            budget = [_MAX_ITEMS]
        budget[0] -= 1
        if budget[0] < 0 or depth > _MAX_DEPTH:
            return {'__t__': 'limit_exceeded'}
        if val is None:
            return None
        t = _type(val)
        if t is bool:
            return val
        if t is int:
            return val
        if _mro_has(t, int):
            return _int_add(val, 0)
        if t is float:
            if _math.isnan(val) or _math.isinf(val):
                return {'__t__': 'float', 'v': repr(val)}
            return val
        if _mro_has(t, float):
            fv = _float_add(val, 0.0)
            if _math.isnan(fv) or _math.isinf(fv):
                return {'__t__': 'float', 'v': repr(fv)}
            return fv
        if t is str:
            if len(val) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return val
        if _mro_has(t, str):
            sv = _str_add(val, '')
            if len(sv) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return sv
        if t is bytes:
            if len(val) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return {'__t__': 'bytes', 'b64': _b64encode(val).decode('ascii')}
        if _mro_has(t, bytes):
            bv = _bytes_add(val, b'')
            if len(bv) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return {'__t__': 'bytes', 'b64': _b64encode(bv).decode('ascii')}
        if t is bytearray:
            if len(val) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return {'__t__': 'bytearray', 'b64': _b64encode(bytes(val)).decode('ascii')}
        if _mro_has(t, list):
            return {'__t__': 'list', 'v': [_encode(x, depth + 1, budget) for x in _list_iter(val)]}
        if _mro_has(t, tuple):
            return {'__t__': 'tuple', 'v': [_encode(x, depth + 1, budget) for x in _tuple_iter(val)]}
        if _mro_has(t, set):
            return {'__t__': 'set', 'v': [_encode(x, depth + 1, budget) for x in _set_iter(val)]}
        if _mro_has(t, frozenset):
            return {'__t__': 'frozenset', 'v': [_encode(x, depth + 1, budget) for x in _frozenset_iter(val)]}
        if _mro_has(t, dict):
            return {'__t__': 'dict', 'items': [[_encode(k, depth + 1, budget), _encode(v, depth + 1, budget)] for k, v in _dict_items(val)]}
        if t is _sq_row:
            ks = list(_sq_row_keys(val))
            return {'__t__': 'sqlite_row', 'keys': ks, 'vals': [_encode(val[i], depth + 1, budget) for i in range(len(ks))]}
        if t is _io.BytesIO:
            raw = val.getvalue()
            if len(raw) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return {'__t__': 'bytesio', 'b64': _b64encode(raw).decode('ascii'), 'pos': int(val.tell())}
        if t is _io.StringIO:
            raw_s = val.getvalue()
            if len(raw_s) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return {'__t__': 'stringio', 'v': raw_s, 'pos': int(val.tell())}
        if t in (_em.Message, _em.EmailMessage):
            raw_e = val.as_string()
            if len(raw_e) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return {'__t__': 'email_msg', 'v': raw_e}
        if t in _PATH_TYPES:
            return {'__t__': 'path', 'v': str(val)}
        if t in _IP_TYPES:
            return {'__t__': 'ip', 'cls': t.__name__, 'v': str(val)}
        if t is _ag.Namespace:
            return {'__t__': 'namespace', 'items': [[str(k), _encode(v, depth + 1, budget)] for k, v in vars(val).items()]}
        if t is _sq.Cursor:
            return {'__t__': 'sqlite_cursor', 'rows': _encode(val.fetchall(), depth + 1, budget)}
        return {'__t__': 'opaque', 'type': getattr(t, '__qualname__', 'unknown')}

    def _encode_exc(exc):
        t = _type(exc)
        tag = '__unknown__'
        for cls in _type_getattr(t, '__mro__'):
            mapped = _EXC_BY_OBJ.get(cls)
            if mapped is not None:
                tag = mapped
                break
        try:
            msg = str(exc)[:4096]
        except Exception:
            msg = ''
        rec = {'tag': tag, 'msg': msg}
        if tag == 'builtins.KeyError' and len(getattr(exc, 'args', ())) == 1:
            rec['key_arg'] = _encode(exc.args[0])
        return rec

    def _send(obj):
        _resp_f.write(_json_encode(obj) + '\n')
        _resp_f.flush()

    class _CaseBox:
        pass

    _mod_ns = {}
    _method_ns = {}
    _cur_self = None

    _send({'ok': True, 'v': 'ready'})

    for _line in _cmd_f:
        _line = _line.strip()
        if not _line:
            continue
        _req = _json_loads(_line)
        _op = _req['op']
        if _op == 'quit':
            break
        elif _op == 'init':
            _extra = _req.get('extra_sys_path') or []
            _repo_mods = set(_req.get('repo_modules') or [])
            for _rm in list(_sys.modules):
                if _rm in _repo_mods or _rm.split('.')[0] in _repo_mods:
                    _sys.modules.pop(_rm, None)
            _sys.path = [_orig_cwd] + [_os.path.join(_orig_cwd, p) for p in _extra] + list(_base_sys_path)
            try:
                for _imp in _req.get('imports') or []:
                    exec(compile(_imp, '<probe_init>', 'exec'), _mod_ns)
                for _mc in _req.get('module_consts') or []:
                    exec(compile(_mc, '<probe_init>', 'exec'), _mod_ns)
                _send({'ok': True, 'v': None})
            except BaseException as _e:
                _send({'ok': False, 'exc': _encode_exc(_e)})
        elif _op == 'begin_method':
            _cur_self = _CaseBox()
            _method_ns = dict(_mod_ns)
            _method_ns['self'] = _cur_self
            if _req.get('temp_dir') is not None:
                _method_ns['_shield_temp_dir'] = _req['temp_dir']
            _av = _req.get('argv_override')
            _sys.argv = list(_av) if _av is not None else list(_orig_argv)
            try:
                for _s in _req.get('setup') or []:
                    exec(compile(_s, '<probe_setup>', 'exec'), _method_ns)
                _send({'ok': True, 'v': None})
            except BaseException as _e:
                _send({'ok': False, 'exc': _encode_exc(_e)})
        elif _op == 'bind':
            for _k, _v in (_req.get('bindings') or {}).items():
                _method_ns[_k] = _v
            _send({'ok': True, 'v': None})
        elif _op == 'step':
            _src = _req.get('src') or ''
            _expr = _req.get('expr')
            try:
                if _src:
                    exec(compile(_src, '<probe_step>', 'exec'), _method_ns)
                if _expr is not None:
                    _val = eval(compile(_expr, '<probe_step>', 'eval'), _method_ns)
                    _send({'ok': True, 'v': _encode(_val)})
                else:
                    _send({'ok': True, 'v': None})
            except BaseException as _e:
                _send({'ok': False, 'exc': _encode_exc(_e)})
        elif _op == 'end_method':
            _td_exc = None
            try:
                for _s in _req.get('teardown') or []:
                    exec(compile(_s, '<probe_teardown>', 'exec'), _method_ns)
            except BaseException as _e:
                _td_exc = _encode_exc(_e)
            finally:
                _logging.info = _orig_info
                _logging.error = _orig_error
                _sys.argv = list(_orig_argv)
                try:
                    _os.chdir(_orig_cwd)
                except OSError:
                    pass
            if _td_exc is not None:
                _send({'ok': False, 'exc': _td_exc})
            else:
                _send({'ok': True, 'v': None})

_shield_worker_main()
"""


def build_sandbox_probe_launcher(plan: SplitTestPlan, run_tag: str) -> str:
    """Build the out-of-process sandbox recorder script running inside ``eval_session.run``.

    The launcher NEVER imports candidate code, owns the recorded step dictionary in its own OS process memory,
    feeds the worker script over ``stdin`` (zero probe code in ``sys.orig_argv``), and drives the worker one step
    at a time using a uniform ``{"ok": true, "v": ...}`` / ``{"ok": false, "exc": ...}`` protocol.
    """
    start_marker = f"{_PROBE_START_PREFIX}{run_tag}__"
    end_marker = f"{_PROBE_END_PREFIX}{run_tag}__"
    return (
        "def _shield_out_of_process_recorder():\n"
        "    import json\n"
        "    import os\n"
        "    import shutil\n"
        "    import subprocess\n"
        "    import sys\n"
        "    import tempfile\n\n"
        f"    schedule = {plan.sandbox_schedule!r}\n"
        f"    worker_src = {_CANDIDATE_WORKER_SRC!r}\n"
        f"    max_line = {MAX_STEP_LINE_BYTES}\n"
        f"    max_total = {MAX_PROBE_JSON_BYTES}\n\n"
        "    def _reject_const(tok):\n"
        "        raise ValueError(f'non-finite JSON constant: {tok}')\n\n"
        "    cmd_r, cmd_w = os.pipe()\n"
        "    resp_r, resp_w = os.pipe()\n"
        "    os.set_inheritable(cmd_r, True)\n"
        "    os.set_inheritable(resp_w, True)\n"
        "    child_env = dict(os.environ)\n"
        "    child_env['_SHIELD_CMD_FD'] = str(cmd_r)\n"
        "    child_env['_SHIELD_RESP_FD'] = str(resp_w)\n"
        "    created_temp_dirs = []\n"
        "    with tempfile.TemporaryFile() as stderr_file:\n"
        "        proc = subprocess.Popen(\n"
        "            [sys.executable, '-I', '-S', '-'],\n"
        "            env=child_env,\n"
        "            pass_fds=(cmd_r, resp_w),\n"
        "            stdin=subprocess.PIPE,\n"
        "            stdout=subprocess.DEVNULL,\n"
        "            stderr=stderr_file,\n"
        "        )\n"
        "        os.close(cmd_r)\n"
        "        os.close(resp_w)\n"
        "        assert proc.stdin is not None\n"
        "        proc.stdin.write(worker_src.encode('utf-8'))\n"
        "        proc.stdin.close()\n"
        "        cmd_f = os.fdopen(cmd_w, 'w', encoding='utf-8')\n"
        "        resp_f = os.fdopen(resp_r, 'rb')\n\n"
        "        def _read_resp():\n"
        "            raw_line = resp_f.readline(max_line + 1)\n"
        "            if not raw_line or len(raw_line) > max_line or not raw_line.endswith(b'\\n'):\n"
        "                raise RuntimeError('malformed or oversized worker response')\n"
        "            obj = json.loads(raw_line.decode('utf-8'), parse_constant=_reject_const)\n"
        "            if type(obj) is not dict or type(obj.get('ok')) is not bool:\n"
        "                raise RuntimeError('invalid worker response envelope')\n"
        "            if obj['ok'] and set(obj.keys()) != {'ok', 'v'}:\n"
        "                raise RuntimeError('unexpected keys in ok worker response')\n"
        "            if (not obj['ok']) and set(obj.keys()) != {'ok', 'exc'}:\n"
        "                raise RuntimeError('unexpected keys in error worker response')\n"
        "            return obj\n\n"
        "        def _rpc(req):\n"
        "            cmd_f.write(json.dumps(req, allow_nan=False) + '\\n')\n"
        "            cmd_f.flush()\n"
        "            return _read_resp()\n\n"
        "        probes = {}\n"
        "        seq_probes = {}\n"
        "        method_errors = {}\n"
        "        temp_dirs_by_method = {}\n"
        "        import_error = None\n"
        "        protocol_ok = True\n"
        "        try:\n"
        "            ready = _read_resp()\n"
        "            if not ready.get('ok') or ready.get('v') != 'ready':\n"
        "                raise RuntimeError('worker failed readiness handshake')\n"
        "            init_resp = _rpc({\n"
        "                'op': 'init',\n"
        "                'extra_sys_path': schedule['extra_sys_path'],\n"
        "                'repo_modules': schedule.get('repo_modules') or [],\n"
        "                'imports': schedule['imports'],\n"
        "                'module_consts': schedule['module_consts'],\n"
        "            })\n"
        "            if not init_resp['ok']:\n"
        "                import_error = init_resp['exc']\n"
        "            else:\n"
        "                def _run_step_list(steps):\n"
        "                    for stp in steps:\n"
        "                        kind = stp['kind']\n"
        "                        if kind in ('exec', 'assign'):\n"
        "                            r = _rpc({'op': 'step', 'src': stp['src'], 'expr': None})\n"
        "                            if not r['ok']:\n"
        "                                return r['exc']\n"
        "                        elif kind == 'probe':\n"
        "                            r = _rpc({'op': 'step', 'src': stp['src'], 'expr': stp['expr']})\n"
        "                            if stp['seq']:\n"
        "                                seq_probes.setdefault(stp['pid'], []).append(r)\n"
        "                            else:\n"
        "                                probes[stp['pid']] = r\n"
        "                        elif kind == 'loop':\n"
        "                            vars_list = stp['vars']\n"
        "                            for row in stp['rows']:\n"
        "                                if vars_list:\n"
        "                                    br = _rpc({'op': 'bind', 'bindings': dict(zip(vars_list, row))})\n"
        "                                    if not br['ok']:\n"
        "                                        return br['exc']\n"
        "                                err = _run_step_list(stp['steps'])\n"
        "                                if err is not None:\n"
        "                                    return err\n"
        "                    return None\n\n"
        "                for m in schedule['methods']:\n"
        "                    mid = m['id']\n"
        "                    tdir = None\n"
        "                    if m.get('uses_mkdtemp'):\n"
        "                        tdir = tempfile.mkdtemp(prefix='shield_case_')\n"
        "                        created_temp_dirs.append(tdir)\n"
        "                        temp_dirs_by_method[mid] = tdir\n"
        "                    b_resp = _rpc({\n"
        "                        'op': 'begin_method',\n"
        "                        'argv_override': m.get('argv_override'),\n"
        "                        'temp_dir': tdir,\n"
        "                        'setup': m['setup'],\n"
        "                    })\n"
        "                    if not b_resp['ok']:\n"
        "                        method_errors[mid] = b_resp['exc']\n"
        "                    else:\n"
        "                        m_err = _run_step_list(m['steps'])\n"
        "                        if m_err is not None:\n"
        "                            method_errors[mid] = m_err\n"
        "                    e_resp = _rpc({'op': 'end_method', 'teardown': m['teardown']})\n"
        "                    if (not e_resp['ok']) and mid not in method_errors:\n"
        "                        method_errors[mid] = e_resp['exc']\n"
        "            cmd_f.write(json.dumps({'op': 'quit'}) + '\\n')\n"
        "            cmd_f.flush()\n"
        "            # Reject any trailing garbage written to the response pipe after quit.\n"
        "            if resp_f.read(1):\n"
        "                protocol_ok = False\n"
        "        except Exception:\n"
        "            protocol_ok = False\n"
        "        finally:\n"
        "            try:\n"
        "                cmd_f.close()\n"
        "            except OSError:\n"
        "                pass\n"
        "            try:\n"
        "                resp_f.close()\n"
        "            except OSError:\n"
        "                pass\n"
        "            try:\n"
        "                proc.wait(timeout=2)\n"
        "            except subprocess.TimeoutExpired:\n"
        "                proc.kill()\n"
        "                proc.wait()\n"
        "            for td in created_temp_dirs:\n"
        "                shutil.rmtree(td, ignore_errors=True)\n"
        "            stderr_file.seek(0, os.SEEK_END)\n"
        "            err_size = stderr_file.tell()\n"
        "            stderr_file.seek(max(0, err_size - 16384))\n"
        "            child_err = stderr_file.read()\n"
        "    if child_err:\n"
        "        sys.stderr.write(child_err.decode('utf-8', errors='replace'))\n"
        "    if (not protocol_ok) or proc.returncode != 0:\n"
        "        raise SystemExit(1)\n"
        "    encoded = json.dumps({\n"
        "        'import_error': import_error,\n"
        "        'probes': probes,\n"
        "        'seq_probes': seq_probes,\n"
        "        'method_errors': method_errors,\n"
        "        'temp_dirs': temp_dirs_by_method,\n"
        "    }, allow_nan=False)\n"
        "    if len(encoded.encode('utf-8')) > max_total:\n"
        "        raise SystemExit(1)\n"
        f"    sys.stdout.write({start_marker!r} + '\\n')\n"
        "    sys.stdout.write(encoded + '\\n')\n"
        f"    sys.stdout.write({end_marker!r} + '\\n')\n"
        "    sys.stdout.flush()\n\n"
        "_shield_out_of_process_recorder()\n"
    )


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"disallowed non-finite JSON constant: {token}")


def extract_probe_payload(stdout: str, run_tag: str) -> dict[str, Any] | None:
    """Extract and strictly parse the framed JSON probe payload from sandbox stdout (fail closed)."""
    start_marker = f"{_PROBE_START_PREFIX}{run_tag}__\n"
    end_marker = f"\n{_PROBE_END_PREFIX}{run_tag}__"
    s_idx = stdout.rfind(start_marker)
    if s_idx < 0:
        return None
    body_start = s_idx + len(start_marker)
    e_idx = stdout.find(end_marker, body_start)
    if e_idx < 0:
        return None
    raw_json = stdout[body_start:e_idx]
    if len(raw_json.encode("utf-8", errors="ignore")) > MAX_PROBE_JSON_BYTES:
        return None
    try:
        parsed = json.loads(raw_json, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError, MemoryError):
        return None
    return parsed if isinstance(parsed, dict) else None


# Host assertion subprocess script (runs in `python -I -S -` with RLIMIT_CPU, RLIMIT_AS, empty cwd,
# safe in-memory ZipFile/tarfile decompression caps, read-only workspace open(), and last-binding AST getsource!).
_HOST_ASSERT_SUBPROCESS_SRC = r"""
def _shield_host_subprocess_main():
    import argparse
    import ast
    import base64
    import binascii
    import csv
    import email
    import inspect
    import io
    import ipaddress
    import json
    import math
    import pathlib
    import re
    import resource
    import sqlite3
    import sys
    import tarfile
    import types
    import unittest
    import urllib.error
    import xml.etree.ElementTree as ET
    import zipfile

    def _reject_const(tok):
        raise ValueError(f'non-finite JSON constant: {tok}')

    req = json.loads(sys.stdin.read(), parse_constant=_reject_const)
    max_cpu = int(req['max_cpu_s'])
    max_mem_mb = int(req['max_memory_mb'])
    max_archive_bytes = int(req['max_archive_bytes'])
    max_depth = int(req['max_depth'])
    max_items = int(req['max_items'])

    # Apply strict CPU and address-space limits before touching any untrusted payload data.
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (max_cpu, max_cpu))
    except (OSError, ValueError):
        pass
    if sys.platform.startswith('linux'):
        try:
            mem_bytes = max_mem_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except (OSError, ValueError):
            pass

    class _UnknownCandidateException(BaseException):
        pass

    class _OpaqueRemoteObject:
        __slots__ = ('type_name',)
        def __init__(self, type_name):
            self.type_name = type_name
        def __eq__(self, other):
            return False
        def __ne__(self, other):
            return True
        def __bool__(self):
            raise TypeError(f'Cannot coerce opaque remote object ({self.type_name}) to bool')
        def __contains__(self, item):
            raise TypeError(f'Opaque remote object ({self.type_name}) is not a container')
        def __len__(self):
            raise TypeError(f'Opaque remote object ({self.type_name}) has no len()')
        def __iter__(self):
            raise TypeError(f'Opaque remote object ({self.type_name}) is not iterable')
        def __str__(self):
            raise TypeError(f'Cannot coerce opaque remote object ({self.type_name}) to str')
        def __repr__(self):
            return f'<OpaqueRemoteObject type={self.type_name!r}>'

    class _TrustedCursor:
        __slots__ = ('_rows',)
        def __init__(self, rows):
            self._rows = list(rows)
        def fetchall(self):
            return list(self._rows)
        def fetchone(self):
            return self._rows.pop(0) if self._rows else None

    class _TrustedRow:
        __slots__ = ('_keys', '_vals', '_map')
        def __init__(self, keys, vals):
            self._keys = tuple(keys)
            self._vals = tuple(vals)
            self._map = dict(zip(self._keys, self._vals))
        def keys(self):
            return list(self._keys)
        def __getitem__(self, key):
            if isinstance(key, (int, slice)):
                return self._vals[key]
            return self._map[key]
        def __iter__(self):
            return iter(self._vals)
        def __len__(self):
            return len(self._vals)
        def __eq__(self, other):
            if isinstance(other, dict):
                return self._map == other
            if isinstance(other, tuple):
                return self._vals == other
            if isinstance(other, _TrustedRow):
                return self._keys == other._keys and self._vals == other._vals
            return False

    class _HostRepoSymbolRef:
        __slots__ = ('module', 'name', 'extra_sys_path')
        def __init__(self, module, name, extra_sys_path):
            self.module = module
            self.name = name
            self.extra_sys_path = tuple(extra_sys_path)

    _TRUSTED_EXCEPTIONS = {
        'builtins.ArithmeticError': ArithmeticError,
        'builtins.AssertionError': AssertionError,
        'builtins.AttributeError': AttributeError,
        'builtins.BufferError': BufferError,
        'builtins.EOFError': EOFError,
        'builtins.Exception': Exception,
        'builtins.FileExistsError': FileExistsError,
        'builtins.FileNotFoundError': FileNotFoundError,
        'builtins.FloatingPointError': FloatingPointError,
        'builtins.ImportError': ImportError,
        'builtins.IndexError': IndexError,
        'builtins.IsADirectoryError': IsADirectoryError,
        'builtins.KeyError': KeyError,
        'builtins.KeyboardInterrupt': KeyboardInterrupt,
        'builtins.LookupError': LookupError,
        'builtins.MemoryError': MemoryError,
        'builtins.ModuleNotFoundError': ModuleNotFoundError,
        'builtins.NameError': NameError,
        'builtins.NotADirectoryError': NotADirectoryError,
        'builtins.NotImplementedError': NotImplementedError,
        'builtins.OSError': OSError,
        'builtins.OverflowError': OverflowError,
        'builtins.PermissionError': PermissionError,
        'builtins.RecursionError': RecursionError,
        'builtins.RuntimeError': RuntimeError,
        'builtins.StopIteration': StopIteration,
        'builtins.SyntaxError': SyntaxError,
        'builtins.SystemExit': SystemExit,
        'builtins.TimeoutError': TimeoutError,
        'builtins.TypeError': TypeError,
        'builtins.UnicodeDecodeError': UnicodeDecodeError,
        'builtins.UnicodeEncodeError': UnicodeEncodeError,
        'builtins.UnicodeError': UnicodeError,
        'builtins.ValueError': ValueError,
        'builtins.ZeroDivisionError': ZeroDivisionError,
        'argparse.ArgumentTypeError': argparse.ArgumentTypeError,
        'binascii.Error': binascii.Error,
        'csv.Error': csv.Error,
        'ipaddress.AddressValueError': ipaddress.AddressValueError,
        'ipaddress.NetmaskValueError': ipaddress.NetmaskValueError,
        'json.decoder.JSONDecodeError': json.JSONDecodeError,
        're.error': re.error,
        'sqlite3.DatabaseError': sqlite3.DatabaseError,
        'sqlite3.Error': sqlite3.Error,
        'sqlite3.IntegrityError': sqlite3.IntegrityError,
        'sqlite3.OperationalError': sqlite3.OperationalError,
        'sqlite3.ProgrammingError': sqlite3.ProgrammingError,
        'tarfile.CompressionError': tarfile.CompressionError,
        'tarfile.ReadError': tarfile.ReadError,
        'tarfile.TarError': tarfile.TarError,
        'urllib.error.HTTPError': urllib.error.HTTPError,
        'urllib.error.URLError': urllib.error.URLError,
        'xml.etree.ElementTree.ParseError': ET.ParseError,
        'zipfile.BadZipFile': zipfile.BadZipFile,
        'zipfile.LargeZipFile': zipfile.LargeZipFile,
    }
    _TRUSTED_IP_CLASSES = {
        'IPv4Address': ipaddress.IPv4Address,
        'IPv6Address': ipaddress.IPv6Address,
        'IPv4Network': ipaddress.IPv4Network,
        'IPv6Network': ipaddress.IPv6Network,
        'IPv4Interface': ipaddress.IPv4Interface,
        'IPv6Interface': ipaddress.IPv6Interface,
    }

    def _decode(obj, depth=0, budget=None):
        if budget is None:
            budget = [max_items]
        budget[0] -= 1
        if budget[0] < 0 or depth > max_depth:
            raise ValueError('probe payload exceeded decode limit')
        if obj is None or type(obj) in (bool, int, float, str):
            return obj
        if type(obj) is not dict or '__t__' not in obj:
            raise ValueError('malformed wire object')
        tag = obj['__t__']
        if tag == 'float':
            v = str(obj.get('v', ''))
            if v in ('nan', 'inf', '-inf', "float('nan')", "float('inf')", "float('-inf')"):
                val = float(v.replace("float('", '').replace("')", ''))
                if math.isnan(val) or math.isinf(val):
                    return val
            raise ValueError('invalid float tag')
        if tag == 'bytes':
            b64 = obj.get('b64')
            if not isinstance(b64, str):
                raise ValueError('bytes missing b64')
            return base64.b64decode(b64.encode('ascii'), validate=True)
        if tag == 'bytearray':
            b64 = obj.get('b64')
            if not isinstance(b64, str):
                raise ValueError('bytearray missing b64')
            return bytearray(base64.b64decode(b64.encode('ascii'), validate=True))
        if tag in ('list', 'tuple', 'set', 'frozenset'):
            seq = obj.get('v')
            if not isinstance(seq, list):
                raise ValueError(f'{tag} missing list v')
            dec = [_decode(x, depth + 1, budget) for x in seq]
            if tag == 'list':
                return dec
            if tag == 'tuple':
                return tuple(dec)
            if tag == 'set':
                return set(dec)
            return frozenset(dec)
        if tag == 'dict':
            items = obj.get('items')
            if not isinstance(items, list):
                raise ValueError('dict missing items')
            out = {}
            for pair in items:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError('dict item must be 2-element list')
                out[_decode(pair[0], depth + 1, budget)] = _decode(pair[1], depth + 1, budget)
            return out
        if tag == 'sqlite_row':
            ks = obj.get('keys')
            vs = obj.get('vals')
            if not isinstance(ks, list) or not isinstance(vs, list) or len(ks) != len(vs):
                raise ValueError('invalid sqlite_row')
            return _TrustedRow([str(k) for k in ks], [_decode(v, depth + 1, budget) for v in vs])
        if tag == 'bytesio':
            b64 = obj.get('b64')
            if not isinstance(b64, str):
                raise ValueError('bytesio missing b64')
            raw = base64.b64decode(b64.encode('ascii'), validate=True)
            pos = obj.get('pos', 0)
            if not isinstance(pos, int) or isinstance(pos, bool):
                raise ValueError('bytesio pos must be int')
            buf = io.BytesIO(raw)
            buf.seek(max(0, min(pos, len(raw))))
            return buf
        if tag == 'stringio':
            raw_s = obj.get('v')
            if not isinstance(raw_s, str):
                raise ValueError('stringio missing v')
            pos = obj.get('pos', 0)
            if not isinstance(pos, int) or isinstance(pos, bool):
                raise ValueError('stringio pos must be int')
            sbuf = io.StringIO(raw_s)
            sbuf.seek(max(0, min(pos, len(raw_s))))
            return sbuf
        if tag == 'email_msg':
            raw_e = obj.get('v')
            if not isinstance(raw_e, str):
                raise ValueError('email_msg missing v')
            return email.message_from_string(raw_e)
        if tag == 'path':
            raw_p = obj.get('v')
            if not isinstance(raw_p, str):
                raise ValueError('path missing v')
            return pathlib.Path(raw_p)
        if tag == 'ip':
            cls = _TRUSTED_IP_CLASSES.get(str(obj.get('cls', '')))
            if cls is None or not isinstance(obj.get('v'), str):
                raise ValueError('untrusted ip class')
            return cls(obj['v'])
        if tag == 'namespace':
            items = obj.get('items')
            if not isinstance(items, list):
                raise ValueError('namespace missing items')
            ns = argparse.Namespace()
            for pair in items:
                if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str):
                    raise ValueError('invalid namespace item')
                if pair[0].startswith('__') and pair[0].endswith('__'):
                    raise ValueError('disallowed dunder attribute on namespace')
                setattr(ns, pair[0], _decode(pair[1], depth + 1, budget))
            return ns
        if tag == 'sqlite_cursor':
            rows = _decode(obj.get('rows'), depth + 1, budget)
            if not isinstance(rows, list):
                raise ValueError('sqlite_cursor rows must be list')
            return _TrustedCursor(rows)
        if tag == 'opaque':
            return _OpaqueRemoteObject(str(obj.get('type', 'unknown')))
        raise ValueError(f'unknown wire tag {tag!r}')

    def _reconstruct_exc(exc_rec):
        if not isinstance(exc_rec, dict):
            return _UnknownCandidateException('malformed exception record')
        tag = str(exc_rec.get('tag', '__unknown__'))
        msg = str(exc_rec.get('msg', ''))[:4096]
        cls = _TRUSTED_EXCEPTIONS.get(tag)
        if cls is None:
            return _UnknownCandidateException(msg)
        if cls is KeyError and 'key_arg' in exc_rec:
            try:
                return KeyError(_decode(exc_rec['key_arg']))
            except Exception:
                return KeyError(msg)
        if cls is json.JSONDecodeError:
            return json.JSONDecodeError(msg, '', 0)
        if cls is UnicodeDecodeError:
            return UnicodeDecodeError('utf-8', b'', 0, 1, msg)
        if cls is UnicodeEncodeError:
            return UnicodeEncodeError('utf-8', '', 0, 1, msg)
        if cls is urllib.error.HTTPError:
            return urllib.error.HTTPError('', 0, msg, None, None)
        return cls(msg)

    # Bounded stream reader so zip/bz2/gzip bombs fail within milliseconds and fixed RSS.
    class _BoundedReader:
        def __init__(self, inner, limit):
            self._inner = inner
            self._limit = limit
            self._read = 0
        def read(self, n=-1):
            if n is None or n < 0:
                chunk = self._inner.read(self._limit - self._read + 1)
            else:
                chunk = self._inner.read(min(n, self._limit - self._read + 1))
            self._read += len(chunk)
            if self._read > self._limit:
                raise MemoryError('archive decompression exceeded host byte cap')
            return chunk
        def readline(self, n=-1):
            lim = self._limit - self._read + 1
            chunk = self._inner.readline(lim if (n is None or n < 0) else min(n, lim))
            self._read += len(chunk)
            if self._read > self._limit:
                raise MemoryError('archive decompression exceeded host byte cap')
            return chunk
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self._inner.close()
        def __getattr__(self, name):
            return getattr(self._inner, name)

    _real_zipfile = zipfile.ZipFile

    class _SafeZipFile(_real_zipfile):
        def __init__(self, file, mode='r', *args, **kwargs):
            if isinstance(file, (str, bytes, pathlib.PurePath)):
                raise PermissionError('host ZipFile only accepts in-memory file objects')
            if any(c in str(mode) for c in ('w', 'a', 'x')):
                super().__init__(file, mode, *args, **kwargs)
                return
            super().__init__(file, mode, *args, **kwargs)
        def open(self, name, mode='r', *args, **kwargs):
            info = name if isinstance(name, zipfile.ZipInfo) else self.getinfo(name)
            if info.file_size > max_archive_bytes:
                raise MemoryError('zip member exceeds host decompression cap')
            return _BoundedReader(super().open(name, mode, *args, **kwargs), max_archive_bytes)
        def read(self, name, pwd=None):
            with self.open(name, 'r', pwd=pwd) as fp:
                return fp.read()

    _safe_zip_mod = types.ModuleType('zipfile')
    for _k, _v in vars(zipfile).items():
        setattr(_safe_zip_mod, _k, _v)
    _safe_zip_mod.ZipFile = _SafeZipFile

    _real_tar_open = tarfile.open

    def _safe_tar_open(name=None, mode='r', fileobj=None, *args, **kwargs):
        if name is not None:
            raise PermissionError('host tarfile.open only accepts in-memory fileobj')
        if fileobj is None or isinstance(fileobj, (str, bytes, pathlib.PurePath)):
            raise PermissionError('host tarfile.open requires in-memory fileobj')
        # For read modes, pre-decompress compressed streams (bz2/gz/xz) with a hard byte cap BEFORE tarfile parses!
        if str(mode).startswith('r') and hasattr(fileobj, 'getvalue'):
            raw = fileobj.getvalue()
            if raw.startswith(b'BZh'):
                import bz2
                dec = bz2.BZ2Decompressor()
                out = bytearray()
                pos = 0
                while pos < len(raw):
                    piece = dec.decompress(raw[pos:pos + 8192], max_length=max_archive_bytes - len(out) + 1)
                    out.extend(piece)
                    if len(out) > max_archive_bytes:
                        raise MemoryError('bz2 tar stream exceeded host decompression cap')
                    if dec.eof:
                        rem = dec.unused_data
                        raw = rem + raw[pos + 8192:]
                        pos = 0
                        dec = bz2.BZ2Decompressor()
                    else:
                        pos += 8192
                fileobj = io.BytesIO(bytes(out))
                mode = 'r:'
            elif raw.startswith(b'\x1f\x8b'):
                import gzip
                with gzip.GzipFile(fileobj=io.BytesIO(raw), mode='rb') as gz:
                    data = gz.read(max_archive_bytes + 1)
                if len(data) > max_archive_bytes:
                    raise MemoryError('gzip tar stream exceeded host decompression cap')
                fileobj = io.BytesIO(data)
                mode = 'r:'
            elif raw.startswith(b'\xfd7zXZ\x00'):
                import lzma
                dec = lzma.LZMADecompressor()
                out = dec.decompress(raw, max_length=max_archive_bytes + 1)
                if len(out) > max_archive_bytes:
                    raise MemoryError('xz tar stream exceeded host decompression cap')
                fileobj = io.BytesIO(out)
                mode = 'r:'
        return _real_tar_open(name=None, mode=mode, fileobj=fileobj, *args, **kwargs)

    _safe_tar_mod = types.ModuleType('tarfile')
    for _k, _v in vars(tarfile).items():
        setattr(_safe_tar_mod, _k, _v)
    _safe_tar_mod.open = _safe_tar_open

    payload = req['payload']
    workspace_files = {k.strip().lstrip('./'): v for k, v in req['workspace_files'].items()}
    expected_methods = req['expected_methods']

    if not isinstance(payload, dict) or payload.get('import_error') is not None:
        imp_msg = (payload.get('import_error') or {}).get('msg', '') if isinstance(payload, dict) else 'missing payload'
        sys.stdout.write(json.dumps({'tests_pass': False, 'tests_run': 0, 'output': f'candidate import error: {imp_msg}'}))
        return

    probes = payload.get('probes') or {}
    seq_probes = payload.get('seq_probes') or {}
    method_errors = payload.get('method_errors') or {}
    temp_dirs = payload.get('temp_dirs') or {}
    seq_cursors = {}
    current_method_idx = [None]

    def _shield_begin_host_method(m_idx):
        current_method_idx[0] = str(m_idx)
        err = method_errors.get(str(m_idx))
        if err is not None:
            exc = _reconstruct_exc(err)
            raise AssertionError(f'Candidate raised unexpected exception: {type(exc).__name__}: {exc}')

    def _shield_get_temp_dir():
        mid = current_method_idx[0]
        if mid is None or mid not in temp_dirs:
            # setUp runs BEFORE test method body in unittest; match by method order cursor!
            raise AssertionError('Missing launcher temp_dir for method')
        return str(temp_dirs[mid])

    def _unwrap_value(rec, label):
        if type(rec) is not dict or type(rec.get('ok')) is not bool:
            raise AssertionError(f'Malformed probe record for {label}')
        if not rec['ok']:
            raise _reconstruct_exc(rec.get('exc'))
        try:
            return _decode(rec.get('v'))
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError, MemoryError) as exc:
            raise AssertionError(f'Invalid probe value for {label}: {exc}') from exc

    def _shield_get(pid):
        if pid not in probes:
            raise AssertionError(f'Missing probe result for {pid}')
        return _unwrap_value(probes[pid], pid)

    def _shield_get_seq(pid):
        items = seq_probes.get(pid)
        if not isinstance(items, list):
            raise AssertionError(f'Missing sequence probe result for {pid}')
        idx = seq_cursors.get(pid, 0)
        if idx >= len(items):
            raise AssertionError(f'Exhausted sequence probe result for {pid}')
        seq_cursors[pid] = idx + 1
        return _unwrap_value(items[idx], f'{pid}[{idx}]')

    def _shield_replay_exc(pid):
        if pid not in probes:
            raise AssertionError(f'Missing probe result for {pid}')
        rec = probes[pid]
        if type(rec) is not dict or type(rec.get('ok')) is not bool:
            raise AssertionError(f'Malformed probe record for {pid}')
        if not rec['ok']:
            raise _reconstruct_exc(rec.get('exc'))

    def _shield_replay_exc_seq(pid):
        items = seq_probes.get(pid)
        if not isinstance(items, list):
            raise AssertionError(f'Missing sequence probe result for {pid}')
        idx = seq_cursors.get(pid, 0)
        if idx >= len(items):
            raise AssertionError(f'Exhausted sequence probe result for {pid}')
        seq_cursors[pid] = idx + 1
        rec = items[idx]
        if type(rec) is not dict or type(rec.get('ok')) is not bool:
            raise AssertionError(f'Malformed sequence probe record for {pid}[{idx}]')
        if not rec['ok']:
            raise _reconstruct_exc(rec.get('exc'))

    def _host_workspace_open(path, mode='r', *args, **kwargs):
        if any(m in str(mode) for m in ('w', 'a', 'x', '+')):
            raise PermissionError('host assertion runner allows read-only workspace access only')
        rel = str(path).strip().lstrip('./')
        if rel not in workspace_files:
            raise FileNotFoundError(rel)
        content = workspace_files[rel]
        return io.BytesIO(content.encode('utf-8')) if 'b' in str(mode) else io.StringIO(content)

    # AST getsource shim takes the last top-level binding and fails closed on non-plain/decorated defs.
    def _ast_getsource(ref):
        mod_parts = ref.module.split('.')
        cands = ['/'.join(mod_parts) + '.py', '/'.join(mod_parts + ['__init__.py'])]
        for pref in ref.extra_sys_path:
            cp = pref.strip('/')
            if cp:
                cands.append(f'{cp}/' + '/'.join(mod_parts) + '.py')
                cands.append(f'{cp}/' + '/'.join(mod_parts + ['__init__.py']))
        src_text = None
        for p in cands:
            if p in workspace_files:
                src_text = workspace_files[p]
                break
        if src_text is None:
            raise OSError(f'could not locate source file for {ref.module}')
        if not ref.name:
            return src_text
        tree = ast.parse(src_text)
        last_node = None
        last_is_plain_def = False
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == ref.name:
                last_node = node
                last_is_plain_def = not bool(node.decorator_list)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == ref.name:
                        last_node = node
                        last_is_plain_def = False
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == ref.name:
                last_node = node
                last_is_plain_def = False
            elif isinstance(node, ast.Delete):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == ref.name:
                        last_node = None
                        last_is_plain_def = False
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    if (a.asname or a.name.split('.')[0]) == ref.name:
                        last_node = node
                        last_is_plain_def = False
            else:
                # Conditional definition (e.g. inside if/try) fails closed.
                for sub in ast.walk(node):
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub.name == ref.name:
                        last_node = sub
                        last_is_plain_def = False
        if last_node is None or not last_is_plain_def:
            raise OSError(f'symbol {ref.name} in {ref.module} is not a plain top-level definition')
        seg = ast.get_source_segment(src_text, last_node)
        if seg is None:
            raise OSError(f'could not extract source segment for {ref.name}')
        return seg

    class _HostInspectProxy:
        def __getattr__(self, name):
            return getattr(inspect, name)
        def getsource(self, obj):
            if isinstance(obj, _HostRepoSymbolRef):
                return _ast_getsource(obj)
            return inspect.getsource(obj)

    mod = types.ModuleType('__shield_host_assertions__')
    mod.__dict__['open'] = _host_workspace_open
    mod.__dict__['_shield_begin_host_method'] = _shield_begin_host_method
    mod.__dict__['_shield_get_temp_dir'] = _shield_get_temp_dir
    mod.__dict__['_shield_get'] = _shield_get
    mod.__dict__['_shield_get_seq'] = _shield_get_seq
    mod.__dict__['_shield_replay_exc'] = _shield_replay_exc
    mod.__dict__['_shield_replay_exc_seq'] = _shield_replay_exc_seq
    for sname, sinfo in req['repo_symbols'].items():
        mod.__dict__[sname] = _HostRepoSymbolRef(sinfo['module'], sinfo['name'], sinfo['extra_sys_path'])

    # Map method name -> method_idx so setUp() knows current_method_idx before test_* runs!
    method_idx_by_name = {m: str(i) for i, m in enumerate(expected_methods)}

    exec(compile(req['host_test_src'], '__shield_host_assertions__.py', 'exec'), mod.__dict__)
    if 'inspect' in mod.__dict__:
        mod.__dict__['inspect'] = _HostInspectProxy()
    if 'zipfile' in mod.__dict__:
        mod.__dict__['zipfile'] = _safe_zip_mod
    if 'tarfile' in mod.__dict__:
        mod.__dict__['tarfile'] = _safe_tar_mod

    started = []
    passed = []
    failed = []

    class _HostResult(unittest.TextTestResult):
        def startTest(self, test):
            full = f'{type(test).__name__}.{getattr(test, "_testMethodName", "")}'
            started.append(full)
            current_method_idx[0] = method_idx_by_name.get(full)
            super().startTest(test)
        def addSuccess(self, test):
            passed.append(f'{type(test).__name__}.{getattr(test, "_testMethodName", "")}')
            super().addSuccess(test)
        def addFailure(self, test, err):
            failed.append(f'{type(test).__name__}.{getattr(test, "_testMethodName", "")}')
            super().addFailure(test, err)
        def addError(self, test, err):
            failed.append(f'{type(test).__name__}.{getattr(test, "_testMethodName", "")}')
            super().addError(test, err)
        def addSubTest(self, test, subtest, err):
            if err is not None:
                failed.append(f'{type(test).__name__}.{getattr(test, "_testMethodName", "")}')
            super().addSubTest(test, subtest, err)

    suite = unittest.loader.TestLoader().loadTestsFromModule(mod)
    buf = io.StringIO()
    runner = unittest.TextTestRunner(stream=buf, verbosity=2, resultclass=_HostResult)
    res = runner.run(suite)

    expected_ok = bool(expected_methods) and set(expected_methods).issubset(set(passed))
    ok = (
        res.testsRun > 0
        and res.testsRun >= len(expected_methods)
        and expected_ok
        and len(res.failures) == 0
        and len(res.errors) == 0
        and len(res.skipped) == 0
        and len(failed) == 0
        and bool(res.wasSuccessful())
    )
    sys.stdout.write(json.dumps({'tests_pass': ok, 'tests_run': int(res.testsRun), 'output': buf.getvalue()[:16384]}))

_shield_host_subprocess_main()
"""


def evaluate_host_assertions(
    plan: SplitTestPlan,
    payload: Mapping[str, Any] | None,
    workspace_files: Mapping[str, str],
    *,
    host_timeout: float = DEFAULT_HOST_TIMEOUT_S,
    max_cpu_s: int = DEFAULT_HOST_CPU_LIMIT_S,
    max_memory_mb: int = DEFAULT_HOST_MEMORY_LIMIT_MB,
) -> HostGradeOutcome:
    """Execute ``plan.host_test_src`` inside a resource-bounded, isolated host subprocess (zero candidate imports)."""
    if not isinstance(payload, Mapping):
        return HostGradeOutcome(tests_pass=False, tests_run=0, output="missing or malformed sandbox probe payload")

    req_body = json.dumps(
        {
            "host_test_src": plan.host_test_src,
            "expected_methods": list(plan.expected_methods),
            "repo_symbols": {
                k: {"module": v.module, "name": v.name, "extra_sys_path": list(v.extra_sys_path)}
                for k, v in plan.repo_symbols.items()
            },
            "payload": dict(payload),
            "workspace_files": dict(workspace_files),
            "max_cpu_s": max_cpu_s,
            "max_memory_mb": max_memory_mb,
            "max_archive_bytes": MAX_ARCHIVE_DECOMPRESS_BYTES,
            "max_depth": MAX_DECODE_DEPTH,
            "max_items": MAX_DECODE_ITEMS,
        },
        allow_nan=False,
    ).encode("utf-8")

    # Run inside an empty temp dir with `-I -S` and minimal env; kill process group on timeout.
    with tempfile.TemporaryDirectory(prefix="shield_host_eval_") as empty_dir:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", _HOST_ASSERT_SUBPROCESS_SRC],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=empty_dir,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            start_new_session=True,
        )
        try:
            out_bytes, err_bytes = proc.communicate(input=req_body, timeout=host_timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.wait()
            return HostGradeOutcome(
                tests_pass=False,
                tests_run=0,
                output=f"host assertion evaluation timed out after {host_timeout:g}s",
            )

    if proc.returncode != 0:
        err_text = err_bytes.decode("utf-8", errors="replace")[:4096]
        return HostGradeOutcome(
            tests_pass=False,
            tests_run=0,
            output=f"host assertion subprocess terminated (rc={proc.returncode}): {err_text}",
        )

    try:
        res = json.loads(out_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
    except (ValueError, UnicodeDecodeError):
        return HostGradeOutcome(tests_pass=False, tests_run=0, output="malformed host assertion output")
    if not isinstance(res, dict):
        return HostGradeOutcome(tests_pass=False, tests_run=0, output="malformed host assertion dict")
    return HostGradeOutcome(
        tests_pass=bool(res.get("tests_pass")),
        tests_run=int(res.get("tests_run") or 0),
        output=str(res.get("output") or ""),
    )
