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
import base64
import contextlib
import copy
import json
import os
import pwd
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
MAX_DECODE_HASHED_ITEMS = 16_384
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

_CANONICAL_EXC_ALIASES: dict[str, str] = {
    "re.PatternError": "re.error",
    "json.JSONDecodeError": "json.decoder.JSONDecodeError",
}

_FORBIDDEN_HOST_MODULES = frozenset(
    {
        "shutil",
        "subprocess",
        "socket",
        "ctypes",
        "importlib",
        "multiprocessing",
        "signal",
        "fcntl",
        "pty",
        "webbrowser",
        "urllib.request",
        "http.client",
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
    "ctypes.",
    "importlib.",
    "multiprocessing.",
    "signal.",
)
_FORBIDDEN_HOST_METHOD_NAMES = frozenset(
    {
        "unlink",
        "rmdir",
        "mkdir",
        "rename",
        "write_text",
        "write_bytes",
        "read_text",
        "read_bytes",
        "chmod",
        "lchmod",
        "symlink_to",
        "hardlink_to",
        "touch",
        "extract",
        "extractall",
        "is_zipfile",
        "is_tarfile",
    }
)
_FORBIDDEN_HOST_BARE_CALLS = frozenset({"eval", "exec", "compile", "__import__"})
_BUILTIN_SUBCLASS_BASE_NAMES = frozenset(
    {
        "dict",
        "list",
        "tuple",
        "set",
        "frozenset",
        "str",
        "bytes",
        "bytearray",
        "int",
        "float",
        "UserDict",
        "UserList",
        "UserString",
        "OrderedDict",
        "defaultdict",
        "Counter",
    }
)
_SAFE_SANDBOX_BUILTINS = frozenset(
    {
        "abs",
        "all",
        "any",
        "ascii",
        "bin",
        "bool",
        "bytearray",
        "bytes",
        "callable",
        "chr",
        "complex",
        "dict",
        "divmod",
        "enumerate",
        "filter",
        "float",
        "format",
        "frozenset",
        "getattr",
        "hasattr",
        "hash",
        "hex",
        "id",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "memoryview",
        "min",
        "next",
        "object",
        "oct",
        "open",
        "ord",
        "pow",
        "print",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "super",
        "tuple",
        "type",
        "zip",
        "True",
        "False",
        "None",
        "BaseException",
        "Exception",
        "ValueError",
        "TypeError",
        "KeyError",
        "IndexError",
        "AttributeError",
        "RuntimeError",
        "OSError",
        "LookupError",
        "ArithmeticError",
        "ZeroDivisionError",
        "OverflowError",
        "FileNotFoundError",
        "PermissionError",
        "UnicodeError",
        "UnicodeDecodeError",
        "UnicodeEncodeError",
        "StopIteration",
        "NotImplementedError",
        "AssertionError",
        "SystemExit",
        "KeyboardInterrupt",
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
    infra_error: str | None = None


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
            mapped = _CANONICAL_EXC_ALIASES.get(mapped, mapped)
            return mapped if mapped in _ALLOWED_EXCEPTION_TAGS else None
        cand = f"builtins.{exc_expr.id}"
        return cand if cand in _ALLOWED_EXCEPTION_TAGS else None
    if isinstance(exc_expr, ast.Attribute):
        dotted = ast.unparse(exc_expr)
        head, sep, rest = dotted.partition(".")
        mapped = import_aliases.get(head, head)
        full = f"{mapped}{sep}{rest}" if sep else mapped
        full = _CANONICAL_EXC_ALIASES.get(full, full)
        return full if full in _ALLOWED_EXCEPTION_TAGS else None
    return None


def _find_repo_overridden_builtin_methods(repo_files: Mapping[str, str] | None) -> set[str]:
    """Return method names overridden by any builtin-subclass ``ClassDef`` in ``task.repo_files``."""
    if not repo_files:
        return set()
    overridden: set[str] = set()
    for path, src in repo_files.items():
        if not path.endswith(".py") or not isinstance(src, str):
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            is_builtin_sub = False
            for base in node.bases:
                bname = (
                    base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else "")
                )
                if bname in _BUILTIN_SUBCLASS_BASE_NAMES:
                    is_builtin_sub = True
                    break
            if not is_builtin_sub:
                continue
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("__"):
                    overridden.add(item.name)
    return overridden


def _encode_loop_value(val: Any) -> Any:
    """Encode a host-evaluated loop input into a typed JSON-safe value preserving tuple/bytes fidelity."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if val != val or val in (float("inf"), float("-inf")):
            raise UnsupportedTestPlanError("non-finite float in loop iterable is not supported")
        return val
    if isinstance(val, bytes):
        return {"__t__": "bytes", "b64": base64.b64encode(val).decode("ascii")}
    if isinstance(val, tuple):
        return {"__t__": "tuple", "v": [_encode_loop_value(x) for x in val]}
    if isinstance(val, list):
        return {"__t__": "list", "v": [_encode_loop_value(x) for x in val]}
    if isinstance(val, dict):
        return {"__t__": "dict", "items": [[_encode_loop_value(k), _encode_loop_value(v)] for k, v in val.items()]}
    raise UnsupportedTestPlanError(f"unsupported loop item type {type(val).__name__}")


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


def _root_self_attr_of_target(target: ast.AST) -> str | None:
    """Return ``attr`` when ``target`` is ``self.<attr>`` or a subscript/attribute chain rooted at ``self.<attr>``."""
    cur: ast.AST = target
    while isinstance(cur, (ast.Subscript, ast.Attribute)):
        sa = _is_self_attr(cur)
        if sa is not None:
            return sa
        cur = cur.value
    return None


def _split_setup_method(
    setup_fn: ast.FunctionDef | None,
    repo_symbol_names: set[str],
) -> tuple[set[str], set[str], set[str], list[ast.stmt], list[ast.stmt], bool]:
    """Split ``setUp`` into sandbox statements and host statements (expected values NEVER come from sandbox!).

    Returns ``(sandbox_cand_attrs, sandbox_log_attrs, sandbox_assigned_attrs, sandbox_setup_stmts, host_setup_stmts,
    uses_mkdtemp)``.
    """
    if setup_fn is None:
        return set(), set(), set(), [], [], False
    cand_attrs: set[str] = set()
    log_attrs: set[str] = set()
    sandbox_only_attrs: set[str] = set()
    assigned_sb_attrs: set[str] = set()
    sb_stmts: list[ast.stmt] = []
    host_stmts: list[ast.stmt] = []
    uses_mkdtemp = False

    for stmt in setup_fn.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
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
                assigned_sb_attrs.add(sa)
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

            # Subscript or nested attribute store on `self.<attr>` (e.g. `self.cfg["mode"] = "strict"`):
            root_sa = _root_self_attr_of_target(stmt.targets[0])
            if root_sa is not None:
                is_sb_only = (
                    root_sa in cand_attrs
                    or root_sa in sandbox_only_attrs
                    or _node_references_any(stmt.value, repo_symbol_names, cand_attrs | sandbox_only_attrs)
                    or _is_host_unsafe_fixture_expr(stmt.value)
                    or "logging." in stmt_src
                )
                if is_sb_only:
                    raise UnsupportedTestPlanError(
                        f"setUp subscript/attribute mutation on candidate/fixture self.{root_sa} is not supported"
                    )
                host_stmts.append(copy.deepcopy(stmt))
                sb_stmts.append(copy.deepcopy(stmt))
                continue

        if isinstance(stmt, ast.AugAssign):
            root_sa = _root_self_attr_of_target(stmt.target)
            if root_sa is not None:
                if (
                    root_sa in cand_attrs
                    or root_sa in sandbox_only_attrs
                    or _node_references_any(stmt.value, repo_symbol_names, cand_attrs | sandbox_only_attrs)
                ):
                    raise UnsupportedTestPlanError(f"setUp augmented assignment on self.{root_sa} is not supported")
                host_stmts.append(copy.deepcopy(stmt))
                sb_stmts.append(copy.deepcopy(stmt))
                continue

        # Any other setup statement (e.g. `self.conn.execute(...)`, `with open(self.temp_file, 'w')`, `logging.info = ...`)
        sb_stmts.append(copy.deepcopy(stmt))

    return cand_attrs, log_attrs, assigned_sb_attrs, sb_stmts, host_stmts, uses_mkdtemp


def _validate_method_supported(
    method: ast.FunctionDef,
    import_aliases: Mapping[str, str],
) -> None:
    """Reject constructs the split grader cannot verify soundly on the host."""
    for node in ast.walk(method):
        if isinstance(node, ast.Assert):
            raise UnsupportedTestPlanError(f"bare `assert` in {method.name} is not supported; use self.assert*")
        if isinstance(node, ast.NamedExpr):
            raise UnsupportedTestPlanError(f"walrus expression in {method.name} is not supported by split grader")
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
    """Ensure every host test method asserts on the host and no host statement (module or class) has side effects."""
    method_assert_counts: dict[str, int] = {}
    host_mod_aliases: dict[str, str] = {}
    host_from_aliases: dict[str, str] = {}

    for node in ast.walk(host_tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if a.name in _FORBIDDEN_HOST_MODULES or top in _FORBIDDEN_HOST_MODULES:
                    raise UnsupportedTestPlanError(f"disallowed host import: {a.name}")
                if top == "os" and a.asname is not None:
                    raise UnsupportedTestPlanError(f"aliased host import of os is disallowed: {a.name} as {a.asname}")
                if a.asname:
                    host_mod_aliases[a.asname] = a.name
                else:
                    host_mod_aliases[top] = top
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            if mod in _FORBIDDEN_HOST_MODULES or top in _FORBIDDEN_HOST_MODULES or top == "os":
                raise UnsupportedTestPlanError(f"disallowed host from-import: from {mod} import ...")
            if top == "tempfile" or top == "sqlite3":
                raise UnsupportedTestPlanError(f"disallowed host from-import: from {mod} import ...")
            for a in node.names:
                if a.name == "*":
                    raise UnsupportedTestPlanError(f"wildcard import from {mod} is disallowed on the host")
                full = f"{mod}.{a.name}"
                if full in ("zipfile.Path", "zipfile.is_zipfile", "tarfile.TarFile", "tarfile.is_tarfile"):
                    raise UnsupportedTestPlanError(f"disallowed host archive import: {full}")
                host_from_aliases[a.asname or a.name] = full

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

    # Scan the ENTIRE host AST (module-level statements, helper functions, setUp, and test methods).
    for sub in ast.walk(host_tree):
        if isinstance(sub, ast.Assert):
            raise UnsupportedTestPlanError("bare assert in host module")
        if not isinstance(sub, ast.Call):
            continue
        fn_src = ast.unparse(sub.func)
        resolved = fn_src
        if isinstance(sub.func, ast.Name):
            if sub.func.id in _FORBIDDEN_HOST_BARE_CALLS:
                raise UnsupportedTestPlanError(f"disallowed host call: {sub.func.id}")
            if sub.func.id in host_from_aliases:
                resolved = host_from_aliases[sub.func.id]
        elif isinstance(sub.func, ast.Attribute):
            head, sep, rest = fn_src.partition(".")
            if head in host_mod_aliases:
                resolved = f"{host_mod_aliases[head]}{sep}{rest}"
            elif head in host_from_aliases:
                resolved = f"{host_from_aliases[head]}{sep}{rest}"

        if allow_path_join and resolved == "os.path.join":
            continue
        if any(resolved == p.rstrip(".") or resolved.startswith(p) for p in _FORBIDDEN_HOST_CALL_PREFIXES):
            raise UnsupportedTestPlanError(f"disallowed host side-effect call: {resolved}")
        if resolved in ("zipfile.Path", "zipfile.is_zipfile", "tarfile.TarFile", "tarfile.is_tarfile"):
            raise UnsupportedTestPlanError(f"disallowed host archive call: {resolved}")
        if isinstance(sub.func, ast.Attribute) and sub.func.attr in _FORBIDDEN_HOST_METHOD_NAMES:
            raise UnsupportedTestPlanError(f"disallowed host mutating/IO method call: {fn_src}")
        if resolved == "open" or fn_src == "open":
            mode = ""
            if len(sub.args) >= 2 and isinstance(sub.args[1], ast.Constant) and isinstance(sub.args[1].value, str):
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
    """Split one ``TestCase`` method into uniform expression-only sandbox steps and trusted host statements.

    Every candidate call / recorded expression produces an identical uniform step dict:
      - ``{"kind": "exec", "src": ...}`` (pure non-candidate setup/fixture step, no value recorded)
      - ``{"kind": "probe", "pid": ..., "expr": ..., "bind": "_vN", "seq": bool}`` (evaluates pure expression
        ``expr`` and binds the result under recorder-generated ``_vN``, returning uniform ``{ok, v|exc}``)
      - ``{"kind": "loop", "vars": [...], "rows": [...], "steps": [...]}`` (host-evaluated typed input rows
        driven one element at a time by the out-of-process recorder)
    """

    def __init__(
        self,
        *,
        method_idx: int,
        repo_symbols: Mapping[str, _HostRepoSymbolRef],
        setup_cand_attrs: set[str],
        setup_log_attrs: set[str],
        setup_assigned_attrs: set[str],
        module_consts: Mapping[str, ast.expr],
        sandbox_imported_names: set[str],
        repo_overridden_methods: set[str],
    ):
        self.method_idx = method_idx
        self.repo_symbols = dict(repo_symbols)
        self.repo_symbol_names = set(repo_symbols)
        self.setup_cand_attrs = set(setup_cand_attrs)
        self.setup_log_attrs = set(setup_log_attrs)
        self.setup_assigned_attrs = set(setup_assigned_attrs) | self.setup_cand_attrs | self.setup_log_attrs
        self.module_consts = dict(module_consts)
        self.sandbox_imported_names = set(sandbox_imported_names)
        self.repo_overridden_methods = set(repo_overridden_methods)
        self.pure_host_methods = _PURE_HOST_STDLIB_METHODS - self.repo_overridden_methods
        self.probe_counter = 0
        self.val_counter = 0
        self.sandbox_obj_vars: set[str] = set()
        self.host_materialized_vars: set[str] = set()
        self.sandbox_only_fixture_vars: set[str] = set()
        self.sandbox_var_map: dict[str, str] = {}
        self.active_loop_vars: set[str] = set()
        self.mutated_arg_exprs: dict[str, ast.expr] = {}
        self.alias_links: dict[str, set[str]] = {}
        self.aliased_passed_keys: set[str] = set()
        self.local_bindings: dict[str, ast.expr] = {}
        self.derived_roots: dict[str, set[str]] = {}
        self.sandbox_used_self_attrs: set[str] = set()
        self.sandbox_used_module_consts: set[str] = set()

    def _collect_value_roots(self, expr: ast.expr) -> set[str]:
        roots: set[str] = set()
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                if sub.id != "self" and sub.id not in self.repo_symbol_names:
                    roots.add(sub.id)
                    roots |= self.derived_roots.get(sub.id, set())
            else:
                sa = _is_self_attr(sub)
                if sa is not None:
                    key = f"self.{sa}"
                    roots.add(key)
                    roots |= self.derived_roots.get(key, set())
        return roots

    def _is_host_safe_expr_stmt(self, stmt: ast.Expr) -> bool:
        """True when a non-candidate expression statement (e.g. ``leaked.append(...)``) can safely mirror on host."""
        loads = _collect_load_names(stmt.value)
        if loads & (
            self.sandbox_only_fixture_vars
            | self.sandbox_obj_vars
            | self.host_materialized_vars
            | self.repo_symbol_names
        ):
            return False
        for sub in ast.walk(stmt.value):
            sa = _is_self_attr(sub)
            if sa is not None and (
                sa in self.setup_cand_attrs or sa in self.setup_log_attrs or sa in ("conn", "temp_file", "temp_dir")
            ):
                return False
            if isinstance(sub, ast.Call):
                fn_src = ast.unparse(sub.func)
                if any(
                    fn_src == p.rstrip(".") or fn_src.startswith(p)
                    for p in (*_FORBIDDEN_HOST_CALL_PREFIXES, "logging.")
                ):
                    return False
                if fn_src == "open" or fn_src in _FORBIDDEN_HOST_BARE_CALLS:
                    return False
                if isinstance(sub.func, ast.Attribute) and sub.func.attr in (
                    *_FORBIDDEN_HOST_METHOD_NAMES,
                    "write",
                    "writelines",
                    "close",
                    "flush",
                    "seek",
                    "truncate",
                    "execute",
                    "executemany",
                    "commit",
                    "rollback",
                ):
                    return False
        return True

    def _next_pid(self) -> str:
        pid = f"m{self.method_idx}_p{self.probe_counter}"
        self.probe_counter += 1
        return pid

    def _next_bind(self) -> str:
        name = f"_v{self.val_counter}"
        self.val_counter += 1
        return name

    def _link_alias(self, a: str, b: str) -> None:
        if a == b:
            return
        grp = (self.alias_links.get(a) or {a}) | (self.alias_links.get(b) or {b})
        for member in grp:
            self.alias_links[member] = grp

    def _sandbox_available_names(self) -> set[str]:
        return (
            self.repo_symbol_names
            | self.sandbox_imported_names
            | set(self.module_consts)
            | set(self.local_bindings)
            | self.sandbox_obj_vars
            | self.sandbox_only_fixture_vars
            | set(self.sandbox_var_map)
            | self.active_loop_vars
            | _SAFE_SANDBOX_BUILTINS
            | {"self"}
        )

    def _check_sandbox_expr_safe(self, raw_expr: ast.expr) -> None:
        """Refuse comprehensions/map/lambda, starred candidate calls, and host-only/unbound names in sandbox exprs."""
        avail = self._sandbox_available_names()
        for sub in ast.walk(raw_expr):
            if isinstance(sub, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.Lambda, ast.NamedExpr)):
                raise UnsupportedTestPlanError(
                    f"comprehension, lambda, or walrus in sandbox probe is not supported: {ast.unparse(raw_expr)}"
                )
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name) and sub.func.id in ("map", "filter"):
                    raise UnsupportedTestPlanError(
                        f"map/filter in sandbox probe is not supported: {ast.unparse(raw_expr)}"
                    )
                if _expr_has_candidate_call(
                    sub, self.repo_symbol_names, self.sandbox_obj_vars, self.setup_cand_attrs
                ) and (
                    any(isinstance(a, ast.Starred) for a in sub.args) or any(kw.arg is None for kw in sub.keywords)
                ):
                    raise UnsupportedTestPlanError(
                        f"starred arguments in candidate call are not supported: {ast.unparse(sub)}"
                    )
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id not in avail:
                raise UnsupportedTestPlanError(f"sandbox expression references host-only or unbound name {sub.id!r}")
            sa = _is_self_attr(sub)
            if sa is not None and sa not in self.setup_assigned_attrs:
                raise UnsupportedTestPlanError(f"sandbox expression references host-only attribute self.{sa}")

    def _rewrite_sandbox_expr(self, expr: ast.expr) -> str:
        """Rewrite any loaded Name in ``self.sandbox_var_map`` to its recorder-generated ``_vN`` binding."""
        if not self.sandbox_var_map:
            return ast.unparse(expr)

        class _VarRewriter(ast.NodeTransformer):
            def __init__(self, vmap: Mapping[str, str]):
                self._vmap = vmap

            def visit_Name(self, node: ast.Name) -> ast.AST:
                if isinstance(node.ctx, ast.Load) and node.id in self._vmap:
                    return ast.parse(self._vmap[node.id], mode="eval").body
                return node

        rewritten = _VarRewriter(self.sandbox_var_map).visit(copy.deepcopy(expr))
        ast.fix_missing_locations(rewritten)
        return ast.unparse(rewritten)

    def _rewrite_sandbox_stmt_src(self, stmt: ast.stmt) -> str:
        if not self.sandbox_var_map:
            return ast.unparse(stmt)

        class _StmtVarRewriter(ast.NodeTransformer):
            def __init__(self, vmap: Mapping[str, str]):
                self._vmap = vmap

            def visit_Name(self, node: ast.Name) -> ast.AST:
                if isinstance(node.ctx, ast.Load) and node.id in self._vmap:
                    return ast.parse(self._vmap[node.id], mode="eval").body
                return node

        rewritten = _StmtVarRewriter(self.sandbox_var_map).visit(copy.deepcopy(stmt))
        ast.fix_missing_locations(rewritten)
        return ast.unparse(rewritten)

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
        expr: str,
        bind: str,
        in_loop: bool,
    ) -> dict[str, Any]:
        try:
            t = ast.parse(expr, mode="eval")
        except SyntaxError:
            t = None
        if t is not None:
            for sub in ast.walk(t):
                sa = _is_self_attr(sub)
                if sa is not None:
                    self.sandbox_used_self_attrs.add(sa)
                if isinstance(sub, ast.Name) and sub.id in self.module_consts:
                    self.sandbox_used_module_consts.add(sub.id)
        return {"kind": "probe", "pid": pid, "expr": expr, "bind": bind, "seq": in_loop}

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

    def _is_definitely_immutable_name(self, var_name: str) -> bool:
        rhs = self.local_bindings.get(var_name)
        if rhs is None:
            rhs = self.module_consts.get(var_name)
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
        in_bool_assert: bool = False,
    ) -> ast.expr:
        if _is_inspect_getsource_call(expr, self.repo_symbols):
            return copy.deepcopy(expr)
        if not self._needs_sandbox_eval(expr):
            return copy.deepcopy(expr)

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
                    self._replace_tainted_subexprs(
                        a, sb_steps, post_host_stmts, in_loop=in_loop, in_bool_assert=in_bool_assert
                    )
                    for a in expr.args
                ]
                new_call.keywords = [
                    ast.keyword(
                        arg=kw.arg,
                        value=self._replace_tainted_subexprs(
                            kw.value, sb_steps, post_host_stmts, in_loop=in_loop, in_bool_assert=in_bool_assert
                        ),
                    )
                    for kw in expr.keywords
                ]
                return new_call

            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Call) and self._needs_sandbox_eval(fn.value):
                if fn.attr in self.repo_overridden_methods and in_bool_assert:
                    raise UnsupportedTestPlanError(
                        f"overridden builtin-subclass method {fn.attr!r} inside boolean assertion is not supported"
                    )
                if fn.attr in self.pure_host_methods:
                    new_recv = self._replace_tainted_subexprs(
                        fn.value, sb_steps, post_host_stmts, in_loop=in_loop, in_bool_assert=False
                    )
                    new_args = [
                        self._replace_tainted_subexprs(
                            a, sb_steps, post_host_stmts, in_loop=in_loop, in_bool_assert=False
                        )
                        for a in expr.args
                    ]
                    new_kws = [
                        ast.keyword(
                            arg=kw.arg,
                            value=self._replace_tainted_subexprs(
                                kw.value, sb_steps, post_host_stmts, in_loop=in_loop, in_bool_assert=False
                            ),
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
                value=self._replace_tainted_subexprs(
                    expr.value, sb_steps, post_host_stmts, in_loop=in_loop, in_bool_assert=False
                ),
                slice=copy.deepcopy(expr.slice),
                ctx=ast.Load(),
            )

        if isinstance(expr, ast.GeneratorExp):
            gen_copy = copy.deepcopy(expr)
            for g in gen_copy.generators:
                if self._needs_sandbox_eval(g.iter):
                    g.iter = self._replace_tainted_subexprs(
                        g.iter, sb_steps, post_host_stmts, in_loop=in_loop, in_bool_assert=False
                    )
            if not self._needs_sandbox_eval(gen_copy.elt):
                return gen_copy

        if isinstance(expr, ast.Compare):
            cmp_copy = copy.deepcopy(expr)
            cmp_copy.left = self._replace_tainted_subexprs(
                expr.left, sb_steps, post_host_stmts, in_loop=in_loop, in_bool_assert=False
            )
            cmp_copy.comparators = [
                self._replace_tainted_subexprs(c, sb_steps, post_host_stmts, in_loop=in_loop, in_bool_assert=False)
                for c in expr.comparators
            ]
            return cmp_copy

        if isinstance(expr, ast.BoolOp):
            bo_copy = copy.deepcopy(expr)
            bo_copy.values = [
                self._replace_tainted_subexprs(
                    v, sb_steps, post_host_stmts, in_loop=in_loop, in_bool_assert=in_bool_assert
                )
                for v in expr.values
            ]
            return bo_copy

        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            return ast.UnaryOp(
                op=ast.Not(),
                operand=self._replace_tainted_subexprs(
                    expr.operand, sb_steps, post_host_stmts, in_loop=in_loop, in_bool_assert=in_bool_assert
                ),
            )

        self._check_sandbox_expr_safe(expr)
        pid = self._next_pid()
        sb_steps.append(
            self._make_probe_step(
                pid=pid,
                expr=self._rewrite_sandbox_expr(expr),
                bind=self._next_bind(),
                in_loop=in_loop,
            )
        )
        self._record_mutated_arg_exprs(expr, sb_steps, post_host_stmts, in_loop=in_loop)
        return _make_get_expr(pid, in_loop=in_loop)

    def _record_mutated_arg_exprs(
        self,
        call_node: ast.AST,
        sb_steps: list[dict[str, Any]],
        host_stmts: list[ast.stmt],
        *,
        in_loop: bool,
    ) -> None:
        """Snapshot mutable Name, self.attr, or Subscript arguments symmetrically across ALL candidate call sites."""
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
                    if arg.id in self.sandbox_only_fixture_vars or self._is_definitely_immutable_name(arg.id):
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
                        )
                    elif isinstance(root, ast.Attribute):
                        sa = _is_self_attr(root)
                        root_ok = (
                            sa is not None
                            and sa not in self.setup_cand_attrs
                            and sa not in self.setup_log_attrs
                            and sa not in ("conn", "temp_file", "temp_dir")
                        )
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
                    if key in self.alias_links:
                        self.aliased_passed_keys |= self.alias_links[key] - {key}
                    pid = self._next_pid()
                    sb_steps.append(
                        self._make_probe_step(
                            pid=pid,
                            expr=self._rewrite_sandbox_expr(target_expr),
                            bind=self._next_bind(),
                            in_loop=in_loop,
                        )
                    )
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
        stdlib_attrs = (*self.pure_host_methods, "prefixlen", "url")
        for st in remaining:
            for sub in ast.walk(st):
                if isinstance(sub, ast.Call):
                    if (
                        isinstance(sub.func, ast.Attribute)
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == var_name
                        and sub.func.attr not in self.pure_host_methods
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
        """Evaluate pure loop iterables on the host and encode typed rows for ONLY sandbox-needed variables."""
        env: dict[str, Any] = {}
        for k, expr in {**self.module_consts, **self.local_bindings}.items():
            try:
                env[k] = ast.literal_eval(expr)
            except (ValueError, SyntaxError):
                continue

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
            return [tname], [[_encode_loop_value(item)] for item in raw_items]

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
                rows.append([_encode_loop_value(item[i]) for i in keep_indices])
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

            # Drop bare-constant expression statements (e.g. method docstrings) so they never ship to the sandbox.
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue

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
                    if len(stmt.body) != 1:
                        raise UnsupportedTestPlanError("multi-statement assertRaises body is not supported")
                    only = stmt.body[0]
                    if (isinstance(only, ast.Expr) and _is_self_call(only.value) is None) or (
                        isinstance(only, ast.Assign)
                        and len(only.targets) == 1
                        and isinstance(only.targets[0], ast.Name)
                    ):
                        raw_expr = only.value
                    else:
                        raise UnsupportedTestPlanError(
                            f"unsupported statement inside assertRaises body: {type(only).__name__}"
                        )
                    self._check_sandbox_expr_safe(raw_expr)
                    pid = self._next_pid()
                    sb_steps.append(
                        self._make_probe_step(
                            pid=pid,
                            expr=self._rewrite_sandbox_expr(raw_expr),
                            bind=self._next_bind(),
                            in_loop=in_loop,
                        )
                    )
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
                    self._record_mutated_arg_exprs(raw_expr, sb_steps, host_stmts, in_loop=in_loop)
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
                        sb_steps.append(self._make_exec_step(self._rewrite_sandbox_stmt_src(stmt)))
                        self.sandbox_only_fixture_vars |= with_vars
                    else:
                        host_stmts.append(copy.deepcopy(stmt))
                    continue

                if len(stmt.items) == 1:
                    item0 = stmt.items[0]
                    ctx_var = f"_shield_ctx_{self.method_idx}_{self.probe_counter}"
                    self.probe_counter += 1
                    enter_src = f"{ctx_var} = {self._rewrite_sandbox_expr(item0.context_expr)}"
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
                has_fail_handler = any(self._block_has_assertions(h.body) for h in stmt.handlers) or bool(
                    stmt.orelse and self._block_has_assertions(stmt.orelse)
                )
                if has_fail_handler and not stmt.finalbody:
                    if stmt.orelse and self._block_has_candidate_activity(stmt.orelse):
                        raise UnsupportedTestPlanError("candidate calls inside try/else are not supported")
                    if any(self._block_has_candidate_activity(h.body) for h in stmt.handlers):
                        raise UnsupportedTestPlanError("candidate calls inside except handler are not supported")
                    for body_node in stmt.body:
                        for sub in ast.walk(body_node):
                            if _is_self_call(sub) is not None:
                                raise UnsupportedTestPlanError(
                                    "self.* calls inside try body with handler are not supported"
                                )
                    if len(stmt.body) != 1:
                        raise UnsupportedTestPlanError("multi-statement try body with handler is not supported")
                    only_try = stmt.body[0]
                    if isinstance(only_try, ast.Expr):
                        raw_expr = only_try.value
                        self._check_sandbox_expr_safe(raw_expr)
                        pid = self._next_pid()
                        sb_steps.append(
                            self._make_probe_step(
                                pid=pid,
                                expr=self._rewrite_sandbox_expr(raw_expr),
                                bind=self._next_bind(),
                                in_loop=in_loop,
                            )
                        )
                        replay_fn = "_shield_replay_exc_seq" if in_loop else "_shield_replay_exc"
                        host_try_body: list[ast.stmt] = [
                            ast.Expr(value=_make_call(replay_fn, [ast.Constant(value=pid)]))
                        ]
                    elif (
                        isinstance(only_try, ast.Assign)
                        and len(only_try.targets) == 1
                        and isinstance(only_try.targets[0], ast.Name)
                    ):
                        raw_expr = only_try.value
                        self._check_sandbox_expr_safe(raw_expr)
                        pid = self._next_pid()
                        bind_name = self._next_bind()
                        tvar = only_try.targets[0].id
                        sb_steps.append(
                            self._make_probe_step(
                                pid=pid,
                                expr=self._rewrite_sandbox_expr(raw_expr),
                                bind=bind_name,
                                in_loop=in_loop,
                            )
                        )
                        self.sandbox_var_map[tvar] = bind_name
                        self.host_materialized_vars.add(tvar)
                        try_ok_var = f"_shield_try_ok_{self.method_idx}_{self.probe_counter}"
                        self.probe_counter += 1
                        stash_fn = "_shield_stash_exc_seq" if in_loop else "_shield_stash_exc"
                        host_stmts.append(
                            ast.Assign(
                                targets=[ast.Name(id=try_ok_var, ctx=ast.Store())],
                                value=ast.Constant(value=False),
                            )
                        )
                        host_stmts.append(
                            ast.Try(
                                body=[
                                    ast.Expr(value=_make_call(stash_fn, [ast.Constant(value=pid)])),
                                    ast.Assign(
                                        targets=[ast.Name(id=try_ok_var, ctx=ast.Store())],
                                        value=ast.Constant(value=True),
                                    ),
                                ],
                                handlers=copy.deepcopy(stmt.handlers),
                                orelse=[],
                                finalbody=[],
                            )
                        )
                        post_try_body: list[ast.stmt] = [
                            ast.Assign(
                                targets=[ast.Name(id=tvar, ctx=ast.Store())],
                                value=_make_call("_shield_decode_stashed", [ast.Constant(value=pid)]),
                            ),
                            *copy.deepcopy(stmt.orelse),
                        ]
                        host_stmts.append(
                            ast.If(
                                test=ast.Name(id=try_ok_var, ctx=ast.Load()),
                                body=post_try_body,
                                orelse=[],
                            )
                        )
                        self._record_mutated_arg_exprs(raw_expr, sb_steps, host_stmts, in_loop=in_loop)
                        continue
                    else:
                        raise UnsupportedTestPlanError(
                            "multi-statement or non-expression try body with handler is not supported"
                        )
                    host_stmts.append(
                        ast.Try(
                            body=host_try_body,
                            handlers=copy.deepcopy(stmt.handlers),
                            orelse=copy.deepcopy(stmt.orelse),
                            finalbody=[],
                        )
                    )
                    self._record_mutated_arg_exprs(raw_expr, sb_steps, host_stmts, in_loop=in_loop)
                    continue

                if stmt.handlers or stmt.orelse:
                    raise UnsupportedTestPlanError(
                        "try/except with candidate calls and non-fail handler or else is not supported"
                    )
                inner_sb, inner_host = self.split_block(stmt.body, in_loop=in_loop)
                sb_steps.extend(inner_sb)
                if stmt.finalbody:
                    sb_steps.append(
                        self._make_exec_step("\n".join(self._rewrite_sandbox_stmt_src(f) for f in stmt.finalbody))
                    )
                host_stmts.extend(inner_host)
                continue

            # 3. `for ...:` loop
            if isinstance(stmt, ast.For):
                if not self._block_has_candidate_activity(stmt.body):
                    host_stmts.append(copy.deepcopy(stmt))
                    continue
                loop_target_names = _collect_store_names(stmt.target)
                prev_loop_vars = set(self.active_loop_vars)
                self.active_loop_vars |= loop_target_names
                try:
                    inner_sb, inner_host = self.split_block(stmt.body, in_loop=True)
                finally:
                    self.active_loop_vars = prev_loop_vars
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
                    method_name, call_node = sc
                    is_bool_assert = method_name in ("assertTrue", "assertFalse")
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
                                replaced = self._replace_tainted_subexprs(
                                    arg, sb_steps, post_host, in_loop=in_loop, in_bool_assert=is_bool_assert
                                )
                                new_args.append(self._substitute_mutated_arg_exprs(replaced))
                                continue
                        new_args.append(
                            self._replace_tainted_subexprs(
                                arg, sb_steps, post_host, in_loop=in_loop, in_bool_assert=is_bool_assert
                            )
                        )
                    new_kws = [
                        ast.keyword(
                            arg=kw.arg,
                            value=self._replace_tainted_subexprs(
                                kw.value, sb_steps, post_host, in_loop=in_loop, in_bool_assert=False
                            ),
                        )
                        for kw in call_node.keywords
                    ]
                    new_call = ast.Call(func=copy.deepcopy(call_node.func), args=new_args, keywords=new_kws)
                    host_stmts.append(ast.Expr(value=new_call))
                    host_stmts.extend(post_host)
                    continue

                if self._needs_sandbox_eval(stmt.value):
                    if (
                        isinstance(stmt.value, ast.Call)
                        and isinstance(stmt.value.func, ast.Attribute)
                        and not self._needs_sandbox_eval(stmt.value.func.value)
                    ):
                        raise UnsupportedTestPlanError(
                            f"mutating non-candidate receiver with candidate expression is not supported: {ast.unparse(stmt.value)}"
                        )
                    self._check_sandbox_expr_safe(stmt.value)
                    pid = self._next_pid()
                    sb_steps.append(
                        self._make_probe_step(
                            pid=pid,
                            expr=self._rewrite_sandbox_expr(stmt.value),
                            bind=self._next_bind(),
                            in_loop=in_loop,
                        )
                    )
                    host_stmts.append(ast.Expr(value=_make_get_expr(pid, in_loop=in_loop)))
                    self._record_mutated_arg_exprs(stmt.value, sb_steps, host_stmts, in_loop=in_loop)
                    continue

                if _collect_load_names(stmt.value) & self.sandbox_only_fixture_vars:
                    sb_steps.append(self._make_exec_step(self._rewrite_sandbox_stmt_src(stmt)))
                    continue

                if self._block_has_candidate_activity(remaining):
                    if self._is_host_safe_expr_stmt(stmt):
                        stmt_loads = _collect_load_names(stmt.value)
                        stmt_self_attrs = {
                            sa for sub in ast.walk(stmt.value) if (sa := _is_self_attr(sub)) is not None
                        }
                        needed_in_sandbox = False
                        for rem in remaining:
                            for sub in ast.walk(rem):
                                if isinstance(sub, ast.expr) and self._needs_sandbox_eval(sub):
                                    if _collect_load_names(sub) & stmt_loads:
                                        needed_in_sandbox = True
                                        break
                                    if stmt_self_attrs and any(
                                        _is_self_attr(s) in stmt_self_attrs for s in ast.walk(sub)
                                    ):
                                        needed_in_sandbox = True
                                        break
                            if needed_in_sandbox:
                                break
                        if needed_in_sandbox:
                            sb_steps.append(self._make_exec_step(self._rewrite_sandbox_stmt_src(stmt)))
                        host_stmts.append(copy.deepcopy(stmt))
                    else:
                        sb_steps.append(self._make_exec_step(self._rewrite_sandbox_stmt_src(stmt)))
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
                        self._check_sandbox_expr_safe(stmt.value)
                        pid = self._next_pid()
                        bind_name = self._next_bind()
                        sb_steps.append(
                            self._make_probe_step(
                                pid=pid,
                                expr=self._rewrite_sandbox_expr(stmt.value),
                                bind=bind_name,
                                in_loop=in_loop,
                            )
                        )
                        for el_i, el in enumerate(target_node.elts):
                            if isinstance(el, ast.Name):
                                self.sandbox_var_map[el.id] = f"{bind_name}[{el_i}]"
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
                    val_roots = self._collect_value_roots(stmt.value)
                    for un in unpacked_names:
                        self.derived_roots[un] = set(val_roots)
                    sb_steps.append(self._make_exec_step(self._rewrite_sandbox_stmt_src(stmt)))
                    continue

                var_name = target_node.id
                if self._needs_sandbox_eval(stmt.value):
                    self._check_sandbox_expr_safe(stmt.value)
                    pid = self._next_pid()
                    bind_name = self._next_bind()
                    sb_steps.append(
                        self._make_probe_step(
                            pid=pid,
                            expr=self._rewrite_sandbox_expr(stmt.value),
                            bind=bind_name,
                            in_loop=in_loop,
                        )
                    )
                    self.sandbox_var_map[var_name] = bind_name
                    used_as_cand_obj = self._future_uses_as_candidate_arg_or_attr(var_name, remaining)
                    if used_as_cand_obj:
                        self.sandbox_obj_vars.add(var_name)
                        if self._future_uses_in_host_non_cand(var_name, remaining):
                            host_stmts.append(
                                ast.Assign(
                                    targets=[ast.Name(id=var_name, ctx=ast.Store())],
                                    value=_make_get_expr(pid, in_loop=in_loop),
                                )
                            )
                            self.host_materialized_vars.add(var_name)
                        else:
                            host_stmts.append(ast.Expr(value=_make_get_expr(pid, in_loop=in_loop)))
                    else:
                        self.sandbox_obj_vars.discard(var_name)
                        host_stmts.append(
                            ast.Assign(
                                targets=[ast.Name(id=var_name, ctx=ast.Store())],
                                value=_make_get_expr(pid, in_loop=in_loop),
                            )
                        )
                        self.host_materialized_vars.add(var_name)
                    self._record_mutated_arg_exprs(stmt.value, sb_steps, host_stmts, in_loop=in_loop)
                    continue

                self.sandbox_obj_vars.discard(var_name)
                self.host_materialized_vars.discard(var_name)
                self.sandbox_var_map.pop(var_name, None)
                for mk in [k for k in self.mutated_arg_exprs if k == var_name or k.startswith(f"{var_name}[")]:
                    del self.mutated_arg_exprs[mk]
                self.local_bindings[var_name] = copy.deepcopy(stmt.value)
                self.derived_roots[var_name] = self._collect_value_roots(stmt.value)
                if isinstance(stmt.value, (ast.Name, ast.Attribute, ast.Subscript)):
                    self._link_alias(var_name, ast.unparse(stmt.value))
                elif isinstance(stmt.value, (ast.Tuple, ast.List, ast.Dict, ast.BoolOp, ast.IfExp)):
                    for load_n in _collect_load_names(stmt.value):
                        if load_n not in self.repo_symbol_names and load_n != "self":
                            self._link_alias(var_name, load_n)
                    for sub in ast.walk(stmt.value):
                        sa = _is_self_attr(sub)
                        if sa is not None:
                            self._link_alias(var_name, f"self.{sa}")
                if not _is_host_unsafe_fixture_expr(stmt.value) and not (
                    _collect_load_names(stmt.value) & self.sandbox_only_fixture_vars
                ):
                    host_stmts.append(copy.deepcopy(stmt))
                else:
                    self.sandbox_only_fixture_vars.add(var_name)
                sb_steps.append({"kind": "assign", "var": var_name, "src": self._rewrite_sandbox_stmt_src(stmt)})
                continue

            raise UnsupportedTestPlanError(f"unsupported statement in test method: {type(stmt).__name__}")

        return sb_steps, host_stmts

    def validate_no_expected_or_alias_leaks(
        self,
        pruned_steps: list[dict[str, Any]],
        host_stmts: list[ast.stmt],
    ) -> None:
        """Refuse plans where a sandbox-indexed/accessed container or aliased candidate arg is read on host assertions."""
        sb_container_roots: set[str] = set()
        sb_indirect_container_reads: set[str] = set()
        direct_cand_arg_roots: set[str] = set()
        _SCALAR_CONST_TYPES = (str, bytes, int, float, bool, type(None))

        def _is_scalar_const_expr(expr: ast.AST) -> bool:
            if isinstance(expr, ast.Constant) and isinstance(expr.value, _SCALAR_CONST_TYPES):
                return True
            return (
                isinstance(expr, ast.UnaryOp)
                and isinstance(expr.op, (ast.UAdd, ast.USub))
                and isinstance(expr.operand, ast.Constant)
                and isinstance(expr.operand.value, (int, float))
            )

        test_owned_all = set(self.module_consts) | set(self.local_bindings)
        test_owned_containers = {
            name
            for name in test_owned_all
            if not (
                (name in self.local_bindings and _is_scalar_const_expr(self.local_bindings[name]))
                or (name in self.module_consts and _is_scalar_const_expr(self.module_consts[name]))
            )
        }
        non_repo_roots = test_owned_containers - self.repo_symbol_names - self.sandbox_imported_names - {"self"}

        def _record_container_root(expr: ast.AST, target_set: set[str]) -> None:
            for sub in ast.walk(expr):
                if (
                    isinstance(sub, ast.Name)
                    and isinstance(sub.ctx, ast.Load)
                    and not sub.id.startswith("_v")
                    and sub.id != "self"
                    and sub.id not in self.repo_symbol_names
                    and sub.id not in self.sandbox_imported_names
                ):
                    target_set.add(sub.id)
                else:
                    sa = _is_self_attr(sub)
                    if sa is not None:
                        target_set.add(f"self.{sa}")

        def _is_repo_or_cand_call(call: ast.Call) -> bool:
            if isinstance(call.func, ast.Name) and call.func.id in self.repo_symbol_names:
                return True
            if isinstance(call.func, ast.Attribute):
                sa = _is_self_attr(call.func)
                if sa is not None and sa in self.setup_cand_attrs:
                    return True
                if isinstance(call.func.value, ast.Name) and (
                    call.func.value.id in self.repo_symbol_names
                    or call.func.value.id in self.sandbox_obj_vars
                    or call.func.value.id.startswith("_v")
                ):
                    return True
            return False

        def _collect_sb_container_reads(steps: list[dict[str, Any]]) -> None:
            for stp in steps:
                if stp["kind"] == "loop":
                    _collect_sb_container_reads(stp["steps"])
                    continue
                for key in ("src", "expr"):
                    txt = stp.get(key) or ""
                    if not txt:
                        continue
                    try:
                        tr = ast.parse(txt)
                    except SyntaxError:
                        continue
                    call_func_ids = {id(n.func) for n in ast.walk(tr) if isinstance(n, ast.Call)}
                    direct_arg_node_ids: set[int] = set()
                    for n in ast.walk(tr):
                        if isinstance(n, ast.Call) and _is_repo_or_cand_call(n):
                            for arg in (*n.args, *(kw.value for kw in n.keywords)):
                                if isinstance(arg, ast.Name) and arg.id in non_repo_roots:
                                    direct_arg_node_ids.add(id(arg))
                                    direct_cand_arg_roots.add(arg.id)
                                elif (sa := _is_self_attr(arg)) is not None:
                                    direct_arg_node_ids.add(id(arg))
                                    direct_cand_arg_roots.add(f"self.{sa}")
                    for n in ast.walk(tr):
                        if (
                            isinstance(n, ast.Name)
                            and isinstance(n.ctx, ast.Load)
                            and id(n) not in direct_arg_node_ids
                            and not n.id.startswith("_v")
                            and n.id != "self"
                            and n.id not in self.repo_symbol_names
                            and n.id not in self.sandbox_imported_names
                        ):
                            sb_indirect_container_reads.add(n.id)
                        elif id(n) not in direct_arg_node_ids and (sa := _is_self_attr(n)) is not None:
                            sb_indirect_container_reads.add(f"self.{sa}")
                        if isinstance(n, ast.Subscript):
                            _record_container_root(n.value, sb_container_roots)
                        elif isinstance(n, ast.Call):
                            if isinstance(n.func, ast.Attribute):
                                recv = n.func.value
                                if (isinstance(recv, ast.Name) and recv.id in non_repo_roots) or _is_self_attr(
                                    recv
                                ) is not None:
                                    _record_container_root(recv, sb_container_roots)
                            if not _is_repo_or_cand_call(n):
                                for arg in (*n.args, *(kw.value for kw in n.keywords)):
                                    for sub in ast.walk(arg):
                                        if isinstance(sub, ast.Name) and sub.id in non_repo_roots:
                                            sb_container_roots.add(sub.id)
                                        elif (sa := _is_self_attr(sub)) is not None:
                                            sb_container_roots.add(f"self.{sa}")
                        elif (
                            isinstance(n, ast.Attribute)
                            and id(n) not in call_func_ids
                            and isinstance(n.value, ast.Name)
                            and n.value.id in non_repo_roots
                        ):
                            sb_container_roots.add(n.value.id)

        _collect_sb_container_reads(pruned_steps)

        host_expected_roots: set[str] = set()
        host_sub_expected_roots: set[str] = set()
        host_assert_keys: set[str] = set()
        host_block = ast.Module(body=host_stmts, type_ignores=[])
        for sub in ast.walk(host_block):
            sc = _is_self_call(sub)
            if sc is None or sc[0] not in _ASSERT_METHODS:
                continue
            for arg in sc[1].args:
                for n in ast.walk(arg):
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id.startswith("_shield_"):
                        continue
                    if isinstance(n, ast.Subscript):
                        _record_container_root(n.value, host_sub_expected_roots)
                    elif (
                        isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in non_repo_roots
                    ):
                        host_sub_expected_roots.add(n.value.id)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if (
                            n.id != "self"
                            and n.id not in self.host_materialized_vars
                            and not n.id.startswith("_shield_")
                        ):
                            host_expected_roots.add(n.id)
                            host_assert_keys.add(n.id)
                    else:
                        sa = _is_self_attr(n)
                        if sa is not None:
                            host_expected_roots.add(f"self.{sa}")
                            host_assert_keys.add(f"self.{sa}")

        expanded_expected = set(host_expected_roots)
        changed = True
        while changed:
            changed = False
            for r in list(expanded_expected):
                deps = self.derived_roots.get(r)
                if deps and not deps.issubset(expanded_expected):
                    expanded_expected |= deps
                    changed = True

        expanded_sub_expected = set(host_sub_expected_roots)
        changed = True
        while changed:
            changed = False
            for r in list(expanded_sub_expected):
                deps = self.derived_roots.get(r)
                if deps and not deps.issubset(expanded_sub_expected):
                    expanded_sub_expected |= deps
                    changed = True

        leaked = (
            (sb_container_roots & expanded_expected)
            | ((sb_indirect_container_reads & non_repo_roots) & expanded_sub_expected)
        ) - direct_cand_arg_roots
        if leaked:
            raise UnsupportedTestPlanError(
                f"container read in sandbox cannot also be read on host assertion expected side: {sorted(leaked)}"
            )
        aliased_hit = self.aliased_passed_keys & host_assert_keys
        if aliased_hit:
            raise UnsupportedTestPlanError(
                f"aliased candidate argument asserted on host is not supported: {sorted(aliased_hit)}"
            )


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
    for stmt in reversed(setup_stmts):
        stmt_src = ast.unparse(stmt)
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            sa = _root_self_attr_of_target(stmt.targets[0])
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
        elif isinstance(stmt, ast.AugAssign):
            sa = _root_self_attr_of_target(stmt.target)
            if sa is not None:
                if sa not in live_attrs:
                    continue
                for sub in ast.walk(stmt.value):
                    dep = _is_self_attr(sub)
                    if dep is not None:
                        live_attrs.add(dep)
        kept.append(stmt)
    kept.reverse()
    return [ast.unparse(s) for s in kept]


class _SandboxAlphaRenamer(ast.NodeTransformer):
    """Alpha-rename sandbox test locals, loop variables, module constants, ``self.<attr>``, and nested def locals."""

    def __init__(
        self,
        name_map: Mapping[str, str],
        self_attr_map: Mapping[str, str],
        *,
        rename_def_params: bool = False,
        param_counter: list[int] | None = None,
    ):
        self._name_map = name_map
        self._self_attr_map = self_attr_map
        self._rename_def_params = rename_def_params
        self._param_counter = param_counter if param_counter is not None else [0]

    def _visit_func_node(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        if node.name in self._name_map:
            node.name = self._name_map[node.name]
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.args.defaults = [self.visit(d) for d in node.args.defaults]
        node.args.kw_defaults = [self.visit(d) if d is not None else None for d in node.args.kw_defaults]
        arg_nodes = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        if node.args.vararg is not None:
            arg_nodes.append(node.args.vararg)
        if node.args.kwarg is not None:
            arg_nodes.append(node.args.kwarg)
        arg_names = {a.arg for a in arg_nodes}
        sub_map = {k: v for k, v in self._name_map.items() if k not in arg_names}
        if self._rename_def_params:
            for a in arg_nodes:
                if a.arg == "self":
                    continue
                new_arg = f"_l{self._param_counter[0]}"
                self._param_counter[0] += 1
                sub_map[a.arg] = new_arg
                a.arg = new_arg
        sub = _SandboxAlphaRenamer(
            sub_map,
            self._self_attr_map,
            rename_def_params=self._rename_def_params,
            param_counter=self._param_counter,
        )
        node.body = [sub.visit(s) for s in node.body]
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._visit_func_node(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._visit_func_node(node)

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        node.args.defaults = [self.visit(d) for d in node.args.defaults]
        node.args.kw_defaults = [self.visit(d) if d is not None else None for d in node.args.kw_defaults]
        arg_names = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
        if node.args.vararg is not None:
            arg_names.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            arg_names.add(node.args.kwarg.arg)
        sub_map = {k: v for k, v in self._name_map.items() if k not in arg_names}
        sub = _SandboxAlphaRenamer(
            sub_map,
            self._self_attr_map,
            rename_def_params=self._rename_def_params,
            param_counter=self._param_counter,
        )
        node.body = sub.visit(node.body)
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        if node.type is not None:
            node.type = self.visit(node.type)
        if node.name and node.name in self._name_map:
            node.name = self._name_map[node.name]
        node.body = [self.visit(s) for s in node.body]
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        sa = _is_self_attr(node)
        if sa is not None and sa in self._self_attr_map:
            return ast.Attribute(
                value=ast.Name(id="self", ctx=ast.Load()),
                attr=self._self_attr_map[sa],
                ctx=node.ctx,
            )
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self._name_map:
            return ast.Name(id=self._name_map[node.id], ctx=node.ctx)
        return node


def _rewrite_sandbox_code(
    src: str,
    name_map: Mapping[str, str],
    self_attr_map: Mapping[str, str],
    *,
    mode: str = "exec",
    rename_def_params: bool = False,
    param_counter: list[int] | None = None,
) -> str:
    if not name_map and not self_attr_map and not rename_def_params:
        return src
    tree = ast.parse(src, mode=mode)
    rewritten = _SandboxAlphaRenamer(
        name_map,
        self_attr_map,
        rename_def_params=rename_def_params,
        param_counter=param_counter,
    ).visit(tree)
    ast.fix_missing_locations(rewritten)
    return ast.unparse(rewritten)


def _alpha_rename_step_list(
    steps: list[dict[str, Any]],
    name_map: Mapping[str, str],
    self_attr_map: Mapping[str, str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for stp in steps:
        kind = stp["kind"]
        if kind == "assign":
            out.append(
                {
                    "kind": "assign",
                    "var": name_map.get(stp["var"], stp["var"]),
                    "src": _rewrite_sandbox_code(stp["src"], name_map, self_attr_map, mode="exec"),
                }
            )
        elif kind == "exec":
            out.append(
                {"kind": "exec", "src": _rewrite_sandbox_code(stp["src"], name_map, self_attr_map, mode="exec")}
            )
        elif kind == "probe":
            out.append(
                {
                    **stp,
                    "expr": _rewrite_sandbox_code(stp["expr"], name_map, self_attr_map, mode="eval"),
                }
            )
        elif kind == "loop":
            out.append(
                {
                    **stp,
                    "vars": [name_map.get(v, v) for v in stp["vars"]],
                    "steps": _alpha_rename_step_list(stp["steps"], name_map, self_attr_map),
                }
            )
        else:
            out.append(stp)
    return out


def _collect_bound_names_from_src(src: str, protected: set[str], seen: set[str], out: list[str]) -> None:
    def _add(name: str) -> None:
        if (
            name in seen
            or name in protected
            or (name.startswith("_v") and name[2:].isdigit())
            or name.startswith("_shield_ctx_")
        ):
            return
        seen.add(name)
        out.append(name)

    for sub in ast.walk(ast.parse(src)):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            _add(sub.id)
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) or (
            isinstance(sub, ast.ExceptHandler) and sub.name
        ):
            _add(sub.name)


def _collect_sandbox_local_names(
    steps: list[dict[str, Any]],
    protected: set[str],
    *,
    extra_srcs: Sequence[str] = (),
) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        if (
            name in seen
            or name in protected
            or (name.startswith("_v") and name[2:].isdigit())
            or name.startswith("_shield_ctx_")
        ):
            return
        seen.add(name)
        names.append(name)

    for extra in extra_srcs:
        _collect_bound_names_from_src(extra, protected, seen, names)

    def _walk(stps: list[dict[str, Any]]) -> None:
        for stp in stps:
            kind = stp["kind"]
            if kind == "assign":
                _add(stp["var"])
            elif kind == "exec":
                _collect_bound_names_from_src(stp["src"], protected, seen, names)
            elif kind == "loop":
                for v in stp["vars"]:
                    _add(v)
                _walk(stp["steps"])

    _walk(steps)
    return names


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
    repo_overridden_methods = _find_repo_overridden_builtin_methods(repo_files)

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
                    if a.asname:
                        import_aliases[a.asname] = a.name
                    else:
                        top = a.name.split(".")[0]
                        import_aliases[top] = top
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

    # Sort test classes alphabetically to match unittest.TestLoader order.
    test_classes.sort(key=lambda cls: cls.name)

    # Sandbox imports: NEVER import unittest or unittest.mock! Keep only non-unittest stdlib + repo imports.
    sandbox_imports: list[str] = []
    sandbox_imported_names: set[str] = set()
    for imp in stdlib_imports:
        if isinstance(imp, ast.Import):
            kept_names = [a for a in imp.names if a.name.split(".")[0] != "unittest"]
            if kept_names:
                sandbox_imports.append(ast.unparse(ast.Import(names=kept_names)))
                for a in kept_names:
                    sandbox_imported_names.add(a.asname or a.name.split(".")[0])
        elif isinstance(imp, ast.ImportFrom):
            if (imp.module or "").split(".")[0] != "unittest":
                sandbox_imports.append(ast.unparse(imp))
                for a in imp.names:
                    if a.name != "*":
                        sandbox_imported_names.add(a.asname or a.name)
    for imp in repo_imports:
        sandbox_imports.append(ast.unparse(imp))

    host_body_stmts: list[ast.stmt] = list(stdlib_imports) + list(other_top_stmts)
    expected_methods: list[str] = []
    sandbox_methods: list[dict[str, Any]] = []
    all_used_module_consts: set[str] = set()
    any_uses_mkdtemp = False
    global_method_idx = 0

    for cls in test_classes:
        for base in cls.bases:
            bsrc = ast.unparse(base)
            if "IsolatedAsyncioTestCase" in bsrc:
                raise UnsupportedTestPlanError(f"async TestCase base {bsrc!r} in {cls.name} is not supported")

        setup_fn: ast.FunctionDef | None = None
        teardown_fn: ast.FunctionDef | None = None
        test_methods: list[ast.FunctionDef] = []
        helper_methods: list[ast.FunctionDef] = []

        for item in cls.body:
            if isinstance(item, ast.AsyncFunctionDef):
                raise UnsupportedTestPlanError(f"async method {cls.name}.{item.name} is not supported")
            if isinstance(item, ast.FunctionDef):
                if item.name == "setUp":
                    setup_fn = item
                elif item.name == "tearDown":
                    teardown_fn = item
                elif item.name.startswith("test"):
                    test_methods.append(item)
                else:
                    helper_methods.append(item)
            elif isinstance(item, ast.Pass) or (
                isinstance(item, ast.Expr)
                and isinstance(item.value, ast.Constant)
                and isinstance(item.value.value, str)
            ):
                continue
            else:
                raise UnsupportedTestPlanError(f"unsupported class item {type(item).__name__} in {cls.name}")

        # Sort test methods alphabetically to match unittest.TestLoader order.
        test_methods.sort(key=lambda fn: fn.name)

        (
            setup_cand_attrs,
            setup_log_attrs,
            setup_assigned_attrs,
            sb_setup_stmts,
            host_setup_stmts,
            uses_mkdtemp,
        ) = _split_setup_method(setup_fn, set(repo_symbols))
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

        teardown_lines = (
            [
                ast.unparse(s)
                for s in teardown_fn.body
                if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
            ]
            if teardown_fn is not None
            else []
        )
        setup_attr_rename = {attr: f"_a{i}" for i, attr in enumerate(sorted(setup_assigned_attrs))}
        protected_local_names = (
            set(repo_symbols) | sandbox_imported_names | _SAFE_SANDBOX_BUILTINS | {"self", "_shield_temp_dir"}
        )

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
                setup_assigned_attrs=setup_assigned_attrs,
                module_consts=module_consts,
                sandbox_imported_names=sandbox_imported_names,
                repo_overridden_methods=repo_overridden_methods,
            )
            sb_steps, host_stmts = splitter.split_block(tm.body, in_loop=False)
            sb_steps = _prune_dead_steps(sb_steps)
            splitter.validate_no_expected_or_alias_leaks(sb_steps, host_stmts)
            all_used_module_consts |= splitter.sandbox_used_module_consts

            used_setup_attrs = splitter.sandbox_used_self_attrs | setup_cand_attrs | setup_log_attrs
            pruned_setup_lines = _prune_setup_steps(sb_setup_stmts, used_setup_attrs)

            local_names = _collect_sandbox_local_names(
                sb_steps,
                protected_local_names,
                extra_srcs=(*pruned_setup_lines, *teardown_lines),
            )
            local_rename = {n: f"_l{i}" for i, n in enumerate(local_names)}
            renamed_steps = _alpha_rename_step_list(sb_steps, local_rename, setup_attr_rename)
            renamed_setup = [
                _rewrite_sandbox_code(s, local_rename, setup_attr_rename, mode="exec") for s in pruned_setup_lines
            ]
            renamed_teardown = [
                _rewrite_sandbox_code(s, local_rename, setup_attr_rename, mode="exec") for s in teardown_lines
            ]

            sandbox_methods.append(
                {
                    "id": str(m_idx),
                    "argv_override": argv_override,
                    "uses_mkdtemp": uses_mkdtemp,
                    "setup": renamed_setup,
                    "steps": renamed_steps,
                    "teardown": renamed_teardown,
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

    # Module-level constants go to sandbox only if referenced by a remaining sandbox step, alpha-renamed to `_cN`.
    used_const_keys = [k for k in sorted(all_used_module_consts) if k in module_consts]
    mod_const_rename = {k: f"_c{i}" for i, k in enumerate(used_const_keys)}
    sandbox_module_consts: list[str] = []
    for k in used_const_keys:
        mc_node = ast.Assign(targets=[ast.Name(id=k, ctx=ast.Store())], value=copy.deepcopy(module_consts[k]))
        ast.fix_missing_locations(mc_node)
        sandbox_module_consts.append(_rewrite_sandbox_code(ast.unparse(mc_node), mod_const_rename, {}, mode="exec"))
    if mod_const_rename:
        for sm in sandbox_methods:
            sm["setup"] = [_rewrite_sandbox_code(s, mod_const_rename, {}, mode="exec") for s in sm["setup"]]
            sm["steps"] = _alpha_rename_step_list(sm["steps"], mod_const_rename, {})
            sm["teardown"] = [_rewrite_sandbox_code(s, mod_const_rename, {}, mode="exec") for s in sm["teardown"]]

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


# Candidate worker fed to `python -I -S -` over stdin pipe (ZERO probe code in sys.orig_argv or environ!).
_CANDIDATE_WORKER_SRC = r"""
def _shield_worker_main(_cmd_fd, _resp_fd):
    import base64 as _b64
    import collections as _col
    import io as _io
    import json as _json
    import logging as _logging
    import math as _math
    import os as _os
    import re as _re
    import sys as _sys
    import threading as _threading
    import types as _types

    _main_mod = _sys.modules.get('__main__')
    if _main_mod is not None:
        _main_mod.__dict__.pop('_shield_worker_main', None)
    del _main_mod

    def _opt_import(name):
        try:
            mod = __import__(name, fromlist=['*'])
            return mod
        except ImportError:
            return None

    _ag = _opt_import('argparse')
    _binascii = _opt_import('binascii')
    _csv = _opt_import('csv')
    _em = _opt_import('email.message')
    _enum = _opt_import('enum')
    _ip = _opt_import('ipaddress')
    _pl = _opt_import('pathlib')
    _sq = _opt_import('sqlite3')
    _tarfile = _opt_import('tarfile')
    _uerr = _opt_import('urllib.error')
    _et = _opt_import('xml.etree.ElementTree')
    _zipfile = _opt_import('zipfile')

    _os.set_inheritable(_cmd_fd, False)
    _os.set_inheritable(_resp_fd, False)
    _cmd_ino = _os.fstat(_cmd_fd).st_ino
    _resp_ino = _os.fstat(_resp_fd).st_ino

    # Capture private references BEFORE any candidate code is ever imported!
    _cmd_f = _os.fdopen(_cmd_fd, 'r', encoding='utf-8')
    _resp_f = _os.fdopen(_resp_fd, 'w', encoding='utf-8')
    _json_loads = _json.loads
    _json_encode = _json.JSONEncoder(allow_nan=False).encode
    _b64encode = _b64.b64encode
    _b64decode = _b64.b64decode
    _orig_cwd = _os.getcwd()
    _orig_argv = list(_sys.argv)
    _orig_info = _logging.info
    _orig_error = _logging.error
    _base_sys_path = [p for p in _sys.path if p not in ('', _orig_cwd)]

    # Spawn isolated candidate execution thread BEFORE reading the RPC token or installing the audit hook.
    # Candidate code runs exclusively on _exec_thread, whose call stack never holds _tok/_seq/_encode/_send.
    _req_ev = _threading.Event()
    _done_ev = _threading.Event()
    _req_slot = [None]
    _res_slot = [None]
    _runner_ns = {'__builtins__': __builtins__}
    exec(
        "def _shield_make_runner(_req_ev, _done_ev, _req_slot, _res_slot, _os, _sys, _logging, _orig_cwd, _orig_argv, _orig_info, _orig_error, _base_sys_path, _b64decode):\n"
        "    _type = type\n"
        "    def _decode_loop_val(obj):\n"
        "        if _type(obj) is dict and '__t__' in obj:\n"
        "            tg = obj['__t__']\n"
        "            if tg == 'bytes':\n"
        "                return _b64decode(obj['b64'].encode('ascii'))\n"
        "            if tg == 'tuple':\n"
        "                return tuple(_decode_loop_val(x) for x in obj['v'])\n"
        "            if tg == 'list':\n"
        "                return [_decode_loop_val(x) for x in obj['v']]\n"
        "            if tg == 'dict':\n"
        "                return {_decode_loop_val(k): _decode_loop_val(v) for k, v in obj['items']}\n"
        "        return obj\n"
        "    class _CaseBox:\n"
        "        pass\n"
        "    _mod_ns = {}\n"
        "    _method_ns = {}\n"
        "    _cur_self = None\n"
        "    def _run():\n"
        "        nonlocal _mod_ns, _method_ns, _cur_self\n"
        "        while True:\n"
        "            _req_ev.wait()\n"
        "            _req_ev.clear()\n"
        "            _msg = _req_slot[0]\n"
        "            _req_slot[0] = None\n"
        "            if _msg is None:\n"
        "                _res_slot[0] = (True, None)\n"
        "                _done_ev.set()\n"
        "                return\n"
        "            _op = _msg['op']\n"
        "            if _op == 'quit':\n"
        "                _res_slot[0] = (True, None)\n"
        "                _done_ev.set()\n"
        "                return\n"
        "            elif _op == 'init':\n"
        "                _extra = _msg.get('extra_sys_path') or []\n"
        "                _repo_mods = set(_msg.get('repo_modules') or [])\n"
        "                for _rm in list(_sys.modules):\n"
        "                    if _rm in _repo_mods or _rm.split('.')[0] in _repo_mods:\n"
        "                        _sys.modules.pop(_rm, None)\n"
        "                _sys.path = [_orig_cwd] + [_os.path.join(_orig_cwd, p) for p in _extra] + list(_base_sys_path)\n"
        "                try:\n"
        "                    for _imp in _msg.get('imports') or []:\n"
        "                        exec(compile(_imp, '<probe_init>', 'exec'), _mod_ns)\n"
        "                    for _mc in _msg.get('module_consts') or []:\n"
        "                        exec(compile(_mc, '<probe_init>', 'exec'), _mod_ns)\n"
        "                    _res_slot[0] = (True, None)\n"
        "                except BaseException as _e:\n"
        "                    _res_slot[0] = (False, _e)\n"
        "            elif _op == 'begin_method':\n"
        "                _cur_self = _CaseBox()\n"
        "                _method_ns = dict(_mod_ns)\n"
        "                _method_ns['self'] = _cur_self\n"
        "                if _msg.get('temp_dir') is not None:\n"
        "                    _method_ns['_shield_temp_dir'] = _msg['temp_dir']\n"
        "                _av = _msg.get('argv_override')\n"
        "                _sys.argv = list(_av) if _av is not None else list(_orig_argv)\n"
        "                try:\n"
        "                    for _s in _msg.get('setup') or []:\n"
        "                        exec(compile(_s, '<probe_setup>', 'exec'), _method_ns)\n"
        "                    _res_slot[0] = (True, None)\n"
        "                except BaseException as _e:\n"
        "                    _res_slot[0] = (False, _e)\n"
        "            elif _op == 'bind':\n"
        "                for _k, _v in (_msg.get('bindings') or {}).items():\n"
        "                    _method_ns[_k] = _decode_loop_val(_v)\n"
        "                _res_slot[0] = (True, None)\n"
        "            elif _op == 'exec':\n"
        "                try:\n"
        "                    exec(compile(_msg['src'], '<probe_exec>', 'exec'), _method_ns)\n"
        "                    _res_slot[0] = (True, None)\n"
        "                except BaseException as _e:\n"
        "                    _res_slot[0] = (False, _e)\n"
        "            elif _op == 'step':\n"
        "                _expr = _msg['expr']\n"
        "                _bind = _msg['bind']\n"
        "                try:\n"
        "                    _val = eval(compile(_expr, '<step>', 'eval'), _method_ns)\n"
        "                    _method_ns[_bind] = _val\n"
        "                    _res_slot[0] = (True, _val)\n"
        "                except BaseException as _e:\n"
        "                    _res_slot[0] = (False, _e)\n"
        "            elif _op == '_sq_fetch':\n"
        "                try:\n"
        "                    _res_slot[0] = (True, _msg['cur'].fetchall())\n"
        "                except BaseException as _e:\n"
        "                    _res_slot[0] = (False, _e)\n"
        "            elif _op == 'end_method':\n"
        "                _td_exc = None\n"
        "                try:\n"
        "                    for _s in _msg.get('teardown') or []:\n"
        "                        exec(compile(_s, '<probe_teardown>', 'exec'), _method_ns)\n"
        "                except BaseException as _e:\n"
        "                    _td_exc = _e\n"
        "                finally:\n"
        "                    _logging.info = _orig_info\n"
        "                    _logging.error = _orig_error\n"
        "                    _sys.argv = list(_orig_argv)\n"
        "                    try:\n"
        "                        _os.chdir(_orig_cwd)\n"
        "                    except OSError:\n"
        "                        pass\n"
        "                if _td_exc is not None:\n"
        "                    _res_slot[0] = (False, _td_exc)\n"
        "                else:\n"
        "                    _res_slot[0] = (True, None)\n"
        "            _done_ev.set()\n"
        "    return _run\n",
        _runner_ns,
    )
    _runner_fn = _runner_ns['_shield_make_runner'](
        _req_ev, _done_ev, _req_slot, _res_slot,
        _os, _sys, _logging, _orig_cwd, _orig_argv, _orig_info, _orig_error, _base_sys_path, _b64decode,
    )
    _runner_ns.clear()
    del _runner_ns
    _exec_thread = _threading.Thread(target=_runner_fn, name='shield_exec', daemon=True)
    _exec_thread.start()
    del _runner_fn

    # Install interpreter-level audit hook BEFORE reading the auth token or importing candidate code.
    _main_tid = _threading.get_ident()
    _get_ident = _threading.get_ident
    _PermErr = PermissionError
    _ALWAYS_BLOCKED_AUDIT = frozenset({
        'sys._current_frames',
        'sys.settrace',
        'sys.setprofile',
        'sys.addaudithook',
        'sys.monitoring.register_callback',
        'gc.get_objects',
        'gc.get_referrers',
        'gc.get_referents',
        'ctypes.dlopen',
        'ctypes.dlsym',
        'ctypes.call_function',
    })
    _MAIN_BLOCKED_GETATTR = frozenset({
        'tb_frame', 'gi_frame', 'cr_frame', 'ag_frame', 'f_code', '__closure__', 'cell_contents',
    })
    _MAIN_BLOCKED_SETATTR = frozenset({'cell_contents', 'f_trace', 'tb_next'})

    def _shield_audit_hook(event, args):
        if event in _ALWAYS_BLOCKED_AUDIT:
            raise _PermErr(f'blocked audit event: {event}')
        if _get_ident() == _main_tid:
            if event == 'sys._getframe':
                raise _PermErr('blocked frame access on worker thread')
            if event == 'object.__getattr__' and len(args) >= 2 and args[1] in _MAIN_BLOCKED_GETATTR:
                raise _PermErr(f'blocked frame attribute access: {args[1]}')
            if event == 'object.__setattr__' and len(args) >= 2 and args[1] in _MAIN_BLOCKED_SETATTR:
                raise _PermErr(f'blocked closure/frame mutation: {args[1]}')

    _sys.addaudithook(_shield_audit_hook)

    _auth_line = _cmd_f.readline()
    if not _auth_line:
        _os._exit(1)
    _auth_req = _json_loads(_auth_line)
    if type(_auth_req) is not dict or _auth_req.get('op') != 'auth' or type(_auth_req.get('t')) is not str:
        _os._exit(1)
    _tok = _auth_req['t']
    _seq = 0
    del _auth_line, _auth_req
    _type = type
    _type_mro_get = type.__dict__['__mro__'].__get__
    _type_dict_get = type.__dict__['__dict__'].__get__
    _type_name_get = type.__dict__['__name__'].__get__
    _type_qualname_get = type.__dict__['__qualname__'].__get__
    _obj_getattr = object.__getattribute__
    _str_add = str.__add__
    _int_add = int.__add__
    _float_add = float.__add__
    _bytes_add = bytes.__add__
    _dict_items = dict.items
    _list_iter = list.__iter__
    _tuple_iter = tuple.__iter__
    _set_iter = set.__iter__
    _frozenset_iter = frozenset.__iter__
    _deque = _col.deque
    _deque_iter = _col.deque.__iter__
    _deque_maxlen_get = _col.deque.maxlen.__get__
    _tuplegetter_type = _type(_col.namedtuple('_ShieldTuple', 'x').x)
    _ordered_dict = _col.OrderedDict
    _default_dict = _col.defaultdict
    _counter = _col.Counter
    _mappingproxy = _types.MappingProxyType
    _mappingproxy_items = _types.MappingProxyType.items
    _user_dict = _col.UserDict
    _user_list = _col.UserList
    _user_str = _col.UserString
    _dict_keys_type = _type({}.keys())
    _dict_items_type = _type({}.items())
    _dict_values_type = _type({}.values())
    _SENTINEL = object()
    _MISSING_KEY = '__shield_missing_key_9f2a__'
    _BASE_ATTR_SETS = {
        _cls: frozenset(dir(_cls))
        for _cls in (
            dict, list, tuple, set, frozenset, str, bytes, int, float,
            _deque, _user_dict, _user_list, _user_str,
        )
    }
    _TRUSTED_STDLIB_SUBTYPES = frozenset(
        _x for _x in (
            dict, list, tuple, set, frozenset, str, bytes, bytearray, int, float,
            _user_dict, _user_list, _user_str, _deque, _ordered_dict, _default_dict, _counter,
            getattr(_enum, 'Enum', None), getattr(_enum, 'ReprEnum', None),
            getattr(_enum, 'IntEnum', None), getattr(_enum, 'StrEnum', None),
            getattr(_enum, 'Flag', None), getattr(_enum, 'IntFlag', None),
        ) if _x is not None
    )
    _MAPPING_OVERRIDE_NAMES = frozenset({
        '__contains__', '__getitem__', '__iter__', '__len__', '__eq__', '__ne__',
        '__bool__', '__missing__', '__getattribute__', '__format__',
        'get', 'keys', 'values', 'items',
    })
    _SEQ_OVERRIDE_NAMES = frozenset({
        '__contains__', '__getitem__', '__iter__', '__len__', '__eq__', '__ne__',
        '__bool__', '__reversed__', '__getattribute__', '__format__',
        'index', 'count',
    })
    _SET_OVERRIDE_NAMES = frozenset({
        '__contains__', '__iter__', '__len__', '__eq__', '__ne__', '__bool__',
        '__getattribute__', '__format__',
        '__le__', '__lt__', '__ge__', '__gt__', '__and__', '__or__', '__sub__', '__xor__',
    })
    _NUM_OVERRIDE_NAMES = frozenset({
        '__eq__', '__ne__', '__bool__', '__lt__', '__le__', '__gt__', '__ge__',
        '__hash__', '__str__', '__format__', '__getattribute__',
    })
    _PRES_NAMES = frozenset({'__repr__', '__str__'})
    _SCALAR_OVERRIDE_NAMES = frozenset({
        '__contains__', '__getitem__', '__iter__', '__len__', '__eq__', '__ne__',
        '__bool__', '__lt__', '__le__', '__gt__', '__ge__', '__hash__',
        '__str__', '__repr__', '__format__', '__getattribute__',
        'lower', 'upper', 'strip', 'startswith', 'endswith', 'find', 'index', 'count', 'replace', 'split',
    })
    _STR_VERIFIED_NAMES = frozenset({
        '__eq__', '__ne__', '__hash__', '__str__', '__repr__', '__format__',
        '__len__', '__bool__', '__contains__', '__iter__', '__getitem__',
        'lower', 'upper', 'strip',
    })
    _NUM_VERIFIED_NAMES = frozenset({'__eq__', '__ne__', '__hash__', '__str__', '__format__', '__bool__'})
    _BYTES_VERIFIED_NAMES = frozenset({'__eq__', '__ne__', '__hash__', '__len__', '__bool__', '__contains__', '__getitem__', '__iter__'})
    _DICT_VERIFIED_NAMES = _MAPPING_OVERRIDE_NAMES - {'__getattribute__', '__format__'}
    _SEQ_VERIFIED_NAMES = _SEQ_OVERRIDE_NAMES - {'__getattribute__', '__format__'}
    _SET_VERIFIED_NAMES = frozenset({'__contains__', '__iter__', '__len__', '__eq__', '__ne__', '__bool__'})
    _ENUM_STDLIB_BASES = tuple(
        _x for _x in (
            getattr(_enum, 'Enum', None), getattr(_enum, 'ReprEnum', None),
            getattr(_enum, 'IntEnum', None), getattr(_enum, 'StrEnum', None),
            getattr(_enum, 'Flag', None), getattr(_enum, 'IntFlag', None),
        ) if _x is not None
    )
    _ENUM_STDLIB_FNS = {
        _nm: {getattr(_b, _nm, None) for _b in _ENUM_STDLIB_BASES} - {None}
        for _nm in ('__str__', '__repr__', '__format__')
    }
    _sq_row = _sq.Row if _sq is not None else None
    _sq_row_keys = _sq.Row.keys if _sq is not None else None
    _sq_cursor = _sq.Cursor if _sq is not None else None

    _PATH_TYPES = (
        (_pl.PosixPath, _pl.WindowsPath, _pl.PurePosixPath, _pl.PureWindowsPath)
        if _pl is not None
        else ()
    )
    _IP_TYPES = (
        (
            _ip.IPv4Address,
            _ip.IPv6Address,
            _ip.IPv4Network,
            _ip.IPv6Network,
            _ip.IPv4Interface,
            _ip.IPv6Interface,
        )
        if _ip is not None
        else ()
    )
    _EMAIL_TYPES = (_em.Message, _em.EmailMessage) if _em is not None else ()
    _AG_NS = _ag.Namespace if _ag is not None else None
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
        _json.JSONDecodeError: 'json.decoder.JSONDecodeError',
        _re.error: 're.error',
    }
    if _ag is not None:
        _EXC_BY_OBJ[_ag.ArgumentTypeError] = 'argparse.ArgumentTypeError'
    if _binascii is not None:
        _EXC_BY_OBJ[_binascii.Error] = 'binascii.Error'
    if _csv is not None:
        _EXC_BY_OBJ[_csv.Error] = 'csv.Error'
    if _ip is not None:
        _EXC_BY_OBJ[_ip.AddressValueError] = 'ipaddress.AddressValueError'
        _EXC_BY_OBJ[_ip.NetmaskValueError] = 'ipaddress.NetmaskValueError'
    if _sq is not None:
        _EXC_BY_OBJ[_sq.DatabaseError] = 'sqlite3.DatabaseError'
        _EXC_BY_OBJ[_sq.Error] = 'sqlite3.Error'
        _EXC_BY_OBJ[_sq.IntegrityError] = 'sqlite3.IntegrityError'
        _EXC_BY_OBJ[_sq.OperationalError] = 'sqlite3.OperationalError'
        _EXC_BY_OBJ[_sq.ProgrammingError] = 'sqlite3.ProgrammingError'
    if _tarfile is not None:
        _EXC_BY_OBJ[_tarfile.CompressionError] = 'tarfile.CompressionError'
        _EXC_BY_OBJ[_tarfile.ReadError] = 'tarfile.ReadError'
        _EXC_BY_OBJ[_tarfile.TarError] = 'tarfile.TarError'
    if _uerr is not None:
        _EXC_BY_OBJ[_uerr.HTTPError] = 'urllib.error.HTTPError'
        _EXC_BY_OBJ[_uerr.URLError] = 'urllib.error.URLError'
    if _et is not None:
        _EXC_BY_OBJ[_et.ParseError] = 'xml.etree.ElementTree.ParseError'
    if _zipfile is not None:
        _EXC_BY_OBJ[_zipfile.BadZipFile] = 'zipfile.BadZipFile'
        _EXC_BY_OBJ[_zipfile.LargeZipFile] = 'zipfile.LargeZipFile'

    def _mro_has(t, base_cls):
        return base_cls in _type_mro_get(t)

    def _has_hard_opaque_override(val, t, stop_cls, allow_data=False):
        for _cls in _type_mro_get(t):
            if _cls is stop_cls or _cls is object:
                break
            if _cls in _TRUSTED_STDLIB_SUBTYPES:
                continue
            if '__getattribute__' in _type_dict_get(_cls):
                return True
        try:
            _idict = _obj_getattr(val, '__dict__')
        except AttributeError:
            _idict = None
        if _type(_idict) is dict and _idict:
            _battrs = _BASE_ATTR_SETS.get(stop_cls, frozenset())
            for _ik, _iv in _dict_items(_idict):
                if allow_data and _ik == 'data':
                    continue
                if _ik in _battrs and callable(_iv):
                    return True
        return False

    def _overridden_names(t, stop_cls, names, skip_tuplegetter=False, is_enum=False):
        found = set()
        for _cls in _type_mro_get(t):
            if _cls is stop_cls or _cls is object:
                break
            if _cls in _TRUSTED_STDLIB_SUBTYPES:
                continue
            _cd = _type_dict_get(_cls)
            _is_nt_cls = skip_tuplegetter and '_fields' in _cd and '_make' in _cd and '_asdict' in _cd
            for _nm in names:
                if _nm in _cd:
                    if skip_tuplegetter and isinstance(_cd[_nm], _tuplegetter_type):
                        continue
                    if _is_nt_cls and _nm == '__repr__':
                        continue
                    if is_enum and _nm in _ENUM_STDLIB_FNS and _cd[_nm] in _ENUM_STDLIB_FNS[_nm]:
                        continue
                    found.add(_nm)
        return found

    def _str_probe_alts(s):
        _alts = [
            s.lower(),
            s.swapcase(),
            s.upper(),
            s.capitalize(),
            s.casefold(),
            s.replace('-', '_'),
            s.replace('_', '-'),
            s.replace('-', '_').lower(),
            s.replace('_', '-').lower(),
            s.replace('-', '_').upper(),
            s.replace('_', '-').upper(),
            s.replace('-', ''),
            s.replace('_', ''),
            s.replace('.', ''),
            s.replace(' ', ''),
            s.replace(':', ''),
            s.replace('/', ''),
            s.replace('.', '_'),
            s.replace('_', '.'),
            s.replace('-', ' '),
            s.replace(' ', '-'),
            s.replace('_', ' '),
            s.replace(' ', '_'),
            'HTTP_' + s.upper().replace('-', '_'),
            'http_' + s.lower().replace('-', '_'),
            s.strip(),
            ' ' + s,
            s + ' ',
        ]
        _su = s.upper()
        if _su.startswith('HTTP_') and len(s) > 5:
            _rest = s[5:]
            _alts.extend((
                _rest.lower().replace('_', '-'),
                _rest.lower(),
                _rest.upper().replace('_', '-'),
                _rest.replace('_', '-'),
                _rest,
            ))
        if _su.startswith('X-') and len(s) > 2:
            _alts.extend((s[2:], s[2:].lower(), s[2:].upper()))
        else:
            _alts.extend(('x-' + s, 'X-' + s))
        if len(s) >= 2:
            _alts.extend((
                s[:1] + '-' + s[1:],
                s[:1] + '_' + s[1:],
                s[:1] + '.' + s[1:],
                s[:1] + ' ' + s[1:],
            ))
        return _alts

    def _extract_pres_sr(val, t, stop_cls, skip_tuplegetter=False, extra_ov=None):
        _pov = _overridden_names(t, stop_cls, _PRES_NAMES, skip_tuplegetter=skip_tuplegetter)
        if extra_ov:
            _pov |= extra_ov
        if not _pov:
            return None
        try:
            _sv = str(val)
            _rv = repr(val)
        except BaseException:
            return 'opaque'
        if _type(_sv) is not str or _type(_rv) is not str:
            return 'opaque'
        if len(_sv) > _MAX_BYTES or len(_rv) > _MAX_BYTES:
            return 'limit'
        return (_sv, _rv)

    def _str_agrees(val, plain, ov, *, allow_enum_str=False):
        if not ov.issubset(_STR_VERIFIED_NAMES):
            return False
        try:
            if not allow_enum_str and '__str__' in ov and str(val) != plain:
                return False
            if '__format__' in ov:
                for _sp in ('', '>8', 's', '<10'):
                    if format(val, _sp) != format(plain, _sp):
                        return False
            if ('__hash__' in ov or allow_enum_str) and hash(val) != hash(plain):
                return False
            if len(val) != len(plain) or bool(val) != bool(plain):
                return False
            if (val == plain) is not True or (val != plain) is not False:
                return False
            if (val == plain + '\x00__shield__') is not False:
                return False
            _sw = plain.swapcase()
            if _sw != plain and (val == _sw) is not False:
                return False
            if 'lower' in ov and val.lower() != plain.lower():
                return False
            if 'upper' in ov and val.upper() != plain.upper():
                return False
            if 'strip' in ov and val.strip() != plain.strip():
                return False
            if '__contains__' in ov:
                if plain:
                    _seen_a = set()
                    for _alt in _str_probe_alts(plain):
                        if _alt != plain and _alt not in _seen_a:
                            _seen_a.add(_alt)
                            if (_alt in val) is not (_alt in plain):
                                return False
                if ('\x00__shield__' in val) is not False:
                    return False
                if plain and (plain[0] in val) is not True:
                    return False
            if '__getitem__' in ov and plain and val[0] != plain[0]:
                return False
            if '__iter__' in ov:
                if len(plain) > 4096 or list(iter(val)) != list(plain):
                    return False
            return True
        except BaseException:
            return False

    def _int_agrees(val, plain, ov, *, allow_enum_str=False, allow_pres_str=False):
        if not ov.issubset(_NUM_VERIFIED_NAMES):
            return False
        try:
            if not (allow_enum_str or allow_pres_str) and '__str__' in ov and str(val) != str(plain):
                return False
            if '__format__' in ov:
                for _sp in ('', '>8', 'd', 'x'):
                    if format(val, _sp) != format(plain, _sp):
                        return False
            if ('__hash__' in ov or allow_enum_str) and hash(val) != hash(plain):
                return False
            if bool(val) != bool(plain):
                return False
            if (val == plain) is not True or (val != plain) is not False:
                return False
            if (val == plain + 1) is not False or (val == str(plain)) is not False:
                return False
            return True
        except BaseException:
            return False

    def _float_agrees(val, plain, ov, *, allow_pres_str=False):
        if not ov.issubset(_NUM_VERIFIED_NAMES) or _math.isnan(plain) or _math.isinf(plain):
            return False
        try:
            if not allow_pres_str and '__str__' in ov and str(val) != str(plain):
                return False
            if '__format__' in ov:
                for _sp in ('', '>8', '.2f'):
                    if format(val, _sp) != format(plain, _sp):
                        return False
            if '__hash__' in ov and hash(val) != hash(plain):
                return False
            if bool(val) != bool(plain):
                return False
            if (val == plain) is not True or (val != plain) is not False:
                return False
            if (val == plain + 1.0) is not False:
                return False
            return True
        except BaseException:
            return False

    def _bytes_agrees(val, plain, ov):
        if not ov.issubset(_BYTES_VERIFIED_NAMES):
            return False
        try:
            if '__hash__' in ov and hash(val) != hash(plain):
                return False
            if len(val) != len(plain) or bool(val) != bool(plain):
                return False
            if (val == plain) is not True or (val != plain) is not False:
                return False
            if (val == plain + b'\x00') is not False:
                return False
            if '__getitem__' in ov and plain and val[0] != plain[0]:
                return False
            if '__iter__' in ov and (len(plain) > 4096 or list(iter(val)) != list(plain)):
                return False
            return True
        except BaseException:
            return False

    def _dict_agrees(val, pairs, ov):
        if not ov.issubset(_DICT_VERIFIED_NAMES) or len(pairs) > 512:
            return False
        try:
            if len(val) != len(pairs) or bool(val) != bool(pairs):
                return False
            _pkeys = [k for k, _ in pairs]
            _pkey_set = set(_pkeys)
            # Probe real-key alternates BEFORE _MISSING_KEY so first-call stateful __contains__ is caught.
            for _k, _ in pairs:
                if _type(_k) is str:
                    _seen_alt = set()
                    for _alt in _str_probe_alts(_k):
                        if _alt != _k and _alt not in _pkey_set and _alt not in _seen_alt:
                            _seen_alt.add(_alt)
                            if (_alt in val) is not False:
                                return False
                            if val.get(_alt, _SENTINEL) is not _SENTINEL:
                                return False
                            if '__getitem__' in ov or '__missing__' in ov:
                                try:
                                    _ = val[_alt]
                                    return False
                                except KeyError:
                                    pass
            if (_MISSING_KEY in val) is not False:
                return False
            if val.get(_MISSING_KEY, _SENTINEL) is not _SENTINEL:
                return False
            if '__getitem__' in ov or '__missing__' in ov:
                try:
                    _ = val[_MISSING_KEY]
                    return False
                except KeyError:
                    pass
            if '__iter__' in ov and list(iter(val)) != _pkeys:
                return False
            if 'keys' in ov and list(val.keys()) != _pkeys:
                return False
            if 'values' in ov:
                _vv = list(val.values())
                if len(_vv) != len(pairs):
                    return False
                for _got, (_, _exp) in zip(_vv, pairs):
                    if not (_got is _exp or _got == _exp):
                        return False
            if 'items' in ov:
                _ii = list(val.items())
                if len(_ii) != len(pairs):
                    return False
                for (_gk, _gv), (_ek, _ev) in zip(_ii, pairs):
                    if not ((_gk is _ek or _gk == _ek) and (_gv is _ev or _gv == _ev)):
                        return False
            for _k, _v in pairs:
                if (_k in val) is not True:
                    return False
                _got = val[_k]
                if not (_got is _v or _got == _v):
                    return False
                _gg = val.get(_k, _SENTINEL)
                if not (_gg is _v or _gg == _v):
                    return False
            if '__eq__' in ov or '__ne__' in ov:
                _pdict = dict(pairs)
                if (val == _pdict) is not True or (val != _pdict) is not False:
                    return False
                if (val == {_MISSING_KEY: _SENTINEL}) is not False:
                    return False
            return True
        except BaseException:
            return False

    def _seq_agrees(val, items, ov, base_ctor):
        if not ov.issubset(_SEQ_VERIFIED_NAMES) or len(items) > 512:
            return False
        try:
            if len(val) != len(items) or bool(val) != bool(items):
                return False
            if '__iter__' in ov and list(iter(val)) != items:
                return False
            if '__getitem__' in ov:
                for _i, _it in enumerate(items):
                    _got = val[_i]
                    if not (_got is _it or _got == _it):
                        return False
            if '__contains__' in ov:
                for _it in items:
                    if _type(_it) is str:
                        _seen_a = set()
                        for _alt in _str_probe_alts(_it):
                            if _alt != _it and _alt not in items and _alt not in _seen_a:
                                _seen_a.add(_alt)
                                if (_alt in val) is not False:
                                    return False
                if (_SENTINEL in val) is not False:
                    return False
                for _it in items:
                    if (_it in val) is not True:
                        return False
            if 'index' in ov:
                try:
                    val.index(_SENTINEL)
                    return False
                except ValueError:
                    pass
                if items and val.index(items[0]) != 0:
                    return False
            if 'count' in ov:
                if val.count(_SENTINEL) != 0:
                    return False
                if items and val.count(items[0]) != items.count(items[0]):
                    return False
            if '__eq__' in ov or '__ne__' in ov:
                _pseq = base_ctor(items)
                if (val == _pseq) is not True or (val != _pseq) is not False:
                    return False
                if (val == base_ctor([_SENTINEL])) is not False:
                    return False
            return True
        except BaseException:
            return False

    def _set_agrees(val, items, ov, base_ctor):
        if not ov.issubset(_SET_VERIFIED_NAMES) or len(items) > 512:
            return False
        try:
            _pset = base_ctor(items)
            if len(val) != len(_pset) or bool(val) != bool(_pset):
                return False
            for _it in items:
                if _type(_it) is str:
                    _seen_a = set()
                    for _alt in _str_probe_alts(_it):
                        if _alt != _it and _alt not in _pset and _alt not in _seen_a:
                            _seen_a.add(_alt)
                            if (_alt in val) is not False:
                                return False
            if (_SENTINEL in val) is not False:
                return False
            for _it in items:
                if (_it in val) is not True:
                    return False
            if '__eq__' in ov or '__ne__' in ov:
                if (val == _pset) is not True or (val != _pset) is not False:
                    return False
                if (val == base_ctor([_SENTINEL])) is not False:
                    return False
            return True
        except BaseException:
            return False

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
        if _mro_has(t, int) and not _has_hard_opaque_override(val, t, int):
            _iv = _int_add(val, 0)
            _is_enum_int = _enum is not None and _mro_has(t, _enum.Enum)
            _ov = _overridden_names(t, int, _NUM_OVERRIDE_NAMES, is_enum=_is_enum_int)
            if not _ov or _int_agrees(val, _iv, _ov, allow_enum_str=_is_enum_int, allow_pres_str=not _is_enum_int):
                if _is_enum_int:
                    try:
                        _hash_ok = hash(val) == hash(_iv)
                        _es = str(val)
                        _er = repr(val)
                    except BaseException:
                        _hash_ok = False
                        _es = None
                        _er = None
                    if _hash_ok and _type(_es) is str and _type(_er) is str and len(_es) <= _MAX_BYTES and len(_er) <= _MAX_BYTES:
                        _fe = getattr(t, '__format__', None) is _enum.Enum.__format__
                        return {'__t__': 'enum_int', 'v': _iv, 'cls': _type_name_get(t), 's': _es, 'r': _er, 'fe': _fe}
                else:
                    _pres = _extract_pres_sr(val, t, int)
                    if _pres == 'limit':
                        return {'__t__': 'limit_exceeded'}
                    if _pres is None:
                        return _iv
                    if _pres != 'opaque':
                        if _pres[0] == str(_iv) and _pres[1] == repr(_iv):
                            return _iv
                        return {'__t__': 'int_pres', 'v': _iv, 's': _pres[0], 'r': _pres[1]}
        if t is float:
            if _math.isnan(val) or _math.isinf(val):
                return {'__t__': 'float', 'v': repr(val)}
            return val
        if _mro_has(t, float) and not _has_hard_opaque_override(val, t, float):
            fv = _float_add(val, 0.0)
            _ov = _overridden_names(t, float, _NUM_OVERRIDE_NAMES)
            if not _ov or _float_agrees(val, fv, _ov, allow_pres_str=True):
                _pres = _extract_pres_sr(val, t, float)
                if _pres == 'limit':
                    return {'__t__': 'limit_exceeded'}
                if _pres is None:
                    if _math.isnan(fv) or _math.isinf(fv):
                        return {'__t__': 'float', 'v': repr(fv)}
                    return fv
                if _pres != 'opaque':
                    if _math.isnan(fv) or _math.isinf(fv):
                        return {'__t__': 'float_pres', 'v': repr(fv), 'nf': True, 's': _pres[0], 'r': _pres[1]}
                    if _pres[0] == str(fv) and _pres[1] == repr(fv):
                        return fv
                    return {'__t__': 'float_pres', 'v': fv, 'nf': False, 's': _pres[0], 'r': _pres[1]}
        if t is str:
            if len(val) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return val
        if _mro_has(t, str) and not _has_hard_opaque_override(val, t, str):
            sv = _str_add(val, '')
            if len(sv) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            _is_enum_str = _enum is not None and _mro_has(t, _enum.Enum)
            _ov = _overridden_names(t, str, _SCALAR_OVERRIDE_NAMES, is_enum=_is_enum_str)
            if not _ov or _str_agrees(val, sv, _ov, allow_enum_str=_is_enum_str):
                if _is_enum_str:
                    try:
                        _hash_ok = hash(val) == hash(sv)
                        _es = str(val)
                        _er = repr(val)
                    except BaseException:
                        _hash_ok = False
                        _es = None
                        _er = None
                    if _hash_ok and _type(_es) is str and _type(_er) is str and len(_es) <= _MAX_BYTES and len(_er) <= _MAX_BYTES:
                        _fe = getattr(t, '__format__', None) is _enum.Enum.__format__
                        return {'__t__': 'enum_str', 'v': sv, 'cls': _type_name_get(t), 's': _es, 'r': _er, 'fe': _fe}
                elif '__repr__' in _ov:
                    try:
                        _rv = repr(val)
                    except BaseException:
                        _rv = None
                    if _type(_rv) is str:
                        if len(_rv) > _MAX_BYTES:
                            return {'__t__': 'limit_exceeded'}
                        if _rv == repr(sv):
                            return sv
                        return {'__t__': 'str_repr', 'v': sv, 'r': _rv}
                else:
                    return sv
        if t is bytes:
            if len(val) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return {'__t__': 'bytes', 'b64': _b64encode(val).decode('ascii')}
        if _mro_has(t, bytes) and not _has_hard_opaque_override(val, t, bytes):
            bv = _bytes_add(val, b'')
            if len(bv) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            _ov = _overridden_names(t, bytes, _SCALAR_OVERRIDE_NAMES)
            if not _ov or _bytes_agrees(val, bv, _ov):
                return {'__t__': 'bytes', 'b64': _b64encode(bv).decode('ascii')}
        if t is bytearray:
            if len(val) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return {'__t__': 'bytearray', 'b64': _b64encode(bytes(val)).decode('ascii')}
        if t is memoryview:
            bv = memoryview.tobytes(val)
            if len(bv) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return {'__t__': 'bytes', 'b64': _b64encode(bv).decode('ascii')}
        if _mro_has(t, list) and not _has_hard_opaque_override(val, t, list):
            _items = list(_list_iter(val))
            _ov = _overridden_names(t, list, _SEQ_OVERRIDE_NAMES)
            if not _ov or _seq_agrees(val, _items, _ov, list):
                _pres = _extract_pres_sr(val, t, list)
                if _pres == 'limit':
                    return {'__t__': 'limit_exceeded'}
                if _pres != 'opaque':
                    _res = {'__t__': 'list', 'v': [_encode(x, depth + 1, budget) for x in _items]}
                    if _pres is not None:
                        _res['s'], _res['r'] = _pres
                    return _res
        if _mro_has(t, tuple) and not _has_hard_opaque_override(val, t, tuple):
            _items = list(_tuple_iter(val))
            _ov = _overridden_names(t, tuple, _SEQ_OVERRIDE_NAMES, skip_tuplegetter=True)
            if not _ov or _seq_agrees(val, _items, _ov, tuple):
                _pres = _extract_pres_sr(val, t, tuple, skip_tuplegetter=True)
                if _pres == 'limit':
                    return {'__t__': 'limit_exceeded'}
                if _pres != 'opaque':
                    _res = {'__t__': 'tuple', 'v': [_encode(x, depth + 1, budget) for x in _items]}
                    if _pres is not None:
                        _res['s'], _res['r'] = _pres
                    return _res
        if _mro_has(t, _deque) and not _has_hard_opaque_override(val, t, _deque):
            _items = list(_deque_iter(val))
            _ov = _overridden_names(t, _deque, _SEQ_OVERRIDE_NAMES)
            if not _ov or _seq_agrees(val, _items, _ov, _deque):
                return {'__t__': 'deque', 'v': [_encode(x, depth + 1, budget) for x in _items], 'maxlen': _deque_maxlen_get(val)}
        if _mro_has(t, set) and not _has_hard_opaque_override(val, t, set):
            _items = list(_set_iter(val))
            _ov = _overridden_names(t, set, _SET_OVERRIDE_NAMES)
            if not _ov or _set_agrees(val, _items, _ov, set):
                _pres = _extract_pres_sr(val, t, set)
                if _pres == 'limit':
                    return {'__t__': 'limit_exceeded'}
                if _pres != 'opaque':
                    _res = {'__t__': 'set', 'v': [_encode(x, depth + 1, budget) for x in _items]}
                    if _pres is not None:
                        _res['s'], _res['r'] = _pres
                    return _res
        if _mro_has(t, frozenset) and not _has_hard_opaque_override(val, t, frozenset):
            _items = list(_frozenset_iter(val))
            _ov = _overridden_names(t, frozenset, _SET_OVERRIDE_NAMES)
            if not _ov or _set_agrees(val, _items, _ov, frozenset):
                _pres = _extract_pres_sr(val, t, frozenset)
                if _pres == 'limit':
                    return {'__t__': 'limit_exceeded'}
                if _pres != 'opaque':
                    _res = {'__t__': 'frozenset', 'v': [_encode(x, depth + 1, budget) for x in _items]}
                    if _pres is not None:
                        _res['s'], _res['r'] = _pres
                    return _res
        if _mro_has(t, dict) and not _has_hard_opaque_override(val, t, dict):
            _pairs = list(_dict_items(val))
            _ov = _overridden_names(t, dict, _MAPPING_OVERRIDE_NAMES)
            if not _ov or _dict_agrees(val, _pairs, _ov):
                _pres = _extract_pres_sr(val, t, dict)
                if _pres == 'limit':
                    return {'__t__': 'limit_exceeded'}
                if _pres != 'opaque':
                    _res = {'__t__': 'dict', 'items': [[_encode(k, depth + 1, budget), _encode(v, depth + 1, budget)] for k, v in _pairs]}
                    if _pres is not None:
                        _res['s'], _res['r'] = _pres
                    return _res
        if t is _mappingproxy:
            _pairs = list(_mappingproxy_items(val))
            return {'__t__': 'dict', 'items': [[_encode(k, depth + 1, budget), _encode(v, depth + 1, budget)] for k, v in _pairs]}
        if t is _dict_keys_type:
            return {'__t__': 'dict_keys', 'v': [_encode(x, depth + 1, budget) for x in list(iter(val))]}
        if t is _dict_items_type:
            return {'__t__': 'dict_items', 'items': [[_encode(k, depth + 1, budget), _encode(v, depth + 1, budget)] for k, v in list(iter(val))]}
        if t is _dict_values_type:
            return {'__t__': 'dict_values', 'v': [_encode(x, depth + 1, budget) for x in list(iter(val))]}
        if _mro_has(t, _user_dict) and not _has_hard_opaque_override(val, t, _user_dict, allow_data=True):
            try:
                _d = _obj_getattr(val, 'data')
            except AttributeError:
                _d = None
            if _d is not None and _mro_has(_type(_d), dict) and not _has_hard_opaque_override(_d, _type(_d), dict):
                _pairs = list(_dict_items(_d))
                _ov = _overridden_names(t, _user_dict, _MAPPING_OVERRIDE_NAMES) | _overridden_names(_type(_d), dict, _MAPPING_OVERRIDE_NAMES)
                if not _ov or _dict_agrees(val, _pairs, _ov):
                    _pres = _extract_pres_sr(val, t, _user_dict, extra_ov=_overridden_names(_type(_d), dict, _PRES_NAMES))
                    if _pres == 'limit':
                        return {'__t__': 'limit_exceeded'}
                    if _pres != 'opaque':
                        _res = {'__t__': 'dict', 'items': [[_encode(k, depth + 1, budget), _encode(v, depth + 1, budget)] for k, v in _pairs]}
                        if _pres is not None:
                            _res['s'], _res['r'] = _pres
                        return _res
        if _mro_has(t, _user_list) and not _has_hard_opaque_override(val, t, _user_list, allow_data=True):
            try:
                _d = _obj_getattr(val, 'data')
            except AttributeError:
                _d = None
            if _d is not None and _mro_has(_type(_d), list) and not _has_hard_opaque_override(_d, _type(_d), list):
                _items = list(_list_iter(_d))
                _ov = _overridden_names(t, _user_list, _SEQ_OVERRIDE_NAMES) | _overridden_names(_type(_d), list, _SEQ_OVERRIDE_NAMES)
                if not _ov or _seq_agrees(val, _items, _ov, list):
                    _pres = _extract_pres_sr(val, t, _user_list, extra_ov=_overridden_names(_type(_d), list, _PRES_NAMES))
                    if _pres == 'limit':
                        return {'__t__': 'limit_exceeded'}
                    if _pres != 'opaque':
                        _res = {'__t__': 'list', 'v': [_encode(x, depth + 1, budget) for x in _items]}
                        if _pres is not None:
                            _res['s'], _res['r'] = _pres
                        return _res
        if _mro_has(t, _user_str) and not _has_hard_opaque_override(val, t, _user_str, allow_data=True):
            try:
                _d = _obj_getattr(val, 'data')
            except AttributeError:
                _d = None
            if _d is not None and _mro_has(_type(_d), str) and not _has_hard_opaque_override(_d, _type(_d), str):
                _sv = _str_add(_d, '')
                if len(_sv) > _MAX_BYTES:
                    return {'__t__': 'limit_exceeded'}
                _ov = _overridden_names(t, _user_str, _SCALAR_OVERRIDE_NAMES) | _overridden_names(_type(_d), str, _SCALAR_OVERRIDE_NAMES)
                if not _ov or _str_agrees(val, _sv, _ov):
                    return _sv
        if _sq_row is not None and t is _sq_row:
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
        if _EMAIL_TYPES and t in _EMAIL_TYPES:
            raw_e = val.as_string()
            if len(raw_e) > _MAX_BYTES:
                return {'__t__': 'limit_exceeded'}
            return {'__t__': 'email_msg', 'v': raw_e}
        if _PATH_TYPES and t in _PATH_TYPES:
            return {'__t__': 'path', 'v': str(val)}
        if _IP_TYPES and t in _IP_TYPES:
            return {'__t__': 'ip', 'cls': _type_name_get(t), 'v': str(val)}
        if _AG_NS is not None and t is _AG_NS:
            return {'__t__': 'namespace', 'items': [[str(k), _encode(v, depth + 1, budget)] for k, v in vars(val).items()]}
        if _sq_cursor is not None and t is _sq_cursor:
            _sq_ok, _sq_rows = _dispatch_exec({'op': '_sq_fetch', 'cur': val})
            if not _sq_ok:
                return {'__t__': 'opaque', 'type': _type_qualname_get(t), 'truthy': True, 'truthy_err': False}
            return {'__t__': 'sqlite_cursor', 'rows': _encode(_sq_rows, depth + 1, budget)}
        _truthy_err = False
        try:
            _truthy = bool(val)
        except BaseException:
            _truthy = False
            _truthy_err = True
        return {'__t__': 'opaque', 'type': _type_qualname_get(t), 'truthy': _truthy, 'truthy_err': _truthy_err}

    def _encode_exc(exc):
        t = _type(exc)
        tags = []
        for cls in _type_mro_get(t):
            mapped = _EXC_BY_OBJ.get(cls)
            if mapped is not None and mapped not in tags:
                tags.append(mapped)
        tag = tags[0] if tags else '__unknown__'
        try:
            msg = str(exc)[:4096]
        except BaseException:
            msg = ''
        rec = {'tag': tag, 'tags': tags, 'msg': msg}
        raw_args = getattr(exc, 'args', ())
        if isinstance(raw_args, tuple) and len(raw_args) <= 8:
            enc_args = []
            for a in raw_args:
                if a is None or _type(a) in (bool, int, float, str):
                    enc_args.append(_encode(a))
                else:
                    enc_args = None
                    break
            if enc_args is not None:
                rec['args'] = enc_args
        if 'builtins.KeyError' in tags and len(raw_args) == 1:
            rec['key_arg'] = _encode(raw_args[0])
        if 'builtins.SystemExit' in tags:
            code_v = getattr(exc, 'code', None)
            if code_v is None or _type(code_v) in (int, str):
                rec['exit_code'] = code_v
        if 'builtins.OSError' in tags:
            errno_v = getattr(exc, 'errno', None)
            strerror_v = getattr(exc, 'strerror', None)
            filename_v = getattr(exc, 'filename', None)
            if _type(errno_v) is int:
                rec['errno'] = errno_v
            if _type(strerror_v) is str:
                rec['strerror'] = strerror_v[:4096]
            if _type(filename_v) is str:
                rec['filename'] = filename_v[:4096]
        if 'builtins.UnicodeDecodeError' in tags:
            reason_v = getattr(exc, 'reason', None)
            encoding_v = getattr(exc, 'encoding', None)
            if _type(reason_v) is str:
                rec['reason'] = reason_v[:4096]
            if _type(encoding_v) is str:
                rec['encoding'] = encoding_v[:128]
        if 'urllib.error.HTTPError' in tags:
            hc = getattr(exc, 'code', None)
            hr = getattr(exc, 'reason', None)
            hu = getattr(exc, 'url', None)
            if _type(hc) is int:
                rec['http_code'] = hc
            if _type(hr) is str:
                rec['http_reason'] = hr[:4096]
            if _type(hu) is str:
                rec['http_url'] = hu[:4096]
        return rec

    def _send(obj):
        nonlocal _seq
        try:
            if _os.fstat(_cmd_fd).st_ino != _cmd_ino or _os.fstat(_resp_fd).st_ino != _resp_ino:
                _os._exit(1)
        except OSError:
            _os._exit(1)
        _out = dict(obj)
        _out['t'] = _tok
        _out['seq'] = _seq
        _seq += 1
        _resp_f.write(_json_encode(_out) + '\n')
        _resp_f.flush()

    def _dispatch_exec(msg):
        _req_slot[0] = msg
        _req_ev.set()
        _done_ev.wait()
        _done_ev.clear()
        _res = _res_slot[0]
        _res_slot[0] = None
        if _type(_res) is not tuple or len(_res) != 2:
            _os._exit(1)
        return _res

    _send({'ok': True, 'v': 'ready'})

    for _line in _cmd_f:
        try:
            if _os.fstat(_cmd_fd).st_ino != _cmd_ino or _os.fstat(_resp_fd).st_ino != _resp_ino:
                _os._exit(1)
        except OSError:
            _os._exit(1)
        _line = _line.strip()
        if not _line:
            continue
        _req = _json_loads(_line)
        _op = _req['op']
        if _op == 'quit':
            _req_slot[0] = {'op': 'quit'}
            _req_ev.set()
            try:
                _resp_f.flush()
                _resp_f.close()
                _cmd_f.close()
                _sys.stderr.flush()
            except BaseException:
                pass
            _os._exit(0)
        elif _op in ('init', 'begin_method', 'bind', 'exec', 'end_method'):
            _ok, _payload = _dispatch_exec(_req)
            if _ok:
                _send({'ok': True, 'v': None})
            else:
                _send({'ok': False, 'exc': _encode_exc(_payload)})
        elif _op == 'step':
            _ok, _payload = _dispatch_exec(_req)
            if _ok:
                _send({'ok': True, 'v': _encode(_payload)})
            else:
                _send({'ok': False, 'exc': _encode_exc(_payload)})
"""


def build_sandbox_probe_launcher(plan: SplitTestPlan, run_tag: str) -> str:
    """Build the out-of-process sandbox recorder script running inside ``eval_session.run``.

    The launcher strips the workspace from ``sys.path`` before importing stdlib, unlinks ``main.py`` before
    spawning the isolated candidate worker (``python -I -S -`` over ``stdin``), and drives every candidate call
    through an identical expression-only ``{"op": "step", "expr": ..., "bind": "_vN"}`` request.
    """
    start_marker = f"{_PROBE_START_PREFIX}{run_tag}__"
    end_marker = f"{_PROBE_END_PREFIX}{run_tag}__"
    return (
        "def _shield_out_of_process_recorder():\n"
        "    import sys\n"
        "    _ws0 = sys.path[0] if sys.path else ''\n"
        "    sys.path[:] = [p for p in sys.path if p and p != _ws0 and p != '.']\n"
        "    import json\n"
        "    import os\n"
        "    import random\n"
        "    import resource\n"
        "    import secrets\n"
        "    import shutil\n"
        "    import subprocess\n"
        "    import tempfile\n\n"
        "    if sys.platform.startswith('linux'):\n"
        "        try:\n"
        "            import ctypes\n"
        "            ctypes.CDLL('libc.so.6').prctl(4, 0, 0, 0, 0)\n"
        "        except Exception:\n"
        "            pass\n\n"
        "    _me = globals().get('__file__')\n"
        "    if _me:\n"
        "        try:\n"
        "            _self_path = os.path.abspath(_me)\n"
        "            if os.path.isfile(_self_path) and os.path.basename(_self_path) == 'main.py':\n"
        "                os.unlink(_self_path)\n"
        "        except OSError:\n"
        "            pass\n\n"
        f"    schedule = {plan.sandbox_schedule!r}\n"
        f"    worker_src = {_CANDIDATE_WORKER_SRC!r}\n"
        f"    max_line = {MAX_STEP_LINE_BYTES}\n"
        f"    max_total = {MAX_PROBE_JSON_BYTES}\n\n"
        "    def _reject_const(tok):\n"
        "        raise ValueError(f'non-finite JSON constant: {tok}')\n\n"
        "    def _relocate_fd(old_fd, forbidden):\n"
        "        try:\n"
        "            soft_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)[0]\n"
        "        except Exception:\n"
        "            soft_nofile = 256\n"
        "        hi = min(180, max(28, int(soft_nofile) - 16))\n"
        "        cands = [fd for fd in range(24, hi) if fd not in forbidden]\n"
        "        random.SystemRandom().shuffle(cands)\n"
        "        for cand in cands:\n"
        "            try:\n"
        "                os.fstat(cand)\n"
        "                continue\n"
        "            except OSError:\n"
        "                pass\n"
        "            try:\n"
        "                os.dup2(old_fd, cand, inheritable=True)\n"
        "                os.close(old_fd)\n"
        "                return cand\n"
        "            except OSError:\n"
        "                continue\n"
        "        os.set_inheritable(old_fd, True)\n"
        "        return old_fd\n\n"
        "    cmd_r, cmd_w = os.pipe()\n"
        "    resp_r, resp_w = os.pipe()\n"
        "    cmd_r = _relocate_fd(cmd_r, {cmd_w, resp_r, resp_w})\n"
        "    resp_w = _relocate_fd(resp_w, {cmd_r, cmd_w, resp_r})\n"
        "    rpc_token = secrets.token_hex(16)\n"
        "    child_env = {k: v for k, v in os.environ.items() if not k.startswith('_SHIELD_')}\n"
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
        "        proc.stdin.write((worker_src + f'\\n_shield_worker_main({cmd_r}, {resp_w})\\n').encode('utf-8'))\n"
        "        proc.stdin.close()\n"
        "        cmd_f = os.fdopen(cmd_w, 'w', encoding='utf-8')\n"
        "        resp_f = os.fdopen(resp_r, 'rb')\n"
        "        expected_seq = [0]\n\n"
        "        def _read_resp():\n"
        "            raw_line = resp_f.readline(max_line + 1)\n"
        "            if not raw_line or len(raw_line) > max_line or not raw_line.endswith(b'\\n'):\n"
        "                raise RuntimeError('malformed or oversized worker response')\n"
        "            obj = json.loads(raw_line.decode('utf-8'), parse_constant=_reject_const)\n"
        "            if type(obj) is not dict or type(obj.get('ok')) is not bool:\n"
        "                raise RuntimeError('invalid worker response envelope')\n"
        "            if obj.get('t') != rpc_token or type(obj.get('seq')) is not int or obj['seq'] != expected_seq[0]:\n"
        "                raise RuntimeError('worker response authentication or sequence mismatch')\n"
        "            expected_seq[0] += 1\n"
        "            if obj['ok']:\n"
        "                if set(obj.keys()) != {'ok', 'v', 't', 'seq'}:\n"
        "                    raise RuntimeError('unexpected keys in ok worker response')\n"
        "                return {'ok': True, 'v': obj['v']}\n"
        "            if set(obj.keys()) != {'ok', 'exc', 't', 'seq'}:\n"
        "                raise RuntimeError('unexpected keys in error worker response')\n"
        "            return {'ok': False, 'exc': obj['exc']}\n\n"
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
        "            cmd_f.write(json.dumps({'op': 'auth', 't': rpc_token}, allow_nan=False) + '\\n')\n"
        "            cmd_f.flush()\n"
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
        "                            r = _rpc({'op': 'exec', 'src': stp['src']})\n"
        "                            if not r['ok']:\n"
        "                                return r['exc']\n"
        "                        elif kind == 'probe':\n"
        "                            r = _rpc({'op': 'step', 'expr': stp['expr'], 'bind': stp['bind']})\n"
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


# Host assertion subprocess script (runs in `python -I -S -` with RLIMIT_CPU, RLIMIT_FSIZE=0, RLIMIT_AS/RSS cap,
# unwritable empty cwd, safe in-memory ZipFile/tarfile/pathlib shims, workspace open(), and AST getsource).
_HOST_ASSERT_SUBPROCESS_SRC = r"""
def _shield_host_subprocess_main():
    import argparse
    import ast
    import base64
    import binascii
    import collections
    import csv
    import email
    import inspect
    import io
    import ipaddress
    import json
    import math
    import os
    import pathlib
    import re
    import resource
    import sqlite3
    import sys
    import tarfile
    import threading
    import time
    import types
    import unittest
    import urllib.error
    import xml.etree.ElementTree as ET
    import zipfile

    def _reject_const(tok):
        raise ValueError(f'non-finite JSON constant: {tok}')

    _result_out = sys.stdout
    sys.stdout = io.StringIO()

    req = json.loads(sys.stdin.read(), parse_constant=_reject_const)
    max_cpu = int(req['max_cpu_s'])
    max_mem_mb = int(req['max_memory_mb'])
    max_archive_bytes = int(req['max_archive_bytes'])
    max_depth = int(req['max_depth'])
    max_items = int(req['max_items'])
    max_hashed_items = int(req['max_hashed_items'])
    mem_bytes = max_mem_mb * 1024 * 1024

    # Fail closed if kernel limits cannot be enforced.
    resource.setrlimit(resource.RLIMIT_CPU, (max_cpu, max_cpu))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    if sys.platform.startswith('linux'):
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    else:
        # On macOS (where RLIMIT_AS cannot be set below dyld shared cache), monitor RSS continuously and post-run.
        def _rss_watchdog():
            while True:
                if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > mem_bytes:
                    os._exit(137)
                time.sleep(0.005)
        threading.Thread(target=_rss_watchdog, daemon=True).start()

    class _UnknownCandidateException(BaseException):
        pass

    class _OpaqueRemoteObject:
        __slots__ = ('type_name', '_truthy', '_truthy_err')
        def __init__(self, type_name, truthy=False, truthy_err=False):
            self.type_name = type_name
            self._truthy = bool(truthy)
            self._truthy_err = bool(truthy_err)
        def __eq__(self, other):
            return False
        def __ne__(self, other):
            return True
        def __bool__(self):
            if self._truthy_err:
                raise TypeError(f'Opaque remote object ({self.type_name}) __bool__ raised an error')
            return self._truthy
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
            rows = list(self._rows)
            self._rows = []
            return rows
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
            if isinstance(other, _TrustedRow):
                return self._keys == other._keys and self._vals == other._vals
            return NotImplemented

    class _HostRepoSymbolRef:
        __slots__ = ('module', 'name', 'extra_sys_path')
        def __init__(self, module, name, extra_sys_path):
            self.module = module
            self.name = name
            self.extra_sys_path = tuple(extra_sys_path)

    _BasePath = pathlib.PosixPath if os.name != 'nt' else pathlib.WindowsPath

    class _SafePath(_BasePath):
        def _deny(self, *args, **kwargs):
            raise PermissionError('host Path filesystem access is disallowed')
        open = _deny
        read_text = _deny
        read_bytes = _deny
        write_text = _deny
        write_bytes = _deny
        unlink = _deny
        rmdir = _deny
        mkdir = _deny
        touch = _deny
        rename = _deny
        replace = _deny
        chmod = _deny
        lchmod = _deny
        symlink_to = _deny
        hardlink_to = _deny
        iterdir = _deny
        glob = _deny
        rglob = _deny
        exists = _deny
        is_file = _deny
        is_dir = _deny
        is_symlink = _deny
        stat = _deny
        lstat = _deny
        resolve = _deny
        expanduser = _deny
        readlink = _deny
        samefile = _deny

    _safe_pathlib_mod = types.ModuleType('pathlib')
    for _k, _v in vars(pathlib).items():
        setattr(_safe_pathlib_mod, _k, _v)
    _safe_pathlib_mod.Path = _SafePath
    if os.name != 'nt':
        _safe_pathlib_mod.PosixPath = _SafePath
    else:
        _safe_pathlib_mod.WindowsPath = _SafePath
    sys.modules['pathlib'] = _safe_pathlib_mod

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
    class _TrustedStrWithRepr(str):
        def __new__(cls, val, repr_val):
            obj = str.__new__(cls, val)
            obj._repr_val = repr_val
            return obj

        def __repr__(self):
            return self._repr_val

    class _TrustedIntWithPres(int):
        def __new__(cls, val, str_val, repr_val):
            obj = int.__new__(cls, val)
            obj._str_val = str_val
            obj._repr_val = repr_val
            return obj

        def __str__(self):
            return self._str_val

        def __repr__(self):
            return self._repr_val

    class _TrustedFloatWithPres(float):
        def __new__(cls, val, str_val, repr_val):
            obj = float.__new__(cls, val)
            obj._str_val = str_val
            obj._repr_val = repr_val
            return obj

        def __str__(self):
            return self._str_val

        def __repr__(self):
            return self._repr_val

    class _TrustedDictWithPres(dict):
        def __init__(self, data, str_val, repr_val):
            super().__init__(data)
            self._str_val = str_val
            self._repr_val = repr_val

        def __str__(self):
            return self._str_val

        def __repr__(self):
            return self._repr_val

    class _TrustedListWithPres(list):
        def __init__(self, data, str_val, repr_val):
            super().__init__(data)
            self._str_val = str_val
            self._repr_val = repr_val

        def __str__(self):
            return self._str_val

        def __repr__(self):
            return self._repr_val

    class _TrustedTupleWithPres(tuple):
        def __new__(cls, data, str_val, repr_val):
            obj = tuple.__new__(cls, data)
            obj._str_val = str_val
            obj._repr_val = repr_val
            return obj

        def __str__(self):
            return self._str_val

        def __repr__(self):
            return self._repr_val

    class _TrustedSetWithPres(set):
        def __init__(self, data, str_val, repr_val):
            super().__init__(data)
            self._str_val = str_val
            self._repr_val = repr_val

        def __str__(self):
            return self._str_val

        def __repr__(self):
            return self._repr_val

    class _TrustedFrozensetWithPres(frozenset):
        def __new__(cls, data, str_val, repr_val):
            obj = frozenset.__new__(cls, data)
            obj._str_val = str_val
            obj._repr_val = repr_val
            return obj

        def __str__(self):
            return self._str_val

        def __repr__(self):
            return self._repr_val

    class _TrustedStrEnumVal(str):
        def __new__(cls, val, enum_cls, str_val, repr_val, fmt_enum=False):
            obj = str.__new__(cls, val)
            obj._enum_cls = enum_cls
            obj._str_val = str_val
            obj._repr_val = repr_val
            obj._fmt_enum = bool(fmt_enum)
            return obj

        def __str__(self):
            return self._str_val

        def __repr__(self):
            return self._repr_val

        def __format__(self, spec):
            if self._fmt_enum:
                return format(self._str_val, spec)
            return str.__format__(self, spec)

    class _TrustedIntEnumVal(int):
        def __new__(cls, val, enum_cls, str_val, repr_val, fmt_enum=False):
            obj = int.__new__(cls, val)
            obj._enum_cls = enum_cls
            obj._str_val = str_val
            obj._repr_val = repr_val
            obj._fmt_enum = bool(fmt_enum)
            return obj

        def __str__(self):
            return self._str_val

        def __repr__(self):
            return self._repr_val

        def __format__(self, spec):
            if self._fmt_enum:
                return format(self._str_val, spec)
            return int.__format__(self, spec)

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
            if tag in ('set', 'frozenset') and len(seq) > max_hashed_items:
                raise ValueError('hashed container decode limit exceeded')
            dec = [_decode(x, depth + 1, budget) for x in seq]
            has_pres = 's' in obj or 'r' in obj
            if has_pres:
                ps = obj.get('s')
                pr = obj.get('r')
                if type(ps) is not str or type(pr) is not str:
                    raise ValueError(f'invalid {tag} presentation')
                if tag == 'list':
                    return _TrustedListWithPres(dec, ps, pr)
                if tag == 'tuple':
                    return _TrustedTupleWithPres(dec, ps, pr)
                if tag == 'set':
                    return _TrustedSetWithPres(dec, ps, pr)
                return _TrustedFrozensetWithPres(dec, ps, pr)
            if tag == 'list':
                return dec
            if tag == 'tuple':
                return tuple(dec)
            if tag == 'set':
                return set(dec)
            return frozenset(dec)
        if tag == 'deque':
            seq = obj.get('v')
            if not isinstance(seq, list):
                raise ValueError('deque missing list v')
            ml = obj.get('maxlen')
            if ml is not None and (not isinstance(ml, int) or isinstance(ml, bool) or ml < 0):
                raise ValueError('invalid deque maxlen')
            return collections.deque([_decode(x, depth + 1, budget) for x in seq], maxlen=ml)
        if tag == 'dict':
            items = obj.get('items')
            if not isinstance(items, list):
                raise ValueError('dict missing items')
            if len(items) > max_hashed_items:
                raise ValueError('hashed container decode limit exceeded')
            out = {}
            for pair in items:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError('dict item must be 2-element list')
                out[_decode(pair[0], depth + 1, budget)] = _decode(pair[1], depth + 1, budget)
            if 's' in obj or 'r' in obj:
                ps = obj.get('s')
                pr = obj.get('r')
                if type(ps) is not str or type(pr) is not str:
                    raise ValueError('invalid dict presentation')
                return _TrustedDictWithPres(out, ps, pr)
            return out
        if tag == 'dict_keys':
            seq = obj.get('v')
            if not isinstance(seq, list):
                raise ValueError('dict_keys missing list v')
            if len(seq) > max_hashed_items:
                raise ValueError('hashed container decode limit exceeded')
            return dict.fromkeys(_decode(x, depth + 1, budget) for x in seq).keys()
        if tag == 'dict_items':
            items = obj.get('items')
            if not isinstance(items, list):
                raise ValueError('dict_items missing items')
            if len(items) > max_hashed_items:
                raise ValueError('hashed container decode limit exceeded')
            out = {}
            for pair in items:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError('dict_items item must be 2-element list')
                out[_decode(pair[0], depth + 1, budget)] = _decode(pair[1], depth + 1, budget)
            return out.items()
        if tag == 'dict_values':
            seq = obj.get('v')
            if not isinstance(seq, list):
                raise ValueError('dict_values missing list v')
            dec = [_decode(x, depth + 1, budget) for x in seq]
            return dict(enumerate(dec)).values()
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
            return _SafePath(raw_p)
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
        if tag == 'str_repr':
            v = obj.get('v')
            r = obj.get('r')
            if type(v) is not str or type(r) is not str:
                raise ValueError('invalid str_repr')
            return _TrustedStrWithRepr(v, r)
        if tag == 'int_pres':
            v = obj.get('v')
            s = obj.get('s')
            r = obj.get('r')
            if type(v) is not int or type(s) is not str or type(r) is not str:
                raise ValueError('invalid int_pres')
            return _TrustedIntWithPres(v, s, r)
        if tag == 'float_pres':
            s = obj.get('s')
            r = obj.get('r')
            if type(s) is not str or type(r) is not str:
                raise ValueError('invalid float_pres')
            if obj.get('nf'):
                raw_v = str(obj.get('v', ''))
                if raw_v in ('nan', 'inf', '-inf', "float('nan')", "float('inf')", "float('-inf')"):
                    fv = float(raw_v.replace("float('", '').replace("')", ''))
                    if math.isnan(fv) or math.isinf(fv):
                        return _TrustedFloatWithPres(fv, s, r)
                raise ValueError('invalid non-finite float_pres')
            v = obj.get('v')
            if type(v) not in (int, float) or type(v) is bool:
                raise ValueError('invalid float_pres value')
            return _TrustedFloatWithPres(float(v), s, r)
        if tag == 'enum_str':
            v = obj.get('v')
            s = obj.get('s')
            r = obj.get('r')
            if type(v) is not str or type(s) is not str or type(r) is not str:
                raise ValueError('invalid enum_str')
            return _TrustedStrEnumVal(v, str(obj.get('cls', 'Enum')), s, r, fmt_enum=bool(obj.get('fe', False)))
        if tag == 'enum_int':
            v = obj.get('v')
            s = obj.get('s')
            r = obj.get('r')
            if type(v) is not int or type(s) is not str or type(r) is not str:
                raise ValueError('invalid enum_int')
            return _TrustedIntEnumVal(v, str(obj.get('cls', 'Enum')), s, r, fmt_enum=bool(obj.get('fe', False)))
        if tag == 'opaque':
            return _OpaqueRemoteObject(
                str(obj.get('type', 'unknown')),
                bool(obj.get('truthy', False)),
                bool(obj.get('truthy_err', False)),
            )
        raise ValueError(f'unknown wire tag {tag!r}')

    _combined_exc_cache = {}

    def _reconstruct_exc(exc_rec):
        if not isinstance(exc_rec, dict):
            return _UnknownCandidateException('malformed exception record')
        msg = str(exc_rec.get('msg', ''))[:4096]
        raw_tags = exc_rec.get('tags')
        if not isinstance(raw_tags, list) or not raw_tags:
            raw_tags = [str(exc_rec.get('tag', '__unknown__'))]
        trusted = []
        for tname in raw_tags:
            c = _TRUSTED_EXCEPTIONS.get(str(tname))
            if c is not None and c not in trusted:
                trusted.append(c)
        if not trusted:
            return _UnknownCandidateException(msg)
        bases = [c for c in trusted if not any(o is not c and issubclass(o, c) for o in trusted)]
        if len(bases) > 1:
            bkey = tuple(bases)
            cls = _combined_exc_cache.get(bkey)
            if cls is None:
                try:
                    cls = type('_CombinedCandidateExc', bkey, {})
                except TypeError:
                    cls = bases[0]
                _combined_exc_cache[bkey] = cls
        else:
            cls = bases[0]
        if issubclass(cls, KeyError) and 'key_arg' in exc_rec:
            try:
                return cls(_decode(exc_rec['key_arg']))
            except Exception:
                return cls(msg)
        if issubclass(cls, SystemExit) and 'exit_code' in exc_rec:
            return cls(exc_rec['exit_code'])
        if issubclass(cls, json.JSONDecodeError):
            return cls(msg, '', 0)
        if issubclass(cls, UnicodeDecodeError):
            return cls(str(exc_rec.get('encoding') or 'utf-8'), b'', 0, 1, str(exc_rec.get('reason') or msg))
        if issubclass(cls, UnicodeEncodeError):
            return cls('utf-8', '', 0, 1, msg)
        if issubclass(cls, urllib.error.HTTPError):
            hc = exc_rec.get('http_code')
            code_i = hc if (isinstance(hc, int) and not isinstance(hc, bool)) else 0
            hr = str(exc_rec.get('http_reason') or msg)
            hu = str(exc_rec.get('http_url') or '')
            return cls(hu, code_i, hr, None, None)
        if issubclass(cls, OSError) and 'errno' in exc_rec:
            fn = exc_rec.get('filename')
            st = exc_rec.get('strerror') or msg
            return cls(exc_rec['errno'], st, fn) if fn is not None else cls(exc_rec['errno'], st)
        if isinstance(exc_rec.get('args'), list) and exc_rec['args']:
            try:
                dec_args = [_decode(a) for a in exc_rec['args']]
                return cls(*dec_args)
            except Exception:
                pass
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
            super().__init__(file, mode, *args, **kwargs)
        def open(self, name, mode='r', *args, **kwargs):
            info = name if isinstance(name, zipfile.ZipInfo) else self.getinfo(name)
            if info.file_size > max_archive_bytes:
                raise MemoryError('zip member exceeds host decompression cap')
            return _BoundedReader(super().open(name, mode, *args, **kwargs), max_archive_bytes)
        def read(self, name, pwd=None):
            with self.open(name, 'r', pwd=pwd) as fp:
                return fp.read()
        def extract(self, *args, **kwargs):
            raise PermissionError('host archive extraction is disallowed')
        def extractall(self, *args, **kwargs):
            raise PermissionError('host archive extraction is disallowed')

    def _deny_host_archive_fs(*args, **kwargs):
        raise PermissionError('host archive filesystem helper is disallowed')

    _safe_zip_mod = types.ModuleType('zipfile')
    for _k, _v in vars(zipfile).items():
        setattr(_safe_zip_mod, _k, _v)
    _safe_zip_mod.ZipFile = _SafeZipFile
    _safe_zip_mod.is_zipfile = _deny_host_archive_fs
    _safe_zip_mod.Path = _deny_host_archive_fs
    sys.modules['zipfile'] = _safe_zip_mod

    _real_tar_open = tarfile.open
    _real_tarfile_cls = tarfile.TarFile

    class _SafeTarFile(_real_tarfile_cls):
        def __init__(self, name=None, mode='r', fileobj=None, *args, **kwargs):
            if name is not None or fileobj is None or isinstance(fileobj, (str, bytes, pathlib.PurePath)):
                raise PermissionError('host TarFile only accepts in-memory fileobj')
            super().__init__(name=None, mode=mode, fileobj=fileobj, *args, **kwargs)
        def extract(self, *args, **kwargs):
            raise PermissionError('host archive extraction is disallowed')
        def extractall(self, *args, **kwargs):
            raise PermissionError('host archive extraction is disallowed')
        def _extract_member(self, *args, **kwargs):
            raise PermissionError('host archive extraction is disallowed')

    def _safe_tar_open(name=None, mode='r', fileobj=None, *args, **kwargs):
        if name is not None:
            raise PermissionError('host tarfile.open only accepts in-memory fileobj')
        if fileobj is None or isinstance(fileobj, (str, bytes, pathlib.PurePath)):
            raise PermissionError('host tarfile.open requires in-memory fileobj')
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
        tf = _real_tar_open(name=None, mode=mode, fileobj=fileobj, *args, **kwargs)
        tf.extract = _deny_host_archive_fs
        tf.extractall = _deny_host_archive_fs
        return tf

    _safe_tar_mod = types.ModuleType('tarfile')
    for _k, _v in vars(tarfile).items():
        setattr(_safe_tar_mod, _k, _v)
    _safe_tar_mod.open = _safe_tar_open
    _safe_tar_mod.TarFile = _SafeTarFile
    _safe_tar_mod.is_tarfile = _deny_host_archive_fs
    sys.modules['tarfile'] = _safe_tar_mod

    payload = req['payload']
    workspace_files = {k.strip().lstrip('./'): v for k, v in req['workspace_files'].items()}
    expected_methods = req['expected_methods']

    if not isinstance(payload, dict) or payload.get('import_error') is not None:
        imp_msg = (payload.get('import_error') or {}).get('msg', '') if isinstance(payload, dict) else 'missing payload'
        _result_out.write(json.dumps({'tests_pass': False, 'tests_run': 0, 'output': f'candidate import error: {imp_msg}'}))
        _result_out.flush()
        return

    probes = payload.get('probes') or {}
    seq_probes = payload.get('seq_probes') or {}
    method_errors = payload.get('method_errors') or {}
    temp_dirs = payload.get('temp_dirs') or {}
    seq_cursors = {}
    stashed_recs = {}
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

    def _shield_stash_exc(pid):
        if pid not in probes:
            stashed_recs[pid] = (None, pid)
            return
        rec = probes[pid]
        if type(rec) is dict and rec.get('ok') is False:
            raise _reconstruct_exc(rec.get('exc'))
        stashed_recs[pid] = (rec, pid)

    def _shield_stash_exc_seq(pid):
        items = seq_probes.get(pid)
        if not isinstance(items, list):
            stashed_recs[pid] = (None, pid)
            return
        idx = seq_cursors.get(pid, 0)
        if idx >= len(items):
            stashed_recs[pid] = (None, f'{pid}[{idx}]')
            return
        seq_cursors[pid] = idx + 1
        rec = items[idx]
        if type(rec) is dict and rec.get('ok') is False:
            raise _reconstruct_exc(rec.get('exc'))
        stashed_recs[pid] = (rec, f'{pid}[{idx}]')

    def _shield_decode_stashed(pid):
        entry = stashed_recs.pop(pid, None)
        if entry is None or entry[0] is None:
            raise AssertionError(f'Missing probe result for {pid}')
        rec, label = entry
        return _unwrap_value(rec, label)

    def _host_workspace_open(path, mode='r', *args, **kwargs):
        if any(m in str(mode) for m in ('w', 'a', 'x', '+')):
            raise PermissionError('host assertion runner allows read-only workspace access only')
        rel = str(path).strip().lstrip('./')
        if rel not in workspace_files:
            raise FileNotFoundError(rel)
        content = workspace_files[rel]
        return io.BytesIO(content.encode('utf-8')) if 'b' in str(mode) else io.StringIO(content)

    # AST getsource shim takes the last top-level binding, allowing plain/wraps-preserving decorators while failing closed on decoys.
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
        _repo_tops = {
            p.split('/')[0][:-3] if p.split('/')[0].endswith('.py') else p.split('/')[0]
            for p in workspace_files
            if p.endswith('.py') or '/' in p
        }
        _STDLIB_WRAPPER_MODS = frozenset({'functools', 'contextlib', 'dataclasses', 'typing', 'builtins'})
        _BUILTIN_WRAPPERS = frozenset({'staticmethod', 'classmethod', 'property'})
        _local_defs = {}
        _local_non_defs = set()
        _stdlib_aliases = {}
        _shadowed_names = set()
        _has_untrusted_star = False
        _top_level_def_counts = {}
        _top_level_import_ids = {id(_n) for _n in tree.body if isinstance(_n, (ast.Import, ast.ImportFrom))}
        _top_level_fn_ids = {id(_n) for _n in tree.body if isinstance(_n, (ast.FunctionDef, ast.AsyncFunctionDef))}

        # Any `global x` or `x.attr = ...` anywhere in the module shadows `x` as a trusted stdlib decorator head.
        for _sub in ast.walk(tree):
            if isinstance(_sub, ast.Global):
                _shadowed_names.update(_sub.names)
                _local_non_defs.update(_sub.names)
            elif (
                isinstance(_sub, ast.Attribute)
                and isinstance(_sub.ctx, (ast.Store, ast.Del))
                and isinstance(_sub.value, ast.Name)
            ):
                _shadowed_names.add(_sub.value.id)
                _local_non_defs.add(_sub.value.id)

        # Recursively walk module-scope statements/expressions (stopping at function/class/lambda bodies)
        # so nested imports (`try`/`if`), loops, `with`, `except`, `match`, and walrus rebinds always shadow.
        def _scan_module_scope(nodes):
            _stk = list(nodes)
            while _stk:
                _cur = _stk.pop()
                if isinstance(_cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for _d in _cur.decorator_list:
                        _stk.append(_d)
                    if id(_cur) not in _top_level_fn_ids:
                        _shadowed_names.add(_cur.name)
                        _local_non_defs.add(_cur.name)
                    continue
                if isinstance(_cur, ast.ClassDef):
                    for _d in _cur.decorator_list:
                        _stk.append(_d)
                    _shadowed_names.add(_cur.name)
                    _local_non_defs.add(_cur.name)
                    continue
                if isinstance(_cur, ast.Lambda):
                    continue
                if isinstance(_cur, (ast.Import, ast.ImportFrom)) and id(_cur) not in _top_level_import_ids:
                    for _a in _cur.names:
                        if _a.name == '*':
                            nonlocal _has_untrusted_star
                            _has_untrusted_star = True
                        else:
                            _loc = _a.asname or _a.name.split('.')[0]
                            _shadowed_names.add(_loc)
                            _local_non_defs.add(_loc)
                    continue
                if isinstance(_cur, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    # Only NamedExpr inside comprehensions leaks into the enclosing module scope.
                    for _sub in ast.walk(_cur):
                        if isinstance(_sub, ast.NamedExpr) and isinstance(_sub.target, ast.Name):
                            _shadowed_names.add(_sub.target.id)
                            _local_non_defs.add(_sub.target.id)
                    continue
                if isinstance(_cur, ast.Name) and isinstance(_cur.ctx, (ast.Store, ast.Del)):
                    _shadowed_names.add(_cur.id)
                    _local_non_defs.add(_cur.id)
                elif isinstance(_cur, ast.ExceptHandler) and _cur.name:
                    _shadowed_names.add(_cur.name)
                    _local_non_defs.add(_cur.name)
                elif isinstance(_cur, (ast.MatchAs, ast.MatchStar)) and _cur.name:
                    _shadowed_names.add(_cur.name)
                    _local_non_defs.add(_cur.name)
                elif isinstance(_cur, ast.MatchMapping) and _cur.rest:
                    _shadowed_names.add(_cur.rest)
                    _local_non_defs.add(_cur.rest)
                _stk.extend(ast.iter_child_nodes(_cur))

        _scan_module_scope(tree.body)

        for _n in tree.body:
            if isinstance(_n, ast.Import):
                for _a in _n.names:
                    _local = _a.asname or _a.name.split('.')[0]
                    _top = _a.name.split('.')[0]
                    _local_defs.pop(_local, None)
                    if _top in _STDLIB_WRAPPER_MODS and _top not in _repo_tops and _local not in _shadowed_names:
                        _stdlib_aliases[_local] = _a.name if _a.asname else _top
                    else:
                        _stdlib_aliases.pop(_local, None)
                        _shadowed_names.add(_local)
                        _local_non_defs.add(_local)
            elif isinstance(_n, ast.ImportFrom):
                _is_abs_stdlib = (
                    _n.level == 0
                    and bool(_n.module)
                    and _n.module.split('.')[0] in _STDLIB_WRAPPER_MODS
                    and _n.module.split('.')[0] not in _repo_tops
                )
                for _a in _n.names:
                    if _a.name == '*':
                        if not _is_abs_stdlib:
                            _has_untrusted_star = True
                        continue
                    _local = _a.asname or _a.name
                    _local_defs.pop(_local, None)
                    if _is_abs_stdlib and _local not in _shadowed_names:
                        _stdlib_aliases[_local] = f'{_n.module}.{_a.name}'
                    else:
                        _stdlib_aliases.pop(_local, None)
                        _shadowed_names.add(_local)
                        _local_non_defs.add(_local)
            elif isinstance(_n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _top_level_def_counts[_n.name] = _top_level_def_counts.get(_n.name, 0) + 1
                _stdlib_aliases.pop(_n.name, None)
                if _n.name not in _shadowed_names:
                    _local_defs[_n.name] = _n
                else:
                    _local_defs.pop(_n.name, None)
        for _sh in _shadowed_names:
            _stdlib_aliases.pop(_sh, None)
            _local_defs.pop(_sh, None)

        _KNOWN_STDLIB_WRAPPERS = frozenset({
            'functools.lru_cache', 'functools.cache', 'functools.singledispatch',
            'functools.total_ordering', 'contextlib.contextmanager',
            'dataclasses.dataclass', 'typing.overload',
            'builtins.staticmethod', 'builtins.classmethod', 'builtins.property',
        })

        def _dotted_name(expr):
            parts = []
            cur = expr
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
                return '.'.join(reversed(parts))
            return None

        def _resolve_stdlib_dotted(dotted):
            head, sep, rest = dotted.partition('.')
            if head in _shadowed_names or head in _local_non_defs:
                return None
            if head in _stdlib_aliases:
                mapped = _stdlib_aliases[head]
                return f'{mapped}{sep}{rest}' if sep else mapped
            if not sep and head in _BUILTIN_WRAPPERS and not _has_untrusted_star:
                return f'builtins.{head}'
            return None

        def _is_wraps_call(expr):
            if not isinstance(expr, ast.Call):
                return False
            d = _dotted_name(expr.func)
            if not d:
                return False
            res = _resolve_stdlib_dotted(d)
            return res in ('functools.wraps', 'functools.update_wrapper')

        def _local_dec_preserves_wrapped(fn_node):
            # Require fn_node's own return statements to return a nested FunctionDef decorated with @wraps(...)
            # or an object passed to update_wrapper(...).
            nested_wrapped = set()
            updated_names = set()
            returns = []
            stk = list(fn_node.body)
            while stk:
                sub = stk.pop()
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if any(_is_wraps_call(d) for d in sub.decorator_list):
                        nested_wrapped.add(sub.name)
                    continue
                if isinstance(sub, ast.ClassDef):
                    continue
                if isinstance(sub, ast.Return) and sub.value is not None:
                    returns.append(sub)
                elif isinstance(sub, ast.Call) and _is_wraps_call(sub):
                    d = _dotted_name(sub.func) or ''
                    if 'update_wrapper' in d and sub.args and isinstance(sub.args[0], ast.Name):
                        updated_names.add(sub.args[0].id)
                stk.extend(ast.iter_child_nodes(sub))
            if not returns:
                return False
            for ret in returns:
                rv = ret.value
                if isinstance(rv, ast.Name) and (rv.id in nested_wrapped or rv.id in updated_names):
                    continue
                if isinstance(rv, ast.Call) and _is_wraps_call(rv) and 'update_wrapper' in (_dotted_name(rv.func) or ''):
                    continue
                return False
            return True

        def _is_allowed_decorator(dec):
            target = dec.func if isinstance(dec, ast.Call) else dec
            dotted = _dotted_name(target)
            if not dotted:
                return False
            if isinstance(dec, ast.Call):
                for sub in ast.walk(dec):
                    if isinstance(sub, (ast.Lambda, ast.NamedExpr)):
                        return False
            head = dotted.split('.', 1)[0]
            if head in _shadowed_names or head in _local_non_defs:
                return False
            if isinstance(target, ast.Name) and target.id in _local_defs:
                return _local_dec_preserves_wrapped(_local_defs[target.id])
            resolved = _resolve_stdlib_dotted(dotted)
            return resolved in _KNOWN_STDLIB_WRAPPERS

        last_node = None
        last_is_plain_def = False
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == ref.name:
                last_node = node
                last_is_plain_def = all(_is_allowed_decorator(d) for d in node.decorator_list)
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
                # Any other top-level store/rebind (Assign, AnnAssign, For, NamedExpr/walrus, With, Except, Match, If)
                # fails closed so decoys cannot masquerade as the bound function.
                rebound = False
                for sub in ast.walk(node):
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub.name == ref.name:
                        rebound = True
                    elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store) and sub.id == ref.name:
                        rebound = True
                    elif isinstance(sub, ast.ExceptHandler) and sub.name == ref.name:
                        rebound = True
                    elif isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name == ref.name:
                        rebound = True
                    elif isinstance(sub, ast.MatchMapping) and sub.rest == ref.name:
                        rebound = True
                if rebound:
                    last_node = node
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
    mod.__dict__['_shield_stash_exc'] = _shield_stash_exc
    mod.__dict__['_shield_stash_exc_seq'] = _shield_stash_exc_seq
    mod.__dict__['_shield_decode_stashed'] = _shield_decode_stashed
    for sname, sinfo in req['repo_symbols'].items():
        mod.__dict__[sname] = _HostRepoSymbolRef(sinfo['module'], sinfo['name'], sinfo['extra_sys_path'])

    method_idx_by_name = {m: str(i) for i, m in enumerate(expected_methods)}

    # Install interpreter-level audit hook BEFORE executing host test code: denies all FS writes/mutators,
    # process/network ops, and host file opens outside read-only Python stdlib roots.
    _stdlib_roots = tuple(
        dict.fromkeys(
            os.path.realpath(p)
            for p in (
                *sys.path,
                sys.prefix,
                sys.base_prefix,
                sys.exec_prefix,
                sys.base_exec_prefix,
            )
            if p and os.path.isdir(p)
        )
    )
    _blocked_audit_events = frozenset({
        'os.remove', 'os.rmdir', 'os.rename', 'os.mkdir', 'os.chmod', 'os.chown',
        'os.truncate', 'os.symlink', 'os.link', 'os.putenv', 'os.unsetenv',
        'os.utime', 'os.chflags', 'os.lchflags',
        'os.setxattr', 'os.removexattr', 'os.kill', 'os.killpg', 'os.forkpty',
        'os.system', 'os.posix_spawn', 'os.fork', 'os.exec',
        'shutil.copyfile', 'shutil.rmtree', 'shutil.move', 'shutil.chown', 'shutil.make_archive', 'shutil.unpack_archive',
        'subprocess.Popen', 'socket.__new__', 'socket.connect', 'socket.bind',
        'socket.sendmsg', 'socket.sendto', 'socket.getaddrinfo', 'socket.gethostbyname',
        'socket.gethostbyname_ex', 'socket.gethostbyaddr', 'socket.getnameinfo',
        'urllib.Request', 'http.client.connect', 'ctypes.dlopen', 'ctypes.dlsym',
    })
    _write_open_flags = (
        getattr(os, 'O_WRONLY', 0)
        | getattr(os, 'O_RDWR', 0)
        | getattr(os, 'O_CREAT', 0)
        | getattr(os, 'O_TRUNC', 0)
        | getattr(os, 'O_APPEND', 0)
    )

    def _host_audit_hook(event, args):
        if event in _blocked_audit_events:
            raise PermissionError(f'host assertion runner forbids {event}')
        if event == 'open':
            path, mode, flags = args
            if isinstance(mode, str) and any(ch in mode for ch in ('w', 'a', 'x', '+')):
                raise PermissionError('host assertion runner forbids file writes')
            if isinstance(flags, int) and (flags & _write_open_flags):
                raise PermissionError('host assertion runner forbids file writes')
            if isinstance(path, int):
                raise PermissionError('host assertion runner forbids raw fd open')
            if isinstance(path, (str, bytes)):
                real = os.path.realpath(os.fsdecode(path))
                if not any(real == r or real.startswith(r + os.sep) for r in _stdlib_roots):
                    raise PermissionError(f'host assertion runner forbids host file access: {real}')

    sys.addaudithook(_host_audit_hook)
    sys.modules['ctypes'] = None
    sys.modules['_ctypes'] = None
    # CPython 3.12 raises no audit event for os.mkfifo/os.mknod; shim them directly on os.
    def _deny_host_os_op(name):
        def _blocked(*args, **kwargs):
            raise PermissionError(f'host assertion runner forbids os.{name}')
        return _blocked
    for _op_name in ('mkfifo', 'mknod', 'forkpty'):
        if hasattr(os, _op_name):
            setattr(os, _op_name, _deny_host_os_op(_op_name))

    exec(compile(req['host_test_src'], '__shield_host_assertions__.py', 'exec'), mod.__dict__)
    if 'inspect' in mod.__dict__:
        mod.__dict__['inspect'] = _HostInspectProxy()
    if 'zipfile' in mod.__dict__:
        mod.__dict__['zipfile'] = _safe_zip_mod
    if 'tarfile' in mod.__dict__:
        mod.__dict__['tarfile'] = _safe_tar_mod
    if 'pathlib' in mod.__dict__:
        mod.__dict__['pathlib'] = _safe_pathlib_mod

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
    try:
        res = runner.run(suite)
    except BaseException as exc:
        _result_out.write(
            json.dumps(
                {
                    'tests_pass': False,
                    'tests_run': len(started),
                    'output': f'host assertion aborted: {type(exc).__name__}: {exc}\n{buf.getvalue()}'[:16384],
                }
            )
        )
        _result_out.flush()
        return

    if not sys.platform.startswith('linux'):
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > mem_bytes:
            os._exit(137)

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
    _result_out.write(json.dumps({'tests_pass': ok, 'tests_run': int(res.testsRun), 'output': buf.getvalue()[:16384]}))
    _result_out.flush()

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
    """Execute ``plan.host_test_src`` inside a resource-bounded, unwritable host subprocess (zero candidate imports)."""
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
            "max_hashed_items": MAX_DECODE_HASHED_ITEMS,
        },
        allow_nan=False,
    ).encode("utf-8")

    # Run inside an unwritable empty temp dir with `-I -S` and minimal env; drop root to `nobody` (no extra groups).
    priv_kwargs: dict[str, Any] = {}
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        try:
            nobody = pwd.getpwnam("nobody")
        except KeyError:
            msg = "host assertion privilege drop failed: 'nobody' user not found"
            return HostGradeOutcome(tests_pass=False, tests_run=0, output=msg, infra_error=msg)
        priv_kwargs["user"] = nobody.pw_uid
        priv_kwargs["group"] = nobody.pw_gid
        priv_kwargs["extra_groups"] = []

    with tempfile.TemporaryDirectory(prefix="shield_host_eval_") as empty_dir:
        os.chmod(empty_dir, 0o555)
        try:
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-I", "-S", "-c", _HOST_ASSERT_SUBPROCESS_SRC],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=empty_dir,
                    env={
                        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                        "HOME": empty_dir,
                        "TMPDIR": empty_dir,
                    },
                    start_new_session=True,
                    **priv_kwargs,
                )
            except OSError as exc:
                msg = f"host assertion subprocess spawn failed: {exc}"
                return HostGradeOutcome(tests_pass=False, tests_run=0, output=msg, infra_error=msg)
            try:
                out_bytes, err_bytes = proc.communicate(input=req_body, timeout=host_timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait()
                msg = f"host assertion evaluation timed out after {host_timeout:g}s"
                return HostGradeOutcome(tests_pass=False, tests_run=0, output=msg, infra_error=None)
            except OSError as exc:
                with contextlib.suppress(OSError):
                    proc.kill()
                    proc.wait()
                msg = f"host assertion subprocess communication failed: {exc}"
                return HostGradeOutcome(tests_pass=False, tests_run=0, output=msg, infra_error=None)
        finally:
            with contextlib.suppress(OSError):
                os.chmod(empty_dir, 0o700)

    if proc.returncode != 0:
        err_text = err_bytes.decode("utf-8", errors="replace")[:4096]
        msg = f"host assertion subprocess terminated (rc={proc.returncode}): {err_text}"
        return HostGradeOutcome(tests_pass=False, tests_run=0, output=msg, infra_error=None)

    try:
        res = json.loads(out_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
    except (ValueError, UnicodeDecodeError):
        msg = "malformed host assertion output"
        return HostGradeOutcome(tests_pass=False, tests_run=0, output=msg, infra_error=None)
    if not isinstance(res, dict):
        msg = "malformed host assertion dict"
        return HostGradeOutcome(tests_pass=False, tests_run=0, output=msg, infra_error=None)
    return HostGradeOutcome(
        tests_pass=bool(res.get("tests_pass")),
        tests_run=int(res.get("tests_run") or 0),
        output=str(res.get("output") or ""),
        infra_error=None,
    )
