"""Direct cached launcher for Triton ``JITFunction`` kernels: bypasses per-launch binder, ``str(options)`` key
formatting, and global checks once compiled, while preserving alignment/constant specialization guards, profiler hooks,
``TRITON_INTERPRET=1``, and automatic invalidation on ``device_caches.clear()``."""

from __future__ import annotations

from typing import Any, NamedTuple

from triton import knobs
from triton.runtime import driver

_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1
_rt_knobs = knobs.runtime
_comp_knobs = knobs.compilation
_enter_hook = _rt_knobs.launch_enter_hook
_exit_hook = _rt_knobs.launch_exit_hook
_enter_calls = getattr(_enter_hook, "calls", None)
_exit_calls = getattr(_exit_hook, "calls", None)


class _LaunchEntry(NamedTuple):
    cache_key: Any
    compiled: Any
    run: Any
    function: Any
    packed_metadata: Any
    div16_ptrs: tuple[int, ...]
    div16_ints: tuple[int, ...]
    i32_ints: tuple[int, ...]
    const_guards: tuple[tuple[int, Any], ...]


def _extract_guards(
    jit_fn, compiled
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[tuple[int, Any], ...]] | None:
    """Extract specialization invariants compiled into ``compiled`` so a cached launch can never invoke an incompatible
    binary. Returns ``None`` when ``compiled`` is not a standard ASTSource kernel or carries launch metadata."""
    src = getattr(compiled, "src", None)
    if src is None:
        return None
    src_fn = getattr(src, "fn", None)
    if src_fn is not None and getattr(src_fn, "launch_metadata", None) is not None:
        return None
    signature = getattr(src, "signature", None)
    attrs = getattr(src, "attrs", None)
    constants = getattr(src, "constants", None)
    if not isinstance(signature, dict) or not isinstance(attrs, dict) or not isinstance(constants, dict):
        return None

    params = jit_fn.params
    sig_vals = [signature.get(p.name, "") for p in params]
    div16_ptrs: list[int] = []
    div16_ints: list[int] = []
    i32_ints = [
        i for i, (p, ty) in enumerate(zip(params, sig_vals, strict=True)) if ty == "i32" and not p.is_constexpr
    ]
    const_guards: list[tuple[int, Any]] = []

    for path, attr_list in attrs.items():
        if not (isinstance(path, tuple) and len(path) == 1):
            return None
        idx = path[0]
        if idx >= len(sig_vals):
            return None
        ty = sig_vals[idx]
        for attr in attr_list:
            if isinstance(attr, (list, tuple)) and len(attr) == 2 and attr[0] == "tt.divisibility":
                if attr[1] != 16:
                    return None
                if isinstance(ty, str) and ty.startswith("*"):
                    div16_ptrs.append(idx)
                else:
                    div16_ints.append(idx)
            else:
                return None

    for path, val in constants.items():
        if not (isinstance(path, tuple) and len(path) == 1):
            return None
        idx = path[0]
        if idx < len(params) and not params[idx].is_constexpr:
            const_guards.append((idx, val))

    return tuple(div16_ptrs), tuple(div16_ints), tuple(i32_ints), tuple(const_guards)


class CachedTritonLauncher:
    """Fast launch wrapper around one ``triton.JITFunction``. Callers pass a hashable ``key`` covering every tensor
    dtype, ``tl.constexpr`` value and launch option, ``all_args`` in ``jit_fn.params`` order, and the ``launch_kwargs``
    (e.g. ``{"num_warps": 4}``) a cache miss compiles with."""

    __slots__ = ("_jit_fn", "_is_jit", "_cache")

    def __init__(self, jit_fn) -> None:
        self._jit_fn = jit_fn
        self._is_jit = hasattr(jit_fn, "device_caches")
        self._cache: dict[tuple[int, Any], _LaunchEntry] = {}

    def _fallback(self, grid: tuple[int, ...], all_args: tuple[Any, ...], launch_kwargs: dict[str, Any] | None):
        return self._jit_fn.run(*all_args, grid=grid, warmup=False, **(launch_kwargs or {}))

    def __call__(
        self,
        device_idx: int,
        grid: tuple[int, ...],
        key: Any,
        all_args: tuple[Any, ...],
        launch_kwargs: dict[str, Any] | None = None,
    ):
        jit_fn = self._jit_fn
        if (
            not self._is_jit
            or _rt_knobs.debug
            or _comp_knobs.instrumentation_mode
            or _rt_knobs.launch_enter_hook is not _enter_hook
            or _rt_knobs.launch_exit_hook is not _exit_hook
            or (_enter_calls if _enter_calls is not None else _enter_hook)
            or (_exit_calls if _exit_calls is not None else _exit_hook)
            or jit_fn.pre_run_hooks
        ):
            return self._fallback(grid, all_args, launch_kwargs)

        dev_entry = jit_fn.device_caches.get(device_idx)
        cache_key = (device_idx, key)
        if dev_entry is not None:
            entry = self._cache.get(cache_key)
            if entry is not None and dev_entry[0].get(entry.cache_key) is entry.compiled:
                for i in entry.div16_ptrs:
                    if all_args[i].data_ptr() & 15:
                        return self._fallback(grid, all_args, launch_kwargs)
                for i in entry.div16_ints:
                    if all_args[i] & 15:
                        return self._fallback(grid, all_args, launch_kwargs)
                for i in entry.i32_ints:
                    if not _I32_MIN <= all_args[i] <= _I32_MAX:
                        return self._fallback(grid, all_args, launch_kwargs)
                for i, val in entry.const_guards:
                    if all_args[i] != val:
                        return self._fallback(grid, all_args, launch_kwargs)
                g_len = len(grid)
                g1 = grid[1] if g_len > 1 else 1
                g2 = grid[2] if g_len > 2 else 1
                stream = driver.active.get_current_stream(device_idx)
                entry.run(grid[0], g1, g2, stream, entry.function, entry.packed_metadata, None, None, None, *all_args)
                return None

        compiled = self._fallback(grid, all_args, launch_kwargs)
        if compiled is not None and hasattr(compiled, "run") and hasattr(compiled, "function"):
            dev_entry = jit_fn.device_caches.get(device_idx)
            guards = _extract_guards(jit_fn, compiled) if dev_entry is not None else None
            if guards is not None:
                triton_key = next((k for k, v in dev_entry[0].items() if v is compiled), None)
                if triton_key is not None:
                    self._cache[cache_key] = _LaunchEntry(
                        triton_key, compiled, compiled.run, compiled.function, compiled.packed_metadata, *guards
                    )
        return compiled
