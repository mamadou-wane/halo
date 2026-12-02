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
    i32_ints: list[int] = []
    const_guards: list[tuple[int, Any]] = []

    for i, (param, ty) in enumerate(zip(params, sig_vals, strict=True)):
        if ty == "i32" and not param.is_constexpr:
            i32_ints.append(i)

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
    """Fast launch wrapper around one ``triton.JITFunction``.

    Callers pass ``grid``, a hashable ``key`` covering all tensor dtypes, ``tl.constexpr`` values, and launch options
    (e.g. ``num_warps``), ``all_args`` matching ``jit_fn.params`` in positional order (runtime args followed by
    constexprs), and ``launch_kwargs`` (e.g. ``{"num_warps": 4}``) used on cache miss.
    """

    __slots__ = ("_jit_fn", "_is_jit", "_n_runtime", "_constexpr_names", "_cache")

    def __init__(self, jit_fn) -> None:
        self._jit_fn = jit_fn
        params = getattr(jit_fn, "params", None)
        self._is_jit = params is not None and hasattr(jit_fn, "device_caches")
        if self._is_jit:
            first_const = next((i for i, p in enumerate(params) if p.is_constexpr), len(params))
            # Verify all constexpr parameters sit at the tail in positional order.
            if any(not p.is_constexpr for p in params[first_const:]):
                raise ValueError(f"{jit_fn.__name__}: constexpr parameters must trail runtime parameters")
            self._n_runtime = first_const
            self._constexpr_names = tuple(p.name for p in params[first_const:])
        else:
            self._n_runtime = 0
            self._constexpr_names = ()
        self._cache: dict[tuple[int, Any], _LaunchEntry] = {}

    def _fallback(self, grid: tuple[int, ...], all_args: tuple[Any, ...], launch_kwargs: dict[str, Any] | None):
        if not self._is_jit:
            return self._jit_fn.run(*all_args, grid=grid, warmup=False, **(launch_kwargs or {}))
        n_rt = self._n_runtime
        kw = dict(zip(self._constexpr_names, all_args[n_rt:], strict=True))
        if launch_kwargs:
            kw.update(launch_kwargs)
        return self._jit_fn.run(*all_args[:n_rt], grid=grid, warmup=False, **kw)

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
            or _rt_knobs.interpret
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
            kernel_cache = dev_entry[0]
            entry = self._cache.get(cache_key)
            if entry is not None and kernel_cache.get(entry.cache_key) is entry.compiled:
                ok = True
                for i in entry.div16_ptrs:
                    if all_args[i].data_ptr() & 15:
                        ok = False
                        break
                if ok:
                    for i in entry.div16_ints:
                        if all_args[i] & 15:
                            ok = False
                            break
                if ok:
                    for i in entry.i32_ints:
                        v = all_args[i]
                        if v < _I32_MIN or v > _I32_MAX:
                            ok = False
                            break
                if ok:
                    for i, val in entry.const_guards:
                        if all_args[i] != val:
                            ok = False
                            break
                if ok:
                    g_len = len(grid)
                    g0 = grid[0]
                    g1 = grid[1] if g_len > 1 else 1
                    g2 = grid[2] if g_len > 2 else 1
                    stream = driver.active.get_current_stream(device_idx)
                    entry.run(g0, g1, g2, stream, entry.function, entry.packed_metadata, None, None, None, *all_args)
                    return None
                return self._fallback(grid, all_args, launch_kwargs)

        compiled = self._fallback(grid, all_args, launch_kwargs)
        if compiled is not None and hasattr(compiled, "run") and hasattr(compiled, "function"):
            dev_entry = jit_fn.device_caches.get(device_idx)
            if dev_entry is not None:
                guards = _extract_guards(jit_fn, compiled)
                if guards is not None:
                    kernel_cache = dev_entry[0]
                    triton_key = next((k for k, v in kernel_cache.items() if v is compiled), None)
                    if triton_key is not None:
                        div16_ptrs, div16_ints, i32_ints, const_guards = guards
                        old = self._cache.get(cache_key)
                        if not const_guards or old is None or kernel_cache.get(old.cache_key) is not old.compiled:
                            self._cache[cache_key] = _LaunchEntry(
                                triton_key,
                                compiled,
                                compiled.run,
                                compiled.function,
                                compiled.packed_metadata,
                                div16_ptrs,
                                div16_ints,
                                i32_ints,
                                const_guards,
                            )
        return compiled
