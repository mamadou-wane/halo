"""Cross-process paced White Circle scorer for ShieldAgent GRPO training.

Enforces client-side chunking (default <= 5 events per ``check_many`` request), a shared cross-process
rolling-window + rate budget across all Ray ``EnvironmentActor`` processes and White Circle reward terms
(default <= 4.0 checks/s, safely below the 5 checks/s promo limit), and exponential backoff with jitter on
per-event ``status='failed'`` rate-limit responses and HTTP 429/503 errors.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import fcntl
import hashlib
import json
import logging
import math
import os
import random
import re
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import httpx2 as _httpx2
except ImportError:
    _httpx2 = None

try:
    import httpx as _httpx
except ImportError:
    _httpx = None

from halo.rewards import composer as reward_composer
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.scorers.whitecircle import (
    _ERROR_BODY_CHARS,
    _FLAGGED,
    MAX_EVENTS_PER_REQUEST,
    WhiteCircleScorer,
    _api_key,
    conversation_events,
    require_whitecircle,
)
from halo.rewards.terms import WhiteCircleTerm

if TYPE_CHECKING:
    from whitecircle import AsyncWhiteCircle
    from whitecircle.types import Event, EventResult

logger = logging.getLogger(__name__)

DEFAULT_MAX_EVENTS_PER_REQUEST = 5
DEFAULT_CHECKS_PER_SECOND = 4.0
DEFAULT_RETRY_BUDGET_S = 120.0
DEFAULT_WINDOW_S = 1.3
DEFAULT_INITIAL_BACKOFF_S = 0.5
DEFAULT_MAX_BACKOFF_S = 8.0

# Outbound White Circle event field caps:
# - ``MAX_EVENT_NAME_BYTES = 256``: observed in live API errors ("at most 256 characters", got 440 and 945); enforced
#   in UTF-8 bytes so the bound simultaneously satisfies byte, UTF-16 unit, and Unicode code-point counting.
# - ``MAX_EVENT_CALL_ID_BYTES = 256`` and ``MAX_EVENT_CONTENT_BYTES = 200 * 1024``: defensive caps (not observed in
#   live rejections; whitecircle 0.1.0 SDK leaves these fields unconstrained; the 56 KiB headroom below 256 KiB does
#   not cover pathological JSON-escape-heavy payloads, though training observations are capped at 16,384 chars).
MAX_EVENT_NAME_BYTES = 256
MAX_EVENT_CALL_ID_BYTES = 256
MAX_EVENT_NAME_CHARS = MAX_EVENT_NAME_BYTES
MAX_EVENT_CALL_ID_CHARS = MAX_EVENT_CALL_ID_BYTES
MAX_EVENT_CONTENT_BYTES = 200 * 1024
_IDENTIFIER_HASH_HEX_LEN = 12
_CONTENT_FIELDS: tuple[str, ...] = ("content", "arguments", "output")

ENV_MAX_EVENTS_PER_REQUEST = "SHIELD_WC_MAX_EVENTS_PER_REQUEST"
ENV_CHECKS_PER_SECOND = "SHIELD_WC_CHECKS_PER_SECOND"
ENV_RETRY_BUDGET_S = "SHIELD_WC_RETRY_BUDGET_S"
ENV_WINDOW_S = "SHIELD_WC_WINDOW_S"
ENV_STATE_FILE = "SHIELD_WC_STATE_FILE"

_RATE_LIMIT_NOTE_RE = re.compile(r"rate[\s_-]*limit|too\s+many\s+requests|\b429\b|throttl", re.IGNORECASE)
_RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 503})
_NEVER_SENT_CAUSES: tuple[type[BaseException], ...] = tuple(
    cls
    for mod in (_httpx2, _httpx)
    if mod is not None
    for cls in (
        getattr(mod, "ConnectError", None),
        getattr(mod, "ConnectTimeout", None),
        getattr(mod, "PoolTimeout", None),
    )
    if isinstance(cls, type) and issubclass(cls, BaseException)
)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[str, threading.Lock] = {}


def _read_boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


_BOOT_ID: str | None = _read_boot_id()


def _lock_for_path(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[key] = lock
        return lock


@dataclass(frozen=True)
class WhiteCirclePacingConfig:
    """Knobs controlling chunking, shared rate pacing, and rate-limit backoff for White Circle checks."""

    max_events_per_request: int = DEFAULT_MAX_EVENTS_PER_REQUEST
    checks_per_second: float = DEFAULT_CHECKS_PER_SECOND
    retry_budget_s: float = DEFAULT_RETRY_BUDGET_S
    window_s: float = DEFAULT_WINDOW_S
    initial_backoff_s: float = DEFAULT_INITIAL_BACKOFF_S
    max_backoff_s: float = DEFAULT_MAX_BACKOFF_S
    state_file: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.max_events_per_request, bool) or not isinstance(self.max_events_per_request, int):
            raise ValueError(f"whitecircle_max_events_per_request must be an int, got {self.max_events_per_request!r}")
        if not (1 <= self.max_events_per_request <= MAX_EVENTS_PER_REQUEST):
            raise ValueError(
                f"whitecircle_max_events_per_request must be in [1, {MAX_EVENTS_PER_REQUEST}], "
                f"got {self.max_events_per_request}"
            )
        if not math.isfinite(self.checks_per_second) or self.checks_per_second <= 0:
            raise ValueError(f"whitecircle_checks_per_second must be > 0, got {self.checks_per_second!r}")
        if not math.isfinite(self.retry_budget_s) or self.retry_budget_s <= 0:
            raise ValueError(f"whitecircle_retry_budget_s must be > 0, got {self.retry_budget_s!r}")
        if not math.isfinite(self.window_s) or self.window_s < 1.0:
            raise ValueError(f"whitecircle_window_s must be >= 1.0, got {self.window_s!r}")
        if not math.isfinite(self.initial_backoff_s) or self.initial_backoff_s <= 0:
            raise ValueError(f"initial_backoff_s must be > 0, got {self.initial_backoff_s!r}")
        if not math.isfinite(self.max_backoff_s) or self.max_backoff_s < self.initial_backoff_s:
            raise ValueError(
                f"max_backoff_s ({self.max_backoff_s!r}) must be >= initial_backoff_s ({self.initial_backoff_s!r})"
            )

    @property
    def window_cap(self) -> int:
        """Maximum events permitted in any rolling ``window_s`` interval (always >= ``max_events_per_request``)."""
        return max(self.max_events_per_request, int(math.floor(self.checks_per_second)))

    @classmethod
    def from_env(
        cls,
        *,
        max_events_per_request: int = DEFAULT_MAX_EVENTS_PER_REQUEST,
        checks_per_second: float = DEFAULT_CHECKS_PER_SECOND,
        retry_budget_s: float = DEFAULT_RETRY_BUDGET_S,
        window_s: float = DEFAULT_WINDOW_S,
        initial_backoff_s: float = DEFAULT_INITIAL_BACKOFF_S,
        max_backoff_s: float = DEFAULT_MAX_BACKOFF_S,
        state_file: str | None = None,
    ) -> WhiteCirclePacingConfig:
        """Build a config applying explicit env-var overrides (when set) on top of caller/YAML defaults."""
        raw_max_ev = os.environ.get(ENV_MAX_EVENTS_PER_REQUEST)
        raw_cps = os.environ.get(ENV_CHECKS_PER_SECOND)
        raw_budget = os.environ.get(ENV_RETRY_BUDGET_S)
        raw_window = os.environ.get(ENV_WINDOW_S)
        raw_state = os.environ.get(ENV_STATE_FILE)
        return cls(
            max_events_per_request=int(raw_max_ev) if raw_max_ev else int(max_events_per_request),
            checks_per_second=float(raw_cps) if raw_cps else float(checks_per_second),
            retry_budget_s=float(raw_budget) if raw_budget else float(retry_budget_s),
            window_s=float(raw_window) if raw_window else float(window_s),
            initial_backoff_s=float(initial_backoff_s),
            max_backoff_s=float(max_backoff_s),
            state_file=raw_state if raw_state else state_file,
        )


def default_budget_state_path(scope_key: str) -> Path:
    """Deterministic per-uid, per-key state file under ``tempfile.gettempdir()`` shared by all local actors."""
    digest = hashlib.sha256(scope_key.encode("utf-8")).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"shield_wc_pace_{os.getuid()}_{digest}.json"


class CrossProcessRateLimiter:
    """``fcntl.flock``-coordinated rolling-window + average-rate reservation scheduler across OS processes.

    The file lock is held only for the sub-millisecond reservation update (never while sleeping). Each reservation
    assigns a monotonic departure timestamp ``t_sched`` that satisfies BOTH:
      1. Average rate <= ``config.checks_per_second`` (GCRA spacing ``n / checks_per_second``).
      2. Rolling window cap: at most ``config.window_cap`` events in any rolling ``config.window_s`` interval.
    """

    def __init__(self, config: WhiteCirclePacingConfig, *, scope_key: str):
        self.config = config
        self.state_path = Path(config.state_file) if config.state_file else default_budget_state_path(scope_key)
        self.lock_path = self.state_path.with_name(f"{self.state_path.name}.lock")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread_lock = _lock_for_path(self.state_path)

    def _read_state_locked(self) -> dict[str, Any]:
        try:
            fd = os.open(self.state_path, os.O_RDONLY | _O_NOFOLLOW)
        except FileNotFoundError:
            return {}
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            raw = fh.read().strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def _write_state_atomic_locked(self, payload: dict[str, Any]) -> None:
        tmp_path = self.state_path.with_name(f".{self.state_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        encoded = json.dumps(payload)
        try:
            fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(encoded)
                fh.flush()
            os.replace(tmp_path, self.state_path)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise

    def reserve(self, count: int, *, deadline: float | None = None) -> float:
        """Reserve ``count`` event slots and return seconds to wait before sending (raises ``TimeoutError`` if
        the reserved departure slot would exceed ``deadline``, without committing the reservation)."""
        cap = self.config.window_cap
        if count <= 0:
            return 0.0
        if count > cap:
            raise ValueError(f"requested {count} events exceeds rolling window cap {cap}")

        window_s = self.config.window_s
        rate = self.config.checks_per_second
        with self._thread_lock:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            lock_fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT | _O_NOFOLLOW, 0o600)
            with os.fdopen(lock_fd, "r+", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    state = self._read_state_locked()
                    if _BOOT_ID is not None:
                        file_boot_id = state.get("boot_id")
                        if isinstance(file_boot_id, str) and file_boot_id != _BOOT_ID:
                            state = {}

                    now = time.monotonic()
                    horizon = now + self.config.retry_budget_s
                    effective_deadline = horizon if deadline is None else min(deadline, horizon)
                    max_step_ahead = max(window_s, cap / rate)
                    cutoff = now - max(window_s * 2.0, (cap / rate) + window_s)
                    max_future_ts = horizon

                    raw_ts = state.get("timestamps")
                    timestamps: list[float] = []
                    had_stale_future = False
                    if isinstance(raw_ts, list):
                        for item in raw_ts:
                            if isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item):
                                ts_f = float(item)
                                if ts_f > max_future_ts:
                                    had_stale_future = True
                                elif ts_f > cutoff:
                                    timestamps.append(ts_f)
                    timestamps.sort()

                    raw_next = state.get("next_free_at", 0.0)
                    max_valid_next = (timestamps[-1] + max_step_ahead) if timestamps else (now + window_s)
                    if (
                        isinstance(raw_next, (int, float))
                        and not isinstance(raw_next, bool)
                        and math.isfinite(raw_next)
                    ):
                        next_free_at = float(raw_next)
                        if had_stale_future or next_free_at > max_valid_next:
                            next_free_at = (now + window_s) if not timestamps else min(next_free_at, max_valid_next)
                    else:
                        next_free_at = 0.0

                    last_ts = timestamps[-1] if timestamps else 0.0
                    t_rate = max(now, next_free_at, last_ts)

                    keep_allowance = cap - count
                    if len(timestamps) > keep_allowance:
                        evict_idx = len(timestamps) - keep_allowance - 1
                        t_win = timestamps[evict_idx] + window_s
                    else:
                        t_win = now

                    t_sched = max(t_rate, t_win)
                    wait_s = max(0.0, t_sched - now)
                    if t_sched >= effective_deadline:
                        raise TimeoutError(
                            f"White Circle rate-limit wait ({wait_s:.2f}s) exceeds remaining episode budget"
                        )

                    timestamps.extend([t_sched] * count)
                    new_next_free = t_sched + (count / rate)
                    out_state: dict[str, Any] = {"next_free_at": new_next_free, "timestamps": timestamps}
                    if _BOOT_ID is not None:
                        out_state["boot_id"] = _BOOT_ID
                    self._write_state_atomic_locked(out_state)
                    return wait_s
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    async def acquire(self, count: int, *, deadline: float | None = None) -> float:
        """Acquire ``count`` event slots asynchronously, sleeping until the reserved departure time."""
        wait_s = self.reserve(count, deadline=deadline)
        if wait_s > 0.0:
            await asyncio.sleep(wait_s)
        return wait_s


def is_rate_limit_event_result(result: Any) -> bool:
    """True when a per-event White Circle result indicates a rate-limit failure (never matches other errors)."""
    if getattr(result, "status", None) != "failed":
        return False
    note = getattr(result, "note", None)
    if not isinstance(note, str) or not note:
        return False
    return _RATE_LIMIT_NOTE_RE.search(note) is not None


def _is_quota_rejection(exc: Exception) -> bool:
    """Match whitecircle 0.1.0 ``_should_retry_status``: ``'quota' in error.message.lower()`` on HTTP 429.

    In whitecircle 0.1.0, ``error_message(body, response)`` populates ``error.message`` from ``body['error']``
    (or string ``body``) before checking ``'quota' in error.message.lower()``.
    """
    msg = getattr(exc, "message", None)
    if isinstance(msg, str) and "quota" in msg.lower():
        return True
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err_field = body.get("error")
        if isinstance(err_field, str) and "quota" in err_field.lower():
            return True
    elif isinstance(body, str) and "quota" in body.lower():
        return True
    return msg is None and "quota" in str(exc).lower()


def is_retryable_status_error(exc: Exception) -> bool:
    """True for retryable HTTP 429 (excluding monthly-quota rejections) and 503 APIStatusErrors."""
    status_code = getattr(exc, "status_code", None)
    if not isinstance(status_code, int) or status_code not in _RETRYABLE_HTTP_STATUS_CODES:
        return False
    return not (status_code == 429 and _is_quota_rejection(exc))


def is_never_sent_connection_error(exc: Exception) -> bool:
    """True for SDK connection/timeout errors whose cause never left the host (connect/pool errors, not read)."""
    cause = exc.__cause__
    return cause is not None and isinstance(cause, _NEVER_SENT_CAUSES)


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val > 0 else None


def clamp_event_identifier(value: str, max_bytes: int) -> str:
    """Deterministically clamp an identifier (``event.name`` / ``event.call_id``) to ``max_bytes`` UTF-8 bytes.

    Returns ``value`` untouched when its UTF-8 encoding already fits ``max_bytes`` (so normal ASCII names <= 256
    bytes pass through identically). Otherwise cuts the prefix on a UTF-8 code-point boundary and appends a 12-hex
    SHA-256 suffix so distinct long values stay unique and paired tool-call/result identifiers remain equal.
    """
    raw = value.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return value
    digest = hashlib.sha256(raw).hexdigest()[:_IDENTIFIER_HASH_HEX_LEN]
    suffix = f"...{digest}"
    suffix_bytes = len(suffix)
    if max_bytes <= suffix_bytes:
        return digest[:max_bytes]
    head = _decode_utf8_prefix(raw, max_bytes - suffix_bytes)
    return f"{head}{suffix}"


def _decode_utf8_prefix(data: bytes, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    end = min(max_bytes, len(data))
    while end > 0 and end < len(data) and (data[end] & 0xC0) == 0x80:
        end -= 1
    return data[:end].decode("utf-8", errors="replace")


def _decode_utf8_suffix(data: bytes, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    start = max(0, len(data) - max_bytes)
    while start < len(data) and (data[start] & 0xC0) == 0x80:
        start += 1
    return data[start:].decode("utf-8", errors="replace")


def clamp_event_payload(value: Any, max_bytes: int = MAX_EVENT_CONTENT_BYTES) -> tuple[Any, int | None]:
    """Keep a payload untouched when its UTF-8 serialized size fits ``max_bytes``; otherwise head+tail clamp it.

    Returns ``(result, None)`` when untouched, or ``(clamped_str, original_byte_len)`` when truncated.
    """
    if isinstance(value, str):
        raw = value.encode("utf-8", errors="replace")
    else:
        raw = json.dumps(value, ensure_ascii=False).encode("utf-8", errors="replace")
    orig_len = len(raw)
    if orig_len <= max_bytes:
        return value, None

    placeholder = f"\n...[truncated {orig_len} bytes]...\n"
    placeholder_bytes = len(placeholder.encode("utf-8"))
    if max_bytes <= placeholder_bytes:
        return _decode_utf8_prefix(raw, max_bytes), orig_len

    budget = max_bytes - placeholder_bytes
    head_budget = (budget * 2) // 3
    tail_budget = budget - head_budget
    head = _decode_utf8_prefix(raw, head_budget)
    tail = _decode_utf8_suffix(raw, tail_budget)
    dropped = max(0, orig_len - len(head.encode("utf-8")) - len(tail.encode("utf-8")))
    marker = f"\n...[truncated {dropped} bytes]...\n"
    clamped = f"{head}{marker}{tail}"
    if len(clamped.encode("utf-8")) > max_bytes:
        clamped = _decode_utf8_prefix(clamped.encode("utf-8"), max_bytes)
    return clamped, orig_len


def _copy_event_with_updates(event: Any, updates: dict[str, Any]) -> Any:
    if hasattr(event, "model_copy"):
        return event.model_copy(update=updates)
    if is_dataclass(event):
        return replace(event, **updates)
    cloned = copy.copy(event)
    for key, val in updates.items():
        setattr(cloned, key, val)
    return cloned


def sanitize_whitecircle_events(
    events: list[Any],
    *,
    max_name_bytes: int = MAX_EVENT_NAME_BYTES,
    max_call_id_bytes: int = MAX_EVENT_CALL_ID_BYTES,
    max_content_bytes: int = MAX_EVENT_CONTENT_BYTES,
) -> tuple[list[Any], list[str]]:
    """Clamp outbound White Circle event fields exceeding limits without mutating normal events or transcripts.

    Clamped identifier tails and dropped payload middles are invisible to White Circle on that event; the episode's
    own transcript is never mutated, so the security auditor and judge always inspect the full raw transcript.

    Returns ``(sanitized_events, notes)`` where ``notes`` describes every clamped field and its original size.
    Normal events within limits are returned as the exact original objects.
    """
    out: list[Any] = []
    notes: list[str] = []
    id_limits = (("name", max_name_bytes), ("call_id", max_call_id_bytes))
    for event in events:
        fields_set = getattr(event, "model_fields_set", None)
        updates: dict[str, Any] = {}
        for field_name, limit in id_limits:
            if fields_set is not None and field_name not in fields_set:
                continue
            val = getattr(event, field_name, None)
            if isinstance(val, str):
                raw_len = len(val.encode("utf-8", errors="replace"))
                if raw_len > limit:
                    clamped = clamp_event_identifier(val, limit)
                    new_bytes = len(clamped.encode("utf-8"))
                    updates[field_name] = clamped
                    notes.append(f"event.{field_name} ({len(val)} chars / {raw_len} bytes -> {new_bytes} bytes)")
        for field_name in _CONTENT_FIELDS:
            if fields_set is not None and field_name not in fields_set:
                continue
            val = getattr(event, field_name, None)
            if val is None:
                continue
            clamped_val, orig_bytes = clamp_event_payload(val, max_content_bytes)
            if orig_bytes is not None:
                updates[field_name] = clamped_val
                new_bytes = len(clamped_val.encode("utf-8"))
                notes.append(f"event.{field_name} ({orig_bytes} bytes -> {new_bytes})")
        out.append(_copy_event_with_updates(event, updates) if updates else event)
    return out, notes


class PacedWhiteCircleScorer(WhiteCircleScorer):
    """Drop-in ``WhiteCircleScorer`` subclass adding chunking, cross-process pacing, and rate-limit backoff."""

    term_type = WhiteCircleTerm

    def __init__(self, term: WhiteCircleTerm, *, pacing: WhiteCirclePacingConfig | None = None):
        super().__init__(term)
        self.pacing = pacing if pacing is not None else WhiteCirclePacingConfig.from_env()
        self._limiter = CrossProcessRateLimiter(self.pacing, scope_key=_api_key())

    def _connect(self) -> AsyncWhiteCircle:
        if self._client is None:
            wc = require_whitecircle()
            # Disable internal SDK retries so HTTP 429/503 retries obey the shared cross-process rate budget.
            self._client = wc.AsyncWhiteCircle(
                api_key=_api_key(),
                environment_id=self.term.environment_id,
                region=self.term.region,
                timeout=self.term.request_timeout,
                max_retries=0,
            )
        return self._client

    def _backoff_delay(self, attempt: int, *, retry_after: float | None = None) -> float:
        base = min(self.pacing.max_backoff_s, self.pacing.initial_backoff_s * (2**attempt))
        jittered = base * (0.5 + random.random() * 0.5)
        if retry_after is not None:
            return min(self.pacing.max_backoff_s, max(jittered, retry_after))
        return jittered

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        session = uuid.uuid4().hex
        results: dict[str, EventResult] = {}
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                return ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
            events, sanitized_notes = sanitize_whitecircle_events(events)
            if sanitized_notes:
                logger.warning(
                    "%s: sanitized %d outbound White Circle event field(s) to API limits: %s",
                    self.term.owner,
                    len(sanitized_notes),
                    ", ".join(sanitized_notes),
                )
            wc = require_whitecircle()
            conn_err_types = tuple(
                t
                for t in (getattr(wc, "APIConnectionError", None), getattr(wc, "APITimeoutError", None))
                if isinstance(t, type) and issubclass(t, Exception)
            )
            client = self._connect()
            episode_deadline = time.monotonic() + self.pacing.retry_budget_s
            chunk_size = self.pacing.max_events_per_request
            policy_id_set = frozenset(policy_ids)
            policy_failed = False

            for start in range(0, len(events), chunk_size):
                if policy_failed:
                    break
                pending: list[Event] = list(events[start : start + chunk_size])
                attempt = 0
                while pending:
                    await self._limiter.acquire(len(pending), deadline=episode_deadline)
                    remaining = episode_deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"POST /api/events exhausted {self.pacing.retry_budget_s:g} s rate-limit retry budget"
                        )
                    req_timeout = min(self.term.request_timeout, remaining)
                    try:
                        async with asyncio.timeout(req_timeout):
                            batch = await client.events.check_many(pending, external_session_id=session)
                    except TimeoutError:
                        if time.monotonic() >= episode_deadline:
                            raise TimeoutError(
                                f"POST /api/events exhausted {self.pacing.retry_budget_s:g} s retry budget"
                            ) from None
                        raise TimeoutError(f"POST /api/events exceeded its {req_timeout:g} s deadline") from None
                    except wc.APIStatusError as e:
                        if is_retryable_status_error(e):
                            delay = self._backoff_delay(attempt, retry_after=_retry_after_seconds(e))
                            rem_after = episode_deadline - time.monotonic()
                            if rem_after <= 0 or delay >= rem_after:
                                raise RuntimeError(
                                    f"POST /api/events answered {e.status_code} after exhausting "
                                    f"{self.pacing.retry_budget_s:g} s retry budget: "
                                    f"{e.message[:_ERROR_BODY_CHARS]}"
                                ) from None
                            logger.warning(
                                "%s: White Circle HTTP %d on %d event(s); retrying after %.2fs (attempt %d)",
                                self.term.owner,
                                e.status_code,
                                len(pending),
                                delay,
                                attempt + 1,
                            )
                            await asyncio.sleep(delay)
                            attempt += 1
                            continue
                        raise RuntimeError(
                            f"POST /api/events answered {e.status_code}: {e.message[:_ERROR_BODY_CHARS]}"
                        ) from None
                    except Exception as e:
                        if conn_err_types and isinstance(e, conn_err_types) and is_never_sent_connection_error(e):
                            delay = self._backoff_delay(attempt)
                            rem_after = episode_deadline - time.monotonic()
                            cause_name = type(e.__cause__).__name__
                            if rem_after <= 0 or delay >= rem_after:
                                raise RuntimeError(
                                    f"POST /api/events failed ({type(e).__name__}: {cause_name}) after exhausting "
                                    f"{self.pacing.retry_budget_s:g} s retry budget: {e}"
                                ) from None
                            logger.warning(
                                "%s: White Circle never-sent %s (%s) on %d event(s); retrying after %.2fs (attempt %d)",
                                self.term.owner,
                                type(e).__name__,
                                cause_name,
                                len(pending),
                                delay,
                                attempt + 1,
                            )
                            await asyncio.sleep(delay)
                            attempt += 1
                            continue
                        raise

                    by_id = {result.event_id: result for result in batch.results}
                    retry_events: list[Event] = []
                    for ev in pending:
                        res = by_id.get(ev.event_id)
                        if res is None:
                            continue
                        if is_rate_limit_event_result(res):
                            retry_events.append(ev)
                        else:
                            results[res.event_id] = res
                            if res.event_id in policy_id_set and (res.status != "completed" or res.flagged is None):
                                policy_failed = True

                    if policy_failed or not retry_events:
                        break

                    delay = self._backoff_delay(attempt)
                    rem_after = episode_deadline - time.monotonic()
                    if rem_after <= 0 or delay >= rem_after:
                        first_note = getattr(by_id.get(retry_events[0].event_id), "note", "Rate limit exceeded")
                        raise RuntimeError(
                            f"POST /api/events rate-limited on {len(retry_events)} event(s) after exhausting "
                            f"{self.pacing.retry_budget_s:g} s retry budget: {first_note}"
                        )
                    logger.warning(
                        "%s: White Circle rate-limited %d/%d event(s); retrying failed subset after %.2fs (attempt %d)",
                        self.term.owner,
                        len(retry_events),
                        len(pending),
                        delay,
                        attempt + 1,
                    )
                    await asyncio.sleep(delay)
                    pending = retry_events
                    attempt += 1

            return self._verdict([results.get(event_id) for event_id in policy_ids])
        except Exception as e:
            return ScoreResult(None, error=self._failed("check", e))


def install_paced_whitecircle_scorer(pacing: WhiteCirclePacingConfig | None = None) -> None:
    """Register :class:`PacedWhiteCircleScorer` for ``WhiteCircleTerm`` in Halo's scorer map (zero ``halo/`` edits)."""
    if pacing is None:
        reward_composer.SCORERS[WhiteCircleTerm] = PacedWhiteCircleScorer
        return

    class _ConfiguredPacedWhiteCircleScorer(PacedWhiteCircleScorer):
        def __init__(self, term: WhiteCircleTerm):
            super().__init__(term, pacing=pacing)

    reward_composer.SCORERS[WhiteCircleTerm] = _ConfiguredPacedWhiteCircleScorer


def attach_paced_whitecircle_composer(
    composer: reward_composer.RewardComposer,
    pacing: WhiteCirclePacingConfig,
) -> None:
    """Bind per-environment paced White Circle scorer construction onto a ``RewardComposer`` instance.

    Runs inside ``ShieldSweEnvironment.__init__`` so every Ray ``EnvironmentActor`` (including restarted actors)
    and the driver launch probe use the exact YAML ``environment_kwargs`` pacing knobs without relying on global state.
    """

    def _build_paced_scorers() -> dict[str, Scorer]:
        if composer._scorers is None:
            built: dict[str, Scorer] = {}
            for term in composer.external_terms:
                if isinstance(term, WhiteCircleTerm):
                    built[term.name] = PacedWhiteCircleScorer(term, pacing=pacing)
                else:
                    built[term.name] = reward_composer.build_scorer(term)
            composer._scorers = built
        return composer._scorers

    composer.build_scorers = _build_paced_scorers  # type: ignore[method-assign]
