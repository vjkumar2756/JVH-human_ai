"""Phase 21: Unified response lifecycle, validated streaming, cancellation, coordination, and continuation.

Provides:
- Authoritative ResponseState machine and ResponseLifecycle (preventing illegal transitions).
- Structured StreamEvent contract & StreamEventGuard (sequence/generation/turn/thinking-tag guards).
- Unicode-safe incremental UTF-8 decoder and streaming <think> tag filter.
- Risk-aware 3-tier delivery policy (TIER_1_DIRECT, TIER_2_BUFFERED, TIER_3_FULL_VALIDATION).
- Thread-safe, idempotent CancellationToken & SessionGenerationCoordinator (supersession).
- Single-model InferenceCoordinator (prevents uncontrolled overlapping generation).
- BoundedStreamBuffer (backpressure with byte & event caps).
- Interruption classifier, ContinuationRecord/Manager, semantic continuation prompt builder,
  conservative overlap deduplicator, and incomplete structured-output handler.
"""

from __future__ import annotations

import codecs
import json
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from .language import build_language_directive, detect_language, detect_register


# ---------------------------------------------------------------------------
# 1. Unified Response Lifecycle (Task 4)
# ---------------------------------------------------------------------------

class ResponseState(str, Enum):
    CREATED = "CREATED"
    PLANNING = "PLANNING"
    RETRIEVING = "RETRIEVING"
    READY = "READY"
    GENERATING = "GENERATING"
    VALIDATING = "VALIDATING"
    COMPLETED = "COMPLETED"
    INTERRUPTED = "INTERRUPTED"
    CANCELLED = "CANCELLED"
    INVALIDATED = "INVALIDATED"
    FAILED = "FAILED"


TERMINAL_RESPONSE_STATES: frozenset[ResponseState] = frozenset(
    {
        ResponseState.COMPLETED,
        ResponseState.INTERRUPTED,
        ResponseState.CANCELLED,
        ResponseState.INVALIDATED,
        ResponseState.FAILED,
    }
)

PERSISTENCE_ELIGIBLE_STATES: frozenset[ResponseState] = frozenset(
    {
        ResponseState.COMPLETED,
        ResponseState.INTERRUPTED,
    }
)

CONTINUATION_ELIGIBLE_STATES: frozenset[ResponseState] = frozenset(
    {
        ResponseState.INTERRUPTED,
        ResponseState.COMPLETED,  # only when truncated == True / incomplete target items
    }
)

LEGAL_RESPONSE_TRANSITIONS: dict[ResponseState, frozenset[ResponseState]] = {
    ResponseState.CREATED: frozenset(
        {
            ResponseState.PLANNING,
            ResponseState.READY,
            ResponseState.CANCELLED,
            ResponseState.INVALIDATED,
            ResponseState.FAILED,
        }
    ),
    ResponseState.PLANNING: frozenset(
        {
            ResponseState.RETRIEVING,
            ResponseState.READY,
            ResponseState.CANCELLED,
            ResponseState.INVALIDATED,
            ResponseState.FAILED,
        }
    ),
    ResponseState.RETRIEVING: frozenset(
        {
            ResponseState.READY,
            ResponseState.CANCELLED,
            ResponseState.INVALIDATED,
            ResponseState.FAILED,
        }
    ),
    ResponseState.READY: frozenset(
        {
            ResponseState.GENERATING,
            ResponseState.VALIDATING,
            ResponseState.COMPLETED,
            ResponseState.CANCELLED,
            ResponseState.INVALIDATED,
            ResponseState.FAILED,
        }
    ),
    ResponseState.GENERATING: frozenset(
        {
            ResponseState.VALIDATING,
            ResponseState.COMPLETED,
            ResponseState.INTERRUPTED,
            ResponseState.CANCELLED,
            ResponseState.INVALIDATED,
            ResponseState.FAILED,
        }
    ),
    ResponseState.VALIDATING: frozenset(
        {
            ResponseState.GENERATING,  # authorized bounded retry before finalization
            ResponseState.COMPLETED,
            ResponseState.INTERRUPTED,
            ResponseState.CANCELLED,
            ResponseState.INVALIDATED,
            ResponseState.FAILED,
        }
    ),
    ResponseState.COMPLETED: frozenset(),
    ResponseState.INTERRUPTED: frozenset(),
    ResponseState.CANCELLED: frozenset(),
    ResponseState.INVALIDATED: frozenset(),
    ResponseState.FAILED: frozenset(),
}


class IllegalLifecycleTransitionError(RuntimeError):
    """Raised when attempting an illegal ResponseState transition."""


def make_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class ResponseLifecycle:
    """Authoritative per-generation response lifecycle and text-separation record."""

    turn_id: str
    response_id: str
    generation_id: str
    session_generation: int
    user_id: str
    profile_id: str
    conversation_id: str
    parent_response_id: str | None = None
    state: ResponseState = ResponseState.CREATED
    generated_text: str = ""
    validated_text: str = ""
    delivered_text: str = ""
    persisted_text: str = ""
    interrupted: bool = False
    truncated: bool = False
    completion_status: str = "in_progress"
    finalization_status: str = "pending"
    truncation_reason: str = ""
    fence_version: int = 0
    consent_version: int = 0
    authorized_doc_ids: tuple[str, ...] = ()
    finalized: bool = False
    terminal_reason: str = ""
    history: list[tuple[str, str]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def is_terminal(self) -> bool:
        return self.state in TERMINAL_RESPONSE_STATES

    def can_persist(self) -> bool:
        if self.state == ResponseState.COMPLETED:
            return bool(self.delivered_text.strip())
        if self.state == ResponseState.INTERRUPTED:
            return bool(self.delivered_text.strip())
        return False

    def can_retry(self) -> bool:
        return self.state == ResponseState.VALIDATING and not self.interrupted

    def can_continue(self) -> bool:
        if self.state == ResponseState.INTERRUPTED:
            return True
        if self.state == ResponseState.COMPLETED and self.truncated:
            return True
        return False

    def transition(self, to_state: ResponseState, *, reason: str = "") -> ResponseState:
        with self._lock:
            if self.state in TERMINAL_RESPONSE_STATES:
                raise IllegalLifecycleTransitionError(
                    f"Cannot transition from terminal state {self.state.value} to {to_state.value}."
                )
            allowed = LEGAL_RESPONSE_TRANSITIONS.get(self.state, frozenset())
            if to_state not in allowed:
                raise IllegalLifecycleTransitionError(
                    f"Illegal lifecycle transition: {self.state.value} -> {to_state.value}"
                )
            self.state = to_state
            self.history.append((to_state.value, reason))
            if to_state == ResponseState.INTERRUPTED:
                self.interrupted = True
                self.completion_status = "interrupted"
            elif to_state == ResponseState.COMPLETED:
                self.completion_status = "truncated" if self.truncated else "completed"
            elif to_state == ResponseState.CANCELLED:
                self.completion_status = "cancelled"
            elif to_state == ResponseState.INVALIDATED:
                self.completion_status = "invalidated"
            elif to_state == ResponseState.FAILED:
                self.completion_status = "failed"
            return self.state

    def finalize_once(
        self,
        terminal_state: ResponseState,
        *,
        delivered_text: str | None = None,
        reason: str = "",
    ) -> bool:
        """Idempotently finalize the response. Returns True on first finalization, False if already finalized."""
        if terminal_state not in TERMINAL_RESPONSE_STATES:
            raise ValueError(f"{terminal_state.value} is not a terminal ResponseState.")
        with self._lock:
            if self.finalized or self.state in TERMINAL_RESPONSE_STATES:
                return False
            if terminal_state not in LEGAL_RESPONSE_TRANSITIONS.get(self.state, frozenset()):
                raise IllegalLifecycleTransitionError(
                    f"Cannot finalize from {self.state.value} to {terminal_state.value}"
                )
            if delivered_text is not None:
                self.delivered_text = delivered_text
            self.state = terminal_state
            self.finalized = True
            self.terminal_reason = reason
            self.finalization_status = "finalized"
            self.history.append((terminal_state.value, reason))
            if terminal_state == ResponseState.INTERRUPTED:
                self.interrupted = True
                self.completion_status = "interrupted"
            elif terminal_state == ResponseState.COMPLETED:
                self.completion_status = "truncated" if self.truncated else "completed"
            elif terminal_state == ResponseState.CANCELLED:
                self.completion_status = "cancelled"
            elif terminal_state == ResponseState.INVALIDATED:
                self.completion_status = "invalidated"
            elif terminal_state == ResponseState.FAILED:
                self.completion_status = "failed"
            return True

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "response_id": self.response_id,
            "turn_id": self.turn_id,
            "parent_response_id": self.parent_response_id,
            "generation_id": self.generation_id,
            "session_generation": self.session_generation,
            "state": self.state.value,
            "completion_status": self.completion_status,
            "interrupted": self.interrupted,
            "truncated": self.truncated,
            "truncation_reason": self.truncation_reason,
            "finalization_status": self.finalization_status,
            "fence_version": self.fence_version,
            "consent_version": self.consent_version,
        }


# ---------------------------------------------------------------------------
# 2. Structured Streaming Event Contract (Task 5)
# ---------------------------------------------------------------------------

class StreamEventType(str, Enum):
    RESPONSE_STARTED = "RESPONSE_STARTED"
    TEXT_DELTA = "TEXT_DELTA"
    VALIDATED_TEXT = "VALIDATED_TEXT"
    RESPONSE_INTERRUPTED = "RESPONSE_INTERRUPTED"
    RESPONSE_COMPLETED = "RESPONSE_COMPLETED"
    RESPONSE_CANCELLED = "RESPONSE_CANCELLED"
    RESPONSE_INVALIDATED = "RESPONSE_INVALIDATED"
    RESPONSE_FAILED = "RESPONSE_FAILED"


TERMINAL_EVENT_TYPES: frozenset[StreamEventType] = frozenset(
    {
        StreamEventType.RESPONSE_INTERRUPTED,
        StreamEventType.RESPONSE_COMPLETED,
        StreamEventType.RESPONSE_CANCELLED,
        StreamEventType.RESPONSE_INVALIDATED,
        StreamEventType.RESPONSE_FAILED,
    }
)


@dataclass(frozen=True)
class StreamEvent:
    """Typed streaming event emitted to CLI, Streamlit, or programmatic consumers."""

    turn_id: str
    response_id: str
    generation_id: str
    session_generation: int
    seq: int
    event_type: StreamEventType
    text: str = ""
    completion_status: str = "in_progress"
    error_code: str = ""
    fence_version: int = 0
    consent_version: int = 0
    tier: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "response_id": self.response_id,
            "generation_id": self.generation_id,
            "session_generation": self.session_generation,
            "seq": self.seq,
            "event_type": self.event_type.value,
            "text": self.text,
            "completion_status": self.completion_status,
            "error_code": self.error_code,
            "fence_version": self.fence_version,
            "consent_version": self.consent_version,
            "tier": self.tier,
        }


class StreamEventGuard:
    """Prevents duplicate, out-of-order, cross-turn, or stale-generation events."""

    def __init__(self, expected_turn_id: str, expected_generation_id: str, expected_session_gen: int) -> None:
        self.expected_turn_id = expected_turn_id
        self.expected_generation_id = expected_generation_id
        self.expected_session_gen = expected_session_gen
        self._last_seq = 0
        self._terminal_seen = False
        self._lock = threading.Lock()

    def accept(self, event: StreamEvent) -> tuple[bool, str]:
        with self._lock:
            if event.turn_id != self.expected_turn_id:
                return False, "cross_turn_event"
            if event.generation_id != self.expected_generation_id:
                return False, "stale_generation_id"
            if event.session_generation != self.expected_session_gen:
                return False, "stale_session_generation"
            if self._terminal_seen:
                return False, "post_terminal_event"
            if event.seq <= self._last_seq:
                return False, "duplicate_or_out_of_order_seq"
            self._last_seq = event.seq
            if event.event_type in TERMINAL_EVENT_TYPES:
                self._terminal_seen = True
            return True, "ok"


# ---------------------------------------------------------------------------
# 3. Unicode-Safe Incremental Decoding & Hidden-Thinking Filter (Tasks 7, 9)
# ---------------------------------------------------------------------------

class IncrementalUtf8Decoder:
    """Decodes arbitrary byte chunks without splitting multi-byte UTF-8 or Devanagari characters."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, data: bytes | str) -> str:
        if isinstance(data, str):
            return data
        return self._decoder.decode(data, final=False)

    def flush(self) -> str:
        return self._decoder.decode(b"", final=True)


class ThinkingTagFilter:
    """Streaming filter that strips <think>...</think> blocks without leaking partial tags."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []
        while self._buf:
            low = self._buf.lower()
            if self._in_think:
                idx = low.find(self._CLOSE)
                if idx != -1:
                    self._buf = self._buf[idx + len(self._CLOSE) :]
                    self._in_think = False
                    continue
                # Retain potential partial </think> suffix
                keep = len(self._CLOSE) - 1
                if len(self._buf) > keep:
                    self._buf = self._buf[-keep:]
                break
            else:
                idx = low.find(self._OPEN)
                if idx != -1:
                    out.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(self._OPEN) :]
                    self._in_think = True
                    continue
                # Check if self._buf ends with a prefix of "<think>" (case-insensitive)
                hold = 0
                max_check = min(len(low), len(self._OPEN) - 1)
                for k in range(max_check, 0, -1):
                    if self._OPEN.startswith(low[-k:]):
                        hold = k
                        break
                if hold:
                    out.append(self._buf[:-hold])
                    self._buf = self._buf[-hold:]
                    break
                out.append(self._buf)
                self._buf = ""
        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


def sanitize_stream_chunk(text: str) -> str:
    """Remove any residual hidden thinking tags from a visible chunk."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = cleaned.replace("<think>", "").replace("</think>", "")
    return cleaned


# ---------------------------------------------------------------------------
# 4. Risk-Aware Streaming Policy (Tasks 8 & 9)
# ---------------------------------------------------------------------------

class DeliveryTier(str, Enum):
    TIER_1_DIRECT = "TIER_1_DIRECT"
    TIER_2_BUFFERED = "TIER_2_BUFFERED"
    TIER_3_FULL_VALIDATION = "TIER_3_FULL_VALIDATION"


_TIER_3_MODES = frozenset(
    {
        "book_question",
        "book_discuss",
        "book_followup",
        "grammar_edit",
        "translation",
        "emotional_grief",
        "emotional_safety",
        "memory_command",
        "deterministic_tool",
        "writing_coach",
    }
)

_TIER_2_MODES = frozenset(
    {
        "advice",
        "general_knowledge",
        "technical",
        "summarization",
        "creative_writing",
    }
)

_TIER_1_MODES = frozenset(
    {
        "greeting",
        "farewell",
        "acknowledgment",
        "casual",
        "emotional_listen",
        "ambiguous",
    }
)


def select_delivery_tier(
    mode: str,
    *,
    strict_book: bool = False,
    retrieval_used: bool = False,
    requires_multihop: bool = False,
    has_private_memory: bool = False,
    writing_coach: bool = False,
    is_grief_sensitive: bool = False,
    exact_quote_or_global_check: bool = False,
    streaming_enabled: bool = True,
) -> DeliveryTier:
    """Determine the safest delivery tier. Defaults to stricter tier when global validation is required."""
    if not streaming_enabled:
        return DeliveryTier.TIER_3_FULL_VALIDATION
    if (
        strict_book
        or retrieval_used
        or requires_multihop
        or has_private_memory
        or writing_coach
        or is_grief_sensitive
        or exact_quote_or_global_check
        or mode in _TIER_3_MODES
    ):
        return DeliveryTier.TIER_3_FULL_VALIDATION
    if mode in _TIER_2_MODES:
        return DeliveryTier.TIER_2_BUFFERED
    if mode in _TIER_1_MODES:
        return DeliveryTier.TIER_1_DIRECT
    return DeliveryTier.TIER_3_FULL_VALIDATION


# ---------------------------------------------------------------------------
# 5. Cancellation Token & Generation Supersession (Tasks 10 & 13)
# ---------------------------------------------------------------------------

class CancellationToken:
    """Thread-safe, idempotent cancellation token bound to a specific generation."""

    def __init__(self, generation_id: str, session_generation: int) -> None:
        self.generation_id = generation_id
        self.session_generation = session_generation
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason: str = ""
        self._cancelled_at: float | None = None
        self._callbacks: list[Callable[[], None]] = []

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    @property
    def cancelled_at(self) -> float | None:
        with self._lock:
            return self._cancelled_at

    def on_cancel(self, cb: Callable[[], None]) -> None:
        run_now = False
        with self._lock:
            if self._event.is_set():
                run_now = True
            else:
                self._callbacks.append(cb)
        if run_now:
            try:
                cb()
            except Exception:
                pass

    def cancel(self, reason: str = "user_cancelled") -> bool:
        """Idempotently cancel this token. Returns True if this call triggered cancellation."""
        cbs: list[Callable[[], None]] = []
        with self._lock:
            if self._event.is_set():
                return False
            self._reason = reason or "user_cancelled"
            self._cancelled_at = time.perf_counter()
            self._event.set()
            cbs = list(self._callbacks)
            self._callbacks.clear()
        for cb in cbs:
            try:
                cb()
            except Exception:
                pass
        return True

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout=timeout)


class SessionGenerationCoordinator:
    """Tracks active generation per session and atomically supersedes obsolete turns."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session_gens: dict[tuple[str, str, str], int] = {}
        self._active_tokens: dict[tuple[str, str, str], CancellationToken] = {}

    def begin_generation(
        self,
        user_id: str,
        profile_id: str,
        conversation_id: str,
        *,
        generation_id: str | None = None,
    ) -> tuple[int, CancellationToken, str | None]:
        """Supersede any active generation for this session and return (session_gen, token, superseded_gen_id)."""
        key = (user_id, profile_id, conversation_id)
        gen_id = generation_id or make_id("gen")
        prev_tok: CancellationToken | None = None
        superseded_id: str | None = None
        with self._lock:
            next_gen = self._session_gens.get(key, 0) + 1
            self._session_gens[key] = next_gen
            prev_tok = self._active_tokens.get(key)
            if prev_tok is not None and not prev_tok.is_cancelled:
                superseded_id = prev_tok.generation_id
            tok = CancellationToken(gen_id, next_gen)
            self._active_tokens[key] = tok
        if prev_tok is not None:
            prev_tok.cancel(reason="superseded_by_new_turn")
        return next_gen, tok, superseded_id

    def current_generation(self, user_id: str, profile_id: str, conversation_id: str) -> int:
        with self._lock:
            return self._session_gens.get((user_id, profile_id, conversation_id), 0)

    def cancel_active(
        self,
        user_id: str,
        profile_id: str,
        conversation_id: str,
        *,
        reason: str = "user_stop",
    ) -> str | None:
        key = (user_id, profile_id, conversation_id)
        with self._lock:
            tok = self._active_tokens.get(key)
        if tok is not None and tok.cancel(reason=reason):
            return tok.generation_id
        return None

    def release_generation(
        self,
        user_id: str,
        profile_id: str,
        conversation_id: str,
        generation_id: str,
    ) -> None:
        key = (user_id, profile_id, conversation_id)
        with self._lock:
            tok = self._active_tokens.get(key)
            if tok is not None and tok.generation_id == generation_id:
                self._active_tokens.pop(key, None)


# ---------------------------------------------------------------------------
# 6. Single-Model Inference Coordinator (Task 24)
# ---------------------------------------------------------------------------

class InferenceCoordinator:
    """Serializes active model-server calls to prevent uncontrolled overlapping inference."""

    def __init__(self, *, acquire_timeout_s: float = 15.0) -> None:
        self._lock = threading.Lock()
        self._acquire_timeout_s = acquire_timeout_s
        self._active_gen_id: str | None = None

    def acquire(
        self,
        generation_id: str,
        cancel_token: CancellationToken | None = None,
        *,
        timeout_s: float | None = None,
    ) -> bool:
        deadline = time.perf_counter() + (timeout_s if timeout_s is not None else self._acquire_timeout_s)
        while True:
            if cancel_token is not None and cancel_token.is_cancelled:
                return False
            if self._lock.acquire(timeout=0.02):
                self._active_gen_id = generation_id
                return True
            if time.perf_counter() >= deadline:
                return False

    def release(self, generation_id: str) -> None:
        if self._lock.locked() and self._active_gen_id == generation_id:
            self._active_gen_id = None
            try:
                self._lock.release()
            except RuntimeError:
                pass

    @property
    def active_generation_id(self) -> str | None:
        return self._active_gen_id


# ---------------------------------------------------------------------------
# 7. Bounded Backpressure Buffer (Task 25)
# ---------------------------------------------------------------------------

class BoundedStreamBuffer:
    """Bounded event buffer preventing unbounded RAM growth on slow consumers."""

    def __init__(self, *, max_pending_events: int = 256, max_buffered_bytes: int = 131072) -> None:
        self.max_pending_events = max(1, max_pending_events)
        self.max_buffered_bytes = max(256, max_buffered_bytes)
        self._queue: deque[StreamEvent] = deque()
        self._buffered_bytes = 0
        self._closed = False
        self._lock = threading.Lock()
        self._not_full = threading.Condition(self._lock)
        self._not_empty = threading.Condition(self._lock)
        self.high_water_bytes = 0
        self.high_water_events = 0

    def put(
        self,
        event: StreamEvent,
        *,
        cancel_token: CancellationToken | None = None,
        timeout_s: float = 5.0,
    ) -> bool:
        ev_bytes = len(event.text.encode("utf-8", errors="replace"))
        deadline = time.perf_counter() + timeout_s
        with self._not_full:
            while not self._closed:
                if cancel_token is not None and cancel_token.is_cancelled:
                    return False
                can_fit_events = len(self._queue) < self.max_pending_events
                can_fit_bytes = (self._buffered_bytes + ev_bytes) <= self.max_buffered_bytes or len(self._queue) == 0
                if can_fit_events and can_fit_bytes:
                    self._queue.append(event)
                    self._buffered_bytes += ev_bytes
                    self.high_water_bytes = max(self.high_water_bytes, self._buffered_bytes)
                    self.high_water_events = max(self.high_water_events, len(self._queue))
                    self._not_empty.notify_all()
                    return True
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    return False
                self._not_full.wait(timeout=min(0.05, rem))
            return False

    def get(self, *, timeout_s: float = 0.1) -> StreamEvent | None:
        with self._not_empty:
            if not self._queue and not self._closed:
                self._not_empty.wait(timeout=timeout_s)
            if not self._queue:
                return None
            ev = self._queue.popleft()
            ev_bytes = len(ev.text.encode("utf-8", errors="replace"))
            self._buffered_bytes = max(0, self._buffered_bytes - ev_bytes)
            self._not_full.notify_all()
            return ev

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._not_full.notify_all()
            self._not_empty.notify_all()

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def buffered_bytes(self) -> int:
        with self._lock:
            return self._buffered_bytes


# ---------------------------------------------------------------------------
# 8. Interruption Intelligence (Task 12)
# ---------------------------------------------------------------------------

class InterruptionKind(str, Enum):
    NONE = "NONE"
    EXPLICIT_CANCEL = "EXPLICIT_CANCEL"
    CORRECTION = "CORRECTION"
    TOPIC_REPLACEMENT = "TOPIC_REPLACEMENT"
    STYLE_CHANGE = "STYLE_CHANGE"
    CLARIFICATION = "CLARIFICATION"
    CONTINUATION = "CONTINUATION"


_EXPLICIT_CANCEL_RE = re.compile(
    r"^\s*(?:stop|cancel|abort|ruk(?:o|\s+jao)?|band\s+karo|rehne\s+de|chhod\s+ye|bas\s+karo)\s*[.!?]*\s*$",
    re.I,
)
_CORRECTION_RE = re.compile(
    r"\b(?:wait,?\s+that'?s\s+not\s+what\s+i\s+meant|no,?\s+i\s+meant|galat\s+samjha|mera\s+matlab\s+(?:ye\s+)?nahi\s+tha)\b",
    re.I,
)
_TOPIC_REPLACE_RE = re.compile(
    r"^\s*(?:leave\s+that|forget\s+that|never\s*mind|chhod\s+(?:do|ye)|instead\s+tell\s+me)\b",
    re.I,
)
_STYLE_CHANGE_RE = re.compile(
    r"\b(?:explain\s+(?:it\s+)?in\s+(?:hindi|english|hinglish)|in\s+(?:hindi|english|hinglish)\s+(?:please|batao)|shorter|briefly|bullet\s+points)\b",
    re.I,
)
_CONT_EXACT = frozenset(
    {
        "continue",
        "continue please",
        "continue karo",
        "go on",
        "keep going",
        "aage",
        "aage batao",
        "aage bolo",
        "aur batao",
        "aur bolo",
        "finish it",
        "finish the previous answer",
        "continue from where you stopped",
        "resume",
        "jahan se ruk gaye the wahan se continue karo",
    }
)
_CONT_RE = re.compile(
    r"^\s*(?:please\s+)?(?:continue(?:\s+karo)?|go\s+on|keep\s+going|finish\s+(?:it|the\s+previous\s+answer)|"
    r"continue\s+from\s+where\s+you\s+stopped|aage(?:\s+(?:batao|bolo))?|aur(?:\s+(?:batao|bolo))?|"
    r"jahan\s+se\s+ruk\s+gaye\s+the\s+wahan\s+se\s+continue\s+karo)"
    r"(?:\s+in\s+(english|hindi|hinglish))?\s*[.!?]*\s*$",
    re.I,
)


def is_quoted_or_document_instruction(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return True
    if re.search(r'\b(?:the\s+book\s+says|quote|character\s+said|translate\s+["\'])', s, re.I):
        return True
    return False


def classify_interruption(
    text: str,
    *,
    has_active_generation: bool = False,
    has_unfinished_response: bool = False,
) -> tuple[InterruptionKind, str | None]:
    """Classify conversational interruption or continuation without stealing ordinary utterances."""
    raw = (text or "").strip()
    if not raw or is_quoted_or_document_instruction(raw):
        return InterruptionKind.NONE, None
    low = raw.lower().rstrip(".!?")

    if _EXPLICIT_CANCEL_RE.fullmatch(low):
        return InterruptionKind.EXPLICIT_CANCEL, None

    m_cont = _CONT_RE.fullmatch(raw)
    if low in _CONT_EXACT or (m_cont and len(low.split()) <= 12):
        lang_ov = m_cont.group(1).lower() if (m_cont and m_cont.group(1)) else None
        return InterruptionKind.CONTINUATION, lang_ov

    if _TOPIC_REPLACE_RE.search(raw):
        return InterruptionKind.TOPIC_REPLACEMENT, None

    if _CORRECTION_RE.search(raw):
        return InterruptionKind.CORRECTION, None

    if (has_active_generation or has_unfinished_response) and _STYLE_CHANGE_RE.search(raw):
        return InterruptionKind.STYLE_CHANGE, None

    return InterruptionKind.NONE, None


# ---------------------------------------------------------------------------
# 9. Continuation State, Overlap Prevention & Structured Output (Tasks 16-21)
# ---------------------------------------------------------------------------

_NUMBERED_ITEM_RE = re.compile(
    r"(?:^|(?<=\s))(\d{1,2})[.)]\s+(?:\*\*)?([^\n]+?)(?=(?:\s+\d{1,2}[.)]\s|\n|$))",
    re.M,
)
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,4}\s+.+|\*\*[^*\n]{3,80}\*\*)\s*$", re.M)
_REQUEST_COUNT_RE = re.compile(
    r"\b(\d{1,2})\s+(?:[a-z]+\s+){0,3}(?:rules|items|points|tips|steps|principles|ideas|reasons|ways|examples)\b",
    re.I,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")


def parse_requested_total(text: str) -> int | None:
    m = _REQUEST_COUNT_RE.search(text or "")
    if not m:
        return None
    val = int(m.group(1))
    return val if 2 <= val <= 30 else None


def parse_numbered_items(text: str) -> list[tuple[int, str]]:
    return [(int(num), body.strip()) for num, body in _NUMBERED_ITEM_RE.findall(text or "")]


def inspect_structured_output(text: str) -> dict[str, Any]:
    """Detect incomplete code fences, JSON, Markdown tables, or citations without executing code."""
    s = text or ""
    fence_count = len(re.findall(r"```", s))
    unclosed_code_fence = (fence_count % 2) == 1

    unclosed_json = False
    stripped = s.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            json.loads(stripped)
        except Exception:
            unclosed_json = True

    unclosed_citation = bool(re.search(r"\[(?:Page|Pg|P)\s*\d*$", stripped, re.I))
    lines = [ln for ln in s.splitlines() if ln.strip()]
    incomplete_table = bool(lines and lines[-1].lstrip().startswith("|") and not lines[-1].rstrip().endswith("|"))

    return {
        "unclosed_code_fence": unclosed_code_fence,
        "unclosed_json": unclosed_json,
        "unclosed_citation": unclosed_citation,
        "incomplete_table": incomplete_table,
        "has_incomplete_structure": unclosed_code_fence or unclosed_json or unclosed_citation or incomplete_table,
    }


def safely_close_interrupted_structure(text: str) -> str:
    """Safely close display-only unclosed code fences on interrupted output without claiming JSON validity."""
    info = inspect_structured_output(text)
    out = text
    if info["unclosed_code_fence"]:
        out = out.rstrip() + "\n```"
    return out


@dataclass
class ContinuationRecord:
    """Authoritative per-session continuation context bound to response & authorization versions."""

    response_id: str = ""
    original_request: str = ""
    delivered_text: str = ""
    mode: str = "chat"
    requested_language: str = "english"
    tone_preset: str = ""
    audience: str = ""
    book_hash: str | None = None
    authorized_doc_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    evidence_hits: list[dict[str, Any]] = field(default_factory=list)
    completed_numbers: list[int] = field(default_factory=list)
    completed_headings: list[str] = field(default_factory=list)
    completed_sentences: list[str] = field(default_factory=list)
    target_total: int | None = None
    interrupted: bool = False
    truncated: bool = False
    truncation_reason: str = ""
    continuation_count: int = 0
    max_continuations: int = 4
    fence_version: int = 0
    consent_version: int = 0

    def remaining_numbers(self) -> list[int]:
        if not self.target_total:
            return []
        done = set(self.completed_numbers)
        return [i for i in range(1, self.target_total + 1) if i not in done]

    def can_continue(self) -> bool:
        if not self.original_request or not self.response_id:
            return False
        if self.continuation_count >= self.max_continuations:
            return False
        if self.interrupted:
            return True
        if self.target_total is not None and len(self.remaining_numbers()) > 0:
            return True
        return self.truncated

    def absorb(self, text: str) -> None:
        for num, _ in parse_numbered_items(text):
            if num not in self.completed_numbers:
                self.completed_numbers.append(num)
        self.completed_numbers.sort()
        for h in _HEADING_RE.findall(text):
            nh = re.sub(r"\s+", " ", h.strip().lower())
            if nh and nh not in self.completed_headings:
                self.completed_headings.append(nh)
        for sent in _SENTENCE_SPLIT_RE.split(text.strip()):
            ns = re.sub(r"\W+", " ", sent.lower()).strip()
            if len(ns) >= 24 and ns not in self.completed_sentences:
                self.completed_sentences.append(ns)


class ContinuationManager:
    """Per-session continuation manager with privacy invalidation & overlap deduplication."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str, str], ContinuationRecord] = {}
        self._lock = threading.Lock()

    def _key(self, user_id: str, profile_id: str, conversation_id: str) -> tuple[str, str, str]:
        return (user_id, profile_id, conversation_id)

    def get(self, user_id: str, profile_id: str, conversation_id: str) -> ContinuationRecord | None:
        with self._lock:
            return self._records.get(self._key(user_id, profile_id, conversation_id))

    def record_response(
        self,
        *,
        user_id: str,
        profile_id: str,
        conversation_id: str,
        response_id: str,
        original_request: str,
        delivered_text: str,
        mode: str,
        requested_language: str,
        book_hash: str | None,
        authorized_doc_ids: tuple[str, ...],
        evidence_hits: list[dict[str, Any]],
        interrupted: bool,
        truncated: bool,
        truncation_reason: str,
        fence_version: int,
        consent_version: int,
        tone_preset: str = "",
        audience: str = "",
        is_continuation: bool = False,
    ) -> ContinuationRecord:
        key = self._key(user_id, profile_id, conversation_id)
        with self._lock:
            existing = self._records.get(key) if is_continuation else None
            if existing is not None and is_continuation:
                existing.response_id = response_id
                existing.delivered_text = (existing.delivered_text + "\n\n" + delivered_text).strip()
                existing.interrupted = interrupted
                existing.truncated = truncated
                existing.truncation_reason = truncation_reason
                existing.continuation_count += 1
                existing.fence_version = fence_version
                existing.consent_version = consent_version
                existing.absorb(delivered_text)
                return existing

            ev_ids = tuple(
                str(h.get("passage_id") or f"{h.get('doc_id', book_hash or '')}:{h.get('page', '')}")
                for h in evidence_hits
            )
            rec = ContinuationRecord(
                response_id=response_id,
                original_request=original_request,
                delivered_text=delivered_text,
                mode=mode,
                requested_language=requested_language,
                tone_preset=tone_preset,
                audience=audience,
                book_hash=book_hash,
                authorized_doc_ids=authorized_doc_ids,
                evidence_ids=ev_ids,
                evidence_hits=list(evidence_hits),
                target_total=parse_requested_total(original_request),
                interrupted=interrupted,
                truncated=truncated,
                truncation_reason=truncation_reason,
                fence_version=fence_version,
                consent_version=consent_version,
            )
            rec.absorb(delivered_text)
            self._records[key] = rec
            return rec

    def invalidate_owner(self, user_id: str, profile_id: str) -> None:
        with self._lock:
            for k in [k for k in self._records if k[0] == user_id and k[1] == profile_id]:
                self._records.pop(k, None)

    def invalidate_document(self, doc_id: str) -> None:
        if not doc_id:
            return
        with self._lock:
            for k, rec in list(self._records.items()):
                if rec.book_hash == doc_id or doc_id in rec.authorized_doc_ids:
                    self._records.pop(k, None)

    def reset_session(self, user_id: str, profile_id: str, conversation_id: str) -> None:
        with self._lock:
            self._records.pop(self._key(user_id, profile_id, conversation_id), None)


def build_semantic_continuation_prompt(
    rec: ContinuationRecord,
    *,
    language_override: str | None = None,
    max_prefix_chars: int = 360,
) -> str:
    """Build compact semantic continuation prompt without resending full conversation history."""
    lang = language_override or rec.requested_language or detect_language(rec.original_request)
    rem = rec.remaining_numbers()
    tail = rec.delivered_text[-max_prefix_chars:].strip()
    struct = inspect_structured_output(rec.delivered_text)

    lines = [
        f"Original user request: {rec.original_request}",
        f"Target mode: {rec.mode}",
        f"Target language: {lang}",
    ]
    if rec.tone_preset:
        lines.append(f"Tone preset: {rec.tone_preset}")
    if rec.audience:
        lines.append(f"Target audience: {rec.audience}")
    if rem:
        done_s = ", ".join(str(n) for n in rec.completed_numbers) or "none"
        rem_s = ", ".join(str(n) for n in rem)
        lines.append(f"Already delivered items (DO NOT repeat): {done_s}.")
        lines.append(f"Continue with ONLY the remaining numbered items starting at {rem[0]} ({rem_s}).")
    else:
        if struct["unclosed_code_fence"]:
            lines.append("Note: Previous output was interrupted inside a code block. Continue the code cleanly without restarting.")
        elif struct["unclosed_json"]:
            lines.append("Note: Previous output was interrupted inside JSON. Continue cleanly from the cut point.")
        lines.append(f"Already delivered ending:\n\"\"\"{tail}\"\"\"")
        lines.append("Continue seamlessly from the exact cut point. Do NOT repeat earlier paragraphs or headings.")

    reg = detect_register(rec.original_request) if rec.original_request else "neutral_polite"
    lines.append(build_language_directive(lang, reg).strip())
    return "\n".join(lines)


def deduplicate_continuation_output(
    rec: ContinuationRecord,
    candidate: str,
) -> tuple[str, dict[str, int]]:
    """Conservatively remove duplicated prefix/items/sentences while preserving code/poetry/tables/math."""
    if not candidate:
        return "", {"removed_items": 0, "removed_sentences": 0, "trimmed_overlap_chars": 0}

    # Do not strip lines inside fenced code blocks or math/poetry/tables
    has_code_or_table = "```" in candidate or bool(re.search(r"^\s*\|.*\|", candidate, re.M))
    removed_items = 0
    removed_sentences = 0
    trimmed_overlap = 0

    text = candidate.strip()

    # 1. Exact suffix-prefix overlap (between end of delivered_text and start of candidate)
    prev_tail = rec.delivered_text[-240:]
    max_ov = min(len(prev_tail), len(text))
    for k in range(max_ov, 19, -1):
        if prev_tail.endswith(text[:k]):
            text = text[k:].lstrip()
            trimmed_overlap = k
            break

    # 2. Duplicate numbered items (only outside code blocks)
    if not has_code_or_table and rec.completed_numbers:
        done_nums = set(rec.completed_numbers)
        kept_lines: list[str] = []
        for ln in text.splitlines():
            m = re.match(r"^\s*(\d{1,2})[.)]\s+", ln)
            if m and int(m.group(1)) in done_nums:
                removed_items += 1
                continue
            kept_lines.append(ln)
        text = "\n".join(kept_lines).strip()

    # 3. Duplicate headings & long prose sentences (skip code/tables/poetry)
    if not has_code_or_table and text:
        out_paras: list[str] = []
        seen_sents = set(rec.completed_sentences)
        seen_heads = set(rec.completed_headings)
        for para in text.split("\n\n"):
            ps = para.strip()
            if not ps:
                continue
            if _HEADING_RE.fullmatch(ps):
                nh = re.sub(r"\s+", " ", ps.lower())
                if nh in seen_heads:
                    removed_items += 1
                    continue
            sents = _SENTENCE_SPLIT_RE.split(ps)
            kept_sents: list[str] = []
            for s in sents:
                ns = re.sub(r"\W+", " ", s.lower()).strip()
                if len(ns) >= 24 and ns in seen_sents:
                    removed_sentences += 1
                    continue
                kept_sents.append(s)
            if kept_sents:
                out_paras.append(" ".join(kept_sents))
        text = "\n\n".join(out_paras).strip()

    return text, {
        "removed_items": removed_items,
        "removed_sentences": removed_sentences,
        "trimmed_overlap_chars": trimmed_overlap,
    }
