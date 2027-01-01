"""Privacy-preserving local observability for JVH Human AI (Phase 23).

Design invariants:
- Opt-in only: disabled by default (zero telemetry files or events emitted unless enabled).
- Local-only: writes strictly to local JSONL files with bounded rotation and delete/wipe controls.
- Strict schemas: event-specific field allowlists, strict types (bool != int), bounded lengths,
  bounded nesting (max depth 1), bounded serialized payload size, and safe reason-code enums.
- Zero PII/content: rejects unknown keys, free-text strings, document IDs, user IDs, prompts,
  and memory values. Never exposes rejected payloads in exceptions, logs, or exports.
- Non-authoritative: observability never modifies authorization, consent, deletion fences,
  lease ownership, or transactional commit outcomes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import threading
import unicodedata
import uuid
import re
from typing import Any

from .config import DATA_DIR


SCHEMA_VERSION = "23.1"
MAX_SERIALIZED_EVENT_BYTES = 4096
MAX_STRING_LEN = 64
MAX_MEASUREMENT_SOURCES = 16
MAX_CARDINALITY_BUCKETS = 64
DEFAULT_MAX_FILE_BYTES = 1024 * 1024  # 1 MiB
DEFAULT_MAX_ROTATED_FILES = 3
DEFAULT_MAX_AGE_SECONDS = 7 * 86400

_SAFE_IDENT_RE = re.compile(r"^[a-zA-Z0-9_.:-]+$")
_SAFE_MODEL_TAG_RE = re.compile(r"^[a-zA-Z0-9_.:/-]+$")
_TRACE_ID_RE = re.compile(r"^tr_[0-9a-f]{16}$")
_CONFIG_FP_RE = re.compile(r"^cfg_(?:[0-9a-f]{12}|unknown)$")
_TS_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_ERROR_CLASS_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.]*$")
_SECRET_PREFIXES = ("sk-", "ghp_", "gho_", "xox", "akia", "aiza", "bearer_", "glpat-")

_ALLOWED_JOB_TYPES = frozenset(
    {
        "consolidate_memories",
        "observation_extract",
        "episode_maintain",
        "consistency_check",
        "cleanup_obsolete",
        "unknown",
    }
)

_FORBIDDEN_TELEMETRY_KEYS = frozenset(
    {
        "raw_prompt",
        "prompt",
        "raw_text",
        "conversation_text",
        "plaintext",
        "password",
        "secret",
        "embedding",
        "message",
        "user_id",
        "profile_id",
        "doc_id",
        "book_name",
        "book_hash",
        "content",
        "fact",
        "value",
        "snippet",
        "excerpt",
        "history",
        "query",
        "answer",
        "response",
        "error_message",
        "traceback",
        "stack",
    }
)

_ALLOWED_MEASUREMENT_SOURCES = frozenset(
    {"model_reported", "process_measured", "host_measured", "estimated", "unavailable"}
)

_ALLOWED_EVIDENCE_STATUS = frozenset(
    {"not_needed", "sufficient", "insufficient", "contradictory", "unavailable"}
)

_ALLOWED_OUTCOMES = frozenset(
    {"completed", "cancelled", "rejected", "failed", "fallback", "ok", "rolled_back", "recovered"}
)

_ALLOWED_COMMIT_PHASES = frozenset({"attempted", "rejected", "rolled_back", "committed"})


class TelemetrySchemaError(ValueError):
    """Raised when a telemetry event violates the strict Phase 23 schema.

    Never includes rejected payload values in the exception message.
    """


class TelemetryEventType(str, Enum):
    TURN_COMPLETED = "turn_completed"
    BACKGROUND_COMMIT = "background_commit"
    ERROR_EVENT = "error_event"


@dataclass(frozen=True)
class FieldSpec:
    kind: str  # "str" | "int" | "float" | "bool" | "source_map"
    required: bool = True
    nullable: bool = False
    enum_values: frozenset[str] | None = None
    min_val: float | None = None
    max_val: float | None = None


_EVENT_SCHEMAS: dict[str, dict[str, FieldSpec]] = {
    TelemetryEventType.TURN_COMPLETED.value: {
        "schema_version": FieldSpec("str", enum_values=frozenset({SCHEMA_VERSION})),
        "event_type": FieldSpec("str", enum_values=frozenset({TelemetryEventType.TURN_COMPLETED.value})),
        "ts_utc": FieldSpec("str"),
        "trace_id": FieldSpec("str"),
        "model_tag": FieldSpec("str"),
        "model_digest": FieldSpec("str"),
        "model_quantization": FieldSpec("str"),
        "config_fingerprint": FieldSpec("str"),
        "route": FieldSpec("str"),
        "retrieval_attempted": FieldSpec("bool"),
        "evidence_accepted": FieldSpec("bool"),
        "evidence_status": FieldSpec("str", enum_values=_ALLOWED_EVIDENCE_STATUS),
        "source_count": FieldSpec("int", min_val=0, max_val=10_000),
        "token_allocation": FieldSpec("int", min_val=0, max_val=1_000_000),
        "prompt_tokens": FieldSpec("int", min_val=0, max_val=1_000_000),
        "eval_tokens": FieldSpec("int", min_val=0, max_val=1_000_000),
        "retry_count": FieldSpec("int", min_val=0, max_val=100),
        "reason_code": FieldSpec("str"),
        "truncated": FieldSpec("bool"),
        "ttft_model_ms": FieldSpec("float", required=False, nullable=True, min_val=0.0, max_val=3_600_000.0),
        "ttft_visible_ms": FieldSpec("float", required=False, nullable=True, min_val=0.0, max_val=3_600_000.0),
        "ttft_validated_ms": FieldSpec("float", required=False, nullable=True, min_val=0.0, max_val=3_600_000.0),
        "latency_ms": FieldSpec("float", min_val=0.0, max_val=3_600_000.0),
        "retrieval_ms": FieldSpec("float", min_val=0.0, max_val=3_600_000.0),
        "tok_s": FieldSpec("float", required=False, nullable=True, min_val=0.0, max_val=1_000_000.0),
        "rss_mb": FieldSpec("float", required=False, nullable=True, min_val=0.0, max_val=1_000_000.0),
        "swap_used_mb": FieldSpec("float", required=False, nullable=True, min_val=0.0, max_val=1_000_000.0),
        "measurement_sources": FieldSpec("source_map", required=False),
        "outcome": FieldSpec("str", enum_values=_ALLOWED_OUTCOMES),
    },
    TelemetryEventType.BACKGROUND_COMMIT.value: {
        "schema_version": FieldSpec("str", enum_values=frozenset({SCHEMA_VERSION})),
        "event_type": FieldSpec("str", enum_values=frozenset({TelemetryEventType.BACKGROUND_COMMIT.value})),
        "ts_utc": FieldSpec("str"),
        "trace_id": FieldSpec("str"),
        "job_type": FieldSpec("str", enum_values=_ALLOWED_JOB_TYPES),
        "commit_phase": FieldSpec("str", enum_values=_ALLOWED_COMMIT_PHASES),
        "reason_code": FieldSpec("str"),
        "duration_ms": FieldSpec("float", min_val=0.0, max_val=3_600_000.0),
        "outcome": FieldSpec("str", enum_values=_ALLOWED_OUTCOMES),
    },
    TelemetryEventType.ERROR_EVENT.value: {
        "schema_version": FieldSpec("str", enum_values=frozenset({SCHEMA_VERSION})),
        "event_type": FieldSpec("str", enum_values=frozenset({TelemetryEventType.ERROR_EVENT.value})),
        "ts_utc": FieldSpec("str"),
        "trace_id": FieldSpec("str"),
        "component": FieldSpec("str"),
        "error_class": FieldSpec("str"),
        "reason_code": FieldSpec("str"),
        "outcome": FieldSpec("str", enum_values=_ALLOWED_OUTCOMES),
    },
}


def new_trace_id() -> str:
    """Generate a non-identifying ephemeral trace identifier."""
    return f"tr_{uuid.uuid4().hex[:16]}"


def utc_now_iso() -> str:
    """Return a compact UTC timestamp string matching the safe identifier regex."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def config_fingerprint(provenance: Mapping[str, Any] | None) -> str:
    """Compute a short non-sensitive SHA-256 fingerprint of RuntimeConfig provenance."""
    if not provenance:
        return "cfg_unknown"
    blob = json.dumps(dict(provenance), sort_keys=True, separators=(",", ":"), default=str)
    return "cfg_" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _looks_like_secret_or_path(val: str, *, allow_slash: bool = False) -> bool:
    low = val.lower()
    if any(low.startswith(p) for p in _SECRET_PREFIXES):
        return True
    if not allow_slash and ("/" in val or "\\" in val):
        return True
    return False


def sanitize_reason_code(raw: str | None, *, default: str = "unknown") -> str:
    """Coerce an internal reason tag into a safe bounded identifier without free text."""
    if not isinstance(raw, str):
        return default
    cleaned = raw.strip().replace(" ", "_")
    if (
        not cleaned
        or len(cleaned) > MAX_STRING_LEN
        or not _SAFE_IDENT_RE.match(cleaned)
        or _looks_like_secret_or_path(cleaned, allow_slash=False)
    ):
        return default
    return cleaned


def sanitize_error_classification(exc: BaseException) -> tuple[str, str]:
    """Return (error_class, safe_reason_code) without ever reading str(exc)."""
    cls_name = sanitize_reason_code(type(exc).__name__, default="Exception")
    mapping = {
        "PermissionError": "permission_denied",
        "ValueError": "invalid_value",
        "TimeoutError": "timeout",
        "ConnectionError": "connection_error",
        "RuntimeError": "runtime_error",
        "OSError": "os_error",
        "TelemetrySchemaError": "telemetry_schema_rejected",
    }
    return cls_name, mapping.get(cls_name, "unclassified_error")


def read_process_rss_mb() -> float | None:
    """Measure current process max RSS in MiB via resource.getrusage (Linux ru_maxrss is KiB)."""
    try:
        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if rss_kb > 0:
            return round(float(rss_kb) / 1024.0, 2)
    except Exception:
        return None
    return None


def read_host_swap_used_mb() -> float | None:
    """Measure host swap used in MiB from /proc/meminfo, or None if unavailable."""
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        vals: dict[str, int] = {}
        for line in meminfo.splitlines():
            if line.startswith(("SwapTotal:", "SwapFree:")):
                parts = line.split()
                if len(parts) >= 2:
                    vals[parts[0].rstrip(":")] = int(parts[1])
        if "SwapTotal" in vals and "SwapFree" in vals:
            used_kb = max(0, vals["SwapTotal"] - vals["SwapFree"])
            return round(float(used_kb) / 1024.0, 2)
    except Exception:
        return None
    return None


def _find_forbidden_keys(obj: Any, *, depth: int = 0) -> set[str]:
    hits: set[str] = set()
    if depth > 4:
        hits.add("nesting_limit_exceeded")
        return hits
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = unicodedata.normalize("NFKC", str(k)).strip().lower()
            if ks in _FORBIDDEN_TELEMETRY_KEYS:
                hits.add(ks)
            hits.update(_find_forbidden_keys(v, depth=depth + 1))
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            hits.update(_find_forbidden_keys(item, depth=depth + 1))
    return hits


def validate_telemetry_event(event: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a telemetry event against strict Phase 23 schemas.

    Rejects unknown fields, forbidden keys (NFKC-normalized), nested structures beyond
    the allowlisted `measurement_sources` map, free-text strings, bool-as-int, NaN/Inf,
    and oversized payloads. Never includes rejected values in raised exceptions.
    """
    if not isinstance(event, Mapping):
        raise TelemetrySchemaError("Telemetry event must be a mapping.")

    forbidden_hits = _find_forbidden_keys(event)
    if forbidden_hits:
        raise TelemetrySchemaError(f"Forbidden telemetry key(s): {sorted(forbidden_hits)}")

    event_type = event.get("event_type")
    if not isinstance(event_type, str) or event_type not in _EVENT_SCHEMAS:
        raise TelemetrySchemaError("Unknown or missing telemetry event_type.")

    schema = _EVENT_SCHEMAS[event_type]
    for raw_k in event.keys():
        if not isinstance(raw_k, str):
            raise TelemetrySchemaError("Telemetry field names must be strings.")
        if raw_k not in schema:
            raise TelemetrySchemaError(f"Unknown telemetry field '{raw_k}' rejected.")

    cleaned: dict[str, Any] = {}
    for field_name, spec in schema.items():
        if field_name not in event:
            if spec.required:
                raise TelemetrySchemaError(f"Missing required telemetry field '{field_name}'.")
            continue
        val = event[field_name]
        if val is None:
            if spec.nullable:
                continue  # Omit unavailable optional metrics
            raise TelemetrySchemaError(f"Telemetry field '{field_name}' cannot be null.")

        if spec.kind == "bool":
            if not isinstance(val, bool):
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' requires bool.")
            cleaned[field_name] = val
        elif spec.kind == "int":
            if isinstance(val, bool) or not isinstance(val, int):
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' requires int.")
            if spec.min_val is not None and val < spec.min_val:
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' below minimum.")
            if spec.max_val is not None and val > spec.max_val:
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' above maximum.")
            cleaned[field_name] = val
        elif spec.kind == "float":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' requires float.")
            fval = float(val)
            if not math.isfinite(fval):
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' must be finite.")
            if spec.min_val is not None and fval < spec.min_val:
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' below minimum.")
            if spec.max_val is not None and fval > spec.max_val:
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' above maximum.")
            cleaned[field_name] = round(fval, 3)
        elif spec.kind == "str":
            if not isinstance(val, str):
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' requires str.")
            allow_slash = field_name in {"model_tag", "model_digest", "model_quantization"}
            ident_re = _SAFE_MODEL_TAG_RE if allow_slash else _SAFE_IDENT_RE
            if (
                not val
                or len(val) > MAX_STRING_LEN
                or not ident_re.match(val)
                or _looks_like_secret_or_path(val, allow_slash=allow_slash)
            ):
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' failed safe-identifier check.")
            if field_name == "trace_id" and not _TRACE_ID_RE.match(val):
                raise TelemetrySchemaError("Telemetry field 'trace_id' failed strict format check.")
            if field_name == "config_fingerprint" and not _CONFIG_FP_RE.match(val):
                raise TelemetrySchemaError("Telemetry field 'config_fingerprint' failed strict format check.")
            if field_name == "ts_utc" and not _TS_UTC_RE.match(val):
                raise TelemetrySchemaError("Telemetry field 'ts_utc' failed strict format check.")
            if field_name == "error_class" and not _ERROR_CLASS_RE.match(val):
                raise TelemetrySchemaError("Telemetry field 'error_class' failed strict format check.")
            if spec.enum_values is not None and val not in spec.enum_values:
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' not in allowed enum.")
            cleaned[field_name] = val
        elif spec.kind == "source_map":
            if not isinstance(val, Mapping):
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' requires mapping.")
            if len(val) > MAX_MEASUREMENT_SOURCES:
                raise TelemetrySchemaError(f"Telemetry field '{field_name}' exceeds max size.")
            sub: dict[str, str] = {}
            for sk, sv in val.items():
                if not isinstance(sk, str) or not sk or len(sk) > MAX_STRING_LEN or not _SAFE_IDENT_RE.match(sk):
                    raise TelemetrySchemaError("Invalid key in measurement_sources.")
                if not isinstance(sv, str) or sv not in _ALLOWED_MEASUREMENT_SOURCES:
                    raise TelemetrySchemaError("Invalid source classification in measurement_sources.")
                sub[sk] = sv
            cleaned[field_name] = sub

    serialized = json.dumps(cleaned, separators=(",", ":"), sort_keys=True)
    if len(serialized.encode("utf-8")) > MAX_SERIALIZED_EVENT_BYTES:
        raise TelemetrySchemaError("Serialized telemetry event exceeds maximum byte budget.")
    return cleaned


@dataclass(frozen=True)
class ObservabilityConfig:
    """Opt-in local observability configuration (disabled by default)."""

    enabled: bool = False
    log_path: Path = DATA_DIR / "telemetry" / "events.jsonl"
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_rotated_files: int = DEFAULT_MAX_ROTATED_FILES
    max_age_seconds: int = DEFAULT_MAX_AGE_SECONDS

    @classmethod
    def from_env(cls) -> ObservabilityConfig:
        enabled = os.environ.get("JVH_TELEMETRY_ENABLED", "0").strip() == "1"
        raw_path = os.environ.get("JVH_TELEMETRY_PATH", "").strip()
        log_path = Path(raw_path) if raw_path else (DATA_DIR / "telemetry" / "events.jsonl")
        return cls(enabled=enabled, log_path=log_path)


class ObservabilityStore:
    """Thread-safe local JSONL telemetry store with strict validation, rotation, and wipe."""

    def __init__(self, config: ObservabilityConfig | None = None) -> None:
        self.config = config or ObservabilityConfig()
        self._lock = threading.Lock()
        self._dropped_events: int = 0
        # In-memory only (never serialized) to detect cross-profile diagnostic access.
        self._seen_scopes: set[tuple[str, str, str]] = set()

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    @property
    def dropped_events(self) -> int:
        with self._lock:
            return self._dropped_events

    def record(
        self,
        event: Mapping[str, Any],
        *,
        raise_on_error: bool = False,
        scope: Any = None,
    ) -> bool:
        """Validate and append one event to local JSONL if opted-in.

        When `raise_on_error=False` (default for runtime hooks), schema or I/O failures
        increment `dropped_events` and never disrupt caller execution or transactions.
        """
        if not self.config.enabled:
            return False
        try:
            cleaned = validate_telemetry_event(event)
            line = json.dumps(cleaned, separators=(",", ":"), sort_keys=True) + "\n"
            with self._lock:
                if scope is not None:
                    self._seen_scopes.add(
                        (
                            str(getattr(scope, "user_id", "")),
                            str(getattr(scope, "profile_id", "")),
                            str(getattr(scope, "project_id", "default")),
                        )
                    )
                self._write_line_locked(line)
            return True
        except Exception:
            with self._lock:
                self._dropped_events += 1
            if raise_on_error:
                raise
            return False

    def _prune_expired_locked(self) -> None:
        max_age = int(getattr(self.config, "max_age_seconds", 0) or 0)
        if max_age <= 0:
            return
        cutoff = datetime.now(timezone.utc).timestamp() - max_age
        candidates = [self.config.log_path] + [
            Path(f"{self.config.log_path}.{idx}")
            for idx in range(1, max(1, int(self.config.max_rotated_files)) + 1)
        ]
        for p in candidates:
            try:
                if p.exists() and p.stat().st_mtime < cutoff:
                    p.unlink()
            except OSError:
                pass

    def _write_line_locked(self, line: str) -> None:
        self._prune_expired_locked()
        path = self.config.log_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size + len(line.encode("utf-8")) > self.config.max_file_bytes:
            self._rotate_locked(path)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)

    def _rotate_locked(self, path: Path) -> None:
        max_rot = max(1, int(self.config.max_rotated_files))
        for idx in range(max_rot - 1, 0, -1):
            src = Path(f"{path}.{idx}")
            dst = Path(f"{path}.{idx + 1}")
            if src.exists():
                src.replace(dst)
        if path.exists():
            path.replace(Path(f"{path}.1"))

    def read_events(self, *, include_rotated: bool = False) -> list[dict[str, Any]]:
        """Read stored JSONL events (returns empty list when disabled or absent)."""
        with self._lock:
            paths: list[Path] = []
            if include_rotated:
                for idx in range(max(1, int(self.config.max_rotated_files)), 0, -1):
                    p = Path(f"{self.config.log_path}.{idx}")
                    if p.exists():
                        paths.append(p)
            if self.config.log_path.exists():
                paths.append(self.config.log_path)
            events: list[dict[str, Any]] = []
            for p in paths:
                for raw_line in p.read_text(encoding="utf-8").splitlines():
                    if raw_line.strip():
                        events.append(json.loads(raw_line))
            return events

    def aggregate_summary(
        self,
        *,
        scope: Any = None,
        authorized_global: bool = False,
    ) -> dict[str, Any]:
        """Compute non-identifying aggregate metrics without any raw content or identifiers.

        If `scope` is provided without `authorized_global=True`, rejects access when the store
        has recorded events for any other `(user_id, profile_id, project_id)` scope.
        """
        if scope is not None and not authorized_global:
            req_scope = (
                str(getattr(scope, "user_id", "")),
                str(getattr(scope, "profile_id", "")),
                str(getattr(scope, "project_id", "default")),
            )
            with self._lock:
                other_scopes = self._seen_scopes - {req_scope}
            if other_scopes:
                raise PermissionError("Cross-profile diagnostic summary access denied.")
        events = self.read_events(include_rotated=False)
        by_type: Counter[str] = Counter()
        by_route: Counter[str] = Counter()
        by_outcome: Counter[str] = Counter()
        by_reason: Counter[str] = Counter()
        bg_phases: Counter[str] = Counter()
        latencies: list[float] = []

        def _bounded_inc(counter: Counter[str], key: str) -> None:
            if key in counter or len(counter) < MAX_CARDINALITY_BUCKETS:
                counter[key] += 1
            else:
                counter["other"] += 1

        for ev in events:
            et = str(ev.get("event_type", "unknown"))
            by_type[et] += 1
            if "outcome" in ev:
                by_outcome[str(ev["outcome"])] += 1
            if "reason_code" in ev:
                _bounded_inc(by_reason, str(ev["reason_code"]))
            if et == TelemetryEventType.TURN_COMPLETED.value:
                if "route" in ev:
                    _bounded_inc(by_route, str(ev["route"]))
                if isinstance(ev.get("latency_ms"), (int, float)):
                    latencies.append(float(ev["latency_ms"]))
            elif et == TelemetryEventType.BACKGROUND_COMMIT.value:
                if "commit_phase" in ev:
                    bg_phases[str(ev["commit_phase"])] += 1

        latencies.sort()
        p50 = latencies[len(latencies) // 2] if latencies else None
        p95 = latencies[min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))] if latencies else None
        return {
            "schema_version": SCHEMA_VERSION,
            "enabled": self.enabled,
            "total_events": len(events),
            "dropped_events": self.dropped_events,
            "by_event_type": dict(by_type),
            "by_route": dict(by_route),
            "by_outcome": dict(by_outcome),
            "by_reason_code": dict(by_reason),
            "background_commit_phases": dict(bg_phases),
            "latency_ms_p50": p50,
            "latency_ms_p95": p95,
        }

    def wipe(self) -> int:
        """Delete active and rotated local telemetry files. Returns count of removed files."""
        removed = 0
        with self._lock:
            candidates = [self.config.log_path] + [
                Path(f"{self.config.log_path}.{idx}")
                for idx in range(1, max(1, int(self.config.max_rotated_files)) + 1)
            ]
            for p in candidates:
                if p.exists():
                    p.unlink()
                    removed += 1
            self._dropped_events = 0
            self._seen_scopes.clear()
        return removed
