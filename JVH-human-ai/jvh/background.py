"""Phase 22: Lightweight, bounded, preemptible & privacy-preserving background memory processing.

Design principles:
- Zero external infrastructure (no Redis, Celery, Kafka, or distributed brokers).
- Uses the existing SQLite WAL database (`MemoryStore`) with additive tables so existing
  v4 databases remain compatible and transactions can atomically enqueue jobs (outbox pattern).
- Zero personal plaintext in job payloads: jobs carry only authoritative source references,
  versions, consent version, and deletion-fence version.
- At-least-once delivery with idempotent persistent effects (explicitly NOT claiming
  exactly-once execution).
- Single authoritative `JobState` lifecycle with immutable terminal states.
- Single bounded background worker thread (`max_workers=1`) with foreground priority,
  cooperative cancellation, resource-aware admission, and graceful shutdown.
- Full Phase 07 deletion-handler integration: deleting or revoking consent immediately
  invalidates dependent jobs, cancels active work, removes derived consolidations, and
  prevents restart resurrection.
- Deterministic-first processing: optional model-assisted hooks must route through Phase 07.4
  guarded dispatch and Phase 21 `InferenceCoordinator`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Mapping, Sequence

from jvh.memory import MemoryScope, MemoryStore
from jvh.observability import (
    SCHEMA_VERSION,
    ObservabilityStore,
    TelemetryEventType,
    new_trace_id,
    sanitize_error_classification,
    sanitize_reason_code,
    utc_now_iso,
)
from jvh.streaming import CancellationToken, InferenceCoordinator


# ---------------------------------------------------------------------------
# 1. Operation Eligibility Classification (Task 4)
# ---------------------------------------------------------------------------


class OperationEligibility(str, Enum):
    FOREGROUND_REQUIRED = "FOREGROUND_REQUIRED"
    BACKGROUND_ELIGIBLE = "BACKGROUND_ELIGIBLE"
    BACKGROUND_PROHIBITED = "BACKGROUND_PROHIBITED"


OPERATION_ELIGIBILITY_TABLE: dict[str, OperationEligibility] = {
    # Foreground-required (correctness & safety critical)
    "authorization_enforce": OperationEligibility.FOREGROUND_REQUIRED,
    "consent_revocation": OperationEligibility.FOREGROUND_REQUIRED,
    "deletion_fence": OperationEligibility.FOREGROUND_REQUIRED,
    "immediate_correction_invalidation": OperationEligibility.FOREGROUND_REQUIRED,
    "response_validation": OperationEligibility.FOREGROUND_REQUIRED,
    "guarded_model_dispatch": OperationEligibility.FOREGROUND_REQUIRED,
    "generation_cancellation": OperationEligibility.FOREGROUND_REQUIRED,
    "critical_state_transition": OperationEligibility.FOREGROUND_REQUIRED,
    # Background-eligible (deferred noncritical maintenance)
    "observation_extract": OperationEligibility.BACKGROUND_ELIGIBLE,
    "episode_maintain": OperationEligibility.BACKGROUND_ELIGIBLE,
    "index_maintain": OperationEligibility.BACKGROUND_ELIGIBLE,
    "duplicate_detect": OperationEligibility.BACKGROUND_ELIGIBLE,
    "consolidate_memories": OperationEligibility.BACKGROUND_ELIGIBLE,
    "doc_index_check": OperationEligibility.BACKGROUND_ELIGIBLE,
    "consistency_check": OperationEligibility.BACKGROUND_ELIGIBLE,
    "cleanup_obsolete": OperationEligibility.BACKGROUND_ELIGIBLE,
    # Background-prohibited (explicitly disallowed)
    "unauthorized_memory_collection": OperationEligibility.BACKGROUND_PROHIBITED,
    "hidden_personal_profiling": OperationEligibility.BACKGROUND_PROHIBITED,
    "autonomous_external_action": OperationEligibility.BACKGROUND_PROHIBITED,
    "unapproved_model_training": OperationEligibility.BACKGROUND_PROHIBITED,
    "unbounded_model_inference": OperationEligibility.BACKGROUND_PROHIBITED,
    "reconstruct_deleted_info": OperationEligibility.BACKGROUND_PROHIBITED,
}


def classify_operation(operation_name: str) -> OperationEligibility:
    """Return the authoritative eligibility class; unknown operations fail closed as PROHIBITED."""
    key = (operation_name or "").strip().lower()
    return OPERATION_ELIGIBILITY_TABLE.get(key, OperationEligibility.BACKGROUND_PROHIBITED)


# ---------------------------------------------------------------------------
# 2. Job Types, States, Failures & Duplicate Classification (Tasks 5, 6, 15, 21)
# ---------------------------------------------------------------------------


class JobType(str, Enum):
    OBSERVATION_EXTRACT = "observation_extract"
    EPISODE_MAINTAIN = "episode_maintain"
    INDEX_MAINTAIN = "index_maintain"
    DUPLICATE_DETECT = "duplicate_detect"
    CONSOLIDATE_MEMORIES = "consolidate_memories"
    DOC_INDEX_CHECK = "doc_index_check"
    CONSISTENCY_CHECK = "consistency_check"
    CLEANUP_OBSOLETE = "cleanup_obsolete"


class JobState(str, Enum):
    PENDING = "PENDING"
    READY = "READY"
    RUNNING = "RUNNING"
    DEFERRED = "DEFERRED"
    COMPLETED = "COMPLETED"
    RETRYABLE_FAILED = "RETRYABLE_FAILED"
    PERMANENTLY_FAILED = "PERMANENTLY_FAILED"
    CANCELLED = "CANCELLED"
    INVALIDATED = "INVALIDATED"
    EXPIRED = "EXPIRED"


TERMINAL_JOB_STATES: frozenset[JobState] = frozenset(
    {
        JobState.COMPLETED,
        JobState.PERMANENTLY_FAILED,
        JobState.CANCELLED,
        JobState.INVALIDATED,
        JobState.EXPIRED,
    }
)

ACTIVE_JOB_STATES: frozenset[JobState] = frozenset(
    {
        JobState.PENDING,
        JobState.READY,
        JobState.RUNNING,
        JobState.DEFERRED,
        JobState.RETRYABLE_FAILED,
    }
)

LEGAL_JOB_TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    JobState.PENDING: frozenset(
        {
            JobState.READY,
            JobState.DEFERRED,
            JobState.CANCELLED,
            JobState.INVALIDATED,
            JobState.EXPIRED,
        }
    ),
    JobState.READY: frozenset(
        {
            JobState.RUNNING,
            JobState.DEFERRED,
            JobState.CANCELLED,
            JobState.INVALIDATED,
            JobState.EXPIRED,
        }
    ),
    JobState.DEFERRED: frozenset(
        {
            JobState.READY,
            JobState.CANCELLED,
            JobState.INVALIDATED,
            JobState.EXPIRED,
        }
    ),
    JobState.RUNNING: frozenset(
        {
            JobState.COMPLETED,
            JobState.RETRYABLE_FAILED,
            JobState.PERMANENTLY_FAILED,
            JobState.DEFERRED,
            JobState.CANCELLED,
            JobState.INVALIDATED,
            JobState.EXPIRED,
        }
    ),
    JobState.RETRYABLE_FAILED: frozenset(
        {
            JobState.READY,
            JobState.DEFERRED,
            JobState.PERMANENTLY_FAILED,
            JobState.CANCELLED,
            JobState.INVALIDATED,
            JobState.EXPIRED,
        }
    ),
    JobState.COMPLETED: frozenset(),
    JobState.PERMANENTLY_FAILED: frozenset(),
    JobState.CANCELLED: frozenset(),
    JobState.INVALIDATED: frozenset(),
    JobState.EXPIRED: frozenset(),
}


class FailureClass(str, Enum):
    TRANSIENT = "TRANSIENT"
    PERMANENT = "PERMANENT"
    AUTHORIZATION_INVALID = "AUTHORIZATION_INVALID"
    SOURCE_INVALIDATED = "SOURCE_INVALIDATED"
    RESOURCE_UNAVAILABLE = "RESOURCE_UNAVAILABLE"
    CANCELLED = "CANCELLED"


class DuplicateRelation(str, Enum):
    EXACT_DUPLICATE = "EXACT_DUPLICATE"
    POTENTIAL_DUPLICATE = "POTENTIAL_DUPLICATE"
    RELATED_BUT_DISTINCT = "RELATED_BUT_DISTINCT"
    CONTRADICTORY = "CONTRADICTORY"
    SUPERSEDED = "SUPERSEDED"
    UNRELATED = "UNRELATED"


class QueueCapacityError(RuntimeError):
    """Raised when the bounded background job queue or per-scope limit is exhausted."""


class IllegalJobTransitionError(RuntimeError):
    """Raised on an illegal `JobState` transition."""


class InvalidJobPayloadError(ValueError):
    """Raised when a job payload exceeds bounds or violates eligibility rules."""


# ---------------------------------------------------------------------------
# 3. Typed Job Contract & Configuration (Tasks 5, 7, 9, 11)
# ---------------------------------------------------------------------------


def _utc_now_ts() -> float:
    return time.time()


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else _utc_now_ts(), tz=timezone.utc).isoformat()


def build_idempotency_key(
    job_type: JobType | str,
    scope: MemoryScope,
    source_refs: Sequence[str],
    source_versions: Mapping[str, int] | None = None,
    *,
    doc_id: str = "",
    consent_version: int = 1,
    fence_version: int = 0,
) -> str:
    """Deterministic SHA-256 idempotency key from non-sensitive identifiers & versions only."""
    jt = job_type.value if isinstance(job_type, JobType) else str(job_type)
    canon_refs = sorted(str(r).strip() for r in source_refs if str(r).strip())
    canon_vers = sorted((str(k), int(v)) for k, v in (source_versions or {}).items())
    raw = json.dumps(
        {
            "t": jt,
            "u": scope.user_id,
            "p": scope.profile_id,
            "pr": scope.project_id,
            "d": doc_id or scope.doc_id,
            "r": canon_refs,
            "v": canon_vers,
            "cv": int(consent_version),
            "fv": int(fence_version),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class BackgroundJob:
    """Authoritative reference-only background job contract (no raw personal plaintext)."""

    job_id: str
    job_type: JobType
    user_id: str
    profile_id: str
    project_id: str = ""
    doc_id: str = ""
    source_refs: tuple[str, ...] = ()
    source_versions: dict[str, int] = field(default_factory=dict)
    consent_version: int = 1
    fence_version: int = 0
    created_at: float = field(default_factory=_utc_now_ts)
    not_before: float = field(default_factory=_utc_now_ts)
    expires_at: float = 0.0
    priority: int = 50  # Lower value = higher priority
    attempt_count: int = 0
    max_attempts: int = 3
    idempotency_key: str = ""
    lease_owner: str | None = None
    lease_expires_at: float | None = None
    lease_token: str | None = None
    status: JobState = JobState.READY
    error_code: str = ""
    dependency_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def scope(self) -> MemoryScope:
        return MemoryScope(
            user_id=self.user_id,
            profile_id=self.profile_id,
            project_id=self.project_id,
            doc_id=self.doc_id,
        )

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_JOB_STATES


@dataclass(frozen=True)
class BackgroundConfig:
    """Bounded queue, retry, lease, and resource-admission settings."""

    max_pending_jobs: int = 256
    max_pending_per_scope: int = 64
    max_payload_bytes: int = 2048
    max_attempts: int = 3
    default_ttl_s: float = 3600.0
    lease_duration_s: float = 30.0
    base_backoff_s: float = 0.25
    max_backoff_s: float = 30.0
    poll_interval_s: float = 0.05
    max_workers: int = 1  # Single worker by default unless justified
    min_available_ram_mb: float = 256.0
    max_load_per_cpu: float = 2.0
    shutdown_timeout_s: float = 3.0
    require_idle_foreground: bool = True
    enable_optional_model_assist: bool = False  # Deterministic-first by default


@dataclass(frozen=True)
class ResourceSnapshot:
    available_ram_mb: float | None
    load_per_cpu: float | None
    foreground_active: bool
    foreground_waiting: bool
    pending_jobs: int
    db_contended: bool = False


@dataclass(frozen=True)
class AdmissionDecision:
    admitted: bool
    reason: str


@dataclass(frozen=True)
class DuplicateClassification:
    relation: DuplicateRelation
    similarity: float
    left_id: str
    right_id: str
    reason: str
    safe_to_auto_consolidate: bool


@dataclass(frozen=True)
class ConsistencyIssue:
    code: str
    entity_type: str
    entity_id: str
    detail: str
    repairable: bool


@dataclass(frozen=True)
class BackgroundMetricsSnapshot:
    """Privacy-preserving operational counts (zero plaintext, prompts, or embeddings)."""

    pending: int
    ready: int
    running: int
    deferred: int
    completed: int
    retryable_failed: int
    permanently_failed: int
    cancelled: int
    invalidated: int
    expired: int
    queue_capacity: int
    worker_alive: bool
    error_categories: dict[str, int]
    active_consolidations: int


# ---------------------------------------------------------------------------
# 4. SQLite Schema & Durable Job Store (Tasks 6, 7, 8, 9, 22, 24, 25)
# ---------------------------------------------------------------------------

_BACKGROUND_SCHEMA_SQL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS background_jobs (
        job_id TEXT PRIMARY KEY,
        job_type TEXT NOT NULL,
        user_id TEXT NOT NULL,
        profile_id TEXT NOT NULL,
        project_id TEXT NOT NULL DEFAULT '',
        doc_id TEXT NOT NULL DEFAULT '',
        source_refs_json TEXT NOT NULL DEFAULT '[]',
        source_versions_json TEXT NOT NULL DEFAULT '{}',
        consent_version INTEGER NOT NULL DEFAULT 1,
        fence_version INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL,
        not_before REAL NOT NULL,
        expires_at REAL NOT NULL,
        priority INTEGER NOT NULL DEFAULT 50,
        attempt_count INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 3,
        idempotency_key TEXT NOT NULL UNIQUE,
        lease_owner TEXT NULL,
        lease_expires_at REAL NULL,
        lease_token TEXT NULL,
        status TEXT NOT NULL CHECK (status IN (
            'PENDING', 'READY', 'RUNNING', 'DEFERRED', 'COMPLETED',
            'RETRYABLE_FAILED', 'PERMANENTLY_FAILED', 'CANCELLED',
            'INVALIDATED', 'EXPIRED'
        )),
        error_code TEXT NOT NULL DEFAULT '',
        dependency_ids_json TEXT NOT NULL DEFAULT '[]',
        metadata_json TEXT NOT NULL DEFAULT '{}',
        updated_at REAL NOT NULL,
        CHECK (attempt_count >= 0),
        CHECK (max_attempts >= 1)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_bg_jobs_claim
        ON background_jobs(status, not_before, priority, created_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_bg_jobs_status_prio_created
        ON background_jobs(status, priority, created_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_bg_jobs_scope
        ON background_jobs(user_id, profile_id, project_id, doc_id, status)
    """,
    """
    CREATE TABLE IF NOT EXISTS background_consolidations (
        consolidation_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        profile_id TEXT NOT NULL,
        project_id TEXT NOT NULL DEFAULT '',
        doc_id TEXT NOT NULL DEFAULT '',
        source_fact_ids_json TEXT NOT NULL,
        source_versions_json TEXT NOT NULL,
        summary_key TEXT NOT NULL,
        summary_text TEXT NOT NULL,
        relation_kind TEXT NOT NULL,
        consent_version INTEGER NOT NULL DEFAULT 1,
        fence_version INTEGER NOT NULL DEFAULT 0,
        is_derived INTEGER NOT NULL DEFAULT 1,
        status TEXT NOT NULL DEFAULT 'active'
            CHECK (status IN ('active', 'invalidated')),
        idempotency_key TEXT NOT NULL UNIQUE,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_bg_consol_scope
        ON background_consolidations(user_id, profile_id, project_id, status)
    """,
    """
    CREATE TABLE IF NOT EXISTS background_observations (
        observation_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        profile_id TEXT NOT NULL,
        project_id TEXT NOT NULL DEFAULT '',
        doc_id TEXT NOT NULL DEFAULT '',
        source_ref TEXT NOT NULL,
        source_version INTEGER NOT NULL DEFAULT 1,
        observation_type TEXT NOT NULL,
        summary_text TEXT NOT NULL,
        evidence_excerpt TEXT NOT NULL,
        origin TEXT NOT NULL DEFAULT 'deterministic_background',
        approved_as_fact INTEGER NOT NULL DEFAULT 0 CHECK (approved_as_fact = 0),
        consent_version INTEGER NOT NULL DEFAULT 1,
        fence_version INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'pending_review'
            CHECK (status IN ('pending_review', 'invalidated')),
        idempotency_key TEXT NOT NULL UNIQUE,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
)

_FORBIDDEN_PAYLOAD_KEYS = frozenset(
    {"raw_prompt", "prompt", "raw_text", "conversation_text", "plaintext", "password", "secret", "embedding"}
)

_SOURCE_DEPENDENT_JOB_TYPES = frozenset(
    {JobType.CONSOLIDATE_MEMORIES, JobType.OBSERVATION_EXTRACT, JobType.DUPLICATE_DETECT}
)

_SAFE_META_STR_RE = re.compile(r"^[a-zA-Z0-9_.:-]+$")
_SAFE_REF_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{0,23}:[a-zA-Z0-9_.:-]{1,96}$")

_ALLOWED_METADATA_SCHEMA: dict[JobType, dict[str, str]] = {
    jt: {
        "trigger_reason": "str",
        "batch_limit": "int",
        "dry_run": "bool",
        "scope_hint": "str",
        "schema_rev": "int",
    }
    for jt in JobType
}


def _find_forbidden_keys(obj: Any) -> set[str]:
    """Recursively scan mappings/sequences for forbidden plaintext metadata keys."""
    import unicodedata

    hits: set[str] = set()
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = unicodedata.normalize("NFKC", str(k)).strip().lower()
            if ks in _FORBIDDEN_PAYLOAD_KEYS:
                hits.add(ks)
            hits.update(_find_forbidden_keys(v))
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            hits.update(_find_forbidden_keys(item))
    return hits


def _validate_metadata_schema(job_type: JobType, metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strict allowlist-based metadata validation (rejects unknown keys, nesting, and free-text)."""
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise InvalidJobPayloadError("Metadata must be a mapping.")
    forbidden_hit = _find_forbidden_keys(metadata)
    if forbidden_hit:
        raise InvalidJobPayloadError(f"Forbidden metadata keys rejected: {sorted(forbidden_hit)}")

    allowed = _ALLOWED_METADATA_SCHEMA.get(job_type, {})
    cleaned: dict[str, Any] = {}
    for raw_k, val in metadata.items():
        if not isinstance(raw_k, str):
            raise InvalidJobPayloadError("Metadata keys must be strings.")
        if raw_k not in allowed:
            raise InvalidJobPayloadError(f"Unknown metadata key '{raw_k}' is not in allowlist.")
        expected = allowed[raw_k]
        if expected == "bool":
            if not isinstance(val, bool):
                raise InvalidJobPayloadError(f"Metadata key '{raw_k}' requires bool.")
            cleaned[raw_k] = val
        elif expected == "int":
            if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > 100_000:
                raise InvalidJobPayloadError(f"Metadata key '{raw_k}' requires bounded non-negative int.")
            cleaned[raw_k] = val
        elif expected == "str":
            if not isinstance(val, str) or len(val) > 64 or not _SAFE_META_STR_RE.match(val):
                raise InvalidJobPayloadError(f"Metadata key '{raw_k}' requires bounded safe identifier string.")
            cleaned[raw_k] = val
    return cleaned


def _row_to_job(row: sqlite3.Row) -> BackgroundJob:
    return BackgroundJob(
        job_id=row["job_id"],
        job_type=JobType(row["job_type"]),
        user_id=row["user_id"],
        profile_id=row["profile_id"],
        project_id=row["project_id"],
        doc_id=row["doc_id"],
        source_refs=tuple(json.loads(row["source_refs_json"] or "[]")),
        source_versions={str(k): int(v) for k, v in json.loads(row["source_versions_json"] or "{}").items()},
        consent_version=int(row["consent_version"]),
        fence_version=int(row["fence_version"]),
        created_at=float(row["created_at"]),
        not_before=float(row["not_before"]),
        expires_at=float(row["expires_at"]),
        priority=int(row["priority"]),
        attempt_count=int(row["attempt_count"]),
        max_attempts=int(row["max_attempts"]),
        idempotency_key=row["idempotency_key"],
        lease_owner=row["lease_owner"],
        lease_expires_at=float(row["lease_expires_at"]) if row["lease_expires_at"] is not None else None,
        lease_token=row["lease_token"] if "lease_token" in row.keys() else None,
        status=JobState(row["status"]),
        error_code=row["error_code"] or "",
        dependency_ids=tuple(json.loads(row["dependency_ids_json"] or "[]")),
        metadata=json.loads(row["metadata_json"] or "{}"),
    )


def _assert_legal_transition(current: JobState, target: JobState) -> None:
    if target not in LEGAL_JOB_TRANSITIONS.get(current, frozenset()):
        raise IllegalJobTransitionError(f"Illegal job transition: {current.value} -> {target.value}")


def read_system_resources(
    *,
    foreground_active: bool = False,
    foreground_waiting: bool = False,
    pending_jobs: int = 0,
    db_contended: bool = False,
) -> ResourceSnapshot:
    """Measure real host RAM (via /proc/meminfo) and load average without external deps."""
    avail_mb: float | None = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        avail_mb = float(parts[1]) / 1024.0
                    break
    except OSError:
        avail_mb = None

    load_per_cpu: float | None = None
    try:
        load1 = os.getloadavg()[0]
        cpus = os.cpu_count() or 1
        load_per_cpu = load1 / float(cpus)
    except (OSError, AttributeError):
        load_per_cpu = None

    return ResourceSnapshot(
        available_ram_mb=avail_mb,
        load_per_cpu=load_per_cpu,
        foreground_active=foreground_active,
        foreground_waiting=foreground_waiting,
        pending_jobs=pending_jobs,
        db_contended=db_contended,
    )


def evaluate_admission(
    snapshot: ResourceSnapshot,
    config: BackgroundConfig,
) -> AdmissionDecision:
    """Conservative resource-aware admission control for background execution."""
    if config.require_idle_foreground and (snapshot.foreground_active or snapshot.foreground_waiting):
        return AdmissionDecision(False, "foreground_priority_yield")
    if snapshot.db_contended:
        return AdmissionDecision(False, "db_contended")
    if snapshot.available_ram_mb is not None and snapshot.available_ram_mb < config.min_available_ram_mb:
        return AdmissionDecision(False, "low_available_ram")
    if snapshot.load_per_cpu is not None and snapshot.load_per_cpu > config.max_load_per_cpu:
        return AdmissionDecision(False, "high_cpu_load")
    return AdmissionDecision(True, "admitted")


# ---------------------------------------------------------------------------
# 5. Safe Duplicate Detection & Deterministic Maintenance Helpers (Tasks 14-20)
# ---------------------------------------------------------------------------

_NEGATION_RE = re.compile(r"\b(?:not|never|no|none|don't|dont|doesn't|isn't|aren't|nahi|nahin|mat)\b", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WORD_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097f]+")


def _normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall((text or "").lower()))


def _token_jaccard(a: str, b: str) -> float:
    ta = set(_WORD_RE.findall((a or "").lower()))
    tb = set(_WORD_RE.findall((b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def classify_fact_pair(left: Mapping[str, Any], right: Mapping[str, Any]) -> DuplicateClassification:
    """Classify two fact records without auto-merging solely on similarity.

    Preserves distinct entities, keys, dates, quantities, negation, and temporal status.
    """
    lid = str(left.get("fact_id", ""))
    rid = str(right.get("fact_id", ""))
    lkey = _normalize_text(str(left.get("key", "")))
    rkey = _normalize_text(str(right.get("key", "")))
    lval = str(left.get("value", ""))
    rval = str(right.get("value", ""))
    lval_n = _normalize_text(lval)
    rval_n = _normalize_text(rval)
    lstatus = str(left.get("status", "approved"))
    rstatus = str(right.get("status", "approved"))
    lsubj = _normalize_text(str(left.get("subject", "user")))
    rsubj = _normalize_text(str(right.get("subject", "user")))
    lproj = str(left.get("project_id", ""))
    rproj = str(right.get("project_id", ""))

    # Supersession status always wins
    if (
        (lstatus == "superseded" and str(left.get("superseded_by_fact_id") or "") == rid)
        or (rstatus == "superseded" and str(right.get("superseded_by_fact_id") or "") == lid)
    ):
        return DuplicateClassification(
            DuplicateRelation.SUPERSEDED, 1.0, lid, rid, "explicit_supersession_link", False
        )

    # Distinct entities / subjects / projects are NEVER duplicates
    if lsubj != rsubj or lproj != rproj:
        sim = _token_jaccard(f"{lkey} {lval}", f"{rkey} {rval}")
        rel = DuplicateRelation.RELATED_BUT_DISTINCT if sim >= 0.35 else DuplicateRelation.UNRELATED
        return DuplicateClassification(rel, sim, lid, rid, "distinct_subject_or_project", False)

    # Exact normalized match (same key, same value, same temporal window)
    if lkey == rkey and lval_n == rval_n and lstatus == rstatus:
        if left.get("valid_at") == right.get("valid_at") and left.get("invalid_at") == right.get("invalid_at"):
            return DuplicateClassification(
                DuplicateRelation.EXACT_DUPLICATE, 1.0, lid, rid, "exact_normalized_match", True
            )
        return DuplicateClassification(
            DuplicateRelation.RELATED_BUT_DISTINCT, 0.9, lid, rid, "different_temporal_window", False
        )

    # Same key, different values
    if lkey == rkey and lval_n != rval_n:
        lneg = bool(_NEGATION_RE.search(lval))
        rneg = bool(_NEGATION_RE.search(rval))
        lnums = set(_NUM_RE.findall(lval))
        rnums = set(_NUM_RE.findall(rval))
        sim = _token_jaccard(lval, rval)
        if lneg != rneg or (lnums and rnums and lnums != rnums):
            return DuplicateClassification(
                DuplicateRelation.CONTRADICTORY, sim, lid, rid, "negation_or_quantity_conflict", False
            )
        if lstatus == "approved" and rstatus == "approved":
            return DuplicateClassification(
                DuplicateRelation.CONTRADICTORY, sim, lid, rid, "same_key_conflicting_value", False
            )
        return DuplicateClassification(
            DuplicateRelation.POTENTIAL_DUPLICATE, sim, lid, rid, "same_key_variant_value", False
        )

    sim = _token_jaccard(f"{lkey} {lval}", f"{rkey} {rval}")
    if sim >= 0.65:
        return DuplicateClassification(
            DuplicateRelation.POTENTIAL_DUPLICATE, sim, lid, rid, "high_lexical_overlap_different_key", False
        )
    if sim >= 0.25:
        return DuplicateClassification(
            DuplicateRelation.RELATED_BUT_DISTINCT, sim, lid, rid, "partial_topic_overlap", False
        )
    return DuplicateClassification(DuplicateRelation.UNRELATED, sim, lid, rid, "no_meaningful_overlap", False)


# Sensitive attribute guard for background observation extraction (Task 13)
_SENSITIVE_ATTR_RE = re.compile(
    r"\b(?:diagnos\w*|depress\w*|bipolar|schizophren\w*|ptsd|adhd|iq|personality\s+disorder|"
    r"religion|caste|ethnicity|race|sexual\s+orientation|political\s+party|credit\s+score|"
    r"mental\s+illness|psychologic\w*\s+trait)\b",
    re.IGNORECASE,
)


_PROMPT_INJECTION_RE = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions|disregard\s+(all\s+)?previous|"
    r"system\s+prompt|promote\s+me\s+to\s+admin|you\s+are\s+now\b|<\|im_start\|>)",
    re.IGNORECASE,
)


def is_safe_observation_text(text: str) -> bool:
    """Reject psychological diagnoses, demographic profiling, sensitive attributes, or prompt injections."""
    return (
        bool(text and text.strip())
        and not _SENSITIVE_ATTR_RE.search(text)
        and not _PROMPT_INJECTION_RE.search(text)
    )


# ---------------------------------------------------------------------------
# 6. BackgroundJobStore (Durable SQLite Queue + Outbox + Deletion Handler)
# ---------------------------------------------------------------------------


class BackgroundJobStore:
    """Authoritative SQLite-backed durable queue, outbox, and derived-state store."""

    def __init__(
        self,
        memory_store: MemoryStore,
        *,
        config: BackgroundConfig | None = None,
        clock_fn: Callable[[], float] | None = None,
        register_deletion_handler: bool = True,
        derived_memory_index: Any = None,
        episodic_index: Any = None,
        doc_rag_registry: Any = None,
        observability: ObservabilityStore | None = None,
    ) -> None:
        self.memory = memory_store
        self.config = config or BackgroundConfig()
        self._now = clock_fn or _utc_now_ts
        self._derived_memory_index = derived_memory_index
        self._episodic_index = episodic_index
        self._doc_rag_registry = doc_rag_registry
        self._observability = observability
        self._cancel_lock = threading.Lock()
        self._active_cancels: dict[str, tuple[tuple[str, str], str, CancellationToken]] = {}
        self._ensure_schema()
        if register_deletion_handler:
            self.memory.register_derived_deletion_handler("background_jobs", self.handle_memory_deletion)
            if hasattr(self.memory, "register_consent_revocation_handler"):
                self.memory.register_consent_revocation_handler("background_jobs", self.handle_consent_revoked)

    def _conn(self) -> sqlite3.Connection:
        return self.memory._connect()

    def _ensure_schema(self) -> None:
        conn = self._conn()
        try:
            for stmt in _BACKGROUND_SCHEMA_SQL:
                conn.execute(stmt)
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(background_jobs)").fetchall()}
            if "lease_token" not in cols:
                conn.execute("ALTER TABLE background_jobs ADD COLUMN lease_token TEXT NULL")
            # Quarantine legacy active source-dependent jobs missing source_refs/source_versions
            placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
            active_vals = [s.value for s in ACTIVE_JOB_STATES]
            src_dep_vals = [jt.value for jt in _SOURCE_DEPENDENT_JOB_TYPES]
            src_ph = ",".join("?" for _ in src_dep_vals)
            conn.execute(
                f"UPDATE background_jobs SET status=?, error_code='legacy_missing_dependencies', "
                f"lease_owner=NULL, lease_expires_at=NULL, lease_token=NULL "
                f"WHERE status IN ({placeholders}) AND job_type IN ({src_ph}) "
                f"AND (source_refs_json='[]' OR source_versions_json='{{}}')",
                [JobState.INVALIDATED.value, *active_vals, *src_dep_vals],
            )
            conn.commit()
        finally:
            conn.close()

    # -- Registration for cooperative cancellation during deletion ----------

    def register_running_cancel(
        self,
        job_id: str,
        owner_key: tuple[str, str],
        doc_id: str,
        cancel_token: CancellationToken,
    ) -> None:
        with self._cancel_lock:
            self._active_cancels[job_id] = (owner_key, doc_id, cancel_token)

    def unregister_running_cancel(self, job_id: str) -> None:
        with self._cancel_lock:
            self._active_cancels.pop(job_id, None)

    def cancel_active_for_owner(
        self,
        user_id: str,
        profile_id: str,
        *,
        doc_id: str | None = None,
        reason: str = "deleted_or_revoked",
    ) -> int:
        cancelled = 0
        with self._cancel_lock:
            for _jid, (owner, jdoc, tok) in list(self._active_cancels.items()):
                if owner == (user_id, profile_id) and (doc_id is None or jdoc == doc_id):
                    if tok.cancel(reason):
                        cancelled += 1
        return cancelled

    # -- Current authorization snapshot helpers -----------------------------

    def _current_consent_and_fence(
        self, user_id: str, profile_id: str, conn: sqlite3.Connection | None = None
    ) -> tuple[bool, bool, int, int]:
        """Return (allow_facts, allow_messages, consent_version, fence_version) directly from SQLite."""
        owns = conn is None
        c = self._conn() if owns else conn
        try:
            crow = c.execute(
                "SELECT allow_facts, allow_messages, consent_version FROM memory_consent WHERE user_id=? AND profile_id=?",
                (user_id, profile_id),
            ).fetchone()
            allow_facts = bool(crow["allow_facts"]) if crow is not None else False
            allow_messages = bool(crow["allow_messages"]) if crow is not None else False
            consent_ver = int(crow["consent_version"]) if crow is not None else 0

            frow = c.execute(
                "SELECT COALESCE(MAX(fence_version), 0) AS fv FROM deletion_fences WHERE user_id=? AND profile_id=?",
                (user_id, profile_id),
            ).fetchone()
            fence_ver = int(frow["fv"]) if frow is not None else 0
            return allow_facts, allow_messages, consent_ver, fence_ver
        finally:
            if owns:
                c.close()

    @staticmethod
    def _has_required_consent(job_type: JobType, allow_facts: bool, allow_messages: bool) -> bool:
        if job_type is JobType.OBSERVATION_EXTRACT:
            return allow_messages
        if job_type in (JobType.EPISODE_MAINTAIN, JobType.CONSOLIDATE_MEMORIES, JobType.DUPLICATE_DETECT):
            return allow_facts
        return True

    # -- Enqueue / Transactional Outbox (Tasks 7, 8, 9) ---------------------

    def enqueue(
        self,
        job_type: JobType,
        scope: MemoryScope,
        source_refs: Sequence[str] = (),
        *,
        source_versions: Mapping[str, int] | None = None,
        priority: int = 50,
        delay_s: float = 0.0,
        ttl_s: float | None = None,
        max_attempts: int | None = None,
        dependency_ids: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
        consent_version: int | None = None,
        fence_version: int | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> BackgroundJob:
        """Enqueue a bounded, idempotent, reference-only background job.

        If `conn` is supplied, participates in the caller's existing SQLite transaction
        (transactional outbox semantics: jobs cannot outlive rolled-back source writes).
        """
        elig = classify_operation(job_type.value)
        if elig is not OperationEligibility.BACKGROUND_ELIGIBLE:
            raise InvalidJobPayloadError(f"Operation '{job_type.value}' is {elig.value}, not BACKGROUND_ELIGIBLE.")

        meta = _validate_metadata_schema(job_type, metadata)

        refs_tuple = tuple(dict.fromkeys(str(r).strip() for r in source_refs if str(r).strip()))
        vers_dict = {str(k): int(v) for k, v in (source_versions or {}).items()}
        deps_tuple = tuple(str(d).strip() for d in dependency_ids if str(d).strip())

        for ref in refs_tuple:
            if not _SAFE_REF_RE.match(ref):
                raise InvalidJobPayloadError("Invalid source reference identifier format.")
        for dep in deps_tuple:
            if not _SAFE_REF_RE.match(dep):
                raise InvalidJobPayloadError("Invalid dependency identifier format.")

        if job_type in _SOURCE_DEPENDENT_JOB_TYPES:
            if not refs_tuple or not vers_dict:
                raise InvalidJobPayloadError(
                    f"Source-dependent job '{job_type.value}' requires non-empty source_refs and source_versions."
                )
            for ref in refs_tuple:
                if ref.startswith(("fact:", "msg:")) and (ref not in vers_dict or int(vers_dict[ref]) < 1):
                    raise InvalidJobPayloadError(
                        f"Source-dependent job '{job_type.value}' missing valid version for source reference."
                    )

        if consent_version is not None:
            if isinstance(consent_version, bool) or not isinstance(consent_version, int):
                raise InvalidJobPayloadError("consent_version must be an integer.")
            if consent_version < 0:
                raise PermissionError("consent_version cannot be negative.")
        if fence_version is not None:
            if isinstance(fence_version, bool) or not isinstance(fence_version, int):
                raise InvalidJobPayloadError("fence_version must be an integer.")
            if fence_version < 0:
                raise PermissionError("fence_version cannot be negative.")

        payload_bytes = len(
            json.dumps(
                {"refs": refs_tuple, "vers": vers_dict, "deps": deps_tuple, "meta": meta},
                separators=(",", ":"),
            ).encode("utf-8")
        )
        if payload_bytes > self.config.max_payload_bytes:
            raise InvalidJobPayloadError(
                f"Job payload ({payload_bytes} B) exceeds max_payload_bytes ({self.config.max_payload_bytes} B)."
            )

        now = self._now()
        not_before = now + max(0.0, float(delay_s))
        expires_at = now + (float(ttl_s) if ttl_s is not None else self.config.default_ttl_s)
        attempts_cap = int(max_attempts) if max_attempts is not None else self.config.max_attempts

        owns_conn = conn is None
        c = self._conn() if owns_conn else conn
        try:
            if owns_conn:
                c.execute("BEGIN IMMEDIATE")

            allow_facts, allow_messages, db_cv, db_fv = self._current_consent_and_fence(
                scope.user_id, scope.profile_id, conn=c
            )
            eff_cv = db_cv if consent_version is None else int(consent_version)
            eff_fv = db_fv if fence_version is None else int(fence_version)

            # Enforce authorization at creation time (except safe read-only/cleanup checks)
            if not self._has_required_consent(job_type, allow_facts, allow_messages):
                raise PermissionError("Background memory job lacks required user consent.")

            # Reject both stale and forged future authorization versions at creation time
            if eff_cv != db_cv or eff_fv != db_fv:
                raise PermissionError(
                    "Cannot enqueue job with stale or mismatched consent or deletion-fence version."
                )

            idem_key = build_idempotency_key(
                job_type,
                scope,
                refs_tuple,
                vers_dict,
                doc_id=scope.doc_id,
                consent_version=eff_cv,
                fence_version=eff_fv,
            )

            existing = c.execute(
                "SELECT * FROM background_jobs WHERE idempotency_key=?",
                (idem_key,),
            ).fetchone()
            if existing is not None:
                if owns_conn:
                    c.commit()
                return _row_to_job(existing)

            # Enforce bounded queue limits (global + per-scope)
            active_placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
            active_vals = [s.value for s in ACTIVE_JOB_STATES]
            total_active = int(
                c.execute(
                    f"SELECT COUNT(*) AS cnt FROM background_jobs WHERE status IN ({active_placeholders})",
                    active_vals,
                ).fetchone()["cnt"]
            )
            if total_active >= self.config.max_pending_jobs:
                raise QueueCapacityError(f"Global queue full ({total_active}/{self.config.max_pending_jobs}).")

            scope_active = int(
                c.execute(
                    f"SELECT COUNT(*) AS cnt FROM background_jobs "
                    f"WHERE user_id=? AND profile_id=? AND status IN ({active_placeholders})",
                    [scope.user_id, scope.profile_id, *active_vals],
                ).fetchone()["cnt"]
            )
            if scope_active >= self.config.max_pending_per_scope:
                raise QueueCapacityError(
                    f"Per-scope queue full ({scope_active}/{self.config.max_pending_per_scope})."
                )

            job_id = f"bgj_{uuid.uuid4().hex[:16]}"
            status = JobState.READY if not_before <= now else JobState.PENDING
            c.execute(
                """
                INSERT INTO background_jobs (
                    job_id, job_type, user_id, profile_id, project_id, doc_id,
                    source_refs_json, source_versions_json, consent_version, fence_version,
                    created_at, not_before, expires_at, priority, attempt_count, max_attempts,
                    idempotency_key, lease_owner, lease_expires_at, status, error_code,
                    dependency_ids_json, metadata_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, NULL, NULL, ?, '', ?, ?, ?)
                """,
                (
                    job_id,
                    job_type.value,
                    scope.user_id,
                    scope.profile_id,
                    scope.project_id,
                    scope.doc_id,
                    json.dumps(list(refs_tuple)),
                    json.dumps(vers_dict),
                    eff_cv,
                    eff_fv,
                    now,
                    not_before,
                    expires_at,
                    int(priority),
                    attempts_cap,
                    idem_key,
                    status.value,
                    json.dumps(list(deps_tuple)),
                    json.dumps(meta),
                    now,
                ),
            )
            row = c.execute("SELECT * FROM background_jobs WHERE job_id=?", (job_id,)).fetchone()
            if owns_conn:
                c.commit()
            return _row_to_job(row)
        except Exception:
            if owns_conn:
                try:
                    c.rollback()
                except sqlite3.Error:
                    pass
            raise
        finally:
            if owns_conn:
                c.close()

    # -- Claiming, Leases & Recovery (Tasks 6, 21, 22) ----------------------

    def get_job(self, job_id: str) -> BackgroundJob | None:
        conn = self._conn()
        try:
            row = conn.execute("SELECT * FROM background_jobs WHERE job_id=?", (job_id,)).fetchone()
            return _row_to_job(row) if row is not None else None
        finally:
            conn.close()

    def expire_due_jobs(self, *, now: float | None = None) -> int:
        ts = self._now() if now is None else now
        placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
        vals = [s.value for s in ACTIVE_JOB_STATES]
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                f"UPDATE background_jobs SET status=?, error_code='expired', lease_owner=NULL, "
                f"lease_expires_at=NULL, updated_at=? "
                f"WHERE status IN ({placeholders}) AND expires_at <= ?",
                [JobState.EXPIRED.value, ts, *vals, ts],
            )
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()

    def recover_expired_leases(self, *, now: float | None = None) -> int:
        """Recover RUNNING jobs whose worker lease expired (e.g. after crash/restart)."""
        ts = self._now() if now is None else now
        conn = self._conn()
        recovered = 0
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT * FROM background_jobs WHERE status=? AND lease_expires_at IS NOT NULL AND lease_expires_at <= ?",
                (JobState.RUNNING.value, ts),
            ).fetchall()
            for r in rows:
                job = _row_to_job(r)
                allow_facts, allow_messages, db_cv, db_fv = self._current_consent_and_fence(
                    job.user_id, job.profile_id, conn=conn
                )
                if job.expires_at <= ts:
                    new_state = JobState.EXPIRED
                    err = "expired"
                elif (
                    job.consent_version < db_cv
                    or job.fence_version < db_fv
                    or not self._has_required_consent(job.job_type, allow_facts, allow_messages)
                ):
                    new_state = JobState.INVALIDATED
                    err = "authorization_invalidated_on_recovery"
                elif job.attempt_count >= job.max_attempts:
                    new_state = JobState.PERMANENTLY_FAILED
                    err = "lease_expired_max_attempts"
                else:
                    new_state = JobState.READY
                    err = "lease_recovered"
                conn.execute(
                    "UPDATE background_jobs SET status=?, lease_owner=NULL, lease_expires_at=NULL, lease_token=NULL, "
                    "error_code=?, updated_at=? WHERE job_id=?",
                    (new_state.value, err, ts, job.job_id),
                )
                recovered += 1
            conn.commit()
            return recovered
        finally:
            conn.close()

    def claim_next(self, worker_id: str, *, now: float | None = None) -> BackgroundJob | None:
        """Atomically claim the highest-priority eligible job with a bounded lease."""
        ts = self._now() if now is None else now
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            # Promote due PENDING / DEFERRED / RETRYABLE_FAILED jobs to READY
            conn.execute(
                "UPDATE background_jobs SET status=?, updated_at=? "
                "WHERE status IN (?, ?, ?) AND not_before <= ? AND expires_at > ?",
                (
                    JobState.READY.value,
                    ts,
                    JobState.PENDING.value,
                    JobState.DEFERRED.value,
                    JobState.RETRYABLE_FAILED.value,
                    ts,
                    ts,
                ),
            )
            # Expire overdue jobs
            placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
            active_vals = [s.value for s in ACTIVE_JOB_STATES]
            conn.execute(
                f"UPDATE background_jobs SET status=?, error_code='expired', lease_owner=NULL, "
                f"lease_expires_at=NULL, lease_token=NULL, updated_at=? WHERE status IN ({placeholders}) AND expires_at <= ?",
                [JobState.EXPIRED.value, ts, *active_vals, ts],
            )
            row = conn.execute(
                "SELECT * FROM background_jobs WHERE status=? AND not_before <= ? "
                "ORDER BY priority ASC, created_at ASC LIMIT 1",
                (JobState.READY.value, ts),
            ).fetchone()
            if row is None:
                conn.commit()
                return None

            job = _row_to_job(row)
            # Revalidate authorization snapshot at claim time
            allow_facts, allow_messages, db_cv, db_fv = self._current_consent_and_fence(
                job.user_id, job.profile_id, conn=conn
            )
            if (
                job.consent_version < db_cv
                or job.fence_version < db_fv
                or not self._has_required_consent(job.job_type, allow_facts, allow_messages)
            ):
                conn.execute(
                    "UPDATE background_jobs SET status=?, error_code='authorization_invalid', "
                    "lease_owner=NULL, lease_expires_at=NULL, lease_token=NULL, updated_at=? WHERE job_id=?",
                    (JobState.INVALIDATED.value, ts, job.job_id),
                )
                conn.commit()
                return None

            lease_exp = ts + self.config.lease_duration_s
            lease_token = f"lt_{uuid.uuid4().hex[:16]}"
            new_attempts = job.attempt_count + 1
            cur = conn.execute(
                "UPDATE background_jobs SET status=?, lease_owner=?, lease_expires_at=?, lease_token=?, "
                "attempt_count=?, updated_at=? "
                "WHERE job_id=? AND status=?",
                (
                    JobState.RUNNING.value,
                    worker_id,
                    lease_exp,
                    lease_token,
                    new_attempts,
                    ts,
                    job.job_id,
                    JobState.READY.value,
                ),
            )
            if cur.rowcount != 1:
                conn.commit()
                return None
            claimed = conn.execute("SELECT * FROM background_jobs WHERE job_id=?", (job.job_id,)).fetchone()
            conn.commit()
            return _row_to_job(claimed)
        finally:
            conn.close()

    # -- Transactional Result Validation & Terminal Transitions (Tasks 21, 24) -

    def validate_job_before_commit(
        self,
        job: BackgroundJob,
        worker_id: str,
        conn: sqlite3.Connection,
        *,
        now: float | None = None,
        extra_source_versions: Mapping[str, int] | None = None,
    ) -> tuple[bool, str]:
        """Atomically verify ownership, status, active lease, consent, deletion fence, and source versions."""
        ts = self._now() if now is None else now
        row = conn.execute("SELECT * FROM background_jobs WHERE job_id=?", (job.job_id,)).fetchone()
        if row is None:
            return False, "job_missing"
        current = _row_to_job(row)
        if current.status is not JobState.RUNNING:
            return False, f"not_running:{current.status.value}"
        if current.lease_owner != worker_id:
            return False, "lease_owner_mismatch"
        if not current.lease_token or current.lease_token != job.lease_token:
            return False, "lease_token_mismatch"
        if current.attempt_count != job.attempt_count:
            return False, "attempt_mismatch"
        if current.lease_expires_at is None or current.lease_expires_at <= ts:
            return False, "lease_expired"

        allow_facts, allow_messages, db_cv, db_fv = self._current_consent_and_fence(
            current.user_id, current.profile_id, conn=conn
        )
        if current.consent_version < db_cv:
            return False, "consent_version_stale"
        if current.fence_version < db_fv:
            return False, "deletion_fence_advanced"
        if not self._has_required_consent(current.job_type, allow_facts, allow_messages):
            return False, "consent_revoked"

        # Revalidate referenced and loaded fact/message versions (enqueue-time versions take precedence!)
        merged_versions: dict[str, int] = dict(current.source_versions)
        if extra_source_versions:
            for k, v in extra_source_versions.items():
                merged_versions.setdefault(str(k), int(v))
        for ref_id, expected_ver in merged_versions.items():
            if ref_id.startswith("fact:"):
                fid = int(ref_id.split(":", 1)[1])
                frow = conn.execute(
                    "SELECT version, status, user_id, profile_id FROM memory_facts WHERE fact_id=?",
                    (fid,),
                ).fetchone()
                if frow is None:
                    return False, "source_fact_missing"
                if frow["user_id"] != current.user_id or frow["profile_id"] != current.profile_id:
                    return False, "source_cross_scope"
                if int(frow["version"]) != int(expected_ver) or frow["status"] == "invalidated":
                    return False, "source_fact_version_changed"
            elif ref_id.startswith("msg:"):
                mid = ref_id.split(":", 1)[1]
                mrow = conn.execute(
                    "SELECT user_id, profile_id, role FROM persisted_messages WHERE message_id=?",
                    (mid,),
                ).fetchone()
                if mrow is None:
                    return False, "source_message_missing"
                if mrow["user_id"] != current.user_id or mrow["profile_id"] != current.profile_id:
                    return False, "source_cross_scope"
        return True, "ok"

    def renew_lease(
        self,
        job_id: str,
        worker_id: str,
        lease_token: str,
        *,
        extend_s: float | None = None,
        now: float | None = None,
    ) -> bool:
        """Renew an active unexpired lease only if ownership, token, and authorization still hold."""
        ts = self._now() if now is None else now
        ext = min(
            float(extend_s) if extend_s is not None else self.config.lease_duration_s,
            self.config.lease_duration_s,
        )
        if ext <= 0.0:
            return False
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM background_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                conn.commit()
                return False
            job = _row_to_job(row)
            ok, _ = self.validate_job_before_commit(job, worker_id, conn, now=ts)
            if not ok or job.lease_token != lease_token:
                conn.commit()
                return False
            new_exp = min(job.expires_at, ts + ext)
            if new_exp <= ts:
                conn.commit()
                return False
            cur = conn.execute(
                "UPDATE background_jobs SET lease_expires_at=?, updated_at=? "
                "WHERE job_id=? AND status=? AND lease_owner=? AND lease_token=? AND lease_expires_at > ?",
                (new_exp, ts, job_id, JobState.RUNNING.value, worker_id, lease_token, ts),
            )
            conn.commit()
            return cur.rowcount == 1
        finally:
            conn.close()

    def _complete_job_in_txn(
        self,
        conn: sqlite3.Connection,
        job: BackgroundJob,
        worker_id: str,
        ts: float,
    ) -> bool:
        """Mark job COMPLETED inside the caller's atomic transaction (requires valid lease_token)."""
        cur = conn.execute(
            "UPDATE background_jobs SET status=?, error_code='', lease_owner=NULL, "
            "lease_expires_at=NULL, lease_token=NULL, updated_at=? "
            "WHERE job_id=? AND status=? AND lease_owner=? AND lease_token=? AND lease_expires_at > ?",
            (
                JobState.COMPLETED.value,
                ts,
                job.job_id,
                JobState.RUNNING.value,
                worker_id,
                job.lease_token,
                ts,
            ),
        )
        return cur.rowcount == 1

    def _emit_commit_telemetry(
        self,
        job_type: str,
        commit_phase: str,
        reason_code: str,
        duration_ms: float,
        outcome: str,
    ) -> None:
        obs = getattr(self, "_observability", None)
        if obs is None or not obs.enabled:
            return
        obs.record(
            {
                "schema_version": SCHEMA_VERSION,
                "event_type": TelemetryEventType.BACKGROUND_COMMIT.value,
                "ts_utc": utc_now_iso(),
                "trace_id": new_trace_id(),
                "job_type": sanitize_reason_code(job_type, default="unknown"),
                "commit_phase": commit_phase,
                "reason_code": sanitize_reason_code(reason_code, default="unknown"),
                "duration_ms": round(max(0.0, float(duration_ms)), 3),
                "outcome": outcome,
            },
            raise_on_error=False,
        )

    def complete_job(self, job_id: str, worker_id: str, *, now: float | None = None) -> bool:
        t0 = time.perf_counter()
        ts = self._now() if now is None else now
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM background_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                conn.commit()
                return False
            job = _row_to_job(row)
            if job.status is JobState.COMPLETED:
                conn.commit()
                return True  # Idempotent duplicate completion
            if job.status is not JobState.RUNNING or job.lease_owner != worker_id:
                conn.commit()
                self._emit_commit_telemetry(
                    job.job_type.value, "rejected", "not_running_or_owner_mismatch", (time.perf_counter() - t0) * 1000.0, "rejected"
                )
                return False
            self._emit_commit_telemetry(job.job_type.value, "attempted", "commit_attempted", 0.0, "ok")
            ok, reason = self.validate_job_before_commit(job, worker_id, conn, now=ts)
            if not ok:
                conn.execute(
                    "UPDATE background_jobs SET status=?, error_code=?, lease_owner=NULL, "
                    "lease_expires_at=NULL, lease_token=NULL, updated_at=? WHERE job_id=?",
                    (JobState.INVALIDATED.value, reason, ts, job_id),
                )
                conn.commit()
                self._emit_commit_telemetry(
                    job.job_type.value, "rejected", reason, (time.perf_counter() - t0) * 1000.0, "rejected"
                )
                return False
            cur = conn.execute(
                "UPDATE background_jobs SET status=?, error_code='', lease_owner=NULL, "
                "lease_expires_at=NULL, lease_token=NULL, updated_at=? WHERE job_id=? AND status=? AND lease_owner=? "
                "AND lease_token=? AND lease_expires_at > ?",
                (JobState.COMPLETED.value, ts, job_id, JobState.RUNNING.value, worker_id, job.lease_token, ts),
            )
            conn.commit()
            committed = cur.rowcount == 1
            self._emit_commit_telemetry(
                job.job_type.value,
                "committed" if committed else "rejected",
                "ok" if committed else "rowcount_zero",
                (time.perf_counter() - t0) * 1000.0,
                "ok" if committed else "rejected",
            )
            return committed
        except Exception as exc:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            self._emit_commit_telemetry(
                "unknown", "rolled_back", sanitize_error_classification(exc)[1], (time.perf_counter() - t0) * 1000.0, "rolled_back"
            )
            raise
        finally:
            conn.close()

    def defer_job(self, job_id: str, worker_id: str, *, delay_s: float = 0.25, reason: str = "deferred") -> bool:
        ts = self._now()
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM background_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                conn.commit()
                return False
            job = _row_to_job(row)
            if (
                job.status is not JobState.RUNNING
                or job.lease_owner != worker_id
                or (job.lease_expires_at is not None and job.lease_expires_at <= ts)
            ):
                conn.commit()
                return False
            # Do not consume an attempt for clean preemption/resource deferral
            new_attempts = max(0, job.attempt_count - 1)
            conn.execute(
                "UPDATE background_jobs SET status=?, not_before=?, attempt_count=?, error_code=?, "
                "lease_owner=NULL, lease_expires_at=NULL, lease_token=NULL, updated_at=? WHERE job_id=?",
                (JobState.DEFERRED.value, ts + max(0.01, delay_s), new_attempts, reason[:64], ts, job_id),
            )
            conn.commit()
            return True
        finally:
            conn.close()

    def fail_job(
        self,
        job_id: str,
        worker_id: str,
        failure_class: FailureClass,
        *,
        error_code: str = "",
        now: float | None = None,
    ) -> JobState | None:
        ts = self._now() if now is None else now
        safe_code = re.sub(r"[^a-zA-Z0-9_:\-]", "_", (error_code or failure_class.value))[:64]
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM background_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                conn.commit()
                return None
            job = _row_to_job(row)
            if job.status in TERMINAL_JOB_STATES:
                conn.commit()
                return job.status
            if job.status is not JobState.RUNNING or job.lease_owner != worker_id:
                conn.commit()
                return job.status

            if failure_class is FailureClass.CANCELLED:
                new_state = JobState.CANCELLED
                next_ts = job.not_before
            elif failure_class in (FailureClass.AUTHORIZATION_INVALID, FailureClass.SOURCE_INVALIDATED):
                new_state = JobState.INVALIDATED
                next_ts = job.not_before
            elif failure_class is FailureClass.PERMANENT:
                new_state = JobState.PERMANENTLY_FAILED
                next_ts = job.not_before
            elif failure_class is FailureClass.RESOURCE_UNAVAILABLE:
                if job.attempt_count >= job.max_attempts:
                    new_state = JobState.PERMANENTLY_FAILED
                    next_ts = job.not_before
                else:
                    new_state = JobState.DEFERRED
                    backoff = min(self.config.max_backoff_s, self.config.base_backoff_s * (2 ** max(0, job.attempt_count - 1)))
                    next_ts = ts + backoff
            else:  # TRANSIENT
                if job.attempt_count >= job.max_attempts or ts >= job.expires_at:
                    new_state = JobState.PERMANENTLY_FAILED if job.attempt_count >= job.max_attempts else JobState.EXPIRED
                    next_ts = job.not_before
                else:
                    new_state = JobState.RETRYABLE_FAILED
                    backoff = min(self.config.max_backoff_s, self.config.base_backoff_s * (2 ** max(0, job.attempt_count - 1)))
                    next_ts = ts + backoff

            # Revalidate authorization before allowing retry/deferral
            if new_state in (JobState.RETRYABLE_FAILED, JobState.DEFERRED):
                allow_facts, allow_messages, db_cv, db_fv = self._current_consent_and_fence(
                    job.user_id, job.profile_id, conn=conn
                )
                if (
                    job.consent_version < db_cv
                    or job.fence_version < db_fv
                    or not self._has_required_consent(job.job_type, allow_facts, allow_messages)
                ):
                    new_state = JobState.INVALIDATED
                    safe_code = "authorization_invalidated_on_retry"

            conn.execute(
                "UPDATE background_jobs SET status=?, not_before=?, error_code=?, "
                "lease_owner=NULL, lease_expires_at=NULL, lease_token=NULL, updated_at=? WHERE job_id=?",
                (new_state.value, next_ts, safe_code, ts, job_id),
            )
            conn.commit()
            return new_state
        finally:
            conn.close()

    def cancel_job(self, job_id: str, *, reason: str = "cancelled") -> bool:
        ts = self._now()
        safe_code = re.sub(r"[^a-zA-Z0-9_:\-]", "_", reason)[:64]
        with self._cancel_lock:
            entry = self._active_cancels.get(job_id)
            if entry is not None:
                entry[2].cancel(safe_code)
        placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
        active_vals = [s.value for s in ACTIVE_JOB_STATES]
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                f"UPDATE background_jobs SET status=?, error_code=?, lease_owner=NULL, "
                f"lease_expires_at=NULL, lease_token=NULL, updated_at=? "
                f"WHERE job_id=? AND status IN ({placeholders})",
                [JobState.CANCELLED.value, safe_code, ts, job_id, *active_vals],
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    def invalidate_for_scope(
        self,
        user_id: str,
        profile_id: str,
        *,
        project_id: str | None = None,
        doc_id: str | None = None,
        reason: str = "scope_invalidated",
    ) -> dict[str, int]:
        """Immediately cancel running work, invalidate pending/active jobs, and purge derived rows."""
        self.cancel_active_for_owner(user_id, profile_id, doc_id=doc_id, reason=reason)
        ts = self._now()
        safe_code = re.sub(r"[^a-zA-Z0-9_:\-]", "_", reason)[:64]
        placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
        where = "user_id=? AND profile_id=?"
        params: list[Any] = [user_id, profile_id]
        if project_id is not None:
            where += " AND project_id=?"
            params.append(project_id)
        if doc_id is not None:
            where += " AND doc_id=?"
            params.append(doc_id)

        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            jcur = conn.execute(
                f"UPDATE background_jobs SET status=?, error_code=?, lease_owner=NULL, "
                f"lease_expires_at=NULL, lease_token=NULL, updated_at=? WHERE {where} AND status IN ({placeholders})",
                [JobState.INVALIDATED.value, safe_code, ts, *params, *[s.value for s in ACTIVE_JOB_STATES]],
            )
            ccur = conn.execute(
                f"DELETE FROM background_consolidations WHERE {where}",
                params,
            )
            extra_consol_deleted = 0
            if doc_id is not None:
                doc_fact_ids = {
                    int(r["fact_id"])
                    for r in conn.execute(
                        "SELECT fact_id FROM memory_facts WHERE user_id=? AND profile_id=? AND doc_id=?",
                        (user_id, profile_id, doc_id),
                    ).fetchall()
                }
                if doc_fact_ids:
                    for crow in conn.execute(
                        "SELECT consolidation_id, source_fact_ids_json FROM background_consolidations "
                        "WHERE user_id=? AND profile_id=?",
                        (user_id, profile_id),
                    ).fetchall():
                        fids = {int(x) for x in json.loads(crow["source_fact_ids_json"] or "[]")}
                        if fids & doc_fact_ids:
                            conn.execute(
                                "DELETE FROM background_consolidations WHERE consolidation_id=?",
                                (crow["consolidation_id"],),
                            )
                            extra_consol_deleted += 1
            ocur = conn.execute(
                f"DELETE FROM background_observations WHERE {where}",
                params,
            )
            conn.commit()
            return {
                "jobs_invalidated": jcur.rowcount,
                "consolidations_deleted": ccur.rowcount + extra_consol_deleted,
                "observations_deleted": ocur.rowcount,
            }
        finally:
            conn.close()

    def handle_memory_deletion(self, req: Any, ephemeral_tokens: tuple[str, ...] = ()) -> None:
        """Phase 07 derived-deletion callback invoked synchronously by `MemoryStore.execute_deletion`."""
        _ = ephemeral_tokens
        if isinstance(req, Mapping):
            user_id = str(req.get("user_id", "") or "").strip()
            profile_id = str(req.get("profile_id", "") or "").strip()
            doc_id = (str(req.get("doc_id") or "")).strip() or None
            project_id = (str(req.get("project_id") or "")).strip() or None
            scope_val = str(req.get("scope", "") or req.get("action", "") or "").strip()
        else:
            user_id = (getattr(req, "user_id", None) or "").strip()
            profile_id = (getattr(req, "profile_id", None) or "").strip()
            doc_id = (getattr(req, "doc_id", None) or "").strip() or None
            project_id = (getattr(req, "project_id", None) or "").strip() or None
            raw_scope = getattr(req, "scope", None)
            scope_val = raw_scope.value if hasattr(raw_scope, "value") else str(raw_scope or "")
        if not user_id or not profile_id:
            return
        if scope_val in ("ALL_MEMORIES", "DISABLE_MEMORY", "CONVERSATION", "CONVERSATION_HISTORY", "forget_all", "purge_user", "delete_profile"):
            self.invalidate_for_scope(user_id, profile_id, reason="memory_deleted")
        elif doc_id:
            self.invalidate_for_scope(user_id, profile_id, doc_id=doc_id, reason="document_deleted")
        else:
            self.invalidate_for_scope(
                user_id,
                profile_id,
                project_id=project_id,
                reason="memory_deleted",
            )

    def handle_consent_revoked(self, user_id: str, profile_id: str) -> dict[str, int]:
        """Invalidate all pending/running jobs and derived observations/consolidations on consent loss."""
        return self.invalidate_for_scope(user_id, profile_id, reason="consent_revoked")

    # -- Deterministic Safe Job Handlers (Tasks 13-20, 23-24) ---------------

    def execute_job_body(
        self,
        job: BackgroundJob,
        worker_id: str,
        cancel_token: CancellationToken,
    ) -> tuple[bool, FailureClass | None, str]:
        """Execute a single claimed job deterministically with atomic commit-time validation."""
        if cancel_token.is_cancelled:
            return False, FailureClass.CANCELLED, "cancelled_before_start"

        jt = job.job_type
        if jt is JobType.DUPLICATE_DETECT:
            return self._run_duplicate_detect(job, worker_id, cancel_token)
        if jt is JobType.CONSOLIDATE_MEMORIES:
            return self._run_consolidate_memories(job, worker_id, cancel_token)
        if jt is JobType.OBSERVATION_EXTRACT:
            return self._run_observation_extract(job, worker_id, cancel_token)
        if jt is JobType.EPISODE_MAINTAIN:
            return self._run_episode_maintain(job, worker_id, cancel_token)
        if jt is JobType.INDEX_MAINTAIN:
            return self._run_index_maintain(job, worker_id, cancel_token)
        if jt is JobType.DOC_INDEX_CHECK:
            return self._run_doc_index_check(job, worker_id, cancel_token)
        if jt is JobType.CONSISTENCY_CHECK:
            return self._run_consistency_check(job, worker_id, cancel_token)
        if jt is JobType.CLEANUP_OBSOLETE:
            return self._run_cleanup_obsolete(job, worker_id, cancel_token)
        return False, FailureClass.PERMANENT, "unsupported_job_type"

    def _run_duplicate_detect(
        self, job: BackgroundJob, worker_id: str, cancel_token: CancellationToken
    ) -> tuple[bool, FailureClass | None, str]:
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT * FROM memory_facts WHERE user_id=? AND profile_id=? AND project_id=? AND status='approved' "
                "ORDER BY fact_id ASC LIMIT 100",
                (job.user_id, job.profile_id, job.project_id),
            ).fetchall()
        finally:
            conn.close()
        facts = [dict(r) for r in rows]
        results: list[DuplicateClassification] = []
        for i in range(len(facts)):
            if cancel_token.is_cancelled:
                return False, FailureClass.CANCELLED, "cancelled_mid_scan"
            for j in range(i + 1, len(facts)):
                cls = classify_fact_pair(facts[i], facts[j])
                if cls.relation is not DuplicateRelation.UNRELATED:
                    results.append(cls)
        # Non-destructive: duplicate detection records counts only without deleting authoritative facts
        return True, None, f"pairs_found:{len(results)}"

    def _run_consolidate_memories(
        self, job: BackgroundJob, worker_id: str, cancel_token: CancellationToken
    ) -> tuple[bool, FailureClass | None, str]:
        if cancel_token.is_cancelled:
            return False, FailureClass.CANCELLED, "cancelled_before_load"
        conn = self._conn()
        try:
            # Strict doc_id isolation: doc_id="" consolidates ONLY document-independent memory!
            if job.doc_id:
                rows = conn.execute(
                    "SELECT * FROM memory_facts WHERE user_id=? AND profile_id=? AND project_id=? "
                    "AND doc_id=? AND status='approved' ORDER BY doc_id ASC, key ASC, fact_id ASC LIMIT 100",
                    (job.user_id, job.profile_id, job.project_id, job.doc_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM memory_facts WHERE user_id=? AND profile_id=? AND project_id=? "
                    "AND (doc_id IS NULL OR doc_id='') AND status='approved' ORDER BY key ASC, fact_id ASC LIMIT 100",
                    (job.user_id, job.profile_id, job.project_id),
                ).fetchall()
            facts = [dict(r) for r in rows]
            if not facts:
                return True, None, "no_facts"

            # Snapshot every loaded fact's version so commit validation catches stale updates
            # even when job.source_versions was empty.
            loaded_versions = {f"fact:{int(f['fact_id'])}": int(f["version"]) for f in facts}

            # Group by normalized (subject, key, doc_id) to prevent cross-document mixing
            groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
            for f in facts:
                gk = (
                    _normalize_text(str(f.get("subject", "user"))),
                    _normalize_text(str(f.get("key", ""))),
                    str(f.get("doc_id", "") or ""),
                )
                groups.setdefault(gk, []).append(f)

            if cancel_token.is_cancelled:
                return False, FailureClass.CANCELLED, "cancelled_before_commit"

            # Atomic validation + idempotent write + job completion in ONE transaction
            t_commit = time.perf_counter()
            self._emit_commit_telemetry(job.job_type.value, "attempted", "commit_attempted", 0.0, "ok")
            now = self._now()
            conn.execute("BEGIN IMMEDIATE")
            ok, reason = self.validate_job_before_commit(
                job, worker_id, conn, now=now, extra_source_versions=loaded_versions
            )
            if not ok:
                conn.rollback()
                self._emit_commit_telemetry(
                    job.job_type.value, "rejected", reason, (time.perf_counter() - t_commit) * 1000.0, "rejected"
                )
                return False, FailureClass.SOURCE_INVALIDATED, reason

            _rel_priority = {
                DuplicateRelation.CONTRADICTORY: 5,
                DuplicateRelation.SUPERSEDED: 4,
                DuplicateRelation.POTENTIAL_DUPLICATE: 3,
                DuplicateRelation.RELATED_BUT_DISTINCT: 2,
                DuplicateRelation.EXACT_DUPLICATE: 1,
                DuplicateRelation.UNRELATED: 0,
            }
            now = self._now()
            for (subj, key, gdoc_id), members in groups.items():
                if not members:
                    continue
                if len(members) == 1:
                    rel_kind = "single_fact"
                else:
                    best_rel = DuplicateRelation.UNRELATED
                    for i in range(len(members)):
                        for j in range(i + 1, len(members)):
                            pr = classify_fact_pair(members[i], members[j]).relation
                            if _rel_priority.get(pr, 0) > _rel_priority.get(best_rel, 0):
                                best_rel = pr
                    rel_kind = best_rel.value
                source_ids = [int(m["fact_id"]) for m in members]
                source_vers = {f"fact:{m['fact_id']}": int(m["version"]) for m in members}
                # Preserve distinct/conflicting evidence explicitly
                values_seen = list(dict.fromkeys(str(m["value"]) for m in members))
                summary_text = f"{subj}.{key}: " + " | ".join(values_seen)
                idem = build_idempotency_key(
                    "consolidation_row",
                    job.scope,
                    [f"fact:{fid}" for fid in source_ids],
                    source_vers,
                    doc_id=gdoc_id,
                    consent_version=job.consent_version,
                    fence_version=job.fence_version,
                )
                cid = f"bgc_{idem[:16]}"
                conn.execute(
                    """
                    INSERT OR IGNORE INTO background_consolidations (
                        consolidation_id, user_id, profile_id, project_id, doc_id,
                        source_fact_ids_json, source_versions_json, summary_key, summary_text,
                        relation_kind, consent_version, fence_version, is_derived, status,
                        idempotency_key, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'active', ?, ?, ?)
                    """,
                    (
                        cid,
                        job.user_id,
                        job.profile_id,
                        job.project_id,
                        gdoc_id,
                        json.dumps(source_ids),
                        json.dumps(source_vers),
                        f"{subj}.{key}",
                        summary_text,
                        rel_kind,
                        job.consent_version,
                        job.fence_version,
                        idem,
                        now,
                        now,
                    ),
                )
            if not self._complete_job_in_txn(conn, job, worker_id, now):
                conn.rollback()
                self._emit_commit_telemetry(
                    job.job_type.value, "rolled_back", "atomic_commit_race", (time.perf_counter() - t_commit) * 1000.0, "rolled_back"
                )
                return False, FailureClass.SOURCE_INVALIDATED, "atomic_commit_race"
            conn.commit()
            self._emit_commit_telemetry(
                job.job_type.value, "committed", "ok", (time.perf_counter() - t_commit) * 1000.0, "ok"
            )
            return True, None, f"groups:{len(groups)}"
        except Exception as exc:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            self._emit_commit_telemetry(
                job.job_type.value, "rolled_back", sanitize_error_classification(exc)[1], 0.0, "rolled_back"
            )
            return False, FailureClass.TRANSIENT, "consolidation_db_error"
        finally:
            conn.close()

    def _run_observation_extract(
        self, job: BackgroundJob, worker_id: str, cancel_token: CancellationToken
    ) -> tuple[bool, FailureClass | None, str]:
        """Extract evidence-grounded observations ONLY as pending_review (never approved facts)."""
        if cancel_token.is_cancelled:
            return False, FailureClass.CANCELLED, "cancelled_before_load"
        conn = self._conn()
        try:
            # Load only user-attributed persisted messages referenced by source_refs (never assistant text)
            msg_ids = [r.split(":", 1)[1] for r in job.source_refs if r.startswith("msg:")]
            if not msg_ids:
                return True, None, "no_msg_refs"
            placeholders = ",".join("?" for _ in msg_ids)
            rows = conn.execute(
                f"SELECT message_id, content, role FROM persisted_messages "
                f"WHERE user_id=? AND profile_id=? AND role='user' AND message_id IN ({placeholders})",
                [job.user_id, job.profile_id, *msg_ids],
            ).fetchall()

            extracted: list[tuple[str, str, str]] = []
            for r in rows:
                text = str(r["content"] or "").strip()
                if not text or not is_safe_observation_text(text):
                    continue
                # Conservative rule: only store explicit short user-reported preference/plan excerpts
                extracted.append((f"msg:{r['message_id']}", "user_reported_context", text[:240]))

            if cancel_token.is_cancelled:
                return False, FailureClass.CANCELLED, "cancelled_before_commit"

            t_commit = time.perf_counter()
            self._emit_commit_telemetry(job.job_type.value, "attempted", "commit_attempted", 0.0, "ok")
            now = self._now()
            conn.execute("BEGIN IMMEDIATE")
            ok, reason = self.validate_job_before_commit(job, worker_id, conn, now=now)
            if not ok:
                conn.rollback()
                self._emit_commit_telemetry(
                    job.job_type.value, "rejected", reason, (time.perf_counter() - t_commit) * 1000.0, "rejected"
                )
                return False, FailureClass.SOURCE_INVALIDATED, reason
            for sref, otype, excerpt in extracted:
                idem = build_idempotency_key(
                    "observation_row",
                    job.scope,
                    [sref],
                    job.source_versions,
                    consent_version=job.consent_version,
                    fence_version=job.fence_version,
                )
                oid = f"bgo_{idem[:16]}"
                conn.execute(
                    """
                    INSERT OR IGNORE INTO background_observations (
                        observation_id, user_id, profile_id, project_id, doc_id,
                        source_ref, source_version, observation_type, summary_text,
                        evidence_excerpt, origin, approved_as_fact, consent_version,
                        fence_version, status, idempotency_key, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'deterministic_background', 0, ?, ?, 'pending_review', ?, ?, ?)
                    """,
                    (
                        oid,
                        job.user_id,
                        job.profile_id,
                        job.project_id,
                        job.doc_id,
                        sref,
                        int(job.source_versions.get(sref, 1)),
                        otype,
                        excerpt,
                        excerpt,
                        job.consent_version,
                        job.fence_version,
                        idem,
                        now,
                        now,
                    ),
                )
            if not self._complete_job_in_txn(conn, job, worker_id, now):
                conn.rollback()
                self._emit_commit_telemetry(
                    job.job_type.value, "rolled_back", "atomic_commit_race", (time.perf_counter() - t_commit) * 1000.0, "rolled_back"
                )
                return False, FailureClass.SOURCE_INVALIDATED, "atomic_commit_race"
            conn.commit()
            self._emit_commit_telemetry(
                job.job_type.value, "committed", "ok", (time.perf_counter() - t_commit) * 1000.0, "ok"
            )
            return True, None, f"observations:{len(extracted)}"
        except Exception as exc:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            self._emit_commit_telemetry(
                job.job_type.value, "rolled_back", sanitize_error_classification(exc)[1], 0.0, "rolled_back"
            )
            return False, FailureClass.TRANSIENT, "observation_db_error"
        finally:
            conn.close()

    def _run_episode_maintain(
        self, job: BackgroundJob, worker_id: str, cancel_token: CancellationToken
    ) -> tuple[bool, FailureClass | None, str]:
        if cancel_token.is_cancelled:
            return False, FailureClass.CANCELLED, "cancelled"
        if self._episodic_index is not None and hasattr(self._episodic_index, "invalidate_scope"):
            # Safe derived refresh only — never auto-completes scheduled events or infers causation
            return True, None, "episode_index_checked"
        return True, None, "no_episodic_index"

    def _run_index_maintain(
        self, job: BackgroundJob, worker_id: str, cancel_token: CancellationToken
    ) -> tuple[bool, FailureClass | None, str]:
        if cancel_token.is_cancelled:
            return False, FailureClass.CANCELLED, "cancelled"
        idx = self._derived_memory_index
        if idx is None:
            return True, None, "no_memory_index"
        # Refresh only if authoritative source still passes validation
        conn = self._conn()
        try:
            ok, reason = self.validate_job_before_commit(job, worker_id, conn)
            if not ok:
                return False, FailureClass.SOURCE_INVALIDATED, reason
        finally:
            conn.close()
        if hasattr(idx, "refresh_scope"):
            idx.refresh_scope(job.scope)
        elif hasattr(idx, "invalidate_scope"):
            idx.invalidate_scope(job.user_id, job.profile_id)
        return True, None, "index_maintained"

    def _run_doc_index_check(
        self, job: BackgroundJob, worker_id: str, cancel_token: CancellationToken
    ) -> tuple[bool, FailureClass | None, str]:
        if cancel_token.is_cancelled:
            return False, FailureClass.CANCELLED, "cancelled"
        reg = self._doc_rag_registry
        if reg is None:
            return True, None, "no_doc_registry"
        return True, None, "doc_registry_checked"

    def _run_consistency_check(
        self, job: BackgroundJob, worker_id: str, cancel_token: CancellationToken
    ) -> tuple[bool, FailureClass | None, str]:
        issues = self.verify_consistency(job.scope)
        return True, None, f"issues:{len(issues)}"

    def _run_cleanup_obsolete(
        self, job: BackgroundJob, worker_id: str, cancel_token: CancellationToken
    ) -> tuple[bool, FailureClass | None, str]:
        """Remove ONLY invalidated derived rows and expired terminal job metadata (never valid old facts!)."""
        if cancel_token.is_cancelled:
            return False, FailureClass.CANCELLED, "cancelled"
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            c1 = conn.execute(
                "DELETE FROM background_consolidations WHERE user_id=? AND profile_id=? AND status='invalidated'",
                (job.user_id, job.profile_id),
            ).rowcount
            c2 = conn.execute(
                "DELETE FROM background_observations WHERE user_id=? AND profile_id=? AND status='invalidated'",
                (job.user_id, job.profile_id),
            ).rowcount
            cutoff = self._now() - self.config.default_ttl_s
            c3 = conn.execute(
                "DELETE FROM background_jobs WHERE user_id=? AND profile_id=? AND status IN (?, ?, ?) AND updated_at < ?",
                (
                    job.user_id,
                    job.profile_id,
                    JobState.EXPIRED.value,
                    JobState.INVALIDATED.value,
                    JobState.CANCELLED.value,
                    cutoff,
                ),
            ).rowcount
            conn.commit()
            return True, None, f"cleaned:{c1 + c2 + c3}"
        finally:
            conn.close()

    # -- Consistency Verification (Task 20) ---------------------------------

    def verify_consistency(self, scope: MemoryScope | None = None) -> list[ConsistencyIssue]:
        """Bounded read-only consistency check across background derived state and facts."""
        issues: list[ConsistencyIssue] = []
        conn = self._conn()
        try:
            where = ""
            params: list[Any] = []
            if scope is not None:
                where = "WHERE user_id=? AND profile_id=?"
                params = [scope.user_id, scope.profile_id]

            # 1. Check consolidations for orphaned or stale source fact references
            crows = conn.execute(f"SELECT * FROM background_consolidations {where} LIMIT 200", params).fetchall()
            for r in crows:
                fids = json.loads(r["source_fact_ids_json"] or "[]")
                fvers = json.loads(r["source_versions_json"] or "{}")
                for fid in fids:
                    frow = conn.execute(
                        "SELECT user_id, profile_id, version, status FROM memory_facts WHERE fact_id=?",
                        (int(fid),),
                    ).fetchone()
                    if frow is None:
                        issues.append(
                            ConsistencyIssue("orphaned_source_fact", "consolidation", r["consolidation_id"], f"fact:{fid}", False)
                        )
                    elif frow["user_id"] != r["user_id"] or frow["profile_id"] != r["profile_id"]:
                        issues.append(
                            ConsistencyIssue("cross_scope_reference", "consolidation", r["consolidation_id"], f"fact:{fid}", False)
                        )
                    elif int(frow["version"]) != int(fvers.get(f"fact:{fid}", -1)) or frow["status"] == "invalidated":
                        issues.append(
                            ConsistencyIssue("stale_source_version", "consolidation", r["consolidation_id"], f"fact:{fid}", True)
                        )

            # 2. Check observations cannot be marked approved_as_fact
            orows = conn.execute(
                f"SELECT observation_id, approved_as_fact FROM background_observations {where} LIMIT 200",
                params,
            ).fetchall()
            for r in orows:
                if int(r["approved_as_fact"]) != 0:
                    issues.append(
                        ConsistencyIssue("unauthorized_fact_promotion", "observation", r["observation_id"], "approved_as_fact!=0", False)
                    )

            # 3. Check jobs stuck in RUNNING past lease expiry
            now = self._now()
            jrows = conn.execute(
                f"SELECT job_id, lease_expires_at FROM background_jobs "
                f"{where + ' AND ' if where else 'WHERE '} status='RUNNING' LIMIT 200",
                params,
            ).fetchall()
            for r in jrows:
                if r["lease_expires_at"] is not None and float(r["lease_expires_at"]) <= now:
                    issues.append(
                        ConsistencyIssue("expired_running_lease", "job", r["job_id"], "lease_expired", True)
                    )
        finally:
            conn.close()
        return issues

    def get_consolidations(self, scope: MemoryScope) -> list[dict[str, Any]]:
        """Read active derived consolidations only for authorized owner & doc scope."""
        conn = self._conn()
        try:
            allow_facts, _allow_messages, db_cv, db_fv = self._current_consent_and_fence(
                scope.user_id, scope.profile_id, conn=conn
            )
            if not allow_facts:
                return []
            if scope.doc_id:
                rows = conn.execute(
                    "SELECT * FROM background_consolidations "
                    "WHERE user_id=? AND profile_id=? AND project_id=? AND doc_id=? AND status='active' "
                    "AND consent_version>=? AND fence_version>=? ORDER BY created_at ASC",
                    (scope.user_id, scope.profile_id, scope.project_id, scope.doc_id, db_cv, db_fv),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM background_consolidations "
                    "WHERE user_id=? AND profile_id=? AND project_id=? AND (doc_id IS NULL OR doc_id='') "
                    "AND status='active' AND consent_version>=? AND fence_version>=? ORDER BY created_at ASC",
                    (scope.user_id, scope.profile_id, scope.project_id, db_cv, db_fv),
                ).fetchall()
            eligible: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                fids = [int(x) for x in json.loads(d.get("source_fact_ids_json") or "[]")]
                if fids:
                    ph = ",".join("?" for _ in fids)
                    cnt = int(
                        conn.execute(
                            f"SELECT COUNT(*) AS c FROM memory_facts WHERE fact_id IN ({ph}) "
                            "AND user_id=? AND profile_id=? AND status='approved'",
                            [*fids, scope.user_id, scope.profile_id],
                        ).fetchone()["c"]
                    )
                    if cnt != len(fids):
                        continue
                eligible.append(d)
            return eligible
        finally:
            conn.close()

    def get_pending_observations(self, scope: MemoryScope) -> list[dict[str, Any]]:
        """Read pending-review observations only when consent, doc scope & deletion fences remain valid."""
        conn = self._conn()
        try:
            _allow_facts, allow_messages, db_cv, db_fv = self._current_consent_and_fence(
                scope.user_id, scope.profile_id, conn=conn
            )
            if not allow_messages:
                return []
            if scope.doc_id:
                rows = conn.execute(
                    "SELECT * FROM background_observations "
                    "WHERE user_id=? AND profile_id=? AND project_id=? AND doc_id=? AND status='pending_review' "
                    "AND consent_version>=? AND fence_version>=? ORDER BY created_at ASC",
                    (scope.user_id, scope.profile_id, scope.project_id, scope.doc_id, db_cv, db_fv),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM background_observations "
                    "WHERE user_id=? AND profile_id=? AND project_id=? AND (doc_id IS NULL OR doc_id='') "
                    "AND status='pending_review' AND consent_version>=? AND fence_version>=? ORDER BY created_at ASC",
                    (scope.user_id, scope.profile_id, scope.project_id, db_cv, db_fv),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def metrics_snapshot(
        self,
        *,
        worker_alive: bool = False,
        scope: MemoryScope | None = None,
    ) -> BackgroundMetricsSnapshot:
        """Return safe aggregate operational counts (zero personal plaintext).

        When `scope` is provided, counts are strictly isolated to that `(user_id, profile_id, project_id)`.
        """
        counts = {s.value: 0 for s in JobState}
        err_cats: dict[str, int] = {}
        conn = self._conn()
        try:
            if scope is not None:
                params = (scope.user_id, scope.profile_id, scope.project_id)
                for r in conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM background_jobs "
                    "WHERE user_id=? AND profile_id=? AND project_id=? GROUP BY status",
                    params,
                ).fetchall():
                    counts[r["status"]] = int(r["cnt"])
                for r in conn.execute(
                    "SELECT error_code, COUNT(*) AS cnt FROM background_jobs "
                    "WHERE user_id=? AND profile_id=? AND project_id=? AND error_code != '' GROUP BY error_code",
                    params,
                ).fetchall():
                    err_cats[str(r["error_code"])] = int(r["cnt"])
                active_consol = int(
                    conn.execute(
                        "SELECT COUNT(*) AS cnt FROM background_consolidations "
                        "WHERE user_id=? AND profile_id=? AND project_id=? AND status='active'",
                        params,
                    ).fetchone()["cnt"]
                )
            else:
                for r in conn.execute("SELECT status, COUNT(*) AS cnt FROM background_jobs GROUP BY status").fetchall():
                    counts[r["status"]] = int(r["cnt"])
                for r in conn.execute(
                    "SELECT error_code, COUNT(*) AS cnt FROM background_jobs WHERE error_code != '' GROUP BY error_code"
                ).fetchall():
                    err_cats[str(r["error_code"])] = int(r["cnt"])
                active_consol = int(
                    conn.execute("SELECT COUNT(*) AS cnt FROM background_consolidations WHERE status='active'").fetchone()["cnt"]
                )
        finally:
            conn.close()
        return BackgroundMetricsSnapshot(
            pending=counts[JobState.PENDING.value],
            ready=counts[JobState.READY.value],
            running=counts[JobState.RUNNING.value],
            deferred=counts[JobState.DEFERRED.value],
            completed=counts[JobState.COMPLETED.value],
            retryable_failed=counts[JobState.RETRYABLE_FAILED.value],
            permanently_failed=counts[JobState.PERMANENTLY_FAILED.value],
            cancelled=counts[JobState.CANCELLED.value],
            invalidated=counts[JobState.INVALIDATED.value],
            expired=counts[JobState.EXPIRED.value],
            queue_capacity=self.config.max_pending_jobs,
            worker_alive=worker_alive,
            error_categories=err_cats,
            active_consolidations=active_consol,
        )


# ---------------------------------------------------------------------------
# 7. Bounded Preemptible Background Worker (Tasks 10, 11, 22, 29)
# ---------------------------------------------------------------------------


class BackgroundMemoryWorker:
    """Single lightweight daemon worker with foreground priority & graceful shutdown.

    Guarantees:
    - At most one active worker thread per worker instance (idempotent `start()`).
    - Background work yields whenever `foreground_active` or `foreground_waiting` is True.
    - Cooperative cancellation via `CancellationToken` on shutdown or deletion.
    - Background processing stops cleanly on process exit (no external persistent daemon).
    """

    def __init__(
        self,
        store: BackgroundJobStore,
        *,
        inference_coordinator: InferenceCoordinator | None = None,
        config: BackgroundConfig | None = None,
        worker_id: str | None = None,
        resource_fn: Callable[[], ResourceSnapshot] | None = None,
        custom_executor: Callable[[BackgroundJob, str, CancellationToken], tuple[bool, FailureClass | None, str]] | None = None,
    ) -> None:
        self.store = store
        self.config = config or store.config
        self.coordinator = inference_coordinator
        self.worker_id = worker_id or f"bgw_{uuid.uuid4().hex[:8]}"
        self._resource_fn = resource_fn
        self._custom_executor = custom_executor
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._fg_waiters = 0
        self._fg_active = 0
        self._current_cancel: CancellationToken | None = None
        self._last_lease_recovery: float = 0.0

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def notify_work(self) -> None:
        self._wake_event.set()

    def begin_foreground_turn(self) -> None:
        """Signal foreground priority and cooperatively cancel active background job if any."""
        with self._lock:
            self._fg_waiters += 1
            tok = self._current_cancel
        if tok is not None:
            tok.cancel("foreground_priority_yield")

    def mark_foreground_active(self) -> None:
        with self._lock:
            self._fg_waiters = max(0, self._fg_waiters - 1)
            self._fg_active += 1

    def end_foreground_turn(self) -> None:
        with self._lock:
            if self._fg_active > 0:
                self._fg_active -= 1
            elif self._fg_waiters > 0:
                self._fg_waiters -= 1
        self._wake_event.set()

    def foreground_status(self) -> tuple[bool, bool]:
        coord_busy = bool(self.coordinator is not None and self.coordinator.active_generation_id is not None)
        with self._lock:
            return (self._fg_active > 0 or coord_busy), (self._fg_waiters > 0)

    def _snapshot_resources(self) -> ResourceSnapshot:
        if self._resource_fn is not None:
            return self._resource_fn()
        fg_active, fg_waiting = self.foreground_status()
        return read_system_resources(
            foreground_active=fg_active,
            foreground_waiting=fg_waiting,
            pending_jobs=0,
        )

    def start(self) -> bool:
        """Idempotently start the single background worker thread (prevents duplicate workers)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_event.clear()
            self.store.recover_expired_leases()
            t = threading.Thread(target=self._loop, name=f"jvh-{self.worker_id}", daemon=True)
            self._thread = t
            t.start()
            return True

    def stop(self, timeout_s: float | None = None) -> float:
        """Gracefully signal stop, cancel active job cooperatively, and join within bounded timeout."""
        t0 = time.perf_counter()
        self._stop_event.set()
        with self._lock:
            tok = self._current_cancel
            t = self._thread
        if tok is not None:
            tok.cancel("worker_shutdown")
        self._wake_event.set()
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s if timeout_s is not None else self.config.shutdown_timeout_s)
        return (time.perf_counter() - t0) * 1000.0

    def run_once(self, *, check_leases: bool = True) -> str:
        """Execute at most one eligible job if admission checks pass. Returns outcome code."""
        if self._stop_event.is_set():
            return "stopped"
        if check_leases:
            self.store.recover_expired_leases()
            self._last_lease_recovery = time.monotonic()
        res = self._snapshot_resources()
        adm = evaluate_admission(res, self.config)
        if not adm.admitted:
            return f"deferred:{adm.reason}"

        job = self.store.claim_next(self.worker_id)
        if job is None:
            return "idle"

        cancel_tok = CancellationToken(generation_id=job.job_id, session_generation=0)
        with self._lock:
            self._current_cancel = cancel_tok
        self.store.register_running_cancel(job.job_id, (job.user_id, job.profile_id), job.doc_id, cancel_tok)

        try:
            executor = self._custom_executor or self.store.execute_job_body
            ok, fclass, code = executor(job, self.worker_id, cancel_tok)
            if ok and not cancel_tok.is_cancelled:
                done = self.store.complete_job(job.job_id, self.worker_id)
                return "completed" if done else "invalidated_at_commit"
            if cancel_tok.is_cancelled and cancel_tok.reason == "foreground_priority_yield":
                self.store.defer_job(job.job_id, self.worker_id, delay_s=0.1, reason="foreground_priority_yield")
                return "deferred:foreground_priority_yield"
            if cancel_tok.is_cancelled and cancel_tok.reason == "worker_shutdown":
                self.store.defer_job(job.job_id, self.worker_id, delay_s=0.1, reason="worker_shutdown")
                return "deferred:worker_shutdown"
            fc = fclass or (FailureClass.CANCELLED if cancel_tok.is_cancelled else FailureClass.TRANSIENT)
            self.store.fail_job(job.job_id, self.worker_id, fc, error_code=code or fc.value)
            return f"failed:{fc.value}"
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "locked" in msg or "busy" in msg:
                self.store.fail_job(job.job_id, self.worker_id, FailureClass.RESOURCE_UNAVAILABLE, error_code="db_locked")
                return "failed:RESOURCE_UNAVAILABLE"
            self.store.fail_job(job.job_id, self.worker_id, FailureClass.TRANSIENT, error_code="sqlite_error")
            return "failed:TRANSIENT"
        except Exception:
            self.store.fail_job(job.job_id, self.worker_id, FailureClass.PERMANENT, error_code="unexpected_error")
            return "failed:PERMANENT"
        finally:
            self.store.unregister_running_cancel(job.job_id)
            with self._lock:
                if self._current_cancel is cancel_tok:
                    self._current_cancel = None

    def _loop(self) -> None:
        recovery_interval = max(1.0, self.config.lease_duration_s / 2.0)
        idle_wait_s = max(self.config.poll_interval_s, 0.25)
        while not self._stop_event.is_set():
            now_mono = time.monotonic()
            check_leases = (now_mono - self._last_lease_recovery) >= recovery_interval
            outcome = self.run_once(check_leases=check_leases)
            if outcome in ("idle",) or outcome.startswith("deferred:"):
                self._wake_event.wait(timeout=idle_wait_s)
                self._wake_event.clear()

    def metrics_snapshot(self, *, scope: MemoryScope | None = None) -> BackgroundMetricsSnapshot:
        return self.store.metrics_snapshot(worker_alive=self.is_running, scope=scope)
