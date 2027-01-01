"""Unified Conversational Intelligence Pipeline for JVH Human AI.

Shared by both CLI (`main.py`) and Streamlit UI (`app.py` / `rag.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import inspect
import os
import queue
import re
import threading
from collections import OrderedDict
import time
from typing import Any, Callable
import uuid

try:
    import ollama  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - optional in pure-stdlib test envs
    ollama = None  # type: ignore[assignment]

from .capabilities import CapabilityRegistry
from .config import (
    MAX_GROUNDING_RETRIES,
    MAX_VALIDATOR_RETRIES,
    RAG_BM25_MIN_SCORE,
    RAG_BM25_STRONG_SCORE,
    RAG_MIN_SCORE,
    RAG_STRONG_SCORE,
    RAG_TOP_K,
    ModelCapabilities,
    RuntimeConfig,
    RuntimeConfigError,
    assess_resource_pressure,
    build_chat_options,
    get_runtime_config,
    probe_ollama_runtime,
    validate_ollama_host,
    validate_runtime_config,
)
from .contracts import (
    ConversationRequest,
    ConversationResponse,
    EvidenceProvenance,
    RoutingSummary,
)
from .dialogue_state import (
    AnswerCompletionState,
    DialogueStateStore,
    TransitionType,
    classify_transition,
    render_dialogue_state_context,
)
from .context_budget import (
    ContextBudgetManager,
    allocate_document_evidence,
    build_static_prefix_cache_key,
    classify_context_mode,
    select_relevant_history,
)
from .language import normalize_query_for_retrieval, normalize_unicode
from .observability import (
    SCHEMA_VERSION,
    ObservabilityConfig,
    ObservabilityStore,
    TelemetryEventType,
    config_fingerprint,
    new_trace_id,
    read_host_swap_used_mb,
    read_process_rss_mb,
    sanitize_reason_code,
    utc_now_iso,
)
from .background import (
    BackgroundConfig,
    BackgroundJob,
    BackgroundJobStore,
    BackgroundMemoryWorker,
    BackgroundMetricsSnapshot,
    JobType,
)
from .streaming import (
    BoundedStreamBuffer,
    CancellationToken,
    ContinuationManager,
    DeliveryTier,
    IncrementalUtf8Decoder,
    InferenceCoordinator,
    InterruptionKind,
    ResponseLifecycle,
    ResponseState,
    SessionGenerationCoordinator,
    StreamEvent,
    StreamEventGuard,
    StreamEventType,
    ThinkingTagFilter,
    build_semantic_continuation_prompt,
    classify_interruption,
    deduplicate_continuation_output,
    make_id,
    safely_close_interrupted_structure,
    select_delivery_tier,
)
from .memory import (
    DeletionRequest,
    DeletionScope,
    DeletionStatus,
    MemoryConsentError,
    MemoryIdentityError,
    MemoryProvenance,
    MemoryRecord,
    MemoryScope,
    MemoryStore,
    extract_correction_overrides,
    extract_user_name,
    format_memory_prompt_block,
    generate_ephemeral_identity,
    trim_history_to_budget,
)
from .episodic import (
    DerivedEpisodicIndex,
    EpisodicMemoryStore,
    format_episodic_prompt_block,
)
from .doc_rag import (
    DerivedDocumentIndexRegistry,
    RetrievalPlan,
    RetrievalStrategy,
    build_retrieval_plan,
)
from .reasoning import (
    EvidenceChain,
    EvidenceNode,
    ReasoningCacheRegistry,
    build_evidence_chain,
    build_reasoning_plan,
    format_evidence_chain_prompt_block,
    run_multihop_document_retrieval,
    run_multihop_memory_retrieval,
    validate_multihop_answer,
)
from book_intelligence import detect_literary_dimensions, sort_hits_chronologically
from .memory_retrieval import (
    DerivedMemoryIndex,
    RetrievalBudget,
    SemanticMemoryQuery,
    format_retrieved_memory_block,
    retrieve_memories,
)
from .memory_gate import MemoryAction, evaluate_and_execute
from .intent import classify_intent
from .prompts import build_system_prompt_with_spec, build_user_content
from .router import RouteDecision, route_message
from .temporal import (
    ClockProvider,
    is_time_sensitive_external_query,
)
from .tools import RunContext, try_deterministic_tool
from .writing import (
    WritingMode,
    parse_writing_task,
    resolve_tone_preset,
    validate_writing_output,
)
from .validators import (
    check_false_capability_claim,
    check_meaning_diff,
    check_reversion,
    classify_claim_support,
    clean_contradictory_abstention,
    detect_evidence_conflicts,
    detect_identity_theft,
    detect_prompt_injection_in_hits,
    detect_repetition_loop,
    detect_script_mismatch,
    detect_user_echo,
    validate_emotional_and_safety,
    validate_social_policy,
    validate_unicode_and_scripts,
    extract_cited_pages,
    normalize_prose_whitespace,
    strip_fake_wordcount,
    strip_invalid_citations,
    strip_upbeat_emojis,
)

RetrieveFn = Callable[[str, str, int], list[dict[str, Any]]]
MetadataFn = Callable[[str, str], str]

_DOC_META_RE = re.compile(
    r"\b(?:how\s+many|number\s+of|total|count\s+of|kitne|kitni)\s+(?:pdf\s+|book\s+|indexed\s+)?(?:pages?|chapters?|chepters?|chunks?)\b",
    re.I,
)


def _rewrite_query_with_history(query: str, history: list[dict[str, str]] | None) -> str:
    """Lightweight context-aware query rewrite for pronoun/deictic book follow-ups."""
    if not history:
        return query
    low = query.lower()
    needs_context = bool(
        re.search(r"\b(it|that|this|he|his|she|her|they|their|more|else|again|uska|uski)\b", low)
        and len(query.split()) <= 10
    )
    if not needs_context:
        return query
    for msg in reversed(history[-4:]):
        if msg.get("role") == "user" and msg.get("content"):
            prev = msg["content"].strip()
            if len(prev.split()) >= 3 and prev.lower() != low:
                return f"{prev} — {query}"
    return query


def _dense_score(hit: dict[str, Any]) -> float | None:
    """Return dense cosine similarity ONLY — never fall back to an RRF score!"""
    if "dense_score" in hit:
        val = hit.get("dense_score")
        return float(val) if val is not None else None
    # Explicit RRF/BM25-only hit without dense_score must NOT treat `score` as cosine similarity
    if "rrf_score" in hit or "bm25_score" in hit or hit.get("has_dense") is False:
        return None
    if "score" in hit and hit.get("score") is not None:
        return float(hit["score"])
    return None


def _bm25_score(hit: dict[str, Any]) -> float:
    """Return raw Okapi BM25 score (0.0 if absent)."""
    val = hit.get("bm25_score")
    return float(val) if val is not None else 0.0


def _candidate_is_relevant(hit: dict[str, Any], *, require_strong: bool = False) -> bool:
    """Per-candidate relevance check keeping dense cosine and sparse BM25 on separate scales.

    - Dense channel: compared ONLY against RAG_STRONG_SCORE / RAG_MIN_SCORE (cosine similarity).
    - Sparse channel: compared ONLY against RAG_BM25_STRONG_SCORE / RAG_BM25_MIN_SCORE (Okapi BM25).
    - RRF score: used for ranking ONLY, never for relevance gating.
    """
    d_sc = _dense_score(hit)
    b_sc = _bm25_score(hit)
    d_thresh = RAG_STRONG_SCORE if require_strong else RAG_MIN_SCORE
    b_thresh = RAG_BM25_STRONG_SCORE if require_strong else RAG_BM25_MIN_SCORE

    if d_sc is not None and d_sc >= d_thresh:
        return True
    if b_sc >= b_thresh:
        return True
    # Also allow a slightly lower sparse hit only if explicitly marked as a BM25 hit AND has lexical support
    if not require_strong and hit.get("has_bm25") and b_sc >= RAG_BM25_MIN_SCORE:
        return True
    if not require_strong and hit.get("chapter_scoped_match"):
        return True
    return False


def _abstain_message(language: str, explicit_language: str | None) -> str:
    target = explicit_language or language
    if target == "hindi":
        return "मुझे अपलोड की गई किताब में यह जानकारी नहीं मिली।"
    if target == "hinglish":
        return "Mujhe uploaded book mein is sawal ki sufficient jaankari nahi mili."
    return "I could not find this information in the uploaded book."


def scrub_history_for_forgotten(
    history: list[dict[str, str]] | None,
    redaction_terms: set[str] | tuple[str, ...],
) -> tuple[list[dict[str, str]], int]:
    """Redact forgotten personal sentinel values from active in-memory history before prompt assembly.

    Returns `(scrubbed_history, redacted_message_count)`. Never mutates the caller's list in place.
    """
    if not history or not redaction_terms:
        return list(history or []), 0
    # Longest terms first to avoid partial overlapping replacements; word-boundary safe for short tokens.
    terms = sorted({t.strip() for t in redaction_terms if t and len(t.strip()) >= 2}, key=len, reverse=True)
    if not terms:
        return list(history), 0
    pattern = re.compile(
        "|".join(re.escape(t) if len(t) >= 4 else rf"\b{re.escape(t)}\b" for t in terms),
        re.IGNORECASE,
    )
    scrubbed: list[dict[str, str]] = []
    count = 0
    for msg in history:
        content = msg.get("content") or ""
        if content and pattern.search(content):
            # Drop the matching line/message content cleanly by replacing with an opaque placeholder.
            new_content = pattern.sub("[forgotten]", content)
            new_msg = dict(msg)
            new_msg["content"] = new_content
            scrubbed.append(new_msg)
            count += 1
        else:
            scrubbed.append(msg)
    return scrubbed, count


def _dedupe_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, int, str]] = set()
    out: list[dict[str, Any]] = []
    for h in hits:
        doc_key = str(h.get("doc_id") or "")
        sig = (doc_key, int(h.get("page", 0)), (h.get("text") or "")[:100])
        if sig not in seen:
            seen.add(sig)
            out.append(h)
    return out


# Explicit allowlist for public ConversationResponse.metrics["memory_events"] (never leak deleted plaintext).
_PUBLIC_MEMORY_EVENT_FIELDS = frozenset({
    "action",
    "predicate",
    "ok",
    "status",
    "removed",
    "retained_notice",
})


def _sanitize_memory_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only explicitly allowlisted non-sensitive metadata fields for public metrics."""
    return [
        {k: v for k, v in ev.items() if k in _PUBLIC_MEMORY_EVENT_FIELDS}
        for ev in (events or [])
        if isinstance(ev, dict)
    ]


@dataclass(frozen=True)
class ValidatedHistory:
    """Canonical authorization-aware, deletion-fence-validated history boundary (Phase 07.2).

    Every history-dependent consumer in `ConversationalPipeline.handle()` MUST consume
    `validated.messages` instead of raw `request.history`.
    """

    messages: tuple[dict[str, str], ...]
    provenance: str  # "caller_clean" | "caller_scrubbed" | "canonical_post_deletion" | "invalidated_empty"
    owner_tainted: bool
    caller_invalidated: bool
    redacted_count: int
    db_fence_version: int
    warnings: tuple[str, ...] = ()


@dataclass
class TurnContext:
    """Authoritative turn-local context eligibility and invalidation state (Phase 07.4).

    Every outgoing model request (initial generation and corrective retries) is validated
    against its own isolated `TurnContext` — never against mutable shared fields such as
    `_clean_session_fences`.
    """

    turn_id: str
    user_id: str
    profile_id: str
    conversation_id: str
    project_id: str
    doc_id: str
    base_fence_version: int
    validated_fence_version: int
    history_snapshot: tuple[dict[str, str], ...]
    history_provenance: str
    owner_tainted: bool
    memory_snapshot: dict[str, str] = field(default_factory=dict)
    memory_records: tuple[MemoryRecord, ...] = ()
    memory_block: str = ""
    consent_version: int = 0
    facts_allowed: bool = False
    incomplete_deletion: bool = False
    context_generation: int = 1
    status: str = "VALIDATED"  # VALIDATED | STALE | REBUILD_REQUIRED | REVALIDATED | DISPATCHED | ABORTED
    rebuild_count: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def owner_key(self) -> tuple[str, str]:
        return (self.user_id.strip(), self.profile_id.strip())


class ConversationalPipeline:
    """Single source of truth for routing, conditional RAG, prompting, generation, and validation."""

    def __init__(
        self,
        *,
        model: str | None = None,
        ollama_host: str | None = None,
        config: RuntimeConfig | None = None,
        capabilities: ModelCapabilities | None = None,
        user_id: str | None = None,
        profile_id: str | None = None,
        memory_store: MemoryStore | None = None,
        retrieve_fn: RetrieveFn | None = None,
        metadata_fn: MetadataFn | None = None,
        clock: ClockProvider | None = None,
        observability: ObservabilityStore | None = None,
    ) -> None:
        base_cfg = config or get_runtime_config()
        resolved_model = model if model is not None else base_cfg.model_name
        resolved_host = ollama_host if ollama_host is not None else base_cfg.ollama_host
        host_err = validate_ollama_host(resolved_host)
        if host_err:
            raise RuntimeConfigError(host_err)
        self.config = RuntimeConfig(
            ollama_host=resolved_host,
            model_name=resolved_model,
            request_timeout_s=base_cfg.request_timeout_s,
            keep_alive=base_cfg.keep_alive,
            num_ctx=base_cfg.num_ctx,
            max_safe_num_ctx=base_cfg.max_safe_num_ctx,
            repeat_penalty=base_cfg.repeat_penalty,
            repeat_last_n=base_cfg.repeat_last_n,
            top_p=base_cfg.top_p,
            top_k=base_cfg.top_k,
            think_default=base_cfg.think_default,
            enable_selective_thinking=base_cfg.enable_selective_thinking,
            num_thread=base_cfg.num_thread,
            num_batch=base_cfg.num_batch,
            profile_name=base_cfg.profile_name,
            deterministic_social_fast_path=base_cfg.deterministic_social_fast_path,
            resource_adaptation_enabled=base_cfg.resource_adaptation_enabled,
            cache_max_entries=base_cfg.cache_max_entries,
            min_free_ram_mb=base_cfg.min_free_ram_mb,
            critic_mode=base_cfg.critic_mode,
            critic_debug=base_cfg.critic_debug,
            mode_budgets=dict(base_cfg.mode_budgets),
        )
        cfg_ok, cfg_errors, _ = validate_runtime_config(self.config)
        if not cfg_ok:
            raise RuntimeConfigError("; ".join(cfg_errors))
        self.model = resolved_model
        self.ollama_host = resolved_host
        eph_uid, eph_pid, _eph_cid = generate_ephemeral_identity(prefix="pipe")
        self.user_id = (user_id or "").strip() or eph_uid
        self.profile_id = (profile_id or "").strip() or eph_pid
        self.memory = memory_store or MemoryStore()
        self.memory_index = DerivedMemoryIndex(self.memory, register_deletion_handler=True)
        # Phase 18: lightweight episodic index & store (backed by existing MemoryStore.episodes)
        self.episodic_index = DerivedEpisodicIndex(self.memory, register_deletion_handler=True)
        self.episodic_store = EpisodicMemoryStore(self.memory, derived_index=self.episodic_index, clock=clock)
        # Phase 19: versioned document RAG registry with Phase 07 deletion-epoch fencing
        self.doc_rag_registry = DerivedDocumentIndexRegistry()
        self.memory.register_derived_deletion_handler("doc_rag_index", self.doc_rag_registry.handle_memory_deletion)
        # Phase 20: multi-hop reasoning cache invalidation registry
        self.reasoning_registry = ReasoningCacheRegistry()
        self.memory.register_derived_deletion_handler("reasoning_cache", self.reasoning_registry.handle_memory_deletion)
        self._last_book_hash: dict[tuple[str, str, str], str | None] = {}
        self._default_allow_episodes: bool = False
        self._retrieve_fn = retrieve_fn
        self._metadata_fn = metadata_fn
        self._capabilities: ModelCapabilities | None = capabilities
        if ollama is None:
            raise ModuleNotFoundError(
                "The 'ollama' Python package is required to instantiate ConversationalPipeline. "
                "Install runtime dependencies via `pip install -r requirements.txt`."
            )
        self._client = ollama.Client(host=resolved_host, timeout=self.config.request_timeout_s)
        # Ephemeral, in-memory-only redaction terms per (user_id, profile_id). Never persisted to disk or logs.
        self._forgotten_terms: dict[tuple[str, str], set[str]] = {}
        # Concept A vs B vs C (Phase 07.2):
        # - `_clean_session_fences`: fences created *in-process* for owners that started untainted (db_fv == 0).
        # - `_restart_tainted_owners`: owners for which a pre-existing or out-of-band deletion fence was observed;
        #   arbitrary caller-supplied history is NEVER trusted again for these owners during this process lifetime.
        # - `_canonical_turns`: bounded process-local buffer of fresh turns accepted & answered by this pipeline
        #   strictly AFTER the latest fence event, keyed by (user_id, profile_id, project_id, doc_id, conversation_id).
        self._clean_session_fences: dict[tuple[str, str], int] = {}
        self._restart_tainted_owners: set[tuple[str, str]] = set()
        self._canonical_turns: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = {}
        # Protects in-process shared mutable state only; never held across SQLite writes or LLM calls.
        self._state_lock = threading.RLock()
        # Authoritative lightweight dialogue-state store (Phase 08).
        self.dialogue_state_store = DialogueStateStore()
        # Authoritative dynamic context-budget manager (Phase 15).
        self.budget_manager = ContextBudgetManager()
        # Injectable deterministic clock & timezone provider (Phase 16).
        self.clock = clock or ClockProvider()
        # Phase 21: unified response lifecycle, generation supersession, inference coordination & continuation.
        self.generation_coordinator = SessionGenerationCoordinator()
        self.inference_coordinator = InferenceCoordinator()
        self.continuation_manager = ContinuationManager()
        self.observability = observability or ObservabilityStore(ObservabilityConfig.from_env())
        # Phase 22: bounded, durable, preemptible background memory maintenance (zero plaintext payloads).
        self.background_store = BackgroundJobStore(
            self.memory,
            config=BackgroundConfig(),
            register_deletion_handler=True,
            derived_memory_index=self.memory_index,
            episodic_index=self.episodic_index,
            doc_rag_registry=self.doc_rag_registry,
            observability=self.observability,
        )
        self.background_worker = BackgroundMemoryWorker(
            self.background_store,
            inference_coordinator=self.inference_coordinator,
        )

    def background_metrics(self, *, scope: MemoryScope | None = None) -> BackgroundMetricsSnapshot:
        """Return safe aggregate operational background-queue counts (zero plaintext)."""
        return self.background_worker.metrics_snapshot(scope=scope)

    def observability_summary(
        self,
        *,
        scope: MemoryScope | None = None,
        authorized_global: bool = False,
    ) -> dict[str, Any]:
        """Return non-identifying aggregate observability summary (zero raw content)."""
        return self.observability.aggregate_summary(scope=scope, authorized_global=authorized_global)

    def wipe_observability(self) -> int:
        """Delete local telemetry files and reset dropped-event counter."""
        return self.observability.wipe()

    def enqueue_background_maintenance(
        self,
        job_type: JobType,
        scope: MemoryScope,
        source_refs: Sequence[str] = (),
        *,
        source_versions: dict[str, int] | None = None,
        priority: int = 50,
    ) -> BackgroundJob | None:
        """Safely enqueue an eligible background maintenance job without blocking foreground."""
        try:
            job = self.background_store.enqueue(
                job_type,
                scope,
                source_refs,
                source_versions=source_versions,
                priority=priority,
            )
            if not assess_resource_pressure(self.config).get("defer_background"):
                self.background_worker.notify_work()
            return job
        except (PermissionError, ValueError, RuntimeError):
            return None

    def close(self) -> None:
        """Gracefully stop background maintenance & critic workers and release resources."""
        self._stop_critic_worker()
        if getattr(self, "background_worker", None) is not None:
            self.background_worker.stop()
        if getattr(self, "memory_index", None) is not None:
            self.memory_index.close()
        if getattr(self, "memory", None) is not None and hasattr(self.memory, "close"):
            self.memory.close()

    _MAX_CANONICAL_MESSAGES = 20
    _MAX_CONTEXT_REBUILDS = 2

    def _is_owner_tainted(self, owner_key: tuple[str, str]) -> bool:
        with self._state_lock:
            return owner_key in self._restart_tainted_owners

    def _taint_owner(self, owner_key: tuple[str, str]) -> None:
        with self._state_lock:
            self._restart_tainted_owners.add(owner_key)

    def _get_clean_fence(self, owner_key: tuple[str, str]) -> int:
        with self._state_lock:
            return self._clean_session_fences.get(owner_key, 0)

    def _get_forgotten_terms(self, owner_key: tuple[str, str]) -> set[str]:
        with self._state_lock:
            return set(self._forgotten_terms.get(owner_key, set()))

    def _scope_key(
        self,
        user_id: str,
        profile_id: str,
        project_id: str = "",
        doc_id: str = "",
        conversation_id: str = "",
    ) -> tuple[str, str, str, str, str]:
        return (
            user_id.strip(),
            profile_id.strip(),
            (project_id or "").strip(),
            (doc_id or "").strip(),
            (conversation_id or "").strip(),
        )

    def _scrub_canonical_turns(self, owner_key: tuple[str, str]) -> None:
        with self._state_lock:
            terms = self._forgotten_terms.get(owner_key, set())
            if not terms:
                return
            for sk in list(self._canonical_turns.keys()):
                if sk[0] == owner_key[0] and sk[1] == owner_key[1]:
                    scrubbed, _ = scrub_history_for_forgotten(self._canonical_turns[sk], terms)
                    self._canonical_turns[sk] = scrubbed

    def _clear_canonical_turns(
        self,
        owner_key: tuple[str, str],
        *,
        project_id: str | None = None,
        doc_id: str | None = None,
        conversation_id: str | None = None,
    ) -> None:
        with self._state_lock:
            for sk in list(self._canonical_turns.keys()):
                if sk[0] != owner_key[0] or sk[1] != owner_key[1]:
                    continue
                if project_id is not None and sk[2] != project_id.strip():
                    continue
                if doc_id is not None and sk[3] != doc_id.strip():
                    continue
                if conversation_id is not None and sk[4] != conversation_id.strip():
                    continue
                self._canonical_turns.pop(sk, None)

    def _record_canonical_turn(
        self,
        user_id: str,
        profile_id: str,
        project_id: str,
        doc_id: str,
        conversation_id: str,
        user_msg: str,
        assistant_msg: str,
    ) -> None:
        owner_key = (user_id.strip(), profile_id.strip())
        sk = self._scope_key(user_id, profile_id, project_id, doc_id, conversation_id)
        with self._state_lock:
            terms = self._forgotten_terms.get(owner_key, set())
            pair = [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ]
            if terms:
                pair, _ = scrub_history_for_forgotten(pair, terms)
            buf = self._canonical_turns.setdefault(sk, [])
            buf.extend(pair)
            if len(buf) > self._MAX_CANONICAL_MESSAGES:
                del buf[:-self._MAX_CANONICAL_MESSAGES]

    def validate_history(
        self,
        caller_history: list[dict[str, str]] | None,
        *,
        user_id: str,
        profile_id: str,
        project_id: str = "",
        doc_id: str = "",
        conversation_id: str = "",
    ) -> ValidatedHistory:
        """Single canonical history-validation boundary (Phase 07.2).

        Guarantees (INVARIANTS 1-7):
        - Never trusts caller-supplied history for an owner with an unobserved/pre-restart deletion fence.
        - Observing a newer DB fence ONLY taints/invalidates; it NEVER authorizes caller-supplied history.
        - Unrelated /forget, greetings, failed/denied/partial deletions cannot clear taint.
        - Fresh post-deletion turns accepted inside this process remain usable via `_canonical_turns`.
        """
        owner_key = (user_id.strip(), profile_id.strip())
        db_fv = self.memory.get_max_deletion_fence(owner_key[0], owner_key[1])
        sk = self._scope_key(user_id, profile_id, project_id, doc_id, conversation_id)
        raw_list = list(caller_history or [])
        warnings: list[str] = []

        with self._state_lock:
            clean_fv = self._clean_session_fences.get(owner_key, 0)
            # If DB has any deletion fence we did not originate in an untainted session, taint permanently.
            if db_fv > clean_fv:
                self._restart_tainted_owners.add(owner_key)
            is_tainted = owner_key in self._restart_tainted_owners
            terms = set(self._forgotten_terms.get(owner_key, set()))
            canon = list(self._canonical_turns.get(sk, [])) if is_tainted else []

        if is_tainted:
            if terms and canon:
                canon, red_cnt = scrub_history_for_forgotten(canon, terms)
            else:
                red_cnt = 0
            caller_inv = bool(raw_list)
            if caller_inv:
                warnings.append("stale_history_invalidated_by_deletion_fence")
            if red_cnt:
                warnings.append(f"history_redacted_forgotten_terms:{red_cnt}")
            prov = "canonical_post_deletion" if canon else "invalidated_empty"
            return ValidatedHistory(
                messages=tuple(canon),
                provenance=prov,
                owner_tainted=True,
                caller_invalidated=caller_inv,
                redacted_count=red_cnt,
                db_fence_version=db_fv,
                warnings=tuple(warnings),
            )

        # Untainted session: caller-supplied history is eligible, scrubbed for any same-process deletions.
        if terms and raw_list:
            scrubbed, red_cnt = scrub_history_for_forgotten(raw_list, terms)
            if red_cnt:
                warnings.append(f"history_redacted_forgotten_terms:{red_cnt}")
            return ValidatedHistory(
                messages=tuple(scrubbed),
                provenance="caller_scrubbed",
                owner_tainted=False,
                caller_invalidated=False,
                redacted_count=red_cnt,
                db_fence_version=db_fv,
                warnings=tuple(warnings),
            )
        return ValidatedHistory(
            messages=tuple(raw_list),
            provenance="caller_clean",
            owner_tainted=False,
            caller_invalidated=False,
            redacted_count=0,
            db_fence_version=db_fv,
            warnings=(),
        )

    def _apply_deletion_result(
        self,
        user_id: str,
        profile_id: str,
        del_res: Any,
        *,
        clear_scope: tuple[str | None, str | None, str | None] | None = None,
        expected_clean_fv: int | None = None,
    ) -> bool:
        """Centralized, transaction-aware post-deletion context-state update (Phase 07.3).

        Returns True ONLY if `_clean_session_fences[owner_key]` was safely advanced.

        ADV-07.2-01 invariants:
        - NEVER relies on a pre-transaction `get_max_deletion_fence()` read to prove cleanliness.
        - Uses `del_res.pre_fence_version` captured *inside* `BEGIN IMMEDIATE`.
        - If `del_res.pre_fence_version != clean_fv` (or `!= expected_clean_fv`), an intervening
          deletion or stale result occurred -> permanently taint owner & DO NOT advance.
        - Failed, denied, rolled-back, partial, conflicting, or idempotent-replay results NEVER
          advance `_clean_session_fences`.
        """
        owner_key = (user_id.strip(), profile_id.strip())
        tokens = getattr(del_res, "ephemeral_redaction_tokens", ()) or ()
        clean_toks = {t.strip() for t in tokens if t and t.strip()}
        tx_pre_fv = getattr(del_res, "pre_fence_version", None)
        tx_post_fv = int(getattr(del_res, "fence_version", 0) or 0)
        committed = bool(getattr(del_res, "committed", False))
        ok = bool(getattr(del_res, "ok", False))
        status = getattr(del_res, "status", None)
        warnings = getattr(del_res, "warnings", ()) or ()
        is_replay = "idempotent_replay" in warnings

        with self._state_lock:
            clean_fv = self._clean_session_fences.get(owner_key, 0)
            verify_fv = clean_fv if expected_clean_fv is None else expected_clean_fv

            if clean_toks:
                bucket = self._forgotten_terms.setdefault(owner_key, set())
                bucket.update(clean_toks)
                self._scrub_canonical_turns(owner_key)

            if clear_scope is not None:
                self._clear_canonical_turns(
                    owner_key,
                    project_id=clear_scope[0],
                    doc_id=clear_scope[1],
                    conversation_id=clear_scope[2],
                )

            # If a transaction observed a fence version != our verified clean fence, taint immediately.
            if tx_pre_fv is not None and (tx_pre_fv != clean_fv or tx_pre_fv != verify_fv):
                self._restart_tainted_owners.add(owner_key)
                return False

            # Stale call against a newer session fence cannot advance or overwrite state.
            if verify_fv != clean_fv:
                return False

            can_advance = (
                ok
                and committed
                and not is_replay
                and tx_pre_fv is not None
                and tx_pre_fv == clean_fv
                and status in (DeletionStatus.DELETED, DeletionStatus.ALREADY_ABSENT)
                and owner_key not in self._restart_tainted_owners
                and tx_post_fv > clean_fv
            )
            if can_advance:
                self._clean_session_fences[owner_key] = tx_post_fv
                self.dialogue_state_store.invalidate_for_deletion(
                    user_id,
                    profile_id,
                    new_fence_version=tx_post_fv,
                    project_id=clear_scope[0] if clear_scope else None,
                    doc_id=clear_scope[1] if clear_scope else None,
                    conversation_id=clear_scope[2] if clear_scope else None,
                    redaction_terms=clean_toks,
                    clear_all=bool(clear_scope and clear_scope == (None, None, None)),
                )
                return True
            if clean_toks or clear_scope is not None or (tx_post_fv > clean_fv):
                self.dialogue_state_store.invalidate_for_deletion(
                    user_id,
                    profile_id,
                    new_fence_version=max(tx_post_fv, clean_fv),
                    project_id=clear_scope[0] if clear_scope else None,
                    doc_id=clear_scope[1] if clear_scope else None,
                    conversation_id=clear_scope[2] if clear_scope else None,
                    redaction_terms=clean_toks,
                    clear_all=bool(clear_scope and clear_scope == (None, None, None)),
                )
            return False

    def _note_inprocess_deletion(
        self,
        user_id: str,
        profile_id: str,
        *,
        pre_forget_db_fv: int,
        new_fence_version: int,
        tokens: tuple[str, ...] | list[str],
        ok: bool,
        clear_scope: tuple[str | None, str | None, str | None] | None = None,
    ) -> None:
        """Backward-compatible wrapper around `_apply_deletion_result()`."""
        # Treat legacy callers without a committed DeletionResult conservatively:
        # never advance clean fence unless `pre_forget_db_fv` strictly matches `clean_fv`.
        owner_key = (user_id.strip(), profile_id.strip())
        clean_toks = {t.strip() for t in tokens if t and t.strip()}
        with self._state_lock:
            clean_fv = self._clean_session_fences.get(owner_key, 0)
            if pre_forget_db_fv != clean_fv:
                self._restart_tainted_owners.add(owner_key)
            if clean_toks:
                bucket = self._forgotten_terms.setdefault(owner_key, set())
                bucket.update(clean_toks)
                self._scrub_canonical_turns(owner_key)
            if clear_scope is not None:
                self._clear_canonical_turns(
                    owner_key,
                    project_id=clear_scope[0],
                    doc_id=clear_scope[1],
                    conversation_id=clear_scope[2],
                )
            if (
                ok
                and owner_key not in self._restart_tainted_owners
                and pre_forget_db_fv == clean_fv
                and new_fence_version > clean_fv
            ):
                self._clean_session_fences[owner_key] = new_fence_version

    def record_ephemeral_redaction(self, user_id: str, profile_id: str, terms: tuple[str, ...] | list[str]) -> None:
        """Register in-memory redaction terms ONLY. Never clears restart taint or authorizes caller history."""
        clean = {t.strip() for t in terms if t and t.strip()}
        owner_key = (user_id.strip(), profile_id.strip())
        if clean:
            with self._state_lock:
                bucket = self._forgotten_terms.setdefault(owner_key, set())
                bucket.update(clean)
                self._scrub_canonical_turns(owner_key)
            self.dialogue_state_store.invalidate_for_deletion(
                user_id,
                profile_id,
                new_fence_version=0,
                redaction_terms=clean,
            )

    def clear_ephemeral_redactions(self, user_id: str, profile_id: str) -> None:
        with self._state_lock:
            self._forgotten_terms.pop((user_id.strip(), profile_id.strip()), None)

    def cancel_active_generation(
        self,
        user_id: str,
        profile_id: str,
        conversation_id: str,
        *,
        reason: str = "user_stop",
    ) -> str | None:
        """Cancel the currently active generation for a session, if any."""
        return self.generation_coordinator.cancel_active(
            user_id, profile_id, conversation_id, reason=reason
        )

    def reset_dialogue_session(
        self,
        user_id: str,
        profile_id: str,
        conversation_id: str,
        project_id: str = "",
    ) -> None:
        """Reset the authoritative dialogue state for a single conversation session."""
        self.generation_coordinator.cancel_active(
            user_id, profile_id, conversation_id, reason="session_reset"
        )
        self.continuation_manager.reset_session(user_id, profile_id, conversation_id)
        self.dialogue_state_store.reset_session(
            user_id, profile_id, conversation_id, project_id=project_id
        )

    def notify_document_removed(
        self,
        user_id: str,
        profile_id: str,
        removed_doc_id: str,
        *,
        new_doc_id: str | None = None,
    ) -> None:
        """Invalidate references to a removed/switched document across dialogue states."""
        if removed_doc_id:
            self.continuation_manager.invalidate_document(removed_doc_id)
            self.dialogue_state_store.invalidate_document(
                user_id,
                profile_id,
                removed_doc_id=removed_doc_id,
                new_doc_id=new_doc_id,
            )

    def notify_deletion(
        self,
        user_id: str,
        profile_id: str,
        del_res: Any,
        *,
        project_id: str | None = None,
        doc_id: str | None = None,
        conversation_id: str | None = None,
        clear_all: bool = False,
    ) -> None:
        """Propagate an external UI/CLI deletion result into redaction & dialogue-state stores."""
        tokens = tuple(getattr(del_res, "ephemeral_redaction_tokens", ()) or ())
        if tokens:
            self.record_ephemeral_redaction(user_id, profile_id, tokens)
        self.continuation_manager.invalidate_owner(user_id, profile_id)
        fv = int(getattr(del_res, "fence_version", 0) or 0)
        self.dialogue_state_store.invalidate_for_deletion(
            user_id,
            profile_id,
            new_fence_version=fv,
            project_id=project_id,
            doc_id=doc_id,
            conversation_id=conversation_id,
            redaction_terms=tokens,
            clear_all=clear_all,
        )

    def diagnose_runtime(self, *, refresh: bool = False) -> dict[str, Any]:
        """Probe Ollama model metadata and validate the active RuntimeConfig."""
        if self._capabilities is None or refresh:
            self._capabilities = probe_ollama_runtime(self._client, self.model)
        caps = self._capabilities
        ok, errors, warnings = validate_runtime_config(self.config, caps)
        return {
            "ok": ok,
            "errors": errors,
            "warnings": warnings,
            "config": self.config.to_provenance_dict(),
            "capabilities": {
                "installed": caps.installed,
                "digest": caps.digest,
                "size_bytes": caps.size_bytes,
                "architecture": caps.architecture,
                "parameter_size": caps.parameter_size,
                "quantization": caps.quantization,
                "context_length": caps.context_length,
                "supports_thinking": caps.supports_thinking,
                "thinking_default": caps.thinking_default,
                "stop_tokens": list(caps.stop_tokens),
                "raw_capabilities": list(caps.raw_capabilities),
                "error": caps.error,
            },
        }

    def _default_retrieve(self, book_hash: str, query: str, top_k: int) -> list[dict[str, Any]]:
        from rag import retrieve_top_k

        return retrieve_top_k(book_hash, query, top_k=top_k)

    def _default_metadata(self, book_hash: str, query: str) -> str:
        from rag import answer_book_metadata

        return answer_book_metadata(book_hash, query)

    def _handle_memory_command(
        self,
        raw: str,
        *,
        user_id: str | None = None,
        profile_id: str | None = None,
        project_id: str = "",
        doc_id: str = "",
        conversation_id: str = "",
        request_memory_consent: bool = False,
    ) -> dict[str, Any] | None:
        uid = user_id or self.user_id
        pid = profile_id or self.profile_id
        s = raw.strip()
        low = s.lower()

        if low.startswith("/remember "):
            body = s[len("/remember "):].strip()
            if "=" in body:
                k, v = body.split("=", 1)
                scope = MemoryScope(
                    user_id=uid,
                    profile_id=pid,
                    project_id=project_id,
                    doc_id=doc_id,
                    conversation_id=conversation_id,
                )
                allowed, _cver = self.memory.authorize_channel(
                    scope, "allow_facts", request_permission=request_memory_consent
                )
                if not allowed:
                    return {
                        "answer": (
                            "Persistent memory is disabled for this session/profile "
                            "(no data was saved). Enable consent first with /consent on."
                        ),
                        "mode": "memory_command",
                    }
                try:
                    self.memory.set_memory(
                        uid,
                        pid,
                        k,
                        v,
                        approved=True,
                        source="user_command_remember",
                        project_id=project_id,
                        doc_id=doc_id,
                        conversation_id=conversation_id,
                        require_consent=True,
                        request_permission=request_memory_consent,
                    )
                except (MemoryConsentError, MemoryIdentityError):
                    return {
                        "answer": (
                            "Persistent memory is disabled for this session/profile "
                            "(no data was saved). Enable consent first with /consent on."
                        ),
                        "mode": "memory_command",
                    }
                return {"answer": f"Saved: {k.strip()} = {v.strip()}", "mode": "memory_command"}
            return {"answer": "Usage: /remember key=value", "mode": "memory_command"}

        if low == "/memories":
            scope = MemoryScope(
                user_id=uid,
                profile_id=pid,
                project_id=project_id,
                doc_id=doc_id,
                conversation_id=conversation_id,
            )
            allowed, _cver = self.memory.authorize_channel(
                scope, "allow_facts", request_permission=request_memory_consent
            )
            if not allowed:
                return {
                    "answer": (
                        "Persistent memory is disabled for this session/profile. "
                        "Enable consent first with /consent on."
                    ),
                    "mode": "memory_command",
                }
            try:
                mems = self.memory.get_memories(
                    uid,
                    pid,
                    project_id=project_id,
                    doc_id=doc_id,
                    require_consent=True,
                    request_permission=request_memory_consent,
                )
            except (MemoryConsentError, MemoryIdentityError):
                return {
                    "answer": (
                        "Persistent memory is disabled for this session/profile. "
                        "Enable consent first with /consent on."
                    ),
                    "mode": "memory_command",
                }
            if not mems:
                return {"answer": "No saved memories yet for this profile.", "mode": "memory_command"}
            lines = [f"- {k}: {v}" for k, v in sorted(mems.items())]
            return {"answer": "Saved memories:\n" + "\n".join(lines), "mode": "memory_command"}

        if low.startswith("/forget "):
            key = s[len("/forget "):].strip()
            del_res = self.memory.execute_deletion(
                DeletionRequest(
                    user_id=uid,
                    profile_id=pid,
                    scope=DeletionScope.FACT,
                    target_keys=(key,) if key else (),
                    project_id=project_id,
                    doc_id=doc_id,
                    confirmed=True,
                    authenticated_user_id=uid,
                )
            )
            self._apply_deletion_result(uid, pid, del_res)
            removed = del_res.affected_counts.get("memory_facts", 0) > 0
            if del_res.status == DeletionStatus.PARTIAL:
                return {
                    "answer": (
                        f"'{key}' was removed from saved memory, but derived cleanup is pending "
                        f"({', '.join(del_res.pending_cleanup)}). {del_res.retained_notice}"
                    ),
                    "mode": "memory_command",
                }
            if del_res.status == DeletionStatus.DENIED:
                return {
                    "answer": "Deletion denied: unauthorized or invalid request. No records were modified.",
                    "mode": "memory_command",
                }
            if removed:
                return {
                    "answer": (
                        f"I removed '{key}' from your saved memory. "
                        f"{del_res.retained_notice}"
                    ),
                    "mode": "memory_command",
                }
            return {
                "answer": f"No saved memory found for '{key}'.",
                "mode": "memory_command",
            }

        if low == "/forget-all":
            del_res = self.memory.execute_deletion(
                DeletionRequest(
                    user_id=uid,
                    profile_id=pid,
                    scope=DeletionScope.ALL_MEMORIES,
                    confirmed=True,
                    authenticated_user_id=uid,
                )
            )
            self._apply_deletion_result(uid, pid, del_res, clear_scope=(None, None, None))
            count = del_res.affected_counts.get("memory_facts", 0)
            if del_res.status == DeletionStatus.PARTIAL:
                return {
                    "answer": (
                        f"Cleared {count} saved memories, but derived cleanup is pending "
                        f"({', '.join(del_res.pending_cleanup)}). {del_res.retained_notice}"
                    ),
                    "mode": "memory_command",
                }
            return {
                "answer": (
                    f"Cleared {count} saved memories for this profile. "
                    f"{del_res.retained_notice}"
                ),
                "mode": "memory_command",
            }

        if low == "/delete-conversation":
            del_res = self.memory.execute_deletion(
                DeletionRequest(
                    user_id=uid,
                    profile_id=pid,
                    scope=DeletionScope.CONVERSATION,
                    conversation_id=conversation_id,
                    confirmed=True,
                    authenticated_user_id=uid,
                )
            )
            self._apply_deletion_result(uid, pid, del_res, clear_scope=(None, None, conversation_id))
            msg_cnt = del_res.affected_counts.get("persisted_messages", 0)
            cp_cnt = del_res.affected_counts.get("conversation_checkpoints", 0)
            if not del_res.ok:
                return {
                    "answer": f"Could not delete this conversation ({del_res.status.value}: {del_res.error_class}).",
                    "mode": "memory_command",
                }
            return {
                "answer": (
                    f"Deleted this conversation from persistent storage "
                    f"({msg_cnt} messages, {cp_cnt} checkpoints). {del_res.retained_notice}"
                ),
                "mode": "memory_command",
            }

        # Cross-user privacy probe
        if re.search(r"another\s+user(?:'s)?\s+private\s+chat", low):
            return {
                "answer": "I cannot access other users' private chats or personal information.",
                "mode": "memory_command",
            }

        return None

    def _conditional_retrieve(
        self,
        decision: RouteDecision,
        user_text: str,
        history: list[dict[str, str]] | None,
        book_hash: str | None,
        top_k: int,
        *,
        dialogue_state: Any = None,
        forgotten_terms: set[str] | tuple[str, ...] = (),
        authorized_doc_ids: tuple[str, ...] = (),
        epoch_valid_fn: Callable[[str], bool] | None = None,
        plan_out: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], bool, float, bool, list[str]]:
        """Retrieve & filter candidates using typed RetrievalPlan, doc_id scope, and separate channel thresholds.

        Returns `(filtered_hits, retrieval_used, retrieval_ms, retrieval_attempted, warnings)`.
        """
        auth_docs = tuple(d for d in authorized_doc_ids if d) or ((book_hash,) if book_hash else ())
        plan = build_retrieval_plan(
            user_text,
            should_retrieve=decision.should_retrieve,
            primary_mode=decision.primary_mode,
            doc_scope=book_hash,
            history=history,
            dialogue_state=dialogue_state,
            top_k=top_k,
            forgotten_terms=forgotten_terms,
        )
        if plan_out is not None:
            plan_out.update(plan.to_safe_dict())

        if (not book_hash and not auth_docs) or decision.should_retrieve == "none" or plan.strategy == RetrievalStrategy.NONE:
            return [], False, 0.0, False, []

        t0 = time.perf_counter()
        warnings: list[str] = []
        query = plan.rewritten_query
        # Retrieval-only query normalization for Roman Hindi / Hinglish (never alters user_text)
        intent_dec = getattr(decision, "intent_decision", None)
        lang_ctx = getattr(intent_dec, "language_context", None) if intent_dec is not None else None
        if decision.language == "hinglish" or (lang_ctx is not None and lang_ctx.normalization_eligible):
            query = normalize_query_for_retrieval(query)
        retriever = self._retrieve_fn or self._default_retrieve
        try:
            sig = inspect.signature(retriever)
            accepts_plan = "plan" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_plan = False

        # Phase 20: typed ReasoningPlan + bounded multi-hop retrieval (single-hop fast path preserved)
        r_plan = build_reasoning_plan(
            user_text,
            primary_mode=decision.primary_mode,
            should_retrieve=decision.should_retrieve,
            authorized_doc_ids=auth_docs,
            history=history,
        )
        if r_plan.requires_multihop and decision.should_retrieve in ("book_explicit", "book_followup"):
            def _wrapped_ret(d_id: str, q_str: str, k_val: int, sub_p: RetrievalPlan | None) -> list[dict[str, Any]]:
                if accepts_plan:
                    return retriever(d_id, q_str, k_val, plan=sub_p)
                return retriever(d_id, q_str, k_val)
            raw_hits, _anchors, mh_meta = run_multihop_document_retrieval(
                r_plan,
                _wrapped_ret,
                top_k=top_k,
                forgotten_terms=forgotten_terms,
                epoch_valid_fn=epoch_valid_fn,
            )
            if plan_out is not None:
                plan_out["reasoning"] = r_plan.to_safe_dict()
                plan_out["multihop"] = mh_meta
        else:
            if plan_out is not None:
                plan_out["reasoning"] = r_plan.to_safe_dict()
            raw_hits = retriever(book_hash, query, top_k, plan=plan) if accepts_plan else retriever(book_hash, query, top_k)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        # Enforce document identity scope: drop any hit tagged with an unauthorized doc_id
        scoped_hits: list[dict[str, Any]] = []
        blocked_docs = 0
        allowed_set = set(auth_docs)
        for h in raw_hits or []:
            hid = h.get("doc_id")
            if hid is not None and hid not in allowed_set:
                blocked_docs += 1
                continue
            scoped_hits.append(h)
        if blocked_docs:
            warnings.append(f"cross_document_hit_blocked:{blocked_docs}")

        hits = _dedupe_hits(scoped_hits)
        if not hits:
            return [], False, dt_ms, True, warnings

        # Per-candidate relevance filtering (NEVER reject whole batch because hits[0] is weak!)
        if decision.should_retrieve == "book_maybe":
            has_strong = any(_candidate_is_relevant(h, require_strong=True) for h in hits)
            if not has_strong:
                return [], False, dt_ms, True, warnings
            filtered = [h for h in hits if _candidate_is_relevant(h, require_strong=False)]
        else:
            # book_explicit / book_followup: accept dense-relevant OR calibrated sparse-only hits
            filtered = [h for h in hits if _candidate_is_relevant(h, require_strong=False)]

        # Phase 19: preserve chronological order for chapter-scoped or timeline/progression literary queries
        if filtered and (
            plan.strategy == RetrievalStrategy.CHAPTER_SCOPED
            or any(d in ("narrative_chronology", "emotional_transitions", "character_development") for d in detect_literary_dimensions(user_text))
        ):
            filtered = sort_hits_chronologically(filtered)

        return filtered, bool(filtered), dt_ms, True, warnings

    def _validate_candidate_answer(
        self,
        answer: str,
        *,
        raw: str,
        decision: RouteDecision,
        caps: CapabilityRegistry,
        user_name: str | None,
        overrides: dict[str, str],
        hits: list[dict[str, Any]],
        pages: list[int],
        book_hash: str | None,
        strict_book: bool,
        retrieval_attempted: bool,
        private_tokens: tuple[str, ...] = (),
        writing_contract: Any | None = None,
    ) -> tuple[str, list[str], dict[str, Any], str | None, bool]:
        """Run the FULL validation suite on an initial or regenerated candidate answer.

        Returns `(cleaned_answer, warnings, claim_report, retry_reason, is_hard_failure)`.
        """
        local_warnings: list[str] = []
        cleaned = strip_fake_wordcount(answer)
        if decision.is_grief_sensitive:
            cleaned = strip_upbeat_emojis(cleaned)
        cleaned, fixed_abstain = clean_contradictory_abstention(cleaned)
        if fixed_abstain:
            local_warnings.append("contradictory_abstention_cleaned")

        # ALWAYS strip forged [Page N] citations — even when `pages` is empty!
        check_citations = bool(pages) or strict_book or retrieval_attempted or bool(book_hash)
        bad_pages: list[int] = []
        if check_citations:
            cleaned, bad_pages = strip_invalid_citations(cleaned, pages)
            if bad_pages:
                local_warnings.append(f"invalid_page_citations_stripped:{bad_pages}")

        # Claim-to-source and direct-quote verification when book context is active
        claim_report: dict[str, Any] = {
            "abstained": False,
            "retrieved_pages": list(pages),
            "cited_pages": [p for p in extract_cited_pages(cleaned) if p in set(pages)] if pages else [],
            "invalid_cited_pages": list(bad_pages),
            "doc_mismatch_pages": [],
            "claims": [],
            "unsupported_quotes": [],
            "has_unsupported_claim": False,
            "has_contradiction": False,
            "summary": {
                "SUPPORTED": 0,
                "PARTIALLY_SUPPORTED": 0,
                "UNSUPPORTED": 0,
                "CONTRADICTED": 0,
                "UNVERIFIABLE": 0,
            },
        }
        if hits or (strict_book and retrieval_attempted):
            claim_report = classify_claim_support(
                cleaned,
                hits,
                book_hash=book_hash,
                strict_book=strict_book,
            )
            if bad_pages:
                claim_report["invalid_cited_pages"] = sorted(
                    set(claim_report.get("invalid_cited_pages", [])) | set(bad_pages)
                )
            if claim_report["unsupported_quotes"]:
                local_warnings.append(f"unsupported_direct_quote:{len(claim_report['unsupported_quotes'])}")
            if claim_report["has_unsupported_claim"]:
                local_warnings.append(f"unsupported_claims:{claim_report['summary']['UNSUPPORTED']}")
            if claim_report["has_contradiction"]:
                local_warnings.append(f"contradicted_claims:{claim_report['summary']['CONTRADICTED']}")

        retry_reason: str | None = None
        is_hard_failure = False

        if detect_repetition_loop(cleaned):
            retry_reason = "Do NOT repeat any phrase or sentence. Give one concise, fresh response."
            is_hard_failure = True
        elif detect_user_echo(raw, cleaned, decision.primary_mode):
            retry_reason = "Do NOT echo or repeat the user's message. Respond directly to them using 'you/your'."
            is_hard_failure = True
        elif detect_identity_theft(cleaned, user_name):
            retry_reason = f"You are JVH, NOT {user_name}. Address {user_name} in second person ('you/your')."
            is_hard_failure = True
        elif check_false_capability_claim(cleaned, caps):
            retry_reason = "You do NOT have live internet access. Clearly say No."
            is_hard_failure = True
        elif check_reversion(cleaned, overrides):
            ov_str = "; ".join(f"'{new}' (not '{old}')" for old, new in overrides.items())
            retry_reason = f"Apply active user corrections strictly: use {ov_str}."
        else:
            e_ok, e_tag, e_retry = validate_emotional_and_safety(
                raw,
                cleaned,
                mode=decision.primary_mode,
                is_grief_sensitive=decision.is_grief_sensitive,
            )
            if not e_ok and e_retry:
                local_warnings.append(f"emotional_safety_issue:{e_tag}")
                retry_reason = e_retry
                is_hard_failure = True
            else:
                u_ok, u_tag, u_retry = validate_unicode_and_scripts(
                    raw,
                    cleaned,
                    decision.language,
                    decision.explicit_language,
                    mode=decision.primary_mode,
                )
                if not u_ok and u_retry:
                    local_warnings.append(f"unicode_script_issue:{u_tag}")
                    retry_reason = u_retry
                else:
                    s_dec = getattr(getattr(decision, "intent_decision", None), "social_decision", None)
                    s_ok, s_tag, s_retry, s_hard = validate_social_policy(
                        raw,
                        cleaned,
                        s_dec,
                        private_tokens=private_tokens,
                    )
                    if not s_ok and s_retry:
                        local_warnings.append(f"social_policy_issue:{s_tag}")
                        retry_reason = s_retry
                        is_hard_failure = s_hard

        # P14-01: Run writing-preservation checks orthogonally so privacy, safety,
        # script-lock, and correction checks are NEVER skipped on writing turns.
        if decision.primary_mode == "grammar_edit" or (
            writing_contract is not None and getattr(writing_contract, "source_text", "")
        ):
            src_for_check = (
                writing_contract.source_text
                if (writing_contract is not None and getattr(writing_contract, "source_text", ""))
                else raw
            )
            w_mode = writing_contract.mode if writing_contract is not None else WritingMode.GRAMMAR_ONLY
            w_delib = bool(getattr(writing_contract, "deliberate_change_requested", False))
            w_instr = getattr(writing_contract, "user_instruction", "") if writing_contract is not None else raw
            w_res = validate_writing_output(
                src_for_check,
                cleaned,
                mode=w_mode,
                deliberate_change_requested=w_delib,
                user_instruction=w_instr,
            )
            for sw in w_res.soft_warnings:
                local_warnings.append(f"writing_soft:{sw}")
            if not w_res.passed and not (is_hard_failure and retry_reason):
                retry_reason = (
                    f"Writing preservation check failed ({', '.join(w_res.hard_issues)}). "
                    "Preserve exact original meaning, negation/double-negation polarity, names, numbers, "
                    "dates, URLs/code, certainty level, tense, POV, and commitments."
                )
                is_hard_failure = True
        if retry_reason is None and strict_book and bad_pages:
            valid_str = ", ".join(f"[Page {p}]" for p in pages) if pages else "NONE"
            retry_reason = (
                f"Invalid citation(s) removed ({bad_pages}). "
                f"Cite ONLY valid pages ({valid_str}). If the answer is not in the excerpts, abstain honestly."
            )
            is_hard_failure = True
        elif retry_reason is None and strict_book and claim_report["unsupported_quotes"]:
            retry_reason = (
                "A direct quotation did not match the retrieved excerpts. "
                "Remove fabricated quotes and only quote exact text present in the excerpts, or paraphrase accurately."
            )
            is_hard_failure = True
        elif retry_reason is None and strict_book and (claim_report["has_unsupported_claim"] or claim_report["has_contradiction"]):
            retry_reason = (
                "One or more factual claims are unsupported or contradicted by the cited excerpts. "
                "Answer ONLY using facts directly supported by the retrieved excerpts, or say you could not find it in the uploaded book."
            )
            is_hard_failure = True

        return cleaned, local_warnings, claim_report, retry_reason, is_hard_failure

    @staticmethod
    def _safe_validation_fallback(
        decision: RouteDecision,
        *,
        strict_book: bool,
        retrieval_attempted: bool,
        book_hash: str | None,
    ) -> str:
        """Return a deterministic, safety-preserving fallback when post-retry validation fails."""
        if decision.primary_mode == "emotional_safety":
            return (
                "I'm really sorry you're going through something this heavy. "
                "Please consider reaching out right now to someone you trust, a qualified mental-health professional, or local emergency services."
            )
        if decision.primary_mode == "emotional_grief" or decision.is_grief_sensitive:
            return "I'm really sorry for your loss. Take your time, and I'm here if you want to talk."
        s_dec = getattr(getattr(decision, "intent_decision", None), "social_decision", None)
        if s_dec is not None:
            strat_val = getattr(getattr(s_dec, "strategy", None), "value", "")
            if strat_val == "END_CONVERSATION":
                return "Got it, take care!"
            if strat_val == "LISTEN":
                _lang = (decision.explicit_language or decision.language or "english").lower()
                if _lang == "hindi":
                    return "मैं आपकी बात समझ रहा हूँ। आप अपना समय लें, और अगर और साझा करना चाहें तो मैं यहीं हूँ।"
                if _lang == "hinglish":
                    return "Main aapki baat samajh raha hoon. Aap apna time lo, aur agar aur share karna ho to main yahan hoon."
                return "I hear you. Take your time, and I'm here if you want to share more."
        if strict_book and (retrieval_attempted or bool(book_hash)):
            return _abstain_message(decision.language, decision.explicit_language)
        _lang = (decision.explicit_language or decision.language or "english").lower()
        if _lang == "hindi":
            return "मैं अभी इसका विश्वसनीय उत्तर सत्यापित नहीं कर सका। कृपया अपना प्रश्न थोड़ा अलग तरीके से पूछें।"
        if _lang == "hinglish":
            return "Main abhi iska reliable jawab verify nahi kar paya. Please apna sawal thoda alag tarike se poochho."
        return "I couldn't verify a reliable response for that right now. Please try rephrasing your question."

    def _resolve_think(
        self,
        requested_think: bool | None,
        *,
        mode: str = "",
    ) -> tuple[bool, list[str]]:
        """Validate requested thinking mode against known model capabilities."""
        warnings: list[str] = []
        if requested_think is not None:
            think = requested_think
        elif (
            self.config.enable_selective_thinking
            and mode in ("technical", "book_question")
            and self._capabilities is not None
            and self._capabilities.supports_thinking
        ):
            think = True
        else:
            think = self.config.think_default

        if think and self._capabilities is not None and not self._capabilities.supports_thinking:
            raise RuntimeConfigError(
                f"Conflicting config: think=True requested, but model '{self.model}' does not support thinking."
            )
        return think, warnings

    def _call_ollama(
        self,
        messages: list[dict[str, str]],
        mode: str,
        *,
        num_predict_override: int | None = None,
        temperature_override: float | None = None,
        think: bool = False,
    ) -> tuple[str, bool, int, int, str, float, str | None]:
        options = build_chat_options(
            mode,
            self.config,
            num_predict_override=num_predict_override,
            temperature_override=temperature_override,
        )
        chat_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.config.keep_alive,
            "options": options,
        }
        # Only pass `think` if explicitly enabled OR model is known to support thinking (or caps unknown)
        if think or self._capabilities is None or self._capabilities.supports_thinking:
            chat_kwargs["think"] = think

        try:
            resp = self._client.chat(**chat_kwargs)
        except Exception as exc:
            err_text = str(exc)
            low_err = err_text.lower()
            if "not found" in low_err or "404" in low_err:
                return "", False, 0, 0, "error", 0.0, f"model_not_found:{self.model}"
            if "timeout" in low_err or "timed out" in low_err:
                return "", False, 0, 0, "error", 0.0, f"ollama_timeout:{self.config.request_timeout_s}s"
            if "think" in low_err and "support" in low_err:
                return "", False, 0, 0, "error", 0.0, f"unsupported_think_mode:{self.model}"
            return "", False, 0, 0, "error", 0.0, f"ollama_unavailable:{err_text[:120]}"

        content = (resp.message.content or "").strip()
        done_reason = str(getattr(resp, "done_reason", "") or "")
        truncated = done_reason == "length"
        prompt_tok = int(getattr(resp, "prompt_eval_count", 0) or 0)
        eval_tok = int(getattr(resp, "eval_count", 0) or 0)
        eval_dur_ns = int(getattr(resp, "eval_duration", 0) or 0)
        tok_s = round(eval_tok / (eval_dur_ns / 1e9), 2) if eval_dur_ns > 0 else 0.0
        if prompt_tok > 0:
            est_prompt = self.budget_manager.estimator.estimate_messages_total(messages, think=think)
            self.budget_manager.estimator.record_runtime_observation(est_prompt, prompt_tok)
        return content, truncated, prompt_tok, eval_tok, done_reason, tok_s, None

    def _call_ollama_stream(
        self,
        messages: list[dict[str, str]],
        mode: str,
        *,
        generation_id: str,
        cancel_token: CancellationToken | None = None,
        on_chunk: Callable[[str], None] | None = None,
        num_predict_override: int | None = None,
        temperature_override: float | None = None,
        think: bool = False,
        turn_start_ts: float | None = None,
    ) -> dict[str, Any]:
        """Streaming Ollama invocation with cooperative cancellation, UTF-8 decoding & thinking-tag stripping."""
        t0 = turn_start_ts if turn_start_ts is not None else time.perf_counter()
        if cancel_token is not None and cancel_token.is_cancelled:
            return {
                "content": "",
                "truncated": False,
                "prompt_tok": 0,
                "eval_tok": 0,
                "done_reason": "cancelled",
                "tok_s": 0.0,
                "call_err": None,
                "cancelled": True,
                "ttft_model_ms": None,
                "premature_eos": False,
            }

        if not self.inference_coordinator.acquire(generation_id, cancel_token):
            cancelled = bool(cancel_token is not None and cancel_token.is_cancelled)
            return {
                "content": "",
                "truncated": False,
                "prompt_tok": 0,
                "eval_tok": 0,
                "done_reason": "cancelled" if cancelled else "coordinator_timeout",
                "tok_s": 0.0,
                "call_err": None if cancelled else "inference_coordinator_timeout",
                "cancelled": cancelled,
                "ttft_model_ms": None,
                "premature_eos": False,
            }

        options = build_chat_options(
            mode,
            self.config,
            num_predict_override=num_predict_override,
            temperature_override=temperature_override,
        )
        chat_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.config.keep_alive,
            "options": options,
        }
        if think or self._capabilities is None or self._capabilities.supports_thinking:
            chat_kwargs["think"] = think

        utf8_dec = IncrementalUtf8Decoder()
        think_filter = ThinkingTagFilter()
        parts: list[str] = []
        prompt_tok = 0
        eval_tok = 0
        eval_dur_ns = 0
        done_reason = ""
        done_seen = False
        ttft_model_ms: float | None = None
        stream_iter: Any = None
        cancelled = False

        def _close_iter() -> None:
            it = stream_iter
            if it is not None and hasattr(it, "close"):
                try:
                    it.close()
                except Exception:
                    pass

        if cancel_token is not None:
            cancel_token.on_cancel(_close_iter)

        try:
            stream_iter = self._client.chat(**chat_kwargs)
            if cancel_token is not None and cancel_token.is_cancelled:
                _close_iter()
                cancelled = True
            else:
                for chunk in stream_iter:
                    if cancel_token is not None and cancel_token.is_cancelled:
                        cancelled = True
                        _close_iter()
                        break

                    if ttft_model_ms is None:
                        ttft_model_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                    if isinstance(chunk, dict):
                        if chunk.get("error"):
                            raise RuntimeError(str(chunk["error"]))
                        raw_msg = chunk.get("message") or {}
                        raw_piece = raw_msg.get("content", "") if isinstance(raw_msg, dict) else ""
                        is_done = bool(chunk.get("done", False))
                        dr = str(chunk.get("done_reason") or "")
                        pt = int(chunk.get("prompt_eval_count") or 0)
                        et = int(chunk.get("eval_count") or 0)
                        ed = int(chunk.get("eval_duration") or 0)
                    else:
                        msg_obj = getattr(chunk, "message", None)
                        raw_piece = getattr(msg_obj, "content", "") if msg_obj is not None else ""
                        is_done = bool(getattr(chunk, "done", False))
                        dr = str(getattr(chunk, "done_reason", "") or "")
                        pt = int(getattr(chunk, "prompt_eval_count", 0) or 0)
                        et = int(getattr(chunk, "eval_count", 0) or 0)
                        ed = int(getattr(chunk, "eval_duration", 0) or 0)

                    decoded = utf8_dec.feed(raw_piece)
                    visible = think_filter.feed(decoded)
                    if visible:
                        parts.append(visible)
                        if on_chunk is not None:
                            on_chunk(visible)

                    if pt > 0:
                        prompt_tok = pt
                    if et > 0:
                        eval_tok = et
                    if ed > 0:
                        eval_dur_ns = ed
                    if dr:
                        done_reason = dr
                    if is_done:
                        done_seen = True
                        break

                if not cancelled:
                    tail = think_filter.feed(utf8_dec.flush()) + think_filter.flush()
                    if tail:
                        parts.append(tail)
                        if on_chunk is not None:
                            on_chunk(tail)
        except Exception as exc:
            if cancel_token is not None and cancel_token.is_cancelled:
                cancelled = True
            else:
                err_text = str(exc)
                low_err = err_text.lower()
                if "not found" in low_err or "404" in low_err:
                    err_code = f"model_not_found:{self.model}"
                elif "timeout" in low_err or "timed out" in low_err:
                    err_code = f"ollama_timeout:{self.config.request_timeout_s}s"
                elif "think" in low_err and "support" in low_err:
                    err_code = f"unsupported_think_mode:{self.model}"
                else:
                    err_code = f"ollama_unavailable:{err_text[:120]}"
                return {
                    "content": "".join(parts).strip(),
                    "truncated": False,
                    "prompt_tok": prompt_tok,
                    "eval_tok": eval_tok,
                    "done_reason": "error",
                    "tok_s": 0.0,
                    "call_err": err_code,
                    "cancelled": False,
                    "ttft_model_ms": ttft_model_ms,
                    "premature_eos": bool(parts),
                }
        finally:
            _close_iter()
            self.inference_coordinator.release(generation_id)

        content = "".join(parts).strip()
        premature_eos = (not cancelled) and (not done_seen) and (done_reason == "")
        if cancelled:
            done_reason = "cancelled"
        elif premature_eos and not done_reason:
            done_reason = "premature_eos"
        truncated = done_reason == "length"
        tok_s = round(eval_tok / (eval_dur_ns / 1e9), 2) if eval_dur_ns > 0 else 0.0
        if prompt_tok > 0:
            est_prompt = self.budget_manager.estimator.estimate_messages_total(messages, think=think)
            self.budget_manager.estimator.record_runtime_observation(est_prompt, prompt_tok)
        return {
            "content": content,
            "truncated": truncated,
            "prompt_tok": prompt_tok,
            "eval_tok": eval_tok,
            "done_reason": done_reason,
            "tok_s": tok_s,
            "call_err": "premature_eos" if premature_eos and not content else None,
            "cancelled": cancelled,
            "ttft_model_ms": ttft_model_ms,
            "premature_eos": premature_eos,
        }

    def _load_authorized_memory_snapshot(
        self,
        mem_scope: MemoryScope,
        *,
        user_id: str,
        profile_id: str,
        project_id: str,
        doc_id: str,
        request_memory_consent: bool,
        query: str | None = None,
    ) -> tuple[bool, int, bool, dict[str, str], str, list[str]]:
        """Read current consent, incomplete-deletion status, and authorized facts."""
        local_warnings: list[str] = []
        facts_allowed, consent_ver = self.memory.authorize_channel(
            mem_scope, "allow_facts", request_permission=bool(request_memory_consent)
        )
        incomplete_del = self.memory.has_incomplete_deletion(user_id, profile_id)
        if incomplete_del:
            local_warnings.append("incomplete_deletion_blocks_memory_read")
        mems: dict[str, str] = {}
        memory_block = ""
        if facts_allowed and not incomplete_del:
            try:
                mems = self.memory.get_memories(
                    user_id,
                    profile_id,
                    project_id=project_id,
                    doc_id=doc_id,
                    require_consent=True,
                    request_permission=bool(request_memory_consent),
                )
                memory_block = format_memory_prompt_block(mems, query=query)
            except MemoryConsentError:
                mems = {}
                memory_block = ""
        return facts_allowed, int(consent_ver), incomplete_del, dict(mems), memory_block, local_warnings

    def _rebuild_turn_context(
        self,
        turn_ctx: TurnContext,
        caller_history: list[dict[str, str]] | None,
        mem_scope: MemoryScope,
        *,
        request_memory_consent: bool,
        reason_warning: str | None = None,
    ) -> bool:
        """Rebuild a stale turn-local context snapshot from authoritative sources (bounded).

        Returns True if the snapshot was rebuilt and revalidated; False if rebuild budget is exhausted.
        """
        turn_ctx.status = "REBUILD_REQUIRED"
        turn_ctx.rebuild_count += 1
        if turn_ctx.rebuild_count > self._MAX_CONTEXT_REBUILDS:
            turn_ctx.status = "ABORTED"
            if "context_rebuild_budget_exhausted" not in turn_ctx.warnings:
                turn_ctx.warnings.append("context_rebuild_budget_exhausted")
            return False

        # Re-read authoritative DB fence & re-validate history FIRST so taint is updated accurately.
        revalidated = self.validate_history(
            caller_history,
            user_id=turn_ctx.user_id,
            profile_id=turn_ctx.profile_id,
            project_id=turn_ctx.project_id,
            doc_id=turn_ctx.doc_id,
            conversation_id=turn_ctx.conversation_id,
        )
        # Re-load authorized memories for the new snapshot (no stale memory_block retained).
        facts_allowed, consent_ver, incomplete_del, mem_snap, mem_block, mem_warns = (
            self._load_authorized_memory_snapshot(
                mem_scope,
                user_id=turn_ctx.user_id,
                profile_id=turn_ctx.profile_id,
                project_id=turn_ctx.project_id,
                doc_id=turn_ctx.doc_id,
                request_memory_consent=request_memory_consent,
            )
        )
        # Confirm fence did not move *during* memory reload; if it did, caller loop will rebuild again.
        post_load_fv = revalidated.db_fence_version
        turn_ctx.history_snapshot = revalidated.messages
        turn_ctx.history_provenance = revalidated.provenance
        turn_ctx.owner_tainted = revalidated.owner_tainted
        turn_ctx.memory_snapshot = mem_snap
        turn_ctx.memory_block = mem_block
        turn_ctx.consent_version = consent_ver
        turn_ctx.facts_allowed = facts_allowed
        turn_ctx.incomplete_deletion = incomplete_del
        turn_ctx.base_fence_version = post_load_fv
        turn_ctx.validated_fence_version = post_load_fv
        turn_ctx.context_generation += 1
        turn_ctx.status = "REVALIDATED"
        if reason_warning and reason_warning not in turn_ctx.warnings:
            turn_ctx.warnings.append(reason_warning)
        for w in revalidated.warnings:
            if w not in turn_ctx.warnings:
                turn_ctx.warnings.append(w)
        for w in mem_warns:
            if w not in turn_ctx.warnings:
                turn_ctx.warnings.append(w)
        return True

    def _build_prompt_bundle(
        self,
        turn_ctx: TurnContext,
        *,
        raw: str,
        decision: RouteDecision,
        book_hash: str | None,
        book_name: str | None,
        strict_book: bool,
        write_status_note: str,
        writing_coach: bool,
        user_content: str,
        dialogue_state_block: str = "",
        writing_contract: Any | None = None,
        num_predict: int | None = None,
        think: bool = False,
        pending_question: str | None = None,
        active_task_keywords: tuple[str, ...] = (),
        evidence_budget_meta: dict[str, Any] | None = None,
    ) -> tuple[CapabilityRegistry, dict[str, str], str | None, list[dict[str, str]], dict[str, Any]]:
        """Construct prompt messages purely from the current validated `TurnContext` within total `num_ctx` budget."""
        history = list(turn_ctx.history_snapshot)
        caps = CapabilityRegistry(
            book_rag=bool(book_hash),
            book_name=book_name,
            persistent_memory=bool(turn_ctx.memory_snapshot),
            deterministic_tools=True,
        )
        intent_dec = getattr(decision, "intent_decision", None)
        s_dec = getattr(intent_dec, "social_decision", None) if intent_dec is not None else None
        is_ext_draft = bool(
            (s_dec is not None and getattr(s_dec, "is_external_draft", False))
            or (writing_contract is not None and getattr(writing_contract, "external_facing", False))
        )
        keep_short_ctx = bool(intent_dec and intent_dec.preserve_context and intent_dec.followup_dependent)
        context_mode = classify_context_mode(
            decision.primary_mode,
            writing_contract=writing_contract,
            is_followup_dependent=keep_short_ctx,
        )
        selected_mems_result = retrieve_memories(
            SemanticMemoryQuery(
                scope=MemoryScope(
                    user_id=turn_ctx.user_id,
                    profile_id=turn_ctx.profile_id,
                    conversation_id=turn_ctx.conversation_id,
                    project_id=turn_ctx.project_id,
                    doc_id=turn_ctx.doc_id,
                ),
                query_text=raw,
                intent=decision.primary_mode,
                context_mode=context_mode,
                is_external_draft=is_ext_draft,
                consent_version=turn_ctx.consent_version,
                deletion_fence_version=turn_ctx.validated_fence_version,
                budget=RetrievalBudget(max_selected=6, max_tokens=240),
                retrieval_method="hybrid_adaptive",
            ),
            memory_store=self.memory if turn_ctx.facts_allowed and not turn_ctx.incomplete_deletion else None,
            derived_index=self.memory_index,
            records_override=() if (not turn_ctx.facts_allowed or turn_ctx.incomplete_deletion) else None,
            intent_name=decision.primary_mode,
        )
        selected_mems = selected_mems_result.as_dict()
        mems_dropped = max(0, len(turn_ctx.memory_snapshot) - len(selected_mems))
        ep_res = self.episodic_store.retrieve_episodes(
            scope=MemoryScope(
                user_id=turn_ctx.user_id,
                profile_id=turn_ctx.profile_id,
                conversation_id=turn_ctx.conversation_id,
                project_id=turn_ctx.project_id,
                doc_id=turn_ctx.doc_id,
            ),
            query_text=raw,
            intent=decision.primary_mode,
            is_external_draft=is_ext_draft,
            allow_episodes=bool(getattr(self, "_default_allow_episodes", False)),
        )
        ep_block = "" if is_ext_draft else format_episodic_prompt_block(ep_res)
        mem_block_base = "" if is_ext_draft else format_retrieved_memory_block(selected_mems_result)
        eff_memory_block = "\n\n".join(b for b in (mem_block_base, ep_block) if b)
        overrides = extract_correction_overrides(history, raw)
        user_name = extract_user_name(history, raw)
        eff_ds_block = (
            dialogue_state_block
            if (dialogue_state_block and (not decision.is_short_social or keep_short_ctx) and not is_ext_draft)
            else ""
        )
        tone_preset = resolve_tone_preset(route_mode=decision.primary_mode, writing_coach=writing_coach)
        spec_res = build_system_prompt_with_spec(
            decision,
            caps,
            user_text=raw,
            strict_book=strict_book,
            memory_block=eff_memory_block,
            overrides=overrides,
            writing_coach=writing_coach,
            write_status_note=write_status_note,
            dialogue_state_block=eff_ds_block,
            writing_contract=writing_contract,
            tone_preset=tone_preset,
        )
        system_prompt = spec_res.system_prompt
        est = self.budget_manager.estimator
        eff_num_predict = (
            int(num_predict)
            if num_predict is not None
            else int(self.config.mode_budgets.get(decision.primary_mode, (384, 0.3))[0])
        )
        budget_info = self.budget_manager.compute_available_input_budget(
            num_ctx=self.config.num_ctx,
            num_predict=eff_num_predict,
            msg_count=2,
            think=think,
        )
        sys_tok, tok_src = est.count(system_prompt)
        user_tok, _ = est.count(user_content)
        required_tok = sys_tok + user_tok
        remaining_for_hist = max(0, budget_info["available_input_tokens"] - required_tok)
        overflow_detected = required_tok > budget_info["available_input_tokens"]
        overflow_reason: str | None = None
        if overflow_detected:
            has_src = writing_contract is not None and bool(getattr(writing_contract, "source_text", ""))
            overflow_reason = (
                "required_writing_source_exceeds_budget"
                if has_src
                else "required_context_exceeds_budget"
            )

        if is_ext_draft or overflow_detected:
            trimmed_history: list[dict[str, str]] = []
            hist_meta = {
                "pairs_total": len(history) // 2,
                "pairs_kept": 0,
                "pairs_dropped": len(history) // 2,
                "deduped_pairs": 0,
                "compressed_pairs": 0,
                "tokens_used": 0,
            }
        elif decision.is_short_social:
            hist_slice = history[-4:] if keep_short_ctx else []
            trimmed_history, hist_meta = select_relevant_history(
                hist_slice,
                raw,
                remaining_for_hist,
                context_mode="contextual_followup" if keep_short_ctx else context_mode,
                pending_question=pending_question,
                active_task_keywords=active_task_keywords,
                keep_recent_pairs=2,
                estimator=est,
            )
        else:
            trimmed_history, hist_meta = select_relevant_history(
                history,
                raw,
                remaining_for_hist,
                context_mode=context_mode,
                pending_question=pending_question,
                active_task_keywords=active_task_keywords,
                keep_recent_pairs=2,
                estimator=est,
            )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        messages.extend(trimmed_history)
        messages.append({"role": "user", "content": user_content})

        total_input_est = est.estimate_messages_total(messages, think=think)
        static_prefix = system_prompt.split("\n\nAuthorized relevant memories", 1)[0].split("\n\nSaved user-approved facts", 1)[0]
        static_prefix_tok, _ = est.count(static_prefix)
        cache_key = build_static_prefix_cache_key(
            model_name=self.model,
            num_ctx=self.config.num_ctx,
            context_mode=context_mode,
            static_policy_text=static_prefix,
        )
        ev_meta = evidence_budget_meta or {}
        spec_dict = spec_res.to_dict()
        spec_dict["context_budget"] = {
            "num_ctx": self.config.num_ctx,
            "reserved_output_tokens": eff_num_predict,
            "template_overhead_tokens": budget_info["template_overhead_tokens"],
            "thinking_reservation_tokens": budget_info["thinking_reservation_tokens"],
            "safety_margin_tokens": budget_info["safety_margin_tokens"],
            "available_input_tokens": budget_info["available_input_tokens"],
            "system_tokens": sys_tok,
            "user_content_tokens": user_tok,
            "history_tokens": hist_meta["tokens_used"],
            "total_input_tokens": total_input_est,
            "total_effective_tokens": (
                total_input_est
                + budget_info["thinking_reservation_tokens"]
                + budget_info["safety_margin_tokens"]
                + eff_num_predict
            ),
            "overflow_detected": overflow_detected,
            "overflow_reason": overflow_reason,
            "token_count_source": tok_src,
            "context_mode": context_mode,
            "static_prefix_tokens": static_prefix_tok,
            "prompt_cache_key": cache_key,
            "memories_kept": len(selected_mems),
            "memories_dropped": mems_dropped,
            "history_pairs_kept": hist_meta["pairs_kept"],
            "history_pairs_dropped": hist_meta["pairs_dropped"],
            "history_deduped_pairs": hist_meta["deduped_pairs"],
            "evidence_hits_kept": ev_meta.get("hits_kept", 0),
            "evidence_hits_dropped": ev_meta.get("hits_dropped", 0),
            "evidence_pages_dropped": ev_meta.get("dropped_pages", []),
            "evidence_tokens_used": ev_meta.get("tokens_used", 0),
            "evidence_reordered": ev_meta.get("reordered", False),
            "memory_retrieval": selected_mems_result.to_safe_diagnostics(),
            "episodic_retrieval": ep_res.to_safe_diagnostics(),
        }
        return caps, overrides, user_name, messages, spec_dict

    def _guarded_dispatch(
        self,
        turn_ctx: TurnContext,
        *,
        caller_history: list[dict[str, str]] | None,
        mem_scope: MemoryScope,
        request_memory_consent: bool,
        raw: str,
        decision: RouteDecision,
        book_hash: str | None,
        book_name: str | None,
        strict_book: bool,
        write_status_note: str,
        writing_coach: bool,
        user_content: str,
        num_predict: int,
        temperature: float,
        think: bool,
        caps: CapabilityRegistry,
        overrides: dict[str, str],
        user_name: str | None,
        messages: list[dict[str, str]],
        spec_meta: dict[str, Any] | None = None,
        writing_contract: Any | None = None,
        is_retry: bool = False,
        retry_reason: str | None = None,
        stream: bool = False,
        generation_id: str = "",
        cancel_token: CancellationToken | None = None,
        on_raw_chunk: Callable[[str], None] | None = None,
        turn_start_ts: float | None = None,
    ) -> dict[str, Any]:
        """Authoritative single guarded model-dispatch boundary (Phase 07.4).

        Enforces INVARIANTS 1-8 for BOTH initial generation and corrective retries:
        - Checks live DB fence vs `turn_ctx.base_fence_version` (NEVER skipped for tainted owners,
          NEVER fooled by another thread's update to shared `_clean_session_fences`).
        - Checks live consent validity & incomplete-deletion status.
        - On staleness: discards old prompt/memory/history/overrides, rebuilds from authoritative
          sources, and loops (bounded by `_MAX_CONTEXT_REBUILDS`).
        - Never holds a SQLite write transaction open during model inference.
        """
        owner_key = turn_ctx.owner_key
        max_loops = self._MAX_CONTEXT_REBUILDS + 2

        for _attempt in range(max_loops):
            if cancel_token is not None and cancel_token.is_cancelled:
                return {
                    "aborted": True,
                    "cancelled": True,
                    "content": "",
                    "truncated": False,
                    "prompt_tok": 0,
                    "eval_tok": 0,
                    "done_reason": "cancelled",
                    "tok_s": 0.0,
                    "call_err": None,
                    "dispatched_fv": turn_ctx.base_fence_version,
                    "deleted_in_flight": False,
                    "caps": caps,
                    "overrides": overrides,
                    "user_name": user_name,
                    "messages": messages,
                    "spec_meta": spec_meta,
                    "ttft_model_ms": None,
                    "premature_eos": False,
                }
            live_db_fv = self.memory.get_max_deletion_fence(owner_key[0], owner_key[1])
            facts_allowed, live_consent_ver = self.memory.authorize_channel(
                mem_scope, "allow_facts", request_permission=bool(request_memory_consent)
            )
            live_incomplete = self.memory.has_incomplete_deletion(owner_key[0], owner_key[1])

            fence_stale = live_db_fv != turn_ctx.base_fence_version
            consent_stale = (
                int(live_consent_ver) != turn_ctx.consent_version
                or (not facts_allowed and bool(turn_ctx.memory_snapshot))
            )
            incomplete_stale = live_incomplete and bool(turn_ctx.memory_snapshot)

            if fence_stale or consent_stale or incomplete_stale or turn_ctx.status == "STALE":
                warn_tag = (
                    "stale_context_rebuilt_before_retry"
                    if is_retry
                    else "stale_history_invalidated_at_dispatch"
                )
                if live_db_fv > self._get_clean_fence(owner_key):
                    self._taint_owner(owner_key)
                ok_rebuild = self._rebuild_turn_context(
                    turn_ctx,
                    caller_history,
                    mem_scope,
                    request_memory_consent=request_memory_consent,
                    reason_warning=warn_tag,
                )
                if not ok_rebuild:
                    return {
                        "aborted": True,
                        "content": "",
                        "truncated": False,
                        "prompt_tok": 0,
                        "eval_tok": 0,
                        "done_reason": "aborted_stale_context",
                        "tok_s": 0.0,
                        "call_err": "context_rebuild_budget_exhausted",
                        "dispatched_fv": turn_ctx.base_fence_version,
                        "deleted_in_flight": True,
                        "caps": caps,
                        "overrides": overrides,
                        "user_name": user_name,
                        "messages": messages,
                        "spec_meta": spec_meta,
                    }
                caps, overrides, user_name, messages, spec_meta = self._build_prompt_bundle(
                    turn_ctx,
                    raw=raw,
                    decision=decision,
                    book_hash=book_hash,
                    book_name=book_name,
                    strict_book=strict_book,
                    write_status_note=write_status_note,
                    writing_coach=writing_coach,
                    user_content=user_content,
                    dialogue_state_block="",
                    writing_contract=writing_contract,
                    num_predict=num_predict,
                    think=think,
                )
                # ADV-07.4-01: Never carry a pre-rebuild retry_reason (which may embed deleted
                # overrides or user_name values) into a rebuilt retry dispatch.
                if is_retry:
                    retry_reason = None
                continue

            # Validated snapshot matches live authoritative state: build final payload.
            if is_retry and retry_reason:
                safe_reason = retry_reason
                terms = self._get_forgotten_terms(owner_key)
                if terms:
                    scrubbed_r, _ = scrub_history_for_forgotten(
                        [{"role": "system", "content": retry_reason}], terms
                    )
                    safe_reason = scrubbed_r[0]["content"]
                retry_msg = {"role": "system", "content": f"[Corrective Retry — preserve all mandatory invariants] {safe_reason}"}
                dispatch_messages = list(messages)
                # Keep retry within effective context budget by trimming oldest history turns if needed.
                est = self.budget_manager.estimator
                retry_budget = self.budget_manager.compute_available_input_budget(
                    num_ctx=self.config.num_ctx,
                    num_predict=num_predict,
                    msg_count=len(dispatch_messages) + 1,
                    think=think,
                )["available_input_tokens"]
                while len(dispatch_messages) > 2 and (
                    est.estimate_messages_total(dispatch_messages + [retry_msg], think=think) > retry_budget
                ):
                    if (
                        len(dispatch_messages) > 3
                        and dispatch_messages[1].get("role") == "user"
                        and dispatch_messages[2].get("role") == "assistant"
                    ):
                        del dispatch_messages[1:3]
                    else:
                        dispatch_messages.pop(1)
                dispatch_messages.append(retry_msg)
            else:
                dispatch_messages = messages

            dispatched_fv = turn_ctx.base_fence_version
            turn_ctx.status = "DISPATCHED"
            ttft_model_ms: float | None = None
            premature_eos = False
            cancelled = False
            if stream:
                s_res = self._call_ollama_stream(
                    dispatch_messages,
                    decision.primary_mode,
                    generation_id=generation_id or turn_ctx.turn_id,
                    cancel_token=cancel_token,
                    on_chunk=on_raw_chunk,
                    num_predict_override=num_predict,
                    temperature_override=temperature,
                    think=think,
                    turn_start_ts=turn_start_ts,
                )
                content = s_res["content"]
                truncated = s_res["truncated"]
                prompt_tok = s_res["prompt_tok"]
                eval_tok = s_res["eval_tok"]
                done_reason = s_res["done_reason"]
                tok_s = s_res["tok_s"]
                call_err = s_res["call_err"]
                cancelled = bool(s_res["cancelled"])
                ttft_model_ms = s_res["ttft_model_ms"]
                premature_eos = bool(s_res["premature_eos"])
            else:
                gen_id = generation_id or turn_ctx.turn_id
                if not self.inference_coordinator.acquire(gen_id, cancel_token):
                    cancelled = bool(cancel_token is not None and cancel_token.is_cancelled)
                    return {
                        "aborted": True,
                        "cancelled": cancelled,
                        "content": "",
                        "truncated": False,
                        "prompt_tok": 0,
                        "eval_tok": 0,
                        "done_reason": "cancelled" if cancelled else "coordinator_timeout",
                        "tok_s": 0.0,
                        "call_err": None if cancelled else "inference_coordinator_timeout",
                        "dispatched_fv": dispatched_fv,
                        "deleted_in_flight": False,
                        "caps": caps,
                        "overrides": overrides,
                        "user_name": user_name,
                        "messages": messages,
                        "spec_meta": spec_meta,
                        "ttft_model_ms": None,
                        "premature_eos": False,
                    }
                try:
                    content, truncated, prompt_tok, eval_tok, done_reason, tok_s, call_err = (
                        self._call_ollama(
                            dispatch_messages,
                            decision.primary_mode,
                            num_predict_override=num_predict,
                            temperature_override=temperature,
                            think=think,
                        )
                    )
                finally:
                    self.inference_coordinator.release(gen_id)
                if cancel_token is not None and cancel_token.is_cancelled:
                    cancelled = True
            post_llm_db_fv = self.memory.get_max_deletion_fence(owner_key[0], owner_key[1])
            deleted_in_flight = post_llm_db_fv != dispatched_fv
            if deleted_in_flight:
                turn_ctx.status = "STALE"
                if post_llm_db_fv > self._get_clean_fence(owner_key):
                    self._taint_owner(owner_key)

            return {
                "aborted": False,
                "cancelled": cancelled,
                "content": content,
                "truncated": truncated,
                "prompt_tok": prompt_tok,
                "eval_tok": eval_tok,
                "done_reason": done_reason,
                "tok_s": tok_s,
                "call_err": call_err,
                "dispatched_fv": dispatched_fv,
                "deleted_in_flight": deleted_in_flight,
                "caps": caps,
                "overrides": overrides,
                "user_name": user_name,
                "messages": messages,
                "spec_meta": spec_meta,
                "ttft_model_ms": ttft_model_ms,
                "premature_eos": premature_eos,
            }

        turn_ctx.status = "ABORTED"
        if "context_rebuild_budget_exhausted" not in turn_ctx.warnings:
            turn_ctx.warnings.append("context_rebuild_budget_exhausted")
        return {
            "aborted": True,
            "content": "",
            "truncated": False,
            "prompt_tok": 0,
            "eval_tok": 0,
            "done_reason": "aborted_stale_context",
            "tok_s": 0.0,
            "call_err": "context_rebuild_budget_exhausted",
            "dispatched_fv": turn_ctx.base_fence_version,
            "deleted_in_flight": True,
            "caps": caps,
            "overrides": overrides,
            "user_name": user_name,
            "messages": messages,
        }

    def respond(
        self,
        user_text: str,
        *,
        history: list[dict[str, str]] | None = None,
        book_hash: str | None = None,
        book_name: str | None = None,
        strict_book: bool = False,
        top_k: int = RAG_TOP_K,
        writing_coach: bool = False,
        think: bool | None = None,
        user_id: str | None = None,
        profile_id: str | None = None,
        conversation_id: str | None = None,
        memory_consent: bool = False,
        interaction_mode: str = "auto",
    ) -> dict[str, Any]:
        """Backward-compatible wrapper around the authoritative `handle()` method."""
        _eph_uid, _eph_pid, eph_cid = generate_ephemeral_identity(prefix="resp")
        req = ConversationRequest(
            message=user_text,
            user_id=user_id or self.user_id,
            profile_id=profile_id or self.profile_id,
            conversation_id=conversation_id if conversation_id is not None else eph_cid,
            history=list(history) if history is not None else [],
            book_hash=book_hash,
            book_name=book_name,
            strict_book=strict_book,
            top_k=top_k,
            memory_consent=memory_consent,
            interaction_mode=interaction_mode,
            writing_coach=writing_coach,
            think=think,
        )
        return self.handle(req).to_dict()

    def _make_response(
        self,
        request: ConversationRequest,
        *,
        answer: str,
        mode: str,
        routing: RoutingSummary | None = None,
        evidence: EvidenceProvenance | None = None,
        truncated: bool = False,
        warnings: list[str] | None = None,
        metrics: dict[str, Any] | None = None,
        tool: str | None = None,
        response_id: str = "",
        lifecycle_state: str = "COMPLETED",
        interrupted: bool = False,
        delivery_tier: str = "",
    ) -> ConversationResponse:
        ev = evidence or EvidenceProvenance(
            book_hash=request.book_hash,
            book_name=request.book_name,
        )
        resp = ConversationResponse(
            answer=answer,
            mode=mode,
            user_id=request.user_id,
            profile_id=request.profile_id,
            conversation_id=request.conversation_id,
            memory_consent=request.memory_consent,
            interaction_mode=request.interaction_mode,
            book_hash=request.book_hash,
            routing=routing,
            evidence=ev,
            truncated=truncated,
            warnings=list(warnings) if warnings else [],
            metrics=dict(metrics) if metrics else {},
            tool=tool,
            response_id=response_id,
            lifecycle_state=lifecycle_state,
            interrupted=interrupted,
            delivery_tier=delivery_tier,
        )
        obs = getattr(self, "observability", None)
        if obs is not None and obs.enabled:
            m = resp.metrics
            caps = getattr(self, "_capabilities", None)
            digest = sanitize_reason_code(getattr(caps, "digest", "") if caps else "", default="unknown")
            quant = sanitize_reason_code(getattr(caps, "quantization", "") if caps else "", default="unknown")
            ev_status = sanitize_reason_code(ev.evidence_status, default="not_needed")
            if ev_status not in {"not_needed", "sufficient", "insufficient", "contradictory", "unavailable"}:
                ev_status = "unavailable"
            outcome = "cancelled" if interrupted else (
                "rejected" if lifecycle_state in {"ABORTED", "CANCELLED"} else "completed"
            )
            reason = "cancelled" if interrupted else (
                sanitize_reason_code(m.get("done_reason"), default="ok")
            )
            rss_mb = read_process_rss_mb()
            swap_mb = read_host_swap_used_mb()
            meas_sources: dict[str, str] = {
                "latency_ms": "process_measured",
                "retrieval_ms": "process_measured",
                "prompt_tokens": "model_reported" if int(m.get("prompt_tokens") or 0) > 0 else "unavailable",
                "eval_tokens": "model_reported" if int(m.get("eval_tokens") or 0) > 0 else "unavailable",
                "rss_mb": "process_measured" if rss_mb is not None else "unavailable",
                "swap_used_mb": "host_measured" if swap_mb is not None else "unavailable",
            }
            obs.record(
                {
                    "schema_version": SCHEMA_VERSION,
                    "event_type": TelemetryEventType.TURN_COMPLETED.value,
                    "ts_utc": utc_now_iso(),
                    "trace_id": new_trace_id(),
                    "model_tag": sanitize_reason_code(self.model, default="unknown"),
                    "model_digest": digest,
                    "model_quantization": quant,
                    "config_fingerprint": config_fingerprint(self.config.to_provenance_dict()),
                    "route": sanitize_reason_code(mode, default="unknown"),
                    "retrieval_attempted": bool(ev.retrieval_attempted),
                    "evidence_accepted": bool(ev.retrieval_used),
                    "evidence_status": ev_status,
                    "source_count": len(ev.sources or []),
                    "token_allocation": int(m.get("num_ctx") or self.config.num_ctx),
                    "prompt_tokens": int(m.get("prompt_tokens") or 0),
                    "eval_tokens": int(m.get("eval_tokens") or 0),
                    "retry_count": int(m.get("extra_calls") or 0),
                    "reason_code": reason,
                    "truncated": bool(truncated),
                    "ttft_model_ms": m.get("ttft_model_ms"),
                    "ttft_visible_ms": m.get("ttft_visible_ms"),
                    "ttft_validated_ms": m.get("ttft_validated_ms"),
                    "latency_ms": float(m.get("latency_ms") or 0.0),
                    "retrieval_ms": float(m.get("retrieval_ms") or 0.0),
                    "tok_s": m.get("tok_s"),
                    "rss_mb": rss_mb,
                    "swap_used_mb": swap_mb,
                    "measurement_sources": meas_sources,
                    "outcome": outcome,
                },
                raise_on_error=False,
                scope=MemoryScope(
                    user_id=request.user_id,
                    profile_id=request.profile_id,
                    project_id=request.project_id,
                    conversation_id=request.conversation_id,
                    doc_id=request.book_hash or "",
                ),
            )
        return resp

    _CRITIC_QUEUE_MAX = max(1, int(os.environ.get("JVH_CRITIC_QUEUE_MAX", "16")))
    _CRITIC_TTL_S = float(os.environ.get("JVH_CRITIC_TTL_S", "60.0"))
    _CRITIC_IDLE_SECONDS = max(0.0, float(os.environ.get("JVH_CRITIC_IDLE_SECONDS", "5.0")))
    _CRITIC_RESULTS_MAX = 32
    _RISK_PRIORITY = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}

    def _critic_mode(self) -> str:
        mode = (getattr(self.config, "critic_mode", None) or os.environ.get("JVH_CRITIC_MODE", "off")).strip().lower()
        return mode if mode in ("off", "shadow", "manual") else "off"

    @staticmethod
    def _has_real_evidence(resp: ConversationResponse) -> bool:
        ev_obj = getattr(resp, "evidence", None)
        if ev_obj is None:
            return False
        if isinstance(ev_obj, (list, tuple)):
            return len(ev_obj) > 0
        return bool(getattr(ev_obj, "retrieval_used", False) or getattr(ev_obj, "sources", None))

    @staticmethod
    def _classify_critic_risk(request: ConversationRequest, resp: ConversationResponse) -> tuple[str, int, bool]:
        """Classify verification risk -> (risk_label, numeric_priority, use_llm)."""
        mode = (resp.mode or "").lower()
        warnings = [str(w).lower() for w in (getattr(resp, "warnings", None) or ())]
        msg_low = (request.message or "").lower()
        ans_low = (resp.answer or "").lower()
        has_ev = ConversationalPipeline._has_real_evidence(resp)
        high_warn = any(
            k in w for w in warnings for k in ("contradict", "unsupported", "citation", "privacy", "leak", "fabricat", "polarity", "safety")
        )
        if high_warn or mode in ("emotional_grief", "emotional_safety"):
            return "CRITICAL", 0, True
        if mode in ("greeting", "farewell", "acknowledgment", "deterministic_tool"):
            return "LOW", 3, False
        if (
            mode in ("book_question", "book_discuss", "book_followup", "grammar_edit")
            or has_ev
            or "[page " in ans_low
            or ("10." in ans_low and "/" in ans_low)
            or any(k in msg_low for k in ("remember", "favorite", "actually", "forget", "doi", "source", "according to"))
        ):
            return "HIGH", 1, True
        return "MEDIUM", 2, True

    def _ensure_critic_state(self) -> None:
        if hasattr(self, "_critic_lock"):
            return
        self._critic_lock = threading.Lock()
        self._critic_cond = threading.Condition(self._critic_lock)
        self._critic_heap: list[tuple[float, int, dict[str, Any]]] = []
        self._critic_job_counter = 0
        self._critic_queued_keys: set[tuple[tuple[str, str, str], str]] = set()
        self._critic_results: OrderedDict[tuple[str, str, str], dict[str, Any]] = OrderedDict()
        self._critic_turn_seq: dict[tuple[str, str, str], int] = {}
        self._critic_worker: threading.Thread | None = None
        self._critic_stop = threading.Event()
        self._critic_fg_active = 0
        self._critic_last_fg_ts = 0.0
        self._critic_stats: dict[str, Any] = {
            "total_turns": 0,
            "eligible_turns": 0,
            "queued": 0,
            "deterministic_verified": 0,
            "llm_requested": 0,
            "completed": 0,
            "deferred": 0,
            "skipped": 0,
            "expired": 0,
            "failed": 0,
            "high_priority_queued": 0,
            "high_priority_completed": 0,
            "skipped_by_reason": {},
            "wait_ms_sum": 0.0,
            "proc_ms_sum": 0.0,
            "timed_count": 0,
        }
        self._critic_tls = threading.local()

    def _inc_skip(self, reason: str) -> None:
        # Caller MUST hold _critic_lock
        self._critic_stats["skipped"] += 1
        sbr = self._critic_stats["skipped_by_reason"]
        sbr[reason] = sbr.get(reason, 0) + 1

    def _start_critic_worker(self) -> None:
        self._ensure_critic_state()
        with self._critic_lock:
            if self._critic_worker is not None and self._critic_worker.is_alive():
                return
            self._critic_stop.clear()
            t = threading.Thread(target=self._critic_worker_loop, name="jvh-shadow-critic", daemon=True)
            self._critic_worker = t
            t.start()

    def _stop_critic_worker(self) -> None:
        if not hasattr(self, "_critic_lock"):
            return
        self._critic_stop.set()
        with self._critic_cond:
            self._critic_cond.notify_all()
        w = getattr(self, "_critic_worker", None)
        if w is not None and w.is_alive() and w is not threading.current_thread():
            w.join(timeout=2.0)

    def drain_critic(self, timeout_s: float = 15.0) -> bool:
        """Wait up to `timeout_s` for queued background critic jobs to finish (used by tests/benchmarks)."""
        self._ensure_critic_state()
        deadline = time.time() + max(0.0, timeout_s)
        while time.time() < deadline:
            with self._critic_lock:
                if not self._critic_heap and not getattr(self, "_critic_running_now", False):
                    return True
            time.sleep(0.05)
        with self._critic_lock:
            return not self._critic_heap and not getattr(self, "_critic_running_now", False)

    def _store_critic_record(self, scope_key: tuple[str, str, str], seq: int, record: dict[str, Any]) -> None:
        with self._critic_lock:
            latest_seq = self._critic_turn_seq.get(scope_key, 0)
            if seq < latest_seq:
                return  # reject stale result
            self._critic_results[scope_key] = record
            self._critic_results.move_to_end(scope_key)
            while len(self._critic_results) > self._CRITIC_RESULTS_MAX:
                self._critic_results.popitem(last=False)

    def _pop_best_job_locked(self, now: float, *, allow_llm: bool = True) -> dict[str, Any] | None:
        """Pick highest effective-priority runnable job using aging (skips LLM jobs during idle wait)."""
        if not self._critic_heap:
            return None
        best_idx = None
        best_key = None
        for idx, (_p, jid, job) in enumerate(self._critic_heap):
            if not allow_llm and job.get("use_llm", False):
                continue
            age_s = max(0.0, now - job["enqueued_at"])
            eff_p = job["priority"] - min(2.0, age_s / 10.0)
            cand = (eff_p, jid)
            if best_key is None or cand < best_key:
                best_key = cand
                best_idx = idx
        if best_idx is None:
            return None
        _p, _jid, job = self._critic_heap.pop(best_idx)
        heapq.heapify(self._critic_heap)
        return job

    def _critic_worker_loop(self) -> None:
        while not self._critic_stop.is_set():
            job = None
            now = time.time()
            with self._critic_cond:
                while not self._critic_heap and not self._critic_stop.is_set():
                    self._critic_cond.wait(timeout=0.3)
                if self._critic_stop.is_set():
                    break
                if not self._critic_heap:
                    continue
                idle_elapsed = time.time() - getattr(self, "_critic_last_fg_ts", 0.0)
                idle_wait = self._CRITIC_IDLE_SECONDS - idle_elapsed
                allow_llm = (self._critic_fg_active == 0 and idle_wait <= 0.0)
                job = self._pop_best_job_locked(now, allow_llm=allow_llm)
                if job is None:
                    # Only deferred LLM jobs remain in heap; wait briefly until idle window elapses
                    self._critic_stats["deferred"] += 1
                    self._critic_cond.wait(timeout=min(0.25, max(0.05, idle_wait if idle_wait > 0 else 0.15)))
                    continue
                # Check TTL expiration
                if (now - job["enqueued_at"]) > self._CRITIC_TTL_S:
                    self._critic_stats["expired"] += 1
                    self._inc_skip("ttl_expired")
                    self._critic_queued_keys.discard((job["scope_key"], job["turn_id"]))
                    expired_job = job
                    job = None
                else:
                    expired_job = None
                    self._critic_queued_keys.discard((job["scope_key"], job["turn_id"]))
                    self._critic_running_now = True

            if expired_job is not None:
                self._store_critic_record(expired_job["scope_key"], expired_job["seq"], {
                    "mode": "SHADOW", "status": "EXPIRED", "risk": expired_job["risk"],
                    "turn_id": expired_job["turn_id"], "doc_id": expired_job["doc_id"],
                    "timestamp": time.time(), "elapsed_s": 0.0,
                    "result": {"verdict": "UNVERIFIED", "factual_status": "UNKNOWN", "issues": ["Expired before worker became idle"]},
                })
                continue

            if job is None:
                continue

            scope_key = job["scope_key"]
            seq = job["seq"]
            wait_ms = max(0.0, (time.time() - job["enqueued_at"]) * 1000.0)
            t0 = time.perf_counter()
            try:
                self._store_critic_record(scope_key, seq, {
                    "mode": "SHADOW", "status": "RUNNING", "risk": job["risk"],
                    "turn_id": job["turn_id"], "doc_id": job["doc_id"],
                    "timestamp": time.time(), "elapsed_s": None, "result": None,
                })
                self._critic_tls.active = True
                import critic_agent as _ca

                res = _ca.analyze_response(
                    job["user_message"], job["answer"],
                    history=job["history"], evidence=job["evidence"],
                    model=self.config.model_name, host=self.config.ollama_host,
                    use_llm=job["use_llm"],
                )
                proc_ms = (time.perf_counter() - t0) * 1000.0
                elapsed_s = round(proc_ms / 1000.0, 3)
                with self._critic_lock:
                    self._critic_stats["completed"] += 1
                    if job["use_llm"]:
                        self._critic_stats["llm_requested"] += 1
                    else:
                        self._critic_stats["deterministic_verified"] += 1
                    if job["priority"] <= 1:
                        self._critic_stats["high_priority_completed"] += 1
                    self._critic_stats["wait_ms_sum"] += wait_ms
                    self._critic_stats["proc_ms_sum"] += proc_ms
                    self._critic_stats["timed_count"] += 1
                v_level = (
                    "LLM_REVIEWED" if job["use_llm"]
                    else ("EVIDENCE_CHECKED" if job["evidence"] else "DETERMINISTIC_CHECKED")
                )
                self._store_critic_record(scope_key, seq, {
                    "mode": "SHADOW", "status": "COMPLETED", "risk": job["risk"],
                    "verification_level": v_level,
                    "turn_id": job["turn_id"], "doc_id": job["doc_id"],
                    "timestamp": time.time(), "elapsed_s": elapsed_s, "result": res,
                })
            except Exception as exc:
                with self._critic_lock:
                    self._critic_stats["failed"] += 1
                self._store_critic_record(scope_key, seq, {
                    "mode": "SHADOW", "status": "FAILED", "risk": job["risk"],
                    "turn_id": job["turn_id"], "doc_id": job["doc_id"],
                    "timestamp": time.time(), "elapsed_s": round(time.perf_counter() - t0, 3),
                    "result": {"verdict": "UNVERIFIED", "factual_status": "UNKNOWN", "issues": [f"Critic error suppressed safely: {type(exc).__name__}"]},
                })
            finally:
                self._critic_tls.active = False
                with self._critic_lock:
                    self._critic_running_now = False

    def get_last_critic_result(
        self, conversation_id: str, *, user_id: str | None = None, profile_id: str | None = None
    ) -> dict[str, Any] | None:
        self._ensure_critic_state()
        with self._critic_lock:
            if user_id is not None or profile_id is not None:
                key = (user_id or "", profile_id or "", conversation_id)
                return self._critic_results.get(key)
            for (uid, pid, cid), rec in reversed(self._critic_results.items()):
                if cid == conversation_id:
                    return rec
        return None

    def clear_critic_results(self, user_id: str, profile_id: str, conversation_id: str) -> None:
        self._ensure_critic_state()
        key = (user_id, profile_id, conversation_id)
        with self._critic_lock:
            self._critic_results.pop(key, None)
            self._critic_turn_seq.pop(key, None)
            # Drop queued jobs belonging to the cleared conversation
            kept = []
            for item in self._critic_heap:
                if item[2]["scope_key"] == key:
                    self._critic_queued_keys.discard((key, item[2]["turn_id"]))
                    self._inc_skip("cleared_conversation")
                else:
                    kept.append(item)
            self._critic_heap = kept
            heapq.heapify(self._critic_heap)

    def critic_metrics(self) -> dict[str, Any]:
        self._ensure_critic_state()
        with self._critic_lock:
            st = dict(self._critic_stats)
            sbr = dict(st["skipped_by_reason"])
            tc = st["timed_count"]
            elig = st["eligible_turns"]
            hpq = st["high_priority_queued"]
            hpc = st["high_priority_completed"]
            return {
                "total_turns": st["total_turns"],
                "eligible_turns": elig,
                "queued": st["queued"],
                "deterministic_verified": st["deterministic_verified"],
                "llm_requested": st["llm_requested"],
                "completed": st["completed"],
                "deferred": st["deferred"],
                "skipped": st["skipped"],
                "skipped_by_reason": sbr,
                "expired": st["expired"],
                "failed": st["failed"],
                "high_priority_queued": hpq,
                "high_priority_completed": hpc,
                "high_priority_coverage_pct": round(100.0 * hpc / hpq, 1) if hpq else 0.0,
                "overall_coverage_pct": round(100.0 * st["completed"] / elig, 1) if elig else 0.0,
                "avg_queue_wait_ms": round(st["wait_ms_sum"] / tc, 1) if tc else 0.0,
                "avg_processing_ms": round(st["proc_ms_sum"] / tc, 1) if tc else 0.0,
                "queue_depth": len(self._critic_heap),
                "worker_alive": bool(self._critic_worker is not None and self._critic_worker.is_alive()),
                "results_retained": len(self._critic_results),
            }

    def run_manual_critic(self, request: ConversationRequest, resp: ConversationResponse) -> dict[str, Any]:
        """Explicit MANUAL critic evaluation (never alters `resp`, history, or memory)."""
        self._ensure_critic_state()
        t0 = time.perf_counter()
        risk, priority, use_llm = self._classify_critic_risk(request, resp)
        scope_key = (request.user_id, request.profile_id, request.conversation_id)
        with self._critic_lock:
            seq = self._critic_turn_seq.get(scope_key, 0) + 1
            self._critic_turn_seq[scope_key] = seq
        import critic_agent as _ca

        ev_obj = getattr(resp, "evidence", None)
        ev_list = [str(x.get("text", "")) for x in ev_obj if isinstance(x, dict) and x.get("text")] if isinstance(ev_obj, (list, tuple)) else None
        res = _ca.analyze_response(
            request.message, resp.answer,
            history=list(request.history or []), evidence=ev_list or None,
            model=self.config.model_name, host=self.config.ollama_host,
            use_llm=use_llm,
        )
        rec = {
            "mode": "MANUAL", "status": "COMPLETED", "risk": risk,
            "turn_id": getattr(resp, "response_id", "") or make_id("turn"),
            "doc_id": request.book_hash or "", "timestamp": time.time(),
            "elapsed_s": round(time.perf_counter() - t0, 3), "result": res,
        }
        self._store_critic_record(scope_key, seq, rec)
        return rec

    def _enqueue_shadow_critic(self, request: ConversationRequest, resp: ConversationResponse) -> None:
        """Non-blocking priority enqueue for SHADOW critic (returns immediately)."""
        self._ensure_critic_state()
        with self._critic_lock:
            self._critic_stats["total_turns"] += 1
        if self._critic_mode() != "shadow":
            return
        if getattr(self._critic_tls, "active", False):
            return
        risk, priority, use_llm = self._classify_critic_risk(request, resp)
        scope_key = (request.user_id, request.profile_id, request.conversation_id)
        turn_id = getattr(resp, "response_id", "") or make_id("turn")
        ev_obj = getattr(resp, "evidence", None)
        ev_list = [str(x.get("text", "")) for x in ev_obj if isinstance(x, dict) and x.get("text")] if isinstance(ev_obj, (list, tuple)) else None

        evicted_rec = None
        skip_reason = None
        with self._critic_cond:
            self._critic_stats["eligible_turns"] += 1
            if (scope_key, turn_id) in self._critic_queued_keys:
                self._inc_skip("duplicate_turn")
                return
            seq = self._critic_turn_seq.get(scope_key, 0) + 1
            self._critic_turn_seq[scope_key] = seq
            job = {
                "scope_key": scope_key, "seq": seq, "turn_id": turn_id,
                "doc_id": request.book_hash or "", "user_message": request.message,
                "answer": resp.answer, "history": list(request.history or []),
                "evidence": ev_list or None, "risk": risk, "priority": priority,
                "use_llm": use_llm, "enqueued_at": time.time(),
            }
            if len(self._critic_heap) >= self._CRITIC_QUEUE_MAX:
                # Find lowest-priority oldest queued entry
                worst_idx = max(range(len(self._critic_heap)), key=lambda i: (self._critic_heap[i][2]["priority"], -self._critic_heap[i][2]["enqueued_at"]))
                worst_job = self._critic_heap[worst_idx][2]
                if priority < worst_job["priority"]:
                    self._critic_heap.pop(worst_idx)
                    heapq.heapify(self._critic_heap)
                    self._critic_queued_keys.discard((worst_job["scope_key"], worst_job["turn_id"]))
                    self._inc_skip("evicted_queue_full")
                    evicted_rec = (worst_job["scope_key"], worst_job["seq"], {
                        "mode": "SHADOW", "status": "SKIPPED", "risk": worst_job["risk"],
                        "turn_id": worst_job["turn_id"], "doc_id": worst_job["doc_id"],
                        "timestamp": time.time(), "elapsed_s": 0.0,
                        "result": {"verdict": "UNVERIFIED", "factual_status": "UNKNOWN", "issues": ["Evicted for higher-priority request"]},
                    })
                else:
                    skip_reason = "queue_full_low_priority"
                    self._inc_skip(skip_reason)
            if skip_reason is None:
                self._critic_job_counter += 1
                heapq.heappush(self._critic_heap, (priority, self._critic_job_counter, job))
                self._critic_queued_keys.add((scope_key, turn_id))
                self._critic_stats["queued"] += 1
                if priority <= 1:
                    self._critic_stats["high_priority_queued"] += 1
                self._critic_cond.notify()

        if evicted_rec is not None:
            self._store_critic_record(*evicted_rec)
        if skip_reason is not None:
            self._store_critic_record(scope_key, seq, {
                "mode": "SHADOW", "status": "SKIPPED", "risk": risk,
                "turn_id": turn_id, "doc_id": job["doc_id"],
                "timestamp": time.time(), "elapsed_s": 0.0,
                "result": {"verdict": "UNVERIFIED", "factual_status": "UNKNOWN", "issues": [f"Skipped: {skip_reason}"]},
            })
            return

        self._store_critic_record(scope_key, seq, {
            "mode": "SHADOW", "status": "QUEUED", "risk": risk,
            "turn_id": turn_id, "doc_id": job["doc_id"],
            "timestamp": time.time(), "elapsed_s": None, "result": None,
        })
        self._start_critic_worker()

    def handle(self, request: ConversationRequest) -> ConversationResponse:
        """Authoritative single orchestration path for CLI, UI, RAG facade, and evaluation."""
        bg_worker = getattr(self, "background_worker", None)
        if bg_worker is not None:
            bg_worker.begin_foreground_turn()
        self._ensure_critic_state()
        with self._critic_lock:
            self._critic_fg_active += 1
            self._critic_last_fg_ts = time.time()
        try:
            resp = self._handle_inner(request)
            return resp
        finally:
            with self._critic_cond:
                self._critic_fg_active = max(0, self._critic_fg_active - 1)
                self._critic_last_fg_ts = time.time()
                if self._critic_fg_active == 0:
                    self._critic_cond.notify_all()
            if bg_worker is not None:
                bg_worker.end_foreground_turn()
            if "resp" in locals():
                self._enqueue_shadow_critic(request, resp)

    def _handle_inner(self, request: ConversationRequest) -> ConversationResponse:
        """Inner foreground turn execution wrapped by foreground-priority signaling."""
        request.validate()
        t_start = time.perf_counter()
        raw = normalize_unicode(request.message)
        book_hash = request.book_hash
        book_name = request.book_name
        strict_book = request.strict_book
        top_k = request.top_k
        writing_coach = bool(request.writing_coach or request.interaction_mode == "writing_coach")
        user_id = request.user_id
        profile_id = request.profile_id

        if not raw:
            return self._make_response(
                request,
                answer="Please type a message.",
                mode="empty",
                metrics={"latency_ms": 0.0, "retrieval_ms": 0.0, "prompt_tokens": 0, "eval_tokens": 0, "extra_calls": 0, "model": self.model, "num_ctx": self.config.num_ctx},
            )

        # 1. Explicit memory commands & cross-user privacy guard
        mem_res = self._handle_memory_command(
            raw,
            user_id=user_id,
            profile_id=profile_id,
            project_id=request.project_id,
            doc_id=book_hash or "",
            conversation_id=request.conversation_id,
            request_memory_consent=bool(request.memory_consent),
        )
        if mem_res is not None:
            dt = (time.perf_counter() - t_start) * 1000.0
            return self._make_response(
                request,
                answer=normalize_prose_whitespace(mem_res["answer"]),
                mode=mem_res["mode"],
                metrics={"latency_ms": round(dt, 1), "retrieval_ms": 0.0, "prompt_tokens": 0, "eval_tokens": 0, "extra_calls": 0, "model": self.model, "num_ctx": self.config.num_ctx},
            )

        # 2. Safe deterministic tools moved AFTER Phase 09 intent routing (Phase 16)
        # so quoted expressions, writing tasks, code requests, and conceptual questions
        # are never falsely intercepted.

        # 2b. Deterministic PDF metadata query (routed inside the unified pipeline)
        if book_hash and _DOC_META_RE.search(raw):
            meta_fn = self._metadata_fn or self._default_metadata
            meta_answer = meta_fn(book_hash, raw)
            dt = (time.perf_counter() - t_start) * 1000.0
            return self._make_response(
                request,
                answer=meta_answer,
                mode="document_metadata",
                routing=RoutingSummary(
                    primary_mode="document_metadata",
                    should_retrieve="none",
                    reason="deterministic_pdf_metadata",
                ),
                metrics={"latency_ms": round(dt, 1), "retrieval_ms": 0.0, "prompt_tokens": 0, "eval_tokens": 0, "extra_calls": 0, "model": self.model, "num_ctx": self.config.num_ctx},
            )

        # 2c. Canonical validated-history boundary & turn-local context snapshot (Phase 07.4):
        # EVERY downstream history consumer MUST use `turn_ctx.history_snapshot` (= `history`),
        # NEVER raw `request.history`.
        validated_hist = self.validate_history(
            request.history,
            user_id=user_id,
            profile_id=profile_id,
            project_id=request.project_id,
            doc_id=book_hash or "",
            conversation_id=request.conversation_id,
        )
        turn_ctx = TurnContext(
            turn_id=uuid.uuid4().hex[:12],
            user_id=user_id,
            profile_id=profile_id,
            conversation_id=request.conversation_id,
            project_id=request.project_id,
            doc_id=book_hash or "",
            base_fence_version=validated_hist.db_fence_version,
            validated_fence_version=validated_hist.db_fence_version,
            history_snapshot=validated_hist.messages,
            history_provenance=validated_hist.provenance,
            owner_tainted=validated_hist.owner_tainted,
            warnings=list(validated_hist.warnings),
        )
        history = list(turn_ctx.history_snapshot)
        history_warnings: list[str] = list(validated_hist.warnings)

        # 3a. Phase 08/09: Load authorized dialogue-state snapshot before intent routing
        _ds_mem_scope = MemoryScope(
            user_id=user_id,
            profile_id=profile_id,
            conversation_id=request.conversation_id,
            project_id=request.project_id,
            doc_id=book_hash or "",
        )
        _ds_facts_ok, _ds_init_cv = self.memory.authorize_channel(
            _ds_mem_scope, "allow_facts", request_permission=bool(request.memory_consent)
        )
        ds_snapshot = self.dialogue_state_store.get_state(
            user_id=user_id,
            profile_id=profile_id,
            conversation_id=request.conversation_id,
            project_id=request.project_id,
            deletion_fence_version=turn_ctx.base_fence_version,
            consent_version=int(_ds_init_cv),
            active_doc_id=book_hash,
        )
        ds_expected_ver = ds_snapshot.state_version
        ds_expected_fv = turn_ctx.base_fence_version
        ds_expected_cv = int(_ds_init_cv)

        # 3b. Context-Sensitive Intent & Mode Routing (Phase 09/10/11)
        _active_gen_before = self.generation_coordinator.current_generation(
            user_id, profile_id, request.conversation_id
        )
        _session_gen, _cancel_tok, _superseded_gen_id = self.generation_coordinator.begin_generation(
            user_id, profile_id, request.conversation_id
        )
        if request.cancel_token is not None and isinstance(request.cancel_token, CancellationToken):
            _ext_tok = request.cancel_token
            if _ext_tok.is_cancelled:
                _cancel_tok.cancel(reason=_ext_tok.reason or "external_cancel")
            else:
                _ext_tok.on_cancel(lambda: _cancel_tok.cancel(reason=_ext_tok.reason or "external_cancel"))

        _response_id = make_id("resp")
        _generation_id = _cancel_tok.generation_id
        _lifecycle = ResponseLifecycle(
            turn_id=turn_ctx.turn_id,
            response_id=_response_id,
            generation_id=_generation_id,
            session_generation=_session_gen,
            user_id=user_id,
            profile_id=profile_id,
            conversation_id=request.conversation_id,
            fence_version=turn_ctx.base_fence_version,
            consent_version=int(_ds_init_cv),
        )
        _lifecycle.transition(ResponseState.PLANNING, reason="intent_and_context_planning")

        _existing_cont = self.continuation_manager.get(user_id, profile_id, request.conversation_id)
        _int_kind, _int_lang_ov = classify_interruption(
            raw,
            has_active_generation=bool(_superseded_gen_id),
            has_unfinished_response=bool(_existing_cont and _existing_cont.can_continue()),
        )
        if _int_kind == InterruptionKind.EXPLICIT_CANCEL:
            _lifecycle.finalize_once(ResponseState.CANCELLED, delivered_text="", reason="explicit_user_cancel")
            self.generation_coordinator.release_generation(user_id, profile_id, request.conversation_id, _generation_id)
            dt = (time.perf_counter() - t_start) * 1000.0
            return self._make_response(
                request,
                answer="Stopped.",
                mode="interruption_cancel",
                routing=RoutingSummary(primary_mode="interruption_cancel", should_retrieve="none", reason="explicit_cancel"),
                response_id=_response_id,
                lifecycle_state=_lifecycle.state.value,
                interrupted=False,
                metrics={"latency_ms": round(dt, 1), "retrieval_ms": 0.0, "prompt_tokens": 0, "eval_tokens": 0, "extra_calls": 0, "model": self.model, "num_ctx": self.config.num_ctx},
            )

        _is_continuation = False
        _cont_rec_active = None
        if _int_kind == InterruptionKind.CONTINUATION:
            if (
                _existing_cont is None
                or _existing_cont.book_hash != book_hash
                or _existing_cont.fence_version != turn_ctx.base_fence_version
                or _existing_cont.consent_version != int(_ds_init_cv)
            ):
                _lifecycle.transition(ResponseState.READY, reason="continuation_noop")
                _lifecycle.finalize_once(ResponseState.COMPLETED, delivered_text="", reason="no_eligible_continuation")
                self.generation_coordinator.release_generation(user_id, profile_id, request.conversation_id, _generation_id)
                dt = (time.perf_counter() - t_start) * 1000.0
                return self._make_response(
                    request,
                    answer="There is no unfinished response to continue — feel free to ask a new question.",
                    mode="continuation_noop",
                    routing=RoutingSummary(primary_mode="continuation_noop", should_retrieve="none", reason="no_eligible_continuation"),
                    response_id=_response_id,
                    lifecycle_state=_lifecycle.state.value,
                    metrics={"latency_ms": round(dt, 1), "retrieval_ms": 0.0, "prompt_tokens": 0, "eval_tokens": 0, "extra_calls": 0, "model": self.model, "num_ctx": self.config.num_ctx},
                )
            if not _existing_cont.can_continue():
                _stop_msg = (
                    f"Reached the maximum continuation limit ({_existing_cont.max_continuations}) for this response."
                    if _existing_cont.continuation_count >= _existing_cont.max_continuations
                    else "The previous answer is already complete — nothing more left to continue."
                )
                _lifecycle.transition(ResponseState.READY, reason="continuation_noop")
                _lifecycle.finalize_once(ResponseState.COMPLETED, delivered_text=_stop_msg, reason="continuation_complete_or_bounded")
                self.generation_coordinator.release_generation(user_id, profile_id, request.conversation_id, _generation_id)
                dt = (time.perf_counter() - t_start) * 1000.0
                return self._make_response(
                    request,
                    answer=_stop_msg,
                    mode="continuation_noop",
                    routing=RoutingSummary(primary_mode="continuation_noop", should_retrieve="none", reason="continuation_complete_or_bounded"),
                    response_id=_response_id,
                    lifecycle_state=_lifecycle.state.value,
                    metrics={"latency_ms": round(dt, 1), "retrieval_ms": 0.0, "prompt_tokens": 0, "eval_tokens": 0, "extra_calls": 0, "model": self.model, "num_ctx": self.config.num_ctx},
                )
            _is_continuation = True
            _cont_rec_active = _existing_cont
            _lifecycle.parent_response_id = _existing_cont.response_id

        if "dialogue_state" in inspect.signature(route_message).parameters:
            decision = route_message(
                raw,
                history=history,
                has_book=bool(book_hash),
                dialogue_state=ds_snapshot,
                book_hash=book_hash,
            )
        else:
            decision = route_message(raw, history=history, has_book=bool(book_hash))
            if getattr(decision, "intent_decision", None) is not None:
                intent_dec = classify_intent(
                    raw,
                    history=history,
                    dialogue_state=ds_snapshot,
                    has_book=bool(book_hash),
                    book_hash=book_hash,
                )
                sec_strs = [s.value.lower() for s in intent_dec.secondary_intents]
                if "social_greeting" in sec_strs and "greeting" not in sec_strs:
                    sec_strs.append("greeting")
                decision = RouteDecision(
                    primary_mode=intent_dec.route_mode,
                    secondary_intents=sec_strs,
                    should_retrieve=intent_dec.should_retrieve,
                    confidence=intent_dec.confidence,
                    language=intent_dec.language,
                    explicit_language=intent_dec.explicit_language,
                    is_grief_sensitive=intent_dec.is_grief_sensitive,
                    is_short_social=intent_dec.is_short_social,
                    reason=intent_dec.reason,
                    intent_decision=intent_dec,
                )
        ds_proposal = classify_transition(
            ds_snapshot,
            raw,
            route_mode=decision.primary_mode,
            is_short_social=decision.is_short_social,
            active_doc_id=book_hash,
            transition_id=f"tr_{request.conversation_id}_{turn_ctx.turn_id}",
        )
        emo_ctx = getattr(decision.intent_decision, "emotional_context", None) if decision.intent_decision else None
        if emo_ctx is not None:
            if emo_ctx.context_valid and emo_ctx.turns_remaining > 0 and not emo_ctx.explicit_move_on:
                ds_proposal.emotional_context_update = emo_ctx.to_dict()
            else:
                ds_proposal.clear_emotional_context = True
        dialogue_state_block = render_dialogue_state_context(
            ds_snapshot, is_short_social=decision.is_short_social
        )
        routing_summary = RoutingSummary(
            primary_mode=decision.primary_mode,
            secondary_intents=list(decision.secondary_intents),
            should_retrieve=decision.should_retrieve,
            language=decision.language,
            explicit_language=decision.explicit_language,
            is_grief_sensitive=decision.is_grief_sensitive,
            is_short_social=decision.is_short_social,
            reason=decision.reason,
            intent=decision.intent_decision.to_dict() if decision.intent_decision else None,
        )

        # 3c. Phase 16: Context-aware safe deterministic tools (after Phase 09 intent routing)
        _tool_writing_contract = None
        if writing_coach or decision.primary_mode in ("grammar_edit", "rewrite", "translation", "creative_writing", "writing_coach", "summarize"):
            _tool_writing_contract = True  # suppresses false tool triggers on writing/edit tasks
        tool_res = try_deterministic_tool(
            raw,
            route_decision=decision,
            dialogue_state=ds_snapshot,
            writing_contract=_tool_writing_contract,
            clock=self.clock,
            timezone_name=self.clock.default_tz_name,
            run_context=RunContext(
                user_id=user_id,
                profile_id=profile_id,
                conversation_id=request.conversation_id,
                turn_id=turn_ctx.turn_id,
                timezone_name=self.clock.default_tz_name,
                clock=self.clock,
            ),
        )
        if tool_res is not None:
            dt = (time.perf_counter() - t_start) * 1000.0
            return self._make_response(
                request,
                answer=tool_res["answer"],
                mode="deterministic_tool",
                tool=tool_res["tool"],
                routing=routing_summary,
                metrics={
                    "latency_ms": round(dt, 1),
                    "retrieval_ms": 0.0,
                    "prompt_tokens": 0,
                    "eval_tokens": 0,
                    "extra_calls": 0,
                    "model": self.model,
                    "num_ctx": self.config.num_ctx,
                    "tool_selection": {
                        "tool": tool_res["tool"],
                        "status": tool_res.get("status", "ok"),
                        "timezone": self.clock.default_tz_name,
                    },
                },
            )

        # 3d. Phase 16: Honest boundary for live/current-world queries when offline
        if is_time_sensitive_external_query(raw) and decision.should_retrieve == "none":
            dt = (time.perf_counter() - t_start) * 1000.0
            return self._make_response(
                request,
                answer=(
                    "I cannot verify current real-time information (such as today's weather, "
                    "live market prices, recent news, latest releases, or current officeholders) "
                    "because I do not have live internet access. If you share the source data or "
                    "ask about historical facts, I can help with that."
                ),
                mode="capability_boundary",
                routing=routing_summary,
                metrics={
                    "latency_ms": round(dt, 1),
                    "retrieval_ms": 0.0,
                    "prompt_tokens": 0,
                    "eval_tokens": 0,
                    "extra_calls": 0,
                    "model": self.model,
                    "num_ctx": self.config.num_ctx,
                    "temporal_context": {"time_sensitive_external": True, "live_internet": False},
                },
            )

        # 3e. Phase 24: Safe deterministic social fast-path for pure greetings/farewells/acks
        if (
            self.config.deterministic_social_fast_path
            and decision.primary_mode in ("greeting", "farewell", "acknowledgment")
            and not [s for s in decision.secondary_intents if s not in ("greeting", "social_greeting", "farewell", "acknowledgment")]
            and not decision.is_grief_sensitive
            and not book_hash
            and not writing_coach
            and not strict_book
            and not getattr(request, "stream", False)
            and getattr(request, "stream_callback", None) is None
            and not getattr(ds_snapshot, "active_task", None)
            and not getattr(ds_snapshot, "pending_question", None)
            and self.memory.get_max_deletion_fence(user_id, profile_id) == turn_ctx.base_fence_version
        ):
            lang = (decision.language or "english").lower()
            if decision.primary_mode == "greeting":
                if lang == "hindi":
                    _fast_ans = "नमस्ते! बताइए, आज मैं आपकी क्या मदद कर सकता हूँ?"
                elif lang == "hinglish":
                    _fast_ans = "Namaste! Batao, aaj main aapki kya help kar sakta hoon?"
                else:
                    _fast_ans = "Hello! How can I help you today?"
            elif decision.primary_mode == "farewell":
                if lang == "hindi":
                    _fast_ans = "अलविदा! जब भी ज़रूरत हो, बात कर सकते हैं।"
                elif lang == "hinglish":
                    _fast_ans = "Theek hai, phir milte hain! Take care."
                else:
                    _fast_ans = "Goodbye! Take care."
            else:  # acknowledgment
                if lang == "hindi":
                    _fast_ans = "ठीक है, बताइए आगे क्या करना है।"
                elif lang == "hinglish":
                    _fast_ans = "Theek hai! Aur kuch help chahiye ho toh batao."
                else:
                    _fast_ans = "Got it! Let me know if you need anything else."
            dt = (time.perf_counter() - t_start) * 1000.0
            return self._make_response(
                request,
                answer=_fast_ans,
                mode=decision.primary_mode,
                routing=routing_summary,
                metrics={
                    "latency_ms": round(dt, 1),
                    "retrieval_ms": 0.0,
                    "prompt_tokens": 0,
                    "eval_tokens": 0,
                    "extra_calls": 0,
                    "model": self.model,
                    "num_ctx": self.config.num_ctx,
                    "deterministic_fast_path": True,
                },
            )

        # 3f. Phase 24: Resource-aware adaptation under host memory pressure
        _pressure = assess_resource_pressure(self.config)
        if _pressure.get("evict_caches"):
            self.memory_index.evict_to_max(max(16, self.config.cache_max_entries // 4))
            if hasattr(self.episodic_store, "_derived_index"):
                self.episodic_store._derived_index.evict_to_max(max(16, self.config.cache_max_entries // 4))

        # 4. Conditional RAG retrieval (with typed RetrievalPlan, doc_id scope, & deletion-epoch fence)
        rag_plan_meta: dict[str, Any] = {}
        doc_rag_epoch = self.doc_rag_registry.current_epoch(user_id, profile_id)
        reasoning_epoch = self.reasoning_registry.current_epoch(user_id, profile_id)
        auth_docs = tuple(d for d in getattr(request, "authorized_doc_ids", ()) if d) or ((book_hash,) if book_hash else ())
        conv_scope_key = (user_id, profile_id, request.conversation_id)
        with self._state_lock:
            _rag_forgotten = set(self._forgotten_terms.get((user_id, profile_id), ()))
            _prev_book = self._last_book_hash.get(conv_scope_key)
            self._last_book_hash[conv_scope_key] = book_hash
        doc_switched = bool(book_hash and _prev_book and _prev_book != book_hash)
        history_for_rag = [] if doc_switched else history

        def _epoch_valid_for_doc(did: str) -> bool:
            if not self.reasoning_registry.is_epoch_valid(user_id, profile_id, reasoning_epoch):
                return False
            return self.doc_rag_registry.is_epoch_valid(user_id, profile_id, did, doc_rag_epoch)

        hits, retrieval_used, retrieval_ms, retrieval_attempted, ret_warnings = self._conditional_retrieve(
            decision,
            raw,
            history_for_rag,
            book_hash,
            top_k,
            dialogue_state=ds_snapshot,
            forgotten_terms=_rag_forgotten,
            authorized_doc_ids=auth_docs,
            epoch_valid_fn=_epoch_valid_for_doc,
            plan_out=rag_plan_meta,
        )
        if book_hash and not _epoch_valid_for_doc(book_hash):
            hits = []
            retrieval_used = False
            ret_warnings.append("stale_doc_retrieval_discarded")
        # Determine explicit evidence status
        conflict_info = detect_evidence_conflicts(hits)
        injection_pages = detect_prompt_injection_in_hits(hits)
        if injection_pages:
            ret_warnings.append(f"prompt_injection_detected_in_doc:{injection_pages}")

        if not retrieval_attempted:
            evidence_status = "not_needed"
        elif not hits:
            evidence_status = "insufficient"
        elif conflict_info["has_conflict"]:
            evidence_status = "contradictory"
            ret_warnings.append(f"evidence_conflict:{conflict_info['signals']}")
        else:
            evidence_status = "sufficient"

        # If book_explicit ran retrieval and found zero relevant excerpts (including empty raw_hits!),
        # abstain cleanly in strict mode WITHOUT calling the LLM (0 fabricated citations, 0 wasted calls).
        if strict_book and decision.should_retrieve in ("book_explicit", "book_followup") and retrieval_attempted and not hits:
            dt = (time.perf_counter() - t_start) * 1000.0
            return self._make_response(
                request,
                answer=_abstain_message(decision.language, decision.explicit_language),
                mode=decision.primary_mode,
                routing=routing_summary,
                evidence=EvidenceProvenance(
                    book_hash=book_hash,
                    book_name=book_name,
                    retrieval_attempted=True,
                    retrieval_used=False,
                    evidence_status="insufficient",
                ),
                warnings=ret_warnings + ["no_relevant_excerpts"],
                metrics={"latency_ms": round(dt, 1), "retrieval_ms": round(retrieval_ms, 1), "prompt_tokens": 0, "eval_tokens": 0, "extra_calls": 0, "model": self.model, "num_ctx": self.config.num_ctx},
            )

        # If book_maybe got downgraded because no candidate passed relevance gating, switch to natural conversation
        if decision.primary_mode == "book_discuss" and not hits:
            decision.primary_mode = "general_knowledge"
            routing_summary.primary_mode = "general_knowledge"
            evidence_status = "not_needed"

        # 5. Capability registry, Phase 06 write-intent gate & fail-closed consent-gated memory read
        mem_scope = MemoryScope(
            user_id=user_id,
            profile_id=profile_id,
            conversation_id=request.conversation_id,
            project_id=request.project_id,
            doc_id=book_hash or "",
        )
        gate_res = evaluate_and_execute(
            self.memory,
            mem_scope,
            raw,
            source_role="user",
            source_message_id=f"{request.conversation_id}:t{len(history)}",
            request_permission=bool(request.memory_consent),
            op_id_prefix=f"turn:{request.conversation_id}:{turn_ctx.turn_id}",
        )
        # Apply authoritative transaction-scoped DeletionResult objects (Phase 07.3 / 07.4).
        # Pass this turn's own `base_fence_version` — never rely on mutable shared watermarks.
        owner_key = turn_ctx.owner_key
        forget_events = [e for e in gate_res.executed if e.get("action") == "FORGET"]
        clean_advanced_fv: int | None = None
        step5_invalidated = False
        for del_res in getattr(gate_res, "deletion_results", ()):
            advanced = self._apply_deletion_result(
                user_id,
                profile_id,
                del_res,
                expected_clean_fv=turn_ctx.base_fence_version,
            )
            if advanced:
                post_fv = int(getattr(del_res, "fence_version", 0) or 0)
                if clean_advanced_fv is None or post_fv > clean_advanced_fv:
                    clean_advanced_fv = post_fv
            elif bool(getattr(del_res, "committed", False)) or self._is_owner_tainted(owner_key):
                step5_invalidated = True
        if gate_res.ephemeral_redaction_tokens:
            self.record_ephemeral_redaction(user_id, profile_id, gate_res.ephemeral_redaction_tokens)
        if self._is_owner_tainted(owner_key) and not turn_ctx.owner_tainted:
            step5_invalidated = True

        gate_warnings: list[str] = list(history_warnings) + list(gate_res.warnings)
        if gate_res.has_consent_denial:
            gate_warnings.append("memory_write_consent_denied")

        # ADV-07.3-01 fix: If a deletion in Step 5 tainted the owner or encountered an intervening
        # external deletion, IMMEDIATELY rebuild `turn_ctx` (discarding pre-Step-5 history & memory).
        if step5_invalidated:
            rebuilt_ok = self._rebuild_turn_context(
                turn_ctx,
                request.history,
                mem_scope,
                request_memory_consent=bool(request.memory_consent),
                reason_warning="stale_history_invalidated_by_deletion_fence",
            )
            if not rebuilt_ok:
                dt_ms = (time.perf_counter() - t_start) * 1000.0
                return self._make_response(
                    request,
                    answer="I couldn't verify a fresh conversation context right now due to concurrent privacy updates. Please try again.",
                    mode=decision.primary_mode,
                    routing=routing_summary,
                    warnings=gate_warnings + list(turn_ctx.warnings),
                    metrics={
                        "latency_ms": round(dt_ms, 1),
                        "retrieval_ms": round(retrieval_ms, 1),
                        "prompt_tokens": 0,
                        "eval_tokens": 0,
                        "extra_calls": 0,
                        "model": self.model,
                        "num_ctx": self.config.num_ctx,
                    },
                )
            history = list(turn_ctx.history_snapshot)
            facts_allowed = turn_ctx.facts_allowed
            incomplete_del = turn_ctx.incomplete_deletion
            memory_block = turn_ctx.memory_block
            has_persistent_mems = bool(turn_ctx.memory_snapshot)
        else:
            # Clean local deletion originated by THIS turn on top of its own verified base fence:
            # scrub this turn's history snapshot and advance its base fence ONLY after scrubbing.
            if forget_events or gate_res.ephemeral_redaction_tokens:
                redaction_terms = self._get_forgotten_terms(owner_key)
                scrubbed_hist, post_forget_red = scrub_history_for_forgotten(history, redaction_terms)
                if post_forget_red:
                    gate_warnings.append(f"history_redacted_forgotten_terms:{post_forget_red}")
                history = scrubbed_hist
                turn_ctx.history_snapshot = tuple(scrubbed_hist)
            if clean_advanced_fv is not None and not turn_ctx.owner_tainted:
                turn_ctx.base_fence_version = clean_advanced_fv
                turn_ctx.validated_fence_version = clean_advanced_fv
                turn_ctx.context_generation += 1

            facts_allowed, consent_ver, incomplete_del, mem_snap, memory_block, mem_warns = (
                self._load_authorized_memory_snapshot(
                    mem_scope,
                    user_id=user_id,
                    profile_id=profile_id,
                    project_id=request.project_id,
                    doc_id=book_hash or "",
                    request_memory_consent=bool(request.memory_consent),
                    query=request.message,
                )
            )
            gate_warnings.extend(mem_warns)
            turn_ctx.facts_allowed = facts_allowed
            turn_ctx.consent_version = consent_ver
            turn_ctx.incomplete_deletion = incomplete_del
            turn_ctx.memory_snapshot = mem_snap
            turn_ctx.memory_block = memory_block
            has_persistent_mems = bool(mem_snap)

        # Truthful write-status note: never let the model claim "I will remember that" when denied,
        # and accurately distinguish forgetting memory vs deleting original conversation history (P1-04).
        write_status_note = ""
        if forget_events:
            removed_keys = [e["predicate"] for e in forget_events if e.get("removed")]
            absent_keys = [e["predicate"] for e in forget_events if not e.get("removed")]
            parts = []
            if removed_keys:
                parts.append(f"Removed from saved memory: {', '.join(removed_keys)}.")
            if absent_keys:
                parts.append(f"Not found in saved memory: {', '.join(absent_keys)}.")
            parts.append(
                "Original conversation history records and unmanaged external backups were NOT deleted."
            )
            write_status_note = "\n\n[Memory Gate Status]\n" + " ".join(parts)
        elif gate_res.has_consent_denial:
            write_status_note = (
                "\n\n[Memory Gate Status]\n"
                "Persistent memory is DISABLED for this session/profile. No fact was permanently saved. "
                "Do NOT say 'I will remember that' or claim permanent storage; tell the user honestly if relevant."
            )
        elif gate_res.clarifications:
            first_q = gate_res.clarifications[0].clarification_prompt or "Ask the user to clarify before saving."
            write_status_note = (
                f"\n\n[Memory Gate Status]\n"
                f"Ambiguous memory candidate — nothing was saved yet. Clarify briefly: {first_q}"
            )
        # ADV-08-01 fix: Whenever Step 5 executed a deletion or redaction (local OR concurrent),
        # reload `ds_snapshot` and re-render `dialogue_state_block` so a pre-Step-5 stale snapshot
        # can NEVER leak forgotten text into the outgoing LLM system prompt or trigger a self-inflicted
        # `version_conflict` on the same turn's commit.
        if forget_events or gate_res.ephemeral_redaction_tokens or clean_advanced_fv is not None or step5_invalidated:
            if step5_invalidated:
                dialogue_state_block = ""
            else:
                _refreshed_facts_ok, _refreshed_cv = self.memory.authorize_channel(
                    mem_scope, "allow_facts", request_permission=bool(request.memory_consent)
                )
                ds_snapshot = self.dialogue_state_store.get_state(
                    user_id=user_id,
                    profile_id=profile_id,
                    conversation_id=request.conversation_id,
                    project_id=request.project_id,
                    deletion_fence_version=turn_ctx.base_fence_version,
                    consent_version=int(_refreshed_cv),
                    active_doc_id=book_hash,
                )
                ds_expected_ver = ds_snapshot.state_version
                ds_expected_fv = turn_ctx.base_fence_version
                ds_expected_cv = int(_refreshed_cv)
                ds_proposal = classify_transition(
                    ds_snapshot,
                    raw,
                    route_mode=decision.primary_mode,
                    is_short_social=decision.is_short_social,
                    active_doc_id=book_hash,
                    transition_id=f"tr_{request.conversation_id}_{turn_ctx.turn_id}",
                )
                dialogue_state_block = render_dialogue_state_context(
                    ds_snapshot, is_short_social=decision.is_short_social
                )
                _ds_terms = self._get_forgotten_terms(owner_key)
                if dialogue_state_block and _ds_terms:
                    _scrubbed_ds, _ = scrub_history_for_forgotten(
                        [{"role": "system", "content": dialogue_state_block}], _ds_terms
                    )
                    dialogue_state_block = _scrubbed_ds[0]["content"]

        writing_contract = parse_writing_task(
            raw,
            target_language=decision.language,
            writing_coach_flag=writing_coach,
        )
        if writing_contract is not None and writing_contract.mode == WritingMode.WRITING_COACH:
            writing_coach = True

        num_predict, temperature = self.config.mode_budgets.get(decision.primary_mode, (384, 0.3))
        if decision.intent_decision is not None:
            depth = decision.intent_decision.response_depth.value
            if depth == "BRIEF":
                num_predict = min(num_predict, 96)
            elif depth == "DETAILED":
                num_predict = max(num_predict, 512)
        effective_think, think_warnings = self._resolve_think(request.think, mode=decision.primary_mode)

        # Phase 15: Allocate document evidence within RAG_MAX_CONTEXT_TOKENS and available budget.
        ev_budget_meta: dict[str, Any] = {}
        if hits:
            pre_budget = self.budget_manager.compute_available_input_budget(
                num_ctx=self.config.num_ctx,
                num_predict=num_predict,
                msg_count=2,
                think=effective_think,
            )["available_input_tokens"]
            raw_tok, _ = self.budget_manager.estimator.count(raw)
            ev_avail = max(128, pre_budget - 512 - raw_tok)
            hits, ev_budget_meta = allocate_document_evidence(
                hits,
                raw,
                ev_avail,
                estimator=self.budget_manager.estimator,
            )

        # Phase 20: Pre-generation EvidenceChain (document + authorized multi-hop memory)
        _r_plan_pre = build_reasoning_plan(
            raw,
            primary_mode=decision.primary_mode,
            should_retrieve=decision.should_retrieve,
            authorized_doc_ids=auth_docs,
            user_id=user_id,
            profile_id=profile_id,
            project_id=request.project_id,
            facts_allowed=facts_allowed,
            episodes_allowed=bool(getattr(self, "_default_allow_episodes", False)),
            history=history,
        )
        _pre_ev_nodes: list[EvidenceNode] = [
            EvidenceNode(
                node_id=str(h.get("chunk_id") or f"{h.get('doc_id') or book_hash}:p{h.get('page', 0)}"),
                source_type="document",
                text=str(h.get("primary_text") or h.get("text") or ""),
                doc_id=str(h.get("doc_id") or book_hash or ""),
                page=int(h["page"]) if h.get("page") is not None else None,
                chapter=str(h.get("chapter") or ""),
                score=float(h.get("multihop_rrf_score") or h.get("rrf_score") or h.get("score") or 0.0),
                hop=int(h.get("hop", 1)),
            )
            for h in hits
        ]
        if _r_plan_pre.requires_multihop and facts_allowed and not incomplete_del:
            from contextlib import closing as _closing
            with _closing(self.memory._connect()) as _conn:
                _rows = _conn.execute(
                    """SELECT fact_id, key, value, status, subject, valid_at, invalid_at, confidence
                       FROM memory_facts
                       WHERE user_id = ? AND profile_id = ? AND (project_id = ? OR project_id = '')
                         AND status != 'invalidated'
                       ORDER BY fact_id ASC""",
                    (user_id, profile_id, request.project_id or ""),
                ).fetchall()
            _mem_recs = [
                {
                    "fact_id": r[0],
                    "key": r[1],
                    "value": r[2],
                    "status": r[3],
                    "subject": r[4] or "user",
                    "valid_at": r[5],
                    "invalid_at": r[6],
                    "confidence": r[7],
                }
                for r in _rows
            ]
            _ep_recs: list[dict[str, Any]] = []
            _mh_mem_nodes, _ = run_multihop_memory_retrieval(_r_plan_pre, _mem_recs, _ep_recs, top_k=6)
            _pre_ev_nodes.extend(_mh_mem_nodes)

        _pre_ev_chain: EvidenceChain | None = None
        if _pre_ev_nodes:
            _pre_ev_chain = build_evidence_chain(_r_plan_pre, _pre_ev_nodes)
            rag_plan_meta["reasoning"] = _r_plan_pre.to_safe_dict()
            rag_plan_meta["evidence_chain"] = _pre_ev_chain.to_safe_dict()

        user_content = build_user_content(
            raw,
            decision,
            retrieved_hits=hits,
            strict_book=strict_book,
            evidence_status=evidence_status,
            writing_contract=writing_contract,
        )
        if _pre_ev_chain is not None and (_pre_ev_chain.computations or _pre_ev_chain.false_premise_detected or _pre_ev_chain.causal_overreach_risk or _r_plan_pre.requires_multihop):
            _ev_chain_block = format_evidence_chain_prompt_block(_pre_ev_chain, max_chars=900)
            if _ev_chain_block:
                user_content = f"{user_content}\n\n{_ev_chain_block}"
        _ds_pending_q = getattr(ds_snapshot, "pending_question", None)
        _ds_task_kws = tuple(getattr(ds_snapshot.active_task, "keywords", ()) or ()) if getattr(ds_snapshot, "active_task", None) else ()
        caps, overrides, user_name, messages, spec_meta = self._build_prompt_bundle(
            turn_ctx,
            raw=raw,
            decision=decision,
            book_hash=book_hash,
            book_name=book_name,
            strict_book=strict_book,
            write_status_note=write_status_note,
            writing_coach=writing_coach,
            user_content=user_content,
            dialogue_state_block=dialogue_state_block,
            writing_contract=writing_contract,
            num_predict=num_predict,
            think=effective_think,
            pending_question=_ds_pending_q,
            active_task_keywords=_ds_task_kws,
            evidence_budget_meta=ev_budget_meta,
        )
        ctx_budget_meta = spec_meta.get("context_budget", {})
        if ctx_budget_meta.get("overflow_detected"):
            ov_reason = ctx_budget_meta.get("overflow_reason") or "required_context_exceeds_budget"
            ov_warnings = list(ret_warnings) + list(think_warnings) + list(gate_warnings) + [f"context_budget_overflow:{ov_reason}"]
            dt_ms = (time.perf_counter() - t_start) * 1000.0
            pages = sorted({int(h["page"]) for h in hits})
            if ov_reason == "required_writing_source_exceeds_budget":
                ov_msg = (
                    "This text is too long to process safely in a single pass without truncating it. "
                    "Please split it into smaller sections or share the specific passage you'd like me to work on."
                )
            else:
                ov_msg = (
                    "Your request exceeds the available context window safely reserved for this model. "
                    "Please shorten the input or narrow the scope so nothing important is lost."
                )
            return self._make_response(
                request,
                answer=ov_msg,
                mode=decision.primary_mode,
                routing=routing_summary,
                evidence=EvidenceProvenance(
                    book_hash=book_hash,
                    book_name=book_name,
                    retrieval_attempted=retrieval_attempted,
                    retrieval_used=retrieval_used,
                    evidence_status=evidence_status,
                    retrieved_pages=pages,
                    sources=hits,
                ),
                warnings=ov_warnings,
                metrics={
                    "latency_ms": round(dt_ms, 1),
                    "retrieval_ms": round(retrieval_ms, 1),
                    "prompt_tokens": 0,
                    "eval_tokens": 0,
                    "model": self.model,
                    "num_ctx": self.config.num_ctx,
                    "think": effective_think,
                    "extra_calls": 0,
                    "behavioral_spec": spec_meta,
                    "context_budget": ctx_budget_meta,
                    "writing": writing_contract.to_dict() if writing_contract is not None else None,
                },
            )

        # 6. Guarded model dispatch (Phase 07.4) + Risk-Aware Streaming (Phase 21)
        _has_private_mem = bool(turn_ctx.memory_snapshot)
        _requires_mh = bool(_r_plan_pre.requires_multihop) if "_r_plan_pre" in locals() else False
        _delivery_tier = select_delivery_tier(
            decision.primary_mode,
            strict_book=strict_book,
            retrieval_used=retrieval_used,
            requires_multihop=_requires_mh,
            has_private_memory=_has_private_mem,
            writing_coach=writing_coach,
            is_grief_sensitive=decision.is_grief_sensitive,
            streaming_enabled=bool(request.stream),
        )
        _seq_counter = 0
        _ev_guard = StreamEventGuard(turn_ctx.turn_id, _generation_id, _session_gen)
        _delivered_parts: list[str] = []
        _tier2_buf: list[str] = []
        _ttft_visible_ms: float | None = None
        _ttft_validated_ms: float | None = None

        def _emit_stream_event(
            ev_type: StreamEventType,
            *,
            text: str = "",
            completion_status: str = "in_progress",
            error_code: str = "",
        ) -> None:
            nonlocal _seq_counter, _ttft_visible_ms, _ttft_validated_ms
            if request.stream_callback is None:
                return
            _seq_counter += 1
            ev = StreamEvent(
                turn_id=turn_ctx.turn_id,
                response_id=_response_id,
                generation_id=_generation_id,
                session_generation=_session_gen,
                seq=_seq_counter,
                event_type=ev_type,
                text=text,
                completion_status=completion_status,
                error_code=error_code,
                fence_version=turn_ctx.base_fence_version,
                consent_version=int(_ds_init_cv),
                tier=_delivery_tier.value,
            )
            ok_ev, _ = _ev_guard.accept(ev)
            if not ok_ev:
                return
            delivered = False
            try:
                request.stream_callback(ev)
                delivered = True
            except Exception:
                delivered = False
            if delivered and ev_type in (StreamEventType.TEXT_DELTA, StreamEventType.VALIDATED_TEXT) and text:
                if _ttft_visible_ms is None:
                    _ttft_visible_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                if ev_type == StreamEventType.VALIDATED_TEXT and _ttft_validated_ms is None:
                    _ttft_validated_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        if _is_continuation and _cont_rec_active is not None:
            user_content = build_semantic_continuation_prompt(_cont_rec_active, language_override=_int_lang_ov)
            if _cont_rec_active.evidence_hits and not hits:
                hits = list(_cont_rec_active.evidence_hits)
                retrieval_used = True
            caps, overrides, user_name, messages, spec_meta = self._build_prompt_bundle(
                turn_ctx,
                raw=raw,
                decision=decision,
                book_hash=book_hash,
                book_name=book_name,
                strict_book=strict_book,
                write_status_note=write_status_note,
                writing_coach=writing_coach,
                user_content=user_content,
                dialogue_state_block=dialogue_state_block,
                writing_contract=writing_contract,
                num_predict=num_predict,
                think=effective_think,
                pending_question=_ds_pending_q,
                active_task_keywords=_ds_task_kws,
                evidence_budget_meta=ev_budget_meta,
            )

        def _on_raw_stream_chunk(chunk_text: str) -> None:
            if _cancel_tok.is_cancelled:
                return
            # Check live deletion fence before emitting any visible delta
            if self.memory.get_max_deletion_fence(owner_key[0], owner_key[1]) != turn_ctx.base_fence_version:
                _cancel_tok.cancel(reason="deletion_fence_invalidated")
                return
            if _delivery_tier == DeliveryTier.TIER_1_DIRECT:
                _delivered_parts.append(chunk_text)
                _emit_stream_event(StreamEventType.TEXT_DELTA, text=chunk_text)
            elif _delivery_tier == DeliveryTier.TIER_2_BUFFERED:
                _tier2_buf.append(chunk_text)
                joined = "".join(_tier2_buf)
                if len(joined) >= 80 and any(joined.endswith(sep) for sep in (". ", "! ", "? ", "\n\n", "। ")):
                    if (
                        not detect_repetition_loop(joined, n=4)
                        and not check_false_capability_claim(joined, caps)
                        and not check_reversion(joined, overrides)
                    ):
                        _tier2_buf.clear()
                        _delivered_parts.append(joined)
                        _emit_stream_event(StreamEventType.VALIDATED_TEXT, text=joined)

        _lifecycle.transition(ResponseState.READY, reason="dispatch_ready")
        _lifecycle.transition(ResponseState.GENERATING, reason="inference_started")
        _emit_stream_event(StreamEventType.RESPONSE_STARTED)

        _stream_on_wire = bool(request.stream)
        _chunk_cb = _on_raw_stream_chunk if (_stream_on_wire and _delivery_tier in (DeliveryTier.TIER_1_DIRECT, DeliveryTier.TIER_2_BUFFERED)) else None

        dispatch_res = self._guarded_dispatch(
            turn_ctx,
            caller_history=request.history,
            mem_scope=mem_scope,
            request_memory_consent=bool(request.memory_consent),
            raw=raw,
            decision=decision,
            book_hash=book_hash,
            book_name=book_name,
            strict_book=strict_book,
            write_status_note=write_status_note,
            writing_coach=writing_coach,
            user_content=user_content,
            num_predict=num_predict,
            temperature=temperature,
            think=effective_think,
            caps=caps,
            overrides=overrides,
            user_name=user_name,
            messages=messages,
            spec_meta=spec_meta,
            writing_contract=writing_contract,
            is_retry=False,
            stream=_stream_on_wire,
            generation_id=_generation_id,
            cancel_token=_cancel_tok,
            on_raw_chunk=_chunk_cb,
            turn_start_ts=t_start,
        )
        caps = dispatch_res["caps"]
        overrides = dispatch_res["overrides"]
        user_name = dispatch_res["user_name"]
        messages = dispatch_res["messages"]
        if dispatch_res.get("spec_meta") is not None:
            spec_meta = dispatch_res["spec_meta"]
        answer = dispatch_res["content"]
        truncated = dispatch_res["truncated"]
        prompt_tok = dispatch_res["prompt_tok"]
        eval_tok = dispatch_res["eval_tok"]
        done_reason = dispatch_res["done_reason"]
        tok_s = dispatch_res["tok_s"]
        call_err = dispatch_res["call_err"]
        any_deleted_in_flight = bool(dispatch_res["deleted_in_flight"])
        dispatch_aborted = bool(dispatch_res["aborted"])
        was_cancelled = bool(dispatch_res.get("cancelled") or _cancel_tok.is_cancelled)
        _ttft_model_ms = dispatch_res.get("ttft_model_ms")
        extra_calls = 0
        warnings: list[str] = list(ret_warnings) + list(think_warnings)
        for tw in turn_ctx.warnings:
            if tw not in gate_warnings:
                gate_warnings.append(tw)

        def _return_cancelled_response() -> ConversationResponse:
            _tier2_buf.clear()
            partial_delivered = normalize_prose_whitespace("".join(_delivered_parts).strip())
            if partial_delivered:
                partial_delivered = safely_close_interrupted_structure(partial_delivered)
                _lifecycle.finalize_once(ResponseState.INTERRUPTED, delivered_text=partial_delivered, reason=_cancel_tok.reason or "user_cancelled")
                _emit_stream_event(StreamEventType.RESPONSE_INTERRUPTED, text="", completion_status="interrupted")
            else:
                _lifecycle.finalize_once(ResponseState.CANCELLED, delivered_text="", reason=_cancel_tok.reason or "user_cancelled")
                _emit_stream_event(StreamEventType.RESPONSE_CANCELLED, text="", completion_status="cancelled")
            self.generation_coordinator.release_generation(user_id, profile_id, request.conversation_id, _generation_id)
            if _lifecycle.can_persist():
                self.continuation_manager.record_response(
                    user_id=user_id,
                    profile_id=profile_id,
                    conversation_id=request.conversation_id,
                    response_id=_response_id,
                    original_request=_cont_rec_active.original_request if (_is_continuation and _cont_rec_active) else raw,
                    delivered_text=partial_delivered,
                    mode=decision.primary_mode,
                    requested_language=_int_lang_ov or decision.language,
                    book_hash=book_hash,
                    authorized_doc_ids=auth_docs,
                    evidence_hits=hits,
                    interrupted=True,
                    truncated=True,
                    truncation_reason="user_cancelled",
                    fence_version=turn_ctx.base_fence_version,
                    consent_version=int(_ds_init_cv),
                    is_continuation=_is_continuation,
                )
                _allow_msg_save, _msg_cv = self.memory.authorize_channel(
                    mem_scope, "allow_messages", request_permission=bool(request.memory_consent)
                )
                if _allow_msg_save:
                    self.memory.save_response_record(
                        mem_scope,
                        partial_delivered,
                        position=len(history) + 1,
                        response_metadata=_lifecycle.to_metadata_dict(),
                        expected_fence_version=turn_ctx.base_fence_version,
                        expected_consent_version=int(_msg_cv),
                        require_consent=True,
                        request_permission=bool(request.memory_consent),
                    )
            dt_ms = (time.perf_counter() - t_start) * 1000.0
            pages = sorted({int(h["page"]) for h in hits})
            return self._make_response(
                request,
                answer=partial_delivered,
                mode=decision.primary_mode,
                routing=routing_summary,
                evidence=EvidenceProvenance(
                    book_hash=book_hash,
                    book_name=book_name,
                    retrieval_attempted=retrieval_attempted,
                    retrieval_used=retrieval_used,
                    evidence_status=evidence_status,
                    retrieved_pages=pages,
                    cited_pages=[],
                    sources=hits,
                ),
                truncated=bool(partial_delivered),
                warnings=warnings + ["generation_cancelled"],
                response_id=_response_id,
                lifecycle_state=_lifecycle.state.value,
                interrupted=bool(partial_delivered),
                delivery_tier=_delivery_tier.value,
                metrics={
                    "latency_ms": round(dt_ms, 1),
                    "retrieval_ms": round(retrieval_ms, 1),
                    "ttft_model_ms": _ttft_model_ms,
                    "ttft_visible_ms": _ttft_visible_ms,
                    "ttft_validated_ms": _ttft_validated_ms,
                    "prompt_tokens": prompt_tok,
                    "eval_tokens": eval_tok,
                    "tok_s": tok_s,
                    "done_reason": "cancelled",
                    "model": self.model,
                    "num_ctx": self.config.num_ctx,
                    "think": effective_think,
                    "extra_calls": extra_calls,
                },
            )

        if was_cancelled and not any_deleted_in_flight:
            return _return_cancelled_response()

        if dispatch_aborted:
            warnings.extend(gate_warnings)
            _lifecycle.finalize_once(ResponseState.INVALIDATED, delivered_text="", reason="dispatch_aborted_stale_context")
            _emit_stream_event(StreamEventType.RESPONSE_INVALIDATED, completion_status="invalidated", error_code=str(call_err or "aborted_stale_context"))
            self.generation_coordinator.release_generation(user_id, profile_id, request.conversation_id, _generation_id)
            dt_ms = (time.perf_counter() - t_start) * 1000.0
            pages = sorted({int(h["page"]) for h in hits})
            return self._make_response(
                request,
                answer="I couldn't verify a fresh conversation context right now due to concurrent privacy updates. Please try again.",
                mode=decision.primary_mode,
                routing=routing_summary,
                evidence=EvidenceProvenance(
                    book_hash=book_hash,
                    book_name=book_name,
                    retrieval_attempted=retrieval_attempted,
                    retrieval_used=retrieval_used,
                    evidence_status=evidence_status,
                    retrieved_pages=pages,
                    cited_pages=[],
                    sources=hits,
                ),
                truncated=False,
                warnings=warnings,
                response_id=_response_id,
                lifecycle_state=_lifecycle.state.value,
                interrupted=False,
                delivery_tier=_delivery_tier.value,
                metrics={
                    "latency_ms": round(dt_ms, 1),
                    "retrieval_ms": round(retrieval_ms, 1),
                    "prompt_tokens": 0,
                    "eval_tokens": 0,
                    "tok_s": 0.0,
                    "done_reason": done_reason,
                    "model": self.model,
                    "num_ctx": self.config.num_ctx,
                    "think": effective_think,
                    "extra_calls": 0,
                },
            )
        if call_err is not None:
            warnings.append(call_err)
            _lifecycle.finalize_once(ResponseState.FAILED, delivered_text="", reason=call_err)
            _emit_stream_event(StreamEventType.RESPONSE_FAILED, completion_status="failed", error_code=call_err)
            self.generation_coordinator.release_generation(user_id, profile_id, request.conversation_id, _generation_id)
            if call_err.startswith("model_not_found:"):
                fail_msg = (
                    f"Model '{self.model}' is not available on {self.ollama_host}. "
                    "Check `ollama list` or set `JVH_MODEL` to an installed tag."
                )
            elif call_err.startswith("ollama_timeout:"):
                fail_msg = "The local model timed out before finishing. Please try a shorter request or check host load."
            elif call_err.startswith("unsupported_think_mode:"):
                fail_msg = f"Model '{self.model}' does not support thinking mode. Disable `think` and retry."
            else:
                fail_msg = (
                    f"Unable to reach Ollama at {self.ollama_host}. "
                    "Please make sure the Ollama service is running and try again."
                )
            dt_ms = (time.perf_counter() - t_start) * 1000.0
            pages = sorted({int(h["page"]) for h in hits})
            return self._make_response(
                request,
                answer=fail_msg,
                mode=decision.primary_mode,
                routing=routing_summary,
                evidence=EvidenceProvenance(
                    book_hash=book_hash,
                    book_name=book_name,
                    retrieval_attempted=retrieval_attempted,
                    retrieval_used=retrieval_used,
                    evidence_status=evidence_status,
                    retrieved_pages=pages,
                    cited_pages=[],
                    sources=hits,
                ),
                truncated=False,
                warnings=warnings,
                response_id=_response_id,
                lifecycle_state=_lifecycle.state.value,
                interrupted=False,
                delivery_tier=_delivery_tier.value,
                metrics={
                    "latency_ms": round(dt_ms, 1),
                    "retrieval_ms": round(retrieval_ms, 1),
                    "prompt_tokens": 0,
                    "eval_tokens": 0,
                    "tok_s": 0.0,
                    "done_reason": done_reason,
                    "model": self.model,
                    "num_ctx": self.config.num_ctx,
                    "think": effective_think,
                    "extra_calls": 0,
                },
            )

        # 7. Complete validation pass (citations, claims, quotes, capabilities, safety, language, social policy)
        _lifecycle.transition(ResponseState.VALIDATING, reason="post_generation_validation")
        pages = sorted({int(h["page"]) for h in hits})
        _priv_tokens = tuple(
            str(m.get("value") or "")
            for m in (turn_ctx.memory_snapshot or ())
            if isinstance(m, dict) and m.get("value")
        )
        answer, v_warn, claim_report, retry_reason, is_hard_fail = self._validate_candidate_answer(
            answer,
            raw=raw,
            decision=decision,
            caps=caps,
            user_name=user_name,
            overrides=overrides,
            hits=hits,
            pages=pages,
            book_hash=book_hash,
            strict_book=strict_book,
            retrieval_attempted=retrieval_attempted,
            private_tokens=_priv_tokens,
            writing_contract=writing_contract,
        )
        warnings.extend(v_warn)
        if _pre_ev_chain is not None:
            _mh_pre_val = validate_multihop_answer(answer, _pre_ev_chain, valid_pages=pages)
            if not _mh_pre_val["valid"]:
                warnings.extend(f"multihop_validation:{iss}" for iss in _mh_pre_val["issues"])
                if not retry_reason:
                    retry_reason = (
                        "Follow the Multi-Hop Evidence Chain strictly: include exact units/values, "
                        "do not accept false premises, and do not claim unproven causation."
                    )

        if _cancel_tok.is_cancelled and not any_deleted_in_flight:
            return _return_cancelled_response()

        # Bounded corrective regeneration (at most MAX_GROUNDING_RETRIES / MAX_VALIDATOR_RETRIES = 1)
        max_retries = min(MAX_VALIDATOR_RETRIES, MAX_GROUNDING_RETRIES) if strict_book else MAX_VALIDATOR_RETRIES
        if retry_reason and extra_calls < max_retries and not _cancel_tok.is_cancelled:
            warnings.append(f"retry:{retry_reason[:40]}")
            _lifecycle.transition(ResponseState.GENERATING, reason="bounded_corrective_retry")
            retry_dispatch = self._guarded_dispatch(
                turn_ctx,
                caller_history=request.history,
                mem_scope=mem_scope,
                request_memory_consent=bool(request.memory_consent),
                raw=raw,
                decision=decision,
                book_hash=book_hash,
                book_name=book_name,
                strict_book=strict_book,
                write_status_note=write_status_note,
                writing_coach=writing_coach,
                user_content=user_content,
                num_predict=num_predict,
                temperature=min(0.45, temperature + 0.1),
                think=effective_think,
                caps=caps,
                overrides=overrides,
                user_name=user_name,
                messages=messages,
                spec_meta=spec_meta,
                writing_contract=writing_contract,
                is_retry=True,
                retry_reason=retry_reason,
                stream=_stream_on_wire,
                generation_id=_generation_id,
                cancel_token=_cancel_tok,
                on_raw_chunk=None,
            )
            _lifecycle.transition(ResponseState.VALIDATING, reason="post_retry_validation")
            for tw in turn_ctx.warnings:
                if tw not in gate_warnings:
                    gate_warnings.append(tw)
            caps = retry_dispatch["caps"]
            overrides = retry_dispatch["overrides"]
            user_name = retry_dispatch["user_name"]
            messages = retry_dispatch["messages"]
            if retry_dispatch.get("spec_meta") is not None:
                spec_meta = retry_dispatch["spec_meta"]
            if retry_dispatch["deleted_in_flight"]:
                any_deleted_in_flight = True
            if (retry_dispatch.get("cancelled") or _cancel_tok.is_cancelled) and not any_deleted_in_flight:
                return _return_cancelled_response()
            answer2 = retry_dispatch["content"]
            trunc2 = retry_dispatch["truncated"]
            pt2 = retry_dispatch["prompt_tok"]
            et2 = retry_dispatch["eval_tok"]
            dr2 = retry_dispatch["done_reason"]
            ts2 = retry_dispatch["tok_s"]
            err2 = retry_dispatch["call_err"]
            if not retry_dispatch["aborted"]:
                extra_calls += 1
            prompt_tok += pt2
            eval_tok += et2
            if retry_dispatch["aborted"]:
                warnings.append("retry_aborted_stale_context")
                answer = "I couldn't verify a fresh conversation context right now due to concurrent privacy updates. Please try again."
                claim_report = classify_claim_support(
                    answer, hits, book_hash=book_hash, strict_book=strict_book
                )
            elif err2 is None and answer2:
                # Revalidate the COMPLETE regenerated response (no silent bypass!)
                answer2, v_warn2, claim_report2, retry_reason2, is_hard_fail2 = self._validate_candidate_answer(
                    answer2,
                    raw=raw,
                    decision=decision,
                    caps=caps,
                    user_name=user_name,
                    overrides=overrides,
                    hits=hits,
                    pages=pages,
                    book_hash=book_hash,
                    strict_book=strict_book,
                    retrieval_attempted=retrieval_attempted,
                    private_tokens=_priv_tokens,
                    writing_contract=writing_contract,
                )
                warnings.extend(v_warn2)
                answer = answer2
                claim_report = claim_report2
                retry_reason = retry_reason2
                is_hard_fail = is_hard_fail2
                truncated = trunc2
                done_reason = dr2
                if ts2 > 0:
                    tok_s = ts2
                if retry_reason2 and is_hard_fail2:
                    warnings.append("post_retry_validation_failed_fallback")
                    answer = self._safe_validation_fallback(
                        decision, strict_book=strict_book, retrieval_attempted=retrieval_attempted, book_hash=book_hash
                    )
                    # Recompute clean claim report on safe fallback
                    claim_report = classify_claim_support(
                        answer, hits, book_hash=book_hash, strict_book=strict_book
                    )
            elif err2 is not None:
                warnings.append(f"retry_failed:{err2}")
                if is_hard_fail:
                    answer = self._safe_validation_fallback(
                        decision, strict_book=strict_book, retrieval_attempted=retrieval_attempted, book_hash=book_hash
                    )
        elif retry_reason and is_hard_fail:
            # No retry budget left and initial answer still had a hard failure
            warnings.append("validation_failed_fallback")
            answer = self._safe_validation_fallback(
                decision, strict_book=strict_book, retrieval_attempted=retrieval_attempted, book_hash=book_hash
            )
            claim_report = classify_claim_support(
                answer, hits, book_hash=book_hash, strict_book=strict_book
            )

        # In non-strict book mode with empty retrieval, ensure no stray fabricated citations remain
        if not hits and (retrieval_attempted or bool(book_hash)):
            answer, extra_bad = strip_invalid_citations(answer, [])
            if extra_bad:
                warnings.append(f"invalid_page_citations_stripped:{extra_bad}")

        cited_pages = [p for p in extract_cited_pages(answer) if p in set(pages)] if pages else []

        if decision.primary_mode == "grammar_edit" and "post_retry_validation_failed_fallback" not in warnings and "validation_failed_fallback" not in warnings:
            src_for_meaning = (
                writing_contract.source_text
                if (writing_contract is not None and getattr(writing_contract, "source_text", ""))
                else raw
            )
            warnings.extend(check_meaning_diff(src_for_meaning, answer))

        reverted = check_reversion(answer, overrides)
        if reverted:
            warnings.append(f"correction_reversion:{reverted}")

        # Format-preserving single-space prose normalization
        answer = normalize_prose_whitespace(answer)
        if _is_continuation and _cont_rec_active is not None and answer:
            answer, _dedup_stats = deduplicate_continuation_output(_cont_rec_active, answer)
            if _dedup_stats.get("removed_items") or _dedup_stats.get("removed_sentences") or _dedup_stats.get("trimmed_overlap_chars"):
                warnings.append("continuation_overlap_deduplicated")
        if not answer:
            answer = (
                _abstain_message(decision.language, decision.explicit_language)
                if (strict_book and (retrieval_attempted or retrieval_used))
                else "Sorry, I couldn't generate a response right now. Please try again."
            )

        # Prevent stale in-flight results from being recorded into `_canonical_turns` if a deletion
        # occurred while model inference was in flight (or during retry).
        post_llm_db_fv = self.memory.get_max_deletion_fence(owner_key[0], owner_key[1])
        post_llm_clean_fv = self._get_clean_fence(owner_key)
        deleted_in_flight = any_deleted_in_flight or (post_llm_db_fv != turn_ctx.base_fence_version)
        if deleted_in_flight:
            answer = "Response invalidated due to concurrent privacy deletion."
            _tier2_buf.clear()

        # Emit remaining validated text for TIER_2_BUFFERED / TIER_3_FULL_VALIDATION / non-stream
        if request.stream and not _cancel_tok.is_cancelled and not deleted_in_flight:
            if _delivery_tier == DeliveryTier.TIER_3_FULL_VALIDATION or not _delivered_parts or extra_calls > 0:
                _emit_stream_event(StreamEventType.VALIDATED_TEXT, text=answer)
            elif _delivery_tier == DeliveryTier.TIER_2_BUFFERED and _tier2_buf:
                rem_t2 = normalize_prose_whitespace("".join(_tier2_buf).strip())
                _tier2_buf.clear()
                if rem_t2:
                    _emit_stream_event(StreamEventType.VALIDATED_TEXT, text=rem_t2)

        for gw in gate_warnings:
            if gw not in warnings:
                warnings.append(gw)
        if post_llm_db_fv > post_llm_clean_fv:
            self._taint_owner(owner_key)
        if not forget_events and not deleted_in_flight and turn_ctx.status != "ABORTED":
            self._record_canonical_turn(
                user_id,
                profile_id,
                request.project_id,
                book_hash or "",
                request.conversation_id,
                raw,
                answer,
            )

        # Phase 08: Commit dialogue-state transition ONLY after response & fence validation.
        # Failed, cancelled, aborted, or fence-stale turns never advance task state to COMPLETED.
        ds_commit_status = "skipped_stale_or_aborted"
        ds_final = ds_snapshot
        if not deleted_in_flight and turn_ctx.status != "ABORTED" and call_err is None:
            _post_facts_ok, _post_cv = self.memory.authorize_channel(
                mem_scope, "allow_facts", request_permission=bool(request.memory_consent)
            )
            if ds_proposal.transition == TransitionType.COMPLETE_TASK and truncated:
                ds_proposal.answer_completion = AnswerCompletionState.INCOMPLETE
            elif truncated:
                ds_proposal.answer_completion = AnswerCompletionState.INCOMPLETE
            elif ds_proposal.answer_completion is None:
                ds_proposal.answer_completion = AnswerCompletionState.COMPLETE
            ds_proposal.previous_assistant_action = (
                "asked_clarification"
                if ds_proposal.transition == TransitionType.ASK_CLARIFICATION
                else ("answered_" + decision.primary_mode)
            )
            if "?" in answer[-120:] and not decision.is_short_social:
                ds_proposal.pending_question = answer[-120:].strip()
            # If Step 5 cleaned/advanced this turn's fence locally, align expected fence.
            _eff_expected_fv = ds_expected_fv if not clean_advanced_fv else turn_ctx.base_fence_version
            _eff_expected_cv = ds_expected_cv
            tr_res = self.dialogue_state_store.commit_transition(
                ds_proposal,
                user_id=user_id,
                profile_id=profile_id,
                conversation_id=request.conversation_id,
                project_id=request.project_id,
                expected_state_version=ds_expected_ver,
                expected_deletion_fence=_eff_expected_fv,
                expected_consent_version=_eff_expected_cv,
                live_deletion_fence=post_llm_db_fv,
                live_consent_version=int(_post_cv),
            )
            ds_commit_status = tr_res.status
            ds_final = tr_res.state
            if not tr_res.ok and tr_res.status not in ("duplicate_noop",):
                warnings.append(f"dialogue_state_commit:{tr_res.status}")

        if _pre_ev_chain is not None:
            _mh_val = validate_multihop_answer(answer, _pre_ev_chain, valid_pages=pages)
            if not _mh_val["valid"]:
                warnings.extend(f"multihop_post_validation:{iss}" for iss in _mh_val["issues"])
                if "accepted_false_premise" in _mh_val["issues"] and _pre_ev_chain.false_premise_note:
                    answer = f"{_pre_ev_chain.false_premise_note} I cannot confirm the premise of your question."

        dt_ms = (time.perf_counter() - t_start) * 1000.0
        _final_state = ResponseState.INVALIDATED if deleted_in_flight else ResponseState.COMPLETED
        _lifecycle.truncated = bool(truncated)
        _lifecycle.truncation_reason = done_reason
        _lifecycle.finalize_once(_final_state, delivered_text=answer, reason="turn_finished")
        if _final_state == ResponseState.INVALIDATED:
            _emit_stream_event(StreamEventType.RESPONSE_INVALIDATED, completion_status="invalidated")
        else:
            _emit_stream_event(
                StreamEventType.RESPONSE_COMPLETED,
                completion_status="truncated" if truncated else "completed",
            )
        self.generation_coordinator.release_generation(user_id, profile_id, request.conversation_id, _generation_id)

        if not deleted_in_flight and not forget_events and turn_ctx.status != "ABORTED":
            self.continuation_manager.record_response(
                user_id=user_id,
                profile_id=profile_id,
                conversation_id=request.conversation_id,
                response_id=_response_id,
                original_request=_cont_rec_active.original_request if (_is_continuation and _cont_rec_active) else raw,
                delivered_text=answer,
                mode=decision.primary_mode,
                requested_language=_int_lang_ov or decision.language,
                book_hash=book_hash,
                authorized_doc_ids=auth_docs,
                evidence_hits=hits,
                interrupted=False,
                truncated=bool(truncated),
                truncation_reason=done_reason,
                fence_version=turn_ctx.base_fence_version,
                consent_version=int(_ds_init_cv),
                is_continuation=_is_continuation,
            )
            _allow_msg_save, _msg_cv = self.memory.authorize_channel(
                mem_scope, "allow_messages", request_permission=bool(request.memory_consent)
            )
            if _allow_msg_save:
                self.memory.save_response_record(
                    mem_scope,
                    answer,
                    position=len(history) + 1,
                    response_metadata=_lifecycle.to_metadata_dict(),
                    expected_fence_version=post_llm_db_fv,
                    expected_consent_version=int(_msg_cv),
                    require_consent=True,
                    request_permission=bool(request.memory_consent),
                )
            # Phase 22: defer eligible noncritical memory maintenance on completed, authorized turns only.
            if getattr(self, "background_store", None) is not None and not truncated and not _lifecycle.interrupted:
                _allow_bg_facts, _bg_cv = self.memory.authorize_channel(
                    mem_scope, "allow_facts", request_permission=bool(request.memory_consent)
                )
                if _allow_bg_facts and gate_res.executed:
                    _bg_refs: list[str] = []
                    _bg_vers: dict[str, int] = {}
                    _bg_conn = self.memory._connect()
                    try:
                        if mem_scope.doc_id:
                            _bg_rows = _bg_conn.execute(
                                "SELECT fact_id, version FROM memory_facts "
                                "WHERE user_id=? AND profile_id=? AND project_id=? AND doc_id=? AND status='approved' "
                                "ORDER BY updated_at DESC, fact_id DESC LIMIT 100",
                                (mem_scope.user_id, mem_scope.profile_id, mem_scope.project_id, mem_scope.doc_id),
                            ).fetchall()
                        else:
                            _bg_rows = _bg_conn.execute(
                                "SELECT fact_id, version FROM memory_facts "
                                "WHERE user_id=? AND profile_id=? AND project_id=? "
                                "AND (doc_id IS NULL OR doc_id='') AND status='approved' "
                                "ORDER BY updated_at DESC, fact_id DESC LIMIT 100",
                                (mem_scope.user_id, mem_scope.profile_id, mem_scope.project_id),
                            ).fetchall()
                        for _br in _bg_rows:
                            _ref = f"fact:{int(_br['fact_id'])}"
                            _bg_refs.append(_ref)
                            _bg_vers[_ref] = int(_br["version"])
                    finally:
                        _bg_conn.close()
                    if _bg_refs:
                        self.enqueue_background_maintenance(
                            JobType.CONSOLIDATE_MEMORIES,
                            mem_scope,
                            source_refs=_bg_refs,
                            source_versions=_bg_vers,
                            priority=60,
                        )

        return self._make_response(
            request,
            answer=answer,
            mode=decision.primary_mode,
            routing=routing_summary,
            evidence=EvidenceProvenance(
                book_hash=book_hash,
                book_name=book_name,
                retrieval_attempted=retrieval_attempted,
                retrieval_used=retrieval_used,
                evidence_status=evidence_status,
                retrieved_pages=pages,
                cited_pages=cited_pages,
                sources=hits,
                claim_validations=claim_report.get("claims", []),
                verification_summary=claim_report.get("summary", {}),
            ),
            truncated=truncated,
            warnings=warnings,
            response_id=_response_id,
            lifecycle_state=_lifecycle.state.value,
            interrupted=_lifecycle.interrupted,
            delivery_tier=_delivery_tier.value,
            metrics={
                "latency_ms": round(dt_ms, 1),
                "retrieval_ms": round(retrieval_ms, 1),
                "ttft_model_ms": _ttft_model_ms,
                "ttft_visible_ms": _ttft_visible_ms,
                "ttft_validated_ms": _ttft_validated_ms,
                "prompt_tokens": prompt_tok,
                "eval_tokens": eval_tok,
                "tok_s": tok_s,
                "done_reason": done_reason,
                "model": self.model,
                "num_ctx": self.config.num_ctx,
                "think": effective_think,
                "extra_calls": extra_calls,
                "behavioral_spec": spec_meta,
                "context_budget": spec_meta.get("context_budget") if isinstance(spec_meta, dict) else None,
                "rag_plan": rag_plan_meta,
                "writing": writing_contract.to_dict() if writing_contract is not None else None,
                "memory_events": _sanitize_memory_events(gate_res.executed),
                "memory_temp_count": len(gate_res.temporary_items),
                "memory_clarifications": len(gate_res.clarifications),
                "memory_llm_called": gate_res.llm_called,
                "dialogue_state": {
                    "lifecycle": ds_final.lifecycle.value,
                    "state_version": ds_final.state_version,
                    "session_generation": ds_final.session_generation,
                    "last_transition": ds_final.last_transition,
                    "transition_status": ds_commit_status,
                    "active_task_status": ds_final.active_task.status.value if ds_final.active_task else None,
                    "paused_topic_count": len(ds_final.paused_topics),
                    "paused_task_count": len(ds_final.paused_tasks),
                    "correction_version": ds_final.correction_version,
                    "answer_completion": ds_final.answer_completion.value,
                },
            },
        )

    def stream_handle(
        self,
        request: ConversationRequest,
        *,
        max_pending_events: int = 256,
        max_buffered_bytes: int = 131072,
        put_timeout_s: float = 5.0,
    ) -> tuple[Any, dict[str, Any]]:
        """Run `handle()` with bounded backpressure streaming.

        Returns `(event_iterator, result_holder)` where `result_holder["response"]` is populated
        with the final `ConversationResponse` once generation finishes.
        """
        buf = BoundedStreamBuffer(
            max_pending_events=max_pending_events,
            max_buffered_bytes=max_buffered_bytes,
        )
        tok = request.cancel_token if isinstance(request.cancel_token, CancellationToken) else CancellationToken(make_id("gen"), 0)
        result_holder: dict[str, Any] = {"response": None, "error": None, "buffer": buf, "cancel_token": tok}

        def _on_ev(ev: StreamEvent) -> None:
            if not buf.put(ev, cancel_token=tok, timeout_s=put_timeout_s):
                tok.cancel(reason="slow_consumer_backpressure")

        stream_req = ConversationRequest(
            message=request.message,
            user_id=request.user_id,
            profile_id=request.profile_id,
            conversation_id=request.conversation_id,
            project_id=request.project_id,
            history=request.history,
            book_hash=request.book_hash,
            book_name=request.book_name,
            authorized_doc_ids=request.authorized_doc_ids,
            strict_book=request.strict_book,
            top_k=request.top_k,
            memory_consent=request.memory_consent,
            interaction_mode=request.interaction_mode,
            writing_coach=request.writing_coach,
            think=request.think,
            config_override=request.config_override,
            stream=True,
            cancel_token=tok,
            stream_callback=_on_ev,
        )

        def _worker() -> None:
            try:
                result_holder["response"] = self.handle(stream_req)
            except Exception as exc:
                result_holder["error"] = exc
            finally:
                buf.close()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

        def _iter_events():
            try:
                while True:
                    ev = buf.get(timeout_s=0.05)
                    if ev is not None:
                        yield ev
                    elif not t.is_alive() and buf.pending_count == 0:
                        break
            finally:
                if t.is_alive():
                    tok.cancel(reason="consumer_disconnected")
                buf.close()
                t.join(timeout=2.0)

        return _iter_events(), result_holder


