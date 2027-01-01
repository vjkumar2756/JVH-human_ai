"""Typed request and response contracts for JVH Human AI's unified pipeline.

Defines the single authoritative contract shared across CLI (`main.py`),
Streamlit UI (`app.py`), compatibility facade (`rag.py`), and evaluation
(`eval/eval_suite.py`).
"""

from __future__ import annotations

import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Any

from .config import RAG_TOP_K, RuntimeConfig

VALID_INTERACTION_MODES = frozenset({"auto", "chat", "pdf", "writing_coach"})
_DISALLOWED_IDS = frozenset({"", "none", "null", "default"})


def _has_invisible_control(value: str) -> bool:
    return any(unicodedata.category(ch) in {"Cf", "Cc"} for ch in value)


def _ephemeral_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class ConversationRequest:
    """Authoritative per-turn request sent to `ConversationalPipeline.handle()`."""

    message: str
    user_id: str = field(default_factory=lambda: _ephemeral_id("anon"))
    profile_id: str = field(default_factory=lambda: _ephemeral_id("prof"))
    conversation_id: str = field(default_factory=lambda: _ephemeral_id("conv"))
    project_id: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)
    book_hash: str | None = None
    book_name: str | None = None
    authorized_doc_ids: tuple[str, ...] = ()
    strict_book: bool = False
    top_k: int = RAG_TOP_K
    memory_consent: bool = False
    interaction_mode: str = "auto"
    writing_coach: bool = False
    think: bool | None = None
    config_override: RuntimeConfig | None = None
    stream: bool = False
    cancel_token: Any = None
    stream_callback: Any = None

    def validate(self) -> None:
        """Raise ValueError on structurally invalid requests."""
        if not isinstance(self.message, str):
            raise ValueError("request.message must be a string.")
        for field_name, val in (
            ("user_id", self.user_id),
            ("profile_id", self.profile_id),
            ("conversation_id", self.conversation_id),
        ):
            raw = val or ""
            stripped = raw.strip()
            if stripped.lower() in _DISALLOWED_IDS or _has_invisible_control(raw):
                raise ValueError(f"request.{field_name} must be an explicit non-default identifier.")
        if self.top_k < 1:
            raise ValueError(f"request.top_k must be >= 1, got {self.top_k}.")
        if self.interaction_mode not in VALID_INTERACTION_MODES:
            raise ValueError(
                f"Invalid interaction_mode '{self.interaction_mode}'. "
                f"Expected one of {sorted(VALID_INTERACTION_MODES)}."
            )
        if not isinstance(self.history, list):
            raise ValueError("request.history must be a list of message dicts.")


@dataclass
class RoutingSummary:
    """Observable single-pass routing decision attached to every response."""

    primary_mode: str
    secondary_intents: list[str] = field(default_factory=list)
    should_retrieve: str = "none"
    language: str = "english"
    explicit_language: str | None = None
    is_grief_sensitive: bool = False
    is_short_social: bool = False
    reason: str = ""
    intent: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "primary_mode": self.primary_mode,
            "secondary_intents": list(self.secondary_intents),
            "should_retrieve": self.should_retrieve,
            "language": self.language,
            "explicit_language": self.explicit_language,
            "is_grief_sensitive": self.is_grief_sensitive,
            "is_short_social": self.is_short_social,
            "reason": self.reason,
        }
        if self.intent is not None:
            out["intent"] = dict(self.intent)
        return out


@dataclass
class EvidenceProvenance:
    """Explicit separation of retrieval attempt, available evidence, cited pages & claim checks."""

    book_hash: str | None = None
    book_name: str | None = None
    retrieval_attempted: bool = False
    retrieval_used: bool = False
    evidence_status: str = "not_needed"  # not_needed | sufficient | insufficient | contradictory | unavailable
    retrieved_pages: list[int] = field(default_factory=list)
    cited_pages: list[int] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    claim_validations: list[dict[str, Any]] = field(default_factory=list)
    verification_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_hash": self.book_hash,
            "book_name": self.book_name,
            "retrieval_attempted": self.retrieval_attempted,
            "retrieval_used": self.retrieval_used,
            "evidence_status": self.evidence_status,
            "retrieved_pages": list(self.retrieved_pages),
            "cited_pages": list(self.cited_pages),
            "sources": list(self.sources),
            "claim_validations": list(self.claim_validations),
            "verification_summary": dict(self.verification_summary),
        }


@dataclass
class ConversationResponse:
    """Authoritative response returned by `ConversationalPipeline.handle()`."""

    answer: str
    mode: str
    user_id: str = ""
    profile_id: str = ""
    conversation_id: str = ""
    memory_consent: bool = False
    interaction_mode: str = "auto"
    book_hash: str | None = None
    routing: RoutingSummary | None = None
    evidence: EvidenceProvenance = field(default_factory=EvidenceProvenance)
    truncated: bool = False
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    tool: str | None = None
    response_id: str = ""
    lifecycle_state: str = "COMPLETED"
    interrupted: bool = False
    delivery_tier: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to backward-compatible dict with full provenance fields."""
        out: dict[str, Any] = {
            "answer": self.answer,
            "mode": self.mode,
            "user_id": self.user_id,
            "profile_id": self.profile_id,
            "conversation_id": self.conversation_id,
            "memory_consent": self.memory_consent,
            "interaction_mode": self.interaction_mode,
            "book_hash": self.book_hash,
            "secondary_intents": list(self.routing.secondary_intents) if self.routing else [],
            "routing": self.routing.to_dict() if self.routing else None,
            "evidence": self.evidence.to_dict(),
            "sources": list(self.evidence.sources),
            "pages": list(self.evidence.retrieved_pages),
            "retrieved_pages": list(self.evidence.retrieved_pages),
            "cited_pages": list(self.evidence.cited_pages),
            "retrieval_used": self.evidence.retrieval_used,
            "truncated": self.truncated,
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
            "response_id": self.response_id,
            "lifecycle_state": self.lifecycle_state,
            "interrupted": self.interrupted,
            "delivery_tier": self.delivery_tier,
        }
        if self.tool is not None:
            out["tool"] = self.tool
        return out

