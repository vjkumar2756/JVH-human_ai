"""Authoritative dynamic context-component contract & token-budget manager (Phase 15).

Provides lightweight, zero-dependency, CPU-friendly context engineering for JVH Human AI:
- Explicit `ContextComponent` contracts with provenance, scope, fence/consent versions.
- Calibrated conservative `TokenEstimator` (optional real tokenizer hook + Ollama calibration).
- Central `ContextBudgetManager` enforcing `num_ctx`, output reservation, chat-template
  overhead, thinking reservation, and safety margin without silent overflow or half-turns.
- Task-specific dynamic composition, relevance-aware paired history selection, bounded
  relevant-memory selection, diversity-aware RAG evidence allocation, and optional safe
  extractive compression that protects names, numbers, dates, negation, and commitments.
- Non-personal static-prefix cache key isolation (never caches private user data).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from functools import lru_cache
import hashlib
import math
import re
from typing import Any, Callable

from .config import NUM_CTX, RAG_MAX_CONTEXT_TOKENS

# ---------------------------------------------------------------------------
# Template & Safety Margin Constants (Qwen3 / ChatML via Ollama / llama.cpp)
# ---------------------------------------------------------------------------

QWEN3_MSG_OVERHEAD_TOKENS = 5          # <|im_start|>role\n ... <|im_end|>\n
QWEN3_NON_THINK_PREFILL_TOKENS = 6     # <|im_start|>assistant\n<think>\n\n</think>\n\n
QWEN3_THINK_RESERVATION_TOKENS = 256   # Extra headroom when think=True
DEFAULT_SAFETY_MARGIN_TOKENS = 64      # Conservative margin for estimator variance
MIN_EFFECTIVE_INPUT_TOKENS = 128

_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "about", "by", "from",
    "as", "into", "like", "through", "after", "over", "between", "out",
    "and", "or", "but", "if", "so", "than", "too", "very", "just", "also",
    "this", "that", "these", "those", "it", "its", "i", "me", "my", "you",
    "your", "we", "our", "they", "their", "he", "she", "him", "her",
    "do", "does", "did", "have", "has", "had", "can", "could", "will",
    "would", "shall", "should", "may", "might", "what", "when", "where",
    "who", "why", "how", "please", "tell", "give", "make", "get", "know",
    "hai", "hain", "ho", "tha", "thi", "the", "ka", "ki", "ke", "ko", "se",
    "me", "mein", "par", "pe", "aur", "ya", "bhi", "kya", "kaise", "kab",
    "mujhe", "mera", "meri", "mere", "tum", "aap", "ye", "yeh", "wo", "woh",
    "ek", "kar", "karo", "karna", "tha", "thi",
})

_EARLY_INSTRUCTION_RE = re.compile(
    r"\b(always|never|from now on|remember to|strictly|must|do not|don't|"
    r"format as|respond in|answer in|use\s+['\"]?\w+|instead of|"
    r"no\s+motivational|keep\s+it\s+short|be\s+concise|be\s+practical|practical\s+answers|"
    r"avoid\s+motivational|to\s+be\s+clear|don't\s+repeat|no\s+quotes|"
    r"hamesha|sirf|kabhi\s+mat|yaad\s+rakhna)\b",
    re.IGNORECASE,
)

SELF_SYNTHESIS_RE = re.compile(
    r"\b(actual\s+problem|real\s+problem|real\s+issue|main\s+problem|main\s+issue|"
    r"root\s+cause|what'?s\s+really\s+going\s+on|what\s+am\s+i\s+missing|"
    r"summarize\s+my\s+situation|bottom\s+line|core\s+problem|core\s+issue|"
    r"meri\s+(?:actual|asli|real|main)\s+(?:problem|dikkat|issue)|"
    r"mera\s+(?:actual|asli|real|main)\s+(?:problem|issue)|"
    r"asli\s+(?:problem|dikkat|issue)|kya\s+galat\s+ho\s+raha)\b",
    re.IGNORECASE,
)

_PROTECTED_FACT_RE = re.compile(
    r"(\d+|"
    r"\b(?:not|never|no|none|cannot|can't|won't|don't|doesn't|didn't|"
    r"must|will|shall|promise|agreed|deadline|due|date|nahi|nahin|mat)\b|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b)",
    re.IGNORECASE,
)

# Proper-name check MUST be case-sensitive so ordinary lowercase words are not protected.
_PROTECTED_NAME_RE = re.compile(r"(?<!^)(?<![.!?\n]\s)\b[A-Z][a-z]{2,}\b")

_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097F]+(?:[-_][a-zA-Z0-9]+)*")


# ---------------------------------------------------------------------------
# Enumerations & Component Contracts (Task 4)
# ---------------------------------------------------------------------------


class ContextComponentType(str, Enum):
    MANDATORY_POLICY = "MANDATORY_POLICY"
    TASK_INSTRUCTIONS = "TASK_INSTRUCTIONS"
    CURRENT_USER_MESSAGE = "CURRENT_USER_MESSAGE"
    WRITING_SOURCE = "WRITING_SOURCE"
    DIALOGUE_STATE = "DIALOGUE_STATE"
    RECENT_HISTORY = "RECENT_HISTORY"
    RELEVANT_MEMORY = "RELEVANT_MEMORY"
    DOCUMENT_EVIDENCE = "DOCUMENT_EVIDENCE"
    TOOL_RESULT = "TOOL_RESULT"
    LANGUAGE_CONTEXT = "LANGUAGE_CONTEXT"
    EMOTIONAL_CONTEXT = "EMOTIONAL_CONTEXT"
    SOCIAL_STRATEGY = "SOCIAL_STRATEGY"
    CORRECTION_CONTEXT = "CORRECTION_CONTEXT"


class ContextPriority(IntEnum):
    MANDATORY = 100          # Mandatory behavioral/safety/privacy invariants
    CRITICAL_TASK = 90       # Current user request, writing source, active corrections
    ESSENTIAL_EVIDENCE = 80  # Required grounded document evidence / tool output
    CONTEXTUAL_ANCHOR = 60   # Pending clarification, active task state, relevant antecedent
    RELEVANT_MEMORY = 45     # Authorized query-relevant personal memory
    OPTIONAL_BACKGROUND = 25 # Older relevant history / secondary evidence
    LOW_RELEVANCE = 10       # Weak background — drop first


@dataclass(frozen=True)
class ContextComponent:
    """Explicitly typed, scoped, and budget-tracked context component."""

    component_id: str
    component_type: ContextComponentType
    content: str
    source_provenance: str
    authorized_scope: str = ""
    relevance: float = 1.0
    priority: ContextPriority = ContextPriority.OPTIONAL_BACKGROUND
    required: bool = False
    token_cost: int = 0
    token_count_source: str = "estimated"  # "estimated" | "runtime_calibrated" | "measured_tokenizer"
    dependencies: tuple[str, ...] = ()
    deletion_fence_version: int = 0
    consent_version: int = 0
    expires_at: str | None = None
    truncation_eligible: bool = False
    compression_eligible: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        """Privacy-safe metadata summary (never emits raw plaintext content)."""
        return {
            "component_id": self.component_id,
            "type": self.component_type.value,
            "provenance": self.source_provenance,
            "relevance": round(self.relevance, 3),
            "priority": int(self.priority),
            "required": self.required,
            "token_cost": self.token_cost,
            "token_count_source": self.token_count_source,
            "deletion_fence_version": self.deletion_fence_version,
            "consent_version": self.consent_version,
            "truncation_eligible": self.truncation_eligible,
            "compression_eligible": self.compression_eligible,
        }


# ---------------------------------------------------------------------------
# Calibrated Conservative Token Estimator (Task 5)
# ---------------------------------------------------------------------------


_PUNCT_RE = re.compile(r"[{}\[\]()<>:;,./\\|=+\-_*&^%$#@!~`\"']")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


@lru_cache(maxsize=1024)
def _raw_conservative_estimate(text: str) -> int:
    """Pure-Python conservative token estimate tuned for Qwen3 BPE (ASCII + Devanagari)."""
    s = (text or "").strip()
    if not s:
        return 0
    if s.isascii():
        non_ascii = 0
        devanagari = 0
    else:
        non_ascii = sum(1 for c in s if ord(c) > 127)
        devanagari = len(_DEVANAGARI_RE.findall(s))
    punctuation = len(_PUNCT_RE.findall(s))
    words = len(s.split())
    # Word-based baseline + code/punctuation splits + Devanagari subword inflation
    word_est = math.ceil(words * 1.35 + punctuation * 0.25)
    char_est = math.ceil((len(s) + non_ascii * 1.1 + devanagari * 0.8) / 3.8)
    return max(word_est, char_est, 1)


class TokenEstimator:
    """Authoritative token counter supporting optional real tokenizer + runtime calibration."""

    def __init__(
        self,
        tokenizer_fn: Callable[[str], int] | None = None,
        *,
        calibration_factor: float = 1.0,
        min_factor: float = 0.80,
        max_factor: float = 2.0,
    ) -> None:
        self._tokenizer_fn = tokenizer_fn
        self._calibration_factor = max(min_factor, min(max_factor, float(calibration_factor)))
        self._min_factor = min_factor
        self._max_factor = max_factor
        self._samples = 0
        self._abs_err_sum = 0.0
        self._max_underestimate = 0

    @property
    def calibration_factor(self) -> float:
        return self._calibration_factor

    @property
    def source_label(self) -> str:
        if self._tokenizer_fn is not None:
            return "measured_tokenizer"
        if self._samples > 0:
            return "runtime_calibrated"
        return "estimated"

    def count(self, text: str) -> tuple[int, str]:
        """Return `(token_count, source_label)`."""
        s = text or ""
        if not s.strip():
            return 0, self.source_label
        if self._tokenizer_fn is not None:
            return max(0, int(self._tokenizer_fn(s))), "measured_tokenizer"
        raw = _raw_conservative_estimate(s)
        calibrated = math.ceil(raw * self._calibration_factor)
        return max(1, calibrated), self.source_label

    def estimate_message_tokens(self, role: str, content: str) -> int:
        tok, _ = self.count(content)
        return tok + QWEN3_MSG_OVERHEAD_TOKENS

    def estimate_messages_total(self, messages: list[dict[str, str]], *, think: bool = False) -> int:
        total = 0
        for m in messages:
            total += self.estimate_message_tokens(m.get("role", ""), m.get("content", ""))
        total += 0 if think else QWEN3_NON_THINK_PREFILL_TOKENS
        return total

    def recommended_safety_margin(self, base_margin: int = DEFAULT_SAFETY_MARGIN_TOKENS) -> int:
        if self._tokenizer_fn is not None:
            return max(16, base_margin // 2)
        if self._samples == 0:
            return base_margin
        return max(base_margin, int(self._max_underestimate * 1.25) + 16)

    def record_runtime_observation(self, estimated_tokens: int, actual_prompt_tokens: int) -> None:
        """Calibrate conservative estimator factor from Ollama `prompt_eval_count`."""
        if estimated_tokens <= 0 or actual_prompt_tokens <= 0:
            return
        err = actual_prompt_tokens - estimated_tokens
        if err > self._max_underestimate:
            self._max_underestimate = err
        self._abs_err_sum += abs(err)
        ratio = actual_prompt_tokens / float(estimated_tokens)
        # Smooth exponential update biased slightly upward if underestimating
        alpha = 0.25 if ratio > 1.0 else 0.10
        new_factor = self._calibration_factor * ((1.0 - alpha) + alpha * ratio)
        self._calibration_factor = max(self._min_factor, min(self._max_factor, new_factor))
        self._samples += 1

    def stats(self) -> dict[str, Any]:
        return {
            "source_label": self.source_label,
            "calibration_factor": round(self._calibration_factor, 4),
            "samples": self._samples,
            "mean_abs_error": round(self._abs_err_sum / self._samples, 2) if self._samples else 0.0,
            "max_underestimate": self._max_underestimate,
        }


# ---------------------------------------------------------------------------
# Budget Breakdown & Central ContextBudgetManager (Tasks 5, 6, 7, 13, 16)
# ---------------------------------------------------------------------------


@dataclass
class BudgetBreakdown:
    num_ctx: int
    reserved_output_tokens: int
    template_overhead_tokens: int
    thinking_reservation_tokens: int
    safety_margin_tokens: int
    available_input_tokens: int
    total_input_tokens: int
    total_effective_tokens: int
    component_tokens: dict[str, int] = field(default_factory=dict)
    kept_component_ids: list[str] = field(default_factory=list)
    dropped_components: list[dict[str, Any]] = field(default_factory=list)
    compressed_components: list[dict[str, Any]] = field(default_factory=list)
    overflow_detected: bool = False
    overflow_reason: str | None = None
    token_count_source: str = "estimated"
    context_mode: str = "general"
    static_prefix_tokens: int = 0
    dynamic_suffix_tokens: int = 0
    prompt_cache_key: str | None = None
    history_pairs_kept: int = 0
    history_pairs_dropped: int = 0
    memories_kept: int = 0
    memories_dropped: int = 0
    evidence_hits_kept: int = 0
    evidence_hits_dropped: int = 0
    evidence_pages_dropped: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_ctx": self.num_ctx,
            "reserved_output_tokens": self.reserved_output_tokens,
            "template_overhead_tokens": self.template_overhead_tokens,
            "thinking_reservation_tokens": self.thinking_reservation_tokens,
            "safety_margin_tokens": self.safety_margin_tokens,
            "available_input_tokens": self.available_input_tokens,
            "total_input_tokens": self.total_input_tokens,
            "total_effective_tokens": self.total_effective_tokens,
            "component_tokens": dict(self.component_tokens),
            "kept_component_ids": list(self.kept_component_ids),
            "dropped_components": list(self.dropped_components),
            "compressed_components": list(self.compressed_components),
            "overflow_detected": self.overflow_detected,
            "overflow_reason": self.overflow_reason,
            "token_count_source": self.token_count_source,
            "context_mode": self.context_mode,
            "static_prefix_tokens": self.static_prefix_tokens,
            "dynamic_suffix_tokens": self.dynamic_suffix_tokens,
            "prompt_cache_key": self.prompt_cache_key,
            "history_pairs_kept": self.history_pairs_kept,
            "history_pairs_dropped": self.history_pairs_dropped,
            "memories_kept": self.memories_kept,
            "memories_dropped": self.memories_dropped,
            "evidence_hits_kept": self.evidence_hits_kept,
            "evidence_hits_dropped": self.evidence_hits_dropped,
            "evidence_pages_dropped": list(self.evidence_pages_dropped),
        }


def classify_context_mode(
    route_mode: str,
    *,
    writing_contract: Any | None = None,
    is_followup_dependent: bool = False,
    is_retry: bool = False,
) -> str:
    """Map pipeline route + writing state to one of the Phase 15 dynamic context modes."""
    if is_retry:
        return "corrective_retry"
    if route_mode in ("greeting", "farewell", "acknowledgment"):
        return "greeting"
    if route_mode == "deterministic_tool":
        return "deterministic_tool"
    if route_mode == "memory_command":
        return "memory_operation"
    if route_mode in ("emotional_grief", "emotional_listen", "emotional_safety"):
        return "emotional"
    if writing_contract is not None:
        wmode = getattr(getattr(writing_contract, "mode", None), "value", "")
        if wmode in ("GRAMMAR_ONLY", "POLISH", "REWRITE", "TRANSLATE"):
            return "grammar_correction"
        if wmode in ("WRITING_COACH", "ORIGINAL_CREATION"):
            return "writing_coach"
    if route_mode == "grammar_edit":
        return "grammar_correction"
    if route_mode == "creative_writing":
        return "writing_coach"
    if route_mode in ("book_question", "book_discuss", "book_followup"):
        return "document_qa"
    if is_followup_dependent:
        return "contextual_followup"
    return "general"


def build_static_prefix_cache_key(
    *,
    model_name: str,
    num_ctx: int,
    context_mode: str,
    static_policy_text: str,
) -> str:
    """Compute a cache key strictly for immutable NON-PERSONAL policy prefixes.

    Never accepts memory, history, document evidence, or user-specific identifiers.
    """
    h = hashlib.sha256()
    h.update(f"{model_name}|{num_ctx}|{context_mode}|".encode("utf-8"))
    h.update((static_policy_text or "").encode("utf-8"))
    return h.hexdigest()[:16]


def _extract_content_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for m in _TOKEN_RE.findall((text or "").lower()):
        if len(m) >= 2 and m not in _STOPWORDS:
            terms.add(m)
    return terms


def _jaccard_overlap(query_terms: set[str], target_terms: set[str]) -> float:
    if not query_terms or not target_terms:
        return 0.0
    inter = len(query_terms & target_terms)
    return inter / float(len(query_terms))


# ---------------------------------------------------------------------------
# Task 9: Relevance-Aware Bounded Memory Selection
# ---------------------------------------------------------------------------


def select_relevant_memories(
    memories: dict[str, str] | None,
    current_query: str,
    *,
    context_mode: str = "general",
    is_external_draft: bool = False,
    max_facts: int | None = None,
) -> tuple[dict[str, str], int]:
    """Select only authorized memories relevant to the current turn.

    Returns `(selected_memories, dropped_count)`.
    Establishes a bounded interface that Phase 17 (semantic ranking) can extend.
    """
    if not memories:
        return {}, 0
    if is_external_draft or context_mode in ("greeting", "deterministic_tool"):
        return {}, len(memories)

    if context_mode == "memory_operation":
        limit = max_facts if max_facts is not None else 12
        items = sorted(memories.items())
        kept = dict(items[:limit])
        return kept, max(0, len(items) - len(kept))

    limit_by_mode = {
        "general": 6,
        "contextual_followup": 6,
        "document_qa": 3,
        "grammar_correction": 2,
        "writing_coach": 5,
        "emotional": 4,
        "corrective_retry": 4,
    }
    limit = max_facts if max_facts is not None else limit_by_mode.get(context_mode, 5)
    q_terms = _extract_content_terms(current_query)
    scored: list[tuple[float, str, str]] = []
    for k, v in memories.items():
        k_low = (k or "").lower()
        v_str = str(v or "")
        entry_terms = _extract_content_terms(f"{k} {v_str}")
        overlap = _jaccard_overlap(q_terms, entry_terms)
        score = overlap * 3.0
        # Mild boost for identity/language/style prefs when relevant to personalization
        if k_low in ("name", "preferred_name", "user_name") and context_mode in (
            "general", "contextual_followup", "emotional", "writing_coach",
        ):
            score += 0.45
        elif k_low in ("language", "preferred_language", "tone", "style") and context_mode in (
            "general", "writing_coach", "grammar_correction",
        ):
            score += 0.35
        elif any(tok in k_low for tok in q_terms):
            score += 1.0
        # Only keep facts with meaningful relevance signal
        if score >= 0.30:
            scored.append((score, k, v_str))

    scored.sort(key=lambda t: (-t[0], t[1]))
    kept_list = scored[:limit]
    kept = {k: v for _s, k, v in kept_list}
    return kept, max(0, len(memories) - len(kept))


# ---------------------------------------------------------------------------
# Task 11: Safe Deterministic Extractive Compression (Optional, Guarded)
# ---------------------------------------------------------------------------


def compress_text_extractive(
    text: str,
    target_tokens: int,
    *,
    query_terms: set[str] | None = None,
    estimator: TokenEstimator | None = None,
) -> tuple[str, bool]:
    """Deterministic extractive compression preserving protected facts.

    Never drops sentences containing numbers, dates, negations, commitments,
    or explicit instructions before dropping low-signal filler sentences.
    Returns `(result_text, was_compressed)`.
    """
    est = estimator or TokenEstimator()
    s = (text or "").strip()
    if not s or target_tokens <= 0:
        return s, False
    cur_tok, _ = est.count(s)
    if cur_tok <= target_tokens:
        return s, False

    sentences = re.split(r"(?<=[.!?\n।])\s+", s)
    if len(sentences) <= 1:
        return s, False

    q_terms = query_terms or set()
    scored: list[tuple[int, float, int, str]] = []
    for idx, sent in enumerate(sentences):
        sent_clean = sent.strip()
        if not sent_clean:
            continue
        is_protected = 1 if (
            _PROTECTED_FACT_RE.search(sent_clean)
            or _PROTECTED_NAME_RE.search(sent_clean)
            or _EARLY_INSTRUCTION_RE.search(sent_clean)
        ) else 0
        s_terms = _extract_content_terms(sent_clean)
        rel = _jaccard_overlap(q_terms, s_terms)
        # Keep first and last sentences higher priority for coherence
        edge_bonus = 0.25 if idx in (0, len(sentences) - 1) else 0.0
        scored.append((is_protected, rel + edge_bonus, idx, sent_clean))

    # Select highest-priority sentences within budget, then restore original order
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    kept_idxs: list[tuple[int, str]] = []
    used = 0
    for _prot, _rel, idx, sent_clean in scored:
        tok, _ = est.count(sent_clean)
        if kept_idxs and used + tok > target_tokens:
            continue
        kept_idxs.append((idx, sent_clean))
        used += tok

    kept_idxs.sort(key=lambda t: t[0])
    compressed = " ".join(sent for _i, sent in kept_idxs)
    return compressed, (len(kept_idxs) < len(sentences))


# ---------------------------------------------------------------------------
# Task 8: Relevance-Aware Paired History Selection
# ---------------------------------------------------------------------------


def _pair_history_turns(history: list[dict[str, str]] | None) -> list[list[dict[str, str]]]:
    """Group conversation messages into intact turn pairs (never orphaned assistant turns)."""
    if not history:
        return []
    cleaned = [
        {"role": m.get("role", ""), "content": (m.get("content") or "").strip()}
        for m in history
        if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()
    ]
    pairs: list[list[dict[str, str]]] = []
    i = 0
    while i < len(cleaned):
        msg = cleaned[i]
        if msg["role"] == "user":
            if i + 1 < len(cleaned) and cleaned[i + 1]["role"] == "assistant":
                pairs.append([msg, cleaned[i + 1]])
                i += 2
            else:
                pairs.append([msg])
                i += 1
        else:
            # Leading orphan assistant turn: skip it to prevent broken attribution
            i += 1
    return pairs


def select_relevant_history(
    history: list[dict[str, str]] | None,
    current_query: str,
    budget_tokens: int,
    *,
    context_mode: str = "general",
    active_task_keywords: tuple[str, ...] = (),
    pending_question: str | None = None,
    keep_recent_pairs: int = 2,
    enable_dedup: bool = True,
    enable_compression: bool = False,
    estimator: TokenEstimator | None = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Select relevant, complete `(user, assistant)` turn pairs within `budget_tokens`.

    Guarantees:
    - Zero orphaned half-turns (user+assistant stay paired).
    - Retains early task instructions / corrections and pending-question antecedents.
    - Deduplicates exact repeated user/assistant pairs when enabled.
    - Returns kept messages in chronological order (preserving speaker attribution).
    """
    est = estimator or TokenEstimator()
    meta: dict[str, Any] = {
        "pairs_total": 0,
        "pairs_kept": 0,
        "pairs_dropped": 0,
        "deduped_pairs": 0,
        "compressed_pairs": 0,
        "tokens_used": 0,
    }
    if not history or budget_tokens <= 0:
        return [], meta
    if context_mode in ("greeting", "deterministic_tool"):
        pairs_all = _pair_history_turns(history)
        meta["pairs_total"] = len(pairs_all)
        meta["pairs_dropped"] = len(pairs_all)
        return [], meta

    pairs = _pair_history_turns(history)
    meta["pairs_total"] = len(pairs)
    if not pairs:
        return [], meta

    # Exact duplicate removal (preserve most recent occurrence)
    if enable_dedup:
        seen_sigs: set[tuple[tuple[str, str], ...]] = set()
        deduped_rev: list[list[dict[str, str]]] = []
        for pair in reversed(pairs):
            sig = tuple((m["role"], m["content"].lower()) for m in pair)
            if sig in seen_sigs:
                meta["deduped_pairs"] += 1
                continue
            seen_sigs.add(sig)
            deduped_rev.append(pair)
        pairs = list(reversed(deduped_rev))

    q_terms = _extract_content_terms(current_query)
    task_terms = _extract_content_terms(" ".join(active_task_keywords))
    pq_terms = _extract_content_terms(pending_question or "")
    n = len(pairs)

    scored: list[tuple[float, int, list[dict[str, str]], int]] = []
    for idx, pair in enumerate(pairs):
        combined = "\n".join(m["content"] for m in pair)
        p_terms = _extract_content_terms(combined)
        cost = sum(est.estimate_message_tokens(m["role"], m["content"]) for m in pair)

        dist_from_end = n - 1 - idx
        recency_bonus = 2.0 if dist_from_end == 0 else (1.4 if dist_from_end < keep_recent_pairs else 0.0)
        rel_query = _jaccard_overlap(q_terms, p_terms) * 3.0
        rel_task = _jaccard_overlap(task_terms, p_terms) * 2.0
        rel_pq = _jaccard_overlap(pq_terms, p_terms) * 2.5 if pq_terms else 0.0
        instr_bonus = 2.2 if _EARLY_INSTRUCTION_RE.search(pair[0]["content"]) else 0.0

        # Prioritize recent anchors + early instructions + query/task-relevant antecedents
        total_score = recency_bonus + rel_query + rel_task + rel_pq + instr_bonus
        scored.append((total_score, idx, pair, cost))

    scored.sort(key=lambda t: (-t[0], -t[1]))
    is_self_synthesis = bool(SELF_SYNTHESIS_RE.search(current_query or ""))

    selected: list[tuple[int, list[dict[str, str]]]] = []
    used = 0
    for score, idx, pair, cost in scored:
        # On low-relevance modes, drop zero-signal old turns even if budget remains
        # (NEVER drop early turns for reflective multi-turn synthesis queries!)
        if (
            not is_self_synthesis
            and context_mode not in ("contextual_followup", "emotional", "writing_coach")
            and score < 0.4
            and (n - 1 - idx) >= keep_recent_pairs
        ):
            continue
        if used + cost <= budget_tokens:
            selected.append((idx, pair))
            used += cost
        elif enable_compression and score >= 1.5 and (budget_tokens - used) >= 48:
            # Optional safe extractive compression for high-value overflowing pair
            per_pair_budget = max(24, (budget_tokens - used) // max(1, len(pair)))
            comp_pair: list[dict[str, str]] = []
            did_comp = False
            for m in pair:
                c_txt, was_c = compress_text_extractive(
                    m["content"], per_pair_budget, query_terms=q_terms, estimator=est
                )
                did_comp = did_comp or was_c
                comp_pair.append({"role": m["role"], "content": c_txt})
            c_cost = sum(est.estimate_message_tokens(m["role"], m["content"]) for m in comp_pair)
            if did_comp and used + c_cost <= budget_tokens:
                selected.append((idx, comp_pair))
                used += c_cost
                meta["compressed_pairs"] += 1

    # Restore chronological order to preserve speaker attribution and flow
    selected.sort(key=lambda t: t[0])
    out_messages: list[dict[str, str]] = []
    for _idx, pair in selected:
        out_messages.extend(pair)

    meta["pairs_kept"] = len(selected)
    meta["pairs_dropped"] = max(0, meta["pairs_total"] - len(selected))
    meta["tokens_used"] = used
    return out_messages, meta


# ---------------------------------------------------------------------------
# Task 10: Diversity-Aware Document Evidence Allocation
# ---------------------------------------------------------------------------


def _reorder_lost_in_middle(hits: list[tuple[float, dict[str, Any], int]]) -> list[dict[str, Any]]:
    """Place highest-relevance passages at start & end (mitigates Lost in the Middle)."""
    if len(hits) <= 2:
        return [h for _s, h, _c in hits]
    front: list[dict[str, Any]] = []
    back: list[dict[str, Any]] = []
    for i, (_s, h, _c) in enumerate(hits):
        if i % 2 == 0:
            front.append(h)
        else:
            back.insert(0, h)
    return front + back


def allocate_document_evidence(
    hits: list[dict[str, Any]] | None,
    current_query: str,
    budget_tokens: int,
    *,
    max_rag_tokens: int = RAG_MAX_CONTEXT_TOKENS,
    reorder_for_attention: bool = True,
    estimator: TokenEstimator | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select document evidence respecting budget, relevance, and page diversity.

    Enforces `min(budget_tokens, max_rag_tokens)` so `RAG_MAX_CONTEXT_TOKENS` is never ignored.
    Never discards strong secondary passages just because the first chunk is huge.
    """
    est = estimator or TokenEstimator()
    eff_budget = max(0, min(budget_tokens, max_rag_tokens))
    meta: dict[str, Any] = {
        "effective_budget_tokens": eff_budget,
        "hits_in": len(hits or []),
        "hits_kept": 0,
        "hits_dropped": 0,
        "dropped_pages": [],
        "tokens_used": 0,
        "reordered": False,
    }
    if not hits or eff_budget <= 0:
        if hits:
            meta["hits_dropped"] = len(hits)
            meta["dropped_pages"] = sorted({int(h.get("page", 0)) for h in hits if h.get("page") is not None})
        return [], meta

    q_terms = _extract_content_terms(current_query)
    scored: list[tuple[float, int, dict[str, Any], int]] = []
    for idx, h in enumerate(hits):
        txt = (h.get("text") or "").strip()
        if not txt:
            continue
        tok, _ = est.count(txt)
        cost = tok + 8  # [Page X]\n wrapper + separator
        t_terms = _extract_content_terms(txt)
        overlap = _jaccard_overlap(q_terms, t_terms)
        dense = float(h.get("dense_score", h.get("score", 0.0)) or 0.0)
        bm25 = min(float(h.get("bm25_score", 0.0) or 0.0) / 10.0, 1.0)
        score = overlap * 2.5 + dense * 1.5 + bm25 * 1.0 + (0.15 if idx == 0 else 0.0)
        scored.append((score, idx, h, cost))

    scored.sort(key=lambda t: (-t[0], t[1]))

    kept: list[tuple[float, dict[str, Any], int]] = []
    seen_pages: set[int] = set()
    dropped_pages: set[int] = set()
    used = 0

    # Pass 1: prefer distinct pages for evidence diversity
    deferred: list[tuple[float, int, dict[str, Any], int]] = []
    for score, idx, h, cost in scored:
        page = int(h.get("page", 0))
        if page in seen_pages:
            deferred.append((score, idx, h, cost))
            continue
        if used + cost <= eff_budget:
            kept.append((score, h, cost))
            seen_pages.add(page)
            used += cost
        else:
            dropped_pages.add(page)

    # Pass 2: fill remaining budget with deferred same-page secondary hits
    for score, _idx, h, cost in deferred:
        page = int(h.get("page", 0))
        if used + cost <= eff_budget:
            kept.append((score, h, cost))
            used += cost
        else:
            dropped_pages.add(page)

    if reorder_for_attention and len(kept) >= 3:
        ordered_hits = _reorder_lost_in_middle(kept)
        meta["reordered"] = True
    else:
        ordered_hits = [h for _s, h, _c in kept]

    meta["hits_kept"] = len(ordered_hits)
    meta["hits_dropped"] = max(0, meta["hits_in"] - len(ordered_hits))
    meta["dropped_pages"] = sorted(dropped_pages - seen_pages)
    meta["tokens_used"] = used
    return ordered_hits, meta


# ---------------------------------------------------------------------------
# Central ContextBudgetManager
# ---------------------------------------------------------------------------


class ContextBudgetManager:
    """Single authoritative manager enforcing total context window budgets."""

    def __init__(self, estimator: TokenEstimator | None = None) -> None:
        self.estimator = estimator or TokenEstimator()

    def compute_available_input_budget(
        self,
        *,
        num_ctx: int = NUM_CTX,
        num_predict: int = 384,
        msg_count: int = 2,
        think: bool = False,
        safety_margin: int | None = None,
    ) -> dict[str, int]:
        template_overhead = (
            max(1, msg_count) * QWEN3_MSG_OVERHEAD_TOKENS
            + (0 if think else QWEN3_NON_THINK_PREFILL_TOKENS)
        )
        think_res = QWEN3_THINK_RESERVATION_TOKENS if think else 0
        margin = (
            safety_margin
            if safety_margin is not None
            else self.estimator.recommended_safety_margin()
        )
        available = num_ctx - num_predict - template_overhead - think_res - margin
        return {
            "num_ctx": int(num_ctx),
            "reserved_output_tokens": int(num_predict),
            "template_overhead_tokens": int(template_overhead),
            "thinking_reservation_tokens": int(think_res),
            "safety_margin_tokens": int(margin),
            "available_input_tokens": max(0, int(available)),
        }

    def plan_components(
        self,
        components: list[ContextComponent],
        *,
        num_ctx: int = NUM_CTX,
        num_predict: int = 384,
        think: bool = False,
        context_mode: str = "general",
        safety_margin: int | None = None,
    ) -> tuple[list[ContextComponent], BudgetBreakdown]:
        """Select components within total effective context window.

        Guarantees:
        - Required components are NEVER silently dropped.
        - If required components exceed available input budget, sets `overflow_detected=True`.
        - Respects dependency links between components.
        """
        budget_info = self.compute_available_input_budget(
            num_ctx=num_ctx,
            num_predict=num_predict,
            msg_count=max(2, sum(1 for c in components if c.component_type == ContextComponentType.RECENT_HISTORY) + 2),
            think=think,
            safety_margin=safety_margin,
        )
        avail = budget_info["available_input_tokens"]

        required_comps = [c for c in components if c.required]
        optional_comps = [c for c in components if not c.required]
        optional_comps.sort(key=lambda c: (-int(c.priority), -c.relevance, c.component_id))

        kept: list[ContextComponent] = []
        dropped: list[dict[str, Any]] = []
        used = 0
        kept_ids: set[str] = set()
        comp_tokens: dict[str, int] = {}

        # Always keep required components first
        for c in required_comps:
            tok = c.token_cost if c.token_cost > 0 else self.estimator.count(c.content)[0]
            kept.append(c)
            kept_ids.add(c.component_id)
            used += tok
            comp_tokens[c.component_type.value] = comp_tokens.get(c.component_type.value, 0) + tok

        overflow_detected = used > avail
        overflow_reason: str | None = None
        if overflow_detected:
            has_writing = any(c.component_type == ContextComponentType.WRITING_SOURCE for c in required_comps)
            overflow_reason = (
                "required_writing_source_exceeds_budget"
                if has_writing
                else "required_context_exceeds_budget"
            )

        # Add optional components in strict priority + relevance order
        for c in optional_comps:
            if c.dependencies and not all(dep in kept_ids for dep in c.dependencies):
                dropped.append({**c.to_summary_dict(), "drop_reason": "missing_dependency"})
                continue
            tok = c.token_cost if c.token_cost > 0 else self.estimator.count(c.content)[0]
            if not overflow_detected and used + tok <= avail:
                kept.append(c)
                kept_ids.add(c.component_id)
                used += tok
                comp_tokens[c.component_type.value] = comp_tokens.get(c.component_type.value, 0) + tok
            else:
                dropped.append({**c.to_summary_dict(), "drop_reason": "budget_exceeded"})

        total_effective = (
            used
            + budget_info["template_overhead_tokens"]
            + budget_info["thinking_reservation_tokens"]
            + budget_info["safety_margin_tokens"]
            + budget_info["reserved_output_tokens"]
        )
        breakdown = BudgetBreakdown(
            num_ctx=budget_info["num_ctx"],
            reserved_output_tokens=budget_info["reserved_output_tokens"],
            template_overhead_tokens=budget_info["template_overhead_tokens"],
            thinking_reservation_tokens=budget_info["thinking_reservation_tokens"],
            safety_margin_tokens=budget_info["safety_margin_tokens"],
            available_input_tokens=avail,
            total_input_tokens=used,
            total_effective_tokens=total_effective,
            component_tokens=comp_tokens,
            kept_component_ids=[c.component_id for c in kept],
            dropped_components=dropped,
            overflow_detected=overflow_detected,
            overflow_reason=overflow_reason,
            token_count_source=self.estimator.source_label,
            context_mode=context_mode,
        )
        return kept, breakdown
