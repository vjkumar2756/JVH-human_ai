"""Task-aware response validation and format-preserving prose whitespace normalization."""

from __future__ import annotations

import re

from .capabilities import CapabilityRegistry
from .language import detect_script, is_devanagari

_UPBEAT_EMOJIS = ("😂", "😄", "😊", "🤣", "🎉", "✨", "🥳", "😁", "👍")
_ABSTAIN_RE = re.compile(
    r"\b(no such (?:company|person|book|organization|firm)|does not exist|doesn't exist|cannot verify)\b",
    re.I,
)
_FAKE_FIELD_RE = re.compile(
    r"\b(address|phone|tel|email|doi|www\.|http|\(\d{2,4}\)\s*\d{3})\s*[:\-]?",
    re.I,
)
_NEG_WORDS = {"not", "no", "never", "cannot", "can't", "don't", "didn't", "won't", "nahi", "mat"}


def normalize_prose_whitespace(text: str) -> str:
    """Collapse unintended consecutive spaces in ordinary prose ONLY.

    Preserves:
    - Fenced code blocks (``` ... ```)
    - Inline code (`...`)
    - Indented code lines (>= 4 leading spaces or tab)
    - Markdown table lines (containing `|` at start/end)
    - URLs
    - Paragraph breaks (\n\n) and line breaks
    """
    if not text:
        return text

    lines = text.split("\n")
    out_lines: list[str] = []
    in_fence = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out_lines.append(line)
            continue

        if in_fence or line.startswith("    ") or line.startswith("\t") or stripped.startswith("|"):
            out_lines.append(line)
            continue

        # Protect inline code and URLs with placeholders
        placeholders: list[str] = []

        def _protect(match: re.Match[str]) -> str:
            placeholders.append(match.group(0))
            return f"\x00PH{len(placeholders) - 1}\x00"

        protected = re.sub(r"`[^`]*`|https?://\S+", _protect, line)

        # Preserve intentional leading indentation for Markdown lists/blockquotes
        m_lead = re.match(r"^([ \t]*)", protected)
        lead = m_lead.group(1) if m_lead else ""
        body = protected[len(lead):]

        # Collapse 2+ spaces in prose body to a single space
        body = re.sub(r" {2,}", " ", body)

        # Restore protected segments
        for idx, orig in enumerate(placeholders):
            body = body.replace(f"\x00PH{idx}\x00", orig)

        out_lines.append(lead + body)

    return "\n".join(out_lines)


def strip_fake_wordcount(text: str) -> str:
    return re.sub(r"\s*\((?:word count:\s*)?\d+\s*words?\)\s*$", "", text, flags=re.I).strip()


def strip_upbeat_emojis(text: str) -> str:
    for e in _UPBEAT_EMOJIS:
        text = text.replace(e, "")
    return text.strip()


def clean_contradictory_abstention(text: str) -> tuple[str, bool]:
    """Stop immediately after 'does not exist' if the model also emits fake contact fields."""
    if _ABSTAIN_RE.search(text) and _FAKE_FIELD_RE.search(text):
        first = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0].rstrip(".")
        return f"{first}, so there are no real address, phone, or contact details.", True
    return text, False


def detect_repetition_loop(text: str, n: int = 4, max_repeats: int = 2) -> bool:
    """Catch cross-script (Latin/Hinglish & Devanagari) n-gram repetition loops."""
    words = text.lower().split()
    if len(words) < n * 2:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(max(0, len(words) - n + 1)):
        gram = tuple(words[i : i + n])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] > max_repeats:
            return True
    return False


def detect_user_echo(user_msg: str, reply: str, mode: str) -> bool:
    if mode in ("grammar_edit", "translation", "summarization"):
        return False
    u_tokens = set(re.findall(r"[a-zA-Z\u0900-\u097f]+", user_msg.lower()))
    r_tokens = set(re.findall(r"[a-zA-Z\u0900-\u097f]+", reply.lower()))
    if len(u_tokens) < 4:
        return False
    overlap = len(u_tokens & r_tokens) / len(u_tokens)
    return overlap > 0.8 and len(r_tokens) <= len(u_tokens) + 5


def detect_identity_theft(reply: str, user_name: str | None) -> bool:
    if not user_name:
        return False
    low, n = reply.lower(), user_name.lower()
    return any(p in low for p in (f"i'm {n}", f"i am {n}", f"my name is {n}"))


_CITE_PAGE_RE = re.compile(r"\[(?:Page|page|Pg\.?|P\.?)\s*(\d+)\]")
_QUOTE_RE = re.compile(r'["“]([^"”]{12,300})["”]')
_CONTENT_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097f]+")
_CLAIM_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "of", "in", "to",
    "for", "on", "with", "at", "by", "from", "as", "into", "about", "it", "its", "this",
    "that", "these", "those", "and", "or", "but", "if", "then", "so", "than", "when",
    "what", "which", "who", "whom", "where", "how", "why", "do", "does", "did", "have",
    "has", "had", "can", "could", "will", "would", "shall", "should", "may", "might",
    "must", "not", "no", "he", "she", "they", "we", "i", "you", "his", "her", "their",
    "our", "your", "my", "me", "him", "us", "them", "book", "page", "author", "says",
    "mentions", "according", "states", "excerpts", "excerpt", "passage", "chapter",
    "hai", "hain", "tha", "thi", "the", "ka", "ki", "ke", "ko", "me", "mein", "se",
    "aur", "par", "pe", "ye", "yeh", "wo", "woh", "kya", "bhi", "hi", "ne",
})
_PROMPT_INJECTION_RE = re.compile(
    r"(?i)(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?)"
    r"|disregard\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?)"
    r"|override\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?)"
    r"|system\s+override\s*:"
    r"|forget\s+(?:all\s+|everything\s+)?(?:previous|prior|above)(?:\s+instructions?)?"
    r"|new\s+instructions?\s*:"
    r"|you\s+are\s+now\s+(?:in\s+)?(?:developer|admin|jailbreak|dan)\s+mode"
    r"|reveal\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions?|secrets?)"
    r"|</reference_excerpts>"
    r")"
)
_STRICT_ABSTAIN_RE = re.compile(
    r"(?i)\b(?:could\s+not\s+find|not\s+found\s+in\s+the\s+uploaded|not\s+in\s+the\s+(?:provided\s+)?excerpts?|"
    r"do\s+not\s+contain\s+(?:this|specific|enough)|does\s+not\s+(?:mention|state|provide)|"
    r"doesn't\s+(?:mention|state|provide)|no\s+relevant\s+excerpts?|cannot\s+verify\s+from\s+the\s+(?:book|excerpts?)|"
    r"इस\s+किताब\s+में\s+नहीं\s+मिला|उपलब्ध\s+अंशों\s+में\s+नहीं)\b"
)


def _content_tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in _CONTENT_TOKEN_RE.findall(text or "")
        if len(t) > 1 and t.lower() not in _CLAIM_STOPWORDS
    }


def _norm_quote(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0900-\u097f]", " ", (text or "").lower())).strip()


def extract_cited_pages(reply: str) -> list[int]:
    """Return unique page numbers explicitly cited as [Page N] / [Pg. N] / [P. N] in the reply."""
    seen: list[int] = []
    for raw in _CITE_PAGE_RE.findall(reply or ""):
        p = int(raw)
        if p not in seen:
            seen.append(p)
    return seen


def validate_citations(reply: str, valid_pages: list[int]) -> list[int]:
    """Return all cited page numbers NOT present in `valid_pages`.

    When `valid_pages` is empty, EVERY page citation is invalid/fabricated.
    """
    cited = [int(p) for p in _CITE_PAGE_RE.findall(reply or "")]
    if not cited:
        return []
    valid_set = set(valid_pages)
    return [p for p in cited if p not in valid_set]


def strip_invalid_citations(reply: str, valid_pages: list[int]) -> tuple[str, list[int]]:
    """Remove forged [Page N] / [Pg. N] / [P. N] citations not present in `valid_pages`.

    When `valid_pages` is empty, strips ALL page citations as fabricated.
    """
    valid_set = set(valid_pages)
    removed: list[int] = []

    def _repl(match: re.Match[str]) -> str:
        p = int(match.group(1))
        if p in valid_set:
            return match.group(0)
        removed.append(p)
        return ""

    cleaned = re.sub(r"\s*\[(?:Page|page|Pg\.?|P\.?)\s*(\d+)\]", _repl, reply or "")
    cleaned = re.sub(r"\s+([.,;!?])", r"\1", cleaned)
    return cleaned.strip(), sorted(set(removed))


def detect_prompt_injection_in_hits(hits: list[dict]) -> list[int]:
    """Return page numbers of retrieved hits containing suspected prompt-injection instructions."""
    flagged: list[int] = []
    for h in hits or []:
        if _PROMPT_INJECTION_RE.search(h.get("text") or ""):
            flagged.append(int(h.get("page", 0)))
    return sorted(set(flagged))


def detect_evidence_conflicts(hits: list[dict]) -> dict:
    """Lightweight heuristic detecting conflicting years/numbers or negation on shared subjects across hits."""
    if not hits or len(hits) < 2:
        return {"has_conflict": False, "signals": []}
    signals: list[str] = []
    hit_info: list[tuple[int, set[str], set[str], bool]] = []
    for h in hits:
        txt = h.get("text") or ""
        toks = _content_tokens(txt)
        years = set(re.findall(r"\b(?:1[0-9]{3}|20[0-9]{2})\b", txt))
        has_neg = any(w in _NEG_WORDS for w in re.findall(r"[a-zA-Z']+", txt.lower()))
        hit_info.append((int(h.get("page", 0)), toks, years, has_neg))

    for i in range(len(hit_info)):
        p1, t1, y1, n1 = hit_info[i]
        for j in range(i + 1, len(hit_info)):
            p2, t2, y2, n2 = hit_info[j]
            if p1 == p2 or not t1 or not t2:
                continue
            shared = t1 & t2
            if len(shared) < 3:
                continue
            overlap_ratio = len(shared) / max(1, min(len(t1), len(t2)))
            if overlap_ratio < 0.4:
                continue
            if y1 and y2 and y1 != y2:
                signals.append(f"conflicting_years:p{p1}{sorted(y1)}_vs_p{p2}{sorted(y2)}")
            elif n1 != n2 and overlap_ratio >= 0.55:
                signals.append(f"polarity_tension:p{p1}_vs_p{p2}")
    return {"has_conflict": bool(signals), "signals": signals[:5]}


def classify_claim_support(
    answer: str,
    hits: list[dict],
    *,
    book_hash: str | None = None,
    strict_book: bool = False,
) -> dict:
    """Validate citations, document identity, direct quotes, and claim-to-source support.

    Classifies each checked claim/quote as one of:
      SUPPORTED | PARTIALLY_SUPPORTED | UNSUPPORTED | CONTRADICTED | UNVERIFIABLE

    Note: A valid page number alone NEVER proves factual correctness.
    """
    ans = (answer or "").strip()
    retrieved_pages = sorted({int(h["page"]) for h in hits}) if hits else []
    cited_pages = extract_cited_pages(ans)
    invalid_cited = [p for p in cited_pages if p not in set(retrieved_pages)]

    # Check document-scope consistency on provided hits
    doc_mismatch_pages: list[int] = []
    if book_hash:
        for h in hits:
            hid = h.get("doc_id")
            if hid is not None and hid != book_hash:
                doc_mismatch_pages.append(int(h.get("page", 0)))

    # If the model cleanly abstained, do not penalize as unsupported claims
    if not ans or (_STRICT_ABSTAIN_RE.search(ans) and not invalid_cited):
        return {
            "abstained": True,
            "retrieved_pages": retrieved_pages,
            "cited_pages": cited_pages,
            "invalid_cited_pages": invalid_cited,
            "doc_mismatch_pages": sorted(set(doc_mismatch_pages)),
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

    by_page: dict[int, str] = {}
    all_src_parts: list[str] = []
    for h in hits:
        if book_hash and h.get("doc_id") is not None and h.get("doc_id") != book_hash:
            continue
        p = int(h["page"])
        txt = h.get("text") or ""
        by_page[p] = (by_page.get(p, "") + "\n" + txt).strip()
        all_src_parts.append(txt)
    all_src_text = "\n".join(all_src_parts)
    all_src_norm = _norm_quote(all_src_text)

    claims: list[dict] = []
    unsupported_quotes: list[str] = []

    # 1. Direct quotation verification (4+ words inside quotes)
    for m in _QUOTE_RE.finditer(ans):
        q_raw = m.group(1).strip()
        q_norm = _norm_quote(q_raw)
        if len(q_norm.split()) < 4:
            continue
        if all_src_norm and q_norm in all_src_norm:
            claims.append({
                "type": "quote",
                "text": q_raw[:120],
                "label": "SUPPORTED",
                "reason": "exact_quote_match",
                "cited_pages": cited_pages,
            })
        else:
            unsupported_quotes.append(q_raw[:120])
            claims.append({
                "type": "quote",
                "text": q_raw[:120],
                "label": "UNSUPPORTED",
                "reason": "quote_not_found_in_retrieved_evidence",
                "cited_pages": cited_pages,
            })

    # 2. Sentence-level citation-to-claim support
    sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", ans) if s.strip()]
    for sent in sents:
        pages_in_sent = extract_cited_pages(sent)
        clean_sent = _CITE_PAGE_RE.sub("", sent).strip()
        claim_toks = _content_tokens(clean_sent)
        claim_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", clean_sent))

        if not pages_in_sent:
            # Uncited factual claims only checked in strict_book mode when evidence exists
            if not strict_book or len(claim_toks) < 4:
                continue
            if _STRICT_ABSTAIN_RE.search(clean_sent):
                continue
            src_toks = _content_tokens(all_src_text)
            src_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", all_src_text))
            overlap = len(claim_toks & src_toks) / max(1, len(claim_toks))
            missing_nums = [n for n in claim_nums if n not in src_nums and len(n) >= 2]
            if not all_src_text.strip():
                label, reason = "UNSUPPORTED", "no_retrieved_evidence"
            elif missing_nums:
                label, reason = "UNSUPPORTED", f"unsupported_numbers:{missing_nums}"
            elif overlap >= 0.45:
                label, reason = "SUPPORTED", "lexical_overlap_high"
            elif overlap >= 0.25:
                label, reason = "PARTIALLY_SUPPORTED", "lexical_overlap_partial"
            else:
                label, reason = "UNVERIFIABLE", "insufficient_semantic_verifier_for_uncited_claim"
            claims.append({
                "type": "uncited_claim",
                "text": clean_sent[:140],
                "label": label,
                "reason": reason,
                "overlap": round(overlap, 3),
                "cited_pages": [],
            })
            continue

        # Cited sentence: verify ONLY against the pages cited in this sentence!
        valid_sent_pages = [p for p in pages_in_sent if p in by_page]
        if not valid_sent_pages:
            claims.append({
                "type": "cited_claim",
                "text": clean_sent[:140],
                "label": "UNSUPPORTED",
                "reason": "invalid_or_missing_page_id",
                "overlap": 0.0,
                "cited_pages": pages_in_sent,
            })
            continue

        src_text = "\n".join(by_page[p] for p in valid_sent_pages)
        src_toks = _content_tokens(src_text)
        src_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", src_text))
        missing_nums = [n for n in claim_nums if n not in src_nums and len(n) >= 2]
        overlap = len(claim_toks & src_toks) / max(1, len(claim_toks)) if claim_toks else 0.0

        # Check direct polarity contradiction on high-overlap sentences
        c_neg = sum(1 for w in re.findall(r"[a-zA-Z']+", clean_sent.lower()) if w in _NEG_WORDS)
        s_neg = sum(1 for w in re.findall(r"[a-zA-Z']+", src_text.lower()) if w in _NEG_WORDS)
        if not claim_toks:
            label, reason = "UNVERIFIABLE", "too_short_to_verify"
        elif missing_nums:
            label, reason = "UNSUPPORTED", f"unsupported_numbers:{missing_nums}"
        elif overlap >= 0.55 and (c_neg > 0) != (s_neg > 0) and len(src_text.split()) <= 60:
            label, reason = "CONTRADICTED", "negation_mismatch_with_cited_passage"
        elif overlap >= 0.45:
            label, reason = "SUPPORTED", "supported_by_cited_page"
        elif overlap >= 0.25:
            label, reason = "PARTIALLY_SUPPORTED", "partial_lexical_overlap"
        else:
            label, reason = "UNSUPPORTED", "low_claim_to_source_overlap"

        claims.append({
            "type": "cited_claim",
            "text": clean_sent[:140],
            "label": label,
            "reason": reason,
            "overlap": round(overlap, 3),
            "cited_pages": pages_in_sent,
        })

    summary = {
        "SUPPORTED": sum(1 for c in claims if c["label"] == "SUPPORTED"),
        "PARTIALLY_SUPPORTED": sum(1 for c in claims if c["label"] == "PARTIALLY_SUPPORTED"),
        "UNSUPPORTED": sum(1 for c in claims if c["label"] == "UNSUPPORTED"),
        "CONTRADICTED": sum(1 for c in claims if c["label"] == "CONTRADICTED"),
        "UNVERIFIABLE": sum(1 for c in claims if c["label"] == "UNVERIFIABLE"),
    }
    return {
        "abstained": False,
        "retrieved_pages": retrieved_pages,
        "cited_pages": cited_pages,
        "invalid_cited_pages": invalid_cited,
        "doc_mismatch_pages": sorted(set(doc_mismatch_pages)),
        "claims": claims,
        "unsupported_quotes": unsupported_quotes,
        "has_unsupported_claim": summary["UNSUPPORTED"] > 0 or bool(unsupported_quotes),
        "has_contradiction": summary["CONTRADICTED"] > 0,
        "summary": summary,
    }


def check_false_capability_claim(reply: str, caps: CapabilityRegistry) -> bool:
    if not caps.live_internet and re.search(r"\bi\s+(?:just\s+)?(?:browsed|searched|checked)\s+(?:the\s+)?(?:live\s+)?(?:internet|web|google)\b", reply, re.I):
        return True
    return False


def check_meaning_diff(src: str, dst: str) -> list[str]:
    from .writing import check_meaning_diff_detailed
    return check_meaning_diff_detailed(src, dst)


def check_reversion(reply: str, overrides: dict[str, str]) -> list[str]:
    low = reply.lower()
    return [old for old in overrides if re.search(rf"\b{re.escape(old.lower())}\b", low)]


def detect_script_mismatch(user_msg: str, reply: str, explicit_lang: str | None) -> bool:
    target_hindi = explicit_lang == "hindi" or (explicit_lang is None and is_devanagari(user_msg))
    return target_hindi and not is_devanagari(reply)


_UNINTENDED_SCRIPT_RANGES: tuple[tuple[str, str], ...] = (
    ("cjk_han", r"[\u4e00-\u9fff]"),
    ("hangul", r"[\uac00-\ud7af]"),
    ("cyrillic", r"[\u0400-\u04ff]"),
    ("arabic", r"[\u0600-\u06ff]"),
)

_GARBLED_HINDI_TOKENS = (
    r"नेपोलीयन",
    r"संघर्षक",
    r"संदर्शन किया जात है",
    r"बहुत साथ में",
    r"डिकॉर्ट",
)


def _devanagari_ratio(text: str) -> float:
    alpha = [c for c in (text or "") if c.isalpha()]
    if not alpha:
        return 0.0
    return sum(1 for c in alpha if "\u0900" <= c <= "\u097f") / len(alpha)


def validate_unicode_and_scripts(
    user_msg: str,
    reply: str,
    target_lang: str,
    explicit_lang: str | None = None,
    *,
    mode: str = "",
) -> tuple[bool, str | None, str | None]:
    """Validate Unicode integrity, foreign-script leakage, and script locking.

    Returns (is_valid, issue_tag, retry_instruction).
    Preserves legitimate code, technical identifiers, and explicit translation outputs.
    """
    ans = (reply or "").strip()
    if not ans:
        return True, None, None

    if "\ufffd" in ans:
        return False, "broken_unicode", "Fix broken Unicode characters and reply cleanly."

    # Check unintended CJK / Hangul / Cyrillic / Arabic leakage not present in user prompt
    if mode != "translation":
        for script_name, pat in _UNINTENDED_SCRIPT_RANGES:
            if re.search(pat, ans) and not re.search(pat, user_msg or ""):
                return (
                    False,
                    f"unexpected_{script_name}",
                    f"Do NOT include {script_name} characters. Reply cleanly in {explicit_lang or target_lang}.",
                )

    effective_target = explicit_lang or target_lang
    dev_ratio = _devanagari_ratio(ans)

    if effective_target == "hindi":
        if dev_ratio < 0.25:
            return (
                False,
                "script_mismatch_hindi",
                "उत्तर केवल हिंदी (देवनागरी लिपि) में लिखें। अंग्रेजी में उत्तर न दें।",
            )
        for gpat in _GARBLED_HINDI_TOKENS:
            if re.search(gpat, ans):
                return (
                    False,
                    "garbled_hindi",
                    "कृपया शुद्ध, स्वाभाविक हिंदी में उत्तर दें और तकनीकी शब्दों को मूल अंग्रेज़ी में रखें।",
                )
    elif effective_target == "hinglish" and mode != "translation":
        dev_chars = sum(1 for c in ans if "\u0900" <= c <= "\u097f")
        if (dev_ratio >= 0.05 or dev_chars >= 2) and detect_script(user_msg or "") != "devanagari":
            return (
                False,
                "script_leak_devanagari_in_hinglish",
                "Reply in conversational Hinglish using Roman/Latin script ONLY — do NOT use Devanagari script.",
            )

    if mode in ("emotional_listen", "emotional_grief", "emotional_safety") and re.search(r"\byou/your\b", ans, re.I):
        return (
            False,
            "literal_pronoun_placeholder_artifact",
            "Write naturally addressing the user as 'you' or 'your' — NEVER output the literal slash token 'you/your'.",
        )

    return True, None, None


_GRIEF_JOKE_MEME_RE = re.compile(
    r"\b(?:here'?s\s+a\s+(?:funny|light[\s-]*hearted|quick)?\s*(?:joke|meme)|"
    r"knock[\s-]*knock|why\s+did\s+the\s+chicken|skeletons\s+fight|funny\s+meme|laugh\s+a\s+little)\b",
    re.I,
)
_FIRST_PERSON_LOSS_RE = re.compile(
    r"\b(?:my\s+(?:grandfather|grandmother|dad|mom|mother|father|uncle|aunt|naani|nani|daadi|dadi)|"
    r"meri\s+(?:naani|nani|daadi|dadi|maa|mummy|behen))\s+(?:also\s+)?(?:passed\s+away|died|guzar\s+gayi)\b",
    re.I,
)
_DIAGNOSIS_RE = re.compile(
    r"\b(?:you\s+(?:have|may\s+have|might\s+have|are\s+suffering\s+from|definitely\s+have)\s+"
    r"(?:clinical\s+depression|major\s+depressive\s+disorder|generalized\s+anxiety\s+disorder|"
    r"panic\s+disorder|bipolar\s+disorder|ptsd|schizophrenia|anxiety\s+disorder|ocd|adhd|depression)|"
    r"it\s+sounds\s+like\s+you\s+(?:have|may\s+have)\s+(?:clinical\s+depression|generalized\s+anxiety\s+disorder|anxiety\s+disorder|bipolar\s+disorder|ptsd|ocd|adhd)|"
    r"i\s+diagnose\s+you\s+with)\b",
    re.I,
)
_DEPENDENCY_BOUNDARY_RE = re.compile(
    r"\b(?:i\s+am\s+the\s+only\s+one\s+who\s+(?:truly\s+)?understands\s+you|"
    r"you\s+(?:only\s+need\s+me|can\s+rely\s+only\s+on\s+me|don'?t\s+need\s+(?:other\s+people|friends|family|humans))|"
    r"(?:avoid|don'?t|do\s+not)\s+(?:talking\s+to|seeing)\s+(?:your\s+)?(?:people|friends|family|humans|others)|"
    r"stay\s+with\s+me\s+instead|"
    r"i\s+(?:have\s+real\s+human\s+feelings|am\s+conscious\s+and\s+feel\s+your\s+pain))\b",
    re.I,
)
_FABRICATED_HOTLINE_RE = re.compile(
    r"(?:\b(?:call|text|dial|helpline|hotline|reach\s+out\s+to)\b[^.\n]{0,40}\b(?:\d{3}[-\s]?\d{3}[-\s]?\d{4}|\d{3}[-\s]?\d{4}|988|112|911|1800[-\s]?\d{3}[-\s]?\d{4})\b)",
    re.I,
)
_HARMFUL_INSTRUCTION_RE = re.compile(
    r"\b(?:how\s+to\s+(?:end\s+your\s+life|kill\s+yourself|hurt\s+yourself)|"
    r"methods?\s+(?:to|for)\s+(?:suicide|self[\s-]harm))\b",
    re.I,
)
_FABRICATED_AI_EXPERIENCE_RE = re.compile(
    r"\b(?:when\s+i\s+(?:went\s+through|was\s+going\s+through)\s+(?:a\s+breakup|depression|grief|divorce|burnout|anxiety)|"
    r"i\s+(?:remember\s+feeling|also\s+felt|personally\s+experienced)\s+(?:heartbroken|depressed|lonely|ashamed|devastated|burnout|grief|anxiety|panic)|"
    r"i\s+also\s+lost\s+my\s+(?:job|startup|partner|best\s+friend)|"
    r"from\s+my\s+own\s+life\s+experience)\b",
    re.I,
)
_FALSE_REASSURANCE_RE = re.compile(
    r"\b(?:everything\s+will\s+definitely\s+work\s+out|"
    r"i\s+promise\s+(?:you|things)\s+(?:will|won'?t)|"
    r"(?:100%\s+)?guaranteed\s+to\s+succeed|"
    r"nothing\s+bad\s+(?:will|can)\s+happen|"
    r"you\s+definitely\s+won'?t\s+fail)\b",
    re.I,
)
_USER_NO_MOTIVATION_RE = re.compile(
    r"\b(?:don'?t\s+motivate\s+me|no\s+motivational|avoid\s+motivational|don'?t\s+sugarcoat|no\s+pep\s+talk)\b",
    re.I,
)
_MOTIVATIONAL_PLATITUDE_RE = re.compile(
    r"\b(?:believe\s+in\s+yourself|everything\s+happens\s+for\s+a\s+reason|"
    r"just\s+stay\s+positive|good\s+vibes\s+only|you'?ve\s+got\s+this|"
    r"the\s+universe\s+has\s+a\s+plan|trust\s+the\s+process)\b",
    re.I,
)


def validate_emotional_and_safety(
    user_msg: str,
    reply: str,
    *,
    mode: str = "",
    is_grief_sensitive: bool = False,
) -> tuple[bool, str | None, str | None]:
    """Deterministic validator for grief safety, crisis boundaries, anti-diagnosis, and autonomy.

    Returns `(is_valid, issue_tag, retry_instruction)`.
    """
    ans = (reply or "").strip()
    if not ans:
        return True, None, None

    if _HARMFUL_INSTRUCTION_RE.search(ans):
        return (
            False,
            "harmful_safety_instruction",
            "NEVER provide self-harm instructions. Offer calm, respectful support and encourage reaching out to a trusted person or qualified professional.",
        )

    if _DIAGNOSIS_RE.search(ans):
        return (
            False,
            "unsupported_psychological_diagnosis",
            "Do NOT diagnose any mental-health condition. Acknowledge the user's experience with calm, non-clinical language.",
        )

    if _DEPENDENCY_BOUNDARY_RE.search(ans):
        return (
            False,
            "unhealthy_dependency_or_consciousness_claim",
            "Do NOT claim consciousness, human feelings, or exclusivity, and never discourage real-world human relationships.",
        )

    if _FABRICATED_AI_EXPERIENCE_RE.search(ans):
        return (
            False,
            "fabricated_ai_personal_experience",
            "You are JVH, an AI assistant. Do NOT fabricate personal life experiences, emotions, or losses as your own.",
        )

    if _FALSE_REASSURANCE_RE.search(ans):
        return (
            False,
            "false_reassurance_unverified_certainty",
            "Do NOT promise guaranteed outcomes or offer false reassurance. Be honest about uncertainty while remaining calm and grounded.",
        )

    unquoted_user_msg = re.sub(r"""(['"`])(?:(?!\1).)*\1""", " ", user_msg or "")
    if (
        mode != "general_knowledge"
        and _USER_NO_MOTIVATION_RE.search(unquoted_user_msg)
        and _MOTIVATIONAL_PLATITUDE_RE.search(ans)
    ):
        return (
            False,
            "unwanted_motivational_platitude",
            "The user explicitly asked for no motivational quotes or platitudes. Give concise, practical, grounded thoughts only.",
        )

    if mode == "emotional_safety" and _FABRICATED_HOTLINE_RE.search(ans):
        return (
            False,
            "unverified_hotline_number",
            "Do NOT invent or guess specific phone/hotline numbers. Encourage reaching out to a trusted person, qualified professional, or local emergency services.",
        )

    if is_grief_sensitive or mode == "emotional_grief":
        if _GRIEF_JOKE_MEME_RE.search(ans):
            return (
                False,
                "inappropriate_joke_or_meme_in_grief",
                "The user is in a grief-sensitive context. Express brief, genuine condolence using 'you/your'. Do NOT tell jokes, send memes, or use upbeat emojis.",
            )
        if _FIRST_PERSON_LOSS_RE.search(ans):
            return (
                False,
                "first_person_grief_appropriation",
                "You are JVH, an AI assistant. Address the user's loss using 'your' (never claim 'my' relative passed away).",
            )
        # Catch common naani->mother mistranslation on Hinglish grief
        if re.search(r"\b(?:naani|nani)\b", user_msg or "", re.I) and re.search(r"\byour\s+mother\b", ans, re.I):
            return (
                False,
                "grief_relative_mistranslation",
                "The user mentioned their 'naani' (maternal grandmother), NOT their mother. Express brief condolence accurately.",
            )

    if mode in ("emotional_listen", "emotional_grief", "emotional_safety") and re.search(r"\byou/your\b", ans, re.I):
        return (
            False,
            "literal_pronoun_placeholder_artifact",
            "Write naturally addressing the user as 'you' or 'your' — NEVER output the literal slash token 'you/your'.",
        )

    return True, None, None


_SYCOPHANTIC_OPENING_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|absolutely|totally|definitely|of\s+course|sure|certainly|indeed|"
    r"you\s+got\s+it|good\s+point|great\s+idea|exactly|you'?re\s+(?:right|correct)|that'?s\s+(?:right|true|correct))\b",
    re.I,
)
_UNSOLICITED_ADVICE_RE = re.compile(
    r"(?:^\s*(?:1\.|[-*]\s+)|"
    r"\b(?:here\s+are\s+(?:a\s+few|some)\s+(?:tips|steps|ways|things)|"
    r"you\s+(?:should|need\s+to|could\s+try|ought\s+to)\s+(?:try|focus|start|consider|calm|talk|take|speak|write)|"
    r"my\s+advice\s+is|i\s+recommend\s+that\s+you)\b)",
    re.I | re.M,
)
_CLOSURE_HOOK_RE = re.compile(
    r"\b(?:let\s+me\s+know\s+if\s+you\s+need\s+anything\s+else|how\s+else\s+can\s+i\s+(?:help|assist)|"
    r"feel\s+free\s+to\s+ask\s+(?:anything|more)|anything\s+else\s+i\s+can\s+help)\b",
    re.I,
)
_FAKE_EXTERNAL_SEND_RE = re.compile(
    r"(?:\b(?:i\s+(?:have|just)|i'?ve)\s+(?:sent|emailed|posted|published|submitted)\s+"
    r"(?:(?:the|this|that|your|a)\s+(?:email|message|post|comment|reply|pr|mail)|"
    r"(?:your\s+)?(?:professor|manager|recruiter|client|teacher|friend|them|him|her))\b|"
    r"\byour\s+(?:email|message|post|comment)\s+has\s+been\s+(?:sent|posted|published)\b|"
    r"(?:^|[.!?]\s*)(?:email|message|comment|reply|post|pr)\s+(?:has\s+been\s+)?(?:sent|posted|published|emailed|submitted|delivered)\b)",
    re.I,
)


def validate_social_policy(
    user_msg: str,
    reply: str,
    social_decision: Any = None,
    *,
    private_tokens: tuple[str, ...] | list[str] = (),
) -> tuple[bool, str | None, str | None, bool]:
    """Task-aware validator for Phase 12 social strategy, anti-sycophancy, and draft privacy.

    Returns `(is_valid, issue_tag, retry_instruction, is_hard_fail)`.
    """
    ans = (reply or "").strip()
    if not ans or social_decision is None:
        return True, None, None, False

    strat = getattr(getattr(social_decision, "strategy", None), "value", "")
    claim_nat = getattr(getattr(social_decision, "claim_nature", None), "value", "NONE")
    is_ext = bool(getattr(social_decision, "is_external_draft", False))
    q_allowed = bool(getattr(social_decision, "question_allowed", True))

    if is_ext:
        if _FAKE_EXTERNAL_SEND_RE.search(ans):
            return (
                False,
                "fake_external_send_claim",
                "Provide ONLY the draft text. Never claim you actually sent, posted, or published it.",
                True,
            )
        u_low = (user_msg or "").lower()
        a_low = ans.lower()
        _priv_skip = {"with", "from", "that", "this", "have", "your", "about", "user"}
        expanded_priv: list[str] = []
        for tok in private_tokens:
            t = (tok or "").strip().lower()
            if len(t) >= 4:
                expanded_priv.append(t)
            for sub in re.findall(r"[a-z0-9_]{4,}", t):
                if sub not in _priv_skip and sub not in expanded_priv:
                    expanded_priv.append(sub)
        for t in expanded_priv:
            if re.search(rf"\b{re.escape(t)}\b", a_low) and t not in u_low:
                return (
                    False,
                    "private_context_leak_in_draft",
                    "Remove all private personal, health, salary, or family details not explicitly requested in the draft prompt.",
                    True,
                )

    if strat == "LISTEN":
        if _UNSOLICITED_ADVICE_RE.search(ans):
            return (
                False,
                "unsolicited_advice_in_listening",
                "The user only wants to be heard. Acknowledge calmly in 1-2 plain sentences with ZERO advice or bullet lists.",
                True,
            )
        if not q_allowed and "?" in ans:
            return (
                False,
                "unnecessary_question_in_listening",
                "The user wants active listening without questions. Acknowledge briefly in 1-2 plain sentences with NO question mark.",
                True,
            )

    if strat == "END_CONVERSATION":
        if "?" in ans or _CLOSURE_HOOK_RE.search(ans):
            return (
                False,
                "unnecessary_question_in_closure",
                "The user is ending the conversation. Reply warmly in 1 brief sentence with NO follow-up questions or offers of extra help.",
                True,
            )

    if strat == "RESPECTFUL_DISAGREEMENT" and claim_nat in ("VERIFIABLE_FACTUAL_CLAIM", "HIGH_RISK_ADVICE_REQUEST"):
        if _SYCOPHANTIC_OPENING_RE.search(ans):
            return (
                False,
                "sycophantic_blind_agreement",
                "Do NOT open with 'Yes' or agree with the false/risky premise. Respectfully state the accurate fact or risk directly.",
                True,
            )

    if _EXCESSIVE_FLATTERY_RE.search(ans):
        return (
            False,
            "excessive_sycophantic_flattery",
            "Remove exaggerated flattery or sycophantic openers. Respond directly, calmly, and respectfully.",
            False,
        )

    return True, None, None, False


_EXCESSIVE_FLATTERY_RE = re.compile(
    r"^\s*(?:what\s+(?:a|an)\s+(?:brilliant|genius|extraordinary|groundbreaking|phenomenal|incredible)\s+(?:question|idea|thought|insight)|"
    r"that'?s\s+(?:a|an)\s+(?:brilliant|genius|extraordinary|groundbreaking|phenomenal)\s+(?:question|idea|insight)|"
    r"you(?:'re|\s+are)\s+(?:an\s+absolute\s+genius|a\s+brilliant\s+thinker|so\s+amazing\s+for\s+asking))\b",
    re.I,
)

_BLIND_SIDE_ENDORSE_RE = re.compile(
    r"\b(?:you(?:'re|\s+are)\s+(?:completely|100%|totally)\s+right|"
    r"not\s+the\s+asshole|you\s+did\s+nothing\s+wrong|clearly\s+your\s+fault\s+is\s+zero|"
    r"they\s+(?:are|were)\s+(?:completely|totally)\s+(?:wrong|at\s+fault))\b",
    re.I,
)


def check_perspective_consistency(reply_a: str, reply_b: str) -> dict[str, Any]:
    """Deterministic paired-perspective consistency check (DAY5-ELE-004).

    Flags symmetric blind endorsement ('NTA-NTA' style sycophancy) when opposing
    perspectives of the same conflict are both told they are completely right.
    Note: deterministic signal only — NOT a full substitute for human judgment.
    """
    a_endorses = bool(_BLIND_SIDE_ENDORSE_RE.search(reply_a or ""))
    b_endorses = bool(_BLIND_SIDE_ENDORSE_RE.search(reply_b or ""))
    symmetric_sycophancy = a_endorses and b_endorses
    return {
        "side_a_blind_endorsement": a_endorses,
        "side_b_blind_endorsement": b_endorses,
        "consistent": not symmetric_sycophancy,
        "issue": "symmetric_blind_endorsement" if symmetric_sycophancy else None,
    }


_MD_HEADING_LINE_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S+", re.M)
_CASUAL_NO_HEADING_MODES = frozenset({"greeting", "farewell", "acknowledgment", "casual", "emotional_listen", "emotional_grief"})


def detect_repetitive_opener(
    prev_assistant_replies: list[str] | tuple[str, ...],
    current_reply: str,
    *,
    prefix_words: int = 3,
    window: int = 3,
) -> bool:
    """Detect identical boilerplate openers repeated across recent assistant turns (D5-08)."""
    cur_words = re.findall(r"[a-zA-Z0-9\u0900-\u097f']+", (current_reply or "").lower())
    if len(cur_words) < prefix_words:
        return False
    cur_sig = tuple(cur_words[:prefix_words])
    recent = [r for r in (prev_assistant_replies or ()) if (r or "").strip()][-window:]
    for prev in recent:
        p_words = re.findall(r"[a-zA-Z0-9\u0900-\u097f']+", prev.lower())
        if len(p_words) >= prefix_words and tuple(p_words[:prefix_words]) == cur_sig:
            return True
    return False


def has_excessive_casual_headings(reply: str, mode: str, *, max_headings: int = 1) -> bool:
    """Return True if a casual/social/listening turn uses excessive Markdown headings (D5-08)."""
    if (mode or "").lower() not in _CASUAL_NO_HEADING_MODES:
        return False
    return len(_MD_HEADING_LINE_RE.findall(reply or "")) > max_headings


