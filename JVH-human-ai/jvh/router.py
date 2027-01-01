"""Lightweight, context-aware Intent and Mode Router with multi-intent support.

Handles:
- Greeting, Farewell, Acknowledgment, Casual, General Knowledge, Technical
- Book-related (explicit vs. contextual follow-up vs. none)
- Emotional (grief/safety vs. listening/venting vs. advice)
- Writing (creative, grammar/minimal edit, translation, summarization)
- Memory commands, Ambiguous short inputs, Multi-intent (e.g. "Hi, explain chapter 3")

Context-aware guards prevent naive keyword misfires:
- "Explain what the author means by goodbye" -> book_question (NOT farewell)
- "Written by the author" -> general_knowledge/book_question (NOT farewell)
- "By" alone at end of conversation -> farewell
- "Can you explain that in simple Hinglish?" -> inherits previous turn's topic!
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .intent import IntentDecision, classify_intent


@dataclass
class RouteDecision:
    primary_mode: str
    secondary_intents: list[str] = field(default_factory=list)
    should_retrieve: str = "none"  # none | book_explicit | book_followup | book_maybe
    confidence: float = 0.8
    language: str = "english"
    explicit_language: str | None = None
    is_grief_sensitive: bool = False
    is_short_social: bool = False
    reason: str = ""
    intent_decision: IntentDecision | None = None


_GREETING_RE = re.compile(
    r"^(?:hi+|hello+|hey+|helo+|hlo+|namaste|namaskar|salaam|good\s+(?:morning|afternoon|evening)|how\s+are\s+you|whats\s+up|what's\s+up|sup|yo)(?:\s+(?:there|jvh|ai|buddy|friend|bhai|yaar|bro))?[!?. ]*$",
    re.I,
)
_GREETING_PREFIX_RE = re.compile(
    r"^(?:hi+|hello+|hey+|helo+|namaste|good\s+(?:morning|afternoon|evening))(?:\s+(?:there|jvh|bhai|yaar))?[,\s!]+(.+)$",
    re.I,
)
_FAREWELL_RE = re.compile(
    r"^(?:bye+|byee+|good\s*bye|good\s*night|goodnight|night|gn|see\s+you(?:\s+later|\s+soon)?|cya(?:\s+later)?|talk\s+(?:to\s+you\s+)?later|ttyl|gotta\s+(?:go|run)(?:[,\s]+(?:see\s+you(?:\s+later|\s+soon)?|cya(?:\s+later)?|bye|later))?|take\s+care|chalo\s+(?:bye|milte\s+hain)|ok(?:ay)?\s+bye|alvida)[!?. ]*$",
    re.I,
)
_ACK_SINGLE = r"(?:ok|okay|k|cool|got\s+it|thanks|thank\s+you|thx|tnx|thankyou|great|nice|awesome|alright|sure|understood|thik\s+hai|theek\s+hai|accha|acha|shukriya|dhanyawad)"
_ACK_RE = re.compile(
    rf"^{_ACK_SINGLE}(?:[,\s]+{_ACK_SINGLE})*(?:\s+(?:a\s+lot|so\s+much|bhai|yaar|jvh))?[!?. ]*$",
    re.I,
)

# Explicit book / document references
_BOOK_EXPLICIT_RE = re.compile(
    r"\b(?:this\s+book|the\s+book|uploaded\s+(?:book|pdf|doc|document)|in\s+the\s+(?:book|pdf|text|novel|story|chapter)|"
    r"according\s+to\s+(?:the\s+)?(?:book|author|pdf|chapter)|author\s+(?:says|means|writes|argues|mentions|talks)|"
    r"chapter\s+\d+|ch\s*\d+|page\s+\d+|on\s+page|is\s+kitaab|is\s+book|ye\s+book|yah\s+book|किताब|पुस्तक|अध्याय|लेखक|"
    r"coming\s+back\s+to\s+the\s+book|back\s+to\s+the\s+book|central\s+idea\s+of\s+this|main\s+theme\s+of\s+this)\b",
    re.I,
)

# Explicit off-topic / non-book technical or general cues
_OFFTOPIC_TECH_RE = re.compile(
    r"\b(?:python|javascript|typescript|java|rust|golang|docker|kubernetes|k8s|sql|postgres|redis|react|linux|git|"
    r"http|https|rest\s+api|graphql|api|json|yaml|cpu|gpu|ram|algorithm|binary\s+tree|recursion|compile|compiler|"
    r"bitcoin|stock|weather|recipe|chai|coffee|cook|cricket|football|workout|gym|exam|gate|interview|resume)\b",
    re.I,
)

_GRIEF_RE = re.compile(
    r"\b(?:passed\s+away|died\s+(?:today|yesterday|last\s+night|this\s+morning)|funeral|cremation|lost\s+my\s+(?:dad|mom|mother|father|grandpa|grandfather|grandma|grandmother|brother|sister|friend|husband|wife|dog|cat)|guzar\s+gaye|guzar\s+gayi|deat(?:h|hs))\b",
    re.I,
)
_TECH_DEVICE_EXCLUSION_RE = re.compile(r"\b(?:phone|battery|laptop|wifi|wi-fi|server|app|process|tab)\s+died\b", re.I)

_LISTEN_RE = re.compile(
    r"\b(?:just\s+listen|no\s+advice|no\s+solutions?|just\s+(?:want\s+to\s+)?vent|thinking\s+out\s+loud|"
    r"bas\s+suno|advice\s+mat\s+do|feel\s+defeated|feel\s+empty|feel\s+exhausted|mood\s+(?:thoda\s+)?off|"
    r"bahut\s+bura\s+lag|kharab\s+gaya|went\s+poorly|flopped)\b",
    re.I,
)
_ADVICE_RE = re.compile(
    r"\b(?:what\s+should\s+i\s+do|kya\s+karu|kya\s+karoon|how\s+(?:can|do)\s+i\s+fix|any\s+(?:advice|tips|suggestions)|good\s+plan\??|smart\s+move\??|should\s+i)\b",
    re.I,
)
_GRAMMAR_EDIT_RE = re.compile(
    r"\b(?:fix\s+grammar|grammar\s+only|proofread|minimal\s+edit|correct\s+the\s+grammar|polish\s+this|rewrite\s+(?:this|it)|make\s+(?:this|it)\s+(?:polite|formal|professional))\b",
    re.I,
)
_TRANSLATE_RE = re.compile(r"\b(?:translate|translation|anuvad|in\s+english\s+please|meaning\s+in\s+hindi)\b", re.I)
_SUMMARIZE_RE = re.compile(r"\b(?:summarize|summary|tl;dr|tldr|short\s+summary|brief\s+overview|short\s+me\s+smjhao|short\s+mein\s+batao)\b", re.I)
_CREATIVE_RE = re.compile(r"\b(?:write\s+a\s+(?:story|poem|dialogue|scene|tagline|essay|letter|email)|imagine\s+a|creative\s+writing|roleplay)\b", re.I)
_FOLLOWUP_RE = re.compile(
    r"^(?:can\s+you\s+)?(?:explain|elaborate|clarify|say|tell\s+me\s+more|give\s+an\s+example|simplify)\s+(?:that|this|it|more)\b|"
    r"\b(?:in\s+simple\s+(?:hinglish|hindi|english|words)|more\s+about\s+that|what\s+about\s+him|what\s+about\s+her|what\s+did\s+he|what\s+did\s+she)\b",
    re.I,
)
_MEMORY_CMD_RE = re.compile(
    r"^(?:/remember|/memories|/forget|/forget-all|/profile)\b|\b(?:forget\s+my|remember\s+that\s+my|what\s+did\s+i\s+tell\s+you\s+yesterday|from\s+another\s+user)\b",
    re.I,
)
_AMBIGUOUS_SHORT_RE = re.compile(
    r"^(?:it|this|that|he|she)\s+(?:happened|broke|changed|ended)(?:\s+again)?[.!? ]*$|"
    r"^(?:can\s+you\s+)?make\s+it\s+better\??$|"
    r"^fix\s+this[.!? ]*$",
    re.I,
)


def _last_turn_was_book(history: list[dict[str, str]] | None) -> bool:
    if not history:
        return False
    for msg in reversed(history[-4:]):
        if msg.get("role") == "assistant":
            if msg.get("sources") or msg.get("retrieval_used") or msg.get("mode") in ("book_question", "book_discuss", "book_followup"):
                return True
            content = (msg.get("content") or "").lower()
            if "[page " in content or "according to the book" in content:
                return True
            return False
    return False


def route_message(
    user_text: str,
    history: list[dict[str, Any]] | None = None,
    has_book: bool = False,
    dialogue_state: Any = None,
    book_hash: str | None = None,
) -> RouteDecision:
    """Classify the user's intent, retrieval need, language, and multi-intent tags."""
    intent_dec = classify_intent(
        user_text,
        history=history,
        dialogue_state=dialogue_state,
        has_book=has_book,
        book_hash=book_hash,
    )
    sec_strs = [s.value.lower() for s in intent_dec.secondary_intents]
    if "social_greeting" in sec_strs and "greeting" not in sec_strs:
        sec_strs.append("greeting")
    primary_mode = intent_dec.route_mode
    reason = intent_dec.reason
    if history and primary_mode == "general_knowledge":
        from .context_budget import SELF_SYNTHESIS_RE
        if SELF_SYNTHESIS_RE.search(user_text or ""):
            primary_mode = "advice"
            if "multi_turn_synthesis" not in sec_strs:
                sec_strs.append("multi_turn_synthesis")
            reason = f"{reason}; upgraded_to_multi_turn_synthesis".strip("; ")
    return RouteDecision(
        primary_mode=primary_mode,
        secondary_intents=sec_strs,
        should_retrieve=intent_dec.should_retrieve,
        confidence=intent_dec.confidence,
        language=intent_dec.language,
        explicit_language=intent_dec.explicit_language,
        is_grief_sensitive=intent_dec.is_grief_sensitive,
        is_short_social=intent_dec.is_short_social,
        reason=reason,
        intent_decision=intent_dec,
    )
