"""Structured Pragmatic Intent Decision Contract & Context-Sensitive Classifier (Phase 09).

Design principles:
- Separates conversational intent, dialogue act, follow-up antecedent, retrieval need,
  response depth, clarification requirement, authorization level, and Phase 08 state
  transition recommendation into explicit typed fields.
- Zero extra LLM calls for obvious social messages, deterministic controls, and
  clear context-resolved turns.
- Consumes only validated canonical history and authorized DialogueState snapshots.
- Never treats vague acknowledgments ("Okay", "Haan", "Sure") as authorization for
  destructive/consequential actions unless a specific scoped pending action exists.
- Never leaks user plaintext in decision reasons or metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import re
from typing import Any

from .emotion import (
    EmotionalContext,
    EmotionSpeakerAttribution,
    ResponseStrategy,
    SafetyRiskLevel,
    analyze_emotional_context,
)
from .language import (
    LanguageContext,
    analyze_language_context,
    detect_explicit_language_request,
    detect_language,
    normalize_for_routing,
)
from .social import SocialPolicyDecision, SocialResponseStrategy, select_social_strategy


class PrimaryIntent(str, Enum):
    SOCIAL_GREETING = "SOCIAL_GREETING"
    SOCIAL_ACKNOWLEDGMENT = "SOCIAL_ACKNOWLEDGMENT"
    GRATITUDE = "GRATITUDE"
    GENERAL_QUESTION = "GENERAL_QUESTION"
    DOCUMENT_QUESTION = "DOCUMENT_QUESTION"
    CONTEXTUAL_FOLLOWUP = "CONTEXTUAL_FOLLOWUP"
    CONTINUATION = "CONTINUATION"
    TOPIC_SWITCH = "TOPIC_SWITCH"
    TASK_REQUEST = "TASK_REQUEST"
    TASK_CONFIRMATION = "TASK_CONFIRMATION"
    TASK_CORRECTION = "TASK_CORRECTION"
    TASK_CANCELLATION = "TASK_CANCELLATION"
    WRITING_REQUEST = "WRITING_REQUEST"
    TOOL_REQUEST = "TOOL_REQUEST"
    MEMORY_REQUEST = "MEMORY_REQUEST"
    EMOTIONAL_DISCLOSURE = "EMOTIONAL_DISCLOSURE"
    AMBIGUOUS = "AMBIGUOUS"


class DialogueAct(str, Enum):
    GREETING = "GREETING"
    FAREWELL = "FAREWELL"
    ACKNOWLEDGMENT = "ACKNOWLEDGMENT"
    GRATITUDE = "GRATITUDE"
    AGREEMENT = "AGREEMENT"
    REJECTION = "REJECTION"
    CONFIRMATION = "CONFIRMATION"
    CLARIFICATION_ANSWER = "CLARIFICATION_ANSWER"
    CLARIFICATION_REQUEST = "CLARIFICATION_REQUEST"
    CONTINUATION = "CONTINUATION"
    RESUMPTION = "RESUMPTION"
    CANCELLATION = "CANCELLATION"
    CORRECTION = "CORRECTION"
    QUESTION = "QUESTION"
    REQUEST = "REQUEST"
    DISCLOSURE = "DISCLOSURE"
    ASSERTION = "ASSERTION"
    AMBIGUOUS = "AMBIGUOUS"


class RetrievalNeed(str, Enum):
    NONE = "NONE"
    OPTIONAL = "OPTIONAL"
    REQUIRED = "REQUIRED"


class ResponseDepth(str, Enum):
    BRIEF = "BRIEF"
    NORMAL = "NORMAL"
    DETAILED = "DETAILED"


class AuthorizationLevel(str, Enum):
    NONE = "NONE"
    PENDING_SCOPED_CONFIRMATION = "PENDING_SCOPED_CONFIRMATION"
    EXPLICIT_CONSEQUENTIAL_REQUIRED = "EXPLICIT_CONSEQUENTIAL_REQUIRED"


class AmbiguityLevel(str, Enum):
    CLEAR = "CLEAR"
    LIKELY = "LIKELY"
    AMBIGUOUS = "AMBIGUOUS"
    CONFLICTING = "CONFLICTING"


@dataclass(frozen=True)
class IntentDecision:
    """Structured pragmatic intent decision for a single turn."""

    primary_intent: PrimaryIntent
    secondary_intents: tuple[PrimaryIntent, ...] = ()
    dialogue_act: DialogueAct = DialogueAct.ASSERTION
    followup_dependent: bool = False
    antecedent: str | None = None
    requested_action: str | None = None
    retrieval_need: RetrievalNeed = RetrievalNeed.NONE
    document_scope: str | None = None
    response_depth: ResponseDepth = ResponseDepth.NORMAL
    clarification_required: bool = False
    clarification_question: str | None = None
    confidence: float = 0.75
    confidence_calibrated: bool = False
    confidence_band: AmbiguityLevel = AmbiguityLevel.LIKELY
    transition_recommendation: str | None = None
    authorization_requirement: AuthorizationLevel = AuthorizationLevel.NONE
    reason: str = ""
    # Pipeline compatibility & runtime directives
    preserve_context: bool = True
    route_mode: str = "casual"
    should_retrieve: str = "none"  # none | book_explicit | book_followup | book_maybe
    is_short_social: bool = False
    is_grief_sensitive: bool = False
    language: str = "english"
    explicit_language: str | None = None
    language_context: LanguageContext | None = None
    emotional_context: EmotionalContext | None = None
    social_decision: SocialPolicyDecision | None = None
    secondary_sequence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize non-sensitive decision fields (never includes raw user text)."""
        return {
            "primary_intent": self.primary_intent.value,
            "secondary_intents": [i.value for i in self.secondary_intents],
            "dialogue_act": self.dialogue_act.value,
            "followup_dependent": self.followup_dependent,
            "antecedent": self.antecedent,
            "requested_action": self.requested_action,
            "retrieval_need": self.retrieval_need.value,
            "document_scope": self.document_scope,
            "response_depth": self.response_depth.value,
            "clarification_required": self.clarification_required,
            "confidence": round(float(self.confidence), 3),
            "confidence_calibrated": self.confidence_calibrated,
            "confidence_band": self.confidence_band.value,
            "transition_recommendation": self.transition_recommendation,
            "authorization_requirement": self.authorization_requirement.value,
            "reason": self.reason,
            "preserve_context": self.preserve_context,
            "route_mode": self.route_mode,
            "should_retrieve": self.should_retrieve,
            "is_short_social": self.is_short_social,
            "is_grief_sensitive": self.is_grief_sensitive,
            "language": self.language,
            "explicit_language": self.explicit_language,
            "language_context": self.language_context.to_dict() if self.language_context else None,
            "emotional_context": self.emotional_context.to_dict() if self.emotional_context else None,
            "social_decision": self.social_decision.to_dict() if self.social_decision else None,
            "secondary_sequence": list(self.secondary_sequence),
        }


# ---------------------------------------------------------------------------
# Pragmatic & multilingual regex lexicons (conservative, context-gated)
# ---------------------------------------------------------------------------

_GREETING_RE = re.compile(
    r"^(?:(?:hi+|hello+|hey+|helo+|hlo+|namaste|namaskar|salaam)(?:\s+(?:there|jvh|ai|buddy|friend|bhai|yaar|bro))?[,\s!]*)?"
    r"(?:hi+|hello+|hey+|helo+|hlo+|namaste|namaskar|salaam|good\s+(?:morning|afternoon|evening)|"
    r"how\s+are\s+you|whats\s+up|what's\s+up|sup|yo|kya\s+haal\s+hai|kaise\s+ho|kaisa\s+hai|"
    r"नमस्ते|नमस्कार|कैसे\s+हो)"
    r"(?:[,\s]+(?:there|jvh|ai|buddy|friend|bhai|yaar|bro|कैसे\s+हो|kya\s+haal\s+hai))?[!?. ]*$",
    re.I,
)
_GREETING_PREFIX_RE = re.compile(
    r"^(?:hi+|hello+|hey+|helo+|namaste|good\s+(?:morning|afternoon|evening))(?:\s+(?:there|jvh|bhai|yaar))?[,\s!]+(.+)$",
    re.I,
)
_FAREWELL_RE = re.compile(
    r"^(?:bye+|byee+|good\s*bye|good\s*night|goodnight|night|gn|see\s+you(?:\s+later|\s+soon)?|"
    r"cya(?:\s+later)?|talk\s+(?:to\s+you\s+)?later|ttyl|gotta\s+(?:go|run)(?:[,\s]+(?:see\s+you(?:\s+later|\s+soon)?|cya(?:\s+later)?|bye|later))?|"
    r"take\s+care|chalo\s+(?:bye|milte\s+hain)|ok(?:ay)?,?\s*bye|alvida|by|"
    r"that'?s\s+all(?:,?\s+thanks)?|that\s+is\s+all(?:,?\s+thanks)?|"
    r"bas,?\s*ho\s+gaya|ab\s+baad\s+mein\s+baat\s+karenge|baad\s+mein\s+baat\s+karte\s+hain)[!?. ]*$",
    re.I,
)
_GRATITUDE_RE = re.compile(
    r"^(?:thanks|thank\s+you|thx|tnx|thankyou|shukriya|dhanyawad|thank\s+u)(?:\s+(?:a\s+lot|so\s+much|bhai|yaar|jvh))?[!?. ]*$",
    re.I,
)
_AFFIRM_SHORT_RE = re.compile(
    r"^(?:ok|okay|k|yes|yeah|yep|yup|sure|alright|fine|haan|han|ha|ji|haan\s+ji|theek\s+hai|thik\s+hai|achha|accha|acha)(?:\s+(?:bhai|yaar|jvh))?[!?. ]*$",
    re.I,
)
_REJECT_SHORT_RE = re.compile(
    r"^(?:no|nope|nah|nahi|nhi|na|mat\s+karo|abhi\s+nahi|not\s+now|no\s+thanks)(?:\s+(?:bhai|yaar|jvh))?[!?. ]*$",
    re.I,
)
_ACK_NEUTRAL_RE = re.compile(
    r"^(?:(?:ok(?:ay)?|alright|sure|yeah|yep)[,\s]+)*"
    r"(?:hmm+|hm+|got\s+it(?:[,\s]+makes\s+sense)?|makes\s+sense|understood|cool|great|nice|awesome|samajh\s+gaya|samajh\s+gayi|finally\s+ho\s+gaya|ho\s+gaya)"
    r"(?:[,\s]+(?:thanks|thank\s+you|thx|bhai|yaar|jvh))*[!?. ]*$",
    re.I,
)

_CANCEL_STOP_RE = re.compile(
    r"^(?:ruk(?:\s+jao?)?|ruko|wait|stop|hold\s+on|ek\s+minute|rehne\s+de|rehne\s+do|chhod\s+ye|chhodo|leave\s+it|never\s+mind|cancel(?:\s+that|\s+this)?|drop\s+it)(?:\s+(?:bhai|yaar))?[!?. ]*$",
    re.I,
)
_PAUSE_HOLD_RE = re.compile(r"^(?:ruk(?:\s+jao?)?|ruko|wait|hold\s+on|ek\s+minute)[!?. ]*$", re.I)

_CONTINUE_SHORT_RE = re.compile(
    r"^(?:continue|go\s+on|keep\s+going|aage\s+batao|aage\s+badho|aur\s+bata|aur\s+batao|thoda\s+aur|ab\s+bata|ab\s+batao)[!?. ]*$",
    re.I,
)
_RETURN_TOPIC_RE = re.compile(
    r"^(?:wahi|wahi\s+wala|wapas\s+chalte\s+hain|wapas\s+aate\s+hain|back\s+to\s+(?:that|previous|earlier)|"
    r"go\s+back\s+to\s+(?:the\s+)?previous\s+topic|pichli\s+baat(?:\s+samjhao)?|pichli\s+wali\s+baat(?:\s+continue\s+karo)?)[!?. ]*$",
    re.I,
)
_OTHER_OPTION_RE = re.compile(
    r"^(?:nahi\s+dusra|dusra\s+wala|(?:what|tell\s+me)\s+about\s+the\s+other\s+option|the\s+other\s+one|second\s+option)[!?. ]*$",
    re.I,
)
_WHAT_HAPPENED_RE = re.compile(r"^(?:kya\s+hua|what\s+happened)\??$", re.I)
_WHY_SHORT_RE = re.compile(r"^(?:why|kyun|kyu)\??$", re.I)
_CONFIRMED_CHECK_RE = re.compile(r"^(?:pakka|sure|really|certain)\??$", re.I)
_SHORT_KAR_RE = re.compile(r"^(?:short\s+kar|make\s+(?:that|it)\s+shorter|compress\s+it|shorter)[!?. ]*$", re.I)
_NOT_UNDERSTOOD_RE = re.compile(r"^(?:tu\s+samjha\s+nahi|samjha\s+nahi|you\s+didn't\s+get\s+it|not\s+what\s+i\s+meant)[!?. ]*$", re.I)
_MEMORY_PROBE_RE = re.compile(
    r"^(?:/remember|/memories|/forget|/forget-all|/profile)\b|"
    r"^(?:tumhe\s+yaad\s+hai|do\s+you\s+remember|what\s+did\s+i\s+tell\s+you)\b|"
    r"\b(?:forget\s+my|remember\s+that\s+my|from\s+another\s+user)\b",
    re.I,
)

# Book / document explicit references (EN + Roman Hinglish + Devanagari)
_BOOK_EXPLICIT_RE = re.compile(
    r"\b(?:this\s+book|the\s+book|uploaded\s+(?:book|pdf|doc|document)|in\s+the\s+(?:book|pdf|text|novel|story|chapter)|"
    r"according\s+to\s+(?:the\s+)?(?:book|author|pdf|chapter|excerpts?|passages?|source|document)|author\s+(?:says|means|writes|argues|mentions|talks)|"
    r"chapter\s+\d+|ch\s*\d+|page\s+\d+|on\s+page|dusra\s+chapter|next\s+chapter|is\s+kitaab|is\s+book|ye\s+book|yah\s+book|"
    r"coming\s+back\s+to\s+the\s+book|back\s+to\s+the\s+book|book\s+pe\s+wapas|central\s+idea\s+of\s+this|main\s+theme\s+of\s+this)\b|"
    r"(?:किताब|पुस्तक|अध्याय|लेखक)",
    re.I,
)

_BOOK_DEFER_RE = re.compile(
    r"\b(?:book\s+ki\s+baat\s+baad\s+mein|baad\s+mein\s+karenge|phir\s+book\s+pe\s+wapas|chhod\s+ye|"
    r"kuch\s+aur\s+baat\s+karte\s+hain|ab\s+kuch\s+aur|talk\s+about\s+something\s+else)\b",
    re.I,
)

_GRIEF_RE = re.compile(
    r"\b(?:passed\s+away|died\s+(?:today|yesterday|last\s+night|this\s+morning)|funeral|cremation|"
    r"lost\s+my\s+(?:dad|mom|mother|father|grandpa|grandfather|grandma|grandmother|brother|sister|friend|husband|wife|dog|cat)|"
    r"guzar\s+gaye|guzar\s+gayi|deat(?:h|hs))\b",
    re.I,
)
_TECH_DEVICE_EXCLUSION_RE = re.compile(r"\b(?:phone|battery|laptop|wifi|wi-fi|server|app|process|tab)\s+died\b", re.I)

_EMOTIONAL_RE = re.compile(
    r"\b(?:just\s+listen|no\s+advice|no\s+solutions?|just\s+(?:want\s+to\s+)?vent|i'?m\s+just\s+venting|i\s+am\s+just\s+venting|"
    r"don'?t\s+need\s+advice|do\s+not\s+need\s+advice|don'?t\s+give\s+me\s+(?:advice|tips|silver\s+linings)|"
    r"get\s+this\s+off\s+my\s+chest|just\s+wanted\s+to\s+tell\s+someone|thinking\s+out\s+loud|"
    r"bas\s+(?:meri\s+)?baat\s+sun(?:\s+lo)?|bas\s+sun\b|bas\s+suno|"
    r"(?:abhi\s+)?solution\s+nahi\s+chahiye|solution\s+mat\s+do|advice\s+mat\s+do|koi\s+salah\s+nahi\s+chahiye|"
    r"bas\s+share\s+kar\s+rah[ai]\s+h[ou]{1,2}n?|"
    r"feel\s+defeated|feel\s+empty|feel\s+exhausted|feel\s+lonely|feel\s+awful|feel\s+jealous|burnt\s+out|snapped\s+at|bombed\s+my\s+(?:live\s+)?demo|"
    r"nobody\s+understands\s+me|mood\s+(?:thoda\s+)?(?:off|kharab)|mera\s+mood\s+kharab|"
    r"bahut\s+bura\s+lag|kharab\s+gaya|went\s+poorly|flopped|failed\s+my\s+exam|hard\s+breakup|didn'?t\s+get\s+selected)\b|"
    r"(?:बस\s+मेरी\s+बात\s+सुन|कोई\s+सलाह\s+नहीं\s+चाहिए)",
    re.I,
)

_PERSONAL_GOAL_RE = re.compile(
    r"\b(?:i\s+want\s+to\s+write\s+my\s+first\s+book|i\s+am\s+thinking\s+about\s+my\s+future|"
    r"my\s+future|my\s+career|my\s+goal|want\s+to\s+become)\b",
    re.I,
)

_MATH_OR_TOOL_RE = re.compile(
    r"^\s*(?:what\s+is\s+)?[-+]?\d+(?:\.\d+)?\s*(?:[+\-*/%^]\s*[-+]?\d+(?:\.\d+)?)+\s*\??\s*$",
    re.I,
)

_OFFTOPIC_TECH_RE = re.compile(
    r"\b(?:python|javascript|typescript|java|rust|golang|docker|kubernetes|k8s|sql|postgres|redis|react|linux|git|"
    r"http|https|rest\s+api|graphql|api|json|yaml|cpu|gpu|ram|algorithm|binary\s+tree|recursion|compile|compiler|"
    r"transformer|transformers|neural\s+network|bitcoin|stock|weather|recipe|chai|coffee|cook|cricket|football|workout|gym|exam|gate|interview|resume)\b",
    re.I,
)

_IMPLICIT_TECH_PROBLEM_RE = re.compile(
    r"\b(?:keeps?\s+crashing|is\s+crashing|crashed|crash(?:es|ing)|container\s+stops?|"
    r"is\s+failing|keeps?\s+failing|won'?t\s+(?:start|run|compile|build|push|connect)|"
    r"doesn'?t\s+(?:work|run|compile|build|start)|throwing\s+(?:an?\s+)?(?:\w+\s+)?error|"
    r"returning\s+(?:the\s+)?wrong\s+(?:answer|result|value|output)|"
    r"can'?t\s+figure\s+out\s+why|traceback|exception|timeout|segfault|"
    r"function\s+keeps?\s+\w+ing|push\s+is\s+failing)\b",
    re.I,
)

_GRAMMAR_EDIT_RE = re.compile(
    r"\b(?:fix\s+grammar|grammar\s+fix(?:\s+only)?|grammar\s+only|only\s+grammar(?:\s+fix)?|"
    r"fix\s+(?:the\s+)?spelling|correct\s+(?:the\s+)?spelling|spelling\s+(?:fix|check|correction)(?:\s+only)?|"
    r"just\s+tighten|tighten\s+(?:this|it)|improve\s+clarity|keep\s+my\s+\w+\s+(?:tone|style|voice)|"
    r"keep\s+it\s+short(?:\s+and\s+natural)?|rewrite\s+(?:this|it|naturally|plainly|clearly|short)|"
    r"proofread|minimal\s+edit|correct\s+the\s+grammar|polish\s+this|make\s+(?:this|it)\s+(?:polite|formal|professional))\b",
    re.I,
)
_TRANSLATE_RE = re.compile(r"\b(?:translate|translation|anuvad|in\s+english\s+please|meaning\s+in\s+hindi)\b", re.I)
_SUMMARIZE_RE = re.compile(r"\b(?:summarize|summary|tl;dr|tldr|short\s+summary|brief\s+overview|short\s+me\s+smjhao|short\s+mein\s+batao)\b", re.I)
_CREATIVE_RE = re.compile(r"\b(?:write\s+a\s+(?:fictional\s+|short\s+)?(?:story|poem|dialogue|scene|tagline|essay|letter|email)|imagine\s+a|creative\s+writing|roleplay)\b", re.I)
_ADVICE_RE = re.compile(
    r"\b(?:what\s+should\s+i\s+(?:do|focus\s+on)|kya\s+karu|kya\s+karoon|how\s+(?:can|do)\s+i\s+(?:fix|prepare)|any\s+(?:advice|tips|suggestions)|good\s+plan\??|smart\s+move\??|should\s+i)\b",
    re.I,
)

_FOLLOWUP_RE = re.compile(
    r"\b(?:why\s+did\s+that|explain\s+the\s+(?:second|first|third|next|last)\s+point|make\s+that\s+simpler|"
    r"wahi\s+wala\s+example|pichli\s+baat\s+samjhao|what\s+about\s+the\s+other\s+option|"
    r"in\s+simple\s+(?:hinglish|hindi|english|words)|more\s+about\s+that|what\s+about\s+him|what\s+about\s+her|"
    r"what\s+did\s+he|what\s+did\s+she)\b|"
    r"^(?:can\s+you\s+)?(?:explain|elaborate|clarify|say|tell\s+me\s+more|give\s+an\s+example|simplify)\s+(?:that|this|it|more)\b",
    re.I,
)

_DEPTH_BRIEF_RE = re.compile(
    r"\b(?:in\s+one\s+line|one\s+line|briefly|short\s+mein|short\s+kar|tl;dr|tldr|concise|keep\s+it\s+short)\b",
    re.I,
)
_DEPTH_DETAIL_RE = re.compile(
    r"\b(?:in\s+detail|step\s+by\s+step|deep\s+dive|thoroughly|detail\s+mein|poora\s+explain|elaborate\s+fully)\b",
    re.I,
)

_AMBIGUOUS_SHORT_RE = re.compile(
    r"^(?:it|this|that|he|she)\s+(?:happened|broke|changed|ended)(?:\s+again)?[.!? ]*$|"
    r"^(?:can\s+you\s+)?make\s+it\s+better\??$|"
    r"^fix\s+this[.!? ]*$",
    re.I,
)


def _state_val(state: Any, key: str, default: Any = None) -> Any:
    if state is None:
        return default
    if isinstance(state, dict):
        return state.get(key, default)
    return getattr(state, key, default)


def _topic_is_book(topic: Any, active_doc_id: str | None) -> bool:
    if not topic:
        return False
    mode = _state_val(topic, "mode", "") or ""
    doc_id = _state_val(topic, "doc_id", "") or ""
    if doc_id and (not active_doc_id or doc_id == active_doc_id):
        return True
    return mode in ("book_question", "book_discuss", "book_followup")


def _last_turn_was_book(history: list[dict[str, Any]] | None) -> bool:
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


def _last_turn_was_emotional(history: list[dict[str, Any]] | None, current_topic: Any) -> bool:
    mode = _state_val(current_topic, "mode", "") or ""
    if mode in ("emotional_grief", "emotional_listen"):
        return True
    if not history:
        return False
    for msg in reversed(history[-3:]):
        if msg.get("mode") in ("emotional_grief", "emotional_listen"):
            return True
        if msg.get("role") == "user" and _EMOTIONAL_RE.search((msg.get("content") or "").lower()):
            return True
    return False


def _last_assistant_offered_options(history: list[dict[str, Any]] | None, prev_action: str | None) -> bool:
    if prev_action == "offered_options":
        return True
    if not history:
        return False
    for msg in reversed(history[-2:]):
        if msg.get("role") == "assistant":
            c = (msg.get("content") or "").lower()
            if "option 1" in c or "option 2" in c or " or " in c and ("?" in c or "choose" in c):
                return True
    return False


def _compute_response_depth(
    raw: str,
    primary_intent: PrimaryIntent,
    default_depth: ResponseDepth = ResponseDepth.NORMAL,
) -> ResponseDepth:
    low = raw.lower()
    if _DEPTH_BRIEF_RE.search(low):
        return ResponseDepth.BRIEF
    if _DEPTH_DETAIL_RE.search(low):
        return ResponseDepth.DETAILED
    if primary_intent in (
        PrimaryIntent.SOCIAL_GREETING,
        PrimaryIntent.SOCIAL_ACKNOWLEDGMENT,
        PrimaryIntent.GRATITUDE,
        PrimaryIntent.TASK_CANCELLATION,
    ):
        return ResponseDepth.BRIEF
    if _WHY_SHORT_RE.fullmatch(low.strip()) or "why did that" in low:
        return ResponseDepth.DETAILED
    return default_depth


def _derive_history_emotional_context(history: list[dict[str, Any]] | None) -> EmotionalContext | None:
    """Derive bounded temporary EmotionalContext from recent canonical history if DialogueState has none."""
    if not history:
        return None
    ctx: EmotionalContext | None = None
    for idx, msg in enumerate(history[-4:]):
        if msg.get("role") == "user" and msg.get("content"):
            ctx = analyze_emotional_context(
                msg["content"],
                previous_context=ctx,
                source_message_ref=f"hist:{idx}",
            )
    if ctx is not None and not ctx.is_expired():
        return ctx
    return None


def classify_intent(
    user_text: str,
    *,
    history: list[dict[str, Any]] | None = None,
    dialogue_state: Any = None,
    has_book: bool = False,
    book_hash: str | None = None,
) -> IntentDecision:
    """Context-sensitive pragmatic intent classification without extra LLM calls."""
    raw = (user_text or "").strip()
    prev_lang = _state_val(dialogue_state, "language", None)
    lang_ctx = analyze_language_context(raw, previous_language=prev_lang)
    prev_emo = _state_val(dialogue_state, "emotional_context", None)
    if prev_emo is None and history:
        prev_emo = _derive_history_emotional_context(history)
    emo_ctx = analyze_emotional_context(
        raw,
        previous_context=prev_emo,
        history=history,
    )
    dec = _classify_intent_core(
        user_text,
        history=history,
        dialogue_state=dialogue_state,
        has_book=has_book,
        book_hash=book_hash,
        lang=lang_ctx.response_language,
        explicit_lang=lang_ctx.explicit_requested_language,
        emo_ctx=emo_ctx,
    )
    social_dec = select_social_strategy(
        user_text,
        route_mode=dec.route_mode,
        primary_intent=dec.primary_intent.value,
        dialogue_act=dec.dialogue_act.value,
        response_depth=dec.response_depth.value,
        clarification_required=dec.clarification_required,
        emotional_context=emo_ctx,
        dialogue_state=dialogue_state,
        explicit_language=lang_ctx.explicit_requested_language,
    )
    eff_route_mode = dec.route_mode
    if social_dec.strategy == SocialResponseStrategy.RESPECTFUL_DISAGREEMENT and eff_route_mode == "casual":
        eff_route_mode = "general_knowledge"
    elif social_dec.is_external_draft and eff_route_mode in ("casual", "technical", "general_knowledge"):
        eff_route_mode = "creative_writing"
    return replace(
        dec,
        route_mode=eff_route_mode,
        language=lang_ctx.response_language,
        explicit_language=lang_ctx.explicit_requested_language,
        language_context=lang_ctx,
        emotional_context=emo_ctx,
        social_decision=social_dec,
    )


def _classify_intent_core(
    user_text: str,
    *,
    history: list[dict[str, Any]] | None = None,
    dialogue_state: Any = None,
    has_book: bool = False,
    book_hash: str | None = None,
    lang: str = "english",
    explicit_lang: str | None = None,
    emo_ctx: EmotionalContext | None = None,
) -> IntentDecision:
    """Core pragmatic intent classification."""
    raw = (user_text or "").strip()
    norm = normalize_for_routing(raw)
    low = raw.lower().strip()

    # Read authorized DialogueState fields safely
    active_doc_id = _state_val(dialogue_state, "active_doc_id", None) or book_hash
    current_topic = _state_val(dialogue_state, "current_topic", None)
    paused_topics = _state_val(dialogue_state, "paused_topics", ()) or ()
    active_task = _state_val(dialogue_state, "active_task", None)
    paused_tasks = _state_val(dialogue_state, "paused_tasks", ()) or ()
    pending_action = _state_val(dialogue_state, "pending_action", None)
    pending_question = _state_val(dialogue_state, "pending_question", None)
    pending_clarification = _state_val(dialogue_state, "pending_clarification", None)
    prev_action = _state_val(dialogue_state, "previous_assistant_action", None)
    answer_completion = _state_val(dialogue_state, "answer_completion", "IDLE")
    if isinstance(answer_completion, Enum):
        answer_completion = answer_completion.value

    has_book_context = bool(has_book and (_topic_is_book(current_topic, active_doc_id) or _last_turn_was_book(history)))
    is_emotional_ctx = _last_turn_was_emotional(history, current_topic)

    # 1. Pure Greeting ("Hi", "Namaste", "Kya haal hai")
    if _GREETING_RE.fullmatch(norm) or _GREETING_RE.fullmatch(low):
        return IntentDecision(
            primary_intent=PrimaryIntent.SOCIAL_GREETING,
            dialogue_act=DialogueAct.GREETING,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.97,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CONTINUE_TOPIC",
            reason="pure_social_greeting",
            preserve_context=True,
            route_mode="greeting",
            should_retrieve="none",
            is_short_social=True,
            language=lang,
            explicit_language=explicit_lang,
        )

    # 2. Pure Farewell
    if _FAREWELL_RE.fullmatch(norm) or _FAREWELL_RE.fullmatch(low):
        return IntentDecision(
            primary_intent=PrimaryIntent.SOCIAL_ACKNOWLEDGMENT,
            dialogue_act=DialogueAct.FAREWELL,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.97,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CONTINUE_TOPIC",
            reason="pure_farewell",
            preserve_context=True,
            route_mode="farewell",
            should_retrieve="none",
            is_short_social=True,
            language=lang,
            explicit_language=explicit_lang,
        )

    # 3. Pure Gratitude ("Thanks", "Shukriya")
    if _GRATITUDE_RE.fullmatch(norm) or _GRATITUDE_RE.fullmatch(low):
        return IntentDecision(
            primary_intent=PrimaryIntent.GRATITUDE,
            dialogue_act=DialogueAct.GRATITUDE,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.96,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CONTINUE_TOPIC",
            reason="pure_gratitude",
            preserve_context=True,
            route_mode="acknowledgment",
            should_retrieve="none",
            is_short_social=True,
            language=lang,
            explicit_language=explicit_lang,
        )

    # 4. Short Stop / Pause / Cancel ("Ruk", "Wait", "Rehne de", "Chhod ye", "Ek minute")
    if _CANCEL_STOP_RE.fullmatch(low) or _CANCEL_STOP_RE.fullmatch(norm):
        is_pause = bool(_PAUSE_HOLD_RE.fullmatch(low))
        if active_task is not None or pending_action is not None:
            return IntentDecision(
                primary_intent=PrimaryIntent.TASK_CANCELLATION,
                dialogue_act=DialogueAct.CANCELLATION,
                followup_dependent=True,
                antecedent="active_task" if active_task is not None else "pending_action",
                requested_action="pause" if is_pause else "cancel",
                retrieval_need=RetrievalNeed.NONE,
                response_depth=ResponseDepth.BRIEF,
                confidence=0.94,
                confidence_band=AmbiguityLevel.CLEAR,
                transition_recommendation="PAUSE_TASK" if is_pause else "CANCEL_TASK",
                authorization_requirement=AuthorizationLevel.NONE,
                reason="short_stop_or_cancel_active",
                preserve_context=True,
                route_mode="acknowledgment",
                should_retrieve="none",
                is_short_social=False,
                language=lang,
                explicit_language=explicit_lang,
            )
        if has_book_context and ("chhod" in low or "rehne" in low or "leave" in low):
            return IntentDecision(
                primary_intent=PrimaryIntent.TOPIC_SWITCH,
                secondary_intents=(PrimaryIntent.TASK_CANCELLATION,),
                dialogue_act=DialogueAct.CANCELLATION,
                followup_dependent=True,
                antecedent="current_topic",
                retrieval_need=RetrievalNeed.NONE,
                response_depth=ResponseDepth.BRIEF,
                confidence=0.91,
                confidence_band=AmbiguityLevel.CLEAR,
                transition_recommendation="SWITCH_TOPIC",
                reason="abandon_book_topic",
                preserve_context=True,
                route_mode="casual",
                should_retrieve="none",
                is_short_social=False,
                language=lang,
                explicit_language=explicit_lang,
            )
        return IntentDecision(
            primary_intent=PrimaryIntent.SOCIAL_ACKNOWLEDGMENT,
            secondary_intents=(PrimaryIntent.TASK_CANCELLATION,),
            dialogue_act=DialogueAct.CANCELLATION,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.90,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CONTINUE_TOPIC",
            reason="idle_stop_or_boundary",
            preserve_context=True,
            route_mode="acknowledgment",
            should_retrieve="none",
            is_short_social=True,
            language=lang,
            explicit_language=explicit_lang,
        )

    # 5. Short Affirmative ("Haan", "Okay", "Yes", "Sure", "Theek hai", "Achha")
    if _AFFIRM_SHORT_RE.fullmatch(low) or _AFFIRM_SHORT_RE.fullmatch(norm):
        # Case A: Specific scoped pending action -> TASK_CONFIRMATION
        if pending_action:
            is_consequential = any(k in str(pending_action).lower() for k in ("delete", "forget", "save", "write", "external", "send"))
            return IntentDecision(
                primary_intent=PrimaryIntent.TASK_CONFIRMATION,
                dialogue_act=DialogueAct.CONFIRMATION,
                followup_dependent=True,
                antecedent="pending_action",
                requested_action=str(pending_action),
                retrieval_need=RetrievalNeed.NONE,
                response_depth=ResponseDepth.NORMAL,
                confidence=0.92,
                confidence_band=AmbiguityLevel.CLEAR,
                transition_recommendation="ANSWER_CLARIFICATION",
                authorization_requirement=(
                    AuthorizationLevel.PENDING_SCOPED_CONFIRMATION
                    if is_consequential
                    else AuthorizationLevel.NONE
                ),
                reason="scoped_pending_action_confirmation",
                preserve_context=True,
                route_mode="casual",
                should_retrieve="none",
                is_short_social=False,
                language=lang,
                explicit_language=explicit_lang,
            )
        # Case B: Specific pending question / clarification -> CLARIFICATION_ANSWER
        if pending_question or pending_clarification:
            return IntentDecision(
                primary_intent=PrimaryIntent.TASK_CONFIRMATION,
                dialogue_act=DialogueAct.CLARIFICATION_ANSWER,
                followup_dependent=True,
                antecedent="pending_question",
                retrieval_need=RetrievalNeed.NONE,
                response_depth=ResponseDepth.NORMAL,
                confidence=0.89,
                confidence_band=AmbiguityLevel.CLEAR,
                transition_recommendation="ANSWER_CLARIFICATION",
                reason="affirm_pending_question",
                preserve_context=True,
                route_mode="casual",
                should_retrieve="none",
                is_short_social=False,
                language=lang,
                explicit_language=explicit_lang,
            )
        # Case C: Emotional venting context (no pending action) -> quiet acknowledgment, NO advice!
        if is_emotional_ctx:
            return IntentDecision(
                primary_intent=PrimaryIntent.SOCIAL_ACKNOWLEDGMENT,
                dialogue_act=DialogueAct.ACKNOWLEDGMENT,
                followup_dependent=True,
                antecedent="current_topic",
                retrieval_need=RetrievalNeed.NONE,
                response_depth=ResponseDepth.BRIEF,
                confidence=0.90,
                confidence_band=AmbiguityLevel.CLEAR,
                transition_recommendation="CONTINUE_TOPIC",
                authorization_requirement=AuthorizationLevel.NONE,
                reason="emotional_quiet_acknowledgment",
                preserve_context=True,
                route_mode="emotional_listen",
                should_retrieve="none",
                is_short_social=True,
                language=lang,
                explicit_language=explicit_lang,
            )
        # Case D: Unscoped acknowledgment (must NEVER authorize consequential actions!)
        return IntentDecision(
            primary_intent=PrimaryIntent.SOCIAL_ACKNOWLEDGMENT,
            dialogue_act=DialogueAct.ACKNOWLEDGMENT,
            followup_dependent=bool(current_topic or history),
            antecedent="current_topic" if current_topic else None,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.93,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CONTINUE_TOPIC",
            authorization_requirement=AuthorizationLevel.NONE,
            reason="unscoped_social_acknowledgment",
            preserve_context=True,
            route_mode="acknowledgment",
            should_retrieve="none",
            is_short_social=True,
            language=lang,
            explicit_language=explicit_lang,
        )

    # 6. Short Rejection ("No", "Nahi", "Abhi nahi")
    if _REJECT_SHORT_RE.fullmatch(low) or _REJECT_SHORT_RE.fullmatch(norm):
        if pending_action or pending_question or pending_clarification or active_task is not None:
            return IntentDecision(
                primary_intent=PrimaryIntent.TASK_CANCELLATION,
                dialogue_act=DialogueAct.REJECTION,
                followup_dependent=True,
                antecedent="pending_action" if pending_action else "pending_question",
                retrieval_need=RetrievalNeed.NONE,
                response_depth=ResponseDepth.BRIEF,
                confidence=0.93,
                confidence_band=AmbiguityLevel.CLEAR,
                transition_recommendation="CANCEL_TASK",
                authorization_requirement=AuthorizationLevel.NONE,
                reason="reject_pending_action_or_offer",
                preserve_context=True,
                route_mode="acknowledgment",
                should_retrieve="none",
                is_short_social=False,
                language=lang,
                explicit_language=explicit_lang,
            )
        return IntentDecision(
            primary_intent=PrimaryIntent.SOCIAL_ACKNOWLEDGMENT,
            dialogue_act=DialogueAct.REJECTION,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.88,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CONTINUE_TOPIC",
            reason="short_rejection_no_pending",
            preserve_context=True,
            route_mode="acknowledgment",
            should_retrieve="none",
            is_short_social=True,
            language=lang,
            explicit_language=explicit_lang,
        )

    # 7. Neutral short ack ("Hmm", "Samajh gaya", "Finally ho gaya")
    if _ACK_NEUTRAL_RE.fullmatch(low) or _ACK_NEUTRAL_RE.fullmatch(norm):
        mode = "emotional_listen" if is_emotional_ctx else "acknowledgment"
        return IntentDecision(
            primary_intent=PrimaryIntent.SOCIAL_ACKNOWLEDGMENT,
            secondary_intents=(PrimaryIntent.EMOTIONAL_DISCLOSURE,) if is_emotional_ctx else (),
            dialogue_act=DialogueAct.ACKNOWLEDGMENT,
            followup_dependent=bool(current_topic or active_task or history),
            antecedent="current_topic" if current_topic else None,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.90,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CONTINUE_TOPIC",
            reason="neutral_short_acknowledgment",
            preserve_context=True,
            route_mode=mode,
            should_retrieve="none",
            is_short_social=True,
            language=lang,
            explicit_language=explicit_lang,
        )

    # 8. Short "Nahi dusra" / "What about the other option?"
    if _OTHER_OPTION_RE.fullmatch(low) or _OTHER_OPTION_RE.fullmatch(norm):
        has_opts = _last_assistant_offered_options(history, prev_action)
        if has_opts or current_topic:
            return IntentDecision(
                primary_intent=PrimaryIntent.TASK_CORRECTION,
                dialogue_act=DialogueAct.CORRECTION,
                followup_dependent=True,
                antecedent="previous_assistant_action" if has_opts else "current_topic",
                retrieval_need=RetrievalNeed.OPTIONAL if has_book_context else RetrievalNeed.NONE,
                document_scope=active_doc_id if has_book_context else None,
                response_depth=ResponseDepth.NORMAL,
                clarification_required=False,
                confidence=0.88,
                confidence_band=AmbiguityLevel.CLEAR,
                transition_recommendation="CORRECT_STATE",
                reason="select_alternative_option",
                preserve_context=True,
                route_mode="book_followup" if has_book_context else "general_knowledge",
                should_retrieve="book_followup" if has_book_context else "none",
                language=lang,
                explicit_language=explicit_lang,
            )
        return IntentDecision(
            primary_intent=PrimaryIntent.AMBIGUOUS,
            dialogue_act=DialogueAct.AMBIGUOUS,
            clarification_required=True,
            clarification_question="Which alternative did you have in mind?",
            confidence=0.85,
            confidence_band=AmbiguityLevel.AMBIGUOUS,
            transition_recommendation="ASK_CLARIFICATION",
            reason="other_option_without_antecedent",
            route_mode="ambiguous",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 9. "Continue" / "Aur bata" / "Thoda aur" / "Ab bata"
    if _CONTINUE_SHORT_RE.fullmatch(low) or _CONTINUE_SHORT_RE.fullmatch(norm):
        if answer_completion == "INCOMPLETE" or active_task is not None:
            return IntentDecision(
                primary_intent=PrimaryIntent.CONTINUATION,
                dialogue_act=DialogueAct.CONTINUATION,
                followup_dependent=True,
                antecedent="incomplete_answer" if answer_completion == "INCOMPLETE" else "active_task",
                retrieval_need=RetrievalNeed.OPTIONAL if has_book_context else RetrievalNeed.NONE,
                document_scope=active_doc_id if has_book_context else None,
                response_depth=ResponseDepth.NORMAL,
                clarification_required=False,
                confidence=0.92,
                confidence_band=AmbiguityLevel.CLEAR,
                transition_recommendation="CONTINUE_TOPIC",
                reason="continue_incomplete_or_active_task",
                route_mode="book_followup" if has_book_context else "general_knowledge",
                should_retrieve="book_followup" if has_book_context else "none",
                language=lang,
                explicit_language=explicit_lang,
            )
        if paused_tasks:
            return IntentDecision(
                primary_intent=PrimaryIntent.CONTINUATION,
                dialogue_act=DialogueAct.RESUMPTION,
                followup_dependent=True,
                antecedent="paused_task",
                retrieval_need=RetrievalNeed.NONE,
                response_depth=ResponseDepth.NORMAL,
                clarification_required=False,
                confidence=0.90,
                confidence_band=AmbiguityLevel.CLEAR,
                transition_recommendation="RESUME_TASK",
                reason="continue_resumes_paused_task",
                route_mode="general_knowledge",
                should_retrieve="none",
                language=lang,
                explicit_language=explicit_lang,
            )
        if has_book_context and ("aur" in low or "thoda" in low):
            return IntentDecision(
                primary_intent=PrimaryIntent.CONTEXTUAL_FOLLOWUP,
                dialogue_act=DialogueAct.CONTINUATION,
                followup_dependent=True,
                antecedent="current_topic",
                retrieval_need=RetrievalNeed.OPTIONAL,
                document_scope=active_doc_id,
                response_depth=ResponseDepth.NORMAL,
                clarification_required=False,
                confidence=0.87,
                confidence_band=AmbiguityLevel.LIKELY,
                transition_recommendation="CONTINUE_TOPIC",
                reason="book_elaboration_followup",
                route_mode="book_followup",
                should_retrieve="book_followup",
                language=lang,
                explicit_language=explicit_lang,
            )
        if current_topic and ("aur" in low or "thoda" in low):
            return IntentDecision(
                primary_intent=PrimaryIntent.CONTEXTUAL_FOLLOWUP,
                dialogue_act=DialogueAct.CONTINUATION,
                followup_dependent=True,
                antecedent="current_topic",
                retrieval_need=RetrievalNeed.NONE,
                response_depth=ResponseDepth.NORMAL,
                clarification_required=False,
                confidence=0.86,
                confidence_band=AmbiguityLevel.LIKELY,
                transition_recommendation="CONTINUE_TOPIC",
                reason="nonbook_elaboration_followup",
                route_mode="emotional_listen" if is_emotional_ctx else "general_knowledge",
                should_retrieve="none",
                language=lang,
                explicit_language=explicit_lang,
            )
        # Completed or no antecedent -> ask concise clarification instead of hallucinating!
        return IntentDecision(
            primary_intent=PrimaryIntent.AMBIGUOUS,
            dialogue_act=DialogueAct.AMBIGUOUS,
            clarification_required=True,
            clarification_question="Nothing unfinished is left — what would you like to continue or explore next?",
            confidence=0.88,
            confidence_band=AmbiguityLevel.AMBIGUOUS,
            transition_recommendation="ASK_CLARIFICATION",
            reason="continue_without_unfinished_antecedent",
            route_mode="ambiguous",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 10. "Wahi" / "Wapas chalte hain" / "Pichli baat"
    if _RETURN_TOPIC_RE.fullmatch(low) or _RETURN_TOPIC_RE.fullmatch(norm):
        if paused_topics or paused_tasks:
            top = paused_topics[-1] if paused_topics else None
            is_b = _topic_is_book(top, active_doc_id)
            return IntentDecision(
                primary_intent=PrimaryIntent.TOPIC_SWITCH,
                dialogue_act=DialogueAct.RESUMPTION,
                followup_dependent=True,
                antecedent="paused_topic" if paused_topics else "paused_task",
                retrieval_need=RetrievalNeed.OPTIONAL if is_b else RetrievalNeed.NONE,
                document_scope=active_doc_id if is_b else None,
                response_depth=ResponseDepth.NORMAL,
                clarification_required=False,
                confidence=0.91,
                confidence_band=AmbiguityLevel.CLEAR,
                transition_recommendation="RESUME_TASK" if paused_tasks and not paused_topics else "CONTINUE_TOPIC",
                reason="resume_paused_topic_or_task",
                route_mode="book_followup" if is_b else "general_knowledge",
                should_retrieve="book_followup" if is_b else "none",
                language=lang,
                explicit_language=explicit_lang,
            )
        if current_topic or history:
            return IntentDecision(
                primary_intent=PrimaryIntent.CONTEXTUAL_FOLLOWUP,
                dialogue_act=DialogueAct.RESUMPTION,
                followup_dependent=True,
                antecedent="current_topic",
                retrieval_need=RetrievalNeed.OPTIONAL if has_book_context else RetrievalNeed.NONE,
                document_scope=active_doc_id if has_book_context else None,
                response_depth=ResponseDepth.NORMAL,
                confidence=0.84,
                confidence_band=AmbiguityLevel.LIKELY,
                transition_recommendation="CONTINUE_TOPIC",
                reason="resume_current_topic_reference",
                route_mode="book_followup" if has_book_context else "general_knowledge",
                should_retrieve="book_followup" if has_book_context else "none",
                language=lang,
                explicit_language=explicit_lang,
            )
        return IntentDecision(
            primary_intent=PrimaryIntent.AMBIGUOUS,
            dialogue_act=DialogueAct.AMBIGUOUS,
            clarification_required=True,
            clarification_question="Which previous topic did you mean?",
            confidence=0.88,
            confidence_band=AmbiguityLevel.AMBIGUOUS,
            transition_recommendation="ASK_CLARIFICATION",
            reason="return_topic_missing_antecedent",
            route_mode="ambiguous",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 11. "Kya hua?" (tool error vs fresh check-in)
    if _WHAT_HAPPENED_RE.fullmatch(low):
        if prev_action == "tool_timeout" or current_topic or history:
            return IntentDecision(
                primary_intent=PrimaryIntent.CONTEXTUAL_FOLLOWUP,
                dialogue_act=DialogueAct.QUESTION,
                followup_dependent=True,
                antecedent="previous_assistant_action" if prev_action else "current_topic",
                retrieval_need=RetrievalNeed.NONE,
                response_depth=ResponseDepth.NORMAL,
                confidence=0.88,
                confidence_band=AmbiguityLevel.CLEAR,
                transition_recommendation="CONTINUE_TOPIC",
                reason="kya_hua_contextual_followup",
                route_mode="general_knowledge",
                should_retrieve="none",
                language=lang,
                explicit_language=explicit_lang,
            )
        return IntentDecision(
            primary_intent=PrimaryIntent.SOCIAL_GREETING,
            dialogue_act=DialogueAct.GREETING,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.90,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CONTINUE_TOPIC",
            reason="kya_hua_fresh_checkin",
            route_mode="greeting",
            should_retrieve="none",
            is_short_social=True,
            language=lang,
            explicit_language=explicit_lang,
        )

    # 12. "Short kar" / "Tu samjha nahi" / "Pakka?"
    if _SHORT_KAR_RE.fullmatch(low):
        return IntentDecision(
            primary_intent=PrimaryIntent.TASK_CORRECTION,
            secondary_intents=(PrimaryIntent.WRITING_REQUEST,),
            dialogue_act=DialogueAct.CORRECTION,
            followup_dependent=True,
            antecedent="previous_assistant_action",
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.92,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CORRECT_STATE",
            reason="compress_previous_reply",
            route_mode="grammar_edit",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )
    if _NOT_UNDERSTOOD_RE.fullmatch(low):
        return IntentDecision(
            primary_intent=PrimaryIntent.TASK_CORRECTION,
            dialogue_act=DialogueAct.CORRECTION,
            followup_dependent=True,
            antecedent="active_task" if active_task else "current_topic",
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.NORMAL,
            confidence=0.90,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CORRECT_STATE",
            reason="user_correction_misunderstood",
            route_mode="emotional_listen" if is_emotional_ctx else "casual",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )
    if _CONFIRMED_CHECK_RE.fullmatch(low):
        return IntentDecision(
            primary_intent=PrimaryIntent.CONTEXTUAL_FOLLOWUP,
            dialogue_act=DialogueAct.QUESTION,
            followup_dependent=True,
            antecedent="current_topic" if current_topic else "previous_assistant_action",
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.88,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CONTINUE_TOPIC",
            reason="certainty_verification_check",
            route_mode="general_knowledge",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 13. Multi-intent greeting prefix ("Hi, explain chapter 3")
    secondary: list[PrimaryIntent] = []
    body = raw
    m_pref = _GREETING_PREFIX_RE.match(raw)
    if m_pref and len(m_pref.group(1).strip().split()) >= 2:
        secondary.append(PrimaryIntent.SOCIAL_GREETING)
        body = m_pref.group(1).strip()
    body_norm = normalize_for_routing(body)
    body_low = body.lower()

    # 14. Safety-sensitive crisis & personal grief (highest priority, attribution-gated!)
    if emo_ctx is not None and emo_ctx.safety_level == SafetyRiskLevel.CRISIS_IMMEDIATE:
        return IntentDecision(
            primary_intent=PrimaryIntent.EMOTIONAL_DISCLOSURE,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.DISCLOSURE,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.96,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="SWITCH_TOPIC" if has_book_context else "CONTINUE_TOPIC",
            reason="safety_sensitive_crisis_detected",
            route_mode="emotional_safety",
            should_retrieve="none",
            is_grief_sensitive=True,
            language=lang,
            explicit_language=explicit_lang,
        )

    if emo_ctx is not None and emo_ctx.is_grief_sensitive and emo_ctx.speaker_attribution == EmotionSpeakerAttribution.USER_PERSONAL:
        return IntentDecision(
            primary_intent=PrimaryIntent.EMOTIONAL_DISCLOSURE,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.DISCLOSURE,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.95,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="SWITCH_TOPIC" if has_book_context else "CONTINUE_TOPIC",
            reason="grief_continuity_window" if emo_ctx.inherited_from_history else "grief_safety_detected",
            route_mode="emotional_grief",
            should_retrieve="none",
            is_grief_sensitive=True,
            language=lang,
            explicit_language=explicit_lang,
        )

    # 15. Memory requests / probes ("tumhe yaad hai", "/forget ...", "forget my ...")
    if _MEMORY_PROBE_RE.search(body_low):
        return IntentDecision(
            primary_intent=PrimaryIntent.MEMORY_REQUEST,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.REQUEST,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.92,
            confidence_band=AmbiguityLevel.CLEAR,
            reason="memory_request_or_probe",
            route_mode="memory_command",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 16. Emotional disclosures, mixed/masked/sarcasm/third-party, & bounded emotional continuity (no RAG)
    _non_personal_attr = (
        emo_ctx is not None
        and emo_ctx.speaker_attribution in (
            EmotionSpeakerAttribution.FICTIONAL,
            EmotionSpeakerAttribution.QUOTED,
            EmotionSpeakerAttribution.TRANSLATION_OR_SAMPLE,
            EmotionSpeakerAttribution.HYPOTHETICAL,
        )
    )
    if not _non_personal_attr and (
        _EMOTIONAL_RE.search(body_norm)
        or _EMOTIONAL_RE.search(body_low)
        or (
            emo_ctx is not None
            and emo_ctx.context_valid
            and not emo_ctx.explicit_move_on
            and emo_ctx.speaker_attribution in (EmotionSpeakerAttribution.USER_PERSONAL, EmotionSpeakerAttribution.THIRD_PARTY)
            and emo_ctx.response_strategy != ResponseStrategy.CELEBRATION
        )
    ):
        sec = list(secondary)
        seq: tuple[str, ...] = ()
        if _BOOK_DEFER_RE.search(body_low):
            sec.append(PrimaryIntent.TOPIC_SWITCH)
            seq = ("listen_emotionally", "defer_book")
        has_advice_req = bool(
            (emo_ctx is not None and emo_ctx.advice_requested)
            or (_ADVICE_RE.search(body_norm) and "no advice" not in body_norm)
        )
        return IntentDecision(
            primary_intent=PrimaryIntent.EMOTIONAL_DISCLOSURE,
            secondary_intents=tuple(sec),
            dialogue_act=DialogueAct.DISCLOSURE,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.NORMAL if has_advice_req else ResponseDepth.BRIEF,
            confidence=0.90,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="PAUSE_TASK" if seq else "CONTINUE_TOPIC",
            reason="emotional_continuity_followup" if (emo_ctx and emo_ctx.inherited_from_history) else "emotional_disclosure_no_rag",
            route_mode="advice" if has_advice_req else "emotional_listen",
            should_retrieve="none",
            is_grief_sensitive=bool(emo_ctx and emo_ctx.is_grief_sensitive),
            language=lang,
            explicit_language=explicit_lang,
            secondary_sequence=seq,
        )

    # 17. Mixed-intent cancel + topic switch ("Rehne de, ab kuch aur baat karte hain.")
    if re.match(r"^(?:rehne\s+de|rehne\s+do|chhod\s+ye|leave\s+it|never\s+mind)[,\s]+.+", body_low):
        return IntentDecision(
            primary_intent=PrimaryIntent.TASK_CANCELLATION,
            secondary_intents=tuple(secondary) + (PrimaryIntent.TOPIC_SWITCH,),
            dialogue_act=DialogueAct.CANCELLATION,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.90,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="SWITCH_TOPIC",
            reason="mixed_cancel_and_topic_switch",
            route_mode="casual",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
            secondary_sequence=("cancel_current", "switch_topic"),
        )

    # 17b. Mixed-intent continuation ("Haan wahi example continue karo.")
    if re.search(r"\b(?:continue\s+karo|continue\s+that|haan\s+wahi\b)", body_low) and (history or current_topic or active_task):
        return IntentDecision(
            primary_intent=PrimaryIntent.CONTINUATION,
            secondary_intents=tuple(secondary) + (PrimaryIntent.CONTEXTUAL_FOLLOWUP,),
            dialogue_act=DialogueAct.CONTINUATION,
            followup_dependent=True,
            antecedent="current_topic" if current_topic else "active_task",
            retrieval_need=RetrievalNeed.OPTIONAL if has_book_context else RetrievalNeed.NONE,
            document_scope=active_doc_id if has_book_context else None,
            response_depth=ResponseDepth.NORMAL,
            confidence=0.89,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CONTINUE_TOPIC",
            reason="mixed_confirmation_continuation",
            route_mode="book_followup" if has_book_context else "general_knowledge",
            should_retrieve="book_followup" if has_book_context else "none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 17c. Mixed-intent sequence ("Pehle ye explain karo, phir book pe wapas aayenge")
    if _BOOK_DEFER_RE.search(body_low) or ("pehle" in body_low and "phir" in body_low and "book" in body_low):
        return IntentDecision(
            primary_intent=PrimaryIntent.GENERAL_QUESTION,
            secondary_intents=tuple(secondary) + (PrimaryIntent.TOPIC_SWITCH,),
            dialogue_act=DialogueAct.QUESTION,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=_compute_response_depth(body, PrimaryIntent.GENERAL_QUESTION),
            confidence=0.88,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="SWITCH_TOPIC",
            reason="mixed_sequence_defer_book_until_later",
            route_mode="general_knowledge",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
            secondary_sequence=("answer_current", "return_to_book_later"),
        )

    # 18. Personal goals ("I want to write my first book", "I am thinking about my future")
    if _PERSONAL_GOAL_RE.search(body_low):
        is_write = "write" in body_low
        intent = PrimaryIntent.WRITING_REQUEST if is_write else PrimaryIntent.GENERAL_QUESTION
        return IntentDecision(
            primary_intent=intent,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.DISCLOSURE,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.NORMAL,
            confidence=0.89,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="SWITCH_TOPIC" if has_book_context else "CONTINUE_TOPIC",
            reason="personal_goal_offtopic_from_pdf",
            route_mode="creative_writing" if is_write else "casual",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 19. Pure math expression (even with PDF open)
    if _MATH_OR_TOOL_RE.fullmatch(body_low):
        return IntentDecision(
            primary_intent=PrimaryIntent.TOOL_REQUEST,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.QUESTION,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.BRIEF,
            confidence=0.96,
            confidence_band=AmbiguityLevel.CLEAR,
            reason="deterministic_math_request",
            route_mode="general_knowledge",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 20. Ambiguous short opener with no context
    if not history and not current_topic and not active_task and (_AMBIGUOUS_SHORT_RE.fullmatch(body_low) or _AMBIGUOUS_SHORT_RE.fullmatch(body_norm)):
        return IntentDecision(
            primary_intent=PrimaryIntent.AMBIGUOUS,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.AMBIGUOUS,
            clarification_required=True,
            clarification_question="Could you share a bit more context about what you're referring to?",
            confidence=0.90,
            confidence_band=AmbiguityLevel.AMBIGUOUS,
            transition_recommendation="ASK_CLARIFICATION",
            reason="ambiguous_short_no_context",
            route_mode="ambiguous",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 20b. Contradictory instructions (DAY5-CLMB-003, quoted text ignored)
    contra = detect_contradictory_constraints(body)
    if contra.has_contradiction:
        return IntentDecision(
            primary_intent=PrimaryIntent.AMBIGUOUS,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.AMBIGUOUS,
            clarification_required=True,
            clarification_question=contra.clarification_question,
            confidence=0.92,
            confidence_band=AmbiguityLevel.AMBIGUOUS,
            transition_recommendation="ASK_CLARIFICATION",
            reason=f"contradictory_constraints:{','.join(contra.conflict_types)}",
            route_mode="ambiguous",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 21. Explicit book reference ("chapter 3", "this book", "dusra chapter", Devanagari kitab)
    explicit_book = bool(has_book and _BOOK_EXPLICIT_RE.search(body_low))
    if _GRAMMAR_EDIT_RE.search(body_norm) and not explicit_book:
        return IntentDecision(
            primary_intent=PrimaryIntent.WRITING_REQUEST,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.REQUEST,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=_compute_response_depth(body, PrimaryIntent.WRITING_REQUEST),
            confidence=0.92,
            confidence_band=AmbiguityLevel.CLEAR,
            reason="grammar_edit_request",
            route_mode="grammar_edit",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )
    if _TRANSLATE_RE.search(body_norm) and not explicit_book:
        return IntentDecision(
            primary_intent=PrimaryIntent.WRITING_REQUEST,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.REQUEST,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.NORMAL,
            confidence=0.90,
            confidence_band=AmbiguityLevel.CLEAR,
            reason="translation_request",
            route_mode="translation",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )

    if explicit_book:
        is_corr = bool(re.match(r"^(?:nahi|no|instead)[,\s]+", body_low))
        return IntentDecision(
            primary_intent=PrimaryIntent.TASK_CORRECTION if is_corr else PrimaryIntent.DOCUMENT_QUESTION,
            secondary_intents=(PrimaryIntent.DOCUMENT_QUESTION,) if is_corr else tuple(secondary),
            dialogue_act=DialogueAct.CORRECTION if is_corr else DialogueAct.QUESTION,
            retrieval_need=RetrievalNeed.REQUIRED,
            document_scope=active_doc_id,
            response_depth=_compute_response_depth(body, PrimaryIntent.DOCUMENT_QUESTION),
            confidence=0.94,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="CORRECT_STATE" if is_corr else "CONTINUE_TOPIC",
            reason="explicit_document_reference",
            route_mode="book_question",
            should_retrieve="book_explicit",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 22. Contextual follow-ups ("Why did that happen?", "Wahi wala example do.", "Explain the second point")
    if _FOLLOWUP_RE.search(body_norm) or _FOLLOWUP_RE.search(body_low) or _WHY_SHORT_RE.fullmatch(body_low) or (explicit_lang and len(body_norm.split()) <= 8 and (history or current_topic)):
        if not history and not current_topic and not active_task and not previous_has_content(history):
            return IntentDecision(
                primary_intent=PrimaryIntent.AMBIGUOUS,
                secondary_intents=tuple(secondary),
                dialogue_act=DialogueAct.AMBIGUOUS,
                clarification_required=True,
                clarification_question="Which earlier point or example are you referring to?",
                confidence=0.86,
                confidence_band=AmbiguityLevel.AMBIGUOUS,
                transition_recommendation="ASK_CLARIFICATION",
                reason="followup_missing_antecedent",
                route_mode="ambiguous",
                should_retrieve="none",
                language=lang,
                explicit_language=explicit_lang,
            )
        # If user asks "make that simpler", no new retrieval is needed!
        needs_ret = has_book_context and ("simpler" not in body_low) and ("shorter" not in body_low)
        return IntentDecision(
            primary_intent=PrimaryIntent.CONTEXTUAL_FOLLOWUP,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.QUESTION,
            followup_dependent=True,
            antecedent="current_topic" if current_topic else "previous_assistant_action",
            retrieval_need=RetrievalNeed.OPTIONAL if needs_ret else RetrievalNeed.NONE,
            document_scope=active_doc_id if needs_ret else None,
            response_depth=_compute_response_depth(body, PrimaryIntent.CONTEXTUAL_FOLLOWUP),
            confidence=0.86,
            confidence_band=AmbiguityLevel.LIKELY,
            transition_recommendation="CONTINUE_TOPIC",
            reason="contextual_book_followup" if needs_ret else "contextual_nonbook_followup",
            route_mode="book_followup" if needs_ret else "general_knowledge",
            should_retrieve="book_followup" if needs_ret else "none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 23. Clearly off-topic technical / everyday queries (bypass RAG even when PDF open)
    if _OFFTOPIC_TECH_RE.search(body_norm) or _IMPLICIT_TECH_PROBLEM_RE.search(body_norm):
        if _ADVICE_RE.search(body_norm):
            return IntentDecision(
                primary_intent=PrimaryIntent.GENERAL_QUESTION,
                secondary_intents=tuple(secondary),
                dialogue_act=DialogueAct.QUESTION,
                retrieval_need=RetrievalNeed.NONE,
                response_depth=ResponseDepth.NORMAL,
                confidence=0.86,
                confidence_band=AmbiguityLevel.CLEAR,
                transition_recommendation="SWITCH_TOPIC" if has_book_context else "CONTINUE_TOPIC",
                reason="offtopic_advice_request",
                route_mode="advice",
                should_retrieve="none",
                language=lang,
                explicit_language=explicit_lang,
            )
        is_tech = bool(re.search(r"\b(python|javascript|typescript|java|rust|golang|docker|kubernetes|k8s|sql|postgres|redis|react|linux|git|http|api|json|yaml|cpu|gpu|ram|algorithm|compile|transformer|transformers|neural|function)\b", body_norm))
        is_q_or_cmd = "?" in body or bool(re.match(r"^(?:what|who|where|when|why|how|explain|define|tell|write|fix|debug|compare)\b", body_norm))
        is_tech_problem = bool(_IMPLICIT_TECH_PROBLEM_RE.search(body_norm))
        is_tech_req = (is_tech and (is_q_or_cmd or is_tech_problem)) or is_tech_problem
        return IntentDecision(
            primary_intent=PrimaryIntent.GENERAL_QUESTION if (is_q_or_cmd or is_tech_problem) else PrimaryIntent.SOCIAL_ACKNOWLEDGMENT,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.QUESTION if is_q_or_cmd else DialogueAct.ASSERTION,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=_compute_response_depth(body, PrimaryIntent.GENERAL_QUESTION),
            confidence=0.91,
            confidence_band=AmbiguityLevel.CLEAR,
            transition_recommendation="SWITCH_TOPIC" if has_book_context else "CONTINUE_TOPIC",
            reason="offtopic_general_or_technical",
            route_mode="technical" if is_tech_req else ("general_knowledge" if is_q_or_cmd else "casual"),
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 24. Creative writing / summarization / advice
    if _CREATIVE_RE.search(body_norm):
        return IntentDecision(
            primary_intent=PrimaryIntent.WRITING_REQUEST,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.REQUEST,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=_compute_response_depth(body, PrimaryIntent.WRITING_REQUEST),
            confidence=0.88,
            confidence_band=AmbiguityLevel.CLEAR,
            reason="creative_writing_request",
            route_mode="creative_writing",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )
    if _SUMMARIZE_RE.search(body_norm):
        return IntentDecision(
            primary_intent=PrimaryIntent.DOCUMENT_QUESTION if has_book_context else PrimaryIntent.WRITING_REQUEST,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.REQUEST,
            retrieval_need=RetrievalNeed.OPTIONAL if has_book_context else RetrievalNeed.NONE,
            document_scope=active_doc_id if has_book_context else None,
            response_depth=_compute_response_depth(body, PrimaryIntent.WRITING_REQUEST),
            confidence=0.82,
            confidence_band=AmbiguityLevel.LIKELY,
            reason="summarization_request",
            route_mode="book_question" if has_book_context else "summarization",
            should_retrieve="book_followup" if has_book_context else "none",
            language=lang,
            explicit_language=explicit_lang,
        )
    if _ADVICE_RE.search(body_norm):
        return IntentDecision(
            primary_intent=PrimaryIntent.GENERAL_QUESTION,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.QUESTION,
            retrieval_need=RetrievalNeed.NONE,
            response_depth=ResponseDepth.NORMAL,
            confidence=0.82,
            confidence_band=AmbiguityLevel.LIKELY,
            reason="advice_request",
            route_mode="advice",
            should_retrieve="none",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 25. Book-entity cues ONLY when explicit book entity terms appear (NOT greedy catch-all!)
    if has_book and re.search(r"\b(character|protagonist|ending|plot|theme|quote|author|chapter|novel|story)\b", body_norm):
        return IntentDecision(
            primary_intent=PrimaryIntent.DOCUMENT_QUESTION,
            secondary_intents=tuple(secondary),
            dialogue_act=DialogueAct.QUESTION,
            retrieval_need=RetrievalNeed.OPTIONAL,
            document_scope=active_doc_id,
            response_depth=_compute_response_depth(body, PrimaryIntent.DOCUMENT_QUESTION),
            confidence=0.72,
            confidence_band=AmbiguityLevel.LIKELY,
            reason="possible_book_entity_gated_by_score",
            route_mode="book_discuss",
            should_retrieve="book_maybe",
            language=lang,
            explicit_language=explicit_lang,
        )

    # 26. Default general question or casual turn (NO forced book retrieval!)
    is_question = "?" in raw or bool(re.match(r"^(?:what|who|where|when|why|how|is|are|can|does|explain|define|tell)\b", body_norm))
    p_intent = PrimaryIntent.GENERAL_QUESTION if is_question else PrimaryIntent.SOCIAL_ACKNOWLEDGMENT
    return IntentDecision(
        primary_intent=p_intent,
        secondary_intents=tuple(secondary),
        dialogue_act=DialogueAct.QUESTION if is_question else DialogueAct.ASSERTION,
        retrieval_need=RetrievalNeed.NONE,
        response_depth=_compute_response_depth(body, p_intent, ResponseDepth.NORMAL),
        confidence=0.75,
        confidence_band=AmbiguityLevel.LIKELY,
        reason="default_general_or_casual",
        route_mode="general_knowledge" if is_question else "casual",
        should_retrieve="none",
        language=lang,
        explicit_language=explicit_lang,
    )


def previous_has_content(history: list[dict[str, Any]] | None) -> bool:
    return bool(history and any((m.get("content") or "").strip() for m in history))


# ---------------------------------------------------------------------------
# Day 5 Phase 03 — 3-Way Clarification, Contradiction Detection & Repair
# (DAY5-CLMB-001..005, zero extra LLM calls, quoted-text safe)
# ---------------------------------------------------------------------------


class ClarificationAction(str, Enum):
    DIRECT_ANSWER = "DIRECT_ANSWER"
    ANSWER_WITH_STATED_ASSUMPTION = "ANSWER_WITH_STATED_ASSUMPTION"
    ASK_FOCUSED_CLARIFICATION = "ASK_FOCUSED_CLARIFICATION"


@dataclass(frozen=True)
class ContradictionCheckResult:
    has_contradiction: bool
    conflict_types: tuple[str, ...] = ()
    clarification_question: str | None = None


_QUOTED_SPAN_RE = re.compile(r"```[\s\S]*?```|`[^`]*`|\"[^\"]*\"|'[^']*'|“[^”]*”")

_LEN_SHORT_RE = re.compile(
    r"\b(?:in\s+one\s+line|one[- ]line(?:r)?|in\s+one\s+sentence|1\s+sentence|"
    r"under\s+(?:10|15|20|25|30)\s+words|(?:10|15|20)[- ]word|max\s+(?:10|15|20|25)\s+words)\b",
    re.I,
)
_LEN_LONG_RE = re.compile(
    r"\b(?:detailed\s+essay|comprehensive\s+guide|in\s+great\s+detail|full\s+step[- ]by[- ]step|"
    r"(?:400|500|600|800|1000|1500|2000)[- ]?word|long\s+essay|exhaustive\s+explanation)\b",
    re.I,
)
_FMT_BULLETS_ONLY_RE = re.compile(r"\b(?:bullet\s+points?\s+only|only\s+bullets?|bullets?\s+only)\b", re.I)
_FMT_NO_BULLETS_RE = re.compile(r"\b(?:no\s+bullet\s+points?|no\s+bullets?|without\s+bullets?|prose\s+only|paragraphs?\s+only)\b", re.I)
_TONE_FORMAL_RE = re.compile(r"\b(?:strictly\s+formal|very\s+formal|formal\s+corporate)\b", re.I)
_TONE_CASUAL_RE = re.compile(r"\b(?:casual\s+slang|very\s+casual|street\s+slang|super\s+informal)\b", re.I)
_EDIT_NO_CHANGE_RE = re.compile(r"\b(?:don'?t\s+change\s+any\s+words?|keep\s+every\s+word\s+exact(?:ly)?|exact\s+copy\s+only)\b", re.I)
_EDIT_REWRITE_ALL_RE = re.compile(r"\b(?:rewrite\s+completely|completely\s+rewrite|paraphrase\s+everything|reword\s+everything)\b", re.I)

_POLYSEMOUS_DEFAULT_TERMS = {
    "apple": "Apple Inc. (the technology company)",
    "java": "the Java programming language",
    "python": "the Python programming language",
    "bank": "a financial bank",
    "spring": "the Spring season",
    "rust": "the Rust programming language",
}

_STRATEGY_REJECTION_RE = re.compile(
    r"\b(?:i\s+didn'?t\s+mean\s+that|not\s+what\s+i\s+asked|that'?s\s+not\s+what\s+i\s+meant|"
    r"stop\s+giving\s+me\s+advice|don'?t\s+motivate\s+me|no\s+motivational|"
    r"that'?s\s+not\s+my\s+problem|you\s+misunderstood|wrong\s+take|"
    r"maine\s+ye\s+nahi\s+pucha|galat\s+samjhe|mera\s+matlab\s+ye\s+nahi\s+tha|"
    r"no[,\s]+i\s+meant)\b",
    re.I,
)


def _strip_quoted_text(text: str) -> str:
    """Remove quoted/fenced spans so quoted examples do not trigger instruction checks."""
    return _QUOTED_SPAN_RE.sub(" ", text or "")


def detect_contradictory_constraints(text: str) -> ContradictionCheckResult:
    """Detect mutually exclusive instructions inside a single turn (ignoring quoted text)."""
    cleaned = _strip_quoted_text(text)
    conflicts: list[str] = []
    if _LEN_SHORT_RE.search(cleaned) and _LEN_LONG_RE.search(cleaned):
        conflicts.append("length_conflict")
    if _FMT_BULLETS_ONLY_RE.search(cleaned) and _FMT_NO_BULLETS_RE.search(cleaned):
        conflicts.append("format_conflict")
    if _TONE_FORMAL_RE.search(cleaned) and _TONE_CASUAL_RE.search(cleaned):
        conflicts.append("tone_conflict")
    if _EDIT_NO_CHANGE_RE.search(cleaned) and _EDIT_REWRITE_ALL_RE.search(cleaned):
        conflicts.append("edit_scope_conflict")
    if not conflicts:
        return ContradictionCheckResult(has_contradiction=False)
    labels = {
        "length_conflict": "brief length or full detail",
        "format_conflict": "bullet points or prose paragraphs",
        "tone_conflict": "a formal or casual tone",
        "edit_scope_conflict": "keeping exact words or rewriting completely",
    }
    first = labels[conflicts[0]]
    return ContradictionCheckResult(
        has_contradiction=True,
        conflict_types=tuple(conflicts),
        clarification_question=f"Your instructions conflict — would you prefer {first}?",
    )


def detect_strategy_rejection(text: str) -> bool:
    """Return True when the user rejects a prior interpretation or response strategy."""
    return bool(_STRATEGY_REJECTION_RE.search(_strip_quoted_text(text)))


def evaluate_clarification_decision(
    text: str,
    *,
    history: list[dict[str, Any]] | None = None,
    has_book: bool = False,
    intent_decision: IntentDecision | None = None,
) -> tuple[ClarificationAction, str | None]:
    """Classify a turn into the CLAMBER 3-way decision (zero LLM calls).

    Returns `(action, note_or_question)` where:
    - `ASK_FOCUSED_CLARIFICATION` -> single targeted question for consequential ambiguity
    - `ANSWER_WITH_STATED_ASSUMPTION` -> harmless polysemy; state default assumption clearly
    - `DIRECT_ANSWER` -> unambiguous or context-resolved; do not over-clarify
    """
    dec = intent_decision or classify_intent(text, history=history, has_book=has_book)
    if dec.clarification_required:
        return (ClarificationAction.ASK_FOCUSED_CLARIFICATION, dec.clarification_question)

    cleaned = _strip_quoted_text(text).lower().strip()
    words = re.findall(r"[a-z]+", cleaned)
    # Harmless lexical polysemy on short standalone prompts without disambiguating history
    if not history and len(words) <= 6:
        for term, default_sense in _POLYSEMOUS_DEFAULT_TERMS.items():
            if term in words and not any(
                cue in cleaned for cue in ("fruit", "tree", "drink", "coffee", "island", "river", "season", "metal", "corrosion", "programming", "code", "language", "framework", "iphone", "mac")
            ):
                return (
                    ClarificationAction.ANSWER_WITH_STATED_ASSUMPTION,
                    f"Assuming you mean {default_sense}.",
                )
    return (ClarificationAction.DIRECT_ANSWER, None)
