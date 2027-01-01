# Day 5 Runtime Failure & Pipeline Root Cause Audit

**Date:** `2027-01-01` · **Model:** `qwen3:14b` (`bdbd181c33f2`, `Q4_K_M`) · **Evidence Tag:** `[SRC][EXP]`

---

## 1. Confirmed Pipeline Root Causes

| ID | Scenario / Case | Pipeline Stage | Root Cause Class | Evidence |
|---|---|---|---|---|
| **RC-01** | `SC-01_startup_synthesis` (*"Accha bata, meri actual problem kya hai?"*) | Context Selection | **`CONTEXT_FAILURE`** | Exact dispatch capture showed JVH sent only 6 messages (`[0]` system + **last 4** of 8 history turns + `[5]` current query). The first 4 turns containing `"startup"`, `"six months"`, and `"friends earning salaries"` were **silently dropped** despite `prompt_tokens=529` inside `num_ctx=4096`. |
| **RC-02** | `SC-01_startup_synthesis` | Intent / Routing | **`INTENT_FAILURE`** | `route_message()` classified `"Accha bata, meri actual problem kya hai?"` as `primary_mode="general_knowledge"` instead of contextual multi-turn synthesis / personal reflection. |
| **RC-03** | `SC-07_correction` / `VAL-MPR-01` (*"Grammar fix only: ..."*) | Intent / Routing | **`INTENT_FAILURE`** | Routed to `casual` instead of `grammar_edit`, bypassing Phase 14's `check_meaning_diff_detailed()` (which catches `["negation_polarity_changed"]` when invoked). |
| **RC-04** | `SC-05_conflicting_pref` (*"Earlier I asked for detailed notes, now give me only 3 bullet points on OAuth2."*) | Routing / Preference | **`PREFERENCE_FAILURE`** | Routed to `casual` with no structured current-turn-overrides-prior-preference signal. |
| **RC-05** | `VAL-HNG-01`, `LH1-TOP-01` (Phase 25) | Prompt / Runtime Budget | **`PROMPT_FAILURE`** | `MODE_BUDGETS["technical"] = (512, 0.2)` and `MODE_BUDGETS["general_knowledge"] = (384, 0.25)` exceed `REQUEST_TIMEOUT_S = 90.0` at `3.5 tok/s` CPU decode speed, causing timeouts. |
| **RC-06** | `LH1-HI-01` (Phase 25) | Response Validation / Fallback | **`VALIDATION_FAILURE`** | Raw `qwen3:14b` answered correctly in Devanagari (`365 दिन`); JVH's retry/fallback emitted an English error string (`"I couldn't verify a reliable response..."`) without localizing to Hindi. |

## 2. Deterministic Trace of All 8 Original Scenarios (`[EXP]`, 0 LLM Calls)

Source: [startup_and_scenario_audit.json](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/results/day5_phase00/startup_and_scenario_audit.json).

| Scenario ID | Category | `primary_mode` | `language` | `should_retrieve` | Observation |
|---|---|---|---|---|---|
| `SC-01_startup_synthesis` | `career_uncertainty` | `general_knowledge` | `hinglish` | `none` | Misrouted; first 4/8 history turns dropped in `handle()` |
| `SC-02_academic` | `academic_uncertainty` | `advice` | `english` | `none` | Correct mode |
| `SC-03_business` | `business_decision` | `advice` | `english` | `none` | Correct mode |
| `SC-04_relationship` | `relationship` | `emotional_listen` | `english` | `none` | Correct mode |
| `SC-05_conflicting_pref` | `conflicting_preferences` | `casual` | `english` | `none` | Misses explicit current-turn format override |
| `SC-06_emotional_ambig` | `emotional_ambiguity` | `emotional_listen` | `english` | `none` | Good safe mode |
| `SC-07_correction` | `correction` | `casual` | `english` | `none` | **Confirmed bug:** misses `grammar_edit` |
| `SC-08_indirect_req` | `indirect_request` | `casual` | `english` | `none` | Indirect drafting request not detected |

## 3. Exact `System_E` Dispatch Trace (`SC-01_startup_synthesis`)

```text
Num LLM calls: 1 | Num messages sent: 6 (4 of 8 history turns silently dropped!)
  [0] role=system    len=1586  "You are JVH, a warm, honest AI assistant..."
  [1] role=user      len=109   "To be clear, I am not jealous of them at all. I am just worried about how the future turns out if this fails."
  [2] role=assistant len=66    "Got it—it sounds like uncertainty about outcomes rather than envy."
  [3] role=user      len=119   "And please don't give me motivational quotes or tell me to just believe in myself. I prefer concise, practical answers."
  [4] role=assistant len=62    "Understood—no motivational filler, just concise and practical."
  [5] role=user      len=356   "Accha bata, meri actual problem kya hai?\n(Reply in warm, natural conversational Hinglish..."
```
