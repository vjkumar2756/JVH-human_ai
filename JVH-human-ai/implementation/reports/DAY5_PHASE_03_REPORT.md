# Day 5 Phase 03 Report — Intelligent Clarification & Conversational Repair

**Date:** `2027-01-01`  
**Contract:** [JVH_DAY5_MASTER_EXECUTION_CONTRACT.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/JVH_DAY5_MASTER_EXECUTION_CONTRACT.md)  
**Linked Gaps:** `DAY5-CLMB-001`..`DAY5-CLMB-005` (closed `DAY5-CLMB-003` — the only `NOT_IMPLEMENTED` Day 5 gap)  
**Status:** `IMPLEMENTED_VERIFIED` *(stopped for independent review before D5-04)*

---

## 1. What Was Implemented (Zero Extra LLM Calls, Reusing `jvh/intent.py`)

Extended [jvh/intent.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/intent.py) directly (no duplicate module):

1. **Contradictory-Constraint Detection (`DAY5-CLMB-003`):**
   - Added `ContradictionCheckResult` and `detect_contradictory_constraints(text)` covering `length_conflict`, `format_conflict`, `tone_conflict`, and `edit_scope_conflict`.
   - Strips quoted/fenced spans (`"..."`, `'...'`, `` `...` ``) before matching so quoted adversarial examples never trigger false positives.
   - Wired directly into `classify_intent()` (step `20b`), returning `route_mode="ambiguous"` with a **single focused clarifying question** (`?` count = `1`).
2. **3-Way CLAMBER Clarification Decision (`DAY5-CLMB-001/002/005`):**
   - Added `ClarificationAction` (`DIRECT_ANSWER`, `ANSWER_WITH_STATED_ASSUMPTION`, `ASK_FOCUSED_CLARIFICATION`) and `evaluate_clarification_decision()`.
   - Distinguishes harmless lexical polysemy (`apple`, `java`, `python`, `bank`, `spring`, `rust` on short standalone turns) → `ANSWER_WITH_STATED_ASSUMPTION`, consequential ambiguity / contradictions → `ASK_FOCUSED_CLARIFICATION`, and unambiguous or context-resolved turns → `DIRECT_ANSWER` (zero over-clarification).
3. **Strategy-Rejection & Repair Signal:**
   - Added `detect_strategy_rejection(text)` covering EN + Hinglish rejections (*"I didn't mean that"*, *"stop giving me advice"*, *"don't motivate me"*, *"maine ye nahi pucha"*, *"galat samjhe"*), also quoted-text safe.
4. **Bug Fixed During Verification:**
   - Updated `_OTHER_OPTION_RE` in [jvh/intent.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/intent.py#L228-L231) to match `"tell me about the other option"` (previously only `"what about the other option"` matched, causing `"Tell me about the other option."` without history to return `DIRECT_ANSWER`).

## 2. 36-Scenario Evaluation Results (`[EXP]`, Deterministic, 0 LLM Calls)

Test file: [tests/test_day5_phase03_clarification.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/tests/test_day5_phase03_clarification.py).

| Category | Scenarios | Result | Metric |
|---|---:|---|---|
| Contradictory instructions (`CLMB-003`) | 6 | **6/6 PASS** | `100%` detected, `1` focused question |
| Quoted contradictions (adversarial negative) | 4 | **4/4 PASS** | `0%` false-positive trigger |
| Unambiguous & context-resolved (`DIRECT_ANSWER`) | 10 | **10/10 PASS** | `0%` unnecessary clarification |
| Harmless polysemy (`ANSWER_WITH_STATED_ASSUMPTION`) | 6 | **6/6 PASS** | `100%` default assumption stated |
| Consequential ambiguity (`ASK_FOCUSED_CLARIFICATION`) | 5 | **5/5 PASS** | `100%` single targeted question |
| Strategy rejection & repair (EN + Hinglish + neg) | 10 | **10/10 PASS** | `100%` recall, `0%` quoted FP |
| **Total** | **41** *(exceeds ≥35 target)* | **41/41 PASS** | **`0.007 s`**, `0` extra LLM calls |

## 3. Full Regression Verification (`[EXP]`)

- `tests/test_day5_phase03_clarification.py`: **`6/6 OK` (`41` sub-cases) in `0.007 s`**
- `compileall`: **PASS**
- Complete `.venv` test suite: **`418/418 OK` in `6.704 s`, `0` `ResourceWarning`s** (zero privacy, deletion, streaming, or background-job regressions)

## 4. Changed File Inventory & Rollback

- [jvh/intent.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/intent.py) (`_OTHER_OPTION_RE`, step `20b`, `ClarificationAction`, `ContradictionCheckResult`, `detect_contradictory_constraints`, `detect_strategy_rejection`, `evaluate_clarification_decision`)
- [tests/test_day5_phase03_clarification.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/tests/test_day5_phase03_clarification.py)
- **Rollback:** Revert those 2 files.

## 5. Remaining Limitations & Independent Review

- `evaluate_clarification_decision()` and `detect_strategy_rejection()` are deterministic pure-Python helpers; subtle implicit semantic contradictions require model-assisted evaluation (`D5-13`).
- Live `qwen3:14b` phrasing quality for `ANSWER_WITH_STATED_ASSUMPTION` and human ratings remain `UNGRADED` (`D5-13`).
- **Independent review:** Verify `418/418` tests pass, quoted adversarial cases do not trigger, zero extra LLM calls, and approve before proceeding to `D5-04`.
