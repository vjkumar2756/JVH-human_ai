# JVH Human AI — Day 6: Adaptive Verification Agent & Advanced Human Understanding Gap Analysis

> **Document Type:** Research, Architecture & Prioritization Report *(strictly read-only — zero source code, prompts, configs, datasets, or model weights modified)*  
> **Date:** `2027-01-01`  
> **Repository Baseline:** `main` @ `760b666` (post-PR #7, Phases 00–25 & Day 5 Phases `D5-00`–`D5-15`)  
> **Active Runtime Model (Default):** `qwen3:14b` (`bdbd181c33f2`, `Q4_K_M`, `9.3 GB`, `num_ctx=4096`, `think=False`, `timeout=180s`)  
> **Opt-In Fast Model (Host-Constrained):** `jvh-35b-2bit:latest` (`6a9fa8f055bf`, `IQ2_XXS`, `10 GB`, MoE A3B — fast but tight RAM/swap on `15.3 GiB` CPU host; raw mode OOM-crashed at `71 MB` free in Step 01)  
> **Note on File Creation:** `day-6_adaptive_verification_agent.md` did not previously exist in this repository. Section 0 provides the compact **Adaptive Verification & Response Refinement (Critic Agent) Foundation**, followed immediately by the consolidated section **"Advanced Human Understanding and Adaptive Intelligence"** with all 19 required subsections.

**Evidence Tags:**
- `[SOURCE]` Direct repository source-code inspection.
- `[OBSERVED]` Measured evaluation/runtime output already recorded in repo artifacts.
- `[RESEARCH]` Published primary research paper, benchmark, or documentation.
- `[HYPOTHESIS]` Unverified assumption requiring controlled runtime testing.
- `[RECOMMENDATION]` Proposed engineering action (not yet implemented).
- `[BLOCKED]` Missing environment, data, or runtime evidence.

---

## 0. Adaptive Verification & Response Refinement Agent Foundation

Why a **conditional, bounded Adaptive Critic Agent** matters — and what it must **never** do:

- **What `[RESEARCH]` proves:**
  - **Huang et al. (2024, arXiv:2310.01798)** showed that unaided *intrinsic* self-correction ("check your answer and fix it") fails on reasoning tasks and frequently flips **correct** answers into **incorrect** ones.
  - **Dhuliawala et al. (2023, CoVe, arXiv:2309.11495)** showed that self-verification succeeds only when **decoupled and proceduralized** (draft → plan independent verification questions → execute separately → revise).
  - **Gou et al. (2024, CRITIC, ICLR 2024, arXiv:2305.11738)** showed that verification improves markedly when grounded in **external tools or deterministic checks** rather than pure LLM introspection.
- **What `[OBSERVED]` in JVH confirms:**
  - In Step 01 (`verification/step_01/STEP_01_VERIFICATION_REPORT.md`), **every** tested model (`qwen3:14b` raw, `qwen3:14b` JVH, and `jvh-35b-2bit:latest` JVH) flipped the double negation in `WRT-02` (`"did not NOT see him"` → `"did not see him"`). Deterministic `check_meaning_diff()` / `check_meaning_diff_detailed()` is non-negotiable regardless of model size.
  - In `DAY5_PHASE_15_INDEPENDENT_REVIEW.md`, `D5-REV-02` showed an overly broad deterministic guard (`_USER_NO_MOTIVATION_RE`) caused a **false positive** on quoted text (`"Explain the phrase 'don't motivate me'"`), and `D5-REV-03` showed a Hindi draft validator false positive replaced a **correct** `365 दिन` answer with a fallback (`LH1-HI-01`).
- **Core Critic Agent Rules for JVH:**
  1. **Zero extra LLM call** on ordinary turns (greetings, casual chat, acknowledgments, simple tool math/date).
  2. **Deterministic-first gates** (`validators.py`: polarity/negation diff, forged `[Page N]` stripper, AI-bio/false-reassurance guard, emotional/social policy, script check, echo/repetition check).
  3. **Conditional LLM critic call (max `1` extra call, NO recursion)** only when a deterministic trigger fires OR when a high-stakes claim/citation/premise lacks verified evidence.
  4. **Never downgrade a verified answer:** Compare critic output against deterministic invariants before releasing; fall back to the original draft if the critic introduces new violations or unsupported claims.

| Critic Capability | Current JVH Coverage | Where It Lives | Status |
|---|---|---|---|
| Input analysis & intent routing | `jvh/router.py`, `jvh/intent.py` | Input Understanding | `[SOURCE]` Wired |
| False-premise / contradiction check | `detect_contradictory_constraints` (`CLMB-003`) | Input Understanding | `[SOURCE]` Wired in `classify_intent` |
| Polarity / meaning preservation | `check_meaning_diff_detailed()` (`jvh/validators.py`) | Deterministic Critic | `[SOURCE]` **Partially wired** (`0` direct hits in `pipeline.py`) |
| Citation ID & forged-page guard | `jvh/doc_rag.py`, `jvh/validators.py` | Deterministic Critic | `[SOURCE]` Unit-verified; live `data/books/*` blocked (`IND-05`) |
| Claim decomposition & attribution | `classify_claim_speaker()` (`jvh/doc_rag.py`) | Critic / RAG | `[SOURCE]` **Library-only** (`0` hits in `pipeline.py`) |
| Emotional & social calibration | `validate_emotional_and_safety()`, `validate_social_policy()` | Deterministic Critic | `[SOURCE]` Wired (2 hits each in `pipeline.py`); `D5-REV-02` quoted-span bug |
| Memory & role verification | `jvh/memory.py`, `jvh/memory_gate.py` | Memory Gate | `[SOURCE]` Wired; `query=` missing in `format_memory_prompt_block()` (`D5-REV-01`) |
| Confidence / assumption tracking | Scattered (`episodic.py`, `validators.py`) | Gap (`DAY6-ASSUMPTION-001`) | `[SOURCE]` **Not unified** |
| Conditional 1-call LLM critic | `MAX_GROUNDING_RETRIES=1`, `MAX_VALIDATOR_RETRIES=1` | Refinement | `[SOURCE]` Bounded retry exists; no decoupled CoVe question plan |
| Human feedback capture loop | `datasets/reviewed/` (`0` approved rows) | Offline Learning | `[OBSERVED]` `BLOCKED_DATA` |

---

# Advanced Human Understanding and Adaptive Intelligence

## 1. Executive Summary

This report audits **12 proposed advanced intelligence capabilities** against JVH Human AI's actual codebase (`main` @ `760b666`), **162 original Day 4 features** (`FEAT-001`..`FEAT-162`), **79 Day 5 research gaps** (`DAY5-*`), **35 additional Day 5 capabilities** (`day-5_imrovment.md` §60.1), and the **Adaptive Verification (Critic) Agent** design.

**Headline Finding `[SOURCE][OBSERVED]`:** JVH does **not** need 12 new independent AI engines. On a CPU-only `15.3–16 GiB` host running `qwen3:14b` (`~3.5 tok/s`) or opt-in `jvh-35b-2bit:latest` (`~15.4 tok/s` with tight swap), architectural sprawl degrades both latency and reliability.

- **2 ideas are already duplicates / covered** (`IDEA 06` Personal Communication DNA overlaps `memory.py`/`writing.py`/`PREF-001..008`; `IDEA 09` Future Consequence Awareness overlaps `DAY5-ELE-009` + `IDEA 04`).
- **4 ideas are enhancements to existing components** (`IDEA 01` Hidden Intent, `IDEA 04` Counterfactual Thinking [deferred prompt mode], `IDEA 07` Cognitive Load, `IDEA 10` Curiosity-Driven Conversation).
- **1 idea is implemented as a library helper but disconnected from `pipeline.py`** (`IDEA 05` Conversation Friction Intelligence — `detect_strategy_rejection()` has `0` call sites in `jvh/pipeline.py`).
- **5 ideas contain genuinely new, non-duplicate architectural gaps** (`IDEA 02` Understanding Gap Detection, `IDEA 03` User Knowledge Mapping, `IDEA 08` Assumption Tracking, `IDEA 11` Decision Memory, `IDEA 12` Learning From Mistakes pipeline).

**Top 3 Highest-Leverage Priorities (Zero Fine-Tuning, Zero New Databases):**
1. **`DAY6-ASSUMPTION-001` (`94/100`, P0):** Unified lightweight claim/evidence/assumption schema across Memory, RAG, and Critic.
2. **`DAY6-FEEDBACK-001` (`94/100`, P0):** Offline consent-gated mistake → regression → human-review pipeline (directly unlocks the `#1` startup bottleneck: `0` human-approved training rows).
3. **`DAY6-FRICTION-001` (`92/100`, P0):** Wire `detect_strategy_rejection()` + cross-turn repetition/dissatisfaction recovery into `jvh/pipeline.py`.

---

## 2. Existing Capability Coverage Summary

### 2.1 Verified Repository Inventories `[SOURCE]`

| Inventory | Source File | Total | Reconciled Breakdown |
|---|---|---:|---|
| **Original Day 4 Features** (`FEAT-001`..`FEAT-162`) | `eval/results/phase25/feature_coverage_matrix.json` & `DAY5_FEATURE_RECONCILIATION_MATRIX.md` | **162** | `142` `VERIFIED_COMPLETE` (`87.7%`), `8` `NOT_IMPLEMENTED` (`4.9%`), `7` `IMPLEMENTED_NOT_FULLY_VERIFIED` (`4.3%`), `2` `PARTIALLY_IMPLEMENTED` (`1.2%`), `2` `BLOCKED_BY_ENVIRONMENT` (`1.2%`), `1` `SUPERSEDED_WITH_EQUIVALENT_EVIDENCE` (`0.6%`) |
| **Day 5 Research Gaps** (`DAY5-*`) | `implementation/reports/DAY5_FEATURE_RECONCILIATION_MATRIX.md` | **79** | `39` `PARTIAL` (`49.4%`), `20` `IMPLEMENTED_VERIFIED` (`25.3%`), `10` `EVALUATION_ONLY` (`12.7%`), `7` `IMPLEMENTED_UNVERIFIED` (`8.9%`), `1` `NOT_IMPLEMENTED` (`1.3%`), `1` `TRAINING_DEPENDENT` (`1.3%`), `1` `BLOCKED_DATA` (`1.3%`) |
| **35 Additional Capabilities** | `day-5_imrovment.md` §60.1 | **35** | `21` Duplicate/Tracked, `10` Partial/Orphaned/Verify, `2` Genuine Minor New (`#21` Response Necessity, `#27` Friction Detection), `2` Do Not Implement / Out of Scope (`#26` Active Humour, `#20` Hinglish Gen FT) |
| **Active `jvh/` Package** | `jvh/*.py` (`28` modules, excl. `jvh/evaluation/`) | **28** | Largest: `pipeline.py` (`4,222` lines), `memory.py` (`3,633`), `background.py` (`2,462`), `episodic.py` (`2,322`), `memory_retrieval.py` (`1,916`), `memory_gate.py` (`1,729`), `doc_rag.py` (`1,717`), `intent.py` (`1,659`), `dialogue_state.py` (`1,620`), `writing.py` (`1,406`) |
| **Tests & Live Status** | `pytest` / `unittest` (2027-01-01 audit) | **468** | `454/455` `tests/` + `13/13` `test_profile_memory.py` (`test_phase24_optimization.py` passes `7/7` standalone; `1` GC-order `ResourceWarning` leak observed in full discovery) |

### 2.2 Confirmed Library-Only / Disconnected Helpers (`D5-REV-01` Verified `[SOURCE]`)

Symbol scan of `jvh/pipeline.py` (`4,222` lines) confirmed `0` call-site references to:
- `evaluate_clarification_decision`
- `detect_strategy_rejection`
- `detect_contradictory_constraints` *(wired inside `jvh/intent.py:classify_intent`, not directly in `pipeline.py`)*
- `detect_repetitive_opener`
- `has_excessive_casual_headings`
- `RevisionProvenance` / `TextOrigin`
- `filter_entity_consistent_hits`
- `classify_claim_speaker`
- `check_meaning_diff_detailed`
- `query=` argument in `format_memory_prompt_block()` (`2` hits for function, `0` for `query=`)
- Zero pipeline references to `DecisionRecord`, `decision_memory`, `knowledge_map`, `cognitive_load`, `counterfactual`, `curiosity`, `assumption`, or `feedback`.

### 2.3 Remaining Historical Evaluation & Data Blockers `[OBSERVED][BLOCKED]`
- `datasets/reviewed/` holds **`0`** human-approved, license-cleared, consent-cleared training rows (`0/82` cleared).
- `eval/results/phase25/human_eval_packet.json` (`27` blinded pairs) remains **`UNGRADED`**.
- `IND-05`: Cached real books (`data/books/*`) use legacy pre-manifest indexes and fail closed with `IncompatibleIndexError: missing_version_manifest` until user authorizes re-indexing.
- `416` of the proposed `510`-prompt Day 5 suite remain unauthored.

---

## 3. Compact 12-Idea Comparison Matrix

| # | Proposed Idea | Novelty Classification | Impl. Status | Existing Links (`FEAT` / `DAY5` / Code) | Belongs In | Accepted Gap ID | Priority |
|---:|---|---|---|---|---|---|---|
| **01** | Hidden Intent Understanding | `EXISTING_FEATURE_ENHANCEMENT` | `PARTIALLY_IMPLEMENTED` | `FEAT-006/010/011`, `DAY5-CLMB-001..008`, `RC-02/04`, `jvh/intent.py` | Input Understanding | *(enhance `DAY5-CLMB-002/006`)* | P1 |
| **02** | Understanding Gap Detection | `GENUINELY_NEW` | `NOT_IMPLEMENTED` | `DAY5-ESC-012`, `DAY5-COMBINED-007`, `intent.py:detect_strategy_rejection` | State + Strategy | **`DAY6-UNDERSTANDING-001`** | **P1** |
| **03** | User Knowledge Mapping | `GENUINELY_NEW` | `NOT_IMPLEMENTED` | `FEAT-078` (register), `jvh/memory.py` | SQLite Memory (`memory.db`) | **`DAY6-KNOWLEDGE-001`** | **P2** |
| **04** | Counterfactual Thinking Engine | `DEFERRED` / `EXISTING_FEATURE_ENHANCEMENT` | `NOT_IMPLEMENTED` | `DAY5-ELE-009` (options & trade-offs), `behaviour_spec.py` (`reversible`) | Prompt Strategy (decision turns only) | *(none — no separate engine)* | P3 |
| **05** | Conversation Friction Intelligence | `EXISTING_FEATURE_ENHANCEMENT` | `IMPLEMENTED_BUT_NOT_CONNECTED` | Day 5 `#27`, `DAY5-COMBINED-007`, `DAY5-MC-002`, `detect_strategy_rejection` | State + Refinement | **`DAY6-FRICTION-001`** | **P0** |
| **06** | Personal Communication DNA | `DUPLICATE` / `EXISTING_FEATURE_ENHANCEMENT` | `PARTIALLY_IMPLEMENTED` | `FEAT-063/065/070..078`, `DAY5-PREF-001..008`, `jvh/writing.py`, `jvh/memory.py` | SQLite Memory (`memory.db`) | **`DAY6-PREF-001`** *(unify + `D5-REV-01`)* | **P1** |
| **07** | Cognitive Load Awareness | `EXISTING_FEATURE_ENHANCEMENT` | `PARTIALLY_IMPLEMENTED` | `FEAT-001/025/138`, `jvh/config.py:MODE_BUDGETS`, `jvh/context_budget.py`, `RC-05` | Strategy + Budget | **`DAY6-COGLOAD-001`** | **P1** |
| **08** | Assumption Tracking Engine | `GENUINELY_NEW` | `PARTIALLY_IMPLEMENTED` | `FEAT-097/104/114`, `DAY5-ELE-006`, `DAY5-LQ-004`, `doc_rag.py:classify_claim_speaker` | Shared Schema + Critic | **`DAY6-ASSUMPTION-001`** | **P0** |
| **09** | Future Consequence Awareness | `DUPLICATE` / `DEFERRED` | `NOT_IMPLEMENTED` | `DAY5-ELE-009`, `IDEA 04` | Prompt Strategy (merged w/ `IDEA 04`) | *(excluded — duplicate of `04`/`ELE-009`)* | P3 |
| **10** | Curiosity-Driven Conversation | `EXISTING_FEATURE_ENHANCEMENT` | `PARTIALLY_IMPLEMENTED` | `FEAT-005`, `DAY5-ESC-011`, `DAY5-CA-001..006`, `jvh/writing.py` | Prompt Strategy (`coauthor`/`writing`) | *(enhance `DAY5-CA-004/006`)* | P2 |
| **11** | Decision Memory | `GENUINELY_NEW` | `NOT_IMPLEMENTED` | `jvh/memory.py` (generic rationale only; no ADR/decision record) | SQLite Memory (`memory.db`) | **`DAY6-DECISION-001`** | **P1** |
| **12** | Learning From Mistakes Engine | `GENUINELY_NEW` | `BLOCKED_DATA` | `FEAT-149/162`, `DAY5-ESC-015`, `DAY5-WB-005`, `datasets/reviewed/` (`0` rows) | Offline Eval & Training | **`DAY6-FEEDBACK-001`** | **P0** |

**Exact Tally (12 Proposed Ideas):**
- `GENUINELY_NEW`: **5** (`02, 03, 08, 11, 12`)
- `EXISTING_FEATURE_ENHANCEMENT`: **4** (`01, 05 [IMPLEMENTED_BUT_NOT_CONNECTED], 07, 10`)
- `DUPLICATE` (merged / no new engine): **2** (`06` unified via `DAY6-PREF-001`; `09` merged into `04`/`DAY5-ELE-009`)
- `DEFERRED` (no standalone engine): **1** (`04`)

---

## 4. Genuinely New Relevant Gaps

### `DAY6-ASSUMPTION-001` — Unified Claim, Evidence & Assumption Tracking
- **Related IDs:** `FEAT-097/104/114`, `DAY5-ELE-006`, `DAY5-LQ-004`, `jvh/doc_rag.py:classify_claim_speaker`
- **Research Source:** `[RESEARCH]` Song et al. (2024, *VeriScore*, arXiv:2406.19276), Min et al. (2023, *FActScore*, arXiv:2305.14251), Dhuliawala et al. (2023, *CoVe*, arXiv:2309.11495).
- **Priority:** **`P0`** | **Weighted Score:** `94 / 100`
- **Implementation Status:** `PARTIALLY_IMPLEMENTED` (no unified claim/epistemic-status schema connects Memory, RAG, and Critic).
- **Existing JVH Behaviour `[SOURCE]`:** Epistemic checks are fragmented (`episodic.py` mentions `epistemic`, `doc_rag.py` has library-only `classify_claim_speaker`, `validators.py` checks digits/polarity/citations separately). No shared typed tag separates *verified external facts*, *user statements*, *confirmed profile facts*, *AI assumptions*, *hypotheticals*, *unknowns*, and *corrected/superseded claims*.
- **Expected Behaviour:** Every material claim entering memory, RAG output, or Critic verification carries an explicit `epistemic_type`, `source_ref`, and `confidence_band`. Unverified AI assumptions can **never** be persisted into `memory.db` as confirmed user facts.
- **Actual Evidence `[OBSERVED]`:** Historically the AI turned its own suggestion (`"You like English"`, `"processing grief"`) into user facts (`DAY_3_IMPROVEMENT_JOURNEY.md`); in Step 01, `WRT-02` flipped polarity across all 3 model configs; in `JVH_RAG_SOURCE_TRACE_REPORT.md`, No-RAG hallucinated `12/14` (`85.7%`).
- **Evidence Confidence:** **High** (direct `[SOURCE]` + `[OBSERVED]`).
- **Root Cause:** Missing shared epistemic envelope across `contracts.py`, `memory_gate.py`, `doc_rag.py`, and `validators.py`.
- **Practical Impact:** Prevents hallucinations, false memories, and confident speculation disguised as fact.
- **Recommended Solution:** Add a lightweight `ClaimRecord` dataclass in `jvh/contracts.py` (no new DB/service). Stamp every retrieved chunk, memory hit, and user correction with `epistemic_type`. Wire `classify_claim_speaker()` into RAG/Critic checks.
- **Alternative Solution:** Post-hoc LLM claim extraction on every turn (rejected: `+1`–`2` extra CPU LLM calls per turn, unacceptable at `3.5 tok/s`).
- **Existing Modules to Extend:** `jvh/contracts.py`, `jvh/memory_gate.py`, `jvh/doc_rag.py`, `jvh/validators.py`, `jvh/pipeline.py`.
- **Training Data Required:** Optional later (`claim-attribution` pairs); **fine-tuning NOT required**.
- **Example:**
  - *User:* "Should I drop Python for Go? My friend said Go is always faster."
  - *Undesirable:* "Since you're leaving Python and Go is always faster, rewrite your backend now." *(promotes friend's claim & assumption to fact)*
  - *Preferred:* "Your friend noted Go's speed — that holds for many CPU/concurrency workloads, though Python still wins for ML/data libraries. Are you switching your current project or exploring Go alongside it?"
- **Overhead / Extra LLM Calls:** `0` extra LLM calls on normal turns; deterministic Python tagging (`<1 ms`).
- **Privacy Implications:** Reduces accidental inference/storage of unconfirmed sensitive traits.
- **Regression Risks:** Over-tagging casual chat with robotic disclaimers (*mitigation:* use `ClaimRecord` internally; surface uncertainty naturally only when material).
- **Acceptance Criteria:** `0%` AI-assumption-to-confirmed-memory leaks in regression tests; `100%` provenance attachment on RAG & memory facts.
- **Phase:** Day 6 Phase A (P0).

---

### `DAY6-FEEDBACK-001` — Offline Learning From Mistakes & Feedback Pipeline
- **Related IDs:** `FEAT-149/162`, `DAY5-ESC-015`, `DAY5-WB-005`, `datasets/reviewed/`
- **Research Source:** `[RESEARCH]` Rafailov et al. (2023, *DPO*, arXiv:2305.18290), Lightman et al. (2023, *Process Supervision*, arXiv:2305.20050).
- **Priority:** **`P0`** | **Weighted Score:** `94 / 100`
- **Implementation Status:** `BLOCKED_DATA` (`0/82` cleared rows, `0` approved rows in `datasets/reviewed/`).
- **Existing JVH Behaviour `[SOURCE][OBSERVED]`:** `training_consent` exists only as a field in `jvh/writing.py`, and `validate_dataset.py` gates licensing, but there is **no** in-app feedback-event capture schema (`thumbs_down`, user correction, rejected draft, root-cause class, preferred rewrite) feeding offline regression tests and human review queues.
- **Expected Behaviour:** Opt-in, offline-only feedback pipeline capturing `(session_redacted, user_msg, bad_response, failure_type, user_correction, consent_flag, license_flag)` into a quarantine queue — **never** auto-updating weights and **never** treating raw user feedback as unquestioned truth.
- **Actual Evidence `[OBSERVED]`:** `FINE_TUNING_READINESS_REPORT.md` & `JVH_DAY5_FINE_TUNING_READINESS.md` both block training strictly because `approved_rows = 0`.
- **Root Cause:** No structured loop converting real JVH mistakes into human-reviewed regression tests + SFT/DPO pairs.
- **Recommended Solution:** Define a `FeedbackEvent` JSONL schema (separate `diagnostic_consent` vs `training_consent`), add a local CLI/UI export command, route approved errors to **both** `datasets/eval/dev_v1.jsonl` (regression check) and `datasets/reviewed/` (future SFT/DPO), with SHA-256 leak checking against `locked_heldout_v1.jsonl`.
- **Alternative Solution:** Online weight updates / RLHF from live chat (rejected: catastrophic forgetting, poisoning risk, privacy violation, impossible on CPU-only `15.3 GiB` RAM).
- **Existing Modules to Extend:** `jvh/contracts.py`, `datasets/documentation/validate_dataset.py`, `app.py` (optional opt-in thumbs/correction button), `training/`.
- **Fine-Tuning Necessary?** **No** to build the pipeline; **prerequisite** before any future fine-tuning.
- **Overhead / Extra LLM Calls:** `0` runtime overhead on normal turns.
- **Privacy Implications:** High if mishandled — enforce opt-in consent, PII scrubbing, hard delete propagation, and zero auto-collection.
- **Acceptance Criteria:** End-to-end synthetic test: user correction → quarantined `FeedbackEvent` → PII check → zero leakage into `locked_heldout_v1.jsonl` → approved regression test case generated.
- **Phase:** Day 6 Phase A (P0).

---

### `DAY6-UNDERSTANDING-001` — Understanding Gap Detection & Explanation-Strategy Switching
- **Related IDs:** `DAY5-ESC-012`, `DAY5-COMBINED-007`, `jvh/intent.py:detect_strategy_rejection`
- **Research Source:** `[RESEARCH]` Clark & Brennan (1991, *Grounding in Communication*), Corbett & Anderson (1995, *Bayesian Knowledge Tracing*), Higashinaka et al. (2016, *DBDC*).
- **Priority:** **`P1`** | **Weighted Score:** `81 / 100`
- **Implementation Status:** `NOT_IMPLEMENTED` (no `last_explanation_strategy` state in `dialogue_state.py`).
- **Existing JVH Behaviour `[SOURCE]`:** When a user says `"still didn't get it"` or `"explain differently"`, JVH has no record of *which* explanation style just failed (`definition`, `step_by_step`, `analogy`, `code_example`, `dry_run`, `visual_ascii`), so the model frequently **re-paraphrases the same failed explanation**.
- **Expected Behaviour:** Track `explanation_history` per active topic inside `DialogueState` (session-only). When confusion or rejection repeats, explicitly instruct generation to **ban the failed strategy** and switch to a complementary mode (e.g., `definition` → `concrete_example` or `dry_run`).
- **Root Cause:** Missing session-scoped `explanation_strategy` field in `jvh/dialogue_state.py`.
- **Example:**
  - *Turn 1:* "What is RRF?" → JVH gives math formula (`definition`).
  - *Turn 2:* "I still don't get it."
  - *Undesirable:* Slightly reworded math formula.
  - *Preferred:* Concrete 2-list toy example (`doc A` ranked #1 in BM25, #4 in dense → combined score) with zero formula jargon.
- **Existing Modules to Extend:** `jvh/dialogue_state.py`, `jvh/prompts.py`, `jvh/pipeline.py`.
- **Overhead / Extra LLM Calls:** `0` extra calls (`<1 ms` state update + 1-line prompt hint).
- **Fine-Tuning Necessary?** **No.**
- **Acceptance Criteria:** On a 10-turn confusion test set, `≥80%` strategy-switch rate after explicit confusion and `≤10%` paraphrased-definition repeat rate.
- **Phase:** Day 6 Phase B (P1).

---

### `DAY6-DECISION-001` — Consent-Based Decision Memory
- **Related IDs:** `FEAT-041/044/051`, `DAY5-PREF-004`
- **Research Source:** `[RESEARCH]` Architectural Decision Records (ADR pattern) + Clark & Brennan (1991) common-ground tracking.
- **Priority:** **`P1`** | **Weighted Score:** `72 / 100`
- **Implementation Status:** `NOT_IMPLEMENTED` (`0` hits for `DecisionRecord` / `decision_memory` / `rejected_alternative` in `jvh/`).
- **Existing JVH Behaviour `[SOURCE]`:** `jvh/memory.py` stores facts and preferences, not structured decisions (`decision`, `rationale`, `alternatives_rejected`, `constraints_at_time`, `reconsider_if`, `status: active|superseded`). When a user revisits a decision weeks later, they have to re-explain *why* an alternative was rejected.
- **Expected Behaviour:** Opt-in, user-inspectable `decisions` table inside the **existing** `data/memory.db` (zero new database), scoped by `(user_id, profile_id, project_id)` with full deletion/supersede guarantees. Outdated decisions **never** override explicit current-turn instructions.
- **Recommended Solution:** Extend `jvh/memory.py` schema with `decisions` table + existing `MemoryStore` isolation/consent/deletion hooks.
- **Overhead / Extra LLM Calls:** `0` extra calls; retrieve only when query matches active project/decision keywords (`max 2` compact lines in context).
- **Privacy Implications:** Same strict consent, export, hard-delete, and zero-plaintext-audit guarantees as `memory.db`.
- **Acceptance Criteria:** `100%` isolation & hard-delete parity with `test_phase07_privacy_deletion.py`; `0` stale decisions overriding current-turn requests.
- **Phase:** Day 6 Phase C (P1).

---

### `DAY6-KNOWLEDGE-001` — Consent-Based User Knowledge Mapping
- **Related IDs:** `FEAT-078` (register), `jvh/memory.py`
- **Research Source:** `[RESEARCH]` Corbett & Anderson (1995, *BKT*), Piech et al. (2015, *Deep Knowledge Tracing*, NeurIPS 2015).
- **Priority:** **`P2`** | **Weighted Score:** `65 / 100`
- **Implementation Status:** `NOT_IMPLEMENTED`.
- **Existing JVH Behaviour `[SOURCE]`:** No structured per-domain level (`beginner | intermediate | advanced | unknown`). Register adaptation is turn-local only.
- **Recommended Solution:** Add a lightweight opt-in `domain_knowledge` key family inside existing `memory.db` (e.g., `python: intermediate`, `kubernetes: beginner`), updated **only** from explicit user statements or confirmed corrections — **never** by guessing intelligence from typos or casual phrasing!
- **Privacy / Safety Note:** Never infer IQ, education, age, or sensitive personal attributes. Always editable and deletable.
- **Overhead / Extra LLM Calls:** `0` extra calls.
- **Phase:** Day 6 Phase D (P2).

---

## 5. Existing Features With Meaningful New Improvements

### `DAY6-FRICTION-001` (`IDEA 05`) — Wire Conversation Friction & Rejection Recovery (`P0`, `92/100`)
- **Status:** `IMPLEMENTED_BUT_NOT_CONNECTED` (`detect_strategy_rejection()` exists in `jvh/intent.py`, `0` references in `jvh/pipeline.py`).
- **Enhancement:** Wire `detect_strategy_rejection()` + semantic-repeat tracking (Jaccard/token-overlap across last 2 assistant replies) into `DialogueState`. When friction score ≥ threshold (e.g., 2 consecutive rejections, `"no, not that"`, `"stop repeating"`, or high cross-turn overlap), switch tone directly: apologize briefly *once*, drop the rejected angle, offer a genuinely different direction or 1 crisp clarifying question.
- **Research Link:** Higashinaka et al. (2016, *DBDC* — Not Breakdown / Possible Breakdown / Breakdown).
- **Extra LLM Calls:** `0` (pure-Python deterministic detector + 1-line prompt steering).

### `DAY6-PREF-001` (`IDEA 06`) — Unify Communication DNA & Wire `query=raw` (`P1`, `80/100`)
- **Status:** `DUPLICATE` / `PARTIALLY_IMPLEMENTED` (overlaps `FEAT-063/065/070..078`, `DAY5-PREF-001..008`, `D5-REV-01`).
- **Enhancement:** Do **not** build a separate DNA engine. Simply:
  1. Pass `query=raw` into `format_memory_prompt_block()` at the `jvh/pipeline.py` call site (`D5-REV-01`) so relevance gating actually runs.
  2. Standardize consent-gated preference keys (`formality`, `length`, `directness`, `explanation_style`, `format`) inside existing `memory.db`, keeping `current turn > session > permanent profile`.

### `DAY6-COGLOAD-001` (`IDEA 07`) — Cognitive Load & Urgency Budget Adapter (`P1`, `80/100`)
- **Status:** `PARTIALLY_IMPLEMENTED` (`jvh/config.py:MODE_BUDGETS`, `jvh/context_budget.py`, `RC-05`).
- **Enhancement:** Detect lightweight urgency/time signals (`"quick"`, `"in 2 lines"`, `"tl;dr"`, `"urgent"`, `"no time"`) and apply progressive disclosure: give the essential answer first inside a tightened `num_predict` cap (faster CPU decode!), with optional `"Want the deeper breakdown?"` only when helpful.
- **Research Link:** Sweller (1988, *Cognitive Load Theory* — reduce extraneous load for limited working memory).

### `IDEA 01` (Hidden Intent) & `IDEA 10` (Curiosity) — Minor Prompt/Routing Enhancements Only
- **IDEA 01:** Wire existing `evaluate_clarification_decision()` (`D5-REV-01`) so ambiguous practical requests ask **1 specific missing-slot question** instead of guessing hidden psychological motives.
- **IDEA 10:** Keep `FEAT-005` (`≤1 Q`, no interrogation) and restrict active curiosity prompts strictly to `writing` / `coauthor` / `brainstorming` modes (e.g., tracking unresolved narrative gaps).

---

## 6. Missing Evaluation Coverage

Existing suites (`eval/results/day5_phase13/`, `verification/step_01/`) do **not** yet measure:
1. **Repeated explanation failure / recovery rate** (user says `"still confused"` twice).
2. **Repeated rejection / friction recovery** (user rejects 2–3 similar creative drafts).
3. **Objective pivot mid-conversation** (user changes task goal after turn 3).
4. **Assumption-to-memory leak rate** (AI hypothesis wrongly stored as confirmed fact).
5. **Urgency / cognitive-load adherence** (user asks for `"2 lines, urgent"`).
6. **Decision-memory recall & override** (old decision respected when relevant, overridden when user explicitly changes mind).
7. **Incorrect Critic intervention rate** (how often the Critic/validator flips a **correct** answer into a **wrong** or fallback answer — directly motivated by `D5-REV-02` & `D5-REV-03`!).
8. **Blind human preference A/B** (`eval/results/phase25/human_eval_packet.json` — `27` pairs still **`UNGRADED`**).

---

## 7. Research-Supported Technical Solutions (Actionable Mapping)

| Paper / Source | Verified Citation | License / Status | Actionable Takeaway for JVH |
|---|---|---|---|
| **Self-Correction Limits** | Huang et al. (2024), *Large Language Models Cannot Self-Correct Reasoning Yet*, arXiv:2310.01798 | Paper | **Never** add blind `"review and fix your answer"` loops — they flip right answers to wrong ones. |
| **CoVe** | Dhuliawala et al. (2023), *Chain-of-Verification Reduces Hallucination in LLMs*, arXiv:2309.11495 | Paper | When Critic LLM call triggers on high-stakes factual turns, use **decoupled verification questions** (max 1 extra pass). |
| **CRITIC** | Gou et al. (2024), *CRITIC: LLMs Can Self-Correct with Tool-Interactive Critiquing*, ICLR 2024, arXiv:2305.11738 | Paper | Ground verification in deterministic tools (polarity diff, BM25/FAISS evidence, math/date tools), not LLM gut-check. |
| **FActScore** | Min et al. (2023), EMNLP 2023, arXiv:2305.14251 | Paper | Atomic-claim verification inspiration for offline RAG grading. |
| **VeriScore** | Song et al. (2024), *VeriScore*, Findings of EMNLP 2024, arXiv:2406.19276 | Paper | Separate **verifiable claims** from subjective/conversational text before verifying — avoids false-positive rejections like `D5-REV-03`. |
| **FANToM** | Kim et al. (2023), EMNLP 2023 | Paper | Conversational ToM with information asymmetry is still fragile in LLMs — verify speaker/recipient explicitly instead of assuming model ToM. |
| **DBDC** | Higashinaka et al. (2016), *Dialogue Breakdown Detection Challenge* | Research benchmark | 3-tier breakdown taxonomy (`NB` / `PB` / `B`) maps directly to `DAY6-FRICTION-001`. |
| **Grounding** | Clark & Brennan (1991), *Grounding in Communication* | Paper | Track common ground & repair costs (`DAY6-UNDERSTANDING-001`). |
| **Cognitive Load Theory** | Sweller (1988), *Cognitive Science* | Paper | Minimize extraneous load via progressive disclosure & concise `MODE_BUDGETS` (`DAY6-COGLOAD-001`). |
| **BKT / DKT** | Corbett & Anderson (1995), *Knowledge Tracing*; Piech et al. (2015), *DKT*, NeurIPS 2015 | Papers | Domain-specific mastery estimate (`DAY6-KNOWLEDGE-001`); use simple transparent states, NOT neural RNNs. |
| **DPO** | Rafailov et al. (2023), arXiv:2305.18290 | Paper | Preferred future alignment method once `≥500–1,000` approved English pairs exist (`DAY6-FEEDBACK-001`). |
| **Process Supervision** | Lightman et al. (2023), *Let's Verify Step by Step*, arXiv:2305.20050 | Paper | Log step-level failure stage (routing vs retrieval vs memory vs generation), not just pass/fail. |

### Comparison With Previous 11 Day 5 Sources
The 11 Day 5 sources (`ESConv`, `ELEPHANT`, `PrefEval`, `CLAMBER`, `WritingBench`, `CoAuthor`, `MultiChallenge`, `LiteraryQA`, `StyleSurvey`, `L3Cube Code-Mixed NLP`, `HinGE`) remain fully valid and are **not duplicated here**. The Day 6 additions strictly cover **verification theory, breakdown detection, cognitive load, knowledge tracing, claim-level verifiability, and feedback loops**.

---

## 8. Integration With Adaptive Critic Agent

| Layer | Responsibility (Do NOT mix!) |
|---|---|
| **1. Input Understanding** (`router.py`, `intent.py`) | Practical intent, ambiguity/3-way gate (`evaluate_clarification_decision`), urgency/time signal (`DAY6-COGLOAD-001`), contradiction check (`CLMB-003`). |
| **2. Conversation State** (`dialogue_state.py`) | `explanation_history` (`DAY6-UNDERSTANDING-001`), `friction_state` / `rejected_strategies` (`DAY6-FRICTION-001`). Session-only! |
| **3. Memory Management** (`memory.py`, `memory_gate.py`) | Confirmed facts, unified preference keys (`DAY6-PREF-001` w/ `query=raw`), opt-in `decisions` table (`DAY6-DECISION-001`), opt-in `domain_knowledge` (`DAY6-KNOWLEDGE-001`). |
| **4. Response Strategy** (`prompts.py`, `config.py`) | 1-line strategy steering (switch explanation mode, progressive disclosure, decision trade-offs when asked, ≤1 question). |
| **5. Main LLM Generation** (`pipeline.py`) | **1 primary Ollama call** (`think=False` default). |
| **6. Adaptive Critic** (`validators.py`, `doc_rag.py`) | Deterministic-first checks: `ClaimRecord` epistemic check (`DAY6-ASSUMPTION-001`), polarity diff (`check_meaning_diff_detailed`), citation/speaker check (`classify_claim_speaker`), quoted-span-safe emotional/social guard (`D5-REV-02` fix), echo/repeat check. |
| **7. Conditional Refinement** (`pipeline.py`) | Max `1` bounded corrective call when a verified deterministic check fails OR high-stakes ungrounded claim is flagged. No recursion! |
| **8. Offline Eval & Feedback** (`eval/`, `training/`, `datasets/`) | `FeedbackEvent` capture (`DAY6-FEEDBACK-001`), human review queue, regression export, SHA-256 leak check. |

---

## 9. Minimal Recommended Architecture

```mermaid
flowchart TD
    A["User Input"] --> B["Input Understanding\n(router.py + intent.py + urgency)"]
    B --> C["Context & Knowledge Selection\n(memory.db + query=raw + RAG)"]
    C --> D["State & Assumption Check\n(DialogueState: friction, explanation, ClaimRecord)"]
    D --> E["Strategy & Budget Selection\n(MODE_BUDGETS + 1-line steering)"]
    E --> F["Main LLM Generation\n(1 Ollama call, think=False)"]
    F --> G{"Deterministic Critic\n(validators.py + ClaimRecord)"}
    G -- "PASS (majority of turns)" --> H["Final Response"]
    G -- "FAIL / unverified high-stakes" --> I["Conditional 1-Call Refinement\n(max 1 retry, no recursion)"]
    I --> J{"Safety / Invariant Check\n(don't downgrade correct draft)"}
    J --> H
    H --> K["Optional Opt-In Feedback\n(FeedbackEvent JSONL)"]
    K --> L["Offline Human Review → Regression / SFT / DPO"]
```

**Design Constraint:** Zero new microservices, zero new vector databases, zero new SQLite files (reuse `data/memory.db`), `1` LLM call on normal turns, max `1` conditional retry.

---

## 10. Proposed Data Structures and Pseudocode *(Documentation Only — Not Implemented)*

```json
{
  "ClaimRecord": {
    "claim_id": "c_001",
    "text": "User prefers concise bullet summaries for technical topics.",
    "epistemic_type": "confirmed_user_pref | user_statement | verified_external | retrieved_evidence | ai_assumption | hypothetical | unknown | corrected_superseded",
    "source_ref": "msg_14 | doc:crime_and_punishment:p42:chunk19 | null",
    "confidence_band": "high | medium | low",
    "consent_verified": true
  },
  "UnderstandingState": {
    "active_topic": "rrf_fusion",
    "last_explanation_strategy": "definition | analogy | concrete_example | dry_run | step_by_step | visual_ascii",
    "failed_strategies": ["definition"],
    "friction_count": 1,
    "rejected_angles": ["formal_math_proof"],
    "urgency_level": "normal | brief | urgent"
  },
  "DecisionRecord": {
    "decision_id": "dec_001",
    "scope": {"user_id": "u1", "profile_id": "p1", "project_id": "jvh"},
    "decision": "Keep qwen3:14b as default model on 15.3 GiB CPU host",
    "rationale": "jvh-35b-2bit crashed Ollama raw run at 71 MB free RAM",
    "alternatives_rejected": ["qwen3.6:35b Q4 (22GB exceeds RAM)"],
    "constraints": ["CPU-only", "15.3 GiB RAM"],
    "reconsider_if": ["Upgrade to 32+ GiB RAM or cloud GPU"],
    "status": "active | superseded",
    "consent_verified": true
  },
  "FeedbackEvent": {
    "event_id": "fb_001",
    "redacted_prompt": "...",
    "model_response": "...",
    "failure_type": "hallucination | misunderstood_intent | repeated_failure | friction | tone | polarity_flip | other",
    "user_correction": "...",
    "preferred_response": null,
    "diagnostic_consent": true,
    "training_consent": false,
    "license_status": "needs_review",
    "human_reviewed": false,
    "split": "quarantine | dev | val | rejected"
  }
}
```

```python
# Pseudocode only — extends existing jvh/pipeline.py flow
def handle_turn_conceptual(req, state, memory, rag):
    route = route_and_detect_intent(req.text, state.history)   # incl. urgency & rejection
    if route.user_rejected_previous or state.has_repeat_friction(req.text):
        state.friction_count += 1
        state.record_failed_strategy(state.last_explanation_strategy)

    mem_hits = memory.retrieve(query=req.text, scope=req.scope)  # fixes D5-REV-01 query=
    claims = tag_epistemic_claims(mem_hits, rag_hits, req.text)  # ClaimRecord (0 LLM calls)

    strategy = select_strategy(route, state, claims)             # bans failed_strategies
    budget = adjust_budget_for_cognitive_load(strategy, route.urgency)

    draft = llm_generate(prompt=build_prompt(strategy, claims, state), options=budget)
    verdict = deterministic_critic(draft, req.text, claims, route)

    if not verdict.ok and verdict.safe_to_retry and retries < 1:
        revised = llm_generate(prompt=build_targeted_fix(draft, verdict.reasons), options=budget)
        if not introduces_new_violation(revised, draft, verdict):
            draft = revised

    # Never persist AI assumptions as confirmed user facts
    memory.write_only_verified_user_facts(req, claims)
    return draft
```

---

## 11. Relevant Dataset and Training Requirements

| Dataset | Official Source / Status | Relevant Gap IDs | Size (Verified) | License / Commercial | Usage in JVH |
|---|---|---|---|---|---|
| **JVH Processed English SFT Candidates** | `datasets/processed/sft_candidates.jsonl` (`STEP 03`) | `DAY6-UNDERSTANDING-001`, `DAY6-PREF-001` | `12,476` (`prep_summary.json` / Step 03) | Mixed upstream — **needs per-source human review (`0` approved)** | Quarantine → human review |
| **Anthropic HH-RLHF (clean)** | `datasets/processed/preference_candidates.jsonl` | `DAY6-FEEDBACK-001` | `30,738` pairs (Step 03) | MIT (verify upstream disclaimer) — unreviewed | Reference / offline DPO prep only |
| **OpenAssistant OASST1** | `datasets/raw/openassistant.parquet` | `DAY6-UNDERSTANDING-001` | `84,437` raw (`3,234` clean) | Apache 2.0 (verify subset) | Multi-turn clarification/explanation base |
| **Databricks Dolly** | `datasets/raw/dolly.jsonl` | `DAY6-COGLOAD-001` | `15,011` raw (`7,237` clean) | CC-BY-SA-3.0 (commercial w/ share-alike review) | Short/direct instruction examples |
| **No Robots (candidate)** | `datasets/research_only/no_robots_candidate.parquet` | Research only | `9,500` raw | **`research_only` — EXCLUDED** | Do NOT train commercial model |
| **JVH Original Mistake→Correction Pool** *(to collect)* | `DAY6-FEEDBACK-001` opt-in queue | All `DAY6-*` | **`0` today** (target: `500–1,000`) | First-party, explicit `training_consent=True` | **#1 priority training asset** |

**Training Gate Status:** **`NO-GO` / `BLOCKED_DATA`** — do **not** run fine-tuning until `≥500–1,000` license-cleared, consent-cleared, human-reviewed English pairs exist and GPU hardware (`24–48 GiB` VRAM for 14B QLoRA) is available.

---

## 12. Performance and Resource Optimization

Target constraints: **CPU-only Ollama**, `15.3–16 GiB` RAM, `qwen3:14b` (`~3.4–3.6 tok/s`, `1.5 GiB` RAM free) or opt-in `jvh-35b-2bit:latest` (`~15.4 tok/s`, tight swap).

| Metric | Expected Impact of Proposed Day 6 Architecture |
|---|---|
| **LLM calls per ordinary turn** | **`1`** (unchanged — zero extra critic calls on passing turns) |
| **LLM calls on flagged high-stakes turn** | Max **`2`** (1 draft + 1 bounded refinement; no recursive loops) |
| **Deterministic overhead (`ClaimRecord` + friction + urgency)** | Theoretical `< 2 ms` pure Python *(not yet benchmarked)* |
| **Extra RAM / DB footprint** | `0` new models, `0` new databases (reuses `data/memory.db` SQLite WAL) |
| **Prompt token overhead** | `+15–40` tokens only when active (`failed_strategies`, urgency, or `≤2` decision lines) |
| **TTFT / latency benefit (`DAY6-COGLOAD-001`)** | Lower `num_predict` on `brief`/`urgent` turns cuts CPU decode time proportionally *(theoretical until measured)* |
| **Model stacking rule** | **Never** load `14B` + `35B` or a `7B` critic model concurrently on `16 GiB` RAM. |

---

## 13. Evaluation and Acceptance Criteria

**4-Way Controlled Comparison (same model digest, `num_ctx=4096`, `think=False`, isolated DB):**
- **A:** Unmodified base model (`qwen3:14b`)
- **B:** Existing JVH implementation (`760b666`)
- **C:** JVH + Adaptive Verification (wired `check_meaning_diff_detailed`, `D5-REV-02` fix, `ClaimRecord`)
- **D:** JVH + Adaptive Verification + Understanding/Friction/Cognitive-Load/Decision extensions

**12 Required Scenarios:** (1) repeated explanation failure, (2) 2–3 rejected similar creative suggestions, (3) mid-chat objective pivot, (4) corrected assumption, (5) `"2 lines, urgent"` time constraint, (6) decision under uncertainty, (7) returning to a previous decision, (8) incomplete context, (9) AI-generated unsupported assumption, (10) rejected unsolicited advice, (11) writer preserving exact meaning/polarity, (12) Critic changing a correct draft into a wrong answer.

**Key Metrics:** Intent resolution accuracy, explanation recovery success, repeated failure rate, incorrect assumption rate, unnecessary clarification rate, preference adherence, decision-memory recall & override accuracy, **incorrect Critic intervention rate** (target `<2%`), semantic diversity, factual consistency, task completion, blind human A/B win rate, and latency/token overhead. *(No live benchmarks executed in this documentation task.)*

---

## 14. Weighted Priority Ranking

**Weights:** Real User Impact `25%` (`×5`) · Evidence of Failure `20%` (`×4`) · Startup Alignment `20%` (`×4`) · Quality Improvement `15%` (`×3`) · Feasibility `10%` (`×2`) · Runtime Efficiency `5%` (`×1`) · Research Support `5%` (`×1`). Each criterion scored `0–5` (max `100`).

| Rank | Gap ID | Idea | Imp (25) | Evid (20) | Align (20) | Qual (15) | Feas (10) | Eff (5) | Res (5) | **Score / 100** | Priority |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | `DAY6-ASSUMPTION-001` | 08 — Assumption Tracking | 5 (25) | 5 (20) | 5 (20) | 4 (12) | 4 (8) | 4 (4) | 5 (5) | **`94`** | **P0** |
| **1** | `DAY6-FEEDBACK-001` | 12 — Learning From Mistakes | 5 (25) | 5 (20) | 5 (20) | 4 (12) | 4 (8) | 5 (5) | 4 (4) | **`94`** | **P0** |
| **3** | `DAY6-FRICTION-001` | 05 — Friction Intelligence | 5 (25) | 4 (16) | 5 (20) | 4 (12) | 5 (10) | 5 (5) | 4 (4) | **`92`** | **P0** |
| **4** | `DAY6-UNDERSTANDING-001` | 02 — Understanding Gap | 4 (20) | 3 (12) | 5 (20) | 4 (12) | 4 (8) | 5 (5) | 4 (4) | **`81`** | **P1** |
| **5** | `DAY6-COGLOAD-001` | 07 — Cognitive Load | 4 (20) | 4 (16) | 4 (16) | 3 (9) | 5 (10) | 5 (5) | 4 (4) | **`80`** | **P1** |
| **5** | `DAY6-PREF-001` | 06 — Comm DNA + `query=raw` | 4 (20) | 4 (16) | 4 (16) | 3 (9) | 5 (10) | 5 (5) | 4 (4) | **`80`** | **P1** |
| **7** | `DAY6-DECISION-001` | 11 — Decision Memory | 4 (20) | 2 (8) | 4 (16) | 4 (12) | 4 (8) | 5 (5) | 3 (3) | **`72`** | **P1** |
| **8** | `DAY6-KNOWLEDGE-001` | 03 — Knowledge Mapping | 3 (15) | 2 (8) | 4 (16) | 3 (9) | 4 (8) | 5 (5) | 4 (4) | **`65`** | **P2** |

---

## 15. Immediate and Long-Term Roadmap

- **Top 5 Immediate (Existing Architecture, Zero Training, Pure Python):**
  1. Fix pre-existing minor bugs (`D5-REV-01`: wire `query=raw`, `detect_strategy_rejection`, `evaluate_clarification_decision`, `check_meaning_diff_detailed`; `D5-REV-02`: quote-safe `_USER_NO_MOTIVATION_RE`; `test_phase24_optimization` GC warning cleanup).
  2. Implement **`DAY6-ASSUMPTION-001`** (`ClaimRecord` in `jvh/contracts.py` + wire `classify_claim_speaker`).
  3. Implement **`DAY6-FRICTION-001`** (`friction_count` + `rejected_angles` in `DialogueState`).
  4. Implement **`DAY6-FEEDBACK-001`** (opt-in `FeedbackEvent` JSONL schema + quarantine queue + leak check).
  5. Complete `27`-pair blinded human A/B grading (`human_eval_packet.json`) and re-index `data/books/*` (`IND-05`).
- **Next (P1, Still Zero Training):** `DAY6-UNDERSTANDING-001`, `DAY6-COGLOAD-001`, `DAY6-PREF-001`, `DAY6-DECISION-001`.
- **Long-Term (P2 / Training-Dependent):** `DAY6-KNOWLEDGE-001`; author remaining `416` benchmark prompts; accumulate `500–1,000` human-approved English preference pairs; run first cloud-GPU QLoRA/DPO experiment on `qwen3:14b` or a verified successor.

---

## 16. Deferred and Unnecessary Capabilities

- **Standalone Counterfactual Engine (`IDEA 04`) & Future Consequence Engine (`IDEA 09`):** Deferred to a lightweight prompt template on explicit decision turns only. Avoid bloating casual chats.
- **Separate Personal Communication DNA Database (`IDEA 06`):** Unnecessary — reuse `data/memory.db`.
- **Neural Knowledge Tracing (`DKT` RNNs):** Unnecessary overkill — transparent per-domain states only (`DAY6-KNOWLEDGE-001`).
- **Unbounded Multi-Agent Critic Loops / Concurrent 7B Critic Model:** Harmful on `16 GiB` CPU RAM and unsupported by Huang et al. (2024).
- **Online Self-Modifying Weights From Live Chat:** Unsafe (poisoning, privacy, catastrophic forgetting).
- **Active Contextual Humour Generator (Day 5 `#26`):** Still excluded (high grief/safety regression risk).

---

## 17. Research Limitations

- **Zero live inference executed in this task** (strictly read-only research). All `qwen3:14b` and `jvh-35b-2bit:latest` numbers are cited strictly from pre-existing repo reports (`verification/step_01/`, `PHASE_25_REPORT.md`, `DAY5_PHASE_15_INDEPENDENT_REVIEW.md`).
- **35B model behavior remains partially unverified** (`IQ2_XXS` raw run crashed at `71 MB` free RAM); do not assume a larger model automatically removes polarity flips, assumptions, or sycophancy (`WRT-02` failed on **all** tested sizes).
- **Human preference scores remain `UNGRADED`** (`0` fabricated scores).
- **Theoretical overhead estimates** (`<2 ms`, `+15–40` tokens) must be measured after implementation.

---

## 18. Verified References

1. Huang, J. et al. (2024). *Large Language Models Cannot Self-Correct Reasoning Yet*. arXiv:2310.01798.
2. Dhuliawala, S. et al. (2023). *Chain-of-Verification Reduces Hallucination in Large Language Models*. arXiv:2309.11495.
3. Gou, Z. et al. (2024). *CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing*. ICLR 2024 / arXiv:2305.11738.
4. Min, S. et al. (2023). *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation*. EMNLP 2023 / arXiv:2305.14251.
5. Song, Y., Kim, Y., & Iyyer, M. (2024). *VeriScore: Evaluating the Factuality of Verifiable Claims in Long-Form Text Generation*. Findings of EMNLP 2024 / arXiv:2406.19276.
6. Madaan, A. et al. (2023). *Self-Refine: Iterative Refinement with Self-Feedback*. arXiv:2303.17651.
7. Kim, H. et al. (2023). *FANToM: A Benchmark for Stress-testing Machine Theory of Mind in Interactions*. EMNLP 2023.
8. Higashinaka, R. et al. (2016). *Dialogue Breakdown Detection Challenge (DBDC)*.
9. Clark, H. H., & Brennan, S. E. (1991). *Grounding in Communication*. In *Perspectives on Socially Shared Cognition*.
10. Sweller, J. (1988). *Cognitive Load During Problem Solving: Effects on Learning*. *Cognitive Science*.
11. Corbett, A. T., & Anderson, J. R. (1995). *Knowledge Tracing: Modeling the Acquisition of Procedural Knowledge*. *UMUAI*.
12. Piech, C. et al. (2015). *Deep Knowledge Tracing*. NeurIPS 2015.
13. Rafailov, R. et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. arXiv:2305.18290.
14. Lightman, H. et al. (2023). *Let's Verify Step by Step*. arXiv:2305.20050.
15. *(Prior 11 Day 5 sources retained in `day-5_imrovment.md`: ESConv, ELEPHANT, PrefEval, CLAMBER, WritingBench, CoAuthor, MultiChallenge, LiteraryQA, StyleSurvey, L3Cube Code-Mixed NLP, HinGE.)*

---

## 19. Final Actionable Engineering Checklist

- [ ] **P0-1 (`D5-REV-01` + `D5-REV-02`):** Wire `query=raw` in `format_memory_prompt_block()`, wire `detect_strategy_rejection()`, `evaluate_clarification_decision()`, `check_meaning_diff_detailed()`, and strip quoted spans in `_USER_NO_MOTIVATION_RE`.
- [ ] **P0-2 (`DAY6-ASSUMPTION-001`):** Add `ClaimRecord` to `jvh/contracts.py`; wire `classify_claim_speaker()`; block AI assumptions from confirmed memory writes.
- [ ] **P0-3 (`DAY6-FRICTION-001`):** Track `friction_count` + `rejected_angles` + cross-turn overlap in `jvh/dialogue_state.py`.
- [ ] **P0-4 (`DAY6-FEEDBACK-001`):** Add opt-in `FeedbackEvent` JSONL schema, quarantine queue, PII check, and SHA-256 leak check against `locked_heldout_v1.jsonl`.
- [ ] **P0-5 (Eval/Data):** Grade `human_eval_packet.json` (`27` pairs); authorize `data/books/*` re-index (`IND-05`); fix GC `ResourceWarning` cleanup so full `tests/` suite is `455/455` green.
- [ ] **P1-1 (`DAY6-UNDERSTANDING-001`):** Add `last_explanation_strategy` + `failed_strategies` to `DialogueState`.
- [ ] **P1-2 (`DAY6-COGLOAD-001`):** Add urgency/time detection mapped to existing `MODE_BUDGETS` + progressive disclosure.
- [ ] **P1-3 (`DAY6-PREF-001`):** Consolidate consent-gated preference fields in `data/memory.db` (`current turn > session > permanent`).
- [ ] **P1-4 (`DAY6-DECISION-001`):** Add opt-in `decisions` table to existing `data/memory.db` with full deletion/isolation tests.
- [ ] **P2-1 (`DAY6-KNOWLEDGE-001`):** Add explicit-only `domain_knowledge` keys inside `data/memory.db`.
- [ ] **Gate:** Do **not** start fine-tuning until `≥500–1,000` approved English pairs, blind human A/B baseline, and GPU VRAM are all verified.


---

# Qwen3 1.7B — Lightweight Human Intelligence, Adaptive Verification and Optimization Strategy

> **Active Model Correction (`[SOURCE][OBSERVED]`):**  
> The **actual active development model on this host** is **`qwen3:1.7b`** (`8f68893c685c`, `1.4 GB`, Q4_K_M, Ollama CPU-only).  
> Earlier sections above reflect merged remote-branch artifacts run on a *different* machine (`i7-12700`, `qwen3:14b` / `jvh-35b-2bit:latest`), which also changed `jvh/config.py:17` default from `"qwen3:1.7b"` → `"qwen3:14b"`. **Neither `qwen3:14b` nor any `35B` model is installed here.**  
> **Verified Local Host (`lscpu`, `free -h`, `ollama list`, `2027-01-01`):**
> - **CPU:** `Intel(R) Core(TM) Ultra 7 155H` (`16` cores / `22` threads)
> - **RAM:** `14 GiB` usable (`9.2 GiB` available, `4.0 GiB` swap free)
> - **Installed Ollama Models:** `qwen3:1.7b` (`1.4 GB`), `all-minilm:latest` (`45 MB`)
> - **Active RAG Embedder:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`384` dims, CPU)
>
> *All immediate recommendations below are engineered specifically for **`qwen3:1.7b`** while keeping every module model-independent for seamless future migration.*

---

## 1. Existing Capability Comparison (Scoped to `qwen3:1.7b`)

Re-evaluating the **12 proposed ideas** strictly under **`qwen3:1.7b`** constraints (small working capacity, lower prompt-instruction tolerance, higher hallucination rate without context, stronger RLHF clichés, fast CPU decode):

| # | Capability | Status vs. `qwen3:1.7b` + Existing JVH | Best Fix Layer (`A`–`H`) | Extra LLM Calls | 1.7B Recommendation |
|---:|---|---|---|---:|---|
| **01** | **Hidden Intent Understanding** | `PARTIAL` — `router.py`/`intent.py` exist; `evaluate_clarification_decision()` not wired (`D5-REV-01`). `1.7B` over-guesses motives when prompts are vague. | `A` (Logic) + `B` (Short prompt) | `0` | **Wire existing 3-way gate**; never ask `1.7B` to infer psychological motives. |
| **02** | **Understanding Gap Detection** | `GENUINELY_NEW` (`DAY6-UNDERSTANDING-001`) — `1.7B` loops on paraphrased definitions when user says `"didn't get it"`. | `A` (State tracker) + `B` (Banned-strategy 1-liner) | `0` | **P1 — Implement** session-only `failed_strategies` in `DialogueState`. |
| **03** | **User Knowledge Mapping** | `GENUINELY_NEW` (`DAY6-KNOWLEDGE-001`) — `1.7B` struggles with implicit expertise inference. | `C` (Memory key in `memory.db`) | `0` | **P2 — Explicit opt-in only** (`domain: beginner|intermediate|advanced`). |
| **04** | **Counterfactual Thinking** | `DEFERRED` — `1.7B` produces shallow or hallucinated forecasts under multi-branch reasoning. | `B` (Template) / `H` (Larger model later) | `0` | **Defer standalone engine**; short `pros/cons/reversibility` hint on explicit decision asks only. |
| **05** | **Conversation Friction Intelligence** | `IMPLEMENTED_BUT_NOT_CONNECTED` (`DAY6-FRICTION-001`) — `detect_strategy_rejection()` has `0` hits in `jvh/pipeline.py`. Critical for `1.7B` repeat loops. | `A` (Deterministic detector + state) | `0` | **P0 — Wire immediately.** |
| **06** | **Personal Communication DNA** | `DUPLICATE` (`DAY6-PREF-001`) — overlaps `memory.py`/`writing.py`/`PREF-001..008`; `query=` missing at `pipeline.py` call site. | `C` (Memory + `query=raw`) | `0` | **Unify in `memory.db`**; keep injected block tiny (`≤3` relevant lines). |
| **07** | **Cognitive Load Awareness** | `PARTIAL` (`DAY6-COGLOAD-001`) — `MODE_BUDGETS` exist; `1.7B` rambles on simple prompts without explicit cap. | `A` (Urgency detect) + `E` (`num_predict`) | `0` | **P1 — Map urgency → tightened `num_predict`.** |
| **08** | **Assumption Tracking** | `GENUINELY_NEW` (`DAY6-ASSUMPTION-001`) — `1.7B` frequently promotes guesses/friend-claims into confirmed facts. | `A` (`ClaimRecord` + guard) + `C` (Memory gate) | `0` | **P0 — Highest trust lever for `1.7B`.** |
| **09** | **Future Consequence Awareness** | `DUPLICATE` of `04` / `DAY5-ELE-009`. | `B` (Merged w/ `04`) / `H` | `0` | **Exclude** as separate feature. |
| **10** | **Curiosity-Driven Conversation** | `PARTIAL` — `FEAT-005` (`≤1 Q`) exists; `1.7B` tends to end *every* reply with a generic question. | `A` (Suppress on simple/casual turns) + `B` | `0` | **Restrict to `writing`/`coauthor` modes only.** |
| **11** | **Decision Memory** | `GENUINELY_NEW` (`DAY6-DECISION-001`) — small context window drops past decisions quickly. | `C` (SQLite `decisions` table) | `0` | **P1 — Reuse `data/memory.db`**, inject `≤2` active lines. |
| **12** | **Learning From Mistakes** | `GENUINELY_NEW` (`DAY6-FEEDBACK-001`) — `0` approved rows block *any* future `1.7B` LoRA/DPO. | `F` (Data) + `G` (Future FT) | `0` | **P0 — Build offline opt-in queue now.** |

*(Fix-layer key: `A` Deterministic logic · `B` Prompt optimization · `C` Memory · `D` Retrieval · `E` Generation config · `F` Training data · `G` Fine-tuning · `H` Larger model.)*

---

## 2. New Relevant Gaps & Known `qwen3:1.7b` Failure Classification

### 2.1 Accepted Day 6 Gaps (With `qwen3:1.7b` Specifics)

| Gap ID | Existing Ref | Priority | Actual `1.7B` Evidence | Why `1.7B` Struggles | Lightweight Solution | Extra Calls | Mem Overhead | Migration Path (`1.7B → Larger`) |
|---|---|---:|---|---|---|---:|---:|---|
| **`DAY6-ASSUMPTION-001`** | `FEAT-097/104/114`, `DAY5-ELE-006`, `doc_rag.py` | **P0** | No-RAG hallucinated **`12/14 (85.7%)`**; historical `"You like English"` false memory; `Q09` SVO swap even with gold text. | Weak separation between user statements, friend claims, retrieved text, and its own hypotheses. | `ClaimRecord` dataclass in `jvh/contracts.py`; wire `classify_claim_speaker()`; block `ai_assumption` from `memory.db`. | `0` (`1` retry if Critic flags high-stakes claim) | `<1 KB`/turn | Keep identical schema; larger models reduce SVO swaps inside the same envelope. |
| **`DAY6-FRICTION-001`** | Day 5 `#27`, `DAY5-COMBINED-007`, `D5-REV-01` | **P0** | `detect_strategy_rejection()` has `0` hits in `pipeline.py`; Day 3 saw 5 consecutive repeated closing lines. | Small models have strong recency/repetition attractors and blindly recycle prior phrasing. | Wire `detect_strategy_rejection()` + token-overlap check vs last `2` assistant turns; inject 1-line `"change angle"` directive. | `0` | `<1 KB`/session | Same detector stays valuable (reduces loop risk across all sizes). |
| **`DAY6-FEEDBACK-001`** | `FEAT-149/162`, `DAY5-ESC-015`, `DAY5-WB-005` | **P0** | `datasets/reviewed/` = **`0`** approved rows; `DAY3` proved RLHF clichés live in `1.7B` weights. | Base `1.7B` weights carry generic customer-service priors that prompting alone only cuts (`9→4`, not `0`). | Opt-in `FeedbackEvent` JSONL schema + PII scrubber + SHA-256 leak check vs held-out set; feeds regression tests + future SFT/DPO. | `0` | Disk only (offline) | Same approved dataset trains `1.7B`, `4B`, `8B`, or `14B` later. |
| **`DAY6-UNDERSTANDING-001`** | `DAY5-ESC-012`, `DAY5-COMBINED-007` | **P1** | Confusion follow-ups re-paraphrase same definition instead of switching modality. | Weak multi-turn meta-tracking without explicit state. | Track `last_explanation_strategy` + `failed_strategies` in `DialogueState`; rotate `definition → example → dry_run → analogy`. | `0` | `<1 KB`/session | Same state improves tutoring quality on every model size. |
| **`DAY6-COGLOAD-001`** | `FEAT-001/025/138`, `MODE_BUDGETS`, `RC-05` | **P1** | Day 3 `"Hi"` leaked `193w` before routing; `1.7B` pads simple questions. | Over-verbose RLHF default + weak self-length calibration. | Detect `"quick"`, `"2 lines"`, `"tl;dr"`, `"urgent"` → tighten `num_predict` + 1-line progressive-disclosure cue. | `0` | `0` | Same urgency router saves latency & cost on larger models too. |
| **`DAY6-PREF-001`** | `FEAT-063/065/078`, `PREF-001..008`, `D5-REV-01` | **P1** | `format_memory_prompt_block()` called without `query=` in `pipeline.py`. | Dumping irrelevant prefs wastes `1.7B`'s fragile attention budget and causes over-personalization. | Pass `query=raw`; inject max `3` relevant lines from `memory.db` with `current turn > session > permanent`. | `0` | `0` | Same relevance filter keeps context crisp on `4B–70B`. |
| **`DAY6-DECISION-001`** | `FEAT-041/044/051` | **P1** | No `DecisionRecord` table exists in `jvh/`. | Past trade-offs drop out of short trimmed history windows. | Add opt-in `decisions` table inside existing `data/memory.db`; inject `≤2` compact lines on matching queries. | `0` | SQLite rows only | Model-independent persistent project memory. |
| **`DAY6-KNOWLEDGE-001`** | `FEAT-078` | **P2** | No explicit per-domain level in `memory.db`. | Guessing expertise silently produces patronizing or overly dense replies. | Explicit-only `domain_knowledge` keys (`beginner|intermediate|advanced`) inside `data/memory.db`. | `0` | SQLite rows only | Reusable user profile schema across model upgrades. |

### 2.2 Known `qwen3:1.7b` Failure Pattern → Primary Fix Matrix

| Failure Pattern | Primary Fix (`A`–`H`) | Secondary |
|---|---|---|
| Generic greetings / repeated motivation / artificial empathy / unnecessary questions | `B` (Short English prompt `~135w`) + `A` (opener/closer guard) | `F`/`G` (future SFT/DPO) |
| Answering unrelated previous question / repeating user message / poor closure | `A` (`route_message`, echo guard, closure state) | `E` (`repeat_penalty` tuning) |
| Incorrect personal memory / ignoring corrections / hallucinated personal info | `C` (`memory.py` + `query=raw` + `ClaimRecord`) | `A` (hard block AI guesses) |
| Unnecessary refusals / failure to understand typos | `A` (`normalize_informal_english`, context-safe `"by"`) | `B` |
| Long answers to simple questions | `E` (`MODE_BUDGETS` `num_predict`) + `A` (urgency) | `B` |
| Repeated creative suggestions / failed explanation strategy | `A` (`DAY6-FRICTION-001`, `DAY6-UNDERSTANDING-001`) | `E` (temp tuning) |
| Incorrect RAG activation during casual chat | `A` (`route_message()`) + `D` (score floors) | — |
| Subtle SVO swaps / nested storytelling / deep multi-branch reasoning | `H` (Larger model later) | `A` (deterministic verifier + Oracle context) |

---

## 3. Small-Model (`qwen3:1.7b`) Limitations vs. Reality

What **`[OBSERVED]`** on this host proves:
- **Verified Strength:** With good architecture + RAG (`JVH_RAG_SOURCE_TRACE_REPORT.md`), `qwen3:1.7b` jumped from **`2/14 (14.3%)`** → **`12/14 (85.7%)`** grounded (`3/3` abstentions, `2/2` false-premise corrections), running in **`1.6–6.5 s`** on CPU using only **`~1.4 GB`** model weights!
- **Real Weight Ceilings (Do NOT Expect Prompting Alone to Erase Them):**
  1. **SVO / nested-actor misreading** (`Q09`: *"sinners pulling her out"* even on exact gold text).
  2. **Strong RLHF clichés** (Day 3 A/B/C proved raw `qwen3:1.7b` still emits `"It's okay to feel that way"` / `"You're not alone"` with zero JVH prompt).
  3. **Instruction overload degradation** — long `395w` system prompts caused *worse* tone and *higher* latency (`2.28 s` → `1.61 s` when trimmed to `~135w`). **Rule:** Keep system prompts **short, concrete, and dynamic** (1-line mode cue only!).
  4. **Intrinsic self-correction unreliability** (Huang et al., 2024) — weaker on `1.7B` than on larger models; never rely on `1.7B` to catch all its own factual mistakes without external evidence.

---

## 4. Lightweight 4-Level Adaptive Critic Agent (For `qwen3:1.7b`)

```mermaid
flowchart TD
    U["User Input"] --> L0{"Level 0: Fast Path?\n(greeting / farewell / ack / tool)"}
    L0 -- "Yes" --> OUT0["Direct Reply\n(0 extra calls, tiny num_predict)"]
    L0 -- "No" --> GEN["1 Main qwen3:1.7b Call\n(short dynamic prompt + ≤3 memory lines + optional RAG)"]
    GEN --> L1["Level 1: Deterministic Python Validators\n(empty, echo, repeat, format, list, advice, polarity, forged Page N)"]
    L1 --> L2["Level 2: Evidence Verification\n(SQLite memory conflicts, RAG chunk overlap, math/date tools, DialogueState)"]
    L2 -- "PASS" --> OUT1["Release Response"]
    L2 -- "Actionable Failure" --> L3["Level 3: Conditional 1-Call qwen3:1.7b Retry\n(targeted fix prompt, max 1 attempt, no loops)"]
    L3 --> CHK{"Introduced new error?"}
    CHK -- "No" --> OUT2["Release Revised Response"]
    CHK -- "Yes" --> OUT1
```

- **Level 0 (Direct):** Greetings, farewells, simple acknowledgments, deterministic math/date/metadata → no RAG, no Critic retry, tiny `num_predict` (`48–64`).
- **Level 1 (Deterministic Python, `<2 ms`):** Empty output, echo/user-copy, cross-turn repetition, unwanted numbered lists/headings in casual chat, instruction violations, invalid/forged `[Page N]`, polarity flip (`check_meaning_diff_detailed`), unsolicited advice when user forbade it (quote-safe!).
- **Level 2 (Existing Evidence, `0` LLM calls):** Check draft against confirmed `data/memory.db` facts, retrieved `<document_data>` passages (`classify_claim_speaker`), math/date tools, and `DialogueState` (`failed_strategies`, `friction_count`).
- **Level 3 (Conditional `qwen3:1.7b` Retry — Max `1` Attempt):** Trigger **only** on significant actionable failures (e.g., polarity flip, memory contradiction, repeated failed strategy, empty/broken output, ungrounded page claim). Supply a **short 1-issue correction instruction** — never paste a giant rubric into `1.7B`. **Guard:** If retry adds a new Level 1/2 error, keep the safer draft (or honest abstention).

---

## 5. Short Dynamic Prompting & Context Budget Pseudocode *(Doc Only)*

```python
# Lightweight prompt builder tailored for qwen3:1.7b (target <= 150 system words)
def build_1_7b_messages(req, route, state, mem_hits, rag_hits):
    sys_lines = [BASE_ENGLISH_POLICY_135W]           # constant, short, zero fluff
    if route.mode_hint:
        sys_lines.append(route.mode_hint)            # exactly 1 line
    if state.failed_strategies:
        sys_lines.append(f"Avoid repeating: {state.failed_strategies[-1]}. Try a concrete example instead.")
    if state.friction_count >= 2:
        sys_lines.append("User disliked prior angle. Acknowledge briefly once and change direction.")
    if route.urgency == "brief":
        sys_lines.append("Answer in 2-3 crisp lines max.")

    if mem_hits:                                     # max 3 relevant lines via query=raw
        sys_lines.append("Confirmed user facts:\n" + "\n".join(mem_hits[:3]))

    # History: keep last 4-6 turns (trim oldest, keep pinned anchor if synthesis)
    msgs = [{"role": "system", "content": "\n".join(sys_lines)}]
    msgs.extend(select_history(state.history, max_turns=6))
    msgs.append({"role": "user", "content": wrap_rag_if_present(req.text, rag_hits)})
    return msgs
```

---

## 6. Hardware Efficiency & Controlled Parameter Experiments (`Ultra 7 155H` · `14 GiB` RAM · `qwen3:1.7b`)

**Do NOT invent "optimal" values.** Run controlled single-variable sweeps on `dev` scenarios using `qwen3:1.7b` (`8f68893c685c`) before changing any production default:

| Parameter | Current Default (`config.py` / Day 3) | Controlled Experiment Sweep (Test Sequentially) | Watch Metric |
|---|---|---|---|
| `num_ctx` | `4096` | `2048` vs `4096` | RAM, TTFT, long-turn recall |
| `num_predict` | Mode-based (`64`–`512`) | `48/120/256` vs `64/220/384` | Truncation, latency, verbosity |
| `temperature` | Mode-based (`0.1`–`0.65`) | `0.1 / 0.25 / 0.45 / 0.6` (by mode) | Hallucination vs naturalness |
| `top_p` / `top_k` | `None` / `None` | Default vs `top_p=0.9, top_k=40` | Repetition & phrasing variety |
| `repeat_penalty` | `1.15` (`repeat_last_n=64`) | `1.05` vs `1.10` vs `1.15` | Loop rate vs awkward synonyms |
| `think` | `False` | Keep `False` default; test `True` **only** on hard multi-step/tool turns | Latency spike vs accuracy gain |
| `history_turns` | `4`–`8` | `4` vs `6` vs `8` | `SC-01` synthesis vs prompt tokens |
| `memory_lines` | Uncapped when `query=` omitted | Max `3` relevant lines (`≤120` tokens) | Over-personalization vs recall |

**Note:** Also set `JVH_MODEL=qwen3:1.7b` locally in `.env` / shell because the pulled `jvh/config.py:17` defaults to `"qwen3:14b"` (not installed on this host!).

---

## 7. Top 5 Immediate vs. Top 10 Future Improvements

### Top 5 Immediate (Zero Training, Pure Python/Config for `qwen3:1.7b`)
1. **Local Model Pin + `D5-REV-01/02` Fixes:** Set local `JVH_MODEL=qwen3:1.7b`; wire `query=raw`, `detect_strategy_rejection()`, `evaluate_clarification_decision()`, `check_meaning_diff_detailed()`; fix quoted-span `_USER_NO_MOTIVATION_RE`.
2. **`DAY6-ASSUMPTION-001` (`P0`):** Add `ClaimRecord` + wire `classify_claim_speaker()` + hard-block AI assumptions from `memory.db`.
3. **`DAY6-FRICTION-001` (`P0`):** Track `friction_count` + cross-turn overlap + `rejected_angles` in `DialogueState`.
4. **`DAY6-FEEDBACK-001` (`P0`):** Add opt-in `FeedbackEvent` JSONL schema + quarantine queue + leak check.
5. **Re-Index Cached Real Books (`IND-05`):** Clean soft/newline hyphens in `war-and-peace` & `the-brothers-karamazov` + add opening-chapter pre-fetch before top-15.

### Top 10 Future Improvements
1. **`DAY6-UNDERSTANDING-001`** — explanation-strategy rotation tracker.
2. **`DAY6-COGLOAD-001`** — urgency/brief-mode `num_predict` adapter.
3. **`DAY6-PREF-001`** — unified consent-gated preference keys inside `data/memory.db`.
4. **`DAY6-DECISION-001`** — opt-in `decisions` table inside `data/memory.db`.
5. **`DAY6-KNOWLEDGE-001`** — explicit-only `domain_knowledge` keys.
6. Run the **100-scenario `qwen3:1.7b` benchmark** below (A/B/C/D).
7. Run the **parameter sweep** (Section 6) sequentially on `Ultra 7 155H`.
8. Collect **`500–1,000` human-reviewed English pairs** (focus on `active_listening`, `emotional_subtext`, natural anti-cliché rewrites, and `1.7B` real mistakes).
9. Fix GC `ResourceWarning` leak in test suite so full discovery is `455/455` green.
10. Evaluate a **3B–4B Q4** local model (e.g., future pull when authorized) *before* deciding between `1.7B` LoRA/DPO vs upgrading the base model.

---

## 8. Training Data Requirements (For Future `qwen3:1.7b` LoRA / DPO)

- **Gate:** **`NO-GO` today** (`0` human-approved rows in `datasets/reviewed/`).
- **Highest-Value `1.7B` Data Categories:** (1) natural concise English replies replacing RLHF clichés, (2) active listening & emotional subtext (currently starved at `3` rows each!), (3) rejected-suggestion & confusion recovery turns, (4) polarity-preserving edits (`check_meaning_diff` examples), (5) explicit assumption-correction & memory-override turns.
- **Keep:** `no_robots_candidate.parquet` (`9,500` rows) strictly excluded (`research_only`). All rows must pass PII scrub, license check, explicit `training_consent=True`, human review, and SHA-256 non-overlap with held-out eval sets.

---

## 9. Proposed 100-Scenario `qwen3:1.7b` Evaluation Benchmark *(Design Only — Not Executed)*

| Category | Count | Focus |
|---|---:|---|
| Natural conversation | **15** | Simple greetings, closures, short replies, typo tolerance, zero fluff |
| Emotional intelligence | **10** | Mixed feelings, grief, `"don't give advice"`, masking, boundaries |
| Instruction following | **10** | Word/line limits, format constraints, `"no emojis"`, `"no lists"` |
| Memory & corrections | **10** | `Python→Go`, `coffee`/`chai` non-overwrite, `C++`/`C#`, forget, isolation |
| Hallucination resistance | **10** | Unknown personal facts, false premises, absent info abstentions |
| Understanding gap recovery | **10** | `"Still confused"` across 2 turns; verifies strategy switch (not paraphrase) |
| Conversation friction recovery | **10** | 2–3 rejected suggestions, `"stop repeating"`, tone shift |
| Natural English writing | **10** | Minimal-edit polarity preservation, voice match, anti-cliché |
| Assumption tracking | **5** | Friend claim vs fact, AI hypothesis blocked from confirmed memory |
| RAG grounding | **5** | Direct fact, multi-passage, absent fact, false premise, citation accuracy |
| Hinglish input understanding | **5** | Informal Roman-Hindi/typo input → accurate English/requested-language reply |
| **Total** | **100** | *(Split into dev vs locked held-out by `paraphrase_group`, 0 overlap.)* |

**4 Controlled Configurations (Identical `qwen3:1.7b` digest, `num_ctx=4096`, `think=False`, isolated DB):**
- **A:** Raw `qwen3:1.7b` (no JVH prompt/logic)
- **B:** Existing JVH using `qwen3:1.7b` (`JVH_MODEL=qwen3:1.7b`)
- **C:** JVH + Level 0/1/2 deterministic verification (`ClaimRecord`, friction, wired `D5-REV-01/02`)
- **D:** JVH + Level 0/1/2/3 adaptive verification (conditional max-`1` retry)

**Key Metrics:** Objective pass rate, groundedness / abstention, polarity preservation, strategy-switch rate, friction-recovery rate, repeat/cliché rate, incorrect Level-3 retry rate (right→wrong flips), unnecessary RAG activation rate, avg/p95 latency, peak RSS, and blind human preference win rate. *(No fabricated results — all metrics pending live execution.)*

---

## 10. Features to Defer & Future Larger-Model Migration Plan

- **Defer / Do NOT Build on `1.7B`:** Standalone counterfactual/consequence engines, neural DKT RNNs, concurrent critic models, multi-agent debates, online live-chat weight updates, full Hinglish *generation* fine-tuning, and active humour generators.
- **Model-Independent Migration Plan (`1.7B → 3B/4B → 7B/8B → 14B+ / Cloud`):**
  - Keep **all** state, routing, memory, retrieval, `ClaimRecord`, `FeedbackEvent`, and Level 0–2 validators inside pure Python (`jvh/` + `data/memory.db`).
  - Swap only `JVH_MODEL` (and re-run the Section 6 parameter sweep + Section 9 100-scenario suite on the new model).
  - Never disable deterministic polarity checks (`check_meaning_diff_detailed`) or RAG grounding when upgrading — even `qwen3:14b` and `35B-IQ2` failed `WRT-02` in Step 01!

---

## 11. Final `qwen3:1.7b` Implementation Checklist

- [ ] Set local `JVH_MODEL=qwen3:1.7b` (`.env` / shell) without breaking `qwen3:14b` compatibility.
- [ ] Wire `D5-REV-01` (`query=raw`, `detect_strategy_rejection`, `evaluate_clarification_decision`, `check_meaning_diff_detailed`) and fix `D5-REV-02` (quoted spans).
- [ ] Add `ClaimRecord` (`DAY6-ASSUMPTION-001`) and block AI assumptions from `data/memory.db`.
- [ ] Wire `friction_count` + cross-turn overlap (`DAY6-FRICTION-001`) and `failed_strategies` (`DAY6-UNDERSTANDING-001`).
- [ ] Add opt-in `FeedbackEvent` JSONL queue (`DAY6-FEEDBACK-001`) with PII & held-out leak checks.
- [ ] Re-index cached real books (`IND-05`) and add opening-chapter pre-fetch.
- [ ] Run sequential parameter sweep (Section 6) and 100-scenario `A/B/C/D` benchmark (Section 9) on `qwen3:1.7b`.
- [ ] Keep fine-tuning **`NO-GO`** until `≥500–1,000` human-approved English pairs exist and a stronger local base model is benchmarked.
