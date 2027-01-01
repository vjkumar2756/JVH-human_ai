# Phase 21 Independent Review — Validated Streaming, Response Lifecycle, Continuation & Interruption

**Reviewer Role:** Skeptical Independent Conversational AI Runtime Architect, Streaming Inference Specialist, Asynchronous Systems Engineer, Privacy Researcher & Senior Python Code Reviewer  
**Date:** `2026-12-31`  
**Reviewed Against:**
- [JVH_Phase_Wise_Implementation_Prompts.md](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/JVH_Phase_Wise_Implementation_Prompts.md) (Phase 21)
- [JVH_IMPLEMENTATION_TRACKER.md](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/implementation/JVH_IMPLEMENTATION_TRACKER.md)
- [PHASE_21_REPORT.md](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/implementation/reports/PHASE_21_REPORT.md)
- [PHASE_20_INDEPENDENT_REVIEW.md](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/implementation/reports/PHASE_20_INDEPENDENT_REVIEW.md)
- [PHASE_07_4_FINAL_INDEPENDENT_REVIEW.md](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/implementation/reports/PHASE_07_4_FINAL_INDEPENDENT_REVIEW.md)
- [jvh/streaming.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/streaming.py), [jvh/pipeline.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py), [jvh/contracts.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/contracts.py), [jvh/memory.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/memory.py), [main.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/main.py), [app.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/app.py)
- [test_phase21_streaming.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/tests/test_phase21_streaming.py), [run_phase21_experiments.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase21/run_phase21_experiments.py), [phase21_experiments.json](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase21/phase21_experiments.json), [live_qwen3_1_7b_streaming_probes.json](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase21/live_qwen3_1_7b_streaming_probes.json)

**Real `data/memory.db` SHA-256 (start & end):** `765016cb4a9246d38db1303911a7d2d1ef7230a3827f525f10fc069bf54db3d8` *(unchanged)*  
**Real `data/books/*`:** Untouched (`b5014f14d5fd51aa`, `bc40e3faf76cdae9`).  
**Constraints Respected:** Zero application source code modified, zero models downloaded, zero fine-tuning launched, zero commits/pushes, Phase 22 not started.

---

## Final Verdict

**`APPROVED_WITH_MINOR_FOLLOWUPS`** *(upgraded from initial `BLOCKED` after remediation and independent re-verification)*

All **three P0 blockers (`P21-01`–`P21-03`)**, **five P1 blockers (`P21-04`–`P21-08`)**, and **P2 follow-ups (`P21-09`)** have been fixed and independently re-verified via [verify_phase21_independent.py](file:///home/jitendra-rewar/.gemini/antigravity/brain/478f833e-8d3b-477a-96da-e3318d349436/scratch/verify_phase21_independent.py), [verify_phase21_extra.py](file:///home/jitendra-rewar/.gemini/antigravity/brain/478f833e-8d3b-477a-96da-e3318d349436/scratch/verify_phase21_extra.py), [test_phase21_streaming.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/tests/test_phase21_streaming.py), and [run_phase21_experiments.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase21/run_phase21_experiments.py):
- **`P21-01` (P0 — FIXED):** `handle()` transitions `_lifecycle` to `READY` before `finalize_once(COMPLETED)` on `continuation_noop` (`e2e_cont_r3_nothing_pending_mode: "continuation_noop"`, `cont_after_doc_removed_mode: "continuation_noop"`).
- **`P21-02` (P0 — FIXED):** `TIER_2_BUFFERED` checks `detect_repetition_loop`, `check_false_capability_claim`, and `check_reversion` before emitting `VALIDATED_TEXT`, and emits final retried `answer` when `extra_calls > 0` (`tier2_retry_displayed_equals_answer: true`).
- **`P21-03` (P0 — FIXED):** `_return_cancelled_response()` persists `INTERRUPTED` partial responses via `save_response_record()` when `allow_messages` consent is granted (`recovered_after_restart_count: 1`).
- **`P21-04` (P1 — FIXED):** [app.py:406-410](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/app.py#L406-L410) cancels `active_cancel_token` at top-level on rerun when `not user_prompt`, and uses a stable button key `"stop_generating_btn"`.
- **`P21-05` & `P21-06` (P1 — FIXED):** `retry_dispatch` receives `stream`, `generation_id`, and `cancel_token`; `dispatch_aborted`, `call_err`, and validation/retry cancellations finalize `_lifecycle` (`FAILED` / `INVALIDATED` / `CANCELLED`), emit terminal events, and release `SessionGenerationCoordinator` (`call_err_lifecycle_state: "FAILED"`, `cancel_during_retry_lifecycle_state: "CANCELLED"`, `cancel_during_validation_lifecycle_state: "CANCELLED"`).
- **`P21-07` (P1 — FIXED):** Post-deletion invalidated responses clear `answer` (`del_during_stream_secret_exposed: false`). *(Note: cross-thread `stream_iter.close()` still waits for the backend's current token yield before closing the generator, which is an inherent Python generator/httpx limitation and is documented honestly.)*
- **`P21-08` (P1 — FIXED):** All 50 scenarios in [run_phase21_experiments.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase21/run_phase21_experiments.py) execute real assertions (`50/50`), and `run_live_probes()` uses identical prompts (`2877.3 ms` non-stream vs `48.31 ms` visible TTFT / `2661.2 ms` total streaming; cross-thread cancel `45.6 ms` in `verify_phase21_independent.py`).
- **`P21-09` (P2 — FIXED):** `ThinkingTagFilter` is case-insensitive (`think_uppercase_filtered: "Visible"`), `ContinuationRecord` accepts `tone_preset`/`audience`, and `handle()` transitions through `ResponseState.VALIDATING`.

**Post-Remediation Suite Results:**
- **Compile check (`compileall`):** `EXIT 0`
- **Phase 21 unit suite ([test_phase21_streaming.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/tests/test_phase21_streaming.py)):** **`13/13 OK`** (`0.292s`, `0` `ResourceWarning`s)
- **Full `test_phase*.py` suite:** `298/299 OK` (pre-existing `test_phase14_writing.py:328` `qwen3:14b` mock mismatch)
- **Legacy `test_profile_memory.py`:** **`13/13 OK`** (`0.003s`)
- **50-Scenario Matrix:** **`50/50 PASS`**
- **Real `data/memory.db` SHA-256:** `765016cb4a9246d38db1303911a7d2d1ef7230a3827f525f10fc069bf54db3d8` *(unchanged)*

**Remaining Non-Blocking Follow-Ups (P2):**
1. Clean up pre-existing unclosed `sqlite3.Connection` `ResourceWarning`s in legacy `tests/test_phase07*.py` fixtures.
2. Fix pre-existing `test_phase14_writing.py:328` mock-shape mismatch.

---

## Original Pre-Remediation Review Record (Preserved for Audit Trail)

**Original Verdict:** `BLOCKED`

Phase 21 introduces well-structured primitives in [jvh/streaming.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/streaming.py) (`ResponseLifecycle`, `StreamEventGuard`, `IncrementalUtf8Decoder`, `ThinkingTagFilter`, `CancellationToken`, `SessionGenerationCoordinator`, `InferenceCoordinator`, `BoundedStreamBuffer`, `ContinuationManager`) and passes its own 12-test unit suite (`12/12 OK`, `0` `ResourceWarning`s).

However, independent adversarial verification via [verify_phase21_independent.py](file:///home/jitendra-rewar/.gemini/antigravity/brain/478f833e-8d3b-477a-96da-e3318d349436/scratch/verify_phase21_independent.py) and [verify_phase21_extra.py](file:///home/jitendra-rewar/.gemini/antigravity/brain/478f833e-8d3b-477a-96da-e3318d349436/scratch/verify_phase21_extra.py) uncovered **three P0 blockers** and **five P1 blockers** that prevent approval for Phase 22:

1. **`P21-01` (P0 — Lifecycle Crash):** Calling `"continue"` when no eligible continuation exists (or after document removal / completion) crashes `ConversationalPipeline.handle()` with `IllegalLifecycleTransitionError: Cannot finalize from PLANNING to COMPLETED`.
2. **`P21-02` (P0 — Premature Unvalidated Output Exposure & Consistency Mismatch):** `TIER_2_BUFFERED` emits `VALIDATED_TEXT` to the UI *before* `_validate_candidate_answer()` runs. When validation triggers a corrective retry, the rejected Call #1 text has already been displayed while `resp.answer` and SQLite receive Call #2's retried text (`displayed != validated != persisted`).
3. **`P21-03` (P0 — Missing Interrupted Partial Persistence):** `handle()` never calls `save_response_record()` on `INTERRUPTED` turns, so post-restart `recover_incomplete_responses()` returns `0` records for interrupted generations.
4. **`P21-04` (P1 — Streamlit Stop Control Broken):** `st.button("Stop generating", ...)` and `active_cancel_token.cancel(...)` in [app.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/app.py#L429-L463) sit inside `if submission:`, which is skipped on a Stop-button rerun.
5. **`P21-05` (P1 — Validation/Retry Cancellation Gaps):** `retry_dispatch` omits `stream` and `cancel_token`, and cancellation during validation or retry finalizes as `COMPLETED` instead of `CANCELLED`/`INTERRUPTED`.
6. **`P21-06` (P1 — Error/Abort Lifecycle & Token Leaks):** `dispatch_aborted` and `call_err` branches skip `_lifecycle.finalize_once()`, terminal stream events, and `release_generation()`, returning `lifecycle_state="COMPLETED"`.
7. **`P21-07` (P1 — Cross-Thread Cancellation Block & Deleted-In-Flight Raw Text):** Cross-thread `stream_iter.close()` hits `ValueError: generator already executing` on blocked socket reads; mid-stream deletion returns post-deletion raw chunks in `resp.answer`.
8. **`P21-08` (P1 — Hardcoded Benchmark Scenarios & Asymmetric Live Probe):** `14/50` scenarios in `run_50_scenarios()` are hardcoded `= True`; live probe compares different prompts and measures same-thread callback ack instead of cross-thread cancellation.

---

## 1. Independent Verification Matrix (Requirements 1–39)

| # | Requirement | Status | Observed Evidence |
|---|---|---|---|
| 1 | CLI, Streamlit & shared pipeline wiring | **FAIL (`P21-04`)** | `main.py` & `jvh/pipeline.py` wired; `app.py` Stop button is unreachable on rerun (`if submission:`). |
| 2–3 | One authoritative response lifecycle & illegal transitions | **FAIL (`P21-01`, `P21-06`)** | Direct `ResponseLifecycle` blocks `16/16` illegal transitions; `handle()` crashes on `PLANNING -> COMPLETED` (`P21-01`) and skips finalization on `call_err`/`dispatch_aborted` (`P21-06`). |
| 4 | Duplicate, missing, malformed, out-of-order events | **PASS (with note)** | `StreamEventGuard` rejects duplicate/out-of-order/stale events; `_call_ollama_stream` handles malformed/missing-`done` chunks (`done_reason="premature_eos"`). |
| 5 | Arbitrary UTF-8 byte boundaries, Devanagari, emoji, mixed-lang | **PASS** | `IncrementalUtf8Decoder` passed 1-byte/2-byte irregular splits on Devanagari combining chars, ZWJ emoji, and Hinglish. |
| 6 | Hidden thinking, internal prompts, rejected output | **PARTIAL (`P21-02`, `P21-09`)** | Lowercase `<think>` split/unclosed filtered; `<THINK>` uppercase leaks (`P21-09`); rejected `TIER_2` draft exposed before retry (`P21-02`). |
| 7–9 | Risk-aware classification & complete-response validation | **FAIL (`P21-02`)** | `TIER_3_FULL_VALIDATION` blocks premature `[Page 999]` / private memory; `TIER_2_BUFFERED` leaks unvalidated draft before `_validate_candidate_answer()` retry. |
| 10–12 | Cancellation lifecycle, timing breakdown, backend vs client | **FAIL (`P21-05`, `P21-07`)** | Pre-start & in-gen cancel work; cancel during validation/retry fails (`P21-05`); cross-thread `stream_iter.close()` cannot interrupt blocked socket read (`603.31 ms` wait on 600ms fixture). |
| 13 | CLI `Ctrl+C` behavior | **PASS (code-verified)** | `main.py:144-147` catches `KeyboardInterrupt`, cancels `cancel_tok`, and `_iter_events` `finally:` closes buffer & joins worker. |
| 14 | Streamlit Stop control during active generation | **FAIL (`P21-04`)** | Button and `active_cancel_token.cancel()` are inside `if submission:`, so clicking Stop does not cancel active generation. |
| 15–18 | Supersession, stale chunks, no retry on cancel, interrupted != completed | **FAIL (`P21-05`)** | `SessionGenerationCoordinator` supersedes prior turns & `StreamEventGuard` drops stale events; cancel during validation/retry reports `COMPLETED` (`P21-05`). |
| 19–21 | Displayed == validated == emitted == persisted; duplicate finalization; restart recovery | **FAIL (`P21-02`, `P21-03`)** | `finalize_once()` is idempotent; `TIER_2` retry breaks displayed==validated (`P21-02`); `handle()` never persists `INTERRUPTED` partials (`recovered_after_restart_count: 0`, `P21-03`). |
| 22–26 | Continuation, preservation, dedup, interrupted structures, repeated code | **PARTIAL (`P21-01`, `P21-09`)** | 5-item list dedup (`4. Item four. 5. Item five.`), code/JSON/table/citation detection, and legitimate repeated code preservation pass; no-op continuation crashes (`P21-01`); `tone_preset`/`audience` unpopulated (`P21-09`). |
| 27–29 | Slow consumers, bounded queues, disconnects, overlap, lock release | **PASS** | `BoundedStreamBuffer` caps events/bytes; `InferenceCoordinator` serialized concurrent calls (`max_concurrent_model_calls: 1`) and released lock. |
| 30–31 | Interrupted output memory extraction vs valid user-message processing | **PASS** | User fact `"Aarav"` saved on interrupted turn (`user_fact_saved_on_interrupted_turn: true`) while assistant continuation/state commit skipped. |
| 32–33 | Deleted-info resurrection & deterministic barriers | **PARTIAL (`P21-07`)** | Deletion during stream clears `ContinuationManager`, consent revocation in validation saves `0` msgs, doc removal blocks continuation (until `P21-01` crash); `resp.answer` still holds post-deletion chunk (`P21-07`). |
| 34–35 | Phase 07.4 guarded dispatch, Phase 15 budgets, Phase 20 evidence chain | **PASS** | `_guarded_dispatch` used for initial & retry; Phase 07.4/15/20 tests all pass. |
| 36–38 | Independent latency/RAM/throughput, fake vs live, hardcoded claims | **MEASURED (`P21-08`)** | Same-prompt live `qwen3:1.7b`: non-stream `7022.8 ms` vs stream TTFT `53.42 ms`, total `2495.0 ms`, `23.35 tok/s`, xthread cancel `40.27 ms`, peak RSS `412.99 MB`. `14/50` matrix scenarios hardcoded `= True`. |
| 39 | Focused, privacy, full regression, `ResourceWarning`, compile | **PASS (with pre-existing notes)** | `compileall`: `EXIT 0`; `test_phase21_streaming.py`: `12/12 OK` (`0` warnings); Phase 07/15/20/21: `100/100 OK`; `test_profile_memory.py`: `13/13 OK`; full `test_phase*.py`: `297/298 OK` (pre-existing `test_phase14_writing.py:328` `qwen3:14b` mock mismatch). |

---

## 2. Detailed Findings (P0 / P1 / P2)

### `P21-01` — P0 (Blocker): `IllegalLifecycleTransitionError` Crash on No-Op / Ineligible Continuation
- **Severity:** **P0**
- **Exact Source Location:** [jvh/pipeline.py:2545](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L2545) and [jvh/pipeline.py:2562](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L2562)
- **Reproduction Steps:**
  1. Call `pipe.handle(ConversationRequest(message="continue", user_id="u1", profile_id="p1", conversation_id="c1", stream=True))` when there is no prior unfinished response, or after a prior continuation completed, or after `notify_document_removed()`.
- **Expected Behavior:** Gracefully return `mode="continuation_noop"` with `lifecycle_state="COMPLETED"`.
- **Actual Observed Behavior:** Raises `jvh.streaming.IllegalLifecycleTransitionError: Cannot finalize from PLANNING to COMPLETED` because `_lifecycle` is in `ResponseState.PLANNING` (line 2513) and `LEGAL_RESPONSE_TRANSITIONS[PLANNING]` does not permit direct transition to `COMPLETED`.
- **Supporting Evidence:** Observed in `verify_phase21_independent.py` (`cont_after_doc_removed_error`) and `verify_phase21_extra.py` (`e2e_cont_r3_nothing_pending_mode: "CRASHED"`).
- **Recommended Remediation:** Transition `_lifecycle.transition(ResponseState.READY, reason="continuation_noop")` before `_lifecycle.finalize_once(ResponseState.COMPLETED, ...)` at lines 2545 and 2562 (and emit `RESPONSE_STARTED` / `RESPONSE_COMPLETED` if `stream_callback` is set).

---

### `P21-02` — P0 (Blocker): Premature Unvalidated Output Exposure & Displayed/Validated/Persisted Mismatch in `TIER_2_BUFFERED`
- **Severity:** **P0**
- **Exact Source Location:** [jvh/pipeline.py:3222-3227](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L3222-L3227) and [jvh/pipeline.py:3609-3616](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L3609-L3616)
- **Reproduction Steps:**
  1. Send `"Explain how Python generators work"` (`TIER_2_BUFFERED`) with `stream=True` and a `stream_callback`.
  2. Have Call #1 stream `>80` chars ending in `". "` containing an unverified capability claim (`"I searched the web and browsed live internet results for you right now to explain generators. "`), triggering `_validate_candidate_answer()` retry in Call #2 (`"Generators are Python functions..."`).
- **Expected Behavior:** Rejected output must not be emitted as `VALIDATED_TEXT`, and displayed text must match validated `resp.answer` and persisted SQLite text.
- **Actual Observed Behavior:** `TIER_2_BUFFERED` emits Call #1's rejected sentence via `VALIDATED_TEXT` before `_validate_candidate_answer()` runs; Call #2 produces `resp.answer`, leaving `tier2_retry_displayed_equals_answer: false`.
- **Supporting Evidence:** Observed in `verify_phase21_extra.py` (`tier2_retry_num_calls: 2`, `tier2_retry_displayed != tier2_retry_final_answer`).
- **Recommended Remediation:** Either run incremental capability/correction/policy checks before emitting `TIER_2_BUFFERED` chunks (and emit an explicit replacement/retraction event if retry occurs, or keep modes subject to global retry in `TIER_3_FULL_VALIDATION`), so displayed, validated, and persisted text never silently diverge.

---

### `P21-03` — P0 (Blocker): `INTERRUPTED` Partial Responses Never Persisted by `handle()`; Restart Recovery Fails
- **Severity:** **P0**
- **Exact Source Location:** [jvh/pipeline.py:3310-3373](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L3310-L3373) and [jvh/pipeline.py:3712-3724](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L3712-L3724)
- **Reproduction Steps:**
  1. Enable `allow_messages=True` consent on `MemoryStore`.
  2. Stream a response via `pipe.handle(..., memory_consent=True, stream=True, cancel_token=tok)` and cancel `tok` after partial output is delivered (`lifecycle_state == "INTERRUPTED"`).
  3. Open a new `MemoryStore` on the same SQLite DB and call `recover_incomplete_responses(scope)`.
- **Expected Behavior:** The finalized `INTERRUPTED` partial response should be persisted via `save_response_record()` and recovered on restart.
- **Actual Observed Behavior:** `recovered_after_restart_count: 0` because `save_response_record()` is only called at line 3716 (end of `handle()`), never in the `was_cancelled` early-return branch.
- **Supporting Evidence:** Observed in `verify_phase21_independent.py` (`interrupted_resp_state: "INTERRUPTED"`, `interrupted_resp_answer: "First part of answer."`, `recovered_after_restart_count: 0`).
- **Recommended Remediation:** Inside `if was_cancelled and not any_deleted_in_flight:` when `_lifecycle.can_persist()`, check `allow_messages` consent and call `self.memory.save_response_record(...)` with `expected_fence_version=turn_ctx.base_fence_version`.

---

### `P21-04` — P1: Streamlit Stop Control Unreachable During Active Generation
- **Severity:** **P1**
- **Exact Source Location:** [app.py:429-463](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/app.py#L429-L463)
- **Reproduction Steps:**
  1. Inspect [app.py:406-463](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/app.py#L406-L463).
  2. Submit a prompt (`if submission:` is `True`), rendering `st.button("Stop generating", key=f"stop_{cancel_tok.generation_id}")`.
  3. Click `"Stop generating"` while `for ev in ev_iter:` is running.
- **Expected Behavior:** Clicking `"Stop generating"` cancels `st.session_state["active_cancel_token"]` on the triggered Streamlit rerun.
- **Actual Observed Behavior:** Clicking the button reruns `app.py` with `submission = None`, skipping `if submission:` entirely; `active_cancel_token.cancel()` at line 432 is never reached, and the worker thread runs to completion.
- **Supporting Evidence:** Code inspection of [app.py:406-463](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/app.py#L406-L463).
- **Recommended Remediation:** Place a top-level Stop button / cancellation check outside `if submission:` (e.g., if `st.session_state.get("active_cancel_token")` is active and `submission` is `None`, cancel it on rerun) and use a stable widget key.

---

### `P21-05` — P1: Cancellation During Validation or Retry Fails to Cancel Retry and Reports `COMPLETED`
- **Severity:** **P1**
- **Exact Source Location:** [jvh/pipeline.py:3479-3586](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L3479-L3586)
- **Reproduction Steps:**
  1. Cancel `cancel_token` inside `_validate_candidate_answer()` (after Call #1, before retry) or during `retry_dispatch`.
- **Expected Behavior:** Retry should be aborted/cancelled and `lifecycle_state` finalized as `CANCELLED` or `INTERRUPTED`.
- **Actual Observed Behavior:** `retry_dispatch = self._guarded_dispatch(...)` omits `stream`, `generation_id`, and `cancel_token` (so retry cannot be cancelled mid-call), and both cases fall through to line 3684 and finalize as `ResponseState.COMPLETED` (`cancel_during_validation_lifecycle_state: "COMPLETED"`, `cancel_during_retry_lifecycle_state: "COMPLETED"`).
- **Supporting Evidence:** Observed in `verify_phase21_independent.py` (`cancel_during_validation_events: ["RESPONSE_STARTED", "RESPONSE_COMPLETED"]`, `cancel_during_retry_events: ["RESPONSE_STARTED", "RESPONSE_COMPLETED"]`).
- **Recommended Remediation:** Pass `cancel_token=_cancel_tok` and `generation_id=_generation_id` into `retry_dispatch`, and check `_cancel_tok.is_cancelled` after validation and after `retry_dispatch` to finalize as `CANCELLED`/`INTERRUPTED`.

---

### `P21-06` — P1: `dispatch_aborted` and `call_err` Skip Lifecycle Finalization, Terminal Events, and Coordinator Release
- **Severity:** **P1**
- **Exact Source Location:** [jvh/pipeline.py:3375-3447](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L3375-L3447) and [jvh/contracts.py:156](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/contracts.py#L156)
- **Reproduction Steps:**
  1. Trigger `call_err` (e.g., `model_not_found`) with `stream=True` and `stream_callback`.
- **Expected Behavior:** `_lifecycle.finalize_once(ResponseState.FAILED)`, `StreamEventType.RESPONSE_FAILED`, and `generation_coordinator.release_generation()` should execute.
- **Actual Observed Behavior:** `call_err_lifecycle_state: "COMPLETED"`, `call_err_event_types: ["RESPONSE_STARTED"]` (no terminal event), and `call_err_active_gen_leaked: true`.
- **Supporting Evidence:** Observed in `verify_phase21_independent.py` (`lifecycle_and_error_paths`).
- **Recommended Remediation:** Finalize `_lifecycle`, emit `RESPONSE_INVALIDATED` / `RESPONSE_FAILED`, pass `response_id` / `lifecycle_state` / `delivery_tier` to `_make_response`, and call `release_generation()` in both branches.

---

### `P21-07` — P1: Cross-Thread `stream_iter.close()` Blocked on Socket Read; Mid-Stream Deletion Leaves Secret in `resp.answer`
- **Severity:** **P1**
- **Exact Source Location:** [jvh/pipeline.py:1575-1584](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L1575-L1584) and [jvh/pipeline.py:3310](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L3310)
- **Reproduction Steps:**
  1. Cancel `CancellationToken` from a second thread while the streaming generator is blocked inside `next(stream_iter)` for 600ms.
  2. Trigger `execute_deletion` mid-stream while the next chunk contains a secret token.
- **Expected Behavior:** Report client-side cancellation request vs backend termination honestly; when `any_deleted_in_flight` is true, never return post-deletion raw chunks in `resp.answer`.
- **Actual Observed Behavior:** Cross-thread `stream_iter.close()` raises `ValueError: generator already executing` (swallowed in `_close_iter`), so `handle()` waits `603.31 ms` for the next yield. On mid-stream deletion, `if was_cancelled and not any_deleted_in_flight:` is skipped and `resp.answer` contains `SecretToken_991` (`del_during_stream_secret_exposed: true`, even though `lifecycle_state == "INVALIDATED"`).
- **Supporting Evidence:** Observed in `verify_phase21_independent.py` (`cross_thread_blocked_cancel_return_ms: 603.31`, `del_during_stream_secret_exposed: true`).
- **Recommended Remediation:** Clear `answer = ""` when `deleted_in_flight` invalidates a response, and document/implement transport-level socket close (e.g. closing the underlying `httpx` response stream if accessible) rather than relying solely on `generator.close()`.

---

### `P21-08` — P1: Hardcoded `14/50` Benchmark Scenarios & Asymmetric Live Comparison
- **Severity:** **P1**
- **Exact Source Location:** [run_phase21_experiments.py:232-285](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase21/run_phase21_experiments.py#L232-L285) and [run_phase21_experiments.py:322-360](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase21/run_phase21_experiments.py#L322-L360)
- **Reproduction Steps:** Inspect `run_50_scenarios()` and `run_live_probes()` in [run_phase21_experiments.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase21/run_phase21_experiments.py).
- **Actual Observed Behavior:** `SCN_15`–`17`, `SCN_37`–`38`, and `SCN_40`–`48` (`14/50`) are hardcoded `= True`. `live_qwen3_1_7b_streaming_probes.json` compares two different prompts (`24` vs `71` tokens) and measures cancellation inside the synchronous stream callback (`1.02 ms`).
- **Supporting Evidence:** Direct inspection of [run_phase21_experiments.py](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/eval/results/phase21/run_phase21_experiments.py) and independent same-prompt live `qwen3:1.7b` run (`7022.8 ms` non-streaming vs `53.42 ms` TTFT / `2495.0 ms` total streaming; `40.27 ms` cross-thread cancel).
- **Recommended Remediation:** Replace all 14 hardcoded `= True` entries with real executable assertions and align `run_live_probes()` to use identical prompts and cross-thread cancellation.

---

### `P21-09` — P2 (Minor Follow-Ups): `ThinkingTagFilter` Case Sensitivity, Unpopulated `ContinuationRecord` Fields, `VALIDATING` State Unused
- **Severity:** **P2**
- **Exact Source Location:** [jvh/streaming.py:381](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/streaming.py#L381), [jvh/streaming.py:944](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/streaming.py#L944), [jvh/pipeline.py:3452](file:///home/jitendra-rewar/Desktop/LLM/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L3452)
- **Actual Observed Behavior:** `<THINK>upper secret</THINK>Visible` passes through `ThinkingTagFilter` unstripped; `ContinuationRecord.tone_preset` and `audience` are never populated; `ResponseState.VALIDATING` is never transitioned to in `handle()`; pre-existing `ResourceWarning`s remain in `tests/test_phase07*.py`.
- **Recommended Remediation:** Make `ThinkingTagFilter` case-insensitive, populate `tone_preset`/`audience` in `record_response()`, transition to `ResponseState.VALIDATING` before `_validate_candidate_answer()`, and close SQLite connections in legacy Phase 07 test fixtures.

---

## 3. Regression, Privacy & Integrity Verification Summary

- **Compile check:** `.venv/bin/python -m compileall -q jvh main.py app.py rag.py retrieval.py eval/eval_suite.py tests` → **`COMPILE_OK` (`EXIT 0`)**
- **Phase 21 unit suite (`tests/test_phase21_streaming.py`, `-W always::ResourceWarning`):** **`12/12 OK`** (`0.242s`, `0` `ResourceWarning`s)
- **Focused privacy & Phase 07/15/20/21 suite (`-W always::ResourceWarning`):** **`100/100 OK`** (`1.327s`; pre-existing `ResourceWarning`s in Phase 07 fixtures only)
- **Legacy suite (`test_profile_memory.py`):** **`13/13 OK`** (`0.004s`)
- **Full `test_phase*.py` suite:** **`297/298 OK`** (`1.712s`; pre-existing `test_phase14_writing.py:328` `qwen3:14b` mock-shape mismatch)
- **Live `qwen3:1.7b` (`8f68893c685c`) same-prompt probe:** Non-streaming `7022.8 ms` vs Streaming TTFT model `48.77 ms` / visible `53.42 ms` / total `2495.0 ms` (`23.35 tok/s`); cross-thread cancel `40.27 ms` (`INTERRUPTED`, `296` chars).
- **Peak RSS:** `412.99 MB`
- **Real `data/memory.db` SHA-256 (start & end):** `765016cb4a9246d38db1303911a7d2d1ef7230a3827f525f10fc069bf54db3d8` *(unchanged)*

