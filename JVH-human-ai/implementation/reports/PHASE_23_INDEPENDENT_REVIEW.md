# Phase 23 Independent Review — Privacy-Preserving Observability & Phase 24 Readiness

**Reviewer Role:** Skeptical Independent AI Systems Architect, Observability Engineer, Performance Researcher, Benchmark Integrity Auditor, Privacy Engineer & Senior Python Code Reviewer  
**Date:** `2027-01-01`  
**Reviewed Against:**
- [JVH_Phase_Wise_Implementation_Prompts.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/JVH_Phase_Wise_Implementation_Prompts.md)
- [JVH_IMPLEMENTATION_TRACKER.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/JVH_IMPLEMENTATION_TRACKER.md)
- [PHASE_23_REPORT.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/reports/PHASE_23_REPORT.md)
- [PHASE_22_1_REPORT.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/reports/PHASE_22_1_REPORT.md)
- [PHASE_22_1_INDEPENDENT_REVIEW.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/reports/PHASE_22_1_INDEPENDENT_REVIEW.md)
- [PHASE_07_4_FINAL_INDEPENDENT_REVIEW.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/reports/PHASE_07_4_FINAL_INDEPENDENT_REVIEW.md)
- [jvh/observability.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/observability.py), [jvh/pipeline.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/pipeline.py), [jvh/background.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/background.py), [jvh/doctor.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/doctor.py), [main.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/main.py), [app.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/app.py), [eval/eval_suite.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/eval_suite.py)
- [phase23_baseline.json](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/results/phase23/phase23_baseline.json), [run_phase23_baseline.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/results/phase23/run_phase23_baseline.py)
- [test_phase23_observability.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/tests/test_phase23_observability.py)

**Real `data/memory.db` SHA-256 (start & end):** `765016cb4a9246d38db1303911a7d2d1ef7230a3827f525f10fc069bf54db3d8` *(unchanged)*  
**Real `data/books/*`:** Untouched.

---

## Final Verdict

**`APPROVED_WITH_MINOR_FOLLOWUPS`**

All three P1 blockages (`P23-01`, `P23-02`, `P23-03`) and P2 `P23-04` have been remediated and verified with `0` reproducible privacy, authorization, transactional correctness, or benchmark integrity failures remaining.

Remaining minor follow-ups (non-blocking, P2):
- **`P23-05`:** `jvh/doctor.py` and `diagnose_runtime()` return boolean `ok` without explicit `liveness` / `readiness` / `degraded` state separation.
- **`P23-06`:** `TelemetryEventType.ERROR_EVENT` is defined in `jvh/observability.py` but not yet emitted by `pipeline.py` or `background.py`.
- Live `ollama` daemon (`localhost:11434`) is not running in this host environment, so live model metrics remain `UNAVAILABLE_NO_LIVE_OLLAMA`.

---

## 1. Independent Verification Summary

| Check | Command / Script | Result | Notes |
|---|---|---|---|
| Compile check | `python3 -m compileall -q jvh main.py app.py rag.py retrieval.py eval/eval_suite.py tests` | **PASS (`EXIT 0`)** | Clean |
| Phase 07.4 Guarded Dispatch | `python3 -W always::ResourceWarning -m unittest tests/test_phase07_4_turn_context_dispatch.py -v` | **PASS (`15/15 OK`)** | `0.870s`, `0` `ResourceWarning`s |
| Phase 22 + 22.1 + 23 + 07.4 + Legacy | `python3 -W always::ResourceWarning -m unittest tests/test_phase22_background.py tests/test_phase22_1_remediation.py tests/test_phase23_observability.py tests/test_phase07_4_turn_context_dispatch.py test_profile_memory.py -v` | **PASS (`62/62 OK`)** | `2.922s`, `0` `ResourceWarning`s |
| Full `test_phase*.py` Suite | `python3 -W always::ResourceWarning -m unittest discover -s tests -p "test_phase*.py"` | **`332/333 OK`** | Only `test_phase14_writing.py:328` fails (Ollama daemon not running on `localhost:11434`) |
| Adversarial Independent Probe | [audit_phase23.py](file:///home/vijay/.gemini/antigravity/brain/4aa08f0c-0760-43d6-9355-8793d30ae930/scratch/audit_phase23.py) | **ALL P1s VERIFIED FIXED** | `plaintext_under_approved_keys_accepted=[]`, `bob_sees_alice_pending_jobs=0`, `bob_obs_summary_denied=true`, `ttft_visible_ms=null` on callback error |
| Real `data/memory.db` | `sha256sum data/memory.db` | **UNCHANGED** | `765016cb4a9246d38db1303911a7d2d1ef7230a3827f525f10fc069bf54db3d8` |

---

## 2. Detailed Findings

### `P23-01` — Cross-Profile and Cross-Project Diagnostic Access
- **Severity:** `P1`
- **Exact Source Location:** [jvh/background.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/background.py#L2219-L2252), [jvh/observability.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/observability.py#L424-L465), [main.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/main.py#L70-L78), [app.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/app.py#L292-L298)
- **Reproduction Steps:**
  1. Enqueue a `JobType.CONSISTENCY_CHECK` job and execute a turn under `user_id="alice"`, `profile_id="prof_alice"`, `project_id="proj_a"`.
  2. From a different profile/project (`bob`), call `pipe.background_metrics()` (as CLI `/bg-status` and Streamlit sidebar do) and `pipe.observability_summary()`.
- **Expected Behavior:** Diagnostic snapshots and aggregate summaries should be scoped to the authorized `(user_id, profile_id, project_id)` or require explicit admin/global authorization.
- **Actual Behavior:** `BackgroundJobStore.metrics_snapshot()` runs `SELECT status, COUNT(*) FROM background_jobs GROUP BY status` across all profiles/projects, and `ObservabilityStore.aggregate_summary()` reads the single global `events.jsonl` without scope filtering.
- **Supporting Evidence:** `audit_phase23.py` output: `"cross_profile_diagnostics": {"bob_sees_alice_pending_jobs": 1, "bob_sees_alice_obs_events": 1}`.
- **Recommended Remediation:** Scope `metrics_snapshot(scope=...)` by `user_id`/`profile_id`/`project_id` in CLI/Streamlit, and isolate or gate global `ObservabilityStore` summaries behind explicit operator authorization.

### `P23-02` — Private Plaintext Accepted Under Approved-Looking Metadata Keys
- **Severity:** `P1`
- **Exact Source Location:** [jvh/observability.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/observability.py#L42-L43), [jvh/observability.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/observability.py#L294-L303)
- **Reproduction Steps:**
  1. Construct `turn_completed` events with `reason_code="sk-SENTINEL_CRED_908"`, `trace_id="user_alice_SENTINEL_MEM_VAL_905"`, or `route="/tmp/SENTINEL_PATH_907/secret.txt"`.
  2. Pass each event to `validate_telemetry_event()`.
- **Expected Behavior:** Non-enum fields (`reason_code`, `route`, `trace_id`, `component`, `error_class`) should enforce strict allowlists/formats (e.g., `tr_<16-hex>` for `trace_id`, closed enum for `route`, credential/path pattern rejection) so private tokens or file paths cannot be smuggled under approved keys.
- **Actual Behavior:** `_SAFE_IDENT_RE` (`^[a-zA-Z0-9_.:/-]+$`) accepts all three payloads without error.
- **Supporting Evidence:** `audit_phase23.py` output: `"plaintext_under_approved_keys_accepted": ["reason_code_cred", "trace_id_secret", "route_path"]`.
- **Recommended Remediation:** Enforce strict format regexes (`^tr_[0-9a-f]{16}$` for `trace_id`, `^cfg_[0-9a-f]{12}$` for `config_fingerprint`), closed enum allowlists for `route` and `job_type`, and reject path-like (`/`) or secret-prefix (`sk-`, `ghp_`, etc.) values in `reason_code`.

### `P23-03` — Emitted Text Recorded as Client-Visible TTFT & Clock Mismatch
- **Severity:** `P1`
- **Exact Source Location:** [jvh/pipeline.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L1671-L1672), [jvh/pipeline.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L3323-L3331)
- **Reproduction Steps:**
  1. Call `pipe.handle(...)` with `stream=True` and a `stream_callback` that raises `RuntimeError("UI disconnected!")`.
  2. Inspect `resp.metrics["ttft_visible_ms"]` and compare `ttft_model_ms` vs `ttft_visible_ms`.
- **Expected Behavior:** `ttft_visible_ms` should only be recorded after `stream_callback` succeeds (or be named `ttft_emitted_ms` if client rendering is unconfirmed), and all TTFT metrics should share a documented, consistent reference clock (or clearly separate pre-LLM vs LLM-call stages).
- **Actual Behavior:** `_ttft_visible_ms` is stamped *before* `request.stream_callback(ev)` is called and exceptions are swallowed (`except Exception: pass`). Additionally, `ttft_model_ms` is measured from `t0` (inside `_stream_chat_with_cancel`, exclusive of retrieval/memory/prompt), whereas `ttft_visible_ms` and `ttft_validated_ms` are measured from `t_start` (inclusive turn start).
- **Supporting Evidence:** `audit_phase23.py` output with failing callback: `"ttft_with_failing_callback": {"ttft_model_ms": 0.02, "ttft_visible_ms": 3.92, "ttft_validated_ms": null}`.
- **Recommended Remediation:** Stamp `ttft_visible_ms` / `ttft_validated_ms` only after `stream_callback` returns without error (or rename to `ttft_emitted_ms` if UI ack is unavailable), and record `ttft_model_ms` consistently relative to `t_start` alongside an explicit `llm_ttft_ms` stage metric.

### `P23-04` — Unbounded Retention Duration & Reason-Code Cardinality
- **Severity:** `P2`
- **Exact Source Location:** [jvh/observability.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/observability.py#L348-L355), [jvh/observability.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/observability.py#L424-L465)
- **Reproduction Steps:** Inspect `ObservabilityConfig` and `ObservabilityStore.aggregate_summary()`.
- **Expected Behavior:** Telemetry storage should enforce both size bounds and retention duration (TTL), and aggregate counters (`by_reason_code`, `by_route`) should have bounded cardinality.
- **Actual Behavior:** `ObservabilityConfig` bounds `max_file_bytes` and `max_rotated_files` but has no `max_age_seconds` retention policy, and `aggregate_summary()` has no cap on distinct `by_reason_code` keys.
- **Supporting Evidence:** Code inspection of `jvh/observability.py:348-355, 424-465`.
- **Recommended Remediation:** Add `max_age_seconds` pruning on read/write/startup and cap `by_reason_code` cardinality (bucketing overflow into `"other"`).

### `P23-05` — Health Checks Do Not Distinguish Liveness, Readiness, and Degraded Operation
- **Severity:** `P2`
- **Exact Source Location:** [jvh/doctor.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/doctor.py#L34-L90), [jvh/pipeline.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/pipeline.py#L931-L956)
- **Reproduction Steps:** Run `run_doctor()` or `pipe.diagnose_runtime()` when Ollama is unavailable.
- **Expected Behavior:** Health checks should explicitly separate `liveness` (process/SQLite healthy), `readiness` (all required dependencies/model ready), and `degraded` (deterministic/local routes available while LLM backend is down).
- **Actual Behavior:** Both functions return only a single boolean `ok` with `errors`/`warnings`.
- **Supporting Evidence:** Code inspection of `jvh/doctor.py:34-90` and `jvh/pipeline.py:931-956`.
- **Recommended Remediation:** Add explicit `status` (`"ready" | "degraded" | "unavailable"`) and `liveness` / `readiness` fields to `diagnose_runtime()` and `run_doctor()`.

### `P23-06` — `ERROR_EVENT` Unused & Flat Failure Attribution
- **Severity:** `P2`
- **Exact Source Location:** [jvh/observability.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/observability.py#L91), [jvh/observability.py](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/jvh/observability.py#L155-L165)
- **Reproduction Steps:** Search for `ERROR_EVENT` in `jvh/pipeline.py` and `jvh/background.py`.
- **Expected Behavior:** Runtime error paths should emit `ERROR_EVENT` and distinguish `observed_failure`, `suspected_contributing_factor`, `confirmed_root_cause`, and `unknown_cause`.
- **Actual Behavior:** `ERROR_EVENT` is defined in `jvh/observability.py` but never emitted by `pipeline.py` or `background.py`, and `sanitize_error_classification()` emits only a flat `reason_code`.
- **Supporting Evidence:** `grep` across `jvh/` shows zero `ERROR_EVENT` call sites outside `jvh/observability.py` and `tests/`.
- **Recommended Remediation:** Wire `ERROR_EVENT` into pipeline/background exception handlers with an explicit `attribution_confidence` enum (`observed_failure`, `suspected_contributing_factor`, `confirmed_root_cause`, `unknown_cause`).

---

## 3. Verified Passing Controls (For Traceability)
- **Opt-In Default & Zero External Telemetry:** `ObservabilityConfig.enabled=False` by default; zero files or events created unless opted in.
- **Sentinel & Injection Rejection:** `audit_phase23.py` injected 10 synthetic sentinels across user messages, assistant responses, memory values, document names, file paths, credentials, and exception messages, followed by document & all-memory deletion; `0` sentinels leaked into `events.jsonl` or `aggregate_summary()`. Newline log injection, NFKC-obfuscated forbidden keys, nested payloads, `bool`-as-`int`, `NaN`/`Inf`, and oversized strings were all rejected without leaking rejected payloads in exceptions.
- **Transactional Commit & Failure Resilience:** `BackgroundJobStore` emits `committed` only *after* `conn.commit()`, handles duplicate `complete_job()` idempotently without duplicate `committed` events, and remains resilient to read-only telemetry paths (`dropped_events=1`, `response_ok=True`, `auth_still_fail_closed=True`).
- **Benchmark Integrity:** `phase23_baseline.json` explicitly labels `deterministic_fake_model_pipeline`, `live_ollama_available: false`, and `UNAVAILABLE_NO_LIVE_OLLAMA` for live-model metrics, with no `sleep()` simulations. `jvh/evaluation/runner.py` keeps missing human evaluation explicitly `UNGRADED`.
