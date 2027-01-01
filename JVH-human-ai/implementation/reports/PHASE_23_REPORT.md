# Phase 23 Report — Privacy-Preserving Local Observability & Phase 24 Optimization Baseline

**Date:** `2027-01-01`  
**Phase:** `23` (Built on approved Phase 22.1 baseline [PHASE_22_1_INDEPENDENT_REVIEW.md](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/implementation/reports/PHASE_22_1_INDEPENDENT_REVIEW.md) — verdict `APPROVED_WITH_MINOR_FOLLOWUPS`)  
**Baseline Commit:** `a7fb1a71d1dc482920927d2fdab82675d876d06b`  
**Host Environment:** `20` vCPU, Python `3.10.12`, Linux `6.8.0-163-generic`, SQLite WAL mode *(Ollama service not running on `localhost:11434`)*  
**Real `data/memory.db` SHA-256:** `765016cb4a9246d38db1303911a7d2d1ef7230a3827f525f10fc069bf54db3d8` *(unchanged)*

---

## 1. Executive Summary

Phase 23 implements strictly opt-in, local-only, schema-validated observability (`jvh/observability.py`) wired into `ConversationalPipeline` (`jvh/pipeline.py`), `BackgroundJobStore` (`jvh/background.py`), and `eval/eval_suite.py`:

- **Opt-In by Default (`FEAT-142`, `FEAT-148`):** `ObservabilityConfig.enabled` defaults to `False` (`JVH_TELEMETRY_ENABLED=0`). Default runs emit zero telemetry files and zero events.
- **Strict Telemetry Schemas (`Task 47`):** Event-specific field allowlists (`turn_completed`, `background_commit`, `error_event`), strict type checking (`bool` rejected for `int`/`float`, `NaN`/`Inf` rejected), bounded lengths (`MAX_STRING_LEN=64`), bounded nesting (depth 1 `measurement_sources` map only), bounded serialized size (`4096` bytes), NFKC-normalized forbidden key scanning, safe reason-code enums, and zero leakage of rejected payloads in exceptions or logs.
- **Document-Scope & Authorization Integrity (`Tasks 44–45`):** Telemetry never records `user_id`, `profile_id`, `doc_id`, `book_name`, `book_hash`, prompts, or memory values, and never modifies consent versions, deletion fences, source versions, or lease ownership.
- **Transactional Commit Integrity (`Task 46`):** `BackgroundJobStore` distinguishes `attempted`, `rejected`, `rolled_back`, and `committed` phases. `committed` is emitted *only after* `conn.commit()` completes, and telemetry failures (`raise_on_error=False`) never abort or corrupt authoritative SQLite transactions.
- **Retention, Rotation & Delete Controls:** Bounded file rotation (`max_file_bytes`, `max_rotated_files`) and `wipe()` / `wipe_observability()` delete all active and rotated JSONL files.

---

## 2. Comparison: Debug Prints vs Structured Local JSONL vs Aggregate Summary

| Mode | Mechanism | Privacy / Leakage Risk | Overhead | Controls |
|---|---|---|---|---|
| **A (Existing debug prints)** | `_jvh_debug()` (`JVH_DEBUG=1` to `stderr`) | Unstructured text; no schema enforcement | Low | Env toggle only |
| **B (Structured local JSONL)** | `ObservabilityStore.record()` (`JVH_TELEMETRY_ENABLED=1`) | Strict allowlist + NFKC forbidden-key scan + safe reason codes | Negligible (`-0.806 ms` within run-to-run variance on `n=20`) | Opt-in, rotation, `wipe()` |
| **C (Aggregate view)** | `ObservabilityStore.aggregate_summary()` | Non-identifying counts & p50/p95 latencies only; zero raw content | `0.208 ms` (`n=23` events) | Local read-only |

---

## 3. Phase 22.1 Regression & Benchmark Integrity (`Tasks 48–49`)

- **Phase 22 + 22.1 + 23 + Legacy Tests (`-W always::ResourceWarning`):** `45/45 OK` in `3.232s` (`test_phase22_background.py` `20/20`, `test_phase22_1_remediation.py` `6/6`, `test_phase23_observability.py` `6/6`, `test_profile_memory.py` `13/13`), `0` `ResourceWarning`s.
- **Full `test_phase*.py` Suite (`-W always::ResourceWarning`):** `330/331 OK` in `11.195s` (only pre-existing `test_phase14_writing.py:328` failure because `ollama` service is not running on `localhost:11434`).
- **Phase 22.1 52-Scenario Matrix (`run_phase22_1_experiments.py`):** `52/52 PASS` (`P21 baseline median: 21.389 ms`, `Inline median: 52.796 ms`, `P22.1 deferred median: 34.276 ms`, `Peak RSS: 151.72 MB`).
- **Benchmark Integrity:** The retracted `47.75%` sleep-based claim is not reused. All pipeline metrics are explicitly labeled `deterministic_fake_model_pipeline` (`live_ollama_available: false`).

---

## 4. Phase 24 Optimization Baseline (`Task 50` — Measurement Only, No Phase 24 Edits)

Raw artifact: [phase23_baseline.json](file:///home/vijay/Desktop/jvh/JVH-human_ai/JVH-human-ai/eval/results/phase23/phase23_baseline.json) (`reproduction_command`: `python3 eval/results/phase23/run_phase23_baseline.py`, `warmup_turns=3`, `measured_turns=20`, `git_head=a7fb1a71d1dc482920927d2fdab82675d876d06b`).

### 4.1 Measured Metrics vs Unavailable Live-Model Metrics

| Metric | Value | Units | Sample Count | Measurement Source |
|---|---|---|---|---|
| **Cold-start pipeline init** | `13.722` (obs off) / `14.917` (obs on) | `ms` | `n=1` | `process_measured` (`perf_counter`) |
| **Cold first-turn latency** | `34.795` (obs off) / `23.106` (obs on) | `ms` | `n=1` | `process_measured` (`fake_model_pipeline`) |
| **Warm median foreground latency** | `22.341` (obs off) / `21.535` (obs on) | `ms` | `n=20` | `process_measured` (`fake_model_pipeline`) |
| **Warm P95 foreground latency** | `24.196` (obs off) / `23.911` (obs on) | `ms` | `n=20` | `process_measured` (`fake_model_pipeline`) |
| **Telemetry median overhead** | `-0.806` (within noise; `< 1 ms`) | `ms` | `n=20` | `process_measured` |
| **Aggregate summary latency** | `0.208` | `ms` | `n=23` events | `process_measured` |
| **Process max RSS** | `152.19` | `MiB` | `n=1` | `process_measured` (`resource.getrusage`) |
| **Host RAM (`MemTotal` / `MemAvailable`)** | `15661.68` / `9882.84` | `MiB` | `n=1` | `host_measured` (`/proc/meminfo`) |
| **Host Swap (`SwapTotal` / `SwapUsed`)** | `2048.0` / `0.0` | `MiB` | `n=1` | `host_measured` (`/proc/meminfo`) |
| **CPU utilization (20-turn run)** | `46.36` (obs off) / `45.02` (obs on) | `%` (single-core equiv.) | `n=20` | `process_measured` (`process_time / wall`) |
| **Retrieval median latency** | `0.0` (no book attached) | `ms` | `n=20` | `process_measured` |
| **BG deferred vs P21 baseline (Exp C vs A)** | `34.276` vs `21.389` (`+12.887 ms` enqueue/worker overhead) | `ms` | `n=8` | `process_measured` (`run_phase22_1_experiments.py`) |
| **Model loading / prompt eval / tok/s / model-server RAM** | `UNAVAILABLE_NO_LIVE_OLLAMA` | `ms` / `tok/s` / `MiB` | `0` | `unavailable` (Ollama not running) |

### 4.2 Ranked Phase 24 Optimization Candidates (Do Not Implement Yet)

| Rank | Candidate | Measured Bottleneck / Evidence | Complexity | Resource Savings | Quality Risk | Privacy Risk | Expected Benefit |
|---|---|---|---|---|---|---|---|
| **1** | **Live Ollama cold/warm model & `num_ctx`/`num_predict` tuning** | Unmeasured on host (`UNAVAILABLE_NO_LIVE_OLLAMA`); dominant cost in production | Medium | High (RAM + tok/s) | Medium (context truncation) | Low | High (TTFT & P95) |
| **2** | **Single-LLM-call fast path (`FEAT-135`) & lazy embedder unload (`FEAT-137`)** | `152.19 MiB` base RSS before neural embedder/LLM; avoids double-call latency | Medium | High (RAM) | Low-Medium | Low | High |
| **3** | **Batch/defer foreground `MemoryStore` + `BackgroundJobStore.enqueue()` SQLite round-trips** | `Exp C` (`34.276 ms`) vs `Exp A` (`21.389 ms`) = `+12.887 ms` (`+60%` non-LLM overhead) | Low-Medium | Low (IOPS) | Low | Low (must keep P22.1 auth checks) | Medium |
| **4** | **Scoped `DerivedMemoryIndex` / `DerivedEpisodicIndex` refresh (`P22-08`)** | Currently full-scope invalidation on delete; acceptable at small N | Low | Low | Low | Low | Low-Medium |
